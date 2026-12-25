"""Finding papers by the text of the title and abstract, by slice and date, and by entity."""

from datetime import date

import psycopg
from pydantic import BaseModel

from research_radar.header import ResponseHeader, response_header
from research_radar.normalize import normal_form
from research_radar.settings import CATEGORIES

# The expression of the index paper_search (migration 0010); the planner uses the index
# only for the same text.
_DOCUMENT = "to_tsvector('english', p.title || ' ' || p.abstract)"
_TEXT_QUERY = "websearch_to_tsquery('english', %(query)s)"


class BadRequest(ValueError):
    """The request cannot be meant; the message says what to change."""


class PaperHit(BaseModel):
    arxiv_id: str
    title: str
    date: date  # first_version_date
    url: str


def searchable_form(entity: str) -> str:
    """The normal form of an entity asked for. Raises BadRequest for a name without letters
    or digits: the normal form keeps symbols, so "???" is not empty."""
    form = normal_form(entity)
    if not any(character.isalnum() for character in form):
        raise BadRequest(f"entity {entity!r} has no letters or digits to search for")
    return form


def canonical_names(connection: psycopg.Connection, form: str) -> list[str]:
    """The canonical names a normal form asked for stands for.

    A key of the dictionary stands for the name the dictionary gives it (ADR 0002). Any
    other form stands for itself, as in the paper_entity view, and for every name of the
    dictionary with the same normal form: an answer gives that name, and asking by it must
    find the entity. Which of the names the run mentions is for the caller's query to tell.
    """
    row = connection.execute(
        "SELECT canonical_name FROM synonym WHERE normal_form = %s", (form,)
    ).fetchone()
    if row:
        return [row[0]]
    same = {
        name
        for (name,) in connection.execute("SELECT DISTINCT canonical_name FROM synonym")
        if normal_form(name) == form
    }
    return [form, *sorted(same - {form})]


class SearchResult(BaseModel):
    header: ResponseHeader
    # Counted here, or a model reading the list counts it itself and is off by one or two.
    total: int | None = None  # papers that match, before `limit`; None when nothing was searched
    returned: int = 0  # papers in the list
    papers: list[PaperHit]
    # Why the list is empty, or the request was not run; None when papers were found.
    message: str | None = None


def build_query(
    *,
    query: str | None,
    entity: list[str] | None,
    category: str,
    date_from: date | None,
    date_to: date | None,
    limit: int,
    run: int | None = None,
) -> tuple[str, dict]:
    """The search as SQL and its parameters. `entity` is the canonical names of the entity
    asked for, looked up in the mentions of `run`."""
    where = [
        "EXISTS (SELECT 1 FROM paper_category c"
        " WHERE c.arxiv_id = p.arxiv_id AND c.category = %(category)s)"
    ]
    params: dict = {"category": category, "limit": limit}
    order = []
    if query is not None:
        where.append(f"{_DOCUMENT} @@ {_TEXT_QUERY}")
        order.append(f"ts_rank({_DOCUMENT}, {_TEXT_QUERY}) DESC")
        params["query"] = query
    if entity is not None:
        where.append(
            "EXISTS (SELECT 1 FROM paper_entity e WHERE e.run_id = %(run)s"
            " AND e.arxiv_id = p.arxiv_id AND e.canonical_name = ANY(%(names)s))"
        )
        params.update(run=run, names=entity)
    if date_from is not None:
        where.append("p.first_version_date >= %(date_from)s")
        params["date_from"] = date_from
    if date_to is not None:
        where.append("p.first_version_date <= %(date_to)s")
        params["date_to"] = date_to
    # "C": the order of equal ranks and dates must not depend on the database's collation.
    order += ["p.first_version_date DESC", 'p.arxiv_id COLLATE "C"']
    sql = (
        "SELECT p.arxiv_id, p.title, p.first_version_date, count(*) OVER () FROM paper p WHERE "
        + " AND ".join(where)
        + " ORDER BY "
        + ", ".join(order)
        + " LIMIT %(limit)s"
    )
    return sql, params


def search_papers(
    connection: psycopg.Connection,
    *,
    query: str | None,
    entity: str | None,
    category: str = "cs.CL",
    date_from: date | None,
    date_to: date | None,
    limit: int = 20,
    as_of: date | None = None,
) -> SearchResult:
    """Papers of a slice by text and entity. Raises BadRequest for a request that cannot be
    meant: a limit outside 1..100, or a date range the wrong way round."""
    if not 1 <= limit <= 100:
        raise BadRequest(f"limit must be from 1 to 100, got {limit}")
    if date_from and date_to and date_from > date_to:
        raise BadRequest(f"date_from {date_from} is after date_to {date_to}")
    form = None if entity is None else searchable_form(entity)
    header = response_header(connection, as_of=as_of)

    def empty(message: str) -> SearchResult:
        return SearchResult(header=header, papers=[], message=message)

    if category not in CATEGORIES:
        collected = ", ".join(CATEGORIES)
        return empty(f"Slice {category} is not collected. Collected slices: {collected}.")
    query = (query or "").strip() or None
    if query is not None and _is_empty_text_query(connection, query):
        return empty(f"The text {query!r} has no searchable words (only stop words or symbols).")
    names = None
    if form is not None:
        if header.extraction_run is None:
            return empty("No extraction run is current yet, so entities cannot be searched.")
        names = canonical_names(connection, form)
        if not _is_mentioned(connection, header.extraction_run, names):
            return empty(f"The current run has no mention of {entity!r}.")
    sql, params = build_query(
        query=query,
        entity=names,
        category=category,
        date_from=date_from,
        # Papers dated after the day of calculation are not part of the answer.
        date_to=min(date_to, header.as_of) if date_to else header.as_of,
        limit=limit,
        run=header.extraction_run,
    )
    rows = connection.execute(sql, params).fetchall()
    papers = [
        PaperHit(arxiv_id=arxiv_id, title=title, date=day, url=f"https://arxiv.org/abs/{arxiv_id}")
        for arxiv_id, title, day, _ in rows
    ]
    return SearchResult(
        header=header,
        total=rows[0][3] if rows else 0,
        returned=len(papers),
        papers=papers,
        message=None if papers else "No paper of the slice matches all the filters.",
    )


def _is_empty_text_query(connection: psycopg.Connection, query: str) -> bool:
    (nodes,) = connection.execute(f"SELECT numnode({_TEXT_QUERY})", {"query": query}).fetchone()
    return nodes == 0


def _is_mentioned(connection: psycopg.Connection, run: int, names: list[str]) -> bool:
    return (
        connection.execute(
            "SELECT 1 FROM paper_entity WHERE run_id = %(run)s"
            " AND canonical_name = ANY(%(names)s) LIMIT 1",
            {"run": run, "names": names},
        ).fetchone()
        is not None
    )
