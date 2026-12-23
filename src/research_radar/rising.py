"""The entities of a slice that rise, appear or fade: the answer of the tool rising_entities.

The numbers come from the growth query (growth.py, docs/adr/0004); this module checks that
the windows can be compared, filters the rows and adds what a reader needs to see them.
"""

from datetime import UTC, date, datetime, timedelta
from typing import Literal

import psycopg
from pydantic import BaseModel

from research_radar import growth
from research_radar.header import ResponseHeader, response_header
from research_radar.search import BadRequest, PaperHit
from research_radar.settings import CATEGORIES, HISTORY_START

EntityType = Literal["method", "model", "task", "dataset"]
Direction = Literal["rising", "new", "fading"]

MAX_LIMIT = 50
PAPERS_PER_ENTITY = 5
# The processed history is normally 2-4 days behind as_of; past this the answer warns.
MAX_USUAL_LAG_DAYS = 7


class Window(BaseModel):
    date_from: date
    date_to: date  # included


class Windows(BaseModel):
    last: Window
    previous: Window


class EntityTrend(BaseModel):
    canonical_name: str
    display_name: str
    entity_type: EntityType
    mentions_last: int
    mentions_previous: int
    papers_last: int
    papers_previous: int
    share_last: float
    share_previous: float
    ratio: float | None
    papers: list[PaperHit]


class RisingResult(BaseModel):
    header: ResponseHeader
    # None when the request was refused before the windows were computed.
    windows: Windows | None = None
    min_mentions: int
    new_max_previous: int
    total: int = 0  # entities that fit before `limit`
    entities: list[EntityTrend] = []
    # Set only when the requested window is longer than the processed history allows.
    max_window_days: int | None = None
    # Why the list is empty, and a warning when the end of the last window is not fully
    # processed; None when entities were found and there is nothing to warn about.
    message: str | None = None


def rising_entities(
    connection: psycopg.Connection,
    *,
    category: str = "cs.CL",
    entity_type: EntityType | None = None,
    direction: Direction = "rising",
    window_days: int = growth.DEFAULT_WINDOW_DAYS,
    as_of: date | None = None,
    limit: int = 10,
) -> RisingResult:
    """Raises BadRequest for a request that cannot be meant: a limit outside 1..50, a window
    shorter than a day, or an as_of after today (UTC). Everything the data cannot answer
    comes back with `message`."""
    if not 1 <= limit <= MAX_LIMIT:
        raise BadRequest(f"limit must be from 1 to {MAX_LIMIT}, got {limit}")
    if window_days < 1:
        raise BadRequest(f"window_days must be at least 1, got {window_days}")
    today = datetime.now(UTC).date()
    if as_of is not None and as_of > today:
        raise BadRequest(f"as_of {as_of} is after today, {today} (UTC)")
    header = response_header(connection, as_of=as_of)
    result = RisingResult(
        header=header,
        min_mentions=growth.DEFAULT_MIN_MENTIONS,
        new_max_previous=growth.DEFAULT_NEW_MAX_PREVIOUS,
    )

    def answer(message: str | None, **fields) -> RisingResult:
        return result.model_copy(update={"message": message, **fields})

    if category not in CATEGORIES:
        collected = ", ".join(CATEGORIES)
        return answer(f"Slice {category} is not collected. Collected slices: {collected}.")
    run = header.extraction_run
    if run is None:
        return answer("No extraction run is current yet, so there are no trends.")
    if header.as_of < HISTORY_START:
        return answer(f"The history starts on {HISTORY_START}; as_of {header.as_of} is before it.")
    if header.processed_through is None:
        return answer("No history is processed by the current run yet, so there are no trends.")
    # The length of the window is what has to fit, not as_of: the processed history is
    # normally a few days behind (ADR 0004). Checked before any date arithmetic, which a
    # huge window would overflow.
    longest = ((header.processed_through - HISTORY_START).days + 1) // 2
    if longest < 1:
        return answer(
            f"Only {HISTORY_START} is processed, so there is nothing to compare:"
            " two windows need two days at least."
        )
    if window_days > longest:
        return answer(
            f"Two windows of {window_days} days do not fit into the processed history"
            f" ({HISTORY_START} to {header.processed_through});"
            f" the longest window available is {longest} days.",
            max_window_days=longest,
        )
    windows = _windows(header.as_of, window_days)
    # A warning and not a refusal: the processed history stops at the first unprocessed
    # paper, so a single stuck one would otherwise close the tool altogether.
    warning = _lag_warning(header.as_of, header.processed_through, window_days)
    empty = [
        f"{window.date_from} to {window.date_to}"
        for window in (windows.last, windows.previous)
        if not _has_processed_paper(connection, run, category, window)
    ]
    if empty:
        message = (
            f"The current run has processed no paper of {category} dated {' or '.join(empty)},"
            " so the windows cannot be compared."
        )
        return answer(_joined(message, warning), windows=windows)
    rows = [
        row
        for row in growth.entity_growth(
            connection,
            run_id=run,
            category=category,
            as_of=header.as_of,
            window_days=window_days,
            min_mentions=result.min_mentions,
            new_max_previous=result.new_max_previous,
        )
        if row.kind == direction and entity_type in (None, row.entity_type)
    ]
    if not rows:
        wanted = f" of type {entity_type}" if entity_type else ""
        message = f"No entity{wanted} is {direction} in these windows."
        return answer(_joined(message, warning), windows=windows)
    return answer(
        warning,
        windows=windows,
        total=len(rows),
        entities=_described(connection, rows[:limit], run, category, header.as_of),
    )


def _lag_warning(as_of: date, processed_through: date, window_days: int) -> str | None:
    lag = (as_of - processed_through).days
    if lag <= MAX_USUAL_LAG_DAYS:
        return None
    return (
        f"Warning: the last {min(lag, window_days)} days of the last window are not fully"
        f" processed; every paper is processed only up to {processed_through}."
    )


def _joined(message: str, warning: str | None) -> str:
    return f"{message} {warning}" if warning else message


def _windows(as_of: date, days: int) -> Windows:
    last_from = as_of - timedelta(days=days - 1)
    return Windows(
        last=Window(date_from=last_from, date_to=as_of),
        previous=Window(
            date_from=last_from - timedelta(days=days), date_to=last_from - timedelta(days=1)
        ),
    )


def _has_processed_paper(
    connection: psycopg.Connection, run: int, category: str, window: Window
) -> bool:
    """Whether the window has a denominator: the growth query divides by it."""
    return (
        connection.execute(
            "SELECT 1 FROM paper p"
            " JOIN paper_category c ON c.arxiv_id = p.arxiv_id AND c.category = %(category)s"
            " JOIN paper_extraction x ON x.arxiv_id = p.arxiv_id AND x.run_id = %(run)s"
            " WHERE p.first_version_date BETWEEN %(date_from)s AND %(date_to)s LIMIT 1",
            {"run": run, "category": category, **window.model_dump()},
        ).fetchone()
        is not None
    )


def _described(
    connection: psycopg.Connection,
    rows: list[growth.EntityGrowth],
    run: int,
    category: str,
    as_of: date,
) -> list[EntityTrend]:
    """The rows with their spelling and latest papers, read for all of them at once."""
    wanted = {
        "run": run,
        "names": [row.canonical_name for row in rows],
        "types": [row.entity_type for row in rows],
    }
    spellings = spellings_by_use(connection, wanted)
    papers = latest_papers(connection, {**wanted, "category": category, "as_of": as_of})
    entities = []
    for row in rows:
        key = (row.canonical_name, row.entity_type)
        fields = row.model_dump(exclude={"kind"})
        # The query computes a ratio for a new entity too; it means nothing there (ADR 0004).
        if row.kind == "new":
            fields["ratio"] = None
        entities.append(EntityTrend(**fields, display_name=spellings[key][0], papers=papers[key]))
    return entities


_WANTED = "unnest(%(names)s::text[], %(types)s::text[]) AS wanted(canonical_name, entity_type)"


def spellings_by_use(
    connection: psycopg.Connection, parameters: dict
) -> dict[tuple[str, str], list[str]]:
    """Per entity of `run`, given by `names` and `types`: its spellings, the one most papers
    of the run use first, whatever their slice and date. The first is the display name."""
    # The canonical name is derived as in the paper_entity view (ADR 0002), which does not
    # carry the spelling.
    rows = connection.execute(
        f"""
        SELECT canonical_name, entity_type, spelling
          FROM (SELECT coalesce(s.canonical_name, m.normal_form) AS canonical_name,
                       m.entity_type, m.spelling, m.arxiv_id
                  FROM mention m
                  LEFT JOIN synonym s USING (normal_form)
                 WHERE m.run_id = %(run)s) spelled
          JOIN {_WANTED} USING (canonical_name, entity_type)
         GROUP BY canonical_name, entity_type, spelling
         ORDER BY canonical_name, entity_type, count(DISTINCT arxiv_id) DESC, spelling COLLATE "C"
        """,
        parameters,
    ).fetchall()
    spellings: dict[tuple[str, str], list[str]] = {}
    for name, entity_type, spelling in rows:
        spellings.setdefault((name, entity_type), []).append(spelling)
    return spellings


def latest_papers(
    connection: psycopg.Connection, parameters: dict
) -> dict[tuple[str, str], list[PaperHit]]:
    """Per entity of `run`, given by `names` and `types`: the latest papers of the slice
    `category` up to `as_of`, inside the growth windows or not."""
    rows = connection.execute(
        f"""
        SELECT canonical_name, entity_type, arxiv_id, title, first_version_date
          FROM (SELECT e.canonical_name, e.entity_type, p.arxiv_id, p.title,
                       p.first_version_date,
                       row_number() OVER (
                           PARTITION BY e.canonical_name, e.entity_type
                           ORDER BY p.first_version_date DESC, p.arxiv_id COLLATE "C") AS place
                  FROM paper_entity e
                  JOIN {_WANTED} USING (canonical_name, entity_type)
                  JOIN paper p ON p.arxiv_id = e.arxiv_id
                  JOIN paper_category c
                    ON c.arxiv_id = p.arxiv_id AND c.category = %(category)s
                 WHERE e.run_id = %(run)s AND p.first_version_date <= %(as_of)s) ranked
         WHERE place <= %(per_entity)s
         ORDER BY canonical_name, entity_type, place
        """,
        {**parameters, "per_entity": PAPERS_PER_ENTITY},
    ).fetchall()
    papers: dict[tuple[str, str], list[PaperHit]] = {}
    for name, entity_type, arxiv_id, title, day in rows:
        papers.setdefault((name, entity_type), []).append(
            PaperHit(
                arxiv_id=arxiv_id, title=title, date=day, url=f"https://arxiv.org/abs/{arxiv_id}"
            )
        )
    return papers
