"""The history of one entity: the answer of the tool entity_stats.

The monthly series is history, not a basis for saying that the entity grows
(docs/adr/0004); rising.py answers that.
"""

from calendar import monthrange
from datetime import UTC, date, datetime
from difflib import SequenceMatcher

import psycopg
from pydantic import BaseModel

from research_radar.header import ResponseHeader, response_header
from research_radar.normalize import normal_form
from research_radar.rising import EntityType, latest_papers, spellings_by_use
from research_radar.search import BadRequest, PaperHit, canonical_names, searchable_form
from research_radar.settings import CATEGORIES, HISTORY_START

MAX_SPELLINGS = 20
MAX_CANDIDATES = 5
MIN_SIMILARITY = 0.6


class Month(BaseModel):
    month: str  # YYYY-MM
    mentions: int
    papers: int
    share: float | None  # None when the run has processed no paper of the month
    partial: bool


class EntityHistory(BaseModel):
    canonical_name: str
    display_name: str
    entity_type: EntityType
    mentions: int
    spellings: list[str]
    months: list[Month]
    papers: list[PaperHit]


class Candidate(BaseModel):
    canonical_name: str
    display_name: str
    entity_type: EntityType
    mentions: int


class EntityStatsResult(BaseModel):
    header: ResponseHeader
    entities: list[EntityHistory] = []
    candidates: list[Candidate] = []
    # Why there is no history; None when the entity was found.
    message: str | None = None


def entity_stats(
    connection: psycopg.Connection,
    *,
    entity: str,
    category: str = "cs.CL",
    entity_type: EntityType | None = None,
    as_of: date | None = None,
) -> EntityStatsResult:
    """Raises BadRequest for a name without letters or digits, or an as_of after today (UTC).
    Everything the data cannot answer comes back with `message`."""
    form = searchable_form(entity)
    today = datetime.now(UTC).date()
    if as_of is not None and as_of > today:
        raise BadRequest(f"as_of {as_of} is after today, {today} (UTC)")
    header = response_header(connection, as_of=as_of)

    def answer(message: str | None, **fields) -> EntityStatsResult:
        return EntityStatsResult(header=header, message=message, **fields)

    if category not in CATEGORIES:
        collected = ", ".join(CATEGORIES)
        return answer(f"Slice {category} is not collected. Collected slices: {collected}.")
    run = header.extraction_run
    if run is None:
        return answer("No extraction run is current yet, so entities have no history.")
    if header.as_of < HISTORY_START:
        return answer(f"The history starts on {HISTORY_START}; as_of {header.as_of} is before it.")
    scope = {"run": run, "category": category, "first": HISTORY_START, "as_of": header.as_of}
    names = canonical_names(connection, form)
    mentions = _mentions_by_month(connection, {**scope, "names": names})
    found = [key for key in mentions if entity_type in (None, key[1])]
    if found:
        return answer(None, entities=_histories(connection, scope, found, mentions, header))
    where = f"in {category} up to {header.as_of}"
    if mentions:
        types = ", ".join(sorted({kind for _, kind in mentions}))
        return answer(
            f"{entity!r} is not mentioned as a {entity_type} {where};"
            f" it is mentioned there as: {types}."
        )
    candidates = _candidates(connection, scope, form, entity_type)
    near = "the closest names are in `candidates`." if candidates else "no entity has a close name."
    return answer(
        f"The current run has no mention of {entity!r} {where}; {near}", candidates=candidates
    )


# The papers of the slice dated within the series: what every count below is over.
_IN_SCOPE = (
    " JOIN paper_category c ON c.arxiv_id = p.arxiv_id AND c.category = %(category)s"
    " WHERE p.first_version_date BETWEEN %(first)s AND %(as_of)s"
)
_MONTH = "to_char(p.first_version_date, 'YYYY-MM')"


def _mentions_by_month(
    connection: psycopg.Connection, parameters: dict
) -> dict[tuple[str, str], dict[str, int]]:
    """(name, type) -> month -> papers mentioning it. One without papers is left out."""
    # paper_entity has one row per paper, type and name, so rows are papers.
    rows = connection.execute(
        f"SELECT e.canonical_name, e.entity_type, {_MONTH} AS month, count(*)"
        " FROM paper_entity e"
        " JOIN paper p ON p.arxiv_id = e.arxiv_id"
        + _IN_SCOPE
        + " AND e.run_id = %(run)s AND e.canonical_name = ANY(%(names)s) GROUP BY 1, 2, 3",
        parameters,
    ).fetchall()
    mentions: dict[tuple[str, str], dict[str, int]] = {}
    for name, entity_type, month, count in rows:
        mentions.setdefault((name, entity_type), {})[month] = count
    return mentions


def _histories(
    connection: psycopg.Connection,
    scope: dict,
    found: list[tuple[str, str]],
    mentions: dict[tuple[str, str], dict[str, int]],
    header: ResponseHeader,
) -> list[EntityHistory]:
    """One history per canonical name and type, the most mentioned first."""
    processed = dict(
        connection.execute(
            f"SELECT {_MONTH} AS month, count(*) FROM paper p"
            " JOIN paper_extraction x ON x.arxiv_id = p.arxiv_id AND x.run_id = %(run)s"
            + _IN_SCOPE
            + " GROUP BY 1",
            scope,
        ).fetchall()
    )
    wanted = {**scope, "names": [name for name, _ in found], "types": [kind for _, kind in found]}
    spellings = spellings_by_use(connection, wanted)
    papers = latest_papers(connection, wanted)
    histories = []
    for key in found:
        name, entity_type = key
        histories.append(
            EntityHistory(
                canonical_name=name,
                display_name=spellings[key][0],
                entity_type=entity_type,
                mentions=sum(mentions[key].values()),
                spellings=spellings[key][:MAX_SPELLINGS],
                months=_series(mentions[key], processed, header),
                papers=papers[key],
            )
        )
    return sorted(
        histories,
        key=lambda history: (-history.mentions, history.entity_type, history.canonical_name),
    )


def _series(
    mentions: dict[str, int], processed: dict[str, int], header: ResponseHeader
) -> list[Month]:
    """Every month from HISTORY_START to the month of as_of."""
    through, as_of = header.processed_through, header.as_of
    months = []
    year, month = HISTORY_START.year, HISTORY_START.month
    while (year, month) <= (as_of.year, as_of.month):
        key = f"{year:04d}-{month:02d}"
        papers = processed.get(key, 0)
        # monthrange, not "the day before the next month": that overflows in December 9999.
        last_day = date(year, month, monthrange(year, month)[1])
        months.append(
            Month(
                month=key,
                mentions=mentions.get(key, 0),
                papers=papers,
                share=mentions.get(key, 0) / papers if papers else None,
                partial=(year, month) == (as_of.year, as_of.month)
                or through is None
                or last_day > through,
            )
        )
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def _candidates(
    connection: psycopg.Connection, scope: dict, form: str, wanted_type: EntityType | None
) -> list[Candidate]:
    """The entities of the slice, of the type if one is asked for, whose names are closest
    to the normal form asked for."""
    counts = {
        (name, entity_type): count
        for name, entity_type, count in connection.execute(
            "SELECT e.canonical_name, e.entity_type, count(*) FROM paper_entity e"
            " JOIN paper p ON p.arxiv_id = e.arxiv_id"
            + _IN_SCOPE
            + " AND e.run_id = %(run)s GROUP BY 1, 2",
            scope,
        ).fetchall()
        if wanted_type in (None, entity_type)
    }
    # The same derivation of the name as in the paper_entity view (ADR 0002), which does
    # not carry the normal form.
    forms = connection.execute(
        "SELECT DISTINCT coalesce(s.canonical_name, m.normal_form), m.entity_type,"
        " m.normal_form FROM mention m LEFT JOIN synonym s USING (normal_form)"
        " WHERE m.run_id = %(run)s",
        scope,
    ).fetchall()
    matcher = SequenceMatcher(autojunk=False)
    matcher.set_seq2(form)  # the side whose analysis is cached between comparisons
    similarity: dict[tuple[str, str], float] = {}
    # A name from the dictionary may be no spelling's normal form, and it is what answers show.
    forms += [(name, entity_type, normal_form(name)) for name, entity_type in counts]
    for name, entity_type, other in forms:
        key = (name, entity_type)
        if key not in counts:
            continue
        matcher.set_seq1(other)
        # The two cheap upper bounds first: a run has tens of thousands of forms.
        if (
            matcher.real_quick_ratio() >= MIN_SIMILARITY
            and matcher.quick_ratio() >= MIN_SIMILARITY
            and (ratio := matcher.ratio()) >= MIN_SIMILARITY
        ):
            similarity[key] = max(ratio, similarity.get(key, 0))
    closest = sorted(similarity, key=lambda key: (-similarity[key], -counts[key], key))[
        :MAX_CANDIDATES
    ]
    if not closest:
        return []
    spellings = spellings_by_use(
        connection,
        {**scope, "names": [name for name, _ in closest], "types": [kind for _, kind in closest]},
    )
    return [
        Candidate(
            canonical_name=name,
            display_name=spellings[name, entity_type][0],
            entity_type=entity_type,
            mentions=counts[name, entity_type],
        )
        for name, entity_type in closest
    ]
