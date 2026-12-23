"""The MCP server: read-only tools over the radar's database, behind a bearer token."""

import hmac
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date

import psycopg
import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from research_radar.database import connect
from research_radar.entity_stats import EntityStatsResult
from research_radar.entity_stats import entity_stats as entity_stats_in_database
from research_radar.growth import DEFAULT_WINDOW_DAYS
from research_radar.history_summary import HistorySummary, history_summary
from research_radar.job_log import JobRun, error_summary, latest_runs
from research_radar.rising import Direction, EntityType, RisingResult
from research_radar.rising import rising_entities as rising_entities_in_database
from research_radar.search import BadRequest, SearchResult
from research_radar.search import search_papers as search_papers_in_database

HEALTH_PATH = "/health"

server = MCPServer(
    "ml-research-radar",
    instructions=(
        "Answers which methods, models, tasks and datasets rise and fade in arXiv ML papers. "
        "An independent project, not endorsed by arXiv. "
        "Tools: service_status (what the database holds), search_papers (find papers by "
        "text, entity, slice and dates), rising_entities (entities of a slice that rise, "
        "are new or fade between two adjacent windows), entity_stats (one entity's monthly "
        "share, spellings and latest papers). Every answer of search_papers, "
        "rising_entities and entity_stats starts with a header giving the date of "
        "calculation, the extraction run, the processed history's end, the dictionary's "
        "date and the caveats of the service."
    ),
)


class ServiceStatus(BaseModel):
    latest_runs: list[JobRun]
    # None, with history_error set, when the summary could not be read.
    history: HistorySummary | None = None
    history_error: str | None = None


class StatusUnavailable(Exception):
    """The database cannot be reached. The message is the error type and SQLSTATE only."""


def _type_only(text: str) -> str:
    # "Type: message" and "Type (SQLSTATE x)" both begin with the type.
    return text.split(":", 1)[0]


def _without_error_text(run: JobRun) -> JobRun:
    # The job log may hold full texts (rows written before batch errors were cut down); the
    # answer names only the type.
    details = dict(run.details)
    if isinstance(details.get("error"), str):
        details["error"] = _type_only(details["error"])
    if "batch_errors" in details and not isinstance(details["batch_errors"], dict):
        details["batch_errors"] = "(скрыто)"
    elif isinstance(details.get("batch_errors"), dict):
        details["batch_errors"] = {
            batch: _type_only(text) if isinstance(text, str) else "(скрыто)"
            for batch, text in details["batch_errors"].items()
        }
    return run.model_copy(update={"details": details})


@server.tool()
def service_status() -> ServiceStatus:
    """When each scheduled job last ran and how it ended, and what the database holds.

    `history` gives, per slice, the papers per calendar month (by paper date), the backfill
    boundary, the last arXiv update time stored, `collected_through` (every day up to it is
    collected), and the days up to it without a paper. It also gives, once for the whole
    answer, when the daily collection last succeeded and the database size. If the summary
    cannot be read, `history` is empty and `history_error` says why; `latest_runs` stays.
    If the database cannot be reached, the call fails with the error type and SQLSTATE.
    """
    try:
        with connect() as connection:
            runs = [_without_error_text(run) for run in latest_runs(connection)]
            # Ends the transaction the read above began; the summary needs a fresh one.
            connection.commit()
            try:
                return ServiceStatus(latest_runs=runs, history=history_summary(connection))
            except Exception as error:
                return ServiceStatus(latest_runs=runs, history_error=error_summary(error))
    except psycopg.Error as error:
        raise StatusUnavailable(error_summary(error)) from None


class SearchUnavailable(Exception):
    """The database cannot be read. The message is the error type and SQLSTATE only."""


@contextmanager
def _reading() -> Iterator[psycopg.Connection]:
    """A connection for an answer with a header: one snapshot for the header and the body,
    and the errors as a client should see them."""
    try:
        with connect() as connection:
            connection.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
            connection.read_only = True
            yield connection
    except BadRequest as error:
        # The framework shows a client only a ToolError's text.
        raise ToolError(str(error)) from None
    except psycopg.Error as error:
        raise SearchUnavailable(error_summary(error)) from None


@server.tool()
def search_papers(
    query: str | None = None,
    entity: str | None = None,
    category: str = "cs.CL",
    date_from: date | None = None,
    date_to: date | None = None,
    limit: int = 20,
    as_of: date | None = None,
) -> SearchResult:
    """Find papers by the text of the title and abstract, by an entity, by slice and by dates.

    `query` is a web-search style text matched against title and abstract; `entity` is an
    entity in any spelling, matched against the mentions the current extraction run found
    (any type); a name without letters or digits fails with an explanation. Both can be
    given. `category` is the slice (collected: cs.CL); `date_from` and `date_to` bound the
    paper's date (first version), both ends included. `limit` is 1 to 100. `as_of` is the
    day of calculation (default: yesterday, UTC); papers dated after it are left out and the
    processed history ends no later. Papers come best text match first, then newest first.

    Each paper has its arXiv id, title, date and link. The answer starts with a header: the
    date of calculation, the extraction run, the processed history's end, the dictionary's
    date and the service's caveats. An empty list comes with `message` saying why. A
    `date_from` after `date_to`, or a limit outside 1 to 100, fails with an explanation.
    """
    with _reading() as connection:
        return search_papers_in_database(
            connection,
            query=query,
            entity=entity,
            category=category,
            date_from=date_from,
            date_to=date_to,
            limit=limit,
            as_of=as_of,
        )


@server.tool()
def rising_entities(
    category: str = "cs.CL",
    entity_type: EntityType | None = None,
    direction: Direction = "rising",
    window_days: int = DEFAULT_WINDOW_DAYS,
    as_of: date | None = None,
    limit: int = 10,
) -> RisingResult:
    """Which methods, models, tasks and datasets of a slice rise, are new or fade.

    Two adjacent windows of `window_days` days are compared: the last one ends on `as_of`
    (default: yesterday, UTC), the previous one ends the day before the last one starts. A
    share is the papers of the slice mentioning the entity, divided by the papers of the
    slice the current extraction run has processed, in the same window. `direction`:
    `rising` (enough mentions in the last window and a higher share than before), `new`
    (enough mentions in the last window and almost none before; no ratio), `fading` (enough
    mentions in the previous window and a lower share now). `min_mentions` and
    `new_max_previous` in the answer are the thresholds used. `entity_type` keeps one type;
    `limit` is 1 to 50; `total` is how many entities fit before the limit.

    Each entity has its canonical name, its most frequent spelling in the run
    (`display_name`), type, mentions, papers and shares of both windows, the ratio of the
    shares and up to five of its latest papers of the slice up to `as_of`. Entities come
    with the largest ratio first (rising), the most mentions first (new) or the smallest
    ratio first (fading). The answer starts with the common header; `windows` names both
    windows when they were computed and is null otherwise.

    An empty list comes with `message` saying why. A window longer than half of the
    processed history is not computed: `max_window_days` gives the longest one available.
    When `as_of` is more than 7 days past the processed history's end, the answer is still
    computed and `message` warns, also next to a non-empty list, how many last days of the
    window are not fully processed. A `window_days` below 1, a limit outside 1 to 50, or an
    `as_of` after today (UTC) fails with an explanation.
    """
    with _reading() as connection:
        return rising_entities_in_database(
            connection,
            category=category,
            entity_type=entity_type,
            direction=direction,
            window_days=window_days,
            as_of=as_of,
            limit=limit,
        )


@server.tool()
def entity_stats(
    entity: str,
    category: str = "cs.CL",
    entity_type: EntityType | None = None,
    as_of: date | None = None,
) -> EntityStatsResult:
    """The history of one method, model, task or dataset: its share month by month.

    `entity` is a name in any spelling. `category` is the slice (collected: cs.CL);
    `entity_type` keeps one type; `as_of` is the day of calculation (default: yesterday,
    UTC). The same name under two types is two entities, so `entities` has one history per
    type, the most mentioned first. A full name the synonym dictionary has no entry for may
    give two: the dictionary's canonical name and the name as written, counted apart.

    A history has the canonical name, the most frequent spelling in the run
    (`display_name`), up to 20 `spellings` by use, `mentions` (papers of the slice up to
    `as_of`), up to five of the latest of those papers and `months`, from the start of the
    stored history to the month of `as_of`. A month's `share` is the papers mentioning the
    entity divided by the papers of the slice the current extraction run has processed, in
    that month; null when there are none. `partial` marks the month of `as_of` and every
    month ending after the processed history. The series is history, not a basis for saying
    that an entity grows or fades: use rising_entities for that.

    When nothing is found, `message` says why, and `candidates` has up to five entities of
    the slice with the closest names (of `entity_type`, if given), if any is close; an
    entity of another type than `entity_type` is named in `message` instead. The answer
    starts with the common header. An `as_of` before the stored history starts gives an
    empty answer with `message`. A name without letters or digits, or an `as_of` after today
    (UTC), fails with an explanation.
    """
    with _reading() as connection:
        return entity_stats_in_database(
            connection,
            entity=entity,
            category=category,
            entity_type=entity_type,
            as_of=as_of,
        )


@server.custom_route(HEALTH_PATH, methods=["GET"])
async def health(request: Request) -> PlainTextResponse:
    """Up and able to read the migrated database.

    The deploy sends traffic to a new revision on the strength of this answer, so a
    revision that cannot reach its database must not say it is fine.
    """
    try:
        await run_in_threadpool(_read_database)
    except (Exception, SystemExit) as error:  # SystemExit: DATABASE_URL is not set
        return PlainTextResponse(f"database: {type(error).__name__}", status_code=503)
    return PlainTextResponse("ok")


def _read_database() -> None:
    with connect() as connection:
        connection.execute("SELECT 1 FROM job_run LIMIT 1")


class BearerToken:
    """Rejects every request without the expected bearer token, except the health check."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self.expected = f"Bearer {token}".encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan" or (
            scope["type"] == "http" and scope["path"] == HEALTH_PATH
        ):
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":
            # Nothing here speaks websocket; a route added later must not arrive open.
            await send({"type": "websocket.close", "code": 1008})
            return
        given = dict(scope["headers"]).get(b"authorization", b"")
        if not hmac.compare_digest(given, self.expected):
            response = JSONResponse(
                {"error": "missing or wrong bearer token"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


def application(token: str) -> ASGIApp:
    if not token:
        raise SystemExit("MCP_TOKEN is not set; the server does not start without one")
    # Stateless JSON responses: Cloud Run may stop the single instance between requests,
    # so nothing can rely on an in-memory session. host="0.0.0.0" also turns off the SDK's
    # Host-header allowlist, which only knows localhost; the token is the protection here.
    app = server.streamable_http_app(stateless_http=True, json_response=True, host="0.0.0.0")
    return BearerToken(app, token)


def serve() -> None:
    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run(application(os.environ.get("MCP_TOKEN", "")), host="0.0.0.0", port=port)
