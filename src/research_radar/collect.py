"""Collects Papers from arXiv: the history once, then every day what changed, and once a
week the last months again, for the papers arXiv published late.

All three jobs are safe to repeat. A Paper is stored by its arXiv id, so reading one twice
changes nothing, and a job that records how far it got does so only after committing that work.
"""

import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from functools import partial

import psycopg

from research_radar import coverage, migrate, papers
from research_radar.arxiv_api import ArxivClient, Paper
from research_radar.database import connect, database_url, direct_url, require_direct
from research_radar.job_log import RunSkipped, record_run
from research_radar.settings import CATEGORIES, HISTORY_START

# How far before the previous run's mark the daily job re-reads. arXiv publishes in
# batches and a batch can still be growing while it is read; the overlap costs one
# more page and nothing else.
UPDATE_OVERLAP = timedelta(days=1)
# With no mark yet (a slice just added), the daily job reads this far back; older
# papers are the backfill's.
FIRST_RUN_LOOKBACK = timedelta(days=7)
# A normal day is one or two pages. Past this many papers something is wrong (arXiv
# re-dated its records, or the mark was lost), and stopping is cheaper than a wrong guess.
MAX_PAPERS_PER_DAILY_RUN = 5000
# arXiv finishes publishing a day's submissions later; a day this recent may be incomplete.
BACKFILL_LAG_DAYS = 2
# The weekly re-read: arXiv publishes some papers long after their submission, without
# moving their date of update, so the daily job never meets them (ADR 0003, #103).
REREAD_JOB = "reread"  # not "backfill": history_summary reads the outcome of that job
REREAD_DAYS = 90
REREAD_EVERY = timedelta(days=7)
# Until the extraction of a late paper is collected, by the next daily run, the processed
# history ends before that paper's date. The daily job does not run at weekends: from Tuesday
# to Thursday that takes one day, and Monday already has the weekend's papers to extract.
REREAD_WEEKDAYS = (1, 2, 3)  # date.weekday(): Tuesday, Wednesday, Thursday
# No new day is started past this; the day being read may still wait out what is left of the
# client's budget of 429 waits. The extraction step comes after, in the same 60 minutes.
REREAD_TIME_LIMIT_SECONDS = 1200.0
# An arbitrary constant: the key of the Postgres advisory lock shared by all the jobs.
COLLECTION_LOCK = 20251101


def _state(connection: psycopg.Connection, category: str) -> tuple[date | None, datetime | None]:
    connection.execute(
        "INSERT INTO collection_state (category) VALUES (%s) ON CONFLICT DO NOTHING", (category,)
    )
    return connection.execute(
        "SELECT backfilled_through, updated_through FROM collection_state WHERE category = %s",
        (category,),
    ).fetchone()


def _store_all(connection: psycopg.Connection, batch: list[Paper], counts: Counter) -> None:
    for paper in batch:
        if paper.first_version_date < HISTORY_START:
            counts["before_history"] += 1
        else:
            counts[papers.store(connection, paper)] += 1
        counts["received"] += 1


def collect_updates(
    connection: psycopg.Connection,
    client: ArxivClient,
    category: str,
    *,
    max_papers: int | None = None,
) -> Counter:
    """Stores every Paper of the slice that is new or has a new version since the last run."""
    _, updated_through = _state(connection, category)
    connection.commit()
    now = datetime.now(UTC)
    read_back_to = (updated_through or now - FIRST_RUN_LOOKBACK) - UPDATE_OVERLAP

    limit = MAX_PAPERS_PER_DAILY_RUN if max_papers is None else max_papers
    counts: Counter = Counter()
    batch: list[Paper] = []
    newest: datetime | None = None
    for paper in client.latest_updated(category):
        if paper.arxiv_updated_at < read_back_to:
            break
        newest = newest or paper.arxiv_updated_at
        batch.append(paper)
        if len(batch) > limit:
            raise RuntimeError(
                f"{category}: more than {limit} papers "
                f"updated since {read_back_to:%Y-%m-%d %H:%M}; refusing to continue. If "
                "the job was simply down for a long time, run it once with --max-papers"
            )
    # One transaction for the papers and the mark: a run that fails halfway must leave
    # the mark where it was, or the papers it did not store would never be read.
    _store_all(connection, batch, counts)
    if newest:
        connection.execute(
            "UPDATE collection_state SET updated_through = %s WHERE category = %s",
            (newest, category),
        )
    connection.commit()
    return counts


def backfill(
    connection: psycopg.Connection,
    client: ArxivClient,
    category: str,
    *,
    today: date | None = None,
) -> Counter:
    """Stores the slice's history day by day, from where the previous run stopped."""
    backfilled_through, _ = _state(connection, category)
    connection.commit()
    last_day = (today or datetime.now(UTC).date()) - timedelta(days=BACKFILL_LAG_DAYS)
    day = backfilled_through + timedelta(days=1) if backfilled_through else HISTORY_START

    counts: Counter = Counter()
    while day <= last_day:
        _store_all(connection, list(client.submitted_on(category, day)), counts)
        connection.execute(
            "UPDATE collection_state SET backfilled_through = %s WHERE category = %s",
            (day, category),
        )
        # Per day: a run cut short by the job's time limit keeps what it finished.
        connection.commit()
        counts["days"] += 1
        day += timedelta(days=1)
    return counts


def reread(
    connection: psycopg.Connection,
    client: ArxivClient,
    category: str,
    *,
    today: date | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> Counter:
    """Reads the last REREAD_DAYS days again by the date of submission and stores what is new.

    Moves neither mark of the slice: they belong to the backfill and the daily job. Goes from
    the newest day back: a run stopped by the time limit has no mark to resume from, and the
    days it leaves out are then the ones that earlier re-reads have already covered.
    """
    connection.commit()  # nothing stays open while the client waits for arXiv
    started = clock()
    day = (today or datetime.now(UTC).date()) - timedelta(days=BACKFILL_LAG_DAYS)
    first_day = max(HISTORY_START, day - timedelta(days=REREAD_DAYS - 1))

    counts: Counter = Counter()
    while day >= first_day:
        if clock() - started > REREAD_TIME_LIMIT_SECONDS:
            raise RuntimeError(
                f"{category}: stopped at {day}, after {counts['days']} days: no new day is"
                f" started past {REREAD_TIME_LIMIT_SECONDS:.0f} s"
            )
        _store_all(connection, list(client.submitted_on(category, day)), counts)
        connection.commit()  # per day, like the backfill
        counts["days"] += 1
        day -= timedelta(days=1)
    return counts


def reread_due(connection: psycopg.Connection, today: date) -> bool:
    """True on a day for the re-read, when the last one that succeeded is a week old."""
    (last,) = connection.execute(
        "SELECT max(started_at) FROM job_run WHERE job = %s AND status = 'succeeded'",
        (REREAD_JOB,),
    ).fetchone()
    # By date: by the hour, a run that started late would push the next one to the day after.
    old = last is None or today - last.astimezone(UTC).date() >= REREAD_EVERY
    return old and today.weekday() in REREAD_WEEKDAYS


def _take_collection_lock(connection: psycopg.Connection) -> bool:
    """True when this session now holds the lock shared by the collection jobs.

    arXiv allows one connection for everything this project runs, and the jobs lock the
    same rows in different orders. The lock is held by the session
    and goes when the connection closes (see database.require_direct for the pooler).
    """
    require_direct(connection)
    return connection.execute("SELECT pg_try_advisory_lock(%s)", (COLLECTION_LOCK,)).fetchone()[0]


def check(url: str | None = None) -> None:
    """Fails unless a collection job could start: the deploy runs this on a new image.

    It goes as far as a job does before its first request to arXiv, with the job's own
    connection, so a database address or a schema the jobs cannot work with stops the
    deploy instead of the next scheduled run. A lock held by a running job is not a
    failure: that job is the proof.
    """
    with connect(direct_url(url or database_url())) as connection:
        _take_collection_lock(connection)
        (schema,) = connection.execute("SELECT version_num FROM alembic_version").fetchone()
        if schema != migrate.head_revision():
            raise RuntimeError(
                f"the database is at schema {schema}, this code needs {migrate.head_revision()}"
            )
        # A job's first act is to write its row to the run log; a read-only role or a
        # full database would stop it there. Rolled back, so the log shows no such run.
        connection.execute("INSERT INTO job_run (job) VALUES ('check-jobs')")
        connection.rollback()


def _keep_session(connection: psycopg.Connection) -> None:
    """Keeps the job's session in use while arXiv makes it wait.

    Neon suspends the database after five idle minutes and closes the session, and a wait
    after a 429 can be longer. Reconnecting would not do: the collection lock belongs to
    this session. Nothing is uncommitted while the client reads, so the commit only ends
    the transaction the query opened.
    """
    connection.execute("SELECT 1")
    connection.commit()


def _run(job: str, work, url: str | None, client: ArxivClient | None) -> None:
    client = client or ArxivClient()
    # The steps of the daily job share a client, so its counter may not start at zero.
    requests_before = client.requests
    url = direct_url(url or database_url())
    with connect(url) as connection, record_run(connection, job) as details:
        if not _take_collection_lock(connection):
            raise RunSkipped("another collection job is running")
        client.on_wait = partial(_keep_session, connection)
        for category in CATEGORIES:
            try:
                details[category] = dict(work(connection, client, category))
            finally:
                details["requests"] = client.requests - requests_before


def run(
    url: str | None = None, client: ArxivClient | None = None, max_papers: int | None = None
) -> None:
    _run("collect", partial(collect_updates, max_papers=max_papers), url, client)


def run_coverage(
    first: date, last: date, url: str | None = None, client: ArxivClient | None = None
) -> int:
    """Prints which papers of the days first..last the database lacks (coverage.report).
    Not in the run log: it collects nothing. Returns the number of missing papers.

    Raises ValueError for days it would misreport: collection never stores the papers from
    before the history, and the latest days may not be collected yet."""
    latest = datetime.now(UTC).date() - timedelta(days=BACKFILL_LAG_DAYS)
    if not HISTORY_START <= first <= last <= latest:
        raise ValueError(f"the days must be in order, from {HISTORY_START} through {latest}")
    client = client or ArxivClient()
    with connect(direct_url(url or database_url())) as connection:
        if not _take_collection_lock(connection):
            raise RunSkipped("another collection job is running")
        connection.commit()
        client.on_wait = partial(_keep_session, connection)
        return sum(coverage.report(connection, client, c, first, last) for c in CATEGORIES)


def run_backfill(url: str | None = None, client: ArxivClient | None = None) -> None:
    _run("backfill", backfill, url, client)


def run_reread(url: str | None = None, client: ArxivClient | None = None) -> None:
    _run(REREAD_JOB, reread, url, client)


def run_reread_if_due(
    url: str | None = None, client: ArxivClient | None = None, *, today: date | None = None
) -> None:
    """The daily job's step. A day that is not due leaves no row in the run log, where it
    would hide how the last re-read ended."""
    url = direct_url(url or database_url())
    with connect(url) as connection:
        due = reread_due(connection, today or datetime.now(UTC).date())
    if due:
        run_reread(url, client)
