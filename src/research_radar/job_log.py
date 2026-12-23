"""The job run log: one row per run of a scheduled job, with how it ended."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any

import psycopg
from psycopg.conninfo import make_conninfo
from psycopg.rows import class_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel

from research_radar.database import connect

log = logging.getLogger(__name__)


class JobRun(BaseModel):
    job: str
    started_at: datetime
    finished_at: datetime | None
    status: str
    details: dict[str, Any]


def error_summary(error: BaseException) -> str:
    """The error type, and the SQLSTATE of a database error: nothing a message could carry.

    psycopg messages can name the database host and user, so this is all that goes where
    the developer's log is not the only reader.
    """
    sqlstate = error.sqlstate if isinstance(error, psycopg.Error) else None
    name = type(error).__name__
    return f"{name} (SQLSTATE {sqlstate})" if sqlstate else name


class RunSkipped(Exception):
    """Raised inside ``record_run`` when the job has nothing to do and nothing is wrong."""


@contextmanager
def record_run(connection: psycopg.Connection, job: str) -> Iterator[dict[str, Any]]:
    """Logs a run of ``job``; the caller fills the yielded dict with what the run did.

    The row is committed as 'running' before the work starts, so a run killed by the
    platform (timeout, out of memory) still leaves a trace. A failure is logged even when
    the connection itself is what failed, and the caller always gets the original error.
    """
    # Read while the connection is alive; info.dsn leaves the password out.
    dsn = make_conninfo(connection.info.dsn, password=connection.info.password or None)
    run_id = connection.execute(
        "INSERT INTO job_run (job) VALUES (%s) RETURNING id", (job,)
    ).fetchone()[0]
    connection.commit()
    details: dict[str, Any] = {}
    try:
        yield details
        # Inside the try: if the connection is gone by now, the work since the last commit
        # is lost with it, and the run did not succeed.
        _finish(connection, run_id, "succeeded", details)
    except RunSkipped as reason:
        # Logged apart from failures and not re-raised: the job exits cleanly, and a
        # reader of the log is not sent looking for a fault.
        details["skipped"] = str(reason)
        _finish_unfinished(connection, dsn, run_id, "skipped", details)
    except BaseException as error:
        details["error"] = f"{type(error).__name__}: {error}"
        try:
            _finish_unfinished(connection, dsn, run_id, "failed", details)
        except psycopg.Error:
            log.exception("the failed run %s of %s could not be logged", run_id, job)
        raise


def _finish_unfinished(
    connection: psycopg.Connection, dsn: str, run_id: int, status: str, details: dict
) -> None:
    """Drops the work not committed and logs how the run ended, on a new connection if need be."""
    try:
        connection.rollback()
        _finish(connection, run_id, status, details)
    except psycopg.Error:
        if not connection.closed:
            raise
        # The database closed the session under the job; the row can still be written
        # through a new one.
        with connect(dsn) as fresh:
            _finish(fresh, run_id, status, details)


def _finish(connection: psycopg.Connection, run_id: int, status: str, details: dict) -> None:
    connection.execute(
        "UPDATE job_run SET status = %s, finished_at = now(), details = %s WHERE id = %s",
        (status, Jsonb(details), run_id),
    )
    connection.commit()


def latest_runs(connection: psycopg.Connection) -> list[JobRun]:
    """The most recent run of each job."""
    with connection.cursor(row_factory=class_row(JobRun)) as cursor:
        return cursor.execute(
            """
            SELECT DISTINCT ON (job) job, started_at, finished_at, status, details
            FROM job_run
            ORDER BY job, started_at DESC
            """
        ).fetchall()
