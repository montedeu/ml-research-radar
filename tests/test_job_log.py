import psycopg
import pytest

from research_radar import collect, job_log
from research_radar.job_log import RunSkipped, latest_runs, record_run


def test_successful_run_is_logged_with_its_details(database_url):
    with psycopg.connect(database_url) as connection:
        with record_run(connection, "collect") as details:
            details["papers_received"] = 3
        (run,) = latest_runs(connection)
    assert (run.job, run.status, run.details) == ("collect", "succeeded", {"papers_received": 3})
    assert run.finished_at >= run.started_at


def test_failed_run_is_logged_and_the_error_propagates(database_url):
    with psycopg.connect(database_url) as connection:
        with pytest.raises(RuntimeError), record_run(connection, "collect"):
            raise RuntimeError("arXiv is down")
        (run,) = latest_runs(connection)
    assert run.status == "failed"
    assert run.details["error"] == "RuntimeError: arXiv is down"


def _kill_session(database_url, connection):
    """What Neon does to an idle session when it suspends the database."""
    with psycopg.connect(database_url, autocommit=True) as admin:
        admin.execute("SELECT pg_terminate_backend(%s, 5000)", (connection.info.backend_pid,))


def test_failure_is_logged_when_the_connection_is_lost(database_url):
    with (
        psycopg.connect(database_url) as connection,
        pytest.raises(RuntimeError, match="arXiv is down"),
        record_run(connection, "collect"),
    ):
        _kill_session(database_url, connection)
        raise RuntimeError("arXiv is down")
    with psycopg.connect(database_url) as connection:
        (run,) = latest_runs(connection)
    assert (run.status, run.details["error"]) == ("failed", "RuntimeError: arXiv is down")
    assert run.finished_at is not None


def test_skipped_run_is_logged_when_the_connection_is_lost(database_url):
    with psycopg.connect(database_url) as connection, record_run(connection, "extract"):
        _kill_session(database_url, connection)
        raise RunSkipped("no key")
    with psycopg.connect(database_url) as connection:
        (run,) = latest_runs(connection)
    assert (run.status, run.details) == ("skipped", {"skipped": "no key"})


def test_run_whose_connection_is_lost_at_the_end_is_failed_not_running(database_url):
    with (
        psycopg.connect(database_url) as connection,
        pytest.raises(psycopg.OperationalError),
        record_run(connection, "collect"),
    ):
        _kill_session(database_url, connection)
    with psycopg.connect(database_url) as connection:
        (run,) = latest_runs(connection)
    assert run.status == "failed"


def test_original_error_propagates_when_the_log_cannot_be_written(database_url, monkeypatch):
    def refuse(url):
        raise psycopg.OperationalError("the database is down")

    monkeypatch.setattr(job_log, "connect", refuse)
    with (
        psycopg.connect(database_url) as connection,
        pytest.raises(RuntimeError, match="arXiv is down"),
        record_run(connection, "collect"),
    ):
        _kill_session(database_url, connection)
        raise RuntimeError("arXiv is down")


def test_run_is_visible_as_running_before_it_finishes(database_url):
    with psycopg.connect(database_url) as connection, record_run(connection, "collect"):
        with psycopg.connect(database_url) as observer:
            (run,) = latest_runs(observer)
        assert (run.status, run.finished_at) == ("running", None)


def test_latest_runs_returns_one_row_per_job(database_url):
    with psycopg.connect(database_url) as connection:
        for job in ("collect", "collect", "extract"):
            with record_run(connection, job):
                pass
        runs = latest_runs(connection)
    assert sorted(run.job for run in runs) == ["collect", "extract"]


def test_collect_job_leaves_a_succeeded_run(database_url, fake_arxiv):
    collect.run(database_url, fake_arxiv)
    with psycopg.connect(database_url) as connection:
        (run,) = latest_runs(connection)
    assert (run.job, run.status) == ("collect", "succeeded")
