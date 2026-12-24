"""The comparison of the stored papers with arXiv's answer for past days."""

from datetime import UTC, date, datetime, timedelta

import psycopg
import pytest

from research_radar import cli, collect, papers
from research_radar.arxiv_api import Paper
from research_radar.job_log import RunSkipped
from research_radar.settings import HISTORY_START

DAY = date(2026, 12, 1)


def paper(arxiv_id, first=DAY, categories=("cs.CL",)):
    return Paper(
        arxiv_id=arxiv_id,
        version=1,
        title="A title",
        abstract="An abstract.",
        authors=["A. Author"],
        primary_category=categories[0],
        categories=list(categories),
        first_version_date=first,
        arxiv_updated_at=datetime(first.year, first.month, first.day, 9, 30, tzinfo=UTC),
    )


@pytest.fixture
def stored_and_missing(database_url, fake_arxiv):
    """Stored: 1, 2 and 3; arXiv no longer lists 3 in cs.CL, and lists 4, added there later."""
    with psycopg.connect(database_url) as connection:
        for arxiv_id in ("1", "3"):
            papers.store(connection, paper(arxiv_id))
        papers.store(connection, paper("2", first=date(2026, 12, 2)))
    fake_arxiv.papers = [
        paper("1"),
        paper("2", first=date(2026, 12, 2)),
        paper("3", categories=["cs.CV"]),
        paper("4", categories=["cs.LG", "cs.CL"]),
    ]
    return fake_arxiv


def test_missing_and_extra_papers_are_named_day_by_day(database_url, stored_and_missing, capsys):
    missing = collect.run_coverage(DAY, date(2026, 12, 2), database_url, stored_and_missing)

    assert missing == 1
    assert capsys.readouterr().out.splitlines()[1:] == [
        "2026-12-01: arXiv 2, stored 2, missing 1, extra 1",
        "  missing 4v1, primary cs.LG, updated 2026-12-01 09:30",
        "  extra 3",
        "2026-12-02: arXiv 1, stored 1, missing 0, extra 0",
        "Total: arXiv 3, missing 1, extra 1",
    ]
    assert stored_and_missing.days_asked == [DAY, date(2026, 12, 2)]


def test_paper_of_the_next_days_first_minute_is_counted_once(database_url, fake_arxiv, capsys):
    # The query for a day ends at midnight of the next one, both included.
    fake_arxiv.submitted_on = lambda category, day: iter([paper("9", first=date(2026, 12, 2))])

    assert collect.run_coverage(DAY, date(2026, 12, 2), database_url, fake_arxiv) == 1
    assert "2026-12-01: arXiv 0, stored 0" in capsys.readouterr().out


def test_nothing_is_stored_or_logged(database_url, stored_and_missing):
    collect.run_coverage(DAY, DAY, database_url, stored_and_missing)

    with psycopg.connect(database_url) as connection:
        assert connection.execute("SELECT count(*) FROM paper").fetchone() == (3,)
        assert connection.execute("SELECT count(*) FROM job_run").fetchone() == (0,)


def test_does_not_read_arxiv_while_a_collection_runs(database_url, fake_arxiv):
    with psycopg.connect(database_url) as other:
        other.execute("SELECT pg_advisory_lock(%s)", (collect.COLLECTION_LOCK,))
        with pytest.raises(RunSkipped):
            collect.run_coverage(DAY, DAY, database_url, fake_arxiv)
    assert fake_arxiv.requests == 0


@pytest.mark.parametrize(
    ("first", "last"),
    [
        (date(2026, 12, 2), DAY),
        (HISTORY_START - timedelta(days=1), DAY),
        (DAY, datetime.now(UTC).date()),
    ],
)
def test_days_it_would_misreport_are_refused(database_url, fake_arxiv, first, last):
    with pytest.raises(ValueError, match="the days must be in order, from 2025-11-01 through"):
        collect.run_coverage(first, last, database_url, fake_arxiv)
    assert fake_arxiv.requests == 0


def test_command_says_in_one_line_why_it_did_not_run(database_url, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", database_url)

    with pytest.raises(SystemExit, match="error: the days must be in order"):
        cli.main(["coverage", "--from", "2026-12-02", "--through", "2026-12-01"])
    with psycopg.connect(database_url) as other:
        other.execute("SELECT pg_advisory_lock(%s)", (collect.COLLECTION_LOCK,))
        with pytest.raises(SystemExit, match="error: another collection job is running"):
            cli.main(["coverage", "--from", "2026-12-01", "--through", "2026-12-01"])
