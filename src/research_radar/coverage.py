"""Compares the stored papers with arXiv's own answer for past days (ADR 0003, #19).

The daily job reads arXiv by the date of update. A paper that gets the slice's category later,
without a new version, is seen only if arXiv moves that date. Asking for the same days by the
date of submission shows whether such papers are lost. Reads only: it stores nothing.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import date, timedelta

import psycopg

from research_radar.arxiv_api import ArxivClient, Paper


@dataclass
class DayCoverage:
    day: date
    in_arxiv: int
    stored: int
    missing: list[Paper] = field(default_factory=list)  # arXiv has them, the database does not
    extra: list[str] = field(default_factory=list)  # stored in the slice, not in arXiv's answer


def compare(
    connection: psycopg.Connection, client: ArxivClient, category: str, first: date, last: date
) -> Iterator[DayCoverage]:
    """One DayCoverage per day, first to last."""
    day = first
    while day <= last:
        # The query overlaps the next day by a minute (see submitted_on): that day has it too.
        found = {
            paper.arxiv_id: paper
            for paper in client.submitted_on(category, day)
            if paper.first_version_date == day
        }
        stored = {
            arxiv_id
            for (arxiv_id,) in connection.execute(
                "SELECT arxiv_id FROM paper JOIN paper_category USING (arxiv_id)"
                " WHERE category = %s AND first_version_date = %s",
                (category, day),
            )
        }
        # Nothing stays open while the client waits for arXiv.
        connection.commit()
        yield DayCoverage(
            day,
            in_arxiv=len(found),
            stored=len(stored),
            missing=[found[arxiv_id] for arxiv_id in sorted(found.keys() - stored)],
            extra=sorted(stored - found.keys()),
        )
        day += timedelta(days=1)


def report(
    connection: psycopg.Connection,
    client: ArxivClient,
    category: str,
    first: date,
    last: date,
    out: Callable[[str], None] = print,
) -> int:
    """Prints every day and every difference; returns the number of missing papers."""
    marks = connection.execute(
        "SELECT backfilled_through, updated_through FROM collection_state WHERE category = %s",
        (category,),
    ).fetchone() or (None, None)
    connection.commit()
    out(f"{category}: history read by day through {marks[0]}, updates read through {marks[1]}")
    in_arxiv = missing = extra = 0
    for found in compare(connection, client, category, first, last):
        in_arxiv += found.in_arxiv
        missing += len(found.missing)
        extra += len(found.extra)
        out(
            f"{found.day}: arXiv {found.in_arxiv}, stored {found.stored},"
            f" missing {len(found.missing)}, extra {len(found.extra)}"
        )
        for paper in found.missing:
            out(
                f"  missing {paper.arxiv_id}v{paper.version}, primary {paper.primary_category},"
                f" updated {paper.arxiv_updated_at:%Y-%m-%d %H:%M}"
            )
        if found.extra:
            out(f"  extra {', '.join(found.extra)}")
    out(f"Total: arXiv {in_arxiv}, missing {missing}, extra {extra}")
    return missing
