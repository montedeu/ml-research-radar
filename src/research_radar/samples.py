"""Extraction runs over a sample of the history, and what they measured.

A pilot sends the same sample in two configurations and compares them; an interim run sends a
larger one to look at the trends before the whole history is paid for. A sample run is never
the current run: the service answers only from full runs (runs.py).
"""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

import psycopg

from research_radar import extraction, growth
from research_radar.database import require_direct
from research_radar.extraction import ModelClient, RequestConfig
from research_radar.named_in import is_named_in
from research_radar.settings import CATEGORIES, EXTRACTION_BATCH_SIZE, EXTRACTION_CEILING_USD

log = logging.getLogger(__name__)

# The key of the session lock that keeps two sample commands from sending the same sample.
LOCK_KEY = 20251103

# Papers of a month are ordered by a hash of the seed and their id, not drawn by a random
# generator: a paper collected later takes its own place and leaves the others' order as it
# was. Taking the first of every month, then the second, keeps the months even.
_PICK = (
    """
    WITH ranked AS (
        SELECT p.arxiv_id, to_char(p.first_version_date, 'YYYY-MM') AS month,
               row_number() OVER (
                   PARTITION BY to_char(p.first_version_date, 'YYYY-MM')
                   ORDER BY md5(%(seed)s || ':' || p.arxiv_id), p.arxiv_id COLLATE "C"
               ) AS place
          FROM paper p JOIN ("""
    + extraction.SCOPE_SQL
    + """) s USING (arxiv_id)
         WHERE p.first_version_date <= %(through)s
    )
    SELECT arxiv_id FROM ranked
     ORDER BY place, md5(%(seed)s || ':' || month), month
     LIMIT %(papers)s
"""
)


# A batch of a run with the same request that was, or still may be, paid for, and that is this
# sample: picked by the same parameters, or by others that came to the same papers.
_ALREADY_SENT = """
    SELECT r.id, b.id, b.status
      FROM extraction_run r JOIN extraction_batch b ON b.run_id = r.id
     WHERE r.model = %(model)s AND r.prompt_hash = %(hash)s
       AND (b.status IN ('sending', 'submitted')
            OR b.status = 'collected' AND EXISTS (
                SELECT 1 FROM extraction_batch_paper p
                 WHERE p.batch_id = b.id AND p.outcome IN ('extracted', 'invalid', 'stale')))
       AND (r.note = %(note)s
            OR %(ids)s::text[] = (
                SELECT array_agg(p.arxiv_id ORDER BY p.arxiv_id COLLATE "C")
                  FROM extraction_batch_paper p WHERE p.batch_id = b.id))
     ORDER BY b.id LIMIT 1
"""


@dataclass(frozen=True)
class Sample:
    """What a sample is picked by; the run stores it, so the sample can be picked again."""

    papers: int
    seed: str
    through: date  # the last paper date it may contain

    @property
    def note(self) -> str:
        return json.dumps(
            {"sample": self.papers, "seed": self.seed, "through": self.through.isoformat()}
        )


def pick(connection: psycopg.Connection, sample: Sample) -> list[str]:
    """The sample's papers, as evenly by month of the paper date as the months allow."""
    rows = connection.execute(
        _PICK,
        {
            **extraction.SCOPE_PARAMS,
            "seed": sample.seed,
            "through": sample.through,
            "papers": sample.papers,
        },
    )
    return [arxiv_id for (arxiv_id,) in rows]


def send(
    connection: psycopg.Connection,
    client: ModelClient,
    sample: Sample,
    *,
    model: str,
    config: RequestConfig,
    confirm: bool = False,
    ceiling_usd: Decimal = EXTRACTION_CEILING_USD,
    out: Callable[[str], None] = print,
) -> int | None:
    """Prints the estimate and, with ``confirm``, sends the sample as a new run; its id.

    The same sample with the same request is sent once: a repeated command would pay for it
    again. It can be sent again if no answer was paid for (every request was refused, expired
    or canceled) or a person gave the batch up with abandon-batch. The connection must be a
    direct one with no transaction open.
    """
    if sample.papers > EXTRACTION_BATCH_SIZE:
        raise ValueError(f"a sample is one batch, at most {EXTRACTION_BATCH_SIZE} papers")
    extraction.require_idle(connection)
    require_direct(connection)
    with connection.transaction():
        (locked,) = connection.execute("SELECT pg_try_advisory_lock(%s)", (LOCK_KEY,)).fetchone()
    if not locked:
        raise ValueError("another sample-run is at work")
    try:
        return _send(
            connection,
            client,
            sample,
            model=model,
            config=config,
            confirm=confirm,
            ceiling_usd=ceiling_usd,
            out=out,
        )
    finally:
        if not connection.closed:
            try:
                with connection.transaction():
                    connection.execute("SELECT pg_advisory_unlock(%s)", (LOCK_KEY,))
            except psycopg.Error:
                # The lock goes with the session; the error on its way out matters more.
                log.warning("could not release the sample-run lock", exc_info=True)


def _send(
    connection: psycopg.Connection,
    client: ModelClient,
    sample: Sample,
    *,
    model: str,
    config: RequestConfig,
    confirm: bool,
    ceiling_usd: Decimal,
    out: Callable[[str], None],
) -> int | None:
    with connection.transaction():
        ids = pick(connection, sample)
        earlier = connection.execute(
            _ALREADY_SENT,
            {
                "note": sample.note,
                "model": model,
                "hash": extraction.config_hash(config, model),
                "ids": sorted(ids),
            },
        ).fetchone()
        requests = extraction.requests_for(connection, ids)
        spent = extraction.spent_usd(connection)
    if earlier:
        run_id, batch_id, status = earlier
        raise ValueError(
            f"this sample was already sent with the same request, as run {run_id}"
            f" (batch {batch_id} is {status})"
        )
    if not ids:
        raise ValueError("there are no papers to pick from")
    estimate = extraction.estimate_usd(
        model,
        client.count_tokens(requests, model=model, config=config),
        len(ids) * config.max_output_tokens,
    )
    out(
        f"Sample {sample.note}: {len(ids)} papers, reasoning {'on' if config.reasoning else 'off'}."
    )
    out(f"Costs at most ${estimate:.4f}; spent so far ${spent:.4f}; ceiling ${ceiling_usd}.")
    if spent + estimate > ceiling_usd:
        # Checked before the run exists; submit checks again under its lock.
        raise extraction.BudgetExceeded(f"${estimate:.4f} more does not fit under ${ceiling_usd}")
    if not confirm:
        out("Nothing was sent; run again with --confirm to send it.")
        return None
    run_id = extraction.start_run(connection, model=model, config=config, note=sample.note)
    batch_id = extraction.submit(connection, client, run_id, ids, ceiling_usd=ceiling_usd)
    out(f"Sent as run {run_id}, batch {batch_id}.")
    return run_id


_NO_COST = {
    "rejected": "nothing: the API refused it",
    "abandoned": "never known: given up, counted at the estimate",
}


def report(connection: psycopg.Connection, run_id: int) -> str:
    """What the run cost and returned, and what the whole history would cost at that price."""
    run = connection.execute(
        "SELECT model, request_config, note FROM extraction_run WHERE id = %s", (run_id,)
    ).fetchone()
    if run is None:
        raise ValueError(f"no extraction run {run_id}")
    model, config, note = run
    lines = [f"Run {run_id}: {model}, {json.dumps(config)}, {note or 'no note'}"]
    statuses = connection.execute(
        "SELECT status, count(*), sum(estimated_cost_usd), sum(actual_cost_usd)"
        " FROM extraction_batch WHERE run_id = %s GROUP BY status ORDER BY status",
        (run_id,),
    ).fetchall()
    for status, batches, estimated, actual in statuses:
        cost = _NO_COST.get(status, "not known yet") if actual is None else f"${actual:.4f}"
        lines.append(f"Batches {status}: {batches}, estimated ${estimated:.4f}, cost {cost}")
    outcomes = connection.execute(
        "SELECT coalesce(p.outcome, 'waiting'), count(*)"
        " FROM extraction_batch_paper p JOIN extraction_batch b ON b.id = p.batch_id"
        " WHERE b.run_id = %s GROUP BY 1 ORDER BY 1",
        (run_id,),
    ).fetchall()
    lines.append("Answers: " + (", ".join(f"{name} {count}" for name, count in outcomes) or "none"))
    # Only answered requests are billed; errored, expired and canceled ones cost nothing.
    billed, cost = connection.execute(
        "SELECT (SELECT count(DISTINCT p.arxiv_id)"
        "          FROM extraction_batch_paper p JOIN extraction_batch b"
        "          ON b.id = p.batch_id WHERE b.run_id = %(run)s AND b.status = 'collected'"
        "         AND p.outcome IN ('extracted', 'invalid', 'stale')),"
        " (SELECT sum(actual_cost_usd) FROM extraction_batch"
        "   WHERE run_id = %(run)s AND status = 'collected')",
        {"run": run_id},
    ).fetchone()
    if billed:
        (scope,) = connection.execute(
            "SELECT count(*) FROM (" + extraction.SCOPE_SQL + ") s", extraction.SCOPE_PARAMS
        ).fetchone()
        lines.append(
            f"Price of an answered paper ${cost / billed:.6f};"
            f" the whole history of {scope} papers ${cost / billed * scope:.2f}"
        )
    done, avg_in, avg_out, p99_out, max_out = connection.execute(
        "SELECT count(*), avg(input_tokens), avg(output_tokens),"
        " percentile_cont(0.99) WITHIN GROUP (ORDER BY output_tokens), max(output_tokens)"
        " FROM paper_extraction WHERE run_id = %s",
        (run_id,),
    ).fetchone()
    if not done:
        return "\n".join(lines)
    lines.append(
        f"Tokens per usable answer (a cut-off one is 'invalid', not here):"
        f" input {avg_in:.0f}, output {avg_out:.0f} on average;"
        f" output 99th percentile {p99_out:.0f}, most {max_out}"
    )
    types = connection.execute(
        "SELECT entity_type, count(*) FROM paper_entity WHERE run_id = %s GROUP BY 1 ORDER BY 1",
        (run_id,),
    ).fetchall()
    lines.append(
        "Mentions per paper: "
        + ", ".join(f"{entity_type} {count / done:.2f}" for entity_type, count in types)
    )
    made_up = [
        f"{arxiv_id}: {spelling}"
        for arxiv_id, spelling, text in connection.execute(
            "SELECT m.arxiv_id, m.spelling, p.title || E'\\n' || p.abstract FROM mention m"
            " JOIN paper_extraction x USING (run_id, arxiv_id)"
            # Only where the text is still the one that was sent, as _store_batch tells it.
            " JOIN paper p ON p.arxiv_id = m.arxiv_id AND p.abstract_hash = x.abstract_hash"
            " WHERE m.run_id = %s AND p.updated_at <= ("
            "   SELECT max(b.submitted_at) FROM extraction_batch b"
            "     JOIN extraction_batch_paper bp ON bp.batch_id = b.id"
            "    WHERE b.run_id = m.run_id AND bp.arxiv_id = m.arxiv_id"
            "      AND bp.outcome = 'extracted')"
            " ORDER BY 1, 2",
            (run_id,),
        )
        if not is_named_in(spelling, text)
    ]
    lines.append(f"Stored spellings that are not in the paper's text: {len(made_up)}")
    lines += made_up[:50]
    return "\n".join(lines)


def growth_report(
    connection: psycopg.Connection, run_id: int, *, as_of: date, min_mentions: int, limit: int = 40
) -> str:
    """What the growth query says about the run, to look at before the whole history is paid
    for. A sample has fewer papers than the history, so the threshold is given."""
    last, previous = connection.execute(
        "SELECT count(*) FILTER (WHERE age < %(days)s), count(*) FILTER (WHERE age >= %(days)s)"
        "  FROM (SELECT %(as_of)s::date - p.first_version_date AS age"
        "          FROM paper_extraction x JOIN paper p USING (arxiv_id)"
        "          JOIN paper_category c ON c.arxiv_id = p.arxiv_id AND c.category = %(category)s"
        "         WHERE x.run_id = %(run)s) papers"
        " WHERE age >= 0 AND age < 2 * %(days)s",
        {
            "run": run_id,
            "as_of": as_of,
            "days": growth.DEFAULT_WINDOW_DAYS,
            "category": CATEGORIES[0],
        },
    ).fetchone()
    if not last or not previous:
        # The growth query divides by both.
        raise ValueError(
            f"the run has {previous} and {last} papers in the two windows ending on {as_of};"
            " both need some"
        )
    lines = []
    rows = growth.entity_growth(
        connection,
        run_id=run_id,
        category=CATEGORIES[0],
        as_of=as_of,
        min_mentions=min_mentions,
        new_max_previous=min(growth.DEFAULT_NEW_MAX_PREVIOUS, max(1, min_mentions // 4)),
    )
    for kind in ("rising", "new", "fading"):
        found = [row for row in rows if row.kind == kind]
        lines.append(f"{kind}: {len(found)}")
        lines += [
            f"  {row.canonical_name} ({row.entity_type}):"
            f" {row.mentions_previous}/{row.papers_previous}"
            f" -> {row.mentions_last}/{row.papers_last}"
            + ("" if row.ratio is None else f", ratio {row.ratio:.2f}")
            for row in found[:limit]
        ]
    return "\n".join(lines)


_PAPER_ENTITIES = """
    SELECT x.arxiv_id, x.abstract_hash,
           array(SELECT e.entity_type || ': ' || e.canonical_name FROM paper_entity e
                  WHERE e.run_id = x.run_id AND e.arxiv_id = x.arxiv_id ORDER BY 1)
      FROM paper_extraction x WHERE x.run_id = %s
"""


def compare(connection: psycopg.Connection, run_id: int, other_id: int, *, show: int = 0) -> str:
    """How far two runs agree on the papers both finished, and ``show`` papers they differ on."""
    ours, theirs = (
        {
            (arxiv_id, abstract): set(found)
            for arxiv_id, abstract, found in connection.execute(_PAPER_ENTITIES, (run,))
        }
        for run in (run_id, other_id)
    )
    # A paper whose abstract changed between the runs was read as two texts: not compared.
    both = sorted(ours.keys() & theirs.keys())
    shared = sum(len(ours[i] & theirs[i]) for i in both)
    only_ours = sum(len(ours[i] - theirs[i]) for i in both)
    only_theirs = sum(len(theirs[i] - ours[i]) for i in both)
    lines = [
        f"Papers both runs read with the same abstract: {len(both)}."
        f" Entities in both answers: {shared};"
        f" only run {run_id}: {only_ours}; only run {other_id}: {only_theirs}."
    ]
    for paper in [i for i in both if ours[i] != theirs[i]][:show]:
        title, abstract = connection.execute(
            "SELECT title, abstract FROM paper WHERE arxiv_id = %s", (paper[0],)
        ).fetchone()
        lines += [
            f"--- {paper[0]} {title}",
            abstract,
            f"both: {'; '.join(sorted(ours[paper] & theirs[paper]))}",
            f"only {run_id}: {'; '.join(sorted(ours[paper] - theirs[paper]))}",
            f"only {other_id}: {'; '.join(sorted(theirs[paper] - ours[paper]))}",
        ]
    return "\n".join(lines)
