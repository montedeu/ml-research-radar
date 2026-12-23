"""Extraction runs over a sample of the history, and what they measured.

A pilot sends the same sample in two configurations and compares them; an interim run sends a
larger one to look at the trends before the whole history is paid for. A sample run is never
the current run: the service answers only from full runs (runs.py).
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

import psycopg

from research_radar import extraction
from research_radar.database import require_direct
from research_radar.extraction import ModelClient, RequestConfig
from research_radar.settings import EXTRACTION_BATCH_SIZE, EXTRACTION_CEILING_USD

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
            with connection.transaction():
                connection.execute("SELECT pg_advisory_unlock(%s)", (LOCK_KEY,))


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
            "SELECT r.id FROM extraction_run r"
            " WHERE r.note = %s AND r.model = %s AND r.prompt_hash = %s AND EXISTS ("
            "   SELECT 1 FROM extraction_batch b WHERE b.run_id = r.id"
            "      AND (b.status IN ('sending', 'submitted') OR b.status = 'collected' AND EXISTS ("
            "        SELECT 1 FROM extraction_batch_paper p WHERE p.batch_id = b.id"
            "           AND p.outcome IN ('extracted', 'invalid', 'stale'))))",
            (sample.note, model, extraction.config_hash(config, model)),
        ).fetchone()
        requests = extraction.requests_for(connection, ids)
        spent = extraction.spent_usd(connection)
    if earlier:
        raise ValueError(f"this sample was already sent with the same request, as run {earlier[0]}")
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
        cost = "not known yet" if actual is None else f"${actual:.4f}"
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
        "SELECT (SELECT count(*) FROM extraction_batch_paper p JOIN extraction_batch b"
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
    return "\n".join(lines)


_PAPER_ENTITIES = """
    SELECT x.arxiv_id,
           array(SELECT e.entity_type || ': ' || e.canonical_name FROM paper_entity e
                  WHERE e.run_id = x.run_id AND e.arxiv_id = x.arxiv_id ORDER BY 1)
      FROM paper_extraction x WHERE x.run_id = %s
"""


def compare(connection: psycopg.Connection, run_id: int, other_id: int, *, show: int = 0) -> str:
    """How far two runs agree on the papers both finished, and ``show`` papers they differ on."""
    ours, theirs = (
        {arxiv_id: set(found) for arxiv_id, found in connection.execute(_PAPER_ENTITIES, (run,))}
        for run in (run_id, other_id)
    )
    both = sorted(ours.keys() & theirs.keys())
    shared = sum(len(ours[i] & theirs[i]) for i in both)
    only_ours = sum(len(ours[i] - theirs[i]) for i in both)
    only_theirs = sum(len(theirs[i] - ours[i]) for i in both)
    lines = [
        f"Papers in both runs: {len(both)}. Entities in both answers: {shared};"
        f" only run {run_id}: {only_ours}; only run {other_id}: {only_theirs}."
    ]
    for arxiv_id in [i for i in both if ours[i] != theirs[i]][:show]:
        title, abstract = connection.execute(
            "SELECT title, abstract FROM paper WHERE arxiv_id = %s", (arxiv_id,)
        ).fetchone()
        lines += [
            f"--- {arxiv_id} {title}",
            abstract,
            f"both: {'; '.join(sorted(ours[arxiv_id] & theirs[arxiv_id]))}",
            f"only {run_id}: {'; '.join(sorted(ours[arxiv_id] - theirs[arxiv_id]))}",
            f"only {other_id}: {'; '.join(sorted(theirs[arxiv_id] - ours[arxiv_id]))}",
        ]
    return "\n".join(lines)
