"""``radar``: the single entry point of the image; each Cloud Run resource runs one command."""

import argparse
import logging
import shlex
from datetime import date
from decimal import Decimal, InvalidOperation
from functools import cache
from pathlib import Path

from research_radar.frequencies import DEFAULT_CATEGORY, DEFAULT_EXAMPLES, DEFAULT_LIMIT

COMMANDS = {
    "migrate": "apply schema migrations up to the latest",
    "load-synonyms": "load the synonym dictionary file into the database, recording a version",
    "collect": "store the papers arXiv published or revised since the last run",
    "daily": "collect, once a week reread, then collect the sent batches and send new papers",
    "extract": "the extraction step of the daily job alone: no request to arXiv",
    "coverage": "compare the stored papers of past days with arXiv's answer; stores nothing",
    "backfill": "store the history of every slice, resuming where it stopped",
    "reread": "read the last 90 days again, for the papers arXiv published late",
    "check-jobs": "fail unless a collection job could start (no request to arXiv)",
    "frequencies": "write the shares of the top entities of an extraction run to a Markdown file",
    "full-run": "estimate and, with --confirm, send the whole history to extraction (paid)",
    "sample-run": "estimate and, with --confirm, send a sample of the history (paid)",
    "run-report": "print what an extraction run cost and returned, and compare it with another",
    "synonym-candidates": "print the abbreviation pairs of the abstracts, to approve by hand",
    "abandon-batch": "give up a batch stuck in 'sending' or 'submitted' (its cost stays spent)",
    "gold-sample": "print the file of the gold set to label by hand",
    "gold-build": "check the labelled file and write the gold set",
    "measure": "compare an extraction run with the gold set and log the measurement",
    "measurements": "print the latest 'before' and 'after' measurements of extraction quality",
    "serve-mcp": "serve the MCP server on $PORT",
    "serve-agent": "serve the agent on $PORT (every question is a paid model call)",
    "agent-eval": "ask the deployed agent the question set and grade it (paid with --confirm)",
}


def _positive(text: str) -> int:
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _usd(text: str) -> Decimal:
    try:
        return Decimal(text)
    except InvalidOperation as error:
        raise argparse.ArgumentTypeError("must be a number of dollars") from error


def _count(text: str) -> int:
    number = int(text)
    if number < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return number


def _abandon_batch(connection, extraction, batch_id: int, confirm: bool) -> None:
    row = connection.execute(
        "SELECT run_id, status, estimated_cost_usd, provider_batch_id,"
        " (SELECT count(*) FROM extraction_batch_paper WHERE batch_id = b.id)"
        " FROM extraction_batch b WHERE id = %s",
        (batch_id,),
    ).fetchone()
    if row is None:
        raise SystemExit(f"error: no extraction batch {batch_id}")
    run_id, status, estimate, provider_batch_id, papers = row
    print(f"Batch {batch_id} of run {run_id}: {status}, {papers} papers, estimated ${estimate}.")
    if status not in ("sending", "submitted"):
        raise SystemExit(f"error: only a sending or submitted batch can be abandoned, not {status}")
    print("The estimate stays in the spent total.")
    if status == "submitted":
        print(
            f"This batch did leave (provider batch id {provider_batch_id}). Giving it up means "
            "its results will not be collected and its papers will be sent again and paid for "
            "again. If it is still running at the provider, cancel it in the Anthropic console."
        )
    else:
        print(
            "Check the Anthropic console for a batch that was created: if this one did leave, "
            "its results will not be collected and its papers will be sent again and paid for "
            "twice."
        )
    if not confirm:
        print("Nothing was changed. Run again with --confirm to give it up.")
        return
    try:
        # Only the status that was just described: it may have changed since.
        extraction.abandon_batch(connection, batch_id, statuses=(status,))
    except (LookupError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error
    print(f"Abandoned batch {batch_id}: its {papers} papers are due again.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="radar")
    commands = parser.add_subparsers(dest="command", required=True)
    parsers = {name: commands.add_parser(name, help=summary) for name, summary in COMMANDS.items()}
    parsers["collect"].add_argument(
        "--max-papers",
        type=_positive,
        help="the limit on papers read in this run; raise it after the job was down for long",
    )
    parsers["coverage"].add_argument("--from", dest="first", type=date.fromisoformat, required=True)
    parsers["coverage"].add_argument(
        "--through", type=date.fromisoformat, required=True, help="the last day (UTC), included"
    )
    parsers["daily"].add_argument(
        "--max-papers",
        type=_positive,
        help="the limit on papers read by the collection step; raise it after the job was "
        "down for long",
    )
    for name in ("daily", "extract"):
        parsers[name].add_argument(
            "--max-extract-papers",
            type=_positive,
            help="the limit on papers sent to extraction in this run; raise it after a full run "
            "was switched to",
        )
    frequencies = parsers["frequencies"]
    frequencies.add_argument("--run", type=_positive, required=True, help="the extraction run id")
    frequencies.add_argument("--category", default=DEFAULT_CATEGORY, help="the slice")
    frequencies.add_argument("--limit", type=_positive, default=DEFAULT_LIMIT, help="rows")
    frequencies.add_argument(
        "--examples", type=_count, default=DEFAULT_EXAMPLES, help="example abstracts per row"
    )
    frequencies.add_argument(
        "--out", type=Path, required=True, help="the Markdown file to write, or - to print it"
    )
    sample = parsers["sample-run"]
    sample.add_argument("--papers", type=_positive, required=True, help="papers in the sample")
    sample.add_argument(
        "--seed", required=True, help="any text; the same one picks the same papers"
    )
    sample.add_argument(
        "--through",
        type=date.fromisoformat,
        required=True,  # a default that moves with the day would make a repeat a new sample
        help="the last paper date the sample may contain (YYYY-MM-DD)",
    )
    sample.add_argument("--reasoning", action="store_true", help="leave the model's reasoning on")
    sample.add_argument(
        "--confirm", action="store_true", help="send; without it only the estimate is shown"
    )
    run_report = parsers["run-report"]
    run_report.add_argument("--run", type=_positive, required=True, help="the extraction run id")
    run_report.add_argument("--against", type=_positive, help="another run to compare it with")
    run_report.add_argument(
        "--growth-on",
        type=date.fromisoformat,
        help="also print what rises and fades in the run on this day (YYYY-MM-DD)",
    )
    run_report.add_argument(
        "--min-mentions", type=_positive, help="with --growth-on: the threshold (20 by default)"
    )
    run_report.add_argument(
        "--show", type=_count, default=0, help="with --against: papers to print the difference of"
    )
    parsers["full-run"].add_argument(
        "--confirm", action="store_true", help="send; without it only the estimate is shown"
    )
    parsers["full-run"].add_argument(
        "--restart",
        action="store_true",
        help="with --confirm: start a new full run even if an unfinished one exists",
    )
    parsers["full-run"].add_argument(
        "--abandon-sending",
        action="store_true",
        help="with --confirm: give up the batches left in 'sending' (their cost stays in the "
        "spent total) and continue",
    )
    parsers["synonym-candidates"].add_argument(
        "--min-papers", type=_positive, default=10, help="leave out rarer pairs and conflicts"
    )
    abandon = parsers["abandon-batch"]
    abandon.add_argument("batch_id", type=_positive, help="the extraction batch id")
    abandon.add_argument(
        "--confirm", action="store_true", help="give the batch up; without it only describe it"
    )
    gold_sample = parsers["gold-sample"]
    gold_sample.add_argument("--seed", required=True, help="the same one picks the same papers")
    gold_sample.add_argument("--per-month", type=_positive, default=5, help="papers a month")
    gold_sample.add_argument(
        "--through", type=date.fromisoformat, required=True, help="the last paper date"
    )
    gold_sample.add_argument(
        "--pilot-run",
        type=_positive,
        action="append",
        required=True,
        help="a run whose papers must not be in the gold set; can be repeated",
    )
    gold_build = parsers["gold-build"]
    gold_build.add_argument("--labels", type=Path, required=True, help="the labelled file")
    gold_build.add_argument("--out", type=Path, required=True, help="the gold set, JSON Lines")
    measure = parsers["measure"]
    measure.add_argument("--run", type=_positive, required=True, help="the extraction run id")
    measure.add_argument("--gold", type=Path, required=True, help="the gold set, JSON Lines")
    measure.add_argument(
        "--label",
        choices=("before", "after"),
        required=True,
        help="the gold set before or after the corrections of its labels",
    )
    agent_eval = parsers["agent-eval"]
    agent_eval.add_argument("--url", required=True, help="the address of the deployed agent")
    agent_eval.add_argument(
        "--only", nargs="+", metavar="ID", help="ask these questions of the set only"
    )
    agent_eval.add_argument(
        "--repeats", type=_positive, default=3, help="times each question is asked, up to 5"
    )
    agent_eval.add_argument(
        "--max-usd",
        type=_usd,
        help="stop before the run's spend could pass this (default 4.50, at most 5)",
    )
    agent_eval.add_argument(
        "--as-of", type=date.fromisoformat, help="the date of calculation (default: yesterday)"
    )
    agent_eval.add_argument(
        "--out", type=Path, help="a new file for every answer with its tool calls, JSON Lines"
    )
    agent_eval.add_argument(
        "--confirm", action="store_true", help="ask; without it only the plan and price are shown"
    )
    args = parser.parse_args(argv)
    if args.command == "run-report" and args.min_mentions and not args.growth_on:
        parser.error("--min-mentions works only together with --growth-on")
    if args.command == "full-run":
        if (args.restart or args.abandon_sending) and not args.confirm:
            parser.error("--restart and --abandon-sending work only together with --confirm")
        if args.restart and args.abandon_sending:
            parser.error("--restart and --abandon-sending exclude each other")

    # Imported per command: a job does not pay for loading the web stack.
    if args.command == "migrate":
        from research_radar import migrate

        migrate.upgrade()
    elif args.command == "load-synonyms":
        from research_radar import database, synonyms

        # Connects like migrate and check-jobs, which run on the same job.
        with database.connect(database.direct_url(database.database_url())) as connection:
            try:
                count = synonyms.load_synonyms(connection)
            except ValueError as error:  # read_synonyms refused the file
                raise SystemExit(f"error: {error}") from error
        print(f"synonyms loaded: {count} entries")
    elif args.command == "collect":
        from research_radar import collect

        collect.run(max_papers=args.max_papers)
    elif args.command == "daily":
        from research_radar import collect, daily_extraction, extraction
        from research_radar.settings import EXTRACTION_DAILY_MAX_PAPERS

        # One client for both steps that read arXiv: its budget of 429 waits is per client,
        # and two of them would not leave the extraction enough of the task's 60 minutes.
        # Built by the first step that needs it, so a failure stays inside that step.
        arxiv = cache(collect.ArxivClient)
        # Each step has its own row in the run log and its own try: a failure of one must
        # not keep the other from running.
        failed = False
        steps = (
            lambda: collect.run(client=arxiv(), max_papers=args.max_papers),
            lambda: collect.run_reread_if_due(client=arxiv()),
            lambda: daily_extraction.run(
                client_factory=extraction.AnthropicModelClient,
                max_papers=args.max_extract_papers or EXTRACTION_DAILY_MAX_PAPERS,
            ),
        )
        for step in steps:
            try:
                step()
            except Exception:
                logging.exception("a step of the daily job failed")
                failed = True
        if failed:
            raise SystemExit(1)
    elif args.command == "extract":
        from research_radar import daily_extraction, extraction
        from research_radar.settings import EXTRACTION_DAILY_MAX_PAPERS

        daily_extraction.run(
            client_factory=extraction.AnthropicModelClient,
            max_papers=args.max_extract_papers or EXTRACTION_DAILY_MAX_PAPERS,
        )
    elif args.command == "check-jobs":
        from research_radar import collect

        collect.check()
    elif args.command == "coverage":
        from research_radar import collect
        from research_radar.job_log import RunSkipped

        try:
            collect.run_coverage(args.first, args.through)
        except (ValueError, RunSkipped) as error:
            raise SystemExit(f"error: {error}") from error
    elif args.command == "backfill":
        from research_radar import collect

        collect.run_backfill()
    elif args.command == "reread":
        from research_radar import collect

        collect.run_reread()
    elif args.command == "frequencies":
        from research_radar import database, frequencies

        with database.connect() as connection:
            table = frequencies.top_entities(
                connection,
                args.run,
                category=args.category,
                limit=args.limit,
                examples=args.examples,
            )
        if str(args.out) == "-":
            print(frequencies.render_table(table))
        else:
            frequencies.write_table(table, args.out)
    elif args.command == "full-run":
        from research_radar import database, extraction, full_run
        from research_radar.settings import EXTRACTION_MODEL

        # Counting tokens is free, so the estimate uses the real client even without
        # --confirm; sending and creating the run happen only with it, inside full_run.run.
        client = extraction.AnthropicModelClient()
        with database.connect(database.direct_url(database.database_url())) as connection:
            # The extraction steps refuse a connection with a transaction open.
            connection.autocommit = True
            try:
                plan = full_run.run(
                    connection,
                    client,
                    model=EXTRACTION_MODEL,
                    confirm=args.confirm,
                    restart=args.restart,
                    abandon_sending=args.abandon_sending,
                )
            except extraction.BudgetExceeded as error:
                raise SystemExit(f"error: {error}") from error
        if plan.refused:
            raise SystemExit(1)
    elif args.command == "sample-run":
        from research_radar import database, extraction, samples
        from research_radar.settings import EXTRACTION_MODEL

        with database.connect(database.direct_url(database.database_url())) as connection:
            # The extraction steps refuse a connection with a transaction open.
            connection.autocommit = True
            try:
                samples.send(
                    connection,
                    extraction.AnthropicModelClient(),
                    samples.Sample(args.papers, args.seed, args.through),
                    model=EXTRACTION_MODEL,
                    config=extraction.RequestConfig(reasoning=args.reasoning),
                    confirm=args.confirm,
                )
            except (
                extraction.BudgetExceeded,
                extraction.BatchRejected,
                extraction.AbstractsKeepChanging,
                ValueError,
            ) as error:
                raise SystemExit(f"error: {error}") from error
    elif args.command == "run-report":
        from research_radar import database, samples

        with database.connect() as connection:
            try:
                print(samples.report(connection, args.run))
                if args.growth_on:
                    print(
                        samples.growth_report(
                            connection,
                            args.run,
                            as_of=args.growth_on,
                            min_mentions=args.min_mentions or 20,
                        )
                    )
                if args.against:
                    print(samples.report(connection, args.against))
                    print(samples.compare(connection, args.run, args.against, show=args.show))
            except ValueError as error:
                raise SystemExit(f"error: {error}") from error
    elif args.command == "synonym-candidates":
        import tempfile

        from research_radar import database, synonym_candidates

        with database.connect() as connection:
            try:
                candidates = synonym_candidates.collect_candidates(connection)
            except ValueError as error:  # read_synonyms refused the dictionary file
                raise SystemExit(f"error: {error}") from error
        # Printed and not left on disk: the job in the cloud has none that lasts.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidates.csv"
            synonym_candidates.write_candidates_csv(candidates.at_least(args.min_papers), path)
            print(path.read_text(encoding="utf-8"))
            print("conflicts")
            print(path.with_suffix(".conflicts.csv").read_text(encoding="utf-8"))
    elif args.command == "abandon-batch":
        from research_radar import database, extraction

        with database.connect(database.direct_url(database.database_url())) as connection:
            # The extraction steps refuse a connection with a transaction open.
            connection.autocommit = True
            _abandon_batch(connection, extraction, args.batch_id, args.confirm)
    elif args.command == "gold-sample":
        from research_radar import database, gold

        with database.connect() as connection:
            try:
                papers = gold.pick(
                    connection,
                    seed=args.seed,
                    per_month=args.per_month,
                    through=args.through,
                    pilot_runs=args.pilot_run,
                )
            except ValueError as error:
                raise SystemExit(f"error: {error}") from error
        pilots = " ".join(f"--pilot-run {run}" for run in args.pilot_run)
        print(
            gold.render(
                papers,
                f"radar gold-sample --seed {shlex.quote(args.seed)} --per-month {args.per_month}"
                f" --through {args.through} {pilots}",
            )
        )
    elif args.command == "gold-build":
        from research_radar import gold

        if args.out.resolve() == args.labels.resolve():
            raise SystemExit("error: --out is the labelled file itself")
        try:
            # Some Windows editors put a byte order mark at the start.
            labelled = gold.parse(args.labels.read_text(encoding="utf-8-sig"))
            args.out.write_text(gold.as_jsonl(labelled), encoding="utf-8")
        except (OSError, ValueError) as error:
            raise SystemExit(f"error: {error}") from error
        print(f"{len(labelled)} papers, {sum(len(p.mentions) for p in labelled)} mentions")
    elif args.command == "measure":
        import hashlib

        from research_radar import database, quality

        try:
            # Read once: the hash in the log is of the bytes that were parsed.
            raw = args.gold.read_bytes()
            gold = quality.parse_gold(raw, args.gold.name)
        except (OSError, ValueError) as error:
            raise SystemExit(f"error: {error}") from error
        with database.connect() as connection:
            try:
                result = quality.measure(
                    connection,
                    args.run,
                    gold,
                    gold_sha256=hashlib.sha256(raw).hexdigest(),
                    label=args.label,
                )
            except ValueError as error:
                raise SystemExit(f"error: {error}") from error
        print(f"measurement logged ({result.label}, run {result.run_id})")
        print(quality.format_measurement(result))
    elif args.command == "measurements":
        from research_radar import database, quality

        with database.connect() as connection:
            print(quality.report(connection))
    elif args.command == "serve-mcp":
        from research_radar import mcp_server

        mcp_server.serve()
    elif args.command == "serve-agent":
        from research_radar import agent_server

        agent_server.serve()
    elif args.command == "agent-eval":
        from research_radar import agent_eval

        try:
            passed = agent_eval.run(
                args.url,
                only=args.only,
                repeats=args.repeats,
                max_usd=args.max_usd if args.max_usd is not None else agent_eval.DEFAULT_MAX_USD,
                confirm=args.confirm,
                as_of=args.as_of,
                out=args.out,
            )
        except agent_eval.EvalError as error:
            raise SystemExit(f"error: {error}") from error
        if not passed:
            raise SystemExit(1)
