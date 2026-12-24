"""Sample runs: what is picked, what is sent once, and what the report says it cost."""

import re
from datetime import date

import psycopg
import pytest
from fakes import FakeModel

from research_radar import cli, extraction, runs, samples
from research_radar.extraction import ExtractionResult, RequestConfig
from research_radar.mentions import PaperMentions
from research_radar.samples import Sample
from research_radar.settings import EXTRACTION_MODEL

THROUGH = date(2026, 3, 31)
MONTHS = ("2025-12", "2026-01", "2026-02", "2026-03")


@pytest.fixture
def connection(database_url):
    with psycopg.connect(database_url, autocommit=True) as connection:
        yield connection


def add_paper(connection, arxiv_id, day, category="cs.CL"):
    connection.execute(
        "INSERT INTO paper (arxiv_id, version, title, abstract, abstract_hash, authors,"
        " primary_category, first_version_date, arxiv_updated_at)"
        " VALUES (%s, 1, 'LoRA for BERT', 'We test LoRA on parsing.', 'h', '[]', %s, %s, %s)",
        (arxiv_id, category, day, day),
    )
    connection.execute("INSERT INTO paper_category VALUES (%s, %s)", (arxiv_id, category))


@pytest.fixture
def history(connection):
    """Four months of ten, twenty, thirty and forty papers."""
    for index, month in enumerate(MONTHS):
        for number in range(10 * (index + 1)):
            day = f"{month}-{number % 28 + 1:02d}"
            add_paper(connection, f"{month[2:4]}{month[5:]}.{number:05d}", day)
    return connection


def months_of(ids):
    return [sum(i.startswith(f"{m[2:4]}{m[5:]}.") for i in ids) for m in MONTHS]


def send(connection, model, *, papers=8, seed="pilot", reasoning=True, confirm=True, **options):
    return samples.send(
        connection,
        model,
        Sample(papers, seed, THROUGH),
        model=EXTRACTION_MODEL,
        config=RequestConfig(reasoning=reasoning),
        confirm=confirm,
        **options,
    )


def answer(arxiv_id, *mentions, tokens=(1000, 100)):
    found = [{"entity_type": kind, "spelling": spelling} for kind, spelling in mentions]
    return ExtractionResult(arxiv_id, PaperMentions(mentions=found), *tokens)


def test_sample_is_even_by_month_and_the_same_for_the_same_seed(history):
    first = samples.pick(history, Sample(10, "pilot", THROUGH))

    assert sorted(months_of(first)) == [2, 2, 3, 3]
    assert samples.pick(history, Sample(10, "pilot", THROUGH)) == first
    assert samples.pick(history, Sample(10, "other", THROUGH)) != first


def test_months_that_run_out_are_made_up_by_the_others(history):
    assert months_of(samples.pick(history, Sample(80, "pilot", THROUGH))) == [10, 20, 25, 25]


def test_papers_collected_later_leave_the_rest_of_the_sample_as_it_was(history):
    before = samples.pick(history, Sample(12, "pilot", THROUGH))
    add_paper(history, "2604.00001", "2026-04-02")  # after the sample's last date
    add_paper(history, "2603.09999", "2026-03-05")

    after = samples.pick(history, Sample(12, "pilot", THROUGH))

    assert "2604.00001" not in after
    # The new March paper may take one March place; everything else stays.
    assert set(after) - set(before) <= {"2603.09999"}
    assert len(set(before) - set(after)) == len(set(after) - set(before))


def test_other_categories_and_older_papers_are_not_picked(history):
    add_paper(history, "2601.90000", "2026-01-05", category="cs.CV")
    add_paper(history, "2510.90000", "2025-10-31")

    ids = samples.pick(history, Sample(1000, "pilot", THROUGH))

    assert len(ids) == 100
    assert not {"2601.90000", "2510.90000"} & set(ids)


def test_without_confirm_nothing_is_sent_and_no_run_is_created(history):
    model, printed = FakeModel(), []

    assert send(history, model, confirm=False, out=printed.append) is None

    assert model.sent == []
    assert history.execute("SELECT count(*) FROM extraction_run").fetchone() == (0,)
    assert any("Nothing was sent" in line for line in printed)


def test_two_configurations_get_the_same_papers_in_two_runs(history):
    model = FakeModel()

    first, second = send(history, model), send(history, model, reasoning=False)

    assert first != second
    assert model.sent[0] == model.sent[1]
    assert len(model.sent[0]) == 8
    assert [config.reasoning for config in model.configs] == [True, True, True, False, False, False]


def test_the_same_sample_and_request_is_not_paid_for_twice(history):
    model = FakeModel()
    run_id = send(history, model)

    with pytest.raises(ValueError, match=f"already sent.*run {run_id}"):
        send(history, model)
    assert len(model.sent) == 1


def test_a_sample_the_api_refused_can_be_sent_again(history):
    with pytest.raises(extraction.BatchRejected):
        send(history, FakeModel(reject_submit=True))

    assert send(history, FakeModel()) is not None


def test_other_parameters_that_pick_the_same_papers_are_not_paid_for_either(history):
    model = FakeModel()
    run_id = send(history, model, papers=1000)

    with pytest.raises(ValueError, match=f"run {run_id} .batch 1 is submitted"):
        send(history, model, papers=2000, seed="other")


def test_a_sample_nobody_paid_for_can_be_sent_again(history):
    model = FakeModel()
    send(history, model, papers=2)
    model.answers = {
        r.arxiv_id: ExtractionResult(r.arxiv_id, None, 0, 0, unanswered="expired")
        for r in model.sent[0]
    }
    extraction.collect(history, model, 1)

    second = send(history, model, papers=2)
    extraction.abandon_batch(history, 2)

    assert send(history, model, papers=2) != second


def test_a_second_command_does_not_start_while_one_is_at_work(history, database_url):
    with psycopg.connect(database_url, autocommit=True) as other:
        other.execute("SELECT pg_advisory_lock(%s)", (samples.LOCK_KEY,))
        with pytest.raises(ValueError, match="another sample-run"):
            send(history, FakeModel())

    assert send(history, FakeModel()) is not None


def test_requests_without_an_answer_do_not_lower_the_price(history):
    model = FakeModel()
    run_id = send(history, model, papers=4)
    ids = [r.arxiv_id for r in model.sent[0]]
    model.answers = {i: ExtractionResult(i, None, 0, 0, unanswered="expired") for i in ids[:2]} | {
        i: ExtractionResult(i, None, 2000, 400) for i in ids[2:]
    }
    extraction.collect(history, model, 1)

    # No answer is usable, and the two that were billed cost $0.0002 each.
    assert "Price of an answered paper $0.000200" in samples.report(history, run_id)


def test_a_paper_answered_twice_costs_both_answers(history):
    model = FakeModel()
    run_id = send(history, model, papers=1)
    paper = model.sent[0][0].arxiv_id
    model.answers = {paper: ExtractionResult(paper, None, 2000, 400)}
    extraction.collect(history, model, 1)
    extraction.collect(history, model, extraction.submit(history, model, run_id, [paper]))

    assert "Price of an answered paper $0.000400" in samples.report(history, run_id)


def test_two_spellings_of_an_entity_are_one_mention_in_the_report(history):
    model = FakeModel()
    run_id = send(history, model, papers=1)
    paper = model.sent[0][0].arxiv_id
    model.answers = {paper: answer(paper, ("method", "LoRA"), ("method", "lora"))}
    extraction.collect(history, model, 1)

    assert "Mentions per paper: method 1.00" in samples.report(history, run_id)


def test_a_sample_over_the_ceiling_leaves_no_run(history):
    with pytest.raises(extraction.BudgetExceeded):
        send(history, FakeModel(), ceiling_usd=0)
    assert history.execute("SELECT count(*) FROM extraction_run").fetchone() == (0,)


def test_a_sample_run_never_becomes_the_current_run(history):
    model = FakeModel()
    run_id = send(history, model, papers=100)
    model.answers = {r.arxiv_id: answer(r.arxiv_id, ("method", "LoRA")) for r in model.sent[0]}
    extraction.collect(history, model, 1)

    assert runs.promote(history) is None
    assert runs.current_run(history) is None
    assert "extracted 100" in samples.report(history, run_id)


def test_report_gives_the_price_of_a_paper_and_of_the_history(history):
    model = FakeModel()
    run_id = send(history, model, papers=4)
    ids = [r.arxiv_id for r in model.sent[0]]
    model.answers = {i: answer(i, ("method", "LoRA"), ("task", "parsing")) for i in ids[:3]}
    # Paid for, but not in the schema: it is in the price and not in the token averages.
    model.answers[ids[3]] = ExtractionResult(ids[3], None, 1000, 2100)
    extraction.collect(history, model, 1)

    text = samples.report(history, run_id)

    # 4,000 input tokens at $0.05 and 2,400 output tokens at $0.25 per million: $0.0008.
    assert "extracted 3, invalid 1" in text
    assert "input 1000, output 100 on average" in text
    assert "method 1.00, task 1.00" in text
    assert "Price of an answered paper $0.000200; the whole history of 100 papers $0.02" in text


def test_report_of_a_run_still_out_says_so(history):
    run_id = send(history, FakeModel())

    assert "Batches submitted: 1" in samples.report(history, run_id)
    assert "waiting 8" in samples.report(history, run_id)


def test_comparison_counts_what_the_runs_agree_on_and_shows_the_rest(history):
    model = FakeModel()
    first, second = send(history, model, papers=1), send(history, model, papers=1, reasoning=False)
    paper = model.sent[0][0].arxiv_id
    model.batch_answers = {
        "batch-1": {paper: answer(paper, ("method", "LoRA"), ("model", "BERT"))},
        "batch-2": {paper: answer(paper, ("method", "lora"), ("method", "BERT"))},
    }
    extraction.collect(history, model, 1)
    extraction.collect(history, model, 2)

    text = samples.compare(history, first, second, show=5)

    assert f"in both answers: 1; only run {first}: 1; only run {second}: 1" in text
    assert re.search(rf"only {first}: model: bert\nonly {second}: method: bert", text)


def test_growth_of_a_run_is_shown_with_its_own_threshold(history):
    model = FakeModel()
    run_id = send(history, model, papers=100)
    model.answers = {
        r.arxiv_id: answer(r.arxiv_id, *([("method", "LoRA")] if r.arxiv_id > "2602" else []))
        for r in model.sent[0]
    }
    extraction.collect(history, model, 1)

    text = samples.growth_report(history, run_id, as_of=THROUGH, min_mentions=8)

    assert "new: 1\n  lora (method): 0/" in text
    assert "rising: 0" in text and "fading: 0" in text


def test_growth_needs_papers_in_both_windows(history):
    model = FakeModel()
    run_id = send(history, model, papers=100)
    model.answers = {r.arxiv_id: answer(r.arxiv_id, ("method", "LoRA")) for r in model.sent[0]}
    extraction.collect(history, model, 1)

    with pytest.raises(ValueError, match="both need some"):
        samples.growth_report(history, run_id, as_of=date(2026, 8, 1), min_mentions=1)


def test_cli_sends_nothing_without_confirm(history, database_url, monkeypatch, capsys):
    model = FakeModel()
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setattr(extraction, "AnthropicModelClient", lambda: model)

    cli.main(["sample-run", "--papers", "8", "--seed", "pilot", "--through", "2026-03-31"])

    assert "Nothing was sent" in capsys.readouterr().out
    assert model.sent == []


def test_cli_frequencies_can_print_the_table_without_examples(
    history, database_url, monkeypatch, capsys
):
    model = FakeModel()
    run_id = send(history, model, papers=1)
    paper = model.sent[0][0].arxiv_id
    model.answers = {paper: answer(paper, ("method", "LoRA"))}
    extraction.collect(history, model, 1)
    monkeypatch.setenv("DATABASE_URL", database_url)

    cli.main(["frequencies", "--run", str(run_id), "--examples", "0", "--out", "-"])

    assert "| 1 | lora | method | 1 | 1.00 |" in capsys.readouterr().out
