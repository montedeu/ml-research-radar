"""The file of the gold set: which papers are in it, and what a filled one must hold."""

from datetime import date

import psycopg
import pytest

from research_radar import cli, gold, quality
from research_radar.extraction import ExtractionRequest

PAPER = ExtractionRequest(
    "2511.00001", "LoRA for BERT", "We test LoRA (low-rank\nadaptation) on GSM8K."
)
OTHER = ExtractionRequest("2511.00002", "A survey", "Many large language models.")


def filled(**fields):
    text = gold.render([PAPER, OTHER], "seed").replace("done:", "done: yes")
    first, second = text.split("=== 2511.00002")
    for name, value in fields.items():
        first = first.replace(f"\n{name}:", f"\n{name}: {value}")
    return f"{first}=== 2511.00002{second}"


def test_filled_file_becomes_the_gold_set_that_measure_reads(tmp_path):
    labels, out = tmp_path / "labels.txt", tmp_path / "gold.jsonl"
    labels.write_text(filled(method="LoRA; low-rank adaptation", model="BERT", dataset="GSM8K"))

    cli.main(["gold-build", "--labels", str(labels), "--out", str(out)])

    first, second = quality.read_gold(out)
    assert [(m.entity_type, m.spelling) for m in first.mentions] == [
        ("method", "LoRA"),
        ("method", "low-rank adaptation"),
        ("model", "BERT"),
        ("dataset", "GSM8K"),
    ]
    assert (second.arxiv_id, second.mentions) == ("2511.00002", [])


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        (gold.render([PAPER], ""), "2511.00001: not marked done"),
        (filled(model="large language model 7B"), "is on the stop-list"),
        (filled(method="GSM8K", dataset="GSM8K"), "'GSM8K' has two types"),
        (filled(task="-"), "'-' is not a name"),
        (filled().split("=== 2511.00002")[0], "papers missing from the file: 2 of 2"),
        (
            filled().replace("=== 2511.00002 ", "=== "),
            r"expected '=== arXiv id \(number/total\)'",
        ),
        ("# nothing\n", "no papers in the file"),
        (filled(model="LoRA, BERT"), "'LoRA, BERT' looks like several names"),
        (filled(method="LoRA (low-rank adaptation)"), "looks like several names"),
        (filled().replace("\ndataset:", "", 1), "2511.00001: no line for dataset"),
        (filled(method="GSM8K 7B", model="GSM8K 7B"), "'GSM8K 7B' has two types"),
        (filled(method="QLoRA"), "'QLoRA' is not in the title or the abstract"),
        (filled(method="LoRA", model="LoRA"), "'LoRA' has two types"),
        (filled() + "\nmetric: accuracy\n", "expected one of method, model, task, dataset, done"),
        (filled() + "\ntask: x\n", "task is given twice"),
        (filled() + filled(), "the paper is in the file twice"),
        (
            filled().replace(
                "\nmodel:\ntask:\ndataset:\ndone: yes\n",
                "\nmodel: large language models\ntask:\ndataset:\ndone: yes\n",
            ),
            "is on the stop-list",
        ),
    ],
)
def test_a_mistake_in_the_file_is_named(text, problem):
    with pytest.raises(ValueError, match=problem):
        gold.parse(text)


def test_quoted_name_may_have_a_comma_and_a_repeated_name_is_one_mention():
    paper = ExtractionRequest("2511.00003", "Plan, Act", "We plan, act and use LoRA.")
    text = gold.render([paper], "").replace("done:", "done: yes")

    (labelled,) = gold.parse(text.replace("\nmethod:", '\nmethod: "Plan, Act"; LoRA; LoRA'))

    assert [m.spelling for m in labelled.mentions] == ["Plan, Act", "LoRA"]


def test_unfinished_paper_is_checked_too():
    with pytest.raises(ValueError, match="(?s)not marked done.*'QLoRA' is not in"):
        gold.parse(filled(method="QLoRA").replace("done: yes", "done:"))


def test_every_problem_is_listed_at_once():
    with pytest.raises(ValueError) as error:
        gold.parse(filled(method="QLoRA; DoRA"))
    assert str(error.value).count("not in the title") == 2


def test_sample_takes_the_same_number_a_month_and_no_pilot_paper(database_url):
    with psycopg.connect(database_url, autocommit=True) as connection:
        for month in ("2025-11", "2025-12", "2026-01"):
            for number in range(8):
                arxiv_id = f"{month[2:4]}{month[5:]}.{number:05d}"
                connection.execute(
                    "INSERT INTO paper (arxiv_id, version, title, abstract, abstract_hash,"
                    " authors, primary_category, first_version_date, arxiv_updated_at)"
                    " VALUES (%s, 1, 't', 'a', 'h', '[]', 'cs.CL', %s, %s)",
                    (arxiv_id, f"{month}-10", f"{month}-10"),
                )
                connection.execute("INSERT INTO paper_category VALUES (%s, 'cs.CL')", (arxiv_id,))
        connection.execute("INSERT INTO extraction_run (model, prompt_hash) VALUES ('m', 'h')")
        connection.execute(
            "INSERT INTO extraction_batch (run_id, estimated_cost_usd) VALUES (1, 0)"
        )
        connection.execute(
            "INSERT INTO extraction_batch_paper (batch_id, arxiv_id, abstract_hash)"
            " SELECT 1, arxiv_id, 'h' FROM paper WHERE right(arxiv_id, 1) < '4'"
        )

        def pick(seed):
            papers = gold.pick(
                connection,
                seed=seed,
                per_month=3,
                through=date(2025, 12, 31),
                pilot_runs=[1],
            )
            return [paper.arxiv_id for paper in papers]

        picked = pick("gold")
        assert [i[:4] for i in picked] == ["2511"] * 3 + ["2512"] * 3
        assert all(i[-1] >= "4" for i in picked)
        assert pick("gold") == picked != pick("other")

        with pytest.raises(ValueError, match="no papers were sent in run 7"):
            gold.pick(
                connection, seed="s", per_month=1, through=date(2026, 1, 31), pilot_runs=[1, 7]
            )
        with pytest.raises(ValueError, match="fewer than 5 papers in 2025-11, 2025-12, 2026-01"):
            gold.pick(connection, seed="s", per_month=5, through=date(2026, 1, 31), pilot_runs=[1])
        connection.execute("DELETE FROM paper_category WHERE arxiv_id LIKE '2512%'")
        with pytest.raises(ValueError, match="fewer than 1 papers in 2025-12"):
            gold.pick(connection, seed="s", per_month=1, through=date(2026, 1, 31), pilot_runs=[1])
        with pytest.raises(ValueError, match="no papers up to 2025-10-31"):
            gold.pick(connection, seed="s", per_month=1, through=date(2025, 10, 31), pilot_runs=[1])


def test_size_of_a_model_is_dropped_before_the_checks():
    paper = ExtractionRequest("2511.00003", "On LLM-7B", "Llama 3 and Llama 3 8B.")

    def labelled(**fields):
        text = gold.render([paper], "").replace("done:", "done: yes")
        for name, value in fields.items():
            text = text.replace(f"\n{name}:", f"\n{name}: {value}")
        return text

    with pytest.raises(ValueError, match="'LLM-7B' is on the stop-list"):
        gold.parse(labelled(model="LLM-7B"))
    with pytest.raises(ValueError, match="'Llama 3 8B' has two types"):
        gold.parse(labelled(method="Llama 3", model="Llama 3 8B"))


def test_labels_are_not_overwritten_and_a_byte_order_mark_is_read(tmp_path):
    labels = tmp_path / "labels.txt"
    labels.write_text(filled(), encoding="utf-8-sig")

    with pytest.raises(SystemExit, match="is the labelled file itself"):
        cli.main(
            ["gold-build", "--labels", str(labels), "--out", str(tmp_path / "." / "labels.txt")]
        )
    with pytest.raises(SystemExit, match="No such file"):
        cli.main(["gold-build", "--labels", str(labels), "--out", str(tmp_path / "no" / "gold")])
    cli.main(["gold-build", "--labels", str(labels), "--out", str(tmp_path / "gold.jsonl")])


def test_file_says_how_its_papers_were_picked():
    assert "# Выборка: radar gold-sample --seed x\n" in gold.render(
        [PAPER], "radar gold-sample --seed x"
    )
