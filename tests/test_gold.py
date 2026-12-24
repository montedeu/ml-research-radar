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
    text = gold.render([PAPER, OTHER]).replace("done:", "done: yes")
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
        (gold.render([PAPER]), "2511.00001: not marked done"),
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
