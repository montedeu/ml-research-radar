"""What is dropped from an answer before it is stored: names the text lacks, general terms."""

from collections import Counter

import psycopg
import pytest
from fakes import FakeModel

from research_radar import extraction
from research_radar.extraction import ExtractionResult
from research_radar.mentions import PaperMentions
from research_radar.named_in import is_named_in, without_size
from research_radar.papers import text_hash
from research_radar.settings import EXTRACTION_MODEL
from research_radar.stop_list import read_stop_list, stop_list

TITLE = "Tuning LLMs with LoRA"
ABSTRACT = (
    "We tune Llama-3.1-8B-Instruct, a large language\nmodel, for abstractive summarisation on"
    " GSM8K. World-RL agents and vision transformers are not studied."
)


@pytest.mark.parametrize(
    "spelling",
    [
        "LoRA",
        "lora",
        "Llama-3.1",
        "Llama 3.1",
        "large language model",  # broken over two lines in the text
        "LLM",  # the text has the plural
        "vision transformer",
        "GSM8K",  # the full stop after it is not part of a word
    ],
)
def test_a_name_that_stands_in_the_text_is_found(spelling):
    assert is_named_in(spelling, f"{TITLE}\n{ABSTRACT}")


@pytest.mark.parametrize(
    "spelling",
    [
        "machine translation",  # an example of the first prompt, listed for papers without it
        "summarization",  # another spelling of a word that is there
        "Llama 3",  # a different version
        "GSM8",
        "R",
        "former",  # the end of a word
        "retrieval-augmented generation",
    ],
)
def test_a_name_the_text_lacks_is_not_found(spelling):
    assert not is_named_in(spelling, f"{TITLE}\n{ABSTRACT}")


@pytest.mark.parametrize(
    ("written", "name"),
    [
        ("Llama 3.1 8B", "Llama 3.1"),
        ("Llama-3.1-8B-Instruct", "Llama-3.1-Instruct"),
        ("Mixtral-8x7B", "Mixtral"),
        ("qwen2.5-0.5b", "qwen2.5"),
        ("Gemma 3 270M", "Gemma 3"),
        ("Qwen3-30B-A3B", "Qwen3"),
        ("Qwen3-235B-A22B-Instruct", "Qwen3-Instruct"),
        ("Llama-3-8B/70B", "Llama-3"),
        ("Gemma-3n-4B-E2B", "Gemma-3n"),
        ("Mixtral 8×7B", "Mixtral"),
        ("Mixtral-8X7B", "Mixtral"),
        ("Llama-3.1-8B_Instruct", "Llama-3.1_Instruct"),
        ("GPT-4o", "GPT-4o"),
        ("Whisper large-v3", "Whisper large-v3"),
        ("GPT-5-mini", "GPT-5-mini"),
        ("T5-3Bx", "T5-3Bx"),
        ("7B", "7B"),
    ],
)
def test_a_number_of_parameters_is_no_part_of_a_model_name(written, name):
    assert without_size(written) == name


def test_made_up_and_general_names_are_dropped_and_counted(database_url):
    with psycopg.connect(database_url, autocommit=True) as connection:
        connection.execute(
            "INSERT INTO paper (arxiv_id, version, title, abstract, abstract_hash, authors,"
            " primary_category, first_version_date, arxiv_updated_at)"
            " VALUES ('2511.00001', 1, %s, %s, %s, '[]', 'cs.CL', '2025-11-03', '2025-11-03')",
            (TITLE, ABSTRACT, text_hash(ABSTRACT)),
        )
        found = [
            ("method", "LoRA"),
            ("model", "Llama-3.1-8B-Instruct"),
            ("model", "LLMs"),
            ("model", "Large Language Model"),
            ("task", "machine translation"),
        ]
        model = FakeModel(
            ExtractionResult(
                "2511.00001",
                PaperMentions(
                    mentions=[{"entity_type": kind, "spelling": name} for kind, name in found]
                ),
                10,
                5,
            )
        )
        run_id = extraction.start_run(connection, model=EXTRACTION_MODEL)
        batch_id = extraction.submit(connection, model, run_id, ["2511.00001"])

        counts = extraction.collect(connection, model, batch_id)

        assert counts == Counter(extracted=1, mentions=2, not_in_text=1, stop_listed=2)
        assert connection.execute("SELECT spelling FROM mention ORDER BY 1").fetchall() == [
            ("Llama-3.1-Instruct",),
            ("LoRA",),
        ]
        assert connection.execute("SELECT count(*) FROM paper_extraction").fetchone() == (1,)


def test_the_prompt_names_every_term_of_the_list():
    assert "large language model" in stop_list()
    for term in stop_list():
        assert term in extraction.EXTRACTION_PROMPT


@pytest.mark.parametrize(
    ("spelling", "text"),
    [
        ("k-means", "we use $k$-means"),
        ("Llama 3", "Llama~3 is used"),
        ("π0", "we fine-tune $\\pi_0$ on"),
        ("τ-bench", "on $\\tau$-bench and"),
        ("Contrastive Decoding", "\\textbf{C}ontrastive \\textbf{D}ecoding"),
        ("SCOPE", "we present \\textsc{Scope}, a"),
        ("Mistral-v0.3", "with Mistral-7B-v0.3 as"),
        ("BERT", "BERT_large and"),
        ("LLMs", "an LLM is"),
        ("story analogy", "proportional and story analogies"),
        ("Diffusion Transformer", "diffusion\ntransformers"),
        ("C++", "programs in C++ and"),
        ("GSM8K", r"We pay \$0.5 per task on GSM8K, versus \$2 before."),
        ("Llama 3.1", "costs $5 while Llama 3.1 costs $10"),
        ("Gaussian Splatting", r"$\textit{3D Gaussian Splatting}$ is"),
        ("Mixtral-Instruct", "Mixtral-8x7B-Instruct"),
        ("Schrödinger bridge", r"the Schr\"odinger bridge"),
        ("Schrödinger bridge", r"the Schr{\"o}dinger bridge"),
        ("Poincaré embedding", r"Poincar\'e embeddings"),
        ("bias", "social biases"),
        ("LoRA$^2$", "we call it LoRA$^2$."),
    ],
)
def test_markup_sizes_and_number_do_not_hide_a_name(spelling, text):
    assert is_named_in(spelling, text)


@pytest.mark.parametrize(
    ("spelling", "text"), [("Pi", "apple pies"), ("cod", "codes"), ("Mistral-v0.3", "Mistral-v0.2")]
)
def test_a_short_name_is_not_found_inside_another_word(spelling, text):
    assert not is_named_in(spelling, text)


def test_names_are_kept_when_the_title_may_have_changed_since_the_send(database_url):
    """The answer is about the title that was sent; the stored one names something else."""
    with psycopg.connect(database_url, autocommit=True) as connection:
        connection.execute(
            "INSERT INTO paper (arxiv_id, version, title, abstract, abstract_hash, authors,"
            " primary_category, first_version_date, arxiv_updated_at)"
            " VALUES ('2511.00001', 1, 'LoRA again', 'An abstract.', 'h', '[]', 'cs.CL',"
            " '2025-11-03', '2025-11-03')"
        )
        lora = PaperMentions(mentions=[{"entity_type": "method", "spelling": "LoRA"}])
        model = FakeModel(ExtractionResult("2511.00001", lora, 10, 5))
        run_id = extraction.start_run(connection, model=EXTRACTION_MODEL)
        batch_id = extraction.submit(connection, model, run_id, ["2511.00001"])
        connection.execute("UPDATE paper SET title = 'Adapters', updated_at = now()")

        assert extraction.collect(connection, model, batch_id) == Counter(extracted=1, mentions=1)


@pytest.mark.parametrize("text", ["LLM\n", "large-language model\n", "llm\n# again\nllm\n"])
def test_a_term_that_could_not_match_or_repeats_is_refused(tmp_path, text):
    path = tmp_path / "stop_list.txt"
    path.write_text(text)

    with pytest.raises(ValueError):
        read_stop_list(path)
