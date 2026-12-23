"""The entity_stats tool, through the whole HTTP application."""

from datetime import date, datetime, timedelta

import psycopg
import pytest
from starlette.testclient import TestClient

from research_radar import entity_stats, mcp_server
from research_radar.extraction import start_run
from research_radar.normalize import normal_form
from research_radar.runs import promote
from research_radar.settings import EXTRACTION_MODEL, HISTORY_START

TOKEN = "test-token"
AS_OF = date(2026, 1, 20)
RAG = "Retrieval-Augmented Generation"


@pytest.fixture
def client(database_url, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", database_url)
    with TestClient(mcp_server.application(TOKEN)) as client:
        yield client


@pytest.fixture
def connection(database_url):
    with psycopg.connect(database_url, autocommit=True) as connection:
        yield connection


def tool(client, **arguments):
    response = client.post(
        "/mcp",
        headers={
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {TOKEN}",
        },
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "entity_stats", "arguments": arguments},
        },
    )
    assert response.status_code == 200
    return response.json()["result"]


def ask(client, entity, **arguments):
    """An answer for AS_OF unless the arguments say otherwise."""
    result = tool(client, entity=entity, **{"as_of": AS_OF.isoformat(), **arguments})
    assert not result.get("isError"), result
    return result["structuredContent"]


def add_paper(connection, arxiv_id, day, categories=("cs.CL",)):
    connection.execute(
        """
        INSERT INTO paper (arxiv_id, version, title, abstract, abstract_hash, authors,
                           primary_category, first_version_date, arxiv_updated_at)
        VALUES (%s, 1, %s, 'a', 'h', '[]', %s, %s, %s)
        """,
        (arxiv_id, f"Title {arxiv_id}", categories[0], day, day),
    )
    for category in categories:
        connection.execute(
            "INSERT INTO paper_category (arxiv_id, category) VALUES (%s, %s)", (arxiv_id, category)
        )


def mark_done(connection, run_id, arxiv_id, mentions=()):
    """`mentions` are (entity_type, spelling) pairs."""
    connection.execute(
        "INSERT INTO paper_extraction (run_id, arxiv_id, abstract_hash, input_tokens,"
        " output_tokens) VALUES (%s, %s, 'h', 1, 1)",
        (run_id, arxiv_id),
    )
    for entity_type, spelling in mentions:
        connection.execute(
            "INSERT INTO mention (run_id, arxiv_id, entity_type, spelling, normal_form)"
            " VALUES (%s, %s, %s, %s, %s)",
            (run_id, arxiv_id, entity_type, spelling, normal_form(spelling)),
        )


def method(spelling):
    return ("method", spelling)


class Corpus:
    """Papers of one current run, collected up to AS_OF."""

    def __init__(self, connection):
        self.connection = connection
        self.run_id = start_run(connection, model=EXTRACTION_MODEL, full=True)
        self.count = 0
        # The first day of the history: without it the processed history starts too late.
        self.paper(HISTORY_START)
        assert promote(connection) == self.run_id
        connection.execute(
            "INSERT INTO collection_state (category, backfilled_through) VALUES ('cs.CL', %s)",
            (AS_OF,),
        )

    def stored(self, day, categories=("cs.CL",)):
        """A paper the run has not processed."""
        self.count += 1
        arxiv_id = f"2601.{self.count:05d}"
        add_paper(self.connection, arxiv_id, day, categories)
        return arxiv_id

    def paper(self, day, *mentions, categories=("cs.CL",)):
        arxiv_id = self.stored(day, categories)
        mark_done(self.connection, self.run_id, arxiv_id, mentions)
        return arxiv_id


@pytest.fixture
def corpus(connection):
    return Corpus(connection)


def months(history):
    return {
        month["month"]: (month["mentions"], month["papers"], month["share"])
        for month in history["months"]
    }


def test_any_spelling_finds_the_entity_and_its_months(client, corpus):
    old = corpus.paper(date(2025, 12, 5), method("Chain-of-Thought"))
    new = corpus.paper(date(2026, 1, 10), method("chain of thoughts"))

    for spelling in ("Chain-of-Thought", "chain of thoughts", "CHAIN OF THOUGHT"):
        answer = ask(client, spelling)

        assert answer["message"] is None
        assert answer["candidates"] == []
        assert answer["header"]["extraction_run"] == corpus.run_id
        (history,) = answer["entities"]
        assert history["canonical_name"] == "chain of thought"
        assert history["entity_type"] == "method"
        assert history["mentions"] == 2
        assert months(history) == {
            "2025-11": (0, 1, 0.0),
            "2025-12": (1, 1, 1.0),
            "2026-01": (1, 1, 1.0),
        }
        assert [paper["arxiv_id"] for paper in history["papers"]] == [new, old]
        assert history["papers"][0] == {
            "arxiv_id": new,
            "title": f"Title {new}",
            "date": "2026-01-10",
            "url": f"https://arxiv.org/abs/{new}",
        }


def test_share_is_of_papers_the_run_finished_in_that_month(client, connection, corpus):
    lora = method("LoRA")
    corpus.paper(date(2025, 12, 1), lora)
    corpus.paper(date(2025, 12, 31))
    corpus.paper(date(2025, 12, 15))
    corpus.paper(date(2025, 12, 20))
    corpus.stored(date(2025, 12, 10))
    corpus.paper(date(2025, 12, 10), lora, categories=("cs.CV",))
    other = start_run(connection, model=EXTRACTION_MODEL)
    mark_done(connection, other, corpus.stored(date(2025, 12, 11)), [lora])

    (history,) = ask(client, "LoRA")["entities"]

    assert months(history)["2025-12"] == (1, 4, 0.25)
    assert history["mentions"] == 1


def test_month_of_the_day_and_unprocessed_months_are_partial(client, corpus):
    def partial(**arguments):
        (history,) = ask(client, "LoRA", **arguments)["entities"]
        return {month["month"]: month["partial"] for month in history["months"]}

    corpus.paper(date(2025, 11, 5), method("LoRA"))
    corpus.paper(date(2025, 12, 31))
    corpus.paper(date(2026, 1, 3))

    assert partial() == {"2025-11": False, "2025-12": False, "2026-01": True}
    # The day of calculation is the last of its month: the month is still partial.
    assert partial(as_of="2025-12-31") == {"2025-11": False, "2025-12": True}

    # An unprocessed paper of December: the processed history ends on the day before it.
    corpus.stored(date(2025, 12, 30))
    assert partial() == {"2025-11": False, "2025-12": True, "2026-01": True}


def test_months_without_papers_are_shown_without_a_share(client, corpus):
    corpus.paper(date(2026, 1, 3), method("LoRA"))

    (history,) = ask(client, "LoRA")["entities"]

    assert months(history) == {
        "2025-11": (0, 1, 0.0),
        "2025-12": (0, 0, None),
        "2026-01": (1, 1, 1.0),
    }


def test_same_name_with_two_types_gives_two_histories_and_a_type_filters(client, corpus):
    corpus.paper(date(2026, 1, 3), ("model", "BERT"), method("BERT"))
    corpus.paper(date(2026, 1, 4), ("model", "BERT"))

    both = ask(client, "BERT")
    assert [(h["entity_type"], h["mentions"]) for h in both["entities"]] == [
        ("model", 2),
        ("method", 1),
    ]
    one = ask(client, "BERT", entity_type="method")
    assert [h["entity_type"] for h in one["entities"]] == ["method"]

    none = ask(client, "BERT", entity_type="dataset")
    assert none["entities"] == []
    assert none["candidates"] == []
    assert "method" in none["message"]
    assert "model" in none["message"]


def test_spellings_and_display_name_are_by_use(client, connection, corpus):
    for _ in range(2):
        corpus.paper(date(2026, 1, 3), method("lora"))
        corpus.paper(date(2026, 1, 3), method("LoRA"))
    # Of another slice and after the day: the spellings are counted over the whole run.
    for _ in range(3):
        corpus.paper(date(2026, 3, 1), method("LORA"), categories=("cs.CV",))
    corpus.paper(date(2026, 1, 3), method("Lo-RA"))
    # Neither another type nor another run counts.
    corpus.paper(date(2026, 1, 3), ("model", "loRA"))
    other = start_run(connection, model=EXTRACTION_MODEL)
    mark_done(connection, other, corpus.stored(date(2026, 1, 3)), [method("lorA")])

    (history,) = ask(client, "lora", entity_type="method")["entities"]

    # "C" order breaks the tie: upper case first. "Lo-RA" has another normal form.
    assert history["spellings"] == ["LORA", "LoRA", "lora"]
    assert history["display_name"] == "LORA"

    connection.execute("INSERT INTO synonym VALUES ('lora', 'LoRA'), ('lo ra', 'LoRA')")
    for number in range(25):
        connection.execute(
            "INSERT INTO synonym VALUES (%s, 'LoRA')", (f"lora variant {number:02d}",)
        )
        corpus.paper(date(2026, 1, 4), method(f"lora variant {number:02d}"))
    (history,) = ask(client, "lora", entity_type="method")["entities"]
    assert len(history["spellings"]) == 20
    assert history["spellings"][:4] == ["LORA", "LoRA", "lora", "Lo-RA"]


def test_last_papers_are_of_the_run_and_slice_and_not_after_the_day(client, connection, corpus):
    lora = method("LoRA")
    corpus.paper(date(2025, 12, 1), lora)
    kept = [corpus.paper(date(2026, 1, day), lora) for day in range(1, 6)]
    corpus.paper(date(2026, 1, 21), lora)
    corpus.paper(date(2026, 1, 19), lora, categories=("cs.CV",))
    other = start_run(connection, model=EXTRACTION_MODEL)
    mark_done(connection, other, corpus.stored(date(2026, 1, 19)), [lora])

    (history,) = ask(client, "LoRA")["entities"]

    assert [paper["arxiv_id"] for paper in history["papers"]] == kept[::-1]


def test_unknown_entity_returns_the_closest_candidates(client, connection, corpus):
    day = date(2026, 1, 3)
    for name in ("LoRA", "QLoRA", "DoRA", "LoRA+", "Flora", "LoRAs X", "transformer"):
        corpus.paper(day, method(name))
    corpus.paper(day, method("QLoRA"))
    # Close, but only after the day or in another slice.
    corpus.paper(date(2026, 2, 1), method("LoRAX"))
    corpus.paper(day, method("LoRAY"), categories=("cs.CV",))

    answer = ask(client, "LoRAZ")

    assert answer["entities"] == []
    assert "candidates" in answer["message"]
    # lora is the closest; qlora, flora and lora+ are equally close, so mentions, then the
    # name, order them; "loras x" is as close as dora and is the sixth.
    assert [c["canonical_name"] for c in answer["candidates"]] == [
        "lora",
        "qlora",
        "flora",
        "lora+",
        "dora",
    ]
    assert answer["candidates"][1] == {
        "canonical_name": "qlora",
        "display_name": "QLoRA",
        "entity_type": "method",
        "mentions": 2,
    }

    # The entity itself, mentioned only later, is a miss and not its own candidate.
    later = ask(client, "LoRAX")
    assert later["entities"] == []
    assert "lorax" not in [c["canonical_name"] for c in later["candidates"]]
    assert later["candidates"]


def test_entity_with_nothing_similar_says_so(client, corpus):
    corpus.paper(date(2026, 1, 3), method("LoRA"))

    answer = ask(client, "diffusion")

    assert answer["entities"] == []
    assert answer["candidates"] == []
    assert "diffusion" in answer["message"]
    assert "close" in answer["message"]


def test_abbreviation_from_the_dictionary_finds_the_full_name(client, connection, corpus):
    connection.execute(
        "INSERT INTO synonym VALUES ('rag', %s), ('retrieval augmented generation', %s)",
        (RAG, RAG),
    )
    corpus.paper(date(2026, 1, 3), method(RAG))

    (history,) = ask(client, "RAG")["entities"]

    assert history["canonical_name"] == RAG
    assert history["display_name"] == RAG
    assert history["mentions"] == 1


def test_day_before_the_history_is_explained(client, corpus):
    corpus.paper(date(2026, 1, 3), method("LoRA"))

    early = ask(client, "LoRA", as_of=(HISTORY_START - timedelta(days=1)).isoformat())
    assert early["entities"] == []
    assert early["candidates"] == []
    assert str(HISTORY_START) in early["message"]


def test_the_canonical_name_of_an_answer_finds_the_entity_again(client, connection, corpus):
    connection.execute("INSERT INTO synonym VALUES ('rag', %s)", (RAG,))
    corpus.paper(date(2026, 1, 3), method("RAG"))

    for asked in (RAG, "retrieval augmented generations"):
        answer = ask(client, asked)

        (history,) = answer["entities"]
        assert history["canonical_name"] == RAG
        assert history["mentions"] == 1


def test_full_name_the_dictionary_misses_gives_its_own_history_too(client, connection, corpus):
    # Without a dictionary entry the run counts the full name apart (ADR 0002).
    connection.execute("INSERT INTO synonym VALUES ('rag', %s)", (RAG,))
    for _ in range(2):
        corpus.paper(date(2026, 1, 3), method("RAG"))
    corpus.paper(date(2026, 1, 3), method(RAG))

    answer = ask(client, RAG)

    assert [(h["canonical_name"], h["mentions"]) for h in answer["entities"]] == [
        (RAG, 2),
        ("retrieval augmented generation", 1),
    ]
    assert answer["entities"][0]["spellings"] == ["RAG"]
    assert answer["entities"][1]["spellings"] == [RAG]


def test_candidates_are_found_by_the_canonical_name_too(client, connection, corpus):
    connection.execute("INSERT INTO synonym VALUES ('rag', %s)", (RAG,))
    corpus.paper(date(2026, 1, 3), method("RAG"))

    answer = ask(client, "Retrieval Augmented Generatio")

    assert [c["canonical_name"] for c in answer["candidates"]] == [RAG]


def test_candidates_are_of_the_type_asked_for(client, corpus):
    corpus.paper(date(2026, 1, 3), method("LoRA"), ("model", "DoRA"))

    def candidates(**arguments):
        return [c["canonical_name"] for c in ask(client, "LoRAZ", **arguments)["candidates"]]

    assert candidates() == ["lora", "dora"]
    assert candidates(entity_type="model") == ["dora"]
    assert candidates(entity_type="task") == []


def test_today_by_the_clock_is_accepted_and_tomorrow_refused(client, corpus, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 20, 23, 59, tzinfo=tz)

    monkeypatch.setattr(entity_stats, "datetime", Clock)
    corpus.paper(date(2026, 1, 3), method("LoRA"))

    assert ask(client, "LoRA", as_of="2026-01-20")["entities"]
    refused = tool(client, entity="LoRA", as_of="2026-01-21")
    assert refused["isError"]
    assert "after today, 2026-01-20" in refused["content"][0]["text"]


def test_no_run_uncollected_slice_and_blank_name_are_explained(client, connection):
    no_run = ask(client, "LoRA")
    assert no_run["entities"] == []
    assert "run" in no_run["message"]
    assert no_run["header"]["extraction_run"] is None

    other_slice = ask(client, "LoRA", category="cs.CV")
    assert other_slice["entities"] == []
    assert "cs.CL" in other_slice["message"]

    for blank in ("  ", "--", "???"):
        result = tool(client, entity=blank)

        assert result["isError"], blank
        assert "letters or digits" in result["content"][0]["text"]
