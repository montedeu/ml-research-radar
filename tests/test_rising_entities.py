"""The rising_entities tool, through the whole HTTP application.

The corpus is small: windows are mostly 10 days and the thresholds are patched down, so with
AS_OF = 31 October 2026 the last window is 22-31 October and the previous one 12-21 October.
"""

from datetime import UTC, date, datetime, timedelta
from itertools import count

import psycopg
import pytest
from starlette.testclient import TestClient

from research_radar import growth, mcp_server
from research_radar.extraction import start_run
from research_radar.normalize import normal_form
from research_radar.runs import promote
from research_radar.settings import EXTRACTION_MODEL, HISTORY_START

TOKEN = "test-token"
AS_OF = date(2026, 10, 31)
LAST = AS_OF - timedelta(days=1)
PREVIOUS = AS_OF - timedelta(days=12)
RAG = "Retrieval-Augmented Generation"


@pytest.fixture(autouse=True)
def low_thresholds(monkeypatch):
    monkeypatch.setattr(growth, "DEFAULT_MIN_MENTIONS", 3)
    monkeypatch.setattr(growth, "DEFAULT_NEW_MAX_PREVIOUS", 2)


@pytest.fixture
def client(database_url, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", database_url)
    with TestClient(mcp_server.application(TOKEN)) as client:
        yield client


@pytest.fixture
def connection(database_url):
    with psycopg.connect(database_url, autocommit=True) as connection:
        yield connection


def call(client, method, params=None):
    headers = {
        "Accept": "application/json, text/event-stream",
        "Authorization": f"Bearer {TOKEN}",
    }
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    return client.post("/mcp", headers=headers, json=body)


def tool(client, **arguments):
    response = call(client, "tools/call", {"name": "rising_entities", "arguments": arguments})
    assert response.status_code == 200
    return response.json()["result"]


def ask(client, **arguments):
    """An answer for AS_OF and 10-day windows unless the arguments say otherwise."""
    result = tool(client, **{"as_of": AS_OF.isoformat(), "window_days": 10, **arguments})
    assert not result.get("isError"), result
    return result["structuredContent"]


def names(answer):
    return [entity["canonical_name"] for entity in answer["entities"]]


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
    """Papers of one current run, collected up to `collected_through`."""

    def __init__(self, connection, collected_through=AS_OF):
        self.connection = connection
        self.run_id = start_run(connection, model=EXTRACTION_MODEL, full=True)
        self.ids = (f"2610.{number:05d}" for number in count(1))
        # The first day of the history: without it the processed history starts too late.
        self.paper(HISTORY_START)
        assert promote(connection) == self.run_id
        self.collected(collected_through)

    def collected(self, day):
        self.connection.execute(
            "INSERT INTO collection_state (category, backfilled_through) VALUES ('cs.CL', %s)"
            " ON CONFLICT (category) DO UPDATE"
            " SET backfilled_through = excluded.backfilled_through",
            (day,),
        )

    def paper(self, day, *mentions, arxiv_id=None, categories=("cs.CL",)):
        arxiv_id = arxiv_id or next(self.ids)
        add_paper(self.connection, arxiv_id, day, categories)
        mark_done(self.connection, self.run_id, arxiv_id, mentions)
        return arxiv_id

    def papers(self, day, number, *mentions):
        return [self.paper(day, *mentions) for _ in range(number)]


@pytest.fixture
def corpus(connection):
    return Corpus(connection)


def rising_lora(corpus):
    """LoRA: 2 papers of 8 before, 3 of 4 now."""
    last = corpus.papers(LAST, 3, method("LoRA"))
    corpus.paper(LAST)
    previous = corpus.papers(PREVIOUS, 2, method("LoRA"))
    corpus.papers(PREVIOUS, 6)
    return last, previous


def test_rising_entity_has_counts_shares_ratio_and_papers(client, corpus):
    last, previous = rising_lora(corpus)

    answer = ask(client)

    assert answer["message"] is None
    assert answer["total"] == 1
    assert (answer["min_mentions"], answer["new_max_previous"]) == (3, 2)
    assert answer["max_window_days"] is None
    assert answer["header"]["extraction_run"] == corpus.run_id
    (entity,) = answer["entities"]
    papers = entity.pop("papers")
    assert entity == {
        "canonical_name": "lora",
        "display_name": "LoRA",
        "entity_type": "method",
        "mentions_last": 3,
        "mentions_previous": 2,
        "papers_last": 4,
        "papers_previous": 8,
        "share_last": 0.75,
        "share_previous": 0.25,
        "ratio": 3.0,
    }
    assert [paper["arxiv_id"] for paper in papers] == [*last, *previous]
    assert papers[0] == {
        "arxiv_id": last[0],
        "title": f"Title {last[0]}",
        "date": LAST.isoformat(),
        "url": f"https://arxiv.org/abs/{last[0]}",
    }


def test_new_entity_has_no_ratio(client, corpus):
    corpus.papers(LAST, 3, method("Mamba"))
    # One previous mention is still "new" (the bound is 2), and the query computes a ratio.
    corpus.paper(PREVIOUS, method("Mamba"))

    answer = ask(client, direction="new")

    (entity,) = answer["entities"]
    assert entity["canonical_name"] == "mamba"
    assert entity["mentions_previous"] == 1
    assert entity["ratio"] is None
    assert ask(client)["entities"] == []


def test_fading_entities_are_returned_by_direction(client, corpus):
    rising_lora(corpus)
    corpus.papers(PREVIOUS, 3, method("BERT"))
    corpus.paper(LAST, method("BERT"))

    answer = ask(client, direction="fading")

    assert names(answer) == ["bert"]
    assert answer["entities"][0]["ratio"] < 1
    assert names(ask(client)) == ["lora"]


def test_filter_by_type_and_limit_keep_the_order_and_total(client, corpus):
    # Two previous mentions each and 5, 4, 3 last ones: the ratios fall in this order.
    entities = [("alpha", "model", 5), ("beta", "method", 4), ("gamma", "model", 3)]
    for name, entity_type, mentions in entities:
        corpus.papers(LAST, mentions, (entity_type, name))
        corpus.papers(PREVIOUS, 2, (entity_type, name))
    corpus.papers(PREVIOUS, 10)

    everything = ask(client)
    assert names(everything) == ["alpha", "beta", "gamma"]
    assert everything["total"] == 3
    models = ask(client, entity_type="model")
    assert names(models) == ["alpha", "gamma"]
    assert models["total"] == 2
    first = ask(client, entity_type="model", limit=1)
    assert names(first) == ["alpha"]
    assert first["total"] == 2
    assert names(ask(client, limit=2)) == ["alpha", "beta"]


def test_display_name_is_the_most_frequent_spelling_and_ties_go_by_alphabet(
    client, connection, corpus
):
    connection.execute(
        "INSERT INTO synonym VALUES ('rag', %s), ('retrieval augmented generation', %s)",
        (RAG, RAG),
    )
    corpus.papers(LAST, 2, method("RAG"))
    corpus.paper(LAST, method(RAG))
    # Outside both windows: the spelling is counted over the whole run.
    corpus.papers(date(2026, 1, 5), 2, method(RAG))
    # "C" order puts upper case first: "LoRA" before "lora".
    corpus.papers(LAST, 2, method("lora"))
    corpus.papers(LAST, 2, method("LoRA"))
    corpus.paper(PREVIOUS)
    # Neither another type nor another run counts for the spelling of the method.
    corpus.papers(date(2026, 1, 6), 4, ("model", "RAG"))
    other = start_run(connection, model=EXTRACTION_MODEL)
    for number in range(4):
        add_paper(connection, f"2601.{number:05d}", date(2026, 1, 7))
        mark_done(connection, other, f"2601.{number:05d}", [method("RAG")])

    answer = ask(client, direction="new")

    shown = {entity["canonical_name"]: entity["display_name"] for entity in answer["entities"]}
    assert shown == {RAG: RAG, "lora": "LoRA"}


def test_example_papers_are_of_the_same_run_slice_and_type_newest_first(client, connection, corpus):
    lora = method("LoRA")
    oldest = [corpus.paper(date(2026, 10, 22), lora) for _ in range(2)]
    second = corpus.paper(date(2026, 10, 25), lora, method("lora"))
    third = corpus.paper(date(2026, 10, 25), lora, arxiv_id="2610.00000")
    newest = corpus.papers(date(2026, 10, 28), 3, lora)
    corpus.papers(LAST, 3, method("Mamba"))
    corpus.paper(PREVIOUS)
    corpus.paper(AS_OF + timedelta(days=1), lora)
    corpus.paper(AS_OF, ("model", "LoRA"))
    corpus.paper(AS_OF, lora, categories=("cs.CV",))
    other = start_run(connection, model=EXTRACTION_MODEL)
    add_paper(connection, "2610.90000", AS_OF)
    mark_done(connection, other, "2610.90000", [lora])

    answer = ask(client, direction="new")

    papers = {
        entity["canonical_name"]: [paper["arxiv_id"] for paper in entity["papers"]]
        for entity in answer["entities"]
    }
    assert papers["lora"] == [*newest, third, second]
    assert len(papers["mamba"]) == 3
    assert not set(oldest) & set(papers["lora"])


def test_default_day_is_yesterday_and_window_is_ninety_days(client, connection):
    today = datetime.now(UTC).date()
    corpus = Corpus(connection, collected_through=today)
    corpus.papers(today - timedelta(days=5), 3, method("LoRA"))
    corpus.paper(today - timedelta(days=100))

    result = tool(client, direction="new")
    after = datetime.now(UTC).date()

    assert not result.get("isError"), result
    answer = result["structuredContent"]
    as_of = date.fromisoformat(answer["header"]["as_of"])
    assert as_of in {today - timedelta(days=1), after - timedelta(days=1)}
    last = answer["windows"]["last"]
    assert date.fromisoformat(last["date_to"]) == as_of
    assert date.fromisoformat(last["date_from"]) == as_of - timedelta(days=89)
    assert names(answer) == ["lora"]


def test_windows_in_the_answer_are_adjacent_and_inclusive(client, corpus):
    # The four edge days: 12, 21, 22 and 31 October count, 11 October and 1 November do not.
    corpus.paper(date(2026, 10, 11), method("LoRA"))
    corpus.paper(date(2026, 10, 12), method("LoRA"))
    corpus.paper(date(2026, 10, 21))
    corpus.paper(date(2026, 10, 22), method("LoRA"))
    corpus.papers(AS_OF, 2, method("LoRA"))
    corpus.paper(date(2026, 11, 1), method("LoRA"))

    answer = ask(client, direction="new")

    assert answer["windows"] == {
        "last": {"date_from": "2026-10-22", "date_to": "2026-10-31"},
        "previous": {"date_from": "2026-10-12", "date_to": "2026-10-21"},
    }
    (entity,) = answer["entities"]
    assert (entity["mentions_last"], entity["mentions_previous"]) == (3, 1)
    assert (entity["papers_last"], entity["papers_previous"]) == (3, 2)


def test_window_longer_than_history_is_refused_with_the_longest_available(client, corpus):
    rising_lora(corpus)
    # Processed history ends on the latest finished paper, LAST.
    longest = ((LAST - HISTORY_START).days + 1) // 2
    # Inside the previous window of the longest length, far before the short windows.
    corpus.papers(date(2026, 1, 15), 2, method("LoRA"))
    corpus.papers(date(2026, 1, 15), 4)

    accepted = ask(client, window_days=longest)

    assert accepted["max_window_days"] is None
    (entity,) = accepted["entities"]
    assert (entity["mentions_last"], entity["mentions_previous"]) == (5, 2)
    assert (entity["papers_last"], entity["papers_previous"]) == (12, 6)

    for window in (longest + 1, 10**9):
        answer = ask(client, window_days=window)

        assert answer["entities"] == []
        assert answer["total"] == 0
        assert answer["windows"] is None
        assert answer["max_window_days"] == longest
        assert str(window) in answer["message"]
        assert str(longest) in answer["message"]


def test_default_window_works_when_the_processed_history_lags_a_few_days(client, connection):
    # 180 days are processed, exactly two default windows, and as_of is 4 days later.
    end = HISTORY_START + timedelta(days=179)
    corpus = Corpus(connection, collected_through=end)
    corpus.papers(end, 3, method("LoRA"))
    corpus.paper(end - timedelta(days=90))

    answer = ask(client, as_of=(end + timedelta(days=4)).isoformat(), window_days=90)

    assert answer["header"]["processed_through"] == end.isoformat()
    assert answer["max_window_days"] is None
    found = ask(
        client, as_of=(end + timedelta(days=4)).isoformat(), window_days=90, direction="new"
    )
    assert names(found) == ["lora"]
    assert found["message"] is None


def test_no_current_run_and_uncollected_slice_are_explained(client, connection, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the growth query must not run")

    monkeypatch.setattr(growth, "entity_growth", refuse)
    add_paper(connection, "2610.00001", LAST)

    no_run = ask(client)
    assert no_run["entities"] == []
    assert "run" in no_run["message"]
    assert no_run["header"]["extraction_run"] is None

    other_slice = ask(client, category="cs.CV")
    assert other_slice["entities"] == []
    assert "cs.CL" in other_slice["message"]

    corpus_run = start_run(connection, model=EXTRACTION_MODEL, full=True)
    mark_done(connection, corpus_run, "2610.00001")
    assert promote(connection) == corpus_run
    no_history = ask(client)
    assert no_history["header"]["processed_through"] is None
    assert no_history["entities"] == []
    assert "processed" in no_history["message"]


def test_last_window_without_processed_papers_is_explained(client, corpus, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the growth query must not run")

    monkeypatch.setattr(growth, "entity_growth", refuse)
    corpus.papers(LAST, 3, method("LoRA"))

    later = ask(client, as_of="2026-11-30")
    assert later["entities"] == []
    assert "2026-11-21" in later["message"]
    assert later["windows"]["last"]["date_to"] == "2026-11-30"
    # The history is a month behind that day, and the refusal says that too.
    assert LAST.isoformat() in later["message"]

    # The previous window of AS_OF holds no paper at all.
    empty_previous = ask(client)
    assert empty_previous["entities"] == []
    assert "2026-10-12" in empty_previous["message"]
    assert "2026-10-22" not in empty_previous["message"]


def test_nothing_found_has_a_message(client, corpus):
    rising_lora(corpus)

    answer = ask(client, entity_type="dataset")

    assert answer["entities"] == []
    assert answer["total"] == 0
    assert answer["windows"] is not None
    assert "dataset" in answer["message"]


def test_bad_limit_and_window_are_errors_with_a_reason(client, corpus):
    for arguments, word in [
        ({"limit": 0}, "limit"),
        ({"limit": 51}, "limit"),
        ({"window_days": 0}, "window_days"),
        ({"window_days": -3}, "window_days"),
    ]:
        result = tool(client, **arguments)

        assert result["isError"], arguments
        assert word in result["content"][0]["text"]


def test_day_after_today_is_an_error(client, corpus):
    today = datetime.now(UTC).date()
    assert not tool(client, as_of=today.isoformat()).get("isError")

    # Two days ahead, so that midnight between here and the server cannot make it today.
    result = tool(client, as_of=(today + timedelta(days=2)).isoformat())

    assert result["isError"]
    assert "as_of" in result["content"][0]["text"]


def test_lag_over_a_week_is_warned_about_and_the_answer_is_computed(client, corpus):
    rising_lora(corpus)
    # For the previous window of 20 days.
    corpus.paper(date(2026, 10, 1))
    usual = (LAST + timedelta(days=7)).isoformat()
    late = (LAST + timedelta(days=8)).isoformat()

    assert ask(client, as_of=usual, window_days=20, direction="new")["message"] is None

    answer = ask(client, as_of=late, window_days=20, direction="new")
    assert names(answer) == ["lora"]
    assert "last 8 days" in answer["message"]
    assert LAST.isoformat() in answer["message"]

    nothing = ask(client, as_of=late, window_days=20, entity_type="dataset")
    assert nothing["entities"] == []
    assert "No entity" in nothing["message"]
    assert "last 8 days" in nothing["message"]


def test_one_stuck_paper_does_not_close_the_tool(client, connection, corpus):
    rising_lora(corpus)
    # Not processed: the processed history stops the day before, 20 days before AS_OF.
    add_paper(connection, "2610.80000", date(2026, 10, 12))

    answer = ask(client)

    assert answer["header"]["processed_through"] == "2026-10-11"
    assert answer["max_window_days"] is None
    assert names(answer) == ["lora"]
    # Never more days than the window has.
    assert "last 10 days" in answer["message"]
    assert "2026-10-11" in answer["message"]


def test_day_before_the_history_is_explained_by_its_start(client, corpus):
    answer = ask(client, as_of=(HISTORY_START - timedelta(days=1)).isoformat())

    assert answer["entities"] == []
    assert answer["windows"] is None
    assert f"starts on {HISTORY_START}" in answer["message"]


def test_history_of_one_day_has_nothing_to_compare(client, corpus):
    # The corpus holds only the paper of the first day.
    answer = ask(client)

    assert answer["header"]["processed_through"] == HISTORY_START.isoformat()
    assert answer["entities"] == []
    assert answer["max_window_days"] is None
    assert "nothing to compare" in answer["message"]
