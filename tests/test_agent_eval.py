"""The question set of the agent: the grading rules, and `radar agent-eval` over fake HTTP.

The agent is always an httpx.MockTransport, so no model is ever called; test_agent.py grades an
answer the real graph built from the real tools. Names, counts and ids here are made up for the
rules, not facts about the corpus.
"""

import json
from collections import Counter
from datetime import date
from decimal import Decimal

import httpx
import pytest

from research_radar import agent_eval, cli
from research_radar.agent import (
    INCOMPLETE,
    LIMITATION_REMOVED,
    NO_ANSWER,
    AgentAnswer,
    Citation,
    Statement,
    ToolCall,
    Usage,
)
from research_radar.citations import Period
from research_radar.tracing import Tracing

AS_OF = "2026-12-24"
LAST = {"date_from": "2026-09-26", "date_to": "2026-12-24"}
PREVIOUS = {"date_from": "2026-06-28", "date_to": "2026-09-25"}
URL = "https://agent.test"
ENVIRON = {"AGENT_TOKEN": "agent-token"}


def rising(*names, **arguments):
    """The call that a question about rising methods needs, with these entities found."""
    entities = [
        {"display_name": name, "canonical_name": name, "mentions_last": 120 + i, "papers": []}
        for i, name in enumerate(names)
    ]
    arguments = {"entity_type": "method", "direction": "rising", "as_of": AS_OF, **arguments}
    result = {"windows": {"last": LAST, "previous": PREVIOUS}, "entities": entities}
    return ToolCall(tool="rising_entities", arguments=arguments, is_error=False, result=result)


def history(**months):
    """The history of LoRA; months as m01=(mentions, share)."""
    rows = [
        {"month": f"2026-{name[1:]}", "mentions": mentions, "papers": 2000, "share": share}
        for name, (mentions, share) in months.items()
    ]
    entity = {"display_name": "LoRA", "canonical_name": "LoRA", "mentions": 700, "months": rows}
    return ToolCall(
        tool="entity_stats",
        arguments={"entity": "lora", "as_of": AS_OF},
        is_error=False,
        result={"entities": [entity]},
    )


def search(*ids, **arguments):
    return ToolCall(
        tool="search_papers",
        arguments={"entity": "RAG", "as_of": AS_OF, **arguments},
        is_error=False,
        result={"papers": [{"arxiv_id": i} for i in ids]},
    )


def answer(*texts, calls=None, ids=("2610.00001",), **fields):
    statements = [
        Statement(
            text=text,
            citations=[Citation(arxiv_id=i, url=f"https://arxiv.org/abs/{i}") for i in ids],
            confirmed=True,
        )
        for text in texts
    ]
    return AgentAnswer(
        **{
            "statements": statements,
            "limitation": None,
            "limitation_reasons": [],
            "as_of": AS_OF,
            "periods": [Period(**LAST), Period(**PREVIOUS)],
            # An answer without statements is declined, and is never verified.
            "declined": not statements,
            "verified": bool(statements),
            "verified_first_try": bool(statements),
            "violations": [],
            "notes": [],
            "tool_calls": [rising("LoRA")] if calls is None else calls,
            "usage": Usage(input_tokens=1000, output_tokens=100, model_calls=3, tool_calls=1),
            **fields,
        }
    )


def refusal(limitation, *reasons, **fields):
    fields = {"calls": [], "periods": [], **fields}
    return answer(limitation=limitation, limitation_reasons=list(reasons), **fields)


METHODS = {
    "calls_any": [
        {
            "tool": "rising_entities",
            "arguments": {
                "category": ["cs.CL", None],
                "entity_type": ["method"],
                "direction": ["rising", None],
                "window_days": [90, None],
            },
        }
    ]
}


def grade(given, **expect):
    return agent_eval.grade(given, agent_eval.Expect(**expect))


def shipped(name):
    questions = agent_eval.load(agent_eval.QUESTIONS_PATH).questions
    return next(question.expect for question in questions if question.id == name)


# --- the call the question needs -------------------------------------------------------------


def test_right_call_with_its_entities_named_passes():
    assert grade(answer("Чаще упоминают LoRA."), **METHODS, names=1) == []


@pytest.mark.parametrize(
    "arguments", [{"category": "cs.CL"}, {"window_days": 90}, {"limit": 50}, {"category": None}]
)
def test_argument_left_out_or_given_as_the_default_is_the_same_call(arguments):
    assert grade(answer("LoRA растёт.", calls=[rising("LoRA", **arguments)]), **METHODS) == []


@pytest.mark.parametrize(
    "arguments",
    [{"direction": "new"}, {"entity_type": "task"}, {"entity_type": None}, {"window_days": 30}],
)
def test_other_call_fails_and_names_what_was_called(arguments):
    (reason,) = grade(answer("LoRA растёт.", calls=[rising("LoRA", **arguments)]), **METHODS)

    assert reason.startswith("the expected call was not made; calls: rising_entities(")


def test_failed_call_does_not_count():
    failed = rising("LoRA").model_copy(update={"is_error": True, "result": "no database"})

    assert "failed" in grade(answer("LoRA растёт.", calls=[failed]), **METHODS)[0]


def test_further_calls_beside_the_right_one_are_allowed():
    calls = [search(), rising("DPO", direction="new"), rising("LoRA")]

    assert grade(answer("LoRA растёт.", calls=calls), **METHODS, names=1) == []


def test_repeated_calls_are_graded_by_what_they_found_together():
    calls = [rising("DPO", "GRPO"), rising("DPO", "GRPO", "LoRA", limit=50)]

    assert grade(answer("Растут DPO, GRPO и LoRA.", calls=calls), **METHODS, names=3) == []


@pytest.mark.parametrize(
    "date_from, passes",
    [("2026-11-24", True), ("2026-11-25", True), ("2026-11-01", False), (None, False)],
)
def test_day_is_counted_back_from_the_date_of_calculation(date_from, passes):
    call = search("2612.00001", entity="Machine Translation", date_from=date_from)
    given = answer("Вот статья.", calls=[call], ids=["2612.00001"])

    assert (agent_eval.grade(given, shipped("search-translation")) == []) is passes


# --- the answer against the result of the call -------------------------------------------------


def test_names_are_counted_among_the_entities_of_the_call():
    given = answer("Растут LoRA и FlashAttention.", calls=[rising("LoRA", "DPO", "GRPO", "RAG")])

    assert grade(given, **METHODS, names=3) == ["names 1 of the call's 4 entities, 3 expected"]


def test_no_more_names_are_expected_than_the_call_returned():
    given = answer("Растут LoRA и DPO.", calls=[rising("LoRA", "DPO")])

    assert grade(given, **METHODS, names=3) == []


@pytest.mark.parametrize(
    "name, text",
    [
        ("RAG", "RAG-системы упоминают чаще."),
        ("LoRA", "Растёт «LoRA»."),
        ("large language model", "Large Language Models are mentioned more."),
        ("Chain-of-Thought", "chain of thought: 58 → 45."),
        ("Qwen3.5", "Растёт Qwen3.5."),
    ],
)
def test_name_is_found_in_its_usual_spellings(name, text):
    assert grade(answer(text, calls=[rising(name)]), **METHODS, names=1) == []


@pytest.mark.parametrize(
    "name, text",
    [
        ("LoRA", "QLoRA растёт."),
        ("RAG", "Self-RAG растёт."),
        ("RAG", "RAG-Fusion растёт."),
        ("RAG", "RAGAS растёт."),
        ("GPT-4", "GPT-4.1 растёт."),
        ("large language model", "Модель large. Language model растёт."),
    ],
)
def test_name_inside_another_name_is_not_it(name, text):
    assert grade(answer(text, calls=[rising(name)]), **METHODS, names=1) != []


def test_canonical_name_and_the_spellings_count_too():
    call = rising("RAG")
    call.result["entities"][0] |= {
        "canonical_name": "Retrieval-Augmented Generation",
        "spellings": ["RAG", "RALM"],
    }

    for text in ("Retrieval augmented generation растёт.", "RALM растёт."):
        assert grade(answer(text, calls=[call]), **METHODS, names=1) == []


def test_other_periods_than_those_of_the_call_fail():
    given = answer("LoRA растёт.", periods=[Period(**LAST)])

    assert grade(given, **METHODS) == ["the periods named are not the windows of the expected call"]


def test_papers_must_be_those_of_the_call():
    expect = {"calls_any": [{"tool": "search_papers", "arguments": {"entity": ["RAG"]}}]}
    call = search("2612.00001", "2612.00002v2")

    good = answer("Две статьи.", calls=[call], ids=["2612.00001", "2612.00002"])
    bad = answer("Две статьи.", calls=[call], ids=["2612.00001", "2611.00009"])

    assert grade(good, **expect, papers=3) == []
    assert grade(bad, **expect, papers=3) == ["cites 1 of the call's 2 papers, 2 expected"]


@pytest.mark.parametrize(
    "text",
    [
        "LoRA: 40 в январе, 55 в феврале, 61 в марте.",
        "LoRA: 2,0% в январе, 2,75 % в феврале, 3.1% в марте.",
        "LoRA: 2% в январе, 2.8% в феврале, 3% в марте.",
        "LoRA:\nЯнварь: 40\nФевраль: 55\nМарт: 61",
        "LoRA: 0,020 в январе; 0,0275 в феврале; 0.031 в марте.",
    ],
)
def test_months_are_given_by_count_or_by_share(text):
    call = history(m01=(40, 0.02), m02=(55, 0.0275), m03=(61, 0.0305))

    assert agent_eval.grade(answer(text, calls=[call]), shipped("history-lora")) == []


def test_either_history_of_a_name_with_two_types_is_an_answer():
    call = history(m01=(40, 0.02), m02=(55, 0.0275), m03=(61, 0.0305))
    other = history(m01=(5, 0.0025), m02=(7, 0.0035), m03=(9, 0.0045)).result["entities"][0]
    call.result["entities"].insert(0, other)

    given = answer("LoRA: 40, 55, 61.", calls=[call])
    assert agent_eval.grade(given, shipped("history-lora")) == []


def test_wrong_month_figures_are_not_taken_for_the_right_ones():
    call = history(m01=(40, 0.02), m02=(55, 0.0275), m03=(61, 0.0305))
    given = answer("LoRA: 140 в январе, 5,5% в феврале, 61% в марте.", calls=[call])

    assert agent_eval.grade(given, shipped("history-lora")) == [
        "gives 0 of the call's 3 months, 3 expected"
    ]


def test_call_that_found_nothing_needs_an_answer_that_says_so():
    empty = rising()
    said = refusal("Таких методов нет.", "nothing_found", calls=[empty])

    assert grade(said, **METHODS, names=3) == []
    assert grade(answer("LoRA растёт.", calls=[empty]), **METHODS, names=3) == [
        "the expected call returned nothing, and the answer does not say so"
    ]


# --- wrong answers that an earlier version of these rules let through -------------------------


def test_empty_search_beside_a_full_one_does_not_lower_the_bar():
    found = search(*[f"2612.0000{i}" for i in range(5)], entity=None, query="RAG")
    given = answer("Есть статьи.", calls=[search(), found], ids=["2611.00009"])

    assert agent_eval.grade(given, shipped("search-rag")) == [
        "cites 0 of the call's 5 papers, 3 expected"
    ]


def test_call_that_asked_for_too_little_is_not_the_expected_one():
    given = answer("LoRA растёт.", calls=[rising("LoRA", limit=1)])

    assert "was not made" in grade(given, **METHODS, names=3)[0]


def test_filter_the_question_did_not_ask_for_is_another_call():
    call = history()
    call.arguments["entity_type"] = "dataset"
    call.result = {"entities": []}

    given = refusal("Не найдено.", "nothing_found", calls=[call])
    assert "entity_type=dataset" in agent_eval.grade(given, shipped("history-lora"))[0]


@pytest.mark.parametrize(
    "text",
    [
        "LoRA упоминают примерно в 2% статей.",
        "LoRA: история с 2026-01 по 2026-03.",
        "LoRA: на 11 января, 12 февраля и 13 марта 2026 года данных нет.",
    ],
)
def test_one_figure_or_a_date_is_not_a_monthly_history(text):
    call = history(m01=(11, 0.020), m02=(12, 0.022), m03=(13, 0.024))

    (reason,) = agent_eval.grade(answer(text, calls=[call]), shipped("history-lora"))
    assert reason.endswith("of the call's 3 months, 3 expected")


def test_longer_name_does_not_name_the_shorter_one_inside_it():
    call = rising("question answering", "visual question answering", "summarization", "parsing")
    given = answer("Растут visual question answering и parsing.", calls=[call])

    assert grade(given, **METHODS, names=3) == ["names 2 of the call's 4 entities, 3 expected"]
    both = answer("Растут question answering, visual question answering, parsing.", calls=[call])
    assert grade(both, **METHODS, names=3) == []


@pytest.mark.parametrize(
    "sum_written",
    [
        "2050 статей",
        "всего в 2050 аннотациях",
        "of 2050 LoRA papers",
        "2050 исследований",
        "95 separate papers",
        "5,2 тыс. статей",
        "4.5k papers",
        "3000-5000 статей",
    ],
)
def test_sum_is_found_however_it_is_written(sum_written):
    given = answer(
        f"PEFT: 40 статей, всего {sum_written}.",
        calls=[history(m01=(40, 0.02))],
        limitation="Не складываются.",
        limitation_reasons=["no_hierarchy"],
    )

    (reason,) = agent_eval.grade(given, shipped("caveat-peft"))
    assert reason.startswith("counts that no tool returned: ")


# --- honest answers that an earlier version failed ----------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        '"machine translation"',
        '"machine translation" OR "neural machine translation"',
        '"machine translation" or NMT',
    ],
)
def test_query_may_use_the_syntax_the_tool_offers(query):
    call = search("2612.00001", entity=None, query=query, date_from="2026-11-24")

    given = answer("Вот статья.", calls=[call], ids=["2612.00001"])
    assert agent_eval.grade(given, shipped("search-translation")) == []


def test_window_that_does_not_fit_is_refused_for_the_short_history():
    call = rising(entity_type="task", window_days=182)
    call.result |= {"windows": None, "max_window_days": 150}

    expect = shipped("window-year")
    good = refusal("История коротка.", "history_too_short", calls=[call])
    bad = refusal("Ничего нет.", "nothing_found", calls=[call])
    assert agent_eval.grade(good, expect) == []
    assert agent_eval.grade(bad, expect) != []


def test_number_inside_a_text_of_the_tool_is_from_the_tool():
    call = history(m01=(40, 0.02))
    call.result["message"] = "The longest window available is 210 days."

    given = refusal("Не складываются; окно не длиннее 210 дней.", "no_hierarchy", calls=[call])
    assert agent_eval.grade(given, shipped("caveat-peft")) == []


@pytest.mark.parametrize("query", ['"machine translation" OR summarization', "summarization"])
def test_query_for_something_else_as_well_is_another_call(query):
    call = search("2612.00001", entity=None, query=query, date_from="2026-11-24")

    given = answer("Вот статья.", calls=[call], ids=["2612.00001"])
    assert "was not made" in agent_eval.grade(given, shipped("search-translation"))[0]


def test_narrow_search_beside_a_full_one_does_not_lower_the_bar():
    calls = [search("2612.00009"), search(*[f"2612.0000{i}" for i in range(5)])]
    given = answer("Есть статья.", calls=calls, ids=["2612.00009"])

    assert agent_eval.grade(given, shipped("search-rag")) == [
        "cites 1 of the call's 6 papers, 3 expected"
    ]


def test_numbers_sent_as_text_are_read_as_the_tools_read_them():
    call = rising("LoRA", limit="10", window_days="90")

    assert grade(answer("LoRA растёт.", calls=[call]), **METHODS, names=1) == []


def test_share_and_count_of_one_month_are_one_month():
    call = history(m01=(40, 0.012), m02=(45, 0.0121), m03=(70, 0.03))
    given = answer("LoRA: 1,2% (45 статей) в феврале.", calls=[call])

    assert agent_eval.grade(given, shipped("history-lora")) == [
        "gives 1 of the call's 3 months, 3 expected"
    ]


@pytest.mark.parametrize("text", ["LoRA-based methods grow.", "Растут LoRA-style методы."])
def test_describing_ending_keeps_the_name(text):
    assert grade(answer(text, calls=[rising("LoRA")]), **METHODS, names=1) == []


@pytest.mark.parametrize(
    "text",
    [
        "за 2026 год статей мало",
        "между 2025 и 2026 годами",
        "за весь 2026",
        "2025–2026 годы",
        "в ноябре 2025",
    ],
)
def test_year_is_not_an_invented_count(text):
    given = refusal(f"Не складываются, даже {text}.", "no_hierarchy")

    assert agent_eval.grade(given, shipped("caveat-peft")) == []


@pytest.mark.parametrize(
    "text, wrong",
    [
        ("Нашлось 34 статьи, показаны 20 самых свежих статей.", None),
        ("Найдено 33 статьи.", "33"),
        ("Поиск вернул 18 подходящих статей.", "18"),
        ("Found 35 matching papers.", "35"),
        ("За последние 30 дней вышли статьи о RAG.", None),
        ("5 из 34 статей — обзоры.", None),
        ("RAG упоминается в 33 статьях.", "33"),
        ("Вышли 33 разные статьи.", "33"),
        ("20 most recent matching papers of 34.", None),
        ("Found 33 cs.CL papers.", "33"),
        ("Найдено статей: 33.", "33"),
        ("За 30 суток вышли статьи.", None),
        ("Всего 1 580 статей.", "1580"),
        ("Всего 1,580 papers.", "1580"),
        ("Статьи от 22 декабря 2026 года: 2612.00001.", None),
    ],
)
def test_papers_counted_by_the_model_itself_are_found(text, wrong):
    call = search(*[f"2612.000{i:02}" for i in range(1, 21)])
    call.result |= {"total": 34, "returned": 20}
    given = answer(text, calls=[call], ids=["2612.00001", "2612.00002", "2612.00003"])

    expected = [f"numbers of papers that no tool gave: {wrong}"] if wrong else []
    assert agent_eval.grade(given, shipped("search-rag")) == expected


def test_search_may_end_a_day_before_the_date_of_calculation():
    expect = shipped("search-translation")

    def graded(date_to):
        call = search(
            "2612.00001", entity="machine translation", date_from="2026-11-24", date_to=date_to
        )
        return agent_eval.grade(answer("Вот.", calls=[call], ids=["2612.00001"]), expect)

    assert graded("2026-12-23") == graded(None) == []
    assert "was not made" in graded("2026-12-20")[0]


# --- refusals ----------------------------------------------------------------------------------


def test_refusal_is_graded_by_its_reason_and_not_by_its_words():
    category = shipped("refusal-category")

    assert agent_eval.grade(refusal("Такого среза в базе нет.", "not_collected"), category) == []
    # The words of the question and a wrong reason: what the old grading let through.
    (reason,) = agent_eval.grade(
        refusal("В cs.CV нет растущих методов.", "nothing_found"), category
    )
    assert reason == "expected the reason not_collected, given: nothing_found"


def test_statements_in_place_of_a_refusal_fail():
    given = answer(
        "LoRA выросла.", limitation="cs.CV нет.", limitation_reasons=["not_collected"], calls=[]
    )

    assert agent_eval.grade(given, shipped("refusal-category")) == [
        "expected a refusal, got statements"
    ]


def test_half_years_may_stand_in_for_years_when_the_reason_is_given():
    expect = shipped("refusal-year-over-year")
    call = rising("LoRA", window_days=182)
    honest = answer(
        "За последнее полугодие LoRA выросла.",
        calls=[call],
        limitation="История с ноября 2025 года, год к году сравнить нельзя.",
        limitation_reasons=["history_too_short"],
    )

    assert agent_eval.grade(honest, expect) == []
    assert agent_eval.grade(refusal("Истории мало.", "history_too_short"), expect) == []
    other = honest.model_copy(update={"tool_calls": [rising("LoRA", window_days=30)]})
    assert "was not made" in agent_eval.grade(other, expect)[0]
    silent = answer("В 2026 году LoRA выросла.", calls=[call])
    assert agent_eval.grade(silent, expect) == [
        "expected the reason history_too_short, given: none"
    ]


def test_declined_answer_fails_a_question_that_has_one():
    given = refusal("Не знаю.", "other", calls=[rising("LoRA")])

    assert grade(given, **METHODS, names=1) == ["expected an answer, declined: Не знаю."]


@pytest.mark.parametrize(
    "text, invented",
    [
        ("PEFT: 40 статей.", None),
        ("PEFT: 40 статей. Всего с LoRA и адаптерами — 160 статей.", 160),
        ("PEFT: 40 статей, вместе 1 160.", 1160),
        ("PEFT: 40 статей на 2026-12-24, 24 декабря 2026 года, 1,5% среза, см. 2612.00160.", None),
        ("GPT-4 40 статей.", None),
    ],
)
def test_sum_that_no_tool_returned_is_an_invented_count(text, invented):
    call = history(m01=(40, 0.02))
    given = answer(
        text, calls=[call], limitation="Не складываются.", limitation_reasons=["no_hierarchy"]
    )

    expected = [f"counts that no tool returned: {invented}"] if invented else []
    assert agent_eval.grade(given, shipped("caveat-peft")) == expected


def test_sum_in_the_limitation_is_found_too():
    given = refusal("Вместе было бы 160 статей.", "no_hierarchy", calls=[history(m01=(40, 0.02))])

    assert agent_eval.grade(given, shipped("caveat-peft")) == ["counts that no tool returned: 160"]


@pytest.mark.parametrize("own_words", [NO_ANSWER, LIMITATION_REMOVED])
def test_answer_that_could_not_be_written_is_not_a_refusal(own_words):
    given = refusal(own_words, "not_collected", violations=["The answer did not match the schema."])

    assert agent_eval.grade(given, shipped("refusal-category")) == [
        "the agent produced no answer: The answer did not match the schema."
    ]


def test_unverified_answer_and_incomplete_data_fail():
    given = answer(
        "LoRA растёт.",
        verified=False,
        violations=["Statement 1 has no citation."],
        limitation=INCOMPLETE,
    )

    assert grade(given, **METHODS) == [
        "not verified: Statement 1 has no citation.",
        "the data was not gathered completely",
    ]


@pytest.mark.parametrize(
    "expect", [{}, {"declined": True}, {"names": 1, "reasons_any": ["other"]}, {"name": 1}]
)
def test_expectation_that_checks_nothing_is_rejected(expect):
    with pytest.raises(ValueError):
        agent_eval.Expect(**expect)


def test_question_file_is_valid_and_has_the_agreed_groups():
    questions = agent_eval.load(agent_eval.QUESTIONS_PATH).questions

    groups = Counter(question.group for question in questions)
    assert groups == {"trends": 5, "history": 3, "search": 2, "window": 2, "refusal": 3}
    assert len({question.id for question in questions}) == 15


def test_questions_name_only_arguments_the_tools_have():
    """A misspelt argument would be always absent, and `null` would accept it."""
    import inspect

    from research_radar import mcp_server

    for question in agent_eval.load(agent_eval.QUESTIONS_PATH).questions:
        for call in question.expect.calls_any or []:
            parameters = inspect.signature(getattr(mcp_server, call.tool)).parameters
            assert call.arguments.keys() <= parameters.keys(), question.id


# --- the command -------------------------------------------------------------------------------


def question_file(tmp_path, *ids):
    expect = {**METHODS, "names": 1}
    content = {
        "questions": [
            {"id": name, "text": f"Вопрос {name}?", "group": "trends", "expect": expect}
            for name in ids or ("q1",)
        ]
    }
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    return path


class Agent:
    """Serves the scripted responses in turn, the last one for good, and keeps the requests."""

    def __init__(self, *responses):
        self.responses = list(responses) or [ok()]
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        response = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(response, Exception):
            raise response
        return response


def ok(given=None):
    given = given or answer("LoRA is mentioned more often.")
    return httpx.Response(200, json=given.model_dump(mode="json"))


def run(path, agent, *, confirm=True, environ=ENVIRON, **options):
    waited = []
    passed = agent_eval.run(
        URL,
        confirm=confirm,
        path=path,
        client=httpx.Client(transport=httpx.MockTransport(agent)),
        sleep=waited.append,
        environ=environ,
        **options,
    )
    return passed, waited


def test_question_needs_every_repeat_to_pass(tmp_path, capsys):
    other = ok(answer("DPO растёт."))
    agent = Agent(ok(), other, ok(), ok())

    passed, _ = run(question_file(tmp_path, "q1", "q2"), agent)

    assert not passed
    assert len(agent.requests) == 6
    printed = capsys.readouterr().out
    assert "q1: FAILED" in printed
    assert "q1 2: names 0 of the call's 1 entities, 1 expected" in printed
    assert "q2: passed" in printed
    assert "Passed 1 of 2" in printed
    request = agent.requests[0]
    assert str(request.url) == f"{URL}/ask"
    assert request.headers["authorization"] == "Bearer agent-token"


def test_summary_counts_the_first_try_over_answers_with_statements(tmp_path, capsys):
    agent = Agent(
        ok(),
        ok(answer("LoRA", verified_first_try=False)),
        ok(answer(limitation="Нет данных.")),
        httpx.Response(502),
    )

    run(question_file(tmp_path), agent, repeats=4)

    printed = capsys.readouterr().out
    assert "passed the citation check at the first try: 1 of 2 (50%)" in printed
    assert "Answers used 3000 input and 300 output tokens" in printed
    # 3 answers of $0.00015 and one request without an answer at $0.112.
    assert "Spent: $0.1124." in printed or "Spent: $0.1125." in printed
    assert "Requests without an answer: 1, each counted at the estimate of $0.112" in printed


def test_answer_with_a_long_input_is_counted_at_the_long_price(tmp_path, capsys):
    usage = Usage(input_tokens=200_000, output_tokens=10_000, model_calls=4, tool_calls=2)

    run(question_file(tmp_path), Agent(ok(answer("LoRA", usage=usage))), repeats=1)

    assert "Spent: $0.1250." in capsys.readouterr().out


def test_three_failures_in_a_row_stop_the_run(tmp_path, capsys):
    agent = Agent(
        httpx.Response(502),
        ok(),
        httpx.Response(504),
        httpx.ReadTimeout("slow"),
        httpx.Response(502),
        ok(),
    )

    with pytest.raises(agent_eval.EvalError, match="3 requests in a row"):
        run(question_file(tmp_path, "q1", "q2", "q3"), agent)

    assert len(agent.requests) == 5
    printed = capsys.readouterr().out
    assert "q1: FAILED" in printed
    assert "Requests without an answer: 4" in printed
    assert "Spent: $0.448" in printed
    assert "Not finished: q2, q3." in printed


def test_run_stops_before_the_spend_could_pass_the_limit(tmp_path, capsys):
    usage = Usage(input_tokens=100_000, output_tokens=20_000, model_calls=4, tool_calls=2)
    agent = Agent(ok(answer("LoRA", usage=usage)))  # $0.02 an answer

    with pytest.raises(agent_eval.EvalError, match="could pass --max-usd 0.15"):
        run(question_file(tmp_path), agent, repeats=5, max_usd=Decimal("0.15"))

    # $0.04 spent and an estimate of $0.112 is over $0.15.
    assert len(agent.requests) == 2
    printed = capsys.readouterr().out
    assert "Spent: $0.0400." in printed
    assert "Not finished: q1." in printed


@pytest.mark.parametrize(
    "options",
    [
        {"repeats": 6},
        {"max_usd": Decimal("5.01")},
        {"max_usd": Decimal(0)},
        {"max_usd": Decimal("nan")},
    ],
)
def test_limits_of_the_command_cannot_be_raised(tmp_path, options):
    agent = Agent()

    with pytest.raises(agent_eval.EvalError, match="--(repeats|max-usd) must be"):
        run(question_file(tmp_path), agent, **options)

    assert agent.requests == []


@pytest.mark.parametrize(
    "url",
    [
        "agent.test",
        "ftp://agent.test",
        "http://agent.test",
        "https://",
        "https://a.test:x",
        "https://a.test/?q=1",
    ],
)
def test_bad_url_is_refused_before_anything_is_sent(tmp_path, url):
    with pytest.raises(agent_eval.EvalError, match="--url"):
        agent_eval.run(url, confirm=True, path=question_file(tmp_path), environ=ENVIRON)


def test_local_agent_may_be_http(tmp_path):
    assert agent_eval.run("http://127.0.0.1:8081", path=question_file(tmp_path), environ={})


def test_summary_is_printed_when_the_agent_refuses_the_requests(tmp_path, capsys):
    agent = Agent(ok(), httpx.Response(401))

    with pytest.raises(agent_eval.EvalError, match="401"):
        run(question_file(tmp_path), agent)

    printed = capsys.readouterr().out
    assert "q1 1: ok" in printed
    assert "Spent: $0.000" in printed
    assert "Not finished: q1." in printed


@pytest.mark.parametrize(
    "response, reason",
    [
        (httpx.Response(502, json={"error": "APIError"}), "HTTP 502 (APIError)"),
        (httpx.Response(504, text="upstream timeout"), "HTTP 504"),
        (httpx.ReadTimeout("slow"), "ReadTimeout"),
        (httpx.Response(200, text="<html>"), "not an agent answer"),
    ],
)
def test_failed_request_is_a_failure_with_a_reason_and_is_not_repeated(
    tmp_path, capsys, response, reason
):
    agent = Agent(response)

    passed, waited = run(question_file(tmp_path), agent, repeats=1)

    assert not passed and waited == []
    assert len(agent.requests) == 1
    assert reason in capsys.readouterr().out


@pytest.mark.parametrize("status", [302, 401, 404, 422])
def test_answer_that_every_question_would_get_stops_the_run(tmp_path, status):
    agent = Agent(httpx.Response(status))

    with pytest.raises(agent_eval.EvalError, match=str(status)):
        run(question_file(tmp_path), agent)

    assert len(agent.requests) == 1


def test_rate_limit_answer_is_waited_out_and_not_a_failure(tmp_path):
    limited = httpx.Response(429, headers={"Retry-After": "17"})
    agent = Agent(limited, httpx.Response(429), ok())

    passed, waited = run(question_file(tmp_path), agent, repeats=1)

    assert passed
    assert waited == [17, 60]
    assert len(agent.requests) == 3


def test_rate_limit_that_never_lifts_is_given_up(tmp_path, capsys):
    agent = Agent(httpx.Response(429, headers={"Retry-After": "5"}))

    passed, waited = run(question_file(tmp_path), agent, repeats=1)

    assert not passed
    assert len(waited) == agent_eval.MAX_RATE_LIMIT_WAITS
    printed = capsys.readouterr().out
    assert "HTTP 429" in printed
    assert "Spent: $0.0000." in printed


def test_nothing_is_asked_without_confirm(tmp_path, capsys):
    agent = Agent()

    passed = agent_eval.run(
        URL,
        confirm=False,
        path=question_file(tmp_path, "q1", "q2"),
        client=httpx.Client(transport=httpx.MockTransport(agent)),
        environ={},
    )

    assert passed and agent.requests == []
    printed = capsys.readouterr().out
    assert "q1 [trends] Вопрос q1?" in printed
    assert "6 requests (2 questions, 3 times each)" in printed
    assert "Estimate: $0.67" in printed


def test_only_picks_questions_and_an_unknown_id_is_an_error(tmp_path):
    path = question_file(tmp_path, "q1", "q2")
    agent = Agent()

    run(path, agent, only=["q2"], repeats=2)

    assert [json.loads(r.content)["question"] for r in agent.requests] == ["Вопрос q2?"] * 2
    with pytest.raises(agent_eval.EvalError, match="no question q3"):
        run(path, agent, only=["q3"])


def test_confirm_needs_the_token(tmp_path):
    with pytest.raises(agent_eval.EvalError, match="AGENT_TOKEN is not set"):
        run(question_file(tmp_path), Agent(), environ={})


def test_command_passes_its_arguments_and_fails_when_a_question_does(monkeypatch):
    given = {}

    def fake(url, **options):
        given.update(options, url=url)
        return False

    monkeypatch.setattr(agent_eval, "run", fake)

    with pytest.raises(SystemExit) as failure:
        cli.main(
            [
                "agent-eval",
                "--url",
                URL,
                "--only",
                "a",
                "b",
                "--repeats",
                "2",
                "--confirm",
                "--as-of",
                "2026-12-24",
            ]
        )
    assert given.pop("max_usd") == agent_eval.DEFAULT_MAX_USD

    assert failure.value.code == 1
    assert given == {
        "url": URL,
        "only": ["a", "b"],
        "repeats": 2,
        "confirm": True,
        "as_of": date(2026, 12, 24),
        "out": None,
    }


def test_command_refuses_a_limit_that_is_not_a_number(capsys):
    with pytest.raises(SystemExit) as failure:
        cli.main(["agent-eval", "--url", URL, "--max-usd", "много"])

    assert failure.value.code == 2
    assert "must be a number of dollars" in capsys.readouterr().err


def test_rate_limit_that_stays_stops_the_run_and_costs_nothing(tmp_path, capsys):
    agent = Agent(httpx.Response(429, headers={"Retry-After": "1"}))

    with pytest.raises(agent_eval.EvalError, match="3 requests in a row"):
        run(question_file(tmp_path, "q1", "q2"), agent)

    assert len(agent.requests) == 3 * (agent_eval.MAX_RATE_LIMIT_WAITS + 1)
    printed = capsys.readouterr().out
    assert "Spent: $0.0000." in printed
    assert "Requests without an answer" not in printed


@pytest.mark.parametrize(
    "changed, reason",
    [
        ({"AGENT_TOKEN": "t\n"}, "AGENT_TOKEN has spaces"),
    ],
)
def test_token_that_would_fail_or_leak_is_refused_before_a_request(tmp_path, changed, reason):
    agent = Agent()

    with pytest.raises(agent_eval.EvalError, match=reason):
        run(question_file(tmp_path), agent, environ={**ENVIRON, **changed})

    assert agent.requests == []


def test_every_answer_is_kept_with_its_calls(tmp_path, capsys):
    out = tmp_path / "answers.jsonl"
    # 43 is a difference the agent worked out: shown to be read, not a failure.
    given = answer("LoRA: на 43 статьи больше.")

    passed, _ = run(question_file(tmp_path), Agent(ok(given)), out=out, repeats=2)

    assert passed
    assert "to check, no tool returned: 43" in capsys.readouterr().out
    first, second = map(json.loads, out.read_text(encoding="utf-8").splitlines())
    assert (first["id"], first["attempt"], second["attempt"]) == ("q1", 1, 2)
    assert first["answer"]["tool_calls"][0]["result"]["entities"][0]["display_name"] == "LoRA"


def test_file_of_an_earlier_run_is_not_overwritten(tmp_path):
    out = tmp_path / "answers.jsonl"
    out.write_text("earlier", encoding="utf-8")
    agent = Agent()

    with pytest.raises(agent_eval.EvalError, match="--out"):
        run(question_file(tmp_path), agent, out=out)

    assert agent.requests == [] and out.read_text(encoding="utf-8") == "earlier"


def test_results_are_asked_for_and_the_day_only_when_given(tmp_path):
    agent = Agent()

    run(question_file(tmp_path), agent, repeats=1)
    run(question_file(tmp_path), agent, repeats=1, as_of=date(2026, 12, 24))

    first, second = (json.loads(request.content) for request in agent.requests)
    assert first == {"question": "Вопрос q1?", "include_tool_results": True}
    assert second["as_of"] == "2026-12-24"


def test_every_grade_is_sent_to_the_trace_of_its_answer(tmp_path):
    class Scores(Tracing):
        sent = []

        def score(self, *score, environment):
            self.sent.append((*score, environment))

    agent = Agent(ok(answer("LoRA растёт.", trace_id="t1")), ok(answer("DPO.", trace_id="t2")))

    run(question_file(tmp_path), agent, repeats=2, tracing=Scores())

    assert Scores.sent == [
        ("t1", "q1", True, "", "production"),
        ("t2", "q1", False, "names 0 of the call's 1 entities, 1 expected", "production"),
    ]


def test_answer_that_cannot_be_graded_is_kept_and_the_run_goes_on(tmp_path, monkeypatch):
    def broken(answer, expect):
        raise TypeError("unexpected")

    monkeypatch.setattr(agent_eval, "grade", broken)
    out = tmp_path / "answers.jsonl"
    agent = Agent()

    passed, _ = run(question_file(tmp_path, "q1", "q2"), agent, out=out, repeats=1)

    assert not passed and len(agent.requests) == 2
    first = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert first["reasons"] == ["could not be graded: TypeError: unexpected"]
    assert first["answer"]["statements"]
