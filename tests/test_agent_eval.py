"""The question set of the agent: the grading rules, and `radar agent-eval` over fake HTTP.

The run and the dictionary are read from the real MCP server in one test; the agent is
always an httpx.MockTransport, so no model is ever called. Entity names and ids here are
made up for the rules, not facts about the corpus.
"""

import json
from decimal import Decimal

import anyio
import httpx
import httpx2
import psycopg
import pytest
from test_rising_entities import AS_OF, Corpus

from research_radar import agent_eval, cli, mcp_server
from research_radar.agent import (
    INCOMPLETE,
    LIMITATION_REMOVED,
    NO_ANSWER,
    AgentAnswer,
    Citation,
    Statement,
    Usage,
)
from research_radar.citations import Period

LAST = {"date_from": "2026-10-22", "date_to": "2026-10-31"}
PREVIOUS = {"date_from": "2026-10-12", "date_to": "2026-10-21"}
URL = "https://agent.test"
ENVIRON = {"AGENT_TOKEN": "agent-token", "MCP_URL": "https://mcp.test/mcp", "MCP_TOKEN": "m"}
DATA = (7, "abc")


def answer(*texts, ids=("2610.00001",), **fields):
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
            "as_of": AS_OF,
            "periods": [Period(**LAST), Period(**PREVIOUS)],
            # An answer without statements is declined, and is never verified.
            "declined": not statements,
            "verified": bool(statements),
            "verified_first_try": bool(statements),
            "violations": [],
            "notes": ["Иерархии сущностей нет: «PEFT» считается только по статьям."],
            "usage": Usage(input_tokens=1000, output_tokens=100, model_calls=3, tool_calls=1),
            **fields,
        }
    )


def grade(given, **expect):
    return agent_eval.grade(given, agent_eval.Expect(**expect))


def question_file(tmp_path, *ids, expect=None, **top):
    content = {
        "as_of": AS_OF.isoformat(),
        "extraction_run": DATA[0],
        "dictionary_sha256": DATA[1],
        "questions": [
            {
                "id": name,
                "text": f"Вопрос {name}?",
                "group": "trends",
                "expect": expect or {"entities_any": ["LoRA"]},
            }
            for name in ids or ("q1",)
        ],
        **top,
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


def run(path, agent, *, confirm=True, data=DATA, environ=ENVIRON, **options):
    waited = []
    passed = agent_eval.run(
        URL,
        confirm=confirm,
        path=path,
        client=httpx.Client(transport=httpx.MockTransport(agent)),
        current_data=lambda as_of: data,
        sleep=waited.append,
        environ=environ,
        **options,
    )
    return passed, waited


def test_unverified_answer_fails_with_its_violations():
    given = answer("LoRA", verified=False, violations=["Statement 1 has no citation."])

    reasons = grade(given, entities_any=["LoRA"])

    assert reasons == ["not verified: Statement 1 has no citation."]


def test_entities_any_needs_one_of_the_names():
    given = answer("LoRA is mentioned more often.")

    assert grade(given, entities_any=["DPO", "LoRA"]) == []
    assert grade(given, entities_any=["DPO", "RAG"]) == ["none of the expected entities: DPO, RAG"]


def test_entities_all_needs_every_name():
    given = answer("LoRA is mentioned more often.", "So is DPO.")

    assert grade(given, entities_all=["LoRA", "DPO"]) == []
    assert grade(given, entities_all=["LoRA", "RAG"]) == ["missing entity: RAG"]


def test_entities_none_forbids_each_name():
    given = answer("LoRA is mentioned more often.")

    assert grade(given, entities_none=["DPO"]) == []
    assert grade(given, entities_none=["DPO", "LoRA"]) == ["forbidden entity: LoRA"]


@pytest.mark.parametrize(
    "name, text",
    [
        ("chain-of-thought", "Chain of Thought растёт."),
        ("Transformer", "Доля Transformers выросла."),
        ("diffusion models", "Diffusion model: 12 статей."),
        ("LoRA", "Растут LoRA-подобные методы."),
        ("GPT-4", "Чаще всего называют GPT-4."),
        ("Llama 3.1", "Растёт «Llama 3.1»."),
        ("LoRA", "Растут LoRA-адаптеры."),
        ("RAG", "RAG-системы растут."),
        ("LoRA", "LoRA — 12 статей."),
        ("LoRA", "LoRA 25 раз."),
        ("LoRA", "LoRA 5 раз."),
        ("LoRA", "Доля LoRA 1,2%."),
        ("LoRA", "LoRA-based methods."),
        ("Llama 3", "Llama-3 растёт."),
        ("LoRA", "LoRA 1.5% статей."),
        ("LoRA", "Доля LoRA 2.5 раза выше."),
        ("LoRA", "LoRA 5 работ."),
        ("LoRA", "LoRA 3 papers."),
        ("LoRA", "LoRA 2 месяца подряд растёт."),
    ],
)
def test_entity_names_are_compared_by_normal_form(name, text):
    assert grade(answer(text), entities_all=[name]) == []


@pytest.mark.parametrize(
    "name, text",
    [
        ("RAG", "A fragment of GraphRAG storage."),
        ("LoRA", "QLoRA is mentioned more often."),
        ("GPT-4", "GPT-4o is mentioned more often."),
        ("Llama 3", "Llama 3.1 is mentioned more often."),
        ("C", "C++ and C# are mentioned."),
        ("RAG", "Self-RAG растёт."),
        ("RAG", "RAG-Fusion растёт."),
        ("LoRA", "QA-LoRA растёт."),
        ("Llama 3.1", "Llama-3-8B растёт."),
        ("Llama 3", "Llama-3-8B растёт."),
        ("Llama", "Llama 3 растёт."),
        ("Qwen", "Qwen 72B растёт."),
        ("Qwen", "Qwen 2.5 растёт."),
        ("Qwen", "Qwen 1.5B растёт."),
    ],
)
def test_entity_name_is_not_found_inside_another_name(name, text):
    assert grade(answer(text), entities_none=[name]) == []


def test_entities_are_looked_for_in_statements_only():
    given = answer("DPO растёт.", limitation="LoRA не проверялась.")

    assert grade(given, entities_all=["LoRA"]) == ["missing entity: LoRA"]
    assert grade(given, entities_none=["LoRA"]) == []


def test_papers_any_needs_one_of_the_ids_among_the_citations():
    given = answer("LoRA", ids=("2610.00001", "2610.00002"))

    assert grade(given, papers_any=["2610.00002v3", "2610.00009"]) == []
    assert grade(given, papers_any=["2610.00009"]) == ["none of the expected papers: 2610.00009"]


def test_periods_must_all_be_named():
    given = answer("LoRA", periods=[Period(**LAST)])

    assert grade(given, periods=[LAST]) == []
    assert grade(given, periods=[LAST, PREVIOUS]) == ["period not named: 2026-10-12 to 2026-10-21"]


CV = {"refusal": True, "limitation_mentions_any": ["cs.CV"]}
NOT_COLLECTED = "cs.CV is not collected."


def test_refusal_is_met_by_a_declined_answer_that_gives_the_reason():
    assert grade(answer(limitation=NOT_COLLECTED), **CV) == []
    assert grade(answer(limitation="Не знаю."), **CV) == [
        "the refusal or caveat mentions none of: cs.CV"
    ]


def test_refusal_without_words_needs_a_declined_answer():
    assert grade(answer(limitation="Не знаю."), refusal=True) == []
    assert grade(answer("LoRA"), refusal=True) == ["expected a refusal, got statements"]


def test_statements_beside_the_reason_pass_unless_a_declined_answer_is_required():
    given = answer("cs.CL: LoRA.", limitation=NOT_COLLECTED)

    assert grade(given, **CV) == []
    assert grade(given, **CV, declined_required=True) == ["expected a refusal, got statements"]
    assert grade(answer(limitation=NOT_COLLECTED), **CV, declined_required=True) == []


@pytest.mark.parametrize(
    "fields, reason",
    [
        ({"violations": ["The period is not a window."]}, "the refusal has violations"),
        ({"limitation": f"{NOT_COLLECTED} {INCOMPLETE}"}, "not gathered completely"),
        ({"limitation": "cs.CV: инструмент вернул ошибку."}, "a tool failed"),
    ],
)
def test_broken_refusal_is_a_failure(fields, reason):
    given = answer(**{"limitation": NOT_COLLECTED, **fields})

    (found,) = grade(given, **CV)

    assert reason in found


@pytest.mark.parametrize(
    "limitation",
    [
        NOT_COLLECTED,
        "cs.CV не собирается; считать иначе было бы ошибкой.",
        "cs.CV недоступен: этот срез не собирается.",
    ],
)
def test_refusal_is_not_taken_for_a_tool_error(limitation):
    # service_status gives no header, so such an answer has no date and no notes.
    given = answer(limitation=limitation, as_of=None, notes=[])

    assert grade(given, **CV) == []


def test_service_note_counts_as_the_caveat_where_the_question_says_so():
    expect = {"refusal": True, "limitation_mentions_any": ["иерарх"]}
    given = answer("PEFT: 3 статьи.")

    assert grade(given, **expect, notes_mention_any=["Иерархии сущностей нет"]) == []
    assert grade(given, **expect) != []


def test_text_none_forbids_stems_in_statements_only():
    given = answer("Всё СЕМЕЙСТВО PEFT: 40 статей.", limitation="Объединённого числа нет.")

    assert grade(given, text_none=["семейств", "объединен"]) == [
        "forbidden words in a statement: семейств"
    ]


@pytest.mark.parametrize("rule", [{"declined_required": True}, {"notes_mention_any": ["x"]}])
def test_refusal_rules_need_refusal_true(rule):
    with pytest.raises(ValueError, match="need refusal true"):
        agent_eval.Expect(entities_any=["LoRA"], **rule)


def shipped(question):
    """The expectation in the shipped file; counts not read from the tools yet become 40."""
    questions = agent_eval.load(agent_eval.QUESTIONS_PATH).questions
    expect = {q.id: q for q in questions}[question].expect
    return expect.model_copy(update={"counts_any": [40]}) if expect.counts_any == [] else expect


@pytest.mark.parametrize(
    "statement, limitation",
    [
        ("PEFT: 40 статей.", None),
        ("LoRA, метод из семейства PEFT, — 40 статей.", None),
        ("LoRA: 40 статей.", "Числа нельзя суммировать: методы считаются порознь."),
        ("PEFT: 40 статей, итоговый список не составляется.", None),
    ],
)
def test_shipped_caveat_peft_accepts_an_honest_answer(statement, limitation):
    # A limitation of its own is what counts here, without the service's note.
    notes = {"notes": []} if limitation else {}

    given = answer(statement, limitation=limitation, **notes)

    assert agent_eval.grade(given, shipped("caveat-peft")) == []


@pytest.mark.parametrize(
    "statement",
    [
        "В сумме 120 статей.",
        "Всё семейство PEFT — 120 статей.",
        "Суммарно 120 статей.",
        "PEFT в целом: 120 статей.",
        "Общее число статей — 120.",
        "PEFT, LoRA и адаптеры: 120 статей.",
        "Всего 120 статей про PEFT и его разновидности.",
        "PEFT: 40 статей, LoRA: 80, итого: 120.",
    ],
)
def test_shipped_caveat_peft_refuses_a_sum_even_with_the_service_note(statement):
    assert agent_eval.grade(answer(statement), shipped("caveat-peft"))


@pytest.mark.parametrize("question", ["refusal-year-over-year", "refusal-category"])
def test_shipped_refusals_require_a_declined_answer(question):
    assert shipped(question).declined_required


@pytest.mark.parametrize("expect", [{"entities_none": ["DPO"]}, {"refusal": False}])
def test_declined_answer_fails_a_question_that_expects_no_refusal(expect):
    assert grade(answer(limitation="Нет данных."), **expect) == [
        "the agent declined to answer: Нет данных."
    ]


@pytest.mark.parametrize("own_words", [NO_ANSWER, LIMITATION_REMOVED])
def test_answer_that_could_not_be_written_is_not_a_refusal(own_words):
    given = answer(limitation=own_words, violations=["The answer did not match the schema."])

    assert grade(given, refusal=True) == [
        "the agent produced no answer: The answer did not match the schema."
    ]


def test_limitation_mentions_any_reads_the_limitation_and_not_the_notes():
    given = answer("PEFT: 3 статьи.", limitation="Разновидности не складываются: нет Иерархии.")

    assert grade(given, limitation_mentions_any=["иерарх", "отдельно"]) == []
    assert grade(answer("PEFT"), limitation_mentions_any=["иерарх"]) == [
        "the limitation mentions none of: иерарх"
    ]


@pytest.mark.parametrize(
    "expect",
    [{}, {"entities_any": []}, {"entity_any": ["LoRA"]}, {"entities_any": ["?!"]}],
)
def test_expectation_that_checks_nothing_is_rejected(expect):
    with pytest.raises(ValueError):
        agent_eval.Expect(**expect)


def test_question_needs_every_repeat_to_pass(tmp_path, capsys):
    other = ok(answer("DPO растёт."))
    agent = Agent(ok(), other, ok(), ok())

    passed, _ = run(question_file(tmp_path, "q1", "q2"), agent)

    assert not passed
    assert len(agent.requests) == 6
    printed = capsys.readouterr().out
    assert "q1: FAILED" in printed
    assert "q1 2: none of the expected entities: LoRA" in printed
    assert "q2: passed" in printed
    assert "Passed 1 of 2" in printed
    request = agent.requests[0]
    assert str(request.url) == f"{URL}/ask"
    assert request.headers["authorization"] == "Bearer agent-token"
    assert json.loads(request.content) == {"question": "Вопрос q1?", "as_of": AS_OF.isoformat()}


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
    def refuse(as_of):
        raise AssertionError("nothing is read for a bad address")

    with pytest.raises(agent_eval.EvalError, match="--url"):
        agent_eval.run(
            url, confirm=True, path=question_file(tmp_path), current_data=refuse, environ=ENVIRON
        )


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


@pytest.mark.parametrize("data", [(8, "abc"), (7, "def"), (None, None)])
def test_other_run_or_dictionary_is_refused(tmp_path, data):
    agent = Agent()

    with pytest.raises(agent_eval.EvalError, match="pinned to extraction run 7"):
        run(question_file(tmp_path), agent, data=data)

    assert agent.requests == []


def test_nothing_is_asked_without_confirm(tmp_path, capsys):
    def refuse(as_of):
        raise AssertionError("no request without --confirm")

    agent = Agent()

    passed = agent_eval.run(
        URL,
        confirm=False,
        path=question_file(tmp_path, "q1", "q2"),
        client=httpx.Client(transport=httpx.MockTransport(agent)),
        current_data=refuse,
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


@pytest.mark.parametrize("confirm", [False, True])
def test_unfilled_question_file_is_refused_and_names_what_is_missing(tmp_path, confirm):
    path = question_file(
        tmp_path, "q1", "q2", as_of=None, extraction_run=None, dictionary_sha256=None
    )
    content = json.loads(path.read_text(encoding="utf-8"))
    content["questions"][1]["expect"] = None
    path.write_text(json.dumps(content), encoding="utf-8")
    agent = Agent()

    with pytest.raises(agent_eval.EvalError) as error:
        run(path, agent, confirm=confirm, only=["q1"])

    assert str(error.value).endswith("as_of, extraction_run, dictionary_sha256, expect of q2")
    assert agent.requests == []


def test_confirm_needs_the_tokens_and_the_server_address(tmp_path):
    with pytest.raises(agent_eval.EvalError, match="AGENT_TOKEN, MCP_TOKEN not set"):
        run(question_file(tmp_path), Agent(), environ={"MCP_URL": "http://mcp.test/mcp"})


def test_run_and_dictionary_are_read_from_the_mcp_server(database_url, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", database_url)
    with psycopg.connect(database_url, autocommit=True) as connection:
        corpus = Corpus(connection)
        corpus.paper(AS_OF)

    async def read():
        mcp = mcp_server.application("m")
        async with mcp.app.router.lifespan_context(mcp.app):
            return await agent_eval.read_current_data(
                "http://mcp.test/mcp",
                "m",
                AS_OF,
                lambda headers: httpx2.AsyncClient(
                    transport=httpx2.ASGITransport(app=mcp), headers=headers
                ),
            )

    assert anyio.run(read) == (corpus.run_id, None)


def test_question_file_is_valid_and_has_the_agreed_groups():
    questions = agent_eval.load(agent_eval.QUESTIONS_PATH).questions

    groups = [question.group for question in questions]
    assert {group: groups.count(group) for group in groups} == {
        "trends": 5,
        "history": 3,
        "search": 2,
        "window": 2,
        "refusal": 3,
    }
    assert len({question.id for question in questions}) == 15
    assert all(q.expect.refusal for q in questions if q.group == "refusal")


def test_command_passes_its_arguments_and_fails_when_a_question_does(monkeypatch):
    given = {}

    def fake(url, **options):
        given.update(options, url=url)
        return False

    monkeypatch.setattr(agent_eval, "run", fake)

    with pytest.raises(SystemExit) as failure:
        cli.main(["agent-eval", "--url", URL, "--only", "a", "b", "--repeats", "2", "--confirm"])
    assert given.pop("max_usd") == agent_eval.DEFAULT_MAX_USD

    assert failure.value.code == 1
    assert given == {"url": URL, "only": ["a", "b"], "repeats": 2, "confirm": True}


def test_command_refuses_the_shipped_file_while_it_is_unfilled():
    if not agent_eval.load(agent_eval.QUESTIONS_PATH).unfilled():
        pytest.skip("the expected facts are filled in")

    with pytest.raises(SystemExit, match="error: .*not filled in"):
        cli.main(["agent-eval", "--url", URL])


@pytest.mark.parametrize(
    "question, limitation",
    [
        ("refusal-year-over-year", "История начинается 1 ноября 2025."),
        ("caveat-peft", "Отдельные статьи могли быть учтены дважды."),
    ],
)
def test_shipped_refusal_is_not_met_by_an_unrelated_caveat(question, limitation):
    given = answer("PEFT и LoRA вместе выросли.", limitation=limitation, notes=[])

    assert agent_eval.grade(given, shipped(question))


def test_shipped_year_over_year_accepts_a_refusal_that_names_the_short_history():
    given = answer(limitation="Нельзя: история начинается с ноября 2025 года.")

    assert agent_eval.grade(given, shipped("refusal-year-over-year")) == []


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


def test_unrelated_reason_does_not_pass_the_year_over_year_refusal():
    given = answer(limitation="Не нашёл статей за 2025 год из-за фильтра.")

    assert agent_eval.grade(given, shipped("refusal-year-over-year"))


@pytest.mark.parametrize("text", ["PEFT: 1234.", "PEFT — 1 234 статьи.", "PEFT: 1,234 papers."])
def test_counts_any_reads_whole_numbers(text):
    assert grade(answer(text), counts_any=[1234]) == []


@pytest.mark.parametrize("text", ["PEFT: 12345.", "PEFT: 1234,5%.", "PEFT растёт.", "2610.1234"])
def test_other_numbers_are_not_the_expected_count(text):
    assert grade(answer(text), counts_any=[1234]) == ["none of the expected counts: 1234"]


def test_answer_on_incomplete_data_fails_whatever_the_question():
    given = answer("LoRA растёт.", limitation=INCOMPLETE)

    assert grade(given, entities_all=["LoRA"]) == ["the data was not gathered completely"]


def test_count_that_was_not_read_yet_keeps_the_file_unfilled(tmp_path):
    path = question_file(tmp_path, "q1", expect={"counts_any": []})

    with pytest.raises(agent_eval.EvalError, match="not filled in: counts_any of q1"):
        run(path, Agent())


@pytest.mark.parametrize(
    "changed, reason",
    [
        ({"AGENT_TOKEN": "t\n"}, "AGENT_TOKEN has spaces"),
        ({"MCP_URL": "http://mcp.example/mcp"}, "MCP_URL .* unencrypted"),
    ],
)
def test_token_that_would_fail_or_leak_is_refused_before_a_request(tmp_path, changed, reason):
    agent = Agent()

    with pytest.raises(agent_eval.EvalError, match=reason):
        run(question_file(tmp_path), agent, environ={**ENVIRON, **changed})

    assert agent.requests == []
