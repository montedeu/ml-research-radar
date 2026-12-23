"""The agent over HTTP, with the real MCP server in the same process and a scripted model.

Both applications run in one event loop: the MCP server's session manager and the agent's
requests must share it. The corpus and its patched thresholds are those of the
rising_entities tests.
"""

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import anyio
import httpx2
import psycopg
import pytest
from anthropic.types import TextBlock, ThinkingBlock, ToolUseBlock
from test_rising_entities import AS_OF, Corpus, rising_lora

from research_radar import agent, agent_server, growth, mcp_server
from research_radar.agent import AnthropicAgentModel, Reply, Turn
from research_radar.citations import DraftAnswer, DraftStatement, Period
from research_radar.header import NOTES

TOKEN = "test-token"
AGENT_TOKEN = "test-agent-token"
LAST = Period(date_from="2026-10-22", date_to="2026-10-31")
PREVIOUS = Period(date_from="2026-10-12", date_to="2026-10-21")
INVENTED = "2610.99999"


@pytest.fixture
def paper(database_url, monkeypatch):
    """A rising LoRA in the database; the id of one of its papers."""
    monkeypatch.setattr(growth, "DEFAULT_MIN_MENTIONS", 3)
    monkeypatch.setattr(growth, "DEFAULT_NEW_MAX_PREVIOUS", 2)
    monkeypatch.setenv("DATABASE_URL", database_url)
    with psycopg.connect(database_url, autocommit=True) as connection:
        last, _ = rising_lora(Corpus(connection))
    return last[0]


def tool_turn(name="rising_entities", **arguments):
    if name == "rising_entities":
        arguments = {"window_days": 10, **arguments}
    content = [
        ThinkingBlock(type="thinking", thinking="", signature="signed"),
        ToolUseBlock(type="tool_use", id="toolu_1", name=name, input=arguments),
    ]
    return Turn(content, "tool_use", 100, 10)


def done_turn():
    return Turn([TextBlock(type="text", text="Enough.")], "end_turn", 100, 10)


def draft(*ids, periods=(LAST, PREVIOUS), as_of=AS_OF):
    return DraftAnswer(
        statements=[DraftStatement(text="LoRA is mentioned more often.", arxiv_ids=list(ids))],
        limitation=None,
        as_of=as_of,
        periods=list(periods),
    )


class FakeModel:
    """Plays the scripted turns and drafts (None is an unparsed one) and keeps what it saw."""

    def __init__(self, turns, drafts):
        self.turns = list(turns)
        self.drafts = list(drafts)
        self.gathered = []
        self.answered = []

    async def gather(self, system, messages, tools):
        self.gathered.append((system, list(messages), tools))
        return self.turns.pop(0)

    async def answer(self, system, messages):
        self.answered.append((system, list(messages)))
        draft = self.drafts.pop(0)
        return Reply(draft, draft.model_dump_json() if draft else "not json", 1000, 100)


@asynccontextmanager
async def served(model, factory=None, **application):
    """A client of the agent's HTTP application; the MCP server behind it is the real one."""
    mcp = mcp_server.application(TOKEN)
    async with mcp.app.router.lifespan_context(mcp.app):
        app = agent_server.application(
            model=model,
            mcp_url="http://mcp.test/mcp",
            mcp_token=TOKEN,
            token=AGENT_TOKEN,
            **application,
            http_client_factory=factory
            or (
                lambda headers: httpx2.AsyncClient(
                    transport=httpx2.ASGITransport(app=mcp), headers=headers
                )
            ),
        )
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),
            base_url="http://agent.test",
            headers={"Authorization": f"Bearer {AGENT_TOKEN}"},
        ) as client:
            yield client


def post(model, body, factory=None):
    async def run():
        async with served(model, factory) as client:
            return await client.post("/ask", json=body)

    return anyio.run(run)


def ask(model, question="What rises in cs.CL?"):
    response = post(model, {"question": question, "as_of": AS_OF.isoformat()})
    assert response.status_code == 200, response.text
    return response.json()


def tool_results(model):
    """The tool results the model saw, over the whole gathering conversation."""
    _, messages, _ = model.gathered[-1]
    return [
        block
        for message in messages
        if message["role"] == "user" and isinstance(message["content"], list)
        for block in message["content"]
    ]


def test_question_gets_an_answer_with_confirmed_citations(paper):
    model = FakeModel([tool_turn(), done_turn()], [draft(f"{paper}v2")])

    answer = ask(model)

    assert answer["statements"] == [
        {
            "text": "LoRA is mentioned more often.",
            "citations": [{"arxiv_id": paper, "url": f"https://arxiv.org/abs/{paper}"}],
            "confirmed": True,
        }
    ]
    assert (answer["verified"], answer["verified_first_try"]) == (True, True)
    assert answer["violations"] == []
    assert answer["limitation"] is None
    assert answer["as_of"] == AS_OF.isoformat()
    assert answer["periods"] == [LAST.model_dump(mode="json"), PREVIOUS.model_dump(mode="json")]
    assert answer["notes"] == NOTES
    # The tools are the server's own list, and the answer sees their results as data.
    system, messages, tools = model.gathered[0]
    assert {tool["name"] for tool in tools} == {
        "service_status",
        "search_papers",
        "rising_entities",
    }
    ((_, (data,)),) = model.answered
    assert paper in data["content"]
    # The turn goes back to the model exactly as it came, thinking block included.
    second = model.gathered[1][1]
    assert second[1]["content"] == tool_turn().content
    assert model.gathered[1][0] == system
    assert model.gathered[1][2] == tools


def test_invented_citation_is_fixed_once_and_the_answer_is_verified_on_the_second_try(paper):
    model = FakeModel([tool_turn(), done_turn()], [draft(INVENTED), draft(paper)])

    answer = ask(model)

    assert (answer["verified"], answer["verified_first_try"]) == (True, False)
    assert answer["violations"] == []
    assert answer["statements"][0]["confirmed"]
    _, fix = model.answered[1]
    assert [message["role"] for message in fix] == ["user", "assistant", "user"]
    assert INVENTED in fix[-1]["content"]


def test_answer_still_wrong_after_the_fix_is_marked_and_returned(paper):
    wrong = draft(
        INVENTED,
        as_of="2026-10-30",
        periods=(Period(**{**LAST.model_dump(), "date_from": "2026-10-23"}), PREVIOUS),
    )
    model = FakeModel([tool_turn(), done_turn()], [wrong, wrong])

    answer = ask(model)

    assert (answer["verified"], answer["verified_first_try"]) == (False, False)
    assert not answer["statements"][0]["confirmed"]
    assert len(answer["violations"]) == 3
    # What no tool computed is not shown, even in an unverified answer.
    assert answer["as_of"] == AS_OF.isoformat()
    assert answer["periods"] == [PREVIOUS.model_dump(mode="json")]


def test_model_is_not_called_a_third_time_to_answer(paper):
    model = FakeModel([done_turn()], [draft(INVENTED), draft(INVENTED), draft(paper)])

    ask(model)

    assert len(model.answered) == 2


def test_answer_that_never_parses_is_empty_and_says_so(paper):
    model = FakeModel([done_turn()], [None, None])

    answer = ask(model)

    assert answer["statements"] == []
    assert answer["limitation"] == agent.NO_ANSWER
    assert (answer["verified"], answer["verified_first_try"]) == (False, False)
    assert len(model.answered) == 2


def test_answer_with_nothing_in_it_says_there_is_no_answer(paper):
    nothing = DraftAnswer(statements=[], limitation=" ", as_of=None, periods=[])
    model = FakeModel([done_turn()], [nothing, nothing])

    answer = ask(model)

    assert answer["limitation"] == agent.NO_ANSWER
    assert not answer["verified"]


def test_unparsed_answer_spends_the_only_fix(paper):
    model = FakeModel([tool_turn(), done_turn()], [None, draft(paper)])

    answer = ask(model)

    assert (answer["verified"], answer["verified_first_try"]) == (True, False)


def test_fix_that_does_not_parse_leaves_the_first_answer_marked(paper):
    model = FakeModel([tool_turn(), done_turn()], [draft(paper, INVENTED), None])

    answer = ask(model)

    assert not answer["verified"]
    assert not answer["statements"][0]["confirmed"]
    assert INVENTED in answer["violations"][0]


def test_day_of_the_request_replaces_the_day_the_model_asked_for(paper):
    model = FakeModel([tool_turn(as_of="2026-01-01"), done_turn()], [draft(paper)])

    answer = ask(model)

    assert answer["verified"]
    (result,) = tool_results(model)
    assert json.loads(result["content"])["header"]["as_of"] == AS_OF.isoformat()


def test_tool_rounds_stop_at_the_limit_and_the_answer_uses_what_was_found(paper):
    model = FakeModel([tool_turn() for _ in range(7)], [draft(paper)])

    answer = ask(model)

    assert len(model.gathered) == 6
    assert answer["usage"]["tool_calls"] == 6
    assert answer["verified"]


def test_tool_error_reaches_the_model_and_is_not_evidence(paper):
    failing = [
        tool_turn(limit=0),
        tool_turn("drop_tables"),
        tool_turn(direction="up", window_days="abc"),
        done_turn(),
    ]
    model = FakeModel(failing, [draft(paper), draft(paper)])

    answer = ask(model)

    bad_limit, unknown, bad_arguments = tool_results(model)
    assert bad_arguments["is_error"] and "window_days" in bad_arguments["content"]
    assert bad_limit["is_error"] and "limit must be from 1 to 50" in bad_limit["content"]
    assert unknown["is_error"] and "drop_tables" in unknown["content"]
    assert not answer["verified"]
    assert not answer["statements"][0]["confirmed"]
    assert answer["as_of"] is None
    assert answer["notes"] == []


def test_refusal_without_statements_is_verified_and_has_a_limitation(paper):
    refusal = DraftAnswer(
        statements=[], limitation="cs.RO is not collected.", as_of=None, periods=[]
    )
    model = FakeModel([done_turn()], [refusal])

    answer = ask(model, "What rises in cs.RO?")

    assert answer["verified"]
    assert answer["statements"] == []
    assert answer["limitation"] == "cs.RO is not collected."
    assert len(model.answered) == 1


def test_prompt_tells_a_year_is_two_half_years(paper):
    model = FakeModel([done_turn()], [draft(paper), draft(paper)])

    ask(model)

    system, _, _ = model.gathered[0]
    assert "two half-years" in system
    assert "window_days=182" in system
    assert model.answered[0][0] == system


def test_usage_counts_every_model_call(paper):
    model = FakeModel([tool_turn(), done_turn()], [draft(INVENTED), draft(paper)])

    answer = ask(model)

    assert answer["usage"] == {
        "input_tokens": 2200,
        "output_tokens": 220,
        "model_calls": 4,
        "tool_calls": 1,
    }


@pytest.mark.parametrize(
    "body, reason",
    [
        ({"question": "  "}, "empty"),
        ({"question": "x" * 1001}, "longer than 1000"),
        ({}, "question"),
        ({"question": "x", "as_of": "yesterday"}, "as_of"),
    ],
)
def test_blank_and_long_questions_are_rejected(database_url, body, reason):
    model = FakeModel([], [])

    response = post(model, body)

    assert response.status_code == 422
    assert reason in response.json()["error"]
    assert model.gathered == []


def test_unreachable_model_or_server_gives_the_error_type_only(paper):
    class Unreachable(FakeModel):
        async def gather(self, system, messages, tools):
            raise ConnectionError("secret-host:443 refused")

    def refused(request):
        raise httpx2.ConnectError("secret-host:443 refused")

    def no_server(headers):
        return httpx2.AsyncClient(transport=httpx2.MockTransport(refused), headers=headers)

    for response, error in (
        (post(Unreachable([], []), {"question": "q"}), "ConnectionError"),
        (post(FakeModel([], []), {"question": "q"}, no_server), "ConnectError"),
    ):
        assert response.status_code == 502
        assert response.json() == {"error": error}


def test_health_answers(database_url):
    async def run():
        async with served(FakeModel([], [])) as client:
            return await client.get("/health")

    assert anyio.run(run).text == "ok"


def test_requests_to_the_api_are_built_from_the_settings():
    sent = []
    usage = SimpleNamespace(
        input_tokens=5,
        output_tokens=7,
        cache_creation_input_tokens=None,
        cache_read_input_tokens=3,
    )
    replies = [
        ("tool_use", []),
        ("end_turn", [TextBlock(type="text", text=draft("2610.00001").model_dump_json())]),
        ("max_tokens", [TextBlock(type="text", text='{"statements": [')]),
        ("end_turn", [TextBlock(type="text", text="{}")]),
    ]

    async def create(**request):
        sent.append(request)
        stop_reason, content = replies.pop(0)
        return SimpleNamespace(content=content, stop_reason=stop_reason, usage=usage)

    model = AnthropicAgentModel(SimpleNamespace(messages=SimpleNamespace(create=create)))
    tools = [{"name": "t", "description": "", "input_schema": {"type": "object"}}]

    async def run():
        return (
            await model.gather("system", [], tools),
            await model.answer("system", []),
            await model.answer("system", []),
            await model.answer("system", []),
        )

    turn, parsed, cut_off, wrong = anyio.run(run)

    assert (turn.stop_reason, turn.input_tokens, turn.output_tokens) == ("tool_use", 8, 7)
    assert parsed.draft == draft("2610.00001")
    assert cut_off.draft is None
    assert wrong.draft is None
    gather, answer = sent[:2]
    assert gather["model"] == "claude-haiku-5-5"
    assert gather["thinking"] == {"type": "adaptive"}
    assert gather["tools"] == tools
    assert gather["output_config"] == {"effort": "medium"}
    assert "tools" not in answer
    schema = answer["output_config"]["format"]["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"statements", "limitation", "as_of", "periods"}
