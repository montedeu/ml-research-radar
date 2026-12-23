"""The agent as a deployed service: the bearer token, the minute limit, the output cap, the
environment it needs. The MCP server is the real one; no question here reads the database."""

import sys
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest
from anthropic.types import TextBlock, ToolUseBlock
from test_agent import AGENT_TOKEN, TOKEN, FakeModel, done_turn, served

from research_radar import agent_server
from research_radar.agent import AnthropicAgentModel
from research_radar.citations import DraftAnswer, DraftStatement
from research_radar.settings import AGENT_MAX_OUTPUT_TOKENS, AGENT_REQUESTS_PER_MINUTE

QUESTION = {"question": "What rises in cs.RO?"}
REFUSAL = DraftAnswer(statements=[], limitation="Not collected.", as_of=None, periods=[])
NEEDED = ("ANTHROPIC_API_KEY", "AGENT_TOKEN", "MCP_URL", "MCP_TOKEN")


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def willing_model(questions=2 * AGENT_REQUESTS_PER_MINUTE):
    """A model that could answer more questions than the limit lets through."""
    return FakeModel([done_turn() for _ in range(questions)], [REFUSAL] * questions)


def session(model, scenario, **application):
    async def run():
        async with served(model, **application) as client:
            return await scenario(client)

    return anyio.run(run)


async def answered(client, times):
    for _ in range(times):
        assert (await client.post("/ask", json=QUESTION)).status_code == 200


@pytest.mark.parametrize(
    "authorization",
    [None, "", "Bearer ", "Bearer wrong", f"Bearer {AGENT_TOKEN}x", f"Bearer {TOKEN}", AGENT_TOKEN],
)
def test_ask_without_or_with_a_wrong_token_is_401_and_calls_no_model(authorization):
    model = willing_model()

    async def scenario(client):
        del client.headers["Authorization"]
        headers = {} if authorization is None else {"Authorization": authorization}
        return await client.post("/ask", json=QUESTION, headers=headers)

    response = session(model, scenario)

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert (model.gathered, model.answered) == ([], [])


def test_health_is_open_and_calls_no_model():
    model = willing_model()

    async def scenario(client):
        del client.headers["Authorization"]
        return await client.get("/health")

    response = session(model, scenario)

    assert (response.status_code, response.text) == (200, "ok")
    assert (model.gathered, model.answered) == ([], [])


def test_requests_over_the_minute_limit_get_429_and_call_no_model():
    model = willing_model()
    clock = Clock()

    async def scenario(client):
        await answered(client, AGENT_REQUESTS_PER_MINUTE)
        clock.now += 20.5
        return [await client.post("/ask", json=QUESTION) for _ in range(2)]

    refused = session(model, scenario, clock=clock)

    assert [response.status_code for response in refused] == [429, 429]
    # 39.5 seconds are left; rounded up, so that a client that waits them gets through.
    assert [response.headers["Retry-After"] for response in refused] == ["40", "40"]
    assert len(model.gathered) == len(model.answered) == AGENT_REQUESTS_PER_MINUTE == 5


def test_limit_frees_up_after_a_minute():
    model = willing_model()
    clock = Clock()

    async def scenario(client):
        await answered(client, 1)
        clock.now += 30
        await answered(client, AGENT_REQUESTS_PER_MINUTE - 1)
        clock.now += 29.9
        early = await client.post("/ask", json=QUESTION)
        clock.now += 0.1
        # The refused request took no place: the first one's is free now, and only that one.
        await answered(client, 1)
        return early, await client.post("/ask", json=QUESTION)

    early, after = session(model, scenario, clock=clock)

    assert (early.status_code, early.headers["Retry-After"]) == (429, "1")
    assert (after.status_code, after.headers["Retry-After"]) == (429, "30")


def test_rejected_requests_do_not_count_against_the_limit():
    model = willing_model()

    async def scenario(client):
        wrong = {"Authorization": "Bearer wrong"}
        for _ in range(AGENT_REQUESTS_PER_MINUTE):
            assert (await client.post("/ask", json=QUESTION, headers=wrong)).status_code == 401
            assert (await client.post("/ask", json={"question": " "})).status_code == 422
        await answered(client, AGENT_REQUESTS_PER_MINUTE)

    session(model, scenario, clock=Clock())


def test_requests_that_failed_after_the_model_was_asked_do_count():
    class Failing(FakeModel):
        async def gather(self, system, messages, tools):
            self.gathered.append(messages)
            raise ConnectionError

    model = Failing([], [])

    async def scenario(client):
        return [
            (await client.post("/ask", json=QUESTION)).status_code
            for _ in range(AGENT_REQUESTS_PER_MINUTE + 1)
        ]

    statuses = session(model, scenario, clock=Clock())

    assert statuses == [502] * AGENT_REQUESTS_PER_MINUTE + [429]
    assert len(model.gathered) == AGENT_REQUESTS_PER_MINUTE


def test_every_model_call_carries_the_output_token_cap():
    """Both kinds of call, the fix included, over a whole question."""
    invented = DraftAnswer(
        statements=[DraftStatement(text="LoRA rises.", arxiv_ids=["2610.99999"])],
        limitation=None,
        as_of=None,
        periods=[],
    )
    usage = SimpleNamespace(
        input_tokens=1,
        output_tokens=1,
        cache_creation_input_tokens=None,
        cache_read_input_tokens=None,
    )
    no_such_tool = ToolUseBlock(type="tool_use", id="toolu_1", name="nothing", input={})
    replies = [
        ("tool_use", [no_such_tool]),
        ("end_turn", [TextBlock(type="text", text="Enough.")]),
        ("end_turn", [TextBlock(type="text", text=invented.model_dump_json())]),
        ("end_turn", [TextBlock(type="text", text=REFUSAL.model_dump_json())]),
    ]
    sent = []

    async def create(**request):
        sent.append(request)
        stop_reason, content = replies.pop(0)
        return SimpleNamespace(content=content, stop_reason=stop_reason, usage=usage)

    model = AnthropicAgentModel(SimpleNamespace(messages=SimpleNamespace(create=create)))

    async def scenario(client):
        return await client.post("/ask", json=QUESTION)

    response = session(model, scenario)

    assert response.status_code == 200
    assert [request["max_tokens"] for request in sent] == [AGENT_MAX_OUTPUT_TOKENS] * 4


@pytest.fixture
def started(monkeypatch):
    """serve() with a complete environment and uvicorn replaced; what it would have run."""
    for name in NEEDED:
        monkeypatch.setenv(name, "value")
    monkeypatch.delenv("PORT", raising=False)
    # Constructing the real client is refused in tests (conftest).
    monkeypatch.setattr(agent_server, "AnthropicAgentModel", object)
    runs = []
    monkeypatch.setattr(
        agent_server.uvicorn, "run", lambda app, **options: runs.append((app, options))
    )
    return runs


@pytest.mark.parametrize("name", NEEDED)
@pytest.mark.parametrize("value", [None, ""])
def test_missing_environment_variable_stops_the_start_and_is_named(
    name, value, started, monkeypatch
):
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)

    with pytest.raises(SystemExit) as stopped:
        agent_server.serve()

    assert name in str(stopped.value)
    assert started == []


def test_server_listens_on_every_address_behind_the_token(started, monkeypatch):
    monkeypatch.setenv("PORT", "9999")

    agent_server.serve()

    ((app, options),) = started
    assert options == {"host": "0.0.0.0", "port": 9999}
    assert isinstance(app, agent_server.BearerToken)


def test_application_refuses_an_empty_token():
    with pytest.raises(SystemExit):
        agent_server.application(model=None, mcp_url="u", mcp_token="m", token="")


def test_smoke_test_of_the_agent(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import smoke_test

    def answers(health=(200, "ok"), ask=401):
        def fetch(url, data=None):
            return health if url.endswith("/health") else (ask, "")

        monkeypatch.setattr(smoke_test, "fetch", fetch)
        monkeypatch.setattr(sys, "argv", ["smoke_test.py", "https://agent.test/", "--agent"])
        smoke_test.main()

    answers()
    assert "POST /ask without a token answers 401" in capsys.readouterr().out
    for broken in ({"health": (200, "<html>")}, {"health": (503, "ok")}, {"ask": 200}):
        with pytest.raises(SystemExit):
            answers(**broken)
