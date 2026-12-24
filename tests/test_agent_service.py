"""The agent as a deployed service: the bearer token, the minute limit, the output cap, the
deadline, the environment it needs and its steps of the deploy. The MCP server is the real one;
no question here reads the database."""

import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest
import yaml
from anthropic.types import TextBlock, ToolUseBlock
from test_agent import AGENT_TOKEN, TOKEN, FakeModel, done_turn, served

from research_radar import agent_server
from research_radar.agent import AnthropicAgentModel, Turn
from research_radar.citations import DraftAnswer, DraftStatement
from research_radar.settings import (
    AGENT_MAX_OUTPUT_TOKENS,
    AGENT_MODEL_TIMEOUT_SECONDS,
    AGENT_QUESTION_TIMEOUT_SECONDS,
    AGENT_REQUESTS_PER_MINUTE,
)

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
    monkeypatch.delenv("K_SERVICE", raising=False)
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


@pytest.mark.parametrize(
    "service, host",
    # K_SERVICE is set by Cloud Run itself; outside it the agent answers this machine only.
    [("radar-agent", "0.0.0.0"), (None, "127.0.0.1"), ("", "127.0.0.1")],
)
def test_listening_address_depends_on_running_in_cloud_run(service, host, started, monkeypatch):
    monkeypatch.setenv("PORT", "9999")
    if service is not None:
        monkeypatch.setenv("K_SERVICE", service)

    agent_server.serve()

    ((app, options),) = started
    assert options == {"host": host, "port": 9999}
    assert isinstance(app, agent_server.BearerToken)


@pytest.mark.parametrize("name", ["AGENT_TOKEN", "MCP_TOKEN"])
@pytest.mark.parametrize("value", ["token\n", " token", "\ttoken", "token ", "   "])
def test_token_with_space_around_it_stops_the_start_and_is_named(name, value, started, monkeypatch):
    monkeypatch.setenv(name, value)

    with pytest.raises(SystemExit) as stopped:
        agent_server.serve()

    assert name in str(stopped.value)
    assert value.strip() == "" or value.strip() not in str(stopped.value)
    assert started == []


@pytest.mark.parametrize("slow_call", [1, 2])
def test_question_over_the_deadline_is_504_and_the_model_is_not_called_again(
    slow_call, monkeypatch
):
    monkeypatch.setattr(agent_server, "AGENT_QUESTION_TIMEOUT_SECONDS", 0.5)
    cancelled = []

    class Slow(FakeModel):
        async def gather(self, system, messages, tools):
            self.gathered.append(messages)
            if len(self.gathered) < slow_call:
                block = ToolUseBlock(type="tool_use", id="toolu_1", name="nothing", input={})
                return Turn([block], "tool_use", 1, 1)
            try:
                await anyio.sleep(30)
            except anyio.get_cancelled_exc_class():
                cancelled.append(True)
                raise
            return done_turn()

    model = Slow([], [REFUSAL])

    async def scenario(client):
        with anyio.fail_after(10):
            response = await client.post("/ask", json=QUESTION)
        # Time for a graph that was left running to go on.
        await anyio.sleep(0.2)
        return response

    response = session(model, scenario)

    assert (response.status_code, response.json()) == (504, {"error": "TimeoutError"})
    assert cancelled == [True]
    assert (len(model.gathered), model.answered) == (slow_call, [])


ROOT = Path(__file__).parents[1]
DEPLOY = yaml.safe_load((ROOT / ".github/workflows/deploy.yml").read_text(encoding="utf-8"))
STEPS = {step.get("name"): step for step in DEPLOY["jobs"]["deploy"]["steps"]}


def test_question_deadline_is_inside_the_cloud_run_request_timeout():
    run = STEPS["Deploy a candidate revision of the agent"]["run"]
    (request_timeout,) = re.findall(r"--timeout (\d+)", run)

    assert int(request_timeout) - 20 >= AGENT_QUESTION_TIMEOUT_SECONDS
    assert AGENT_QUESTION_TIMEOUT_SECONDS > AGENT_MODEL_TIMEOUT_SECONDS


# The deploy's own scripts, run by bash with a gcloud that only records what it was asked.
GCLOUD = """#!/bin/sh
echo "$*" >> "$CALLS"
case "$*" in
  *get-iam-policy*) [ -z "$POLICY_FAILS" ] || exit 1; echo "$POLICY" ;;
  *"describe radar-mcp --format=value"*) echo https://mcp.example ;;
  *"services describe"*format=json*) [ -z "$DESCRIBE_FAILS" ] || exit 1; echo "$SERVICE" ;;
  *"services describe"*) [ -n "$SERVICE" ] || exit 1 ;;
esac
"""


PUBLIC = '{"bindings": [{"role": "roles/run.invoker", "members": ["allUsers"]}]}'
CLOSED = '{"etag": "BwY"}'


def run_step(tmp_path, name, **environment):
    """The exit code, the gcloud calls and the step outputs, as GitHub's runner would see."""
    step = STEPS[name]
    gcloud = tmp_path / "gcloud"
    gcloud.write_text(GCLOUD)
    gcloud.chmod(0o755)
    calls, output, summary = (tmp_path / part for part in ("calls", "output", "summary"))
    for file in (calls, output, summary):
        file.write_text("")
    # What `shell: bash` runs, and what a step without it gets.
    options = ["-eo", "pipefail"] if step.get("shell") == "bash" else ["-e"]
    done = subprocess.run(
        ["bash", "--noprofile", "--norc", *options, "-c", step["run"]],
        env={
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "CALLS": str(calls),
            "GITHUB_OUTPUT": str(output),
            "GITHUB_STEP_SUMMARY": str(summary),
            "MCP_SERVICE": "radar-mcp",
            "AGENT_SERVICE": "radar-agent",
            "RUNTIME_SA": "runtime",
            "IMAGE": "image",
            "SERVICE": "",
            "DESCRIBE_FAILS": "",
            "POLICY": PUBLIC,
            "POLICY_FAILS": "",
            "UNPROVEN": "",
            **environment,
        },
        capture_output=True,
        text=True,
    )
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    return done.returncode, calls.read_text().splitlines(), outputs


def deploy_call(calls):
    (call,) = [call for call in calls if call.startswith("run deploy ")]
    return call


SERVING = '{"status": {"traffic": [{"percent": 100, "revisionName": "radar-agent-00001"}]}}'


@pytest.mark.parametrize(
    "service, outputs, no_traffic",
    [
        ("", {"serving": "", "unproven": "true"}, False),
        # A service left by a first creation that failed: no revision serves.
        ('{"status": {}}', {"serving": "", "unproven": "true"}, False),
        (SERVING, {"serving": "radar-agent-00001"}, True),
    ],
)
def test_agent_gets_no_traffic_only_next_to_a_serving_revision(
    tmp_path, service, outputs, no_traffic
):
    code, calls, written = run_step(
        tmp_path, "Deploy a candidate revision of the agent", SERVICE=service
    )

    assert (code, written) == (0, outputs)
    assert ("--no-traffic" in deploy_call(calls)) == no_traffic


@pytest.mark.parametrize(
    "name",
    ["Deploy a candidate revision of the MCP server", "Deploy a candidate revision of the agent"],
)
def test_deploy_stops_when_the_serving_revision_cannot_be_read(tmp_path, name):
    code, calls, _ = run_step(tmp_path, name, SERVICE=SERVING, DESCRIBE_FAILS="yes")

    assert code != 0
    assert not [call for call in calls if call.startswith("run deploy ")]


@pytest.mark.parametrize(
    "environment",
    # A first deploy; and a later one next to a revision that never passed the check.
    [{"SERVING": "", "UNPROVEN": "true"}, {"SERVING": "rev-1", "UNPROVEN": "true"}],
)
def test_failed_deploy_of_an_unproven_agent_takes_public_access_back(tmp_path, environment):
    step = STEPS["Undo a failed deploy of the agent"]
    code, calls, _ = run_step(tmp_path, step["name"], SERVICE=SERVING, **environment)

    assert code == 0
    assert [call for call in calls if "iam-policy-binding" in call] == [
        "run services remove-iam-policy-binding radar-agent"
        " --member=allUsers --role=roles/run.invoker --quiet"
    ]
    assert not [call for call in calls if "update-traffic" in call]
    assert "steps.agent.outputs.unproven == 'true'" in step["if"]
    assert step["env"]["UNPROVEN"] == "${{ steps.agent.outputs.unproven }}"


def test_failed_later_deploy_of_the_agent_goes_back_and_stays_public(tmp_path):
    code, calls, _ = run_step(
        tmp_path, "Undo a failed deploy of the agent", SERVICE=SERVING, SERVING="rev-1"
    )

    assert code == 0
    assert [call for call in calls if "update-traffic" in call and "rev-1=100" in call]
    assert not [call for call in calls if "iam-policy-binding" in call]


def test_serving_revision_of_a_closed_agent_is_unproven_and_keeps_the_traffic(tmp_path):
    code, calls, written = run_step(
        tmp_path, "Deploy a candidate revision of the agent", SERVICE=SERVING, POLICY=CLOSED
    )

    assert (code, written) == (0, {"serving": "radar-agent-00001", "unproven": "true"})
    assert "--no-traffic" in deploy_call(calls)


def test_agent_deploy_stops_when_its_access_cannot_be_read(tmp_path):
    code, calls, written = run_step(
        tmp_path, "Deploy a candidate revision of the agent", SERVICE=SERVING, POLICY_FAILS="yes"
    )

    assert code != 0
    assert written == {}
    assert not [call for call in calls if call.startswith("run deploy ")]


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
