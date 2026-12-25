"""Tracing of the agent with the real Langfuse client and an exporter that keeps the spans here."""

import json
import threading
import time
from itertools import count

import anyio
import pytest
from anthropic.types import TextBlock, ThinkingBlock
from langfuse import Langfuse
from langfuse.span_filter import is_langfuse_span
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from test_agent import (  # noqa: F401
    AS_OF,
    INVENTED,
    FakeModel,
    done_turn,
    draft,
    paper,
    served,
    tool_turn,
)

from research_radar import agent_server, tracing
from research_radar.tracing import Tracing

_keys = count()


@pytest.fixture
def recorded():
    """Tracing that sends nowhere, and its exporter. The client is kept per public key."""
    exporter = InMemorySpanExporter()
    client = Langfuse(
        public_key=f"pk-test-{next(_keys)}",
        secret_key="sk-test",
        base_url="http://langfuse.test",
        tracer_provider=TracerProvider(),
        span_exporter=exporter,
    )
    yield Tracing(client), exporter
    client.shutdown()


def post(model, tracing, question="What rises?"):
    async def run():
        async with served(model, tracing=tracing) as client:
            body = {"question": question, "as_of": AS_OF.isoformat()}
            return await client.post("/ask", json=body)

    return anyio.run(run)


def attribute(span, name):
    return span.attributes.get(f"langfuse.observation.{name}")


def test_steps_of_a_question_are_one_trace(paper, recorded):  # noqa: F811
    tracing, exporter = recorded
    model = FakeModel([tool_turn(), done_turn()], [draft(paper)])

    answer = post(model, tracing).json()

    # Sent before the answer: Cloud Run gives no CPU after it.
    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert set(spans) == {
        "answer-question",
        "gather-data",
        "rising_entities",
        "write-answer",
        "check-citations",
    }
    root = spans.pop("answer-question")
    assert answer["trace_id"] == format(root.context.trace_id, "032x")
    assert {span.parent.span_id for span in spans.values()} == {root.context.span_id}
    assert {name: attribute(span, "type") for name, span in spans.items()} == {
        "gather-data": "generation",
        "rising_entities": "tool",
        "write-answer": "generation",
        "check-citations": "guardrail",
    }
    assert json.loads(attribute(spans["rising_entities"], "input"))["window_days"] == 10
    assert "LoRA" in attribute(spans["rising_entities"], "output")


def test_model_call_has_its_tokens_and_cost(paper, recorded):  # noqa: F811
    tracing, exporter = recorded
    post(FakeModel([done_turn()], [draft(paper), draft(paper)]), tracing)

    (written,) = [span for span in exporter.get_finished_spans() if span.name == "write-answer"]
    assert json.loads(attribute(written, "usage_details")) == {"input": 1000, "output": 100}
    # 1000 at $0.10 and 100 at $0.50 a million.
    assert json.loads(attribute(written, "cost_details")) == {"total": pytest.approx(0.00015)}


def test_cost_of_a_long_prompt_is_higher_and_of_an_unknown_model_absent():
    assert (
        tracing.cost_usd("claude-haiku-5-5", 200_000, 0)
        == 5 * tracing.cost_usd("claude-haiku-5-5", 100_000, 0) * 2
    )
    assert tracing.cost_usd("another-model", 1, 1) is None


def test_failure_is_recorded_by_its_type_only(paper, recorded):  # noqa: F811
    tracing, exporter = recorded

    class Broken(FakeModel):
        async def gather(self, system, messages, tools):
            raise ConnectionError("cannot reach secret-host.internal")

    response = post(Broken([], []), tracing)

    assert (response.status_code, response.json()) == (502, {"error": "ConnectionError"})
    spans = exporter.get_finished_spans()
    assert {span.name for span in spans} == {"gather-data", "answer-question"}
    for span in spans:
        assert "secret-host" not in span.to_json()
    (gather,) = [span for span in spans if span.name == "gather-data"]
    assert attribute(gather, "level") == "ERROR"
    assert attribute(gather, "status_message") == "ConnectionError"


def test_questions_at_the_same_time_do_not_mix(paper, recorded):  # noqa: F811
    tracing, exporter = recorded

    async def run():
        async with (
            served(Echo(paper), tracing=tracing) as client,
            anyio.create_task_group() as tasks,
        ):
            for number in range(3):
                body = {"question": f"Question {number}", "as_of": AS_OF.isoformat()}
                tasks.start_soon(lambda body=body: client.post("/ask", json=body))

    anyio.run(run)

    spans = exporter.get_finished_spans()
    roots = {span.context.trace_id: span for span in spans if span.name == "answer-question"}
    assert len(roots) == 3
    for span in spans:
        if span.name == "gather-data":
            root = roots[span.context.trace_id]
            assert json.loads(json.dumps(attribute(root, "input"))) in attribute(span, "input")


class Echo:
    """Answers every question at once, giving the others a turn in between."""

    def __init__(self, cited):
        self.cited = cited

    async def gather(self, system, messages, tools):
        await anyio.sleep(0.01)
        return done_turn()

    async def answer(self, system, messages):
        await anyio.sleep(0.01)
        return await FakeModel([], [draft(self.cited)]).answer(system, messages)


def test_answer_does_not_wait_for_a_langfuse_that_hangs(paper, monkeypatch):  # noqa: F811
    monkeypatch.setattr(tracing, "FLUSH_TIMEOUT_SECONDS", 0.05)
    release = threading.Event()

    class Hanging(Tracing):
        def __init__(self):
            super().__init__(Langfuse(public_key="pk-hang", secret_key="s", tracing_enabled=False))
            self._client.flush = lambda: release.wait(10)

    started = time.monotonic()
    try:
        response = post(FakeModel([tool_turn(), done_turn()], [draft(paper)]), Hanging())
        elapsed = time.monotonic() - started
    finally:
        release.set()

    assert response.status_code == 200
    assert elapsed < 5


def test_without_the_keys_nothing_is_recorded(paper, monkeypatch, caplog):  # noqa: F811
    def refuse(*args, **kwargs):
        raise AssertionError("no client without the keys")

    monkeypatch.setattr(tracing, "Langfuse", refuse)
    partial = {"LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_BASE_URL": "https://langfuse.test"}

    off = tracing.from_environment({})
    assert caplog.text == ""
    tracing.from_environment(partial)

    assert "LANGFUSE_SECRET_KEY not set" in caplog.text
    answer = post(FakeModel([tool_turn(), done_turn()], [draft(paper)]), off).json()
    assert (answer["verified"], answer["trace_id"]) == (True, None)


@pytest.mark.parametrize(
    "cloud, environment, revision",
    [
        ({}, "development", None),
        (
            {"K_SERVICE": "radar-agent", "K_REVISION": "radar-agent-1"},
            "production",
            "radar-agent-1",
        ),
    ],
)
def test_client_gets_the_keys_without_a_line_end_and_where_it_runs(
    monkeypatch, cloud, environment, revision
):
    given = {}
    monkeypatch.setattr(tracing, "Langfuse", lambda **options: given.update(options))

    tracing.from_environment(
        {
            "LANGFUSE_PUBLIC_KEY": "pk",
            "LANGFUSE_SECRET_KEY": "sk\n",
            "LANGFUSE_BASE_URL": "https://langfuse.test",
            **cloud,
        }
    )

    assert given == {
        "public_key": "pk",
        "secret_key": "sk",
        "base_url": "https://langfuse.test",
        "environment": environment,
        "release": revision,
        "should_export_span": is_langfuse_span,
    }


def test_score_goes_to_the_trace_of_the_answer():
    scores = []

    class Client:
        def create_score(self, **score):
            scores.append(score)

    Tracing(Client()).score("abc", "rising-methods", False, "names 0", environment="production")
    Tracing(Client()).score(None, "rising-methods", True, "", environment="production")

    assert scores == [
        {
            "trace_id": "abc",
            "name": "rising-methods",
            "value": 0.0,
            "data_type": "BOOLEAN",
            "comment": "names 0",
            "environment": "production",
        }
    ]


def test_trace_reads_as_question_and_answer_with_the_facts_beside(paper, recorded):  # noqa: F811
    tracing, exporter = recorded
    post(FakeModel([tool_turn(), done_turn()], [draft(paper)]), tracing, "What rises?")

    (root,) = [span for span in exporter.get_finished_spans() if span.name == "answer-question"]
    assert attribute(root, "input") == "What rises?"
    assert attribute(root, "output") == f"LoRA is mentioned more often. [{paper}]"
    metadata = {key: value for key, value in root.attributes.items() if ".metadata." in key}
    assert metadata["langfuse.observation.metadata.verified"] in (True, "true", "True")


def test_model_call_shows_all_it_was_given_and_the_check_what_it_found(paper, recorded):  # noqa: F811
    tracing, exporter = recorded
    post(FakeModel([tool_turn(), done_turn()], [draft(INVENTED), draft(paper)]), tracing)

    spans = sorted(exporter.get_finished_spans(), key=lambda span: span.start_time)
    first = next(span for span in spans if span.name == "gather-data")
    system, question = json.loads(attribute(first, "input"))
    assert (system["role"], question["role"]) == ("system", "user")
    assert "Entities have no hierarchy" in system["content"]
    asked = json.loads(attribute(first, "output"))
    assert asked["role"] == "assistant" and "rising_entities" in json.dumps(asked["content"])
    assert json.loads(attribute(first, "model.parameters"))["effort"] == "medium"
    checks = [json.loads(attribute(s, "output")) for s in spans if s.name == "check-citations"]
    assert [check["passed"] for check in checks] == [False, True]
    assert INVENTED in checks[0]["violations"][0]
    assert "fix-answer" in {span.name for span in spans}


def test_spans_of_other_libraries_are_not_sent(monkeypatch):
    exporter, provider = InMemorySpanExporter(), TracerProvider()
    build = tracing.Langfuse
    monkeypatch.setattr(
        tracing,
        "Langfuse",
        lambda **options: build(**options, tracer_provider=provider, span_exporter=exporter),
    )
    on = tracing.from_environment(
        {
            "LANGFUSE_PUBLIC_KEY": "pk-test-others",
            "LANGFUSE_SECRET_KEY": "sk",
            "LANGFUSE_BASE_URL": "http://langfuse.test",
        }
    )

    # As the MCP library does; the attribute makes Langfuse take it by default.
    others = provider.get_tracer("mcp-python-sdk")
    attributes = {"gen_ai.tool.name": "rising_entities"}
    with (
        on.step("agent", "answer-question", "?"),
        others.start_as_current_span("tools/call", attributes=attributes),
    ):
        pass
    anyio.run(on.send)

    assert [span.name for span in exporter.get_finished_spans()] == ["answer-question"]


def test_question_records_the_error_its_client_gets(paper, recorded, monkeypatch):  # noqa: F811
    tracing, exporter = recorded

    class Slow(FakeModel):
        async def gather(self, system, messages, tools):
            await anyio.sleep(10)

    class Wrapped(FakeModel):
        async def gather(self, system, messages, tools):
            raise ExceptionGroup("tasks", [ExceptionGroup("inner", [ConnectionError("host")])])

    wrapped = post(Wrapped([], []), tracing)
    monkeypatch.setattr(agent_server, "AGENT_QUESTION_TIMEOUT_SECONDS", 0.2)
    late = post(Slow([], []), tracing)

    assert (late.status_code, late.json()) == (504, {"error": "TimeoutError"})
    assert wrapped.json() == {"error": "ConnectionError"}
    roots = [span for span in exporter.get_finished_spans() if span.name == "answer-question"]
    assert [attribute(root, "status_message") for root in roots] == [
        "ConnectionError",
        "TimeoutError",
    ]


def test_failure_of_the_sending_does_not_lose_the_answer(paper, caplog):  # noqa: F811
    client = Langfuse(public_key="pk-broken", secret_key="s", tracing_enabled=False)

    def broken():
        raise RuntimeError("no network")

    client.flush = broken

    response = post(FakeModel([tool_turn(), done_turn()], [draft(paper)]), Tracing(client))

    assert response.status_code == 200
    assert "the trace was not sent" in caplog.text


def test_reasoning_behind_the_answer_is_recorded(paper, recorded):  # noqa: F811
    tracing, exporter = recorded

    class Thinking(FakeModel):
        async def answer(self, system, messages):
            reply = await super().answer(system, messages)
            thought = ThinkingBlock(type="thinking", thinking="Cite LoRA.", signature="signed")
            reply.content = [thought, TextBlock(type="text", text=reply.text)]
            return reply

    post(Thinking([tool_turn(), done_turn()], [draft(paper)]), tracing)

    (written,) = [span for span in exporter.get_finished_spans() if span.name == "write-answer"]
    thought, text = json.loads(attribute(written, "output"))["content"]
    assert (thought["thinking"], text["type"]) == ("Cite LoRA.", "text")
