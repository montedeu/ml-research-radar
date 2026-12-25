"""The agent over HTTP, behind a bearer token: POST /ask answers a question, GET /health says
it is up."""

import logging
import math
import os
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, date, datetime

import anyio
import httpx2
import uvicorn
from pydantic import BaseModel, ValidationError, field_validator
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route
from starlette.types import ASGIApp

from research_radar.agent import AgentAnswer, AgentModel, AnthropicAgentModel, answer_question
from research_radar.bearer import HEALTH_PATH, BearerToken
from research_radar.settings import (
    AGENT_MAX_QUESTION_CHARS,
    AGENT_QUESTION_TIMEOUT_SECONDS,
    AGENT_REQUESTS_PER_MINUTE,
)
from research_radar.tracing import Tracing, from_environment

log = logging.getLogger(__name__)


class Question(BaseModel):
    question: str
    as_of: date | None = None
    # The calls themselves are always in the answer; what they returned is long.
    include_tool_results: bool = False

    @field_validator("question")
    @classmethod
    def _length(cls, question: str) -> str:
        if not question.strip():
            raise ValueError("the question is empty")
        if len(question) > AGENT_MAX_QUESTION_CHARS:
            raise ValueError(f"the question is longer than {AGENT_MAX_QUESTION_CHARS} characters")
        return question

    @field_validator("as_of")
    @classmethod
    def _not_ahead(cls, as_of: date | None) -> date | None:
        today = datetime.now(UTC).date()
        if as_of is not None and as_of > today:
            raise ValueError(f"as_of {as_of} is after today, {today} (UTC)")
        return as_of


class MinuteLimit:
    """At most `limit` questions in any 60 seconds, counted in this process's memory."""

    def __init__(self, limit: int, clock: Callable[[], float]) -> None:
        self.limit = limit
        self.clock = clock
        self.taken: deque[float] = deque()

    def take(self) -> int | None:
        """Takes a place and returns None, or returns the seconds until one is free.

        Nothing here awaits, so concurrent requests cannot take the same place.
        """
        now = self.clock()
        while self.taken and now - self.taken[0] >= 60:
            self.taken.popleft()
        if len(self.taken) >= self.limit:
            return math.ceil(self.taken[0] + 60 - now)
        self.taken.append(now)
        return None


def as_text(answer: AgentAnswer) -> str:
    """The answer as a person reads it, for the list of traces."""
    lines = [
        f"{statement.text} [{', '.join(c.arxiv_id for c in statement.citations)}]"
        for statement in answer.statements
    ]
    return "\n".join([*lines, *([answer.limitation] if answer.limitation else [])])


def application(
    *,
    model: AgentModel,
    mcp_url: str,
    mcp_token: str,
    token: str,
    http_client_factory: Callable[[dict[str, str]], httpx2.AsyncClient] | None = None,
    clock: Callable[[], float] = time.monotonic,
    tracing: Tracing | None = None,
) -> ASGIApp:
    tracing = tracing or Tracing()
    if not token:
        raise SystemExit("AGENT_TOKEN is not set; the agent does not start without one")
    limit = MinuteLimit(AGENT_REQUESTS_PER_MINUTE, clock)

    async def ask(request: Request) -> Response:
        # A page on another site can post a form or plain text here without asking the
        # browser first; JSON it cannot.
        content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type != "application/json":
            return JSONResponse({"error": "Content-Type must be application/json"}, status_code=415)
        try:
            asked = Question.model_validate_json(await request.body())
        except ValidationError as error:
            reasons = "; ".join(
                f"{'.'.join(map(str, item['loc'])) or 'body'}: {item['msg']}"
                for item in error.errors()
            )
            return JSONResponse({"error": reasons}, status_code=422)
        # Only here: a request that could not reach the model takes no place (a wrong token
        # never gets this far). One that fails later keeps its place: it may have cost money.
        if (wait := limit.take()) is not None:
            return JSONResponse(
                {"error": "too many requests"},
                status_code=429,
                headers={"Retry-After": str(wait)},
            )
        try:
            # Cancels the graph, so that no further model call follows.
            with (
                tracing.step(
                    "agent",
                    "answer-question",
                    asked.question,
                    # The question set asks for the results: its traces can be told apart.
                    metadata={"with_tool_results": asked.include_tool_results},
                ) as step,
                # Inside the step, which then records a timeout and not a cancellation.
                anyio.fail_after(AGENT_QUESTION_TIMEOUT_SECONDS) as deadline,
            ):
                answer = await answer_question(
                    asked.question,
                    as_of=asked.as_of,
                    model=model,
                    mcp_url=mcp_url,
                    mcp_token=mcp_token,
                    http_client_factory=http_client_factory,
                    tracing=tracing,
                )
                answer.trace_id = step.trace_id
                step.result(
                    as_text(answer),
                    **answer.model_dump(
                        mode="json", exclude={"statements", "limitation", "tool_calls"}
                    ),
                )
        except Exception as error:
            log.exception("a question could not be answered")
            # Past the deadline whatever came out is its doing, wrapped or not.
            if deadline.cancel_called:
                return JSONResponse({"error": "TimeoutError"}, status_code=504)
            # The MCP client's task group wraps what was raised inside it. The type only:
            # a text may name hosts or keys.
            while isinstance(error, BaseExceptionGroup):
                error = error.exceptions[0]
            return JSONResponse({"error": type(error).__name__}, status_code=502)
        finally:
            await tracing.send()
        content = answer.model_dump(mode="json")
        if not asked.include_tool_results:
            for call in content["tool_calls"]:
                call["result"] = None
        return JSONResponse(content)

    async def health(request: Request) -> Response:
        return PlainTextResponse("ok")

    routes = [Route("/ask", ask, methods=["POST"]), Route(HEALTH_PATH, health, methods=["GET"])]
    return BearerToken(Starlette(routes=routes), token)


def serve() -> None:
    needed = ("ANTHROPIC_API_KEY", "AGENT_TOKEN", "MCP_URL", "MCP_TOKEN")
    if missing := [name for name in needed if not os.environ.get(name)]:
        raise SystemExit(f"{', '.join(missing)} not set; the agent does not start without them")
    # A secret stored with a newline: no header a client sends would ever match it.
    for name in ("AGENT_TOKEN", "MCP_TOKEN"):
        if os.environ[name] != os.environ[name].strip():
            raise SystemExit(f"{name} has space around it; the agent does not start with it")
    app = application(
        model=AnthropicAgentModel(),
        mcp_url=os.environ["MCP_URL"],
        mcp_token=os.environ["MCP_TOKEN"],
        token=os.environ["AGENT_TOKEN"],
        tracing=from_environment(),
    )
    # Cloud Run sets K_SERVICE; anywhere else only this machine can reach the agent.
    host = "0.0.0.0" if os.environ.get("K_SERVICE") else "127.0.0.1"
    uvicorn.run(app, host=host, port=int(os.environ.get("PORT", "8080")))
