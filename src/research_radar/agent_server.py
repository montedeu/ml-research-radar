"""The agent over HTTP: POST /ask answers a question, GET /health says it is up."""

import logging
import os
from collections.abc import Callable
from datetime import UTC, date, datetime

import httpx2
import uvicorn
from pydantic import BaseModel, ValidationError, field_validator
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from research_radar.agent import AgentModel, AnthropicAgentModel, answer_question
from research_radar.settings import AGENT_MAX_QUESTION_CHARS

log = logging.getLogger(__name__)


class Question(BaseModel):
    question: str
    as_of: date | None = None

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


def application(
    *,
    model: AgentModel,
    mcp_url: str,
    mcp_token: str,
    http_client_factory: Callable[[dict[str, str]], httpx2.AsyncClient] | None = None,
) -> Starlette:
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
        try:
            answer = await answer_question(
                asked.question,
                as_of=asked.as_of,
                model=model,
                mcp_url=mcp_url,
                mcp_token=mcp_token,
                http_client_factory=http_client_factory,
            )
        except Exception as error:
            log.exception("a question could not be answered")
            # The MCP client's task group wraps what was raised inside it. The type only:
            # a text may name hosts or keys.
            while isinstance(error, BaseExceptionGroup):
                error = error.exceptions[0]
            return JSONResponse({"error": type(error).__name__}, status_code=502)
        return JSONResponse(answer.model_dump(mode="json"))

    async def health(request: Request) -> Response:
        return PlainTextResponse("ok")

    return Starlette(
        routes=[Route("/ask", ask, methods=["POST"]), Route("/health", health, methods=["GET"])]
    )


def serve() -> None:
    needed = ("ANTHROPIC_API_KEY", "MCP_URL", "MCP_TOKEN")
    if missing := [name for name in needed if not os.environ.get(name)]:
        raise SystemExit(f"{', '.join(missing)} not set; the agent does not start without them")
    app = application(
        model=AnthropicAgentModel(),
        mcp_url=os.environ["MCP_URL"],
        mcp_token=os.environ["MCP_TOKEN"],
    )
    # This machine only: /ask spends money and has neither a token nor a rate limit (#31).
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8080")))
