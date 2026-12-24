"""The question set of the agent: ask the deployed agent, grade its answers in code.

It tests the agent (the tool, its parameters, a faithful answer), not the trends
(docs/adr/0006): the expected facts are read from the same tools for one day of
calculation, one extraction run and one dictionary, and hold for those only.
"""

import os
import re
import time
from collections.abc import Callable, Mapping
from datetime import date
from decimal import Decimal
from pathlib import Path

import anyio
import httpx
import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from research_radar.agent import LIMITATION_REMOVED, NO_ANSWER, AgentAnswer
from research_radar.citations import Period, bare_id
from research_radar.normalize import normal_form
from research_radar.settings import (
    AGENT_MAX_OUTPUT_TOKENS,
    AGENT_MAX_TOOL_ROUNDS,
    AGENT_MCP_TIMEOUT_SECONDS,
    AGENT_MODEL,
)

QUESTIONS_PATH = Path(__file__).parent / "data" / "agent_questions.json"

# USD per million tokens (input, output) for prompts up to 100,000 tokens; above that the
# price is five times higher. A model that is not here cannot be estimated.
# Source: https://platform.claude.com/docs/en/models/haiku-5-5/overview
PRICES_USD_PER_MTOK = {"claude-haiku-5-5": (Decimal("0.10"), Decimal("0.50"))}
ASSUMED_PROMPT_TOKENS = 100_000
# Every tool round, then the answer and its fix.
MAX_MODEL_CALLS = AGENT_MAX_TOOL_ROUNDS + 2

# Above the 300 seconds Cloud Run gives a request of the agent: giving up earlier would
# lose an answer that is paid for.
REQUEST_TIMEOUT_SECONDS = 310
MAX_RATE_LIMIT_WAITS = 10
# The agent's limit is per minute, so no wait needs to be longer.
MAX_WAIT_SECONDS = 60


class EvalError(Exception):
    """The set cannot be run, or running it on would tell nothing."""


class Expect(BaseModel):
    """What an answer must satisfy. A rule that is absent is not checked. With `refusal`
    true, `limitation_mentions_any` is the other way to pass besides declining."""

    # A misspelt rule must not turn into no rule.
    model_config = ConfigDict(extra="forbid")

    entities_any: list[str] | None = Field(None, min_length=1)
    entities_all: list[str] | None = Field(None, min_length=1)
    entities_none: list[str] | None = Field(None, min_length=1)
    papers_any: list[str] | None = Field(None, min_length=1)
    periods: list[Period] | None = Field(None, min_length=1)
    refusal: bool | None = None
    limitation_mentions_any: list[str] | None = Field(None, min_length=1)

    @field_validator("entities_any", "entities_all", "entities_none")
    @classmethod
    def _named(cls, names: list[str] | None) -> list[str] | None:
        for name in names or []:
            if not any(character.isalnum() for character in name):
                raise ValueError(f"entity {name!r} has no letters or digits")
        return names

    @model_validator(mode="after")
    def _checks_something(self) -> "Expect":
        if not self.model_dump(exclude_none=True):
            raise ValueError("expect has no rule")
        return self


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    text: str
    group: str
    expect: Expect | None  # None until the fact is read from the tools


class QuestionFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    as_of: date | None
    extraction_run: int | None
    dictionary_sha256: str | None
    questions: list[Question]

    def unfilled(self) -> list[str]:
        top = ("as_of", "extraction_run", "dictionary_sha256")
        missing = [name for name in top if getattr(self, name) is None]
        return missing + [f"expect of {q.id}" for q in self.questions if q.expect is None]


def load(path: Path) -> QuestionFile:
    return QuestionFile.model_validate_json(path.read_bytes())


def _mentions(name: str, text: str) -> bool:
    """Whether the text names the entity: both in normal form, as whole words. The normal
    form strips the plural of the last word of a string only, so a plural in the middle of
    a sentence is allowed here."""
    # Not a part of a longer name: "QLoRA", "GPT-4o", "Llama 3.1" for "Llama 3", "C++".
    pattern = rf"(?<!\w){re.escape(normal_form(name))}s?(?![\w+#]|\.\w)"
    return re.search(pattern, normal_form(text)) is not None


def grade(answer: AgentAnswer, expect: Expect) -> list[str]:
    """Why the answer fails; empty when it passes."""
    violations = " ".join(answer.violations)
    limitation = answer.limitation or ""
    # The agent's own words in place of an answer it failed to write, or of a limitation
    # that cited an invented paper: without statements that is no refusal.
    if not answer.statements and limitation.startswith((NO_ANSWER, LIMITATION_REMOVED)):
        return [f"the agent produced no answer: {violations}".rstrip(": ")]
    words = expect.limitation_mentions_any or []
    fitting = any(word.casefold() in limitation.casefold() for word in words)
    reasons = []
    if expect.refusal is True:
        if not answer.declined and not fitting:
            reasons.append(
                f"expected a refusal or a limitation that mentions one of: {', '.join(words)}"
                if words
                else "expected a refusal, got statements"
            )
    else:
        if answer.declined:
            return [f"the agent declined to answer: {limitation}"]
        if words and not fitting:
            reasons.append(f"the limitation mentions none of: {', '.join(words)}")
    # A declined answer is never verified: there is no statement to verify.
    if not answer.declined and not answer.verified:
        reasons.insert(0, f"not verified: {violations}")

    # Each statement on its own, so that no name is put together from two of them.
    def named(name: str) -> bool:
        return any(_mentions(name, statement.text) for statement in answer.statements)

    if expect.entities_any and not any(map(named, expect.entities_any)):
        reasons.append(f"none of the expected entities: {', '.join(expect.entities_any)}")
    reasons += [f"missing entity: {name}" for name in expect.entities_all or [] if not named(name)]
    reasons += [f"forbidden entity: {name}" for name in expect.entities_none or [] if named(name)]
    cited = {citation.arxiv_id for s in answer.statements for citation in s.citations}
    if expect.papers_any and not cited & set(map(bare_id, expect.papers_any)):
        reasons.append(f"none of the expected papers: {', '.join(expect.papers_any)}")
    reasons += [
        f"period not named: {period.date_from} to {period.date_to}"
        for period in expect.periods or []
        if period not in answer.periods
    ]
    return reasons


async def read_current_data(
    mcp_url: str,
    mcp_token: str,
    as_of: date,
    http_client_factory: Callable[[dict[str, str]], httpx2.AsyncClient] | None = None,
) -> tuple[int | None, str | None]:
    """The current extraction run and the dictionary's hash, from the header of a tool
    answer of the MCP server: the agent's answer does not carry them. No model call."""
    factory = http_client_factory or (
        lambda headers: httpx2.AsyncClient(headers=headers, timeout=AGENT_MCP_TIMEOUT_SECONDS)
    )
    async with (
        factory({"Authorization": f"Bearer {mcp_token}"}) as http_client,
        Client(streamable_http_client(mcp_url, http_client=http_client)) as mcp,
    ):
        result = await mcp.call_tool("search_papers", {"limit": 1, "as_of": as_of.isoformat()})
    if result.is_error or not result.structured_content:
        text = " ".join(block.text for block in result.content if block.type == "text")
        raise EvalError(f"the MCP server gave no header: {text}")
    header = result.structured_content["header"]
    return header["extraction_run"], header["dictionary_sha256"]


def _mcp_data(environ: Mapping[str, str]) -> Callable[[date], tuple[int | None, str | None]]:
    def current(as_of: date) -> tuple[int | None, str | None]:
        try:
            return anyio.run(read_current_data, environ["MCP_URL"], environ["MCP_TOKEN"], as_of)
        except Exception as error:
            # The MCP client's task group wraps what was raised inside it.
            while isinstance(error, BaseExceptionGroup):
                error = error.exceptions[0]
            if isinstance(error, EvalError):
                raise error from None
            raise EvalError(f"the MCP server could not be read: {type(error).__name__}") from error

    return current


def _ask(
    client: httpx.Client,
    url: str,
    token: str,
    body: dict,
    sleep: Callable[[float], None],
) -> AgentAnswer | str:
    """The answer, or why there is none. Only a 429 is asked again: the agent refused it
    before any model call, while after any other failure money may have been spent."""
    for waits in range(MAX_RATE_LIMIT_WAITS + 1):
        try:
            response = client.post(
                f"{url.rstrip('/')}/ask",
                json=body,
                headers={"Authorization": f"Bearer {token}"},
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except httpx.HTTPError as error:
            return f"no response: {type(error).__name__}"
        if response.status_code != 429 or waits == MAX_RATE_LIMIT_WAITS:
            break
        after = response.headers.get("retry-after", "")
        seconds = int(after) if after.isdecimal() else MAX_WAIT_SECONDS
        sleep(min(max(seconds, 1), MAX_WAIT_SECONDS))
    status = response.status_code
    # A wrong address or token, or a request the agent will not take: the same for every one.
    if 300 <= status < 500 and status != 429:
        raise EvalError(f"the agent at {url} answered HTTP {status}; check --url and AGENT_TOKEN")
    if status != 200:
        try:
            detail = f" ({response.json()['error']})"
        except (ValueError, KeyError, TypeError):
            detail = ""
        return f"HTTP {status}{detail}"
    try:
        return AgentAnswer.model_validate_json(response.content)
    except ValidationError:
        return "the response is not an agent answer"


def _cost(calls: int, input_tokens: int, output_tokens: int) -> Decimal:
    input_price, output_price = PRICES_USD_PER_MTOK[AGENT_MODEL]
    return calls * (input_tokens * input_price + output_tokens * output_price) / Decimal(10**6)


def _print_plan(questions: list[Question], repeats: int) -> None:
    for question in questions:
        print(f"{question.id} [{question.group}] {question.text}")
    requests = len(questions) * repeats
    most = _cost(requests * MAX_MODEL_CALLS, ASSUMED_PROMPT_TOKENS, AGENT_MAX_OUTPUT_TOKENS)
    print(f"\n{requests} requests ({len(questions)} questions, {repeats} times each).")
    print(
        f"At most ${most:.2f} with {AGENT_MODEL}: {MAX_MODEL_CALLS} model calls a request, each"
        f" with {ASSUMED_PROMPT_TOKENS:,} input and {AGENT_MAX_OUTPUT_TOKENS:,} output tokens."
        " The prompt size is assumed from the agent's limits, not counted; a longer prompt"
        " costs five times more."
    )


def _evaluate(
    questions: list[Question],
    as_of: date,
    repeats: int,
    ask: Callable[[dict], AgentAnswer | str],
) -> bool:
    """Ask and print question by question, so that a stop loses nothing that was paid for."""
    answers: list[AgentAnswer] = []
    failed_requests = passed = 0
    for question in questions:
        outcomes = []
        for attempt in range(1, repeats + 1):
            answer = ask({"question": question.text, "as_of": as_of.isoformat()})
            if isinstance(answer, str):
                failed_requests += 1
                reasons = [answer]
            else:
                answers.append(answer)
                reasons = grade(answer, question.expect)
            outcomes.append(not reasons)
            print(f"  {question.id} {attempt}: {'; '.join(reasons) or 'ok'}", flush=True)
        passed += all(outcomes)
        print(f"{question.id}: {'passed' if all(outcomes) else 'FAILED'}", flush=True)
    print(f"\nPassed {passed} of {len(questions)} questions, {repeats} times each.")
    if stated := [answer for answer in answers if answer.statements]:
        first = sum(answer.verified_first_try for answer in stated)
        print(
            "Answers with statements that passed the citation check at the first try:"
            f" {first} of {len(stated)} ({first / len(stated):.0%})."
        )
    input_tokens = sum(answer.usage.input_tokens for answer in answers)
    output_tokens = sum(answer.usage.output_tokens for answer in answers)
    print(
        f"Spent: {input_tokens} input and {output_tokens} output tokens,"
        f" ${_cost(1, input_tokens, output_tokens):.4f} at the price of prompts up to"
        f" {ASSUMED_PROMPT_TOKENS:,} tokens."
    )
    if failed_requests:
        what = (
            "request without an answer: its"
            if failed_requests == 1
            else "requests without an answer: their"
        )
        print(f"{failed_requests} {what} cost is unknown and not in this sum.")
    return passed == len(questions)


def run(
    url: str,
    *,
    only: list[str] | None = None,
    repeats: int = 3,
    confirm: bool = False,
    path: Path = QUESTIONS_PATH,
    client: httpx.Client | None = None,
    current_data: Callable[[date], tuple[int | None, str | None]] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    environ: Mapping[str, str] = os.environ,
) -> bool:
    """`radar agent-eval`. False when a question failed; True also for a plan alone.
    Raises EvalError when the set cannot be run."""
    if AGENT_MODEL not in PRICES_USD_PER_MTOK:
        raise EvalError(f"no price for {AGENT_MODEL}: add it before running the paid set")
    try:
        file = load(path)
    except (OSError, ValidationError) as error:
        raise EvalError(f"{path.name}: {error}") from error
    ids = [question.id for question in file.questions]
    if unknown := [name for name in only or [] if name not in ids]:
        raise EvalError(f"no question {', '.join(unknown)}; there are: {', '.join(ids)}")
    questions = [q for q in file.questions if not only or q.id in only]
    if not confirm:
        _print_plan(questions, repeats)
    # The whole file, with --only too: a half-filled set is not the set.
    if missing := file.unfilled():
        raise EvalError(f"{path.name} is not filled in: {', '.join(missing)}")
    if not confirm:
        print("Nothing was asked. Run again with --confirm to ask (paid).")
        return True

    needed = ("AGENT_TOKEN", "MCP_URL", "MCP_TOKEN")
    if unset := [name for name in needed if not environ.get(name)]:
        raise EvalError(f"{', '.join(unset)} not set")
    current = (current_data or _mcp_data(environ))(file.as_of)
    if current != (file.extraction_run, file.dictionary_sha256):
        raise EvalError(
            f"the expected facts are pinned to extraction run {file.extraction_run} and"
            f" dictionary {file.dictionary_sha256}, but the service now has run {current[0]}"
            f" and dictionary {current[1]}; read the facts again before running the set"
        )
    with client or httpx.Client() as http:
        return _evaluate(
            questions,
            file.as_of,
            repeats,
            lambda body: _ask(http, url, environ["AGENT_TOKEN"], body, sleep),
        )
