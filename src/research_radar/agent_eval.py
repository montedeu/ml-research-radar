"""The question set of the agent: ask the deployed agent, grade its answers in code.

It tests the agent (the tool, its parameters, a faithful answer), not the trends
(docs/adr/0006): the expected facts are read from the same tools for one day of
calculation, one extraction run and one dictionary, and hold for those only.
"""

import os
import re
import time
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

import anyio
import httpx
import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from research_radar.agent import INCOMPLETE, LIMITATION_REMOVED, NO_ANSWER, AgentAnswer, Usage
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
# price is LONG_PROMPT_FACTOR times higher. A model that is not here cannot be estimated.
# Source: https://platform.claude.com/docs/en/models/haiku-5-5/overview
PRICES_USD_PER_MTOK = {"claude-haiku-5-5": (Decimal("0.10"), Decimal("0.50"))}
ASSUMED_PROMPT_TOKENS = 100_000
LONG_PROMPT_FACTOR = 5
# Every tool round, then the answer and its fix.
MAX_MODEL_CALLS = AGENT_MAX_TOOL_ROUNDS + 2

# Above the 300 seconds Cloud Run gives a request of the agent: giving up earlier would
# lose an answer that is paid for.
REQUEST_TIMEOUT_SECONDS = 310
MAX_RATE_LIMIT_WAITS = 10
# The agent's limit is per minute, so no wait needs to be longer.
MAX_WAIT_SECONDS = 60
# A run of failures means the service is down, and each may have cost money.
MAX_FAILURES_IN_A_ROW = 3
MAX_REPEATS = 5
# Of one run: what earlier runs spent is not known here. The ceiling is all the agent may spend
# (CLAUDE.md), and the default is under it, since the last request can cost more than estimated.
DEFAULT_MAX_USD = Decimal("4.50")
CEILING_USD = Decimal(5)


class EvalError(Exception):
    """The set cannot be run, or running it on would tell nothing."""


class Expect(BaseModel):
    """What an answer must satisfy. A rule that is absent is not checked.

    With `refusal` true the limitation must hold one of `limitation_mentions_any` (or the
    service's notes one of `notes_mention_any`), declined or not; statements are allowed
    unless `declined_required`. Without the words the answer must be declined.

    `counts_any` are the numbers the tools give, one of which the statements must name: an
    invented total then fails whatever its wording. Empty means not read from the tools yet."""

    # A misspelt rule must not turn into no rule.
    model_config = ConfigDict(extra="forbid")

    entities_any: list[str] | None = Field(None, min_length=1)
    entities_all: list[str] | None = Field(None, min_length=1)
    entities_none: list[str] | None = Field(None, min_length=1)
    papers_any: list[str] | None = Field(None, min_length=1)
    periods: list[Period] | None = Field(None, min_length=1)
    text_none: list[str] | None = Field(None, min_length=1)  # stems, in the statements
    counts_any: list[int] | None = None
    refusal: bool | None = None
    declined_required: bool = False
    limitation_mentions_any: list[str] | None = Field(None, min_length=1)
    notes_mention_any: list[str] | None = Field(None, min_length=1)

    @field_validator("entities_any", "entities_all", "entities_none")
    @classmethod
    def _named(cls, names: list[str] | None) -> list[str] | None:
        for name in names or []:
            if not any(character.isalnum() for character in name):
                raise ValueError(f"entity {name!r} has no letters or digits")
        return names

    @model_validator(mode="after")
    def _checks_something(self) -> "Expect":
        if not self.model_dump(exclude_defaults=True):
            raise ValueError("expect has no rule")
        if self.refusal is not True and (self.declined_required or self.notes_mention_any):
            raise ValueError("declined_required and notes_mention_any need refusal true")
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
        return missing + [
            f"expect of {q.id}" if q.expect is None else f"counts_any of {q.id}"
            for q in self.questions
            if q.expect is None or q.expect.counts_any == []
        ]


def load(path: Path) -> QuestionFile:
    return QuestionFile.model_validate_json(path.read_bytes())


_HYPHEN = "[-‐‑‒–—−]"
# Latin endings that describe the entity and do not make another name: "LoRA-based".
_DESCRIBING = "(?:based|like|style)"
# What follows a name as its version or size: "Llama 3 8B". Numbers of two digits and more
# are left to be counts.
# A digit before "%", "раз", "стат..." or another counted word is a number of something. The
# group is atomic: "1.5%" must not be read as the version "1" before ".5%".
_COUNTED = (
    r"раз|стат|работ|публикац|аннотац|упоминан|процент|пункт|дн|недел|месяц|год|лет"
    r"|papers?|articles?|abstracts?|mentions?|times|percent|days?|weeks?|months?|years?"
)
_VERSION = (
    r"(?>v?\d(?!\d)(?:\.\d+)*[a-z]?|\d+(?:\.\d+)?[bmk])"
    rf"(?!\w|[.,]\d|\s*%|\s+(?:{_COUNTED}))"
)


# The answer does not carry the errors of its tool calls, so only a limitation that names
# one can be seen. A bare "ошибк" would also catch "adding them up would be a mistake", and a
# bare "недоступ" the right refusal "cs.CV is unavailable: it is not collected".
_TOOL_ERRORS = [
    "ошибка инструмент",
    "ошибку инструмент",
    "ошибки инструмент",
    "ошибкой инструмент",
    "вернул ошибк",
    "вернули ошибк",
    "не удалось получить",
    "инструмент недоступ",
    "инструменты недоступ",
    "сервис недоступ",
    "сервер недоступ",
    "временно недоступ",
    "tool error",
]


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")


def _mentions(name: str, text: str) -> bool:
    """Whether the text names the entity, as whole words of its normal form, a plural
    allowed, and not as a part of a longer name. A hyphen joins a Latin word or a number
    into one name ("Self-RAG", "RAG-Fusion"), a Cyrillic word it does not ("RAG-системы")."""
    words = [re.escape(word) for word in _plain(normal_form(name)).split()]
    pattern = (
        rf"(?<!\w)(?<![a-z0-9]{_HYPHEN})"
        + rf"(?:{_HYPHEN}|\s+)".join(words)
        + r"s?(?![\w+#]|\.\w)"
        + rf"(?!{_HYPHEN}(?!{_DESCRIBING}\b)[a-z0-9])"
        + rf"(?!\s+{_VERSION})"
    )
    return re.search(pattern, _plain(text)) is not None


def _holds(text: str, words: list[str] | None) -> bool:
    return any(_plain(word) in _plain(text) for word in words or [])


def _counts(text: str) -> set[int]:
    """The whole numbers of the text, "1 234" and "1,234" being one; no decimals."""
    found = re.findall(r"(?<![\w.,])(?:\d{1,3}(?:[ ,]\d{3})+|\d+)(?!\w|[.,]\d)", _plain(text))
    return {int(re.sub("[ ,]", "", number)) for number in found}


def _refusal_reasons(answer: AgentAnswer, expect: Expect) -> list[str]:
    reasons = []
    if expect.declined_required and not answer.declined:
        reasons.append("expected a refusal, got statements")
    words = [*(expect.limitation_mentions_any or []), *(expect.notes_mention_any or [])]
    fitting = _holds(answer.limitation or "", expect.limitation_mentions_any) or _holds(
        "\n".join(answer.notes), expect.notes_mention_any
    )
    if words and not fitting:
        reasons.append(f"the refusal or caveat mentions none of: {', '.join(words)}")
    elif not words and not answer.declined and not expect.declined_required:
        reasons.append("expected a refusal, got statements")
    # With statements the violations are reported as "not verified".
    if answer.declined and answer.violations:
        reasons.append(f"the refusal has violations: {' '.join(answer.violations)}")
    if _holds(answer.limitation or "", _TOOL_ERRORS):
        reasons.append("a tool failed: that is no reason to refuse")
    return reasons


def grade(answer: AgentAnswer, expect: Expect) -> list[str]:
    """Why the answer fails; empty when it passes."""
    violations = " ".join(answer.violations)
    limitation = answer.limitation or ""
    # The agent's own words in place of an answer it failed to write, or of a limitation
    # that cited an invented paper: without statements that is no refusal.
    if not answer.statements and limitation.startswith((NO_ANSWER, LIMITATION_REMOVED)):
        return [f"the agent produced no answer: {violations}".rstrip(": ")]
    if expect.refusal is True:
        reasons = _refusal_reasons(answer, expect)
    else:
        if answer.declined:
            return [f"the agent declined to answer: {limitation}"]
        reasons = []
        words = expect.limitation_mentions_any
        if words and not _holds(limitation, words):
            reasons.append(f"the limitation mentions none of: {', '.join(words)}")
    # A declined answer is never verified: there is no statement to verify.
    if not answer.declined and not answer.verified:
        reasons.insert(0, f"not verified: {violations}")

    if INCOMPLETE in limitation:
        reasons.append("the data was not gathered completely")
    counts = set().union(*(_counts(statement.text) for statement in answer.statements))
    if expect.counts_any and answer.statements and not counts & set(expect.counts_any):
        reasons.append(f"none of the expected counts: {', '.join(map(str, expect.counts_any))}")

    # Each statement on its own, so that no name is put together from two of them.
    def named(name: str) -> bool:
        return any(_mentions(name, statement.text) for statement in answer.statements)

    if expect.entities_any and not any(map(named, expect.entities_any)):
        reasons.append(f"none of the expected entities: {', '.join(expect.entities_any)}")
    reasons += [f"missing entity: {name}" for name in expect.entities_all or [] if not named(name)]
    reasons += [f"forbidden entity: {name}" for name in expect.entities_none or [] if named(name)]
    reasons += [
        f"forbidden words in a statement: {stem}"
        for stem in expect.text_none or []
        if any(_holds(statement.text, [stem]) for statement in answer.statements)
    ]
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


@dataclass
class Failure:
    """Why there is no answer, and whether the request may have been paid for."""

    reason: str
    paid: bool = True


def _ask(
    client: httpx.Client,
    url: str,
    token: str,
    body: dict,
    sleep: Callable[[float], None],
) -> AgentAnswer | Failure:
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
            return Failure(f"no response: {type(error).__name__}")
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
        # A 429 is the agent's refusal to start: no model was called.
        return Failure(f"HTTP {status}{detail}", paid=status != 429)
    try:
        return AgentAnswer.model_validate_json(response.content)
    except ValidationError:
        return Failure("the response is not an agent answer")


def _cost(calls: int, input_tokens: int, output_tokens: int) -> Decimal:
    input_price, output_price = PRICES_USD_PER_MTOK[AGENT_MODEL]
    return calls * (input_tokens * input_price + output_tokens * output_price) / Decimal(10**6)


def _spent_on(usage: Usage) -> Decimal:
    """What one answer cost, not less. `usage` sums its model calls: when the sum is over
    the boundary of the long price, which call passed it is not known."""
    cost = _cost(1, usage.input_tokens, usage.output_tokens)
    return cost * (LONG_PROMPT_FACTOR if usage.input_tokens > ASSUMED_PROMPT_TOKENS else 1)


def _request_estimate() -> Decimal:
    """Of one request, from the agent's limits: an estimate, since nothing caps the prompt
    in tokens."""
    return _cost(MAX_MODEL_CALLS, ASSUMED_PROMPT_TOKENS, AGENT_MAX_OUTPUT_TOKENS)


def _print_plan(questions: list[Question], repeats: int, max_usd: Decimal) -> None:
    for question in questions:
        print(f"{question.id} [{question.group}] {question.text}")
    requests = len(questions) * repeats
    print(f"\n{requests} requests ({len(questions)} questions, {repeats} times each).")
    print(
        f"Estimate: ${requests * _request_estimate():.2f} with {AGENT_MODEL}, at"
        f" {MAX_MODEL_CALLS} model calls a request, each with {ASSUMED_PROMPT_TOKENS:,} input"
        f" and {AGENT_MAX_OUTPUT_TOKENS:,} output tokens. The prompt size is assumed, not"
        f" counted; a longer prompt costs {LONG_PROMPT_FACTOR} times more. The run stops at"
        f" --max-usd {max_usd:.2f}."
    )


def _evaluate(
    questions: list[Question],
    as_of: date,
    repeats: int,
    max_usd: Decimal,
    ask: Callable[[dict], AgentAnswer | Failure],
) -> bool:
    """Ask and print question by question; the summary is printed however the run ends."""
    answers: list[AgentAnswer] = []
    estimate = _request_estimate()
    spent = Decimal(0)
    unanswered = failures_in_a_row = passed = finished = 0
    try:
        for question in questions:
            outcomes = []
            for attempt in range(1, repeats + 1):
                if failures_in_a_row >= MAX_FAILURES_IN_A_ROW:
                    raise EvalError(
                        f"stopped after {failures_in_a_row} requests in a row without an answer"
                    )
                if spent + estimate > max_usd:
                    raise EvalError(
                        f"stopped: ${spent:.4f} spent, and the next request, estimated at"
                        f" ${estimate:.3f}, could pass --max-usd {max_usd:.2f}"
                    )
                answer = ask({"question": question.text, "as_of": as_of.isoformat()})
                if isinstance(answer, Failure):
                    reasons = [answer.reason]
                    failures_in_a_row += 1
                    if answer.paid:
                        unanswered += 1
                        spent += estimate
                else:
                    failures_in_a_row = 0
                    answers.append(answer)
                    spent += _spent_on(answer.usage)
                    reasons = grade(answer, question.expect)
                outcomes.append(not reasons)
                print(f"  {question.id} {attempt}: {'; '.join(reasons) or 'ok'}", flush=True)
            finished += 1
            passed += all(outcomes)
            print(f"{question.id}: {'passed' if all(outcomes) else 'FAILED'}", flush=True)
    finally:
        _print_summary(answers, spent, unanswered)
        print(f"Passed {passed} of {len(questions)} questions, {repeats} times each.")
        if finished < len(questions):
            print(f"Not finished: {', '.join(q.id for q in questions[finished:])}.")
    return passed == len(questions)


def _print_summary(answers: list[AgentAnswer], spent: Decimal, unanswered: int) -> None:
    print()
    if stated := [answer for answer in answers if answer.statements]:
        first = sum(answer.verified_first_try for answer in stated)
        print(
            "Answers with statements that passed the citation check at the first try:"
            f" {first} of {len(stated)} ({first / len(stated):.0%})."
        )
    input_tokens = sum(answer.usage.input_tokens for answer in answers)
    output_tokens = sum(answer.usage.output_tokens for answer in answers)
    print(
        f"Spent: ${spent:.4f}. Answers used {input_tokens} input and {output_tokens} output tokens."
    )
    if unanswered:
        print(
            f"Requests without an answer: {unanswered}, each counted at the estimate of"
            f" ${_request_estimate():.3f}."
        )


def _check_url(url: str, name: str = "--url") -> None:
    """Before anything is sent: the token goes with every request."""
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL as error:
        raise EvalError(f"{name} {url!r} is not an address: {error}") from error
    local = parsed.host in ("localhost", "127.0.0.1", "::1")
    if not parsed.host or parsed.scheme not in ("https", "http"):
        raise EvalError(f"{name} {url!r} must be an https:// address")
    if parsed.scheme == "http" and not local:
        raise EvalError(f"{name} {url!r} would send the token unencrypted; use https://")
    if parsed.query or parsed.fragment:
        raise EvalError(f"{name} {url!r} must have no query or fragment")


def run(
    url: str,
    *,
    only: list[str] | None = None,
    repeats: int = 3,
    max_usd: Decimal = DEFAULT_MAX_USD,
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
    _check_url(url)
    if not 1 <= repeats <= MAX_REPEATS:
        raise EvalError(f"--repeats must be from 1 to {MAX_REPEATS}, got {repeats}")
    if not (max_usd.is_finite() and 0 < max_usd <= CEILING_USD):
        raise EvalError(f"--max-usd must be above 0 and at most {CEILING_USD}, got {max_usd}")
    try:
        file = load(path)
    except (OSError, ValidationError) as error:
        raise EvalError(f"{path.name}: {error}") from error
    ids = [question.id for question in file.questions]
    if unknown := [name for name in only or [] if name not in ids]:
        raise EvalError(f"no question {', '.join(unknown)}; there are: {', '.join(ids)}")
    questions = [q for q in file.questions if not only or q.id in only]
    if not confirm:
        _print_plan(questions, repeats, max_usd)
    # The whole file, with --only too: a half-filled set is not the set.
    if missing := file.unfilled():
        raise EvalError(f"{path.name} is not filled in: {', '.join(missing)}")
    if not confirm:
        print("Nothing was asked. Run again with --confirm to ask (paid).")
        return True

    needed = ("AGENT_TOKEN", "MCP_URL", "MCP_TOKEN")
    if unset := [name for name in needed if not environ.get(name)]:
        raise EvalError(f"{', '.join(unset)} not set")
    if padded := [name for name in needed if environ[name] != environ[name].strip()]:
        raise EvalError(f"{', '.join(padded)} has spaces or a line end around it")
    _check_url(environ["MCP_URL"], "MCP_URL")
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
            max_usd,
            lambda body: _ask(http, url, environ["AGENT_TOKEN"], body, sleep),
        )
