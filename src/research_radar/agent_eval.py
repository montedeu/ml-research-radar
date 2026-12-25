"""The question set of the agent: ask the deployed agent, grade its answers in code.

It tests the agent and not the trends (docs/adr/0006). The agent returns the tool calls it
made with their results, so there are no expected facts to keep up to date: a question says
which call it needs, and the answer is compared with what that call returned.
"""

import json
import os
import re
import time
import unicodedata
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import anyio
import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from research_radar.agent import (
    INCOMPLETE,
    LIMITATION_REMOVED,
    NO_ANSWER,
    AgentAnswer,
    ToolCall,
    Usage,
)
from research_radar.citations import LimitationReason, bare_id, ids_in_text
from research_radar.normalize import normal_form
from research_radar.settings import (
    AGENT_LONG_PROMPT_FACTOR,
    AGENT_LONG_PROMPT_TOKENS,
    AGENT_MAX_OUTPUT_TOKENS,
    AGENT_MAX_TOOL_ROUNDS,
    AGENT_MODEL,
    AGENT_PRICES_USD_PER_MTOK,
    HISTORY_START,
)
from research_radar.tracing import DEVELOPMENT, PRODUCTION, Tracing, from_environment

QUESTIONS_PATH = Path(__file__).parent / "data" / "agent_questions.json"

# The estimate assumes the longest prompt of the lower price; it is not counted.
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


class ExpectedCall(BaseModel):
    """A tool and, for each argument that matters, the values it may have. `null` stands for
    an argument left out, "as_of-30" for the day 30 days before the date of calculation, "*"
    for anything. An argument that is not listed must be left out: a filter the question did
    not ask for changes what comes back. Only `as_of` and `limit` are free."""

    model_config = ConfigDict(extra="forbid")

    tool: str
    arguments: dict[str, list[Any]]

    def fits(self, call: ToolCall) -> bool:
        if call.is_error or call.tool != self.tool:
            return False
        as_of = call.arguments.get("as_of")
        given = {name for name, value in call.arguments.items() if value is not None}
        if given - self.arguments.keys() - {"as_of", "limit"}:
            return False
        return all(
            all(any(_same(name, part, value, as_of) for value in accepted) for part in parts)
            for name, accepted in self.arguments.items()
            for parts in [_alternatives(name, call.arguments.get(name))]
        )


class Expect(BaseModel):
    """What an answer must satisfy. The counts are lowered to what the call returned."""

    # A misspelt rule must not turn into no rule.
    model_config = ConfigDict(extra="forbid")

    calls_any: list[ExpectedCall] | None = Field(None, min_length=1)
    # The same, needed only when the answer has statements: a plain refusal passes without.
    calls_if_answered: list[ExpectedCall] | None = Field(None, min_length=1)
    names: int = 0  # entities of that call's result that the statements must name
    papers: int = 0  # papers of that call's result that the statements must cite
    months: int = 0  # months of that call's result whose count or share they must give
    declined: bool | None = False  # None: either
    reasons_any: list[LimitationReason] | None = Field(None, min_length=1)
    # Every count written in the answer must be in a tool result: nothing is added up.
    only_counts_of_tools: bool = False
    # Every number of papers must be a count the tools gave: a list counted by the model is
    # often off by one or two.
    paper_counts_of_tools: bool = False

    @model_validator(mode="after")
    def _checks_something(self) -> "Expect":
        if not (self.calls_any or self.reasons_any):
            raise ValueError("expect needs calls_any or reasons_any")
        if (self.names or self.papers or self.months) and not self.calls_any:
            raise ValueError("names, papers and months are counted in the result of calls_any")
        return self


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    text: str
    group: str
    expect: Expect


class QuestionFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    questions: list[Question]


def load(path: Path) -> QuestionFile:
    return QuestionFile.model_validate_json(path.read_bytes())


def _whole(value: Any) -> Any:
    """A number the model sent as text, which the tools accept, as a number."""
    return int(value) if isinstance(value, str) and re.fullmatch(r"[0-9]+", value) else value


def _alternatives(name: str, given: Any) -> list[Any]:
    """The parts of a web-search query joined with OR: each must be one the question means, or
    the search was for something else as well."""
    # The tool's search reads "or" in any case.
    return re.split(r"(?i)\bOR\b", given) if name == "query" and isinstance(given, str) else [given]


def _same(name: str, given: Any, accepted: Any, as_of: str | None) -> bool:
    if accepted == "*":
        return True
    if isinstance(accepted, str) and (match := re.fullmatch(r"as_of(?:-(\d+))?", accepted)):
        if as_of is None:
            return False
        day = date.fromisoformat(as_of) - timedelta(days=int(match[1] or 0))
        return given == day.isoformat()
    if name in ("entity", "query") and isinstance(given, str) and isinstance(accepted, str):
        return normal_form(given.strip(' "')) == normal_form(accepted)
    return _whole(given) == accepted


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


_HYPHEN = "[-‐‑‒–—−]"
# Endings that describe the entity and do not make another name: "LoRA-based".
_DESCRIBING = "(?:based|like|style|enhanced|augmented|powered)"


def _name_pattern(name: str) -> str | None:
    """Finds the words of the name's normal form, a plural allowed, not inside a longer Latin
    word: "RAG-системы" names RAG, "Self-RAG" and "QLoRA" are other entities."""
    words = [re.escape(word) for word in _plain(normal_form(name)).split()]
    if not words:
        return None
    return (
        rf"(?<![\w])(?<![a-z0-9]{_HYPHEN})"
        + rf"(?:{_HYPHEN}|\s+)".join(words)
        + rf"s?(?![\w+#]|\.\w|{_HYPHEN}(?!{_DESCRIBING}\b)[a-z0-9])"
    )


def _named(entities: list[dict], texts: list[str]) -> int:
    """How many of the entities the texts name."""
    spellings = [
        (normal_form(name), number)
        for number, entity in enumerate(entities)
        for name in (
            entity["display_name"],
            entity["canonical_name"],
            *entity.get("spellings", []),
        )
    ]
    # The longest first, and what it matched is taken out: "visual question answering" does
    # not name "question answering" as well.
    spellings.sort(key=lambda pair: -len(pair[0]))
    named = set()
    for text in map(_plain, texts):
        for name, number in spellings:
            if pattern := _name_pattern(name):
                text, found = re.subn(pattern, " | ", text)
                named |= {number} if found else set()
    return len(named)


_MONTHS = (
    r"(?:(?:январ|феврал|март|апрел|июн|июл|август|сентябр|октябр|ноябр|декабр)[а-я]*|ма[йея]"
    r"|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b"
)
# The years the database holds papers of: always a year. Any other number is a count.
_YEARS = "|".join(str(year) for year in range(HISTORY_START.year, HISTORY_START.year + 10))
# Days, months and years: numbers that are no count. The day and the month stand on one line,
# or the count of one month would be a day of the next ("Январь: 40", then "Февраль: 55").
_DATES = re.compile(
    r"\b(?:19|20)\d\d-(?:0[1-9]|1[0-2])(?:-\d{2})?(?!\d)"
    rf"|\b\d{{1,2}}[ \u00a0]+{_MONTHS}"
    rf"|\b(?:{_YEARS})\b",
    re.IGNORECASE,
)
# A count: a whole number, "1 234" and "1,234" being one. Not a part of a name ("GPT-4",
# "Qwen3.5"), a decimal or a percentage.
_COUNT = re.compile(
    r"(?<![\w.,])(?<![^\W\d]-)(?:\d{1,3}(?:[ ,\u00a0\u202f]\d{3})+|\d+)"
    r"(?!\w|[.,]\d|-[^\W\d]|\s?%)"
)
# "5,2 тыс.", "4.5k": a rounded count, which cannot be looked up in a result.
_ROUNDED = re.compile(r"\b\d+(?:[.,]\d+)?(?:\s?(?:тыс|млн)[а-я]*|k\b)", re.IGNORECASE)
_PERCENT = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?(?=\s?%)")
_FRACTION = re.compile(r"(?<![\w.,])0[.,](\d{2,})(?!\w|[.,]\d|\s?%)")
# Small numbers of anything say nothing about where a total came from.
_SMALL = 31


def _without_dates(text: str) -> str:
    for arxiv_id in ids_in_text(text):
        text = text.replace(arxiv_id, " ")
    return _DATES.sub(" ", text)


def _counts(text: str) -> list[int]:
    return [int(re.sub(r"\D", "", number)) for number in _COUNT.findall(_without_dates(text))]


def _numbers(value: Any) -> Iterator[int]:
    """Every whole number inside a tool call's arguments or result, in its texts too."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            yield from _numbers(item)
    elif isinstance(value, str):
        yield from _counts(value)
    elif isinstance(value, int) and not isinstance(value, bool):
        yield value


def counts_not_from_tools(answer: AgentAnswer) -> list[str]:
    known = {n for call in answer.tool_calls for n in _numbers([call.arguments, call.result])}
    known |= {(p.date_to - p.date_from).days + 1 for p in answer.periods}  # "90 days"
    text = "\n".join([*(s.text for s in answer.statements), answer.limitation or ""])
    unknown = sorted({n for n in _counts(text) if n > _SMALL} - known)
    return [*map(str, unknown), *dict.fromkeys(_ROUNDED.findall(_without_dates(text)))]


# "34 статьи", "1 580 статей", "20 самых свежих статей", "Статей: 34"; not "5 из 1580 статей"
# nor "30 дней вышли статьи".
_PAPERS = r"(?:стат(?:ья|ьи|ью|ей|ьями|ьям|ьях)|papers?|articles?)\b"
_NUMBER = r"\d{1,3}(?:[ ,\u00a0\u202f]\d{3})+(?!\d)|\d+"
_NOT_PAPERS = (
    r"(?:из|of|in|and|и|раза?|times?)\b|дн|день|сут|недел|месяц|лет|год|упомин|day|week|month|year"
)
_PAPER_COUNT = re.compile(
    rf"(?<![\w.,-])({_NUMBER})(?:\s+(?!{_NOT_PAPERS})[^\W\d][\w.-]*){{0,3}}\s+{_PAPERS}"
    rf"|{_PAPERS}\s*[:—–-]\s*({_NUMBER})(?!\w|\.\d)"
)
# Fields that count papers. The lengths of lists and the limits are not among them, and the
# total of any tool but the search counts entities.
_COUNT_FIELDS = {"mentions", "mentions_last", "mentions_previous"}
_COUNT_FIELDS |= {"papers", "papers_last", "papers_previous"}


def _count_fields(value: Any, fields: set[str]) -> Iterator[int]:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in fields and isinstance(item, int):
                yield item
            else:
                yield from _count_fields(item, fields)
    elif isinstance(value, list):
        for item in value:
            yield from _count_fields(item, fields)


def paper_counts_not_from_tools(answer: AgentAnswer) -> list[str]:
    known: set[int] = set()
    for call in answer.tool_calls:
        searched = {"total", "returned"} if call.tool == "search_papers" else set()
        known.update(_count_fields(call.result, _COUNT_FIELDS | searched))
    text = "\n".join([*(s.text for s in answer.statements), answer.limitation or ""])
    found = _PAPER_COUNT.findall(_plain(_without_dates(text)))
    written = dict.fromkeys(int(re.sub(r"\D", "", before or after)) for before, after in found)
    return [str(number) for number in written if number not in known]


def _months_given(months: list[dict], text: str) -> int:
    """How many of the months have their mentions or their share in the text. Each figure
    written stands for one month; whether it stands beside the right one is not checked."""
    text = _without_dates(text)
    counts = _counts(text)
    percents = [Decimal(written.replace(",", ".")) for written in _PERCENT.findall(text)]
    # A share as the tool writes it: 0.0275.
    percents += [Decimal(f"0.{digits}").scaleb(2) for digits in _FRACTION.findall(text)]

    def near(month: dict) -> list[Decimal]:
        # Within half of the last place written: a share is rounded in an answer.
        share = Decimal(str(month["share"] or 0)) * 100
        found = [
            p for p in percents if abs(p - share) <= Decimal("0.5").scaleb(p.as_tuple().exponent)
        ]
        return sorted(found, key=lambda p: abs(p - share))

    # First the months given by both figures: "1,2% (45 papers)" is one month and not two.
    both = [m for m in months if m["mentions"] in counts and near(m)]
    given = 0
    for month in [*both, *(m for m in months if m not in both)]:
        by_share, by_count = near(month), month["mentions"] in counts
        if by_share:
            percents.remove(by_share[0])
        if by_count:
            counts.remove(month["mentions"])
        given += bool(by_share) or by_count
    return given


def _merged(results: list[dict]) -> dict:
    """The fitting calls differ in the limit or in the wording: what they found, together."""
    entities = {
        (entity["canonical_name"], entity.get("entity_type")): entity
        for result in results
        for entity in result.get("entities") or []
    }
    papers = {bare_id(p["arxiv_id"]): p for result in results for p in result.get("papers") or []}
    windows = next((result["windows"] for result in results if result.get("windows")), None)
    return {
        "entities": list(entities.values()),
        "papers": list(papers.values()),
        "windows": windows,
    }


def _compare(answer: AgentAnswer, expect: Expect, result: dict) -> list[str]:
    """The answer against what the expected call returned."""
    reasons = []
    texts = [statement.text for statement in answer.statements]
    entities = result.get("entities") or []
    # Each statement on its own, so that no name is put together from two of them.
    named = _named(entities, texts)
    if named < (wanted := min(expect.names, len(entities))):
        reasons.append(f"names {named} of the call's {len(entities)} entities, {wanted} expected")

    found = {bare_id(paper["arxiv_id"]) for paper in result.get("papers") or []}
    cited = {citation.arxiv_id for s in answer.statements for citation in s.citations} & found
    if len(cited) < (wanted := min(expect.papers, len(found))):
        reasons.append(f"cites {len(cited)} of the call's {len(found)} papers, {wanted} expected")

    # A name under two types has two histories; either is an answer.
    histories = [
        [month for month in entity.get("months", []) if month["mentions"]] for entity in entities
    ] or [[]]
    given, months = max(
        ((_months_given(months, "\n".join(texts)), months) for months in histories),
        key=lambda pair: (pair[0], len(pair[1])),
    )
    if given < (wanted := min(expect.months, len(months))):
        reasons.append(f"gives {given} of the call's {len(months)} months, {wanted} expected")

    if windows := result.get("windows"):
        periods = [period.model_dump(mode="json") for period in answer.periods]
        if any(windows[name] not in periods for name in ("last", "previous")):
            reasons.append("the periods named are not the windows of the expected call")
    return reasons


def grade(answer: AgentAnswer, expect: Expect) -> list[str]:
    """Why the answer fails; empty when it passes."""
    limitation = answer.limitation or ""
    # The agent's own words in place of an answer it failed to write, or of a limitation
    # that cited an invented paper: without statements that is no refusal.
    if not answer.statements and limitation.startswith((NO_ANSWER, LIMITATION_REMOVED)):
        return [f"the agent produced no answer: {' '.join(answer.violations)}".rstrip(": ")]
    reasons = []
    if answer.violations:
        reasons.append(f"not verified: {' '.join(answer.violations)}")
    if INCOMPLETE in limitation:
        reasons.append("the data was not gathered completely")

    results = []
    expected_calls = expect.calls_any or (expect.calls_if_answered if answer.statements else None)
    if expected_calls:
        needed = max(expect.names, expect.papers)
        fitting = [
            call
            for call in answer.tool_calls
            if any(expected.fits(call) for expected in expected_calls)
            # A call that asked for less than the question needs would lower the bar.
            and (_whole(call.arguments.get("limit")) or needed) >= needed
        ]
        results = [call.result for call in fitting if isinstance(call.result, dict)]
        if not results:
            made = "; ".join(_described(call) for call in answer.tool_calls) or "none"
            reasons.append(f"the expected call was not made; calls: {made}")
    filled = [r for r in results if r.get("entities") or r.get("papers")]

    if results and not filled and expect.declined is False:
        # Nothing to report is a fact of the data that day; the right answer says so.
        too_long = any(result.get("max_window_days") for result in results)
        fitting_reasons = (
            {"history_too_short"} if too_long else {"nothing_found", "incomplete_data"}
        )
        if not answer.declined or not fitting_reasons & set(answer.limitation_reasons):
            reasons.append("the expected call returned nothing, and the answer does not say so")
    else:
        if expect.declined is not None and answer.declined != expect.declined:
            got = f"declined: {limitation}" if answer.declined else "got statements"
            reasons.append(f"expected {'a refusal' if expect.declined else 'an answer'}, {got}")
        elif filled:
            reasons += _compare(answer, expect, _merged(filled))
    if expect.reasons_any and not set(expect.reasons_any) & set(answer.limitation_reasons):
        given = ", ".join(answer.limitation_reasons) or "none"
        reasons.append(f"expected the reason {' or '.join(expect.reasons_any)}, given: {given}")
    if expect.paper_counts_of_tools and (miscounted := paper_counts_not_from_tools(answer)):
        reasons.append(f"numbers of papers that no tool gave: {', '.join(miscounted)}")
    if expect.only_counts_of_tools and (invented := counts_not_from_tools(answer)):
        reasons.append(f"counts that no tool returned: {', '.join(invented)}")
    return reasons


def _described(call: ToolCall) -> str:
    arguments = ", ".join(f"{k}={v}" for k, v in call.arguments.items() if v is not None)
    return f"{call.tool}({arguments})" + (" failed" if call.is_error else "")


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
    input_price, output_price = AGENT_PRICES_USD_PER_MTOK[AGENT_MODEL]
    return calls * (input_tokens * input_price + output_tokens * output_price) / Decimal(10**6)


def _spent_on(usage: Usage) -> Decimal:
    """What one answer cost, not less. `usage` sums its model calls: when the sum is over
    the boundary of the long price, which call passed it is not known."""
    cost = _cost(1, usage.input_tokens, usage.output_tokens)
    return cost * (AGENT_LONG_PROMPT_FACTOR if usage.input_tokens > AGENT_LONG_PROMPT_TOKENS else 1)


def _request_estimate() -> Decimal:
    """Of one request, from the agent's limits: an estimate, since nothing caps the prompt
    in tokens."""
    return _cost(MAX_MODEL_CALLS, AGENT_LONG_PROMPT_TOKENS, AGENT_MAX_OUTPUT_TOKENS)


def _print_plan(questions: list[Question], repeats: int, max_usd: Decimal) -> None:
    for question in questions:
        print(f"{question.id} [{question.group}] {question.text}")
    requests = len(questions) * repeats
    print(f"\n{requests} requests ({len(questions)} questions, {repeats} times each).")
    print(
        f"Estimate: ${requests * _request_estimate():.2f} with {AGENT_MODEL}, at"
        f" {MAX_MODEL_CALLS} model calls a request, each with {AGENT_LONG_PROMPT_TOKENS:,} input"
        f" and {AGENT_MAX_OUTPUT_TOKENS:,} output tokens. The prompt size is assumed, not"
        f" counted; a longer prompt costs {AGENT_LONG_PROMPT_FACTOR} times more. The run stops at"
        f" --max-usd {max_usd:.2f}."
    )


def _evaluate(
    questions: list[Question],
    as_of: date | None,
    repeats: int,
    max_usd: Decimal,
    log: Callable[[dict], None],
    tracing: Tracing,
    environment: str,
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
                body = {"question": question.text, "include_tool_results": True}
                answer = ask(body | ({"as_of": as_of.isoformat()} if as_of else {}))
                doubtful = []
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
                    try:
                        reasons = grade(answer, question.expect)
                    except Exception as error:  # the answer is paid for: keep it and go on
                        reasons = [f"could not be graded: {type(error).__name__}: {error}"]
                    tracing.score(
                        answer.trace_id,
                        question.id,
                        not reasons,
                        "; ".join(reasons),
                        environment=environment,
                    )
                    if not question.expect.only_counts_of_tools:
                        doubtful = counts_not_from_tools(answer)
                outcomes.append(not reasons)
                print(f"  {question.id} {attempt}: {'; '.join(reasons) or 'ok'}", flush=True)
                # Not a failure: a difference the agent worked out is no invention. To be read.
                if doubtful:
                    print(f"    to check, no tool returned: {', '.join(doubtful)}")
                given = None if isinstance(answer, Failure) else answer.model_dump(mode="json")
                log({"id": question.id, "attempt": attempt, "reasons": reasons, "answer": given})
            finished += 1
            passed += all(outcomes)
            print(f"{question.id}: {'passed' if all(outcomes) else 'FAILED'}", flush=True)
    finally:
        anyio.run(tracing.send)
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
    as_of: date | None = None,
    out: Path | None = None,
    path: Path = QUESTIONS_PATH,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
    environ: Mapping[str, str] = os.environ,
    tracing: Tracing | None = None,
) -> bool:
    """`radar agent-eval`. False when a question failed; True also for a plan alone.
    Raises EvalError when the set cannot be run."""
    if AGENT_MODEL not in AGENT_PRICES_USD_PER_MTOK:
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
        print("Nothing was asked. Run again with --confirm to ask (paid).")
        return True

    token = environ.get("AGENT_TOKEN", "")
    if not token:
        raise EvalError("AGENT_TOKEN is not set")
    if token != token.strip():
        raise EvalError("AGENT_TOKEN has spaces or a line end around it")

    def log(record: dict) -> None:
        if out:
            with out.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

    if out:
        try:
            out.open("x").close()  # before anything is paid for
        except OSError as error:
            raise EvalError(f"--out {out}: {error.strerror}") from error
    tracing = tracing or from_environment(environ)
    with client or httpx.Client() as http:
        passed = _evaluate(
            questions,
            as_of,
            repeats,
            max_usd,
            log,
            tracing,
            # Only an agent on this machine may be asked over http (_check_url).
            PRODUCTION if url.lower().startswith("https:") else DEVELOPMENT,
            lambda body: _ask(http, url, token, body, sleep),
        )
    return passed
