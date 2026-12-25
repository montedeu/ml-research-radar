"""The agent's answer and the check of its citations in code (docs/adr/0006).

Pure functions: what the tools of one request returned goes into Evidence, and check()
compares a draft answer with it. It checks references, not the retelling of a paper.
"""

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from pydantic import BaseModel

# Haiku 5.5 may skip an optional property of a structured output, so no field has a default.

# What a limitation is about. Its text is for the reader; code compares only these.
LimitationReason = Literal[
    "not_collected",  # the slice or the source is not in the database
    "history_too_short",  # the stored history does not cover the comparison asked for
    "no_hierarchy",  # entities are not added up into broader ones
    "nothing_found",  # the tools answered, with nothing that fits
    "incomplete_data",  # a tool failed, or warned that days are not fully processed
    "out_of_scope",  # not a question about the trends of papers
    "other",
]


class Period(BaseModel):
    date_from: date
    date_to: date  # included


class DraftStatement(BaseModel):
    text: str
    arxiv_ids: list[str]


class DraftAnswer(BaseModel):
    statements: list[DraftStatement]
    # A refusal or a caveat, never a finding: nothing here is checked against a paper.
    limitation: str | None
    limitation_reasons: list[LimitationReason]
    as_of: date | None
    periods: list[Period]


class Violation(BaseModel):
    rule: Literal["no_citation", "unknown_citation", "date", "period", "empty", "unparsed"]
    message: str
    # The number of the statement in the draft, for the rules about one statement.
    statement: int | None = None


@dataclass
class Evidence:
    """What the tools answered during one request, and the ids its question wrote."""

    arxiv_ids: set[str] = field(default_factory=set)  # returned by the tools
    # A refusal may name a paper that was asked about; no statement may cite it for that.
    asked_ids: set[str] = field(default_factory=set)
    # Whether any rising_entities answer had something to compare.
    has_entities: bool = False
    dates: set[date] = field(default_factory=set)
    # (last, previous) of each rising_entities answer: only the two of one call were compared.
    window_pairs: set[tuple[tuple[date, date], tuple[date, date]]] = field(default_factory=set)
    notes: list[str] = field(default_factory=list)

    def add(self, tool: str, result: dict) -> None:
        """Take in the structured content of one successful tool call."""
        self.arxiv_ids.update(_arxiv_ids(result))
        if header := result.get("header"):
            self.dates.add(date.fromisoformat(header["as_of"]))
            self.notes += [note for note in header["notes"] if note not in self.notes]
        if tool == "rising_entities" and result.get("entities"):
            self.has_entities = True
        # None when the tool refused before computing the windows.
        if tool == "rising_entities" and (windows := result.get("windows")):
            pair = [Period.model_validate(windows[name]) for name in ("last", "previous")]
            self.window_pairs.add(tuple((period.date_from, period.date_to) for period in pair))

    def has_window(self, period: Period) -> bool:
        return any((period.date_from, period.date_to) in pair for pair in self.window_pairs)


def _arxiv_ids(value) -> set[str]:
    """The ids in the `arxiv_id` fields, at any depth. An id inside a title does not count."""
    if isinstance(value, dict):
        found = set()
        for key, item in value.items():
            if key == "arxiv_id" and isinstance(item, str):
                found.add(bare_id(item))
            else:
                found |= _arxiv_ids(item)
        return found
    if isinstance(value, list):
        return set().union(*map(_arxiv_ids, value))
    return set()


# What may be written before an id and is not part of it: "arXiv:", the address of the
# abstract page, and the arXiv DOI with or without its resolver.
_ID_PREFIX = re.compile(
    r"^(?:(?:https?://)?(?:dx\.)?doi\.org/)?10\.48550/arxiv\."
    r"|^(?:https?://)?(?:www\.)?arxiv\.org/abs/"
    r"|^arxiv:\s*",
    re.IGNORECASE,
)


def bare_id(arxiv_id: str) -> str:
    """Without a prefix and the version: arXiv:2511.00001v2 is the paper 2511.00001."""
    return re.sub(r"v\d+$", "", _ID_PREFIX.sub("", arxiv_id.strip()))


# The archives of the old form of an id, the closed ones included
# (https://arxiv.org/category_taxonomy, https://info.arxiv.org/help/arxiv_identifier.html).
_ARCHIVES = (  # noqa: SIM905
    "acc-phys adap-org alg-geom ao-sci astro-ph atom-ph bayes-an chao-dyn chem-ph cmp-lg"
    " comp-gas cond-mat cs dg-ga econ eess funct-an gr-qc hep-ex hep-lat hep-ph hep-th math"
    " math-ph mtrl-th nlin nucl-ex nucl-th patt-sol physics plasm-ph q-alg q-bio q-fin"
    " quant-ph solv-int stat supr-con"
).split()
# An id written in prose. The new form starts with a year and a month; a dot may precede it
# (the DOI, or a sentence without a space) but not the digits of a longer number. The old
# form is archive/0101001.
_NEW_ID = re.compile(r"(?<!\d)(?<!\d\.)\d{2}(?:0[1-9]|1[0-2])\.(\d{4,5})(?:v\d+)?(?!\d)")
_OLD_ID = re.compile(
    rf"(?<![A-Za-z-])(?:{'|'.join(_ARCHIVES)})(?:\.[A-Z]{{2}})?/\d{{7}}(?:v\d+)?(?!\d)"
)
# How far from an id of four digits after the dot the word arXiv still marks it as one.
_NEAR = 20


def ids_in_text(text: str) -> list[str]:
    """The arXiv ids written in prose, as written."""
    found = []
    for match in _NEW_ID.finditer(text):
        # Four digits after the dot were in use before 2015 and no paper of the database is
        # that old: without the word arXiv beside it, such a number is just a number.
        around = text[max(0, match.start() - _NEAR) : match.end() + _NEAR]
        if len(match[1]) == 5 or "arxiv" in around.lower():
            found.append(match[0])
    return found + _OLD_ID.findall(text)


def _unknown_ids(ids: list[str], evidence: Evidence) -> list[str]:
    return [i for i in dict.fromkeys(ids) if bare_id(i) not in evidence.arxiv_ids]


def _unknown_citation(who: str, ids: list[str], statement: int | None = None) -> Violation:
    return Violation(
        rule="unknown_citation",
        statement=statement,
        message=f"{who} cites {', '.join(ids)}: no tool of this request returned such a paper.",
    )


def check(draft: DraftAnswer, evidence: Evidence) -> list[Violation]:
    if not draft.statements:
        # A refusal has nothing to date, and names no period it did not get from a tool.
        if not (draft.limitation or "").strip():
            return [Violation(rule="empty", message="No statements and no limitation.")]
        return _check_limitation(draft, evidence) + _check_periods(draft, evidence, required=False)
    violations = []
    for number, statement in enumerate(draft.statements):
        name = f"Statement {number + 1}"
        if not statement.arxiv_ids:
            violations.append(
                Violation(rule="no_citation", statement=number, message=f"{name} has no citation.")
            )
        written = statement.arxiv_ids + ids_in_text(statement.text)
        if unknown := _unknown_ids(written, evidence):
            violations.append(_unknown_citation(name, unknown, number))
    return (
        violations
        + _check_limitation(draft, evidence)
        + _check_date(draft, evidence)
        + _check_periods(draft, evidence, required=True)
    )


def _check_limitation(draft: DraftAnswer, evidence: Evidence) -> list[Violation]:
    written = ids_in_text(draft.limitation or "")
    unknown = [i for i in _unknown_ids(written, evidence) if bare_id(i) not in evidence.asked_ids]
    return [_unknown_citation("The limitation", unknown)] if unknown else []


def _check_date(draft: DraftAnswer, evidence: Evidence) -> list[Violation]:
    if not evidence.dates:
        message = "No tool answer of this request gives a date of calculation."
    elif draft.as_of is None:
        message = "as_of is not named."
    elif evidence.dates != {draft.as_of}:
        given = ", ".join(sorted(map(str, evidence.dates)))
        message = f"as_of is {draft.as_of}, but the tool answers were calculated on {given}."
    else:
        return []
    return [Violation(rule="date", message=message)]


def _check_periods(draft: DraftAnswer, evidence: Evidence, *, required: bool) -> list[Violation]:
    unknown = [period for period in draft.periods if not evidence.has_window(period)]
    if unknown:
        return [
            Violation(
                rule="period",
                message=f"The period {period.date_from} to {period.date_to} is not a window of"
                " any rising_entities answer.",
            )
            for period in unknown
        ]
    named = {(period.date_from, period.date_to) for period in draft.periods}
    pairs = evidence.window_pairs
    # Windows without a single entity were not compared in the answer: nothing to name.
    required = required and evidence.has_entities
    if required and pairs and not any(named.issuperset(pair) for pair in pairs):
        message = "The compared periods are not named: both windows of one rising_entities answer."
        return [Violation(rule="period", message=message)]
    return []
