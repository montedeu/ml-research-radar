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
    as_of: date | None
    periods: list[Period]


class Violation(BaseModel):
    rule: Literal["no_citation", "unknown_citation", "date", "period", "empty", "unparsed"]
    message: str
    # The number of the statement in the draft, for the rules about one statement.
    statement: int | None = None


@dataclass
class Evidence:
    """What the tools answered during one request, and nothing else."""

    arxiv_ids: set[str] = field(default_factory=set)
    dates: set[date] = field(default_factory=set)
    windows: set[tuple[date, date]] = field(default_factory=set)
    rising_called: bool = False
    notes: list[str] = field(default_factory=list)

    def add(self, tool: str, result: dict) -> None:
        """Take in the structured content of one successful tool call."""
        self.arxiv_ids.update(_arxiv_ids(result))
        if header := result.get("header"):
            self.dates.add(date.fromisoformat(header["as_of"]))
            self.notes += [note for note in header["notes"] if note not in self.notes]
        if tool == "rising_entities":
            self.rising_called = True
            # None when the tool refused before computing the windows.
            for window in (result.get("windows") or {}).values():
                period = Period.model_validate(window)
                self.windows.add((period.date_from, period.date_to))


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


def bare_id(arxiv_id: str) -> str:
    """Without the version: 2511.00001v2 is the paper 2511.00001."""
    return re.sub(r"v\d+$", "", arxiv_id.strip())


def check(draft: DraftAnswer, evidence: Evidence) -> list[Violation]:
    if not draft.statements:
        # A refusal has nothing to date or to cite.
        if (draft.limitation or "").strip():
            return []
        return [Violation(rule="empty", message="No statements and no limitation.")]
    violations = []
    for number, statement in enumerate(draft.statements):
        name = f"Statement {number + 1}"
        if not statement.arxiv_ids:
            violations.append(
                Violation(rule="no_citation", statement=number, message=f"{name} has no citation.")
            )
        unknown = [i for i in statement.arxiv_ids if bare_id(i) not in evidence.arxiv_ids]
        if unknown:
            violations.append(
                Violation(
                    rule="unknown_citation",
                    statement=number,
                    message=f"{name} cites {', '.join(unknown)}: no tool of this request"
                    " returned such a paper.",
                )
            )
    return violations + _check_date(draft, evidence) + _check_periods(draft, evidence)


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


def _check_periods(draft: DraftAnswer, evidence: Evidence) -> list[Violation]:
    if not evidence.rising_called:
        return []
    if evidence.windows and not draft.periods:
        return [Violation(rule="period", message="The compared periods are not named.")]
    return [
        Violation(
            rule="period",
            message=f"The period {period.date_from} to {period.date_to} is not a window of any"
            " rising_entities answer.",
        )
        for period in draft.periods
        if (period.date_from, period.date_to) not in evidence.windows
    ]
