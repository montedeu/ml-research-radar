"""The four rules of the citation check, and what must not pass it."""

from datetime import date

import pytest

from research_radar.citations import (
    DraftAnswer,
    DraftStatement,
    Evidence,
    Period,
    bare_id,
    check,
)

AS_OF = date(2026, 10, 31)
LAST = Period(date_from=date(2026, 10, 22), date_to=AS_OF)
PREVIOUS = Period(date_from=date(2026, 10, 12), date_to=date(2026, 10, 21))
PAPER = "2511.00001"


def rising(as_of=AS_OF, title="A paper", windows=True):
    return {
        "header": {"as_of": as_of.isoformat(), "notes": ["a caveat"]},
        "windows": {
            "last": LAST.model_dump(mode="json"),
            "previous": PREVIOUS.model_dump(mode="json"),
        }
        if windows
        else None,
        "entities": [{"canonical_name": "lora", "papers": [{"arxiv_id": PAPER, "title": title}]}],
    }


def evidence(tool="rising_entities", result=None):
    found = Evidence()
    found.add(tool, result or rising())
    return found


def draft(ids=(PAPER,), as_of=AS_OF, periods=(LAST, PREVIOUS), limitation=None):
    return DraftAnswer(
        statements=[DraftStatement(text="LoRA rises.", arxiv_ids=list(ids))],
        limitation=limitation,
        limitation_reasons=[],
        as_of=as_of,
        periods=list(periods),
    )


def refusal(limitation):
    return DraftAnswer(
        statements=[], limitation=limitation, limitation_reasons=[], as_of=None, periods=[]
    )


def rules(answer, found):
    return [violation.rule for violation in check(answer, found)]


def test_a_cited_dated_answer_passes():
    assert check(draft(), evidence()) == []


def test_a_statement_without_a_citation():
    (violation,) = check(draft(ids=()), evidence())

    assert (violation.rule, violation.statement) == ("no_citation", 0)


def test_a_citation_no_tool_returned():
    (violation,) = check(draft(ids=(PAPER, "2511.09999")), evidence())

    assert (violation.rule, violation.statement) == ("unknown_citation", 0)
    assert "2511.09999" in violation.message


def test_an_id_only_in_a_title_is_not_evidence():
    found = evidence(result=rising(title="Comments on 2511.00002"))

    assert rules(draft(ids=("2511.00002",)), found) == ["unknown_citation"]


def test_an_id_with_a_version_is_the_same_paper():
    assert check(draft(ids=(f"{PAPER}v2",)), evidence()) == []


def test_the_date_must_be_named():
    assert rules(draft(as_of=None), evidence()) == ["date"]


def test_the_date_of_another_request_is_not_accepted():
    assert rules(draft(as_of=date(2026, 10, 30)), evidence()) == ["date"]


def test_without_a_tool_answer_there_is_no_date_to_match():
    assert rules(draft(periods=()), Evidence()) == ["unknown_citation", "date"]


def test_periods_must_be_named_after_rising_entities():
    assert rules(draft(periods=()), evidence()) == ["period"]


def test_a_period_shifted_by_a_day_is_not_a_window():
    shifted = Period(date_from=date(2026, 10, 23), date_to=AS_OF)

    assert rules(draft(periods=(shifted, PREVIOUS)), evidence()) == ["period"]


def test_no_period_is_required_without_rising_entities():
    found = evidence("search_papers", {**rising(), "windows": None})

    assert check(draft(periods=()), found) == []


def test_no_period_is_required_when_the_windows_were_refused():
    assert check(draft(periods=()), evidence(result=rising(windows=False))) == []


def test_a_refusal_needs_neither_date_nor_periods():
    assert check(refusal("The slice is not collected."), evidence()) == []


def test_an_answer_with_nothing_in_it_is_a_violation():
    assert rules(refusal("  "), evidence()) == ["empty"]


OTHER_LAST = Period(date_from=date(2026, 8, 3), date_to=AS_OF)
OTHER_PREVIOUS = Period(date_from=date(2026, 5, 5), date_to=date(2026, 8, 2))


def two_calls():
    found = evidence()
    windows = {
        "last": OTHER_LAST.model_dump(mode="json"),
        "previous": OTHER_PREVIOUS.model_dump(mode="json"),
    }
    found.add("rising_entities", {**rising(), "windows": windows})
    return found


def test_windows_of_two_calls_do_not_make_a_comparison():
    assert rules(draft(periods=(LAST, OTHER_PREVIOUS)), two_calls()) == ["period"]


def test_one_window_is_not_a_comparison():
    assert rules(draft(periods=(LAST,)), evidence()) == ["period"]


def test_a_full_pair_and_another_window_pass():
    assert check(draft(periods=(LAST, PREVIOUS, OTHER_LAST)), two_calls()) == []


@pytest.mark.parametrize(
    "found",
    [
        evidence("search_papers", {**rising(), "windows": None}),
        evidence(result=rising(windows=False)),
    ],
)
def test_a_period_without_a_successful_rising_entities_call(found):
    assert rules(draft(periods=(LAST,)), found) == ["period"]


def test_a_refusal_cannot_name_a_period_of_its_own():
    answer = DraftAnswer(
        statements=[], limitation="No.", limitation_reasons=[], as_of=None, periods=[LAST]
    )

    assert rules(answer, Evidence()) == ["period"]


@pytest.mark.parametrize("written", ["2511.09999", "arXiv:2511.09999v2.", "cs/0101001"])
def test_an_invented_id_in_the_text_of_a_statement(written):
    answer = draft()
    answer.statements[0].text = f"LoRA rises, see {written}"

    (violation,) = check(answer, evidence())

    assert (violation.rule, violation.statement) == ("unknown_citation", 0)


def test_an_invented_id_in_the_limitation():
    for answer in (draft(limitation="See 2511.09999."), refusal("See 2511.09999.")):
        (violation,) = check(answer, evidence())

        assert (violation.rule, violation.statement) == ("unknown_citation", None)


@pytest.mark.parametrize(
    "text",
    [
        f"As {PAPER}v3 shows.",
        "Vectors of 8192.4096 dimensions.",
        "A ratio of 1.2345 and 12511.00001 tokens.",
        "F1 of 0.9312, up to 2026.",
        "Input/output of 1024/4096.",
    ],
)
def test_a_known_id_and_other_numbers_in_the_text_pass(text):
    answer = draft(limitation=text)
    answer.statements[0].text = text

    assert check(answer, evidence()) == []


@pytest.mark.parametrize(
    "written",
    [
        "10.48550/arXiv.2610.99999",
        "см.2610.99999",
        "hep-th/9901001",
        "math.GT/0309136",
        "arXiv:1210.4567",
        "1210.4567 (arXiv)",
    ],
)
def test_forms_of_an_id_found_in_prose(written):
    (violation,) = check(refusal(f"Look at {written}"), evidence())

    assert violation.rule == "unknown_citation"


@pytest.mark.parametrize(
    "written",
    [
        "cost/1000000",
        "tokens/1234567",
        "costat/1234567",
        "1210.4567",
        "2613.00001",
        "3.2511.00001",
    ],
)
def test_numbers_that_are_not_ids(written):
    assert check(refusal(f"Look at {written}"), evidence()) == []


@pytest.mark.parametrize(
    "written",
    [
        f"arXiv:{PAPER}v2",
        f"https://arxiv.org/abs/{PAPER}",
        f"10.48550/arXiv.{PAPER}",
        f"https://doi.org/10.48550/arXiv.{PAPER}",
    ],
)
def test_a_prefix_is_not_part_of_the_id(written):
    assert bare_id(written) == PAPER
    assert check(draft(ids=(written,)), evidence()) == []


def test_an_id_of_the_question_may_be_in_the_limitation_only():
    found = evidence()
    found.asked_ids = {"2610.99999"}

    assert check(refusal("2610.99999 is not in the database."), found) == []
    assert rules(draft(ids=("2610.99999",)), found) == ["unknown_citation"]
    cited = draft()
    cited.statements[0].text = "As 2610.99999 shows."
    assert rules(cited, found) == ["unknown_citation"]


def test_no_pair_is_required_when_no_answer_has_entities():
    found = evidence(result={**rising(), "entities": []})

    # The only rule broken is the citation: the answer without entities returned no paper.
    assert rules(draft(periods=()), found) == ["unknown_citation"]
