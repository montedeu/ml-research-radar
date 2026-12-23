"""The four rules of the citation check, and what must not pass it."""

from datetime import date

from research_radar.citations import DraftAnswer, DraftStatement, Evidence, Period, check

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
        as_of=as_of,
        periods=list(periods),
    )


def refusal(limitation):
    return DraftAnswer(statements=[], limitation=limitation, as_of=None, periods=[])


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
