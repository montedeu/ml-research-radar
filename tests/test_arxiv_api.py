from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pytest

from research_radar.arxiv_api import (
    ATTEMPTS,
    RATE_LIMIT_BUDGET_SECONDS,
    RATE_LIMIT_PAUSES_SECONDS,
    RETRY_AFTER_CAP_SECONDS,
    SECONDS_BETWEEN_REQUESTS,
    ArxivClient,
    ArxivUnavailable,
    parse_feed,
)

FEED = (Path(__file__).parent / "fixtures" / "arxiv_feed.xml").read_text()
EMPTY_FEED = FEED[: FEED.index("<entry>")] + "</feed>"


def feed_with_total(total: int, *, entries: bool = True) -> str:
    body = FEED if entries else EMPTY_FEED
    return body.replace("<opensearch:totalResults>124917<", f"<opensearch:totalResults>{total}<")


class Recorder:
    """An httpx transport that answers from a script and a clock that sleeping advances."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.requests = []
        self.now = 0.0
        self.slept = []

    def handler(self, request):
        self.requests.append((self.now, dict(request.url.params)))
        answer = self.answers.pop(0)
        if isinstance(answer, httpx.Response):
            return answer
        if isinstance(answer, int):
            return httpx.Response(answer)
        return httpx.Response(200, text=answer)

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds

    def client(self):
        http = httpx.Client(transport=httpx.MockTransport(self.handler))
        return ArxivClient(http, sleep=self.sleep, clock=lambda: self.now)


@pytest.fixture(autouse=True)
def no_real_arxiv():
    """Overrides the suite-wide guard: these tests use a mock transport instead."""


def test_feed_is_parsed_into_papers():
    page = parse_feed(FEED)

    assert page.total == 124917
    assert [p.arxiv_id for p in page.papers] == [
        "2611.10486",
        "2611.10469",
        "2605.03780",
        "2510.11052",
    ]
    assert [p.version for p in page.papers] == [1, 1, 2, 3]


def test_paper_date_is_the_first_version_not_the_latest():
    revised = parse_feed(FEED).papers[2]

    assert revised.version == 2
    assert revised.first_version_date == date(2026, 5, 5)
    assert revised.arxiv_updated_at == datetime(2026, 11, 7, 5, 55, tzinfo=UTC)


def test_categories_start_with_the_primary_one_without_duplicates():
    revised = parse_feed(FEED).papers[2]

    assert revised.primary_category == "cs.LG"
    assert revised.categories[0] == "cs.LG"
    assert "cs.CL" in revised.categories
    assert len(revised.categories) == len(set(revised.categories))


def test_title_and_abstract_lose_their_hard_line_breaks():
    for paper in parse_feed(FEED).papers:
        assert "\n" not in paper.title + paper.abstract
        assert "  " not in paper.title + paper.abstract
        assert paper.abstract and paper.authors


def test_requests_are_at_least_three_seconds_apart():
    recorder = Recorder([feed_with_total(6), feed_with_total(6)])

    list(recorder.client().latest_updated("cs.CL"))

    first, second = (at for at, _ in recorder.requests)
    assert second - first >= SECONDS_BETWEEN_REQUESTS


def test_paging_continues_from_the_number_of_papers_received():
    recorder = Recorder([feed_with_total(6), feed_with_total(6)])

    papers = list(recorder.client().latest_updated("cs.CL"))

    assert len(papers) == 8
    assert [params["start"] for _, params in recorder.requests] == ["0", "4"]


def test_latest_updated_sorts_by_update_newest_first():
    recorder = Recorder([feed_with_total(4)])

    list(recorder.client().latest_updated("cs.CL"))

    ((_, params),) = recorder.requests
    assert (params["search_query"], params["sortBy"], params["sortOrder"]) == (
        "cat:cs.CL",
        "lastUpdatedDate",
        "descending",
    )


def test_submitted_on_asks_for_one_utc_day():
    recorder = Recorder([feed_with_total(4)])

    list(recorder.client().submitted_on("cs.CL", date(2026, 11, 5)))

    ((_, params),) = recorder.requests
    assert params["search_query"] == "cat:cs.CL AND submittedDate:[202611050000 TO 202611060000]"


def test_day_without_papers_is_believed_only_when_arxiv_says_so_twice():
    recorder = Recorder([feed_with_total(0, entries=False)] * 2)

    assert list(recorder.client().submitted_on("cs.CL", date(2026, 11, 8))) == []
    assert len(recorder.requests) == 2


def test_wrong_zero_results_answer_does_not_lose_the_day():
    recorder = Recorder([feed_with_total(0, entries=False), feed_with_total(4)])

    assert len(list(recorder.client().submitted_on("cs.CL", date(2026, 11, 5)))) == 4


def test_submitted_on_reaches_the_last_minute_of_the_month():
    recorder = Recorder([feed_with_total(4)])

    list(recorder.client().submitted_on("cs.CL", date(2026, 11, 30)))

    ((_, params),) = recorder.requests
    assert params["search_query"].endswith("[202611300000 TO 202612010000]")


@pytest.mark.parametrize("failure", [503, 429, feed_with_total(50, entries=False), "<broken"])
def test_failed_or_wrongly_empty_page_is_asked_for_again(failure):
    recorder = Recorder([failure, feed_with_total(4)])

    assert len(list(recorder.client().latest_updated("cs.CL"))) == 4
    assert len(recorder.requests) == 2


def test_gives_up_after_the_allowed_attempts():
    recorder = Recorder([503] * ATTEMPTS)

    with pytest.raises(ArxivUnavailable, match="503"):
        list(recorder.client().latest_updated("cs.CL"))
    assert len(recorder.requests) == ATTEMPTS


def test_zero_results_must_be_repeated_back_to_back():
    zero = feed_with_total(0, entries=False)
    recorder = Recorder([zero, 503, zero, feed_with_total(4)])

    assert len(list(recorder.client().submitted_on("cs.CL", date(2026, 11, 5)))) == 4
    assert len(recorder.requests) == 4


def rate_limited(**headers: str) -> httpx.Response:
    return httpx.Response(429, headers=headers)


def pause_before_second_request(recorder: Recorder) -> float:
    """The time between the first and the second request, sleeping included."""
    return recorder.requests[1][0] - recorder.requests[0][0]


def test_rate_limit_waits_as_long_as_retry_after_says():
    recorder = Recorder([rate_limited(**{"Retry-After": "90"}), feed_with_total(4)])

    assert len(list(recorder.client().latest_updated("cs.CL"))) == 4
    assert pause_before_second_request(recorder) >= 90


def test_rate_limit_retry_after_as_http_date():
    answer = rate_limited(
        **{"Date": "Mon, 21 Dec 2026 05:00:00 GMT", "Retry-After": "Mon, 21 Dec 2026 05:02:00 GMT"}
    )
    recorder = Recorder([answer, feed_with_total(4)])

    assert len(list(recorder.client().latest_updated("cs.CL"))) == 4
    assert pause_before_second_request(recorder) >= 120


def test_retry_after_date_without_date_header_counts_from_this_clock():
    # Far in the future from any clock: the wait is the cap.
    recorder = Recorder(
        [rate_limited(**{"Retry-After": "Fri, 01 Jan 2100 00:00:00 GMT"}), feed_with_total(4)]
    )

    assert len(list(recorder.client().latest_updated("cs.CL"))) == 4
    assert recorder.slept == [RETRY_AFTER_CAP_SECONDS]


def test_retry_after_date_without_a_zone_is_utc():
    answer = rate_limited(
        **{
            "Date": "Mon, 21 Dec 2026 05:00:00 GMT",
            "Retry-After": "Mon, 21 Dec 2026 05:02:00 -0000",
        }
    )
    recorder = Recorder([answer, feed_with_total(4)])

    assert len(list(recorder.client().latest_updated("cs.CL"))) == 4
    assert recorder.slept == [120.0]


@pytest.mark.parametrize("value", [b"\xb2", b"1.5", b"-5"])
def test_odd_retry_after_falls_back_to_the_rate_limit_pauses(value):
    # Header bytes as they come off the wire: 0xB2 decodes to "²", which str.isdigit accepts.
    answer = httpx.Response(429, headers=[(b"Retry-After", value)])
    recorder = Recorder([answer, feed_with_total(4)])

    assert len(list(recorder.client().latest_updated("cs.CL"))) == 4
    assert recorder.slept == [RATE_LIMIT_PAUSES_SECONDS[0]]


def test_rate_limit_without_retry_after_waits_longer_than_other_failures():
    recorder = Recorder([429, feed_with_total(4)])

    assert len(list(recorder.client().latest_updated("cs.CL"))) == 4
    assert pause_before_second_request(recorder) >= RATE_LIMIT_PAUSES_SECONDS[0]


def test_rate_limit_pause_is_capped():
    recorder = Recorder([rate_limited(**{"Retry-After": "86400"}), feed_with_total(4)])

    assert len(list(recorder.client().latest_updated("cs.CL"))) == 4
    assert recorder.slept == [RETRY_AFTER_CAP_SECONDS]


def test_unreadable_retry_after_falls_back_to_the_rate_limit_pauses():
    recorder = Recorder([rate_limited(**{"Retry-After": "soon"}), feed_with_total(4)])

    assert len(list(recorder.client().latest_updated("cs.CL"))) == 4
    assert recorder.slept == [RATE_LIMIT_PAUSES_SECONDS[0]]


def test_rate_limit_pauses_grow_with_each_attempt():
    recorder = Recorder([429, 429, 429, feed_with_total(4)])

    assert len(list(recorder.client().latest_updated("cs.CL"))) == 4
    assert recorder.slept == list(RATE_LIMIT_PAUSES_SECONDS[:3])


def test_retry_after_in_the_past_still_keeps_the_three_seconds():
    for retry_after in ("0", "Mon, 21 Dec 2026 04:00:00 GMT"):
        answer = rate_limited(
            **{"Date": "Mon, 21 Dec 2026 05:00:00 GMT", "Retry-After": retry_after}
        )
        recorder = Recorder([answer, feed_with_total(4)])

        assert len(list(recorder.client().latest_updated("cs.CL"))) == 4
        assert pause_before_second_request(recorder) >= SECONDS_BETWEEN_REQUESTS


def test_other_failures_keep_their_short_pauses():
    recorder = Recorder([503, feed_with_total(4)])

    assert len(list(recorder.client().latest_updated("cs.CL"))) == 4
    assert recorder.slept == [SECONDS_BETWEEN_REQUESTS * 2]


def test_gives_up_after_the_allowed_attempts_of_rate_limits():
    recorder = Recorder([429] * ATTEMPTS)

    with pytest.raises(ArxivUnavailable, match="429"):
        list(recorder.client().latest_updated("cs.CL"))
    assert len(recorder.requests) == ATTEMPTS
    assert len(recorder.slept) == ATTEMPTS - 1


def test_rate_limit_waits_count_against_the_run_budget():
    recorder = Recorder([429, 429, feed_with_total(4)])
    client = recorder.client()

    assert len(list(client.latest_updated("cs.CL"))) == 4
    assert client.rate_limit_waited == RATE_LIMIT_PAUSES_SECONDS[0] + RATE_LIMIT_PAUSES_SECONDS[1]


def test_rate_limit_budget_is_shared_by_the_pages_of_a_run():
    # First page: four 429s (900 s of the budget), then 4 papers of 8; the second page's
    # third 429 would pass the budget.
    recorder = Recorder([429, 429, 429, 429, feed_with_total(8), 429, 429, 429])
    client = recorder.client()

    with pytest.raises(ArxivUnavailable, match="run budget"):
        list(client.latest_updated("cs.CL"))
    assert client.rate_limit_waited <= RATE_LIMIT_BUDGET_SECONDS
    assert sum(recorder.slept) <= RATE_LIMIT_BUDGET_SECONDS
    assert recorder.requests[-1][1]["start"] == "4"


def test_retry_after_beyond_the_remaining_budget_gives_up_at_once():
    ten_minutes = {"Retry-After": "600"}
    recorder = Recorder([rate_limited(**ten_minutes)] * 3)
    client = recorder.client()

    with pytest.raises(ArxivUnavailable, match="run budget"):
        list(client.latest_updated("cs.CL"))
    assert len(recorder.requests) == 3
    assert recorder.slept == [600.0, 600.0]


def test_other_failures_do_not_spend_the_rate_limit_budget():
    recorder = Recorder([503, 503, feed_with_total(4)])
    client = recorder.client()

    assert len(list(client.latest_updated("cs.CL"))) == 4
    assert client.rate_limit_waited == 0


def test_a_new_client_starts_with_a_full_budget():
    spent = Recorder([rate_limited(**{"Retry-After": "600"})] * 3)
    with pytest.raises(ArxivUnavailable):
        list(spent.client().latest_updated("cs.CL"))

    fresh = Recorder([rate_limited(**{"Retry-After": "600"}), feed_with_total(4)])
    assert len(list(fresh.client().latest_updated("cs.CL"))) == 4


def test_short_wait_is_one_sleep_of_the_same_length():
    recorder = Recorder([500, feed_with_total(4)])
    waits = []
    client = recorder.client()
    client.on_wait = lambda: waits.append(recorder.now)

    list(client.latest_updated("cs.CL"))

    assert recorder.slept == [6.0]
    assert waits == [6.0]


def test_long_wait_calls_back_every_minute_and_keeps_its_length():
    recorder = Recorder([rate_limited(**{"Retry-After": "150"}), feed_with_total(4)])
    waits = []
    client = recorder.client()
    client.on_wait = lambda: waits.append(recorder.now)

    list(client.latest_updated("cs.CL"))

    assert waits == [60.0, 120.0, 150.0]
