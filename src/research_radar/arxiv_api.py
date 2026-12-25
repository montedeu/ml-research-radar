"""Reads papers from the arXiv API (export.arxiv.org/api/query).

The API returns the latest version of each paper together with the date of its first
version (``published``), which is the Paper's date everywhere in this project.
"""

import re
import time
import xml.etree.ElementTree as ElementTree
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime

import httpx
from pydantic import BaseModel

API_URL = "https://export.arxiv.org/api/query"
# arXiv's terms: at most one request every three seconds, over a single connection,
# shared by everything that runs this code.
SECONDS_BETWEEN_REQUESTS = 3.0
USER_AGENT = "ml-research-radar"
REQUEST_TIMEOUT_SECONDS = 60
# A page that fails, or comes back empty although more results exist (the API does this
# under load), is asked for again after a growing pause.
ATTEMPTS = 5
# A 429 means arXiv limits the address the job calls from; a minute and a half of short
# pauses is not enough for that (#77). The server's Retry-After wins, up to a cap; without
# it the n-th 429 waits the n-th of these pauses.
RATE_LIMIT_PAUSES_SECONDS = (60.0, 120.0, 240.0, 480.0)
RETRY_AFTER_CAP_SECONDS = 600.0
# All 429 waits of one client together. A run has one client: all its slices share it, and so
# do the collection and the weekly re-read of `radar daily`. Only 429 waits are long: other
# retries of a page sleep 90 s at most. The daily job shares 60 minutes with extraction, and a
# run cut off by the platform logs no cause; giving up early loses no paper: collection resumes
# from its mark (#80), and a re-read is tried again another day.
RATE_LIMIT_BUDGET_SECONDS = 1200.0
PAGE_SIZE = 200
# A longer wait is slept in parts of this length, with a call to on_wait after each.
WAIT_PART_SECONDS = 60.0

NAMESPACES = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}
_ID = re.compile(r"arxiv\.org/abs/(?P<id>.+?)v(?P<version>\d+)$")
_WHITESPACE = re.compile(r"\s+")


class Paper(BaseModel):
    arxiv_id: str  # without the version suffix
    version: int
    title: str
    abstract: str
    authors: list[str]
    primary_category: str
    categories: list[str]  # the primary one included
    first_version_date: date
    arxiv_updated_at: datetime


class Page(BaseModel):
    total: int
    papers: list[Paper]


def _retry_after(response: httpx.Response) -> float | None:
    """Seconds the server asks to wait: Retry-After as seconds or as an HTTP date.

    A date counts from the answer's own Date header (the server's clock), or from this
    machine's clock without one. None when the header is missing or unreadable.
    """
    value = response.headers.get("Retry-After", "").strip()
    if re.fullmatch(r"[0-9]+", value):
        return float(value)
    when = _http_date(value)
    if when is None:
        return None
    now = _http_date(response.headers.get("Date", "")) or datetime.now(UTC)
    return (when - now).total_seconds()


def _http_date(value: str) -> datetime | None:
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return when if when.tzinfo else when.replace(tzinfo=UTC)


def _rate_limit_pause(response: httpx.Response, rate_limits: int) -> float:
    """The pause after the rate_limits-th 429 of a page: never under arXiv's three seconds."""
    asked = _retry_after(response)
    if asked is None:
        return RATE_LIMIT_PAUSES_SECONDS[min(rate_limits, len(RATE_LIMIT_PAUSES_SECONDS)) - 1]
    return max(SECONDS_BETWEEN_REQUESTS, min(asked, RETRY_AFTER_CAP_SECONDS))


class ArxivUnavailable(RuntimeError):
    pass


def _text(element: ElementTree.Element, path: str) -> str:
    # Titles and abstracts arrive hard-wrapped; the line breaks carry no meaning.
    return _WHITESPACE.sub(" ", element.findtext(path, "", NAMESPACES)).strip()


def parse_feed(xml: str) -> Page:
    feed = ElementTree.fromstring(xml)
    papers = []
    for entry in feed.findall("atom:entry", NAMESPACES):
        match = _ID.search(_text(entry, "atom:id"))
        if not match:
            raise ValueError(f"unexpected entry id: {_text(entry, 'atom:id')!r}")
        primary = entry.find("arxiv:primary_category", NAMESPACES).attrib["term"]
        listed = [c.attrib["term"] for c in entry.findall("atom:category", NAMESPACES)]
        papers.append(
            Paper(
                arxiv_id=match["id"],
                version=int(match["version"]),
                title=_text(entry, "atom:title"),
                abstract=_text(entry, "atom:summary"),
                authors=[_text(a, "atom:name") for a in entry.findall("atom:author", NAMESPACES)],
                primary_category=primary,
                categories=list(dict.fromkeys([primary, *listed])),
                first_version_date=datetime.fromisoformat(_text(entry, "atom:published")).date(),
                arxiv_updated_at=datetime.fromisoformat(_text(entry, "atom:updated")),
            )
        )
    return Page(total=int(_text(feed, "opensearch:totalResults")), papers=papers)


class ArxivClient:
    """One connection, one request every three seconds, retries with a growing pause."""

    def __init__(
        self,
        http: httpx.Client | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._http = http or httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT_SECONDS,
            limits=httpx.Limits(max_connections=1),
        )
        self._sleep = sleep
        self._clock = clock
        self._last_request_at: float | None = None
        # Called at least once a minute while the client waits. A job that holds a database
        # session sets it to keep that session in use.
        self.on_wait: Callable[[], None] | None = None
        self.requests = 0
        self.rate_limit_waited = 0.0

    def _wait(self, seconds: float) -> None:
        if self.on_wait is None:
            self._sleep(seconds)
            return
        while seconds > 0:
            part = min(seconds, WAIT_PART_SECONDS)
            self._sleep(part)
            self.on_wait()
            seconds -= part

    def _get(self, params: dict[str, str | int]) -> str:
        if self._last_request_at is not None:
            wait = SECONDS_BETWEEN_REQUESTS - (self._clock() - self._last_request_at)
            if wait > 0:
                self._wait(wait)
        self._last_request_at = self._clock()
        self.requests += 1
        response = self._http.get(API_URL, params=params)
        response.raise_for_status()
        return response.text

    def _spend_rate_limit_budget(self, pause: float, problem: str) -> None:
        """Books a 429 pause against the run's budget, or gives up if it doesn't fit."""
        if self.rate_limit_waited + pause > RATE_LIMIT_BUDGET_SECONDS:
            raise ArxivUnavailable(
                f"{problem}; 429 waits would pass the run budget of "
                f"{RATE_LIMIT_BUDGET_SECONDS:.0f} s ({self.rate_limit_waited:.0f} s spent)"
            )
        self.rate_limit_waited += pause

    def _page(self, query: str, sort_by: str, order: str, start: int) -> Page:
        params = {
            "search_query": query,
            "sortBy": sort_by,
            "sortOrder": order,
            "start": start,
            "max_results": PAGE_SIZE,
        }
        problem = ""
        zero_results_seen = False
        rate_limits = 0
        for attempt in range(1, ATTEMPTS + 1):
            pause = SECONDS_BETWEEN_REQUESTS * 2**attempt
            try:
                page = parse_feed(self._get(params))
            except (httpx.HTTPError, ElementTree.ParseError) as error:
                problem = f"{type(error).__name__}: {error}"
                zero_results_seen = False
                if isinstance(error, httpx.HTTPStatusError) and error.response.status_code == 429:
                    rate_limits += 1
                    pause = _rate_limit_pause(error.response, rate_limits)
                    if attempt < ATTEMPTS:
                        self._spend_rate_limit_budget(pause, f"{query!r} from {start}: {problem}")
            else:
                if page.papers or start >= page.total > 0:
                    return page
                if page.total == 0:
                    # Under load the API sometimes answers "no results" for a query
                    # that has some. A caller that believed it would mark the day as
                    # read and never return, so zero has to be said twice in a row.
                    if zero_results_seen:
                        return page
                    zero_results_seen = True
                else:
                    zero_results_seen = False
                problem = f"empty page at {start} of {page.total}"
            if attempt < ATTEMPTS:
                self._wait(pause)
        raise ArxivUnavailable(f"{query!r} from {start}: {problem} ({ATTEMPTS} attempts)")

    def _pages(self, query: str, sort_by: str, order: str) -> Iterator[Paper]:
        start = 0
        while True:
            page = self._page(query, sort_by, order, start)
            yield from page.papers
            start += len(page.papers)
            if not page.papers or start >= page.total:
                return

    def submitted_on(self, category: str, day: date) -> Iterator[Paper]:
        """Papers of the slice whose first version was submitted on ``day`` (UTC)."""
        # The range has minute resolution; ending it at 23:59 could leave out the last
        # minute of the day. Midnight of the next day overlaps by a minute instead, and
        # a paper read twice is stored once.
        start, end = day.strftime("%Y%m%d"), (day + timedelta(days=1)).strftime("%Y%m%d")
        query = f"cat:{category} AND submittedDate:[{start}0000 TO {end}0000]"
        return self._pages(query, "submittedDate", "ascending")

    def latest_updated(self, category: str) -> Iterator[Paper]:
        """Papers of the slice, most recently updated first: new papers and new versions.

        The API's ``lastUpdatedDate`` range filter selects by submission date, so it
        cannot find revisions; sorting by it does, and the caller stops reading where
        its previous run began.
        """
        return self._pages(f"cat:{category}", "lastUpdatedDate", "descending")
