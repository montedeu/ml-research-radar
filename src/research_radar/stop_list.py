"""The closed list of general terms that are never entities (docs/adr/0005)."""

import functools
from pathlib import Path

from research_radar.normalize import normal_form

STOP_LIST_FILE = Path(__file__).parent / "data" / "stop_list.txt"


def read_stop_list(path: Path = STOP_LIST_FILE) -> tuple[str, ...]:
    """The terms in the order of the file. Raises ValueError on one that could never match."""
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    terms = [line for line in lines if line and not line.startswith("#")]
    for term in terms:
        if term != normal_form(term):
            raise ValueError(f"{path.name}: {term!r} is not a normal form")
    if len(set(terms)) != len(terms):
        raise ValueError(f"{path.name}: a term appears twice")
    return tuple(terms)


@functools.cache
def stop_list() -> tuple[str, ...]:
    return read_stop_list()
