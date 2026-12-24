"""The gold set: which papers it has, the file a person fills in, and its check (ADR 0005).

The file is plain text, one block per paper, so that it is read and written in any editor.
It never shows what a model found: the labels are made blind.
"""

import json
import re
from collections import Counter
from collections.abc import Sequence
from datetime import date

import psycopg

from research_radar import extraction, settings
from research_radar.extraction import ExtractionRequest
from research_radar.named_in import is_named_in, without_size
from research_radar.normalize import normal_form
from research_radar.quality import GoldPaper
from research_radar.stop_list import stop_list

TYPES = ("method", "model", "task", "dataset")
# "=== <arXiv id> (<number of the paper>/<papers in the file>)"
_BLOCK = re.compile(r"=== (\S+) \((\d+)/(\d+)\)\s*")

# As samples.py picks: by a hash of the seed and the id. The choice can be repeated while the
# collected papers are the same; one collected later may take a place, so the record of the
# gold set is the file itself.
_PICK = (
    """
    SELECT arxiv_id, month FROM (
        SELECT p.arxiv_id, to_char(p.first_version_date, 'YYYY-MM') AS month,
               row_number() OVER (
                   PARTITION BY to_char(p.first_version_date, 'YYYY-MM')
                   ORDER BY md5(%(seed)s || ':' || p.arxiv_id), p.arxiv_id COLLATE "C"
               ) AS place
          FROM paper p JOIN ("""
    + extraction.SCOPE_SQL
    + """) s USING (arxiv_id)
         WHERE p.first_version_date <= %(through)s
           AND NOT EXISTS (SELECT 1 FROM extraction_batch_paper bp
                             JOIN extraction_batch b ON b.id = bp.batch_id
                            WHERE bp.arxiv_id = p.arxiv_id AND b.run_id = ANY(%(pilots)s))
    ) ranked
     WHERE place <= %(per_month)s
     ORDER BY month, place
"""
)

HEAD = """\
# Эталон: разметка вслепую (#9). Правила — docs/annotation-rules.md.
# Под каждой аннотацией впишите сущности так, как они написаны в тексте, через точку с запятой:
#     method: LoRA; low-rank adaptation
# Имя, в котором есть запятая или скобки, возьмите в кавычки: "Plan, Act"
# Нет сущностей какого-то типа — оставьте строку пустой. Статья размечена — впишите: done: yes
# Проверка файла: uv run radar gold-build --labels этот-файл --out gold.jsonl
"""


def pick(
    connection: psycopg.Connection,
    *,
    seed: str,
    per_month: int,
    through: date,
    pilot_runs: Sequence[int],
) -> list[ExtractionRequest]:
    """The papers of the gold set, none of them sent in a pilot run. Raises ValueError when a
    pilot run sent nothing (a mistyped id would let its papers in) or a month is short."""
    sent = {
        run_id
        for (run_id,) in connection.execute(
            "SELECT DISTINCT b.run_id FROM extraction_batch b"
            " JOIN extraction_batch_paper bp ON bp.batch_id = b.id WHERE b.run_id = ANY(%s)",
            (list(pilot_runs),),
        )
    }
    if missing := sorted(set(pilot_runs) - sent):
        raise ValueError(f"no papers were sent in run {', '.join(map(str, missing))}")
    rows = connection.execute(
        _PICK,
        {
            **extraction.SCOPE_PARAMS,
            "seed": seed,
            "per_month": per_month,
            "through": through,
            "pilots": list(pilot_runs),
        },
    ).fetchall()
    if not rows:
        raise ValueError(f"no papers up to {through}")
    found = Counter(month for _, month in rows)
    first = settings.HISTORY_START
    months = [
        f"{n // 12}-{n % 12 + 1:02d}"
        for n in range(first.year * 12 + first.month - 1, through.year * 12 + through.month)
    ]
    if short := [month for month in months if found[month] < per_month]:
        raise ValueError(f"fewer than {per_month} papers in {', '.join(short)}")
    return extraction.requests_for(connection, [arxiv_id for arxiv_id, _ in rows])


def render(papers: Sequence[ExtractionRequest], picked_by: str) -> str:
    """The file to fill in. ``picked_by``: how to pick the same papers again (ADR 0005)."""
    blocks = [f"{HEAD}# Выборка: {picked_by}\n"]
    for number, paper in enumerate(papers, 1):
        fields = "\n".join(f"{name}:" for name in (*TYPES, "done"))
        blocks.append(
            f"=== {paper.arxiv_id} ({number}/{len(papers)})\n"
            f"Title: {' '.join(paper.title.split())}\n"
            f"Abstract: {' '.join(paper.abstract.split())}\n\n{fields}\n"
        )
    return "\n".join(blocks)


def parse(text: str) -> list[GoldPaper]:
    """The filled file as gold papers. Raises ValueError that lists every problem at once."""
    papers: list[GoldPaper] = []
    problems: list[str] = []
    block: dict[str, str] = {}
    places: list[tuple[str, int, int]] = []

    def close() -> None:
        if not block:
            return
        name = block["id"]
        if block.get("done", "").casefold() not in ("yes", "да"):
            problems.append(f"{name}: not marked done")
        lost = [field for field in ("Title", "Abstract", *TYPES) if field not in block]
        if lost:
            problems.append(f"{name}: no line for {', '.join(lost)}; leave an empty one instead")
        source = f"{block.get('Title', '')}\n{block.get('Abstract', '')}"
        mentions = []
        types: dict[str, str] = {}
        for entity_type in TYPES:
            # dict.fromkeys: a name written twice is one mention.
            for written in dict.fromkeys(map(str.strip, block.get(entity_type, "").split(";"))):
                if not written:
                    continue
                spelling = written.strip('"')
                if spelling == written and re.search(r"[,()]", written):
                    problems.append(
                        f"{name}: {written!r} looks like several names: separate them with ';',"
                        ' or put a name that has a comma or brackets in it in "quotes"'
                    )
                    continue
                # The size goes first, as when mentions are stored and measured.
                form = normal_form(without_size(spelling) if entity_type == "model" else spelling)
                if not form:
                    problems.append(f"{name}: {spelling!r} is not a name; leave the line empty")
                    continue
                if not is_named_in(spelling, source):
                    problems.append(f"{name}: {spelling!r} is not in the title or the abstract")
                if form in stop_list():
                    problems.append(f"{name}: {spelling!r} is on the stop-list")
                # By the name without the size, whatever the type: "Llama 3 8B" is "Llama 3".
                if (
                    types.setdefault(normal_form(without_size(spelling)), entity_type)
                    != entity_type
                ):
                    problems.append(f"{name}: {spelling!r} has two types")
                mentions.append({"entity_type": entity_type, "spelling": spelling})
        papers.append(GoldPaper.model_validate({"arxiv_id": name, "mentions": mentions}))

    for number, line in enumerate(text.splitlines(), 1):
        if line.startswith("=== "):
            close()
            header = _BLOCK.fullmatch(line)
            block = {"id": header[1] if header else f"line {number}"}
            if header:
                places.append((header[1], int(header[2]), int(header[3])))
            else:
                problems.append(f"line {number}: expected '=== arXiv id (number/total)'")
        elif line.strip() and not line.startswith("#"):
            field, colon, value = line.partition(":")
            if not block or not colon or field not in ("Title", "Abstract", "done", *TYPES):
                problems.append(f"line {number}: expected one of {', '.join(TYPES)}, done")
            elif field in block:
                problems.append(f"line {number}: {field} is given twice for {block['id']}")
            else:
                block[field] = value.strip()
    close()
    copies = Counter(arxiv_id for arxiv_id, _, _ in places)
    problems += [f"{i}: the paper is in the file twice" for i, n in copies.items() if n > 1]
    total = max((total for _, _, total in places), default=0)
    if not places:
        problems.append("no papers in the file")
    elif lost := sorted(set(range(1, total + 1)) - {number for _, number, _ in places}):
        problems.append(f"papers missing from the file: {', '.join(map(str, lost))} of {total}")
    if problems:
        raise ValueError("\n".join(problems))
    return papers


def as_jsonl(papers: Sequence[GoldPaper]) -> str:
    return "".join(
        json.dumps(paper.model_dump(exclude_none=True), ensure_ascii=False) + "\n"
        for paper in papers
    )
