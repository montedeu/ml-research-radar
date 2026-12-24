"""The gold set: which papers it has, the file a person fills in, and its check (ADR 0005).

The file is plain text, one block per paper, so that it is read and written in any editor.
It never shows what a model found: the labels are made blind.
"""

import json
from collections.abc import Sequence
from datetime import date

import psycopg

from research_radar import extraction
from research_radar.extraction import ExtractionRequest
from research_radar.named_in import is_named_in
from research_radar.normalize import normal_form
from research_radar.quality import GoldPaper
from research_radar.stop_list import stop_list

TYPES = ("method", "model", "task", "dataset")

# As samples.py picks: by a hash of the seed and the id, so that the choice can be repeated
# and a paper collected later does not reshuffle it.
_PICK = (
    """
    SELECT arxiv_id FROM (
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
    """The papers of the gold set, none of them sent in a pilot run."""
    ids = [
        arxiv_id
        for (arxiv_id,) in connection.execute(
            _PICK,
            {
                **extraction.SCOPE_PARAMS,
                "seed": seed,
                "per_month": per_month,
                "through": through,
                "pilots": list(pilot_runs),
            },
        )
    ]
    return extraction.requests_for(connection, ids)


def render(papers: Sequence[ExtractionRequest]) -> str:
    """The file to fill in."""
    blocks = [HEAD]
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

    def close() -> None:
        if not block:
            return
        name = block["id"]
        if block.get("done", "").casefold() not in ("yes", "да"):
            problems.append(f"{name}: not marked done")
            return
        source = f"{block.get('Title', '')}\n{block.get('Abstract', '')}"
        mentions = []
        types: dict[str, str] = {}
        for entity_type in TYPES:
            for spelling in filter(None, map(str.strip, block.get(entity_type, "").split(";"))):
                form = normal_form(spelling)
                if not is_named_in(spelling, source):
                    problems.append(f"{name}: {spelling!r} is not in the title or the abstract")
                if form in stop_list():
                    problems.append(f"{name}: {spelling!r} is on the stop-list")
                if types.setdefault(form, entity_type) != entity_type:
                    problems.append(f"{name}: {spelling!r} has two types")
                mentions.append({"entity_type": entity_type, "spelling": spelling})
        papers.append(GoldPaper.model_validate({"arxiv_id": name, "mentions": mentions}))

    for number, line in enumerate(text.splitlines(), 1):
        if line.startswith("=== "):
            close()
            block = {"id": line.split()[1]}
        elif line.strip() and not line.startswith("#"):
            field, colon, value = line.partition(":")
            if not block or not colon or field not in ("Title", "Abstract", "done", *TYPES):
                problems.append(f"line {number}: expected one of {', '.join(TYPES)}, done")
            elif field in block:
                problems.append(f"line {number}: {field} is given twice for {block['id']}")
            else:
                block[field] = value.strip()
    close()
    ids = [paper.arxiv_id for paper in papers]
    problems += [
        f"{i}: the paper is in the file twice" for i in {i for i in ids if ids.count(i) > 1}
    ]
    if problems:
        raise ValueError("\n".join(problems))
    return papers


def as_jsonl(papers: Sequence[GoldPaper]) -> str:
    return "".join(
        json.dumps(paper.model_dump(exclude_none=True), ensure_ascii=False) + "\n"
        for paper in papers
    )
