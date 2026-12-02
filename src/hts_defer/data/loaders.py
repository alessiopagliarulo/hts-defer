"""Parse the raw public sources into schema.Ruling lists and write data/processed/rulings_<source>.jsonl.

Malformed rows are skipped and counted, never fatal. A row that lists several codes keeps the FIRST
one (counted in multi_code); an 8-digit code is padded with "00" (counted in padded).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from hts_defer.schema import Ruling

CODE_RE = re.compile(r"\d{4}\.\d{2}\.\d{2}(?:\.?\d{2})?|\b\d{10}\b|\b\d{8}\b")
M1_PREFIX = "What is the HTS US Code for "
M1_ANSWER = re.compile(r"^HTS US Code -> (.*?)\s*\nReasoning -> (.*)$", re.DOTALL)


@dataclass
class LoadResult:
    rulings: list[Ruling] = field(default_factory=list)
    skipped: int = 0  # malformed rows (unparseable record, no usable code, empty description)
    multi_code: int = 0  # kept rulings whose source row listed more than one distinct code
    padded: int = 0  # kept rulings whose code was 8 digits and got "00" appended


def parse_codes(raw: str) -> list[str]:
    """All full HTS codes in a string, each normalized to 10 digits without dots (8 digits get '00')."""
    out = []
    for m in CODE_RE.findall(raw or ""):
        d = m.replace(".", "")
        out.append(d if len(d) == 10 else d + "00")
    return out


def _first_code(raw: str, result: LoadResult) -> str:
    codes = parse_codes(raw)
    if not codes:
        raise ValueError(f"no full HTS code in {raw!r}")
    if len(set(codes)) > 1:
        result.multi_code += 1
    if len(re.sub(r"\D", "", CODE_RE.findall(raw)[0])) == 8:
        result.padded += 1
    return codes[0]


def parse_date(s: str | None) -> date | None:
    try:
        return datetime.strptime((s or "").strip(), "%b %d, %Y").date()
    except ValueError:
        return None


def _m1(rec: dict, ruling_id: str, result: LoadResult) -> Ruling:
    question, answer = rec["messages"][0]["content"], rec["messages"][1]["content"]
    m = M1_ANSWER.match(answer)
    if not m:
        raise ValueError("answer not in 'HTS US Code -> ...; Reasoning -> ...' format")
    description = question.removeprefix(M1_PREFIX).strip().removesuffix("?").strip()
    return Ruling(ruling_id=ruling_id, description=description,
                  hts10=_first_code(m.group(1), result), text=m.group(2).strip())


def _m2(rec: dict, result: LoadResult) -> Ruling:
    description = (rec.get("full_description") or rec.get("short_product_description") or "").strip()
    return Ruling(ruling_id=rec["ruling_id"].strip(), ruling_date=parse_date(rec.get("date")),
                  description=description, hts10=_first_code(rec.get("hts_code", ""), result),
                  text=(rec.get("original_ruling_text") or rec.get("reasoning") or "").strip())


def _hscodecomp(rec: dict, result: LoadResult) -> Ruling:
    return Ruling(ruling_id=f"hscodecomp-{rec['task_id']}", description=rec["product_name"].strip(),
                  hts10=_first_code(str(rec["hs_code"]).zfill(10), result))  # int in the file


def _collect(records, build) -> LoadResult:
    """build(index, record, result) -> Ruling; any exception marks the row malformed."""
    result = LoadResult()
    for i, rec in enumerate(records):
        before = (result.multi_code, result.padded)
        try:
            r = build(i, rec, result)
            if not r.description:
                raise ValueError("empty description")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            result.multi_code, result.padded = before  # a skipped row must not count as kept
            result.skipped += 1
            continue
        result.rulings.append(r)
    return result


def _read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield None  # counted as skipped by _collect


def load_mirror1(raw_dir: Path) -> LoadResult:
    """Dayanand314Krishna mirror. No dates. Ids are 'm1-<split>-<row>' so the original split is kept."""
    total = LoadResult()
    for split in ("train", "validation", "test"):
        r = _collect(_read_jsonl(raw_dir / "mirror1" / f"{split}.jsonl"),
                     lambda i, rec, res, s=split: _m1(rec, f"m1-{s}-{i:05d}", res))
        total.rulings += r.rulings
        total.skipped, total.multi_code, total.padded = (total.skipped + r.skipped,
                                                         total.multi_code + r.multi_code,
                                                         total.padded + r.padded)
    return total


def load_mirror2(raw_dir: Path, filename: str = "cross_rulings.json") -> LoadResult:
    """orlandowhite mirror (JSON array). Has dates and the original ruling text."""
    records = json.loads((raw_dir / "mirror2" / filename).read_text(encoding="utf-8"))
    return _collect(records, lambda i, rec, res: _m2(rec, res))


def load_hscodecomp(raw_dir: Path) -> LoadResult:
    return _collect(_read_jsonl(raw_dir / "hscodecomp" / "test_data.jsonl"),
                    lambda i, rec, res: _hscodecomp(rec, res))


LOADERS = {"mirror1": load_mirror1, "mirror2": load_mirror2, "hscodecomp": load_hscodecomp}


def write_jsonl(rulings: list[Ruling], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rulings:
            f.write(r.model_dump_json() + "\n")


def read_jsonl(path: Path) -> list[Ruling]:
    return [Ruling.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines()]


def process_all(data_dir: Path) -> dict[str, LoadResult]:
    """Parse every available raw source and write data/processed/rulings_<source>.jsonl."""
    out = {}
    for name, load in LOADERS.items():
        if (data_dir / "raw" / name).exists():
            out[name] = load(data_dir / "raw")
            write_jsonl(out[name].rulings, data_dir / "processed" / f"rulings_{name}.jsonl")
    return out


def padded_ids(raw_dir: Path, filename: str = "cross_rulings.json") -> set[str]:
    """mirror2 ruling_ids that load_mirror2 keeps and whose kept (first) code was 8 digits padded with '00'."""
    records = json.loads((raw_dir / "mirror2" / filename).read_text(encoding="utf-8"))
    out = set()
    for rec in records:
        res = LoadResult()
        try:
            r = _m2(rec, res)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            continue
        if r.description and res.padded:
            out.add(r.ruling_id)
    return out
