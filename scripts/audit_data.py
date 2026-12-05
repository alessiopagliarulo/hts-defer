"""Parse the raw files, then print and save a data audit to docs/DATA.md.

Usage: uv run python scripts/audit_data.py [--data-dir DIR] [--out docs/DATA.md]
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from hts_defer.data.hts_schedule import Schedule, fraction_in_schedule
from hts_defer.data.loaders import LoadResult, load_mirror2, process_all
from hts_defer.schema import Ruling

ROOT = Path(__file__).resolve().parents[1]
tok = lambda s: set(re.findall(r"[a-z0-9]+", s.lower()))
norm = lambda s: " ".join(s.lower().split())


def raw_rows(data_dir: Path) -> dict[str, int]:
    r = data_dir / "raw"
    n1 = sum(sum(1 for _ in (r / "mirror1" / f"{s}.jsonl").open()) for s in ("train", "validation", "test"))
    n2 = len(json.loads((r / "mirror2" / "cross_rulings.json").read_text()))
    n2f = len(json.loads((r / "mirror2" / "cross_rulings_filtered.json").read_text()))
    n3 = sum(1 for _ in (r / "hscodecomp" / "test_data.jsonl").open())
    return {"mirror1": n1, "mirror2": n2, "mirror2_filtered": n2f, "hscodecomp": n3}


def code_stats(rs: list[Ruling]) -> tuple[int, int, float]:
    c = Counter(r.hts10 for r in rs)
    ge5 = [k for k, v in c.items() if v >= 5]
    return len(c), len(ge5), (sum(c[k] for k in ge5) / len(rs) if rs else 0.0)


def agreement(m1: list[Ruling], m2: list[Ruling], n: int = 200, thresh: float = 0.5) -> dict:
    """Match a random sample of mirror1 rulings to the closest mirror2 description (token Jaccard)."""
    inv: dict[str, list[int]] = {}
    toks2 = [tok(r.description) for r in m2]
    for i, t in enumerate(toks2):
        for w in t:
            inv.setdefault(w, []).append(i)
    sample = random.Random(0).sample(m1, min(n, len(m1)))
    matched = same10 = same6 = 0
    for r in sample:
        t = tok(r.description)
        cand = {i for w in t if len(inv.get(w, ())) < 500 for i in inv.get(w, ())}
        if not cand:
            continue
        j, best = max((len(t & toks2[i]) / len(t | toks2[i]), i) for i in cand)
        if j >= thresh:
            matched += 1
            same10 += m2[best].hts10 == r.hts10
            same6 += m2[best].hts10[:6] == r.hts10[:6]
    return {"sampled": n, "matched": matched, "same10": same10, "same6": same6, "thresh": thresh}


def build_report(data_dir: Path) -> str:
    res: dict[str, LoadResult] = process_all(data_dir)
    raw = raw_rows(data_dir)
    sched = Schedule.load(data_dir / "raw" / "hts" / "hts_current.json")
    filt = load_mirror2(data_dir / "raw", "cross_rulings_filtered.json")
    m1, m2 = res["mirror1"].rulings, res["mirror2"].rulings
    out: list[str] = []
    w = out.append

    w("## 1. Rows per source")
    w("")
    w("source: raw rows / parsed OK / skipped malformed / kept row listed several codes (first code kept) /"
      " 8-digit code padded with 00")
    for name, r in res.items():
        w(f"- {name}: {raw[name]} / {len(r.rulings)} / {r.skipped} / {r.multi_code} / {r.padded}")
    w(f"- mirror2 cross_rulings_filtered.json (not used by the loader): {raw['mirror2_filtered']} raw,"
      f" {len(filt.rulings)} parsed, {filt.skipped} skipped; ids all contained in cross_rulings.json: "
      f"{len({r.ruling_id for r in filt.rulings} - {r.ruling_id for r in m2}) == 0}")
    w(f"- USITC schedule: {len(sched.codes10)} valid 10-digit lines")

    w("")
    w("## 2. Dates")
    dated = [r.ruling_date for r in m2 if r.ruling_date]
    years = Counter(d.year for d in dated)
    w(f"- mirror1: no date field, 0 of {len(m1)} rulings dated. Time-based splits are impossible on it.")
    w(f"- mirror2: {len(dated)} of {len(m2)} dated; min {min(dated)}, max {max(dated)}")
    w("- mirror2 rulings per year: " + ", ".join(f"{y}: {years[y]}" for y in sorted(years)))
    w("- mirror2 ids: " + ", ".join(f"{k}: {v}" for k, v in Counter(r.ruling_id[:2] for r in m2).items()))

    w("")
    w("## 3. Duplicates")
    for name, rs in (("mirror1", m1), ("mirror2", m2)):
        ids = Counter(r.ruling_id for r in rs)
        descs = Counter(norm(r.description) for r in rs)
        pairs = Counter((norm(r.description), r.hts10) for r in rs)
        w(f"- {name}: duplicate ruling_id rows {sum(v - 1 for v in ids.values())}; rows repeating an earlier "
          f"description {sum(v - 1 for v in descs.values())} ({sum(v - 1 for v in descs.values()) / len(rs):.1%}); "
          f"same description and code {sum(v - 1 for v in pairs.values())}")
    tr = {norm(r.description) for r in m1 if r.ruling_id.startswith("m1-train")}
    tr_codes = {r.hts10 for r in m1 if r.ruling_id.startswith("m1-train")}
    for s in ("validation", "test"):
        part = [r for r in m1 if r.ruling_id.startswith(f"m1-{s}")]
        w(f"- mirror1 {s} ({len(part)} rows): description exactly in train {sum(norm(r.description) in tr for r in part)};"
          f" code seen in train {sum(r.hts10 in tr_codes for r in part)} ({sum(r.hts10 in tr_codes for r in part) / len(part):.1%})")

    w("")
    w("## 4. Codes: validity in the CURRENT schedule, and class frequency")
    w("Rulings can cite retired codes. Not hidden: the numbers below count them as invalid.")
    w("")
    for name, rs in (("mirror1", m1), ("mirror2", m2), ("hscodecomp", res["hscodecomp"].rulings)):
        n, ge5, share5 = code_stats(rs)
        valid = fraction_in_schedule(rs, sched)
        pad = [r for r in rs if r.hts10.endswith("00")]
        rest = [r for r in rs if not r.hts10.endswith("00")]
        w(f"- {name}: valid in current schedule {valid:.1%} (codes ending in 00: {fraction_in_schedule(pad, sched):.1%}"
          f" valid of {len(pad)}, others: {fraction_in_schedule(rest, sched):.1%});"
          f" distinct 10-digit codes {n}; codes with >=5 rulings {ge5} (they cover {share5:.1%} of rulings);"
          f" distinct 6-digit {len({r.hts10[:6] for r in rs})}")
    pre8 = {c[:8] for c in sched.codes10}
    for name, rs in (("mirror1", m1), ("mirror2", m2)):
        w(f"- {name}: first 8 digits exist in the current schedule for {sum(r.hts10[:8] in pre8 for r in rs) / len(rs):.1%}"
          " of rulings (so the rest are retired at the 8-digit level, not just statistical suffixes)")
    for lo, hi in ((2000, 2009), (2010, 2019), (2020, 2025)):
        part = [r for r in m2 if r.ruling_date and lo <= r.ruling_date.year <= hi]
        w(f"- mirror2 rulings from {lo}-{hi}: {len(part)}, valid in current schedule {fraction_in_schedule(part, sched):.1%}")
    cited = sum(f"{c[:4]}.{c[4:6]}.{c[6:]}" in r.text or f"{c[:4]}.{c[4:6]}.{c[6:8]}" in r.text
                for r in m2 for c in [r.hts10])
    w(f"- mirror2 label sanity: the labelled code (as XXXX.XX.XXXX or XXXX.XX.XX) appears in the ruling text of "
      f"{cited / len(m2):.1%} of rulings, so most labels are real codes from the ruling even when the current schedule lacks them")
    inv_codes = Counter(r.hts10 for r in m2 if not sched.is_valid_code(r.hts10))
    w(f"- mirror2 most common codes NOT in the schedule: {inv_codes.most_common(5)}")

    w("")
    w("## 5. Do the mirrors agree?")
    a = agreement(m1, m2)
    w(f"Neither mirror shares an id with the other (mirror1 has none), so rulings were matched by description:"
      f" {a['sampled']} random mirror1 rulings, closest mirror2 description by word Jaccard, a match needs >= {a['thresh']}.")
    w(f"- matched {a['matched']} of {a['sampled']}; of those same 10-digit code {a['same10']}, same 6-digit {a['same6']}")
    w("- Low match counts mean the two datasets describe the products in different words (both are LLM-written)"
      " or hold different rulings; it does not prove they disagree.")
    return "\n".join(out)


STATIC_HEAD = """# Data audit

Generated by `scripts/audit_data.py` from the files fetched by `scripts/fetch_data.py` (files live in the
gitignored `data/raw/<source>/`; parsed output goes to `data/processed/rulings_<source>.jsonl`).

## 0. Sources and licenses, exactly as stated

- mirror1 = HF `Dayanand314Krishna/cross_rulings_hts_dataset_for_tariffs`. Not gated. Card says `license: apache-2.0`
  and "released under the Apache License 2.0", requires the attribution line "CROSS Rulings HTS Dataset for
  Tariff Classification by Flexify.AI Inc. (https://www.flexify.ai)" and a link to the original, and "indicate if
  any modifications were made". It is a third-party re-upload of the card of `flexifyai/cross_rulings_hts_dataset_for_tariffs`,
  which now returns 401. Re-upload provenance is unverified. Underlying text comes from CBP CROSS (US government).
- mirror2 = HF `orlandowhite/hts-cross-rulings`. Not gated. NO dataset card (README.md is 404) and no license metadata:
  license is UNSTATED. Origin unverified. Underlying rulings come from CBP CROSS.
- USITC schedule = https://hts.usitc.gov/reststop/exportList (US government publication; no license statement in the file).
- HSCodeComp = HF `ATH-MaaS/HSCodeComp`. Card and LICENSE file: Apache-2.0. 632 e-commerce products, not rulings.
  Labels are 10-digit HS codes; they are not required to exist in the US schedule.

## How the parsers read the data

- Codes are normalized to 10 digits without dots. A row listing several codes ("A; B", "A or B") keeps the FIRST one.
  The `Ruling` schema holds one code, so for those rows the label is a guess among several true ones.
- An 8-digit code gets "00" appended. In the current schedule many 8-digit lines have statistical-suffix
  children (e.g. 0101.21.00.10), so a padded code may not exist; section 4 shows the effect.
- Rows with no full code (`See reasoning`, `3701.XX.XXXX`, 4- or 6-digit) are skipped and counted.
- mirror1 ruling_id is synthetic: `m1-<split>-<row>`; the prefix tells the original split. Its description is the user
  question with "What is the HTS US Code for" and "?" removed; text is the reasoning. mirror1 has no date.
- mirror2 description = `full_description` (else `short_product_description`); text = `original_ruling_text`
  (real CBP text, ~4,000 chars) else `reasoning`. mirror2 `reasoning`, `ruling_info` and the descriptions look
  LLM-written. Dates are `Mon DD, YYYY`.

"""

STATIC_TAIL = """

## 6. Unverified or suspicious

- The ATLAS paper's 200 held-out items are said to be GPT-rewritten inputs. The mirror1 card does not say whether
  `test.jsonl` (200 rows) is that set, nor whether its question text is the rewritten input or the raw ruling text.
  Cannot be verified here. The card reports 18,731 rulings, the files hold 18,654 (18,254 + 200 + 200 splits are consistent
  with the card, the total is not); the card says 2,992 unique codes, see section 4 for what the files contain.
- mirror1 answers were produced by a model (`Reasoning -> ...` is generated text) and the "HTS US Code" there
  is the label; whether it matches the real ruling cannot be checked without CROSS.
- mirror2 has no card. `hts_code` is free text (alternatives, placeholders like `8468DRAFTING NOT IMPLEMENTED YET`).
  `cross_rulings_filtered.json` is a subset of `cross_rulings.json` without the original text.
- mirror1 test and validation descriptions repeat train descriptions verbatim in part (section 3), and
  about 12% of mirror1 rows repeat an earlier description (some with a different code). Exact-match leakage
  inflates scores; a leakage-free split should be built before reporting accuracy.
- Several mirror2 rulings may be near copies of each other (same product family); only exact duplicates are counted.
- Any mirror1 vs mirror2 overlap means evaluating on one and retrieving from the other leaks; split by ruling
  before anything is trained on both.
- rulings.cbp.gov is behind reCAPTCHA and was not touched.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "DATA.md")
    args = ap.parse_args()
    report = STATIC_HEAD + build_report(args.data_dir) + STATIC_TAIL
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
