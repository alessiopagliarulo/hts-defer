# hts-defer

hts-defer predicts the 10-digit US Harmonized Tariff Schedule (HTS) code for a product description, auto-files the
codes it is confident about under an error target (for example at most 5% wrong), and sends the rest to a human
customs broker. It is evaluated on 400 customs rulings dated after the 36,192 rulings it learns from.

Results so far: only the BM25 retrieval baseline (`bm25-vote`) has run. It gets 16.0% of codes exactly right
(63.2% at 2 digits), and its confidence was never reliable enough to auto-file anything: at the 90, 95 and 99% targets, all 400
test items went to a broker (`results/bm25-vote.json`, `results/handoff.json`). 73 of the 400 test labels are codes
that no longer exist in today's schedule, and it gets none of those right (`results/gold_validity.json`).

## Status (what has actually run)

- Ran: the retrieval-vote baseline `bm25-vote` on the full protocol. Every number in Results comes from it.
- Not run yet: the Qwen2.5-1.5B LoRA arms (`lora-rag`, `lora-norag`). The training, beam-search inference and
  serving code is tested on CPU with a tiny model (`docs/TRAINING.md`), but no GPU run has happened, so there
  are no LoRA results.
- Out of scope: the `claude-rag` arm (`scripts/run_claude.py`). It needs an Anthropic API key, which this project
  does not have, so it has never run.

## Benchmark

The parsers read 70,985 items from three sources (`docs/DATA.md`): 18,651 + 51,702 CROSS rulings from two
mirrors and 632 e-commerce products (HSCodeComp, not rulings). Only the 51,702 rulings from the second mirror
carry a ruling date, and a time split needs dates, so the benchmark is those
51,702 rulings: 36,192 train, then 2,585 `cal_temp`, 5,170 `cal_gate` and 7,755 `test` in date order. Near-duplicates
of training rulings are removed from the evaluation sets (4, 4 and 1 rulings), and every system is scored on the
same fixed random subsets (1,000 / 1,500 / 400 items).

## Evaluation protocol

- Time split: train on older rulings, evaluate on newer ones (`src/hts_defer/eval/protocol.py`).
- Four sets: train, `cal_temp` (fits the softmax temperature of log-likelihood scorers), `cal_gate` (calibrates the
  hand-off gate) and `test` (the only set numbers are reported on). No set is used for two jobs.
- Near-duplicates of training rulings are removed from the evaluation sets. Results are also reported on test items
  with no near-duplicate at MinHash Jaccard thresholds 0.5, 0.6 and 0.8.
- Fixed subsets: every system is scored on the same sampled items of each set (`src/hts_defer/eval/experiment.py`),
  so systems can be compared item by item (paired bootstrap and exact McNemar test).
- 10-digit accuracy is reported separately for labels that had 8 digits and were padded with "00", plus the
  candidate recall ceiling (how often the gold code is among the candidates at all).
- Accuracy is reported at 2, 4, 6, 8 and 10 digits with 95% bootstrap confidence intervals.
- Sample size limits: with 400 test items, a 95% interval around 16% accuracy is about +-3.6 points. A 99% target
  can only pass calibration with at least 299 error-free auto-filed calibration items (0.99^299 < 0.05), so at the
  1,500-item `cal_gate` the 99% target is only reachable by a very confident model.

## How the hand-off gate works

Terms: alpha is the allowed error rate among auto-filed items (the target is 1 - alpha); delta = 0.05 is the
allowed chance that the calibration check itself is wrong.

The gate (`src/hts_defer/handoff/risk_control.py`) picks a confidence threshold on a calibration set so that the
Clopper-Pearson upper bound (one-sided, confidence 1 - delta, delta = 0.05) on the error rate of auto-filed items
stays under the target. Thresholds come from a fixed grid from 0.95 down to 0.30, scanned in order and stopping at the
first failure (fixed-sequence testing, so no multiple-testing correction is needed). Under a time split,
calibration and test rulings are not exchangeable, so this is a target, not a guarantee: the report gives the
test-side error rate of auto-filed items with its own Clopper-Pearson interval.

The hierarchical gate (`src/hts_defer/handoff/hierarchy.py`) backs off when the full code is uncertain: it tries
10 digits, then 8, 6 and 4, and auto-files at the deepest level whose calibrated gate passes the target, else defers.
Each level is calibrated only on the calibration items deeper levels did not file (details under Results).

## Data

No dataset is redistributed in this repository. Fetch it yourself, then process it:

```
uv sync
uv run python scripts/fetch_data.py
uv run python scripts/audit_data.py        # writes docs/DATA.md
```

`scripts/fetch_data.py` downloads the sources listed in `docs/DATA.md` into the gitignored `data/raw/`, and the
parsers write `data/processed/`. One of the sources (`orlandowhite/hts-cross-rulings` on Hugging Face) states
no license, so neither its data nor its product descriptions are included here: `results/raw/` holds only ruling
ids, HTS codes and scores.

Attribution for the other source, as its dataset card requires:

CROSS Rulings HTS Dataset for Tariff Classification by Flexify.AI Inc. (https://www.flexify.ai)

Original dataset: https://huggingface.co/datasets/flexifyai/cross_rulings_hts_dataset_for_tariffs. The copy used
here is a re-upload (`Dayanand314Krishna/cross_rulings_hts_dataset_for_tariffs`), released under the Apache License
2.0. It was modified: rows were parsed and normalized (codes reduced to 10 digits, one code kept per row). The
underlying rulings come from US Customs and Border Protection (CROSS).

## Results

<!-- results:start -->

### Accuracy on the time-split test set (95% bootstrap CIs)

| System | n | Acc@2 | Acc@4 | Acc@6 | Acc@8 | Acc@10 | Recall ceiling @10 | $/1k items | p50 ms |
|---|---|---|---|---|---|---|---|---|---|
| bm25-vote | 400 | 63.2% [58.7%, 68.0%] | 41.5% [36.8%, 46.2%] | 28.5% [24.0%, 33.0%] | 20.8% [16.8%, 24.8%] | 16.0% [12.5%, 19.8%] | 30.8% | 0.00 | 0 |
| ATLAS (published, random split, not comparable) | - | - | - | 57.5% | - | 40.0% | - | - | - |

Acc@k: the top-ranked code is right on its first k digits. Recall ceiling @10: the gold code is among the candidates at all. $/1k items and p50 ms: inference cost and median latency.

### 10-digit accuracy on test items with no near-duplicate in train

| System | MinHash < 0.5 | MinHash < 0.6 | MinHash < 0.8 |
|---|---|---|---|
| bm25-vote | 16.0% [12.8%, 19.5%], n=399 | 16.0% [12.5%, 19.8%], n=400 | 16.0% [12.5%, 19.8%], n=400 |

A column equal to the full test set means no test item had a near-duplicate at that threshold. Intervals treat rulings as independent; product families make them somewhat too narrow. Paired p-values are not corrected for multiple comparisons.

### 10-digit accuracy by label type

| System | Unpadded gold | n | 8-digit gold padded with 00 | n |
|---|---|---|---|---|
| bm25-vote | 18.7% [14.4%, 23.1%] | 299 | 7.9% [3.0%, 13.9%] | 101 |

### Accuracy by whether the gold code is in the current schedule

Gold codes are checked against the current USITC schedule (scripts/gold_validity.py). A retired gold code can still be the right answer for its ruling date: the code may have been renumbered after the ruling, so a miss here may be label drift rather than a model error. Intervals are exact two-sided 95% Clopper-Pearson, since several cells are small or 0/n.

| System | Gold code | n | Acc@10 | Acc@8 |
|---|---|---|---|---|
| bm25-vote | Valid at 10 digits | 297 | 21.2% [16.7%, 26.3%] | 25.9% [21.0%, 31.3%] |
| bm25-vote | 8-digit gold padded with 00, 8-digit line valid | 30 | 3.3% [0.1%, 17.2%] | 10.0% [2.1%, 26.5%] |
| bm25-vote | Retired at 10 digits, 8-digit line valid | 19 | 0.0% [0.0%, 17.6%] | 15.8% [3.4%, 39.6%] |
| bm25-vote | Retired at 8 digits | 54 | 0.0% [0.0%, 6.6%] | 0.0% [0.0%, 6.6%] |

### Hand-off: accuracy of auto-filed items

Gate calibrated on cal_gate, checked on test. The accuracy target is empirically checked under a time split (no formal bound). Achieved accuracy has a two-sided 95% Clopper-Pearson interval.

| System | Level | Target (1 - alpha) | Achieved [95% CI] | Auto-filed | n auto | Test error under target? (upper end of two-sided 95% CP) |
|---|---|---|---|---|---|---|
| bm25-vote | 10 | 90.0% | - | 0.0% | 0 | n/a |
| bm25-vote | 10 | 95.0% | - | 0.0% | 0 | n/a |
| bm25-vote | 10 | 99.0% | - | 0.0% | 0 | n/a |
| bm25-vote | 6 | 90.0% | - | 0.0% | 0 | n/a |
| bm25-vote | 6 | 95.0% | - | 0.0% | 0 | n/a |
| bm25-vote | 6 | 99.0% | - | 0.0% | 0 | n/a |

### Hierarchical hand-off: back off 10 > 8 > 6 > 4 digits

Each item is auto-filed at the deepest level whose gate passes; otherwise it goes to a broker. Each level's gate is calibrated on cal_gate items that deeper levels did not file. An item filed at L digits counts as correct when its L-digit prefix is right, so the blended accuracy mixes granularities. Each level is tested at delta = 0.05 on its own: all four hold together with probability at least 0.80 (no correction).

| System | Target | Achieved [95% CI] | Auto-filed | Auto-filed by level | Accuracy by level | Deferred |
|---|---|---|---|---|---|---|
| bm25-vote | 90.0% | - | 0.0% | 10: 0.0%, 8: 0.0%, 6: 0.0%, 4: 0.0% | 10: -, 8: -, 6: -, 4: - | 100.0% |
| bm25-vote | 95.0% | - | 0.0% | 10: 0.0%, 8: 0.0%, 6: 0.0%, 4: 0.0% | 10: -, 8: -, 6: -, 4: - | 100.0% |
| bm25-vote | 99.0% | - | 0.0% | 10: 0.0%, 8: 0.0%, 6: 0.0%, 4: 0.0% | 10: -, 8: -, 6: -, 4: - | 100.0% |

### Cost per 1,000 items: bm25-vote

A wrong auto-filed code costs $500 (assumption, not a sourced figure); a broker review costs $15 (Clearit's published fee per additional HTS classification). Sources: README, Cost model. Thresholds are picked on cal_gate, costs are measured on the 400 test items.

| Option | Wrong auto-filed / 1k | Sent to broker / 1k | Expected cost / 1k |
|---|---|---|---|
| defer everything (cheapest, tied with 7 others) | 0.0 | 1000.0 | $15,000 |
| 10-digit gate, target 90.0% | 0.0 | 1000.0 | $15,000 |
| 10-digit gate, target 95.0% | 0.0 | 1000.0 | $15,000 |
| 10-digit gate, target 99.0% | 0.0 | 1000.0 | $15,000 |
| hierarchical 10>8>6>4, target 90.0% | 0.0 | 1000.0 | $15,000 |
| hierarchical 10>8>6>4, target 95.0% | 0.0 | 1000.0 | $15,000 |
| hierarchical 10>8>6>4, target 99.0% | 0.0 | 1000.0 | $15,000 |
| cost-optimal 10-digit threshold (picked on cal_gate) | 0.0 | 1000.0 | $15,000 |

Sensitivity (bm25-vote): cost-optimal 10-digit threshold for each cost pair, picked on cal_gate, costed on test. A saving counts only when its 95% bootstrap CI is below zero. The 9 cost pairs are not corrected for multiple comparisons, and the bootstrap resamples test items only, holding the cal_gate threshold fixed. These thresholds minimise cost with no error target, so they can auto-file items the risk-controlled gate above refuses.

| Cost of a wrong code | Cost of a review | Auto-filed | Expected cost / 1k | Defer everything / 1k | Difference [95% CI] | Saves (CI below 0) |
|---|---|---|---|---|---|---|
| $100 | $15 | 0.0% | $15,000 | $15,000 | +$0 [+$0, +$0] | no |
| $100 | $39 | 0.0% | $38,810 | $38,810 | +$0 [+$0, +$0] | no |
| $100 | $75 | 19.2% | $71,562 | $75,000 | -$3,438 [-$5,812, -$1,248] | yes |
| $500 | $15 | 0.0% | $15,000 | $15,000 | +$0 [+$0, +$0] | no |
| $500 | $39 | 0.0% | $38,810 | $38,810 | +$0 [+$0, +$0] | no |
| $500 | $75 | 0.0% | $75,000 | $75,000 | +$0 [+$0, +$0] | no |
| $2,500 | $15 | 0.0% | $15,000 | $15,000 | +$0 [+$0, +$0] | no |
| $2,500 | $39 | 0.0% | $38,810 | $38,810 | +$0 [+$0, +$0] | no |
| $2,500 | $75 | 0.0% | $75,000 | $75,000 | +$0 [+$0, +$0] | no |

<!-- results:end -->

Reference row: ATLAS (arXiv 2509.18400) reports 57.5% at 6 digits and 40.0% at 10 digits on a random split. That is
a different protocol and is not comparable to the time-split numbers above.

## Cost model

`scripts/make_report.py` prices each hand-off option per 1,000 items: wrong auto-filed codes times the cost of a
wrong code, plus items sent to a broker times the cost of one broker classification (`src/hts_defer/handoff/cost.py`).
Thresholds are picked on `cal_gate` and costed on test; the cheapest option is marked in `results/cost.json`.

- Cost of a broker classification: $15, the published price per additional HTS classification on Clearit's US
  rate card (https://www.clearit.com/usa/pricing). Sensitivity range: $15 to $75. $38.81 is one hour at the O*NET
  median wage for customs brokers (https://www.onetonline.org/link/localwages/13-1041.08; the hour is an assumption),
  and $75 is the low end of a vendor's per-product classification fee (https://suaidglobal.com/insights/customs-broker-fees-2026/,
  no source cited there).
- Cost of a wrong auto-filed code: $500, an assumption. No public source prices one wrong code. The bound is
  19 U.S.C. 1592(c) (https://www.law.cornell.edu/uscode/text/19/1592): a negligent error can cost up to 2x the duty
  lost (20% of dutiable value if none was lost), gross negligence 4x (40%). For scale, CBP reports $333,713,429,999 in
  duties, taxes and fees over 112,262,124 entry summaries in FY2026 (https://www.cbp.gov/newsroom/stats/trade),
  about $2,973 per entry summary (our division). That is revenue scale per entry, not the cost of an error, and an
  entry covers many lines.
  Sensitivity range: $100 to $2,500.
- A code the hierarchical gate files at fewer than 10 digits is charged a full broker classification, since a broker
  still has to finish it (the broker time a correct prefix saves is not credited), plus the wrong-code cost if the
  filed prefix is wrong.
- So under this model the hierarchical gate can only tie or cost more than the 10-digit gate at the same target (its
  10-digit step is the same gate); its value is the share of items it narrows to a prefix, not a lower cost here.
- A saving against "defer everything" counts only when its 95% bootstrap interval is below zero.

## Reproduce

```
uv run python scripts/fetch_data.py       # 1. download sources
uv run python scripts/audit_data.py       # 2. parse into data/processed/ and write docs/DATA.md
uv run python scripts/build_experiment.py --data data/processed/rulings_mirror2.jsonl \
    --raw-dir data/raw --out-dir data/exp --results-dir results   # 3. time split, near-dup removal, subsets, retrieval
uv run python scripts/run_bm25.py         # 4. retrieval-vote baseline
uv run python scripts/run_claude.py       # 5. Claude with retrieved rulings (needs ANTHROPIC_API_KEY; never run here)
bash scripts/gpu/run_all.sh               # 6. LoRA training and inference (GPU; not run yet, see docs/TRAINING.md)
uv run python scripts/make_report.py      # 7. tables, results/*.json and the block above
```

Training details are in `docs/TRAINING.md`, and `docs/RESULTS_CHECKLIST.md` lists what each reported number must satisfy.

## Develop

```
uv run ruff check . && uv run pytest -q
```
