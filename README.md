# hts-defer

hts-defer is a small retrieval-augmented model that assigns US Harmonized Tariff Schedule (HTS) codes to product
descriptions. It auto-files the codes it is sure about and hands the rest to a customs broker. The share of
auto-filed items that may be wrong is set by a target (for example 5%), and the gate that enforces it is
checked empirically on held-out, later rulings.

The gate (`src/hts_defer/handoff/risk_control.py`) picks a confidence threshold on a calibration set so that the
Clopper-Pearson upper bound on the error rate of auto-filed items stays under the target. Under a time split,
calibration and test rulings are not exchangeable, so there is no formal guarantee: the report states the
guarantee as "empirically checked under a time split" and gives the test-side error rate with its own
Clopper-Pearson interval.

## Evaluation protocol

- Time split: train on older rulings, evaluate on newer ones (`src/hts_defer/eval/protocol.py`).
- Four sets: train, `cal_temp` (fits the softmax temperature of log-likelihood scorers), `cal_gate` (calibrates the
  hand-off gate) and `test` (the only set numbers are reported on). No set is used for two jobs.
- Near-duplicates of training rulings are removed from the evaluation sets. Results are also reported on test items
  with no near-duplicate at Jaccard thresholds 0.5 and 0.6.
- Fixed subsets: every system is scored on the same sampled items of each set (`src/hts_defer/eval/experiment.py`),
  so systems can be compared item by item (paired bootstrap and exact McNemar test).
- 10-digit accuracy is reported separately for labels that had 8 digits and were padded with "00", plus the
  candidate recall ceiling (how often the gold code is among the candidates at all).
- Accuracy is reported at 2, 4, 6, 8 and 10 digits with 95% bootstrap confidence intervals.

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

### 10-digit accuracy on test items with no near-duplicate in train

| System | MinHash < 0.5 | MinHash < 0.6 | MinHash < 0.8 |
|---|---|---|---|
| bm25-vote | 16.0% [12.8%, 19.5%] | 16.0% [12.5%, 19.8%] | 16.0% [12.5%, 19.8%] |

Intervals treat rulings as independent; product families make them somewhat too narrow. Paired p-values are not corrected for multiple comparisons.

### 10-digit accuracy by label type

| System | Unpadded gold | n | 8-digit gold padded with 00 | n |
|---|---|---|---|---|
| bm25-vote | 18.7% [14.4%, 23.1%] | 299 | 7.9% [3.0%, 13.9%] | 101 |

### Hand-off: accuracy of auto-filed items

Gate calibrated on cal_gate, checked on test. Guarantee is empirically checked under a time split (no formal bound). Achieved accuracy has a two-sided 95% Clopper-Pearson interval.

| System | Level | Target (1 - alpha) | Achieved [95% CI] | Auto-filed | n auto | Error CI below alpha |
|---|---|---|---|---|---|---|
| bm25-vote | 10 | 90.0% | - | 0.0% | 0 | no |
| bm25-vote | 10 | 95.0% | - | 0.0% | 0 | no |
| bm25-vote | 10 | 99.0% | - | 0.0% | 0 | no |
| bm25-vote | 6 | 90.0% | - | 0.0% | 0 | no |
| bm25-vote | 6 | 95.0% | - | 0.0% | 0 | no |
| bm25-vote | 6 | 99.0% | - | 0.0% | 0 | no |

<!-- results:end -->

Reference row: ATLAS (arXiv 2509.18400) reports 57.5% at 6 digits and 40.0% at 10 digits on a random split. That is
a different protocol and is not comparable to the time-split numbers above.

## Reproduce

```
uv run python scripts/fetch_data.py       # 1. download sources
uv run python scripts/build_experiment.py # 2. time split, near-duplicate removal, fixed subsets, retrieval
uv run python scripts/run_bm25.py         # 3. retrieval-vote baseline
uv run python scripts/run_claude.py       # 4. Claude with retrieved rulings (needs ANTHROPIC_API_KEY)
bash scripts/gpu/run_all.sh               # 5. LoRA training and inference, with and without retrieval (GPU)
uv run python scripts/make_report.py      # 6. tables, results/*.json and the block above
```

Training details are in `docs/TRAINING.md`, and `docs/RESULTS_CHECKLIST.md` lists what each reported number must satisfy.

## Develop

```
uv run ruff check . && uv run pytest -q
```
