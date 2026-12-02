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
Run `scripts/make_report.py` to fill this block.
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
