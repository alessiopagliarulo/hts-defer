# Training the LoRA classifier (Colab or a rented GPU)

Code is tested on CPU with fakes. Real training has not been run yet; the times and costs below are estimates.

## 1. Machine

- One GPU with 16-24 GB (Colab L4 or A100, or a rented RTX 4090 / A10 / L4).
- Base model: about 1-3B parameters. Default is `Qwen/Qwen2.5-1.5B`. Any causal LM on the Hub works.

## 2. Setup

    git clone <repo> && cd tariff-classifier
    pip install uv && uv sync --extra train
    # gated base models (e.g. Llama) need: huggingface-cli login

## 3. Build the training file

Input is a rulings jsonl, one `schema.Ruling` per line. Use only rulings from the TRAIN split (no
rulings from the calibration or test period).

    uv run python scripts/make_train_jsonl.py --rulings data/train_rulings.jsonl --out data/train.jsonl --evidence-k 3

Each record is `{prompt, target}`. The prompt contains up to 3 BM25 neighbors as evidence, never the
ruling itself. The target is the 10-digit code. Inference uses the same `build_prompt`, so keep
`--evidence-k` equal to the number of hits you pass at inference time.

## 3b. Dry run (no model, no GPU)

    uv run python scripts/train_lora.py --train-file data/train.jsonl --dry-run

Checks the file, prints the config and approximate token lengths. If many examples are above
`--max-len`, lower `--evidence-k` or `--budget`.

## 4. Train

    uv run python scripts/train_lora.py --base-model Qwen/Qwen2.5-1.5B \
      --train-file data/train.jsonl --out-dir out/lora \
      --epochs 2 --lr 2e-4 --rank 16 --max-len 1024 --seed 0

Defaults: bf16, gradient checkpointing, batch 2 x grad-accum 8 (effective 16), LoRA on all linear
layers, alpha = 2 x rank. If you run out of memory, use `--batch-size 1 --grad-accum 16`.

Estimate: 20k examples, ~600 tokens each, 2 epochs on one A100 or 4090 takes roughly 1-3 hours
(about $1-3 rented). Colab L4 is about 2x slower. Measure the first 50 steps and extrapolate.

## 5. Use it

    from hts_defer.train.codes import CodeTrie
    from hts_defer.train.scoring import HFClassifier, make_hf_score_fn

    trie = CodeTrie(all_train_hts10_codes)
    clf = HFClassifier(make_hf_score_fn("out/lora"), trie, k=10, temperature=T)

`predict(description, hits)` scores up to k candidate codes (the hits' codes plus siblings sharing the
6-digit prefix) by the model's log-likelihood and returns a softmax over them.

## 6. Calibrate the temperature

The probabilities feed the conformal / selective gate. Raw likelihoods are overconfident, so choose
`temperature` on the calibration set (for example minimize NLL of the true code), then freeze it
before touching the test set.

## 7. Record for the paper

- Base model id and revision (the exact Hub commit hash).
- Seed, epochs, lr, rank (alpha = 2 x rank, dropout 0.05), max-len, batch size, grad-accum.
  `train_lora.py` writes these to `out/lora/train_config.json`.
- Library versions (`uv pip freeze | grep -E "torch|transformers|peft"`), GPU type, wall-clock time.
- Training set size and date range, `--evidence-k`, `--budget`, candidate count k, tuned temperature.
- Run at least 3 seeds if you report a difference between methods.
