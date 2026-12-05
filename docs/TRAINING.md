# Training and serving the LoRA arms (AWS g6.xlarge, 1x NVIDIA L4 24 GB)

Code is tested on CPU with fakes, and the GPU path was smoke-tested on CPU with a tiny random
Qwen2.5 (train, resume, beam inference). Real times below are estimates until `train_config.json`
from the real run replaces them.

Status (2026-12-05): no GPU run has happened, so there is no trained adapter and no LoRA result. An attempt to
launch the g6.xlarge failed before any instance started: the AWS account is on the Free plan, which rejects
instance types outside the Free Tier (`InvalidParameterCombination: The specified instance type is not eligible
for Free Tier`), even with the G/VT vCPU quota approved. Nothing was billed.

## The experiment

Two LoRA arms of `Qwen/Qwen2.5-1.5B`, identical except retrieval:

- `lora-rag`: trained on `data/exp/train_rag.jsonl`, prompted with the top `EVIDENCE_K` (3) hybrid hits.
- `lora-norag`: trained on `data/exp/train_norag.jsonl`, prompted with no evidence.

Both decode by trie-constrained beam search over every valid code in `data/exp/codes.txt`
(`src/hts_defer/train/beam.py`): the model may only emit a digit that continues a valid code, then
EOS. The candidate set is therefore not limited to what retrieval found. A candidate's score is the
model's summed log-prob of code + EOS (`score_kind: "loglik"`); the report turns it into
probabilities with a temperature tuned on `cal_temp`.

## 1. Machine

- AMI: "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)". torch in `uv.lock` is built
  for CUDA 13, so the NVIDIA driver must be >= 580 (`setup.sh` fails loudly if CUDA is unusable).
- Instance: g6.xlarge (1x L4, 4 vCPU, 16 GB RAM), spot is fine: everything below resumes.
- Copy `data/exp/` (from `scripts/build_experiment.py`, never committed) into the repo checkout.

### Launching it (AWS CLI, us-east-1)

The account must be on the Paid plan (Free-plan accounts reject GPU types). Run from the repo root:

    IP=$(curl -s https://checkip.amazonaws.com)
    AMI=$(aws ec2 describe-images --owners amazon --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text \
      --filters "Name=name,Values=Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*" "Name=state,Values=available")
    aws ec2 create-key-pair --key-name hts-defer --key-type ed25519 --query KeyMaterial --output text > ~/.ssh/hts-defer.pem
    chmod 600 ~/.ssh/hts-defer.pem
    SG=$(aws ec2 create-security-group --group-name hts-defer --description "hts-defer ssh" --query GroupId --output text)
    aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 --cidr "$IP/32"
    aws ec2 run-instances --image-id "$AMI" --instance-type g6.xlarge --key-name hts-defer --security-group-ids "$SG" \
      --instance-initiated-shutdown-behavior terminate \
      --instance-market-options '{"MarketType":"spot","SpotOptions":{"SpotInstanceType":"one-time"}}' \
      --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":120,"VolumeType":"gp3"}}]' \
      --tag-specifications 'ResourceType=instance,Tags=[{Key=project,Value=hts-defer}]'

On the box, first `sudo shutdown -h +240` (the instance then terminates itself after 4 hours). Copy the repo and
`data/exp/` with `rsync`, run sections 2 and 3, copy `results/raw/` and `out/*/train_config.json` back, then
`aws ec2 terminate-instances`, `aws ec2 delete-key-pair --key-name hts-defer` and `aws ec2 delete-security-group`.

## 2. Setup (once)

    bash scripts/gpu/setup.sh

Installs uv, runs `uv sync --extra train --extra embed`, prints `nvidia-smi` and the torch CUDA check.

## 3. Train and infer both arms

    EPOCHS=1 bash scripts/gpu/run_all.sh        # run under tmux/nohup; re-run after a spot interruption

Steps (each skipped or resumed if already done):

1. Smoke: 20 training steps into `out/smoke`, then beam inference on 16 `cal_temp` items into
   `out/smoke-raw/`. Catches OOM, tokenizer and CUDA problems in a few minutes.
2. `out/lora-rag` from `train_rag.jsonl`, `out/lora-norag` from `train_norag.jsonl`. Checkpoints
   every 200 optimizer steps (`--save-steps`), `--resume` continues from the last one.
3. `scripts/infer_lora.py` for both arms on `cal_temp cal_gate test` ->
   `results/raw/lora-{rag,norag}_<split>.jsonl` (RawPred). Resumable: ids already written are skipped.

Logs: `out/<name>.log` and `out/<arm>.infer.log`. Variables: `EPOCHS` (1), `BASE_MODEL`
(`Qwen/Qwen2.5-1.5B`), `EXP_DIR` (`data/exp`), `RAW_DIR` (`results/raw`).

The pieces by hand:

    uv run python scripts/train_lora.py --train-file data/exp/train_rag.jsonl --out-dir out/lora-rag \
      --epochs 1 --resume                      # add --max-steps 20 for a smoke test, --dry-run for no GPU
    uv run python scripts/infer_lora.py --model-dir out/lora-rag --arm lora-rag --evidence on \
      --exp-dir data/exp --raw-dir results/raw --splits cal_temp cal_gate test   # --width 10 --batch-size 8

Training defaults: bf16, gradient checkpointing, batch 2 x grad-accum 8 (effective 16), LoRA rank 16
on all linear layers, alpha 32, dropout 0.05, lr 2e-4 cosine, max-len 1024 (prompt left-truncated so
the product description is kept). If you run out of memory: `--batch-size 1 --grad-accum 16`.
Inference truncates prompts to the adapter's `max_len` from its `train_config.json`, exactly as training.

Estimate (about 36k training rulings): `lora-rag` ~700 tokens/example, about 1.5-2.5 h for one epoch
on an L4; `lora-norag` ~120 tokens/example, about 20-40 min; inference ~2.9k items per arm at a few
items/s, about 10-20 min per arm. Total about 2.5-4 h. Read the real numbers from
`out/*/train_config.json` (`wall_clock_s`, `tokens_per_s`) and the `items_per_s` lines in the infer logs.

## 4. What gets recorded (`out/<arm>/train_config.json`)

All CLI hyperparameters plus `n_examples`, `avg_tokens_per_example`, `global_steps`,
`resumed_from_step`, `wall_clock_s` (this session only; if resumed, `est_full_run_s` extrapolates to
all steps), `tokens_per_s`, `gpu`, `torch` / `transformers` / `peft` versions,
`base_model_commit` (the exact Hub revision), `train_loss`, `final_loss`. Copy these files into
`results/` (no data in them) so the numbers are committed with the run.

## 5. Serve the real model (Docker, GPU)

The temperature comes from `cal_temp` and `TAU` from the gate calibrated on `cal_gate` (both in the
report). Build and run on the GPU box (NVIDIA Container Toolkit; the DLAMI has it):

    docker build -f Dockerfile.gpu -t hts-defer-gpu .
    docker run --rm --gpus all -p 127.0.0.1:8000:8000 \
      -v "$PWD/data/exp:/app/data/exp:ro" -v "$PWD/out:/app/out:ro" -v "$HOME/.cache/huggingface:/hf" \
      -e MODEL_DIR=/app/out/lora-rag -e TEMPERATURE=<T> -e TAU=<tau> -e LEVEL=10 -e BEAM_WIDTH=10 \
      hts-defer-gpu

Without Docker: `MODEL_DIR=out/lora-rag TEMPERATURE=<T> TAU=<tau> uv run python -m hts_defer.serve`.
Without `MODEL_DIR` the same command serves the stub demo.

The service: hybrid retrieval (BM25 + `BAAI/bge-small-en-v1.5` dense index from `data/exp/dense/`)
over the train rulings, top 3 hits in the prompt, beam search, then "auto" if the top-1 probability
at `LEVEL` digits is >= `TAU`, else "defer" to a broker.

## 6. Load test and cost per 1k items

    uv run python scripts/loadtest.py --url http://127.0.0.1:8000 --concurrency 4 --requests 300 \
      --descriptions-file <one description per line> --usd-per-hour <g6.xlarge price> --out results/loadtest.json

`usd_per_1k_items = usd_per_hour / (rps * 3600) * 1000`. Use the price you actually paid (spot or
on-demand) and say which. Do not put a real product-description file in the repo if its source has
no license.

## 7. Before a number goes on the resume

Follow `docs/RESULTS_CHECKLIST.md`. One seed per arm is what this run produces; say so, or run more
seeds before claiming a difference between arms.
