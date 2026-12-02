#!/usr/bin/env bash
# Smoke test, train both LoRA arms, run beam inference on every split. Idempotent: re-run it after
# a spot interruption; finished trainings are skipped, training resumes from its last checkpoint
# and inference skips ids already written.
#   EPOCHS=1 BASE_MODEL=Qwen/Qwen2.5-1.5B EXP_DIR=data/exp RAW_DIR=results/raw bash scripts/gpu/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"
EPOCHS=${EPOCHS:-1}
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen2.5-1.5B}
EXP_DIR=${EXP_DIR:-data/exp}
RAW_DIR=${RAW_DIR:-results/raw}
mkdir -p out "$RAW_DIR"
for f in train_rag.jsonl train_norag.jsonl codes.txt eval_cal_temp.jsonl eval_cal_gate.jsonl eval_test.jsonl; do
  [ -s "$EXP_DIR/$f" ] || { echo "missing $EXP_DIR/$f (run scripts/build_experiment.py)"; exit 1; }
done

train() {  # name train_file [extra train_lora.py args]
  local name=$1 file=$2
  shift 2
  if [ -f "out/$name/train_config.json" ]; then echo "skip training $name (done)"; return; fi
  uv run python scripts/train_lora.py --base-model "$BASE_MODEL" --train-file "$file" \
    --out-dir "out/$name" --resume "$@" 2>&1 | tee -a "out/$name.log"
}

infer() {  # arm evidence raw_dir [extra infer_lora.py args]
  local arm=$1 ev=$2 raw=$3
  shift 3
  uv run python scripts/infer_lora.py --model-dir "out/$arm" --arm "$arm" --evidence "$ev" \
    --exp-dir "$EXP_DIR" --raw-dir "$raw" "$@" 2>&1 | tee -a "out/$arm.infer.log"
}

# smoke: 20 steps + beam search on 16 items catches OOM, tokenizer and CUDA problems in minutes
train smoke "$EXP_DIR/train_rag.jsonl" --max-steps 20 --save-steps 10
infer smoke on out/smoke-raw --splits cal_temp --limit 16

train lora-rag "$EXP_DIR/train_rag.jsonl" --epochs "$EPOCHS"
train lora-norag "$EXP_DIR/train_norag.jsonl" --epochs "$EPOCHS"
infer lora-rag on "$RAW_DIR"
infer lora-norag off "$RAW_DIR"
echo "all done: $RAW_DIR/lora-{rag,norag}_*.jsonl and out/lora-*/train_config.json"
