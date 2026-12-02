"""LoRA supervised fine-tuning of a small causal LM on {prompt, target} jsonl.

Needs the `train` extra (torch, transformers, peft) except with --dry-run, which loads no model.
Prompt and target are tokenized separately and concatenated (+ EOS); loss is on the target only.
Defaults (bf16, gradient checkpointing, batch 2 x accum 8) fit one 16-24 GB GPU for a 1-3B model.
Checkpoints every --save-steps; --resume continues from the last one (spot interruptions).
Writes out-dir/train_config.json (hyperparameters, timing, GPU, library versions, base commit).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

CHARS_PER_TOKEN = 3.0  # rough; used only by --dry-run, which does not load a tokenizer


def load_jsonl(path: str) -> list[dict[str, str]]:
    rows = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if not all(isinstance(r.get(k), str) and r[k] for k in ("prompt", "target")):
            raise SystemExit(f"{path}:{n}: need non-empty string fields 'prompt' and 'target'")
        rows.append(r)
    if not rows:
        raise SystemExit(f"{path}: no examples")
    return rows


def dry_run(rows: list[dict[str, str]], cfg: dict) -> None:
    toks = [(len(r["prompt"]) + len(r["target"])) / CHARS_PER_TOKEN for r in rows]
    too_long = sum(t > cfg["max_len"] for t in toks)
    print(json.dumps(cfg, indent=2))
    print(f"examples: {len(rows)}")
    print(
        f"approx tokens (chars/{CHARS_PER_TOKEN:g}): min {min(toks):.0f} "
        f"median {statistics.median(toks):.0f} max {max(toks):.0f}; "
        f"{too_long} above max_len {cfg['max_len']} (prompt gets left-truncated)"
    )
    print("dry run ok, no model loaded")


def train(rows: list[dict[str, str]], cfg: dict) -> None:  # pragma: no cover
    import peft
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        set_seed,
    )
    from transformers.trainer_utils import get_last_checkpoint

    set_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    class DS(Dataset):
        def __init__(self):
            self.items = []
            prompts = tok([r["prompt"] for r in rows], add_special_tokens=True)["input_ids"]
            targets = tok([r["target"] for r in rows], add_special_tokens=False)["input_ids"]
            for p, t in zip(prompts, targets, strict=True):
                t = t + [tok.eos_token_id]
                p = p[-(cfg["max_len"] - len(t)):]  # keep the end of the prompt (the product)
                self.items.append((p + t, [-100] * len(p) + t))

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.items[i]

    def collate(batch):
        n = max(len(ids) for ids, _ in batch)
        ids = [i + [pad] * (n - len(i)) for i, _ in batch]
        lab = [lb + [-100] * (n - len(lb)) for _, lb in batch]
        att = [[1] * len(i) + [0] * (n - len(i)) for i, _ in batch]
        return {k: torch.tensor(v) for k, v in
                (("input_ids", ids), ("labels", lab), ("attention_mask", att))}

    ds = DS()
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], dtype=torch.bfloat16)
    try:  # exact Hub revision of the base model: the cached snapshot dir is named by commit
        from huggingface_hub import snapshot_download

        commit = Path(snapshot_download(cfg["base_model"], local_files_only=True)).name
    except (OSError, ValueError):  # a local path, or not in the Hub cache
        commit = None
    model.enable_input_require_grads()  # needed for gradient checkpointing with a frozen base
    model = get_peft_model(model, LoraConfig(
        r=cfg["rank"], lora_alpha=2 * cfg["rank"], lora_dropout=0.05,
        target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    args = TrainingArguments(
        output_dir=cfg["out_dir"], num_train_epochs=cfg["epochs"], max_steps=cfg["max_steps"],
        learning_rate=cfg["lr"], per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"], bf16=True, gradient_checkpointing=True,
        lr_scheduler_type="cosine", warmup_steps=0.03, logging_steps=10, save_strategy="steps",
        save_steps=cfg["save_steps"], save_total_limit=2, seed=cfg["seed"], report_to="none",
        remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=collate)
    last = get_last_checkpoint(cfg["out_dir"]) if cfg["resume"] and Path(cfg["out_dir"]).is_dir() else None
    start = 0
    if last:
        print(f"resuming from {last}")
        start = int(Path(last).name.split("-")[-1])
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=last)
    secs = time.time() - t0
    model.save_pretrained(cfg["out_dir"])
    tok.save_pretrained(cfg["out_dir"])
    steps = trainer.state.global_step
    run_steps = steps - start
    avg_tokens = sum(len(i) for i, _ in ds.items) / len(ds)
    seen = run_steps * cfg["batch_size"] * cfg["grad_accum"]
    record = {
        **cfg,
        "n_examples": len(ds), "avg_tokens_per_example": round(avg_tokens, 1),
        "global_steps": steps, "resumed_from_step": start,
        "wall_clock_s": round(secs, 1),  # this session only; see resumed_from_step
        "est_full_run_s": round(secs * steps / run_steps, 1) if run_steps else None,
        "tokens_per_s": round(seen * avg_tokens / secs, 1) if secs else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "peft": peft.__version__, "base_model_commit": commit,
        "train_loss": result.training_loss,  # mean over this session's steps
        "final_loss": next((h["loss"] for h in reversed(trainer.state.log_history) if "loss" in h), None),
    }
    (Path(cfg["out_dir"]) / "train_config.json").write_text(json.dumps(record, indent=2))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--out-dir", default="out/lora")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=-1, help="stop after N steps (smoke test)")
    ap.add_argument("--save-steps", type=int, default=200, help="checkpoint every N steps")
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint in out-dir")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cfg = {k: v for k, v in vars(a).items() if k != "dry_run"}
    rows = load_jsonl(a.train_file)
    dry_run(rows, cfg) if a.dry_run else train(rows, cfg)


if __name__ == "__main__":
    main()
