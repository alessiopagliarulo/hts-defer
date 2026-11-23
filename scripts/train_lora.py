"""LoRA supervised fine-tuning of a small causal LM on {prompt, target} jsonl.

Needs the `train` extra (torch, transformers, peft) except with --dry-run, which loads no model.
Prompt and target are tokenized separately and concatenated (+ EOS); loss is on the target only.
Defaults (bf16, gradient checkpointing, batch 2 x accum 8) fit one 16-24 GB GPU for a 1-3B model.
"""
from __future__ import annotations

import argparse
import json
import statistics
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
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    class DS(Dataset):
        def __init__(self):
            self.items = []
            for r in rows:
                p = tok(r["prompt"], add_special_tokens=True)["input_ids"]
                t = tok(r["target"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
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

    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], torch_dtype=torch.bfloat16)
    model.enable_input_require_grads()  # needed for gradient checkpointing with a frozen base
    model = get_peft_model(model, LoraConfig(
        r=cfg["rank"], lora_alpha=2 * cfg["rank"], lora_dropout=0.05,
        target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    args = TrainingArguments(
        output_dir=cfg["out_dir"], num_train_epochs=cfg["epochs"], learning_rate=cfg["lr"],
        per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"], bf16=True, gradient_checkpointing=True,
        lr_scheduler_type="cosine", warmup_ratio=0.03, logging_steps=10, save_strategy="epoch",
        save_total_limit=2, seed=cfg["seed"], report_to="none", remove_unused_columns=False)
    Trainer(model=model, args=args, train_dataset=DS(), data_collator=collate).train()
    model.save_pretrained(cfg["out_dir"])
    tok.save_pretrained(cfg["out_dir"])
    (Path(cfg["out_dir"]) / "train_config.json").write_text(json.dumps(cfg, indent=2))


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
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cfg = {k: v for k, v in vars(a).items() if k != "dry_run"}
    rows = load_jsonl(a.train_file)
    dry_run(rows, cfg) if a.dry_run else train(rows, cfg)


if __name__ == "__main__":
    main()
