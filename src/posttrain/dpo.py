"""Stage 2b, DPO on the SFT model's own graded samples.

    python -m posttrain.dpo [--config configs/smoke.yaml]

Starts from the merged SFT model; with a LoRA adapter the reference model is the same
weights with the adapter disabled, so no second copy is loaded. Writes outputs/models/dpo.
"""
from __future__ import annotations

from datasets import Dataset

from .common import (cli, load_model, load_tokenizer, lora_config, merge_and_save, out_path,
                     read_jsonl, save_log_history, stage_model_path, training_kwargs)


def main():
    from trl import DPOConfig, DPOTrainer

    cfg, _ = cli(__doc__)
    d = cfg["dpo"]
    pairs = read_jsonl(out_path(cfg, "data", "dpo_pairs.jsonl"))
    if not pairs:
        raise SystemExit("No DPO pairs: run posttrain.pairs first (or enable pairs.gold_fallback)")
    rows = [{"prompt": p["prompt"], "chosen": p["chosen"], "rejected": p["rejected"]} for p in pairs]
    val_n = min(int(d.get("val_size", 0)), len(rows) // 5)
    train, val = (rows[val_n:], rows[:val_n]) if val_n else (rows, [])

    sft = stage_model_path(cfg, "sft")
    tok = load_tokenizer(sft)
    kw = training_kwargs(cfg, "dpo")
    if not val:
        kw.pop("eval_strategy", None), kw.pop("eval_steps", None)
    args = DPOConfig(**kw, beta=float(d["beta"]), loss_type=[d.get("loss_type", "sigmoid")],
                     max_length=int(d["max_length"]))
    trainer = DPOTrainer(
        model=load_model(sft, for_training=True), args=args, processing_class=tok,
        train_dataset=Dataset.from_list(train), eval_dataset=Dataset.from_list(val) if val else None,
        peft_config=lora_config(d),
    )
    trainer.train()
    save_log_history(trainer, cfg, "dpo")
    merge_and_save(trainer, tok, stage_model_path(cfg, "dpo"))
    print("DPO done ->", stage_model_path(cfg, "dpo"))


if __name__ == "__main__":
    main()
