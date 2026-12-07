"""Stage 1, SFT: LoRA fine-tuning on cleaned GSM8K reference solutions.

    python -m posttrain.sft [--config configs/smoke.yaml]

Trains on the 'sft' slice only, with the loss on the solution tokens (not the question).
Writes the merged model to outputs/models/sft.
"""
from __future__ import annotations

from datasets import Dataset

from .common import (cli, format_prompt, load_gsm8k, load_model, load_tokenizer, lora_config,
                     merge_and_save, save_log_history, stage_model_path, training_kwargs)


def build_dataset(cfg: dict, rows: list[dict]) -> Dataset:
    # Prompt-completion format: TRL masks the prompt, so only the solution is learned.
    # The completion ends the way evaluation expects: reasoning, then "#### <number>".
    return Dataset.from_list([
        {"prompt": format_prompt(cfg, r["question"]), "completion": r["rationale"]} for r in rows
    ])


def main():
    from trl import SFTConfig, SFTTrainer

    cfg, _ = cli(__doc__)
    s = cfg["sft"]
    rows = load_gsm8k(cfg)["sft"]
    val_n = int(s.get("val_size", 0))
    train_rows, val_rows = (rows[val_n:], rows[:val_n]) if val_n else (rows, [])

    base = stage_model_path(cfg, "base")
    tok = load_tokenizer(base)
    args = SFTConfig(**training_kwargs(cfg, "sft"), max_length=int(s["max_length"]),
                     completion_only_loss=True)
    trainer = SFTTrainer(
        model=load_model(base, for_training=True), args=args, processing_class=tok,
        train_dataset=build_dataset(cfg, train_rows),
        eval_dataset=build_dataset(cfg, val_rows) if val_rows else None,
        peft_config=lora_config(s),
    )
    trainer.train()
    save_log_history(trainer, cfg, "sft")
    merge_and_save(trainer, tok, stage_model_path(cfg, "sft"))
    print("SFT done ->", stage_model_path(cfg, "sft"))


if __name__ == "__main__":
    main()
