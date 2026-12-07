"""Stage 3, GRPO with verifiable rewards (RLVR) on questions no earlier stage has seen.

    python -m posttrain.grpo                              # from DPO (grpo.start_from: dpo)
    python -m posttrain.grpo --set grpo.start_from=sft    # ablation: GRPO without DPO

Reward = correctness (right number after '####') + 0.2 x format. Writes outputs/models/grpo
(or outputs/models/grpo_from_sft for the ablation).
"""
from __future__ import annotations

from datasets import Dataset

from .answers import correctness_reward, format_reward
from .common import (cli, format_prompt, load_gsm8k, load_model, load_tokenizer, lora_config,
                     merge_and_save, save_log_history, stage_model_path, training_kwargs)


def main():
    from trl import GRPOConfig, GRPOTrainer

    cfg, _ = cli(__doc__)
    g = cfg["grpo"]
    start = g.get("start_from", "dpo")
    dest = stage_model_path(cfg, "grpo" if start == "dpo" else f"grpo_from_{start}")
    rows = load_gsm8k(cfg)["grpo"]
    ds = Dataset.from_list([{"prompt": format_prompt(cfg, r["question"]), "gold": r["gold"]} for r in rows])

    src = stage_model_path(cfg, start)
    tok = load_tokenizer(src)
    kw = training_kwargs(cfg, "grpo")
    kw.pop("eval_strategy", None), kw.pop("eval_steps", None)
    args = GRPOConfig(
        **kw,
        num_generations=int(g["num_generations"]),
        max_completion_length=int(g["max_completion_length"]),
        temperature=float(g["temperature"]),
        beta=float(g["beta"]),
        loss_type=g["loss_type"],
        reward_weights=[float(w) for w in g["reward_weights"]],
        mask_truncated_completions=bool(g["mask_truncated_completions"]),
        use_vllm=bool(g.get("use_vllm", False)),
        log_completions=False,
    )
    trainer = GRPOTrainer(
        model=load_model(src, for_training=True), reward_funcs=[correctness_reward, format_reward],
        args=args, train_dataset=ds, processing_class=tok, peft_config=lora_config(g),
    )
    trainer.train()
    save_log_history(trainer, cfg, "grpo" if start == "dpo" else f"grpo_from_{start}")
    merge_and_save(trainer, tok, dest)
    print("GRPO done ->", dest)


if __name__ == "__main__":
    main()
