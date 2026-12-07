"""Forgetting check: does math post-training cost general ability?

    python -m posttrain.forgetting [--config configs/smoke.yaml]

Runs lm-evaluation-harness on the stages in lm_eval.stages (default: base and grpo) and writes
results/forgetting.json. Tasks and metrics come from the config.
"""
from __future__ import annotations

from .common import cli, out_path, stage_model_path, write_json

DEFAULT = {"stages": ["base", "grpo"], "batch_size": 16, "limit": None,
           "tasks": {"arc_easy": "acc_norm,none", "hellaswag": "acc_norm,none"}}


def main():
    import lm_eval
    import torch

    cfg, _ = cli(__doc__)
    lcfg = {**DEFAULT, **cfg.get("lm_eval", {})}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {}
    for stage in lcfg["stages"]:
        res = lm_eval.simple_evaluate(
            model="hf", model_args=f"pretrained={stage_model_path(cfg, stage)}",
            tasks=list(lcfg["tasks"]), batch_size=lcfg["batch_size"], limit=lcfg["limit"], device=device,
        )
        out[stage] = {t: res["results"][t].get(metric) for t, metric in lcfg["tasks"].items()}
        print(stage, out[stage])
    write_json({"limit": lcfg["limit"], "scores": out}, out_path({"output_dir": cfg["results_dir"]}, "forgetting.json"))


if __name__ == "__main__":
    main()
