"""Collect every stage's results into results/README_results.md and a training-curve plot.

    python -m posttrain.report [--config configs/smoke.yaml]

Only reads files the other stages wrote; prints 'pending' for anything not run yet.
"""
from __future__ import annotations

import json
from pathlib import Path

from .common import cli

ORDER = ["base", "instruct", "sft", "dpo", "grpo", "grpo_from_sft"]
LABELS = ["correct", "correct_but_unformatted", "no_final_answer", "arithmetic_error", "reasoning_error"]


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def main():
    cfg, _ = cli(__doc__)
    res, outd = Path(cfg["results_dir"]), Path(cfg["output_dir"])
    lines = ["# Results", "", f"Config: base model `{cfg['base_model']}`, GSM8K test, greedy decoding.", "",
             "| stage | strict acc. | lenient acc. | format | " + " | ".join(LABELS[1:]) + " |",
             "|---|---|---|---|" + "---|" * (len(LABELS) - 1)]
    for name in ORDER:
        m = _load(res / f"eval_{name}.json")
        if m is None:
            lines.append(f"| {name} | pending | | | " + " | " * (len(LABELS) - 1))
            continue
        fb = m["failure_breakdown"]
        lines.append(f"| {name} | {m['accuracy_strict']:.1%} | {m['accuracy_lenient']:.1%} | {m['format_rate']:.1%} | "
                     + " | ".join(str(fb.get(k, 0)) for k in LABELS[1:]) + " |")
    for title, fname in [("Data", outd / "data" / "data_report.json"), ("DPO pairs", res / "pairs_report.json"),
                         ("Forgetting check", res / "forgetting.json")]:
        d = _load(fname)
        lines += ["", f"## {title}", "", "pending" if d is None else "```json\n" + json.dumps(d, indent=2) + "\n```"]

    curves = {s: _load(outd / "logs" / f"{s}_log_history.json") for s in ("sft", "dpo", "grpo")}
    if any(curves.values()):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        keys = {"sft": "loss", "dpo": "loss", "grpo": "reward"}
        fig, axes = plt.subplots(1, 3, figsize=(12, 3))
        for ax, (s, hist) in zip(axes, curves.items()):
            pts = [(h["step"], h[keys[s]]) for h in hist or [] if keys[s] in h]
            if pts:
                ax.plot(*zip(*pts))
            ax.set_title(f"{s}: {keys[s]}")
            ax.set_xlabel("step")
        fig.tight_layout()
        fig.savefig(res / "training_curves.png", dpi=120)
        lines += ["", "![training curves](training_curves.png)"]
    res.mkdir(parents=True, exist_ok=True)
    (res / "README_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:4 + len(ORDER) + 2]))


if __name__ == "__main__":
    main()
