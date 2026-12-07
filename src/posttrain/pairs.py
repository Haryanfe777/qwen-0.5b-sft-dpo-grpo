"""Stage 2a: on-policy preference pairs, sampled from the SFT model and graded by program.

    python -m posttrain.pairs [--config configs/smoke.yaml]

On the 'pairs' slice (questions SFT never trained on), sample k answers per question.
A correct answer (right number after '####') is 'chosen', a wrong one is 'rejected'.
Questions where every sample is right, or every sample is wrong, give no pair (unless
gold_fallback uses the reference solution as 'chosen'). Writes outputs/data/dpo_pairs.jsonl
and results/pairs_report.json.
"""
from __future__ import annotations

import random

from .answers import extract_strict, is_correct
from .common import (cli, format_prompt, load_gsm8k, load_model, load_tokenizer, out_path,
                     stage_model_path, write_json, write_jsonl)
from .generation import generate


def build_pairs(rows, samples, k_max: int, gold_fallback: bool, seed: int):
    rng = random.Random(seed)
    pairs, stats = [], {"all_correct": 0, "all_wrong": 0, "mixed": 0, "gold_fallback_used": 0}
    correct_total = 0
    for r, outs in zip(rows, samples):
        good = [o for o in dict.fromkeys(outs) if is_correct(extract_strict(o), r["gold"])]
        bad = [o for o in dict.fromkeys(outs) if not is_correct(extract_strict(o), r["gold"])]
        correct_total += sum(is_correct(extract_strict(o), r["gold"]) for o in outs)
        if good and bad:
            stats["mixed"] += 1
        elif good:
            stats["all_correct"] += 1
        else:
            stats["all_wrong"] += 1
            if gold_fallback and bad:
                good = [r["rationale"]]
                stats["gold_fallback_used"] += 1
        rng.shuffle(good)
        rng.shuffle(bad)
        for c, rj in list(zip(good, bad))[:k_max]:
            pairs.append({"id": r["id"], "prompt": r["prompt"], "chosen": c, "rejected": rj, "gold": r["gold"]})
    n_samples = sum(len(o) for o in samples)
    report = {
        "questions": len(rows), "samples_per_question": len(samples[0]) if samples else 0,
        "sample_accuracy": correct_total / n_samples if n_samples else 0.0,
        "pass_at_k": (stats["mixed"] + stats["all_correct"]) / len(rows) if rows else 0.0,
        "pairs": len(pairs), **stats,
    }
    return pairs, report


def main():
    cfg, _ = cli(__doc__)
    p = cfg["pairs"]
    rows = load_gsm8k(cfg)["pairs"]
    if p.get("max_questions"):            # quick checks only; the full run samples on every pairs question
        rows = rows[: p["max_questions"]]
    for r in rows:
        r["prompt"] = format_prompt(cfg, r["question"])
    path = stage_model_path(cfg, "sft")
    samples = generate(load_model(path), load_tokenizer(path), [r["prompt"] for r in rows],
                       max_new_tokens=p["max_new_tokens"], batch_size=p["batch_size"],
                       num_samples=p["samples_per_question"], temperature=p["temperature"],
                       top_p=p["top_p"], desc="sample pairs")
    pairs, report = build_pairs(rows, samples, p["max_pairs_per_question"], p.get("gold_fallback", False),
                                cfg["seed"])
    write_jsonl(pairs, out_path(cfg, "data", "dpo_pairs.jsonl"))
    write_json(report, out_path({"output_dir": cfg["results_dir"]}, "pairs_report.json"))
    print(f"{report['pairs']} pairs from {report['questions']} questions; sample accuracy "
          f"{report['sample_accuracy']:.1%}, pass@{report['samples_per_question']} {report['pass_at_k']:.1%}")


if __name__ == "__main__":
    main()
