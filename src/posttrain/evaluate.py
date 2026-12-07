"""Evaluate one model on the GSM8K test set, with a failure breakdown.

    python -m posttrain.evaluate --model base      # base | instruct | sft | dpo | grpo | grpo_from_sft | <path>
    python -m posttrain.evaluate --config configs/smoke.yaml --model sft

Greedy decoding, the same prompt for every stage. Writes results/eval_<name>.json (metrics)
and outputs/predictions/<name>.jsonl (every completion, for reading failures).
"""
from __future__ import annotations

import time
from collections import Counter

from .answers import FINAL_MARKER, arithmetic_errors, extract_lenient, extract_strict, is_correct
from .common import (cli, format_prompt, load_gsm8k, load_model, load_tokenizer, out_path,
                     stage_model_path, write_json, write_jsonl)
from .generation import generate

INSTRUCT = "Qwen/Qwen2.5-0.5B-Instruct"


def classify(completion: str, gold: float) -> str:
    """One label per test question: why it was right or wrong."""
    strict = extract_strict(completion)
    if is_correct(strict, gold):
        return "correct"
    if strict is None:
        return "correct_but_unformatted" if is_correct(extract_lenient(completion), gold) else "no_final_answer"
    if arithmetic_errors(completion):
        return "arithmetic_error"
    return "reasoning_error"


def resolve_model(cfg: dict, model: str) -> tuple[str, str]:
    """(name, path) for a stage name, 'instruct', or an explicit path / hub id."""
    if model == "instruct":
        return "instruct", INSTRUCT
    if model in ("base", "sft", "dpo", "grpo", "grpo_from_sft"):
        return model, stage_model_path(cfg, model)
    return model.rstrip("/").split("/")[-1], model


def evaluate(cfg: dict, name: str, path: str) -> dict:
    ecfg = cfg["eval"]
    test = load_gsm8k(cfg)["test"]
    if ecfg.get("num_examples"):
        test = test[: ecfg["num_examples"]]
    tok, model = load_tokenizer(path), load_model(path)
    t0 = time.time()
    completions = [c[0] for c in generate(
        model, tok, [format_prompt(cfg, r["question"]) for r in test],
        max_new_tokens=ecfg["max_new_tokens"], batch_size=ecfg["batch_size"], desc=f"eval {name}")]
    seconds = time.time() - t0

    rows, labels = [], Counter()
    for r, c in zip(test, completions):
        label = classify(c, r["gold"])
        labels[label] += 1
        rows.append({"id": r["id"], "gold": r["gold"], "strict": extract_strict(c),
                     "lenient": extract_lenient(c), "label": label, "completion": c})
    n = len(rows)
    metrics = {
        "name": name, "model": path, "n": n,
        "accuracy_strict": sum(r["label"] == "correct" for r in rows) / n,
        "accuracy_lenient": sum(is_correct(r["lenient"], r["gold"]) for r in rows) / n,
        "format_rate": sum(FINAL_MARKER in r["completion"] for r in rows) / n,
        "mean_completion_words": sum(len(r["completion"].split()) for r in rows) / n,
        "failure_breakdown": dict(labels),
        "generation_seconds": round(seconds, 1),
        "decoding": "greedy", "max_new_tokens": ecfg["max_new_tokens"],
    }
    write_jsonl(rows, out_path(cfg, "predictions", f"{name}.jsonl"))
    write_json(metrics, out_path({"output_dir": cfg["results_dir"]}, f"eval_{name}.json"))
    print(f"{name}: strict {metrics['accuracy_strict']:.1%}  lenient {metrics['accuracy_lenient']:.1%}  "
          f"format {metrics['format_rate']:.1%}  ({n} questions, {seconds:.0f} s)")
    return metrics


def main():
    cfg, args = cli(__doc__)
    name, path = resolve_model(cfg, args.model or "base")
    evaluate(cfg, args.name or name, path)


if __name__ == "__main__":
    main()
