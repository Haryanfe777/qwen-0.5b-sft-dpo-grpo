# Post-training a 0.5B LLM for math reasoning: SFT, on-policy DPO, then GRPO with verifiable rewards

A small, reproducible version of the modern LLM post-training pipeline, run on a single free
Kaggle T4. It takes `Qwen2.5-0.5B` (the base model, not Instruct) through three stages on GSM8K
grade-school math and measures what each stage actually buys:

1. **SFT** with LoRA on cleaned reference solutions
2. **DPO** on preference pairs the SFT model generated itself, graded by a program
3. **GRPO** (RL with verifiable rewards): the reward is "is the final number right"

Each stage trains on its own disjoint slice of the GSM8K train split, so the DPO pairs are
sampled on questions the SFT model has not seen, and GRPO trains on questions neither earlier
stage has seen. Every stage is evaluated the same way, and `Qwen2.5-0.5B-Instruct` is evaluated
as an external reference point.

> **Status: pipeline complete, results pending.** Every stage is implemented, unit-tested and
> smoke-tested end to end, and each stage has been run for a few steps on the real Qwen2.5-0.5B on
> CPU ([docs/cpu_checks.md](docs/cpu_checks.md)). The full GPU run on Kaggle has not been done yet,
> so **there are no results yet**; the table below fills in from that run.

## Progress

| # | Step | Status |
|---|---|---|
| 0 | Repo setup, pinned dependencies | done |
| 1 | Answer parsing, verifier, rewards + unit tests | done |
| 2 | Data loading, dedup, decontamination, disjoint stage splits | done |
| 3 | Kaggle environment check | done |
| 4 | Smoke run of every stage on a tiny model | done (2 min 31 s on CPU) |
| 5 | Baselines: base and Instruct | code done, run pending |
| 6 | SFT | code done, CPU-checked, run pending |
| 7 | On-policy preference pairs | code done, CPU-checked, run pending |
| 8 | DPO | code done, CPU-checked, run pending |
| 9 | GRPO (+ ablation: GRPO from SFT) | code done, CPU-checked, run pending |
| 10 | Forgetting check, report, model release | code done, run pending |

## Results

| stage | GSM8K test accuracy (strict) |
|---|---|
| Qwen2.5-0.5B (base) | pending |
| Qwen2.5-0.5B-Instruct (reference) | pending |
| + SFT | pending |
| + DPO | pending |
| + GRPO | pending |
| GRPO straight from SFT (ablation) | pending |

## How it works

| stage | module | data | what it does |
|---|---|---|---|
| eval | `posttrain.evaluate` | 1,319 test questions | greedy decoding, strict and lenient accuracy, and a failure label per question: `no_final_answer`, `correct_but_unformatted`, `arithmetic_error` (a stated step like `12 x 3 = 38` is checked and wrong), `reasoning_error` |
| SFT | `posttrain.sft` | `sft` slice | LoRA on cleaned reference solutions (calculator annotations removed), loss on the solution only |
| pairs | `posttrain.pairs` | `pairs` slice, unseen by SFT | k samples per question from the SFT model, graded by program: right answer = chosen, wrong = rejected |
| DPO | `posttrain.dpo` | those pairs | LoRA DPO from the SFT model; the reference model is the same weights with the adapter off |
| GRPO | `posttrain.grpo` | `grpo` slice, unseen by both | RL with verifiable rewards: 1.0 for the right number after `####`, +0.2 for a clean format; DAPO loss, no KL term |
| forgetting | `posttrain.forgetting` | ARC-Easy, HellaSwag | lm-evaluation-harness on base vs final model |
| report | `posttrain.report` | everything above | results table, failure breakdown, training curves |

## Run it

```bash
pip install -e ".[eval,dev]"
pytest -q                                          # unit tests, no model download
bash scripts/run_pipeline.sh configs/smoke.yaml    # every stage on a tiny model, ~3 min on CPU
bash scripts/run_pipeline.sh                       # the full run (GPU)
```

On Kaggle, use `notebooks/kaggle_pipeline.ipynb`: one cell per stage, and each cell skips work
that is already done, so the run can be split over several sessions.

Versions are pinned in `pyproject.toml`; `torch` is left to the platform's build.

Author: Habeeb Olawale Hammed ([GitHub](https://github.com/Haryanfe777) ·
[LinkedIn](https://www.linkedin.com/in/habeeb-olawale-hammed-a5156b153/))
