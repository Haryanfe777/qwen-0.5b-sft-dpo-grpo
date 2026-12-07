# CPU checks (7 Dec 2026): plumbing, not results

Run on a 2 vCPU Linux machine without a GPU, to prove the stages connect before spending GPU
time. **None of these numbers is a result.** 8 test questions and a handful of optimizer steps say
nothing about final accuracy; the full run on Kaggle produces the results.

## 1. Smoke run, tiny random model (`configs/smoke.yaml`)

`bash scripts/run_pipeline.sh configs/smoke.yaml`: all stages (base eval, SFT, eval, pairs,
DPO, eval, GRPO, eval, GRPO from SFT, eval, forgetting check, report) completed in **2 min 31 s**.
Accuracies are 0% by construction: the model has random weights.

## 2. The real `Qwen/Qwen2.5-0.5B`, a few steps per stage (`configs/cpu_check.yaml`)

| step | what was run | what it shows |
|---|---|---|
| base model, 8 test questions | greedy, 256 new tokens | 0/8 commit to a `####` answer; 2/8 right by lenient parsing. The base model does not know the format. |
| SFT, 16 steps (batch 2) | LoRA r=32 | loss 0.77 to 0.65 over 16 steps (80 s). |
| SFT model, same 8 questions | greedy | **8/8 use the `####` format and stop at EOS**; 1/8 correct. The format is learned in a few steps; accuracy needs the full run. |
| pairs, 12 unseen questions x 4 samples | T=0.8 | sample accuracy 18.8%, pass@4 50%, 7 pairs. The pair builder gets both right and wrong samples, as DPO needs. |
| DPO, 6 steps | beta 0.1 | runs end to end; train reward accuracy moves from 0 to 1.0 on these few pairs (memorising 6 batches, expected). |
| GRPO, 3 steps | 4 generations per prompt | the reward reaches the trainer: correctness reward mean 0.25 / 0.75 / 0.0, format reward 1.0 at every step. |

Also checked: SFT appends the tokenizer's EOS token to every solution and masks the prompt from
the loss, so the model learns to stop after `#### <number>`.

Not checked on CPU: the forgetting check on the real model (lm-eval downloads and runs are slow
on CPU), and anything about final accuracy.
