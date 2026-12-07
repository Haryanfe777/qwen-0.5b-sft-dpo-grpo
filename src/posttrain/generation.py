"""Batched generation with Hugging Face transformers (greedy for evaluation, sampled for DPO pairs)."""
from __future__ import annotations

from tqdm import tqdm

from .answers import truncate_completion


def generate(model, tokenizer, prompts: list[str], *, max_new_tokens: int, batch_size: int,
             num_samples: int = 1, temperature: float = 0.0, top_p: float = 1.0,
             desc: str = "generate") -> list[list[str]]:
    """Return `num_samples` completions per prompt, cut where the model starts a new question.

    temperature 0 means greedy decoding (and then num_samples must be 1).
    """
    import torch

    if temperature == 0 and num_samples != 1:
        raise ValueError("greedy decoding gives one completion per prompt")
    tokenizer.padding_side = "left"          # decoder-only models generate after the last real token
    model.eval()
    out: list[list[str]] = []
    gen_kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id,
                  eos_token_id=tokenizer.eos_token_id)
    if temperature > 0:
        gen_kw.update(do_sample=True, temperature=temperature, top_p=top_p, num_return_sequences=num_samples)
    else:
        gen_kw.update(do_sample=False)
    for i in tqdm(range(0, len(prompts), batch_size), desc=desc):
        batch = prompts[i:i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            ids = model.generate(**enc, **gen_kw)
        new = ids[:, enc["input_ids"].shape[1]:]
        texts = [truncate_completion(t) for t in tokenizer.batch_decode(new, skip_special_tokens=True)]
        out.extend(texts[j * num_samples:(j + 1) * num_samples] for j in range(len(batch)))
    return out
