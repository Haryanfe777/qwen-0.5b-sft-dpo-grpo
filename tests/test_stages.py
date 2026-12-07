"""Offline tests for the stage logic that decides labels and pairs (no model, no download)."""
from posttrain.evaluate import classify, resolve_model
from posttrain.pairs import build_pairs


def test_classify_labels():
    assert classify("2 + 3 = 5\n#### 5", 5) == "correct"
    assert classify("The answer is 5.", 5) == "correct_but_unformatted"
    assert classify("I am not sure.", 5) == "no_final_answer"
    assert classify("2 + 3 = 6\n#### 6", 5) == "arithmetic_error"
    assert classify("2 * 3 = 6\n#### 6", 5) == "reasoning_error"


def test_build_pairs_uses_only_mixed_questions_by_default():
    rows = [{"id": "a", "prompt": "Q1", "gold": 4.0, "rationale": "2+2=4\n#### 4"},
            {"id": "b", "prompt": "Q2", "gold": 9.0, "rationale": "3*3=9\n#### 9"},
            {"id": "c", "prompt": "Q3", "gold": 1.0, "rationale": "#### 1"}]
    samples = [["#### 4", "#### 5", "#### 4", "#### 7"],    # mixed: 2 distinct wrong, 1 distinct right
               ["#### 1", "#### 2", "#### 3", "#### 2"],    # all wrong
               ["#### 1", "#### 1", "#### 1", "#### 1"]]    # all right
    pairs, rep = build_pairs(rows, samples, k_max=2, gold_fallback=False, seed=0)
    assert len(pairs) == 1 and pairs[0]["id"] == "a"
    assert pairs[0]["chosen"] == "#### 4" and pairs[0]["rejected"] in {"#### 5", "#### 7"}
    assert rep["mixed"] == 1 and rep["all_wrong"] == 1 and rep["all_correct"] == 1
    assert rep["sample_accuracy"] == 6 / 12 and rep["pass_at_k"] == 2 / 3


def test_build_pairs_gold_fallback_uses_reference_solution():
    rows = [{"id": "b", "prompt": "Q2", "gold": 9.0, "rationale": "3*3=9\n#### 9"}]
    pairs, rep = build_pairs(rows, [["#### 1", "#### 2"]], k_max=2, gold_fallback=True, seed=0)
    assert len(pairs) == 1 and pairs[0]["chosen"] == "3*3=9\n#### 9"
    assert rep["gold_fallback_used"] == 1


def test_resolve_model_names():
    cfg = {"base_model": "Qwen/Qwen2.5-0.5B", "output_dir": "outputs"}
    assert resolve_model(cfg, "base") == ("base", "Qwen/Qwen2.5-0.5B")
    assert resolve_model(cfg, "dpo") == ("dpo", "outputs/models/dpo")
    assert resolve_model(cfg, "instruct")[1] == "Qwen/Qwen2.5-0.5B-Instruct"
