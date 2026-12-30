"""Milestone 4 tests: Continuous batching scheduler and exact float32 parity."""

import json
import time
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanoserve.config import from_hf_config
from nanoserve.engine import ContinuousBatchingEngine, Request
from nanoserve.generate import generate_greedy
from nanoserve.model import QwenForCausalLM
from nanoserve.paged_kv import PagedKVCache
from nanoserve.weights import load_hf_weights

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
BLOCK_SIZE = 16
RESULTS_PATH = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "milestone4_continuous_batching.json"
)

# Varied prompt lengths and varied max_new_tokens to exercise dynamic add/remove.
REQUEST_SPECS = [
    ("What is the capital of France?", 10),
    ("Solve step by step: if a train travels 60 miles in 1.5 hours, what is its average speed?", 30),
    ("Name three primary colors.", 8),
    ("Write a short Python function that checks whether a string is a palindrome.", 24),
    ("Explain in two sentences why the sky appears blue during the day.", 16),
]


def _format_prompt(tokenizer: AutoTokenizer, prompt: str) -> torch.Tensor:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return tokenizer(text, return_tensors="pt")["input_ids"]  # [1, seq]


def _save_results(data: dict) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)


@pytest.fixture(scope="module")
def nano_model():
    hf_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    hf_model.eval()
    config = from_hf_config(MODEL_NAME)
    model = QwenForCausalLM(config)
    load_hf_weights(model, hf_model.state_dict())
    model.eval()
    return model


def test_continuous_batching_exact_match_and_dynamic_slots(tokenizer, nano_model):
    """Requests with varied lengths finish dynamically, free blocks, and match solo runs."""
    cfg = nano_model.config
    formatted = [_format_prompt(tokenizer, p) for p, _ in REQUEST_SPECS]
    max_tokens_list = [m for _, m in REQUEST_SPECS]

    # Reference: run each request alone with Milestone 3 paged KV cache.
    ref_outputs = []
    t_solo_start = time.perf_counter()
    with torch.no_grad():
        for idx, (ids, max_new) in enumerate(zip(formatted, max_tokens_list)):
            plen = ids.shape[1]
            solo_blocks = (plen + max_new + BLOCK_SIZE - 1) // BLOCK_SIZE + 1
            solo_kv = PagedKVCache(
                num_layers=cfg.num_hidden_layers,
                num_blocks=solo_blocks,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                block_size=BLOCK_SIZE,
                dtype=torch.float32,
                device=ids.device,
            )
            solo_kv.allocate_sequence(idx)
            out = generate_greedy(
                nano_model, ids, max_new_tokens=max_new, paged_kv=solo_kv, seq_id=idx
            )
            ref_outputs.append(out[0, plen:].tolist())
            solo_kv.free_sequence(idx)
    solo_seconds = time.perf_counter() - t_solo_start

    # Continuous batching with max_batch_size=3 across 5 requests (forces dynamic swap-in!).
    num_blocks = 32
    paged_kv = PagedKVCache(
        num_layers=cfg.num_hidden_layers,
        num_blocks=num_blocks,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        block_size=BLOCK_SIZE,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    engine = ContinuousBatchingEngine(
        model=nano_model,
        paged_kv=paged_kv,
        max_batch_size=3,
    )

    for idx, (ids, max_new) in enumerate(zip(formatted, max_tokens_list)):
        engine.add_request(
            Request(
                seq_id=idx,
                prompt_ids=ids,
                max_new_tokens=max_new,
            )
        )

    step_history = []
    t_batch_start = time.perf_counter()
    with torch.no_grad():
        while not engine.is_idle():
            info = engine.step()
            step_history.append(info)
            assert len(engine.active) <= 3
    batch_seconds = time.perf_counter() - t_batch_start

    # Every block must be freed once all requests complete.
    assert paged_kv.num_free_blocks() == num_blocks
    assert len(engine.finished) == len(REQUEST_SPECS)

    # Confirm we actually ran multi-request batched decode steps (batch_size > 1).
    max_decode_batch = max(s["decode_batch_size"] for s in step_history)
    assert max_decode_batch == 3, f"Expected decode batch size 3, got {max_decode_batch}"

    # Verify every request's output matches its solo run token-for-token.
    finished_by_id = {r.seq_id: r for r in engine.finished}
    prompt_reports = []
    for idx, (prompt, max_new) in enumerate(REQUEST_SPECS):
        req = finished_by_id[idx]
        exact_match = req.generated_ids == ref_outputs[idx]
        prompt_reports.append(
            {
                "seq_id": idx,
                "prompt_len": int(formatted[idx].shape[1]),
                "max_new_tokens": max_new,
                "num_generated": len(req.generated_ids),
                "finished_at_step": req.finished_at_step,
                "exact_match": exact_match,
            }
        )
        assert exact_match, (
            f"seq_id={idx} mismatch: "
            f"solo={ref_outputs[idx][:10]}..., batch={req.generated_ids[:10]}..."
        )

    total_new_tokens = sum(max_tokens_list)
    report = {
        "model": MODEL_NAME,
        "dtype": "float32",
        "device": "cpu",
        "block_size": BLOCK_SIZE,
        "max_batch_size": 3,
        "num_requests": len(REQUEST_SPECS),
        "total_new_tokens": total_new_tokens,
        "total_steps": len(step_history),
        "max_decode_batch_size": max_decode_batch,
        "solo_seconds": round(solo_seconds, 4),
        "continuous_batch_seconds": round(batch_seconds, 4),
        "solo_tok_per_sec": round(total_new_tokens / solo_seconds, 2),
        "continuous_batch_tok_per_sec": round(total_new_tokens / batch_seconds, 2),
        "speedup": round(solo_seconds / batch_seconds, 2),
        "all_blocks_freed": paged_kv.num_free_blocks() == num_blocks,
        "requests": prompt_reports,
    }
    _save_results(report)


def test_continuous_batching_staggered_arrival(tokenizer, nano_model):
    """A new request arriving mid-flight joins an active batch and matches solo output."""
    cfg = nano_model.config
    ids_a = _format_prompt(tokenizer, "Count from one to five.")
    ids_b = _format_prompt(tokenizer, "What color is grass?")

    with torch.no_grad():
        # Solo references.
        ref_kv_a = PagedKVCache(cfg.num_hidden_layers, 8, cfg.num_key_value_heads, cfg.head_dim, BLOCK_SIZE)
        ref_kv_a.allocate_sequence(0)
        ref_a = generate_greedy(nano_model, ids_a, 12, paged_kv=ref_kv_a, seq_id=0)[0, ids_a.shape[1]:].tolist()

        ref_kv_b = PagedKVCache(cfg.num_hidden_layers, 8, cfg.num_key_value_heads, cfg.head_dim, BLOCK_SIZE)
        ref_kv_b.allocate_sequence(1)
        ref_b = generate_greedy(nano_model, ids_b, 6, paged_kv=ref_kv_b, seq_id=1)[0, ids_b.shape[1]:].tolist()

        # Engine starts with only A; B arrives after 3 steps.
        paged_kv = PagedKVCache(cfg.num_hidden_layers, 16, cfg.num_key_value_heads, cfg.head_dim, BLOCK_SIZE)
        engine = ContinuousBatchingEngine(nano_model, paged_kv, max_batch_size=2)
        engine.add_request(Request(seq_id=10, prompt_ids=ids_a, max_new_tokens=12))

        for _ in range(3):
            engine.step()
        engine.add_request(Request(seq_id=20, prompt_ids=ids_b, max_new_tokens=6))

        while not engine.is_idle():
            engine.step()

    finished_by_id = {r.seq_id: r for r in engine.finished}
    assert finished_by_id[10].generated_ids == ref_a
    assert finished_by_id[20].generated_ids == ref_b
    assert paged_kv.num_free_blocks() == 16

