"""Milestone 3 tests: Paged KV cache block management and float32 parity."""

import json
import time
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanoserve.config import from_hf_config
from nanoserve.generate import generate_greedy
from nanoserve.model import QwenForCausalLM
from nanoserve.paged_kv import PagedKVCache
from nanoserve.weights import load_hf_weights

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 50
BLOCK_SIZE = 16
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "milestone3_paged_kv.json"

PROMPTS = [
    "What is the capital of France, and what river flows through it?",
    "Solve step by step: if a train travels 60 miles in 1.5 hours, what is its average speed?",
    "Write a short Python function that checks whether a string is a palindrome.",
    "Explain in two sentences why the sky appears blue during the day.",
    "Once upon a time in a small coastal town, the lighthouse keeper noticed",
]

LOGITS_ATOL = 1e-4
LOGITS_RTOL = 1e-4


def _format_prompt(tokenizer: AutoTokenizer, prompt: str) -> torch.Tensor:
    """Apply the instruct chat template and return token IDs [1, seq]."""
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


# --- Fast unit tests for block allocation, page boundaries, and freeing ---


def test_paged_kv_allocation_boundary_and_free():
    """Verify block table growth across page boundaries and block reuse on free."""
    cache = PagedKVCache(
        num_layers=2,
        num_blocks=6,
        num_kv_heads=2,
        head_dim=4,
        block_size=4,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    assert cache.num_free_blocks() == 6

    cache.allocate_sequence(seq_id=0)
    # Write 5 tokens across 2 blocks (block_size=4).
    k_prompt = torch.randn(1, 2, 5, 4)
    v_prompt = torch.randn(1, 2, 5, 4)
    for layer_idx in range(2):
        cache.write_kv(layer_idx, seq_id=0, k=k_prompt, v=v_prompt)
    cache.advance_seq(seq_id=0, num_tokens=5)

    assert cache.get_seq_len(0) == 5
    assert len(cache.get_block_table(0)) == 2
    assert cache.num_free_blocks() == 4

    # Read back must match written K/V exactly.
    for layer_idx in range(2):
        k_out, v_out = cache.read_kv(layer_idx, seq_id=0, extra_tokens=0)
        assert k_out.shape == (1, 2, 5, 4)
        assert torch.equal(k_out, k_prompt)
        assert torch.equal(v_out, v_prompt)

    # Append 4 more tokens (total 9 -> crosses into block 3).
    k_more = torch.randn(1, 2, 4, 4)
    v_more = torch.randn(1, 2, 4, 4)
    for layer_idx in range(2):
        cache.write_kv(layer_idx, seq_id=0, k=k_more, v=v_more)
    cache.advance_seq(seq_id=0, num_tokens=4)

    assert cache.get_seq_len(0) == 9
    assert len(cache.get_block_table(0)) == 3
    assert cache.num_free_blocks() == 3

    expected_k = torch.cat([k_prompt, k_more], dim=2)
    expected_v = torch.cat([v_prompt, v_more], dim=2)
    k_out, v_out = cache.read_kv(0, seq_id=0, extra_tokens=0)
    assert torch.equal(k_out, expected_k)
    assert torch.equal(v_out, expected_v)

    # Free sequence -> all 3 blocks return to pool.
    cache.free_sequence(seq_id=0)
    assert cache.num_free_blocks() == 6


def test_paged_kv_two_sequences_isolated():
    """Two concurrent sequences must not overwrite each other's blocks."""
    cache = PagedKVCache(
        num_layers=1,
        num_blocks=6,
        num_kv_heads=1,
        head_dim=2,
        block_size=3,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    cache.allocate_sequence(0)
    cache.allocate_sequence(1)

    k0, v0 = torch.full((1, 1, 4, 2), 1.0), torch.full((1, 1, 4, 2), -1.0)
    k1, v1 = torch.full((1, 1, 2, 2), 7.0), torch.full((1, 1, 2, 2), -7.0)

    cache.write_kv(0, seq_id=0, k=k0, v=v0)
    cache.advance_seq(0, 4)
    cache.write_kv(0, seq_id=1, k=k1, v=v1)
    cache.advance_seq(1, 2)

    assert len(cache.get_block_table(0)) == 2
    assert len(cache.get_block_table(1)) == 1
    assert set(cache.get_block_table(0)).isdisjoint(cache.get_block_table(1))

    out_k0, out_v0 = cache.read_kv(0, seq_id=0, extra_tokens=0)
    out_k1, out_v1 = cache.read_kv(0, seq_id=1, extra_tokens=0)
    assert torch.equal(out_k0, k0)
    assert torch.equal(out_v0, v0)
    assert torch.equal(out_k1, k1)
    assert torch.equal(out_v1, v1)


def test_paged_kv_out_of_memory_raises():
    """Allocating more blocks than available in the pool must raise RuntimeError."""
    cache = PagedKVCache(
        num_layers=1,
        num_blocks=2,
        num_kv_heads=1,
        head_dim=2,
        block_size=2,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    cache.allocate_sequence(0)
    with pytest.raises(RuntimeError):
        cache.write_kv(0, seq_id=0, k=torch.randn(1, 1, 5, 2), v=torch.randn(1, 1, 5, 2))


# --- End-to-end model parity tests vs Milestone 2 simple KV cache ---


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


def test_paged_kv_logits_and_greedy_match_simple_kv(tokenizer, nano_model):
    """Paged KV cache matches simple KV cache logits and 5x50 greedy tokens exactly."""
    cfg = nano_model.config
    report = {
        "model": MODEL_NAME,
        "dtype": "float32",
        "device": "cpu",
        "block_size": BLOCK_SIZE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "prompts": [],
    }

    with torch.no_grad():
        for idx, prompt in enumerate(PROMPTS):
            input_ids = _format_prompt(tokenizer, prompt)  # [1, seq]
            prompt_len = input_ids.shape[1]

            # Allocate enough blocks for prompt + MAX_NEW_TOKENS.
            total_needed = prompt_len + MAX_NEW_TOKENS
            num_blocks = (total_needed + BLOCK_SIZE - 1) // BLOCK_SIZE + 2
            paged_kv = PagedKVCache(
                num_layers=cfg.num_hidden_layers,
                num_blocks=num_blocks,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                block_size=BLOCK_SIZE,
                dtype=torch.float32,
                device=input_ids.device,
            )

            # Check single prefill logits parity on prompt 0.
            if idx == 0:
                ref_logits, _ = nano_model(input_ids, use_cache=True)
                paged_kv.allocate_sequence(99)
                paged_logits = nano_model(input_ids, paged_kv=paged_kv, seq_id=99)
                assert torch.allclose(
                    paged_logits, ref_logits, atol=LOGITS_ATOL, rtol=LOGITS_RTOL
                )
                paged_kv.free_sequence(99)
                assert paged_kv.num_free_blocks() == num_blocks

            # Simple KV cache reference (Milestone 2).
            t0 = time.perf_counter()
            simple_out = generate_greedy(
                nano_model, input_ids, max_new_tokens=MAX_NEW_TOKENS, use_cache=True
            )
            simple_sec = time.perf_counter() - t0
            simple_new = simple_out[0, prompt_len:].tolist()

            # Paged KV cache generation (Milestone 3).
            paged_kv.allocate_sequence(idx)
            t1 = time.perf_counter()
            paged_out = generate_greedy(
                nano_model,
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                paged_kv=paged_kv,
                seq_id=idx,
            )
            paged_sec = time.perf_counter() - t1
            paged_new = paged_out[0, prompt_len:].tolist()
            blocks_used = len(paged_kv.get_block_table(idx))
            seq_len_stored = paged_kv.get_seq_len(idx)
            paged_kv.free_sequence(idx)
            assert paged_kv.num_free_blocks() == num_blocks

            exact_match = simple_new == paged_new
            report["prompts"].append(
                {
                    "index": idx,
                    "prompt_len": int(prompt_len),
                    "seq_len_stored": int(seq_len_stored),
                    "blocks_used": int(blocks_used),
                    "exact_match": exact_match,
                    "matched_tokens": sum(a == b for a, b in zip(simple_new, paged_new)),
                    "simple_kv_seconds": round(simple_sec, 4),
                    "paged_kv_seconds": round(paged_sec, 4),
                }
            )
            assert exact_match, (
                f"Prompt {idx}: paged vs simple KV mismatch "
                f"(simple={simple_new[:10]}..., paged={paged_new[:10]}...)"
            )

    _save_results(report)

