"""Milestone 5 tests: Prefix caching (shared KV blocks, ref counts, parity, speedup)."""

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
    Path(__file__).resolve().parent.parent / "results" / "milestone5_prefix_caching.json"
)

# Long shared system prompt so multiple full 16-token blocks can be cached & reused.
SHARED_SYSTEM_PROMPT = (
    "You are a careful, concise science tutor helping a high school student "
    "understand physics, chemistry, biology, and astronomy. Always give clear, "
    "accurate answers in plain English without unnecessary jargon. If a question "
    "asks for a short explanation, keep it under three sentences and include one "
    "concrete everyday example whenever helpful."
)

USER_QUESTIONS = [
    "Why is the sky blue during the day?",
    "Why does ice float on liquid water?",
    "Why do we see lightning before we hear thunder?",
    "What causes the seasons on Earth?",
]


def _format_with_system(tokenizer: AutoTokenizer, question: str) -> torch.Tensor:
    messages = [
        {"role": "system", "content": SHARED_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return tokenizer(text, return_tensors="pt")["input_ids"]  # [1, seq]


def _save_results(data: dict) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


# --- Fast unit tests for prefix hashing, sharing, ref counts, and eviction ---


def test_prefix_cache_sharing_ref_counts_and_free():
    """Shared full blocks are reused across sequences and freed only when ref_count==0."""
    cache = PagedKVCache(
        num_layers=1,
        num_blocks=8,
        num_kv_heads=1,
        head_dim=2,
        block_size=4,
        dtype=torch.float32,
        device=torch.device("cpu"),
        enable_prefix_caching=True,
    )
    tokens_a = [10, 11, 12, 13, 14, 15, 16, 17, 99]  # 2 full blocks + 1 partial
    tokens_b = [10, 11, 12, 13, 14, 15, 16, 17, 88]  # shares both full blocks!

    # Sequence 0 writes all 9 tokens and caches the 2 full blocks.
    cache.allocate_sequence(0)
    k_a = torch.randn(1, 1, 9, 2)
    v_a = torch.randn(1, 1, 9, 2)
    cache.write_kv(0, 0, k_a, v_a)
    cache.advance_seq(0, 9)
    cache.cache_full_blocks(0, tokens_a)

    assert len(cache.get_block_table(0)) == 3
    assert cache.num_free_blocks() == 5

    # Sequence 1 matches the first 8 tokens (2 full blocks) with 0 new blocks for prefix!
    cache.allocate_sequence(1)
    matched = cache.match_prefix(1, tokens_b)
    assert matched == 8
    assert cache.get_seq_len(1) == 8
    assert cache.get_block_table(1) == cache.get_block_table(0)[:2]
    # Still 5 free blocks because no new physical blocks were needed for the shared prefix!
    assert cache.num_free_blocks() == 5

    # Write sequence 1's 1 unique suffix token into its own new block.
    k_b_suffix = torch.randn(1, 1, 1, 2)
    v_b_suffix = torch.randn(1, 1, 1, 2)
    cache.write_kv(0, 1, k_b_suffix, v_b_suffix)
    cache.advance_seq(1, 1)
    assert cache.num_free_blocks() == 4
    # Suffix block must NOT alias sequence 0's suffix block.
    assert cache.get_block_table(1)[2] != cache.get_block_table(0)[2]

    # Free sequence 0: its 2 shared blocks still have ref_count == 1 (used by seq 1)!
    cache.free_sequence(0)
    assert cache.num_free_blocks() == 5  # only seq 0's unshared suffix block freed
    k1_out, v1_out = cache.read_kv(0, 1, extra_tokens=0)
    assert torch.equal(k1_out[:, :, :8, :], k_a[:, :, :8, :])
    assert torch.equal(k1_out[:, :, 8:, :], k_b_suffix)
    assert torch.equal(v1_out[:, :, :8, :], v_a[:, :, :8, :])
    assert torch.equal(v1_out[:, :, 8:, :], v_b_suffix)

    # Free sequence 1: now all 8 blocks are back in the free pool.
    cache.free_sequence(1)
    assert cache.num_free_blocks() == 8


def test_prefix_cache_exact_multiple_leaves_one_token():
    """Even if a prompt is an exact multiple of block_size, leave >=1 token to prefill."""
    cache = PagedKVCache(
        num_layers=1,
        num_blocks=6,
        num_kv_heads=1,
        head_dim=2,
        block_size=4,
        enable_prefix_caching=True,
    )
    tokens = [1, 2, 3, 4, 5, 6, 7, 8]  # exactly 2 full blocks
    cache.allocate_sequence(0)
    cache.write_kv(0, 0, torch.randn(1, 1, 8, 2), torch.randn(1, 1, 8, 2))
    cache.advance_seq(0, 8)
    cache.cache_full_blocks(0, tokens)
    cache.free_sequence(0)

    # Same exact 8-token prompt must leave 1 token uncached (matched == 4, not 8).
    cache.allocate_sequence(1)
    assert cache.match_prefix(1, tokens) == 4
    cache.free_sequence(1)


def test_prefix_cache_eviction_on_reuse():
    """When an unreferenced cached block is re-allocated to a new sequence, its stale hash is evicted."""
    cache = PagedKVCache(
        num_layers=1,
        num_blocks=2,
        num_kv_heads=1,
        head_dim=2,
        block_size=2,
        enable_prefix_caching=True,
    )
    cache.allocate_sequence(0)
    cache.write_kv(0, 0, torch.full((1, 1, 4, 2), 1.0), torch.full((1, 1, 4, 2), 1.0))
    cache.advance_seq(0, 4)
    cache.cache_full_blocks(0, [10, 11, 12, 13])
    cache.free_sequence(0)

    # Allocate a totally different prompt that consumes both blocks (evicting old hashes).
    cache.allocate_sequence(1)
    cache.write_kv(0, 1, torch.full((1, 1, 4, 2), 9.0), torch.full((1, 1, 4, 2), 9.0))
    cache.advance_seq(1, 4)
    cache.cache_full_blocks(1, [20, 21, 22, 23])
    cache.free_sequence(1)

    # Old prefix [10, 11, 12, 13] must NOT hit stale data.
    cache.allocate_sequence(2)
    assert cache.match_prefix(2, [10, 11, 12, 13]) == 0
    cache.free_sequence(2)


# --- End-to-end model parity & measured prefill speedup ---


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


def test_prefix_caching_exact_match_and_saves_prefill(tokenizer, nano_model):
    """4 requests sharing a system prompt match non-cached output exactly and skip prefix prefill."""
    cfg = nano_model.config
    max_new_tokens = 20
    formatted = [_format_with_system(tokenizer, q) for q in USER_QUESTIONS]
    total_prompt_tokens = sum(int(ids.shape[1]) for ids in formatted)

    # Run WITHOUT prefix caching (Milestone 4 baseline).
    kv_no_pc = PagedKVCache(
        num_layers=cfg.num_hidden_layers,
        num_blocks=64,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        block_size=BLOCK_SIZE,
        enable_prefix_caching=False,
    )
    eng_no_pc = ContinuousBatchingEngine(nano_model, kv_no_pc, max_batch_size=4)
    for idx, ids in enumerate(formatted):
        eng_no_pc.add_request(Request(seq_id=idx, prompt_ids=ids, max_new_tokens=max_new_tokens))

    t0 = time.perf_counter()
    with torch.no_grad():
        while not eng_no_pc.is_idle():
            eng_no_pc.step()
    no_pc_sec = time.perf_counter() - t0
    ref_by_id = {r.seq_id: r.generated_ids for r in eng_no_pc.finished}

    # Run WITH prefix caching enabled (Milestone 5).
    kv_pc = PagedKVCache(
        num_layers=cfg.num_hidden_layers,
        num_blocks=64,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        block_size=BLOCK_SIZE,
        enable_prefix_caching=True,
    )
    eng_pc = ContinuousBatchingEngine(nano_model, kv_pc, max_batch_size=4)
    for idx, ids in enumerate(formatted):
        eng_pc.add_request(Request(seq_id=idx, prompt_ids=ids, max_new_tokens=max_new_tokens))

    cached_tokens_total = 0
    computed_tokens_total = 0
    t1 = time.perf_counter()
    with torch.no_grad():
        while not eng_pc.is_idle():
            info = eng_pc.step()
            cached_tokens_total += info["prefill_tokens_cached"]
            computed_tokens_total += info["prefill_tokens_computed"]
    pc_sec = time.perf_counter() - t1
    pc_by_id = {r.seq_id: r.generated_ids for r in eng_pc.finished}

    # Exact token-for-token parity across all 4 requests.
    matches = []
    for idx in range(len(USER_QUESTIONS)):
        exact = ref_by_id[idx] == pc_by_id[idx]
        matches.append(
            {
                "seq_id": idx,
                "prompt_len": int(formatted[idx].shape[1]),
                "exact_match": exact,
            }
        )
        assert exact, f"seq_id={idx}: prefix cache mismatch!"

    assert cached_tokens_total > 0, "Expected prefix cache hits for shared system prompt"
    assert computed_tokens_total + cached_tokens_total == total_prompt_tokens
    assert kv_pc.num_free_blocks() == 64

    report = {
        "model": MODEL_NAME,
        "dtype": "float32",
        "device": "cpu",
        "block_size": BLOCK_SIZE,
        "num_requests": len(USER_QUESTIONS),
        "max_new_tokens": max_new_tokens,
        "total_prompt_tokens": total_prompt_tokens,
        "prefill_tokens_cached": cached_tokens_total,
        "prefill_tokens_computed": computed_tokens_total,
        "cache_hit_ratio": round(cached_tokens_total / total_prompt_tokens, 3),
        "no_prefix_cache_seconds": round(no_pc_sec, 4),
        "prefix_cache_seconds": round(pc_sec, 4),
        "speedup": round(no_pc_sec / pc_sec, 2),
        "all_exact_match": all(m["exact_match"] for m in matches),
        "all_blocks_freed": kv_pc.num_free_blocks() == 64,
        "requests": matches,
    }
    _save_results(report)

