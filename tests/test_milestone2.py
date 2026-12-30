"""Milestone 2 tests: simple KV cache parity and speedup measurement (float32)."""

import json
import time
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanoserve.config import from_hf_config
from nanoserve.generate import generate_greedy
from nanoserve.model import QwenForCausalLM
from nanoserve.weights import load_hf_weights

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 50
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "milestone2_kv_cache.json"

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


def _save_results(section: str, data: dict) -> None:
    """Merge raw measurements into results/milestone2_kv_cache.json."""
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if RESULTS_PATH.exists():
        existing = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    else:
        existing = {}
    existing[section] = data
    RESULTS_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")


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


def test_kv_cache_shapes_and_logits_match_uncached(tokenizer, nano_model):
    """Prefill + single-token decode with KV cache matches full forward pass logits."""
    prompt_ids = _format_prompt(tokenizer, PROMPTS[0])  # [1, seq]
    seq_len = prompt_ids.shape[1]

    with torch.no_grad():
        # Uncached reference forward pass on prompt.
        ref_logits = nano_model(prompt_ids)  # [1, seq, vocab]
        first_token = ref_logits[:, -1, :].argmax(dim=-1, keepdim=True)  # [1, 1]

        # Prefill with KV cache enabled.
        prefill_logits, kv_caches = nano_model(prompt_ids, use_cache=True)
        assert len(kv_caches) == nano_model.config.num_hidden_layers
        for k_cache, v_cache in kv_caches:
            # Must cache only the 2 KV heads (not 14 expanded Q heads).
            assert k_cache.shape == (
                1,
                nano_model.config.num_key_value_heads,
                seq_len,
                nano_model.config.head_dim,
            )
            assert v_cache.shape == k_cache.shape

        assert torch.allclose(
            prefill_logits, ref_logits, atol=LOGITS_ATOL, rtol=LOGITS_RTOL
        )

        # Decode 1 new token using cache vs. full uncached forward pass.
        extended_ids = torch.cat([prompt_ids, first_token], dim=1)  # [1, seq + 1]
        ref_step_logits = nano_model(extended_ids)[:, -1, :]  # [1, vocab]

        cached_step_logits, updated_caches = nano_model(
            first_token,
            kv_caches=kv_caches,
            use_cache=True,
        )  # [1, 1, vocab]
        cached_step_logits = cached_step_logits[:, -1, :]  # [1, vocab]

        for k_cache, v_cache in updated_caches:
            assert k_cache.shape[2] == seq_len + 1
            assert v_cache.shape[2] == seq_len + 1

        max_abs_diff = float((cached_step_logits - ref_step_logits).abs().max().item())
        mean_abs_diff = float((cached_step_logits - ref_step_logits).abs().mean().item())
        assert torch.allclose(
            cached_step_logits, ref_step_logits, atol=LOGITS_ATOL, rtol=LOGITS_RTOL
        ), f"Cached decode diverged: max={max_abs_diff:.6e}, mean={mean_abs_diff:.6e}"


def test_kv_cache_greedy_matches_and_speeds_up(tokenizer, nano_model):
    """50 generated tokens with KV cache match uncached exactly and are faster."""
    report = {
        "model": MODEL_NAME,
        "dtype": "float32",
        "device": "cpu",
        "max_new_tokens": MAX_NEW_TOKENS,
        "prompts": [],
    }

    with torch.no_grad():
        for idx, prompt in enumerate(PROMPTS):
            input_ids = _format_prompt(tokenizer, prompt)  # [1, seq]
            prompt_len = input_ids.shape[1]

            t0 = time.perf_counter()
            uncached_out = generate_greedy(
                nano_model,
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                use_cache=False,
            )  # [1, seq + 50]
            uncached_sec = time.perf_counter() - t0
            uncached_new = uncached_out[0, prompt_len:].tolist()

            t1 = time.perf_counter()
            cached_out = generate_greedy(
                nano_model,
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                use_cache=True,
            )  # [1, seq + 50]
            cached_sec = time.perf_counter() - t1
            cached_new = cached_out[0, prompt_len:].tolist()

            exact_match = uncached_new == cached_new
            speedup = uncached_sec / cached_sec if cached_sec > 0 else 0.0

            report["prompts"].append(
                {
                    "index": idx,
                    "prompt": prompt,
                    "prompt_len": int(prompt_len),
                    "exact_match": exact_match,
                    "matched_tokens": sum(a == b for a, b in zip(uncached_new, cached_new)),
                    "uncached_seconds": round(uncached_sec, 4),
                    "cached_seconds": round(cached_sec, 4),
                    "uncached_tok_per_sec": round(MAX_NEW_TOKENS / uncached_sec, 2),
                    "cached_tok_per_sec": round(MAX_NEW_TOKENS / cached_sec, 2),
                    "speedup": round(speedup, 2),
                }
            )

            assert exact_match, (
                f"Prompt {idx}: cached vs uncached mismatch "
                f"(uncached={uncached_new[:10]}..., cached={cached_new[:10]}...)"
            )
            assert cached_sec < uncached_sec, (
                f"Prompt {idx}: cached ({cached_sec:.3f}s) was not faster than "
                f"uncached ({uncached_sec:.3f}s)"
            )

    total_uncached = sum(p["uncached_seconds"] for p in report["prompts"])
    total_cached = sum(p["cached_seconds"] for p in report["prompts"])
    report["summary"] = {
        "total_uncached_seconds": round(total_uncached, 4),
        "total_cached_seconds": round(total_cached, 4),
        "overall_speedup": round(total_uncached / total_cached, 2),
        "all_exact_match": all(p["exact_match"] for p in report["prompts"]),
    }
    _save_results("benchmark", report)

