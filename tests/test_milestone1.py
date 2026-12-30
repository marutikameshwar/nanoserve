"""Milestone 1 parity tests: from-scratch Qwen2.5-0.5B-Instruct vs Hugging Face (float32)."""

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
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "milestone1_parity.json"

PROMPTS = [
    "What is the capital of France, and what river flows through it?",
    "Solve step by step: if a train travels 60 miles in 1.5 hours, what is its average speed?",
    "Write a short Python function that checks whether a string is a palindrome.",
    "Explain in two sentences why the sky appears blue during the day.",
    "Once upon a time in a small coastal town, the lighthouse keeper noticed",
]

# Tight float32 tolerances against Hugging Face reference.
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
    encoded = tokenizer(text, return_tensors="pt")
    return encoded["input_ids"]  # [1, seq]


def _save_results(section: str, data: dict) -> None:
    """Merge raw test diagnostics into results/milestone1_parity.json."""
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
def hf_model():
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,
    )
    model.eval()
    return model


@pytest.fixture(scope="module")
def nano_model(hf_model):
    config = from_hf_config(MODEL_NAME)
    model = QwenForCausalLM(config)
    load_hf_weights(model, hf_model.state_dict())
    model.eval()
    return model


def test_logits_close_to_hf(tokenizer, hf_model, nano_model):
    """Full-sequence and last-token logits match HF in float32."""
    report = {
        "model": MODEL_NAME,
        "dtype": "float32",
        "device": "cpu",
        "atol": LOGITS_ATOL,
        "rtol": LOGITS_RTOL,
        "prompts": [],
    }

    with torch.no_grad():
        for idx, prompt in enumerate(PROMPTS):
            input_ids = _format_prompt(tokenizer, prompt)  # [1, seq]

            hf_logits = hf_model(input_ids).logits  # [1, seq, vocab]
            nano_logits = nano_model(input_ids)  # [1, seq, vocab]

            assert nano_logits.shape == hf_logits.shape, (
                f"Prompt {idx}: shape mismatch {nano_logits.shape} vs {hf_logits.shape}"
            )
            assert nano_logits.dtype == torch.float32

            diff = (nano_logits - hf_logits).abs()
            max_abs_diff = float(diff.max().item())
            mean_abs_diff = float(diff.mean().item())
            last_max_abs_diff = float(diff[:, -1, :].max().item())

            hf_top1 = int(hf_logits[:, -1, :].argmax(dim=-1).item())
            nano_top1 = int(nano_logits[:, -1, :].argmax(dim=-1).item())

            report["prompts"].append(
                {
                    "index": idx,
                    "seq_len": int(input_ids.shape[1]),
                    "max_abs_diff": max_abs_diff,
                    "mean_abs_diff": mean_abs_diff,
                    "last_token_max_abs_diff": last_max_abs_diff,
                    "hf_next_token_id": hf_top1,
                    "nano_next_token_id": nano_top1,
                    "top1_match": hf_top1 == nano_top1,
                }
            )

            assert torch.allclose(
                nano_logits, hf_logits, atol=LOGITS_ATOL, rtol=LOGITS_RTOL
            ), (
                f"Prompt {idx}: logits diverged "
                f"(max_abs_diff={max_abs_diff:.6e}, mean_abs_diff={mean_abs_diff:.6e})"
            )

    _save_results("logits", report)


def _hf_greedy_generate(
    hf_model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
) -> torch.Tensor:
    """Pure greedy decoding with Hugging Face (no generation_config EOS/penalty overrides)."""
    generated = input_ids.clone()  # [1, seq]
    for _ in range(max_new_tokens):
        logits = hf_model(generated).logits  # [1, current_seq, vocab]
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # [1, 1]
        generated = torch.cat([generated, next_token], dim=1)  # [1, current_seq + 1]
    return generated


def test_greedy_50_tokens_match_hf(tokenizer, hf_model, nano_model):
    """50 greedily generated tokens (no KV cache) match HF exactly on 5 prompts."""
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

            # Pure greedy decoding for exactly MAX_NEW_TOKENS (bypasses
            # generation_config defaults like repetition_penalty=1.05 and
            # eos_token_id=[151645, 151643] which replaces tokens after <|im_end|>).
            t0 = time.perf_counter()
            hf_out = _hf_greedy_generate(
                hf_model,
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
            )  # [1, seq + 50]
            hf_elapsed = time.perf_counter() - t0
            hf_new_ids = hf_out[0, prompt_len:].tolist()

            t1 = time.perf_counter()
            nano_out = generate_greedy(
                nano_model,
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
            )  # [1, seq + 50]
            nano_elapsed = time.perf_counter() - t1
            nano_new_ids = nano_out[0, prompt_len:].tolist()

            assert len(hf_new_ids) == MAX_NEW_TOKENS
            assert len(nano_new_ids) == MAX_NEW_TOKENS
            matched = sum(a == b for a, b in zip(hf_new_ids, nano_new_ids))
            exact_match = hf_new_ids == nano_new_ids

            report["prompts"].append(
                {
                    "index": idx,
                    "prompt": prompt,
                    "prompt_len": int(prompt_len),
                    "hf_num_new_tokens": len(hf_new_ids),
                    "nano_num_new_tokens": len(nano_new_ids),
                    "matched_tokens": matched,
                    "exact_match": exact_match,
                    "hf_seconds": round(hf_elapsed, 4),
                    "nano_seconds": round(nano_elapsed, 4),
                }
            )

            assert exact_match, (
                f"Prompt {idx}: token mismatch "
                f"(matched {matched}/{len(hf_new_ids)}): "
                f"hf={hf_new_ids[:10]}... nano={nano_new_ids[:10]}..."
            )

    _save_results("greedy_generation", report)
