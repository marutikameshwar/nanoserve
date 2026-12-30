"""Milestone 7 benchmark: NanoServe vs Hugging Face (and vLLM availability check).

Never invents numbers — writes raw measured timings directly to
`results/milestone7_benchmark.json`.
"""

import json
import platform
import time
from pathlib import Path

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
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "milestone7_benchmark.json"

SINGLE_PROMPT = "Explain in two sentences why the sky appears blue during the day."
SINGLE_MAX_NEW_TOKENS = 50

SHARED_SYSTEM_PROMPT = (
    "You are a careful, concise science tutor helping a high school student "
    "understand physics, chemistry, biology, and astronomy. Always give clear, "
    "accurate answers in plain English without unnecessary jargon."
)
BATCH_QUESTIONS = [
    ("Why is the sky blue during the day?", 16),
    ("Why does ice float on liquid water?", 24),
    ("Why do we see lightning before we hear thunder?", 12),
    ("What causes the seasons on Earth?", 20),
]


def _check_vllm() -> dict:
    try:
        import vllm  # type: ignore

        return {"available": True, "version": getattr(vllm, "__version__", "unknown")}
    except Exception as exc:
        return {
            "available": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "note": (
                "vLLM requires Linux + CUDA (or supported server accelerators) and is "
                "not natively supported on Windows CPU. No vLLM numbers were fabricated."
            ),
        }


def _format_chat(tokenizer, user_text: str, system_text: str | None = None) -> torch.Tensor:
    messages = []
    if system_text is not None:
        messages.append({"role": "system", "content": system_text})
    messages.append({"role": "user", "content": user_text})
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return tokenizer(text, return_tensors="pt")["input_ids"]  # [1, seq]


def main() -> None:
    print(f"Loading {MODEL_NAME} (float32, CPU)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    hf_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    hf_model.eval()

    config = from_hf_config(MODEL_NAME)
    nano_model = QwenForCausalLM(config)
    load_hf_weights(nano_model, hf_model.state_dict())
    nano_model.eval()

    vllm_status = _check_vllm()
    print("vLLM status:", vllm_status)

    results: dict = {
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
            "dtype": "float32",
            "model": MODEL_NAME,
            "block_size": BLOCK_SIZE,
        },
        "vllm": vllm_status,
        "single_request": {},
        "multi_request_shared_prefix": {},
    }

    prompt_ids = _format_chat(tokenizer, SINGLE_PROMPT)
    prompt_len = int(prompt_ids.shape[1])

    with torch.no_grad():
        # Warmup (small 2-token pass so CPU kernels/caches are initialized).
        _ = generate_greedy(nano_model, prompt_ids, max_new_tokens=2, use_cache=True)
        _ = hf_model.generate(
            prompt_ids,
            max_new_tokens=2,
            min_new_tokens=2,
            do_sample=False,
            repetition_penalty=1.0,
            eos_token_id=None,
            pad_token_id=tokenizer.eos_token_id,
        )

        # --- Part 1: Single request (50 new tokens) ---
        print("Benchmarking single request (50 tokens)...")

        # 1a. HF with KV cache (default use_cache=True)
        t0 = time.perf_counter()
        hf_cached_out = hf_model.generate(
            prompt_ids,
            max_new_tokens=SINGLE_MAX_NEW_TOKENS,
            min_new_tokens=SINGLE_MAX_NEW_TOKENS,
            do_sample=False,
            repetition_penalty=1.0,
            eos_token_id=None,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
        hf_cached_sec = time.perf_counter() - t0

        # 1b. NanoServe uncached (Milestone 1)
        t0 = time.perf_counter()
        nano_uncached_out = generate_greedy(
            nano_model, prompt_ids, max_new_tokens=SINGLE_MAX_NEW_TOKENS, use_cache=False
        )
        nano_uncached_sec = time.perf_counter() - t0

        # 1c. NanoServe simple KV cache (Milestone 2)
        t0 = time.perf_counter()
        nano_simple_out = generate_greedy(
            nano_model, prompt_ids, max_new_tokens=SINGLE_MAX_NEW_TOKENS, use_cache=True
        )
        nano_simple_sec = time.perf_counter() - t0

        # 1d. NanoServe paged KV cache (Milestone 3)
        solo_kv = PagedKVCache(
            num_layers=config.num_hidden_layers,
            num_blocks=16,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            block_size=BLOCK_SIZE,
        )
        solo_kv.allocate_sequence(0)
        t0 = time.perf_counter()
        nano_paged_out = generate_greedy(
            nano_model,
            prompt_ids,
            max_new_tokens=SINGLE_MAX_NEW_TOKENS,
            paged_kv=solo_kv,
            seq_id=0,
        )
        nano_paged_sec = time.perf_counter() - t0
        solo_kv.free_sequence(0)

        results["single_request"] = {
            "prompt_len": prompt_len,
            "new_tokens": SINGLE_MAX_NEW_TOKENS,
            "hf_kv_cache": {
                "seconds": round(hf_cached_sec, 4),
                "tok_per_sec": round(SINGLE_MAX_NEW_TOKENS / hf_cached_sec, 2),
            },
            "nanoserve_uncached": {
                "seconds": round(nano_uncached_sec, 4),
                "tok_per_sec": round(SINGLE_MAX_NEW_TOKENS / nano_uncached_sec, 2),
            },
            "nanoserve_simple_kv": {
                "seconds": round(nano_simple_sec, 4),
                "tok_per_sec": round(SINGLE_MAX_NEW_TOKENS / nano_simple_sec, 2),
                "vs_uncached_speedup": round(nano_uncached_sec / nano_simple_sec, 2),
                "vs_hf_kv_ratio": round(hf_cached_sec / nano_simple_sec, 2),
            },
            "nanoserve_paged_kv": {
                "seconds": round(nano_paged_sec, 4),
                "tok_per_sec": round(SINGLE_MAX_NEW_TOKENS / nano_paged_sec, 2),
                "vs_uncached_speedup": round(nano_uncached_sec / nano_paged_sec, 2),
                "vs_hf_kv_ratio": round(hf_cached_sec / nano_paged_sec, 2),
            },
            "parity_simple_vs_paged_exact": (
                nano_simple_out[0, prompt_len:].tolist()
                == nano_paged_out[0, prompt_len:].tolist()
            ),
            "parity_uncached_vs_simple_exact": (
                nano_uncached_out[0, prompt_len:].tolist()
                == nano_simple_out[0, prompt_len:].tolist()
            ),
            "hf_new_tokens": int(hf_cached_out.shape[1] - prompt_len),
        }

        # --- Part 2: 4 requests sharing a system prompt ---
        print("Benchmarking 4 requests with shared system prompt...")
        batch_ids = [
            _format_chat(tokenizer, q, system_text=SHARED_SYSTEM_PROMPT)
            for q, _ in BATCH_QUESTIONS
        ]
        max_news = [m for _, m in BATCH_QUESTIONS]
        total_prompt_tokens = sum(int(x.shape[1]) for x in batch_ids)
        total_new_tokens = sum(max_news)

        # 2a. HF sequential (use_cache=True)
        t0 = time.perf_counter()
        for ids, m in zip(batch_ids, max_news):
            _ = hf_model.generate(
                ids,
                max_new_tokens=m,
                min_new_tokens=m,
                do_sample=False,
                repetition_penalty=1.0,
                eos_token_id=None,
                pad_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        hf_seq_sec = time.perf_counter() - t0

        # 2b. NanoServe continuous batching (no prefix cache)
        kv_no_pc = PagedKVCache(
            num_layers=config.num_hidden_layers,
            num_blocks=64,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            block_size=BLOCK_SIZE,
            enable_prefix_caching=False,
        )
        eng_no_pc = ContinuousBatchingEngine(nano_model, kv_no_pc, max_batch_size=4)
        for idx, (ids, m) in enumerate(zip(batch_ids, max_news)):
            eng_no_pc.add_request(Request(seq_id=idx, prompt_ids=ids, max_new_tokens=m))
        t0 = time.perf_counter()
        while not eng_no_pc.is_idle():
            eng_no_pc.step()
        nano_cb_sec = time.perf_counter() - t0

        # 2c. NanoServe continuous batching + prefix caching
        kv_pc = PagedKVCache(
            num_layers=config.num_hidden_layers,
            num_blocks=64,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            block_size=BLOCK_SIZE,
            enable_prefix_caching=True,
        )
        eng_pc = ContinuousBatchingEngine(nano_model, kv_pc, max_batch_size=4)
        for idx, (ids, m) in enumerate(zip(batch_ids, max_news)):
            eng_pc.add_request(Request(seq_id=idx, prompt_ids=ids, max_new_tokens=m))
        cached_tokens = 0
        computed_tokens = 0
        t0 = time.perf_counter()
        while not eng_pc.is_idle():
            info = eng_pc.step()
            cached_tokens += info["prefill_tokens_cached"]
            computed_tokens += info["prefill_tokens_computed"]
        nano_cb_pc_sec = time.perf_counter() - t0

        results["multi_request_shared_prefix"] = {
            "num_requests": len(BATCH_QUESTIONS),
            "total_prompt_tokens": total_prompt_tokens,
            "total_new_tokens": total_new_tokens,
            "hf_sequential_kv": {
                "seconds": round(hf_seq_sec, 4),
                "tok_per_sec": round(total_new_tokens / hf_seq_sec, 2),
            },
            "nanoserve_continuous_batch": {
                "seconds": round(nano_cb_sec, 4),
                "tok_per_sec": round(total_new_tokens / nano_cb_sec, 2),
                "vs_hf_sequential_speedup": round(hf_seq_sec / nano_cb_sec, 2),
            },
            "nanoserve_continuous_batch_prefix_cache": {
                "seconds": round(nano_cb_pc_sec, 4),
                "tok_per_sec": round(total_new_tokens / nano_cb_pc_sec, 2),
                "prefill_tokens_cached": cached_tokens,
                "prefill_tokens_computed": computed_tokens,
                "cache_hit_ratio": round(cached_tokens / total_prompt_tokens, 3),
                "vs_hf_sequential_speedup": round(hf_seq_sec / nano_cb_pc_sec, 2),
                "vs_no_prefix_cache_speedup": round(nano_cb_sec / nano_cb_pc_sec, 2),
            },
        }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved raw results to {RESULTS_PATH}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

