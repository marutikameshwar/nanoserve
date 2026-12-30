"""Streaming OpenAI-style HTTP API for NanoServe (Milestone 6)."""

import json
import os
import threading
import time
import uuid
from typing import Iterator

import torch
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanoserve.config import from_hf_config
from nanoserve.engine import ContinuousBatchingEngine, Request
from nanoserve.metrics import MetricsCollector
from nanoserve.model import QwenForCausalLM
from nanoserve.paged_kv import PagedKVCache
from nanoserve.weights import load_hf_weights

DEFAULT_MODEL_NAME = os.getenv("NANOSERVE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    max_tokens: int = Field(default=64, ge=1, le=2048)
    stream: bool = False
    temperature: float = 0.0


def _build_default_engine(
    model_name: str,
) -> tuple[ContinuousBatchingEngine, AutoTokenizer]:
    """Load tokenizer + Qwen2.5 weights into NanoServe's paged/prefix-cached engine."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    hf_model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    hf_model.eval()
    config = from_hf_config(model_name)
    model = QwenForCausalLM(config)
    load_hf_weights(model, hf_model.state_dict())
    model.eval()

    num_blocks = int(os.getenv("NANOSERVE_NUM_BLOCKS", "128"))
    block_size = int(os.getenv("NANOSERVE_BLOCK_SIZE", "16"))
    max_batch_size = int(os.getenv("NANOSERVE_MAX_BATCH_SIZE", "4"))

    paged_kv = PagedKVCache(
        num_layers=config.num_hidden_layers,
        num_blocks=num_blocks,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        block_size=block_size,
        dtype=torch.float32,
        device=torch.device("cpu"),
        enable_prefix_caching=True,
    )
    engine = ContinuousBatchingEngine(
        model=model, paged_kv=paged_kv, max_batch_size=max_batch_size
    )
    return engine, tokenizer


def create_app(
    engine: ContinuousBatchingEngine | None = None,
    tokenizer=None,
    model_name: str = DEFAULT_MODEL_NAME,
    metrics: MetricsCollector | None = None,
) -> FastAPI:
    """Create the FastAPI application with OpenAI-compatible endpoints and metrics."""
    if engine is None or tokenizer is None:
        engine, tokenizer = _build_default_engine(model_name)
    metrics = metrics or MetricsCollector()

    app = FastAPI(title="NanoServe", version="0.1.0")
    engine_lock = threading.Lock()
    seq_counter = {"next": 0}

    def _next_seq_id() -> int:
        sid = seq_counter["next"]
        seq_counter["next"] += 1
        return sid

    def _encode_messages(messages: list[ChatMessage]) -> torch.Tensor:
        formatted = tokenizer.apply_chat_template(
            [{"role": m.role, "content": m.content} for m in messages],
            tokenize=False,
            add_generation_prompt=True,
        )
        return tokenizer(formatted, return_tensors="pt")["input_ids"]  # [1, seq]

    def _run_request_tokens(req: Request) -> Iterator[tuple[str, dict]]:
        """Yield incremental text deltas for `req` and record metrics on finish."""
        metrics.record_request_start()
        t0 = time.perf_counter()
        cached_tokens = 0
        computed_tokens = 0
        emitted_text = ""

        try:
            with engine_lock:
                engine.add_request(req)
                while not req.finished:
                    info = engine.step()
                    cached_tokens += info["prefill_tokens_cached"]
                    computed_tokens += info["prefill_tokens_computed"]
                    full_text = tokenizer.decode(
                        req.generated_ids, skip_special_tokens=True
                    )
                    delta = full_text[len(emitted_text) :]
                    emitted_text = full_text
                    yield delta, {
                        "prompt_tokens": int(req.prompt_ids.shape[1]),
                        "completion_tokens": len(req.generated_ids),
                        "cached_tokens": cached_tokens,
                        "computed_tokens": computed_tokens,
                    }
        finally:
            elapsed = time.perf_counter() - t0
            metrics.record_completion(
                prompt_tokens=int(req.prompt_ids.shape[1]),
                generated_tokens=len(req.generated_ids),
                cached_tokens=cached_tokens,
                computed_tokens=computed_tokens,
                elapsed_seconds=elapsed,
            )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/v1/models")
    def list_models() -> dict:
        return {
            "object": "list",
            "data": [
                {
                    "id": model_name,
                    "object": "model",
                    "owned_by": "nanoserve",
                }
            ],
        }

    @app.get("/metrics")
    def get_metrics() -> PlainTextResponse:
        return PlainTextResponse(
            content=metrics.render_prometheus(),
            media_type="text/plain; version=0.0.4",
        )

    @app.post("/v1/chat/completions")
    def chat_completions(body: ChatCompletionRequest):
        prompt_ids = _encode_messages(body.messages)  # [1, seq]
        with engine_lock:
            seq_id = _next_seq_id()
        req = Request(
            seq_id=seq_id,
            prompt_ids=prompt_ids,
            max_new_tokens=body.max_tokens,
            eos_token_id=tokenizer.eos_token_id,
        )
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        resp_model = body.model or model_name

        if body.stream:
            def event_stream() -> Iterator[str]:
                for delta, _usage in _run_request_tokens(req):
                    if delta:
                        chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": resp_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": delta},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                final_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": resp_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": "stop",
                        }
                    ],
                }
                yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        # Non-streaming response.
        usage = {"prompt_tokens": int(prompt_ids.shape[1]), "completion_tokens": 0}
        for _delta, last_usage in _run_request_tokens(req):
            usage = last_usage
        content = tokenizer.decode(req.generated_ids, skip_special_tokens=True)
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": resp_model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": usage["prompt_tokens"],
                "completion_tokens": usage["completion_tokens"],
                "total_tokens": usage["prompt_tokens"] + usage["completion_tokens"],
            },
        }

    return app


def get_app() -> FastAPI:
    """Factory entry point for `uvicorn nanoserve.server:get_app --factory`."""
    return create_app()

