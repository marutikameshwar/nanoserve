"""Milestone 6 tests: OpenAI-style streaming API, metrics, and Docker config."""

from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanoserve.config import from_hf_config
from nanoserve.engine import ContinuousBatchingEngine
from nanoserve.metrics import MetricsCollector
from nanoserve.model import QwenForCausalLM
from nanoserve.paged_kv import PagedKVCache
from nanoserve.server import create_app
from nanoserve.weights import load_hf_weights

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
ROOT_DIR = Path(__file__).resolve().parent.parent


def test_dockerfile_exists():
    dockerfile = ROOT_DIR / "Dockerfile"
    assert dockerfile.exists(), "Dockerfile is missing"
    text = dockerfile.read_text(encoding="utf-8")
    assert "FROM python:" in text
    assert "uvicorn" in text
    assert "EXPOSE 8000" in text


def test_metrics_collector_prometheus_format():
    m = MetricsCollector()
    m.record_request_start()
    m.record_completion(
        prompt_tokens=80,
        generated_tokens=20,
        cached_tokens=48,
        computed_tokens=32,
        elapsed_seconds=2.0,
    )
    snap = m.snapshot()
    assert snap["requests_total"] == 1
    assert snap["requests_completed"] == 1
    assert snap["active_requests"] == 0
    assert snap["generated_tokens_total"] == 20
    assert snap["prefix_cache_hit_ratio"] == pytest.approx(0.6)
    assert snap["tokens_per_second"] == pytest.approx(10.0)

    text = m.render_prometheus()
    assert "nanoserve_requests_total 1" in text
    assert "nanoserve_requests_completed_total 1" in text
    assert "nanoserve_generated_tokens_total 20" in text
    assert "nanoserve_prefix_cache_hit_ratio" in text
    assert "nanoserve_tokens_per_second" in text


# --- End-to-end API tests with real Qwen2.5-0.5B-Instruct ---


@pytest.fixture(scope="module")
def api_client():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    hf_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    hf_model.eval()
    config = from_hf_config(MODEL_NAME)
    model = QwenForCausalLM(config)
    load_hf_weights(model, hf_model.state_dict())
    model.eval()

    paged_kv = PagedKVCache(
        num_layers=config.num_hidden_layers,
        num_blocks=64,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        block_size=16,
        dtype=torch.float32,
        device=torch.device("cpu"),
        enable_prefix_caching=True,
    )
    engine = ContinuousBatchingEngine(model=model, paged_kv=paged_kv, max_batch_size=4)
    metrics = MetricsCollector()
    app = create_app(
        engine=engine,
        tokenizer=tokenizer,
        model_name=MODEL_NAME,
        metrics=metrics,
    )
    return TestClient(app)


def test_health_and_models_endpoints(api_client):
    r_health = api_client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_models = api_client.get("/v1/models")
    assert r_models.status_code == 200
    body = r_models.json()
    assert body["object"] == "list"
    assert body["data"][0]["id"] == MODEL_NAME


def test_chat_completions_non_streaming_and_streaming_match(api_client):
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": "You are a concise science tutor. Answer in one short sentence.",
            },
            {"role": "user", "content": "What is the capital of France?"},
        ],
        "max_tokens": 16,
        "stream": False,
    }

    # Non-streaming request.
    r_sync = api_client.post("/v1/chat/completions", json=payload)
    assert r_sync.status_code == 200
    data = r_sync.json()
    assert data["object"] == "chat.completion"
    assert data["model"] == MODEL_NAME
    assert len(data["choices"]) == 1
    sync_text = data["choices"][0]["message"]["content"]
    assert data["choices"][0]["message"]["role"] == "assistant"
    assert data["usage"]["completion_tokens"] > 0
    assert data["usage"]["prompt_tokens"] > 0

    # Streaming request with the exact same prompt (also exercises prefix caching!).
    stream_payload = dict(payload, stream=True)
    stream_chunks = []
    saw_done = False
    with api_client.stream("POST", "/v1/chat/completions", json=stream_payload) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        for line in resp.iter_lines():
            if not line or not line.startswith("data: "):
                continue
            raw = line[len("data: ") :]
            if raw == "[DONE]":
                saw_done = True
                break
            import json

            chunk = json.loads(raw)
            assert chunk["object"] == "chat.completion.chunk"
            delta = chunk["choices"][0]["delta"]
            if "content" in delta:
                stream_chunks.append(delta["content"])

    assert saw_done, "Expected SSE stream to terminate with data: [DONE]"
    assert "".join(stream_chunks) == sync_text

    # Metrics endpoint must reflect both completed requests and prefix cache hits.
    r_metrics = api_client.get("/metrics")
    assert r_metrics.status_code == 200
    metrics_text = r_metrics.text
    assert "nanoserve_requests_completed_total 2" in metrics_text
    assert "nanoserve_generated_tokens_total" in metrics_text
    assert "nanoserve_prefix_cache_hit_ratio" in metrics_text

