# NanoServe

A minimal, readable LLM inference engine built **from scratch in PyTorch** for `Qwen/Qwen2.5-0.5B-Instruct` to learn how modern serving engines like **vLLM** work under the hood.

Built milestone by milestone with a **test-first** workflow, explicit tensor shape comments, raw saved benchmark results in [`results/`](results/), and zero fabricated numbers.

---

## Key Highlights

- **From-scratch Qwen2.5-0.5B-Instruct forward pass** (~236 lines before caching): embeddings, `RMSNorm`, half-split `RoPE`, grouped-query attention (14 Q heads / 2 KV heads), `SwiGLU`, and tied `lm_head`.
- **Exact `float32` parity with Hugging Face**: `mean_abs_diff` ~`4.8e-6` and **50/50 exact greedy token match on all 5 prompts**.
- **Simple KV Cache**: **`3.62×`** faster than uncached on a single 50-token CPU run (`4.33×` across the 5-prompt Milestone 2 benchmark).
- **Paged KV Cache** (`PagedKVCache`): fixed-size physical blocks, free-block stack, and per-sequence block tables (like OS virtual memory pages).
- **Continuous Batching** (`ContinuousBatchingEngine`): iteration-level scheduling with per-sequence `position_ids`, dynamic slot reuse, zero padding tokens, and **`1.59×`** speedup over sequential Hugging Face on CPU.
- **Prefix Caching**: chain-hashed full blocks shared across requests with reference counting and stale-hash eviction — **`58.9%`** prefill hit rate on the Milestone 5 workload and **`1.78×`** faster than sequential Hugging Face in the final benchmark.
- **OpenAI-Style Streaming API, Metrics & Docker**: FastAPI server with `/health`, `/v1/models`, `/metrics` (Prometheus text format), `/v1/chat/completions` (JSON + SSE streaming), and a `Dockerfile`.

---

## Architecture

```mermaid
flowchart LR
    Client["Client (curl / OpenAI SDK)"] -->|"POST /v1/chat/completions"| API["FastAPI Server (server.py)"]
    API -->|"SSE stream or JSON"| Client
    API -->|"Record latency, tokens & cache hits"| Metrics["MetricsCollector (/metrics)"]

    API -->|"Enqueue Request"| Engine["ContinuousBatchingEngine (engine.py)"]
    Engine -->|"1. Batched decode (active reqs)"| Model["QwenForCausalLM (model.py)"]
    Engine -->|"2. Admit & prefill suffix"| Model

    Model <-->|"read_kv / write_kv (2 KV heads)"| PagedKV["PagedKVCache (paged_kv.py)"]
    PagedKV -->|"Fixed-size blocks + block tables"| Pool["Physical KV Pool (24 layers)"]
    PagedKV -->|"Chain-hashed full blocks + ref counts"| Prefix["Prefix Cache"]
```

---

## Project Structure

```text
nanoserve/
├── README.md                       # Project overview, benchmarks & usage
├── pyproject.toml                  # Dependencies & package config
├── Dockerfile                      # CPU container running uvicorn on port 8000
├── .dockerignore
├── .gitignore
├── nanoserve/
│   ├── __init__.py
│   ├── config.py                   # QwenConfig dataclass loaded from HF config.json
│   ├── model.py                    # From-scratch Qwen2.5 (uncached, KV, paged KV, batched decode)
│   ├── weights.py                  # Strict HF state_dict loader preserving tied embeddings
│   ├── generate.py                 # Greedy decoding loop (uncached, simple KV, or paged KV)
│   ├── paged_kv.py                 # PagedKVCache: blocks, block tables, ref counts, prefix caching
│   ├── engine.py                   # Request & ContinuousBatchingEngine scheduler
│   ├── metrics.py                  # Thread-safe Prometheus-format MetricsCollector
│   └── server.py                   # FastAPI OpenAI-compatible server + SSE streaming
├── tests/
│   ├── test_milestone1.py          # Float32 logit closeness & 5x50 exact greedy match vs HF
│   ├── test_milestone2.py          # Simple KV cache shapes, parity, and speedup
│   ├── test_milestone3.py          # Paged KV unit tests + 5x50 exact parity vs simple KV
│   ├── test_milestone4.py          # Continuous batching dynamic slot reuse + staggered arrivals
│   ├── test_milestone5.py          # Prefix caching ref counts, eviction, parity & speedup
│   └── test_milestone6.py          # API endpoints, SSE streaming parity, metrics, Dockerfile
├── benchmarks/
│   └── benchmark.py                # Reproducible benchmark vs Hugging Face (+ vLLM check)
└── results/
    ├── milestone1_parity.json
    ├── milestone2_kv_cache.json
    ├── milestone3_paged_kv.json
    ├── milestone4_continuous_batching.json
    ├── milestone5_prefix_caching.json
    ├── milestone7_benchmark.json
    └── milestone7_vllm_colab.json  # Real vLLM reference run on Google Colab T4 (float16)
```

---

## Milestones & What Each Concept Means

| # | Milestone | What It Means (Plain English) |
| :-: | :--- | :--- |
| **1** | **From-scratch forward pass** | Rewrote Qwen2.5-0.5B's inference math in plain PyTorch (`RMSNorm`, `RoPE`, GQA, `SwiGLU`, tied `lm_head`) and loaded Hugging Face's pretrained weights. Proved exact `float32` parity. |
| **2** | **Simple KV cache** | Saved each token's Key (`K`) and Value (`V`) vectors instead of re-reading the entire prompt on every new token. Kept **2 KV heads** (not 14) for **7×** smaller cache memory. |
| **3** | **Paged KV cache** | Split KV memory into fixed-size **blocks/pages** (`block_size = 16`) with a per-sequence **block table**, avoiding contiguous reallocation and fragmentation (the core idea of vLLM's *PagedAttention*). |
| **4** | **Continuous batching** | Scheduled requests at every decode step. As soon as one request finishes, its KV blocks are freed and a waiting request immediately takes its slot—zero wasted idle slots and zero padding. |
| **5** | **Prefix caching** | Chain-hashed full prompt blocks (`(prev_hash, block_tokens)`) so requests sharing a system prompt reuse the exact same physical KV blocks safely via reference counts and stale-hash eviction. |
| **6** | **OpenAI-style API, Docker & metrics** | Exposed NanoServe over HTTP with FastAPI (`stream: false` JSON and `stream: true` SSE), live Prometheus metrics (`/metrics`), and a `Dockerfile`. |
| **7** | **Benchmark vs. HF & vLLM** | Measured real timings across every NanoServe stage vs. Hugging Face on local CPU (`float32`), plus a real vLLM reference run on Google Colab T4 (`float16`). |

---

## Benchmark Results (Real Measured Data)

All raw JSON outputs live in [`results/`](results/).

### Single Request (`prompt_len=43`, `50` new tokens — local CPU, `float32`)
Source: [`results/milestone7_benchmark.json`](results/milestone7_benchmark.json)

| Engine | Time | Throughput | vs. Uncached | vs. HF KV |
| :--- | :---: | :---: | :---: | :---: |
| NanoServe uncached (M1) | `20.2002s` | `2.48 tok/s` | `1.00×` | — |
| NanoServe paged KV (M3) | `5.8144s` | `8.60 tok/s` | `3.47×` | `0.92×` |
| NanoServe simple KV (M2) | `5.5852s` | `8.95 tok/s` | `3.62×` | `0.95×` |
| Hugging Face KV cache | `5.3264s` | `9.39 tok/s` | `3.79×` | `1.00×` |

> Why is Paged KV slightly slower than Simple KV on `batch=1` CPU? Our educational pure-PyTorch `read_kv()` gathers scattered pages into a temporary contiguous tensor; vLLM removes that overhead on GPU with a custom CUDA PagedAttention kernel. The real win of paging is **memory efficiency and higher concurrency**.

### 4 Requests Sharing a System Prompt (`234` prompt tokens, `72` new tokens — local CPU, `float32`)
Source: [`results/milestone7_benchmark.json`](results/milestone7_benchmark.json)

| Engine | Time | Throughput | vs. HF Sequential |
| :--- | :---: | :---: | :---: |
| Hugging Face sequential (KV cache) | `8.4393s` | `8.53 tok/s` | `1.00×` |
| NanoServe continuous batching (M4) | `5.2959s` | `13.60 tok/s` | **`1.59×`** |
| NanoServe continuous batching + prefix cache (M5) | **`4.7403s`** | **`15.19 tok/s`** | **`1.78×`** |

Prefix cache hit rate on this workload: **`96 / 234` (`41.0%`)** prefill tokens cached. (On the longer shared system prompt in [`results/milestone5_prefix_caching.json`](results/milestone5_prefix_caching.json), hit rate was **`192 / 326` (`58.9%`)**.)

### vLLM Reference Run (Google Colab T4 GPU, `float16`)
Source: [`results/milestone7_vllm_colab.json`](results/milestone7_vllm_colab.json)

> Shown for real-world scale only — **different hardware & dtype** (`Colab T4 GPU / float16` vs. local `CPU / float32`).

| Workload | New Tokens | Time | Throughput |
| :--- | :---: | :---: | :---: |
| Single request | `50` | `0.3555s` | **`140.64 tok/s`** |
| 4 requests sharing a system prompt | `72` | `0.1856s` | **`387.91 tok/s`** |

---

## How to Run Step by Step

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/marutikameshwar/nanoserve.git
cd nanoserve
```

Create a Python 3.11 virtual environment and install dependencies (using [`uv`](https://docs.astral.sh/uv/)):

**Windows (PowerShell):**
```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe torch transformers fastapi uvicorn pytest httpx `
  --index-url https://download.pytorch.org/whl/cpu `
  --extra-index-url https://pypi.org/simple `
  --index-strategy unsafe-best-match
uv pip install --python .venv\Scripts\python.exe --no-build-isolation --no-deps -e .
```

**macOS / Linux:**
```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch transformers fastapi uvicorn pytest httpx \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match
uv pip install --python .venv/bin/python --no-build-isolation --no-deps -e .
```

### 2. Run the Tests (All 6 Milestones)
*(The first run downloads `Qwen/Qwen2.5-0.5B-Instruct` from Hugging Face.)*

```bash
# Windows PowerShell (replace .venv\Scripts\python.exe with .venv/bin/python on macOS/Linux)
.venv\Scripts\python.exe -m pytest -v tests/test_milestone1.py
.venv\Scripts\python.exe -m pytest -v tests/test_milestone2.py
.venv\Scripts\python.exe -m pytest -v tests/test_milestone3.py
.venv\Scripts\python.exe -m pytest -v tests/test_milestone4.py
.venv\Scripts\python.exe -m pytest -v tests/test_milestone5.py
.venv\Scripts\python.exe -m pytest -v tests/test_milestone6.py
```

### 3. Replicate the Benchmarks
```bash
.venv\Scripts\python.exe benchmarks/benchmark.py
```
This writes fresh measurements to `results/milestone7_benchmark.json` and checks whether `vllm` is installed locally.

### 4. Start the API Server
```bash
.venv\Scripts\uvicorn.exe nanoserve.server:get_app --factory --host 0.0.0.0 --port 8000
```

Endpoints:
- `GET http://localhost:8000/health`
- `GET http://localhost:8000/v1/models`
- `GET http://localhost:8000/metrics`
- `POST http://localhost:8000/v1/chat/completions`

**Non-streaming request (PowerShell):**
```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/v1/chat/completions `
  -ContentType "application/json" `
  -Body '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":32}' |
  ConvertTo-Json -Depth 5
```

**Streaming SSE request (PowerShell 5.1 safe):**
```powershell
'{"messages":[{"role":"user","content":"Explain why the sky is blue in one sentence."}],"max_tokens":32,"stream":true}' |
  curl.exe -N -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" --data-binary "@-"
```

**Streaming SSE request (macOS / Linux / bash):**
```bash
curl -N -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Explain why the sky is blue in one sentence."}],"max_tokens":32,"stream":true}'
```

### 5. Run with Docker
*(Make sure Docker Desktop is running on Windows.)*
```bash
docker build -t nanoserve .
docker run -p 8000:8000 nanoserve
```

Configurable environment variables (defaults shown):
- `NANOSERVE_MODEL=Qwen/Qwen2.5-0.5B-Instruct`
- `NANOSERVE_NUM_BLOCKS=128`
- `NANOSERVE_BLOCK_SIZE=16`
- `NANOSERVE_MAX_BATCH_SIZE=4`

---

## Known Limitations
- Pure PyTorch CPU implementation (no custom CUDA PagedAttention or FlashAttention kernels).
- Greedy decoding only (`temperature=0.0`); sampling (`top_p`, `top_k`) is not yet implemented.
- Single-request lock in `server.py` serializes HTTP calls around the engine (the core `ContinuousBatchingEngine` itself supports multi-request batched decode and staggered arrivals).
- `Qwen2.5-0.5B-Instruct` only (architecture parameters loaded dynamically via `config.json`).

