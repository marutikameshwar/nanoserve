"""Lightweight Prometheus-compatible metrics collector (Milestone 6)."""

import threading


class MetricsCollector:
    """Thread-safe counters and derived gauges for NanoServe HTTP serving."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests_total: int = 0
        self.requests_completed: int = 0
        self.active_requests: int = 0
        self.prompt_tokens_total: int = 0
        self.generated_tokens_total: int = 0
        self.prefill_tokens_cached_total: int = 0
        self.prefill_tokens_computed_total: int = 0
        self.total_generation_seconds: float = 0.0

    def record_request_start(self) -> None:
        with self._lock:
            self.requests_total += 1
            self.active_requests += 1

    def record_completion(
        self,
        prompt_tokens: int,
        generated_tokens: int,
        cached_tokens: int,
        computed_tokens: int,
        elapsed_seconds: float,
    ) -> None:
        with self._lock:
            self.requests_completed += 1
            self.active_requests = max(0, self.active_requests - 1)
            self.prompt_tokens_total += prompt_tokens
            self.generated_tokens_total += generated_tokens
            self.prefill_tokens_cached_total += cached_tokens
            self.prefill_tokens_computed_total += computed_tokens
            self.total_generation_seconds += elapsed_seconds

    def snapshot(self) -> dict:
        with self._lock:
            total_prefill = (
                self.prefill_tokens_cached_total + self.prefill_tokens_computed_total
            )
            hit_ratio = (
                self.prefill_tokens_cached_total / total_prefill
                if total_prefill > 0
                else 0.0
            )
            tok_per_sec = (
                self.generated_tokens_total / self.total_generation_seconds
                if self.total_generation_seconds > 0
                else 0.0
            )
            return {
                "requests_total": self.requests_total,
                "requests_completed": self.requests_completed,
                "active_requests": self.active_requests,
                "prompt_tokens_total": self.prompt_tokens_total,
                "generated_tokens_total": self.generated_tokens_total,
                "prefill_tokens_cached_total": self.prefill_tokens_cached_total,
                "prefill_tokens_computed_total": self.prefill_tokens_computed_total,
                "total_generation_seconds": self.total_generation_seconds,
                "prefix_cache_hit_ratio": hit_ratio,
                "tokens_per_second": tok_per_sec,
            }

    def render_prometheus(self) -> str:
        s = self.snapshot()
        lines = [
            "# HELP nanoserve_requests_total Total chat completion requests received.",
            "# TYPE nanoserve_requests_total counter",
            f"nanoserve_requests_total {s['requests_total']}",
            "# HELP nanoserve_requests_completed_total Total requests completed.",
            "# TYPE nanoserve_requests_completed_total counter",
            f"nanoserve_requests_completed_total {s['requests_completed']}",
            "# HELP nanoserve_active_requests Requests currently generating.",
            "# TYPE nanoserve_active_requests gauge",
            f"nanoserve_active_requests {s['active_requests']}",
            "# HELP nanoserve_prompt_tokens_total Total prompt tokens processed.",
            "# TYPE nanoserve_prompt_tokens_total counter",
            f"nanoserve_prompt_tokens_total {s['prompt_tokens_total']}",
            "# HELP nanoserve_generated_tokens_total Total tokens generated.",
            "# TYPE nanoserve_generated_tokens_total counter",
            f"nanoserve_generated_tokens_total {s['generated_tokens_total']}",
            "# HELP nanoserve_prefill_tokens_cached_total Prefill tokens served from prefix cache.",
            "# TYPE nanoserve_prefill_tokens_cached_total counter",
            f"nanoserve_prefill_tokens_cached_total {s['prefill_tokens_cached_total']}",
            "# HELP nanoserve_prefill_tokens_computed_total Prefill tokens computed from scratch.",
            "# TYPE nanoserve_prefill_tokens_computed_total counter",
            f"nanoserve_prefill_tokens_computed_total {s['prefill_tokens_computed_total']}",
            "# HELP nanoserve_prefix_cache_hit_ratio Fraction of prefill tokens served from cache.",
            "# TYPE nanoserve_prefix_cache_hit_ratio gauge",
            f"nanoserve_prefix_cache_hit_ratio {s['prefix_cache_hit_ratio']:.6f}",
            "# HELP nanoserve_tokens_per_second Average generated tokens per second.",
            "# TYPE nanoserve_tokens_per_second gauge",
            f"nanoserve_tokens_per_second {s['tokens_per_second']:.4f}",
            "",
        ]
        return "\n".join(lines)

