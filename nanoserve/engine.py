"""Continuous batching engine & iteration-level scheduler (Milestone 4)."""

from collections import deque
from dataclasses import dataclass, field

import torch

from nanoserve.model import QwenForCausalLM
from nanoserve.paged_kv import PagedKVCache


@dataclass
class Request:
    """Tracks one generation request through waiting -> active -> finished."""

    seq_id: int
    prompt_ids: torch.Tensor  # [1, prompt_len]
    max_new_tokens: int
    eos_token_id: int | None = None
    generated_ids: list[int] = field(default_factory=list)
    finished: bool = False
    finished_at_step: int | None = None


class ContinuousBatchingEngine:
    """Iteration-level scheduler reusing QwenForCausalLM and PagedKVCache.

    On each `step()`:
      1. Decode all currently active requests together in ONE batched forward pass.
      2. Remove any request that finished and immediately free its KV cache blocks.
      3. Admit waiting requests into open slots (up to `max_batch_size`), prefilling
         each one to produce its first generated token right away.
    """

    def __init__(
        self,
        model: QwenForCausalLM,
        paged_kv: PagedKVCache,
        max_batch_size: int = 4,
    ) -> None:
        self.model = model
        self.paged_kv = paged_kv
        self.max_batch_size = max_batch_size
        self.waiting: deque[Request] = deque()
        self.active: list[Request] = []
        self.finished: list[Request] = []
        self.step_count: int = 0

    def add_request(self, request: Request) -> None:
        """Enqueue a new request into the waiting queue."""
        self.waiting.append(request)

    def is_idle(self) -> bool:
        return len(self.waiting) == 0 and len(self.active) == 0

    def _finish_request(self, req: Request) -> None:
        req.finished = True
        req.finished_at_step = self.step_count
        self.paged_kv.free_sequence(req.seq_id)
        self.finished.append(req)

    def _check_done(self, req: Request, token_id: int) -> bool:
        if len(req.generated_ids) >= req.max_new_tokens:
            return True
        if req.eos_token_id is not None and token_id == req.eos_token_id:
            return True
        return False

    @torch.no_grad()
    def step(self) -> dict:
        """Execute one iteration-level scheduling step."""
        self.step_count += 1
        decode_batch_size = 0
        prefilled = 0
        prefill_tokens_cached = 0
        prefill_tokens_computed = 0
        completed = 0

        # 1. Batched decode for all currently active requests (1 new token each).
        if self.active:
            decode_batch_size = len(self.active)
            # last_tokens: [decode_batch_size, 1]
            last_tokens = torch.tensor(
                [[req.generated_ids[-1]] for req in self.active],
                dtype=torch.long,
                device=self.active[0].prompt_ids.device,
            )
            seq_ids = [req.seq_id for req in self.active]
            logits = self.model(
                last_tokens, paged_kv=self.paged_kv, seq_ids=seq_ids
            )  # [decode_batch_size, 1, vocab]
            next_tokens = logits[:, -1, :].argmax(dim=-1).tolist()  # [decode_batch_size]

            still_active: list[Request] = []
            for req, tok in zip(self.active, next_tokens):
                req.generated_ids.append(tok)
                if self._check_done(req, tok):
                    self._finish_request(req)
                    completed += 1
                else:
                    still_active.append(req)
            self.active = still_active

        # 2. Admit waiting requests into open slots immediately (prefill -> 1st token).
        while self.waiting and len(self.active) < self.max_batch_size:
            req = self.waiting.popleft()
            self.paged_kv.allocate_sequence(req.seq_id)
            prompt_tokens = req.prompt_ids[0].tolist()
            matched = self.paged_kv.match_prefix(req.seq_id, prompt_tokens)
            suffix_ids = req.prompt_ids[:, matched:]  # [1, prompt_len - matched]
            prefill_tokens_cached += matched
            prefill_tokens_computed += int(suffix_ids.shape[1])

            logits = self.model(
                suffix_ids, paged_kv=self.paged_kv, seq_id=req.seq_id
            )  # [1, suffix_len, vocab]
            self.paged_kv.cache_full_blocks(req.seq_id, prompt_tokens)

            first_tok = int(logits[:, -1, :].argmax(dim=-1).item())
            req.generated_ids.append(first_tok)
            prefilled += 1
            if self._check_done(req, first_tok):
                self._finish_request(req)
                completed += 1
            else:
                self.active.append(req)

        return {
            "step": self.step_count,
            "decode_batch_size": decode_batch_size,
            "prefilled": prefilled,
            "prefill_tokens_cached": prefill_tokens_cached,
            "prefill_tokens_computed": prefill_tokens_computed,
            "completed": completed,
            "active_after": len(self.active),
            "waiting_after": len(self.waiting),
        }

