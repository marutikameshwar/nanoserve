"""Greedy autoregressive generation with optional KV / Paged KV cache (Milestones 1–3)."""

import torch

from nanoserve.model import QwenForCausalLM


@torch.no_grad()
def generate_greedy(
    model: QwenForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None = None,
    use_cache: bool = True,
    paged_kv=None,
    seq_id: int = 0,
) -> torch.Tensor:
    """Generate tokens greedily with no cache, simple KV cache, or paged KV cache.

    Args:
        model: QwenForCausalLM in eval mode.
        input_ids: Prompt token IDs, shape [batch, seq].
        max_new_tokens: Maximum number of new tokens to append.
        eos_token_id: Optional stop token ID (only stops when batch == 1).
        use_cache: If True (and paged_kv is None), use the simple KV cache.
        paged_kv: Optional PagedKVCache (must already have `seq_id` allocated).
        seq_id: Sequence ID inside `paged_kv`.

    Returns:
        Token IDs including the prompt and generated tokens, shape [batch, seq + gen_len].
    """
    generated = input_ids.clone()  # [batch, seq]
    if max_new_tokens <= 0:
        return generated

    kv_caches = None
    next_input = generated  # [batch, seq] on prefill (or every step if uncached)

    for _ in range(max_new_tokens):
        if paged_kv is not None:
            logits = model(next_input, paged_kv=paged_kv, seq_id=seq_id)
            # logits: [batch, step_seq, vocab] (seq on prefill, 1 on decode)
        elif use_cache:
            logits, kv_caches = model(next_input, kv_caches=kv_caches, use_cache=True)
            # logits: [batch, step_seq, vocab] (seq on prefill, 1 on decode)
        else:
            logits = model(generated)  # [batch, current_seq, vocab]

        next_token_logits = logits[:, -1, :]  # [batch, vocab]
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)  # [batch, 1]
        generated = torch.cat([generated, next_token], dim=1)  # [batch, current_seq + 1]

        if paged_kv is not None or use_cache:
            next_input = next_token  # [batch, 1] for the next decode step

        if eos_token_id is not None and generated.shape[0] == 1:
            if int(next_token.item()) == eos_token_id:
                break

    return generated

