"""From-scratch Qwen2.5 forward pass in PyTorch (Milestone 1: no KV cache)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanoserve.config import QwenConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))  # [hidden]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq, hidden]
        input_dtype = x.dtype
        x_f32 = x.to(torch.float32)  # [batch, seq, hidden]
        variance = x_f32.pow(2).mean(dim=-1, keepdim=True)  # [batch, seq, 1]
        x_norm = x_f32 * torch.rsqrt(variance + self.eps)  # [batch, seq, hidden]
        return (x_norm * self.weight).to(input_dtype)  # [batch, seq, hidden]


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) with half-split rotation."""

    def __init__(self, head_dim: int, max_position_embeddings: int, rope_theta: float) -> None:
        super().__init__()
        # inv_freq: [head_dim // 2]
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_position_embeddings = max_position_embeddings

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [batch, seq]
        # freqs: [batch, seq, head_dim // 2]
        freqs = torch.einsum("bs,d->bsd", position_ids.to(torch.float32), self.inv_freq)
        # emb: [batch, seq, head_dim]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()  # each [batch, seq, head_dim]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the second half of the last dimension into the first half (negated)."""
    # x: [batch, heads, seq, head_dim]
    x1 = x[..., : x.shape[-1] // 2]  # [batch, heads, seq, head_dim // 2]
    x2 = x[..., x.shape[-1] // 2 :]  # [batch, heads, seq, head_dim // 2]
    return torch.cat((-x2, x1), dim=-1)  # [batch, heads, seq, head_dim]


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q: [batch, q_heads, seq, head_dim]
    # k: [batch, kv_heads, seq, head_dim]
    # cos, sin: [batch, seq, head_dim] -> unsqueeze to [batch, 1, seq, head_dim]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)  # [batch, q_heads, seq, head_dim]
    k_embed = (k * cos) + (rotate_half(k) * sin)  # [batch, kv_heads, seq, head_dim]
    return q_embed, k_embed


class GroupedQueryAttention(nn.Module):
    """Multi-head grouped-query attention with causal masking (no KV cache)."""

    def __init__(self, config: QwenConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        # Qwen2.5 uses bias=True on Q/K/V and bias=False on O projection.
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        paged_kv=None,
        layer_idx: int = 0,
        seq_id: int = 0,
        seq_ids: list[int] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # hidden_states: [batch, q_len, hidden]
        batch, q_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states)  # [batch, q_len, num_heads * head_dim]
        k = self.k_proj(hidden_states)  # [batch, q_len, num_kv_heads * head_dim]
        v = self.v_proj(hidden_states)  # [batch, q_len, num_kv_heads * head_dim]

        q = q.view(batch, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        # q: [batch, num_heads, q_len, head_dim]
        k = k.view(batch, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # k: [batch, num_kv_heads, q_len, head_dim]
        v = v.view(batch, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # v: [batch, num_kv_heads, q_len, head_dim]

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        scale = 1.0 / math.sqrt(self.head_dim)
        if paged_kv is not None and (batch > 1 or seq_ids is not None):
            # Batched paged decode (Milestone 4): Q/K/V/O/MLP run as one batch,
            # while each request reads/writes its own variable-length KV pages.
            active_seq_ids = seq_ids if seq_ids is not None else [seq_id]
            assert len(active_seq_ids) == batch
            assert q_len == 1, "Batched paged attention supports q_len=1 decode"
            per_seq_outputs = []
            for b, sid in enumerate(active_seq_ids):
                k_new = k[b : b + 1]  # [1, num_kv_heads, 1, head_dim]
                v_new = v[b : b + 1]  # [1, num_kv_heads, 1, head_dim]
                paged_kv.write_kv(layer_idx, sid, k_new, v_new)
                k_b, v_b = paged_kv.read_kv(layer_idx, sid, extra_tokens=1)
                # k_b, v_b: [1, num_kv_heads, total_len_b, head_dim]
                k_exp_b = k_b.repeat_interleave(self.num_kv_groups, dim=1)
                v_exp_b = v_b.repeat_interleave(self.num_kv_groups, dim=1)
                q_b = q[b : b + 1]  # [1, num_heads, 1, head_dim]
                attn_w = torch.matmul(q_b, k_exp_b.transpose(-2, -1)) * scale
                # attn_w: [1, num_heads, 1, total_len_b]
                attn_p = F.softmax(attn_w, dim=-1, dtype=torch.float32).to(q.dtype)
                per_seq_outputs.append(torch.matmul(attn_p, v_exp_b))
            attn_output = torch.cat(per_seq_outputs, dim=0)  # [batch, num_heads, 1, head_dim]
            attn_output = attn_output.transpose(1, 2).contiguous()  # [batch, 1, num_heads, head_dim]
            attn_output = attn_output.view(batch, 1, self.num_heads * self.head_dim)
            return self.o_proj(attn_output)  # [batch, 1, hidden]

        past_len = 0
        new_kv_cache = None
        if paged_kv is not None:
            # Single-sequence paged KV path (Milestone 3).
            past_len = paged_kv.get_seq_len(seq_id)
            paged_kv.write_kv(layer_idx, seq_id, k, v)
            k, v = paged_kv.read_kv(layer_idx, seq_id, extra_tokens=q_len)
            # k, v: [1, num_kv_heads, total_len, head_dim]
        else:
            if kv_cache is not None:
                past_k, past_v = kv_cache  # each [batch, num_kv_heads, past_len, head_dim]
                past_len = past_k.shape[2]
                k = torch.cat([past_k, k], dim=2)  # [batch, num_kv_heads, total_len, head_dim]
                v = torch.cat([past_v, v], dim=2)  # [batch, num_kv_heads, total_len, head_dim]

            # Cache the unexpanded KV heads (2 heads, not 14) to save 7x memory.
            new_kv_cache = (k, v) if use_cache else None

        total_len = k.shape[2]

        # Expand KV heads to match Q heads (GQA).
        k_exp = k.repeat_interleave(self.num_kv_groups, dim=1)  # [batch, num_heads, total_len, head_dim]
        v_exp = v.repeat_interleave(self.num_kv_groups, dim=1)  # [batch, num_heads, total_len, head_dim]

        # Scaled dot-product attention.
        attn_weights = torch.matmul(q, k_exp.transpose(-2, -1)) * scale
        # attn_weights: [batch, num_heads, q_len, total_len]

        # Single-token decode can attend to every past token; no mask needed.
        if q_len > 1:
            causal_mask = torch.triu(
                torch.ones(q_len, total_len, device=hidden_states.device, dtype=torch.bool),
                diagonal=1 + past_len,
            )  # [q_len, total_len]
            attn_weights = attn_weights.masked_fill(
                causal_mask, torch.finfo(attn_weights.dtype).min
            )

        attn_probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        # attn_probs: [batch, num_heads, q_len, total_len]

        attn_output = torch.matmul(attn_probs, v_exp)  # [batch, num_heads, q_len, head_dim]
        attn_output = attn_output.transpose(1, 2).contiguous()  # [batch, q_len, num_heads, head_dim]
        attn_output = attn_output.view(batch, q_len, self.num_heads * self.head_dim)
        # attn_output: [batch, q_len, num_heads * head_dim]

        out = self.o_proj(attn_output)  # [batch, q_len, hidden]
        if use_cache:
            return out, new_kv_cache
        return out


class SwiGLUMLP(nn.Module):
    """SwiGLU feed-forward network: down(silu(gate(x)) * up(x))."""

    def __init__(self, config: QwenConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq, hidden]
        gate = F.silu(self.gate_proj(x))  # [batch, seq, intermediate]
        up = self.up_proj(x)  # [batch, seq, intermediate]
        return self.down_proj(gate * up)  # [batch, seq, hidden]


class DecoderLayer(nn.Module):
    """Single pre-norm Transformer decoder block."""

    def __init__(self, config: QwenConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = GroupedQueryAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        paged_kv=None,
        layer_idx: int = 0,
        seq_id: int = 0,
        seq_ids: list[int] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # hidden_states: [batch, seq, hidden]
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)  # [batch, seq, hidden]
        if paged_kv is not None:
            hidden_states = self.self_attn(
                hidden_states,
                cos,
                sin,
                paged_kv=paged_kv,
                layer_idx=layer_idx,
                seq_id=seq_id,
                seq_ids=seq_ids,
            )
            new_kv_cache = None
        elif use_cache:
            hidden_states, new_kv_cache = self.self_attn(
                hidden_states, cos, sin, kv_cache=kv_cache, use_cache=True
            )
        else:
            hidden_states = self.self_attn(hidden_states, cos, sin)  # [batch, seq, hidden]
            new_kv_cache = None
        hidden_states = residual + hidden_states  # [batch, seq, hidden]

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)  # [batch, seq, hidden]
        hidden_states = self.mlp(hidden_states)  # [batch, seq, hidden]
        hidden_states = residual + hidden_states  # [batch, seq, hidden]
        if use_cache:
            return hidden_states, new_kv_cache
        return hidden_states


class QwenModel(nn.Module):
    """Transformer backbone without the language modeling head."""

    def __init__(self, config: QwenConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(
            head_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            rope_theta=config.rope_theta,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        paged_kv=None,
        seq_id: int = 0,
        seq_ids: list[int] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        # input_ids: [batch, seq]
        batch, seq_len = input_ids.shape
        hidden_states = self.embed_tokens(input_ids)  # [batch, seq, hidden]

        # Build per-sequence position IDs so RoPE matches each request's cache length.
        active_seq_ids = None
        if paged_kv is not None:
            active_seq_ids = seq_ids if seq_ids is not None else [seq_id]
            assert len(active_seq_ids) == batch
            position_ids = torch.stack(
                [
                    torch.arange(
                        paged_kv.get_seq_len(sid),
                        paged_kv.get_seq_len(sid) + seq_len,
                        device=input_ids.device,
                    )
                    for sid in active_seq_ids
                ],
                dim=0,
            )  # [batch, seq]
        elif kv_caches is not None:
            past_len = kv_caches[0][0].shape[2]
            position_ids = (
                torch.arange(past_len, past_len + seq_len, device=input_ids.device)
                .unsqueeze(0)
                .expand(batch, -1)
            )  # [batch, seq]
        else:
            position_ids = (
                torch.arange(0, seq_len, device=input_ids.device)
                .unsqueeze(0)
                .expand(batch, -1)
            )  # [batch, seq]

        cos, sin = self.rotary_emb(position_ids)  # each [batch, seq, head_dim]
        cos = cos.to(hidden_states.dtype)
        sin = sin.to(hidden_states.dtype)

        new_kv_caches = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            if paged_kv is not None:
                hidden_states = layer(
                    hidden_states,
                    cos,
                    sin,
                    paged_kv=paged_kv,
                    layer_idx=i,
                    seq_id=seq_id,
                    seq_ids=seq_ids,
                )  # [batch, seq, hidden]
            elif use_cache:
                hidden_states, updated_cache = layer(
                    hidden_states, cos, sin, kv_cache=layer_cache, use_cache=True
                )  # [batch, seq, hidden]
                new_kv_caches.append(updated_cache)
            else:
                hidden_states = layer(hidden_states, cos, sin)  # [batch, seq, hidden]

        if paged_kv is not None:
            for sid in active_seq_ids:
                paged_kv.advance_seq(sid, seq_len)

        hidden_states = self.norm(hidden_states)  # [batch, seq, hidden]
        if use_cache:
            return hidden_states, new_kv_caches
        return hidden_states


class QwenForCausalLM(nn.Module):
    """Full Qwen2.5 causal language model returning logits over the vocabulary."""

    def __init__(self, config: QwenConfig) -> None:
        super().__init__()
        self.config = config
        self.model = QwenModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        paged_kv=None,
        seq_id: int = 0,
        seq_ids: list[int] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        # input_ids: [batch, seq]
        if paged_kv is not None:
            hidden_states = self.model(
                input_ids, paged_kv=paged_kv, seq_id=seq_id, seq_ids=seq_ids
            )
            return self.lm_head(hidden_states)  # [batch, seq, vocab]
        if use_cache:
            hidden_states, new_kv_caches = self.model(
                input_ids, kv_caches=kv_caches, use_cache=True
            )  # [batch, seq, hidden]
            logits = self.lm_head(hidden_states)  # [batch, seq, vocab]
            return logits, new_kv_caches
        hidden_states = self.model(input_ids)  # [batch, seq, hidden]
        logits = self.lm_head(hidden_states)  # [batch, seq, vocab]
        return logits

