"""Model configuration for Qwen2.5-0.5B-Instruct."""

from dataclasses import dataclass

from transformers import AutoConfig


@dataclass
class QwenConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


def from_hf_config(model_name_or_path: str) -> QwenConfig:
    """Read architecture hyperparameters from a Hugging Face config.json."""
    cfg = AutoConfig.from_pretrained(model_name_or_path)
    rope_theta = getattr(cfg, "rope_theta", None)
    if rope_theta is None:
        # Newer transformers versions store rope_theta inside rope_parameters.
        rope_params = getattr(cfg, "rope_parameters", None) or {}
        rope_theta = rope_params.get("rope_theta", 10000.0)
    return QwenConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        rms_norm_eps=cfg.rms_norm_eps,
        rope_theta=float(rope_theta),
        max_position_embeddings=cfg.max_position_embeddings,
        tie_word_embeddings=getattr(cfg, "tie_word_embeddings", True),
    )

