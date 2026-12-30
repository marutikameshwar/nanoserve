"""Load Hugging Face Qwen2.5 weights into NanoServe's QwenForCausalLM."""

import torch

from nanoserve.model import QwenForCausalLM


def load_hf_weights(
    model: QwenForCausalLM,
    hf_state_dict: dict[str, torch.Tensor],
) -> None:
    """Copy a Hugging Face Qwen2ForCausalLM state dict into `model` strictly."""
    state = dict(hf_state_dict)

    # When embeddings are tied, HF checkpoints may omit lm_head.weight or share it.
    if model.config.tie_word_embeddings and "lm_head.weight" not in state:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]

    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Weight mismatch loading HF state dict: "
            f"missing={missing}, unexpected={unexpected}"
        )

    # Ensure weight tying remains intact after load_state_dict copies data.
    if model.config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight

