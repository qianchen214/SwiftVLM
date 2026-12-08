"""RoPE adapter for SwiftVLM and the layer-selection probe: after pruning, position encodings are still read at the original positions.

Both models keep the *original* position ids of the retained tokens after visual
tokens are pruned/merged. In transformers 4.37 the attention layers call
``self.rotary_emb(value_states, seq_len=kv_seq_len)``, which returns
``cos/sin[:kv_seq_len]``; after pruning ``kv_seq_len < max(position_ids) + 1`` and
the subsequent ``cos[position_ids]`` lookup goes out of range.

The research code fixed this by editing ``transformers/models/llama/modeling_llama.py``
(3 call sites: ``seq_len=kv_seq_len`` -> ``seq_len=position_ids.max().item() + 1``).
This module reproduces that change without touching site-packages:

* the RoPE adapter returns the full cos/sin cache, which ``apply_rotary_pos_emb`` indexes with
  ``position_ids``; returning a larger range does not change the values at any position;
* :func:`ensure_rope_cache` grows the cache to ``position_ids.max() + 1`` before the
  decoder layers run, which has the same effect as the ``seq_len`` change in the research code.
"""

import types

import torch
from transformers.models.llama.modeling_llama import (
    LlamaDynamicNTKScalingRotaryEmbedding,
    LlamaRotaryEmbedding,
)


def _full_cache_forward(self, x, seq_len=None):
    # Same as LlamaRotaryEmbedding.forward, but returns the whole cache instead of [:seq_len].
    if seq_len is not None and seq_len > self.max_seq_len_cached:
        self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)
    return (
        self.cos_cached.to(dtype=x.dtype),
        self.sin_cached.to(dtype=x.dtype),
    )


def patch_rotary_embeddings(layers) -> None:
    """Set up the RoPE adapter for every layer in ``layers``; repeated calls do not set it up twice."""
    for layer in layers:
        rotary = layer.self_attn.rotary_emb
        if getattr(rotary, "_swiftvlm_patched", False):
            continue
        if isinstance(rotary, LlamaDynamicNTKScalingRotaryEmbedding) or not isinstance(rotary, LlamaRotaryEmbedding):
            raise NotImplementedError(
                f"SwiftVLM only supports default/linear RoPE, got {type(rotary).__name__}."
            )
        rotary.forward = types.MethodType(_full_cache_forward, rotary)
        rotary._swiftvlm_patched = True


def ensure_rope_cache(layers, position_ids: torch.Tensor, dtype: torch.dtype) -> None:
    """Grow each layer's cos/sin cache to cover ``position_ids.max() + 1``."""
    needed = int(position_ids.max().item()) + 1
    for layer in layers:
        rotary = layer.self_attn.rotary_emb
        if needed > rotary.max_seq_len_cached:
            rotary._set_cos_sin_cache(seq_len=needed, device=position_ids.device, dtype=dtype)
