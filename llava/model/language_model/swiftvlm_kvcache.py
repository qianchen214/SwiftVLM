# coding=utf-8
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# LlamaModel.forward is adapted from Transformers v4.37.2.
# Modified for SwiftVLM to implement cross-layer visual token bypass.

import math
import os
from dataclasses import dataclass
from typing import ClassVar, List, Optional, Tuple, Union

import torch
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama import LlamaConfig
from transformers.models.llama.modeling_llama import (
    Cache,
    DynamicCache,
    LlamaModel,
    _prepare_4d_causal_attention_mask,
    _prepare_4d_causal_attention_mask_for_sdpa,
    repeat_kv,
    rotate_half,
)

from .swiftvlm_rope import ensure_rope_cache, patch_rotary_embeddings


@dataclass
class SwiftVLMConfig:
    RATIO_NAMING: ClassVar[str] = "r1_dominant_r2_contextual_r3_middle_r4_final"

    # Defaults to avg_192, the same as the corresponding budget in configs/paper_settings.yaml.
    r1: float = 0.303
    r2: float = 0.303
    r3: float = 0.476
    r4: float = 0.061
    layers: Tuple[int, int, int] = (3, 11, 15)
    image_start: int = 35
    num_vision_tokens: int = 576

    def __post_init__(self):
        self.layers = tuple(int(x) for x in self.layers)
        for name in ("r1", "r2", "r3", "r4"):
            v = float(getattr(self, name))
            setattr(self, name, v)
            if not 0.0 < v <= 1.0:
                raise ValueError(f"SwiftVLMConfig.{name} must be in (0, 1], got {v}")
        if self.r1 >= 1.0:
            raise ValueError("SwiftVLMConfig.r1 must be < 1 (at least one token has to be merged).")
        if int(self.r2 * self.num_vision_tokens) < 1:
            raise ValueError(
                f"SwiftVLMConfig.r2 must give at least one contextual token: "
                f"int(r2 * {self.num_vision_tokens}) = 0 for r2={self.r2}, need r2 >= 1/{self.num_vision_tokens}."
            )
        if len(self.layers) != 3:
            raise ValueError(f"SwiftVLMConfig.layers must be (L1, L2, L3), got {self.layers}")
        l1, l2, l3 = self.layers
        if not (1 <= l1 and l1 + 1 < l2 < l3):
            raise ValueError(f"SwiftVLMConfig.layers must satisfy 1 <= L1, L1 + 1 < L2 < L3, got {self.layers}")

    def validate_num_layers(self, num_layers: int) -> None:
        if self.layers[2] > num_layers - 1:
            raise ValueError(f"L3={self.layers[2]} requires at least {self.layers[2] + 1} decoder layers, model has {num_layers}.")

    @property
    def image_end(self) -> int:
        return self.image_start + self.num_vision_tokens

    @classmethod
    def from_env(cls, **overrides) -> "SwiftVLMConfig":
        """Build the config from environment variables; the ratios mean the same as in the CLI / YAML.

        ``R1``/``R2``/``R3``/``R4`` are the dominant / contextual / middle-stage / final-stage ratios,
        falling back to ``OURS_R1``/``OURS_R2``/``OURS_R3``/``OURS_R4`` in the same order.
        Old environment variables must be migrated as old R4 -> new R2, old R2 -> new R3, old R3 -> new R4
        (the same for the OURS_ prefix). ``L1``/``L2``/``L3`` are unchanged. Non-None keyword arguments take
        precedence; unspecified values use the class default avg_192.
        """

        def _f(*keys):
            for k in keys:
                v = os.getenv(k)
                if v is not None and str(v).strip() != "":
                    return float(v)
            return None

        def _i(key):
            v = os.getenv(key)
            return int(v) if v is not None and str(v).strip() != "" else None

        kwargs = {}
        for name, keys in (("r1", ("R1", "OURS_R1")), ("r2", ("R2", "OURS_R2")), ("r3", ("R3", "OURS_R3")), ("r4", ("R4", "OURS_R4"))):
            v = _f(*keys)
            if v is not None:
                kwargs[name] = v
        layer_env = [_i("L1"), _i("L2"), _i("L3")]
        if any(v is not None for v in layer_env):
            default = cls.layers
            kwargs["layers"] = tuple(v if v is not None else d for v, d in zip(layer_env, default))
        kwargs.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**kwargs)


def _slice_attn_mask(attn_mask_full: torch.Tensor, idx: torch.Tensor):
    """attn_mask_full: (B,1,L,L) or (B,L); idx: (S,) selected token indices."""
    if attn_mask_full is None:
        return None
    if attn_mask_full.dim() == 4:
        m = attn_mask_full.index_select(2, idx)
        m = m.index_select(3, idx)
        return m
    elif attn_mask_full.dim() == 2:
        return attn_mask_full.index_select(1, idx)
    else:
        raise ValueError(f"Unsupported attention_mask dim = {attn_mask_full.dim()}")


def _scatter_hidden(full_h: torch.Tensor, idx: torch.Tensor, part_h: torch.Tensor):
    # full_h: (B,L,D), part_h: (B,S,D)
    full_h.index_copy_(1, idx, part_h)


class SwiftLlamaModel(LlamaModel):
    """LlamaModel whose prefill stage applies SwiftVLM visual token pruning/merging."""

    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        self.last_attention = None
        # Visual tokens (relative index 0..575) kept at layer L2; exposed for analysis.
        self.layer11_keep_idx = None
        self.swiftvlm_config = SwiftVLMConfig()
        self.swiftvlm_config.validate_num_layers(config.num_hidden_layers)
        patch_rotary_embeddings(self.layers)

    def set_swiftvlm_config(self, cfg: SwiftVLMConfig) -> None:
        cfg.validate_num_layers(len(self.layers))
        self.swiftvlm_config = cfg

    def restore_tokens_with_delta(
        self,
        hs_before_merge,   # hidden states before merging (input of layer L1+1)
        hs_merged,         # (num_merged, D) merged tokens at layer L2
        merged_hidden,     # (num_merged, D) merged tokens when they were created
        merge_map,         # Dict[int, List[int]]: anchor position -> member positions
        alpha=1.0,         # residual scaling factor
    ):
        """Return hs_restored: (L, D) where every member receives the delta of its cluster."""
        hs_restored = hs_before_merge.clone()
        count = 0
        for merged_idx, member_idxs in merge_map.items():
            cluster_mean = merged_hidden[count]
            delta = hs_merged[count] - cluster_mean
            hs_restored[member_idxs] += alpha * delta
            count += 1
        return hs_restored

    def find_corres_dix(
        self,
        position_ids: torch.Tensor,
        anchor_pos: torch.Tensor,
    ):
        """Map original positions ``anchor_pos`` to their index in the current (pruned) sequence."""
        pos_ids = position_ids[0].clone()
        pos2idx = {int(p.item()): i for i, p in enumerate(pos_ids)}
        anchor_seq_idx = torch.tensor(
            [pos2idx[int(p.item())] for p in anchor_pos],
            device=position_ids.device,
            dtype=torch.long,
        )
        return anchor_seq_idx

    def _last_text_attention(
        self,
        decoder_layer,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: torch.LongTensor,
        past_key_value: Optional[Cache] = None,
    ) -> torch.Tensor:
        """Compute attention for the last text query only; returns (B, heads, 1, kv_len) without writing the KV cache."""
        attn = decoder_layer.self_attn
        hidden_states = decoder_layer.input_layernorm(hidden_states)
        batch_size, seq_length, _ = hidden_states.shape
        last_hidden = hidden_states[:, -1:, :]

        # Same projections as eager scoring; only Q is reduced to the last token, K keeps all visible tokens.
        if attn.config.pretraining_tp > 1:
            tp = attn.config.pretraining_tp
            query_slices = attn.q_proj.weight.split((attn.num_heads * attn.head_dim) // tp, dim=0)
            key_slices = attn.k_proj.weight.split((attn.num_key_value_heads * attn.head_dim) // tp, dim=0)
            query_states = torch.cat([torch.nn.functional.linear(last_hidden, w) for w in query_slices], dim=-1)
            key_states = torch.cat([torch.nn.functional.linear(hidden_states, w) for w in key_slices], dim=-1)
        else:
            query_states = attn.q_proj(last_hidden)
            key_states = attn.k_proj(hidden_states)

        query_states = query_states.view(batch_size, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
        key_states = key_states.view(batch_size, seq_length, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        past_length = 0 if past_key_value is None else past_key_value.get_usable_length(seq_length, attn.layer_idx)
        cos, sin = attn.rotary_emb(key_states, seq_len=seq_length + past_length)
        cos = cos[position_ids].unsqueeze(1)
        sin = sin[position_ids].unsqueeze(1)
        query_states = query_states * cos[:, :, -1:, :] + rotate_half(query_states) * sin[:, :, -1:, :]
        key_states = key_states * cos + rotate_half(key_states) * sin

        # The cache of this layer is empty in a normal new image-text prefill; if a DynamicCache exists,
        # its keys are only read and concatenated.
        if past_length:
            key_states = torch.cat([past_key_value[attn.layer_idx][0], key_states], dim=-2)
        key_states = repeat_kv(key_states, attn.num_key_value_groups)
        attention = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(attn.head_dim)
        if attention_mask is not None:
            attention = attention + attention_mask[:, :, -1:, :]
        # fp32 softmax over all visible keys, then cast back to the original dtype; the caller averages over heads.
        attention = torch.nn.functional.softmax(attention, dim=-1, dtype=torch.float32).to(query_states.dtype)
        return torch.nn.functional.dropout(attention, p=attn.attention_dropout, training=attn.training)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # retrieve input_ids and inputs_embeds
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape[:2]
        elif inputs_embeds is not None:
            batch_size, seq_length = inputs_embeds.shape[:2]
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training:
            if use_cache:
                print(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

        past_key_values_length = 0
        if use_cache:
            use_legacy_cache = not isinstance(past_key_values, Cache)
            if use_legacy_cache:
                past_key_values = DynamicCache.from_legacy_cache(past_key_values)
            past_key_values_length = past_key_values.get_usable_length(seq_length)

        if position_ids is None:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            position_ids = torch.arange(
                past_key_values_length, seq_length + past_key_values_length, dtype=torch.long, device=device
            )
            position_ids = position_ids.unsqueeze(0)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if not self._use_sdpa:
            # Decoding relies on SDPA ignoring the (un-pruned) 2D padding mask when q_len == 1.
            raise RuntimeError("SwiftVLM requires attn_implementation='sdpa'.")

        # Retained tokens keep their original position ids (see swiftvlm_rope.py).
        ensure_rope_cache(self.layers, position_ids, inputs_embeds.dtype)

        if self._use_flash_attention_2:
            # 2d mask is passed through the layers
            attention_mask = attention_mask if (attention_mask is not None and 0 in attention_mask) else None
        elif self._use_sdpa and not output_attentions and seq_length == 1:
            # output_attentions=True can not be supported when using SDPA, and we fall back on
            # the manual implementation that requires a 4D causal mask in all cases.
            attention_mask = _prepare_4d_causal_attention_mask_for_sdpa(
                attention_mask,
                (batch_size, seq_length),
                inputs_embeds,
                past_key_values_length,
            )
        else:
            # 4d mask is passed through the layers (prefill always uses the 4D mask so it can be sliced)
            attention_mask = _prepare_4d_causal_attention_mask(
                attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
            )

        hidden_states = inputs_embeds

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None

        cfg = self.swiftvlm_config

        # visual token span [img_start, img_end)
        img_start, img_end = cfg.image_start, cfg.image_end

        num_vis_tokens = max(0, img_end - img_start)
        top_4_10_ratio = cfg.r1
        top_11_15_ratio = cfg.r3
        top_16_32_ratio = cfg.r4

        vis_tok_num = cfg.num_vision_tokens
        contextual_num = int(cfg.r2 * vis_tok_num)

        # 0-indexed layer ids
        stage_1_end = cfg.layers[0] - 1
        all_open_layer11 = cfg.layers[1] - 1
        select_layer15 = cfg.layers[2] - 1

        hidden_states_full = hidden_states                  # (B, L, D)
        attention_mask_full = attention_mask                # (B,1,L,L) additive mask
        position_ids_full = position_ids                    # (B, L) original position ids

        device = hidden_states_full.device

        layer4_10_vis = None
        dominant_idx = None
        mask_main = None

        all_len = hidden_states_full.shape[1]
        vis_s, vis_e = img_start, min(img_end, all_len)
        text_len = all_len - img_end

        full_idx = torch.arange(0, all_len, device=device)
        active_indices = full_idx
        merged_hidden = []
        merged_pos_ids = []
        merge_map = {}

        for decoder_layer in self.layers:
            layer_idx = decoder_layer.self_attn.layer_idx

            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    attention_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                )

            elif seq_length > 1:
                # =========================
                # prefill (seq_length > 1)
                # =========================

                # layer L1: only recompute the scores of the last text query; the layer itself still runs SDPA.
                if layer_idx == stage_1_end and num_vis_tokens > 0 and attention_mask_full is not None:
                    if vis_e > vis_s:
                        self.last_attention = self._last_text_attention(
                            decoder_layer, hidden_states, attention_mask, position_ids, past_key_values
                        )

                # layer L1+1: keep dominant tokens, merge the rest into contextual tokens
                elif layer_idx == stage_1_end + 1:
                    hs_main_new = main_out[0]
                    # NOTE: writes the output of layer L1 into `inputs_embeds` in place, it is read back at layer L2 as the pre-merge hidden states.
                    _scatter_hidden(hidden_states_full, active_indices, hs_main_new)
                    image_attention_score = self.last_attention.mean(dim=1)[0, -1, vis_s:vis_e]  # (vis_len,)

                    vis_len = image_attention_score.shape[0]

                    top_firstk = max(1, int(vis_len * top_4_10_ratio))
                    top_firstk = min(top_firstk, vis_len)

                    top_idx_first = image_attention_score.topk(top_firstk, dim=-1).indices
                    layer4_10_vis = (top_idx_first + vis_s).to(hidden_states.device)

                    all_vis_idx = torch.arange(vis_s, vis_e, device=hidden_states.device)

                    dominant_idx = layer4_10_vis.clone()
                    dominant_mask = torch.zeros_like(all_vis_idx, dtype=torch.bool)
                    dominant_mask[(dominant_idx - vis_s)] = True

                    remain_vis_idx = all_vis_idx[~dominant_mask]
                    remain_hidden = hidden_states[:, remain_vis_idx, :]   # (1, R, D)
                    remain_hidden_norm = remain_hidden / remain_hidden.norm(dim=-1, keepdim=True)
                    num_contextual = contextual_num
                    step = max(1, remain_hidden.shape[1] // num_contextual)
                    anchor_local_idx = torch.arange(0, remain_hidden.shape[1], step)[:num_contextual]

                    anchor_global_idx = remain_vis_idx[anchor_local_idx]
                    anchor_hidden = remain_hidden_norm[:, anchor_local_idx, :]
                    similarity = torch.matmul(
                        remain_hidden_norm,
                        anchor_hidden.transpose(1, 2)
                    )  # (1, R, K)

                    assign = similarity.argmax(dim=-1)  # (1, R)
                    # each anchor always belongs to its own group, so similarity ties cannot create empty groups.
                    assign[:, anchor_local_idx] = torch.arange(
                        anchor_local_idx.numel(), device=assign.device, dtype=assign.dtype
                    )

                    for i, anchor_idx in enumerate(anchor_local_idx):
                        member_mask = (assign[0] == i)
                        member_global_idx = remain_vis_idx[member_mask]

                        # merged hidden = mean of the cluster
                        merged_h = hidden_states[:, member_global_idx, :].mean(dim=1)
                        merged_hidden.append(merged_h)

                        # position id: inherited from the anchor token
                        merged_pos_ids.append(position_ids[:, anchor_global_idx[i]])

                        # merge relation (used to restore tokens at layer L2)
                        merge_map[int(anchor_global_idx[i])] = member_global_idx.tolist()

                    # dominant
                    dominant_hidden = hidden_states[:, dominant_idx, :]
                    dominant_pos = position_ids[:, dominant_idx]

                    # contextual
                    merged_hidden = torch.stack(merged_hidden, dim=1)
                    merged_pos = torch.stack(merged_pos_ids, dim=1)

                    # new visual tokens, sorted by original position
                    new_vis_hidden = torch.cat([dominant_hidden, merged_hidden], dim=1)
                    new_vis_pos = torch.cat([dominant_pos, merged_pos], dim=1)

                    sort_idx = torch.argsort(new_vis_pos[0], dim=0)

                    new_vis_hidden = new_vis_hidden[:, sort_idx, :]
                    new_vis_pos = new_vis_pos[:, sort_idx]

                    # replace the visual span
                    hidden_states = torch.cat(
                        [hidden_states[:, :vis_s, :],
                         new_vis_hidden,
                         hidden_states[:, vis_e:, :]],
                        dim=1
                    )

                    position_ids = torch.cat(
                        [position_ids[:, :vis_s],
                         new_vis_pos,
                         position_ids[:, vis_e:]],
                        dim=1
                    )
                    active_indices = torch.cat([
                        torch.arange(0, vis_s, device=device),
                        new_vis_pos[0],
                        torch.arange(vis_e, all_len, device=device),
                    ]).sort().values

                # layer L2: restore all visual tokens, score them again and keep tokens by r3.
                elif layer_idx == all_open_layer11:
                    hs_before_merge = hidden_states_full.squeeze(0)
                    anchor_pos = torch.tensor(
                        list(merge_map.keys()),
                        device=position_ids.device,
                        dtype=position_ids.dtype
                    )
                    anchor_seq_idx = self.find_corres_dix(position_ids, anchor_pos)

                    hs_merged = hidden_states[0, anchor_seq_idx, :].clone()

                    hs_restored_vis = self.restore_tokens_with_delta(
                        hs_before_merge=hs_before_merge,
                        hs_merged=hs_merged,
                        merged_hidden=merged_hidden[0],
                        merge_map=merge_map,
                        alpha=1
                    )
                    dominant_seq_idx = self.find_corres_dix(position_ids, dominant_idx)
                    hs_restored_vis[dominant_idx] = hidden_states[0, dominant_seq_idx, :].clone()
                    hidden_states = torch.cat(
                        [
                            hidden_states[:, :vis_s, :],
                            hs_restored_vis[vis_s:vis_e].unsqueeze(0),
                            hidden_states[:, -text_len:, :]
                        ],
                        dim=1
                    )
                    active_indices = full_idx
                    position_ids = position_ids_full
                    mask_main = _slice_attn_mask(attention_mask_full, active_indices)
                    # after full restoration, score first, then select the tokens that go through layer L2.
                    self.last_attention = self._last_text_attention(
                        decoder_layer, hidden_states, mask_main, position_ids, past_key_values
                    )
                    att = self.last_attention.mean(dim=1)[0, -1, vis_s:vis_e]  # (vis_len,)

                    top_k = max(1, min(int(vis_tok_num * top_11_15_ratio), vis_len))
                    top_idx_rel = att.topk(top_k, dim=-1).indices
                    vis_idx = active_indices[vis_s:vis_e]
                    keep_vis = vis_idx[top_idx_rel].to(device)
                    self.layer11_keep_idx = (keep_vis - vis_s).sort().values.detach().cpu()
                    active_indices = torch.cat([
                        torch.arange(0, vis_s, device=device),
                        keep_vis,
                        torch.arange(vis_e, all_len, device=device),
                    ]).sort().values
                    hidden_states = hidden_states.index_select(1, active_indices)
                    position_ids = position_ids.index_select(1, active_indices)

                # layer L3: only recompute the scores of the last text query; the selection at L3+1 is unchanged.
                elif layer_idx == select_layer15:
                    self.last_attention = self._last_text_attention(
                        decoder_layer, hidden_states, mask_main, position_ids, past_key_values
                    )

                # layer L3+1: keep tokens by r4.
                elif layer_idx == select_layer15 + 1:
                    cur_vis_e = hidden_states.shape[1] - text_len
                    image_attention_score = self.last_attention.mean(dim=1)[0, -1, vis_s:cur_vis_e]  # (vis_len,)

                    vis_len = image_attention_score.shape[0]

                    top_k = max(1, min(int(vis_tok_num * top_16_32_ratio), vis_len))
                    top_idx_rel = image_attention_score.topk(top_k, dim=-1).indices
                    top_idx_rel = top_idx_rel.sort().values
                    vis_idx = active_indices[vis_s:cur_vis_e]
                    keep_vis = vis_idx[top_idx_rel].to(device)
                    active_indices = torch.cat([
                        torch.arange(0, vis_s, device=device),
                        keep_vis,
                        torch.arange(vis_e, all_len, device=device),
                    ]).sort().values
                    hidden_states = torch.cat([
                        hidden_states[:, :vis_s, :],
                        hidden_states[:, vis_s:cur_vis_e, :].index_select(1, top_idx_rel),
                        hidden_states[:, cur_vis_e:, :]
                    ], dim=1)
                    position_ids = torch.cat([
                        position_ids[:, :vis_s],
                        position_ids[:, vis_s:cur_vis_e].index_select(1, top_idx_rel),
                        position_ids[:, cur_vis_e:]
                    ], dim=1)

                mask_main = _slice_attn_mask(attention_mask_full, active_indices)

                main_out = decoder_layer(
                    hidden_states,
                    attention_mask=mask_main,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                )

                layer_outputs = main_out

            else:
                # decoding: standard path
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache = layer_outputs[2 if output_attentions else 1]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = None
        if use_cache:
            next_cache = next_decoder_cache.to_legacy_cache() if use_legacy_cache else next_decoder_cache

        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )
