# Copyright 2026 Google LLC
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
"""Temporary dummy DeepSeek-V4.1 model interface for decoupled DSpark review.

Provides the shared helpers, delayed-mHC ``DeepseekV41DecoderLayer``, and
placeholder ``DeepseekV41Model`` / ``DeepseekV41ForCausalLM`` stubs so
``dspark.py`` can be reviewed independently before the full ``model.py`` lands
on ``main``. Replace this module with the full DeepSeek-V4.1 model assembly
once its sibling modules (attention, cache, metadata, MoE, CED, Engram) merge.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
import torch.nn as nn
from torch import Tensor
from vllm.config import ParallelConfig, VllmConfig
from vllm.distributed.parallel_state import get_pp_group
from vllm.model_executor.kernels.mhc.torch import (
    mhc_post_torch,
    mhc_pre_delayed_torch,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.model_loader.weight_utils import load_attention_sink
from vllm.models.deepseek_v41.nvidia import model as upstream

from .attention import DeepseekV41Attention

_MHC_POST_ALPHA: float = 2.0
_MHC_MIX_EXTRA_ROWS: int = 2
_MHC_SCALE_DIM: int = 3


def _param(shape: int | tuple[int, ...]) -> nn.Parameter:
    return nn.Parameter(torch.empty(shape, dtype=torch.float32), requires_grad=False)


def _extract_target_layer_ids(config: object) -> Sequence[int] | None:
    if isinstance(config, dict):
        return config.get("target_layer_ids")
    return getattr(config, "target_layer_ids", None)


def resolve_draft_target_layers(
    hf_config: object,
) -> tuple[tuple[int, ...], bool]:
    """Return ``(target_layer_ids, uses_one_based_aux_ids)`` from ``hf_config``.

    Same priority as ``spec_decode.utils.normalize_draft_config`` (which the
    DFlash/DSpark proposer uses to tag and concatenate the target aux states):
    an existing ``dflash_config.target_layer_ids`` wins, then 1-based
    ``eagle_aux_hidden_state_layer_ids``, then ``dspark_target_layer_ids`` /
    ``target_layer_ids``. Diverging here would feed ``main_proj`` the wrong
    aux layers without any shape error.
    """
    dflash_ids = _extract_target_layer_ids(getattr(hf_config, "dflash_config", None))
    if dflash_ids:
        return tuple(int(idx) for idx in dflash_ids), False
    eagle_aux_ids = getattr(hf_config, "eagle_aux_hidden_state_layer_ids", None)
    if eagle_aux_ids:
        resolved = tuple(int(idx) - 1 for idx in eagle_aux_ids)
        if any(idx < 0 for idx in resolved):
            raise ValueError(
                "eagle_aux_hidden_state_layer_ids must be 1-based layer indices "
                f"(>= 1), got {tuple(eagle_aux_ids)}."
            )
        return resolved, True
    raw_ids = getattr(hf_config, "dspark_target_layer_ids", None) or getattr(
        hf_config, "target_layer_ids", None
    )
    if raw_ids:
        return tuple(int(idx) for idx in raw_ids), False
    return (), False


def validate_draft_tp(vllm_config: VllmConfig) -> None:
    """Require ``draft_tensor_parallel_size`` to match ``tensor_parallel_size``."""
    spec_config = vllm_config.speculative_config
    if spec_config is None:
        return
    target_tp = vllm_config.parallel_config.tensor_parallel_size
    draft_tp = spec_config.draft_tensor_parallel_size
    if draft_tp not in (None, target_tp):
        raise NotImplementedError(
            "DeepSeek-V4.1 speculative decoding on TPU requires "
            f"draft_tensor_parallel_size to match tensor_parallel_size ({target_tp}), "
            f"got {draft_tp}."
        )


def collapse(hidden_states: Tensor, pre_mix: Tensor) -> Tensor:
    """Collapse ``[T, hc_mult, D]`` residual streams with ``[T, hc_mult]`` weights."""
    weighted = hidden_states.float() * pre_mix.float().unsqueeze(-1)
    return weighted.sum(dim=1).to(hidden_states.dtype)


def get_mhc_post_op() -> Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]:
    """Return the mHC post-recombination op (CPU torch fallback in dummy model)."""
    return mhc_post_torch


def mhc_post(
    layer_output: Tensor,
    residual: Tensor,
    post_mix: Tensor,
    res_mix: Tensor,
) -> Tensor:
    """Apply 4-stream mHC post-recombination to ``[T, hc_mult, D]``."""
    post_op = get_mhc_post_op()
    recombined = post_op(
        layer_output.bfloat16(),
        residual.bfloat16(),
        post_mix.float(),
        res_mix.float(),
    )
    return recombined.to(residual.dtype)


def finalize_mhc_broadcast_weights(
    layers: nn.ModuleList,
    start_layer: int,
    end_layer: int,
) -> None:
    """Precompute ``hc_attn_fn_broadcast`` (``[mix_rows, D]``) on ``layers[start]``."""
    if not get_pp_group().is_first_rank or start_layer >= end_layer:
        return
    layer = layers[start_layer]
    if not isinstance(layer, DeepseekV41DecoderLayer):
        return
    broadcast = (
        layer.hc_attn_fn.detach().view(-1, layer.hc_mult, layer.hidden_size).sum(dim=1)
    )
    if layer.hc_attn_fn_broadcast is None:
        layer.hc_attn_fn_broadcast = broadcast
    else:
        layer.hc_attn_fn_broadcast.copy_(broadcast)


class _DummyExperts(nn.Module):
    """Placeholder experts container exposing ``top_k`` metadata."""

    def __init__(self, top_k: int) -> None:
        super().__init__()
        self.top_k = top_k


class _DummyMoE(nn.Module):
    """Placeholder DeepSeek-V4.1 MoE block until full ``moe.py`` lands.

    Keeps the routing metadata ``populate_moe_parameters`` reads
    (``n_routed_experts``, ``experts.top_k``, ``use_native_mega_moe``) while
    ``forward`` is a single dense ``[T, D] -> [T, D]`` projection with no
    routing, so DSpark can run end to end on CPU and TPU.
    """

    def __init__(self, vllm_config: VllmConfig, prefix: str = "layers.0.ffn") -> None:
        super().__init__()
        hf_config = vllm_config.model_config.hf_config
        self.prefix = prefix
        self.use_native_mega_moe: bool = False
        n_routed_experts = int(hf_config.n_routed_experts)
        n_activated_experts = int(hf_config.num_experts_per_tok)
        if upstream.extract_layer_index(prefix) >= int(hf_config.num_hidden_layers):
            n_routed_experts = int(
                getattr(hf_config, "dspark_n_routed_experts", 0) or n_routed_experts
            )
            n_activated_experts = int(
                getattr(hf_config, "dspark_num_experts_per_tok", 0)
                or n_activated_experts
            )
        self.n_routed_experts: int = n_routed_experts
        self.experts: nn.Module = _DummyExperts(n_activated_experts)
        hidden_size = int(hf_config.hidden_size)
        # Dummy-only parameter name that never collides with checkpoint keys.
        self.dummy_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: Tensor,
        input_ids: Tensor | None = None,
    ) -> Tensor:
        del input_ids
        weight = self.dummy_proj.weight
        return self.dummy_proj(hidden_states.to(weight.dtype))


class DeepseekV41DecoderLayer(nn.Module):
    """Dummy DeepSeek-V4.1 decoder layer with delayed mHC for DSpark review."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        topk_indices_buffer: Tensor | None = None,
        candidate_block_buffer: Tensor | None = None,
        engram_layout: upstream.EngramLayout | None = None,
    ) -> None:
        super().__init__()
        if engram_layout is not None:
            raise NotImplementedError(
                "Dummy DeepseekV41DecoderLayer does not wire Engram; replace "
                "model.py with the full implementation before serving."
            )
        hf_config = vllm_config.model_config.hf_config
        self.prefix = prefix
        self.hidden_size: int = hf_config.hidden_size
        self.rms_norm_eps: float = hf_config.rms_norm_eps

        self.attn = DeepseekV41Attention(
            vllm_config,
            f"{prefix}.attn",
            topk_indices_buffer,
            None,
            candidate_block_buffer,
        )
        # pyrefly: ignore[missing-attribute]
        self.attn.attn_sink.weight_loader = load_attention_sink
        self.ffn = _DummyMoE(vllm_config, prefix=f"{prefix}.ffn")
        self.attn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.ffn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)

        self.hc_mult: int = hf_config.hc_mult
        self.hc_eps: float = hf_config.hc_eps
        self.hc_sinkhorn_iters: int = hf_config.hc_sinkhorn_iters
        self.hc_post_alpha: float = _MHC_POST_ALPHA
        mix_rows = (_MHC_MIX_EXTRA_ROWS + self.hc_mult) * self.hc_mult
        mix_cols = self.hc_mult * self.hidden_size
        self.hc_attn_fn = _param((mix_rows, mix_cols))
        self.hc_ffn_fn = _param((mix_rows, mix_cols))
        self.hc_attn_base = _param(mix_rows)
        self.hc_ffn_base = _param(mix_rows)
        self.hc_attn_scale = _param(_MHC_SCALE_DIM)
        self.hc_ffn_scale = _param(_MHC_SCALE_DIM)
        self.hc_attn_fn_broadcast: Tensor | None
        self.register_buffer("hc_attn_fn_broadcast", None, persistent=False)

    def _mhc_pre(
        self,
        residual: Tensor,
        fn_weight: Tensor,
        *,
        is_ffn: bool,
        prev_pre_mix: Tensor | None = None,
        prev_x: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        scale = (self.hc_ffn_scale if is_ffn else self.hc_attn_scale).float()
        base = (self.hc_ffn_base if is_ffn else self.hc_attn_base).float()
        norm = self.ffn_norm if is_ffn else self.attn_norm
        post_mix, res_mix, raw_input, next_pre_mix = mhc_pre_delayed_torch(
            residual,
            fn_weight.float(),
            scale,
            base,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.hc_sinkhorn_iters,
            prev_pre_mix,
            prev_x,
        )
        return post_mix, res_mix, norm(raw_input), next_pre_mix

    def forward(
        self,
        hidden_states: Tensor,
        positions: Tensor,
        input_ids: Tensor | None = None,
        pre_mix: Tensor | None = None,
        post_mix: Tensor | None = None,
        res_mix: Tensor | None = None,
        residual: Tensor | None = None,
        engram_hashes: Tensor | None = None,
        engram_mask: Tensor | None = None,
        capture_previous_aux: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        """Run deferred mHC post, attention, and MoE sublayers."""
        del engram_hashes, engram_mask
        if capture_previous_aux:
            raise NotImplementedError(
                "Dummy DeepseekV41DecoderLayer does not capture auxiliary "
                "backbone hidden states; replace model.py with the full "
                "implementation before serving."
            )
        if residual is None:
            is_2d_entry = hidden_states.dim() == 2
            res_state = (
                hidden_states.unsqueeze(1).expand(-1, self.hc_mult, -1).contiguous()
                if is_2d_entry
                else hidden_states
            )
        else:
            assert post_mix is not None and res_mix is not None
            res_state = mhc_post(hidden_states, residual, post_mix, res_mix)
            is_2d_entry = False

        if is_2d_entry and self.hc_attn_fn_broadcast is not None:
            attn_fn = self.hc_attn_fn_broadcast
            prev_x: Tensor | None = hidden_states
            attn_pre_in: Tensor | None = None
        else:
            attn_fn = self.hc_attn_fn
            prev_x = None
            attn_pre_in = None if is_2d_entry else pre_mix

        post_mix, res_mix, attn_in, attn_pre = self._mhc_pre(
            res_state,
            attn_fn,
            is_ffn=False,
            prev_pre_mix=attn_pre_in,
            prev_x=prev_x,
        )
        attn_out = self.attn(positions, attn_in, None)
        res_state = mhc_post(attn_out, res_state, post_mix, res_mix)
        post_mix, res_mix, ffn_in, ffn_pre = self._mhc_pre(
            res_state,
            self.hc_ffn_fn,
            is_ffn=True,
            prev_pre_mix=attn_pre,
        )
        ffn_out = self.ffn(ffn_in, input_ids)
        return ffn_out, res_state, post_mix, res_mix, ffn_pre, None


def populate_moe_parameters(
    owner: upstream.DeepseekV4MixtureOfExperts,
    layers: nn.ModuleList,
    parallel_config: ParallelConfig,
    hf_config: object,
) -> None:
    """Populate ``MixtureOfExperts`` metadata from ``DeepseekV41DecoderLayer``."""
    moe_mlp_layers = [
        layer.ffn for layer in layers if isinstance(layer, DeepseekV41DecoderLayer)
    ]
    num_routed = (
        moe_mlp_layers[0].n_routed_experts
        if moe_mlp_layers
        else int(getattr(hf_config, "n_routed_experts", 0) or 0)
    )
    ep_world = parallel_config.data_parallel_size * parallel_config.tensor_parallel_size
    ep_divisor = ep_world if parallel_config.enable_expert_parallel else 1

    owner.num_expert_groups = int(getattr(hf_config, "n_group", 1) or 1)
    owner.num_redundant_experts = 0
    owner.num_routed_experts = num_routed
    owner.num_logical_experts = num_routed
    owner.num_physical_experts = num_routed
    owner.num_local_physical_experts = num_routed // max(1, ep_divisor)
    owner.num_shared_experts = int(getattr(hf_config, "n_shared_experts", 0) or 0)
    # pyrefly: ignore[bad-assignment]
    owner.moe_mlp_layers = moe_mlp_layers
    # pyrefly: ignore[bad-assignment]
    owner.moe_layers = [moe.experts for moe in moe_mlp_layers]
    owner.num_moe_layers = len(owner.moe_layers)


class DeepseekV41Model(nn.Module):
    """Temporary placeholder DeepSeek-V4.1 backbone for decoupled DSpark review."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.config = vllm_config.model_config.hf_config
        self.prefix = prefix
        self.embed_tokens: nn.Module | None = None
        self.layers = nn.ModuleList()
        self.aux_hidden_state_layers: tuple[int, ...] = ()

    def get_input_embeddings(self, input_ids: Tensor) -> Tensor:
        del input_ids
        raise NotImplementedError(
            "Placeholder DeepseekV41Model; replace dummy model.py with the "
            "full DeepSeek-V4.1 backbone before serving."
        )

    def embed_input_ids(self, input_ids: Tensor) -> Tensor:
        return self.get_input_embeddings(input_ids)

    def forward(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        intermediate_tensors: object = None,
        inputs_embeds: Tensor | None = None,
        lookback_token_ids: Tensor | None = None,
        decode_step: object = None,
    ) -> Tensor:
        del input_ids, positions, intermediate_tensors
        del inputs_embeds, lookback_token_ids, decode_step
        raise NotImplementedError(
            "Placeholder DeepseekV41Model; replace dummy model.py with the "
            "full DeepSeek-V4.1 backbone before serving."
        )


class DeepseekV41ForCausalLM(nn.Module):
    """Temporary placeholder DeepSeek-V4.1 causal LM for decoupled DSpark review."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        validate_draft_tp(vllm_config)
        self.config = vllm_config.model_config.hf_config
        self.model = DeepseekV41Model(
            vllm_config=vllm_config,
            prefix=f"{prefix}.model" if prefix else "model",
        )
        self.lm_head: nn.Module | None = None
        self.aux_hidden_state_layers: tuple[int, ...] = ()

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.aux_hidden_state_layers = layers
        self.model.aux_hidden_state_layers = layers

    def get_input_embeddings(self, input_ids: Tensor) -> Tensor:
        return self.model.get_input_embeddings(input_ids)

    def embed_input_ids(self, input_ids: Tensor) -> Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        intermediate_tensors: object = None,
        inputs_embeds: Tensor | None = None,
        lookback_token_ids: Tensor | None = None,
    ) -> Tensor:
        del input_ids, positions, intermediate_tensors
        del inputs_embeds, lookback_token_ids
        raise NotImplementedError(
            "Placeholder DeepseekV41ForCausalLM; replace dummy model.py with "
            "the full DeepSeek-V4.1 model before serving."
        )


__all__ = [
    "DeepseekV41DecoderLayer",
    "DeepseekV41ForCausalLM",
    "DeepseekV41Model",
    "collapse",
    "finalize_mhc_broadcast_weights",
    "get_mhc_post_op",
    "mhc_post",
    "populate_moe_parameters",
    "resolve_draft_target_layers",
    "validate_draft_tp",
]
