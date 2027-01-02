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
"""DeepSeek-V4.1 model assembly with two-stage CED replay and delayed mHC on TPU."""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import islice
from typing import cast

import torch
import torch.nn as nn
from torch import Tensor
from vllm.compilation.backends import set_model_tag
from vllm.compilation.decorators import support_torch_compile
from vllm.config import ParallelConfig, VllmConfig
from vllm.distributed import get_engram_dp_size
from vllm.distributed.parallel_state import get_dp_group, get_pp_group
from vllm.forward_context import DPMetadata, ForwardContext, override_forward_context
from vllm.model_executor.kernels.mhc.torch import mhc_pre_delayed_torch
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.model_loader.weight_utils import load_attention_sink
from vllm.models.deepseek_v41.nvidia import model as upstream
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v41.mhc_op import (
    get_mhc_post_op,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import (
    HostScheduleModel,
    TokenLookbackModel,
    synchronize_tensors,
)

from . import ced as ced_mod
from .attention import DeepseekV41Attention
from .engram import Engram, NgramHashState
from .metadata import active_cache, block_table, cache_slots
from .moe import DeepseekV41MoE

logger = init_logger(__name__)

_MHC_POST_ALPHA: float = 2.0
_MHC_MIX_EXTRA_ROWS: int = 2
_MHC_SCALE_DIM: int = 3
_LOOKBACK_PAD_TOKEN_ID: int = -1
_SUPPORTED_SPEC_METHODS: tuple[str, ...] = ("dspark", "ngram", "suffix")

type BackboneOutput = Tensor | tuple[Tensor, list[Tensor]]
type EncoderStageOutput = tuple[Tensor, Tensor, list[Tensor]]


class _EngramScope(StrEnum):
    """Layer range prepared before entering a compiled stage."""

    FULL = "full"
    ENCODER = "encoder"


@dataclass(frozen=True, kw_only=True)
class _DecoderReplayInputs:
    """Narrowed inputs and forward context prepared for the CED decoder stage."""

    ctx: ForwardContext
    input_ids: Tensor | None
    positions: Tensor
    hidden: Tensor
    pre_mix: Tensor
    inverse_rows: Tensor | None
    kept_tokens: int
    padded_tokens: int


def _param(shape: int | tuple[int, ...]) -> nn.Parameter:
    return nn.Parameter(torch.empty(shape, dtype=torch.float32), requires_grad=False)


def _dflash_target_layer_ids(config: object) -> Sequence[int] | None:
    if isinstance(config, dict):
        return config.get("target_layer_ids")
    return getattr(config, "target_layer_ids", None)


def resolve_draft_target_layers(
    hf_config: object,
) -> tuple[tuple[int, ...], bool]:
    """Return ``(target_layer_ids, uses_one_based_aux_ids)`` from ``hf_config``."""
    eagle_aux_ids = getattr(hf_config, "eagle_aux_hidden_state_layer_ids", None)
    if eagle_aux_ids:
        resolved = tuple(int(idx) - 1 for idx in eagle_aux_ids)
        if any(idx < 0 for idx in resolved):
            raise ValueError(
                "eagle_aux_hidden_state_layer_ids must be 1-based layer indices "
                f"(>= 1), got {tuple(eagle_aux_ids)}."
            )
        return resolved, True
    dflash_ids = _dflash_target_layer_ids(getattr(hf_config, "dflash_config", None))
    raw_ids = (
        dflash_ids
        or getattr(hf_config, "dspark_target_layer_ids", None)
        or getattr(hf_config, "target_layer_ids", None)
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


def _drafter_blocks_ced(vllm_config: VllmConfig, target_window: int) -> bool:
    spec_config = vllm_config.speculative_config
    draft_config = None if spec_config is None else spec_config.draft_model_config
    if draft_config is None:
        return False
    hf_config = draft_config.hf_config
    draft_window = getattr(hf_config, "sliding_window", None)
    draft_layer_types = getattr(hf_config, "layer_types", None) or ()
    invalid = (
        draft_window is None
        or draft_window > target_window
        or any(layer_type != "sliding_attention" for layer_type in draft_layer_types)
    )
    if invalid:
        logger.warning_once(
            "Decoder SWA bounded replay is off: drafter (sliding_window=%s) "
            "reads hidden states outside the target's %d-token window.",
            draft_window,
            target_window,
        )
    return invalid


def _ced_config(
    vllm_config: VllmConfig,
    engram_layer_ids: Sequence[int] = (),
) -> tuple[bool, int]:
    """Return ``(ced_enabled, cut_layer)`` for two-stage CED execution."""
    cache_config = vllm_config.cache_config
    hf_config = vllm_config.model_config.hf_config
    assert cache_config is not None
    kv_sources = getattr(hf_config, "kv_source_layer_ids", None) or ()
    if not kv_sources:
        return False, 0
    cut_layer = max(kv_sources)
    if not (0 < cut_layer < hf_config.num_hidden_layers):
        return False, cut_layer
    # Standalone DeepseekV41Model callers bypass _validate_causal_lm_config;
    # disable bounded replay cleanly when microbatching or LoRA is configured.
    if vllm_config.parallel_config.use_ubatching:
        logger.warning_once(
            "Decoder SWA bounded replay is off: microbatching (use_ubatching=True) "
            "cannot follow per-rank replay batch narrowing."
        )
        return False, cut_layer
    if vllm_config.lora_config is not None:
        logger.warning_once(
            "Decoder SWA bounded replay is off: LoRA adapters are active."
        )
        return False, cut_layer
    if cache_config.enable_prefix_caching and not ced_mod.prefix_replay_enabled(
        vllm_config
    ):
        logger.warning_once(
            "Decoder SWA bounded replay is off: enable_prefix_caching=True "
            "requires swa_bounded_replay=True."
        )
        return False, cut_layer
    if any(layer_id >= cut_layer for layer_id in engram_layer_ids):
        logger.warning_once(
            "Decoder SWA bounded replay is off: an Engram layer sits at or "
            "after the last KV source layer (cut=%d, engram_layer_ids=%s).",
            cut_layer,
            tuple(engram_layer_ids),
        )
        return False, cut_layer
    if _drafter_blocks_ced(vllm_config, hf_config.sliding_window):
        return False, cut_layer
    return True, cut_layer


def _starts_tensor(
    starts: Sequence[int] | Tensor | None,
    num_seqs: int,
    device: torch.device,
) -> Tensor:
    if starts is not None and len(starts) > 0:
        return torch.as_tensor(starts, dtype=torch.int32, device=device)
    return torch.zeros(num_seqs, dtype=torch.int32, device=device)


def _ctx_with_replay(
    forward_ctx: ForwardContext,
    window_starts: Sequence[int] | Tensor | None,
    replay_starts: Sequence[int] | Tensor | None,
    num_seqs: int,
    device: torch.device,
) -> ForwardContext:
    window_tensor = _starts_tensor(window_starts, num_seqs, device)
    replay_tensor = (
        window_tensor
        if replay_starts is None
        else _starts_tensor(replay_starts, num_seqs, device)
    )
    updated_ctx = copy(forward_ctx)
    updated_ctx.additional_kwargs = {
        **forward_ctx.additional_kwargs,
        "deepseek_v41_window_starts": window_tensor,
        "deepseek_v41_replay_starts": replay_tensor,
    }
    return updated_ctx


@contextmanager
def _scoped_token_padding(
    *,
    active: bool,
    kept_tokens: int,
    padded_tokens: int,
) -> Iterator[None]:
    """Snapshot and restore rank-local MoE token padding across narrowed replay."""
    # token_padding exposes mark_padding without a public getter; snapshot the
    # rank-local mask directly so outer step state is restored after replay.
    padding_state = token_padding._padding_state if active else None
    if padding_state is None:
        yield
        return
    saved_padding = padding_state.local_padding_mask.clone()
    token_padding.mark_padding(kept_tokens, padded_tokens)
    try:
        yield
    finally:
        padding_state.local_padding_mask.copy_(saved_padding)


def collapse(hidden_states: Tensor, pre_mix: Tensor) -> Tensor:
    """Collapse ``[T, hc_mult, D]`` residual streams with ``[T, hc_mult]`` weights."""
    weighted = hidden_states.float() * pre_mix.float().unsqueeze(-1)
    return weighted.sum(dim=1).to(hidden_states.dtype)


def _mean_hc_streams(hidden_states: Tensor) -> Tensor:
    """Average ``[T, hc_mult, D]`` residual streams in FP32 to ``[T, D]``."""
    # Unroll the small static HC stream axis (hc_mult=4) instead of emitting a
    # second HLO reduce over dim=1 alongside collapse(hidden_states, pre_mix);
    # XLA MultiOutputFusion otherwise fuses both reductions into a mixed-type
    # tuple reduce fusion that aborts in libtpu ComputeWindowConfigInternal.
    streams = hidden_states.float().unbind(dim=1)
    acc = streams[0]
    for stream in streams[1:]:
        acc = acc + stream
    return (acc * (1.0 / len(streams))).to(hidden_states.dtype)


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
    """Precompute ``hc_attn_fn_broadcast`` (`[mix_rows, D]`) on ``layers[start]``."""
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


class DeepseekV41DecoderLayer(nn.Module):
    """TPU DeepSeek-V4.1 decoder layer with delayed mHC and optional Engram."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        topk_indices_buffer: Tensor | None = None,
        candidate_block_buffer: Tensor | None = None,
        engram_layout: upstream.EngramLayout | None = None,
    ) -> None:
        super().__init__()
        hf_config = vllm_config.model_config.hf_config
        layer_id = upstream.extract_layer_index(prefix)
        quant_config = vllm_config.quant_config

        self.prefix = prefix
        self.hidden_size: int = hf_config.hidden_size
        self.rms_norm_eps: float = hf_config.rms_norm_eps

        self.engram: Engram | None = None
        if engram_layout is not None and layer_id in engram_layout.layer_ids:
            engram_hash_idx = engram_layout.layer_ids.index(layer_id)
            self.engram = Engram(
                hf_config,
                quant_config,
                engram_layout,
                engram_hash_idx,
                False,
                f"{prefix}.engram",
            )

        self.attn = DeepseekV41Attention(
            vllm_config,
            f"{prefix}.attn",
            topk_indices_buffer,
            None,
            candidate_block_buffer,
        )
        # Register TP head-slicing loader on attn_sink (idempotent if attention
        # already used make_attention_sink).
        # pyrefly: ignore[missing-attribute]
        self.attn.attn_sink.weight_loader = load_attention_sink
        self.ffn = DeepseekV41MoE(vllm_config, prefix=f"{prefix}.ffn")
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
        # DeepSeek-V4.1 uses delayed mHC: each sublayer collapses residual with
        # the preceding sublayer's pre_mix and emits next_pre_mix for the next.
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
        """Run deferred mHC post, optional Engram, attention, and MoE sublayers."""
        previous_aux: Tensor | None = None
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
            if capture_previous_aux:
                previous_aux = _mean_hc_streams(res_state)

        engram_applied = self.engram is not None and engram_hashes is not None
        if engram_applied:
            assert self.engram is not None and engram_hashes is not None
            engram_col = engram_hashes[:, self.engram.layer_hash_index]
            res_state = self.engram(res_state, engram_col, engram_mask)

        # Broadcast 2D GEMM requires identical streams and finalized broadcast
        # weights; if Engram updated streams at layer 0 or broadcast weights are
        # not yet finalized, project all streams through hc_attn_fn instead.
        if is_2d_entry and not engram_applied and self.hc_attn_fn_broadcast is not None:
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
        return ffn_out, res_state, post_mix, res_mix, ffn_pre, previous_aux


class _StageBase(nn.Module):
    """Compiled stage wrapper delegating forward execution to ``DeepseekV41Model``."""

    # Keyword-only args without a `prefix` parameter keep @support_torch_compile
    # wrapper argument binding unambiguous, and object.__setattr__ avoids
    # registering the parent model as a cyclic child submodule.
    def __init__(
        self,
        *,
        owner: object,
        stage_prefix: str = "",
        compile_tag: str | None = None,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "owner", owner)
        self.owner: object
        # Compile-cache prefix isolation keys off self.prefix.
        self.prefix = stage_prefix if compile_tag is None else compile_tag


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "engram_hashes": 0,
        "engram_mask": 0,
    }
)
class DeepseekV41FullStage(_StageBase):
    """Compiled wrapper for single-stage full-backbone execution."""

    def forward(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: Tensor | None = None,
        engram_hashes: Tensor | None = None,
        engram_mask: Tensor | None = None,
    ) -> BackboneOutput:
        del intermediate_tensors
        return cast(DeepseekV41Model, self.owner).run_full_stage(
            input_ids,
            positions,
            inputs_embeds=inputs_embeds,
            engram_hashes=engram_hashes,
            engram_mask=engram_mask,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "engram_hashes": 0,
        "engram_mask": 0,
    }
)
class DeepseekV41EncoderStage(_StageBase):
    """Compiled wrapper for the CED encoder half (``L0..cut_layer-1``)."""

    def forward(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: Tensor | None = None,
        engram_hashes: Tensor | None = None,
        engram_mask: Tensor | None = None,
    ) -> EncoderStageOutput:
        del intermediate_tensors
        return cast(DeepseekV41Model, self.owner).run_encoder_stage(
            input_ids,
            positions,
            inputs_embeds=inputs_embeds,
            engram_hashes=engram_hashes,
            engram_mask=engram_mask,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "encoder_pre_mix": 0,
    }
)
class DeepseekV41DecoderStage(_StageBase):
    """Compiled wrapper for narrowed CED decoder-half replay execution."""

    def forward(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        inputs_embeds: Tensor,
        encoder_pre_mix: Tensor,
    ) -> BackboneOutput:
        return cast(DeepseekV41Model, self.owner).run_decoder_stage(
            input_ids,
            positions,
            inputs_embeds=inputs_embeds,
            encoder_pre_mix=encoder_pre_mix,
        )


class DeepseekV41Model(upstream.DeepseekV4Model):
    """DeepSeek-V4.1 backbone with 40-layer (20+20) CED bounded replay on TPU."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        hf_config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config

        self.vllm_config = vllm_config
        self.config = hf_config
        self.quant_config = quant_config
        self.parallel_config = parallel_config
        self.prefix = prefix
        self.vocab_size: int = hf_config.vocab_size
        self.hc_eps: float = hf_config.hc_eps
        self.hc_mult: int = hf_config.hc_mult
        self.hc_dim: int = hf_config.hc_mult * hf_config.hidden_size
        self.rms_norm_eps: float = hf_config.rms_norm_eps
        self.use_native_mega_moe = False
        self.use_sequence_parallel = False

        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        topk_buffer = torch.empty(max_tokens, hf_config.index_topk, dtype=torch.int32)
        self.topk_indices_buffer = topk_buffer
        cand_blocks = int(getattr(hf_config, "candidate_topk_blocks", 0) or 0)
        cand_source = int(getattr(hf_config, "candidate_source_layer_id", -1))
        self._candidate_source_layer_id = cand_source
        has_candidates = cand_source >= 0 and cand_blocks > 0
        cand_buffer = (
            torch.empty(max_tokens, cand_blocks, dtype=torch.int32)
            if has_candidates
            else None
        )
        self.candidate_block_buffer = cand_buffer

        self.embed_tokens = VocabParallelEmbedding(
            hf_config.vocab_size,
            hf_config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.embed_tokens",
        )
        layout = upstream.EngramLayout.from_config(hf_config)
        self.engram_layout = layout
        engram_config = vllm_config.engram_config
        if (
            layout is not None
            and engram_config is not None
            and engram_config.dp_shared_memory
        ):
            engram_config.dp_shared_memory = upstream.can_share_engram_tables(layout)
        self.engram_dp_shared_memory = bool(
            engram_config and engram_config.dp_shared_memory
        )

        self.start_layer = 0
        self.end_layer: int = hf_config.num_hidden_layers
        decoder_layers = [
            DeepseekV41DecoderLayer(
                vllm_config,
                f"{prefix}.layers.{layer_idx}",
                topk_buffer,
                cand_buffer,
                layout,
            )
            for layer_idx in range(hf_config.num_hidden_layers)
        ]
        self.layers = nn.ModuleList(decoder_layers)
        # pyrefly: ignore[bad-override-mutable-attribute]
        self.engram_hash: NgramHashState | None = None
        self.engram_swa_prefix: str | None = None
        if layout is not None and any(
            layer.engram is not None for layer in decoder_layers
        ):
            swa_module = decoder_layers[0].attn.swa_cache_layer
            self.engram_hash = NgramHashState(vllm_config, layout, swa_module)
            self.engram_swa_prefix = swa_module.prefix

        self.norm = RMSNorm(hf_config.hidden_size, self.rms_norm_eps)
        self.aux_hidden_state_layers: tuple[int, ...] = ()
        self._mtp_hidden_buffer: Tensor | None = None
        self.decoder_replay_layers = None

        engram_layer_ids = layout.layer_ids if layout is not None else ()
        ced_enabled, ced_boundary = _ced_config(vllm_config, engram_layer_ids)
        self._ced_enabled = ced_enabled
        self._ced_boundary = ced_boundary
        self._ced_window: int = hf_config.sliding_window
        self._ced_prefix_replay = self._ced_enabled and ced_mod.prefix_replay_enabled(
            vllm_config
        )
        raw_compile_sizes = vllm_config.compilation_config.compile_sizes or []
        self._ced_compile_sizes = tuple(
            int(size) for size in raw_compile_sizes if isinstance(size, int)
        )
        self._ced_dp_sync = parallel_config.data_parallel_size > 1

        if self._ced_enabled:
            boundary_layer = cast(
                DeepseekV41DecoderLayer, self.layers[self._ced_boundary]
            )
            boundary_layer.attn.ced_global_from_encoder = True
            for raw_layer in self.layers[self._ced_boundary :]:
                dec_layer = cast(DeepseekV41DecoderLayer, raw_layer)
                dec_layer.attn.ced_decoder = True
            with set_model_tag("v41_encoder"):
                self.encoder_stage = DeepseekV41EncoderStage(
                    owner=self,
                    stage_prefix="",
                    compile_tag="v41_encoder",
                )
            with set_model_tag("v41_decoder"):
                self.decoder_stage = DeepseekV41DecoderStage(
                    owner=self,
                    stage_prefix="",
                    compile_tag="v41_decoder",
                )
        else:
            self.full_stage = DeepseekV41FullStage(
                owner=self,
                stage_prefix=f"{prefix}.full_stage",
            )

    @property
    def mhc_post_op(self) -> Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]:
        # Scanned by tpu_runner._prebuild_module_ops to register the Pallas op
        # under the active mesh before torch.compile tracing.
        return get_mhc_post_op()

    def finalize_mhc_broadcast_weights(self) -> None:
        finalize_mhc_broadcast_weights(self.layers, self.start_layer, self.end_layer)

    def _prepare_engram(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        lookback_token_ids: Tensor | None,
        scope: _EngramScope,
    ) -> tuple[Tensor | None, Tensor | None]:
        if self.engram_hash is None or input_ids is None:
            return None, None
        forward_ctx = (
            upstream.get_forward_context()
            if upstream.is_forward_context_available()
            else None
        )
        attn_meta = forward_ctx.attn_metadata if forward_ctx is not None else None
        if (
            isinstance(attn_meta, dict)
            and self.engram_swa_prefix in attn_meta
            and self.engram_hash.ensure_cache()
        ):
            assert self.engram_swa_prefix is not None
            swa_meta = cast(AttentionMetadata, attn_meta[self.engram_swa_prefix])
            num_reqs = cast(Tensor, swa_meta.seq_lens).shape[0]
            lookback_depth = self.engram_hash.lookback_depth
            lookback = (
                input_ids.new_full((num_reqs, lookback_depth), _LOOKBACK_PAD_TOKEN_ID)
                if lookback_token_ids is None
                else lookback_token_ids
            )
            dead_mask = upstream.image_sentinel_mask(input_ids)
            lookback_dead = upstream.image_sentinel_mask(lookback)
            swa_cache = active_cache(self.engram_hash.swa_cache_module)
            slots = cache_slots(swa_cache, swa_meta, positions)
            hashes = self.engram_hash(
                input_ids,
                positions,
                cast(Tensor, swa_meta.query_start_loc),
                dead_mask,
                lookback,
                lookback_dead,
                slots,
                block_table(swa_meta),
            )
            mask = ~dead_mask
        else:
            hashes, mask = self.engram_hash.dummy_hashes(input_ids)

        engram_dp_active = not self.engram_dp_shared_memory and get_engram_dp_size() > 1
        if engram_dp_active and (
            forward_ctx is None or forward_ctx.dp_metadata is None
        ):
            raise RuntimeError(
                "DP-sharded Engram requires an active ForwardContext with "
                "dp_metadata when dp_shared_memory is False."
            )
        should_gather = self.engram_dp_shared_memory or engram_dp_active
        gathered_hashes = (
            upstream.gather_engram_hashes(
                hashes, dp_shared_memory=self.engram_dp_shared_memory
            )
            if should_gather
            else hashes
        )
        stage_end = (
            self._ced_boundary if scope is _EngramScope.ENCODER else self.end_layer
        )
        stage_layers = cast(
            Sequence[DeepseekV41DecoderLayer],
            list(islice(self.layers, self.start_layer, stage_end)),
        )
        engrams = [layer.engram for layer in stage_layers if layer.engram is not None]
        any_offloaded = any(engram_layer.is_staged() for engram_layer in engrams)
        host_or_dev_hashes = (
            gathered_hashes.cpu()
            if gathered_hashes.device.type == "tpu" and any_offloaded
            else gathered_hashes
        )
        staged_tensors: list[Tensor] = []
        for engram_layer in engrams:
            engram_layer.prepare_embeddings(
                host_or_dev_hashes[:, engram_layer.layer_hash_index]
            )
            staged_tensors.extend(engram_layer.staged_device_tensors())
        if staged_tensors and input_ids.device.type == "tpu":
            synchronize_tensors(staged_tensors, wait=True)
        return hashes, mask

    def _build_decoder_replay_inputs(
        self,
        *,
        forward_ctx: ForwardContext,
        enc_starts: Sequence[int] | Tensor | None,
        plan: ced_mod.DecoderReplayPlan | None,
        num_reqs: int,
        input_ids: Tensor | None,
        positions: Tensor,
        hidden: Tensor,
        pre_mix: Tensor,
    ) -> _DecoderReplayInputs:
        device = positions.device
        num_tokens = positions.shape[0]
        dec_starts = plan.ced_replay_starts if plan is not None else None
        dec_ctx = _ctx_with_replay(
            forward_ctx, enc_starts, dec_starts, num_reqs, device
        )
        attn_meta = forward_ctx.attn_metadata
        if plan is None or plan.is_identity:
            return _DecoderReplayInputs(
                ctx=dec_ctx,
                input_ids=input_ids,
                positions=positions,
                hidden=hidden,
                pre_mix=pre_mix,
                inverse_rows=None,
                kept_tokens=num_tokens,
                padded_tokens=num_tokens,
            )

        assert isinstance(attn_meta, dict)
        last_row = max(num_tokens - 1, 0)
        padded_tokens = plan.padded_num_tokens
        padded_indices = plan.indices + (last_row,) * (
            padded_tokens - len(plan.indices)
        )
        gather_rows = torch.tensor(
            padded_indices, dtype=torch.int32, device=device
        ).clamp_max_(last_row)
        query_bounds = torch.tensor(
            plan.query_start_loc, dtype=torch.int32, device=device
        )
        inverse_rows = ced_mod.build_decoder_inverse_rows(
            plan.indices, padded_tokens, num_tokens, device
        )
        dec_pos = positions.index_select(0, gather_rows)
        dec_hidden = hidden.index_select(0, gather_rows)
        dec_mix = pre_mix.index_select(0, gather_rows)
        dec_ids = None if input_ids is None else input_ids.index_select(0, gather_rows)

        cand_from_encoder = 0 <= self._candidate_source_layer_id < self._ced_boundary
        cand_buf = self.candidate_block_buffer
        if cand_buf is not None and cand_from_encoder:
            cand_buf[:padded_tokens].copy_(cand_buf.index_select(0, gather_rows))

        dec_attn_meta = {
            layer_key: copy(layer_val) for layer_key, layer_val in attn_meta.items()
        }
        for replay_meta in dec_attn_meta.values():
            meta_obj = cast(AttentionMetadata, replay_meta)
            meta_obj.input_positions = dec_pos
            meta_obj.query_start_loc = query_bounds
        dec_ctx.attn_metadata = dec_attn_meta

        if forward_ctx.dp_metadata is not None:
            dp_tokens = forward_ctx.dp_metadata.num_tokens_across_dp_cpu
            dec_ctx.dp_metadata = DPMetadata(torch.full_like(dp_tokens, padded_tokens))
        if forward_ctx.batch_descriptor is not None:
            dec_ctx.batch_descriptor = replace(
                forward_ctx.batch_descriptor, num_tokens=padded_tokens
            )

        return _DecoderReplayInputs(
            ctx=dec_ctx,
            input_ids=dec_ids,
            positions=dec_pos,
            hidden=dec_hidden,
            pre_mix=dec_mix,
            inverse_rows=inverse_rows,
            kept_tokens=len(plan.indices),
            padded_tokens=padded_tokens,
        )

    # pyrefly: ignore[bad-override]
    def forward(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: Tensor | None = None,
        lookback_token_ids: Tensor | None = None,
        decode_step: object | None = None,
    ) -> BackboneOutput:
        """Run single-stage backbone or two-stage CED encoder + narrowed decoder."""
        if decode_step is not None:
            raise NotImplementedError("Specialized decode is not supported on TPU.")
        if intermediate_tensors is not None:
            raise NotImplementedError(
                "DeepSeek-V4.1 on TPU requires pipeline_parallel_size=1 "
                "(intermediate_tensors is not supported)."
            )
        forward_ctx = (
            upstream.get_forward_context()
            if upstream.is_forward_context_available()
            else None
        )
        if self._ced_enabled and forward_ctx is None and self._ced_dp_sync:
            raise RuntimeError(
                "Two-stage CED with data_parallel_size > 1 requires an active "
                "ForwardContext."
            )
        device = positions.device
        embeds = inputs_embeds
        if (
            embeds is None
            and input_ids is not None
            and device.type == "tpu"
            and self.parallel_config.data_parallel_size > 1
        ):
            # Materialize VocabParallelEmbedding outside the compiled stage on TPU
            # DP > 1 so rank-local embedding lookups are not lowered across replicas.
            embeds = self.embed_input_ids(input_ids)
            synchronize_tensors((embeds,), wait=False)

        attn_meta = forward_ctx.attn_metadata if forward_ctx is not None else None
        first_meta = (
            cast(AttentionMetadata, next(iter(attn_meta.values())))
            if isinstance(attn_meta, dict) and attn_meta
            else None
        )
        num_reqs = (
            max(cast(Tensor, first_meta.seq_lens).shape[0], 1)
            if first_meta is not None
            else 1
        )
        # The runner builds host_schedule only for HostScheduleModel subclasses on
        # ALL-layout steps; it stays None otherwise (window starts default to 0).
        host_schedule = None if first_meta is None else first_meta.host_schedule
        enc_starts = None if host_schedule is None else host_schedule.replay_starts

        if not self._ced_enabled:
            engram_hashes, engram_mask = self._prepare_engram(
                input_ids, positions, lookback_token_ids, _EngramScope.FULL
            )
            if forward_ctx is None:
                return self.full_stage(
                    input_ids,
                    positions,
                    intermediate_tensors,
                    embeds,
                    engram_hashes,
                    engram_mask,
                )
            enc_ctx = _ctx_with_replay(forward_ctx, enc_starts, None, num_reqs, device)
            with override_forward_context(enc_ctx):
                return self.full_stage(
                    input_ids,
                    positions,
                    intermediate_tensors,
                    embeds,
                    engram_hashes,
                    engram_mask,
                )

        engram_hashes, engram_mask = self._prepare_engram(
            input_ids, positions, lookback_token_ids, _EngramScope.ENCODER
        )
        if forward_ctx is None:
            hidden, pre_mix, enc_aux = self.encoder_stage(
                input_ids,
                positions,
                intermediate_tensors,
                embeds,
                engram_hashes,
                engram_mask,
            )
            stage_out = self.decoder_stage(input_ids, positions, hidden, pre_mix)
            dec_out, dec_aux = (
                stage_out if isinstance(stage_out, tuple) else (stage_out, [])
            )
            all_aux = [*enc_aux, *dec_aux]
            return (dec_out, all_aux) if all_aux else dec_out

        num_tokens = positions.shape[0]
        plan = (
            ced_mod.plan_decoder_replay(
                first_meta, self._ced_window, num_tokens, self._ced_compile_sizes
            )
            if first_meta is not None
            else None
        )
        enc_ctx = _ctx_with_replay(forward_ctx, enc_starts, None, num_reqs, device)
        with override_forward_context(enc_ctx):
            hidden, pre_mix, enc_aux = self.encoder_stage(
                input_ids,
                positions,
                intermediate_tensors,
                embeds,
                engram_hashes,
                engram_mask,
            )
        if self._ced_dp_sync:
            plan = ced_mod.sync_decoder_replay_plan(
                plan,
                first_meta,
                num_tokens,
                get_dp_group().cpu_group,
            )
        if plan is not None and plan.padded_num_tokens == 0:
            zero_hidden = hidden.new_zeros((num_tokens, self.config.hidden_size))
            if not self.aux_hidden_state_layers:
                return zero_hidden
            return zero_hidden, [zero_hidden for _ in self.aux_hidden_state_layers]

        replay_in = self._build_decoder_replay_inputs(
            forward_ctx=forward_ctx,
            enc_starts=enc_starts,
            plan=plan,
            num_reqs=num_reqs,
            input_ids=input_ids,
            positions=positions,
            hidden=hidden,
            pre_mix=pre_mix,
        )
        with (
            _scoped_token_padding(
                active=replay_in.inverse_rows is not None,
                kept_tokens=replay_in.kept_tokens,
                padded_tokens=replay_in.padded_tokens,
            ),
            override_forward_context(replay_in.ctx),
        ):
            stage_out = self.decoder_stage(
                replay_in.input_ids,
                replay_in.positions,
                replay_in.hidden,
                replay_in.pre_mix,
            )

        dec_out, dec_aux = (
            stage_out if isinstance(stage_out, tuple) else (stage_out, [])
        )
        if replay_in.inverse_rows is not None:
            dec_out = ced_mod.scatter_decoder_outputs(dec_out, replay_in.inverse_rows)
            dec_aux = [
                ced_mod.scatter_decoder_outputs(aux_tensor, replay_in.inverse_rows)
                for aux_tensor in dec_aux
            ]
        all_aux = [*enc_aux, *dec_aux]
        return (dec_out, all_aux) if all_aux else dec_out

    def _run_layer_range(
        self,
        *,
        start_layer: int,
        end_layer: int,
        input_ids: Tensor | None,
        positions: Tensor,
        inputs_embeds: Tensor | None,
        engram_hashes: Tensor | None = None,
        engram_mask: Tensor | None = None,
        initial_pre_mix: Tensor | None = None,
        capture_entry_aux: bool = False,
    ) -> tuple[Tensor, Tensor, dict[int, Tensor]]:
        if inputs_embeds is not None:
            hidden = inputs_embeds
        else:
            assert input_ids is not None
            hidden = self.embed_input_ids(input_ids)

        residual: Tensor | None = None
        post_mix: Tensor | None = None
        res_mix: Tensor | None = None
        pre_mix = initial_pre_mix
        aux_by_layer: dict[int, Tensor] = {}
        if capture_entry_aux and start_layer in self.aux_hidden_state_layers:
            aux_by_layer[start_layer] = (
                hidden if hidden.dim() == 2 else _mean_hc_streams(hidden)
            )

        for layer_idx, raw_layer in enumerate(
            islice(self.layers, start_layer, end_layer), start=start_layer
        ):
            layer = cast(DeepseekV41DecoderLayer, raw_layer)
            capture_aux = (
                layer_idx in self.aux_hidden_state_layers and residual is not None
            )
            hidden, residual, post_mix, res_mix, pre_mix, prev_aux = layer(
                hidden,
                positions,
                input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
                engram_hashes,
                engram_mask,
                capture_aux,
            )
            if prev_aux is not None:
                aux_by_layer[layer_idx] = prev_aux

        assert residual is not None and post_mix is not None and res_mix is not None
        assert pre_mix is not None
        hidden = mhc_post(hidden, residual, post_mix, res_mix)
        return hidden, pre_mix, aux_by_layer

    def _finalize_backbone_output(
        self,
        hidden: Tensor,
        pre_mix: Tensor,
        aux_by_layer: dict[int, Tensor],
    ) -> BackboneOutput:
        if self.end_layer in self.aux_hidden_state_layers:
            aux_by_layer[self.end_layer] = _mean_hc_streams(hidden)
        out = self.norm(collapse(hidden, pre_mix))
        aux_list = [
            aux_by_layer[idx]
            for idx in self.aux_hidden_state_layers
            if idx in aux_by_layer
        ]
        return (out, aux_list) if aux_list else out

    def run_full_stage(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        *,
        inputs_embeds: Tensor | None = None,
        engram_hashes: Tensor | None = None,
        engram_mask: Tensor | None = None,
    ) -> BackboneOutput:
        """Execute all backbone layers ``[start_layer, end_layer)`` in one graph."""
        hidden, pre_mix, aux_by_layer = self._run_layer_range(
            start_layer=self.start_layer,
            end_layer=self.end_layer,
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
            engram_hashes=engram_hashes,
            engram_mask=engram_mask,
            capture_entry_aux=True,
        )
        return self._finalize_backbone_output(hidden, pre_mix, aux_by_layer)

    def run_encoder_stage(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        *,
        inputs_embeds: Tensor | None = None,
        engram_hashes: Tensor | None = None,
        engram_mask: Tensor | None = None,
    ) -> EncoderStageOutput:
        """Execute CED encoder layers ``[0, cut_layer)`` and write global KV."""
        hidden, pre_mix, aux_by_layer = self._run_layer_range(
            start_layer=self.start_layer,
            end_layer=self._ced_boundary,
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
            engram_hashes=engram_hashes,
            engram_mask=engram_mask,
            capture_entry_aux=True,
        )
        dec_boundary = cast(DeepseekV41DecoderLayer, self.layers[self._ced_boundary])
        normed_boundary = dec_boundary.attn_norm(collapse(hidden, pre_mix))
        dec_boundary.attn.write_encoder_global_kv(normed_boundary, positions)
        enc_aux = [
            aux_by_layer[idx]
            for idx in self.aux_hidden_state_layers
            if idx in aux_by_layer
        ]
        return hidden, pre_mix, enc_aux

    def run_decoder_stage(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        *,
        inputs_embeds: Tensor,
        encoder_pre_mix: Tensor,
    ) -> BackboneOutput:
        """Execute narrowed CED decoder layers ``[cut_layer, end_layer)``."""
        hidden, pre_mix, aux_by_layer = self._run_layer_range(
            start_layer=self._ced_boundary,
            end_layer=self.end_layer,
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
            initial_pre_mix=encoder_pre_mix,
            capture_entry_aux=True,
        )
        return self._finalize_backbone_output(hidden, pre_mix, aux_by_layer)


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
    owner.moe_layers = [moe.experts for moe in moe_mlp_layers]
    owner.num_moe_layers = len(owner.moe_layers)


def _validate_causal_lm_config(vllm_config: VllmConfig) -> None:
    parallel_config = vllm_config.parallel_config
    if parallel_config.pipeline_parallel_size != 1:
        raise NotImplementedError(
            "DeepSeek-V4.1 on TPU requires pipeline_parallel_size=1, "
            f"got {parallel_config.pipeline_parallel_size}."
        )
    if (
        parallel_config.data_parallel_size != 1
        and not parallel_config.enable_expert_parallel
    ):
        raise NotImplementedError(
            "DeepSeek-V4.1 on TPU requires enable_expert_parallel=True when "
            f"data_parallel_size={parallel_config.data_parallel_size} > 1."
        )
    if parallel_config.prefill_context_parallel_size > 1:
        raise NotImplementedError(
            "DeepSeek-V4.1 on TPU does not support "
            "prefill_context_parallel_size="
            f"{parallel_config.prefill_context_parallel_size} > 1."
        )
    if parallel_config.decode_context_parallel_size > 1:
        raise NotImplementedError(
            "DeepSeek-V4.1 on TPU does not support "
            "decode_context_parallel_size="
            f"{parallel_config.decode_context_parallel_size} > 1."
        )
    if parallel_config.use_ubatching:
        raise NotImplementedError(
            "DeepSeek-V4.1 on TPU does not support microbatching (use_ubatching)."
        )
    if vllm_config.lora_config is not None:
        raise NotImplementedError(
            "DeepSeek-V4.1 on TPU does not support LoRA adapters."
        )
    spec_config = vllm_config.speculative_config
    if spec_config is not None and spec_config.method not in _SUPPORTED_SPEC_METHODS:
        raise NotImplementedError(
            f"Unsupported speculative method {spec_config.method!r} for "
            f"DeepSeek-V4.1 on TPU; expected one of {_SUPPORTED_SPEC_METHODS}."
        )
    if spec_config is not None and spec_config.method == "dspark":
        validate_draft_tp(vllm_config)


class DeepseekV41ForCausalLM(
    upstream.DeepseekV41LLMForCausalLM, HostScheduleModel, TokenLookbackModel
):
    """DeepSeek-V4.1 causal LM on TPU reading host schedule and token lookback."""

    # HostScheduleModel makes the runner build AttentionMetadata.host_schedule,
    # which CED replay planning reads. Upstream's token_lookback_depth property
    # precedes TokenLookbackModel's default of 0 in the MRO. The RPA SMEM page
    # table opt-out lives on the attention backend (metadata.AttentionBackend).
    model_cls = DeepseekV41Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        _validate_causal_lm_config(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # TPU block-FP8 linear layers register weight_scale_inv rather than
        # ModelOpt weight_scale, and text-only serving drops gate.bias_vl.
        hf_config = self.config
        expert_dtype = getattr(hf_config, "expert_dtype", "fp4")
        weights_mapper = upstream._make_deepseek_v4_weights_mapper(
            expert_dtype, "weight_scale_inv"
        )
        cast(dict[str, str | None], weights_mapper.orig_to_new_substr)[
            ".ffn.gate.bias_vl"
        ] = None
        self.hf_to_vllm_mapper = weights_mapper

        spec_config = vllm_config.speculative_config
        draft_config = None if spec_config is None else spec_config.draft_model_config
        if (
            spec_config is not None
            and spec_config.method == "dspark"
            and draft_config is not None
        ):
            target_ids, uses_aux_ids = resolve_draft_target_layers(
                draft_config.hf_config
            )
            self._dspark_target_layer_ids: tuple[int, ...] = (
                () if uses_aux_ids else target_ids
            )
        else:
            self._dspark_target_layer_ids = ()

    def set_moe_parameters(self) -> None:
        populate_moe_parameters(
            self, self.model.layers, self.model.parallel_config, self.config
        )

    def process_weights_after_loading(self) -> None:
        self.model.finalize_mhc_broadcast_weights()

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        """Shift 1-based DSpark target layer IDs back to 0-based capture indices."""
        # DFlashProposer shifts target_layer_ids by +1, whereas delayed mHC
        # captures each target layer's input streams at 0-based layer_idx.
        if (
            self._dspark_target_layer_ids
            and tuple(idx - 1 for idx in layers) == self._dspark_target_layer_ids
        ):
            layers = self._dspark_target_layer_ids
        super().set_aux_hidden_state_layers(layers)

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: Tensor | None = None,
        lookback_token_ids: Tensor | None = None,
    ) -> Tensor | IntermediateTensors:
        if self.model.engram_hash is not None:
            self.model.engram_hash.ensure_cache()
        return super().forward(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids=lookback_token_ids,
        )
