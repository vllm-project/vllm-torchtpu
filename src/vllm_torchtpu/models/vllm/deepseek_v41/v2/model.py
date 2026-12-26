# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Upstream V4.1 model assembly with TPU device operations."""

import contextlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property, partial
from itertools import islice
from typing import TYPE_CHECKING, Any, cast

import torch
from torch.utils._pytree import tree_leaves
from vllm.compilation.backends import set_model_tag
from vllm.compilation.decorators import support_torch_compile
from vllm.forward_context import override_forward_context
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.models.deepseek_v41.nvidia import model as upstream
from vllm.models.deepseek_v41.nvidia import vl_model as upstream_vl
from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphConfig

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import module_direct_call
from vllm_torchtpu.kernels.experimental import decode_preparation
from vllm_torchtpu.kernels.logits_head import (
    is_supported_shape as is_supported_logits_head_shape,
)
from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v41.deepseek_v41_mhc_op import (
    initialize_shifted_mhc,
)
from vllm_torchtpu.layers.adapter.fused_moe_ep import mark_split_exchange_moe
from vllm_torchtpu.layers.adapter.quantization.deepseek_v41 import DeepseekV41MoE
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    fused_draw_and_verify_head_ids,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.platforms.tpu_platform import (
    DP_DECODE_ONLY_ROWS_KEY,
    FUSED_TARGET_HEAD_KEY,
    uniform_num_tokens_across_dp,
    zero_target_head_inputs,
)
from vllm_torchtpu.utils import synchronize_tensors

from ..common.mhc import (
    flat_collapse,
    initialize_delayed_mhc,
    initialize_flat_collapse,
    initialize_mhc_post,
    pack_mix_weights,
    post,
    pre,
    shifted_post_pre,
)
from ..config import (
    DeepseekV41Config,
    ExecutionMode,
    engram_cpu_offload,
)
from .attention import (
    DeepseekV41Attention,
    _block_table,
    _cache_slots,
    program_swa_scope,
    stage_attention_cache_scope,
)
from .attention_kernels import initialize_paged_attention
from .cache import initialize_cache_ops
from .ced import (
    decoder_buckets,
    plan_decoder_replay,
    prefix_replay_enabled,
    start_decoder_replay_coordination,
)
from .dspark_sampling import initialize_logits_head
from .engram import (
    Engram,
    NgramHashState,
    embedding_rows,
    engram_cache_slots,
    initialize_engram_gate,
)
from .host_engram import (
    HOST_ENGRAM_KEY,
    HostEngramInputs,
    gather_host_engram_hashes,
    install_host_engram_inputs,
)
from .ops import bind_device_ops, compact_rope_caches, device_hooks

logger = init_logger(__name__)

if TYPE_CHECKING:
    from ..common.host_transfer import EngramHashDownload, PreparedEngramUpload
    from .vocab_parallel import VocabParallelHeads


@dataclass
class _EngramPrefetch:
    inputs: HostEngramInputs
    hashes: torch.Tensor
    uploads: dict[int, "PreparedEngramUpload"]


def _ced_config(
    vllm_config, *, warn_prefix_caching: bool = False, fallback_config=None
) -> tuple[bool, int]:
    cache_config = getattr(vllm_config, "cache_config", None)
    enable_prefix_caching = bool(getattr(cache_config, "enable_prefix_caching", False))
    ced_enabled = (
        DeepseekV41Config.from_vllm_config(vllm_config).execution == ExecutionMode.CED
    )
    if ced_enabled and enable_prefix_caching and not prefix_replay_enabled(vllm_config):
        if warn_prefix_caching:
            logger.warning(
                "CED with prefix caching needs SWA bounded replay "
                "(cache_config.swa_bounded_replay, no PCP); using full forward "
                "to retain cached SWA state semantics"
            )
        ced_enabled = False
    hf_config = getattr(
        getattr(vllm_config, "model_config", None), "hf_config", fallback_config
    )
    assert hf_config is not None
    ced_boundary = hf_config.num_hidden_layers // 2
    return ced_enabled, ced_boundary


def _with_window_starts(context, first, positions, reuse=None):
    """Publish each request's SWA bounded replay start to the attention layers.

    ``reuse`` (a dict owned by the caller) keeps the last upload, so a step
    whose replay starts did not change skips the host tensor and its H2D copy.
    """
    requests = first.seq_lens.shape[0] if first is not None else 1
    hits = tuple(getattr(first, "replay_starts_cpu", None) or ())[:requests]
    values = hits + (0,) * (requests - len(hits))
    key = (values, positions.dtype, positions.device)
    if reuse is not None and reuse.get("key") == key:
        window_starts = reuse["tensor"]
    else:
        window_starts = torch.tensor(
            values, dtype=positions.dtype, device=positions.device
        )
        if reuse is not None:
            reuse.update(key=key, tensor=window_starts)
    return replace(
        context,
        additional_kwargs={
            **context.additional_kwargs,
            "deepseek_v41_window_starts": window_starts,
        },
    )


def _reused(reuse: dict, slot: str, key: tuple, build):
    """``build()``, or its last result in ``slot`` while ``key`` is unchanged.

    A steady decode batch replays the same plan every step; its small device
    tensors are uploaded once instead of once per step.
    """
    entry = reuse.get(slot)
    if entry is None or entry[0] != key:
        entry = (key, build())
        reuse[slot] = entry
    return entry[1]


def _replay_rows(plan, positions, reuse: dict):
    """Where each token row's decoder output lands, and the decoder's gather.

    Placement maps a token row to its decoder row, or to the zero row one past
    the decoder bucket when the decoder skips it. The gather reads padding
    rows from the last token row.
    """
    num_tokens = positions.shape[0]

    def rows():
        placement = [plan.padded_num_tokens] * num_tokens
        for decoder_row, row in enumerate(plan.indices):
            placement[row] = decoder_row
        padding = plan.padded_num_tokens - len(plan.indices)
        gather = plan.indices + (num_tokens - 1,) * padding
        return tuple(
            torch.tensor(rows, dtype=torch.int64, device=positions.device)
            for rows in (placement, gather)
        )

    key = (plan.indices, plan.padded_num_tokens, num_tokens, positions.device)
    return _reused(reuse, "rows", key, rows)


def _replay_bounds(plan, positions, reuse: dict):
    """The decoder's query bounds, replay starts and padding mask."""

    def bounds():
        device = positions.device
        kept = len(plan.indices)
        return (
            torch.tensor(plan.query_start_loc, dtype=torch.int32, device=device),
            torch.tensor(plan.replay_starts, dtype=positions.dtype, device=device),
            torch.tensor(
                [False] * kept + [True] * (plan.padded_num_tokens - kept),
                dtype=torch.bool,
                device=device,
            ),
        )

    key = (
        plan.query_start_loc,
        plan.replay_starts,
        plan.padded_num_tokens,
        len(plan.indices),
        positions.dtype,
        positions.device,
    )
    return _reused(reuse, "bounds", key, bounds)


def _replays_in_place(plan, num_tokens: int, real_tokens: int | None) -> bool:
    """Whether the decoder may run on the token rows as they are.

    True when the plan keeps every row (identity), or keeps every real token
    row, in order, and pads to the token bucket itself (steady decode: the live
    rows lead the bucket). Either way the gather would only copy rows, and any
    row past the decoder's query bounds is the runner's padding.
    """
    if (
        not envs.TPU_DEEPSEEK_V41_CED_IDENTITY_REPLAY
        or plan.padded_num_tokens != num_tokens
    ):
        return False
    kept = len(plan.indices)
    return kept in (num_tokens, real_tokens) and plan.indices == tuple(range(kept))


@dataclass
class _DecoderPlan:
    """``DeepseekV41Model._plan_decoder``'s result; only ``plan`` without one."""

    plan: object
    in_place: bool = False
    placement: torch.Tensor | None = None
    gather: torch.Tensor | None = None
    bounds: torch.Tensor | None = None
    replay_starts: torch.Tensor | None = None
    decoder_padding: torch.Tensor | None = None
    metadata: dict | None = None


@dataclass
class _DecoderFusion:
    """The forward context of an encoder-tail + decoder program.

    ``serves``: the program's output is the step's; otherwise (a warmup
    forward) the split stages serve the step and the program only compiles.
    """

    context: object
    serves: bool


def _decoder_metadata(metadata: dict, positions: torch.Tensor, bounds: torch.Tensor):
    """The decoder's attention metadata per layer name.

    Every layer of a KV-cache group shares its group's metadata
    (`_build_attention_metadata`): copy each group's once, not once per layer
    name.
    """
    copies = {}
    decoder_metadata = {}
    for key, value in metadata.items():
        group = copies.get(id(value))
        if group is None:
            group = copies[id(value)] = replace(
                value, input_positions=positions, query_start_loc=bounds
            )
        decoder_metadata[key] = group
    return decoder_metadata


def _gather_replay_inputs(gather, *tensors):
    """``tensor[gather]`` for each decoder input; None stays None."""
    return tuple(
        None if tensor is None else torch.index_select(tensor, 0, gather)
        for tensor in tensors
    )


def _place_decoder_rows(placement, *tensors):
    """Each decoder output back at its token rows, zeros elsewhere.

    Equals scattering the kept rows into a zero tensor, as a gather from the
    output with one zero row appended: no scatter and no view of a wider
    buffer.
    """
    return tuple(
        torch.index_select(
            torch.cat((tensor, tensor.new_zeros((1, tensor.shape[-1])))), 0, placement
        )
        for tensor in tensors
    )


# The replay glue runs between the compiled stages. Eagerly, torch-tpu's
# DEFER_AND_FUSE fuses it with its live neighbours into a program per dispatch
# context, compiled when serving first meets it. As compiled regions it is one
# program per (token bucket, decoder bucket), which warmup compiles
# (DeepseekV41Model._precompile_replay_glue).
_tpu_compile = torch.compile(backend="tpu", fullgraph=True, dynamic=False)
_gather_replay_inputs_compiled = _tpu_compile(_gather_replay_inputs)
_place_decoder_rows_compiled = _tpu_compile(_place_decoder_rows)


def gather_replay_inputs(gather, *tensors):
    fn = (
        _gather_replay_inputs_compiled
        if gather.device.type == "tpu"
        else _gather_replay_inputs
    )
    return fn(gather, *tensors)


def place_decoder_rows(placement, *tensors):
    fn = (
        _place_decoder_rows_compiled
        if placement.device.type == "tpu"
        else _place_decoder_rows
    )
    return fn(placement, *tensors)


def _stream_view(streams: torch.Tensor, hidden_size: int) -> torch.Tensor:
    """``[T, hc, D]`` view of HC streams handed between CED stage programs.

    The streams cross a program boundary as ``[T, hc * D]``, the shape the mHC
    kernels write and read: as a ``[T, hc, D]`` program output XLA lays them
    out by stream instead, which relays out every hand-off.
    """
    return streams.unflatten(1, (-1, hidden_size))


def _mean_hc_streams(hidden_states: torch.Tensor) -> torch.Tensor:
    # Unroll the small static HC stream axis (hc_mult=4) instead of emitting a
    # second HLO reduce over dim=1 alongside collapse(hidden_states, pre_mix).
    # XLA MultiOutputFusion otherwise fuses the bf16 mean reduce and f32
    # collapse reduce into a mixed-type tuple reduce fusion that aborts in
    # libtpu FusionEmitter::ComputeWindowConfigInternal at N=2048.
    streams = hidden_states.float().unbind(dim=1)
    acc = streams[0]
    for s in streams[1:]:
        acc = acc + s
    return (acc * (1.0 / len(streams))).to(hidden_states.dtype)


class DeepseekV41DecoderLayer(upstream.DeepseekV4DecoderLayer):
    def __init__(self, vllm_config, prefix: str = "", **kwargs) -> None:
        layer_idx = upstream.extract_layer_index(prefix)
        ced_enabled, ced_boundary = _ced_config(vllm_config)
        if ced_enabled and layer_idx >= ced_boundary:
            with device_hooks(upstream, _use_sequence_parallel=lambda _: False):
                super().__init__(vllm_config, prefix=prefix, **kwargs)
        else:
            super().__init__(vllm_config, prefix=prefix, **kwargs)
        if hasattr(self, "attn"):
            self.attn._sp_sharded_input = bool(
                getattr(self, "use_sequence_parallel", False)
            )

    forward = bind_device_ops(
        upstream.DeepseekV4DecoderLayer.forward,
        mhc_pre_delayed_tilelang=pre,
        mhc_post_tilelang=post,
        mhc_shifted_post_pre=partial(shifted_post_pre, fuse_rms=True),
        sp_all_gather=lambda x: x,
    )


_upstream_use_sequence_parallel = upstream._use_sequence_parallel


def _use_sequence_parallel(vllm_config) -> bool:
    """Use upstream's topology-derived sequence parallelism."""
    return _upstream_use_sequence_parallel(vllm_config)


class _StageBase(torch.nn.Module):
    def __init__(self, *, owner, vllm_config, prefix="", compile_tag=None):
        super().__init__()
        # Parameters retain their upstream model.layers checkpoint paths. A
        # registered parent reference would create a module-ownership cycle.
        object.__setattr__(self, "owner", owner)
        if compile_tag is not None:
            # The TPU compile-prefix patch keys the first trace's cache_dir off
            # self.prefix; a bucket-warmup retrace re-inits with
            # _compile_prefix. Both must name the same directory, or the
            # retrace cannot hand over buckets the first trace compiled.
            self.prefix = compile_tag


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "engram_hashes": 0,
    }
)
class DeepseekV41FullStage(_StageBase):
    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
        engram_hashes=None,
    ):
        return self.owner._forward_stage(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids,
            stage="full",
            engram_hashes=engram_hashes,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "engram_hashes": 0,
    }
)
class DeepseekV41EncoderStage(_StageBase):
    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
        engram_hashes=None,
    ):
        return self.owner._forward_stage(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids,
            stage="encoder",
            engram_hashes=engram_hashes,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "engram_hashes": 0,
    }
)
class DeepseekV41EncoderHeadStage(_StageBase):
    """Encoder layers before the split Engram layer (see ``_engram_split_layer``)."""

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
        engram_hashes=None,
    ):
        return self.owner._forward_stage(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids,
            stage="encoder_head",
            engram_hashes=engram_hashes,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "encoder_residual": 0,
        "encoder_post_mix": 0,
        "encoder_res_mix": 0,
        "encoder_pre_mix": 0,
    }
)
class DeepseekV41EncoderMiddleStage(_StageBase):
    def forward(
        self,
        input_ids,
        positions,
        inputs_embeds,
        encoder_residual,
        encoder_post_mix,
        encoder_res_mix,
        encoder_pre_mix,
    ):
        return self.owner._forward_stage(
            input_ids,
            positions,
            None,
            inputs_embeds,
            encoder_pre_mix=encoder_pre_mix,
            encoder_carry=(encoder_residual, encoder_post_mix, encoder_res_mix),
            stage="encoder_middle",
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "encoder_residual": 0,
        "encoder_post_mix": 0,
        "encoder_res_mix": 0,
        "encoder_pre_mix": 0,
    }
)
class DeepseekV41EncoderTailStage(_StageBase):
    """Encoder layers from the split Engram layer to the CED boundary.

    Takes the head's un-finalized layer carry, so the split layer still
    injects Engram between the previous post and its own pre.
    """

    def forward(
        self,
        input_ids,
        positions,
        inputs_embeds,
        encoder_residual,
        encoder_post_mix,
        encoder_res_mix,
        encoder_pre_mix,
    ):
        return self.owner._forward_stage(
            input_ids,
            positions,
            None,
            inputs_embeds,
            encoder_pre_mix=encoder_pre_mix,
            encoder_carry=(encoder_residual, encoder_post_mix, encoder_res_mix),
            stage="encoder_tail",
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
    def forward(self, input_ids, positions, inputs_embeds, encoder_pre_mix):
        return self.owner._forward_stage(
            input_ids,
            positions,
            None,
            inputs_embeds,
            encoder_pre_mix=encoder_pre_mix,
            stage="decoder",
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "encoder_residual": 0,
        "encoder_post_mix": 0,
        "encoder_res_mix": 0,
        "encoder_pre_mix": 0,
    }
)
class DeepseekV41EncoderTailDecoderStage(_StageBase):
    """The encoder tail and the decoder as one program.

    Serves the steps whose decoder replays every token row in place on every
    DP rank (steady decode, ``DeepseekV41Model._votes_to_fuse``): the decoder
    then reads exactly the tail's output rows, so the two stages need no
    program boundary between them.
    """

    def forward(
        self,
        input_ids,
        positions,
        inputs_embeds,
        encoder_residual,
        encoder_post_mix,
        encoder_res_mix,
        encoder_pre_mix,
    ):
        with program_swa_scope():
            hidden, pre_mix = self.owner._forward_stage(
                input_ids,
                positions,
                None,
                inputs_embeds,
                encoder_pre_mix=encoder_pre_mix,
                encoder_carry=(encoder_residual, encoder_post_mix, encoder_res_mix),
                stage="encoder_tail",
            )
            output = self.owner._forward_stage(
                input_ids,
                positions,
                None,
                hidden,
                encoder_pre_mix=pre_mix,
                stage="decoder",
            )
        self.owner._write_draft_context_kv(output, positions)
        return output


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "encoder_residual": 0,
        "encoder_post_mix": 0,
        "encoder_res_mix": 0,
        "encoder_pre_mix": 0,
        # FUSED_TARGET_HEAD_KEY inputs with a row per token.
        "head_indices": 0,
        "head_row_params": 1,
        "head_drafts": 0,
        "verify_target": 0,
        "verify_segments": 0,
        "verify_groups": 0,
    }
)
class DeepseekV41EncoderTailDecoderHeadStage(_StageBase):
    """``DeepseekV41EncoderTailDecoderStage`` that also samples the target rows
    on the vocabulary slices and verifies them under synthetic acceptance
    (TPU_DEEPSEEK_V41_CED_FUSED_TARGET_HEAD), so a steady decode step runs no
    separate target-head and verify programs.

    The head's inputs (FUSED_TARGET_HEAD_KEY, after the hidden states) are
    forward arguments, so their row dims trace as the token count's dynamic
    dim and each bucket's program takes its own rows. Returns the decoder's
    output, the sampled tokens, their next draw state, the verified tokens and
    the verify's next draw state.
    """

    # The VocabParallelHeads, set once they are built after the weights load.
    target_heads: "VocabParallelHeads | None" = None
    # The speculative tokens per request the verify checks.
    verify_draft_tokens: int = 0

    def forward(
        self,
        input_ids,
        positions,
        inputs_embeds,
        encoder_residual,
        encoder_post_mix,
        encoder_res_mix,
        encoder_pre_mix,
        head_indices,
        head_row_params,
        head_drafts,
        head_state,
        verify_bonus,
        verify_target,
        verify_lengths,
        verify_segments,
        verify_groups,
        verify_state,
        verify_rates,
    ):
        with program_swa_scope():
            hidden, pre_mix = self.owner._forward_stage(
                input_ids,
                positions,
                None,
                inputs_embeds,
                encoder_pre_mix=encoder_pre_mix,
                encoder_carry=(encoder_residual, encoder_post_mix, encoder_res_mix),
                stage="encoder_tail",
            )
            output = self.owner._forward_stage(
                input_ids,
                positions,
                None,
                hidden,
                encoder_pre_mix=pre_mix,
                stage="decoder",
            )
        self.owner._write_draft_context_kv(output, positions)
        final = output[0] if isinstance(output, (list, tuple)) else output
        assert self.target_heads is not None
        # Every rank's rows fill the bucket: nothing to pad.
        tokens, state = self.target_heads.target_row_samples(
            final,
            head_indices,
            head_row_params,
            head_drafts,
            head_state,
        )
        selected, verify_state = fused_draw_and_verify_head_ids(
            head_drafts,
            tokens,
            verify_bonus,
            verify_target,
            verify_lengths,
            verify_segments,
            verify_groups,
            self.verify_draft_tokens,
            verify_state,
            verify_rates,
        )
        return output, tokens, state, selected, verify_state


def _stages_engram_on_host(layer) -> bool:
    """Whether ``layer``'s Engram rows are prepared on the host each step.

    HBM-lookup layers (``TPU_DEEPSEEK_V41_ENGRAM_HBM``) keep the host table
    only as the source of their HBM copy; their per-step lookup is one device
    op with nothing for an encoder split to overlap.
    """
    engram = getattr(layer, "engram", None)
    return bool(
        getattr(getattr(engram, "embed_tokens", None), "host_offload", False)
        and not getattr(engram, "uses_hbm_lookup", False)
    )


class _StepHashes:
    """A step's Engram hashes: device hashes for HBM layers, the host path's
    downloaded and gathered ones for the rest. With `eager` (no HBM layer) the
    host gather runs at construction, before the decoder layers, as it always
    did; otherwise on the first host layer's use."""

    def __init__(self, hashes: torch.Tensor, gather_host, *, eager: bool) -> None:
        self.hashes = hashes
        self._gather_host = gather_host
        self._host: torch.Tensor | None = gather_host(hashes) if eager else None

    def for_layer(self, engram) -> torch.Tensor:
        if isinstance(engram, Engram) and engram.uses_hbm_lookup:
            return self.hashes
        if self._host is None:
            self._host = self._gather_host(self.hashes)
        return self._host


class DeepseekV41Model(upstream.DeepseekV4Model):
    # Encoder layer whose host Engram staging overlaps the encoder head on
    # device; derived from host placement. None runs one encoder graph.
    _engram_split_layer: int | None = None
    _engram_first_split_layer: int | None = None
    _gathered_engram_hashes: _StepHashes | None = None
    # Device hashes whose download waits until the encoder head is dispatched.
    _pending_engram_hashes: torch.Tensor | None = None
    _raw_dma_enabled = False
    _engram_prefetch: _EngramPrefetch | None = None
    _current_host_inputs: HostEngramInputs | None = None
    _prefetched_uploads: dict[int, "PreparedEngramUpload"] | None = None
    _hbm_engram_cached: bool | None = None
    _cpu_offloaded_engram_cached: bool | None = None
    # (start, end) -> the Engram modules of those layers (`_record_engram_consumers`).
    _engrams_in_layers: dict[tuple[int, int], list] | None = None
    # Device hashes handed to the stage that runs the HBM Engram layer.
    _stage_engram_hashes: torch.Tensor | None = None
    # The step's token embeddings from the fused Engram prep program.
    _prep_inputs_embeds: torch.Tensor | None = None
    # Token buckets at which DeepseekV41EncoderTailDecoderStage serves steady
    # decode; empty without that stage.
    _fused_decode_sizes: frozenset[int] = frozenset()
    # What the last forward's fused target head sampled and verified from the
    # runner's inputs (`take_fused_target_samples`).
    _fused_target_samples: tuple[torch.Tensor, ...] | None = None
    # The drafter's context-KV write and its KV layer names, run by the fused
    # decode programs (`set_draft_context_kv`), or None.
    _draft_context_kv: tuple[Callable[..., Any], tuple[str, ...]] | None = None
    # Whether the last forward's fused program wrote the draft context KV
    # (`take_draft_context_kv_written`).
    _draft_context_kv_written: bool = False

    @cached_property
    def _zero_target_head_inputs(self) -> dict[int, tuple[torch.Tensor, ...]]:
        """Warmup FUSED_TARGET_HEAD_KEY inputs by token bucket."""
        return {}

    @cached_property
    def _reserved_engrams(self) -> list:
        """Engrams holding a slot ``_reserve_engram_uploads`` picked this step."""
        return []

    @cached_property
    def _window_starts_upload(self) -> dict:
        """Last window-starts upload (TPU_DEEPSEEK_V41_REUSE_WINDOW_STARTS)."""
        return {}

    @cached_property
    def _replay_glue_compiled(self) -> set[tuple]:
        """Forward signatures whose replay glue warmup compiled."""
        return set()

    @cached_property
    def _replay_upload(self) -> dict:
        """Last decoder replay plan tensors (``_replay_rows``, ``_replay_bounds``)."""
        return {}

    @cached_property
    def _hash_download(self) -> "EngramHashDownload":
        from ..common.host_transfer import EngramHashDownload

        return EngramHashDownload()

    def _engrams(self) -> list:
        return [
            layer.engram
            for layer in islice(self.layers, self.start_layer, self.end_layer)
            if isinstance(getattr(layer, "engram", None), Engram)
        ]

    def _hbm_engrams(self) -> list:
        """Engram layers served from HBM (``TPU_DEEPSEEK_V41_ENGRAM_HBM``)."""
        return [engram for engram in self._engrams() if engram.uses_hbm_lookup]

    def _uses_hbm_engram(self) -> bool:
        if self._hbm_engram_cached is None:
            self._hbm_engram_cached = bool(self._hbm_engrams())
        return self._hbm_engram_cached

    def _hbm_stage_hashes(
        self, hashes: torch.Tensor | None, input_ids: torch.Tensor | None
    ) -> torch.Tensor | None:
        """Device hashes for the stage's in-graph HBM lookup, or None.

        Only HBM layers need them; host hashes (host-hashed prompts) are
        uploaded once here, as the out-of-graph lookup used to do. Under
        DP+EP lockstep the token dim is the DP-wide bucket on every rank.
        """
        if hashes is None or not self._uses_hbm_engram():
            return None
        if input_ids is not None and hashes.device != input_ids.device:
            hashes = hashes.to(input_ids.device)
        return hashes.to(torch.int32)

    def _has_cpu_offloaded_engram(self) -> bool:
        # Fixed at construction; asked several times per step.
        if self._cpu_offloaded_engram_cached is None:
            self._cpu_offloaded_engram_cached = any(
                getattr(layer, "engram", None) is not None
                and getattr(layer.engram.embed_tokens, "host_offload", False)
                for layer in islice(self.layers, self.start_layer, self.end_layer)
            )
        return self._cpu_offloaded_engram_cached

    def _embeds_in_engram_prep(self) -> bool:
        """TPU_DEEPSEEK_V41_ENGRAM_PREP_EMBEDS: the step's out-of-graph token
        embedding lookup runs in the fused Engram prep program (one program
        fewer per decode step) when it is a plain row gather of the table."""
        return (
            envs.TPU_DEEPSEEK_V41_ENGRAM_PREP_EMBEDS
            and envs.TPU_DEEPSEEK_V41_ENGRAM_FUSED_PREP
            and self._has_cpu_offloaded_engram()
            and self.engram_hash is not None
            and self.embed_tokens.tp_size == 1
            and type(self.embed_tokens.quant_method) is UnquantizedEmbeddingMethod
        )

    def _host_hash_inputs(self, input_ids, swa_metadata, lookback_token_ids):
        """CPU ``hash_on_host`` arguments for this step, or None.

        Applies only to Host-DRAM Engram tables outside compilation, when the
        runner published host-ready copies (``host_engram.py``). Slices follow
        the device tensors' static shapes, so the host hashes cover exactly the
        device rows.
        """
        if (
            lookback_token_ids is None
            or torch.compiler.is_compiling()
            or not self._has_cpu_offloaded_engram()
        ):
            return None
        host = upstream.get_forward_context().additional_kwargs.get(HOST_ENGRAM_KEY)
        if host is None or not host.can_hash_on_host:
            return None
        if self._raw_dma_enabled and host.all_prompt:
            self._current_host_inputs = host.snapshot(
                input_ids.shape[0],
                lookback_token_ids.shape[0],
                swa_metadata.query_start_loc.shape[0],
            )
        ids = host.input_ids[: input_ids.shape[0]]
        lookback = host.lookback_token_ids[: lookback_token_ids.shape[0]]
        return (
            ids,
            host.positions[: input_ids.shape[0]],
            host.query_start_loc[: swa_metadata.query_start_loc.shape[0]],
            upstream.image_sentinel_mask(ids),
            lookback,
            upstream.image_sentinel_mask(lookback),
        )

    def _fuses_engram_prep(self, input_ids, swa_metadata) -> bool:
        """TPU_DEEPSEEK_V41_ENGRAM_FUSED_PREP: slot write and hash in one op."""
        engram_hash = self.engram_hash
        return (
            envs.TPU_DEEPSEEK_V41_ENGRAM_FUSED_PREP
            and envs.TPU_DEEPSEEK_V41_ENGRAM_INT32_SLOT_WRITE
            and engram_hash.use_slot_cache
            and engram_hash.fuses_dead_masks(input_ids)
            and swa_metadata.seq_lens.shape[0] > 0
            # The op derives the slots from the SWA block tables and the bound
            # SWA cache's page size; without them the step takes the eager path.
            and swa_metadata.block_tables is not None
            and engram_hash.swa_cache_module.kv_cache is not None
        )

    def _prepare_engram(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        lookback_token_ids: torch.Tensor | None,
        *,
        stage: str = "full",
        skip_lookup: bool = False,
        embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """The step's Engram hashes and keep mask. With ``embedding`` (the
        token embedding table), a step that takes the fused prep also leaves
        its token embeddings in ``_prep_inputs_embeds``."""
        engram_hashes: torch.Tensor | None = None
        engram_mask: torch.Tensor | None = None
        if (
            stage != "decoder"
            and self.engram_hash is not None
            and input_ids is not None
            and upstream.is_forward_context_available()
        ):
            attn_metadata = upstream.get_forward_context().attn_metadata
            if isinstance(attn_metadata, list):
                attn_metadata = attn_metadata[upstream.dbo_current_ubatch_id()]
            if isinstance(attn_metadata, dict) and self.engram_hash.ensure_cache():
                assert self.engram_swa_prefix is not None
                swa_metadata = attn_metadata[self.engram_swa_prefix]
                # Image-span tokens are dead: they break n-grams (hash op
                # takes True=dead) and their gate is zeroed (Engram.forward
                # takes True=keep).
                if skip_lookup:
                    # `Engram.embed` only reads `hash_ids.shape[0]` (`self._ready_rows(
                    # hash_ids.shape[0])`) after `prepare_embeddings` has populated
                    # `staged_rows` outside the compiled stage.
                    engram_mask = ~upstream.image_sentinel_mask(input_ids)
                    num_layers = int(self.engram_hash.multipliers.shape[0])
                    engram_hashes = input_ids[:, None, None].expand(-1, num_layers, 1)
                    assert engram_hashes.shape[0] == input_ids.shape[0]
                    return engram_hashes, engram_mask
                if lookback_token_ids is None:
                    if not self.engram_hash.use_slot_cache:
                        raise NotImplementedError(
                            "engram needs `lookback_token_ids` from the model "
                            "runner (the DBO/ubatch wrapper drops model kwargs)"
                        )
                    num_reqs = swa_metadata.seq_lens.shape[0]
                    lookback_token_ids = input_ids.new_full(
                        (num_reqs, self.engram_hash.lookback_depth), -1
                    )
                host = self._host_hash_inputs(
                    input_ids, swa_metadata, lookback_token_ids
                )
                if host is not None:
                    prefetched = self._engram_prefetch
                    self._engram_prefetch = None
                    current = self._current_host_inputs
                    if (
                        prefetched is not None
                        and current is not None
                        and prefetched.inputs.matches(current)
                    ):
                        engram_hashes = prefetched.hashes
                        self._prefetched_uploads = prefetched.uploads
                        logger.info_once("[DSV41] Engram next-prompt prefetch matched")
                    else:
                        engram_hashes = self.engram_hash.hash_on_host(*host)
                    engram_mask = ~upstream.image_sentinel_mask(host[0])
                elif self._fuses_engram_prep(input_ids, swa_metadata):
                    prep_args = (
                        input_ids,
                        positions,
                        swa_metadata.query_start_loc,
                        lookback_token_ids,
                        swa_metadata.block_tables,
                        swa_metadata.seq_lens.shape[0],
                        self.engram_hash.swa_cache_module.kv_cache.shape[1],
                    )
                    if embedding is None:
                        engram_hashes, engram_mask = self.engram_hash.fused_prep(
                            *prep_args
                        )
                    else:
                        engram_hashes, engram_mask, self._prep_inputs_embeds = (
                            self.engram_hash.fused_prep_and_embed(embedding, *prep_args)
                        )
                else:
                    image_mask = upstream.image_sentinel_mask(input_ids)
                    engram_mask = ~image_mask
                    # The fused hash derives the dead masks from the ids
                    # itself, so the mask programs do not run ahead of it.
                    fuse_masks = self.engram_hash.fuses_dead_masks(input_ids)
                    engram_hashes = self.engram_hash(
                        input_ids,
                        positions,
                        swa_metadata.query_start_loc,
                        None if fuse_masks else image_mask,
                        lookback_token_ids,
                        None
                        if fuse_masks
                        else upstream.image_sentinel_mask(lookback_token_ids),
                        (
                            engram_cache_slots
                            if envs.TPU_DEEPSEEK_V41_ENGRAM_INT32_SLOT_WRITE
                            and positions.device.type != "cpu"
                            else _cache_slots
                        )(
                            self.engram_hash.swa_cache_module.kv_cache,
                            swa_metadata,
                            positions,
                        ),
                        _block_table(swa_metadata),
                    )
            elif not self.engram_dp_shared_memory and upstream.get_engram_dp_size() > 1:
                # DP-sharded lookups are collective, so a replica skipping the
                # hash still has to reach them.
                engram_hashes, engram_mask = self.engram_hash.dummy_hashes(input_ids)
            if engram_hashes is not None and not skip_lookup:
                if self._defers_hash_download(engram_hashes, stage):
                    # Enqueue the device hash, then let the encoder head
                    # dispatch before the blocking download; the split
                    # encoder downloads it after the head.
                    synchronize_tensors((engram_hashes,), wait=False)
                    self._pending_engram_hashes = engram_hashes
                    logger.info_once(
                        "[DSV41] Engram hash download follows the encoder head"
                    )
                    return engram_hashes, engram_mask
                gathered_hashes = self._gather_engram_hashes(engram_hashes)
                end_layer = (
                    getattr(self, "_ced_boundary", self.end_layer)
                    if stage == "encoder"
                    else self.end_layer
                )
                split = getattr(self, "_engram_split_layer", None)
                if stage == "encoder" and split is not None:
                    # Stage later segments after their preceding graphs
                    # have been enqueued.
                    self._gathered_engram_hashes = gathered_hashes
                    first_split = self._engram_first_split_layer
                    end_layer = first_split if first_split is not None else split
                self._stage_engram_layers(self.start_layer, end_layer, gathered_hashes)
        return engram_hashes, engram_mask

    def _gather_engram_hashes(self, engram_hashes: torch.Tensor) -> _StepHashes:
        # Gather all Engram rows before entering the decoder layers.
        # One gather feeds every layer sharing the DP-split table.
        # HBM layers take the device hashes (their lookup gathers the
        # node's hashes itself). Host layers download and gather them
        # once: up front when no layer is on HBM, else when the first
        # host layer is staged, after the layers before it are enqueued.
        # Idle/decode replicas may hash on device while a prefill
        # replica hashes on host, so all use the CPU collective.
        return _StepHashes(
            engram_hashes,
            self._gather_host_hashes,
            eager=not self._uses_hbm_engram(),
        )

    def _gather_host_hashes(self, engram_hashes: torch.Tensor) -> torch.Tensor:
        """The host Engram path's hashes: downloaded and node-gathered."""
        if self._has_cpu_offloaded_engram():
            engram_hashes = self._hash_download.copy_to_host(engram_hashes)
        return gather_host_engram_hashes(
            engram_hashes,
            dp_shared_memory=self.engram_dp_shared_memory,
            gather_fn=upstream.gather_engram_hashes,
        )

    def _defers_hash_download(self, engram_hashes: torch.Tensor, stage: str) -> bool:
        """Whether the split encoder head may dispatch before the hash download.

        Only device hashes of host tables are downloaded, and only a head that
        stages no Engram layer can run without them. A DP-shared table gathers
        hashes without a collective, so no replica reorders one.
        """
        first_split = self._engram_first_split_layer
        return (
            stage == "encoder"
            and self._engram_split_layer is not None
            and first_split is not None
            and engram_hashes.device.type != "cpu"
            and self.engram_dp_shared_memory
            and self._has_cpu_offloaded_engram()
            and all(
                getattr(layer, "engram", None) is None
                for layer in islice(self.layers, self.start_layer, first_split)
            )
        )

    def _reserve_engram_uploads(self, start_layer: int, end_layer: int) -> None:
        """Pick each segment Engram's upload slot before the step's hashes
        (gathered lazily, or still pending) reach the host.

        A DP-shared table's node gather keeps the hashes' token count (no
        collective), so the slot is known ahead of the hash download.
        """
        if not self.engram_dp_shared_memory:
            return
        step_hashes = self._gathered_engram_hashes
        hashes = (
            self._pending_engram_hashes if step_hashes is None else step_hashes.hashes
        )
        if hashes is None:
            return
        prefetched = self._prefetched_uploads or {}
        for layer in islice(self.layers, start_layer, end_layer):
            engram = getattr(layer, "engram", None)
            if (
                isinstance(engram, Engram)
                and _stages_engram_on_host(layer)
                and engram.embed_tokens.dp_size == 1
                and engram.layer_hash_index not in prefetched
            ):
                engram.reserve_prepared_upload(hashes.shape[0])
                self._reserved_engrams.append(engram)

    def _drop_engram_reservations(self) -> None:
        """Forget the slots a failed forward reserved and did not stage."""
        for engram in self._reserved_engrams:
            engram.drop_reserved_upload()
        self._reserved_engrams.clear()

    def _stage_engram_layers(
        self,
        start_layer: int,
        end_layer: int,
        step_hashes: _StepHashes | None,
    ) -> None:
        """Prepare each Engram in the segment before its graph is dispatched."""
        if step_hashes is not None:
            for layer in islice(self.layers, start_layer, end_layer):
                engram = getattr(layer, "engram", None)
                if engram is not None:
                    gathered_hashes = step_hashes.for_layer(engram)
                    if (
                        isinstance(engram, Engram)
                        and _stages_engram_on_host(layer)
                        and engram.embed_tokens.dp_size == 1
                    ):
                        upload = (
                            self._prefetched_uploads.pop(engram.layer_hash_index, None)
                            if self._prefetched_uploads is not None
                            else None
                        )
                        if upload is None:
                            upload = engram.start_prepared_embeddings(
                                gathered_hashes[:, engram.layer_hash_index]
                            )
                        engram.activate_prepared_embeddings(
                            gathered_hashes.shape[0], upload
                        )
                    else:
                        engram.prepare_embeddings(
                            gathered_hashes[:, engram.layer_hash_index]
                        )

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
    ):
        if not self._raw_dma_enabled:
            return self._forward_impl(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                lookback_token_ids,
            )
        self._current_host_inputs = None
        self._prefetched_uploads = None
        output = self._forward_impl(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids,
        )
        self._record_engram_consumers(self.start_layer, self.end_layer, output)
        self._prefetch_next_prompt()
        return output

    def _record_engram_consumers(self, start: int, end: int, output) -> None:
        if not self._raw_dma_enabled:
            return
        if self._engrams_in_layers is None:
            self._engrams_in_layers = {}
        engrams = self._engrams_in_layers.get((start, end))
        if engrams is None:
            engrams = self._engrams_in_layers[start, end] = [
                layer.engram
                for layer in islice(self.layers, start, end)
                if isinstance(layer.engram, Engram)
            ]
        uploads = [
            engram._active_upload
            for engram in engrams
            if engram._active_upload is not None
            and engram._active_upload.needs_consumer
        ]
        if not uploads:
            return
        if isinstance(output, upstream.IntermediateTensors):
            output = output.tensors
        tensors = [
            value for value in tree_leaves(output) if isinstance(value, torch.Tensor)
        ]
        synchronize_tensors(tensors, wait=False)
        for upload in uploads:
            upload.record_consumers(tensors)

    def _prefetch_next_prompt(self) -> None:
        current = self._current_host_inputs
        self._engram_prefetch = None
        if current is None or not current.all_prompt or current.next_prompt is None:
            return
        end = self._ced_boundary if self._ced_enabled else self.end_layer
        engrams = [
            layer.engram
            for layer in islice(self.layers, self.start_layer, end)
            if isinstance(layer.engram, Engram) and _stages_engram_on_host(layer)
        ]
        # Predicting work must never introduce an unmatched DP collective.
        if not engrams or any(engram.embed_tokens.dp_size != 1 for engram in engrams):
            return
        following = current.next_prompt(current)
        if following is None:
            return
        assert self.engram_hash is not None
        hashes = self.engram_hash.hash_on_host(
            following.input_ids,
            following.positions,
            following.query_start_loc,
            upstream.image_sentinel_mask(following.input_ids),
            following.lookback_token_ids,
            upstream.image_sentinel_mask(following.lookback_token_ids),
        )
        uploads = {
            engram.layer_hash_index: engram.start_prepared_embeddings(
                hashes[:, engram.layer_hash_index]
            )
            for engram in engrams
        }
        self._engram_prefetch = _EngramPrefetch(following, hashes, uploads)

    def _forward_impl(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
    ):
        self._fused_target_samples = None
        self._draft_context_kv_written = False
        if (
            inputs_embeds is None
            and input_ids is not None
            and input_ids.device.type == "tpu"
            and self.parallel_config.data_parallel_size > 1
        ):
            # TP1/DP8 full-graph compilation can misinterpret the BF16 tiles
            # of the unsharded embedding lookup. The same lookup is exact
            # outside the graph, and as the plain row gather the small Engram
            # prep program runs (test_dsv41_v2_engram_fused_prep.py compares it
            # bitwise with the eager lookup). Materialize it before either
            # compiled stage; retain input_ids for Engram hashing and
            # token-based MoE routing.
            embedding_in_prep = self._embeds_in_engram_prep()
            if not embedding_in_prep:
                inputs_embeds = self.embed_input_ids(input_ids)
                # Enqueue the lookup without blocking CPU Engram preparation
                # behind the previous chunk. The compiled stage consumes its
                # device buffer.
                synchronize_tensors((inputs_embeds,), wait=False)
        else:
            embedding_in_prep = False
        if self._ced_enabled or getattr(self, "_prefix_replay", False):
            context = upstream.get_forward_context()
            metadata = context.attn_metadata
            first = (
                next(iter(metadata.values())) if isinstance(metadata, dict) else None
            )
            # Upload window bounds before Engram's blocking hash D2H.
            encoder_context = _with_window_starts(
                context,
                first,
                positions,
                self._window_starts_upload
                if envs.TPU_DEEPSEEK_V41_REUSE_WINDOW_STARTS
                else None,
            )
        if self._ced_enabled:
            # The decoder bucket depends only on scheduling metadata: start the
            # DP agreement now and wait for it after the encoder is enqueued.
            plan = (
                plan_decoder_replay(
                    first,
                    self._ced_window,
                    positions.shape[0],
                    self._ced_compile_sizes,
                )
                # pyrefly: ignore[unbound-name]
                if first is not None
                else None
            )
            finish_plan = (
                start_decoder_replay_coordination(
                    plan,
                    positions.shape[0],
                    fuse=self._votes_to_fuse(plan, first, positions.shape[0]),
                    compile_sizes=self._ced_compile_sizes,
                    # Every rank's vote needs identity replay (_replays_in_place).
                    fused_sizes=(
                        self._fused_decode_sizes
                        if envs.TPU_DEEPSEEK_V41_CED_IDENTITY_REPLAY
                        else ()
                    ),
                    decode_only_rows=context.additional_kwargs.get(
                        DP_DECODE_ONLY_ROWS_KEY
                    ),
                )
                # pyrefly: ignore[unbound-name]
                if context.dp_metadata is not None
                else lambda: plan
            )
        offload_engram = self._has_cpu_offloaded_engram()
        # Rows a failed earlier step left behind must not serve this one.
        self._prep_inputs_embeds = None
        if offload_engram:
            input_ids_prep = (
                input_ids.to(torch.int64)
                if self.use_native_mega_moe
                and input_ids is not None
                and input_ids.device.type == "cpu"
                else input_ids
            )
            prepared_hashes, _ = self._prepare_engram(
                input_ids_prep,
                positions,
                lookback_token_ids,
                stage="encoder" if self._ced_enabled else "full",
                embedding=self.embed_tokens.weight if embedding_in_prep else None,
            )
            self._engram_prepared_outside_stage = True
            self._stage_engram_hashes = self._hbm_stage_hashes(
                prepared_hashes, input_ids
            )
        if embedding_in_prep:
            inputs_embeds, self._prep_inputs_embeds = self._prep_inputs_embeds, None
            if inputs_embeds is None:
                # The step did not take the fused prep (a prompt step).
                inputs_embeds = embedding_rows(self.embed_tokens.weight, input_ids)
            synchronize_tensors((inputs_embeds,), wait=False)
        try:
            if not self._ced_enabled and not getattr(self, "_prefix_replay", False):
                return self.full_stage(
                    input_ids,
                    positions,
                    intermediate_tensors,
                    inputs_embeds,
                    lookback_token_ids,
                    engram_hashes=self._stage_engram_hashes,
                )
            if not self._ced_enabled:
                # Full forward uses the same bounded-replay window upload.
                # pyrefly: ignore[unbound-name]
                with override_forward_context(encoder_context):
                    return self.full_stage(
                        input_ids,
                        positions,
                        intermediate_tensors,
                        inputs_embeds,
                        lookback_token_ids,
                        engram_hashes=self._stage_engram_hashes,
                    )
            # The decoder's plan and context need only scheduling metadata:
            # the split encoder builds them while the device runs its head.
            early_plan: _DecoderPlan | None = None
            fused = False
            # CED/replay locals are initialized before Engram preparation.
            # pyrefly: ignore[unbound-name]
            with override_forward_context(encoder_context):
                if getattr(self, "_engram_split_layer", None) is None:
                    encoded = self.encoder_stage(
                        input_ids,
                        positions,
                        intermediate_tensors,
                        inputs_embeds,
                        lookback_token_ids,
                        engram_hashes=self._stage_engram_hashes,
                    )
                else:

                    def plan_decoder():
                        nonlocal early_plan
                        # pyrefly: ignore[unbound-name]
                        early_plan = self._plan_decoder(
                            finish_plan(), first, metadata, positions
                        )

                    def fuse_decoder() -> _DecoderFusion | None:
                        nonlocal fused
                        # pyrefly: ignore[unbound-name]
                        fusion = self._decoder_fusion(
                            early_plan, context, encoder_context, positions, first
                        )
                        fused = fusion is not None and fusion.serves
                        return fusion

                    encoded = self._forward_split_encoder(
                        input_ids,
                        positions,
                        intermediate_tensors,
                        inputs_embeds,
                        lookback_token_ids,
                        after_head=plan_decoder,
                        fuse_decoder=fuse_decoder if self._fused_decode_sizes else None,
                    )
            self._record_engram_consumers(
                self.start_layer,
                self.end_layer if fused else self._ced_boundary,
                encoded,
            )
        finally:
            self._engram_prepared_outside_stage = False
            self._gathered_engram_hashes = None
            self._pending_engram_hashes = None
            self._stage_engram_hashes = None
            self._drop_engram_reservations()
        # Match the runner's convention for compiled backends that wrap the
        # model result in a single-element output list.
        if isinstance(encoded, (list, tuple)) and len(encoded) == 1:
            encoded = encoded[0]
        if fused:
            # The decoder replayed every row in place: its output is final.
            logger.info_once("CED encoder tail and decoder ran as one program")
            if isinstance(encoded, (list, tuple)) and len(encoded) == 2:
                dec_hidden, dec_aux = encoded
                return dec_hidden, list(dec_aux)
            return encoded
        if len(encoded) == 3:
            hidden, pre_mix, encoder_aux = encoded
        else:
            hidden, pre_mix = encoded
            encoder_aux = []
        # pyrefly: ignore[unbound-name]
        if context.dp_metadata is not None and hidden.device.type == "tpu":
            # Enqueue the encoder before waiting for the other DP replicas.
            synchronize_tensors((hidden, pre_mix, *encoder_aux), wait=False)
        decoder_plan = (
            early_plan
            if early_plan is not None
            # pyrefly: ignore[unbound-name]
            else self._plan_decoder(finish_plan(), first, metadata, positions)
        )
        plan = decoder_plan.plan
        if plan is not None and plan.padded_num_tokens == 0:
            # The scheduler ignores logits for incomplete prefills. The
            # encoder has still published every global KV row for this chunk;
            # skip the inter-stage SP all-gather when no decoder replay runs.
            zero_hidden = hidden.new_zeros(
                (positions.shape[0], self.config.hidden_size)
            )
            aux_layers = getattr(self, "aux_hidden_state_layers", ())
            if aux_layers:
                return zero_hidden, [zero_hidden for _ in aux_layers]
            return zero_hidden
        if self._stage_uses_sequence_parallel("encoder"):
            # Outside the compiled stages: the replay plan indexes full rows.
            hidden = upstream.sp_all_gather(hidden)[: positions.shape[0]]
            pre_mix = upstream.sp_all_gather(pre_mix)[: positions.shape[0]]
            if hidden.device.type == "tpu":
                # Materialize the eager inter-stage SP all-gather before
                # slicing and launching the compiled decoder stage so
                # DEFER_AND_FUSE does not fuse both stages across the boundary.
                synchronize_tensors((hidden, pre_mix))

        in_place = False
        if plan is None:
            # pyrefly: ignore[unbound-name]
            decoder_metadata = metadata
            decoder_positions, decoder_ids = positions, input_ids
            decoder_hidden, decoder_mix = hidden, pre_mix
            requests = first.seq_lens.shape[0] if first is not None else 1
            replay_starts = positions.new_zeros(requests)
            placement = None
            decoder_padding = (
                torch.arange(positions.shape[0], device=positions.device)
                >= first.query_start_loc[-1]
                if first is not None
                else torch.zeros_like(positions, dtype=torch.bool)
            )
        else:
            in_place = decoder_plan.in_place
            placement = decoder_plan.placement
            if decoder_plan.gather is None:
                decoder_positions, decoder_ids = positions, input_ids
                decoder_hidden, decoder_mix = hidden, pre_mix
            else:
                decoder_positions, decoder_ids, decoder_hidden, decoder_mix = (
                    gather_replay_inputs(
                        decoder_plan.gather, positions, input_ids, hidden, pre_mix
                    )
                )
            replay_starts = decoder_plan.replay_starts
            decoder_padding = decoder_plan.decoder_padding
            decoder_metadata = decoder_plan.metadata
            if decoder_metadata is None:
                decoder_metadata = _decoder_metadata(
                    # pyrefly: ignore[unbound-name]
                    metadata,
                    decoder_positions,
                    decoder_plan.bounds,
                )
        decoder_context = replace(
            context,
            dp_metadata=(
                replace(
                    context.dp_metadata,
                    num_tokens_across_dp_cpu=uniform_num_tokens_across_dp(
                        context.dp_metadata.num_tokens_across_dp_cpu,
                        decoder_positions.shape[0],
                    ),
                    local_sizes=None,
                )
                if context.dp_metadata is not None
                else None
            ),
            attn_metadata=decoder_metadata,
            is_padding=decoder_padding,
            additional_kwargs={
                **context.additional_kwargs,
                "deepseek_v41_replay_starts": replay_starts,
                "token_padding_mask": decoder_padding,
            },
        )
        with override_forward_context(decoder_context):
            output = self.decoder_stage(
                decoder_ids,
                decoder_positions,
                inputs_embeds=decoder_hidden,
                encoder_pre_mix=decoder_mix,
            )
        if isinstance(output, (list, tuple)) and len(output) == 1:
            output = output[0]
        if plan is None and positions.device.type == "tpu":
            # Warmup's full-bucket forwards compile here; afterwards (idle DP
            # dummy batches) it is a set lookup.
            self._precompile_replay_glue(positions, input_ids, hidden, pre_mix, output)
        total_rows = positions.shape[0]
        # An identity or in-place plan leaves the decoder output in original
        # row order: skip the scatter back. The plan itself still fed the
        # decoder its query bounds and replay starts above.
        identity = plan is not None and (
            in_place
            or (
                plan.padded_num_tokens == total_rows
                and plan.indices == tuple(range(total_rows))
            )
        )
        if identity:
            # Serving evidence that steady decode takes the scatter-free path.
            logger.info_once("CED decoder replay is identity; skip scatter")
        if placement is None or identity:
            if isinstance(output, (list, tuple)) and len(output) == 2:
                dec_hidden, dec_aux = output
                return dec_hidden, [*encoder_aux, *dec_aux]
            if encoder_aux:
                return output, list(encoder_aux)
            return output
        if isinstance(output, (list, tuple)) and len(output) == 2:
            dec_hidden, *dec_aux = place_decoder_rows(placement, output[0], *output[1])
            return dec_hidden, [*encoder_aux, *dec_aux]
        (output,) = place_decoder_rows(placement, output)
        if encoder_aux:
            return output, list(encoder_aux)
        return output

    def _plan_decoder(self, plan, first, metadata, positions) -> "_DecoderPlan":
        """The decoder inputs that follow from the replay plan and the step's
        scheduling metadata alone: all but the gather of encoder rows."""
        if plan is None or plan.padded_num_tokens == 0:
            return _DecoderPlan(plan)
        bounds_cpu = getattr(first, "query_start_loc_cpu", None)
        in_place = _replays_in_place(
            plan, positions.shape[0], bounds_cpu[-1] if bounds_cpu else None
        )
        placement = gather = None
        if not in_place:
            placement, gather = _replay_rows(plan, positions, self._replay_upload)
        # In place, every kept row replays where it is (steady decode: the live
        # rows lead the token bucket): gathering and scattering by the identity
        # only copies rows. Rows past the plan's query bounds stay decoder
        # padding, as on the full-bucket path; their outputs (hidden and aux)
        # are unspecified, not zeroed.
        bounds, replay_starts, decoder_padding = _replay_bounds(
            plan, positions, self._replay_upload
        )
        return _DecoderPlan(
            plan,
            in_place,
            placement,
            gather,
            bounds,
            replay_starts,
            decoder_padding,
            # A gathering plan's positions exist once the encoder ran; a fused
            # program runs the decoder under the encoder's metadata.
            None
            if gather is not None or plan.fused
            else _decoder_metadata(metadata, positions, bounds),
        )

    def _votes_to_fuse(self, plan, first, num_tokens: int) -> bool:
        """Whether this rank can run the step's encoder tail and decoder as
        one program: its decoder would replay every row in place once the
        DP-coordinated decoder bucket is the token bucket."""
        if plan is None or num_tokens not in self._fused_decode_sizes:
            return False
        bounds_cpu = getattr(first, "query_start_loc_cpu", None)
        return _replays_in_place(
            replace(plan, padded_num_tokens=num_tokens),
            num_tokens,
            bounds_cpu[-1] if bounds_cpu else None,
        )

    def _decoder_fusion(
        self, decoder_plan, context, encoder_context, positions, first
    ) -> _DecoderFusion | None:
        """The encoder-tail + decoder program for this step, if any.

        A coordinated plan says whether every DP rank fused. A forward without
        host metadata is startup warmup on every rank (the runner gives idle
        serving ranks empty metadata instead): there it compiles at each of
        its buckets beside the split stages, which serve every other step.
        """
        num_tokens = positions.shape[0]
        plan = decoder_plan.plan if decoder_plan is not None else None
        if plan is not None:
            if not plan.fused:
                return None
            assert decoder_plan.in_place
            replay_starts = decoder_plan.replay_starts
            padding = decoder_plan.decoder_padding
        elif (
            num_tokens in self._fused_decode_sizes
            and getattr(first, "query_start_loc_cpu", None) is None
        ):
            requests = first.seq_lens.shape[0] if first is not None else 1
            replay_starts = positions.new_zeros(requests)
            padding = (
                torch.arange(num_tokens, device=positions.device)
                >= first.query_start_loc[-1]
                if first is not None
                else torch.zeros_like(positions, dtype=torch.bool)
            )
        else:
            return None
        # The decoder's in-place context (see _forward_impl): its attention
        # metadata equals the encoder's, row for row.
        fused_context = replace(
            encoder_context,
            dp_metadata=(
                replace(
                    context.dp_metadata,
                    num_tokens_across_dp_cpu=uniform_num_tokens_across_dp(
                        context.dp_metadata.num_tokens_across_dp_cpu, num_tokens
                    ),
                    local_sizes=None,
                )
                if context.dp_metadata is not None
                else None
            ),
            is_padding=padding,
            additional_kwargs={
                **encoder_context.additional_kwargs,
                "deepseek_v41_replay_starts": replay_starts,
                "token_padding_mask": padding,
            },
        )
        return _DecoderFusion(fused_context, serves=plan is not None)

    @contextlib.contextmanager
    def _fused_decode_compile_sizes(self):
        """Compile the encoder-tail + decoder program only at its buckets."""
        config = self._compilation_config
        saved = config.compile_sizes
        config.compile_sizes = sorted(self._fused_decode_sizes)
        try:
            yield
        finally:
            config.compile_sizes = saved

    def _precompile_replay_glue(self, positions, input_ids, hidden, pre_mix, output):
        """Compile the replay gather and placement for every decoder bucket.

        Warmup runs the decoder at the full bucket without a plan, so serving
        would otherwise compile each (token bucket, decoder bucket) pair of a
        narrowed replay on first use while every DP rank waits. Runs once per
        forward signature, on zero tensors shaped like this forward's.
        """
        num_tokens = positions.shape[0]
        outputs = (
            [output[0], *output[1]]
            if isinstance(output, (list, tuple)) and len(output) == 2
            else [output]
        )
        # The regions also key on arity and dtypes: a forward whose outputs
        # differ (aux hidden states set later) compiles its own.
        key = (
            num_tokens,
            input_ids is None,
            tuple((t.dtype, t.shape[-1]) for t in outputs),
        )
        if key in self._replay_glue_compiled:
            return
        self._replay_glue_compiled.add(key)
        inputs = [
            None if t is None else torch.zeros_like(t)
            for t in (positions, input_ids, hidden, pre_mix)
        ]
        placement = positions.new_zeros(num_tokens, dtype=torch.int64)
        for rows in decoder_buckets(num_tokens, self._ced_compile_sizes):
            gather = positions.new_zeros(rows, dtype=torch.int64)
            gather_replay_inputs(gather, *inputs)
            place_decoder_rows(
                placement, *(t.new_zeros((rows, t.shape[-1])) for t in outputs)
            )

    def _forward_split_encoder(
        self,
        input_ids,
        positions,
        intermediate_tensors,
        inputs_embeds,
        lookback_token_ids,
        *,
        after_head: Callable[[], None] | None = None,
        fuse_decoder: Callable[[], _DecoderFusion | None] | None = None,
    ):
        """Enqueue each encoder segment before staging the next Engram layer.

        Without an early split (no host-staged Engram before the tail split,
        e.g. layer 1 served from HBM) the head runs straight to the tail split.
        ``after_head`` runs once the head is enqueued, ahead of the blocking
        Engram hash download that waits for the device. ``fuse_decoder``
        (after ``after_head``) may run the tail with the decoder as one
        program; its output is then the decoder's.
        """
        first_split = self._engram_first_split_layer
        split = cast(int, self._engram_split_layer)
        carry = self.encoder_head_stage(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids,
            engram_hashes=self._stage_engram_hashes,
        )
        synchronize_tensors(carry, wait=False)
        self._record_engram_consumers(
            self.start_layer, split if first_split is None else first_split, carry
        )
        if after_head is not None:
            after_head()
        # The fusion choice and the Engram upload slots need no hashes: made
        # before the hash download, they leave the download-to-dispatch link
        # to the row staging and the stage call.
        fusion = fuse_decoder() if fuse_decoder is not None else None
        self._reserve_engram_uploads(
            split if first_split is None else first_split, self._ced_boundary
        )
        if self._pending_engram_hashes is not None:
            self._gathered_engram_hashes = self._gather_engram_hashes(
                self._pending_engram_hashes
            )
            self._pending_engram_hashes = None
        if first_split is not None:
            self._stage_engram_layers(first_split, split, self._gathered_engram_hashes)
            carry = self.encoder_middle_stage(input_ids, positions, *carry)
            synchronize_tensors(carry, wait=False)
            self._record_engram_consumers(first_split, split, carry)
        hidden, residual, post_mix, res_mix, pre_mix = carry
        self._stage_engram_layers(
            split, self._ced_boundary, self._gathered_engram_hashes
        )
        tail_inputs = (input_ids, positions, hidden, residual, post_mix, res_mix)
        if fusion is not None and fusion.serves:
            # Every rank picks the same program (the head's collectives need
            # all of them): the runner hands the head's inputs on DP-agreed
            # values only (TPUModelRunner._fused_target_head_step).
            head = self._fused_target_head_inputs(fusion.context, positions)
            # The compile sizes matter here too: a later warmup retrace resets
            # the stage, whose first serving call then traces it again.
            with (
                override_forward_context(fusion.context),
                self._fused_decode_compile_sizes(),
            ):
                if head is None:
                    output = self.encoder_tail_decoder_stage(*tail_inputs, pre_mix)
                else:
                    head_stage = self.encoder_tail_decoder_head_stage
                    assert head_stage is not None  # _fused_target_head_inputs
                    output, *samples = head_stage(*tail_inputs, pre_mix, *head)
                    self._fused_target_samples = tuple(samples)
            self._draft_context_kv_written = self._draft_context_kv is not None
            self._record_engram_consumers(split, self.end_layer, output)
            return output
        output = self.encoder_tail_stage(*tail_inputs, pre_mix)
        self._record_engram_consumers(split, self._ced_boundary, output)
        if fusion is not None:
            with (
                override_forward_context(fusion.context),
                self._fused_decode_compile_sizes(),
            ):
                self.encoder_tail_decoder_stage(*tail_inputs, pre_mix)
                head_stage = self.encoder_tail_decoder_head_stage
                if (
                    head_stage is not None
                    and positions.shape[0] in self.fused_target_head_sizes()
                ):
                    # Model-owned zeros: no other program takes them.
                    head_stage(
                        *tail_inputs,
                        pre_mix,
                        *self._warmup_target_head_inputs(positions),
                    )
        return output

    def set_target_heads(self, heads: "VocabParallelHeads") -> None:
        """Hand the built vocab-parallel heads to the fused target head."""
        stage = self.encoder_tail_decoder_head_stage
        if stage is None:
            return
        unsupported = [
            n
            for n in self._fused_target_head_buckets()
            if not heads.supports_target_rows(n)
        ]
        if unsupported:
            # Before any compile: no step then samples in the fused program.
            self.encoder_tail_decoder_head_stage = None
            logger.warning(
                "The fused decode program does not sample the target rows: the "
                "vocab-parallel head cannot sample %s rows on %d ranks",
                unsupported,
                heads.world,
            )
            return
        stage.target_heads = heads
        logger.info("The fused decode program samples and verifies the target rows")

    def fused_target_head_sizes(self) -> frozenset[int]:
        """The token buckets at which a steady decode step may sample its
        target rows in the fused program (`_fused_target_head_inputs`): the
        smallest fused bucket only, so the head adds one executable. Served
        DP8 AgentX decode steps with at most three busy ranks run there."""
        stage = self.encoder_tail_decoder_head_stage
        if stage is None or stage.target_heads is None:
            return frozenset()
        return self._fused_target_head_buckets()

    def _fused_target_head_buckets(self) -> frozenset[int]:
        return frozenset({min(self._fused_decode_sizes)})

    def _fused_target_head_inputs(
        self, context, positions: torch.Tensor
    ) -> tuple[torch.Tensor, ...] | None:
        """The runner's FUSED_TARGET_HEAD_KEY inputs for this fused step, or
        None (the plain fused program)."""
        head = context.additional_kwargs.get(FUSED_TARGET_HEAD_KEY)
        if head is None:
            return None
        if self.encoder_tail_decoder_head_stage is None:
            raise RuntimeError("fused target head inputs without the fused head")
        if head[0].shape[0] != positions.shape[0]:
            raise ValueError(
                f"fused target head inputs of {head[0].shape[0]} rows at a "
                f"{positions.shape[0]}-token bucket"
            )
        return head

    def _warmup_target_head_inputs(
        self, positions: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """FUSED_TARGET_HEAD_KEY inputs of greedy zero rows at the bucket of
        ``positions``, to compile the fused head program during warmup."""
        num_tokens = positions.shape[0]
        zeros = self._zero_target_head_inputs.get(num_tokens)
        if zeros is None:
            stage = self.encoder_tail_decoder_head_stage
            assert stage is not None
            zeros = zero_target_head_inputs(
                num_tokens, stage.verify_draft_tokens, positions.device
            )
            self._zero_target_head_inputs[num_tokens] = zeros
        return zeros

    def set_draft_context_kv(
        self, write: Callable[..., Any], layer_names: Sequence[str]
    ) -> bool:
        """Have the fused decode programs write the drafter's context KV.

        ``write(aux_hidden_states, positions, metadata)`` is the drafter's
        context-KV write; ``metadata`` holds this step's attention metadata of
        ``layer_names`` (the draft's KV layers), in order. It reads only the
        fused program's own aux hidden states, its positions and the step's
        metadata, so every rank's program, idle ranks' included, writes it
        and the drafter runs no program of its own for it on those steps
        (`take_draft_context_kv_written`). Call it before the fused stages
        trace. Returns whether it was taken."""
        if (
            not self._fused_decode_sizes
            or not envs.TPU_DEEPSEEK_V41_FUSED_DRAFT_CONTEXT_KV
            or not all(layer_names)
        ):
            return False
        if upstream.get_tensor_model_parallel_world_size() != 1:
            # Sequence-parallel stages hand the decoder sharded positions.
            return False
        self._draft_context_kv = (write, tuple(layer_names))
        logger.info("The fused decode program writes the draft context KV")
        return True

    def _write_draft_context_kv(self, output, positions: torch.Tensor) -> None:
        """Run the drafter's context-KV write on this program's aux hidden
        states (`set_draft_context_kv`); traced inside the fused stages."""
        if self._draft_context_kv is None:
            return
        write, layer_names = self._draft_context_kv
        assert isinstance(output, (list, tuple)) and len(output) == 2, (
            "the fused decode program returns no aux hidden states"
        )
        metadata = upstream.get_forward_context().attn_metadata
        missing = [n for n in layer_names if n not in metadata]
        if missing:
            raise RuntimeError(
                f"No attention metadata for draft KV layers {missing}; the draft "
                "layers must own a KV cache group of their own."
            )
        write(output[1], positions, tuple(metadata[n] for n in layer_names))

    def take_draft_context_kv_written(self) -> bool:
        """Whether the last forward's fused program wrote the draft context
        KV (`set_draft_context_kv`), once."""
        written, self._draft_context_kv_written = self._draft_context_kv_written, False
        return written

    def take_fused_target_samples(self) -> tuple[torch.Tensor, ...] | None:
        """The last forward's fused target-head (tokens, next draw state,
        verified tokens, next verify draw state) of the runner's
        FUSED_TARGET_HEAD_KEY inputs, once; None when it ran none."""
        samples, self._fused_target_samples = self._fused_target_samples, None
        return samples

    def _select_engram_first_split_layer(self) -> int | None:
        """Split before the first host Engram when an earlier layer can run."""
        if self._engram_split_layer is None:
            return None
        for i in range(self.start_layer, self._engram_split_layer):
            if _stages_engram_on_host(self.layers[i]):
                return i if i > self.start_layer else None
        return None

    def _select_engram_split_layer(self) -> int | None:
        """The last host-offloaded Engram encoder layer, when splitting applies."""
        if self.use_sequence_parallel and self._tp_size > 1:
            # SP at TP1 (DP replicas) keeps every row on the rank.
            logger.warning("Engram split encoder needs unsharded encoder rows; off")
            return None
        if any(
            self.start_layer <= i <= self._ced_boundary
            for i in getattr(self, "aux_hidden_state_layers", ())
        ):
            logger.warning("Engram split encoder: encoder aux hidden states; off")
            return None
        layers = [
            i
            for i in range(self.start_layer + 1, self._ced_boundary)
            if _stages_engram_on_host(self.layers[i])
        ]
        return layers[-1] if layers else None

    def _stage_uses_sequence_parallel(self, stage: str) -> bool:
        # Under CED=1, encoder_stage (L0..L19) runs SP while decoder_stage
        # (L20..L39) runs TP on the bounded replay / decode rows.
        return bool(self.use_sequence_parallel and stage != "decoder")

    # Keep the upstream forward order; adapt its Engram metadata access here,
    # alongside attention/compressor adapters, so the runner stays model-neutral.
    def _forward_stage(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: upstream.IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
        *,
        encoder_pre_mix: torch.Tensor | None = None,
        encoder_carry: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        stage: str = "full",
        engram_hashes: torch.Tensor | None = None,
    ) -> torch.Tensor | upstream.IntermediateTensors | tuple[torch.Tensor, ...]:
        split = getattr(self, "_engram_split_layer", None)
        start_layer: int = self.start_layer
        end_layer: int = self.end_layer
        if stage == "decoder":
            start_layer = self._ced_boundary
        elif stage == "encoder":
            end_layer = self._ced_boundary
        elif stage == "encoder_head":
            assert split is not None
            first_split = self._engram_first_split_layer
            end_layer = first_split if first_split is not None else split
        elif stage == "encoder_middle":
            assert self._engram_first_split_layer is not None and split is not None
            start_layer, end_layer = self._engram_first_split_layer, split
        elif stage == "encoder_tail":
            assert split is not None
            start_layer, end_layer = split, self._ced_boundary
        stage_sp = self._stage_uses_sequence_parallel(stage)
        carry_stage = stage in ("encoder_middle", "encoder_tail")
        if stage == "decoder":
            hidden_states = _stream_view(inputs_embeds, self.config.hidden_size)
        elif carry_stage:
            hidden_states = inputs_embeds
        elif upstream.get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]

        if self.use_native_mega_moe:
            input_ids = input_ids.to(torch.int64)

        skip_lookup = getattr(self, "_engram_prepared_outside_stage", False) or (
            torch.compiler.is_compiling() and self._has_cpu_offloaded_engram()
        )
        stage_hashes = engram_hashes
        engram_hashes, engram_mask = self._prepare_engram(
            input_ids,
            positions,
            lookback_token_ids,
            stage=stage,
            skip_lookup=skip_lookup,
        )
        if stage_hashes is not None and engram_hashes is not None:
            # TPU_DEEPSEEK_V41_ENGRAM_HBM: the real hashes, prepared outside
            # the stage, feed the in-graph HBM lookup; host layers only read
            # their token count.
            engram_hashes = stage_hashes

        full_num_tokens = positions.shape[0]
        if stage_sp and carry_stage:
            # The head already sharded the carry and the padding mask.
            input_ids = upstream.sp_shard(input_ids)
        elif stage_sp:
            # sp_padding_mask slices by the SP chunk under a size-oblivious
            # guard, which lets Dynamo assume chunk >= 2 and then refuse the
            # smallest token bucket at warmup. Guard chunk == 1 explicitly so
            # every bucket specializes consistently.
            tp_size = upstream.get_tensor_model_parallel_world_size()
            sp_chunk = -(-hidden_states.shape[0] // tp_size)
            _ = bool(sp_chunk == 1)
            if (
                upstream.envs.VLLM_MOE_SKIP_PADDING
                and upstream.is_forward_context_available()
                and upstream.get_forward_context().is_padding is not None
            ):
                # A None mask means "no padding"; materializing one in-graph
                # (new_zeros of a symbolic size) fails torch_tpu lowering.
                forward_context = upstream.get_forward_context()
                forward_context.is_padding = upstream.sp_padding_mask(
                    forward_context.is_padding, hidden_states
                )
            hidden_states = upstream.sp_shard(hidden_states)
            input_ids = upstream.sp_shard(input_ids)

        residual, post_mix, res_mix = encoder_carry or (None, None, None)
        if residual is not None:
            residual = _stream_view(residual, self.config.hidden_size)
        pre_mix: torch.Tensor | None = encoder_pre_mix
        if stage_sp and pre_mix is not None and not carry_stage:
            # CED decoder replay: encoder rows arrive unsharded.
            pre_mix = upstream.sp_shard(pre_mix)
        if not upstream.get_pp_group().is_first_rank:
            assert intermediate_tensors is not None
            pre_mix = intermediate_tensors["pre_mix"]
        # Every layer's post runs inside the next layer's fused pre, so aux
        # hidden states are read back from there instead of recomputed.
        aux_hidden_by_layer: dict[int, torch.Tensor] = {}
        if stage == "decoder" and start_layer in self.aux_hidden_state_layers:
            assert hidden_states is not None
            aux_hidden = _mean_hc_streams(hidden_states)
            if stage_sp:
                aux_hidden = upstream.sp_all_gather(aux_hidden)[:full_num_tokens]
            aux_hidden_by_layer[start_layer] = aux_hidden
        with stage_attention_cache_scope():
            for idx, layer in enumerate(
                islice(self.layers, start_layer, end_layer),
                start=start_layer,
            ):
                (
                    hidden_states,
                    residual,
                    post_mix,
                    res_mix,
                    pre_mix,
                    previous_aux,
                ) = layer(
                    hidden_states,
                    positions,
                    input_ids,
                    pre_mix,
                    post_mix,
                    res_mix,
                    residual,
                    engram_hashes,
                    engram_mask,
                    capture_previous_aux=(
                        idx in self.aux_hidden_state_layers and residual is not None
                    ),
                )
                if previous_aux is not None:
                    # idx is the one-based id of the layer whose post this is.
                    if stage_sp:
                        previous_aux = upstream.sp_all_gather(previous_aux)[
                            :full_num_tokens
                        ]
                    aux_hidden_by_layer[idx] = previous_aux
            if stage in ("encoder_head", "encoder_middle"):
                # Hand the next stage the raw carry: its first layer applies
                # this post fused with the Engram injection.
                assert not aux_hidden_by_layer
                assert isinstance(hidden_states, torch.Tensor)
                assert residual is not None
                # Streams flat across the program boundary (`_stream_view`).
                return hidden_states, residual.flatten(1), post_mix, res_mix, pre_mix
            if layer is not None:
                # The last layer has no successor to fold its post into.
                hidden_states = post(hidden_states, residual, post_mix, res_mix)
                if (
                    stage != "encoder"
                    and self.end_layer in self.aux_hidden_state_layers
                ):
                    final_aux = _mean_hc_streams(hidden_states)
                    if stage_sp:
                        final_aux = upstream.sp_all_gather(final_aux)[:full_num_tokens]
                    aux_hidden_by_layer[self.end_layer] = final_aux

            if stage in ("encoder", "encoder_tail"):
                # Decoder Full-mode global KV depends only on the complete encoder
                # output. Publish it before the host selects the SWA replay rows.
                decoder = self.layers[self._ced_boundary]
                assert pre_mix is not None
                normalized = decoder.attn_norm(flat_collapse(hidden_states, pre_mix))
                decoder.attn.write_encoder_global_kv(
                    normalized, positions, sp_sharded=stage_sp
                )
                encoder_aux = [
                    aux_hidden_by_layer[layer_id]
                    for layer_id in self.aux_hidden_state_layers
                    if layer_id in aux_hidden_by_layer
                ]
                # Streams flat across the program boundary (`_stream_view`).
                hidden_states = hidden_states.flatten(1)
                if encoder_aux:
                    return hidden_states, pre_mix, encoder_aux
                return hidden_states, pre_mix

        aux_hidden_states = [
            aux_hidden_by_layer[layer_id]
            for layer_id in self.aux_hidden_state_layers
            if layer_id in aux_hidden_by_layer
        ]

        if not upstream.get_pp_group().is_last_rank:
            return upstream.IntermediateTensors(
                {"hidden_states": hidden_states, "pre_mix": pre_mix}
            )

        # MTP needs full HC states; otherwise collapse and normalize locally
        # before gathering to reduce communication.
        if self._mtp_hidden_buffer is not None:
            if stage_sp:
                hidden_states = upstream.sp_all_gather(hidden_states)[:full_num_tokens]
                pre_mix = upstream.sp_all_gather(pre_mix)[:full_num_tokens]
            num_tokens = hidden_states.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(hidden_states.flatten(1))

        # Collapse the hc copies with the pre-mix from the last layer's FFN
        # mixes — the mix the reference applies via
        # ``last_layer.hc_pre(h, pre_mix)`` (v4.1 has no learned hc_head).
        assert pre_mix is not None
        hidden_states = flat_collapse(hidden_states, pre_mix)
        hidden_states = self.norm(hidden_states)
        if stage_sp and self._mtp_hidden_buffer is None:
            # Without MTP, gather only the collapsed and normalized hidden states.
            hidden_states = upstream.sp_all_gather(hidden_states)[:full_num_tokens]
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states

    def finalize_mhc_broadcast_weights(self) -> None:
        layers = list(islice(self.layers, self.start_layer, self.end_layer))
        if layers and layers[0].hc_attn_fn.dtype != torch.float32:
            return  # Already packed.
        super().finalize_mhc_broadcast_weights()
        pack_mix_weights(layers)

    def __init__(self, *, vllm_config, prefix=""):
        self.prefix = prefix
        self._raw_dma_enabled = engram_cpu_offload(vllm_config)
        # Read once outside traced code; regions consult it at trace time.
        decode_preparation.configure(envs.TPU_DEEPSEEK_V41_DECODE_FUSION)
        initialize_cache_ops()
        initialize_delayed_mhc()
        initialize_shifted_mhc()
        initialize_mhc_post()
        initialize_flat_collapse()
        initialize_engram_gate()
        initialize_paged_attention()
        with (
            device_hooks(
                upstream,
                _select_dsv4_attn_cls=lambda _: DeepseekV41Attention,
                Engram=Engram,
                NgramHashState=NgramHashState,
                DeepseekV4DecoderLayer=DeepseekV41DecoderLayer,
                DeepseekV4MoE=DeepseekV41MoE,
                _use_sequence_parallel=_use_sequence_parallel,
            ),
            device_hooks(torch.cuda, Stream=lambda: None),
        ):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        spec_cfg = getattr(vllm_config, "speculative_config", None)
        if spec_cfg is None or getattr(spec_cfg, "method", None) != "mtp":
            # Upstream allocates _mtp_hidden_buffer whenever use_eagle() is
            # True (including dspark). Only deepseek_mtp consumes it.
            self._mtp_hidden_buffer = None
        if self.use_sequence_parallel:
            tp_size = vllm_config.parallel_config.tensor_parallel_size
            sizes = vllm_config.compilation_config.compile_sizes or []
            too_small = sorted(int(s) for s in sizes if 0 < int(s) < 2 * tp_size)
            if too_small:
                # With real weights a 1-token-per-rank bucket halts the TPU
                # core at warmup ([USER] fatal error); >= 2 tokens per rank
                # serves correctly. Root cause not yet isolated.
                raise ValueError(
                    "Sequence parallelism needs every token bucket >= 2 * TP "
                    f"({2 * tp_size}); got {too_small}. Set "
                    "--compilation-config '{\"compile_sizes\": [...]}' accordingly."
                )
            logger.info("DeepSeek V4.1 sequence parallel enabled (TP-sharded tokens)")
        compact_rope_caches(
            (layer.attn for layer in self.layers),
            vllm_config.model_config.max_model_len,
        )
        self._ced_enabled, self._ced_boundary = _ced_config(
            vllm_config, warn_prefix_caching=True, fallback_config=self.config
        )
        # The encoder-tail + decoder program that also samples and verifies
        # the target rows (TPU_DEEPSEEK_V41_CED_FUSED_TARGET_HEAD), or None.
        self.encoder_tail_decoder_head_stage: (
            DeepseekV41EncoderTailDecoderHeadStage | None
        ) = None
        self._prefix_replay = prefix_replay_enabled(vllm_config)
        if self._ced_enabled:
            # Under CED every MoE layer splits its routing exchange around the
            # shared expert's gate_up (the only execution measured with it).
            for i in range(self.start_layer, self.end_layer):
                experts = getattr(getattr(self.layers[i], "ffn", None), "experts", None)
                if experts is not None:
                    mark_split_exchange_moe(experts)
        self._ced_window = self.layers[self._ced_boundary].attn.window_size
        self._ced_compile_sizes = tuple(
            n
            for n in (vllm_config.compilation_config.compile_sizes or [])
            if isinstance(n, int)
        )
        if self._ced_enabled:
            if (
                getattr(vllm_config.parallel_config, "prefill_context_parallel_size", 1)
                != 1
            ):
                raise NotImplementedError(
                    "CED bounded replay requires unsharded token rows"
                )
            sources = [
                i
                for i in range(self._ced_boundary, self.end_layer)
                if self.layers[i].attn.compressor is not None
            ]
            if sources != [self._ced_boundary]:
                raise NotImplementedError(
                    "CED requires one decoder KV source at the encoder boundary"
                )
            if any(
                layer.engram is not None for layer in self.layers[self._ced_boundary :]
            ):
                raise NotImplementedError("CED requires Engram layers in the encoder")
            for layer in self.layers[self._ced_boundary :]:
                layer.attn._ced_decoder = True
            self.layers[self._ced_boundary].attn._ced_global_from_encoder = True
            # Separate tags prevent the two backends from sharing a cache
            # namespace. Preserve them when bucket warmup rebuilds wrappers.
            with set_model_tag("v41_encoder"):
                self.encoder_stage = DeepseekV41EncoderStage(
                    owner=self,
                    vllm_config=vllm_config,
                    prefix=f"{prefix}.encoder_stage",
                    compile_tag="v41_encoder",
                )
            self.encoder_stage._compile_prefix = "v41_encoder"
            with set_model_tag("v41_decoder"):
                self.decoder_stage = DeepseekV41DecoderStage(
                    owner=self,
                    vllm_config=vllm_config,
                    prefix=f"{prefix}.decoder_stage",
                    compile_tag="v41_decoder",
                )
            self.decoder_stage._compile_prefix = "v41_decoder"
            self._tp_size = vllm_config.parallel_config.tensor_parallel_size
            self._engram_split_layer = self._select_engram_split_layer()
            self._engram_first_split_layer = self._select_engram_first_split_layer()
            split = self._engram_split_layer
            first_split = self._engram_first_split_layer
            if (
                split is not None
                and first_split is None
                and _stages_engram_on_host(self.layers[self.start_layer])
            ):
                # The start layer stages host Engram rows, so no head can be
                # enqueued ahead of that staging.
                self._engram_split_layer = split = None
            if split is not None:
                assert (
                    self.start_layer
                    < (first_split if first_split is not None else split)
                    <= split
                    < self._ced_boundary
                )
            if split is not None and first_split is not None:
                with set_model_tag("v41_encoder_middle"):
                    self.encoder_middle_stage = DeepseekV41EncoderMiddleStage(
                        owner=self,
                        vllm_config=vllm_config,
                        prefix=f"{prefix}.encoder_middle_stage",
                        compile_tag="v41_encoder_middle",
                    )
                self.encoder_middle_stage._compile_prefix = "v41_encoder_middle"
                logger.info(
                    "Engram early split: head [%d, %d), middle [%d, %d)",
                    self.start_layer,
                    first_split,
                    first_split,
                    split,
                )
            if split is not None:
                with set_model_tag("v41_encoder_head"):
                    self.encoder_head_stage = DeepseekV41EncoderHeadStage(
                        owner=self,
                        vllm_config=vllm_config,
                        prefix=f"{prefix}.encoder_head_stage",
                        compile_tag="v41_encoder_head",
                    )
                self.encoder_head_stage._compile_prefix = "v41_encoder_head"
                with set_model_tag("v41_encoder_tail"):
                    self.encoder_tail_stage = DeepseekV41EncoderTailStage(
                        owner=self,
                        vllm_config=vllm_config,
                        prefix=f"{prefix}.encoder_tail_stage",
                        compile_tag="v41_encoder_tail",
                    )
                self.encoder_tail_stage._compile_prefix = "v41_encoder_tail"
                self._fused_decode_sizes = frozenset(
                    n
                    for n in self._ced_compile_sizes
                    if n <= envs.TPU_DEEPSEEK_V41_CED_FUSED_DECODE_MAX_TOKENS
                )
                if self._fused_decode_sizes:
                    # The config the stage wrappers compile from.
                    self._compilation_config = vllm_config.compilation_config
                    with set_model_tag("v41_encoder_tail_decoder"):
                        self.encoder_tail_decoder_stage = (
                            DeepseekV41EncoderTailDecoderStage(
                                owner=self,
                                vllm_config=vllm_config,
                                prefix=f"{prefix}.encoder_tail_decoder_stage",
                                compile_tag="v41_encoder_tail_decoder",
                            )
                        )
                    self.encoder_tail_decoder_stage._compile_prefix = (
                        "v41_encoder_tail_decoder"
                    )
                    # The runner samples on the slices only with FP8 heads
                    # (TPUModelRunner._samples_on_slices).
                    if (
                        envs.TPU_DEEPSEEK_V41_CED_FUSED_TARGET_HEAD
                        and envs.TPU_DEEPSEEK_V41_VOCAB_PARALLEL_HEADS
                        and envs.TPU_DEEPSEEK_V41_VOCAB_PARALLEL_FP8
                        and spec_cfg is not None
                    ):
                        # A second program: the steps that do not fold keep
                        # the plain one, which runs no head on zero rows.
                        with set_model_tag("v41_encoder_tail_decoder_head"):
                            head_stage = DeepseekV41EncoderTailDecoderHeadStage(
                                owner=self,
                                vllm_config=vllm_config,
                                prefix=f"{prefix}.encoder_tail_decoder_head_stage",
                                compile_tag="v41_encoder_tail_decoder_head",
                            )
                        head_stage._compile_prefix = "v41_encoder_tail_decoder_head"
                        head_stage.verify_draft_tokens = spec_cfg.num_speculative_tokens
                        self.encoder_tail_decoder_head_stage = head_stage
                    logger.info(
                        "CED steady decode runs the encoder tail and the "
                        "decoder as one program at token buckets %s",
                        sorted(self._fused_decode_sizes),
                    )
                logger.info(
                    "Engram tail split: prefix layers [%d, %d), tail layers "
                    "[%d, %d); tail Engram staging overlaps the prefix",
                    self.start_layer,
                    self._engram_split_layer,
                    self._engram_split_layer,
                    self._ced_boundary,
                )
            logger.info(
                "CED bounded replay enabled: encoder layers=%d, "
                "decoder layers=%d, window=%d",
                self._ced_boundary,
                self.end_layer - self._ced_boundary,
                self._ced_window,
            )
        else:
            self.full_stage = DeepseekV41FullStage(
                owner=self,
                vllm_config=vllm_config,
                prefix=f"{prefix}.full_stage",
            )
        if envs.VLLM_TPU_MODULE_DIRECT_CALL:
            for stage in self.children():
                if isinstance(stage, _StageBase):
                    module_direct_call.install(type(stage))


class DeepseekV41ForCausalLM(upstream.DeepseekV41LLMForCausalLM):
    model_cls = DeepseekV41Model

    def load_weights(self, weights):
        if any(engram._wkv_columns_op is not None for engram in self.model._engrams()):
            # The slices are copies of the processed weights, taken once.
            raise RuntimeError(
                "TPU_DEEPSEEK_V41_ENGRAM_COLUMN_PARALLEL=1 does not support "
                "reloading weights"
            )
        loaded = super().load_weights(weights)
        # TPU_DEEPSEEK_V41_ENGRAM_HBM: place the host Engram head shards in HBM
        # before the KV cache is sized from what remains.
        for engram in self.model._hbm_engrams():
            engram.upload_hbm_table()
        if envs.TPU_DEEPSEEK_V41_VOCAB_PARALLEL_HEADS:
            if self.vocab_parallel_heads is None:
                self._build_vocab_parallel_heads()
            else:  # A weight reload: the slices are copies.
                self.vocab_parallel_heads.reload(self.lm_head.weight)
        return loaded

    def shard_engram_projections(self) -> None:
        """TPU_DEEPSEEK_V41_ENGRAM_COLUMN_PARALLEL: slice every Engram layer's
        K/V projection; the runner calls this once the loader has processed
        the weights into their runtime FP8 layout."""
        for engram in self.model._engrams():
            engram.shard_wkv_columns()

    def pair_output_projections(self) -> None:
        """TPU_DEEPSEEK_V41_OPROJ_CHIP_SPLIT: split every attention layer's
        decode-step output projection with the chip-mate; the runner calls
        this once the weights are processed."""
        model = self.model
        for layer in islice(model.layers, model.start_layer, model.end_layer):
            for module in layer.modules():
                if isinstance(module, DeepseekV41Attention):
                    module.pair_output_projection()

    def pair_q_projections(self) -> None:
        """TPU_DEEPSEEK_V41_QB_CHIP_SPLIT: split every attention layer's
        decode-step Q-B projection with the chip-mate; the runner calls this
        once the weights are processed."""
        model = self.model
        for layer in islice(model.layers, model.start_layer, model.end_layer):
            for module in layer.modules():
                if isinstance(module, DeepseekV41Attention):
                    module.pair_q_projection()

    def _build_vocab_parallel_heads(self) -> None:
        from vllm_torchtpu.distributed.ep_mesh import get_ep_group

        from . import vocab_parallel

        weight = self.lm_head.weight
        processor = self.logits_processor
        parallel = self._parallel_config
        group = get_ep_group()
        reasons = [
            reason
            for reason, bad in (
                ("data parallelism is 1", parallel.data_parallel_size <= 1),
                ("tensor parallelism is > 1", parallel.tensor_parallel_size != 1),
                ("there is no expert-parallel group", group is None),
                (
                    "the EP group is too small for the slices' Markov kernel tile",
                    group is not None
                    and not vocab_parallel.VocabParallelHeads.supports_world(
                        int(group.world_size), weight.shape[0]
                    ),
                ),
                (
                    # The DSpark flag is checked when the draft enables its head.
                    "TPU_DEEPSEEK_V41_PALLAS_LOGITS is off (the sharded head is "
                    "the Pallas head)",
                    not envs.TPU_DEEPSEEK_V41_PALLAS_LOGITS,
                ),
                (
                    "the LM head or its logits are not BF16",
                    weight.dtype != torch.bfloat16
                    or processor.head_dtype not in (None, torch.bfloat16),
                ),
                (
                    "the logits processor scales, caps or pads the logits",
                    processor.scale != 1.0
                    or processor.soft_cap is not None
                    or processor.logits_as_input
                    or processor.org_vocab_size != weight.shape[0],
                ),
            )
            if bad
        ]
        if reasons:
            raise ValueError(
                "TPU_DEEPSEEK_V41_VOCAB_PARALLEL_HEADS=1 cannot apply: "
                + "; ".join(reasons)
            )
        self.vocab_parallel_heads = vocab_parallel.build(weight)
        self.model.set_target_heads(self.vocab_parallel_heads)

    def compute_logits_vocab_parallel(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """Logits of rows every EP rank passes with this same row count."""
        assert self.vocab_parallel_heads is not None
        return self.vocab_parallel_heads.target_logits(hidden_states)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        weight = self.lm_head.weight
        processor = self.logits_processor
        # What the processor would compute: the plain BF16 head, no scale, cap,
        # or vocab padding. A TP-sharded weight is not a tuned shape.
        if (
            self._logits_head is not None
            and hidden_states.dtype == weight.dtype == torch.bfloat16
            and processor.head_dtype in (None, torch.bfloat16)
            and not processor.logits_as_input
            and processor.scale == 1.0
            and processor.soft_cap is None
            and processor.org_vocab_size == weight.shape[0]
            and is_supported_logits_head_shape(
                hidden_states.shape[0], tuple(weight.shape)
            )
        ):
            return self._logits_head(hidden_states, weight)
        return super().compute_logits(hidden_states)

    def forward(self, *args, **kwargs):
        # Materialize upstream's persistent history outside the compiled model.
        # Its lazy first-use zeros allocation must not become an operation that
        # vLLM's guard-free graph replays at every decode step.
        if self.model.engram_hash is not None:
            self.model.engram_hash.ensure_cache()
        return super().forward(*args, **kwargs)

    def __init__(self, *, vllm_config, prefix=""):
        # Each node-local Engram DP group owns a complete host table. EP
        # still spans the global DP group when the deployment uses more hosts.
        parallel = vllm_config.parallel_config
        if parallel.pipeline_parallel_size != 1:
            raise NotImplementedError("V4.1 TPU currently requires PP1")
        if parallel.data_parallel_size > 1:
            if (
                parallel.tensor_parallel_size != 1
                or not parallel.enable_expert_parallel
                or not engram_cpu_offload(vllm_config)
            ):
                raise NotImplementedError(
                    "V4.1 TPU DP requires TP1, EP and Engram CPU offload"
                )
            engram_dp_size = upstream.get_engram_dp_size()
            if engram_dp_size <= 1 or parallel.data_parallel_size % engram_dp_size != 0:
                raise NotImplementedError(
                    "V4.1 TPU DP requires node-local Engram groups with size > 1 "
                    "dividing the global DP size; refusing per-rank host tables"
                )
            logger.info_once(
                "V4.1 TPU Engram: node-local DP size=%d, global DP size=%d",
                engram_dp_size,
                parallel.data_parallel_size,
            )
        spec_cfg = getattr(vllm_config, "speculative_config", None)
        if spec_cfg is not None and getattr(spec_cfg, "method", None) not in (
            "dspark",
            "ngram",
            "suffix",
        ):
            raise NotImplementedError(
                f"V4.1 TPU does not support speculative method "
                f"{getattr(spec_cfg, 'method', None)!r}"
            )
        if engram_cpu_offload(vllm_config):
            # Host-DRAM Engram tables: hash on the host from the runner's host
            # inputs instead of copying device hashes back every step.
            install_host_engram_inputs()
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # TPU's existing FP8 linear adapter registers weight_scale_inv; the
        # NVIDIA MXFP8 adapter selected by upstream uses weight_scale instead.
        self.hf_to_vllm_mapper = upstream._make_deepseek_v4_weights_mapper(
            getattr(self.config, "expert_dtype", "fp4"), "weight_scale_inv"
        )
        # Registered here: compute_logits runs inside compiled programs.
        self._logits_head = (
            initialize_logits_head() if envs.TPU_DEEPSEEK_V41_PALLAS_LOGITS else None
        )
        # Built after the weights load (TPU_DEEPSEEK_V41_VOCAB_PARALLEL_HEADS).
        self.vocab_parallel_heads: VocabParallelHeads | None = None
        self._parallel_config = parallel


class DeepseekV41VLForCausalLM(upstream_vl.DeepseekV41ForCausalLM):
    """Upstream V4.1 vision tower and preprocessing around the TPU text model."""

    def __init__(self, *, vllm_config, prefix=""):
        # TPU's FP8 linear adapter registers weight_scale_inv, as in the text model.
        with device_hooks(
            upstream_vl,
            DeepseekV41LLMForCausalLM=DeepseekV41ForCausalLM,
            _linear_scale_param_name=lambda *_: "weight_scale_inv",
        ):
            super().__init__(vllm_config=vllm_config, prefix=prefix)

    def load_weights(self, weights):
        # Upstream sorts every weight so the language model, which finalizes
        # inside its load_weights, gets one contiguous delegation. Sorting
        # holds the whole checkpoint shard in host memory and defeats the
        # EP-sharded loader's streaming window. Hand the language model its
        # weights as one stream instead, and load the few tower weights after.
        prefix = "language_model."
        rest = []

        def language_weights():
            for name, tensor in self.hf_to_vllm_mapper.apply(weights):
                if name.startswith(prefix):
                    yield name.removeprefix(prefix), tensor
                else:
                    rest.append((name, tensor))

        loaded = {
            prefix + name
            for name in self.language_model.load_weights(language_weights())
        }
        loaded |= AutoWeightsLoader(self).load_weights(rest)
        self._weights_finalized = True
        return loaded

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        # Upstream rejects the TORCH_SDPA ViT backend it resolves on TPU, but
        # TPU runs MMEncoderAttention through the Pallas forward_oot. Default
        # zero padding of cu_seqlens is safe for its segment ids: trailing
        # zeros shift every id equally and padding rows keep their own id.
        return EncoderCudaGraphConfig(
            modalities=["image"],
            buffer_keys=[
                "patches",
                "vit_cos",
                "vit_sin",
                "cu_seqlens",
                "max_seqlen",
                "merge_idx",
                "merge_mask",
            ],
            out_hidden_size=self.config.hidden_size,
        )
