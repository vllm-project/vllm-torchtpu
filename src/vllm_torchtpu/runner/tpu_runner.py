# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ensure environment overrides are applied before any other imports,
# especially torch_tpu which might read them at import time.
import functools
import inspect

import vllm_torchtpu.env_override  # noqa: F401  # isort: skip

import bisect
import contextlib
import copy
import dataclasses
import itertools
import math
import os
import time
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Concatenate, NamedTuple, cast

# TODO: Remove this after jax dependency is removed
import jax
import numpy as np
import torch
import torch_tpu  # noqa: F401
import vllm.envs as vllm_envs

# TODO: Remove this after jax dependency is removed
from jax.sharding import Mesh
from packaging import version
from vllm.config import (
    CUDAGraphMode,
    ParallelConfig,
    VllmConfig,
    get_layers_from_vllm_config,
    set_current_vllm_config,
)
from vllm.distributed import get_pcp_group
from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
    kv_transfer_state,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorStats,
)
import vllm.forward_context as _vllm_forward_context
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.rotary_embedding import (
    MRotaryEmbedding,
    RotaryEmbedding,
)
from vllm.model_executor.layers.rotary_embedding.mrope_interleaved import (
    MRotaryEmbeddingInterleaved,
)
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.models.interfaces_base import VllmModelForPooling
from vllm.multimodal.utils import group_and_batch_mm_kwargs
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.attention.backend import AttentionLayer
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    DraftTokenIds,
    LogprobsLists,
    LogprobsTensors,
    ModelRunnerOutput,
)
from vllm.v1.spec_decode.ngram_proposer import NgramProposer
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.worker.kv_connector_model_runner_mixin import KVConnectorOutput

from vllm_torchtpu import envs, stall_watchdog, utils
from vllm_torchtpu.megakernel.errors import MegakernelConfigError, MegakernelSetupError
from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout
from vllm_torchtpu.compilation import direct_dispatch, shape_variants
from vllm_torchtpu.compilation.direct_dispatch import tpu_compile
from vllm_torchtpu.core.mamba_tail_fold import (
    WORKER_COUNTER,
    fold_unit,
    prefill_checkpoints,
)
from vllm_torchtpu.distributed import utils as dist_utils
from vllm_torchtpu.distributed.kv_transfer.tpu_connector_stats import (
    TpuKVConnectorStats,
)
from vllm_torchtpu.distributed.mesh_utils import (
    _get_tpu_global_device_id,
    device_chip_coords,
)
from vllm_torchtpu.distributed.pp_push import ring_handoff
from vllm_torchtpu.distributed.pp_ring import PPRing, hbm_reserve_bytes
from vllm_torchtpu.distributed.pp_wave import PPWave, pp_rank_flags
from vllm_torchtpu.kernels.experimental.batched_rpa import configs as rpa_configs
from vllm_torchtpu.kernels.experimental.batched_rpa import wrapper as rpa_batched
from vllm_torchtpu.kernels.mla import dispatch as mla_dispatch
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.attention import (
    KV_LAYOUT_BY_VLLM_LAYOUT,
    TPU_STR_DTYPE_TO_TORCH_DTYPE,
    PallasAttentionBackend,
    PallasAttentionBackendImpl,
)
from vllm_torchtpu.layers.adapter.custom_ops.mamba_state_copy_op import (
    copy_mamba_state_blocks,
    copy_mamba_state_rows,
    copy_pool_blocks,
)
from vllm_torchtpu.layers.adapter.quantization import get_tpu_quantization_config
from vllm_torchtpu.layers.adapter.quantization.online_fp8 import validate_online_fp8
from vllm_torchtpu.layers.adapter.sample.candidate_sampling import (
    MAX_TOP_K,
    VocabShardLogits,
    candidate_verify_decisions,
    candidate_verify_op,
    candidate_width,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    RejectionSampler,
    _random_rejection_sample_impl,
    assemble_rejection_output,
    candidate_rejection_output,
    candidate_target_dist_pre,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    CANDIDATE_BLOCK,
    apply_top_k_top_p,
    apply_top_k_top_p_candidates_pre,
    row_block_gather,
)
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionMetadataBuilderContext,
    MambaStackRef,
    attention_block_table_width,
    note_metadata_reuse,
    stage_block_table_uploads,
    stacked_mamba_metadata,
)
from vllm_torchtpu.layers.core.sequence_layout import (
    SequenceLayoutKind,
    SequenceLayoutPlan,
    create_sequence_layout_planner,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.parallel_requirements import requires_dp_collectives
from vllm_torchtpu.models.vllm import vllm_model_wrapper_context as _wrapper_ctx
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    VllmModelWrapperContext,
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.platforms.pcp_validation import PcpStaticSupportValidator
from vllm_torchtpu.platforms.tpu_block_size_utils import unified_kv_layout_enabled
from vllm_torchtpu.runner import greedy_top_tokens, host_phases, vocab_shard_verify
from vllm_torchtpu.runner import utils as runner_utils
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager
from vllm_torchtpu.runner.mm_encoder_manager import (
    MMEncoderManager,
    maybe_create_mm_encoder_manager,
)
from vllm_torchtpu.runner.mm_video_chunking import chunked_video_encoding
from vllm_torchtpu.runner.owned_args import static_shape_args_owned
from vllm_torchtpu.runner.h2d_staging import (
    init_h2d_staging,
    record_h2d_fence,
    release_h2d_fence,
    stage_h2d_upload,
    zeros_h2d_source,
)
from vllm_torchtpu.runner.speculative_decoding_manager import (
    SpecDecodeMetadata,
    SpeculativeDecodingManager,
)
from vllm_torchtpu.runner.stage_timing import RunnerStageTiming
from vllm_torchtpu.runner import hostdiet
from vllm_torchtpu.runner import pam_incr
from vllm_torchtpu.runner import newreq_refresh
from vllm_torchtpu.core import newreq_blkarr
from vllm_torchtpu.core import l6_ab as _l6_ab
from vllm_torchtpu.core import l6_envcache as _l6_envcache
from vllm_torchtpu.runner import fast_forward_context as _ffc
from vllm_torchtpu.runner import l6_ptrims as _l6_ptrims
from vllm_torchtpu.runner import l6_seedspec as _l6_seedspec
from vllm_torchtpu.runner import l6_steady as _l6_steady
from vllm_torchtpu.runner import l6_steady_prep as _l6_sp
from vllm_torchtpu.runner import steady_decode_metadata as steady_md
from vllm_torchtpu.runner import pp_last_async_output
from vllm_torchtpu.runner import pp_last_async_drafter as _pparf  # q38 PPARF (VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER, default off)
from vllm_torchtpu.runner import host_admit_probe
from vllm_torchtpu.runner import step_buckets
from vllm_torchtpu.runner.tpu_pooling import (
    StaticPoolerChunkOutput,
    StaticPoolerSpec,
    build_dummy_static_pool_inputs,
    build_static_pool_inputs,
    gate_unfinished,
    iter_pooler_precompile_grid,
    resolve_static_pooler_spec,
    static_pool,
    unpack_static_pool_output,
)
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncPreResults,
    AsyncTPUCopyState,
    AsyncTPUModelRunnerOutput,
    SpecLogprobsChunk,
    valid_token_lists,
)
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.dspark import DSparkProposer
from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer, _static_shape_args
from vllm_torchtpu.spec_decode.utils import (
    DraftChunkInputs,
    DraftStepTokens,
    fit_rows,
    handoff_seed_tokens,
    normalize_draft_config,
)
from vllm_torchtpu.structured_decoding import StructuredDecodingManager
from vllm_torchtpu.tracing.annotation import TraceAnnotation
from vllm_torchtpu.tracing.options import resolve_profile_dir_and_opts
from vllm_torchtpu.tracing.utils import (
    extract_kv_lens_for_tracing,
    extract_request_ids_for_tracing,
)
from vllm_torchtpu.utils import synchronize_device, synchronize_tensors

if TYPE_CHECKING:
    from vllm.model_executor.models.interfaces import SupportsPP
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput


class SpecBoundaryPlan(NamedTuple):
    """One chunk's verify rows whose accepted tokens may reach a mamba block
    boundary (`TPUModelRunner._plan_spec_boundary_copies`)."""

    # Device `(row, boundary, num_scheduled, blocks...)` per candidate.
    entries: torch.Tensor
    # Device `entries[:, 0]` as row indices.
    rows: torch.Tensor
    # The candidates' device sequence lengths this step.
    seq_lens: torch.Tensor
    # Logical tokens per mamba block-table column.
    block_size: int
    # Host source of `entries`, kept until the upload has been consumed.
    host_entries: torch.Tensor


# The AttentionMetadata fields `_build_attention_metadata_staged` takes from
# the step (its `shared` dict) and, for mamba groups, from the builder context
# as well; every other field is per group.
_MD_STEP_FIELDS = (
    "input_positions",
    "seq_lens",
    "query_start_loc",
    "request_distribution",
    "sequence_layout_kind",
    "sequence_layout_protocol",
    "sequence_layout_version",
)
_MD_MAMBA_STEP_FIELDS = _MD_STEP_FIELDS + (
    "mamba_slot_read_offsets",
    "mamba_request_distribution",
    "mamba_prefill_ckpt",
)


@dataclass
class _AttentionMetadataReuse:
    """VLLM_TPU_ATTN_METADATA_REUSE: the last steady-decode inline build's
    per-group inputs (compared by identity; held here so no id is recycled)
    and, per group, its class and field dict with the step fields blanked.
    See `TPUModelRunner._reuse_attention_metadata`."""

    plan: tuple
    staged: dict
    products: dict | None
    compact: Any
    key: tuple
    # (class, fields with the step fields set to None, is_mamba) per group.
    templates: tuple
    # (layer name, index into templates), in the build's insertion order.
    layer_groups: tuple
    # What the build appended to ctx.unified_mamba_state_indices, in order.
    appended: tuple

    @classmethod
    def record(cls, plan, staged, products, compact, key, built_groups, appended):
        templates = []
        layer_groups = []
        for i, ((_, is_mamba, layer_names), md) in enumerate(
            zip(plan[1], built_groups, strict=True)
        ):
            step = _MD_MAMBA_STEP_FIELDS if is_mamba else _MD_STEP_FIELDS
            fields = dict(md.__dict__)
            for name in step:
                # Blank, not dropped: keeps the constructor's field order
                # and holds no earlier step's tensors.
                assert name in fields, name
                fields[name] = None
            templates.append((type(md), fields, is_mamba))
            layer_groups.extend((name, i) for name in layer_names)
        return cls(
            plan=plan,
            staged=staged,
            products=products,
            compact=compact,
            key=key,
            templates=tuple(templates),
            layer_groups=tuple(layer_groups),
            appended=tuple(appended),
        )


# VLLM_TPU_FORWARD_CTX_PREBUILT / VLLM_TPU_KV_CONNECTOR_SKIP_NOOP: sha256
# prefixes of the vLLM sources `_PrebuiltForwardScope` replicates (vLLM
# v0.31.0 and v0.32.0 share the same forward_context.py). Any other source
# keeps the original `with` stack.
_FORWARD_CTX_SOURCE_SHA = {
    "set_forward_context": "70c3bad7ccba8e9b",
    "override_forward_context": "96a30187fd05b912",
}


def _forward_ctx_source_matches() -> bool:
    import hashlib
    import inspect

    for name, want in _FORWARD_CTX_SOURCE_SHA.items():
        fn = getattr(_vllm_forward_context, name, None)
        fn = getattr(fn, "__wrapped__", None)
        try:
            src = inspect.getsource(fn)
        except (OSError, TypeError):
            return False
        if hashlib.sha256(src.encode()).hexdigest()[:16] != want:
            return False
    return True


class _PrebuiltForwardScope:
    """VLLM_TPU_FORWARD_CTX_PREBUILT: the main forward's
    `set_forward_context` + `set_vllm_model_wrapper_context` pair as one
    plain context manager, for steps where the rest of the original stack
    (TraceAnnotation, stage timing) would do nothing.

    `set_forward_context` with no DP metadata, no batch-size tracking and the
    default cudagraph / ubatch / slot-mapping arguments is: ask the platform
    for its additional kwargs, `create_forward_context(...)`, then
    `override_forward_context` swaps vLLM's module global in and back out.
    `set_vllm_model_wrapper_context` swaps its module global the same way.
    The contexts have the same fields as the stack's, so the forward sees
    equal contexts; exit restores both globals in the original order
    (wrapper first), also when the forward raises.
    """

    __slots__ = ("_fc", "_wrapper", "_prev_fc", "_prev_wrapper")

    def __init__(self, fc, wrapper) -> None:
        self._fc = fc
        self._wrapper = wrapper

    def __enter__(self):
        self._prev_fc = _vllm_forward_context._forward_context
        _vllm_forward_context._forward_context = self._fc
        self._prev_wrapper = _wrapper_ctx._vllm_model_wrapper_context
        _wrapper_ctx._vllm_model_wrapper_context = self._wrapper
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        _wrapper_ctx._vllm_model_wrapper_context = self._prev_wrapper
        _vllm_forward_context._forward_context = self._prev_fc
        return False


@dataclass
class ExecuteModelState:
    scheduler_output: "SchedulerOutput"
    logits_list: list[torch.Tensor]
    pooler_output_list: list[Any]
    num_reqs_list: list[int]
    spec_decode_metadata_list: list["SpecDecodeMetadata | None"]
    # Per-chunk draft inputs (token ids, positions, attn ctx, aux
    # hidden states) captured from the target verify pass. None if
    # spec decode proposer is disabled.
    draft_chunks: list[DraftChunkInputs] = field(default_factory=list)
    # Per chunk, the device mamba state slot ids per mamba group (base slot
    # per batch position); only populated for hybrid models with spec
    # decoding, so sample_tokens can scatter this step's read offsets per
    # physical slot. The compact pool shares one slot tensor across groups
    # and so contributes a single-element list.
    mamba_state_indices_list: list[list[torch.Tensor] | None] = field(
        default_factory=list
    )
    # Per chunk, the verify rows that may complete a mamba block this step,
    # for the boundary-state copy after sampling; None when no row can
    # (VLLM_TPU_SPEC_BOUNDARY_STATE_COPY).
    mamba_boundary_plans: list["SpecBoundaryPlan | None"] = field(
        default_factory=list
    )
    # logits_list holds the greedy tokens ([rows, 1]), not logits
    # (TPU_GREEDY_TOP_TOKENS).
    top_tokens: bool = False
    # Per chunk: logits_list holds the vocabulary-shard candidates
    # (VLLM_TPU_VERIFY_SHARD_TOPK), not logits.
    candidate_chunks: list[bool] = field(default_factory=list)
    # Per chunk: the full logits of a candidate chunk under
    # VLLM_TPU_VERIFY_SHARD_CHECK, else None.
    check_logits_list: list[torch.Tensor | None] = field(default_factory=list)


# Per-step mamba read-offset operations, consolidated into single cached
# TPU programs (avoiding per-group eager launches). Each body is defined
# once; the compiled variant is derived from it, and the dispatchers pick
# eager on CPU (unit tests, pre-init paths) since the tpu backend cannot
# trace CPU tensors.
def _reset_read_offsets_impl(
    read_offsets: torch.Tensor,
    keep_dev: torch.Tensor,
    stacked_groups: torch.Tensor,
    null: torch.Tensor,
) -> None:
    """Scatter reset across all mamba groups in a single program.
    `stacked_groups` is [G, width]; `keep_dev` [width] broadcasts across G.
    Non-new rows collapse onto the null slot, where writing 0 is a no-op."""
    targets = torch.where(keep_dev, stacked_groups, null)
    zero = torch.zeros((), dtype=read_offsets.dtype, device=read_offsets.device)
    read_offsets.index_put_((targets.reshape(-1).long(),), zero)


def _rollback_offsets_seed_impl(
    read_offsets: torch.Tensor, dst_t: torch.Tensor
) -> None:
    read_offsets.index_put_(
        (dst_t,),
        torch.zeros(
            dst_t.shape[0], dtype=read_offsets.dtype, device=read_offsets.device
        ),
    )


def _rollback_offsets_migrate_impl(
    read_offsets: torch.Tensor, src_t: torch.Tensor, dst_t: torch.Tensor
) -> None:
    read_offsets.index_put_((dst_t,), read_offsets[src_t])


def _update_read_offsets_impl(
    read_offsets: torch.Tensor,
    groups: list[torch.Tensor],
    next_tokens: torch.Tensor,
    num_reqs: torch.Tensor,
) -> None:
    """Post-verify read-offset scatter for every mamba group in one program.
    Each of `groups` is a [width] slot tensor; `next_tokens` the rejection
    sampler output ([>= num_reqs, K+1], INVALID_TOKEN_ID-padded); `num_reqs`
    a 0-d tensor, so it enters as a value, not a shape. Rows past it take
    offset 0 (their slots are the null block)."""
    width = groups[0].shape[-1]
    rows = next_tokens.shape[0]
    if rows >= width:
        next_tokens = next_tokens[:width]
    else:
        next_tokens = torch.nn.functional.pad(
            next_tokens, (0, 0, 0, width - rows), value=INVALID_TOKEN_ID
        )
    num_valid = (next_tokens != INVALID_TOKEN_ID).sum(dim=1)
    valid = torch.arange(width, device=read_offsets.device) < num_reqs
    offsets = torch.where(valid, (num_valid - 1).clamp(min=0), 0).to(read_offsets.dtype)
    if any(g.ndim == 2 for g in groups):
        # VLLM_TPU_STAGED_WALK_STACKED: [G, width] stacks; row-major flattening
        # is the per-group concatenation order.
        indices = torch.cat([g.reshape(-1) for g in groups], dim=0).long()
        read_offsets.index_put_(
            (indices,), offsets.repeat(sum(g.numel() // width for g in groups))
        )
        return
    indices = torch.cat(groups, dim=0).long() if len(groups) > 1 else groups[0].long()
    read_offsets.index_put_((indices,), offsets.repeat(len(groups)))


def _flat_mamba_groups(groups: list[torch.Tensor]) -> list[torch.Tensor]:
    """Per-group [width] slot tensors; a VLLM_TPU_STAGED_WALK_STACKED
    [G, width] stack is split into its rows (eager views: only the rare
    non-default read-offset paths take this)."""
    if not any(g.ndim == 2 for g in groups):
        return groups
    return [r for g in groups for r in (g.unbind(0) if g.ndim == 2 else (g,))]


def _spec_seed_rows_impl(
    read_offsets: torch.Tensor, packed: torch.Tensor, split: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Seed-copy (src, dst) pool rows for a step's speculative crossings.

    `packed` is int64 [B, 4 + window], one row per crossing: state source block,
    new-owner flag, valid flag (0 on bucket padding), destination block, then the
    pre-crossing group's checkpoint blocks. The source is the checkpoint the
    request resumes from, picked by its device-resident read offset (checkpoint 0
    for a new owner: a recycled source block can carry another request's offset).
    Each manager block fans out to `split` consecutive pool blocks; padding rows
    become (0, 0) null-block self-copies.
    """
    state, dst, ckpt = packed[:, 0], packed[:, 3], packed[:, 4:]
    off = read_offsets[state].long().clamp(0, ckpt.shape[1] - 1)
    off = torch.where(packed[:, 1] != 0, 0, off)
    src = ckpt.gather(1, off.unsqueeze(1)).squeeze(1)
    valid = packed[:, 2] != 0
    if split > 1:
        j = torch.arange(split, dtype=src.dtype, device=src.device)
        src = src.unsqueeze(1) * split + j
        dst = dst.unsqueeze(1) * split + j
        valid = valid.unsqueeze(1).expand(-1, split)
    src = torch.where(valid, src, 0).reshape(-1).to(torch.int32)
    dst = torch.where(valid, dst, 0).reshape(-1).to(torch.int32)
    return src, dst


def _spec_boundary_pairs_impl(
    entries: torch.Tensor,
    seq_lens: torch.Tensor,
    num_valid: torch.Tensor,
    block_size: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`[num_groups, n]` source and destination state blocks of the boundary
    copies (see `TPUModelRunner._plan_spec_boundary_copies`); the null block
    where a candidate's accepted tokens stop short of its boundary.

    `entries` rows are `(row, boundary, num_scheduled, blocks...)`, with
    `width` block ids per mamba group starting at the boundary's own column.
    `seq_lens` and `num_valid` are the rows' sequence lengths this step and
    accepted drafts + 1.
    """
    boundary = entries[:, 1]
    start = seq_lens - entries[:, 2]
    reached = (start < boundary) & (boundary <= start + num_valid)
    # Checkpoint t, the state after t + 1 window tokens, lies t columns past
    # the column of the window's last token.
    col = (
        (seq_lens - 1) // block_size
        + (boundary - 1 - start)
        - (boundary // block_size - 1)
    )
    blocks = entries[:, 3:].reshape(entries.shape[0], -1, width).transpose(0, 1)
    index = col.clamp(0, width - 1).view(1, -1, 1).expand(blocks.shape[0], -1, 1)
    src = blocks.gather(2, index).squeeze(2)
    dst = blocks[:, :, 0]
    copy = reached & (col >= 0) & (col < width) & (src != 0) & (dst != 0) & (src != dst)
    null = torch.zeros_like(src)
    return torch.where(copy, src, null), torch.where(copy, dst, null)


_tpu_compile = tpu_compile
_reset_read_offsets_compiled = _tpu_compile(_reset_read_offsets_impl)
_update_read_offsets_compiled = _tpu_compile(_update_read_offsets_impl)
_rollback_offsets_seed_compiled = _tpu_compile(_rollback_offsets_seed_impl)
_rollback_offsets_migrate_compiled = _tpu_compile(_rollback_offsets_migrate_impl)
_spec_seed_rows_compiled = _tpu_compile(_spec_seed_rows_impl)
_spec_boundary_pairs_compiled = _tpu_compile(_spec_boundary_pairs_impl)


def _spec_boundary_pairs(
    entries: torch.Tensor,
    seq_lens: torch.Tensor,
    num_valid: torch.Tensor,
    block_size: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    fn = (
        _spec_boundary_pairs_compiled
        if entries.device.type == "tpu"
        else _spec_boundary_pairs_impl
    )
    return fn(entries, seq_lens, num_valid, block_size, width)


def _apply_temperature_impl(
    logits: torch.Tensor, temperatures: torch.Tensor
) -> torch.Tensor:
    safe_temperatures = torch.where(temperatures == 0.0, 1.0, temperatures)
    return logits / safe_temperatures


def _sample_from_logits_impl(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    u: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    topk_candidates: int = 0,
) -> torch.Tensor:
    """Non-greedy body of `TPUModelRunner.sample_from_logits`: temperature,
    top-k/top-p, then the Gumbel-max draw on the caller's uniforms `u`."""
    is_greedy = temperatures <= SAMPLING_EPS
    scaled_logits = _apply_temperature_impl(logits, temperatures)
    masked_logits = apply_top_k_top_p(scaled_logits, top_k, top_p, topk_candidates)
    u_clamped = torch.clamp(
        u, min=torch.finfo(u.dtype).tiny, max=1.0 - torch.finfo(u.dtype).eps
    )
    gumbel_noise = -torch.log(-torch.log(u_clamped))
    noisy_logits = masked_logits + gumbel_noise
    final_logits = torch.where(is_greedy, logits, noisy_logits)
    return torch.argmax(final_logits, dim=-1, keepdim=True)


def _sample_from_logits_pre(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    u: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    topk_candidates: int,
    raw_block_max: torch.Tensor,
    raw_candidates_of,
    kmax: int = 0,
    topp_narrow: bool = False,
) -> torch.Tensor:
    """`_sample_from_logits_impl(..., topk_candidates)` given the unscaled
    block maxima and blocks of `logits` (VLLM_TPU_SAMPLER_LOGITS_BLOCKS). The
    temperature division is monotone non-decreasing, so the block maxima of
    the scaled row are the scaled block maxima bit for bit."""
    is_greedy = temperatures <= SAMPLING_EPS
    scaled_logits = _apply_temperature_impl(logits, temperatures)
    masked_logits = apply_top_k_top_p_candidates_pre(
        scaled_logits,
        top_k,
        top_p,
        topk_candidates,
        _apply_temperature_impl(raw_block_max, temperatures),
        lambda ids: _apply_temperature_impl(raw_candidates_of(ids), temperatures),
        kmax,
        topp_narrow,
    )
    u_clamped = torch.clamp(
        u, min=torch.finfo(u.dtype).tiny, max=1.0 - torch.finfo(u.dtype).eps
    )
    gumbel_noise = -torch.log(-torch.log(u_clamped))
    noisy_logits = masked_logits + gumbel_noise
    final_logits = torch.where(is_greedy, logits, noisy_logits)
    return torch.argmax(final_logits, dim=-1, keepdim=True)


def _verify_logits_blocks(
    logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    bonus_u: torch.Tensor,
    recover_u: torch.Tensor,
    topk_candidates: int,
    mode: int,
    recover_flat_u: torch.Tensor | None,
    recover_offset: int,
):
    """VLLM_TPU_SAMPLER_LOGITS_BLOCKS: the bonus token ids and the target
    dist callable of `_verify_fused_impl`'s candidates-only path, with one
    block-max reduction over the shared logits rows, row gathers of whole
    candidate blocks, and (with the flat draw) the recovery uniforms read at
    their flat offsets."""
    num_rows, vocab = logits.shape
    blocks_per_row = vocab // CANDIDATE_BLOCK
    blocks_flat = logits.reshape(num_rows * blocks_per_row, CANDIDATE_BLOCK)
    block_max = logits.reshape(num_rows, blocks_per_row, CANDIDATE_BLOCK).amax(dim=-1)
    kmax = topk_candidates // 2 if mode >= 2 else 0
    topp_narrow = mode >= 3

    def blocks_of(rows):
        return lambda ids: row_block_gather(blocks_flat, blocks_per_row, rows, ids)

    bonus_logits = torch.index_select(logits, 0, bonus_logits_indices)
    bonus_token_ids = _sample_from_logits_pre(
        bonus_logits,
        temperatures,
        bonus_u,
        top_k,
        top_p,
        topk_candidates,
        torch.index_select(block_max, 0, bonus_logits_indices),
        blocks_of(bonus_logits_indices),
        kmax,
        topp_narrow,
    ).view(-1)
    target_rows = target_logits_indices
    if recover_flat_u is not None:
        row_base = (
            torch.arange(target_rows.shape[0], device=logits.device, dtype=torch.int64)
            * vocab
            + recover_offset
        ).unsqueeze(-1)

        def recover_at(ids):
            flat = (row_base + ids).reshape(-1)
            return torch.index_select(recover_flat_u, 0, flat).reshape(ids.shape)

    else:

        def recover_at(ids):
            return torch.gather(recover_u, 1, ids)

    def target_dist_fn(draft_token_ids, temps, tk, tp):
        return candidate_target_dist_pre(
            draft_token_ids,
            temps,
            tk,
            tp,
            torch.index_select(block_max, 0, target_rows),
            blocks_of(target_rows),
            lambda b: blocks_of(target_rows)(b.unsqueeze(-1)),
            recover_at,
            topk_candidates,
            kmax,
            topp_narrow,
        )

    return bonus_token_ids, target_dist_fn


def _verify_fused_impl(
    logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    bonus_u: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_lengths: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    max_draft_tokens: int,
    synthetic_mode: bool,
    topk_candidates: int,
    candidates_only: bool = False,
    num_reqs: torch.Tensor | None = None,
    logits_blocks: int = 0,
    recover_flat_u: torch.Tensor | None = None,
    recover_offset: int = 0,
):
    """Non-greedy spec verify of one chunk as one program
    (VLLM_TPU_VERIFY_FUSED): the bonus/target logit gathers, the bonus-token
    sample, the per-position sampling-parameter gathers and the rejection
    sampler, op for op the same as `_sample_spec_verify_chunk`'s separate
    programs. The uniforms come from the caller's eager draws, in the same
    order and shapes, so the random stream is unchanged.

    logits_blocks > 0 (VLLM_TPU_SAMPLER_LOGITS_BLOCKS, candidates-only
    chunks): `_verify_logits_blocks` computes the same values without the
    full target-row copy."""
    target_dist_fn = None
    if logits_blocks and candidates_only and topk_candidates > 0:
        target_logits = None
        bonus_token_ids, target_dist_fn = _verify_logits_blocks(
            logits,
            bonus_logits_indices,
            target_logits_indices,
            temperatures,
            top_k,
            top_p,
            bonus_u,
            recover_u,
            topk_candidates,
            logits_blocks,
            recover_flat_u,
            recover_offset,
        )
    else:
        bonus_logits = torch.index_select(logits, 0, bonus_logits_indices)
        target_logits = torch.index_select(logits, 0, target_logits_indices)
        bonus_token_ids = _sample_from_logits_impl(
            bonus_logits, temperatures, bonus_u, top_k, top_p, topk_candidates
        ).view(-1)
    next_tokens = _random_rejection_sample_impl(
        draft_token_ids,
        target_logits,
        draft_lengths,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        temperatures[segment_ids],
        top_k[segment_ids],
        top_p[segment_ids],
        accept_u,
        recover_u,
        synthetic_conditional_rates,
        synthetic_mode,
        topk_candidates,
        candidates_only,
        target_dist_fn,
    )
    if num_reqs is None:
        return next_tokens
    # Per-row read offsets (`_update_read_offsets_impl` before its group
    # pad/scatter): rows past num_reqs take 0.
    num_valid = (next_tokens != INVALID_TOKEN_ID).sum(dim=1)
    valid = torch.arange(next_tokens.shape[0], device=next_tokens.device) < num_reqs
    row_offsets = torch.where(valid, (num_valid - 1).clamp(min=0), 0)
    return next_tokens, row_offsets


# Strip any dynamic-dim marks a caller's tensor carries (see eagle3).
_verify_fused_compiled = _static_shape_args(_tpu_compile(_verify_fused_impl))
_verify_candidates_compiled = _static_shape_args(
    _tpu_compile(vocab_shard_verify.verify_candidates_impl)
)
_check_candidates_compiled = _static_shape_args(
    _tpu_compile(vocab_shard_verify.check_candidates_impl)
)
# Spec steps between VERIFY_SHARD counter lines.
_VERIFY_SHARD_LOG_STEPS = 200
# VLLM_TPU_VERIFY_SHARD_CHECK totals: rows checked, then the classes of
# vocab_shard_verify.check_candidates_impl ((a) target kept set differs, (b)
# emitted tokens differ, (c) bonus kept set differs at the top-p boundary within
# one bf16 step, (d) other bonus difference), argmax mismatches, tie flags, rows
# whose full logits are not finite, and the candidates whose value differs from
# the full logits at its id (rows, ids, largest difference in bf16 steps).
_SHARD_CHECK_KEYS = (
    "rows",
    "a_target_kept",
    "b_emitted_token",
    "c_bonus_boundary",
    "d_bonus_other",
    "argmax_mismatch",
    "tie_flagged",
    "degenerate_rows",
    "logit_mismatch_rows",
    "logit_mismatch_ids",
    "logit_max_steps",
)


def _split_verify_uniforms(
    u: torch.Tensor,
    bonus_rows: int,
    vocab: int,
    accept_shape: tuple[int, ...],
    recover_rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split one flat uniform draw into the fused verify's bonus, accept and
    recover uniforms, in the order `_sample_spec_verify_fused` draws them."""
    n_bonus = bonus_rows * vocab
    n_accept = math.prod(accept_shape)
    bonus_u = u[:n_bonus].reshape(bonus_rows, vocab)
    accept_u = u[n_bonus : n_bonus + n_accept].reshape(accept_shape)
    recover_u = u[n_bonus + n_accept :].reshape(recover_rows, vocab)
    return bonus_u, accept_u, recover_u


def _verify_uniforms_count(
    bonus_rows: int, vocab: int, accept_shape: tuple[int, ...], recover_rows: int
) -> int:
    return bonus_rows * vocab + math.prod(accept_shape) + recover_rows * vocab


def _verify_fused_one_draw_impl(
    logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    u: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_lengths: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    max_draft_tokens: int,
    synthetic_mode: bool,
    topk_candidates: int,
    candidates_only: bool = False,
    num_reqs: torch.Tensor | None = None,
    logits_blocks: int = 0,
):
    """`_verify_fused_impl` fed by one flat uniform draw
    (VLLM_TPU_VERIFY_ONE_DRAW), split inside the program: the step issues one
    eager uniform program instead of three, and the compiled call gets the
    flat draw rather than views of it."""
    bonus_u, accept_u, recover_u = _split_verify_uniforms(
        u,
        bonus_logits_indices.shape[0],
        logits.shape[-1],
        tuple(draft_token_ids.shape),
        target_logits_indices.shape[0],
    )
    return _verify_fused_impl(
        logits,
        bonus_logits_indices,
        target_logits_indices,
        temperatures,
        top_k,
        top_p,
        bonus_u,
        accept_u,
        recover_u,
        draft_token_ids,
        draft_lengths,
        segment_ids,
        group_indices,
        synthetic_conditional_rates,
        max_draft_tokens,
        synthetic_mode,
        topk_candidates,
        candidates_only,
        num_reqs,
        logits_blocks,
        u if logits_blocks else None,
        bonus_logits_indices.shape[0] * logits.shape[-1]
        + math.prod(draft_token_ids.shape),
    )


_verify_fused_one_draw_compiled = _static_shape_args(
    _tpu_compile(_verify_fused_one_draw_impl)
)


def _verify_one_draw_ro_impl(
    read_offsets: torch.Tensor,
    groups: list[torch.Tensor],
    ro_num_reqs: torch.Tensor,
    *args,
):
    """VLLM_TPU_VERIFY_RO_INGRAPH: `_verify_fused_one_draw_impl` plus the
    post-verify `_update_read_offsets_impl` scatter in one program (the
    offsets are a function of the verify output only). Same ops."""
    out = _verify_fused_one_draw_impl(*args)
    _update_read_offsets_impl(read_offsets, groups, out, ro_num_reqs)
    return out


_verify_one_draw_ro_compiled = _static_shape_args(
    _tpu_compile(_verify_one_draw_ro_impl)
)


def _verify_one_draw_ro_lb_impl(
    read_offsets: torch.Tensor,
    groups: list[torch.Tensor],
    ro_num_reqs: torch.Tensor,
    logits_blocks: int,
    *args,
):
    """`_verify_one_draw_ro_impl` with VLLM_TPU_SAMPLER_LOGITS_BLOCKS."""
    out = _verify_fused_one_draw_impl(*args, None, logits_blocks)
    _update_read_offsets_impl(read_offsets, groups, out, ro_num_reqs)
    return out


_verify_one_draw_ro_lb_compiled = _static_shape_args(
    _tpu_compile(_verify_one_draw_ro_lb_impl)
)


# --- VLLM_TPU_CANDIDATE_VERIFY_PROGRAM: a candidate verify chunk as one program


def _candidate_uniforms_count(
    num_bonus: int, num_drafts: int, num_targets: int, width: int
) -> int:
    """Length of a candidate verify chunk's flat float32 draw: bonus [B, W],
    accept [drafts] and recover [T, W] uniforms, then the two words of the
    in-program full-vocabulary fallback key."""
    return (num_bonus + num_targets) * width + num_drafts + 2


def _split_candidate_uniforms(
    u: torch.Tensor,
    num_bonus: int,
    accept_shape: tuple[int, ...],
    num_targets: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bonus [B, W], accept, recover [T, W] float32 uniforms and the int32
    [2] fallback key, cut in that order from `u`."""
    end_bonus = num_bonus * width
    end_accept = end_bonus + math.prod(accept_shape)
    end_recover = end_accept + num_targets * width
    bonus_u = u[:end_bonus].reshape(num_bonus, width)
    accept_u = u[end_bonus:end_accept].reshape(accept_shape)
    recover_u = u[end_accept:end_recover].reshape(num_targets, width)
    key = (u[end_recover:] * (1 << 24)).to(torch.int32)
    return bonus_u, accept_u, recover_u, key


def _candidate_op_operands(
    local_logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    bounds: torch.Tensor,
    draft_token_ids: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    u: torch.Tensor,
    width: int,
) -> tuple[torch.Tensor, ...]:
    """The candidate op's operands in `candidate_verify_decisions` order,
    each as this rank's [1, ...] block, built from the logits shard, the
    padded per-request sampling params and one flat draw `u`. The bonus
    draws are rounded to the logits dtype, the dtype the op's bonus sampler
    reproduces `sample_from_logits` in. Without a synthetic rate table the
    accept draws fill the (unread) rates slot."""
    bonus_u, accept_u, recover_u, key = _split_candidate_uniforms(
        u,
        bonus_logits_indices.shape[0],
        tuple(draft_token_ids.shape),
        target_logits_indices.shape[0],
        width,
    )
    if synthetic_conditional_rates is None:
        rates = accept_u
    else:
        rates = synthetic_conditional_rates[group_indices.to(torch.int64)]
    per_slot = segment_ids.to(torch.int64)
    operands = (
        local_logits.index_select(0, bonus_logits_indices),
        local_logits.index_select(0, target_logits_indices),
        bounds,
        draft_token_ids,
        temperatures,
        top_k,
        top_p,
        temperatures[per_slot],
        top_k[per_slot],
        top_p[per_slot],
        bonus_u.to(local_logits.dtype),
        accept_u,
        recover_u,
        rates,
        key,
    )
    return tuple(t.unsqueeze(0) for t in operands)


def _candidate_op_tokens(
    decisions: tuple[torch.Tensor, ...],
    draft_token_ids: torch.Tensor,
    draft_lengths: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
) -> torch.Tensor:
    """The rejection sampler's [num_reqs, 1 + K] output from the candidate
    op's [1, ...] results (bonus ids, accepted, recovered ids, ...)."""
    bonus_token_ids = decisions[0][0]
    accepted = decisions[1][0] != 0
    recovered_token_ids = decisions[2][0]
    return assemble_rejection_output(
        accepted,
        recovered_token_ids,
        draft_token_ids,
        draft_lengths,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
    )


def _candidate_verify_body(op, *args) -> torch.Tensor:
    """One candidate verify chunk: `args` are the `_candidate_op_operands`
    inputs followed by draft_lengths and max_draft_tokens."""
    (
        local_logits,
        bonus_logits_indices,
        target_logits_indices,
        bounds,
        draft_token_ids,
        temperatures,
        top_k,
        top_p,
        segment_ids,
        group_indices,
        synthetic_conditional_rates,
        u,
        width,
        draft_lengths,
        max_draft_tokens,
    ) = args
    decisions = op(
        *_candidate_op_operands(
            local_logits,
            bonus_logits_indices,
            target_logits_indices,
            bounds,
            draft_token_ids,
            temperatures,
            top_k,
            top_p,
            segment_ids,
            group_indices,
            synthetic_conditional_rates,
            u,
            width,
        )
    )
    return _candidate_op_tokens(
        decisions,
        draft_token_ids,
        draft_lengths,
        segment_ids,
        group_indices,
        max_draft_tokens,
    )


@functools.cache
def _candidate_verify_program(vocab_size: int, synthetic: bool, fold_ro: bool):
    """The compiled candidate verify chunk for (vocab, synthetic). With
    `fold_ro` (VLLM_TPU_CANDIDATE_VERIFY_RO) it takes the read-offset
    buffer, slot groups and 0-d row count first and runs the post-verify
    `_update_read_offsets_impl` scatter in the same program."""
    op = candidate_verify_op(vocab_size, synthetic)
    if not fold_ro:

        def candidate_verify(*args):
            return _candidate_verify_body(op, *args)

    else:

        def candidate_verify(read_offsets, groups, ro_num_reqs, *args):
            out = _candidate_verify_body(op, *args)
            _update_read_offsets_impl(read_offsets, groups, out, ro_num_reqs)
            return out

    return _static_shape_args(_tpu_compile(candidate_verify))


def _candidate_program_key(
    local_logits: torch.Tensor,
    md: "SpecDecodeMetadata",
    synthetic: bool,
    ro_groups: list[torch.Tensor] | None,
) -> tuple:
    """Identifies one compiled candidate verify program: the shapes that vary
    by verify bucket, and with the read-offset fold the slot-group layout and
    width."""
    assert md.draft_token_ids is not None
    ro = (
        None
        if ro_groups is None
        else (_ro_ingraph_structure(ro_groups), int(ro_groups[0].shape[-1]))
    )
    return (
        tuple(local_logits.shape),
        local_logits.dtype,
        md.bonus_logits_indices.shape[0],
        md.target_logits_indices.shape[0],
        tuple(md.draft_token_ids.shape),
        synthetic,
        ro,
    )


def _on_tpu(t: torch.Tensor) -> bool:
    """Whether `t` lives on the TPU (the device-only verify read-offset paths)."""
    return t.device.type == "tpu"


def _ro_ingraph_structure(groups: list[torch.Tensor]) -> tuple:
    """The width-free layout of a step's read-offset slot groups: every group
    is [width] (per group) or [G, width] (VLLM_TPU_STAGED_WALK_STACKED), and
    the width is the step's target_num_reqs, so serving reaches this layout
    at each of the runner's widths. `alias[i]` is the first group that is the
    same tensor as group i (dynamo guards on repeated inputs)."""
    first: dict[int, int] = {}
    alias = tuple(first.setdefault(id(g), i) for i, g in enumerate(groups))
    return (groups[0].dtype, tuple(tuple(g.shape[:-1]) for g in groups), alias)


def _ro_ingraph_key(
    groups: list[torch.Tensor], call_args: tuple, logits_blocks: int
) -> tuple:
    """Identifies one compiled VERIFY_RO_INGRAPH program, cheaply enough to
    check on every step: the slot groups' count, width and leading dims, the
    verify inputs whose shapes vary by bucket, and the static args.
    `call_args` is the one-draw verify's argument tuple."""
    g0 = groups[0]
    return (
        len(groups),
        tuple(g0.shape),
        tuple(groups[-1].shape),
        g0.dtype,
        tuple(call_args[0].shape),
        call_args[0].dtype,
        call_args[1].shape[0],
        call_args[2].shape[0],
        call_args[6].shape[0],
        tuple(call_args[7].shape),
        call_args[-2],
        call_args[-1],
        logits_blocks,
    )


def _reset_read_offsets(
    read_offsets: torch.Tensor,
    keep_dev: torch.Tensor,
    stacked_groups: torch.Tensor,
    null: torch.Tensor,
) -> None:
    fn = (
        _reset_read_offsets_compiled
        if read_offsets.device.type == "tpu"
        else _reset_read_offsets_impl
    )
    fn(read_offsets, keep_dev, stacked_groups, null)


def _rollback_offsets_seed(read_offsets: torch.Tensor, dst_t: torch.Tensor) -> None:
    fn = (
        _rollback_offsets_seed_compiled
        if read_offsets.device.type == "tpu"
        else _rollback_offsets_seed_impl
    )
    fn(read_offsets, dst_t)


def _rollback_offsets_migrate(
    read_offsets: torch.Tensor, src_t: torch.Tensor, dst_t: torch.Tensor
) -> None:
    fn = (
        _rollback_offsets_migrate_compiled
        if read_offsets.device.type == "tpu"
        else _rollback_offsets_migrate_impl
    )
    fn(read_offsets, src_t, dst_t)


def gdn_window_log_group_ids(kv_cache_config, ckpt_window: int) -> frozenset[int]:
    """Mamba groups whose state is checkpoint block 0 plus the GDN draft log.

    Under VLLM_TPU_GDN_WINDOW_LOG the GDN kernel keeps the state after window
    position 0 in checkpoint block 0 and the operands of draft positions 1..K
    in that block's spare rows; the read offset counts the logged positions
    to apply. Other mamba groups (the PLE short conv) keep one checkpoint
    block per window position. Empty without speculative checkpoints.
    """
    if ckpt_window <= 1:
        return frozenset()
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

    return frozenset(
        gid
        for gid, group in enumerate(kv_cache_config.kv_cache_groups)
        if isinstance(group.kv_cache_spec, MambaSpec)
        and group.kv_cache_spec.mamba_type == MambaAttentionBackendEnum.GDN_ATTN
    )


def _spec_logprob_row_tokens(
    next_tokens: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    draft_lengths: torch.Tensor,
    final_logits_indices: torch.Tensor,
) -> torch.Tensor:
    """The token each verify-logits row's slot chose, for gather_logprobs.

    Request `r` owns rows `bonus_logits_indices[r] - draft_lengths[r]`
    through `bonus_logits_indices[r]`: its draft slots, then its bonus slot,
    matching the slot columns of the rejection output `next_tokens`
    ([num_reqs, 1 + K]). Rejected slots, padded requests and rows no slot
    maps to get token 0; the host drops their rows.

    Padded requests are recognized without a request count: they carry
    bonus index 0 and no drafts, so their rows start at 0, while every real
    request after the first starts past the rows of the ones before it.

    Returns an int64 [num_rows, 1] tensor, num_rows = len(final_logits_indices).
    """
    num_rows = final_logits_indices.shape[0]
    num_slots = next_tokens.shape[1]
    slot = torch.arange(num_slots, device=next_tokens.device, dtype=torch.int64)
    lengths = draft_lengths.to(torch.int64)
    start = bonus_logits_indices.to(torch.int64) - lengths
    req = torch.arange(start.shape[0], device=next_tokens.device, dtype=torch.int64)
    real_req = (req == 0) | (start > 0)
    rows = start[:, None] + slot[None, :]
    valid = (
        real_req[:, None]
        & (slot[None, :] <= lengths[:, None])
        & (next_tokens != INVALID_TOKEN_ID)
        & (rows < num_rows)
    )
    # Invalid slots all land on one extra row that is sliced off below.
    rows = torch.where(valid, rows, num_rows)
    tokens = torch.where(valid, next_tokens.to(torch.int64), 0)
    out = torch.zeros(num_rows + 1, dtype=torch.int64, device=next_tokens.device)
    out = out.scatter(0, rows.flatten(), tokens.flatten())
    return out[:num_rows, None]


def mtp_prefill_warmup_block_ids(
    kv_cache_groups, vllm_config, max_pos: int, max_model_len: int, top: int
) -> tuple[list[list[int]], int]:
    """Per-group block IDs of the MTP prefill warmup's synthetic request of
    ``max_pos`` tokens, from the top of the pool, and the largest count.

    Each group counts in its own block-table units
    (``KVCacheSpec.max_num_blocks_per_req``), as the spec-decode warmups do:
    a ring (``CircularBufferSpec``) holds one block per request, and a
    DCP-sharded spec a share. Counting ``cdiv(max_pos, block_size)`` instead
    overran a group's block-table row at P=128 the first time a Qwen4Exp
    producer ran this warmup (q38 F2 smoke attempt 4, j-b6a2e002: "could not
    broadcast input array from shape (33,) into shape (32,)")."""
    ids, most = [], 0
    for group in kv_cache_groups:
        spec = group.kv_cache_spec
        if vllm_config is None or not hasattr(spec, "max_num_blocks_per_req"):
            # A stand-in spec / runner without a config (unit tests): the
            # plain token count, as before this helper.
            size = int(spec.block_size)
            n = min(cdiv(max_pos, size), cdiv(max_model_len, size))
        else:
            n = min(
                int(spec.max_num_blocks_per_req(vllm_config, max_pos)),
                int(spec.max_num_blocks_per_req(vllm_config, max_model_len)),
            )
        ids.append(list(range(top - n, top)))
        most = max(most, n)
    return ids, most


def _substitute_placeholder_token_impl(
    input_ids: torch.Tensor,
    token_in_tpu_cur_input_indices: torch.Tensor,
    token_in_tpu_pre_next_tokens_indices: torch.Tensor,
    next_tokens: torch.Tensor,
):
    """Substitute placeholder tokens from TPU for async scheduler.

    Padding scheme (set up by `_apply_async_token_substitution`):
      - `token_in_tpu_cur_input_indices`: real-slot indices followed by all
        other indices in ascending order; the tail entries re-target slots
        that should keep their current values.
      - `token_in_tpu_pre_next_tokens_indices`: real `next_tokens` indices
        followed by `-1` sentinels at the padded positions.
    The `-1` sentinel is the mask source; the program is shape-only so it
    does not recompile when the active count changes.

    Args:
        input_ids: device tensor [N] where N is the bucketed input size.
        token_in_tpu_cur_input_indices: int tensor [N], destination slots.
        token_in_tpu_pre_next_tokens_indices: int tensor [N], source slots
            in `next_tokens`; -1 marks a padding slot to leave unchanged.
        next_tokens: int tensor of tokens from the previous async step.
    Return:
        input_ids with real placeholders replaced; padding slots untouched.
    """
    assert (
        input_ids.shape[0]
        == token_in_tpu_cur_input_indices.shape[0]
        == token_in_tpu_pre_next_tokens_indices.shape[0]
    )
    mask = token_in_tpu_pre_next_tokens_indices > -1
    # clamp_min(0) gives a safe in-range gather index for the -1 sentinel
    # slots; their gathered values are discarded by `mask` in `where`.
    safe_idx = torch.clamp_min(token_in_tpu_pre_next_tokens_indices, 0)
    new_token_values = next_tokens[safe_idx].to(input_ids.dtype)
    original_values = input_ids[token_in_tpu_cur_input_indices]
    update_values = torch.where(mask, new_token_values, original_values)
    input_ids.scatter_(0, token_in_tpu_cur_input_indices, update_values)
    return input_ids


_substitute_placeholder_token = tpu_compile(_substitute_placeholder_token_impl)

def _subst_prefix_impl(next_tokens: torch.Tensor, num_tokens: int, dtype: torch.dtype):
    """VLLM_TPU_SUBST_FRESH_IDS: fast token substitution's 1:1 steady-decode
    source, `next_tokens.flatten()[:num_tokens]`, as its own buffer. The eager
    slice is a view of the previous step's padded source, and torch_tpu
    re-materializes that view with an `execute_as_strided` program before
    every compiled consumer of the input ids (step inputs, target forward,
    draft). `clone` keeps the output from aliasing the input."""
    return next_tokens.reshape(-1)[:num_tokens].to(dtype).clone()


_subst_prefix_compiled = _static_shape_args(_tpu_compile(_subst_prefix_impl))


def _subst_prefix_extract_impl(
    next_tokens: torch.Tensor,
    num_tokens: int,
    dtype: torch.dtype,
    logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
):
    """VLLM_TPU_SUBST_EXTRACT_FUSED: `_subst_prefix_impl` plus the verified
    draft tokens `extract_draft_token_ids` gathers from the substituted ids,
    in one program instead of two (same integer gathers)."""
    ids = next_tokens.reshape(-1)[:num_tokens].to(dtype)
    drafts = ids.index_select(
        0, logits_indices.index_select(0, target_logits_indices + 1)
    )
    return ids.clone(), drafts


_subst_prefix_extract_compiled = _static_shape_args(
    _tpu_compile(_subst_prefix_extract_impl)
)


# VLLM_TPU_SUBST_STATIC_ARGS: the input ids reaching the async substitution can
# carry the forward's dynamic-dim stamp, so the same shape compiled a second
# time mid-run (~10 live compiles per run, ~70 ms each); strip it. Stripped
# with an owned alias (not `_static_shape_args`'s `a[:]` view): the program
# mutates the ids in place, and the caller gets its own input tensor back, so
# the forward receives exactly the object it gets with the flag off.
_substitute_placeholder_token_static = static_shape_args_owned(
    _substitute_placeholder_token
)
# The uncompiled function, for regions that inline it (VLLM_TPU_PREFWD_PREP_FOLD).


def _subtract_num_rejected_tokens_compiled(*args):
    """VLLM_TPU_SUBTRACT_REJECTED_COMPILED: the async-spec rejected-count
    correction as one program instead of ~10 eager dispatches per step."""
    global _subtract_num_rejected_tokens_fn
    if _subtract_num_rejected_tokens_fn is None:
        from vllm_torchtpu.runner.tpu_runner_async_output import (
            subtract_num_rejected_tokens,
        )

        _subtract_num_rejected_tokens_fn = _static_shape_args(
            torch.compile(
                subtract_num_rejected_tokens,
                backend="tpu",
                fullgraph=True,
                dynamic=False,
            )
        )
    return _subtract_num_rejected_tokens_fn(*args)


_subtract_num_rejected_tokens_fn = None


def _extract_drafts_compiled(*args):
    """VLLM_TPU_EXTRACT_DRAFTS_COMPILED: `extract_draft_token_ids` as one
    static-shape compiled program per (input ids, logits indices) length pair,
    warmed by `_precompile_extract_drafts`. Run eagerly, the gather compiled
    every new pair mid-serve: the ids length is the step's token bucket and the
    index length its padded logits length, and warmup ran neither."""
    global _extract_drafts_fn
    if _extract_drafts_fn is None:
        from vllm_torchtpu.runner.tpu_runner_async_output import (
            extract_draft_token_ids,
        )

        _extract_drafts_fn = _static_shape_args(_tpu_compile(extract_draft_token_ids))
    return _extract_drafts_fn(*args)


_extract_drafts_fn = None


def _serving_num_threads() -> int:
    """Torch intra-op thread count serving runs at: what vLLM's
    `set_torch_threads_for_runtime` (called from compile_or_warm_up_model)
    leaves, i.e. 1 unless OMP_NUM_THREADS was set outside vLLM."""
    try:
        from vllm.utils.torch_utils import OMP_NUM_THREADS_SET_BY_VLLM
    except ImportError:
        OMP_NUM_THREADS_SET_BY_VLLM = "VLLM_OMP_NUM_THREADS_SET_BY_VLLM"
    if (
        os.environ.get("OMP_NUM_THREADS") is not None
        and os.environ.get(OMP_NUM_THREADS_SET_BY_VLLM) != "1"
    ):
        return torch.get_num_threads()
    return 1


@contextlib.contextmanager
def _serving_torch_threads():
    """VLLM_TPU_WARM_SERVING_THREADS: run a precompile pass at serving's torch
    thread count. Dynamo guards on `torch.get_num_threads()` (GLOBAL_STATE), and
    the passes run from initialize_kv_cache (substitute_placeholder_token,
    mamba seed copies) come before compile_or_warm_up_model drops the threads
    to 1: every shape they warm compiled again on its first served step."""
    if not envs.VLLM_TPU_WARM_SERVING_THREADS:
        yield
        return
    saved = torch.get_num_threads()
    target = _serving_num_threads()
    if target == saved:
        yield
        return
    torch.set_num_threads(target)
    try:
        yield
    finally:
        torch.set_num_threads(saved)


def _copy_slice_whole(
    from_tensor: torch.Tensor, to_tensor: torch.Tensor, length: int
) -> torch.Tensor:
    """VLLM_TPU_SAMPLING_COPIES_WHOLE: `vllm.v1.utils.copy_slice` (used by
    InputBatch._make_sampling_metadata) copying the whole 1-D device buffer.

    Upstream writes `to_tensor[:length]`, a slice write that TorchTPU runs as an
    eager copy__as_strided_inverse program per `length` (the live request
    count), so each new batch size compiled one mid-serve. The whole buffer is
    one shape. The returned `[:length]` view holds the same values as
    upstream's; only slots past `length`, which no reader indexes, change."""
    if (
        to_tensor.dim() != 1
        or from_tensor.shape != to_tensor.shape
        or from_tensor.dtype != to_tensor.dtype
    ):
        return to_tensor[:length].copy_(from_tensor[:length], non_blocking=True)
    to_tensor.copy_(from_tensor, non_blocking=True)
    return to_tensor[:length]


# InputBatch's (device, pinned CPU) 1-D sampling buffer pairs that
# `_make_sampling_metadata` refreshes with copy_slice.
_SAMPLING_COPY_PAIRS = (
    ("temperature", "temperature_cpu_tensor"),
    ("top_p", "top_p_cpu_tensor"),
    ("top_k", "top_k_cpu_tensor"),
    ("frequency_penalties", "frequency_penalties_cpu_tensor"),
    ("presence_penalties", "presence_penalties_cpu_tensor"),
    ("repetition_penalties", "repetition_penalties_cpu_tensor"),
)


def _install_sampling_copies_whole() -> bool:
    """Point `vllm.v1.worker.gpu_input_batch.copy_slice` at `_copy_slice_whole`.
    Returns False if upstream no longer imports copy_slice there."""
    from vllm.v1.worker import gpu_input_batch

    if not hasattr(gpu_input_batch, "copy_slice"):
        return False
    gpu_input_batch.copy_slice = _copy_slice_whole
    return True


def _extract_drafts_shapes(
    num_tokens_paddings: list[int], max_logits_len: int
) -> list[tuple[int, int]]:
    """(input ids length, padded logits length) pairs a verify step can reach:
    both are token buckets, and a step samples at most one logits row per
    token and at most `max_logits_len` rows."""
    return [
        (n, m)
        for n in num_tokens_paddings
        for m in num_tokens_paddings
        if m <= n and m <= max_logits_len
    ]


def _subtract_rejected_shapes(
    max_num_reqs: int,
    width: int,
    num_tokens_paddings: list[int],
    targets: set[int],
    pad_rows: bool,
) -> set[tuple[int, int, int]]:
    """(rows, tokens, seq_lens slots) the compiled rejected-count correction is
    warmed for: steady spec decode at every request count (exact and bucketed
    rows) in the bucket holding `rows * width` verify tokens, plus, with
    VLLM_TPU_SUBTRACT_REJECTED_PAD_ROWS, `max_num_reqs` rows at every token
    bucket (prefill/mixed steps, see `_pad_rejected_rows`)."""
    shapes: set[tuple[int, int, int]] = set()
    for n in range(1, max_num_reqs + 1):
        if n * width > num_tokens_paddings[-1]:
            break
        tokens = _get_padded_token_len(num_tokens_paddings, n * width)
        for rows in {n, _get_padded_num_reqs_with_upper_limit(n, max_num_reqs)}:
            for target in targets:
                shapes.add((rows, tokens, target))
    if pad_rows:
        for tokens in num_tokens_paddings:
            for target in targets:
                shapes.add((max_num_reqs, tokens, target))
    return shapes


def _pad_rejected_rows(num_rejected: torch.Tensor, rows: int) -> torch.Tensor:
    """VLLM_TPU_SUBTRACT_REJECTED_PAD_ROWS: `num_rejected` zero-padded to
    `rows`. The correction reads it only at indices of real requests (below its
    original length; -1 slots are masked), so the result is unchanged while its
    shape stops varying with the previous step's request count."""
    n = num_rejected.shape[0]
    if n >= rows:
        return num_rejected
    return torch.nn.functional.pad(num_rejected, (0, rows - n))


# The pad as its own compiled program per row count: run eagerly, torch-tpu's
# deferred fusion merges it with per-step-varying neighbours, so warmup's eager
# pad never matched serving's and it compiled mid-serve (j-07c68dc0: 109
# compiles, ~30 ms each).
_pad_rejected_rows_compiled = _static_shape_args(
    torch.compile(_pad_rejected_rows, backend="tpu", fullgraph=True, dynamic=False)
)


def _spec_tail(next_tokens, drafts, draft_lengths, rows, num_reqs, bound):
    """One async-spec step's substitution source, padded to `bound`, and its
    per-request rejected count: `assemble_spec_next_tokens`,
    `compute_num_rejected`, the row fits and the source pad in one function."""
    from vllm_torchtpu.runner.tpu_runner_async_output import (
        assemble_spec_next_tokens,
        compute_num_rejected,
    )
    from vllm_torchtpu.spec_decode.utils import fit_rows

    src = assemble_spec_next_tokens(next_tokens, fit_rows(drafts, rows), num_reqs)
    num_rejected = compute_num_rejected(next_tokens, fit_rows(draft_lengths, rows))
    if src.shape[0] < bound:
        src = torch.nn.functional.pad(src, (0, bound - src.shape[0]))
    return src, num_rejected


_spec_tail_compiled = _static_shape_args(_tpu_compile(_spec_tail))


def _spec_tail_stack(next_tokens, draft_lengths, rows, num_reqs, bound, n, *steps):
    """VLLM_TPU_SPEC_TAIL_STACK: `_spec_tail` taking the drafter's K per-step
    `[p]` tokens, stacked and sliced to the chunk's `n` requests in-graph (the
    stack/slice `DraftStepTokens.materialize` runs eagerly)."""
    drafts = torch.stack(steps, dim=1)[:n]
    return _spec_tail(next_tokens, drafts, draft_lengths, rows, num_reqs, bound)


_spec_tail_stack_compiled = _static_shape_args(_tpu_compile(_spec_tail_stack))


def _spec_tail_stack_key(next_tokens, draft_lengths, n, steps) -> tuple:
    """The shapes `_spec_tail_stack_compiled` specializes on (with `n`)."""
    return (
        tuple(next_tokens.shape),
        next_tokens.dtype,
        tuple(draft_lengths.shape),
        draft_lengths.dtype,
        n,
        tuple((tuple(t.shape), t.dtype) for t in steps),
    )


def _spec_tail_stack_dense0(
    next_tokens, draft_lengths, rows, num_reqs, bound, n, p, step0_base, *rest
):
    """VLLM_TPU_SPEC_TAIL_DENSE_STEP0: `_spec_tail_stack` taking draft step 0
    as the untrimmed 1-D tensor its `[:p]` view was cut from, sliced in-graph.
    torch_tpu materializes every view handed to a compiled program with a
    program of its own (a 2-instruction param -> copy); a base is dense."""
    return _spec_tail_stack(
        next_tokens, draft_lengths, rows, num_reqs, bound, n, step0_base[:p], *rest
    )


_spec_tail_stack_dense0_compiled = _static_shape_args(
    torch.compile(_spec_tail_stack_dense0, backend="tpu", fullgraph=True, dynamic=False)
)


def _dense_step0_base(step0: torch.Tensor) -> torch.Tensor | None:
    """The tensor `step0` is a leading `[:p]` slice of, when that tensor is
    1-D and contiguous and the slice starts at its first element with unit
    stride, so `base[:p]` reads exactly `step0`'s elements; else None (step 0
    is dense already, or a view of another kind)."""
    return _dense_step0_base_or_reason(step0)[0]


def _dense_step0_base_or_reason(
    step0: torch.Tensor,
) -> tuple[torch.Tensor | None, str]:
    """`(_dense_step0_base(step0), "")`, or `(None, why not)`."""
    base = step0._base
    if base is None:
        return None, "step 0 is not a view (no _base)"
    if step0.dim() != 1 or base.dim() != 1:
        return None, f"step 0 is a {step0.dim()}-D view of a {base.dim()}-D tensor"
    try:
        if base.dtype != step0.dtype:
            return None, f"step 0's base is {base.dtype}, step 0 {step0.dtype}"
        if not base.is_contiguous():
            return None, "step 0's base is not contiguous"
        if step0.shape[0] > base.shape[0]:
            return None, "step 0 is longer than its base"
        if step0.shape[0] > 1 and step0.stride(0) != 1:
            return None, f"step 0 has stride {step0.stride(0)}"
        if step0.storage_offset() != base.storage_offset():
            return None, "step 0 does not start at its base's first element"
    except (RuntimeError, NotImplementedError) as e:
        # A tensor without strided storage metadata: keep the stock path.
        return None, f"no strided metadata ({type(e).__name__})"
    return base, ""


def _spec_tail_step0_base(drafts: DraftStepTokens) -> tuple[torch.Tensor | None, str]:
    """VLLM_TPU_SPEC_TAIL_DENSE_STEP0: `(base, "")` when draft step 0 is a
    leading `[:p]` slice of the 1-D `base` -- the base the drafter recorded
    (`DraftStepTokens.step0_base`: MK draft step 0's `[capacity]` token), else
    the view's own `_base` (`_dense_step0_base`) -- or `(None, why not)`."""
    step0 = drafts.steps[0]
    base = drafts.step0_base
    source = drafts.step0_source
    if base is not None:
        if not (
            base.dim() == 1
            and step0.dim() == 1
            and base.dtype == step0.dtype
            and step0.shape[0] <= base.shape[0]
        ):
            return None, (
                f"the drafter's step-0 base {tuple(base.shape)} {base.dtype} does "
                f"not hold step 0 {tuple(step0.shape)} {step0.dtype}"
            )
        return base, ""
    view_base, why = _dense_step0_base_or_reason(step0)
    if source == "mk_step0_loop":
        # All K tokens are that program's [capacity] outputs: nothing is sliced.
        return None, (
            "step 0 comes from VLLM_TPU_MK_DRAFT_STEP0_LOOP_PROGRAM's one program, "
            f"[capacity] long, no [:p] slice; {why}"
        )
    if view_base is not None:
        return view_base, ""
    if source == "mk" and step0._base is None:
        return None, (
            "step 0 is MK draft step 0's own [capacity] output, no [:p] slice "
            f"(MK_DRAFT_ROWS_FRESH at p == capacity); {why}"
        )
    if source == "stock":
        return None, f"step 0 is the stock draft step's token (no MK step 0); {why}"
    return None, why


def _spec_tail_stack_dense0_key(next_tokens, draft_lengths, n, steps, base) -> tuple:
    """The shapes `_spec_tail_stack_dense0_compiled` specializes on: the stack
    key of the same steps plus step 0's base."""
    return _spec_tail_stack_key(next_tokens, draft_lengths, n, steps) + (
        ("dense_step0", tuple(base.shape), base.dtype),
    )


def _prep_fold_impl(
    seq_lens,
    positions,
    num_rejected,
    seq_lens_subtract_indices,
    positions_subtract_indices,
    next_tokens,
    logits_indices,
    target_logits_indices,
    starts,
    state_indices,
    store,
    scalars,
    previous,
    current,
    input_ids=None,
    cur_input_indices=None,
    pre_next_tokens_indices=None,
    *,
    num_tokens: int,
    ids_dtype: torch.dtype,
    window: bool,
    pooled: bool,
    spec_window: int,
    eos_token_id: int,
    ngram_size: int,
):
    """VLLM_TPU_PREFWD_PREP_FOLD: a steady verify step's pre-forward prep as
    one function, so it compiles to one program instead of three or four: the
    async-spec rejected-count correction (`subtract_num_rejected_tokens`), the
    1:1 token substitution with the verified-draft gather
    (`_subst_prefix_extract_impl`) and the qwen4 step inputs
    (`fused_step_inputs`, functional). The existing functions, unchanged, in
    the order the unfolded step runs them; integer ops only, so the outputs
    are bitwise the unfolded ones. Returns (seq_lens, positions, input ids,
    drafts, context, history, slots, valid_tokens, record).

    With `input_ids` (and fast substitution's padded `num_tokens`-long index
    pair) the substitution is not the 1:1 slice: it is
    `_substitute_placeholder_token` on a copy of `input_ids` from the flat
    int64 source (`_warmed_next_tokens`), then `extract_draft_token_ids`."""
    from vllm_torchtpu.models.vllm.qwen4_exp.inputs import fused_step_inputs
    from vllm_torchtpu.runner.tpu_runner_async_output import (
        extract_draft_token_ids,
        subtract_num_rejected_tokens,
    )

    seq_lens, positions = subtract_num_rejected_tokens(
        seq_lens,
        positions,
        num_rejected,
        seq_lens_subtract_indices,
        positions_subtract_indices,
    )
    if input_ids is None:
        ids, drafts = _subst_prefix_extract_impl(
            next_tokens, num_tokens, ids_dtype, logits_indices, target_logits_indices
        )
    else:
        ids = _substitute_placeholder_token_impl(
            input_ids.clone(),
            cur_input_indices,
            pre_next_tokens_indices,
            next_tokens.reshape(-1).to(torch.int64),
        )
        drafts = extract_draft_token_ids(ids, logits_indices, target_logits_indices)
    prepped = fused_step_inputs(
        starts,
        seq_lens,
        state_indices,
        store,
        scalars,
        previous,
        current,
        ids,
        window=window,
        pooled=pooled,
        spec_window=spec_window,
        eos_token_id=eos_token_id,
        ngram_size=ngram_size,
        functional=True,
    )
    return (seq_lens, positions, ids, drafts, *prepped)


_prep_fold_compiled = _static_shape_args(tpu_compile(_prep_fold_impl))


def _direct(fn, name: str, *, allow_held: bool = False):
    """`fn` behind its process-wide `DirectCall` (compilation/direct_exec.py):
    each call shape's executable is recorded on its first call (warmup) and
    called directly after that, skipping Dynamo and the AOTAutograd wrapper."""
    from vllm_torchtpu.compilation.direct_exec import direct_call

    return direct_call(fn, name, allow_held=allow_held)


def _fused_lmhead_topk_impl(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    k: int,
    num_pad: int,
    v_tile: int,
    org_vocab_start_index: int,
    tp_size: int,
) -> torch.Tensor:
    from vllm.distributed import tensor_model_parallel_all_gather
    from vllm_torchtpu.layers.adapter.fused_lmhead_topk import fused_lmhead_topk_torch

    values, ids = fused_lmhead_topk_torch(
        hidden_states, weight, k=k, num_pad=num_pad, v_tile=v_tile
    )
    ids = ids + org_vocab_start_index
    pairs = torch.cat([values.float(), ids.float()], dim=-1)
    if tp_size > 1:
        pairs = tensor_model_parallel_all_gather(pairs, dim=-1)
    return pairs


_fused_lmhead_topk_compiled = tpu_compile(_fused_lmhead_topk_impl)


def _fused_lmhead_topk_selected_impl(
    hidden_states: torch.Tensor,
    indices_do_sample: torch.Tensor,
    weight: torch.Tensor,
    k: int,
    num_pad: int,
    v_tile: int,
    org_vocab_start_index: int,
    tp_size: int,
) -> torch.Tensor:
    selected = torch.index_select(hidden_states, 0, indices_do_sample)
    return _fused_lmhead_topk_impl(
        selected, weight, k, num_pad, v_tile, org_vocab_start_index, tp_size
    )


_fused_lmhead_topk_selected_compiled = _static_shape_args(
    tpu_compile(_fused_lmhead_topk_selected_impl)
)


def _prep_fold_reference(*args, fault: bool = False, **static):
    """VLLM_TPU_PREFWD_PREP_FOLD_CHECK: the unfolded sequence the folded program
    replaces, eagerly (`fault`: seq_lens - 1, the positive control)."""
    from vllm_torchtpu.models.vllm.qwen4_exp.inputs import fused_step_inputs
    from vllm_torchtpu.runner.tpu_runner_async_output import (
        extract_draft_token_ids,
        subtract_num_rejected_tokens,
    )

    seq_lens, positions, num_rejected, seq_idx, pos_idx, src, logits, target = args[:8]
    starts, state_indices, store, scalars, previous, current = args[8:14]
    subst = args[14:]
    if fault:
        seq_lens = seq_lens - 1
    seq_lens, positions = subtract_num_rejected_tokens(
        seq_lens, positions, num_rejected, seq_idx, pos_idx
    )
    if subst and subst[0] is not None:
        ids = _substitute_placeholder_token_impl(
            subst[0].clone(), *subst[1:], src.reshape(-1).to(torch.int64)
        )
    else:
        ids = _subst_prefix_impl(src, static["num_tokens"], static["ids_dtype"])
    drafts = extract_draft_token_ids(ids, logits, target)
    prepped = fused_step_inputs(
        starts,
        seq_lens,
        state_indices,
        store,
        scalars,
        previous,
        current,
        ids,
        window=static["window"],
        pooled=static["pooled"],
        spec_window=static["spec_window"],
        eos_token_id=static["eos_token_id"],
        ngram_size=static["ngram_size"],
        functional=True,
    )
    return (seq_lens, positions, ids, drafts, *prepped)


def _prep_fold_key(args, static) -> tuple:
    """What the folded program's compiled graph is specialized on: every tensor
    input's shape and dtype, which inputs are the same tensor, and the static
    arguments. Serving folds only keys warmup compiled."""
    leaves: list[torch.Tensor] = []
    for a in args:
        leaves.extend(a if isinstance(a, tuple) else () if a is None else (a,))
    first = {}
    sig = tuple(
        (tuple(t.shape), t.dtype, first.setdefault(id(t), i))
        for i, t in enumerate(leaves)
    )
    return sig, tuple(sorted(static.items()))


def _prep_fold_shapes(
    max_num_reqs: int, width: int, num_tokens_paddings: list[int]
) -> set[tuple[int, int]]:
    """(rejected-count rows, token bucket) of the steady verify steps the fold
    can serve: the 1:1 substitution needs `n * width` verify tokens to fill a
    token bucket exactly, and the previous step's rejected counts have the
    request count's exact or bucketed rows (as `_subtract_rejected_shapes`)."""
    shapes: set[tuple[int, int]] = set()
    buckets = set(num_tokens_paddings)
    for n in range(1, max_num_reqs + 1):
        if n * width in buckets:
            for rows in _prep_fold_rows(n, max_num_reqs):
                shapes.add((rows, n * width))
    return shapes


# The rejected counts come from the previous step, so their rows are the
# previous step's request count: this step's n, or a few more when requests
# finished in between (served c16 logged rows n+1 and n+2 as unwarmed keys).
PREP_FOLD_PREV_ROWS = 3
# A one-request prefill step (`_assemble_async_prefill_bootstrap`: one zero row
# per prefilled request) hands the next verify step one rejected-count row,
# whatever its request count: served za11 logged rows 1 at full-batch token
# buckets as the only unwarmed keys (~1% of AgentX steps, more under GSM8K).
PREP_FOLD_BOOTSTRAP_ROWS = (1,)


# VLLM_TPU_PREFWD_PREP_FOLD self-check: of the steps that ran the async-spec
# rejected-count correction, how many folded it into the prep program, and why
# the rest did not ("precheck": not the one-chunk verify step `_prep_fold_precheck`
# folds; "unwarmed": `_try_prep_fold` found no warmed key for its shapes). Logged
# on TP rank 0 after the first PREP_FOLD_LOG_FIRST such steps and then every
# PREP_FOLD_LOG_EVERY. Counting only; no decision reads these.
PREP_FOLD_LOG_FIRST, PREP_FOLD_LOG_EVERY = 1000, 50000


def _prep_fold_rank0() -> bool:
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return get_tensor_model_parallel_rank() == 0
    except Exception:  # no TP group (CPU tests, tools)
        return True


def prep_fold_recorded_line(counts: dict[str, int]) -> str:
    """The self-check line: "PREFWD_PREP_FOLD recorded: folded n/m steps (x%),
    unfolded: precheck a, unwarmed b"."""
    n = counts.get("folded", 0)
    m = n + counts.get("precheck", 0) + counts.get("unwarmed", 0)
    return (
        f"PREFWD_PREP_FOLD recorded: folded {n}/{m} steps "
        f"({100.0 * n / m if m else 0.0:.1f}%), unfolded: "
        f"precheck {counts.get('precheck', 0)}, unwarmed {counts.get('unwarmed', 0)}"
    )


def _prep_fold_rows(n: int, max_num_reqs: int) -> set[int]:
    """Rejected-count row counts warmed for a step of `n` requests: exact and
    bucketed `n`, the previous step's count up to PREP_FOLD_PREV_ROWS more, and
    PREP_FOLD_BOOTSTRAP_ROWS (the first verify step after a one-request prefill)."""
    rows = {n, _get_padded_num_reqs_with_upper_limit(n, max_num_reqs)}
    rows.update(range(n + 1, min(n + PREP_FOLD_PREV_ROWS, max_num_reqs) + 1))
    rows.update(PREP_FOLD_BOOTSTRAP_ROWS)
    return rows


def _prep_fold_scatter_shapes(
    max_num_reqs: int, width: int, num_tokens_paddings: list[int]
) -> set[tuple[int, int]]:
    """(rejected-count rows, token bucket) of the steady verify steps the fold
    serves with the substitution scatter (verify tokens not filling the bucket,
    or rows that moved): every request count, in the bucket holding its
    `n * width` tokens, exact and bucketed rows."""
    shapes: set[tuple[int, int]] = set()
    for n in range(1, max_num_reqs + 1):
        if n * width > num_tokens_paddings[-1]:
            break
        tokens = _get_padded_token_len(num_tokens_paddings, n * width)
        for rows in _prep_fold_rows(n, max_num_reqs):
            shapes.add((rows, tokens))
    return shapes


logger = init_logger(__name__)


def _pp_step[**P, R](
    method: Callable[Concatenate[Any, P], R],
) -> Callable[Concatenate[Any, P], R]:
    """Brackets a runner call that traces device ops with the pipeline wave's
    step."""

    @functools.wraps(method)
    def wrapper(self: Any, *args: P.args, **kwargs: P.kwargs) -> R:
        wave = self._pp_wave
        if wave is None:
            return method(self, *args, **kwargs)
        with wave.step():
            return method(self, *args, **kwargs)

    return wrapper


def _spec_warmup_block_ids(
    group_nblks: list[int], first: int
) -> tuple[list[int], ...]:
    """Disjoint block ids for one synthetic warmup request, one range per
    kv-cache group, laid out back to back from ``first``.

    Ids must not repeat across groups: in a unified pool (Qwen4Exp pooled
    cache) a block id is one pool page for every group, so a shared id makes
    main KV, compressed keys, rings, GDN state and PLE of the warmup request
    overwrite each other, as ``Qwen4ExpPooledCache.dummy_metadata`` notes.
    """
    ids, lo = [], first
    for g_nblk in group_nblks:
        ids.append(list(range(lo, lo + g_nblk)))
        lo += g_nblk
    return tuple(ids)


def _warmup_sampling_kwargs(candidate_path: bool) -> list[dict[str, bool]]:
    """Keyword arguments per synthetic spec warmup run: greedy, sampled over
    the full logits, and with `candidate_path` (VLLM_TPU_VERIFY_SHARD_TOPK)
    also sampled on the candidate path, whose live dispatch (per-candidate
    uniforms, the candidate verify) is a distinct set of programs."""
    variants = [{"greedy": True}, {"greedy": False}]
    if candidate_path:
        variants.append({"greedy": False, "candidates": True})
    return variants


def _warmup_sampling_params(greedy: bool, top_k: int) -> Any:
    """SamplingParams of a synthetic warmup request; a positive `top_k` (one
    the vocabulary-shard candidates serve) applies to a sampled request."""
    from vllm.sampling_params import SamplingParams

    if greedy:
        return SamplingParams(temperature=0.0)
    if top_k > 0:
        return SamplingParams(temperature=1.0, top_k=top_k)
    return SamplingParams(temperature=1.0)


def _spec_warmup_all_token_ids(
    req_ids: list[str], num_computed_tokens: list[int]
) -> dict[str, list[int]]:
    """Build complete synthetic token histories for async cached requests."""
    assert len(req_ids) == len(num_computed_tokens), (
        "spec-decode warmup request IDs and computed-token counts must align: "
        f"requests={len(req_ids)}, counts={len(num_computed_tokens)}"
    )
    # The current sampled token is not computed yet, so the complete sequence
    # contains num_computed + 1 tokens at scheduler handoff.
    return {
        req_id: [0] * (num_computed + 1)
        for req_id, num_computed in zip(req_ids, num_computed_tokens)
    }


@contextmanager
def _suspend_kv_transfer_group() -> Iterator[None]:
    """Hide the process-global connector during worker-local warmup."""
    connector = kv_transfer_state._KV_CONNECTOR_AGENT
    kv_transfer_state._KV_CONNECTOR_AGENT = None
    try:
        yield
    finally:
        kv_transfer_state._KV_CONNECTOR_AGENT = connector


_KV_CONNECTOR_OUTPUT_SUPPORTS_INVALID_BLOCK_GROUP = (
    "invalid_block_group_index"
    in getattr(KVConnectorOutput, "__dataclass_fields__", {})
)
_KV_CONNECTOR_OUTPUT_SUPPORTS_FAILED_RECVING = (
    "failed_recving" in getattr(KVConnectorOutput, "__dataclass_fields__", {})
)


def _is_strict_kv_consumer_config(vllm_config: Any) -> bool:
    """True only when configured strictly as a KV consumer (never producer,
    kv_both, offloading connector, or MultiConnector with a non-consumer child)."""
    transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    if transfer_config is None:
        return False
    if not bool(getattr(transfer_config, "is_kv_consumer", False)):
        return False
    if bool(getattr(transfer_config, "is_kv_producer", False)):
        return False
    kv_role = getattr(transfer_config, "kv_role", None)
    if kv_role is not None and kv_role != "kv_consumer":
        return False
    kv_connector = getattr(transfer_config, "kv_connector", None) or ""
    if "Offload" in kv_connector:
        return False
    extra = getattr(transfer_config, "kv_connector_extra_config", None) or {}
    children = extra.get("connectors") if isinstance(extra, dict) else None
    if children:
        for child in children:
            if not isinstance(child, dict):
                return False
            child_role = child.get("kv_role")
            child_name = child.get("kv_connector") or ""
            if child_role != "kv_consumer" or "Offload" in child_name:
                return False
    return True


def _should_defer_prev_results_wait(
    *,
    async_scheduling: bool,
    has_kv_transfer: bool,
    vllm_config: Any,
) -> bool:
    """Whether sample_tokens defers _modify_prev_results() past draft_propose.

    Default-OFF VLLM_TPU_DEFER_PREV_RESULTS_WAIT_CONSUMER extends deferral to
    strict KV consumers (1P1D decode workers) while keeping producers, kv_both,
    and offloading connectors on the early wait. Deferred _modify_prev_results()
    still runs strictly before maybe_wait_for_kv_save() and
    get_finished_kv_transfers().
    """
    if not async_scheduling:
        return False
    if not has_kv_transfer:
        return bool(envs.VLLM_TPU_DEFER_PREV_RESULTS_WAIT)
    return bool(
        envs.VLLM_TPU_DEFER_PREV_RESULTS_WAIT_CONSUMER
        and _is_strict_kv_consumer_config(vllm_config)
    )


def kv_early_poll_refusals(transfer_config: Any, connector: Any) -> list[str]:
    """Why QWEN4_EXP_PD_EARLY_POLL cannot run with this KV connector (empty:
    it can)."""
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        TPUConnector,
        TPURaidenConnector,
    )

    why = []
    if (
        transfer_config is None
        or not transfer_config.is_kv_consumer
        or transfer_config.is_kv_producer
    ):
        why.append("only on a KV consumer that is not also a producer")
    if not isinstance(connector, TPURaidenConnector):
        why.append(
            "only with a Raiden PD consumer connector, not "
            + type(connector).__name__
        )
    elif type(connector).wait_for_save is not TPUConnector.wait_for_save:
        why.append(type(connector).__name__ + " has a save path (wait_for_save)")
    return why


def _build_kv_connector_output(
    *,
    finished_sending: set[str] | None,
    finished_recving: set[str] | None,
    kv_connector_worker_meta: Any | None,
    invalid_block_ids: set[int],
    invalid_block_group_index: int | None,
    kv_connector_stats: Any | None = None,
    failed_recving: set[str] | None = None,
) -> KVConnectorOutput:
    """Build a connector output across the vLLM 0.23 API boundary.

    vLLM 0.23 supports invalid block IDs only for a single KV cache group and
    does not expose ``invalid_block_group_index``. Newer vLLM versions support
    group-scoped recovery for hybrid caches. Do not pass the newer keyword to
    0.23, but fail closed if a hybrid load actually fails: silently dropping
    the group would make overlapping block IDs ambiguous to its scheduler.
    """
    kwargs: dict[str, Any] = {
        "finished_sending": finished_sending,
        "finished_recving": finished_recving,
        "kv_connector_worker_meta": kv_connector_worker_meta,
        "invalid_block_ids": invalid_block_ids,
        "kv_connector_stats": kv_connector_stats,
    }
    if _KV_CONNECTOR_OUTPUT_SUPPORTS_INVALID_BLOCK_GROUP:
        kwargs["invalid_block_group_index"] = invalid_block_group_index
    if failed_recving and _KV_CONNECTOR_OUTPUT_SUPPORTS_FAILED_RECVING:
        # Request-level load failures: what a hybrid layout must use, since
        # its block IDs are only unique within a group.
        kwargs["failed_recving"] = failed_recving
    return KVConnectorOutput(**kwargs)


# Smallest output size
MIN_NUM_SEQS = 8
SAMPLING_EPS = 1e-5


def _get_sequence_layout_planner_for_runner(runner: Any):
    return runner.sequence_layout_planner


def _validate_libtpu_version() -> None:
    """Validate libtpu opportunistically if it is present."""
    libtpu_version = importlib_metadata.version("libtpu")
    parsed_version = version.parse(libtpu_version)
    if parsed_version < version.parse("0.0.35"):
        raise RuntimeError("Argmax is having accuracy issue with libtpu < 0.0.35")
    if parsed_version < version.parse("0.0.36"):
        logger.warning_once(
            "libtpu < 0.0.36 may enable "
            "--xla_tpu_impure_enable_large_2nd_minor_layout by default, "
            "which can hurt performance. "
            "Upgrade libtpu to >= 0.0.36, or set "
            "LIBTPU_INIT_ARGS=--xla_tpu_impure_enable_large_2nd_minor_layout=false."
        )


@contextlib.contextmanager
def _torch_tpu_wrapper():
    """Alias torch.cuda.* to torch.accelerator.* during inherited GPUModelRunner
    init.

    Mirrors vllm/v1/worker/xpu_model_runner.py:_torch_cuda_wrapper. The parent
    GPUModelRunner constructs torch.cuda.Stream/Event for comm and async copy;
    this wrapper makes those resolve to the accelerator equivalents.

    The 5 APIs not on torch.tpu are stubbed:
      - mem_get_info -> torch.accelerator.get_memory_info (works on TPU)
      - empty_cache  -> no-op (XLA manages HBM)
      - graph / CUDAGraph / graph_pool_handle -> never reached because we
        disable cudagraphs in __init__ via compilation_config overrides.
    """
    saved = {}
    accelerator_aliases = {
        "current_device": torch.accelerator.current_device_index,
        "set_device": torch.accelerator.set_device_index,
        "is_available": torch.accelerator.is_available,
        "device_count": torch.accelerator.device_count,
        "synchronize": torch.accelerator.synchronize,
        "current_stream": torch.accelerator.current_stream,
        "set_stream": torch.accelerator.set_stream,
    }
    tpu = getattr(torch, "tpu", None)
    tpu_aliases = ("Stream", "Event", "default_stream", "stream")
    for name, func in accelerator_aliases.items():
        saved[name] = getattr(torch.cuda, name, None)
        setattr(torch.cuda, name, func)
    for name in tpu_aliases:
        saved[name] = getattr(torch.cuda, name, None)
        if tpu is not None and hasattr(tpu, name):
            setattr(torch.cuda, name, getattr(tpu, name))
    saved["mem_get_info"] = getattr(torch.cuda, "mem_get_info", None)
    torch.cuda.mem_get_info = lambda *a, **kw: torch.accelerator.get_memory_info()
    saved["empty_cache"] = getattr(torch.cuda, "empty_cache", None)
    torch.cuda.empty_cache = lambda: None
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                if hasattr(torch.cuda, k):
                    delattr(torch.cuda, k)
            else:
                setattr(torch.cuda, k, v)


_TOPK_INDICES = "topk_indices"
_TOPK_BUFFER_ATTRIBUTE = "topk_indices_buffer"

# Hand-off tensors that carry indices.
# -1 is "no token", so such a row attends to nothing.
_PP_CARRIED_FILL: dict[str, int] = {_TOPK_INDICES: -1}


def _find_topk_indices_buffer(model: torch.nn.Module) -> torch.Tensor | None:
    """The one top-k table this process's layers share, or None."""
    found: dict[int, torch.Tensor] = {}
    for module in model.modules():
        buffer = getattr(module, _TOPK_BUFFER_ATTRIBUTE, None)
        if isinstance(buffer, torch.Tensor):
            found.setdefault(id(buffer), buffer)
    if not found:
        return None
    if len(found) > 1:
        shapes = sorted(tuple(b.shape) for b in found.values())
        raise RuntimeError(
            "the model's layers hold several distinct top-k index tables "
            f"{shapes}; the pipeline hand-off carries one per stage"
        )
    return next(iter(found.values()))


# Recompilation-avoidance contract:
#   1. Input prep happens on CPU; H2D via `cpu_tensor.to(xla_device)`.
#   2. Forward is split into 4 `@torch.compile(backend="tpu")` subgraphs
#      (backbone, compute_selected_logits, sample_from_logits/structured_decode,
#      gather_logprobs) so _dummy_run and execute_model trace identically.
#   3. `_dummy_run` exercises every padding bucket so all shapes are AOT-
#      compiled before the first real request.
# q38 BLSTACK-RFIX: per-process count of the prefill-only padding strip (TPUModelRunner._strip_prefill_only_padding).
# Host Python only (no env key, no traced code); touched only when a request is trimmed.
_PREFILL_ONLY_STRIP = {"requests": 0, "rows": 0}


def _prefill_only_strip_log_due(requests: int) -> bool:
    """Log the running strip count at 1, 2, 4, ... 1024 trimmed requests, then every 1024."""
    return requests > 0 and (requests & (requests - 1) == 0 or requests % 1024 == 0)


def _patch_staged_walk_direct_dispatch() -> bool:
    """Wrap attention_metadata._staged_walk_products_compiled in DirectDispatch
    without editing layers/core (keeping runtime compile-cache hashes warm)."""
    from vllm_torchtpu.compilation.direct_dispatch import DirectDispatch
    from vllm_torchtpu.layers.core import attention_metadata as am

    if isinstance(am._staged_walk_products_compiled, DirectDispatch):
        return False
    am._staged_walk_products_compiled = DirectDispatch(am._staged_walk_products)
    logger.info(
        "VLLM_TPU_STAGED_WALK_DIRECT_DISPATCH: wrapped "
        "attention_metadata._staged_walk_products_compiled with DirectDispatch"
    )
    return True


class TPUModelRunner(GPUModelRunner):
    # pyrefly: ignore[bad-override-mutable-attribute]
    drafter: NgramProposer | DFlashProposer | Eagle3Proposer | None
    # pyrefly: ignore[bad-override-mutable-attribute]
    rejection_sampler: RejectionSampler | None
    # pyrefly: ignore[bad-override-mutable-attribute]
    model: torch.nn.Module
    # pyrefly: ignore[bad-override-mutable-attribute]
    input_ids: torch.Tensor
    empty_slot_mappings: dict[int, torch.Tensor]
    # Defaults for a runner built without __init__.
    _pp_wave: PPWave | PPRing | None = None
    _pp_last_async_output: bool = False
    warmup_done: bool = False
    # Mamba group ids whose state lives in checkpoint block 0 plus the GDN
    # draft log (VLLM_TPU_GDN_WINDOW_LOG); see `_build_mamba_copy_plan`.
    _mamba_window_log_gids: frozenset[int] = frozenset()

    @property
    def _async_drafter(self) -> DFlashProposer | Eagle3Proposer:
        drafter = self.drafter
        assert isinstance(drafter, (DFlashProposer, Eagle3Proposer))
        return drafter

    @staticmethod
    def _prefill_only_mtp(
        parallel_config: ParallelConfig, pcp_enabled: bool, mtp_enabled: bool
    ) -> bool:
        """Whether MTP runs over prefill chunks only, never verifying.

        A context-parallel or pipeline-parallel producer drafts to fill the
        draft layer's KV for a decode peer, so the decode/verify programs
        are never compiled or warmed (`_warmup_mtp_prefill`).
        """
        return mtp_enabled and (
            pcp_enabled or parallel_config.pipeline_parallel_size > 1
        )

    @property
    def _is_async_drafter(self) -> bool:
        """Whether this worker runs a hidden-state drafter.

        Under a pipeline only the last stage samples, so only it hosts the
        draft; the other stages hand their hidden states on and never draft.
        """
        if not self.speculative_config or not self._pp_is_last:
            return False
        return (
            self.speculative_config.use_eagle()
            or self.speculative_config.method == "dflash"
        )

    @property
    def _fence_spec_kv_under_token_copy(self) -> bool:
        """A KV producer whose Stage-3 registration is published ahead of
        the finish must have every KV write of a step, the drafter's
        included, executed before that step's sampled tokens reach the
        host (the consumer pulls as soon as the first token is out)."""
        if not self._is_async_drafter:
            return False
        if _pparf.enabled():
            # q38 PPARF: the connector registers ahead for every pipeline
            # producer, whatever TPU_RAIDEN_STAGE3_REGISTER_AHEAD says.
            return self._copygate_registers_ahead
        transfer_config = self.vllm_config.kv_transfer_config
        return (
            transfer_config is not None
            and bool(transfer_config.is_kv_producer)
            and dist_utils.get_stage3_register_ahead_enabled()
        )

    @property
    def _copygate_registers_ahead(self) -> bool:
        """q38 PPARF (VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER): this producer's
        Stage-3 send can be pulled before its finish
        (pp_last_async_drafter.registers_ahead)."""
        transfer_config = self.vllm_config.kv_transfer_config
        return transfer_config is not None and _pparf.registers_ahead(
            is_kv_producer=bool(transfer_config.is_kv_producer),
            pipeline_parallel_size=int(self.parallel_config.pipeline_parallel_size),
            register_ahead_flag=dist_utils.get_stage3_register_ahead_enabled(),
        )

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        *,
        profiler_rank: int,
        profiler_world_size: int,
    ):
        # Slice-global rank/world used to label phased-profiler traces; the
        # worker resolves them from the TPU rank binding. Required rather than
        # defaulted, because the obvious default -- parallel_config -- is the
        # wrong scope and fails silently. See `_init_phased_profiling`.
        self._profiler_rank = profiler_rank
        self._profiler_world_size = profiler_world_size
        from vllm_torchtpu.distributed.pcp import pcp_splits_tokens

        pcp_config = PcpStaticSupportValidator.from_vllm_config(vllm_config)
        # A model that keeps whole steps under PCP (Qwen4Exp) runs the runner's
        # non-PCP token path; only its model splits work over the group.
        self._pcp_enabled = pcp_config.enabled and pcp_splits_tokens(vllm_config)
        self._mtp_enabled = pcp_config.speculative_method == "mtp"
        # Pipeline parallelism: this worker runs one stage's layer slice.
        # Stages before the last hand their hidden states to the next stage
        # instead of sampling; stages after the first take them as input.
        self._pp_is_first, self._pp_is_last = pp_rank_flags(vllm_config.parallel_config)
        self._mtp_prefill_only = self._prefill_only_mtp(
            vllm_config.parallel_config, self._pcp_enabled, self._mtp_enabled
        )
        sequence_layout_planner = create_sequence_layout_planner(vllm_config)
        if sequence_layout_planner.requires_backend_preinit:
            # GPUModelRunner probes torch.cuda.mem_get_info during init. The
            # TPU shim maps that to torch.accelerator.get_memory_info, which
            # initializes TorchTPU/PJRT from TORCH_TPU_TOPOLOGY=1,1,1 and would
            # otherwise leave JAX seeing only one chip. Initialize JAX first
            # so partial sequence layout backends own the full local device
            # set.
            layout_devices = list(jax.local_devices())
            logger.info(
                "Pre-initialized JAX backend for partial sequence layout "
                "| world_size=%d | visible_devices=%d",
                sequence_layout_planner.backend_preinit_world_size,
                len(layout_devices),
            )
        # Disable cudagraphs before parent init so its dispatch self-disables.
        # TPU uses AOT bucket precompile (_precompile_* methods) instead.
        vllm_config.compilation_config.cudagraph_capture_sizes = []
        vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        # DSpark/DFlash checkpoints may spell the mask token dspark_noise_token_id;
        # the parent __init__ transiently builds an upstream EagleProposer
        # that raises unless dflash_config.mask_token_id resolves.
        if (
            vllm_config.speculative_config is not None
            and vllm_config.speculative_config.method in ("dflash", "dspark")
        ):
            normalize_draft_config(
                vllm_config.speculative_config.draft_model_config.hf_config
            )
        with _torch_tpu_wrapper():
            super().__init__(vllm_config, device)
        self.sequence_layout_planner = sequence_layout_planner
        _validate_libtpu_version()
        self.is_pooling_model = (
            self.model_config is not None and self.model_config.runner_type == "pooling"
        )
        self._pp_last_async_output, reason = pp_last_async_output.decide(
            vllm_config,
            self._pp_is_last,
            self.is_pooling_model,
            prefill_only_drafter=self._mtp_prefill_only,
        )
        if envs.VLLM_TPU_PP_LAST_ASYNC_OUTPUT and self._pp_is_last:
            logger.info("PP last stage async output: %s", reason)
        if _pparf.enabled():
            # q38 PPARF: the one-time engagement line (flag off: nothing).
            _pparf.note_decision(
                self._pp_last_async_output,
                reason,
                is_last_stage=self._pp_is_last,
                prefill_only_drafter=self._mtp_prefill_only,
            )
        # Resolved in load_model; None keeps the eager pooler path.
        self._static_pooler_spec: StaticPoolerSpec | None = None
        self._static_pooler_reason = "not resolved"

        if self.is_pooling_model:
            from vllm_torchtpu.runner.tpu_pooling import (
                build_pooling_metadata,
                install_tpu_pooling_patches,
            )

            install_tpu_pooling_patches()

            def get_pooling_metadata(batch):
                return build_pooling_metadata(batch, getattr(self, "requests", None))

            from vllm.v1.worker.gpu_input_batch import InputBatch as GPUInputBatch

            GPUInputBatch.get_pooling_metadata = get_pooling_metadata
            self.input_batch.get_pooling_metadata = lambda: get_pooling_metadata(
                self.input_batch
            )

        # Parent already set: vllm_config, *_config, device, dtype,
        # max_model_len, max_num_reqs, max_num_tokens, num_query_heads,
        # inputs_embeds_size, mm_registry, uses_mrope, supports_mm_inputs,
        # kv_caches, encoder_cache, shared_kv_cache_layers, requests,
        # num_prompt_logprobs, input_batch, etc. The block below is only the
        # TPU-specific delta + overrides.

        self.original_parallel_config = vllm_config.parallel_config
        self.device_config = vllm_config.device_config

        # Set by `_update_*_page_size_padded` for hybrid attention
        # models so vLLM sees a uniform page size across groups.
        self._hybrid_uniform_page_size_bytes: int | None = None

        # Compact-mamba sizing.
        # When set, mamba/GDN layers allocate only `_mamba_num_blocks`
        # recurrent slots (= max_num_reqs + 1, slot 0 = null block) instead of
        # the full attention `num_blocks`, and the per-request slot id is
        # carried in `AttentionMetadata.mamba_state_indices` instead of being
        # derived from the attention `block_tables[:, 0]`. None until the
        # override runs (and stays None if it is skipped, e.g. CPU-only tests
        # or a user-pinned num_gpu_blocks_override) — in which case mamba and
        # attention share the uniform `num_blocks` as before.
        self.model_adapter = None
        self._mamba_num_blocks: int | None = None
        # req_id -> physical mamba slot id, plus the free-slot pool. Slots are
        # allocated when a request first appears and retained until its KV
        # ownership ends. Keying on req_id (rather than persistent-batch
        # position) makes the mapping immune to condense/swap reordering in
        # upstream vLLM's InputBatch, which we do not subclass.
        self._mamba_slot_by_req_id: dict[str, int] = {}
        self._free_mamba_slots: list[int] = []
        # State checkpoints per request under speculative decoding: one per
        # verify window position, so rejected drafts roll back by *selecting*
        # a checkpoint rather than by copying state. 1 without spec decoding.
        # The two layouts hold the group differently, hence two names:
        #   * compact pool -- `num_spec + 1` consecutive slots in the mamba
        #     tensor, addressed as base + offset (`_init_mamba_slot_pool`);
        #   * unified pool -- `num_spec + 1` ordinary pool blocks named
        #     individually by `mamba_ckpt_indices`, following vLLM's
        #     `MambaSpec.num_speculative_blocks`. Naming them keeps a block
        #     sized for a single state; holding the whole group in one block
        #     instead would scale `block_size` with `num_spec` (Qwen3.5-397B
        #     at TP=1, K=4: 21760 tokens rather than 4352).
        num_ckpts = 1
        if self.vllm_config.speculative_config is not None:
            num_ckpts = self.vllm_config.speculative_config.num_speculative_tokens + 1
        self._mamba_slot_stride: int = num_ckpts
        self._mamba_ckpt_window: int = (
            num_ckpts if unified_kv_layout_enabled(self.vllm_config) else 1
        )
        # True once the slot pool is initialized (hybrid model with mamba
        # layers); gates per-step mamba_state_indices construction.
        self._has_mamba_state: bool = False
        # Slot-indexed mamba read offsets for speculative decoding with
        # hybrid (attention + mamba) models; allocated in
        # `initialize_kv_cache` once the mamba pool size is known. See
        # `AttentionMetadata.mamba_slot_read_offsets`.
        self.mamba_slot_read_offsets: torch.Tensor | None = None
        # VLLM_TPU_MAMBA_TAIL_FOLD with Mamba specs that carry a prefill
        # checkpoint block (set in `_build_mamba_copy_plan`): every walk then
        # hands the mamba groups a `(2, num_reqs)` checkpoint offset/column
        # tensor; see `_mamba_prefill_ckpt`.
        self._mamba_tail_fold: bool = False
        self._mamba_prefill_ckpt_zeros: dict[int, torch.Tensor] = {}
        # req_ids whose current state storage has an initialized read offset;
        # see `_reset_read_offsets_for_new_requests`.
        self._mamba_offset_seeded: set[str] = set()
        # Per-width reusable buffers for that per-step reset; see
        # `_read_offset_reset_scratch`.
        self._read_offset_scratch: dict[
            tuple[int, str],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        # DecodeBench fills local state instead of transferring manager blocks,
        # so it can retain the compact request-indexed Mamba layout.
        transfer_config = self.vllm_config.kv_transfer_config
        self._uniform_mamba_layout: bool = (
            transfer_config is not None
            and transfer_config.kv_connector != "DecodeBenchConnector"
        )
        # Unified layout: attention KV and mamba state are fungible
        # block-table blocks in one attention-shaped pool per cache tensor.
        self._unified_kv_layout: bool = unified_kv_layout_enabled(self.vllm_config)
        self.kv_cache_raw_tensors: list[torch.Tensor] = []
        # Populated by `_initialize_unified_kv_cache` when `VLLM_TPU_BLOCK_MAJOR_KV`
        # merges unified pools into a single block-major pool; `None` when each
        # layer region uses a separate pool (see `vllm_torchtpu.block_major_pool`).
        self.bm_pool_layout: BlockMajorPoolLayout | None = None
        # Set by initialize_kv_cache; None until then (dummy runs check this).
        self.kv_cache_config: KVCacheConfig | None = None
        # Layout plan of the most recent prepared batch; None before the
        # first execute_model.
        self._last_sequence_layout_plan = None

        # Block-major KV cache (opt-in via VLLM_TPU_BLOCK_MAJOR_KV). When
        # enabled, `_initialize_kv_cache_states` allocates a single bundled tensor
        # `[num_blocks, num_layers, page_size, K2/p, p, head_dim]` and
        # `_kv_cache_bundle_layer_index` maps each attention layer name to its index
        # along dim 1 of the bundle. The attention forward path routes through
        # the bundled RPA kernel when these are set.
        self._kv_cache_bundle: torch.Tensor | None = None
        self._kv_cache_bundle_layer_index: dict[str, int] = {}

        # EP-DP lockstep state, refreshed each step by execute_model /
        # execute_dummy_batch: the coordinated (max-across-ranks) token
        # bucket and chunk count.
        self._dp_target_bucket: int | None = None
        self._dp_step_num_chunks: int = 0
        self._dp_step_max_reqs: int = 0
        self._dp_step_has_encoder_inputs = False
        self.check_recompilation = vllm_envs.VLLM_XLA_CHECK_RECOMPILATION
        self.use_spmd = vllm_envs.VLLM_XLA_USE_SPMD

        # XLA graph tracker (TPU-specific debug aid).
        self.enforce_eager = self.model_config.enforce_eager
        self.num_xla_graphs = 0
        self._update_num_xla_graphs("init")
        # torchTPU doesn't support SymInt yet, so widen Dynamo cache limits.
        torch._dynamo.config.cache_size_limit = 1024
        torch._dynamo.config.accumulated_recompile_limit = 1024

        # Override parent's kv_cache_dtype with the TPU mapping (handles
        # auto -> bfloat16 for our supported dtype set).
        cache_config = self.cache_config
        if cache_config.cache_dtype == "auto":
            self.kv_cache_dtype = (
                TPU_STR_DTYPE_TO_TORCH_DTYPE[self.dtype]
                if isinstance(self.dtype, str)
                else self.dtype
            )
        else:
            self.kv_cache_dtype = TPU_STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]
        self._hidden_states_dtype = cast(torch.dtype, self.dtype)

        # Compile bucket + padding (TPU AOT compile rounds inputs up).
        self.sliding_window = self.model_config.get_sliding_window()
        self.block_size = cache_config.block_size
        self.most_model_len = envs.VLLM_TPU_MOST_MODEL_LEN
        self._fast_token_substitution: bool = bool(
            envs.VLLM_TPU_FAST_TOKEN_SUBSTITUTION
        )
        if envs.VLLM_TPU_SAMPLING_COPIES_WHOLE:
            if _install_sampling_copies_whole():
                logger.info(
                    "VLLM_TPU_SAMPLING_COPIES_WHOLE: InputBatch refreshes its "
                    "device sampling buffers whole (one shape per buffer)"
                )
            else:
                logger.warning(
                    "VLLM_TPU_SAMPLING_COPIES_WHOLE: gpu_input_batch has no "
                    "copy_slice; not applied"
                )
        # Sync max_num_blocks_per_req with the underlying GPUInputBatch's
        # block_table capacity if already created during super().__init__().
        # This ensures that calculations derived from max_num_blocks_per_req
        # (such as spec-decode warmup block count `nblk`) strictly respect the
        # actual BlockTable allocation limits, preventing bounds mismatch errors
        # (e.g., broadcasting shape (8,) into capacity (5,)).
        self.max_num_blocks_per_req = cdiv(self.max_model_len, self.block_size)
        if (
            hasattr(self, "input_batch")
            and self.input_batch is not None
            and hasattr(self.input_batch, "block_table")
        ):
            try:  # noqa: SIM105 (keep the default if the block table is not ready)
                self.max_num_blocks_per_req = int(
                    self.input_batch.block_table[0].get_cpu_tensor().shape[1]
                )
            except (IndexError, TypeError, AttributeError, KeyError):
                pass
        self.num_blocks_per_most_len_req = (
            cdiv(self.most_model_len, self.block_size)
            if self.most_model_len is not None
            else None
        )
        # InputBatch needs to work with sampling tensors greater than padding
        # to avoid dynamic shapes. Also, avoid suboptimal alignment.
        self.max_num_reqs = max(self.max_num_reqs, MIN_NUM_SEQS)
        # TPUPlatform sets compile_sizes to the token padding buckets, so they
        # are ints here; the config field's own type also admits str and None.
        compile_sizes = vllm_config.compilation_config.compile_sizes
        assert compile_sizes, "TPUPlatform sets compile_sizes"
        self.num_tokens_paddings: list[int] = [int(size) for size in compile_sizes]
        # Override parent's max_num_tokens with the last (largest) padding
        # bucket so all CPU staging buffers cover it.
        self.max_num_tokens = self.num_tokens_paddings[-1]
        self.num_attn_layers = self.model_config.get_num_layers_by_block_type(
            self.parallel_config, "attention"
        )
        self.num_kv_heads = self.model_config.get_num_kv_heads(self.parallel_config)
        self.head_size = self.model_config.get_head_size()
        self.vocab_size = self.model_config.get_vocab_size()

        # Pallas attention bookkeeping.
        self._attention_kernels_initialized = False
        # Set while allocating KV caches: whether every sparse MLA layer
        # matches the masked-dense routing profile, so requests may be ordered
        # by KV length. None until a sparse MLA layer is allocated.
        self._masked_dense_groups_requests: bool | None = None

        # CPU staging tensors (TPU prepares inputs on CPU then transfers).
        self.input_ids_cpu = torch.zeros(
            self.max_num_tokens, dtype=torch.int32, device="cpu"
        )
        self.positions_cpu = torch.zeros(
            self.max_num_tokens, dtype=torch.int32, device="cpu"
        )
        self.positions_np = self.positions_cpu.numpy()
        self.block_table_cpu = torch.zeros(
            (self.max_num_reqs, self.max_num_blocks_per_req),
            dtype=torch.int32,
            device="cpu",
        )
        # Block-table-derived mamba state: the state-block position each
        # request's state currently lives at, the mamba-group -> raw-pool
        # mapping (built in initialize_kv_cache), and the block-seed copies
        # staged by _prepare_inputs and flushed before the forward.
        self._mamba_state_pos: dict[str, int] = {}
        self._mamba_copy_plan: list[tuple[int, list[torch.Tensor]]] = []
        # Manager-block -> pool-block split: >1 when the pool is born at a
        # smaller attention-kernel granularity (batched RPA).
        self._pool_block_split: int = 1
        # Each entry seeds one set of raw pool buffers with the same
        # (src, dst) pairs in one program: (raws, src_ids, dst_ids).
        self._pending_mamba_state_copies: list[
            tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]
        ] = []
        if self.uses_mrope:
            # Override parent's int64 mrope buffer with int32 so the H2D copy is
            # dtype-identical to what the TPU model expects. Parent's
            # _calc_mrope_positions writes via .cpu and .np — both route here.
            self.mrope_positions = self._make_buffer(
                3, self.max_num_tokens + 1, dtype=torch.int32
            )
        self.query_start_loc_cpu = torch.zeros(
            self.max_num_tokens + 1,
            dtype=torch.int32,
            device="cpu",
            pin_memory=PIN_MEMORY,
        )
        self.query_start_loc_np = self.query_start_loc_cpu.numpy()
        self.seq_lens_cpu = torch.zeros(
            self.max_num_tokens, dtype=torch.int32, device="cpu", pin_memory=PIN_MEMORY
        )
        self.seq_lens_np = self.seq_lens_cpu.numpy()
        # Persistent scratch for VLLM_TPU_BLOCK_TABLE_PACK_DELTA only.
        self._block_table_stage_cpu: torch.Tensor | None = None
        # Row-incremental block-table pack (runner/pam_incr.py): a no-op
        # unless VLLM_TPU_PAM_INCR is set (nothing is patched).
        pam_incr.patch_pam_incr()
        if envs.VLLM_TPU_STAGED_WALK_DIRECT_DISPATCH:
            _patch_staged_walk_direct_dispatch()
        # Packed new-request block-id transport (core/newreq_blkarr.py): a
        # no-op unless VLLM_TPU_NEWREQ_BLKARR is set (nothing is patched).
        newreq_blkarr.patch_worker(self)
        newreq_refresh.patch_refresh_skip(self)
        if self.supports_mm_inputs:
            self.is_mm_embed_cpu = torch.zeros(
                self.max_num_tokens,
                dtype=torch.bool,
                device="cpu",
                pin_memory=PIN_MEMORY,
            )
        self.arange_np = np.arange(self.max_num_tokens, dtype=np.int64)
        self.num_reqs_paddings = _get_req_paddings(
            min_req_size=MIN_NUM_SEQS, max_req_size=self.max_num_reqs
        )

        # Pallas SMEM-aware num_reqs caps.
        # Capacity state exists before the first refresh; subsequent refreshes
        # run after the input batch is rebuilt during KV cache initialization.
        self._attention_capacity: dict[
            tuple[int, int], dict[str, tuple[int, int, int]]
        ] = {}
        self._refresh_smem_request_caps()

        self.sample_from_logits_func = self.sample_from_logits

        # TPU async-scheduling state (passed between execute_model and
        # sample_tokens, mirroring vLLM's async path).
        self.mm_embed_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None
        self.execute_model_state: ExecuteModelState | None = None
        self._pre_async_results: AsyncPreResults | None = None
        # 1 on TP rank 0, else 0; built lazily on first use by
        # _sync_replicated_drafts_across_tp (needs the TP group initialized).
        self._tp_rank0_mask: torch.Tensor | None = None
        # VLLM_TPU_SPEC_TAIL_STACK: warmed stack-variant compile keys.
        self._spec_tail_stack_keys: set[tuple] = set()
        self._glue_assemble_stack_keys: set[tuple] = set()

        # Caches for decode-fast-path: avoid re-creating identical device
        # tensors across consecutive decode steps.
        self._attn_layer_names: list[str] | None = None
        self._request_distribution_cpu = torch.zeros(3, dtype=torch.int32)
        # GDN windowed distribution staging for spec decode with mamba
        # layers; see AttentionMetadata.mamba_request_distribution. Staged
        # together with the RPA distribution in one [6] tensor whose device
        # copy is sliced into the two metadata fields ([0:3] RPA, [3:6]
        # GDN). The fields must never be separate equal-valued device
        # tensors: torch-tpu's lazy tracing CSEs those into one node on
        # steps where the values coincide (pure decode), dynamo then folds
        # the RPA and GDN op inputs into a single graph input, and later
        # verify steps silently feed the GDN windowed distribution to
        # ragged paged attention (in-window query rows never attend).
        self._combined_request_distribution_cpu = torch.zeros(6, dtype=torch.int32)
        self._decode_device_cache_key: tuple | None = None
        # VLLM_TPU_STEADY_DECODE_METADATA: the previous chunk's reusable
        # batch-shape products (runner/steady_decode_metadata.py).
        self._steady_decode_cache = steady_md.SteadyDecodeMetadataCache()
        # Snapshot of the in-flight uploads from the host staging tensors
        # (input_ids_cpu, positions_cpu, seq_lens_cpu, ...); the next chunk
        # waits on it before rewriting them.
        self._input_staging_fence: Any = None
        init_h2d_staging(self)
        self._deferred_input_ids_fill: tuple[np.ndarray, int, int] | None = None
        self._prep_pp_enabled = bool(
            envs.VLLM_TPU_PREP_PINGPONG
            and not self.uses_mrope
            and not self._pcp_enabled
        )
        self._prep_pp_slots: list[dict[str, Any]] | None = None
        self._prep_pp_fences: list[Any] = [None, None]
        self._prep_pp_cur_slot: int = 0
        self._prep_pp_next_slot: int = 0
        if self._prep_pp_enabled:
            self._prep_pp_slots = [
                self._capture_prep_staging_slot(),
                self._alloc_prep_staging_slot(),
            ]
        self._cached_query_start_loc: torch.Tensor | None = None
        self._cached_logits_indices: torch.Tensor | None = None
        self._cached_request_distribution: torch.Tensor | None = None
        # Last upload per `_upload_unless_unchanged` slot:
        # (key, device tensor, host source).
        self._h2d_reuse: dict[str, tuple[tuple, torch.Tensor, torch.Tensor]] = {}

        self.speculative_config = self.vllm_config.speculative_config
        speculative_config = self.speculative_config
        # The producer populates draft context KV without generating proposals.
        self._is_dspark_pd_producer = bool(
            transfer_config is not None
            and transfer_config.kv_connector == "TPURaidenConnector"
            and transfer_config.is_kv_producer
            and speculative_config is not None
            and speculative_config.method == "dspark"
        )
        if self._is_dspark_pd_producer:
            if not self._unified_kv_layout:
                raise ValueError("DSpark PD requires the unified block pool.")
            if self.scheduler_config.async_scheduling:
                raise ValueError(
                    "DSpark PD producer currently requires sync scheduling."
                )
            if self.parallel_config.pipeline_parallel_size != 1:
                raise ValueError("DSpark PD producer currently requires PP=1.")
        # Maximum query length to be considered a decode.
        self.reorder_batch_threshold = 1
        self.spec_decode_manager = SpeculativeDecodingManager(self)
        self._init_speculative_decoding()
        self.structured_decoding_manager = StructuredDecodingManager(self)
        self.kv_cache_manager = KVCacheManager(self)

        # Dedicated RNG for non-greedy sampling, to keep the draws consistent
        # across a replica's TP ranks (else they diverge -> collective hang).
        self._sampling_generator: torch.Generator | None = None
        # JAX Mesh for shard_map ops in TPU kernels. Real DP is vLLM
        # multi-engine DP, so this per-worker mesh only has a model axis.
        self.mesh = self._create_mesh_for_parallelism()
        self.batch_counter = 0
        self._megakernel: Any = None

        # Hand-off between stages (TPU_PP_HANDOFF); built in capture_model,
        # where every stage reaches the same point.
        self._pp_wave = None
        # A sparse model's shared top-k index table, when this stage's layers
        # cannot all recompute it; set at load time under a pipeline.
        self._pp_topk_buffer: torch.Tensor | None = None
        # Token granule the pipeline chunk scheduler cuts at; set with the
        # extra buckets once the KV block size is final.
        self._pp_chunk_granularity: int | None = None
        # Whether an attention layer runs the batched kernel; None until
        # asked.
        self._attention_runs_batched_kernel: bool | None = None
        # The page size the attention kernel sees, set with the KV cache.
        self._attention_kernel_block_size: int | None = None
        # The KV cache group of the full-attention layers, set with the KV
        # cache: its block table width is the page count per sequence the
        # kernel is called with, which sizes the kernel's schedule table.
        self._attention_kv_cache_group_id: int | None = None
        # Random host inputs for profile runs, one buffer per shape.
        self._profile_inputs: dict[str, torch.Tensor] = {}
        # Per-key (trailing shape, dtype) of the tensors a stage receives.
        self._pp_intermediate_template: (
            dict[str, tuple[tuple[int, ...], torch.dtype]] | None
        ) = None
        # The step whose KV-connector progress an intermediate stage still
        # owes in sample_tokens.
        self._pp_pending_scheduler_output: SchedulerOutput | None = None

        # Tracks token padding in each step.
        self._token_padding_state: token_padding.TokenPaddingState | None = None
        # Set at load when TPU_GREEDY_TOP_TOKENS is on.
        self._greedy_head_owner: torch.nn.Module | None = None
        # VLLM_TPU_CANDIDATE_SAMPLING: the LM head whose vocab shards feed
        # the candidate verify program and this rank's [start, end) shard
        # bounds (int32, device); None keeps the gathered-logits path.
        self._candidate_head: torch.nn.Module | None = None
        self._candidate_bounds: torch.Tensor | None = None
        # Set at load when VLLM_TPU_VERIFY_SHARD_TOPK is on: the LM-head owner,
        # the candidates per row, spec steps on the candidate path and on the
        # full logits, and the device tie counts (flagged rows, masked rows).
        self._shard_head_owner: torch.nn.Module | None = None
        self._shard_topk = 0
        self._shard_steps = [0, 0]
        self._shard_tie_counts: torch.Tensor | None = None
        self._shard_checks_left = envs.VLLM_TPU_VERIFY_SHARD_CHECK
        # VLLM_TPU_VERIFY_SHARD_CHECK running totals, keyed as logged.
        self._shard_check_totals = dict.fromkeys(_SHARD_CHECK_KEYS, 0)

        self._init_phased_profiling()
        self._stage_timing = RunnerStageTiming(profiler_rank)
        host_phases.set_rank(profiler_rank)
        hostdiet.set_rank(profiler_rank)
        stall_watchdog.start(profiler_rank)

    def _init_phased_profiling(self) -> None:
        """Resolves whether USE_PHASED_PROFILER is set and where its traces go.

        The trace directory comes from `profiler_config`, the same field the
        standard torch profiler uses; the env var only selects which profiler
        consumes it. The profiler itself is armed later by
        `start_phased_profiling`/`stop_phased_profiling`, called from
        TPUWorker.profile() so both profilers share one trigger.
        """
        profiler_config = self.vllm_config.profiler_config
        self.phased_profiling_dir = (
            profiler_config.torch_profiler_dir if envs.USE_PHASED_PROFILER else ""
        )
        self.phase_based_profiler = None

    def start_phased_profiling(
        self,
        profile_prefix: str | None = None,
        profiler_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Arms the phase-based profiler. Called from TPUWorker.profile()."""
        if not self.phased_profiling_dir:
            logger.warning("Phased profiling directory is not set. Skipping profiling.")
            return
        if self.phase_based_profiler is not None:
            logger.warning(
                "Phased profiler is already running. Ignoring start request."
            )
            return
        profiler_config = self.vllm_config.profiler_config
        additional_config = cast(dict[str, Any], self.vllm_config.additional_config)
        decode_kv_len_threshold = additional_config.get(
            runner_utils.PHASED_PROFILER_DECODE_ONLY_KV_LEN_THRESHOLD_KEY,
            runner_utils.PHASED_PROFILER_DECODE_ONLY_KV_LEN_THRESHOLD,
        )
        prefill_kv_len_threshold = additional_config.get(
            runner_utils.PHASED_PROFILER_PREFILL_ONLY_KV_LEN_THRESHOLD_KEY,
            runner_utils.PHASED_PROFILER_PREFILL_ONLY_KV_LEN_THRESHOLD,
        )
        # Same scoping as the standard profiler: the prefix names the run, and
        # the per-phase subdirectories sit beneath it.

        profile_dir, standard_opts, advanced_opts = resolve_profile_dir_and_opts(
            self.phased_profiling_dir, profile_prefix, profiler_kwargs=profiler_kwargs
        )

        # Deliberately not read from parallel_config: its rank is TPxPP-scoped,
        # so every DP replica would call itself rank 0 and their traces would
        # overwrite each other on merge. The worker resolves the slice-global
        # rank from the TPU rank binding and passes it in.
        self.phase_based_profiler = runner_utils.PhaseBasedProfiler(
            profile_dir,
            worker_rank=self._profiler_rank,
            world_size=self._profiler_world_size,
            # max_iterations defaults to 0 ("no limit") for standard torch
            # profiling; that's meaningless for the phased profiler, so fall
            # back to its own default when unset.
            num_steps_to_profile_for=(
                profiler_config.max_iterations
                or runner_utils.PHASED_PROFILER_NUM_STEPS_TO_PROFILE_FOR
            ),
            num_decode_steps_to_skip=profiler_config.delay_iterations,
            decode_kv_len_threshold=decode_kv_len_threshold,
            prefill_kv_len_threshold=prefill_kv_len_threshold,
            standard_opts=standard_opts,
            advanced_opts=advanced_opts,
        )

    def stop_phased_profiling(self) -> None:
        """Disarms the phase-based profiler. Called from TPUWorker.profile()."""
        if self.phase_based_profiler is None:
            logger.warning("Phased profiler is not running. Ignoring stop request.")
            return
        self.phase_based_profiler.finish()
        self.phase_based_profiler = None

    # ----- Backend hooks overridden from GPUModelRunner -----

    def _init_device_properties(self) -> None:
        # GPU sets self.num_sms from torch.cuda.get_device_properties; TPU
        # has no SM concept. The parent's call here is during __init__ but
        # we still want a no-op override so subclass invariants hold.
        pass

    def _sync_device(self) -> None:
        synchronize_device()

    def maybe_setup_kv_connector(
        self,
        scheduler_output,
        wait_for_completion: bool = False,
        report_completion: bool = True,
    ) -> None:
        if not has_kv_transfer_group():
            return
        kv_connector = get_kv_transfer_group()
        assert scheduler_output.kv_connector_metadata is not None
        # Upstream parity (gpu_model_runner calls this before every forward;
        # base-class default is a no-op): lets connectors with async saves
        # fence in-flight stores whose source blocks the scheduler is about
        # to reuse (OffloadingConnector jobs_to_flush) before the forward
        # overwrites them.
        kv_connector.handle_preemptions(scheduler_output.kv_connector_metadata)
        kv_connector.bind_connector_metadata(scheduler_output.kv_connector_metadata)
        # forward_context is unused by TPUConnector; pass None.
        if wait_for_completion:
            kv_connector.start_load_kv(
                None, wait_for_completion=True, report_completion=report_completion
            )
        else:
            kv_connector.start_load_kv(None)

    def _submit_deferred_kv_loads(self) -> None:
        """Submits the KV loads the connector held back until after this
        step's forward (QWEN4_EXP_PD_DEFER_LOAD_SUBMIT); a no-op otherwise."""
        if not has_kv_transfer_group():
            return
        # Only the Qwen PD connector defers; other connectors lack the method.
        submit = getattr(get_kv_transfer_group(), "submit_deferred_loads", None)
        if submit is not None:
            submit()

    def _setup_kv_connector_for_step(self, scheduler_output) -> None:
        """execute_model: bind this step's KV connector metadata (and start
        its loads) before the chunk loop."""
        if self._kv_connector_setup_is_noop():
            return
        # NOTE: setup current batch's metadata for kv connector.
        # Verified with TPURaidenConnector, TPUConnector, OffloadingConnector
        with (_ffc.fast_set_forward_context if _ffc.enabled() else set_forward_context)(
            None, self.vllm_config
        ):
            # Raiden overlap: block the worker main thread on the KV load only
            # in inline mode. In the default async mode the load (network pull
            # + DMA H2D into the cache) runs entirely on the Raiden C++
            # threads while this step's forward computes; the request stays in
            # WAITING_FOR_REMOTE_KVS until every rank reports done_recving.
            raiden_inline = dist_utils.get_raiden_inline_load()
            self.maybe_setup_kv_connector(
                scheduler_output,
                wait_for_completion=raiden_inline,
                report_completion=not raiden_inline,
            )

    def _kv_connector_setup_is_noop(self) -> bool:
        """VLLM_TPU_KV_CONNECTOR_SKIP_NOOP: True when execute_model's
        per-step `with set_forward_context(None, ...)` +
        `maybe_setup_kv_connector` would do nothing, so it can be skipped.

        Exact: without a KV transfer group `maybe_setup_kv_connector` (this
        class's, not overridden) returns at once, and vLLM's
        set_forward_context (the source `_forward_ctx_source_matches` pins)
        with no attention metadata and no token count tracks no batch size,
        builds no DP metadata (the platform hook then has nothing to move)
        and only swaps the module's forward context for the duration of the
        block, restoring the previous one on exit."""
        if not envs.VLLM_TPU_KV_CONNECTOR_SKIP_NOOP or has_kv_transfer_group():
            return False
        static = self.__dict__.get("_kv_setup_noop_static")
        if static is None:
            static = self._kv_setup_noop_static = bool(
                set_forward_context is _vllm_forward_context.set_forward_context
                and type(self).maybe_setup_kv_connector
                is TPUModelRunner.maybe_setup_kv_connector
                and _forward_ctx_source_matches()
            )
        return static

    def maybe_wait_for_kv_save(self) -> None:
        if has_kv_transfer_group():
            get_kv_transfer_group().wait_for_save()

    def get_finished_kv_transfers(self, scheduler_output):
        early = self.__dict__.pop("_kv_early_poll_result", None)
        if early is not None:
            return early
        if not has_kv_transfer_group():
            self._stage_timing.take_samples()
            return None, None, None, set(), None, None
        self._submit_deferred_kv_loads()
        kv_connector = get_kv_transfer_group()
        # get_transfer_results (vLLM's API) carries request-level receive
        # failures beside the completions; its default wraps get_finished.
        if hasattr(kv_connector, "get_transfer_results"):
            results = kv_connector.get_transfer_results(scheduler_output.finished_req_ids)
            finished_sending = results.finished_sending or None
            finished_recving = results.finished_recving or None
            self._kv_failed_recving = set(results.failed_recving or ())
        else:
            finished_sending, finished_recving = kv_connector.get_finished(
                scheduler_output.finished_req_ids
            )
            self._kv_failed_recving = set()
        invalid_block_ids = kv_connector.get_block_ids_with_load_errors()
        invalid_block_group_index = (
            kv_connector.get_block_ids_with_load_errors_group_index()
            if invalid_block_ids
            else None
        )
        # vLLM >=0.21 job model: store completions (and load completions) are
        # reported to the scheduler via the worker meta's `completed_jobs`,
        # NOT via finished_sending. Without plumbing this, the
        # OffloadingConnector's complete_store is never called, host-pool
        # blocks stay not-ready (ref_cnt=-1), and prefix-reuse lookups defer
        # forever -> the engine busy-spins / hangs. Mirrors
        # KVConnectorModelRunnerMixin._get_kv_connector_output.
        worker_meta = kv_connector.build_connector_worker_meta()
        kv_connector_stats = kv_connector.get_kv_connector_stats()
        cpu_samples, device_samples = self._stage_timing.take_samples()
        if cpu_samples or device_samples:
            # Preserve connector-owned stats; discard timings without a TPU sink.
            stats_to_visit = [kv_connector_stats]
            while stats_to_visit:
                stats = stats_to_visit.pop()
                if isinstance(stats, TpuKVConnectorStats):
                    stats.record_runner_timings(cpu_samples, device_samples)
                    break
                if isinstance(stats, MultiKVConnectorStats):
                    stats_to_visit.extend(stats.data.values())
        # Mirror KVConnectorModelRunnerMixin._get_kv_connector_output:
        # metadata is bound per-step and must be cleared after use.
        kv_connector.clear_connector_metadata()
        return (
            finished_sending,
            finished_recving,
            worker_meta,
            invalid_block_ids,
            invalid_block_group_index,
            kv_connector_stats,
        )

    def _kv_early_poll(self) -> bool:
        on = self.__dict__.get("_kv_early_poll_on")
        if on is None:
            if not has_kv_transfer_group():
                return False
            on = self._decide_kv_early_poll()
            self._kv_early_poll_on = on
        return on

    def _decide_kv_early_poll(self) -> bool:
        if not envs.QWEN4_EXP_PD_EARLY_POLL:
            return False
        why = kv_early_poll_refusals(
            self.vllm_config.kv_transfer_config, get_kv_transfer_group()
        )
        if why:
            raise ValueError("QWEN4_EXP_PD_EARLY_POLL is refused: " + "; ".join(why))
        logger.info(
            "q38 EARLY_POLL engaged=1 connector=%s (KV poll before the previous-results wait)",
            type(get_kv_transfer_group()).__name__,
        )
        return True

    def _early_poll_kv_connector(self, scheduler_output) -> None:
        self.maybe_wait_for_kv_save()
        self._kv_early_poll_result = self.get_finished_kv_transfers(scheduler_output)

    def kv_connector_no_forward(
        self, scheduler_output, vllm_config
    ) -> ModelRunnerOutput:
        # Only Raiden inline mode blocks; otherwise the no-forward step returns
        # immediately and the scheduler re-polls get_finished each step until
        # the loads land.
        self.maybe_setup_kv_connector(
            scheduler_output, wait_for_completion=dist_utils.get_raiden_inline_load()
        )
        (
            finished_sending,
            finished_recving,
            worker_meta,
            invalid_block_ids,
            invalid_block_group_index,
            kv_connector_stats,
        ) = self.get_finished_kv_transfers(scheduler_output)
        kv_connector_output = _build_kv_connector_output(
            finished_sending=finished_sending,
            finished_recving=finished_recving,
            kv_connector_worker_meta=worker_meta,
            invalid_block_ids=invalid_block_ids,
            invalid_block_group_index=invalid_block_group_index,
            kv_connector_stats=kv_connector_stats,
            failed_recving=getattr(self, "_kv_failed_recving", None),
        )
        if kv_connector_output.is_empty():
            return EMPTY_MODEL_RUNNER_OUTPUT
        output = copy.copy(EMPTY_MODEL_RUNNER_OUTPUT)
        output.kv_connector_output = kv_connector_output
        return output

    def _init_speculative_decoding(self) -> None:
        self.drafter = None
        self.rejection_sampler = None
        self._verify_fused_checks_left = envs.VLLM_TPU_VERIFY_FUSED_CHECK
        self._verify_one_draw_logged = False
        self._verify_fused_checks_done = 0
        self._verify_fused_mismatches: torch.Tensor | None = None
        self._verify_fused_ro_mismatches: torch.Tensor | None = None
        self._num_reqs_device: dict[int, torch.Tensor] = {}
        self._fused_read_offsets: tuple = (None, 0)
        self._fused_read_offsets_applied = False
        # Drafting and verification happen where sampling happens, on the
        # last pipeline stage; the other stages keep the config for the KV
        # cache spec and the scheduler, and nothing else.
        if self.speculative_config and self._pp_is_last:
            self.rejection_sampler = RejectionSampler(
                self.speculative_config, self.device
            )
            if self.speculative_config.method == "ngram":
                self.drafter = NgramProposer(self.vllm_config)
            elif self.speculative_config.method == "dflash":
                self.drafter = DFlashProposer(self, self.vllm_config)
            elif self.speculative_config.method == "dspark":
                self.drafter = DSparkProposer(self, self.vllm_config)
            elif self.speculative_config.use_eagle():
                self.drafter = Eagle3Proposer(self, self.vllm_config)
            else:
                raise NotImplementedError(
                    "Unsupported speculative decoding method: "
                    f"{self.speculative_config.method}"
                )

    def _relayout_tables(self, model: torch.nn.Module | None) -> None:
        """Give ``model`` the row-major table layouts the env knobs ask for.

        ``load_model`` relayouts the target inline; this applies the same to
        the draft, which feeds the same cached Pallas ops and so must share
        the target's table layout.
        """
        if model is None:
            return
        if envs.TPU_ROPE_CACHE_ROW_MAJOR:
            runner_utils.relayout_rope_caches(model)
        if envs.TPU_MOE_HASH_TABLE_ROW_MAJOR:
            runner_utils.relayout_hash_tables(model)
        if envs.TPU_QWEN4_HC_UP_ROW_MAJOR:
            runner_utils.relayout_hc_up_weights(model)

    def _truncate_rope_caches(self) -> None:
        """Slice rotary cos_sin caches to max_model_len which can reduce
        the overhead of xla layout data copy. Applicable to text-only.
        """
        multimodal_config = self.model_config.multimodal_config
        if self.model_config.is_multimodal_model and not (
            multimodal_config is not None and multimodal_config.language_model_only
        ):
            logger.warning(
                "TPU_ROPE_CACHE_TRUNCATE skipped, multimodal positions are "
                "not bounded by max_model_len"
            )
            return
        max_len = self.model_config.max_model_len
        num_eligible = 0
        num_truncated = 0
        for name, module in self.model.named_modules():
            if type(module) not in (
                RotaryEmbedding,
                MRotaryEmbedding,
                MRotaryEmbeddingInterleaved,
            ):
                continue
            for buf_name in ("cos_sin_cache", "cos_sin_cache_bf16"):
                buf = getattr(module, buf_name, None)
                if buf is None or not isinstance(buf, torch.Tensor):
                    continue
                num_eligible += 1
                if buf.ndim >= 1 and buf.shape[0] > max_len:
                    truncated = buf[:max_len].clone(
                        memory_format=torch.contiguous_format
                    )
                    setattr(module, buf_name, truncated)
                    num_truncated += 1
                    logger.info(
                        "Truncated rope cache %s.%s rows %d -> %d",
                        name,
                        buf_name,
                        buf.shape[0],
                        max_len,
                    )
        if num_eligible:
            logger.info("Truncated %d of %d rope caches", num_truncated, num_eligible)
        else:
            logger.warning(
                "TPU_ROPE_CACHE_TRUNCATE is set but the model has no "
                "position-indexed rope cache, nothing was truncated"
            )

    def _create_mesh_for_parallelism(self) -> Mesh:
        local_devices = list(jax.local_devices())
        if not local_devices:
            raise ValueError("No TPU devices are visible to create JAX mesh.")

        # Per-worker JAX mesh is normally single-chip; vLLM native multiprocess
        # handles TP>1 outside this JAX SPMD path.
        if (
            self.parallel_config.world_size == 1
            and self.parallel_config.tensor_parallel_size > 1
        ):
            raise ValueError(
                "Single-process TPU mesh TP>1 is not supported in this path. "
                "Use vLLM multiprocess mode for --tensor-parallel-size > 1."
            )
        mesh_devices = np.asarray(local_devices[:1]).reshape((1,))
        mesh = Mesh(mesh_devices, axis_names=("model",))
        # Also report the global device view. This mesh is deliberately
        # single-device, but op-local multi-device meshes (see
        # distributed.pcp.get_or_create_pcp_mesh) are built from `jax.devices()`
        # and only work when every peer's device is visible here, so the counts
        # are worth having in every server log.
        logger.info(
            "Init mesh | tp_size=1 | device_id=%s | jax local_devices=%d "
            "global devices=%d ids=%s",
            getattr(local_devices[0], "id", str(local_devices[0])),
            len(local_devices),
            jax.device_count(),
            [getattr(d, "id", None) for d in jax.devices()],
        )
        logger.info(
            "Device coords | vllm_rank=%d | global_device_id=%d | devices=%s",
            self.parallel_config.rank,
            _get_tpu_global_device_id(),
            device_chip_coords(jax.devices()),
        )
        return mesh

    # Entries described per report before the rest are summarized. A boot
    # compiles hundreds, and the interesting case -- a handful appearing once
    # traffic is running -- is well under this.
    _MAX_DESCRIBED_GRAPHS = 20

    # Newest entry seen by the previous report, which is what makes an entry
    # "first read since then". A class attribute rather than an __init__ one
    # because the first report runs from inside __init__, so an instance
    # attribute has to be assigned above that call to exist in time.
    _xla_graphs_checked_at = None

    @staticmethod
    def _describe_xla_graph(entry) -> str:
        """One line describing a cache entry, from whatever fields it carries.

        ``per_entry_stats`` holds an opaque pybind type whose fields differ
        between torch_tpu versions, so read them reflectively rather than
        pinning names that will silently vanish on an upgrade.
        """
        fields = []
        for name in sorted(dir(entry)):
            if name.startswith("_"):
                continue
            try:
                value = getattr(entry, name)
            except Exception:  # a property that needs live device state
                continue
            if callable(value):
                continue
            text = str(value).replace("\n", " ")
            if len(text) > 120:
                text = text[:117] + "..."
            fields.append(f"{name}={text}")
        return " ".join(fields) if fields else repr(entry)[:200]

    @staticmethod
    def _xla_graph_compile_secs(entry) -> float:
        duration = getattr(entry, "compilation_duration", None)
        total_seconds = getattr(duration, "total_seconds", None)
        return total_seconds() if total_seconds is not None else 0.0

    def _fresh_xla_graphs(self, entries) -> list:
        """The entries this process compiled since the previous report.

        There is no identifier on an entry to diff against, and the list is not
        append-only -- its tail routinely holds boot-time programs with
        ``read_count`` in the dozens -- so slicing off ``num_xla_graphs`` names
        the wrong graphs. What each entry does carry is when it was last read
        and how often, so an entry first read after the previous report is one
        this report is responsible for.
        """
        fresh, newest = [], self._xla_graphs_checked_at
        for entry in entries:
            last_read = getattr(entry, "last_read", None)
            if last_read is None:
                continue
            if newest is None or last_read > newest:
                newest = last_read
            if getattr(entry, "read_count", 0) != 1:
                continue  # read before, so it predates this report
            if (
                self._xla_graphs_checked_at is not None
                and last_read <= self._xla_graphs_checked_at
            ):
                continue
            fresh.append(entry)
        self._xla_graphs_checked_at = newest
        fresh.sort(key=self._xla_graph_compile_secs, reverse=True)
        return fresh

    def _update_num_xla_graphs(self, case_str):
        check_comp = self.check_recompilation and not self.enforce_eager
        if not check_comp:
            return

        stats = torch.tpu._get_cache_stats()
        entries = stats.per_entry_stats
        total_graphs = len(entries)
        if total_graphs < self.num_xla_graphs:
            # Entries were evicted, so the delta below would understate what
            # was compiled. Resynchronize rather than report a negative count.
            logger.info(
                "XLA cache shrank from %d to %d entries (case: %s); "
                "resynchronizing the recompilation counter",
                self.num_xla_graphs,
                total_graphs,
                case_str,
            )
            self.num_xla_graphs = total_graphs
            return

        fresh = self._fresh_xla_graphs(entries)
        new_compiled_graphs = total_graphs - self.num_xla_graphs
        if new_compiled_graphs == 0 and not fresh:
            logger.info("No new compiled graphs for case: %s", case_str)
            return

        logger.info("Total Requests: %s", stats.num_cache_reqs)
        logger.info("Total Hits: %s", stats.num_cache_hits)
        logger.info(
            "Total number of cached graphs: %s, new: %s, case: %s",
            total_graphs,
            new_compiled_graphs,
            case_str,
        )

        # A count says four graphs appeared; it does not say which op keeps
        # producing fresh shapes, which is the only thing that makes a runtime
        # recompilation actionable. Note the compile seconds: an entry with a
        # zero duration was served from a cache rather than compiled here, so
        # it costs nothing even though it counts.
        if fresh:
            secs = sum(map(self._xla_graph_compile_secs, fresh))
            logger.info(
                "  %d first read since the last check, %.3fs compiling",
                len(fresh),
                secs,
            )
            for i, entry in enumerate(fresh[: self._MAX_DESCRIBED_GRAPHS], 1):
                logger.info(
                    "  graph %d/%d: %s", i, len(fresh), self._describe_xla_graph(entry)
                )
            if len(fresh) > self._MAX_DESCRIBED_GRAPHS:
                logger.info(
                    "  ... %d more not shown", len(fresh) - self._MAX_DESCRIBED_GRAPHS
                )

        self.num_xla_graphs += new_compiled_graphs

    def _may_reorder_batch(self, scheduler_output: "SchedulerOutput") -> None:
        """vLLM's batch reorder inside ``_update_states``. Wave 20 L6-STEADY:
        skipped when every request is provably in its decode region."""
        if _l6_ab.ACTIVE and _l6_steady.on(self):
            verdict = _l6_steady.upstream_verdict(self, scheduler_output)
            if verdict == "skip":
                return
            if verdict == "check":
                before = list(self.input_batch.req_ids)
                super()._may_reorder_batch(scheduler_output)
                _l6_steady.upstream_checked(self, before)
                return
        super()._may_reorder_batch(scheduler_output)

    def _reorder_batch_for_rpa(
        self, scheduler_output: "SchedulerOutput"
    ) -> tuple[int, int]:
        """Reorder active requests into an RPA-friendly decode-first layout.

        decode-only requests come first and all remaining requests stay in the
        mixed bucket. We do not create a dedicated prefill-only bucket here.

        With speculative decoding the order is three segments:
        [1-token decodes][spec verify windows][prefill/mixed]. Ragged paged
        attention keeps its 1-token decode front segment, while the GDN
        kernel's windowed mode covers the first two segments contiguously
        (see `AttentionMetadata.mamba_request_distribution`).

        Returns:
            (num_decode, num_windowed): the number of 1-token decode requests
            and the number of windowed requests (decodes + speculative verify
            windows) after reordering. Without spec decoding both are equal.
        """
        num_reqs = self.input_batch.num_reqs
        if num_reqs <= 0:
            return 0, 0

        spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens

        def segment(req_id: str) -> int:
            # 0: 1-token decode, 1: speculative verify window,
            # 2: prefill/mixed.
            if scheduler_output.num_scheduled_tokens[req_id] == 1:
                return 0
            if req_id in spec_decode_tokens:
                return 1
            return 2

        def partition(start: int, end: int, bound: int) -> int:
            """Two-pointer partition of [start, end]: requests with
            segment <= bound before the rest. Returns the first index of the
            second part."""
            i, j = start, end
            while i < j:
                i_req_id = self.input_batch.req_ids[i]
                j_req_id = self.input_batch.req_ids[j]
                assert i_req_id is not None
                assert j_req_id is not None
                if segment(i_req_id) <= bound:
                    i += 1
                elif segment(j_req_id) > bound:
                    j -= 1
                else:
                    self.input_batch.swap_states(i, j)
                    i += 1
                    j -= 1
            if i == j and segment(self.input_batch.req_ids[i]) <= bound:
                i += 1
            return i

        # Pass 1: 1-token decode requests to the front.
        num_decode = partition(0, num_reqs - 1, 0)
        # Pass 2: speculative verify windows before prefill/mixed requests.
        num_windowed = num_decode
        if spec_decode_tokens and num_decode < num_reqs:
            num_windowed = partition(num_decode, num_reqs - 1, 1)
        mla_dispatch.maybe_order_prefills_by_kv_len(
            self, num_decode, num_reqs, scheduler_output, spec_decode_tokens
        )
        return num_decode, num_windowed

    def _build_attention_metadata(
        self,
        num_tokens: int = 0,
        num_reqs: int = 0,
        max_query_len: int = 1,
        num_tokens_padded: int | None = None,
        num_reqs_padded: int | None = None,
        slot_mappings: dict[int, torch.Tensor] | None = None,
    ) -> tuple[dict[str, AttentionMetadata], None]:
        """Lean TPU group walk: stage one batched block-table upload, then
        build every group's metadata straight from the builder context.
        """
        ctx = self._attn_metadata_builder_ctx
        effective_num_reqs_padded = (
            num_reqs_padded if num_reqs_padded is not None else num_reqs
        )
        steady_active = _l6_ab.ACTIVE and _l6_steady.on(self)
        steady_attempt = (
            _l6_steady.am_try(self, ctx, effective_num_reqs_padded)
            if steady_active
            else None
        )
        if steady_attempt is not None and steady_attempt[0] == "fast":
            return steady_attempt[1], None

        steady_attempt = None
        steady_active = (
            _l6_ab.ACTIVE
            and _l6_steady.on(self)
            and getattr(ctx, "steady_seq_lens_hi", None) is not None
        )
        if steady_active:
            steady_attempt = _l6_steady.am_try(self, ctx, effective_num_reqs_padded)
            if steady_attempt is not None and steady_attempt[0] == "fast":
                return steady_attempt[1], None

        if ctx.staged_block_tables is None:
            # One batched H2D for every group's block table (zero-filled for
            # dummy runs); see `stage_block_table_uploads`.
            stage_block_table_uploads(self, ctx, effective_num_reqs_padded)

        if (
            # A steady-decode step builds the same objects inline as well.
            (envs.VLLM_TPU_FAST_METADATA_BUILD or ctx.steady_hit)
            and ctx.staged_block_tables is not None
            and ctx.position_ids_override is None
        ):
            fast = self._build_attention_metadata_staged(ctx)
            if fast is not None:
                if steady_active:
                    _l6_steady.am_record(
                        self, ctx, effective_num_reqs_padded, fast, steady_attempt
                    )
                return fast, None
        elif envs.VLLM_TPU_ATTN_METADATA_REUSE:
            fast = self._build_attention_metadata_fast(ctx)
            if fast is not None:
                if steady_active:
                    _l6_steady.am_record(
                        self, ctx, effective_num_reqs_padded, fast, steady_attempt
                    )
                return fast, None
        common = SimpleNamespace(num_reqs=effective_num_reqs_padded)
        per_layer_attn_metadata: dict[str, AttentionMetadata] = {}
        for group_list in self.attn_groups:
            for group in group_list:
                built = cast(
                    AttentionMetadataBuilder, group.metadata_builders[0]
                ).build(
                    common_prefix_len=0,
                    common_attn_metadata=common,
                )
                for layer_name in group.layer_names:
                    per_layer_attn_metadata[layer_name] = built
        if steady_active:
            _l6_steady.am_record(
                self, ctx, effective_num_reqs_padded, per_layer_attn_metadata, steady_attempt
            )
        return per_layer_attn_metadata, None

    def _build_attention_metadata_staged(self, ctx):
        """VLLM_TPU_FAST_METADATA_BUILD: the group walk for a staged chunk with
        every group's `build()` inlined: the same metadata objects (staged
        table, shared step tensors, the walk program's mamba indices), without
        59 builder calls' dispatch and branching per step. None when a group
        needs `build()`'s per-group fallback (no staged table or mamba
        products), so the caller runs the ordinary walk."""
        plan = self.__dict__.get("_fast_metadata_plan")
        if plan is None or plan[0] is not self.attn_groups:
            groups = []
            for group_list in self.attn_groups:
                for group in group_list:
                    builder = group.metadata_builders[0]
                    groups.append(
                        (
                            builder.kv_cache_group_id,
                            builder.is_mamba_group,
                            tuple(group.layer_names),
                        )
                    )
            plan = self._fast_metadata_plan = (self.attn_groups, groups)
        staged = ctx.staged_block_tables
        compact = ctx.mamba_state_indices
        unified = compact is None and self._unified_kv_layout
        products = ctx.staged_mamba_products
        reuse_key = None
        # Steady-decode target walks only (a draft or dummy build in between
        # neither uses nor evicts the record); the reuse itself rests on
        # identity alone, not on the step being a steady hit.
        if ctx.steady_walk_bounds is not None and envs.VLLM_TPU_ATTN_METADATA_REUSE:
            reuse_key = (
                bool(unified),
                ctx.unified_mamba_state_indices is not None,
                bool(envs.VLLM_TPU_STAGED_WALK_STACKED),
            )
            rec = self.__dict__.get("_attn_metadata_reuse")
            if (
                rec is not None
                and rec.plan is plan
                and rec.staged is staged
                and rec.products is products
                and rec.compact is compact
                and rec.key == reuse_key
            ):
                note_metadata_reuse("build", True)
                return self._reuse_attention_metadata(ctx, rec)
            note_metadata_reuse("build", False)
        for gid, is_mamba, _ in plan[1]:
            if gid not in staged or (
                is_mamba and unified and (products is None or gid not in products)
            ):
                return None
        descriptor = ctx.sequence_layout_descriptor
        shared = dict(
            input_positions=self.position_ids,
            seq_lens=ctx.seq_lens,
            query_start_loc=ctx.query_start_loc,
            request_distribution=ctx.request_distribution,
            sequence_layout_kind=descriptor.kind.value,
            sequence_layout_protocol=descriptor.protocol,
            sequence_layout_version=descriptor.version,
        )
        per_layer: dict[str, AttentionMetadata] = {}
        built_groups: list[AttentionMetadata] = []
        appended_from = (
            len(ctx.unified_mamba_state_indices)
            if ctx.unified_mamba_state_indices is not None
            else 0
        )
        for gid, is_mamba, layer_names in plan[1]:
            if is_mamba:
                ckpt = None
                if compact is not None:
                    state = compact
                else:
                    state = None
                ref = None
                if unified and isinstance(products[gid], MambaStackRef):
                    # VLLM_TPU_STAGED_WALK_STACKED: a row of the walk's stack.
                    ref, state, ckpt = products[gid], None, None
                elif compact is None and unified:
                    state, ckpt = products[gid]
                if unified and ctx.unified_mamba_state_indices is not None:
                    if ref is None:
                        ctx.unified_mamba_state_indices.append(state)
                    elif ref.row == 0:
                        ctx.unified_mamba_state_indices.append(ref.state_stack)
                md_kwargs = dict(
                    block_tables=staged[gid],
                    mamba_state_indices=state,
                    mamba_slot_read_offsets=ctx.mamba_slot_read_offsets,
                    mamba_ckpt_indices=ckpt,
                    mamba_request_distribution=ctx.mamba_request_distribution,
                    mamba_prefill_ckpt=ctx.mamba_prefill_ckpt,
                    **shared,
                )
                built = (
                    AttentionMetadata(**md_kwargs)
                    if ref is None
                    else stacked_mamba_metadata(ref, **md_kwargs)
                )
            else:
                built = AttentionMetadata(block_tables=staged[gid], **shared)
            built_groups.append(built)
            for layer_name in layer_names:
                per_layer[layer_name] = built
        if reuse_key is not None:
            self._attn_metadata_reuse = _AttentionMetadataReuse.record(
                plan,
                staged,
                products,
                compact,
                reuse_key,
                built_groups,
                (
                    ctx.unified_mamba_state_indices[appended_from:]
                    if ctx.unified_mamba_state_indices is not None
                    else []
                ),
            )
        return per_layer

    def _reuse_attention_metadata(
        self, ctx, rec: "_AttentionMetadataReuse"
    ) -> dict[str, AttentionMetadata]:
        """VLLM_TPU_ATTN_METADATA_REUSE: `_build_attention_metadata_staged`
        for a step whose per-group inputs are the recorded build's.

        A group's metadata is (its per-group fields) + (the step fields, the
        same for every group of its kind). The per-group fields --
        `block_tables = staged[gid]`, the mamba state / checkpoint ids or the
        stack ref, the stack row -- are functions of (`staged`, `products`,
        `compact`, `unified`, the plan), all identical to the recorded
        build's (same objects; nothing writes into the staged-table or
        products dicts after the walk returns them), so the recorded values
        are what the build would compute. The step fields are taken from this
        ctx exactly as the build takes them: positions, seq_lens,
        query_start_loc, request distributions, read offsets, the prefill
        checkpoint and the sequence layout all change between steps (or may)
        and are never reused. Each group still gets a new object of the same
        class with the same field order, as the build's constructor call
        gives it (neither class defines `__post_init__`), so nothing that
        holds or replaces an earlier step's metadata sees a change. The
        build's one side effect, appending the per-group state ids to
        `ctx.unified_mamba_state_indices`, is replayed in order.
        """
        descriptor = ctx.sequence_layout_descriptor
        shared = dict(
            input_positions=self.position_ids,
            seq_lens=ctx.seq_lens,
            query_start_loc=ctx.query_start_loc,
            request_distribution=ctx.request_distribution,
            sequence_layout_kind=descriptor.kind.value,
            sequence_layout_protocol=descriptor.protocol,
            sequence_layout_version=descriptor.version,
        )
        mamba_shared = dict(
            shared,
            mamba_slot_read_offsets=ctx.mamba_slot_read_offsets,
            mamba_request_distribution=ctx.mamba_request_distribution,
            mamba_prefill_ckpt=ctx.mamba_prefill_ckpt,
        )
        new = object.__new__
        groups = []
        for cls, template, is_mamba in rec.templates:
            md = new(cls)
            md.__dict__ = {**template, **(mamba_shared if is_mamba else shared)}
            groups.append(md)
        if ctx.unified_mamba_state_indices is not None:
            ctx.unified_mamba_state_indices.extend(rec.appended)
        return {name: groups[i] for name, i in rec.layer_groups}


    def _build_attention_metadata_fast(
        self, ctx: AttentionMetadataBuilderContext
    ) -> dict[str, AttentionMetadata] | None:
        """VLLM_TPU_ATTN_METADATA_REUSE: inline build of every group's
        AttentionMetadata directly from staged_block_tables / staged_mamba_products
        using a cached flat group plan, skipping 59 per-group builder.build() calls.
        Falls back to None whenever any group is unstaged or position_ids_override
        is set; every field is object-identical to AttentionMetadataBuilder.build."""
        staged = ctx.staged_block_tables
        if staged is None or ctx.position_ids_override is not None:
            return None
        plan = self.__dict__.get("_attn_meta_flat_plan")
        if plan is None or plan[0] is not self.attn_groups:
            entries = []
            for group_list in self.attn_groups:
                for group in group_list:
                    b = group.metadata_builders[0]
                    if not isinstance(b, AttentionMetadataBuilder):
                        return None
                    entries.append(
                        (b.kv_cache_group_id, bool(b.is_mamba_group), tuple(group.layer_names))
                    )
            plan = (self.attn_groups, tuple(entries))
            self._attn_meta_flat_plan = plan
        entries = plan[1]
        unified = bool(self._unified_kv_layout)
        products = ctx.staged_mamba_products
        compact_mamba = ctx.mamba_state_indices
        # Verify every group's staged tensors exist before building.
        rec = self.__dict__.get("_attn_meta_per_group_cache")
        if (
            rec is not None
            and rec[0] is plan
            and rec[1] is staged
            and rec[2] is products
            and rec[3] is compact_mamba
            and rec[4] == unified
        ):
            group_specs = rec[5]
            unified_states = rec[6]
        else:
            group_specs_list = []
            unified_states_list = []
            for gid, is_mamba, layer_names in entries:
                bt = staged.get(gid)
                if bt is None:
                    return None
                if not is_mamba:
                    m_state = None
                    m_ckpt = None
                elif compact_mamba is not None:
                    m_state = compact_mamba
                    m_ckpt = None
                elif unified:
                    sp = products.get(gid) if products is not None else None
                    if sp is None:
                        return None
                    m_state, m_ckpt = sp
                    unified_states_list.append(m_state)
                else:
                    m_state = None
                    m_ckpt = None
                group_specs_list.append((bt, is_mamba, m_state, m_ckpt, layer_names))
            group_specs = tuple(group_specs_list)
            unified_states = tuple(unified_states_list)
            self._attn_meta_per_group_cache = (
                plan,
                staged,
                products,
                compact_mamba,
                unified,
                group_specs,
                unified_states,
            )
        if ctx.unified_mamba_state_indices is not None and unified_states:
            ctx.unified_mamba_state_indices.extend(unified_states)
        desc = ctx.sequence_layout_descriptor
        pos = self.position_ids
        seq_lens = ctx.seq_lens
        qsl = ctx.query_start_loc
        req_dist = ctx.request_distribution
        m_ro = ctx.mamba_slot_read_offsets
        m_rd = ctx.mamba_request_distribution
        sl_kind = desc.kind.value
        sl_proto = desc.protocol
        sl_ver = desc.version
        if envs.VLLM_TPU_ATTN_METADATA_INPLACE:
            struct_key = (
                plan,
                unified,
                tuple(
                    (is_mamba, layer_names)
                    for _, is_mamba, _, _, layer_names in group_specs
                ),
            )
            ip_cache = self.__dict__.get("_attn_meta_inplace_cache")
            if ip_cache is not None and ip_cache[0] == struct_key:
                built_objs, per_layer = ip_cache[1], ip_cache[2]
                for built, (bt, is_mamba, m_state, m_ckpt, _) in zip(
                    built_objs, group_specs
                ):
                    built.input_positions = pos
                    built.block_tables = bt
                    built.seq_lens = seq_lens
                    built.query_start_loc = qsl
                    built.request_distribution = req_dist
                    built.mamba_state_indices = m_state
                    built.mamba_slot_read_offsets = m_ro if is_mamba else None
                    built.mamba_ckpt_indices = m_ckpt
                    built.mamba_request_distribution = m_rd if is_mamba else None
                    built.sequence_layout_kind = sl_kind
                    built.sequence_layout_protocol = sl_proto
                    built.sequence_layout_version = sl_ver
                return per_layer
        per_layer: dict[str, AttentionMetadata] = {}
        built_objs_list: list[AttentionMetadata] = []
        for bt, is_mamba, m_state, m_ckpt, layer_names in group_specs:
            built = AttentionMetadata(
                input_positions=pos,
                block_tables=bt,
                seq_lens=seq_lens,
                query_start_loc=qsl,
                request_distribution=req_dist,
                mamba_state_indices=m_state,
                mamba_slot_read_offsets=m_ro if is_mamba else None,
                mamba_ckpt_indices=m_ckpt,
                mamba_request_distribution=m_rd if is_mamba else None,
                sequence_layout_kind=sl_kind,
                sequence_layout_protocol=sl_proto,
                sequence_layout_version=sl_ver,
            )
            built_objs_list.append(built)
            for layer_name in layer_names:
                per_layer[layer_name] = built
        if envs.VLLM_TPU_ATTN_METADATA_INPLACE:
            self._attn_meta_inplace_cache = (
                struct_key,
                tuple(built_objs_list),
                per_layer,
            )
        return per_layer

    def build_attention_metadata_for_layers(
        self,
        layer_names: Collection[str],
        num_reqs_padded: int,
    ) -> dict[str, AttentionMetadata]:
        """Build attention metadata for only the groups owning `layer_names`.

        `_build_attention_metadata` walks every KV cache group. A drafter
        needs only its own layers, and the group count tracks the layer count
        whenever vLLM's spec bucketing collapses — which a drafter mixing
        window and full attention causes on its own. Building every group and
        discarding all but the draft's costs a block-table H2D plus a handful
        of gathers per discarded group, per chunk, per step.

        Reads the same `_attn_metadata_builder_ctx` the full build does, so
        callers stage it identically.
        """
        # `AttentionMetadataBuilder.build` takes only `num_reqs` off the
        # common metadata; everything else it needs comes from
        # `_attn_metadata_builder_ctx`.
        selected_groups = []
        for group_list in self.attn_groups:
            for group in group_list:
                selected = [n for n in group.layer_names if n in layer_names]
                if selected:
                    selected_groups.append((group, selected))
        ctx = self._attn_metadata_builder_ctx
        if ctx.staged_block_tables is None and selected_groups:
            # One H2D for exactly the groups this targeted walk will build.
            stage_block_table_uploads(
                self,
                ctx,
                num_reqs_padded,
                gids={
                    cast(
                        AttentionMetadataBuilder, group.metadata_builders[0]
                    ).kv_cache_group_id
                    for group, _ in selected_groups
                },
            )
        common = SimpleNamespace(num_reqs=num_reqs_padded)
        metadata: dict[str, AttentionMetadata] = {}
        for group, selected in selected_groups:
            built = cast(AttentionMetadataBuilder, group.metadata_builders[0]).build(
                common_prefix_len=0,
                common_attn_metadata=common,
            )
            for name in selected:
                metadata[name] = built
        return metadata

    # KV-cache spec derivation, sizing and allocation live on
    # `self.kv_cache_manager` now; these forward the runner's existing callers.
    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        with set_current_vllm_config(self.vllm_config):
            return self.kv_cache_manager.get_kv_cache_spec()

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        with set_current_vllm_config(self.vllm_config):
            self.kv_cache_manager.initialize_kv_cache(kv_cache_config)

    def get_kv_prewarm_shapes(self) -> list[int]:
        return self.kv_cache_manager.get_kv_prewarm_shapes()

    def prewarm_kv_offload_shape(self, p: int) -> None:
        self.kv_cache_manager.prewarm_kv_offload_shape(p)

    def _init_mamba_slot_pool(self, mamba_num_blocks: int) -> None:
        """(Re)initialize the per-request mamba recurrent-slot allocator.

        Slot 0 is the null/sentinel block (used for padded persistent-batch
        positions and never handed to a request). Usable slots are
        `[1, mamba_num_blocks)`, popped from the high end so the first request
        gets slot 1 (stable pool ordering for easier debugging).
        Called once after KV cache allocation, when the true mamba block count
        is known. The mapping itself is keyed on req_id and rebuilt lazily in
        `_build_mamba_state_indices`, so re-init only resets the free pool.

        With speculative decoding each request owns a *group* of
        `num_speculative_tokens + 1` consecutive slots; the tracked slot id is
        the group's base. During a verify step the GDN kernel writes one state
        checkpoint per window position into `base + t`, and the next step
        reads its initial state from `base + (num_accepted - 1)`. Rejected
        drafts are thus rolled back by *selection*, never by copying. Without
        spec decode the stride is 1 (one slot per request), matching the
        original layout.
        """
        stride = self._mamba_slot_stride
        num_groups = (mamba_num_blocks - 1) // stride
        self._mamba_slot_by_req_id = {}
        self._free_mamba_slots = [1 + g * stride for g in reversed(range(num_groups))]
        self._has_mamba_state = True

    def _build_mamba_state_indices(
        self, start_index: int, num_reqs: int, target_num_reqs: int
    ) -> torch.Tensor:
        """Build the device `mamba_state_indices` for the current chunk.

        Reconciles the req_id->slot map against the live requests:
          * frees slots whose request has finished,
          * allocates a fresh unique slot for any new req_id.
        Returns an int32 device tensor of length `target_num_reqs`: positions
        `[0, num_reqs)` hold the slot for `req_ids[start_index + i]`; the
        padded tail `[num_reqs, target_num_reqs)` holds slot 0 (null block) so
        the GDN op (which scans the full length every step) cannot alias an
        active slot — the null-tail invariant.

        `num_reqs` may exceed the requests actually in the persistent batch:
        an idle DP rank replaying a peer's collective trace passes the
        coordinated shape (`num_reqs_max_model_len`) while its own batch is
        empty or shorter. Those positions carry no request, so they keep the
        null slot the tail already uses; only the live prefix is assigned.
        Without this, `run_dp_dummy_draft` walks off the end of `req_ids`
        with `IndexError` on the compact layout, killing the engine.

        Slot assignment follows the request through upstream vLLM's
        condense/swap reordering automatically because the map is keyed on the
        stable req_id, not the moving persistent-batch position.
        """
        use_staged = (
            envs.VLLM_TPU_UNFENCED_UPLOAD_PRIVATE
            and self._input_staging_fence is not None
        )
        sp_active = _l6_ab.ACTIVE and _l6_sp.sp_on(self)
        mamba_attempt = None
        if sp_active and not use_staged:
            mamba_attempt = _l6_sp.mamba_try(
                self, start_index, num_reqs, target_num_reqs
            )
            if mamba_attempt is not None and mamba_attempt[0] == "fast":
                return mamba_attempt[1]

        # A scheduling gap does not release the request's recurrent state.
        # Preemption/resume invalidation is handled by _update_states.
        live_req_ids = self.requests.keys()
        for req_id in list(self._mamba_slot_by_req_id.keys()):
            if req_id not in live_req_ids:
                self._free_mamba_slots.append(self._mamba_slot_by_req_id.pop(req_id))
                self._mamba_offset_seeded.discard(req_id)
                _l6_sp.bump_mamba_ver(self)

        req_ids = self.input_batch.req_ids
        num_live = max(0, min(num_reqs, len(req_ids) - start_index))
        if _l6_ab.ACTIVE and _l6_ptrims.on(self):
            indices = (
                zeros_h2d_source(
                    self, target_num_reqs, dtype=self.mamba_state_indices_cpu.dtype
                )
                if use_staged
                else self.mamba_state_indices_cpu[:target_num_reqs]
            )
            if not use_staged:
                indices.fill_(0)
            prev_n_free = len(self._free_mamba_slots)
            _l6_ptrims.mamba_slots(self, indices, start_index, num_live)
            if len(self._free_mamba_slots) != prev_n_free:
                _l6_sp.bump_mamba_ver(self)
            dev = (
                stage_h2d_upload(self, indices)
                if use_staged
                else indices.to(self.device, non_blocking=True)
            )
            if sp_active and not use_staged:
                _l6_sp.mamba_record(
                    self, start_index, num_live, target_num_reqs, dev, mamba_attempt
                )
            return dev
        slots = []
        for i in range(num_live):
            req_id = req_ids[start_index + i]
            assert req_id is not None
            slot = self._mamba_slot_by_req_id.get(req_id)
            if slot is None:
                # The scheduler bounds running requests by max_num_reqs;
                # preempted owners release their slots in _update_states.
                slot = self._free_mamba_slots.pop()
                self._mamba_slot_by_req_id[req_id] = slot
                _l6_sp.bump_mamba_ver(self)
            slots.append(slot)
        memo = None
        if not use_staged and (
            envs.VLLM_TPU_MAMBA_INDICES_REUSE or envs.VLLM_TPU_STEADY_DECODE_METADATA
        ):
            # Steady decode (and every draft forward of a step) rebuilds the
            # same slot list: reuse that upload while the values repeat.
            memo = self.__dict__.setdefault("_mamba_indices_memo", {})
            hit = memo.get(target_num_reqs)
            if hit is not None and hit[0] == slots:
                if sp_active and not use_staged:
                    _l6_sp.mamba_record(
                        self, start_index, num_live, target_num_reqs, hit[1], mamba_attempt
                    )
                return hit[1]
        # Per-call buffer: draft steps rebuild this between fences, so a
        # shared scratch could be refilled while an upload is in flight.
        indices = zeros_h2d_source(
            self, target_num_reqs, dtype=self.mamba_state_indices_cpu.dtype
        )
        for i, slot in enumerate(slots):
            indices[i] = slot
        dev = stage_h2d_upload(self, indices)
        if memo is not None:
            memo[target_num_reqs] = (slots, dev)
        if sp_active and not use_staged:
            _l6_sp.mamba_record(
                self, start_index, num_live, target_num_reqs, dev, mamba_attempt
            )
        return dev

    def _build_mamba_copy_plan(
        self,
        kv_cache_config: KVCacheConfig,
        layer_to_raw: dict[str, torch.Tensor],
        bm_pool_layout: BlockMajorPoolLayout | None,
    ) -> None:
        """Map each mamba kv-cache group to the raw pool buffers hosting its
        layers, for the per-step state-block seed copies.

        Seed copies only exist in mamba align mode, where the state block
        follows the request's last token through the block table. In any
        other mode each request keeps one fixed state block for its whole
        lifetime, so the plan stays empty and the per-step collector is a
        no-op.
        """
        if self.cache_config.mamba_cache_mode != "align":
            self._mamba_copy_plan = []
            self._mamba_state_block_size = None
            self._mamba_tail_fold = False
            return
        if envs.VLLM_TPU_GDN_WINDOW_LOG:
            self._mamba_window_log_gids = gdn_window_log_group_ids(
                kv_cache_config, self._mamba_ckpt_window
            )
        plan: list[tuple[int, list[torch.Tensor]]] = []
        state_block_size: int | None = None
        manager_page_bytes: int | None = None
        for gid, group in enumerate(kv_cache_config.kv_cache_groups):
            if not isinstance(group.kv_cache_spec, MambaSpec):
                continue
            raws: list[torch.Tensor] = []
            seen: set[int] = set()
            for layer_name in group.layer_names:
                raw = layer_to_raw.get(layer_name)
                if raw is not None and id(raw) not in seen:
                    seen.add(id(raw))
                    raws.append(raw)
            if raws:
                plan.append((gid, raws))
                state_block_size = group.kv_cache_spec.block_size
                manager_page_bytes = group.kv_cache_spec.page_size_bytes
        self._mamba_state_block_size = state_block_size
        self._mamba_copy_plan = plan
        mamba_specs = [
            group.kv_cache_spec
            for group in kv_cache_config.kv_cache_groups
            if isinstance(group.kv_cache_spec, MambaSpec)
        ]
        self._mamba_tail_fold = (
            envs.VLLM_TPU_MAMBA_TAIL_FOLD
            and bool(plan)
            and all(spec.num_prefill_checkpoint_blocks > 0 for spec in mamba_specs)
        )
        # VLLM_TPU_MAMBA_TAIL_FOLD_NOBOUNDARY targets the first speculative
        # scratch block; without one that case stays off.
        self._mamba_spec_blocks = min(
            (int(spec.num_speculative_blocks) for spec in mamba_specs), default=0
        )
        if self._mamba_tail_fold:
            try:
                cp_world_size = get_pcp_group().world_size
            except Exception:
                cp_world_size = 1
            if cp_world_size != 1:
                raise ValueError("VLLM_TPU_MAMBA_TAIL_FOLD does not support PCP")
            logger.info(
                "VLLM_TPU_MAMBA_TAIL_FOLD: worker exports Mamba prefill "
                "checkpoints at %d-token block boundaries (%d groups).",
                state_block_size,
                len(mamba_specs),
            )
        if bm_pool_layout is not None:
            # Merged block-major pool rows correspond 1:1 to manager blocks, so
            # state seed copies index rows directly by manager block ID without
            # kernel-block fan-out.
            self._pool_block_split = 1
            return
        for raw in dict.fromkeys(layer_to_raw.values()):
            if raw.dim() > 1:
                # Manager blocks span whole pool pages. Which axis of the
                # pool tensor carries tokens is backend-dependent — shape[1]
                # for RPA pools, the last axis for the seq-on-lane (HND)
                # layout, and for token-axis-packed caches (MLA) no single
                # axis IS the kernel block's token count — so derive the
                # manager-to-pool-block split from bytes, which is
                # layout-agnostic: per-kernel-block bytes are
                # prod(shape[1:]) * element_size in every layout, and the
                # manager page comes from the mamba spec the platform
                # derivation already sized against the backend's own
                # page-size function. The divisibility assert is the guard.
                pool_block_bytes = math.prod(raw.shape[1:]) * raw.element_size()
                assert manager_page_bytes is not None
                assert manager_page_bytes % pool_block_bytes == 0, (
                    manager_page_bytes,
                    pool_block_bytes,
                )
                self._pool_block_split = manager_page_bytes // pool_block_bytes
                break

    def _mamba_prefill_ckpt_zero(self, num_reqs: int) -> torch.Tensor:
        """A cached device `(2, num_reqs)` all-zero checkpoint tensor."""
        zeros = self._mamba_prefill_ckpt_zeros.get(num_reqs)
        if zeros is None:
            zeros = torch.zeros((2, num_reqs), dtype=torch.int32).to(self.device)
            self._mamba_prefill_ckpt_zeros[num_reqs] = zeros
        return zeros

    def _mamba_prefill_ckpt(
        self,
        start_index: int,
        num_reqs: int,
        num_scheduled_tokens_per_req: np.ndarray,
        target_num_reqs: int,
    ) -> torch.Tensor | None:
        """VLLM_TPU_MAMBA_TAIL_FOLD: this walk's internal prefill checkpoints.

        Row 0 is each request's checkpoint offset in its query (0: none),
        row 1 the block-table column the state goes to. Every mamba group
        reads its own destination block from its table at that column, in
        the compiled forward. See `core/mamba_tail_fold.py`.
        """
        if not self._mamba_tail_fold:
            return None
        assert self._mamba_state_block_size is not None
        if envs.VLLM_TPU_PREFILL_CKPT_DECODE_SKIP and num_reqs > 0:
            # A checkpoint needs start + unit <= position < end, i.e. more than
            # one fold unit scheduled (both prefill_checkpoints cases), so a
            # step with no such request (every decode step) exports none.
            unit = self.__dict__.get("_prefill_ckpt_unit")
            if unit is None:
                unit = fold_unit(self._mamba_state_block_size)
                self._prefill_ckpt_unit = unit
            scheduled = num_scheduled_tokens_per_req[:num_reqs]
            if int(scheduled.max()) <= unit:
                WORKER_COUNTER.add(0, int(np.count_nonzero(scheduled > 1)))
                return self._mamba_prefill_ckpt_zero(target_num_reqs)
        offsets, columns = prefill_checkpoints(
            self.input_batch.num_computed_tokens_cpu[
                start_index : start_index + num_reqs
            ],
            num_scheduled_tokens_per_req[:num_reqs],
            self._mamba_state_block_size,
            fold_unit(self._mamba_state_block_size),
            num_speculative_blocks=getattr(self, "_mamba_spec_blocks", 0),
        )
        exported = int(np.count_nonzero(offsets))
        WORKER_COUNTER.add(
            exported,
            int(np.count_nonzero(num_scheduled_tokens_per_req[:num_reqs] > 1)),
        )
        if not exported:
            return self._mamba_prefill_ckpt_zero(target_num_reqs)
        host = torch.zeros(
            (2, target_num_reqs), dtype=torch.int32, pin_memory=PIN_MEMORY
        )
        host[0, :num_reqs] = torch.from_numpy(offsets)
        host[1, :num_reqs] = torch.from_numpy(columns)
        return stage_h2d_upload(self, host)

    def _collect_mamba_state_seed_copies(
        self, scheduler_output, start_index: int, num_reqs: int
    ) -> None:
        """Stage this chunk's mamba state-block seed copies (the counterpart
        of upstream vLLM's ``preprocess_mamba``).

        The GDN op reads and writes state at the block holding the request's
        last token of the step (see AttentionMetadataBuilder). When that
        block advances — chunked-prefill boundary, decode crossing, or a
        prefix-cache resume, where the previous position is the cached
        boundary-state block — the new block must be seeded from the
        previous one, for every mamba group, on every pool buffer hosting
        that group's layers.
        """
        if not self._mamba_copy_plan:
            return
        # The last written column can be ahead of the committed token count
        # after draft rejection. Retain it while the request still owns KV.
        live_req_ids = self.requests.keys()
        for req_id in list(self._mamba_state_pos.keys()):
            if req_id not in live_req_ids:
                del self._mamba_state_pos[req_id]

        # Column stride of the mamba block tables, in logical (whole-sequence)
        # tokens. Three block sizes meet here and only one is correct:
        #   * self.block_size is the attention/scheduler size -- unrelated to
        #     mamba tables, whose width is cdiv(max_model_len, mamba size) --
        #     and a stale __init__-time snapshot besides (the executor
        #     finalizes cache_config.block_size only after the runner is
        #     constructed);
        #   * the mamba groups' kv_cache_spec.block_size (the copy of
        #     cache_config.mamba_block_size that get_kv_cache_spec bakes into
        #     every MambaSpec, which then sizes these tables) is physical and
        #     per-rank, and cannot be stale: specs are created only after the
        #     platform finalizes block sizes;
        #   * the scheduler appends a block id to a mamba row only once per
        #     mamba_block_size * total_cp_world logical tokens, because the
        #     PCP coordinator patch presents specs to the hybrid coordinator
        #     at that granularity (_patch_vllm_hybrid_pcp_block_sizes). Mamba
        #     state is never token-sharded across CP ranks; the cp factor
        #     exists purely to mirror that allocation cadence.
        # Every reader of these tables must divide logical token counts by
        # the allocator's stride. This is the same derivation
        # AttentionMetadataBuilder.target_block_size uses for its state-slot
        # lookup -- spec block size times cp world -- so the two readers
        # cannot diverge. A smaller divisor visits columns the scheduler
        # never filled: beyond the row width it raises IndexError, within it
        # the null block silently swallows the recurrent state.
        from vllm_torchtpu.distributed.pcp import token_pcp_world_size

        try:
            cp_world_size = token_pcp_world_size(self.vllm_config)
        except Exception:
            cp_world_size = 1
        assert self._mamba_state_block_size is not None
        col_stride = self._mamba_state_block_size * cp_world_size
        num_computed = self.input_batch.num_computed_tokens_cpu
        req_ids = self.input_batch.req_ids
        crossings: list[tuple[int, int, int]] = []
        previous = (
            self._pre_async_results
            if self.scheduler_config.async_scheduling and self.speculative_config
            else None
        )
        sampled_cpu: torch.Tensor | None = None
        # q38 SEEDSPEC (runner/l6_seedspec.py, HCDEC-HOSTADM): columns of
        # requests whose block-edge seed was staged without the copy wait at an
        # earlier step, resolved from that step's (now landed) copy before any
        # column is read; then requests met again against the same results.
        _l6_seedspec.resolve(self, previous)
        seedspec_pend = self.__dict__.get("_seedspec_pending")
        for i in range(num_reqs):
            row = start_index + i
            req_id = req_ids[row]
            assert req_id is not None
            if seedspec_pend and req_id in seedspec_pend:
                _l6_seedspec.settle(self, req_id, previous)
            computed = int(num_computed[row])
            scheduled = scheduler_output.num_scheduled_tokens[req_id]
            end_position = computed + scheduled - 1
            if previous is not None and previous.num_draft_per_req:
                previous_row = previous.req_id_to_index_copy.get(req_id)
                drafts = (
                    previous.num_draft_per_req.get(previous_row, 0)
                    if previous_row is not None
                    else 0
                )
                # Host positions assume every previous draft was accepted.
                # Only near a block edge can the correction change the seed
                # destination; reuse the pending sampling copy in that case.
                # q38 SEEDSPEC: with the lever on, a canonical edge keeps the
                # all-accepted position instead (seed staged as for a crossing,
                # column resolved at the next step; runner/l6_seedspec.py).
                if end_position // col_stride != (end_position - drafts) // col_stride and not (
                    sampled_cpu is None
                    and _l6_seedspec.edge(
                        self, req_id, previous, previous_row, drafts, end_position, col_stride
                    )
                ):
                    # previous_row counts the padded rows of earlier chunks;
                    # the draft map and the sampled copy agree with it only
                    # when the previous step ran as one chunk.
                    assert previous.num_chunks == 1, (
                        "seed-copy rejection correction needs a single-chunk "
                        f"previous step, got {previous.num_chunks} chunks"
                    )
                    if sampled_cpu is None:
                        sampled_cpu = previous.wait_for_copy()
                        assert sampled_cpu is not None
                    assert previous_row is not None
                    accepted = int(
                        (sampled_cpu[previous_row] != INVALID_TOKEN_ID).sum().item()
                    )
                    rejected = max(0, drafts + 1 - accepted)
                    computed -= rejected
                    end_position -= rejected
            curr = end_position // col_stride
            prev = self._mamba_state_pos.get(req_id, (computed - 1) // col_stride)
            self._mamba_state_pos[req_id] = curr
            if 0 <= prev != curr:
                crossings.append((row, prev, curr))
        if not crossings:
            return

        # Speculative decoding: the checkpoint group slides with the state
        # column. vLLM's MambaManager appends one block and never shifts, so
        # after the crossing what was checkpoint 1 IS the state block,
        # checkpoint 2 is checkpoint 1, and a fresh block appears at the
        # end. Carrying the old state block over would therefore leave the
        # request resuming one checkpoint late (and, at the top of the
        # window, off an uninitialized block). What must move instead is the
        # checkpoint the request is about to resume from — which becomes
        # checkpoint 0 of the new group, so the read offset resets to 0.
        # That index lives in the device-resident read-offset buffer, hence
        # the device-side gather in `_spec_seed_copies`.
        # A window-log GDN group (VLLM_TPU_GDN_WINDOW_LOG) slides the same way,
        # but only checkpoint 0 holds a state: the resumed state is checkpoint
        # 0 with the first read-offset draft positions of its log applied.
        # Its copy is checkpoint 0 of the old group, whole block rows with the
        # log, and the offset moves with it rather than resetting.
        window = self._mamba_ckpt_window
        spec_seed = self.mamba_slot_read_offsets is not None and window > 1
        log_gids = self._mamba_window_log_gids

        # Keyed by the set of raw buffers a group lives on; groups sharing
        # the same buffers are seeded by one program.
        per_raw: dict[
            tuple[int, ...], tuple[list[torch.Tensor], list[int], list[int]]
        ] = {}
        # Speculative crossings of every group on the same buffers, as
        # `_spec_seed_rows` rows: one upload and one program per buffer set
        # (per-group eager selection cost ~10 programs per group, c32 g05).
        per_raw_spec: dict[
            tuple[int, ...], tuple[list[torch.Tensor], list[list[int]]]
        ] = {}
        # Manager-level (src, dst) block pairs across mamba groups: without
        # spec decoding the per-block read offsets just follow the state to
        # the request's new state block.
        offset_pairs: list[tuple[int, int]] = []
        spec_dsts: list[int] = []
        # Window-log groups: (old checkpoint 0, new checkpoint 0) whose read
        # offset migrates.
        log_offset_pairs: list[tuple[int, int]] = []
        for gid, raws in self._mamba_copy_plan:
            bt = self.input_batch.block_table[gid].get_cpu_tensor()
            row_width = bt.shape[1]
            window_log = gid in log_gids
            pairs: list[tuple[int, int]] = []
            spec_rows: list[list[int]] = []
            for row, prev, curr in crossings:
                src = int(bt[row, prev])
                dst = int(bt[row, curr])
                if src == dst or src == 0 or dst == 0:
                    continue
                pairs.append((src, dst))
                if spec_seed:
                    new_owner = req_ids[row] not in self._mamba_offset_seeded
                    if window_log:
                        # Every column names checkpoint 0, so the device-side
                        # selection copies it whatever the offset. A new
                        # owner's offset is 0: a recycled source block can
                        # carry another request's offset.
                        row_ckpts = [src] * window
                        if new_owner:
                            spec_dsts.append(dst)
                        else:
                            log_offset_pairs.append((src, dst))
                        spec_rows.append([src, int(new_owner), 1, dst, *row_ckpts])
                        continue
                    # The pre-crossing group's checkpoint blocks. A column
                    # the manager has not filled reads past the row or lands
                    # on the null block; either way fall back to the state
                    # block, so a short row seeds from live state instead of
                    # from nothing. The offset never names one in practice —
                    # it is bounded by the accepted count.
                    row_ckpts = []
                    for t in range(window):
                        col = prev + t
                        ckpt = int(bt[row, col]) if col < row_width else 0
                        row_ckpts.append(ckpt if ckpt != 0 else src)
                    spec_dsts.append(dst)
                    spec_rows.append([src, int(new_owner), 1, dst, *row_ckpts])
            if not pairs:
                continue
            if spec_seed:
                key = tuple(id(raw) for raw in raws)
                per_raw_spec.setdefault(key, (raws, []))[1].extend(spec_rows)
                continue
            offset_pairs.extend(pairs)
            if self._pool_block_split > 1:
                # The pool is born at kernel granularity: a manager state
                # block is `split` consecutive pool blocks.
                pairs = [
                    (s * self._pool_block_split + j, d * self._pool_block_split + j)
                    for s, d in pairs
                    for j in range(self._pool_block_split)
                ]
            key = tuple(id(raw) for raw in raws)
            entry = per_raw.setdefault(key, (raws, [], []))
            entry[1].extend(p[0] for p in pairs)
            entry[2].extend(p[1] for p in pairs)

        if spec_seed and log_offset_pairs:
            # Writes only new checkpoint 0 blocks, which no other crossing
            # reads, so it is free to run before the reset and the selection.
            log_offset_pairs = self._pad_to_bucket(log_offset_pairs, pad=(0, 0))
            src_t = stage_h2d_upload(
                self, torch.tensor([s for s, _ in log_offset_pairs], dtype=torch.long)
            )
            dst_t = stage_h2d_upload(
                self, torch.tensor([d for _, d in log_offset_pairs], dtype=torch.long)
            )
            assert self.mamba_slot_read_offsets is not None
            _rollback_offsets_migrate(self.mamba_slot_read_offsets, src_t, dst_t)
        if spec_seed and spec_dsts:
            # The seeded checkpoint is checkpoint 0 of the new group.
            dst_t = stage_h2d_upload(
                self, torch.tensor(self._pad_to_bucket(spec_dsts), dtype=torch.long)
            )
            assert self.mamba_slot_read_offsets is not None
            _rollback_offsets_seed(self.mamba_slot_read_offsets, dst_t)
        elif self.mamba_slot_read_offsets is not None and offset_pairs:
            # Migrate the read offsets with the state: gather at the old
            # blocks, scatter at the new ones (both device-side, before the
            # forward that reads the buffer). Padding with (0, 0) null-block
            # self-copies keeps the shapes on the seed-copy bucket ladder.
            offset_pairs = self._pad_to_bucket(offset_pairs, pad=(0, 0))
            src_t = stage_h2d_upload(
                self, torch.tensor([s for s, _ in offset_pairs], dtype=torch.long)
            )
            dst_t = stage_h2d_upload(
                self, torch.tensor([d for _, d in offset_pairs], dtype=torch.long)
            )
            _rollback_offsets_migrate(self.mamba_slot_read_offsets, src_t, dst_t)

        for raws, rows in per_raw_spec.values():
            src_t, dst_t = self._spec_seed_copies(rows, window)
            self._pending_mamba_state_copies.append((raws, src_t, dst_t))

        for raws, srcs, dsts in per_raw.values():
            src_t = stage_h2d_upload(
                self, torch.tensor(self._pad_to_bucket(srcs), dtype=torch.int32)
            )
            dst_t = stage_h2d_upload(
                self, torch.tensor(self._pad_to_bucket(dsts), dtype=torch.int32)
            )
            self._pending_mamba_state_copies.append((raws, src_t, dst_t))

    @staticmethod
    def _bucket_len(n: int) -> int:
        """Smallest ladder length >= `n`, so the copy op sees few shapes."""
        padded = 8
        while padded < n:
            padded *= 4
        return padded

    @classmethod
    def _pad_to_bucket(cls, values: list, pad=0) -> list:
        """Pad a CPU pair/id list up to the seed-copy bucket ladder.

        Pads are the null block, i.e. `(0, 0)` self-copies that move no
        live state.
        """
        return values + [pad] * (cls._bucket_len(len(values)) - len(values))

    def _spec_seed_copies(
        self, rows: list[list[int]], window: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Seed-copy (src, dst) for speculative crossings, one program.

        `mamba_slot_read_offsets` is device-resident and indexed by block
        id, so which of the window's blocks holds the last accepted token's
        state is only known on device — the choice is a gather there rather
        than a CPU lookup (`_spec_seed_rows_impl`). Rows pad up to the
        seed-copy bucket ladder before the upload, so the program sees few
        shapes.
        """
        offsets = self.mamba_slot_read_offsets
        assert offsets is not None
        rows = self._pad_to_bucket(rows, pad=[0, 1, 0, 0] + [0] * window)
        packed = stage_h2d_upload(self, torch.tensor(rows, dtype=torch.long))
        fn = (
            _spec_seed_rows_compiled
            if packed.device.type == "tpu"
            else _spec_seed_rows_impl
        )
        return fn(offsets, packed, self._pool_block_split)

    def _copies_spec_boundary_states(self) -> bool:
        """Whether verify steps write boundary states into the blocks they
        complete: speculative decoding on the unified pool in align mode,
        with block hashes (prefix caching or a KV connector) to reuse them.
        """
        return (
            envs.VLLM_TPU_SPEC_BOUNDARY_STATE_COPY
            and self._mamba_ckpt_window > 1
            and self.mamba_slot_read_offsets is not None
            and bool(self._mamba_copy_plan)
            and (
                self.cache_config.enable_prefix_caching
                or self.vllm_config.kv_transfer_config is not None
            )
        )

    def _mamba_column_stride(self) -> int:
        """Logical tokens per mamba block-table column, the allocator's stride
        (see `_collect_mamba_state_seed_copies`)."""
        try:
            cp_world_size = get_pcp_group().world_size
        except Exception:
            cp_world_size = 1
        assert self._mamba_state_block_size is not None
        return self._mamba_state_block_size * cp_world_size

    def _plan_spec_boundary_copies(
        self,
        scheduler_output,
        start_index: int,
        num_reqs: int,
        seq_lens: torch.Tensor,
    ) -> SpecBoundaryPlan | None:
        """Stage this chunk's candidates for `_copy_spec_boundary_states`.

        A verify window starting at `start` writes checkpoint t, the state
        after `start + t + 1` tokens, to the block t columns past its state
        block. The block a boundary T completes therefore holds checkpoint 0
        of the last window that ended inside it, a few tokens short of T, yet
        the scheduler hashes it once T tokens are confirmed and prefix hits
        resume from it. After sampling, checkpoint `T - 1 - start` is copied
        into it instead.

        Whether a row reaches T depends on its accepted count, known only on
        device, so every verify row whose window can reach a boundary is
        staged: its boundary, the block ids from the boundary's column on,
        and its device sequence length (under async scheduling the host count
        runs ahead by up to num_speculative_tokens rejected drafts).
        """
        if not self._copies_spec_boundary_states():
            return None
        spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        if not spec_tokens:
            return None
        block_size = self._mamba_column_stride()
        slack = 0
        if self.scheduler_config.async_scheduling:
            assert self.speculative_config is not None
            slack = self.speculative_config.num_speculative_tokens
        num_computed = self.input_batch.num_computed_tokens_cpu
        req_ids = self.input_batch.req_ids
        candidates: list[tuple[int, int, int]] = []
        for i in range(num_reqs):
            req_id = req_ids[start_index + i]
            if not spec_tokens.get(req_id):
                continue
            computed = int(num_computed[start_index + i])
            scheduled = scheduler_output.num_scheduled_tokens[req_id]
            boundary = (max(computed - slack, 0) // block_size + 1) * block_size
            while boundary <= computed + scheduled:
                candidates.append((i, boundary, scheduled))
                boundary += block_size
        if not candidates:
            return None

        width = self._mamba_ckpt_window + 1
        n = len(candidates)
        # Bounded by max_num_reqs so the copies stay on the precompiled ladder.
        padded = min(self._bucket_len(n), max(n, self.max_num_reqs))
        host = torch.zeros(
            (padded, 3 + len(self._mamba_copy_plan) * width), dtype=torch.int32
        )
        host[:n, :3] = torch.tensor(candidates, dtype=torch.int32)
        for g, (gid, _) in enumerate(self._mamba_copy_plan):
            bt = self.input_batch.block_table[gid].get_cpu_tensor()
            row_width = bt.shape[1]
            base = 3 + g * width
            for e, (i, boundary, _) in enumerate(candidates):
                first = boundary // block_size - 1
                last = min(first + width, row_width)
                host[e, base : base + last - first] = bt[start_index + i, first:last]
        entries = stage_h2d_upload(self, host)
        rows = entries[:, 0].long()
        return SpecBoundaryPlan(
            entries=entries,
            rows=rows,
            seq_lens=seq_lens.index_select(0, rows).to(torch.int32),
            block_size=block_size,
            host_entries=host,
        )

    def _copy_spec_boundary_states(
        self, plan: SpecBoundaryPlan | None, next_tokens: torch.Tensor
    ) -> None:
        """Copy each boundary state this verify chunk reached into the block
        that boundary completes (the counterpart of upstream vLLM's align-mode
        ``postprocess_mamba``).

        Runs right after sampling, before any later step can hash, free or
        reuse the block; the request still owns it, since the manager frees
        a state block only once later tokens are processed.
        """
        if plan is None:
            return
        num_valid = (
            (next_tokens.index_select(0, plan.rows) != INVALID_TOKEN_ID)
            .sum(dim=1)
            .to(torch.int32)
        )
        src, dst = _spec_boundary_pairs(
            plan.entries,
            plan.seq_lens,
            num_valid,
            plan.block_size,
            self._mamba_ckpt_window + 1,
        )
        per_raw: dict[
            tuple[int, ...],
            tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
        ] = {}
        for g, (_, raws) in enumerate(self._mamba_copy_plan):
            src_g, dst_g = self._expand_pool_split(src[g], dst[g])
            entry = per_raw.setdefault(tuple(id(raw) for raw in raws), (raws, [], []))
            entry[1].append(src_g)
            entry[2].append(dst_g)
        for raws, srcs, dsts in per_raw.values():
            self._copy_mamba_state_blocks(
                raws,
                self._pad_dev_to_bucket(torch.cat(srcs)),
                self._pad_dev_to_bucket(torch.cat(dsts)),
            )

    def _pad_dev_to_bucket(self, ids: torch.Tensor) -> torch.Tensor:
        """`_pad_to_bucket` for an already-on-device id tensor."""
        n = int(ids.shape[0])
        padded = self._bucket_len(n)
        if padded == n:
            return ids
        return torch.cat(
            [ids, torch.zeros(padded - n, dtype=ids.dtype, device=ids.device)]
        )

    def _expand_pool_split(
        self, src: torch.Tensor, dst: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Device twin of the manager-block -> pool-block expansion: a manager
        state block is `split` consecutive pool blocks."""
        split = self._pool_block_split
        if split <= 1:
            return src, dst
        j = torch.arange(split, dtype=src.dtype, device=src.device)
        return (
            (src.unsqueeze(1) * split + j).reshape(-1),
            (dst.unsqueeze(1) * split + j).reshape(-1),
        )

    def _flush_mamba_state_seed_copies(self) -> None:
        if not self._pending_mamba_state_copies:
            return
        for raws, src_t, dst_t in self._pending_mamba_state_copies:
            self._copy_mamba_state_blocks(raws, src_t, dst_t)
        self._pending_mamba_state_copies.clear()

    def _copy_mamba_state_blocks(
        self, raws: list[torch.Tensor], src: torch.Tensor, dst: torch.Tensor
    ) -> None:
        layout = self.bm_pool_layout
        if layout is None:
            copy_mamba_state_blocks(raws, src, dst)
            return
        (pool,) = raws
        copy_mamba_state_rows(pool, src, dst, layout.num_pools, layout.split)

    def is_unified_pool_used(self) -> bool:
        """Whether the attention-shaped unified KV block pool is active
        and allocated.
        """
        return bool(getattr(self, "kv_cache_raw_tensors", None))

    def _apply_kv_cache_block_copies(self, copies) -> None:
        """Copy CoW blocks within each unified pool buffer page-locally.

        Scheduler pairs name manager blocks. A manager block can span several
        kernel-granular rows, so each pair fans out by ``_pool_block_split``.
        """
        assert copies, "page-local KV block copy requires at least one pair"
        assert self.is_unified_pool_used(), (
            "page-local KV block copy requires the unified KV pool"
        )

        read_offsets = getattr(self, "mamba_slot_read_offsets", None)
        if read_offsets is not None:
            mgr_pairs = [
                (block_copy.src_block_id, block_copy.dst_block_id)
                for block_copy in copies
            ]
            mgr_pairs = self._pad_to_bucket(mgr_pairs, pad=(0, 0))
            mgr_src_t = stage_h2d_upload(
                self, torch.tensor([s for s, _ in mgr_pairs], dtype=torch.long)
            )
            mgr_dst_t = stage_h2d_upload(
                self, torch.tensor([d for _, d in mgr_pairs], dtype=torch.long)
            )
            _rollback_offsets_migrate(read_offsets, mgr_src_t, mgr_dst_t)

        split = self._pool_block_split
        pairs = [
            (block_copy.src_block_id * split + j, block_copy.dst_block_id * split + j)
            for block_copy in copies
            for j in range(split)
        ]
        pairs = self._pad_to_bucket(pairs, pad=(0, 0))
        src_t = stage_h2d_upload(
            self, torch.tensor([src for src, _ in pairs], dtype=torch.int32)
        )
        dst_t = stage_h2d_upload(
            self, torch.tensor([dst for _, dst in pairs], dtype=torch.int32)
        )
        self._copy_mamba_state_blocks(self.kv_cache_raw_tensors, src_t, dst_t)

    def _dense_kv_copy_supported(self) -> bool:
        """Whether CoW copies run on the per-layer KV cache tensors.

        Only when DCP fine-grained prefix hits are active (see
        ``_patch_vllm_dcp_fine_prefix_hits``), the one config whose copies
        this path precompiles; any other emitter keeps the generic path.
        Attention-only models outside the unified pool bind one tensor per
        layer whose dim 0 is the (kernel-granular) block axis. Mamba state
        without the unified pool is not block-indexed that way.
        """
        from vllm_torchtpu import _dcp_fine_prefix_match_unit

        kv_cache_config = getattr(self, "kv_cache_config", None)
        if (
            kv_cache_config is None
            or kv_cache_config.has_mamba_layers
            or self.is_unified_pool_used()
            or not getattr(self, "kv_caches", None)
        ):
            return False
        # Fixed once the KV cache config is set; cache it per config.
        cached = getattr(self, "_dense_kv_copy_cache", None)
        if cached is None or cached[0] is not kv_cache_config:
            unit = _dcp_fine_prefix_match_unit(kv_cache_config, self.vllm_config)
            cached = (kv_cache_config, unit is not None)
            self._dense_kv_copy_cache = cached
        return cached[1]

    def _dense_kv_copy_pool_sets(self) -> dict[int, list[torch.Tensor]]:
        """Group the unique per-layer caches by manager-block split.

        ``kv_caches`` may alias one tensor under several layers (shared KV).
        A manager block spans ``split = dim0 // num_blocks`` consecutive
        kernel blocks (under DCP, the rank-local slice of the logical block;
        every rank copies its own slice under the same block ids). The MLA
        latent cache and the DSA indexer cache are both such tensors.
        """
        assert self.kv_cache_config is not None
        num_blocks = self.kv_cache_config.num_blocks
        pool_sets: dict[int, list[torch.Tensor]] = {}
        seen: set[int] = set()
        for cache in self.kv_caches:
            if id(cache) in seen:
                continue
            seen.add(id(cache))
            assert cache.shape[0] % num_blocks == 0, (
                f"KV cache dim 0 ({cache.shape[0]}) is not a multiple of "
                f"num_blocks ({num_blocks})"
            )
            pool_sets.setdefault(cache.shape[0] // num_blocks, []).append(cache)
        return pool_sets

    def _apply_dense_kv_cache_block_copies(self, copies) -> None:
        """Copy CoW blocks in every per-layer KV cache tensor.

        Pairs fan out by each tensor's split and are padded to the seed-copy
        bucket ladder with ``(0, 0)`` no-ops, so the compiled program sees a
        few fixed shapes instead of one per copy count.
        """
        assert copies, "dense KV block copy requires at least one pair"
        for split, pools in self._dense_kv_copy_pool_sets().items():
            pairs = [
                (c.src_block_id * split + j, c.dst_block_id * split + j)
                for c in copies
                for j in range(split)
            ]
            pairs = self._pad_to_bucket(pairs, pad=(0, 0))
            src_t = stage_h2d_upload(
                self, torch.tensor([s for s, _ in pairs], dtype=torch.int32)
            )
            dst_t = stage_h2d_upload(
                self, torch.tensor([d for _, d in pairs], dtype=torch.int32)
            )
            copy_pool_blocks(pools, src_t, dst_t)

    def _precompile_dense_kv_cache_block_copies(self) -> None:
        """Warm the dense CoW copy program at every bucket length.

        Only when fine-grained prefix hits can emit copies for this layout
        (see ``_patch_vllm_dcp_fine_prefix_hits``). Must run while the caches
        are quiescent, like the seed-copy precompile. All-zero indices copy
        the null block onto itself.
        """
        if not self._dense_kv_copy_supported():
            return
        pool_sets = self._dense_kv_copy_pool_sets()
        # At most one CoW pair per newly scheduled request per step.
        with self._precompile_timed("dense KV CoW copies"), torch.no_grad():
            for split, pools in pool_sets.items():
                synchronize_tensors(pools)
                limit = self._bucket_len(self.max_num_reqs * split)
                n = 8
                while n <= limit:
                    src = torch.zeros(n, dtype=torch.int32).to(self.device)
                    dst = torch.zeros(n, dtype=torch.int32).to(self.device)
                    copy_pool_blocks(pools, src, dst)
                    n *= 4
                synchronize_tensors(pools)

    def _hd_rejected_index(
        self,
        seq_idx_np: np.ndarray,
        pos_idx_np: np.ndarray,
        start_index: int,
        num_reqs: int,
        num_scheduled_tokens_per_req: np.ndarray,
    ) -> bool:
        """Host-cycle diet HD-1 REQVEC: build the rejected-count seq / pos index
        arrays of `_prepare_inputs` with numpy (bitwise-identical). False leaves
        the arrays untouched for the stock loop."""
        if num_reqs > seq_idx_np.shape[0] or num_reqs < hostdiet.REQVEC_MIN_REQS:
            return False
        ids = self.input_batch.req_ids[start_index : start_index + num_reqs]
        if len(ids) != num_reqs:
            return False
        n = np.asarray(num_scheduled_tokens_per_req[:num_reqs], dtype=np.int64)
        if n.shape[0] != num_reqs:
            return False
        copy_map = self._pre_async_results.req_id_to_index_copy
        try:
            pos = np.fromiter(
                (copy_map.get(r, -1) for r in ids), dtype=np.int64, count=num_reqs
            )
        except (TypeError, ValueError, OverflowError):
            return False
        if pos.size and (pos.min() < -1 or pos.max() > np.iinfo(np.int32).max):
            return False
        hostdiet.count("reqvec_reject")
        seq_idx_np[:num_reqs] = pos
        rep = np.repeat(pos, n)
        m = min(rep.shape[0], pos_idx_np.shape[0])
        pos_idx_np[:m] = rep[:m]
        return True

    def _hd_substitution_indices(
        self, start_index: int, num_reqs: int, num_scheduled_tokens_per_req: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Host-cycle diet HD-1 REQVEC: `_prepare_async_token_substitution_indices`
        with numpy over the chunk's requests (bitwise-identical arrays). Returns
        None to fall back to the stock loop."""
        pre = self._pre_async_results
        if pre is None or num_reqs < hostdiet.REQVEC_MIN_REQS:
            return None
        layout_plan = self._last_sequence_layout_plan
        lo = hi = 0
        remap = None
        if layout_plan is not None:
            if type(layout_plan) is not SequenceLayoutPlan:
                return None
            token_slice = layout_plan.token_slice
            if token_slice.step not in (None, 1) or token_slice.stop is None:
                return None
            lo = int(token_slice.start or 0)
            hi = int(token_slice.stop)
            remap = layout_plan._request_major_to_packed_token_indices
        ids = self.input_batch.req_ids[start_index : start_index + num_reqs]
        if len(ids) != num_reqs or None in ids:
            return None
        stride = 1
        if (
            self.speculative_config is not None
            and pre.spec_decode_num_rejected_tokens is not None
        ):
            stride = 1 + self.speculative_config.num_speculative_tokens
        copy_map = pre.req_id_to_index_copy
        n = np.asarray(num_scheduled_tokens_per_req[:num_reqs], dtype=np.int64)
        if n.shape[0] != num_reqs:
            return None
        keep = np.fromiter((r in copy_map for r in ids), dtype=bool, count=num_reqs)
        try:
            src_pos = np.fromiter(
                (copy_map.get(r, 0) for r in ids), dtype=np.int64, count=num_reqs
            )
        except (TypeError, ValueError, OverflowError):
            return None
        hostdiet.count("reqvec_subst")
        starts = np.cumsum(n) - n
        rep_n = n[keep]
        total = int(rep_n.sum())
        empty = (np.array([], dtype=np.int32), np.array([], dtype=np.int32))
        if total == 0:
            return empty
        offs = np.arange(total, dtype=np.int64) - np.repeat(
            np.cumsum(rep_n) - rep_n, rep_n
        )
        request_major = np.repeat(starts[keep], rep_n) + offs
        src = np.repeat(src_pos[keep] * stride, rep_n) + offs
        if layout_plan is None:
            cur = request_major
        else:
            packed = (
                request_major
                if remap is None
                else np.asarray(remap)[request_major].astype(np.int64)
            )
            inside = (packed >= lo) & (packed < hi)
            cur = packed[inside] - lo
            src = src[inside]
            if cur.shape[0] == 0:
                return empty
        return cur.astype(np.int32), src.astype(np.int32)

    def _prepare_async_token_substitution_indices(
        self, start_index: int, num_reqs: int, num_scheduled_tokens_per_req: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._pre_async_results is None:
            return np.array([], dtype=np.int32), np.array([], dtype=np.int32)
        if hostdiet.REQVEC and hostdiet.on("reqvec"):
            fast = self._hd_substitution_indices(
                start_index, num_reqs, num_scheduled_tokens_per_req
            )
            if fast is not None:
                return fast

        token_in_tpu_cur_input_indices_list = []
        token_in_tpu_pre_next_tokens_indices_list = []
        acc_cur_len = 0
        layout_plan = self._last_sequence_layout_plan

        # 1+K for spec — `[bonus, draft_1..K]`), so a request's source span
        # starts at `position * stride`.
        stride = 1
        if (
            self.speculative_config is not None
            and self._pre_async_results.spec_decode_num_rejected_tokens is not None
        ):
            stride = 1 + self.speculative_config.num_speculative_tokens

        for i in range(num_reqs):
            req_id = self.input_batch.req_ids[start_index + i]
            n_sched = int(num_scheduled_tokens_per_req[i])
            acc_cur_len += n_sched
            assert req_id is not None
            if req_id not in self._pre_async_results.req_id_to_index_copy:
                continue

            # Map this request's last `n_sched` input slots to its source span
            # `[position*stride .. +n_sched-1]`. Non-spec (stride 1, n_sched 1)
            # reduces to the original single-slot mapping.
            src_start = self._pre_async_results.req_id_to_index_copy[req_id] * stride
            for j in range(n_sched):
                request_major_index = acc_cur_len - n_sched + j
                if layout_plan is None:
                    cur_input_index = request_major_index
                else:
                    cur_input_index = layout_plan.local_index_for_request_major_token(
                        request_major_index
                    )
                    if cur_input_index is None:
                        continue
                token_in_tpu_cur_input_indices_list.append(cur_input_index)
                token_in_tpu_pre_next_tokens_indices_list.append(src_start + j)

        if len(token_in_tpu_cur_input_indices_list) > 0:
            return (
                np.array(token_in_tpu_cur_input_indices_list, dtype=np.int32),
                np.array(token_in_tpu_pre_next_tokens_indices_list, dtype=np.int32),
            )
        else:
            return np.array([], dtype=np.int32), np.array([], dtype=np.int32)

    def _apply_async_token_substitution(
        self,
        input_ids: torch.Tensor,
        token_in_tpu_cur_input_indices: np.ndarray,
        token_in_tpu_pre_next_tokens_indices: np.ndarray,
    ) -> torch.Tensor:
        """Apply async token substitution if needed."""
        if len(token_in_tpu_cur_input_indices) == 0:
            return input_ids

        if (
            self._pre_async_results is None
            or self._pre_async_results.next_tokens_tpu is None
        ):
            return input_ids

        if getattr(self, "_fast_token_substitution", False):
            # Fast path 1: Direct device token slicing for 1:1 steady-state decode
            # Bypasses the _substitute_placeholder_token kernel entirely when unpadded
            n_subst = len(token_in_tpu_cur_input_indices)
            if (
                n_subst == len(input_ids)
                and np.array_equal(
                    token_in_tpu_cur_input_indices,
                    np.arange(len(input_ids), dtype=np.int32),
                )
                and np.array_equal(
                    token_in_tpu_pre_next_tokens_indices,
                    np.arange(len(input_ids), dtype=np.int32),
                )
            ):
                if (
                    envs.VLLM_TPU_GLUE_FOLD
                    and self.__dict__.get("_glue_pre_md") is not None
                    and self._pre_async_results.next_tokens_tpu.numel() >= len(input_ids)
                ):
                    return _glue_pre(
                        self, input_ids, None, None, self.__dict__.pop("_glue_pre_md")
                    )
                next_src = self._pre_async_results.next_tokens_tpu
                if envs.VLLM_TPU_SUBST_FRESH_IDS and next_src.device.type == "tpu":
                    if next_src.numel() >= len(input_ids):
                        if not getattr(self, "_subst_fresh_ids_logged", False):
                            self._subst_fresh_ids_logged = True
                            logger.info(
                                "SUBST_FRESH_IDS: steady-decode input ids from one "
                                "compiled slice (%d of %d source tokens)",
                                len(input_ids),
                                next_src.numel(),
                            )
                        req = self.__dict__.pop("_subst_extract_req", None)
                        if (
                            req is not None
                            and req[0].shape[0] == len(input_ids)
                            and req[1].shape[0] == len(input_ids)
                        ):
                            ids, drafts = _subst_prefix_extract_compiled(
                                next_src, len(input_ids), input_ids.dtype, *req
                            )
                            self._subst_extract_out = drafts
                            if not getattr(self, "_subst_extract_logged", False):
                                self._subst_extract_logged = True
                                logger.info(
                                    "SUBST_EXTRACT_FUSED: input ids and verified "
                                    "drafts from one compiled program (%d tokens)",
                                    len(input_ids),
                                )
                            return ids
                        return _subst_prefix_compiled(
                            next_src, len(input_ids), input_ids.dtype
                        )
                next_tpu = next_src.flatten().to(input_ids.dtype)
                if len(next_tpu) >= len(input_ids):
                    return next_tpu[: len(input_ids)]

            # Fast path 2: Cache persistent device indices to eliminate per-step
            # H2D uploads
            # Avoids Eager XLA overhead by relying on the compiled kernel + cached
            # index tensors
            cur_input_indices, pre_next_tokens_indices = (
                self._cached_substitution_indices(
                    len(input_ids),
                    token_in_tpu_cur_input_indices,
                    token_in_tpu_pre_next_tokens_indices,
                )
            )
        else:
            idx_pad_len = len(input_ids) - len(token_in_tpu_cur_input_indices)
            _missing_mask = np.ones(len(input_ids), dtype=bool)
            _missing_mask[token_in_tpu_cur_input_indices] = False
            missing_values = np.flatnonzero(_missing_mask).astype(np.int32)
            padded_token_in_tpu_cur_input_indices = np.concatenate(
                (token_in_tpu_cur_input_indices, missing_values)
            )

            padded_token_in_tpu_pre_next_tokens_indices = np.pad(
                token_in_tpu_pre_next_tokens_indices,
                (0, idx_pad_len),
                mode="constant",
                constant_values=-1,
            )

            cur_input_indices = stage_h2d_upload(
                self, torch.from_numpy(padded_token_in_tpu_cur_input_indices)
            )
            pre_next_tokens_indices = stage_h2d_upload(
                self, torch.from_numpy(padded_token_in_tpu_pre_next_tokens_indices)
            )

        glue_md = (
            self.__dict__.pop("_glue_pre_md", None) if envs.VLLM_TPU_GLUE_FOLD else None
        )
        if glue_md is not None:
            return _glue_pre(
                self, input_ids, cur_input_indices, pre_next_tokens_indices, glue_md
            )
        substitute = (
            _substitute_placeholder_token_static
            if envs.VLLM_TPU_SUBST_STATIC_ARGS
            else _substitute_placeholder_token
        )
        return substitute(
            input_ids,
            cur_input_indices,
            pre_next_tokens_indices,
            self._warmed_next_tokens(self._pre_async_results.next_tokens_tpu)
            if envs.VLLM_TPU_WARMED_SUBSTITUTE_SOURCE
            else self._pre_async_results.next_tokens_tpu,
        )

    def _cached_substitution_indices(
        self,
        num_ids: int,
        token_in_tpu_cur_input_indices: np.ndarray,
        token_in_tpu_pre_next_tokens_indices: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast token substitution's padded `num_ids`-long device index pair
        for `_substitute_placeholder_token`, reused while the host indices
        repeat (see `_apply_async_token_substitution`)."""
        subst_key = (
            num_ids,
            tuple(token_in_tpu_cur_input_indices),
            tuple(token_in_tpu_pre_next_tokens_indices),
        )
        if (
            getattr(self, "_cached_subst_key", None) == subst_key
            and hasattr(self, "_cached_cur_input_indices")
            and hasattr(self, "_cached_pre_next_tokens_indices")
        ):
            cur_input_indices = self._cached_cur_input_indices
            pre_next_tokens_indices = self._cached_pre_next_tokens_indices
        else:
            idx_pad_len = num_ids - len(token_in_tpu_cur_input_indices)
            _missing_mask = np.ones(num_ids, dtype=bool)
            _missing_mask[token_in_tpu_cur_input_indices] = False
            missing_values = np.flatnonzero(_missing_mask).astype(np.int32)
            padded_token_in_tpu_cur_input_indices = np.concatenate(
                (token_in_tpu_cur_input_indices, missing_values)
            )

            padded_token_in_tpu_pre_next_tokens_indices = np.pad(
                token_in_tpu_pre_next_tokens_indices,
                (0, idx_pad_len),
                mode="constant",
                constant_values=-1,
            )

            cur_input_indices = stage_h2d_upload(
                self, torch.from_numpy(padded_token_in_tpu_cur_input_indices)
            )
            pre_next_tokens_indices = stage_h2d_upload(
                self, torch.from_numpy(padded_token_in_tpu_pre_next_tokens_indices)
            )
            self._cached_subst_key = subst_key
            self._cached_cur_input_indices = cur_input_indices
            self._cached_pre_next_tokens_indices = pre_next_tokens_indices
        return cur_input_indices, pre_next_tokens_indices

    def _substitute_next_lens(self) -> list[int]:
        """next_tokens lengths `_precompile_substitute_placeholder_token` warms."""
        next_lens = list(self.num_reqs_paddings)
        if self._is_async_drafter:
            assert self.speculative_config is not None
            next_lens.append(
                self.max_num_reqs * (1 + self.speculative_config.num_speculative_tokens)
            )
        return sorted(set(next_lens))

    def _warmed_next_tokens(self, next_tokens: torch.Tensor) -> torch.Tensor:
        """`next_tokens` as the flat int64 source the precompile warmed: pad
        to the next warmed length (the substitution never reads past the real
        entries), so an odd source length (e.g. several chunks concatenated)
        does not compile mid-run. Unchanged if no warmed length fits."""
        n = next_tokens.numel()
        lens = self.__dict__.get("_substitute_lens_cache")
        if lens is None:
            lens = self._substitute_next_lens()
            self._substitute_lens_cache = lens
        target = next((m for m in lens if m >= n), None)
        if target is None:
            return next_tokens
        if next_tokens.dim() == 1 and n == target and next_tokens.dtype == torch.int64:
            return next_tokens
        flat = next_tokens.reshape(-1).to(torch.int64)
        if target > n:
            flat = torch.nn.functional.pad(flat, (0, target - n))
        return flat

    def _flush_disjoint_async_results(self) -> None:
        if self._pre_async_results is None:
            return
        current_req_ids = set(self.input_batch.req_ids[: self.input_batch.num_reqs])
        previous_req_ids = self._pre_async_results.req_id_to_index_copy
        # An empty map means nothing to roll back (the previous step committed no
        # tokens, or all its requests finished or were preempted), but its D2H
        # copy may still be in flight. Keep the results instead of waiting here,
        # which would stall the host before this step's forward: sample_tokens()
        # waits on them in _modify_prev_results() and then replaces them. Never
        # drop them unsynchronized: on TP ranks other than the executor's output
        # rank, vLLM may discard the AsyncTPUModelRunnerOutput when the RPC
        # returns, leaving these results the only owner of the copy (#985).
        if not previous_req_ids or any(
            req_id in current_req_ids for req_id in previous_req_ids
        ):
            return
        self._modify_prev_results()
        self._pre_async_results = None

    def _install_spec_token_room_guard(self) -> None:
        """Wrap InputBatch.update_req_spec_token_ids to clamp its *write*.

        Upstream stages the scheduled drafts at num_tokens_no_spec[req_index].
        Under async scheduling that position is optimistic -- every in-flight
        step charges 1+K assuming full acceptance, and the over-count is only
        rolled back by _modify_prev_results, which runs later (sample_tokens)
        than this call (execute_model -> _update_states). Near max_model_len
        the inflated position leaves fewer slots than K, and the unclamped
        write runs off the end of token_ids_cpu, killing the engine.

        Only the write may be clamped; the scheduled draft *count* must stay
        exactly what the scheduler charged. num_scheduled_tokens is already
        fixed at 1+K, and get_spec_decode_metadata anchors each request's
        logits window at the END of its query
        (cu_num_scheduled_tokens - num_sampled_tokens). Trimming the count
        slides that window forward by the trimmed amount, so the rejection
        sampler verifies the LAST `room` drafts while the tokens actually
        staged are the first ones -- silent greedy divergence instead of a
        crash. Dropping only the tail of the write is safe because these
        slots are placeholders under async: the substitution rewrites every
        scheduled slot from the device [bonus, draft_1..K] source, and
        draft_token_ids is re-extracted from the post-substitution input_ids.
        """
        input_batch = self.input_batch
        if getattr(input_batch, "_tpu_spec_room_guard", False):
            return
        orig = input_batch.update_req_spec_token_ids

        def guarded(request, scheduled_spec_tokens):
            req_id = request.req_id
            ids = scheduled_spec_tokens.get(req_id)
            idx = input_batch.req_id_to_index.get(req_id)
            if not ids or idx is None:
                return orig(request, scheduled_spec_tokens)

            room = max(
                0,
                input_batch.token_ids_cpu.shape[1]
                - int(input_batch.num_tokens_no_spec[idx]),
            )
            if len(ids) <= room:
                return orig(request, scheduled_spec_tokens)

            # Fires routinely for a request's final steps near max_model_len:
            # async placeholder accounting overshoots the scheduler-side bound
            # there. Stage only the drafts that fit, then restore the full
            # scheduled list so every downstream count is untouched.
            logger.debug(
                "Clamping the draft-token write for %s to %d of %d slots at "
                "the context limit.",
                req_id,
                room,
                len(ids),
            )
            scheduled_spec_tokens[req_id] = ids[:room]
            try:
                orig(request, scheduled_spec_tokens)
            finally:
                scheduled_spec_tokens[req_id] = ids

            # orig() recorded the clamped length; restore the scheduled one.
            request.prev_num_draft_len = len(ids)
            cur_spec_token_ids = getattr(input_batch, "spec_token_ids", None)
            if cur_spec_token_ids is not None:
                cur_spec_token_ids[idx].clear()
                cur_spec_token_ids[idx].extend(ids)
            return None

        input_batch.update_req_spec_token_ids = guarded
        input_batch._tpu_spec_room_guard = True

    def _update_states(self, scheduler_output: "SchedulerOutput") -> Any:
        page_map = getattr(self, "qwen4_stage_page_map", None)
        if page_map is not None:
            # A pipeline stage behind a larger scheduler block-ID space: this
            # stage's own groups address its pool through the stage map.
            scheduler_output = page_map.translate(scheduler_output)
        if self._pp_last_async_output:
            # sample_tokens returned without the tokens; they come back here.
            # Before the base update, which rebuilds resumed requests from
            # their output_token_ids.
            pp_last_async_output.apply_scheduled_token_ids(
                self.requests, self.input_batch, scheduler_output.scheduled_cached_reqs
            )
        invalidated_req_ids = (
            scheduler_output.finished_req_ids
            | (scheduler_output.preempted_req_ids or set())
            | scheduler_output.scheduled_cached_reqs.resumed_req_ids
        )
        for req_id in invalidated_req_ids:
            self._mamba_state_pos.pop(req_id, None)
            slot = self._mamba_slot_by_req_id.pop(req_id, None)
            if slot is not None:
                self._free_mamba_slots.append(slot)
                _l6_sp.bump_mamba_ver(self)
        self._mamba_offset_seeded.difference_update(invalidated_req_ids)
        if self._pre_async_results is not None and invalidated_req_ids:
            # These results belong to freed KV state, including a finished ID
            # resubmitted in this step. Other requests retain their source rows.
            for req_id in invalidated_req_ids:
                self._pre_async_results.req_id_to_index_copy.pop(req_id, None)
            self._pre_async_results.request_seq_lens = [
                record
                for record in self._pre_async_results.request_seq_lens
                if record[3] not in invalidated_req_ids
            ]
        # Disable vLLM's native GPU async spec-decode num_computed_tokens
        # correction. The TPU runner does its own async rejection correction,
        # so letting the base also correct would double-count.
        for req_state in self.requests.values():
            req_state.prev_num_draft_len = 0
        self._install_spec_token_room_guard()
        copies = scheduler_output.kv_cache_block_copies
        use_page_local_copy = bool(copies and self.is_unified_pool_used())
        # Per-layer (non-pooled) attention caches, e.g. DCP fine-grained
        # prefix hits on an MLA model: copy with the same donating program.
        use_dense_copy = bool(
            copies and not use_page_local_copy and self._dense_kv_copy_supported()
        )
        # The base implementation uses an advanced-index assignment which
        # TorchTPU functionalizes into a full raw-storage result. Hide only
        # the copy field from it; block zeroing and state updates stay intact.
        base_output = (
            dataclasses.replace(scheduler_output, kv_cache_block_copies=None)
            if use_page_local_copy or use_dense_copy
            else scheduler_output
        )
        if hostdiet.MARKS:
            host_phases.mark("us_pre")
        result = super()._update_states(base_output)
        if hostdiet.MARKS:
            host_phases.mark("us_base")
        # Copy after the base zeroes new blocks (the CoW dst is one of them).
        if use_page_local_copy:
            self._apply_kv_cache_block_copies(copies)
        elif use_dense_copy:
            self._apply_dense_kv_cache_block_copies(copies)
        return result

    def _modify_prev_results(self):
        if self._pre_async_results is None:
            return

        pre_req_ids = self._pre_async_results.req_ids
        pre_request_seq_lens = self._pre_async_results.request_seq_lens
        pre_discard_sampled_tokens_req_indices = (
            self._pre_async_results.discard_sampled_tokens_req_indices
        )
        # Per-request draft count from the previous step (keyed by the
        # request_seq_lens index); sizes the optimistic-placeholder rollback
        # below. None/absent -> 0 drafts (non-spec or a non-spec mixed chunk).
        pre_num_draft_per_req = self._pre_async_results.num_draft_per_req

        # Wait even when there is nothing to roll back: both callers drop these
        # results afterwards, and on non-output TP ranks they can be the only
        # owner of the in-flight D2H copy (#985).
        if host_phases.enabled():
            t_wait = time.perf_counter_ns()
            pre_next_tokens_cpu = self._pre_async_results.wait_for_copy()
            host_phases.note(
                "x_prev_copy_wait", (time.perf_counter_ns() - t_wait) / 1e3
            )
        else:
            pre_next_tokens_cpu = self._pre_async_results.wait_for_copy()
        assert pre_next_tokens_cpu is not None
        if hostdiet.MARKS:
            host_phases.mark("prev_copy_wait")

        pre_next_tokens_cpu = pre_next_tokens_cpu[: len(pre_req_ids)]
        max_gen_len = pre_next_tokens_cpu.shape[-1]

        fc_commit = (
            _l6_ab.ACTIVE
            and _l6_sp.fc_on(self)
            and max_gen_len > 1
            and pre_next_tokens_cpu.device.type == "cpu"
            and pre_next_tokens_cpu.dtype in (torch.int32, torch.int64)
            and not pre_next_tokens_cpu.requires_grad
        )
        hd_commit = (
            hostdiet.REQVEC
            and hostdiet.on("reqvec")
            and max_gen_len > 1
            and len(pre_request_seq_lens) >= hostdiet.REQVEC_MIN_REQS
            and pre_next_tokens_cpu.device.type == "cpu"
            and pre_next_tokens_cpu.dtype in (torch.int32, torch.int64)
            and not pre_next_tokens_cpu.requires_grad
        )
        if max_gen_len == 1:
            valid_sampled_token_ids = pre_next_tokens_cpu.tolist()
        elif fc_commit:
            valid_sampled_token_ids = _l6_sp.fc_extract_tokens(
                self, pre_next_tokens_cpu, INVALID_TOKEN_ID
            )
        elif hd_commit:
            # Host-cycle diet HD-1 REQVEC: same per-request token lists from one
            # numpy mask and one list, and one batched token_ids_cpu write.
            hostdiet.count("reqvec_commit")
            arr = pre_next_tokens_cpu.numpy()
            valid_np = arr != INVALID_TOKEN_ID
            gen_lens = valid_np.sum(axis=1).tolist()
            flat = arr[valid_np].tolist()
            valid_sampled_token_ids = []
            off = 0
            for n_ in gen_lens:
                valid_sampled_token_ids.append(flat[off : off + n_])
                off += n_
        elif envs.VLLM_TPU_HOST_TOKEN_LISTS:
            valid_sampled_token_ids = valid_token_lists(pre_next_tokens_cpu)
        else:
            valid_mask = pre_next_tokens_cpu != INVALID_TOKEN_ID
            gen_lens = valid_mask.sum(dim=1).tolist()
            valid_sampled_token_ids = [
                seq.tolist() for seq in pre_next_tokens_cpu[valid_mask].split(gen_lens)
            ]

        for i in pre_discard_sampled_tokens_req_indices:
            valid_sampled_token_ids[i].clear()

        batch_write = (
            (fc_commit or hd_commit)
            and isinstance(self.input_batch.token_ids_cpu, np.ndarray)
        )
        hd_rows: list[int] = []
        hd_cols: list[int] = []
        hd_vals: list[int] = []
        req_id_to_index = self.input_batch.req_id_to_index
        num_tokens_no_spec = self.input_batch.num_tokens_no_spec
        token_ids_cpu = self.input_batch.token_ids_cpu
        token_limit = token_ids_cpu.shape[1]
        for pre_req_idx, req_state, seq_len, req_id in pre_request_seq_lens:
            sampled_ids = valid_sampled_token_ids[pre_req_idx]
            if not sampled_ids:
                continue

            # The previous step optimistically appended (1 + num_draft)
            # placeholder tokens to output_token_ids, assuming every draft was
            # accepted. Now that the true acceptance is known, drop the entire
            # optimistic guess and append the actual sampled tokens.
            n_placeholder = 1 + (
                pre_num_draft_per_req.get(pre_req_idx, 0)
                if pre_num_draft_per_req
                else 0
            )
            # At most (1 bonus + num_draft) tokens can commit this step, so the
            # optimistic placeholder count must cover the real sampled count.
            # num_sampled_tokens <= pre_num_placeholder_tokens guard.
            assert len(sampled_ids) <= n_placeholder, (
                f"req {req_id}: sampled {len(sampled_ids)} tokens > "
                f"{n_placeholder} optimistic placeholders -- output_token_ids "
                "rollback would drop the wrong elements"
            )
            if fc_commit and n_placeholder > 0:
                req_state.output_token_ids[-n_placeholder:] = sampled_ids
            else:
                del req_state.output_token_ids[-n_placeholder:]
                req_state.output_token_ids.extend(sampled_ids)

            if req_id not in req_id_to_index:
                continue

            req_idx = req_id_to_index[req_id]

            # num_tokens_no_spec was advanced to (start_tok_idx + n_placeholder)
            # optimistically; roll back the over-count (= num_rejected) so it
            # reflects the real committed length (start_idx + len(sampled_ids)).
            end_idx = num_tokens_no_spec[req_idx]
            start_idx = end_idx - n_placeholder
            end_tok_idx = start_idx + len(sampled_ids)
            num_tokens_no_spec[req_idx] = end_tok_idx

            # The committed tokens must fit within token_ids_cpu
            # ([num_reqs, max_model_len]); writing past the end is a sizing bug.
            assert end_tok_idx <= token_limit, (
                f"req {req_id}: write end {end_tok_idx} exceeds max_model_len "
                f"{token_limit}"
            )
            if batch_write and start_idx >= 0:
                n_s = end_tok_idx - start_idx
                hd_rows.extend([req_idx] * n_s)
                hd_cols.extend(range(start_idx, end_tok_idx))
                hd_vals.extend(sampled_ids)
                continue
            token_ids_cpu[req_idx, start_idx:end_tok_idx] = sampled_ids
        if batch_write and hd_rows:
            token_ids_cpu[hd_rows, hd_cols] = hd_vals

    def _update_placeholder(
        self,
        discard_sampled_tokens_req_indices,
        request_seq_lens,
        next_token_indices: dict[int, int],
        num_draft_per_req: dict[int, int] | None = None,
    ):
        placeholder_req_id_to_index: dict[str, int] = {}
        discard_set = (
            set(discard_sampled_tokens_req_indices)
            if discard_sampled_tokens_req_indices
            else ()
        )
        fc_active = _l6_ab.ACTIVE and _l6_sp.fc_on(self)
        req_id_to_index = self.input_batch.req_id_to_index
        num_tokens_no_spec = self.input_batch.num_tokens_no_spec
        for req_idx, req_state, _seq_len, req_id in request_seq_lens:
            if req_idx in discard_set:
                continue

            actual_idx = req_id_to_index[req_id]
            assert actual_idx == req_idx, (req_id, actual_idx, req_idx)

            # Async spec: optimistically advance by 1 (bonus) + num_draft;
            # the over-count is rolled back in _modify_prev_results once true
            # draft acceptance is sampled from the device.
            n_draft = num_draft_per_req.get(req_idx, 0) if num_draft_per_req else 0
            n_new = 1 + n_draft
            start_tok_idx = num_tokens_no_spec[actual_idx]
            end_idx = start_tok_idx + n_new
            num_tokens_no_spec[actual_idx] = end_idx

            if fc_active:
                req_state.output_token_ids.extend(_l6_sp.placeholder_zeros(n_new))
            else:
                req_state.output_token_ids.extend([0] * n_new)

            next_token_index = next_token_indices[req_idx]
            placeholder_req_id_to_index[req_state.req_id] = next_token_index

        return placeholder_req_id_to_index

    def _sync_replicated_drafts_across_tp(
        self, drafts: torch.Tensor | list[torch.Tensor] | None
    ) -> torch.Tensor | list[torch.Tensor] | None:
        """Pin a replicated drafter's device proposal to rank 0's on every rank.

        Broadcast emulated as mask + all_reduce (tpu_dist has no broadcast);
        tiny (num_reqs x K int32), fully on device. No-ops for a sharded
        drafter, TP=1, the sync host-list form, and empty steps. Bucketed
        drafters hand over one tensor per chunk; each is pinned.
        """
        if drafts is None:
            return None
        if isinstance(drafts, list):
            return [self._sync_one_replicated_draft(d) for d in drafts]
        if not isinstance(drafts, torch.Tensor):
            return drafts
        return self._sync_one_replicated_draft(drafts)

    def _sync_one_replicated_draft(self, drafts: torch.Tensor) -> torch.Tensor:
        if (
            self.speculative_config is None
            or self.speculative_config.draft_tensor_parallel_size != 1
        ):
            return drafts
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        if get_tensor_model_parallel_world_size() <= 1:
            return drafts
        if self._tp_rank0_mask is None:
            self._tp_rank0_mask = torch.tensor(
                1 if get_tensor_model_parallel_rank() == 0 else 0,
                dtype=drafts.dtype,
                device=drafts.device,
            )
        return self._tpu_pin_drafts_to_rank0(drafts, self._tp_rank0_mask)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _tpu_pin_drafts_to_rank0(
        self, drafts: torch.Tensor, rank0_mask: torch.Tensor
    ) -> torch.Tensor:
        # Must be compiled (eager collectives wedge the TPU cores), and the
        # rank must enter as runtime data (the 0/1 mask), not a trace-time
        # constant: XLA pairs collectives by channel id, so every rank must
        # compile the identical program.
        from vllm.distributed import tensor_model_parallel_all_reduce

        return tensor_model_parallel_all_reduce(drafts * rank0_mask)

    @staticmethod
    def _drafts_per_chunk(
        drafts: torch.Tensor | list[torch.Tensor], num_reqs_list: list[int]
    ) -> list[torch.Tensor]:
        """Per-chunk view of a proposer's device drafts.

        A bucketed-draft proposer hands back one ``[rows, K]`` tensor per chunk
        already; eagle3 hands back one exact ``[num_reqs, K]`` batch tensor, split
        here by the chunks' real counts.
        """
        if isinstance(drafts, list):
            return drafts
        if isinstance(drafts, DraftStepTokens):
            drafts = drafts.materialize()
        out = []
        off = 0
        for n in num_reqs_list:
            out.append(drafts[off : off + n])
            off += n
        return out

    def _spec_tail_from_steps(
        self, drafts: DraftStepTokens, next_tokens_per_chunk, state
    ):
        """VLLM_TPU_SPEC_TAIL_STACK: the spec-tail result (as
        `_assemble_async_spec_substitution` returns it) from the unstacked
        drafts, or None when the step is not the one-chunk steady case or its
        shapes were not precompiled (the caller then materializes)."""
        skip = (
            "VLLM_TPU_SPEC_TAIL_COMPILED is off"
            if not envs.VLLM_TPU_SPEC_TAIL_COMPILED
            else "a step of more than one chunk"
            if len(next_tokens_per_chunk) != 1
            else "a step without spec decode metadata"
            if state.spec_decode_metadata_list[0] is None
            else "a step whose chunk request count differs from the drafts'"
            if state.num_reqs_list[0] != drafts.num_reqs
            else "a bucketed-draft drafter"
            if getattr(getattr(self, "drafter", None), "bucketed_drafts", False)
            else None
        )
        if skip is not None:
            self._spec_tail_dense0_not_used(f"{skip}: the stack path is not taken")
            return None
        nt_chunk = next_tokens_per_chunk[0]
        num_reqs = drafts.num_reqs
        md = state.spec_decode_metadata_list[0]
        assert self.speculative_config is not None
        bound = self.max_num_reqs * (1 + self.speculative_config.num_speculative_tokens)
        steps = drafts.steps
        result = None
        if envs.VLLM_TPU_SPEC_TAIL_DENSE_STEP0:
            # Step 0 is a [:p] view (MK draft step 0's trim): hand the program
            # its dense base and slice in-graph, so no view crosses the call.
            base, why = _spec_tail_step0_base(drafts)
            if base is None:
                self._spec_tail_dense0_not_used(why)
            else:
                dkey = _spec_tail_stack_dense0_key(
                    nt_chunk, md.draft_lengths, num_reqs, steps, base
                )
                if dkey in self._spec_tail_stack_keys:
                    result = _spec_tail_stack_dense0_compiled(
                        nt_chunk,
                        md.draft_lengths,
                        num_reqs,
                        num_reqs,
                        bound,
                        num_reqs,
                        steps[0].shape[0],
                        base,
                        *steps[1:],
                    )
                    if not getattr(self, "_spec_tail_dense0_logged", False):
                        self._spec_tail_dense0_logged = True
                        # Where the base came from, and what the view's own
                        # `_base` gives (served za11 found none there).
                        view_base, why = _dense_step0_base_or_reason(steps[0])
                        logger.info(
                            "SPEC_TAIL_DENSE_STEP0: step 0 passed as its [%d] "
                            "base, sliced to %d rows in-graph (base: %s; the "
                            "view's own _base: %s; base is %sa view)",
                            base.shape[0],
                            steps[0].shape[0],
                            "recorded by the drafter"
                            if base is drafts.step0_base
                            else "the view's _base",
                            "the same tensor"
                            if view_base is base
                            else (why or f"another tensor {tuple(view_base.shape)}"),
                            "" if base._base is not None else "not ",
                        )
                else:
                    logger.warning_once(
                        "SPEC_TAIL_DENSE_STEP0: key %s was not precompiled; "
                        "passing the step-0 view.",
                        dkey,
                    )
        if result is None:
            key = _spec_tail_stack_key(nt_chunk, md.draft_lengths, num_reqs, steps)
            if key not in self._spec_tail_stack_keys:
                logger.warning_once(
                    "SPEC_TAIL_STACK: key %s was not precompiled; stacking eagerly.",
                    key,
                )
                return None
            result = _spec_tail_stack_compiled(
                nt_chunk,
                md.draft_lengths,
                num_reqs,
                num_reqs,
                bound,
                num_reqs,
                *steps,
            )
        src, num_rejected = result
        return (
            [src],
            {r: r for r in range(num_reqs)},
            num_rejected,
            {r: int(md.draft_lengths_cpu[r]) for r in range(num_reqs)},
        )

    def _keep_draft_steps(
        self, is_spec_step: bool, copy_state, scheduler_output
    ) -> bool:
        """VLLM_TPU_SPEC_TAIL_STACK: whether the spec tail is the only reader
        of this step's drafts, so they may stay unstacked. The KV fence, PPARF
        copy-gate fence, structured-output host copy and the replicated-drafter TP
        pin read the dense tensor."""
        return (
            self._draft_steps_stack_reason(is_spec_step, copy_state, scheduler_output)
            is None
        )

    def _draft_steps_stack_reason(
        self, is_spec_step: bool, copy_state, scheduler_output
    ) -> str | None:
        """Why this step's drafts are stacked before the spec tail (None: the
        spec tail is their only reader, `_keep_draft_steps`)."""
        if not is_spec_step:
            return "not a spec decode step"
        if not self.scheduler_config.async_scheduling:
            return "no async scheduling"
        if copy_state is not None and _pparf.enabled() and self._copygate_registers_ahead:
            return "the PPARF copy-gate fence reads them"
        if copy_state is not None and self._fence_spec_kv_under_token_copy:
            return "the KV producer fence reads them"
        if scheduler_output.has_structured_output_requests:
            return "structured-output requests read them on the host"
        if (
            self.speculative_config is not None
            and self.speculative_config.draft_tensor_parallel_size == 1
        ):
            from vllm.distributed import get_tensor_model_parallel_world_size

            if get_tensor_model_parallel_world_size() > 1:
                return "the replicated drafter's TP pin reads them"
        return None

    def _spec_tail_dense0_not_used(self, reason: str) -> None:
        """VLLM_TPU_SPEC_TAIL_DENSE_STEP0 self-check: log, once per reason and
        on TP rank 0 only, why a step did not hand the spec tail step 0's base
        (the success line is `SPEC_TAIL_DENSE_STEP0: step 0 passed as ...`)."""
        if not envs.VLLM_TPU_SPEC_TAIL_DENSE_STEP0:
            return
        seen = self.__dict__.setdefault("_spec_tail_dense0_reasons", set())
        if reason in seen:
            return
        seen.add(reason)
        if _prep_fold_rank0():
            logger.info("SPEC_TAIL_DENSE_STEP0: not used (%s)", reason)

    def _assemble_async_spec_substitution(self, drafts, next_tokens_per_chunk, state):
        """Async-spec substitution assembler.

        From the already-proposed on-device ``drafts`` (the unified eagle3
        propose call in ``sample_tokens``), builds the per-request
        ``[bonus, draft_1..K]`` substitution source and the stride-``1+K``
        ``next_token_indices``, and computes the per-request rejected count.
        Returns ``(next_tokens_tpu_chunks, next_token_indices,
        spec_decode_num_rejected_tokens, num_draft_per_req)``.
        """
        from vllm_torchtpu.runner.tpu_runner_async_output import (
            assemble_spec_next_tokens,
            compute_num_rejected,
        )

        if envs.VLLM_TPU_GLUE_FOLD:
            folded = _glue_assemble(self, drafts, next_tokens_per_chunk, state)
            if folded is not None:
                return folded
        assert drafts is not None, (
            "async spec substitution requires the eagle3 drafts proposed "
            "earlier in sample_tokens"
        )
        # Bucketed drafters keep the sampler's padded rows (an exact-count slice
        # would compile a program per request count); others keep exact rows.
        bucketed = getattr(getattr(self, "drafter", None), "bucketed_drafts", False)
        if isinstance(drafts, DraftStepTokens):
            stacked = self._spec_tail_from_steps(drafts, next_tokens_per_chunk, state)
            if stacked is not None:
                return stacked
            drafts = drafts.materialize()
        elif not getattr(self, "_draft_steps_stacked", False):
            # The drafter returned them stacked (Eagle3Proposer.propose returns
            # DraftStepTokens only on one-chunk async steps with SPEC_TAIL_STACK
            # and SPEC_TAIL_COMPILED).
            self._spec_tail_dense0_not_used(
                "the drafter returned stacked drafts (not a one-chunk async "
                "SPEC_TAIL_STACK step)"
            )
        drafts_per_chunk = self._drafts_per_chunk(drafts, state.num_reqs_list)
        if (
            envs.VLLM_TPU_SPEC_TAIL_COMPILED
            and len(next_tokens_per_chunk) == 1
            and state.spec_decode_metadata_list[0] is not None
        ):
            # Steady decode (one chunk, drafts verified): the source and the
            # rejected count from one program, the source already padded to
            # the bound `sample_tokens` would pad it to.
            nt_chunk = next_tokens_per_chunk[0]
            num_reqs = state.num_reqs_list[0]
            md = state.spec_decode_metadata_list[0]
            assert self.speculative_config is not None
            src, num_rejected = _spec_tail_compiled(
                nt_chunk,
                drafts_per_chunk[0],
                md.draft_lengths,
                nt_chunk.shape[0] if bucketed else num_reqs,
                None if bucketed else num_reqs,
                self.max_num_reqs * (1 + self.speculative_config.num_speculative_tokens),
            )
            return (
                [src],
                {r: r for r in range(num_reqs)},
                num_rejected,
                {r: int(md.draft_lengths_cpu[r]) for r in range(num_reqs)},
            )
        next_tokens_tpu_chunks: list[torch.Tensor] = []
        next_token_indices: dict[int, int] = {}
        num_rejected_chunks: list[torch.Tensor] = []
        num_draft_per_req: dict[int, int] = {}
        req_offset = 0
        padded_req_offset = 0
        # Uniform `1+K` source span per request: req position `p` maps to source
        # `[p*(1+K) .. p*(1+K)+K]`, and `req_id_to_index_copy` stores `p` (the
        # index builder multiplies by the stride). All chunks carry their next
        # proposals, even if they did not verify drafts in the current step.
        for nt_chunk, num_reqs, md, drafts_chunk in zip(
            next_tokens_per_chunk,
            state.num_reqs_list,
            state.spec_decode_metadata_list,
            drafts_per_chunk,
        ):
            chunk_padded_num_reqs = nt_chunk.shape[0] if bucketed else num_reqs
            drafts_chunk = fit_rows(drafts_chunk, chunk_padded_num_reqs)
            src = assemble_spec_next_tokens(
                nt_chunk, drafts_chunk, None if bucketed else num_reqs
            )
            if md is not None:
                num_rejected_chunks.append(
                    compute_num_rejected(
                        nt_chunk, fit_rows(md.draft_lengths, chunk_padded_num_reqs)
                    )
                )
                for r in range(num_reqs):
                    num_draft_per_req[req_offset + r] = int(md.draft_lengths_cpu[r])
            else:
                # No drafts were verified this step, so there is no rejection
                # correction or speculative output-placeholder rollback.
                num_rejected_chunks.append(
                    torch.zeros(
                        chunk_padded_num_reqs, dtype=torch.int32, device=nt_chunk.device
                    )
                )
            next_tokens_tpu_chunks.append(src)
            for r in range(num_reqs):
                next_token_indices[req_offset + r] = padded_req_offset + r
            req_offset += num_reqs
            padded_req_offset += chunk_padded_num_reqs
        spec_num_rejected = (
            torch.cat(num_rejected_chunks) if num_rejected_chunks else None
        )
        return (
            next_tokens_tpu_chunks,
            next_token_indices,
            spec_num_rejected,
            num_draft_per_req,
        )

    def _assemble_async_prefill_bootstrap(
        self, drafts, combined_selected_tokens, combined_real_lens
    ):
        """Async eagle3 bootstrap assembler for the prefill / pure-non-spec step.

        From the already-proposed prompt-context ``drafts`` (the unified eagle3
        propose call in ``sample_tokens``, device_seed path), parks a
        stride-(1+K) `[bonus, draft_1..K]` source so the NEXT step substitutes
        REAL prompt-context drafts. Returns ``(next_tokens_tpu_chunks,
        next_token_indices, spec_num_rejected=zeros, num_draft_per_req)``.

        For bucketed drafters each chunk contributes its padded request count
        of source rows (a request's source position is its row in its chunk
        plus the padded rows of earlier chunks); other drafters keep exact rows.
        """
        assert drafts is not None, (
            "async prefill bootstrap requires the eagle3 drafts proposed "
            "earlier in sample_tokens"
        )
        drafts_per_chunk = self._drafts_per_chunk(drafts, combined_real_lens)
        bucketed = getattr(getattr(self, "drafter", None), "bucketed_drafts", False)
        next_tokens_tpu_chunks: list[torch.Tensor] = []
        next_token_indices: dict[int, int] = {}
        num_rejected_chunks: list[torch.Tensor] = []
        num_draft_per_req: dict[int, int] = {}
        req_offset = 0
        padded_req_offset = 0
        for sel, n, drafts_chunk in zip(
            combined_selected_tokens, combined_real_lens, drafts_per_chunk
        ):
            flat = sel.view(-1)
            chunk_padded_num_reqs = flat.shape[0] if bucketed else n
            bonus = (flat if bucketed else flat[:n]).unsqueeze(1)  # [rows, 1]
            drafts_chunk = fit_rows(drafts_chunk, chunk_padded_num_reqs)
            src = torch.cat(
                [bonus.to(drafts_chunk.dtype), drafts_chunk], dim=1
            )  # [chunk_padded_num_reqs, 1+K] = [bonus, draft_1..K]
            next_tokens_tpu_chunks.append(src.reshape(-1))
            num_rejected_chunks.append(
                torch.zeros(chunk_padded_num_reqs, dtype=torch.int32, device=src.device)
            )
            for r in range(n):
                next_token_indices[req_offset + r] = padded_req_offset + r
                # These drafts belong to the NEXT step. The current prefill
                # sampled one token and has only one output placeholder.
                num_draft_per_req[req_offset + r] = 0
            req_offset += n
            padded_req_offset += chunk_padded_num_reqs
        spec_num_rejected = (
            torch.cat(num_rejected_chunks) if num_rejected_chunks else None
        )
        return (
            next_tokens_tpu_chunks,
            next_token_indices,
            spec_num_rejected,
            num_draft_per_req,
        )

    def _steady_decode_lookup(
        self,
        scheduler_output: "SchedulerOutput",
        start_index: int,
        num_reqs: int,
        num_scheduled_tokens_per_req: np.ndarray,
        use_max_model_len: bool,
        rpa_num_decode_reqs: int,
        num_windowed_reqs: int,
    ) -> tuple["steady_md.SteadyDecodeEntry | None", tuple | None, np.ndarray | None]:
        """VLLM_TPU_STEADY_DECODE_METADATA: (cached entry on a hit, this
        chunk's key, its per-request draft counts). The key is None for
        chunks the incremental path never handles (multi-chunk, prefill
        pieces, request churn, PCP / mrope / LoRA); those always rebuild."""
        cache = self._steady_decode_cache
        key = None
        num_draft = None
        if (
            not self.uses_mrope
            and self.lora_config is None
            and not self._pcp_enabled
            and steady_md.scheduler_output_is_quiet(scheduler_output)
        ):
            req_ids = tuple(
                self.input_batch.req_ids[start_index : start_index + num_reqs]
            )
            if self.speculative_config:
                spec = scheduler_output.scheduled_spec_decode_tokens
                num_draft = np.array(
                    [len(spec.get(r, ())) for r in req_ids], dtype=np.int32
                )
            key = steady_md.steady_decode_key(
                req_ids,
                num_scheduled_tokens_per_req,
                num_draft,
                start_index=start_index,
                batch_num_reqs=self.input_batch.num_reqs,
                use_max_model_len=use_max_model_len,
                target_num_reqs=(
                    self.num_reqs_max_model_len
                    if use_max_model_len
                    else self.num_reqs_most_model_len
                ),
                padded_num_reqs=_get_padded_num_reqs_with_upper_limit(
                    num_reqs, self.max_num_reqs
                ),
                rpa_num_decode_reqs=rpa_num_decode_reqs,
                num_windowed_reqs=num_windowed_reqs,
            )
        entry = cache.lookup(key)
        if host_phases.enabled() and (cache.hits + cache.misses) % 2000 == 0:
            logger.info(
                "STEADY_DECODE_METADATA: %d hits / %d misses, walk skips %d / %d",
                cache.hits,
                cache.misses,
                cache.walk_skips,
                cache.walks,
            )
        return entry, key, num_draft

    def _steady_walk_margin(self) -> int:
        """Exclusive bound on how far below the host's optimistic seq_lens
        the async spec path's on-device rejected-token subtract can move a
        request (it removes at most the previous step's drafts)."""
        if not self.speculative_config:
            return 0
        return int(self.speculative_config.num_speculative_tokens) + 1

    def _subtract_rejected(
        self, seq_lens: torch.Tensor, subtract_idx: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Async spec: the previous step's rejected-count correction of
        `seq_lens` and `self.position_ids`, for `_prepare_inputs`."""
        from vllm_torchtpu.runner.tpu_runner_async_output import (
            subtract_num_rejected_tokens,
        )

        assert self._pre_async_results is not None
        # The compiled program only for shapes warmup compiled (steady
        # decode); prefill/mixed steps keep the eager ops rather than
        # compiling mid-serve.
        num_rejected = self._pre_async_results.spec_decode_num_rejected_tokens
        compiled_shapes = self.__dict__.get("_subtract_compiled_shapes", ())
        subtract_shape = (
            num_rejected.shape[0],
            self.position_ids.shape[-1],
            seq_lens.shape[0],
        )
        if (
            envs.VLLM_TPU_SUBTRACT_REJECTED_PAD_ROWS
            and subtract_shape not in compiled_shapes
        ):
            # Prefill/mixed step: the (rows, token bucket) pair follows the
            # previous step's batch, and each new pair compiled the eager
            # correction mid-serve (45-95 ms on every rank). Padded rows
            # leave one shape per bucket, precompiled below.
            num_rejected = _pad_rejected_rows_compiled(num_rejected, self.max_num_reqs)
            subtract_shape = (num_rejected.shape[0], *subtract_shape[1:])
        if envs.VLLM_TPU_GLUE_FOLD:
            subtract = functools.partial(_glue_subtract, self)
        else:
            subtract = (
                _subtract_num_rejected_tokens_compiled
                if envs.VLLM_TPU_SUBTRACT_REJECTED_COMPILED
                and subtract_shape in compiled_shapes
                else subtract_num_rejected_tokens
            )
        return subtract(
            seq_lens,
            self.position_ids,
            num_rejected,
            *subtract_idx,
        )

    def _materialize_input_ids(self) -> torch.Tensor:
        """VLLM_TPU_PREP_LAZY_INPUT_IDS: this chunk's deferred input-ids
        upload, issued now.

        Exact: the same `.to()` of the same host slice; nothing writes
        `input_ids_cpu` between the deferral point in `_prepare_inputs` and
        the end of that call, where every unfolded step materializes it (only
        the chunk's own index_select / zero padding / layout repack write it,
        all before the deferral). A step that folds reads `self.input_ids`
        only on the scatter, which materializes it here first; the 1:1 slice
        takes its ids from the previous step's source and needs only the dtype
        (`input_ids_cpu`'s, which `.to(device)` keeps)."""
        if self.input_ids is None:
            self._ensure_input_ids_cpu()
            self.input_ids = self.input_ids_cpu[self._deferred_input_ids_slice].to(
                self.device, non_blocking=True
            )
        return self.input_ids

    def _reused_comb_views(
        self, chunk_comb_key: tuple
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """VLLM_TPU_MAMBA_RD_REUSE: the previous step's `[0:3]` / `[3:6]`
        views of the cached combined request distribution, when this step
        would reuse that same device copy (its key repeats).

        Exact: the key fixes all six values, so the host staging tensor
        already holds exactly what the skipped writes would store (every
        fast-substitution step either writes these values under this key or
        re-keys the cache), and the views are of the same unmutated device
        tensor with the same offsets the fresh slices would have."""
        views = self.__dict__.get("_cached_comb_views")
        if (
            views is None
            or getattr(self, "_cached_comb_key", None) != chunk_comb_key
            or views[0] is not getattr(self, "_cached_comb_dev", None)
        ):
            return None
        return views[1], views[2]

    def _prep_fold_precheck(
        self,
        start_index: int,
        num_reqs: int,
        end_index: int,
        num_scheduled_tokens_per_req: np.ndarray,
        padded_total_num_scheduled_tokens: int,
        layout_plan: Any,
        subst_memo: tuple | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """VLLM_TPU_PREFWD_PREP_FOLD, host side: whether this chunk can run its
        prep as the folded program (`_try_prep_fold` checks the rest), and if so
        its substitution indices (host only, so computed early). Folds only the
        one-chunk verify step that substitutes tokens from the previous step's
        source (the 1:1 slice or the scatter, `_try_prep_fold` picks); everything
        else keeps today's programs.

        `subst_memo` (VLLM_TPU_PREP_FOLD_PRECHECK_MEMO): `(steady entry, key)`
        under which the indices were last computed; see `_fold_subst_memo`."""
        adapter = self.model_adapter
        pre = self._pre_async_results
        if not (
            self.scheduler_config.async_scheduling
            and self.speculative_config is not None
            and pre is not None
            and pre.next_tokens_tpu is not None
            and pre.next_tokens_tpu.dim() == 1
            and start_index == 0
            and end_index == self.input_batch.num_reqs
            and getattr(self, "_dp_step_num_chunks", 1) in (None, 1)
            and not self._pcp_enabled
            and self._pp_wave is None
            and not self.supports_mm_inputs
            and not self.uses_mrope
            and self.lora_config is None
            and layout_plan.kind is SequenceLayoutKind.ALL
            and adapter is not None
            and getattr(adapter, "prep_fold_supported", lambda: False)()
        ):
            return None
        if subst_memo is None:
            cur, src = self._prepare_async_token_substitution_indices(
                start_index, num_reqs, num_scheduled_tokens_per_req
            )
        elif isinstance(subst_memo[0], dict):
            memo, key = subst_memo
            if memo.get("key") == key:
                cur, src = memo["val"]
            else:
                cur, src = self._prepare_async_token_substitution_indices(
                    start_index, num_reqs, num_scheduled_tokens_per_req
                )
                cur.setflags(write=False)
                src.setflags(write=False)
                memo["key"] = key
                memo["val"] = (cur, src)
        else:
            entry, key = subst_memo
            if entry.fold_subst_key == key:
                cur, src = entry.fold_subst
            else:
                cur, src = self._prepare_async_token_substitution_indices(
                    start_index, num_reqs, num_scheduled_tokens_per_req
                )
                # Shared with later steps: every reader only reads them.
                cur.setflags(write=False)
                src.setflags(write=False)
                entry.fold_subst_key = key
                entry.fold_subst = (cur, src)
        if len(cur) == 0:
            return None
        return cur, src

    def _fold_subst_memo(
        self, steady: Any, subtract_key: tuple | None, layout_plan: Any
    ) -> tuple | None:
        """VLLM_TPU_PREP_FOLD_PRECHECK_MEMO: `(entry, key)` for
        `_prep_fold_precheck`, or None to compute the indices as before.

        `_prepare_async_token_substitution_indices` is a function of the
        chunk's req_ids order and per-request token counts (in the steady
        entry's key, so fixed for the entry's lifetime), each request's row in
        the previous step's results (`subtract_key` holds `index_of.get(r)`
        for exactly those req_ids, and the padded token count), the stride
        (`1 + num_speculative_tokens`; the caller runs only with rejected
        counts present) and the layout plan's local index map (its token
        slice; plans that remap tokens are not memoized)."""
        if (
            steady is None
            or subtract_key is None
            or layout_plan._request_major_to_packed_token_indices is not None
        ):
            return None
        sl = layout_plan.token_slice
        return steady, (subtract_key, sl.start, sl.stop, sl.step)

    def _fold_subst_memo_nonsteady(
        self,
        start_index: int,
        num_reqs: int,
        num_scheduled_tokens_per_req: np.ndarray,
        seq_idx_bytes: bytes,
        layout_plan: Any,
    ) -> tuple[dict[str, Any], tuple] | None:
        """VLLM_TPU_PREP_FOLD_PRECHECK_MEMO fallback when steady decode metadata is off."""
        if (
            self._last_sequence_layout_plan is not layout_plan
            or getattr(layout_plan, "_request_major_to_packed_token_indices", None) is not None
        ):
            return None
        pre = self._pre_async_results
        stride = (
            1 + self.speculative_config.num_speculative_tokens
            if (
                self.speculative_config is not None
                and pre is not None
                and pre.spec_decode_num_rejected_tokens is not None
            )
            else 1
        )
        sl = layout_plan.token_slice
        req_ids = tuple(self.input_batch.req_ids[start_index : start_index + num_reqs])
        sched_bytes = np.asarray(num_scheduled_tokens_per_req[:num_reqs], dtype=np.int32).tobytes()
        key = (req_ids, sched_bytes, seq_idx_bytes, stride, sl.start, sl.stop, sl.step)
        memo = self.__dict__.setdefault("_fold_subst_memo_state", {})
        return memo, key

    def _try_prep_fold(
        self,
        seq_lens: torch.Tensor,
        subtract_idx: tuple[torch.Tensor, torch.Tensor],
        spec_decode_metadata: Any,
        query_start_loc: torch.Tensor,
        mamba_state_indices: torch.Tensor | None,
        start_index: int,
        num_reqs: int,
        subst_indices: tuple[np.ndarray, np.ndarray],
    ) -> torch.Tensor | None:
        """VLLM_TPU_PREFWD_PREP_FOLD: run the chunk's rejected-count correction,
        token substitution, verified-draft gather and model-adapter step inputs
        as one warmed program (`_prep_fold_impl`). Sets `self.position_ids`,
        stashes the rest in `self._prep_fold_out` for execute_model and the
        adapter, and returns the corrected seq_lens; None (nothing run) if the
        step does not qualify or its shapes were not warmed."""
        num_tokens = self.position_ids.shape[-1]
        md = spec_decode_metadata
        if (
            md is None
            or md.final_logits_indices.shape[0] != num_tokens
            or md.target_logits_indices.shape[0] != num_tokens
        ):
            return None
        assert self._pre_async_results is not None
        assert self._pre_async_results.spec_decode_num_rejected_tokens is not None
        src = self._pre_async_results.next_tokens_tpu
        cur, pre = subst_indices
        identity = (
            _l6_sp._identity_arange(num_tokens)
            if _l6_sp.sp_on(self)
            else np.arange(num_tokens, dtype=np.int32)
        )
        if (
            np.array_equal(cur, identity)
            and np.array_equal(pre, identity)
            and src.numel() >= num_tokens
        ):
            # The 1:1 slice of the previous step's source.
            subst_args = ()
        else:
            # The scatter, on fast substitution's padded num_tokens-long indices
            # (the same cached uploads the unfolded path would use).
            input_ids = self.input_ids
            if input_ids is None:  # VLLM_TPU_PREP_LAZY_INPUT_IDS
                input_ids = self._materialize_input_ids()
            subst_args = (
                input_ids,
                *self._cached_substitution_indices(num_tokens, cur, pre),
            )
        adapter_args, static = self.model_adapter.prep_fold_args(
            start_index, num_reqs, query_start_loc, mamba_state_indices
        )
        args = (
            seq_lens,
            self.position_ids,
            self._pre_async_results.spec_decode_num_rejected_tokens,
            *subtract_idx,
            src,
            md.final_logits_indices,
            md.target_logits_indices,
            *adapter_args,
            *subst_args,
        )
        # A deferred upload has its host source's dtype (VLLM_TPU_PREP_LAZY_INPUT_IDS).
        ids_dtype = (
            self.input_ids_cpu if self.input_ids is None else self.input_ids
        ).dtype
        static = dict(num_tokens=num_tokens, ids_dtype=ids_dtype, **static)
        # The full key walks every operand (~20 us of host time per step); the
        # operands' shapes vary only with these, so remember each verdict.
        fast = (
            num_tokens,
            tuple(args[0].shape),  # seq_lens slots: the adapter operands follow it
            tuple(args[2].shape),
            tuple(src.shape),
            src.dtype,
            len(subst_args),
            len(args),
            tuple(sorted(static.items())),
        )
        # Only hits are remembered (a miss recomputes the full key, so keys
        # warmed later are picked up).
        memo = self.__dict__.setdefault("_prep_fold_memo", set())
        if fast not in memo:
            key = _prep_fold_key(args, static)
            if key in self.__dict__.get("_prep_fold_keys", ()):
                memo.add(fast)
            else:
                missed = self.__dict__.setdefault("_prep_fold_missed", set())
                if key not in missed:
                    missed.add(key)
                    logger.info(
                        "PREFWD_PREP_FOLD: key %s not warmed, unfolded path", key
                    )
                return None
        if envs.VLLM_TPU_PREFWD_PREP_FOLD == 2:
            logger.info_once(
                "PREFWD_PREP_FOLD=2: the spec-tail/draft-cat fold is not "
                "implemented; folding level 1 only"
            )
        fold = (
            _direct(_prep_fold_compiled, "prep_fold")
            if envs.VLLM_TPU_FOLD_DIRECT_EXEC
            else _prep_fold_compiled
        )
        out = fold(*args, **static)
        if envs.VLLM_TPU_PREFWD_PREP_FOLD_CHECK not in ("", "0"):
            self._prep_fold_check(args, static, out)
        seq_lens, self.position_ids, ids, drafts, *prepped = out
        self._prep_fold_out = dict(
            ids=ids,
            drafts=drafts,
            prepped=tuple(prepped),
            row_start=start_index,
            num_requests=num_reqs,
        )
        return seq_lens

    def _note_prep_fold(self, outcome: str) -> None:
        """VLLM_TPU_PREFWD_PREP_FOLD self-check: count one correction step's
        outcome ("folded", "precheck" or "unwarmed") and log the totals on TP
        rank 0 at PREP_FOLD_LOG_FIRST steps and every PREP_FOLD_LOG_EVERY."""
        counts = self.__dict__.setdefault("_prep_fold_counts", {})
        counts[outcome] = counts.get(outcome, 0) + 1
        m = sum(counts.values())
        if (
            m == PREP_FOLD_LOG_FIRST
            or (m > PREP_FOLD_LOG_FIRST and m % PREP_FOLD_LOG_EVERY == 0)
        ) and _prep_fold_rank0():
            logger.info(prep_fold_recorded_line(counts))

    def _prep_fold_check(self, args, static, out) -> None:
        """VLLM_TPU_PREFWD_PREP_FOLD_CHECK: compare the folded outputs with the
        unfolded ops run eagerly on the same inputs (`fault`: on seq_lens - 1).
        Counts stay on device; one host read every 500 checks logs them."""
        ref = _prep_fold_reference(
            *args, fault=envs.VLLM_TPU_PREFWD_PREP_FOLD_CHECK == "fault", **static
        )
        got_leaves = [*out[:-1], *out[-1]]
        ref_leaves = [*ref[:-1], *ref[-1]]
        bad = sum(
            (g != r).sum().to(torch.int64) for g, r in zip(got_leaves, ref_leaves)
        )
        if getattr(self, "_prep_fold_bad", None) is None:
            self._prep_fold_bad = torch.zeros((), dtype=torch.int64, device=bad.device)
            self._prep_fold_checks = 0
        self._prep_fold_bad += bad
        self._prep_fold_checks += 1
        if self._prep_fold_checks % 500 == 1:
            logger.info(
                "PREFWD_PREP_FOLD check: %d mismatches in %d checked steps",
                int(self._prep_fold_bad.item()),
                self._prep_fold_checks,
            )

    def _prepare_inputs(
        self,
        scheduler_output: "SchedulerOutput",
        start_index: int,
        num_decode_reqs: int,
        num_windowed_reqs: int | None = None,
    ):
        if num_windowed_reqs is None:
            num_windowed_reqs = num_decode_reqs
        assert self.reorder_batch_threshold is not None
        rpa_num_decode_reqs = (
            num_windowed_reqs if self.reorder_batch_threshold > 1 else num_decode_reqs
        )
        assert scheduler_output.total_num_scheduled_tokens > 0
        num_reqs = self.input_batch.num_reqs
        assert num_reqs > 0
        assert start_index < num_reqs
        self._wait_input_staging_fence()
        self._deferred_input_ids_fill = None

        # Get the number of scheduled tokens for each request.
        sp_on = _l6_sp.sp_on(self)
        sp_sched_attempt = (
            _l6_sp.sched_try(
                self, scheduler_output, start_index, num_reqs, rpa_num_decode_reqs
            )
            if sp_on
            else None
        )
        sp_fast_sched = (
            sp_sched_attempt is not None and sp_sched_attempt[0] == "fast"
        )
        if sp_fast_sched:
            _sp_sched_c = sp_sched_attempt[1]
            use_max_model_len = _sp_sched_c.use_max
            num_scheduled_tokens_per_req = _sp_sched_c.nsched_np
            max_num_scheduled_tokens_all_reqs = _sp_sched_c.max_nsched
            total_num_scheduled_tokens = _sp_sched_c.total_toks
            end_index = _sp_sched_c.end_index
            num_reqs = len(num_scheduled_tokens_per_req)
        else:
            ib_num_reqs = num_reqs
            # Get the number of scheduled tokens for each request.
            use_max_model_len = self.most_model_len is None
            num_scheduled_tokens_per_req = []
            max_num_scheduled_tokens_all_reqs = 0
            end_index = start_index

            # Use either most_model_len or max_model_len depending on request size.
            for i in range(start_index, num_reqs):
                req_id = self.input_batch.req_ids[i]
                assert req_id is not None
                num_tokens = scheduler_output.num_scheduled_tokens[req_id]
                if (
                    not use_max_model_len
                    and self.most_model_len is not None
                    and num_tokens > self.most_model_len
                ):
                    use_max_model_len = True
                num_scheduled_tokens_per_req.append(num_tokens)
            if use_max_model_len:
                if len(num_scheduled_tokens_per_req) > self.num_reqs_max_model_len:
                    num_scheduled_tokens_per_req = num_scheduled_tokens_per_req[
                        : self.num_reqs_max_model_len
                    ]
                    end_index = start_index + self.num_reqs_max_model_len
                else:
                    end_index = num_reqs
            else:
                assert self.num_reqs_most_model_len is not None
                if len(num_scheduled_tokens_per_req) > self.num_reqs_most_model_len:
                    num_scheduled_tokens_per_req = num_scheduled_tokens_per_req[
                        : self.num_reqs_most_model_len
                    ]
                    end_index = start_index + self.num_reqs_most_model_len
                else:
                    end_index = num_reqs
            max_num_scheduled_tokens_all_reqs = max(num_scheduled_tokens_per_req)
            num_scheduled_tokens_per_req = np.array(
                num_scheduled_tokens_per_req, dtype=np.int32
            )
            total_num_scheduled_tokens = sum(num_scheduled_tokens_per_req)
            assert max_num_scheduled_tokens_all_reqs > 0

            num_reqs = len(num_scheduled_tokens_per_req)
            if sp_on:
                _l6_sp.sched_record(
                    self,
                    scheduler_output,
                    start_index,
                    ib_num_reqs,
                    rpa_num_decode_reqs,
                    end_index,
                    use_max_model_len,
                    num_scheduled_tokens_per_req,
                    max_num_scheduled_tokens_all_reqs,
                    total_num_scheduled_tokens,
                    attempt=sp_sched_attempt,
                )

        # VLLM_TPU_STEADY_DECODE_METADATA: None on every step it does not
        # recognize as a repeat of the previous one (full rebuild).
        steady = steady_key = steady_num_draft = None
        if envs.VLLM_TPU_STEADY_DECODE_METADATA:
            steady, steady_key, steady_num_draft = self._steady_decode_lookup(
                scheduler_output,
                start_index,
                num_reqs,
                num_scheduled_tokens_per_req,
                use_max_model_len,
                rpa_num_decode_reqs,
                num_windowed_reqs,
            )
        if hostdiet.MARKS:
            host_phases.mark("php_sched")

        sequence_layout_planner = _get_sequence_layout_planner_for_runner(self)
        sequence_layout_planner.reserve_host_token_capacity(
            self, int(total_num_scheduled_tokens)
        )

        if self.uses_mrope:
            self._calc_mrope_positions(scheduler_output)

        # When ping-pong + lazy input_ids + prep_fold are active (non-PCP,
        # HBM PLE), steady-state async decode sources input_ids and draft ids
        # on device and never reads input_ids_cpu; defer the host gather until
        # an actual consumer calls _ensure_input_ids_cpu().
        defer_input_ids_fill = bool(
            envs.VLLM_TPU_PREP_PINGPONG
            and envs.VLLM_TPU_PREP_LAZY_INPUT_IDS
            and envs.VLLM_TPU_PREFWD_PREP_FOLD
            and self.scheduler_config.async_scheduling
            and not self._pcp_enabled
            and getattr(self.model_adapter, "_host_ple", None) is None
        )

        l6pt = _l6_ptrims.begin(self) if _l6_ab.ACTIVE else None
        if _l6_ab.ACTIVE and start_index == 0 and num_reqs == self.input_batch.num_reqs:
            self._l6_step_nsched = num_scheduled_tokens_per_req
        else:
            self._l6_step_nsched = None

        # Fast path for decode-only: all requests have exactly 1 token.
        if max_num_scheduled_tokens_all_reqs == 1:
            # Pure decode: each request schedules exactly 1 token.
            # req_indices = [0, 1, ..., num_reqs-1]
            req_indices = self.arange_np[start_index : start_index + num_reqs]
            # positions = num_computed_tokens for each request
            positions_np = self.positions_np[:num_reqs]
            np.copyto(
                positions_np,
                self.input_batch.num_computed_tokens_cpu[
                    start_index : start_index + num_reqs
                ],
            )
            if defer_input_ids_fill:
                self._deferred_input_ids_fill = (
                    req_indices,
                    int(num_reqs),
                    int(num_reqs),
                )
            else:
                # token_indices = positions + req_index * max_model_len
                token_indices = (
                    positions_np
                    + req_indices * self.input_batch.token_ids_cpu.shape[1]
                )
                torch.index_select(
                    self.input_batch.token_ids_cpu_tensor.flatten(),
                    0,
                    torch.from_numpy(token_indices),
                    out=self.input_ids_cpu[:num_reqs],
                )
        elif l6pt is not None:
            req_indices = _l6_ptrims.tokens(
                self,
                l6pt,
                start_index,
                num_reqs,
                num_scheduled_tokens_per_req,
                int(total_num_scheduled_tokens),
                defer_input_ids_fill=defer_input_ids_fill,
            )
            arange = None
            if defer_input_ids_fill:
                self._deferred_input_ids_fill = (
                    req_indices,
                    int(total_num_scheduled_tokens),
                    int(total_num_scheduled_tokens),
                )
        else:
            # General path: mixed prefill + decode.
            if steady is not None and steady.req_indices is not None:
                # Same per-request token counts as the previous step.
                req_indices, arange = steady.req_indices, steady.arange
            else:
                # Get request indices.
                req_indices = np.repeat(
                    self.arange_np[start_index : start_index + num_reqs],
                    num_scheduled_tokens_per_req,
                )

                # Get batched arange.
                # E.g., [2, 5, 3] -> [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
                if (
                    hostdiet.REQVEC
                    and num_reqs >= hostdiet.REQVEC_MIN_REQS
                    and hostdiet.on("reqvec")
                ):
                    # Host-cycle diet HD-1 REQVEC: same int64 array without the
                    # per-request slice list.
                    hostdiet.count("reqvec_arange")
                    n64 = num_scheduled_tokens_per_req.astype(np.int64)
                    arange = np.arange(int(n64.sum()), dtype=self.arange_np.dtype) - np.repeat(
                        np.cumsum(n64) - n64, n64
                    ).astype(self.arange_np.dtype)
                else:
                    arange = np.concatenate(
                        [self.arange_np[:n] for n in num_scheduled_tokens_per_req]
                    )

            # Get positions.
            positions_np = self.positions_np[:total_num_scheduled_tokens]
            np.add(
                self.input_batch.num_computed_tokens_cpu[req_indices],
                arange,
                out=positions_np,
            )

            if defer_input_ids_fill:
                self._deferred_input_ids_fill = (
                    req_indices,
                    int(total_num_scheduled_tokens),
                    int(total_num_scheduled_tokens),
                )
            else:
                # Get token indices.
                token_indices = (
                    positions_np
                    + req_indices * self.input_batch.token_ids_cpu.shape[1]
                )

                torch.index_select(
                    self.input_batch.token_ids_cpu_tensor.flatten(),
                    0,
                    torch.from_numpy(token_indices),
                    out=self.input_ids_cpu[:total_num_scheduled_tokens],
                )

        # Prepare the attention metadata.
        if steady is None:
            if sp_fast_sched:
                _l6_sp.sched_apply_qsl(self, sp_sched_attempt[1])
            else:
                self.query_start_loc_np[0] = 0
                np.cumsum(
                    num_scheduled_tokens_per_req,
                    out=self.query_start_loc_np[1 : num_reqs + 1],
                )
                # Keep padded entries equal to the last valid location so padded
                # requests have zero length instead of a negative q_len.
                self.query_start_loc_np[num_reqs + 1 :] = self.query_start_loc_np[num_reqs]
        # else: only this method writes the buffer, and the previous call (the
        # cached step, same token counts) left exactly these values in it.
        steady_hit = steady is not None
        if steady is None and steady_key is not None:
            # Seed the next step's cache with this step's count-only arrays.
            steady = self._steady_decode_cache.seed(
                steady_key,
                req_indices=(
                    req_indices if max_num_scheduled_tokens_all_reqs > 1 else None
                ),
                arange=arange if max_num_scheduled_tokens_all_reqs > 1 else None,
                num_draft=steady_num_draft,
            )

        fill_step_seq_lens(
            self.seq_lens_np,
            self.input_batch.num_computed_tokens_cpu[start_index : start_index + num_reqs],
            num_scheduled_tokens_per_req,
            zero_padded=envs.VLLM_TPU_ZERO_PADDED_SEQ_LENS,
        )
        if not sp_fast_sched:
            self._check_attention_schedule(
                num_reqs,
                num_scheduled_tokens_per_req,
                max(0, min(rpa_num_decode_reqs - start_index, num_reqs)),
                use_max_model_len,
            )

        request_major_input_ids_cpu: torch.Tensor | None = None
        if self._pcp_enabled and self._mtp_enabled:
            # prepare_real() may repack input_ids_cpu in place. Preserve only
            # the real request-major prefix before crossing that boundary.
            request_major_input_ids_cpu = self.input_ids_cpu.narrow(
                0, 0, int(total_num_scheduled_tokens)
            ).clone()

        if use_max_model_len:
            target_num_reqs = self.num_reqs_max_model_len
        else:
            assert self.num_reqs_most_model_len is not None
            target_num_reqs = self.num_reqs_most_model_len
        padded_num_reqs = _get_padded_num_reqs_with_upper_limit(
            num_reqs, self.max_num_reqs
        )

        layout_plan = sequence_layout_planner.prepare_real(
            runner=self,
            scheduler_output=scheduler_output,
            start_index=start_index,
            num_reqs=num_reqs,
            num_scheduled_tokens_per_req=num_scheduled_tokens_per_req,
            total_num_scheduled_tokens=int(total_num_scheduled_tokens),
            use_max_model_len=use_max_model_len,
            target_num_reqs=target_num_reqs,
            padded_num_reqs=padded_num_reqs,
        )
        self._last_sequence_layout_plan = layout_plan
        padded_total_num_scheduled_tokens = layout_plan.global_padded_num_tokens
        if hostdiet.MARKS:
            host_phases.mark("php_layout")
        request_major_input_ids = None
        if self._pcp_enabled and self._mtp_enabled:
            assert request_major_input_ids_cpu is not None
            request_major_input_ids_cpu_padded = torch.zeros(
                layout_plan.global_padded_num_tokens,
                dtype=request_major_input_ids_cpu.dtype,
            )
            request_major_input_ids_cpu_padded.narrow(
                0, 0, layout_plan.global_num_tokens
            ).copy_(request_major_input_ids_cpu)
            request_major_input_ids = stage_h2d_upload(
                self, request_major_input_ids_cpu_padded
            )
        local_total_num_scheduled_tokens = layout_plan.local_num_tokens
        local_padded_total_num_scheduled_tokens = layout_plan.local_padded_num_tokens
        local_token_slice = layout_plan.token_slice
        if layout_plan.kind is SequenceLayoutKind.ALL:
            if self._deferred_input_ids_fill is not None:
                self._deferred_input_ids_fill = (
                    self._deferred_input_ids_fill[0],
                    self._deferred_input_ids_fill[1],
                    int(padded_total_num_scheduled_tokens),
                )
            else:
                # Zero out to avoid spurious values from prev iteration.
                self.input_ids_cpu[
                    total_num_scheduled_tokens:padded_total_num_scheduled_tokens
                ] = 0
        else:
            self._ensure_input_ids_cpu()
        # VLLM_TPU_PREP_LAZY_INPUT_IDS: a step that may fold uploads its input
        # ids only if something reads them (`_materialize_input_ids`).
        defer_input_ids = bool(
            envs.VLLM_TPU_PREP_LAZY_INPUT_IDS
            and envs.VLLM_TPU_PREFWD_PREP_FOLD
            and layout_plan.kind is SequenceLayoutKind.ALL
            and not self._pcp_enabled
        )
        if defer_input_ids:
            self.input_ids = None
            self._deferred_input_ids_slice = local_token_slice
        else:
            self._ensure_input_ids_cpu()
            self.input_ids = self.input_ids_cpu[local_token_slice].to(
                self.device, non_blocking=True
            )
        if self.uses_mrope:
            if layout_plan.kind is SequenceLayoutKind.ALL:
                self.mrope_positions.cpu[
                    :, total_num_scheduled_tokens:padded_total_num_scheduled_tokens
                ] = 0
            self.position_ids = self.mrope_positions.cpu[:, local_token_slice].to(
                self.device, non_blocking=True
            )
        else:
            self.position_ids = self.positions_cpu[local_token_slice].to(
                self.device, non_blocking=True
            )
        if use_max_model_len:
            seq_lens = self.seq_lens_cpu[: self.num_reqs_max_model_len].to(
                self.device, non_blocking=True
            )
            target_num_reqs = self.num_reqs_max_model_len
        else:
            assert self.num_reqs_most_model_len is not None
            seq_lens = self.seq_lens_cpu[: self.num_reqs_most_model_len].to(
                self.device, non_blocking=True
            )
            target_num_reqs = self.num_reqs_most_model_len
        if hostdiet.MARKS:
            host_phases.mark("php_h2d")

        # VLLM_TPU_PREFWD_PREP_FOLD: the substitution indices computed early
        # and the deferred correction's indices, when the step may fold.
        fold_level = envs.VLLM_TPU_PREFWD_PREP_FOLD
        prep_fold_subst = prep_fold_subtract = None
        if fold_level:
            self._prep_fold_out = None

        # Async spec: seq_lens/positions were advanced optimistically (every
        # draft from the previous step assumed accepted). Subtract the real
        # per-request rejected count on-device, keyed by req position.
        # req_id_to_index_copy is empty for zero-token results that
        # _flush_disjoint_async_results() keeps until sample_tokens() waits on
        # their copy. Nothing maps then, and under PCP the full-size index arrays
        # below would not match this rank's shard of position_ids.
        if (
            self.scheduler_config.async_scheduling
            and self.speculative_config
            and self._pre_async_results is not None
            and self._pre_async_results.spec_decode_num_rejected_tokens is not None
            and self._pre_async_results.req_id_to_index_copy
        ):
            subtract_idx = None
            subtract_key = None
            if steady is not None:
                # The indices depend only on the token counts (in the key) and
                # on where these requests sat in the previous step's results.
                index_of = self._pre_async_results.req_id_to_index_copy
                subtract_key = (
                    padded_total_num_scheduled_tokens,
                    tuple(index_of.get(r) for r in steady.key[0]),
                )
                if steady_hit and steady.subtract_key == subtract_key:
                    subtract_idx = steady.subtract_idx
            rej_attempt = None
            if subtract_idx is None and sp_on:
                rej_attempt = _l6_sp.rej_try(
                    self,
                    start_index,
                    num_reqs,
                    target_num_reqs,
                    padded_total_num_scheduled_tokens,
                    num_scheduled_tokens_per_req,
                )
                if rej_attempt is not None and rej_attempt[0] == "fast":
                    subtract_idx = rej_attempt[1].subtract_idx
                    seq_idx_bytes = rej_attempt[1].seq_idx_bytes
            else:
                seq_idx_bytes = None
            if subtract_idx is None:
                seq_idx_np = np.full(target_num_reqs, -1, dtype=np.int32)
                pos_idx_np = np.full(
                    padded_total_num_scheduled_tokens, -1, dtype=np.int32
                )
                acc = 0
                if (
                    hostdiet.REQVEC
                    and hostdiet.on("reqvec")
                    and self._hd_rejected_index(
                        seq_idx_np,
                        pos_idx_np,
                        start_index,
                        num_reqs,
                        num_scheduled_tokens_per_req,
                    )
                ):
                    # Host-cycle diet HD-1 REQVEC: both arrays filled as the loop would.
                    num_reqs_loop = 0
                else:
                    num_reqs_loop = num_reqs
                for i in range(num_reqs_loop):
                    req_id = self.input_batch.req_ids[start_index + i]
                    n_sched = int(num_scheduled_tokens_per_req[i])
                    pos = self._pre_async_results.req_id_to_index_copy.get(req_id)
                    if pos is not None:
                        seq_idx_np[i] = pos
                        pos_idx_np[acc : acc + n_sched] = pos
                    acc += n_sched
                subtract_idx = (
                    self._upload_unless_unchanged(
                        "rejected_seq_idx", torch.from_numpy(seq_idx_np)
                    ),
                    self._upload_unless_unchanged(
                        "rejected_pos_idx", torch.from_numpy(pos_idx_np)
                    ),
                )
                seq_idx_bytes = seq_idx_np[:num_reqs].tobytes()
                if sp_on:
                    _l6_sp.rej_record(
                        self,
                        start_index,
                        num_reqs,
                        target_num_reqs,
                        padded_total_num_scheduled_tokens,
                        num_scheduled_tokens_per_req,
                        seq_idx_np,
                        pos_idx_np,
                        subtract_idx,
                        seq_idx_bytes=seq_idx_bytes,
                        attempt=rej_attempt,
                    )
                if steady is not None:
                    steady.subtract_key = subtract_key
                    steady.subtract_idx = subtract_idx
            if fold_level:
                subst_memo = (
                    self._fold_subst_memo(steady, subtract_key, layout_plan)
                    if envs.VLLM_TPU_PREP_FOLD_PRECHECK_MEMO and steady is not None
                    else self._fold_subst_memo_nonsteady(
                        start_index,
                        num_reqs,
                        num_scheduled_tokens_per_req,
                        seq_idx_bytes,
                        layout_plan,
                    )
                    if envs.VLLM_TPU_PREP_FOLD_PRECHECK_MEMO and seq_idx_bytes is not None
                    else None
                )
                prep_fold_subst = self._prep_fold_precheck(
                    start_index,
                    num_reqs,
                    end_index,
                    num_scheduled_tokens_per_req,
                    padded_total_num_scheduled_tokens,
                    layout_plan,
                    subst_memo=subst_memo,
                )
            if prep_fold_subst is not None:
                prep_fold_subtract = subtract_idx
            else:
                if fold_level:
                    self._note_prep_fold("precheck")
                seq_lens, self.position_ids = self._subtract_rejected(
                    seq_lens, subtract_idx
                )

        if hostdiet.MARKS:
            host_phases.mark("php_reject")
        # For decode-only case, cache constant device tensors to skip H2D.
        # query_start_loc, logits_indices, and request_distribution don't
        # change between decode steps for a given (num_reqs, padded_num_reqs).
        is_decode_only = max_num_scheduled_tokens_all_reqs == 1
        decode_cache_key = (
            num_reqs,
            padded_num_reqs,
            use_max_model_len,
            layout_plan.descriptor.cache_key,
        )

        # Speculative decoding metadata.
        spec_decode_metadata = None
        if self.speculative_config:
            if steady_num_draft is not None:
                # Built (identically) for the steady-decode key.
                num_draft_tokens = steady_num_draft
            else:
                num_draft_tokens = np.array(
                    [
                        len(
                            scheduler_output.scheduled_spec_decode_tokens.get(
                                req_id, ()
                            )
                        )
                        for req_id in self.input_batch.req_ids[
                            start_index : start_index + num_reqs
                        ]
                    ],
                    dtype=np.int32,
                )
            if num_draft_tokens.any():
                spec_decode_metadata = (
                    self.spec_decode_manager.get_spec_decode_metadata(
                        num_draft_tokens,
                        self.query_start_loc_np[1 : num_reqs + 1],
                        padded_num_reqs,
                        # Async: execute_model re-sources the drafts from the
                        # device and uploads the host copy only as a fallback.
                        defer_draft_token_ids=bool(
                            self.scheduler_config.async_scheduling
                        ),
                    )
                )

        if hostdiet.MARKS:
            host_phases.mark("php_spec")
        # Default decode layouts keep logits_indices stable for a fixed
        # (num_reqs, padded_num_reqs) bucket. PCP streaming layouts provide
        # explicit rank-major logits indices that can change as q_start crosses
        # an interleave/rank boundary, so they must not reuse a stale cached
        # logits_indices tensor.
        can_cache_decode_metadata = (
            is_decode_only
            and spec_decode_metadata is None
            and layout_plan.logits_indices_cpu is None
        )

        if (
            can_cache_decode_metadata
            and decode_cache_key == self._decode_device_cache_key
        ):
            # Reuse cached device tensors — skip 3 H2D copies.
            query_start_loc = self._cached_query_start_loc
            logits_indices = self._cached_logits_indices
            # None with mamba read offsets: the combined upload below sets it.
            request_distribution = self._cached_request_distribution
            assert query_start_loc is not None
            assert logits_indices is not None
        else:
            # Compute and copy to device (first call or shape changed). Spec
            # steps miss the decode cache above but usually repeat the same
            # query_start_loc, so reuse the last upload while it matches.
            steady_layout = (
                (layout_plan.descriptor.cache_key, padded_total_num_scheduled_tokens)
                if steady is not None
                else None
            )
            if (
                steady_hit
                and steady.query_start_loc is not None
                and steady.layout_key == steady_layout
            ):
                # Same counts and buffer contents as the cached upload.
                query_start_loc = steady.query_start_loc
            else:
                if use_max_model_len:
                    qsl_host = self.query_start_loc_cpu[
                        : self.num_reqs_max_model_len + 1
                    ]
                else:
                    assert self.num_reqs_most_model_len is not None
                    qsl_host = self.query_start_loc_cpu[
                        : self.num_reqs_most_model_len + 1
                    ]
                query_start_loc = self._upload_unless_unchanged(
                    "query_start_loc", qsl_host
                )
                if steady is not None:
                    steady.layout_key = steady_layout
                    steady.query_start_loc = query_start_loc

            if spec_decode_metadata is not None:
                logits_indices = spec_decode_metadata.final_logits_indices
            elif layout_plan.logits_indices_cpu is not None:
                logits_indices = stage_h2d_upload(
                    self, layout_plan.logits_indices_cpu.contiguous()
                )
            else:
                # Indices at which we sample (positions of last token in the
                # sequence). Padded to avoid recompiling when `num_reqs` varies.
                logits_indices = stage_h2d_upload(
                    self, self.query_start_loc_cpu[1 : padded_num_reqs + 1] - 1
                )

            # For the V3 kernel, request_distribution is
            # [decode_end, prefill_end, mixed_end]. We put decode requests first,
            # no dedicated prefill-only bucket, and all remaining requests in
            # mixed mode.
            chunk_num_decode = max(0, min(rpa_num_decode_reqs - start_index, num_reqs))
            if self.mamba_slot_read_offsets is None:
                self._request_distribution_cpu[0] = chunk_num_decode
                self._request_distribution_cpu[1] = chunk_num_decode
                self._request_distribution_cpu[2] = num_reqs
                request_distribution = self._request_distribution_cpu.to(
                    self.device, non_blocking=True
                )
            else:
                # Replaced below by a view of the combined RPA + GDN upload;
                # uploading it here as well would be thrown away.
                request_distribution = None

            if can_cache_decode_metadata:
                # Cache for future decode steps.
                self._decode_device_cache_key = decode_cache_key
                self._cached_query_start_loc = query_start_loc
                self._cached_logits_indices = logits_indices
                self._cached_request_distribution = request_distribution

        # Compact-mamba: per-request recurrent-slot ids for this chunk. Only
        # built for hybrid models (slot pool initialized in
        # initialize_kv_cache); None otherwise so non-mamba models are
        # unaffected.
        if hostdiet.MARKS:
            host_phases.mark("php_qsl")
        mamba_state_indices = (
            self._build_mamba_state_indices(start_index, num_reqs, target_num_reqs)
            if self._has_mamba_state
            else None
        )
        if hostdiet.MARKS:
            host_phases.mark("php_mamba_idx")

        # Spec decode with mamba layers: the GDN kernel's windowed segment
        # covers 1-token decodes AND speculative verify windows (the batch is
        # ordered [decode][verify][prefill/mixed] by _reorder_batch_for_rpa),
        # while RPA includes verify only when its decode tile supports it.
        mamba_request_distribution = None
        if self.mamba_slot_read_offsets is not None:
            chunk_num_windowed = max(0, min(num_windowed_reqs - start_index, num_reqs))
            chunk_num_decode = max(0, min(rpa_num_decode_reqs - start_index, num_reqs))
            # One H2D copy, two views (see the staging tensor's comment for
            # why these must not be independent device tensors). Overrides
            # the RPA tensor built above so both fields always come from the
            # same base tensor, matching the traced graph structure.
            fast_subst = getattr(self, "_fast_token_substitution", False)
            rd_reuse = fast_subst and envs.VLLM_TPU_MAMBA_RD_REUSE
            chunk_comb_key = (chunk_num_decode, chunk_num_windowed, num_reqs)
            reused = self._reused_comb_views(chunk_comb_key) if rd_reuse else None
            if reused is not None:
                request_distribution, mamba_request_distribution = reused
            else:
                combined = self._combined_request_distribution_cpu
                if l6pt is not None:
                    _l6_ptrims.comb(
                        self,
                        l6pt,
                        combined,
                        chunk_num_decode,
                        chunk_num_windowed,
                        num_reqs,
                    )
                else:
                    combined[0] = chunk_num_decode
                    combined[1] = chunk_num_decode
                    combined[2] = num_reqs
                    combined[3] = chunk_num_windowed
                    combined[4] = chunk_num_windowed
                    combined[5] = num_reqs
                if fast_subst:
                    if (
                        not hasattr(self, "_cached_comb_dev")
                        or getattr(self, "_cached_comb_key", None) != chunk_comb_key
                    ):
                        self._cached_comb_dev = combined.to(
                            self.device, non_blocking=True
                        )
                        self._cached_comb_key = chunk_comb_key
                    combined_device = self._cached_comb_dev
                else:
                    combined_device = combined.to(self.device, non_blocking=True)
                request_distribution = combined_device[0:3]
                mamba_request_distribution = combined_device[3:6]
                if rd_reuse:
                    self._cached_comb_views = (
                        combined_device,
                        request_distribution,
                        mamba_request_distribution,
                    )
        assert request_distribution is not None

        if prep_fold_subtract is not None:
            folded_seq_lens = self._try_prep_fold(
                seq_lens,
                prep_fold_subtract,
                spec_decode_metadata,
                query_start_loc,
                mamba_state_indices,
                start_index,
                num_reqs,
                prep_fold_subst,
            )
            self._note_prep_fold(
                "folded" if folded_seq_lens is not None else "unwarmed"
            )
            if folded_seq_lens is not None:
                seq_lens = folded_seq_lens
            else:
                seq_lens, self.position_ids = self._subtract_rejected(
                    seq_lens, prep_fold_subtract
                )

        if defer_input_ids and self.input_ids is None and self._prep_fold_out is None:
            # Not folded: execute_model substitutes into self.input_ids.
            self._materialize_input_ids()
        host_phases.mark("prep_host_and_uploads")
        self._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
            num_reqs=num_reqs,
            start_index=start_index,
            use_max_model_len=use_max_model_len,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
            mamba_state_indices=mamba_state_indices,
            mamba_slot_read_offsets=self.mamba_slot_read_offsets,
            mamba_ckpt_window=self._mamba_ckpt_window,
            mamba_request_distribution=mamba_request_distribution,
            mamba_prefill_ckpt=self._mamba_prefill_ckpt(
                start_index, num_reqs, num_scheduled_tokens_per_req, target_num_reqs
            ),
            # Unified pool + spec decode: the mamba group builders append
            # their per-request state block ids here for the post-sampling
            # read-offset scatter.
            unified_mamba_state_indices=(
                []
                if self._unified_kv_layout and self.mamba_slot_read_offsets is not None
                else None
            ),
            sequence_layout_descriptor=layout_plan.descriptor,
            steady_walk_bounds=(
                steady_md.walk_seq_bounds(
                    self.seq_lens_np,
                    num_reqs,
                    target_num_reqs,
                    self._steady_walk_margin(),
                )
                if steady is not None
                else None
            ),
            steady_hit=steady_hit,
        )
        if (
            _l6_ab.ACTIVE
            and _l6_steady.on(self)
            and start_index == 0
            and num_reqs == self.input_batch.num_reqs
        ):
            _l6_steady.attach_seq_lens_bound(
                self,
                self._attn_metadata_builder_ctx,
                start_index,
                num_reqs,
                num_scheduled_tokens_per_req,
            )
        slot_mappings = self.empty_slot_mappings
        per_layer_attn_metadata, _unused_spec_decode_common_attn_metadata = (
            self._build_attention_metadata(
                num_tokens=local_total_num_scheduled_tokens,
                num_reqs=target_num_reqs,
                max_query_len=max_num_scheduled_tokens_all_reqs,
                num_tokens_padded=local_padded_total_num_scheduled_tokens,
                num_reqs_padded=target_num_reqs,
                slot_mappings=slot_mappings,
            )
        )

        host_phases.mark("prep_attention_metadata")
        if self.lora_config is not None:
            # We need to respect padding when activating LoRA adapters
            padded_num_scheduled_tokens_per_req = np.copy(
                num_scheduled_tokens_per_req
            )  # Copying to avoid accidental state corruption bugs
            padded_num_scheduled_tokens_per_req[-1] += (
                padded_total_num_scheduled_tokens - total_num_scheduled_tokens
            )

            self.set_active_loras(self.input_batch, padded_num_scheduled_tokens_per_req)

        # Prepare token substitution indices
        if prep_fold_subst is not None:
            # Host only, computed early for the fold check (same values).
            cur_input_indices, pre_next_tokens_indices = prep_fold_subst
        else:
            cur_input_indices, pre_next_tokens_indices = (
                self._prepare_async_token_substitution_indices(
                    start_index, num_reqs, num_scheduled_tokens_per_req
                )
            )

        if hostdiet.MARKS:
            host_phases.mark("pi_subst_idx")

        if not envs.VLLM_TPU_SEED_COPIES_LATE:
            self._collect_mamba_state_seed_copies(
                scheduler_output, start_index, num_reqs
            )

        return (
            per_layer_attn_metadata,
            logits_indices,
            padded_num_reqs,
            num_reqs,
            end_index,
            cur_input_indices,
            pre_next_tokens_indices,
            spec_decode_metadata,
            request_major_input_ids,
            layout_plan,
        )

    def _stage_seed_copies_late(
        self, scheduler_output: "SchedulerOutput", start_index: int, num_reqs: int
    ) -> None:
        """VLLM_TPU_SEED_COPIES_LATE: the chunk's mamba seed copies, read-offset
        resets and input-staging fence, issued right before the forward.

        Near a mamba block edge `_collect_mamba_state_seed_copies` waits for
        the previous step's sampled-token copy, which lands only once that
        step has run; everything enqueued after the wait then reaches an idle
        device. Issuing the substitution, the draft gather and the adapter's
        input program first lets the device run them during the wait. None of
        them reads the mamba state, the read offsets or the collector's host
        state, and collect -> flush -> reset keep their relative order, so the
        forward sees the same inputs. The fence moves with the uploads it has
        to cover.
        """
        logger.info_once(
            "VLLM_TPU_SEED_COPIES_LATE: mamba seed copies and read-offset resets "
            "are staged right before the forward"
        )
        self._collect_mamba_state_seed_copies(scheduler_output, start_index, num_reqs)
        self._flush_mamba_state_seed_copies()
        self._reset_read_offsets_for_new_requests(start_index, num_reqs)
        self._record_input_staging_fence()

    def _capture_prep_staging_slot(self) -> dict[str, Any]:
        return {
            "input_ids_cpu": self.input_ids_cpu,
            "positions_cpu": self.positions_cpu,
            "positions_np": self.positions_np,
            "seq_lens_cpu": self.seq_lens_cpu,
            "seq_lens_np": self.seq_lens_np,
            "query_start_loc_cpu": self.query_start_loc_cpu,
            "query_start_loc_np": self.query_start_loc_np,
            "mamba_state_indices_cpu": self.mamba_state_indices_cpu,
            "_request_distribution_cpu": self._request_distribution_cpu,
            "_combined_request_distribution_cpu": self._combined_request_distribution_cpu,
            "_block_table_stage_cpu": self._block_table_stage_cpu,
        }

    def _alloc_prep_staging_slot(self) -> dict[str, Any]:
        input_ids_cpu = torch.zeros(
            self.max_num_tokens, dtype=torch.int32, device="cpu"
        )
        positions_cpu = torch.zeros(
            self.max_num_tokens, dtype=torch.int32, device="cpu"
        )
        seq_lens_cpu = torch.zeros(
            self.max_num_tokens,
            dtype=torch.int32,
            device="cpu",
            pin_memory=PIN_MEMORY,
        )
        query_start_loc_cpu = torch.zeros(
            self.max_num_tokens + 1,
            dtype=torch.int32,
            device="cpu",
            pin_memory=PIN_MEMORY,
        )
        mamba_state_indices_cpu = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device="cpu"
        )
        return {
            "input_ids_cpu": input_ids_cpu,
            "positions_cpu": positions_cpu,
            "positions_np": positions_cpu.numpy(),
            "seq_lens_cpu": seq_lens_cpu,
            "seq_lens_np": seq_lens_cpu.numpy(),
            "query_start_loc_cpu": query_start_loc_cpu,
            "query_start_loc_np": query_start_loc_cpu.numpy(),
            "mamba_state_indices_cpu": mamba_state_indices_cpu,
            "_request_distribution_cpu": torch.zeros(3, dtype=torch.int32),
            "_combined_request_distribution_cpu": torch.zeros(6, dtype=torch.int32),
            "_block_table_stage_cpu": None,
        }

    def _bind_prep_staging_slot(self, slot: dict[str, Any]) -> None:
        self.input_ids_cpu = slot["input_ids_cpu"]
        self.positions_cpu = slot["positions_cpu"]
        self.positions_np = slot["positions_np"]
        self.seq_lens_cpu = slot["seq_lens_cpu"]
        self.seq_lens_np = slot["seq_lens_np"]
        self.query_start_loc_cpu = slot["query_start_loc_cpu"]
        self.query_start_loc_np = slot["query_start_loc_np"]
        self.mamba_state_indices_cpu = slot["mamba_state_indices_cpu"]
        self._request_distribution_cpu = slot["_request_distribution_cpu"]
        self._combined_request_distribution_cpu = slot[
            "_combined_request_distribution_cpu"
        ]
        self._block_table_stage_cpu = slot["_block_table_stage_cpu"]

    def _record_input_staging_fence(self) -> None:
        """Fence the uploads issued from the reusable host staging tensors.

        Every `.to(self.device, non_blocking=True)` of a staging tensor keeps
        reading its host memory until the transfer completes, and the same
        tensors are rewritten by the next chunk's input preparation. The
        event is recorded before the forward is dispatched, so waiting on it
        never waits for the forward itself.

        Per-call host sources staged since the previous fence (see
        `stage_h2d_upload`) become covered by this one; `_wait_input_staging_fence`
        releases them once it has synchronized.
        """
        fence = torch.tpu.Event()
        fence.record()
        self._input_staging_fence = fence
        from vllm_torchtpu.runner.h2d_staging import record_h2d_fence as _record_h2d_fence

        if self._prep_pp_enabled:
            self._prep_pp_fences[self._prep_pp_cur_slot] = fence
            _record_h2d_fence(self, slot=self._prep_pp_cur_slot)
        else:
            _record_h2d_fence(self)

    def _wait_input_staging_fence(self) -> None:
        if self._prep_pp_enabled and self._prep_pp_slots is not None:
            # Clear the post-forward unfenced-window sentinel (checked by
            # pam_incr, attention_metadata, and _build_mamba_state_indices),
            # then switch to the alternate staging slot and wait only on that
            # slot's fence (step N-2, already retired).
            self._input_staging_fence = None
            cur = self._prep_pp_cur_slot
            self._prep_pp_slots[cur]["_block_table_stage_cpu"] = (
                self._block_table_stage_cpu
            )
            slot = self._prep_pp_next_slot
            fence = self._prep_pp_fences[slot]
            if fence is not None:
                from vllm_torchtpu.runner.h2d_staging import (
                    release_h2d_fence as _release_h2d_fence,
                )

                fence.synchronize()
                self._prep_pp_fences[slot] = None
                _release_h2d_fence(self, slot=slot)
            self._bind_prep_staging_slot(self._prep_pp_slots[slot])
            self._prep_pp_cur_slot = slot
            self._prep_pp_next_slot = 1 - slot
            return
        fence = self._input_staging_fence
        if fence is not None:
            from vllm_torchtpu.runner.h2d_staging import (
                release_h2d_fence as _release_h2d_fence,
            )

            fence.synchronize()
            self._input_staging_fence = None
            _release_h2d_fence(self)

    def _upload_keyed(
        self, slot: str, host: torch.Tensor, values: bytes
    ) -> torch.Tensor:
        """`_upload_unless_unchanged` with the caller's value key (for dtypes
        numpy cannot view)."""
        key = (host.dtype, tuple(host.shape), values)
        prev = self._h2d_reuse.get(slot)
        if prev is not None and prev[0] == key:
            return prev[1]
        dev = host.to(self.device, non_blocking=True)
        self._h2d_reuse[slot] = (key, dev, host)
        return dev

    def _upload_unless_unchanged(self, slot: str, host: torch.Tensor) -> torch.Tensor:
        """`host.to(self.device)`, reusing `slot`'s previous upload when the
        values have not changed.

        Spec-decode steps miss the decode-only cache in `_prepare_inputs`, yet
        in steady decode most of their small index tensors repeat step after
        step. One entry per slot keeps memory bounded however the values vary.
        The entry also holds `host`, so a temporary array stays alive while its
        non-blocking upload may still be reading it.
        """
        key = (host.dtype, tuple(host.shape), host.numpy().tobytes())
        prev = self._h2d_reuse.get(slot)
        if prev is not None and prev[0] == key:
            return prev[1]
        dev = host.to(self.device, non_blocking=True)
        self._h2d_reuse[slot] = (key, dev, host)
        return dev

    def _execute_mm_encoder(
        self,
        scheduler_output: "SchedulerOutput",
    ) -> list[torch.Tensor]:
        """Run the vision encoder with optional video frame chunking.

        A long video encoded in one shot makes the vision attention kernel
        process every `t*h*w` patch in a single forward, which can exhaust
        VMEM. `MM_ENCODER_FRAME_CHUNK_PATCH_SIZE` bounds each forward to that
        many patches by splitting the clip on the temporal axis (bit-exact, see
        `vllm_torchtpu.runner.mm_video_chunking`). Everything else — batching,
        multimodal LoRA, `prompt_embeds`, the encoder cudagraph path and the
        encoder cache — stays on the base `GPUModelRunner` implementation.

        Args:
            scheduler_output: Scheduler output containing the scheduled batch
                and multimodal inputs.

        Returns:
            List of multimodal embedding tensors for inputs processed by the
            encoder.
        """
        with chunked_video_encoding(self.model, self.model_config):
            return super()._execute_mm_encoder(scheduler_output)

    def _get_model_inputs(
        self,
        input_ids: torch.Tensor,
        mm_embed_inputs: tuple[list[torch.Tensor], torch.Tensor] | None,
    ):
        if self.supports_mm_inputs:
            mm_embeds, is_mm_embed = mm_embed_inputs or (None, None)

            # _gather_mm_embeddings returns is_mm_embed sized to the number
            # of scheduled tokens, but TPU pads input_ids to a fixed bucket.
            # Pad the multimodal mask (False for pad positions) and move it
            # to the input device so the masked_scatter in embed_input_ids
            # aligns with the padded inputs_embeds.
            if is_mm_embed is not None:
                n = input_ids.shape[0]
                if is_mm_embed.shape[0] < n:
                    pad = torch.zeros(
                        n - is_mm_embed.shape[0],
                        dtype=is_mm_embed.dtype,
                        device=is_mm_embed.device,
                    )
                    is_mm_embed = torch.cat([is_mm_embed, pad])
                is_mm_embed = is_mm_embed.to(input_ids.device)

            # NOTE(woosuk): To unify token ids and soft tokens (vision
            # embeddings), we always use embeddings (rather than token ids)
            # as input to the multimodal model, even when the input is text.
            inputs_embeds = self.model.embed_input_ids(
                input_ids,
                multimodal_embeddings=mm_embeds,
                is_multimodal=is_mm_embed,
            )

            return None, inputs_embeds
        else:
            # For text-only models, we use token ids as input.
            # While it is possible to use embeddings as input just like the
            # multimodal models, it is not desirable for performance since
            # then the embedding layer is not included in the CUDA graph.
            return input_ids, None

    def _dp_lockstep_enabled(self) -> bool:
        # Expert exchange and DP-sharded embeddings both require
        # matching physical token buckets, including idle engines.
        return utils.get_dp_size(self.parallel_config) > 1 and requires_dp_collectives(
            self.vllm_config
        )

    def _count_input_chunks(
        self, scheduler_output: "SchedulerOutput"
    ) -> tuple[int, int]:
        """Match _prepare_inputs chunking without staging any tensors.

        Returns (num_chunks, max_chunk_reqs). The second value is the exact
        maximum request count of any chunk — a most-model-len chunk holds up
        to num_reqs_most_model_len requests, which can exceed
        num_reqs_max_model_len, so no batch-level clamp is a safe substitute.
        """
        if scheduler_output.total_num_scheduled_tokens == 0:
            return 0, 0

        num_reqs = self.input_batch.num_reqs
        start_index = 0
        num_chunks = 0
        max_chunk_reqs = 0
        while start_index < num_reqs:
            use_max_model_len = self.most_model_len is None
            for i in range(start_index, num_reqs):
                req_id = self.input_batch.req_ids[i]
                assert req_id is not None
                num_tokens = scheduler_output.num_scheduled_tokens[req_id]
                if (
                    not use_max_model_len
                    and self.most_model_len is not None
                    and num_tokens > self.most_model_len
                ):
                    use_max_model_len = True

            if use_max_model_len:
                chunk_reqs = self.num_reqs_max_model_len
            else:
                assert self.num_reqs_most_model_len is not None
                chunk_reqs = self.num_reqs_most_model_len
            this_chunk_reqs = min(chunk_reqs, num_reqs - start_index)
            max_chunk_reqs = max(max_chunk_reqs, this_chunk_reqs)
            start_index += this_chunk_reqs
            num_chunks += 1
        return num_chunks, max_chunk_reqs

    def _pp_forward_rows(self, scheduler_output: "SchedulerOutput") -> list[int]:
        """The padded token count of each forward this step runs, in order,
        as _prepare_inputs sizes them, without staging any tensors."""
        planner = _get_sequence_layout_planner_for_runner(self)
        num_reqs = self.input_batch.num_reqs
        rows: list[int] = []
        all_counts = [
            scheduler_output.num_scheduled_tokens[self.input_batch.req_ids[i]]
            for i in range(num_reqs)
        ]
        start_index = 0
        while start_index < num_reqs:
            counts = all_counts[start_index:]
            if self.most_model_len is None or max(counts) > self.most_model_len:
                chunk_reqs = self.num_reqs_max_model_len
            else:
                assert self.num_reqs_most_model_len is not None
                chunk_reqs = self.num_reqs_most_model_len
            counts = counts[:chunk_reqs]
            rows.append(
                planner.padded_num_tokens(
                    runner=self,
                    scheduler_output=scheduler_output,
                    start_index=start_index,
                    num_scheduled_tokens_per_req=np.array(counts, dtype=np.int32),
                )
            )
            start_index += len(counts)
        return rows

    def _dp_coordinated_step(
        self,
        local_num_tokens: int,
        local_num_chunks: int,
        local_num_reqs: int = 0,
        has_encoder_inputs: bool = False,
    ) -> "tuple[int | None, int]":
        """Return the DP-wide padded token bucket and forward chunk count."""
        if not self._dp_lockstep_enabled():
            return None, local_num_chunks
        from vllm.distributed.parallel_state import get_dp_group

        # Token/chunk metadata is synchronized on vLLM's CPU DP group. The
        # model forward below receives this result explicitly as
        # num_tokens_across_dp, so set_forward_context does not run a second
        # DP synchronization.
        t = torch.tensor(
            [
                int(local_num_tokens),
                int(local_num_chunks),
                int(local_num_reqs),
                int(has_encoder_inputs),
            ],
            dtype=torch.int64,
            device="cpu",
        )
        torch.distributed.all_reduce(
            t, op=torch.distributed.ReduceOp.MAX, group=get_dp_group().cpu_group
        )
        bucket = _get_padded_token_len(self.num_tokens_paddings, int(t[0].item()))
        # Spec-decode draft forwards size themselves off the step's DP-wide
        # max per-chunk request count (see DFlashProposer), riding this same
        # all-reduce instead of paying the theoretical max bucket or a
        # second collective.
        self._dp_step_max_reqs = int(t[2].item())
        self._dp_step_has_encoder_inputs = bool(t[3].item())
        return bucket, int(t[1].item())

    def _execute_dp_mm_encoder(
        self, scheduler_output: "SchedulerOutput | None" = None
    ) -> None:
        if not self._dp_step_has_encoder_inputs:
            return
        manager = cast(MMEncoderManager | None, self.encoder_cudagraph_manager)
        if manager is None:
            raise ValueError(
                "Multimodal attention DP with EP requires encoder graph replay "
                "(cudagraph_mm_encoder=True) and a supported model"
            )
        mm_hashes: list[str] = []
        kwargs = None
        input_error = None
        try:
            if scheduler_output is not None:
                mm_hashes, mm_kwargs, _ = self._batch_mm_inputs_from_scheduler(
                    scheduler_output
                )
                if mm_kwargs:
                    if self.lora_config or any(m != "image" for m, _ in mm_kwargs):
                        raise ValueError(
                            "Coordinated encoding supports images without LoRA"
                        )
                    batches = list(
                        group_and_batch_mm_kwargs(
                            mm_kwargs, device=self.device, pin_memory=PIN_MEMORY
                        )
                    )
                    if len(batches) != 1:
                        raise ValueError(
                            "Coordinated encoding requires one image batch"
                        )
                    kwargs = batches[0][2]
        except (KeyError, TypeError, ValueError) as exc:
            input_error = str(exc)
        synchronize_tensors()
        outputs = manager.execute_dp_coordinated(kwargs, input_error=input_error)
        synchronize_tensors()
        if scheduler_output is not None:
            for mm_hash, output in zip(mm_hashes, outputs, strict=True):
                self._cache_encoder_output(
                    mm_hash,
                    output,
                    scheduler_output.ec_manager_metadata,
                    scheduler_output.free_encoder_mm_hashes,
                )

    def _run_dp_dummy_chunk(self, bucket: int) -> None:
        self._dummy_run(
            bucket,
            self.num_reqs_max_model_len,
            self.max_num_blocks_per_req,
            use_max_model_len=True,
            dp_lockstep=True,
        )

    def _run_dp_idle_pairing(self, bucket: int, num_chunks: int) -> None:
        """Pair encoder, target and draft collectives on an idle EP-DP rank."""
        self._execute_dp_mm_encoder()
        # Set before decoder dummies: both _run_dp_dummy_chunk and the draft
        # run_dp_dummy_draft read _dp_target_bucket for the coordinated,
        # equal-token shape.
        self._dp_target_bucket = bucket
        # Phase 1: all TARGET dummy forwards.
        for _ in range(num_chunks):
            self._run_dp_dummy_chunk(bucket)
        # Phase 2: pair the context updates or draft forwards on drafter workers.
        if num_chunks > 0 and self._is_async_drafter:
            if self._is_dspark_pd_producer:
                assert isinstance(self.drafter, DFlashProposer)
                # Busy producers only project context KV; pairing a draft
                # forward here would emit collectives with no busy-rank peer.
                self.drafter.run_dp_dummy_context(num_chunks)
                synchronize_tensors()
            else:
                self._async_drafter.run_dp_dummy_draft(num_chunks)

    def _dp_num_tokens_across_dp(self, num_tokens: int) -> torch.Tensor | None:
        if not self._dp_lockstep_enabled():
            return None
        return torch.full(
            (utils.get_dp_size(self.parallel_config),),
            num_tokens,
            dtype=torch.int32,
            device="cpu",
        )

    def _host_phases_begin_step(self, scheduler_output: "SchedulerOutput") -> None:
        """VLLM_TPU_HOST_PHASES: start a step bucketed as admit / pf / dec."""
        new_reqs = scheduler_output.scheduled_new_reqs
        counts = scheduler_output.num_scheduled_tokens
        max_tokens = max(counts.values(), default=0)
        spec = (
            self.speculative_config.num_speculative_tokens
            if self.speculative_config is not None
            else 0
        )
        if new_reqs:
            kind = "admit"
        elif max_tokens > 1 + spec:
            kind = "pf"
        else:
            kind = "dec"
        info = ""
        stamp = getattr(scheduler_output, "_host_phases_stamp", None)
        if kind == "admit":
            info = (
                f"new={len(new_reqs)} prompt="
                + ",".join(
                    str(0 if r.prompt_token_ids is None else len(r.prompt_token_ids))
                    for r in new_reqs
                )
                + " cached="
                + ",".join(str(r.num_computed_tokens) for r in new_reqs)
                + f" toks={scheduler_output.total_num_scheduled_tokens}"
                f" reqs={len(counts)}"
            )
        host_phases.begin_step(kind, info)
        batch = self.input_batch
        if not getattr(batch, "_host_phases_wrapped", False):
            # Nested timings inside the base _update_states (x_: not summed).
            targets = [
                (batch, "add_request", "x_add_request"),
                (batch, "remove_request", "x_remove_request"),
            ]
            if not getattr(self, "_host_phases_wrapped", False):
                targets.append((self, "_zero_block_ids", "x_zero_block_ids"))
                targets.extend(self._host_phases_fine_targets())
                self._host_phases_wrapped = True
            for obj, attr, label in targets:
                fn = getattr(obj, attr, None)
                if fn is not None:
                    setattr(obj, attr, host_phases.timed(fn, label))
            batch._host_phases_wrapped = True
        if stamp is not None:
            # (schedule end wall time, promote us, schedule us) from the
            # scheduler process; the lag covers batch-queue wait + IPC.
            t_end, promote_us, sched_us = stamp
            host_phases.note("x_sched_promote", promote_us)
            host_phases.note("x_sched_total", sched_us)
            host_phases.note("x_sched_to_runner", (time.time() - t_end) * 1e6)

    def _host_phases_fine_targets(self) -> list[tuple[Any, str, str]]:
        """Calls inside the big phases, each timed as its own ``x_`` entry
        (not summed into total_mean), so one served run splits
        prep_host_and_uploads / prep_attention_metadata / model_inputs_padding
        / sample_tail / the draft phases by callee."""
        import sys

        out: list[tuple[Any, str, str]] = [
            (self, name, "x_" + name.lstrip("_"))
            for name in (
                "_wait_input_staging_fence",
                "_record_input_staging_fence",
                "_token_padding_update",
                "_build_mamba_state_indices",
                "_mamba_prefill_ckpt",
                "_build_attention_metadata_staged",
                "_steady_decode_lookup",
                "_prepare_async_token_substitution_indices",
                "_collect_mamba_state_seed_copies",
                "_flush_mamba_state_seed_copies",
                "_reset_read_offsets_for_new_requests",
                "_apply_async_token_substitution",
                "_check_attention_schedule",
                "_padded_sampling_params",
                "_sampler_topk_candidates",
                "_get_sampling_generator",
                "_update_mamba_slot_read_offsets",
                "_assemble_async_spec_substitution",
                "_update_placeholder",
                "_sync_replicated_drafts_across_tp",
                "get_finished_kv_transfers",
                "maybe_wait_for_kv_save",
                "forward_model",
            )
        ]
        out.append(
            (
                self.spec_decode_manager,
                "get_spec_decode_metadata",
                "x_get_spec_decode_metadata",
            )
        )
        out.append(
            (sys.modules[__name__], "stage_block_table_uploads", "x_stage_block_tables")
        )
        if self.model_adapter is not None:
            out.append((self.model_adapter, "prepare_inputs", "x_adapter_prepare"))
            out.append((self.model_adapter, "begin_step", "x_adapter_begin"))
        megakernel = getattr(self, "_megakernel", None)
        if megakernel is not None:
            out.append((megakernel, "try_forward", "x_mk_try_forward"))
        drafter = getattr(self, "_async_drafter", None)
        if drafter is not None:
            for name in (
                "_prepare_draft_inputs",
                "_forward_draft",
                "_run_mtp_fused_loop",
                "_draft_rows_carry_and_token",
                "_run_mk_step0_loop_program",
            ):
                out.append((drafter, name, "x_dp" + name))
        return out

    def _strip_prefill_only_padding(self, scheduler_output: "SchedulerOutput") -> int:
        """Drop draft-placeholder rows that vLLM padded onto a final prompt token (prefill-only MTP).

        Applies only to a request whose placeholders are all -1 and whose step would cross the prompt by
        exactly those rows. Returns how many requests were trimmed.
        """
        spec = getattr(scheduler_output, "scheduled_spec_decode_tokens", None)
        if not spec:
            return 0
        info: dict[str, tuple[int, int | None]] = {}
        for nrd in getattr(scheduler_output, "scheduled_new_reqs", None) or ():
            prompt_ids = getattr(nrd, "prompt_token_ids", None)
            info[nrd.req_id] = (
                int(nrd.num_computed_tokens),
                len(prompt_ids) if prompt_ids is not None else None,
            )
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached is not None:
            for req_id, computed in zip(
                getattr(cached, "req_ids", ()) or (), getattr(cached, "num_computed_tokens", ()) or ()
            ):
                idx = self.input_batch.req_id_to_index.get(req_id)
                prompt = int(self.input_batch.num_prompt_tokens[idx]) if idx is not None else None
                info[req_id] = (int(computed), prompt)
        trimmed = 0
        for req_id, drafts in list(spec.items()):
            if not drafts or any(int(t) != -1 for t in drafts):
                continue
            n = scheduler_output.num_scheduled_tokens.get(req_id)
            computed, prompt = info.get(req_id, (None, None))
            if n is None or computed is None or prompt is None:
                continue
            if computed + n > prompt and computed + n - len(drafts) <= prompt:
                scheduler_output.num_scheduled_tokens[req_id] = n - len(drafts)
                scheduler_output.total_num_scheduled_tokens -= len(drafts)
                del spec[req_id]
                trimmed += 1
                logger.warning_once(
                    "Prefill-only MTP: dropped %d draft-placeholder row(s) padded onto the final prompt "
                    "token of request %s (num_computed_tokens=%d, num_prompt_tokens=%d).",
                    len(drafts), req_id, computed, prompt,
                )
                # q38 BLSTACK-RFIX: how often the strip fires (warning_once shows only the first), host only.
                _PREFILL_ONLY_STRIP["requests"] += 1
                _PREFILL_ONLY_STRIP["rows"] += len(drafts)
                if _prefill_only_strip_log_due(_PREFILL_ONLY_STRIP["requests"]):
                    logger.info(
                        "Prefill-only MTP padding strip: %d request(s), %d draft-placeholder row(s) trimmed in "
                        "this process so far",
                        _PREFILL_ONLY_STRIP["requests"], _PREFILL_ONLY_STRIP["rows"],
                    )
        return trimmed

    @torch.no_grad()
    @_pp_step
    def execute_model(
        self,
        scheduler_output: "SchedulerOutput",
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput | AsyncTPUModelRunnerOutput | None:
        if self.execute_model_state is not None:
            raise RuntimeError(
                "State error: sample_tokens() must be called "
                "after execute_model() returns None."
            )
        _l6_ab.begin_step()
        _l6_envcache.on_step()
        if host_phases.enabled():
            self._host_phases_begin_step(scheduler_output)
        else:
            host_phases.begin_step()
        if _l6_ab.ACTIVE and not _l6_steady.on(self):
            _l6_steady.drop(self)
        if hostdiet.ANY:
            hostdiet.step()
        if host_admit_probe.ENABLED:
            host_admit_probe.runner_step(self, scheduler_output)
        if self._mtp_prefill_only:
            self._strip_prefill_only_padding(scheduler_output)
        if _pparf.enabled():
            _pparf.take_roots(self)  # q38 PPARF: the copy gate's roots are per step
        if envs.VLLM_TPU_QSA_PREFILL_UNION_PROBE:
            # Debug, log-only: the previous step's QSA DCP union stats (outside the compiled step).
            from vllm_torchtpu.models.vllm.qwen4_exp import union_probe

            union_probe.poll(scheduler_output.total_num_scheduled_tokens)
        # Update cached state
        self._update_states(scheduler_output)
        host_phases.mark("update_states")
        # Zero-token steps do not count as progress: an engine that keeps
        # sending empty schedules while requests are live is stalled too (the
        # c32 freezes: no device work for tens of seconds, yet steps arriving).
        if scheduler_output.total_num_scheduled_tokens > 0:
            stall_watchdog.note_step(self.input_batch.num_reqs)
        else:
            stall_watchdog.note_live(self.input_batch.num_reqs)
        if self.scheduler_config.async_scheduling:
            self._flush_disjoint_async_results()
        if scheduler_output.total_num_scheduled_tokens == 0:
            if not has_kv_transfer_group():
                return EMPTY_MODEL_RUNNER_OUTPUT
            # Even for a zero-token step and if DP lockstep is enabled, we must
            # still execute the KV coordination logic so the background ZMQ/SHM
            # threads can start KV transfer in disaggregated serving. This is
            # safe to do for a zero-token step since no collectives are
            # triggered.
            return self.kv_connector_no_forward(scheduler_output, self.vllm_config)
        if self._mtp_prefill_only:
            # Validate the actual scheduled span before any forward/collective.
            # Ending exactly at the prompt boundary produces the first output;
            # consuming any generated token would enter unsupported decode or
            # target verification. Let the engine's fatal-error path handle it.
            for req_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
                req_index = self.input_batch.req_id_to_index[req_id]
                num_computed = int(self.input_batch.num_computed_tokens_cpu[req_index])
                num_prompt = int(self.input_batch.num_prompt_tokens[req_index])
                if num_computed + num_tokens > num_prompt:
                    raise RuntimeError(
                        "Prefill-only MTP supports prefill and the first output "
                        "token; refusing decode/verify for "
                        f"request {req_id!r}: num_computed_tokens={num_computed}, "
                        f"num_scheduled_tokens={num_tokens}, "
                        f"num_prompt_tokens={num_prompt}. "
                        "Set SamplingParams(max_tokens=1) at the service entry."
                    )
        if not (_l6_ab.ACTIVE and _l6_sp.sp_on(self)):
            _l6_sp.sp_drop(self)
        if _l6_ab.ACTIVE and _l6_steady.on(self):
            num_decode_reqs, num_windowed_reqs, local_num_chunks, local_max_chunk_reqs = (
                _l6_steady.reorder_and_count(self, scheduler_output)
            )
        else:
            _l6_steady.drop(self)
            num_decode_reqs, num_windowed_reqs = self._reorder_batch_for_rpa(
                scheduler_output
            )
            local_num_chunks, local_max_chunk_reqs = self._count_input_chunks(
                scheduler_output
            )
        self._dp_target_bucket, target_num_chunks = self._dp_coordinated_step(
            scheduler_output.total_num_scheduled_tokens,
            local_num_chunks,
            local_num_reqs=local_max_chunk_reqs,
            has_encoder_inputs=bool(scheduler_output.scheduled_encoder_inputs),
        )
        self._dp_step_num_chunks = target_num_chunks
        host_phases.mark("reorder_count")
        if isinstance(self._pp_wave, PPRing) and not self._pp_is_first:
            # Post this step's receives first, so the previous stage can send
            # while this one prepares its inputs.
            self._pp_wave.begin_step(self._pp_forward_rows(scheduler_output))

        # Run the multimodal (vision) encoder. vLLM's base
        # GPUModelRunner.execute_model does this; our override must do it
        # explicitly, otherwise the encoder never runs, image placeholder
        # tokens get plain text embeddings, and the model produces garbage.
        if self.supports_mm_inputs and self._pp_is_first:
            if self._dp_lockstep_enabled():
                self._execute_dp_mm_encoder(scheduler_output)
            else:
                has_encoder_inputs = bool(scheduler_output.scheduled_encoder_inputs)
                if has_encoder_inputs:
                    synchronize_tensors()
                self._execute_mm_encoder(scheduler_output)
                if has_encoder_inputs:
                    synchronize_tensors()

        step_token_store = (
            self.model_adapter.begin_step() if self.model_adapter is not None else None
        )
        host_phases.mark("adapter_begin_step")

        # Profile the current batch composition (prefill vs decode) if phased profiling
        # is enabled.
        batch_composition_stats = None
        if self.phase_based_profiler:
            self.batch_counter += 1
            padded_total_tokens = _get_padded_token_len(
                self.num_tokens_paddings, scheduler_output.total_num_scheduled_tokens
            )
            batch_composition_stats = runner_utils.get_batch_composition_stats(
                batch_id=self.batch_counter,
                input_batch=self.input_batch,
                total_num_scheduled_tokens=scheduler_output.total_num_scheduled_tokens,
                num_reqs=self.input_batch.num_reqs,
                padded_total_num_scheduled_tokens=padded_total_tokens,
                scheduler_output=scheduler_output,
            )
            self.phase_based_profiler.step(batch_composition_stats)

        # Gather mm embeddings AFTER reordering so the mask order matches the
        # request order used by the chunk loop below. is_mm_embed_full spans
        # all scheduled tokens (req order); mm_embeds_flat is the concatenated
        # image embeddings. We slice both per request-chunk inside the loop.
        mm_embeds_flat = None
        is_mm_embed_full = None
        mm_tok_cumsum = None
        mm_cumsum_np = None
        if self.supports_mm_inputs and self._pp_is_first:
            mm_embeds_list, is_mm_embed_full = self._gather_mm_embeddings(
                scheduler_output
            )
            if mm_embeds_list:
                mm_embeds_flat = torch.cat(mm_embeds_list)
            req_tok = np.array(
                [
                    scheduler_output.num_scheduled_tokens[r]
                    for r in self.input_batch.req_ids
                ],
                dtype=np.int64,
            )
            mm_tok_cumsum = np.concatenate([[0], np.cumsum(req_tok)])
            # Per-token MM offsets on the host so the chunk loop can slice
            # mm_embeds without any device syncs -- mirrors the GPU runner,
            # which passes the full mask to embed_input_ids and lets
            # masked_scatter place the embeds (no manual counting).
            if mm_embeds_flat is not None:
                mm_cumsum_np = np.concatenate(
                    [[0], np.cumsum(is_mm_embed_full.cpu().numpy())]
                )

        start_index = 0
        chunk_index = 0
        logits_list = []
        pooler_output_list = []
        num_reqs_list = []
        spec_decode_metadata_list = []
        mamba_state_indices_list: list[list[torch.Tensor] | None] = []
        mamba_boundary_plans: list[SpecBoundaryPlan | None] = []
        draft_chunks: list[DraftChunkInputs] = []
        is_draft_model = self._is_async_drafter
        top_tokens = self._greedy_top_tokens_this_step()
        candidate_logits = not top_tokens and self._samples_candidates(
            scheduler_output
        )

        self._setup_kv_connector_for_step(scheduler_output)
        candidate_step = not top_tokens and self._shard_candidates_this_step()
        candidate_chunks: list[bool] = []
        check_logits_list: list[torch.Tensor | None] = []

        self._setup_kv_connector_for_step(scheduler_output)
        host_phases.mark("kv_connector")

        while chunk_index < target_num_chunks:
            if start_index >= self.input_batch.num_reqs:
                assert self._dp_target_bucket is not None
                self._run_dp_dummy_chunk(self._dp_target_bucket)
                chunk_index += 1
                continue

            (
                attn_metadata,
                logits_indices,
                padded_num_reqs,
                num_reqs,
                end_index,
                cur_input_indices,
                pre_next_tokens_indices,
                spec_decode_metadata,
                request_major_input_ids,
                draft_sequence_layout_plan,
            ) = self._prepare_inputs(
                scheduler_output, start_index, num_decode_reqs, num_windowed_reqs
            )
            host_phases.mark("prepare_inputs")

            seed_late = envs.VLLM_TPU_SEED_COPIES_LATE
            if not seed_late:
                # Seed newly-advanced mamba state blocks before the forward reads
                # them (chunk boundaries, decode crossings, prefix-cache resumes).
                self._flush_mamba_state_seed_copies()
                if hostdiet.MARKS:
                    host_phases.mark("ssr_flush")

                # A recycled slot/block still carries the previous request's read
                # offset; clear it before this chunk's forward gathers it.
                self._reset_read_offsets_for_new_requests(start_index, num_reqs)
                if hostdiet.MARKS:
                    host_phases.mark("ssr_reset")

            pending_extract = None
            folded = (
                self.__dict__.get("_prep_fold_out")
                if envs.VLLM_TPU_PREFWD_PREP_FOLD
                else None
            )
            fuse_extract = bool(
                envs.VLLM_TPU_SUBST_EXTRACT_FUSED
                and self.scheduler_config.async_scheduling
                and spec_decode_metadata is not None
                and len(cur_input_indices) > 0
                and folded is None
            )
            self._subst_extract_out = None
            if fuse_extract:
                assert spec_decode_metadata is not None
                self._subst_extract_req = (
                    spec_decode_metadata.final_logits_indices,
                    spec_decode_metadata.target_logits_indices,
                )
            pending_extract = None
            if folded is not None:
                input_ids = folded["ids"]
                if spec_decode_metadata is not None:
                    spec_decode_metadata.draft_token_ids = folded["drafts"]
                host_phases.mark("seed_reset_subst")
            else:
                if envs.VLLM_TPU_GLUE_FOLD:
                    self._glue_pre_md = (
                        spec_decode_metadata
                        if self.scheduler_config.async_scheduling
                        and self._is_async_drafter
                        and spec_decode_metadata is not None
                        and target_num_chunks == 1
                        else None
                    )
                input_ids = self._apply_async_token_substitution(
                    self.input_ids, cur_input_indices, pre_next_tokens_indices
                )
                if envs.VLLM_TPU_GLUE_FOLD:
                    self.__dict__.pop("_glue_pre_md", None)
                self.__dict__.pop("_subst_extract_req", None)
                host_phases.mark("seed_reset_subst")
                # Async spec: the drafts the target verifies live in the substituted
                # input_ids (host input_ids_cpu holds placeholders), so re-source the
                # rejection sampler's draft_token_ids from the device.
                if (
                    self.scheduler_config.async_scheduling
                    and spec_decode_metadata is not None
                    and len(cur_input_indices) > 0
                    and not (
                        envs.VLLM_TPU_GLUE_FOLD
                        and self.__dict__.pop("_glue_pre_done", False)
                    )
                ):
                    from vllm_torchtpu.runner.tpu_runner_async_output import (
                        extract_draft_token_ids,
                    )

                    if self._subst_extract_out is not None:
                        # VLLM_TPU_SUBST_EXTRACT_FUSED: gathered by the
                        # substitution program itself.
                        spec_decode_metadata.draft_token_ids = self._subst_extract_out
                        self._subst_extract_out = None
                    else:
                        extract = (
                            _extract_drafts_compiled
                            if envs.VLLM_TPU_EXTRACT_DRAFTS_COMPILED
                            else extract_draft_token_ids
                        )
                        extract_args = (
                            input_ids,
                            spec_decode_metadata.final_logits_indices,
                            spec_decode_metadata.target_logits_indices,
                        )
                        if envs.VLLM_TPU_EXTRACT_AFTER_FORWARD:
                            # Only the rejection sampler reads the drafts:
                            # enqueue the gather once the forward is launched.
                            pending_extract = (extract, extract_args)
                        else:
                            spec_decode_metadata.draft_token_ids = extract(
                                *extract_args
                            )
                elif (
                    spec_decode_metadata is not None
                    and spec_decode_metadata.draft_token_ids is None
                ):
                    # Nothing substituted this chunk, so the host drafts are real.
                    spec_decode_metadata.draft_token_ids = (
                        spec_decode_metadata.upload_deferred_draft_token_ids(self)
                    )
            draft_input_ids_src = input_ids
            host_phases.mark("extract_drafts")

            # Slice the per-chunk multimodal mask/embeddings (the chunk
            # covers requests [start_index, end_index) in req order). Offsets
            # come from the host-side cumsum, so no per-chunk device sync.
            chunk_mm_inputs = None
            if is_mm_embed_full is not None:
                assert mm_tok_cumsum is not None
                tok_start = int(mm_tok_cumsum[start_index])
                tok_end = int(mm_tok_cumsum[end_index])
                is_mm_chunk = is_mm_embed_full[tok_start:tok_end]
                if mm_cumsum_np is not None:
                    assert mm_embeds_flat is not None
                    mm_start = int(mm_cumsum_np[tok_start])
                    mm_cnt = int(mm_cumsum_np[tok_end]) - mm_start
                    chunk_embeds = (
                        [mm_embeds_flat[mm_start : mm_start + mm_cnt]]
                        if mm_cnt > 0
                        else []
                    )
                else:
                    chunk_embeds = []
                chunk_mm_inputs = (chunk_embeds, is_mm_chunk)

            host_phases.mark("mm_slice")
            if not seed_late:
                self._record_input_staging_fence()
            if self._pp_is_first:
                input_ids, inputs_embeds = self._get_model_inputs(
                    input_ids, chunk_mm_inputs
                )
            else:
                # Later stages start from the previous stage's hidden
                # states; the token ids only size the forward.
                inputs_embeds = None
            # Run the decoder
            # set_forward_context: vLLM's native context for attention metadata
            # set_vllm_model_wrapper_context: TPU-specific context for mesh info
            # For multimodal models _get_model_inputs returns input_ids=None
            # and packs the tokens into inputs_embeds; use whichever exists.
            sizing_input = input_ids if input_ids is not None else inputs_embeds
            assert sizing_input is not None
            num_tokens_padded = sizing_input.shape[0]
            self._token_padding_update(num_tokens_padded)
            step_buckets.count(num_tokens_padded)
            intermediate_tensors = None
            if self._pp_wave is not None:
                intermediate_tensors = self._pp_wave.start_forward(num_tokens_padded)
                self._pp_take_topk_indices(intermediate_tensors, num_tokens_padded)

            host_phases.mark("model_inputs_padding")
            trace_kwargs: dict[str, Any] = {}
            if TraceAnnotation.is_enabled():
                trace_kwargs.update(
                    extract_request_ids_for_tracing(
                        self.input_batch.req_ids, start_index, num_reqs
                    )
                )
                trace_kwargs.update(
                    extract_kv_lens_for_tracing(
                        self.input_batch.num_computed_tokens_cpu, start_index, num_reqs
                    )
                )

            host_phases.mark("trace_kwargs")
            if self.phase_based_profiler and batch_composition_stats is not None:
                stats_map = {
                    "num_prefill_tokens": "num_prefill_tokens",
                    "num_decode_tokens": "num_decode_tokens",
                    "phase": "phase",
                    "batch_id": "batch_id",
                    "total_num_scheduled_tokens": "total_num_scheduled_tokens",
                    "padded_total_num_scheduled_tokens": "padded_total_num_scheduled_tokens",  # noqa: E501
                    "min_kv_len": "min_kv_length",
                }
                for src_key, target_key in stats_map.items():
                    trace_kwargs[target_key] = batch_composition_stats.get(
                        src_key, "UNKNOWN" if src_key == "phase" else 0
                    )

            if hostdiet.MARKS:
                host_phases.mark("ap_misc")
            model_kwargs = None
            if self.model_adapter is not None:
                from vllm_torchtpu.runner.model_adapters import ModelInputSnapshot

                assert step_token_store is not None
                assert input_ids is not None
                model_kwargs = self.model_adapter.prepare_inputs(
                    ModelInputSnapshot(
                        step_token_store,
                        start_index,
                        num_reqs,
                        num_tokens_padded,
                        attn_metadata,
                        input_ids,
                    )
                )
            if folded is not None:
                self._prep_fold_out = None

            if folded is not None:
                self._prep_fold_out = None

            host_phases.mark("adapter_prepare_inputs")
            if seed_late:
                self._stage_seed_copies_late(scheduler_output, start_index, num_reqs)
                host_phases.mark("seed_copies_late")
            prebuilt_scope = (
                self._prebuilt_forward_scope(
                    attn_metadata, num_tokens_padded, trace_kwargs
                )
                if envs.VLLM_TPU_FORWARD_CTX_PREBUILT
                else None
            )
            if prebuilt_scope is not None:
                with prebuilt_scope:
                    if hostdiet.MARKS:
                        host_phases.mark("fd_enter")
                    hidden_states, aux_hidden_states = self.forward_model(
                        input_ids=input_ids,
                        positions=self.position_ids,
                        inputs_embeds=inputs_embeds,
                        intermediate_tensors=intermediate_tensors,
                        model_kwargs=model_kwargs,
                    )
                    if hostdiet.MARKS:
                        host_phases.mark("fd_model")
            else:
                hidden_states, aux_hidden_states = self._forward_in_contexts(
                    attn_metadata,
                    num_reqs,
                    num_tokens_padded,
                    trace_kwargs,
                    input_ids,
                    inputs_embeds,
                    intermediate_tensors,
                    model_kwargs,
                )
            host_phases.mark("forward_dispatch")
            if pending_extract is not None:
                assert spec_decode_metadata is not None
                extract, extract_args = pending_extract
                spec_decode_metadata.draft_token_ids = extract(*extract_args)
                logger.info_once(
                    "VLLM_TPU_EXTRACT_AFTER_FORWARD: verified drafts are gathered "
                    "after the forward launch"
                )
                host_phases.mark("extract_after_forward")
            if envs.VLLM_TPU_QSA_SEL_DUMP:
                from vllm_torchtpu.models.vllm.qwen4_exp import selection_dump

                selection_dump.after_forward(self, num_reqs, chunk_index)
            if envs.VLLM_TPU_LAYER_DIGEST:
                from vllm_torchtpu.models.vllm.qwen4_exp import layer_digest

                layer_digest.after_forward(
                    self.model, int(self.query_start_loc_np[num_reqs]), chunk_index
                )
            if envs.VLLM_TPU_QSA_DCP_MERGE_CHECK:
                from vllm_torchtpu.models.vllm.qwen4_exp import dcp_merge_check

                dcp_merge_check.after_forward(self)
            if envs.VLLM_TPU_QSA_PREFILL_COMPARE_CORE_STATS:
                from vllm_torchtpu.models.vllm.qwen4_exp import compare_core_stats

                compare_core_stats.after_forward(self)
            if envs.VLLM_TPU_QSA_PREFILL_UNION_COUNT and envs.VLLM_TPU_QSA_PREFILL_UNION_WALK:
                # D2 engagement (debug, log-only): the step's padded rows and longest sequence, on the host.
                from vllm_torchtpu.kernels.qwen4_exp.qsa_union_dense import count_union_walk_step

                count_union_walk_step(
                    int(num_tokens_padded),
                    int(self.seq_lens_np[:num_reqs].max(initial=0)),
                    envs.VLLM_TPU_QSA_PREFILL_UNION_COUNT,
                )

            if not self._pp_is_last:
                # The next stage continues this chunk; logits and sampling
                # happen on the last stage.
                assert self._pp_wave is not None
                self._pp_wave.end_forward(
                    self._pp_outgoing_tensors(hidden_states.tensors, num_tokens_padded),
                    num_tokens_padded,
                )
                start_index = end_index
                chunk_index += 1
                continue
            if self._pp_wave is not None:
                self._pp_wave.end_forward(None, num_tokens_padded)

            sequence_layout_planner = _get_sequence_layout_planner_for_runner(self)
            layout_plan = self._last_sequence_layout_plan
            if self.is_pooling_model:
                hidden_states = sequence_layout_planner.finalize_hidden_states(
                    hidden_states,
                    layout_plan,
                )
                logits = torch.empty((0,), device=self.device)
                pooler_output_list.append(
                    self._pool_chunk(
                        scheduler_output,
                        hidden_states,
                        start_index,
                        num_reqs,
                        num_tokens_padded,
                        padded_num_reqs,
                        logits_indices,
                        layout_plan,
                    )
                )
            else:
                sample_hidden_states = (
                    sequence_layout_planner.maybe_select_logits_hidden_states(
                        hidden_states, layout_plan, logits_indices
                    )
                )
                # The owner is resolved only for layouts that sample from the
                # full hidden states, so a candidate chunk never takes the
                # selected-hidden-states branch.
                use_candidates = (
                    candidate_step
                    and spec_decode_metadata is not None
                    and sample_hidden_states is None
                )
                check_logits = None
                if sample_hidden_states is None:
                    hidden_states = sequence_layout_planner.finalize_hidden_states(
                        hidden_states,
                        layout_plan,
                    )
                    if top_tokens:
                        logits = self._call_logits_direct(
                            "top_tokens_selected",
                            self.compute_selected_top_tokens,
                            hidden_states,
                            logits_indices,
                        )
                    elif use_candidates:
                        logits = self._call_selected_candidates_direct(
                            hidden_states, logits_indices
                        )
                        if self._shard_checks_left > 0:
                            check_logits = self._call_logits_direct(
                                "logits_selected",
                                self.compute_selected_logits,
                                hidden_states,
                                logits_indices,
                            )
                    elif candidate_logits and spec_decode_metadata is not None:
                        # This rank's vocab shard only; the verify program
                        # exchanges per-shard candidates instead of the
                        # full logits (VLLM_TPU_CANDIDATE_SAMPLING).
                        logits = VocabShardLogits(
                            self.compute_selected_local_logits(
                                hidden_states, logits_indices
                            )
                        )
                    else:
                        logits = self._call_logits_direct(
                            "logits_selected",
                            self.compute_selected_logits,
                            hidden_states,
                            logits_indices,
                        )
                elif top_tokens:
                    logits = self._call_logits_direct(
                        "top_tokens_hidden",
                        self.compute_top_tokens_from_hidden_states,
                        sample_hidden_states,
                    )
                elif candidate_logits and spec_decode_metadata is not None:
                    logits = VocabShardLogits(
                        self.compute_local_logits_from_hidden_states(
                            sample_hidden_states
                        )
                    )
                else:
                    logits = self._call_logits_direct(
                        "logits_hidden",
                        self.compute_logits_from_hidden_states,
                        sample_hidden_states,
                    )

            logits_list.append(logits)
            if not self.is_pooling_model:
                candidate_chunks.append(use_candidates)
                check_logits_list.append(check_logits)
            num_reqs_list.append(num_reqs)
            spec_decode_metadata_list.append(spec_decode_metadata)
            ctx = self._attn_metadata_builder_ctx
            if self.mamba_slot_read_offsets is None:
                # No mamba layers, or no spec decoding: nothing to roll back.
                mamba_state_indices_list.append(None)
            elif ctx.mamba_state_indices is not None:
                # Compact pool: one shared slot id per request across groups.
                mamba_state_indices_list.append([ctx.mamba_state_indices])
            else:
                # Unified pool: one state block per request per mamba group,
                # captured by the group builders during metadata build.
                mamba_state_indices_list.append(ctx.unified_mamba_state_indices)
            mamba_boundary_plans.append(
                self._plan_spec_boundary_copies(
                    scheduler_output, start_index, num_reqs, ctx.seq_lens
                )
            )
            if is_draft_model:
                assert isinstance(hidden_states, torch.Tensor)
                # Capture this chunk's draft inputs while they are valid.
                draft_chunk = DraftChunkInputs(
                    input_ids=(
                        request_major_input_ids
                        if request_major_input_ids is not None
                        else draft_input_ids_src
                    ),
                    position_ids=self.position_ids,
                    query_start_loc_np=self.query_start_loc_np[: num_reqs + 1].copy(),
                    attn_ctx=self._attn_metadata_builder_ctx,
                    start_index=start_index,
                    num_reqs=num_reqs,
                    aux_hidden_states=(
                        aux_hidden_states if aux_hidden_states is not None else []
                    ),
                    hidden_states=hidden_states,
                    draft_lengths=(
                        spec_decode_metadata.draft_lengths
                        if spec_decode_metadata is not None
                        else None
                    ),
                    attn_metadata=attn_metadata,
                    sequence_layout_plan=draft_sequence_layout_plan,
                )
                draft_chunks.append(draft_chunk)

            start_index = end_index
            chunk_index += 1

        if not self._pp_is_last:
            self._pp_pending_scheduler_output = scheduler_output
            return None
        host_phases.mark("post_forward")
        self.execute_model_state = ExecuteModelState(
            scheduler_output=scheduler_output,
            logits_list=logits_list,
            pooler_output_list=pooler_output_list,
            num_reqs_list=num_reqs_list,
            spec_decode_metadata_list=spec_decode_metadata_list,
            draft_chunks=draft_chunks,
            mamba_state_indices_list=mamba_state_indices_list,
            mamba_boundary_plans=mamba_boundary_plans,
            top_tokens=top_tokens,
            candidate_chunks=candidate_chunks,
            check_logits_list=check_logits_list,
        )
        if self._shard_head_owner is not None and any(
            md is not None for md in spec_decode_metadata_list
        ):
            self._count_shard_step(candidate_step)

        if self.is_pooling_model:
            return self.sample_tokens(None)
        return None

    def _pool_chunk(
        self,
        scheduler_output: "SchedulerOutput",
        hidden_states: torch.Tensor,
        start_index: int,
        num_reqs: int,
        num_tokens_padded: int,
        padded_num_reqs: int,
        logits_indices: torch.Tensor | None,
        layout_plan: Any,
    ) -> Any:
        """Pool one chunk of requests.

        Eligible chunks run the AOT-compiled static pooler on the padded
        ``[num_tokens_padded, H]`` bucket (a precompiled (T_pad, R_pad)
        program) and defer the D2H to sample_tokens. Everything else runs the
        eager vLLM pooler. Both paths emit None for requests whose prefill is
        not finished: vLLM finishes a pooling request on its first non-None
        output, so a chunked LAST prefill must not emit an early row.
        """
        end_index = start_index + num_reqs
        req_ids = self.input_batch.req_ids[start_index:end_index]
        num_scheduled_tokens_np = np.array(
            [scheduler_output.num_scheduled_tokens[req_id] for req_id in req_ids],
            dtype=np.int32,
        )
        num_computed_np = np.asarray(
            self.input_batch.num_computed_tokens_cpu[start_index:end_index]
        )
        prompt_lens_np = np.array(
            [self.requests[req_id].num_prompt_tokens for req_id in req_ids],
            dtype=np.int64,
        )
        finished_np = (num_computed_np + num_scheduled_tokens_np) == prompt_lens_np

        spec = self._static_pooler_spec
        default_layout = layout_plan is None or (
            getattr(layout_plan, "kind", SequenceLayoutKind.ALL)
            is SequenceLayoutKind.ALL
            and getattr(layout_plan, "logits_indices_cpu", None) is None
        )
        if (
            spec is not None
            and default_layout
            and hidden_states.shape[0] == num_tokens_padded
        ):
            static_inputs = build_static_pool_inputs(
                spec,
                [self.requests[req_id].pooling_params for req_id in req_ids],
                prompt_lens_np,
                num_computed_np,
                num_scheduled_tokens_np,
                num_tokens_padded,
                padded_num_reqs,
                self.device,
                last_token_idx=logits_indices,
            )
            if static_inputs is not None:
                # Skip the pooler and its D2H when nothing finished this step.
                padded = (
                    static_pool(hidden_states, static_inputs, spec)
                    if static_inputs.finished.any()
                    else None
                )
                return StaticPoolerChunkOutput(
                    padded=padded,
                    num_reqs=static_inputs.num_reqs,
                    finished=static_inputs.finished,
                    out_dims=static_inputs.out_dims,
                )

        # Eager fallback. The metadata is sliced to this chunk so it matches
        # the chunk-sized cursor built below.
        pooling_metadata = self.input_batch.get_pooling_metadata()[
            start_index:end_index
        ]
        total_scheduled_tokens = int(num_scheduled_tokens_np.sum())
        unpadded_hidden_states = hidden_states[:total_scheduled_tokens]
        num_scheduled_tokens_cpu = torch.from_numpy(num_scheduled_tokens_np)
        seq_lens_cpu = (
            self.input_batch.num_computed_tokens_cpu_tensor[start_index:end_index]
            + num_scheduled_tokens_cpu
        )
        pooling_metadata.build_pooling_cursor(
            num_scheduled_tokens_np=num_scheduled_tokens_np,
            seq_lens_cpu=seq_lens_cpu,
            device=self.device,
        )
        pooler_output = cast(VllmModelForPooling, self.model).pooler(
            hidden_states=unpadded_hidden_states,
            pooling_metadata=pooling_metadata,
        )
        return gate_unfinished(pooler_output, finished_np)

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        if self.spec_decode_manager is None:
            return None
        return self.spec_decode_manager.take_draft_token_ids()

    def _get_sampling_generator(self) -> torch.Generator:
        """Return the dedicated non-greedy sampling generator, seeded once.

        Seeded lazily on first use from ``model_config.seed`` -- the same value
        on every worker -- then advanced naturally by the draws (never reseeded
        per step). A replica's TP ranks run in lockstep (same ``SchedulerOutput``
        -> same bucketed draw shapes each step), so with the same seed they stay
        at the same offset in the stream and sample identical tokens -- the
        property spec decode needs to keep the TP ranks from diverging. (DP
        replicas share the same base sequence but draw at their own pace on
        independent request streams, so they decorrelate, which is fine.)
        """
        if self._sampling_generator is None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(self.model_config.seed or 0))
            self._sampling_generator = gen
        return self._sampling_generator

    @torch.no_grad()
    def _update_mamba_slot_read_offsets(
        self,
        indices_per_group: list[torch.Tensor] | None,
        next_tokens: torch.Tensor | None,
        num_reqs: int,
    ) -> None:
        """Scatter this chunk's mamba read offsets into the slot-indexed buffer.

        Each entry holds one mamba group's base slot per batch position for
        the chunk (padded tail = slot 0, the null block, so its writes are
        harmless); all groups get the same offsets, since the buffer is
        indexed by slot/block id and groups allocate distinct ones. The
        compact pool shares one slot tensor across groups and so passes a
        single-element list.

        The offset is `num_accepted - 1` derived from the rejection-sampler
        output for verify chunks, and 0 for non-spec chunks (prefill / plain
        decode) — which also resets a group's offset after prefill. The next
        step's GDN kernel resumes each request from checkpoint `offset` of
        its state block (the checkpoint of its last accepted token).
        """
        if self.mamba_slot_read_offsets is None or not indices_per_group:
            return
        if (
            next_tokens is not None
            and envs.VLLM_TPU_FUSED_READ_OFFSET_UPDATE
            and self.mamba_slot_read_offsets.device.type == "tpu"
        ):
            _update_read_offsets_compiled(
                self.mamba_slot_read_offsets,
                list(indices_per_group),
                next_tokens,
                self._num_reqs_tensor(num_reqs),
            )
            return
        indices_per_group = _flat_mamba_groups(indices_per_group)
        offsets = torch.zeros(
            indices_per_group[0].shape[0],
            dtype=torch.int32,
            device=indices_per_group[0].device,
        )
        if next_tokens is not None:
            # num_valid = accepted drafts + 1 (bonus); the checkpoint of the
            # last accepted token is at offset num_valid - 1.
            num_valid = (
                (next_tokens[:num_reqs] != INVALID_TOKEN_ID).sum(dim=1).to(torch.int32)
            )
            offsets[:num_reqs] = (num_valid - 1).clamp(min=0)
        if len(indices_per_group) == 1:
            self.mamba_slot_read_offsets.index_put_(
                (indices_per_group[0].long(),), offsets
            )
        else:
            all_indices = torch.cat(indices_per_group, dim=0).long()
            all_offsets = offsets.repeat(len(indices_per_group))
            self.mamba_slot_read_offsets.index_put_((all_indices,), all_offsets)

    def _num_reqs_tensor(self, num_reqs: int) -> torch.Tensor:
        """A cached 0-d int64 device tensor holding `num_reqs` (read-only), so
        the per-step read-offset update does not upload a fresh scalar."""
        cache = getattr(self, "_num_reqs_device", None)
        if cache is None:
            cache = {}
            self._num_reqs_device = cache
        t = cache.get(num_reqs)
        if t is None:
            t = torch.tensor(num_reqs, dtype=torch.int64, device=self.device)
            cache[num_reqs] = t
        return t

    def _mamba_state_index_groups(self) -> list[torch.Tensor] | None:
        """This chunk's mamba state slot/block ids, one tensor per group.

        The compact pool shares one slot tensor across every mamba group, so
        it yields a single-element list; the unified pool allocates a
        distinct state block per group and the group builders collect them
        during the metadata build.
        """
        ctx = self._attn_metadata_builder_ctx
        if self.mamba_slot_read_offsets is None or ctx is None:
            return None
        if ctx.mamba_state_indices is not None:
            return [ctx.mamba_state_indices]
        return ctx.unified_mamba_state_indices

    @torch.no_grad()
    def _reset_read_offsets_for_new_requests(
        self, start_index: int, num_reqs: int
    ) -> None:
        """Zero the read offset when a request acquires new state storage.

        `mamba_slot_read_offsets` is indexed by slot/block id, but a slot
        outlives the request that wrote it. Releasing state mid-verify-window
        leaves `num_accepted - 1` behind for the next owner:

          * compact -- `_build_mamba_state_indices` returns the slot to
            `_free_mamba_slots` and pops it for a new req_id;
          * unified -- vLLM's block manager frees the state block and
            reallocates it.

        A unified-pool request merely unscheduled for a step still owns its
        blocks and must retain its checkpoint on reentry. Track it through
        `self.requests`, not batch membership. `_update_states` invalidates
        finished/preempted/resumed owners, including immediate ID reuse; the
        compact allocator invalidates reclaimed slots.

        Nothing else clears the entry. `_update_mamba_slot_read_offsets`
        only covers requests already in the batch and runs *after* the
        forward, and the seed-copy migration is doubly gated (align mode
        and the unified layout), so it never runs for a compact/`none`
        deployment at all. The new owner's first forward would then resume
        from a checkpoint belonging to the previous conversation — silent
        GDN state corruption, not a crash.

        Under EP-DP lockstep the scatter is issued every step, whether or
        not any request is new. Every rank must run the same device program,
        and which requests are new is rank-local: an early return on
        "nothing to reset" makes one rank skip device work its peers
        perform, they fall out of step, and the next collective deadlocks.
        The mask makes an all-old batch a no-op instead — already-seen
        requests and padded positions are redirected to slot 0, the null
        block, whose offset is 0 regardless.

        Without lockstep, the ranks running this program are one engine's
        TP ranks, which all receive the same SchedulerOutput, so an all-old
        batch is all-old on every rank and they skip the device work
        together. On most decode steps that saves the flag upload and the
        reset program, plus the stack of the per-group indices when there is
        more than one mamba group.
        """
        if self.mamba_slot_read_offsets is None:
            return
        groups = self._mamba_state_index_groups()
        if not groups:
            return
        stacks = None
        if any(g.ndim == 2 for g in groups):
            # VLLM_TPU_STAGED_WALK_STACKED: already [G, width] per class.
            stacks = groups
            groups = [g[0] if g.ndim == 2 else g for g in groups[:1]]
        req_ids = self.input_batch.req_ids
        self._mamba_offset_seeded.intersection_update(self.requests)

        width = groups[0].shape[0]
        keep, keep_dev, null = self._read_offset_reset_scratch(width, groups[0].device)
        keep.zero_()
        any_new = False
        for i in range(min(num_reqs, max(0, len(req_ids) - start_index))):
            req_id = req_ids[start_index + i]
            if req_id is None or i >= width:
                continue
            if req_id not in self._mamba_offset_seeded:
                self._mamba_offset_seeded.add(req_id)
                keep[i] = True
                any_new = True
        # Skip only when no rank can disagree; see the docstring.
        if not any_new and not self._dp_lockstep_enabled():
            return
        keep_dev.copy_(keep, non_blocking=True)
        # Stack groups and reset offsets across all groups in one compiled program.
        if stacks is not None:
            stacked = (
                torch.cat([g if g.ndim == 2 else g.unsqueeze(0) for g in stacks])
                if len(stacks) > 1
                else stacks[0]
            )
        else:
            stacked = (
                torch.stack(groups) if len(groups) > 1 else groups[0].unsqueeze(0)
            )
        _reset_read_offsets(self.mamba_slot_read_offsets, keep_dev, stacked, null)

    def _read_offset_reset_scratch(
        self, width: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reusable `(keep_cpu, keep_dev, null)` of length `width`.

        `_reset_read_offsets_for_new_requests` runs on every step, so its
        working set is allocated once per width rather than per step. Width
        is the padded batch bucket, so this holds one entry per bucket —
        a handful for the life of the process. `null` is a 0-d zero that
        broadcasts in the `torch.where`, replacing a full-width
        `zeros_like` per mamba group per step.
        """
        assert self.mamba_slot_read_offsets is not None
        key = (width, str(device))
        entry = self._read_offset_scratch.get(key)
        if entry is None:
            entry = (
                torch.zeros(width, dtype=torch.bool),
                torch.zeros(width, dtype=torch.bool, device=device),
                torch.zeros((), dtype=torch.int32, device=device),
            )
            self._read_offset_scratch[key] = entry
        return entry

    def _greedy_sample(self, logits: torch.Tensor) -> torch.Tensor:
        """argmax logits, only used when `all_greedy` is True."""
        dummy = torch.empty((1, 1), dtype=logits.dtype, device=logits.device)
        return self.sample_from_logits_func(
            logits,
            dummy,
            dummy,
            torch.empty((1, 1), dtype=torch.int32, device=logits.device),
            torch.empty((1, 1), dtype=torch.float32, device=logits.device),
            all_greedy=True,
        )

    def _sample_spec_verify_chunk(
        self,
        logits: torch.Tensor,
        md: SpecDecodeMetadata,
        grammar_output: "GrammarOutput | None",
        scheduler_output: "SchedulerOutput",
        cur_start_idx: int,
        cur_end_idx: int,
        all_greedy: bool,
        sampling_generator: torch.Generator | None,
        top_tokens: bool = False,
        candidates: bool = False,
        check_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Bonus-token sampling + draft rejection for one spec-verify chunk.

        Returns the rejection sampler's [num_reqs, 1 + num_spec_tokens]
        selected tokens for the chunk. With ``top_tokens``, ``logits`` holds
        each row's greedy token instead; with ``candidates``, each row's
        vocabulary-shard candidates.
        """
        assert md.draft_token_ids is not None, "deferred draft_token_ids never filled"
        if isinstance(logits, VocabShardLogits):
            return self._sample_spec_verify_candidates(
                logits.local, md, cur_start_idx, cur_end_idx, sampling_generator
            )
        if candidates:
            assert grammar_output is None and not all_greedy
            return self._sample_spec_verify_shard_candidates(
                logits, md, cur_start_idx, cur_end_idx, sampling_generator, check_logits
            )
        if top_tokens:
            assert self.rejection_sampler is not None
            assert self.speculative_config is not None
            bonus_token_ids, target_argmax = self.spec_bonus_and_target_tokens(
                logits, md.bonus_logits_indices, md.target_logits_indices
            )
            return self.rejection_sampler(
                draft_token_ids=md.draft_token_ids,
                num_draft_tokens=md.draft_lengths,
                target_logits=None,
                bonus_token_ids=bonus_token_ids,
                segment_ids=md.segment_ids,
                group_indices=md.group_indices,
                max_draft_tokens=self.speculative_config.num_speculative_tokens,
                accept_u=(
                    torch.rand(
                        md.draft_token_ids.shape,
                        dtype=torch.float32,
                        device=logits.device,
                        generator=sampling_generator,
                    )
                    if self.rejection_sampler.synthetic_mode
                    else None
                ),
                target_argmax=target_argmax,
            )
        if (
            envs.VLLM_TPU_VERIFY_FUSED
            and not all_greedy
            and grammar_output is None
            and logits.device.type == "tpu"
        ):
            return self._sample_spec_verify_fused(
                logits, md, cur_start_idx, cur_end_idx, sampling_generator
            )
        req_temperatures = req_top_k = req_top_p = None
        topk_candidates = 0
        if all_greedy and grammar_output is None:
            bonus_token_ids, target_logits = self.spec_bonus_and_target_logits(
                logits, md.bonus_logits_indices, md.target_logits_indices
            )
        else:
            bonus_logits, target_logits = self.spec_gather_bonus_and_target_logits(
                logits, md.bonus_logits_indices, md.target_logits_indices
            )
            host_phases.mark("vfy_gather")
            if grammar_output is not None:
                target_logits, bonus_logits = (
                    self.structured_decoding_manager.mask_spec_logits(
                        target_logits,
                        bonus_logits,
                        grammar_output,
                        scheduler_output.scheduled_spec_decode_tokens,
                        md.draft_lengths_cpu,
                        cur_start_idx,
                        cur_end_idx,
                    )
                )
                assert target_logits is not None
            if all_greedy:
                bonus_token_ids = self._greedy_sample(bonus_logits).view(-1)
            else:
                req_temperatures, req_top_k, req_top_p = (
                    self._build_padded_sampling_params(
                        cur_start_idx, cur_end_idx, bonus_logits
                    )
                )
                topk_candidates = self._sampler_topk_candidates(
                    cur_start_idx, cur_end_idx, grammar_output
                )
                if (
                    topk_candidates
                    and not self._separate_candidates_verify_warm_needed()
                ):
                    # Unreachable by construction; a hit means the warmup
                    # skipped a graph this step now compiles.
                    logger.error_once(
                        "RS_WARMUP_SKIP_SEPARATE_CANDIDATES: separate candidates "
                        "verify reached at runtime (it was not warmed)"
                    )
                host_phases.mark("vfy_params")
                bonus_u = torch.rand_like(
                    bonus_logits, dtype=torch.float32, generator=sampling_generator
                )
                bonus_token_ids = self.sample_from_logits_func(
                    bonus_logits,
                    req_temperatures,
                    bonus_u,
                    req_top_k,
                    req_top_p,
                    all_greedy=False,
                    topk_candidates=topk_candidates,
                ).view(-1)
                host_phases.mark("vfy_bonus_sample")
        accept_u = None
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        if self.rejection_sampler.synthetic_mode or not all_greedy:
            accept_u = torch.rand(
                md.draft_token_ids.shape,
                dtype=torch.float32,
                device=target_logits.device,
                generator=sampling_generator,
            )
        if all_greedy:
            return self.rejection_sampler(
                draft_token_ids=md.draft_token_ids,
                num_draft_tokens=md.draft_lengths,
                target_logits=target_logits,
                bonus_token_ids=bonus_token_ids,
                segment_ids=md.segment_ids,
                group_indices=md.group_indices,
                max_draft_tokens=self.speculative_config.num_speculative_tokens,
                accept_u=accept_u,
            )
        assert accept_u is not None
        assert req_temperatures is not None
        assert req_top_k is not None
        assert req_top_p is not None
        recover_u = torch.rand_like(
            target_logits, dtype=torch.float32, generator=sampling_generator
        )
        host_phases.mark("vfy_rand")
        return self.rejection_sampler(
            draft_token_ids=md.draft_token_ids,
            num_draft_tokens=md.draft_lengths,
            target_logits=target_logits,
            bonus_token_ids=bonus_token_ids,
            segment_ids=md.segment_ids,
            group_indices=md.group_indices,
            max_draft_tokens=self.speculative_config.num_speculative_tokens,
            temperatures=req_temperatures[md.segment_ids],
            top_k=req_top_k[md.segment_ids],
            top_p=req_top_p[md.segment_ids],
            accept_u=accept_u,
            recover_u=recover_u,
            do_sampling=True,
            topk_candidates=topk_candidates,
            candidates_only=self._sampler_candidates_only(topk_candidates),
        )

    def _ro_ingraph_warmed_for(
        self, groups: list[torch.Tensor], call_args: tuple, logits_blocks: int
    ) -> bool:
        """VLLM_TPU_VERIFY_RO_INGRAPH: whether this step's verify + scatter
        program was compiled by `_precompile_verify_ro_ingraph`. Before that
        pass has run (the real spec-decode warmup), record the slot-group
        layout the step produced, which the pass then compiles at every
        bucket and width, and answer no. After it, an unwarmed key logs one
        WARNING and answers no, so the step keeps the fold/separate path
        instead of compiling mid-serve."""
        warmed = self.__dict__.get("_ro_ingraph_warmed")
        if warmed is None:
            self.__dict__.setdefault("_ro_ingraph_structures", set()).add(
                _ro_ingraph_structure(groups)
            )
            self.__dict__.setdefault("_ro_ingraph_widths", set()).add(
                int(groups[0].shape[-1])
            )
            return False
        key = _ro_ingraph_key(groups, call_args, logits_blocks)
        if key in warmed:
            if not self.__dict__.get("_verify_ro_ingraph_logged"):
                self._verify_ro_ingraph_logged = True
                logger.info(
                    "VERIFY_RO_INGRAPH: verify and the read-offset scatter in one "
                    "program (%d slot groups of shape %s)",
                    len(groups),
                    [tuple(g.shape) for g in groups],
                )
            return True
        missed = self.__dict__.setdefault("_ro_ingraph_missed", set())
        if key not in missed:
            missed.add(key)
            logger.warning(
                "VERIFY_RO_INGRAPH: key %s was not warmed; these steps keep the "
                "%s path (%d unwarmed keys so far)",
                key,
                "eager fold"
                if envs.VLLM_TPU_VERIFY_FUSED_READ_OFFSETS
                else "separate scatter",
                len(missed),
            )
        return False

    def _sample_spec_verify_fused(
        self,
        logits: torch.Tensor,
        md: SpecDecodeMetadata,
        cur_start_idx: int,
        cur_end_idx: int,
        sampling_generator: torch.Generator | None,
    ) -> torch.Tensor:
        """`_sample_spec_verify_chunk`'s non-greedy branch as one program
        (`_verify_fused_impl`). The three uniform draws stay eager, with the
        shapes, dtype and order of the separate path, so the random stream
        and the selected tokens are the same."""
        assert md.draft_token_ids is not None
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        padded_num_reqs = md.bonus_logits_indices.shape[0]
        vocab = logits.shape[-1]
        temps, top_k, top_p = self._padded_sampling_params_fast(
            cur_start_idx, cur_end_idx, padded_num_reqs, logits.dtype, logits.device
        )
        topk_candidates = self._sampler_topk_candidates(
            cur_start_idx, cur_end_idx, None
        )
        host_phases.mark("vfy_params")
        one_draw = envs.VLLM_TPU_VERIFY_ONE_DRAW
        flat_u = None
        if one_draw:
            # One flat draw in the separate draws' order, split inside the
            # program (`_verify_fused_one_draw_impl`). The views below feed
            # only the VERIFY_FUSED_CHECK reference.
            accept_shape = tuple(md.draft_token_ids.shape)
            recover_rows = md.target_logits_indices.shape[0]
            flat_u = torch.rand(
                (
                    _verify_uniforms_count(
                        padded_num_reqs, vocab, accept_shape, recover_rows
                    ),
                ),
                dtype=torch.float32,
                device=logits.device,
                generator=sampling_generator,
            )
            bonus_u, accept_u, recover_u = _split_verify_uniforms(
                flat_u, padded_num_reqs, vocab, accept_shape, recover_rows
            )
            if not getattr(self, "_verify_one_draw_logged", False):
                self._verify_one_draw_logged = True
                logger.info(
                    "VERIFY_ONE_DRAW: one uniform draw of %d values per fused "
                    "verify (rows %d, vocab %d, accept %s, recover rows %d)",
                    flat_u.shape[0],
                    padded_num_reqs,
                    vocab,
                    accept_shape,
                    recover_rows,
                )
        else:
            bonus_u = torch.rand(
                (padded_num_reqs, vocab),
                dtype=torch.float32,
                device=logits.device,
                generator=sampling_generator,
            )
            accept_u = torch.rand(
                md.draft_token_ids.shape,
                dtype=torch.float32,
                device=logits.device,
                generator=sampling_generator,
            )
            recover_u = torch.rand(
                (md.target_logits_indices.shape[0], vocab),
                dtype=torch.float32,
                device=logits.device,
                generator=sampling_generator,
            )
        host_phases.mark("vfy_rand")
        args = (
            logits,
            md.bonus_logits_indices,
            md.target_logits_indices,
            temps,
            top_k,
            top_p,
            bonus_u,
            accept_u,
            recover_u,
            md.draft_token_ids,
            md.draft_lengths,
            md.segment_ids,
            md.group_indices,
            self.rejection_sampler.synthetic_conditional_rates,
            self.speculative_config.num_speculative_tokens,
            self.rejection_sampler.synthetic_mode,
            topk_candidates,
            self._sampler_candidates_only(topk_candidates),
        )
        logits_blocks = self._sampler_logits_blocks() if flat_u is not None else 0
        if flat_u is not None:
            call_args = (*args[:6], flat_u, *args[9:])

            one_draw_fn = (
                _direct(_verify_fused_one_draw_compiled, "verify_one_draw")
                if envs.VLLM_TPU_VERIFY_DIRECT_EXEC
                else _verify_fused_one_draw_compiled
            )

            def verify(*extra):
                if logits_blocks:
                    num_reqs_arg = extra[0] if extra else None
                    return one_draw_fn(*call_args, num_reqs_arg, logits_blocks)
                return one_draw_fn(*call_args, *extra)

        else:

            fused_fn = (
                _direct(_verify_fused_compiled, "verify_fused")
                if envs.VLLM_TPU_VERIFY_DIRECT_EXEC
                else _verify_fused_compiled
            )

            def verify(*extra):
                return fused_fn(*args, *extra)

        ro_groups, ro_num_reqs = self._fused_read_offsets
        fold_ro = (
            envs.VLLM_TPU_VERIFY_FUSED_READ_OFFSETS
            and self.mamba_slot_read_offsets is not None
            and bool(ro_groups)
            and envs.VLLM_TPU_FUSED_READ_OFFSET_UPDATE
            and _on_tpu(self.mamba_slot_read_offsets)
        )
        # With VERIFY_FUSED_READ_OFFSETS on too, the in-graph scatter takes
        # precedence over the eager one (same values), but only at a key the
        # warmup compiled; any other key keeps the fold/separate path rather
        # than compiling mid-serve.
        ingraph_ro = bool(
            envs.VLLM_TPU_VERIFY_RO_INGRAPH
            and flat_u is not None
            and self.mamba_slot_read_offsets is not None
            and ro_groups
            and envs.VLLM_TPU_FUSED_READ_OFFSET_UPDATE
            and _on_tpu(self.mamba_slot_read_offsets)
        ) and self._ro_ingraph_warmed_for(list(ro_groups), call_args, logits_blocks)
        if ingraph_ro and logits_blocks:
            out = (
                _direct(_verify_one_draw_ro_lb_compiled, "verify_ro_lb")
                if envs.VLLM_TPU_VERIFY_DIRECT_EXEC
                else _verify_one_draw_ro_lb_compiled
            )(
                self.mamba_slot_read_offsets,
                list(ro_groups),
                self._num_reqs_tensor(ro_num_reqs),
                logits_blocks,
                *call_args,
            )
            self._fused_read_offsets_applied = True
        elif ingraph_ro:
            out = (
                _direct(_verify_one_draw_ro_compiled, "verify_ro")
                if envs.VLLM_TPU_VERIFY_DIRECT_EXEC
                else _verify_one_draw_ro_compiled
            )(
                self.mamba_slot_read_offsets,
                list(ro_groups),
                self._num_reqs_tensor(ro_num_reqs),
                *call_args,
            )
            self._fused_read_offsets_applied = True
        elif fold_ro:
            out, row_offsets = verify(self._num_reqs_tensor(ro_num_reqs))
            # Pad/truncate to the slot groups' width and scatter eagerly, instead
            # of a compiled program that mutates the slot buffer (and its aot
            # mutation epilogue). Padded rows' slots are the null block.
            groups = _flat_mamba_groups(list(ro_groups))
            width = groups[0].shape[0]
            rows = row_offsets.shape[0]
            vals = (
                row_offsets[:width]
                if rows >= width
                else torch.nn.functional.pad(row_offsets, (0, width - rows))
            ).to(self.mamba_slot_read_offsets.dtype)
            if len(groups) > 1:
                idx = torch.cat(groups, dim=0).long()
                vals = vals.repeat(len(groups))
            else:
                idx = groups[0].long()
            ref_buf = (
                self.mamba_slot_read_offsets.clone()
                if self._verify_fused_checks_left > 0
                else None
            )
            self.mamba_slot_read_offsets.index_put_((idx,), vals)
            self._fused_read_offsets_applied = True
            if ref_buf is not None:
                # Check: the separate program's scatter on a copy must match.
                _update_read_offsets_impl(
                    ref_buf, groups, out, self._num_reqs_tensor(ro_num_reqs)
                )
                ro_mism = (ref_buf != self.mamba_slot_read_offsets).sum()
                self._verify_fused_ro_mismatches = (
                    ro_mism
                    if self._verify_fused_ro_mismatches is None
                    else self._verify_fused_ro_mismatches + ro_mism
                )
        else:
            out = verify()
        if self._verify_fused_checks_left > 0:
            self._check_verify_fused(out, args)
        return out

    def _sample_spec_verify_shard_candidates(
        self,
        candidates: torch.Tensor,
        md: SpecDecodeMetadata,
        cur_start_idx: int,
        cur_end_idx: int,
        sampling_generator: torch.Generator | None,
        check_logits: torch.Tensor | None,
    ) -> torch.Tensor:
        """`_sample_spec_verify_fused` on vocabulary-shard candidates
        (VLLM_TPU_VERIFY_SHARD_TOPK): the bonus and recovery uniforms are drawn
        per candidate, in the fused path's order."""
        assert md.draft_token_ids is not None
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        assert self._shard_tie_counts is not None
        padded_num_reqs = md.bonus_logits_indices.shape[0]
        width = self._shard_topk
        temps, top_k, top_p = self._padded_sampling_params_fast(
            cur_start_idx,
            cur_end_idx,
            padded_num_reqs,
            self._hidden_states_dtype,
            candidates.device,
        )
        host_phases.mark("vfy_params")
        bonus_u, accept_u, recover_u = self._draw_verify_uniforms(
            (padded_num_reqs, width),
            md.draft_token_ids.shape,
            (md.target_logits_indices.shape[0], width),
            candidates.device,
            sampling_generator,
        )
        host_phases.mark("vfy_rand")
        verify_cand_fn = (
            _direct(_verify_candidates_compiled, "verify_candidates")
            if envs.VLLM_TPU_VERIFY_DIRECT_EXEC
            else _verify_candidates_compiled
        )
        out, self._shard_tie_counts = verify_cand_fn(
            candidates,
            md.bonus_logits_indices,
            md.target_logits_indices,
            temps,
            top_k,
            top_p,
            bonus_u,
            accept_u,
            recover_u,
            md.draft_token_ids,
            md.draft_lengths,
            md.segment_ids,
            md.group_indices,
            self.rejection_sampler.synthetic_conditional_rates,
            self._shard_tie_counts,
            self.speculative_config.num_speculative_tokens,
            self.rejection_sampler.synthetic_mode,
            width,
        )
        if check_logits is not None:
            self._check_shard_candidates(
                check_logits,
                candidates,
                out,
                md,
                temps,
                top_k,
                top_p,
                (bonus_u, accept_u, recover_u),
                cur_start_idx,
                cur_end_idx,
            )
        return out

    def _check_shard_candidates(
        self,
        logits: torch.Tensor,
        candidates: torch.Tensor,
        selected: torch.Tensor,
        md: SpecDecodeMetadata,
        temps: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        uniforms: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        cur_start_idx: int,
        cur_end_idx: int,
    ) -> None:
        """VLLM_TPU_VERIFY_SHARD_CHECK: run the fused verify on the full logits
        with the candidate verify's uniforms and classify each difference
        (vocab_shard_verify.check_candidates_impl); log each (a), (b) and (d)
        row (up to 50 a chunk) and the running totals, with a summary line after
        the last check."""
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        assert md.draft_token_ids is not None
        num_reqs = cur_end_idx - cur_start_idx
        bonus_u, accept_u, recover_u = uniforms
        rows, emitted = _check_candidates_compiled(
            logits,
            candidates,
            selected,
            md.bonus_logits_indices,
            md.target_logits_indices,
            temps,
            top_k,
            top_p,
            bonus_u,
            accept_u,
            recover_u,
            md.draft_token_ids,
            md.draft_lengths,
            md.segment_ids,
            md.group_indices,
            self.rejection_sampler.synthetic_conditional_rates,
            torch.tensor(num_reqs, dtype=torch.int32).to(logits.device),
            self.speculative_config.num_speculative_tokens,
            self.rejection_sampler.synthetic_mode,
            self._sampler_topk_candidates(cur_start_idx, cur_end_idx, None),
            self._shard_topk,
        )
        rows = rows.cpu()
        emitted = emitted.cpu()
        col = {
            name: rows[:, i] for i, name in enumerate(vocab_shard_verify.CHECK_COLUMNS)
        }
        valid = col["valid"].bool()
        cls = col["cls"]
        totals = self._shard_check_totals
        degenerate = valid & (cls == vocab_shard_verify.CLS_DEGENERATE)
        totals["rows"] += int((valid & ~degenerate).sum())
        totals["a_target_kept"] += int((cls == vocab_shard_verify.CLS_TARGET).sum())
        totals["b_emitted_token"] += int(emitted[:, 0].sum())
        totals["c_bonus_boundary"] += int(
            (cls == vocab_shard_verify.CLS_BONUS_BOUNDARY).sum()
        )
        totals["d_bonus_other"] += int(
            (cls == vocab_shard_verify.CLS_BONUS_OTHER).sum()
        )
        totals["argmax_mismatch"] += int((col["argmax_mismatch"].bool() & valid).sum())
        totals["tie_flagged"] += int((col["tie_flag"].bool() & valid).sum())
        totals["degenerate_rows"] += int(degenerate.sum())
        totals["logit_mismatch_rows"] += int((col["logit_mismatch"] > 0).sum())
        totals["logit_mismatch_ids"] += int(col["logit_mismatch"].sum())
        totals["logit_max_steps"] = max(
            totals["logit_max_steps"], int(col["logit_max_steps"].max())
        )
        num_bonus = md.bonus_logits_indices.shape[0]
        report = (
            (cls == vocab_shard_verify.CLS_TARGET)
            | (cls == vocab_shard_verify.CLS_BONUS_OTHER)
            | (col["argmax_mismatch"].bool() & valid & ~degenerate)
        )
        for row in torch.nonzero(report).view(-1).tolist()[:50]:
            logger.warning(
                "VERIFY_SHARD_CHECK row=%d kind=%s cls=%d argmax_mismatch=%d "
                "tie_flag=%d kept_full=%d kept_candidates=%d band_err_ppm=%d "
                "logit_mismatch=%d logit_max_steps=%d diff_token=%d "
                "diff_p_full_ppm=%d diff_p_cand_ppm=%d diff_kept_full=%d "
                "diff_kept_cand=%d",
                row,
                "bonus" if row < num_bonus else "target",
                int(cls[row]),
                int(col["argmax_mismatch"][row]),
                int(col["tie_flag"][row]),
                int(col["kept_full"][row]),
                int(col["kept_candidates"][row]),
                int(col["band_err_ppm"][row]),
                int(col["logit_mismatch"][row]),
                int(col["logit_max_steps"][row]),
                int(col["diff_token"][row]),
                int(col["diff_p_full_ppm"][row]),
                int(col["diff_p_cand_ppm"][row]),
                int(col["diff_kept_full"][row]),
                int(col["diff_kept_cand"][row]),
            )
        for req in torch.nonzero(emitted[:, 0]).view(-1).tolist()[:50]:
            logger.warning("VERIFY_SHARD_CHECK emitted tokens differ request=%d", req)
        self._shard_checks_left -= 1
        done = envs.VLLM_TPU_VERIFY_SHARD_CHECK - self._shard_checks_left
        if done % 50 == 0 or self._shard_checks_left == 0:
            logger.info(
                "VERIFY_SHARD_CHECK%s chunks=%d %s",
                " summary" if self._shard_checks_left == 0 else "",
                done,
                " ".join(f"{k}={v}" for k, v in totals.items()),
            )

    def _check_verify_fused(self, fused: torch.Tensor, args: tuple) -> None:
        """VLLM_TPU_VERIFY_FUSED_CHECK: rerun the separate programs on the
        same inputs and uniforms, count mismatching positions on device, and
        log the running counts every 500 checks. The first
        VLLM_TPU_VERIFY_FUSED_CHECK_FAULT checks perturb the compared copy
        only (a positive control that must be caught); the rest must be
        clean. The reference always runs the full-vocab rejection sampler, so
        with VLLM_TPU_SAMPLER_CANDIDATES_ONLY the check also proves the
        candidates-only path."""
        (
            logits,
            bonus_idx,
            target_idx,
            temps,
            top_k,
            top_p,
            bonus_u,
            accept_u,
            recover_u,
            draft_token_ids,
            draft_lengths,
            segment_ids,
            group_indices,
            _rates,
            max_draft_tokens,
            _synthetic,
            topk_candidates,
            _candidates_only,
        ) = args
        assert self.rejection_sampler is not None
        bonus_logits, target_logits = self.spec_gather_bonus_and_target_logits(
            logits, bonus_idx, target_idx
        )
        bonus = self.sample_from_logits_func(
            bonus_logits,
            temps,
            bonus_u,
            top_k,
            top_p,
            all_greedy=False,
            topk_candidates=topk_candidates,
        ).view(-1)
        ref = self.rejection_sampler(
            draft_token_ids=draft_token_ids,
            num_draft_tokens=draft_lengths,
            target_logits=target_logits,
            bonus_token_ids=bonus,
            segment_ids=segment_ids,
            group_indices=group_indices,
            max_draft_tokens=max_draft_tokens,
            temperatures=temps[segment_ids],
            top_k=top_k[segment_ids],
            top_p=top_p[segment_ids],
            accept_u=accept_u,
            recover_u=recover_u,
            do_sampling=True,
            topk_candidates=topk_candidates,
        )
        faulted = (
            self._verify_fused_checks_done < envs.VLLM_TPU_VERIFY_FUSED_CHECK_FAULT
        )
        compared = fused
        if faulted:
            compared = fused.clone()
            compared[0, 0] = compared[0, 0] + 1
        mismatches = (compared != ref).sum().to(torch.int64)
        # [clean mismatched positions, faulted checks that were caught]
        delta = torch.stack(
            [
                mismatches * (0 if faulted else 1),
                (mismatches > 0).to(torch.int64) * (1 if faulted else 0),
            ]
        )
        self._verify_fused_mismatches = (
            delta
            if self._verify_fused_mismatches is None
            else self._verify_fused_mismatches + delta
        )
        self._verify_fused_checks_left -= 1
        self._verify_fused_checks_done += 1
        if (
            self._verify_fused_checks_done % 500 == 0
            or self._verify_fused_checks_left == 0
        ):
            clean, caught = self._verify_fused_mismatches.tolist()
            ro = (
                -1
                if self._verify_fused_ro_mismatches is None
                else int(self._verify_fused_ro_mismatches.item())
            )
            logger.info(
                "VERIFY_FUSED_CHECK checks=%d clean_mismatched_positions=%d "
                "faulted_checks=%d faulted_caught=%d read_offset_mismatches=%d",
                self._verify_fused_checks_done,
                clean,
                min(
                    self._verify_fused_checks_done,
                    envs.VLLM_TPU_VERIFY_FUSED_CHECK_FAULT,
                ),
                caught,
                ro,
            )

    @torch.no_grad()
    @_pp_step
    def sample_tokens(
        self, grammar_output: "GrammarOutput | None"
    ) -> ModelRunnerOutput | AsyncTPUModelRunnerOutput:
        if self.execute_model_state is None:
            if not self._pp_is_last:
                return self._sample_tokens_pp_intermediate_stage()
            # Nothing to do, output isn't used.
            return None  # type: ignore[return-value]

        state = self.execute_model_state
        scheduler_output = state.scheduler_output
        self.execute_model_state = None
        host_phases.mark("between_execute_and_sample")

        # Used to keep rand draws consistent across TP ranks.
        sampling_generator = self._get_sampling_generator()

        # Hand the per-chunk draft inputs to the drafter.
        if self._is_async_drafter:
            self._async_drafter.draft_chunks = state.draft_chunks

        # Prepare inputs, the requests might be split into multiple
        # executions, combine the result of each execution.

        max_num_logprobs = self.input_batch.max_num_logprobs
        if max_num_logprobs == -1:
            raise NotImplementedError(
                "TPU runner does not support full logprobs (`logprobs=-1`) "
                "with the merged vLLM v1 sampler path yet."
            )
        needs_logprobs = max_num_logprobs is not None
        # step_eligible keeps grammar and logprobs steps on the full logits.
        assert not state.top_tokens or (grammar_output is None and not needs_logprobs)

        # Per-chunk bucketed (padded) tensors plus their real (unpadded)
        # request counts; kept at bucketed shapes so the async D2H copy hits
        # a precompiled program. Host-side trim happens in AsyncTPUCopyState.
        combined_selected_tokens: list[torch.Tensor] = []
        combined_selected_tokens_real_lens: list[int] = []
        next_tokens_tpu_chunks: list[torch.Tensor] = []
        next_token_indices: dict[int, int] = {}
        next_tokens_tpu_offset = 0
        combined_logprobs: list[Any] = []
        # Spec step only: per-chunk logprobs, filtered to the accepted tokens
        # once they reach the host (AsyncTPUModelRunnerOutput.get_output).
        spec_logprobs_chunks: list[SpecLogprobsChunk] = []

        # True if the step has drafts to verify (a request carried drafts in
        # from the previous step). Not the same as self.speculative_config, the
        # static "spec configured" flag: on prefill/first-decode steps spec is
        # configured but no drafts exist yet, so is_spec_step is False there.
        is_spec_step = any(md is not None for md in state.spec_decode_metadata_list)
        if state.top_tokens:
            greedy_top_tokens.log_step_path(is_spec_step, self.input_batch.req_ids)
        # Per-chunk mamba slot ids (hybrid + spec decode only; None entries
        # otherwise) for the read-offset scatter after sampling.
        mamba_idx_list = state.mamba_state_indices_list or [None] * len(
            state.logits_list
        )
        boundary_plans = state.mamba_boundary_plans or [None] * len(state.logits_list)
        # Per-chunk device rejection outputs, kept for the async-spec
        # producer below.
        next_tokens_per_chunk: list[torch.Tensor] = []
        if self.is_pooling_model:
            req_ids = cast(
                list[str], self.input_batch.req_ids[: self.input_batch.num_reqs]
            )
            self._update_num_xla_graphs("pooling_step")
        elif is_spec_step:
            cur_start_idx = 0
            all_greedy = self.input_batch.all_greedy
            candidate_chunks = state.candidate_chunks or [False] * len(
                state.logits_list
            )
            check_logits_list = state.check_logits_list or [None] * len(
                state.logits_list
            )
            for logits, num_reqs, md, mamba_indices, boundary_plan, candidates, check_logits in zip(
                state.logits_list,
                state.num_reqs_list,
                state.spec_decode_metadata_list,
                mamba_idx_list,
                boundary_plans,
                candidate_chunks,
                check_logits_list,
            ):
                cur_end_idx = cur_start_idx + num_reqs
                if md is not None:
                    host_phases.mark("sample_setup")
                    self._fused_read_offsets = (mamba_indices, num_reqs)
                    self._fused_read_offsets_applied = False
                    if envs.VLLM_TPU_CANDIDATE_VERIFY_RO and mamba_indices:
                        self._record_candidate_ro_layout(mamba_indices)

                    with self._stage_timing.stage("sample"):
                        next_tokens = self._sample_spec_verify_chunk(
                            logits,
                            md,
                            grammar_output,
                            scheduler_output,
                            cur_start_idx,
                            cur_end_idx,
                            all_greedy,
                            sampling_generator,
                            state.top_tokens,
                            candidates,
                            check_logits,
                        )
                    host_phases.mark("vfy_rejection")
                    combined_selected_tokens.append(next_tokens)
                    combined_selected_tokens_real_lens.append(num_reqs)
                    next_tokens_per_chunk.append(next_tokens)
                    if envs.VLLM_TPU_GLUE_FOLD and _glue_post_verify(
                        self, mamba_indices, next_tokens, num_reqs, md, state
                    ):
                        mamba_indices = None
                    if not self._fused_read_offsets_applied:
                        self._update_mamba_slot_read_offsets(
                            mamba_indices, next_tokens, num_reqs
                        )
                    self._copy_spec_boundary_states(boundary_plan, next_tokens)
                    host_phases.mark("spec_verify_and_read_offsets")
                    if needs_logprobs:
                        # Raw verify logits, one row per draft slot and bonus
                        # slot; each row paired with the token its slot chose.
                        row_tokens = self.spec_logprob_row_tokens(
                            next_tokens,
                            md.bonus_logits_indices,
                            md.draft_lengths,
                            md.final_logits_indices,
                        )
                        spec_logprobs_chunks.append(
                            SpecLogprobsChunk(
                                tensors=self.gather_logprobs(logits, row_tokens),
                                row_starts=np.concatenate(
                                    ([0], np.cumsum(md.draft_lengths_cpu + 1)[:-1])
                                ),
                            )
                        )
                else:
                    if grammar_output is not None:
                        _, logits = self.structured_decoding_manager.mask_spec_logits(
                            None,
                            logits,
                            grammar_output,
                            scheduler_output.scheduled_spec_decode_tokens,
                            None,
                            cur_start_idx,
                            cur_end_idx,
                        )
                    with self._stage_timing.stage("sample"):
                        if state.top_tokens:
                            selected = logits
                        elif all_greedy:
                            selected = self._greedy_sample(logits)
                        else:
                            temperatures_tpu, top_k_tpu, top_p_tpu = (
                                self._build_padded_sampling_params(
                                    cur_start_idx, cur_end_idx, logits
                                )
                            )
                            u = torch.rand_like(
                                logits,
                                dtype=torch.float32,
                                generator=sampling_generator,
                            )
                            selected = self.sample_from_logits_func(
                                logits,
                                temperatures_tpu,
                                u,
                                top_k_tpu,
                                top_p_tpu,
                                all_greedy=False,
                                topk_candidates=self._sampler_topk_candidates(
                                    cur_start_idx, cur_end_idx, grammar_output
                                ),
                            )
                    assert self.speculative_config is not None
                    padded = torch.full(
                        (
                            selected.shape[0],
                            self.speculative_config.num_speculative_tokens + 1,
                        ),
                        INVALID_TOKEN_ID,
                        dtype=selected.dtype,
                        device=selected.device,
                    )
                    padded[:, 0] = selected.view(-1)
                    combined_selected_tokens.append(padded)
                    combined_selected_tokens_real_lens.append(num_reqs)
                    next_tokens_per_chunk.append(padded)
                    if needs_logprobs:
                        spec_logprobs_chunks.append(
                            SpecLogprobsChunk(
                                tensors=self.gather_logprobs(logits, selected),
                                row_starts=np.arange(num_reqs),
                            )
                        )
                    # Non-verify chunk in a spec step: reset the read offsets
                    # (the latest state checkpoint is at the group base).
                    self._update_mamba_slot_read_offsets(mamba_indices, None, num_reqs)
                self._update_num_xla_graphs("spec_step")
                cur_start_idx = cur_end_idx
        else:
            cur_start_idx = 0
            req_ids = cast(
                list[str], self.input_batch.req_ids[: self.input_batch.num_reqs]
            )
            all_greedy = self.input_batch.all_greedy
            for logits, num_reqs, mamba_indices in zip(
                state.logits_list, state.num_reqs_list, mamba_idx_list
            ):
                cur_end_idx = cur_start_idx + num_reqs
                # Non-spec step (prefill / plain decode): reset the mamba
                # read offsets so the next step resumes from the group base.
                self._update_mamba_slot_read_offsets(mamba_indices, None, num_reqs)
                if grammar_output is not None:
                    logits = self.structured_decoding_manager.mask_logits(
                        logits, grammar_output, cur_start_idx, cur_end_idx
                    )
                with self._stage_timing.stage("sample"):
                    if state.top_tokens:
                        selected_token_ids = logits
                    elif all_greedy:
                        selected_token_ids = self._greedy_sample(logits)
                    else:
                        temperatures_tpu, top_k_tpu, top_p_tpu = (
                            self._build_padded_sampling_params(
                                cur_start_idx, cur_end_idx, logits
                            )
                        )
                        u = torch.rand_like(
                            logits, dtype=torch.float32, generator=sampling_generator
                        )
                        selected_token_ids = self.sample_from_logits_func(
                            logits,
                            temperatures_tpu,
                            u,
                            top_k_tpu,
                            top_p_tpu,
                            all_greedy=all_greedy,
                            topk_candidates=self._sampler_topk_candidates(
                                cur_start_idx, cur_end_idx, grammar_output
                            ),
                        )
                # NOTE (NickLucche) Use the original logits (before any penalties or
                # temperature scaling) for the top-k logprobs. We can't enforce it
                # due to recompilations outside torch.compiled code, so just make
                # sure `sample_from_logits` does not modify the logits in-place.
                logprobs = (
                    self.gather_logprobs(logits, selected_token_ids)
                    if needs_logprobs
                    else None
                )

                # Keep the bucketed (padded) tensor; trim happens on the host
                # inside AsyncTPUCopyState to avoid per-`num_reqs` recompiles.
                combined_selected_tokens.append(selected_token_ids)
                combined_selected_tokens_real_lens.append(num_reqs)
                if self.scheduler_config.async_scheduling:
                    next_tokens_tpu_chunks.append(selected_token_ids.view(-1))
                    for req_idx in range(cur_start_idx, cur_end_idx):
                        next_token_indices[req_idx] = (
                            next_tokens_tpu_offset + req_idx - cur_start_idx
                        )
                    next_tokens_tpu_offset += selected_token_ids.shape[0]
                if needs_logprobs:
                    assert logprobs is not None
                    sliced_logprobs = LogprobsTensors(
                        logprobs.logprob_token_ids[:num_reqs],
                        logprobs.logprobs[:num_reqs],
                        logprobs.selected_token_ranks[:num_reqs],
                        logprobs.cu_num_generated_tokens,
                    )
                    combined_logprobs.append(sliced_logprobs)

                self._update_num_xla_graphs("decoding_step")
                cur_start_idx = cur_end_idx

        # NOTE: current kv load and save get h2d/d2h copies involved.
        # Those copies are blocking. Once they become async., kv_save
        # should be called right after each single forward pass,
        # instead of the forwards of the entire input batch.
        logprobs = []
        if needs_logprobs and len(combined_logprobs):
            # TODO: concatenate the LogprobsTensors (torch) first, then
            # call .tolists() once to match the GPU path and avoid the
            # per-chunk numpy round-trip.
            combined_logprobs_lists = []
            for i in range(len(combined_logprobs)):
                logprobs = combined_logprobs[i].tolists()
                combined_logprobs_lists.append(logprobs)

            logprobs_lists = LogprobsLists(
                logprob_token_ids=np.concatenate(
                    [lp.logprob_token_ids for lp in combined_logprobs_lists]
                ),
                logprobs=np.concatenate(
                    [lp.logprobs for lp in combined_logprobs_lists]
                ),
                sampled_token_ranks=np.concatenate(
                    [lp.sampled_token_ranks for lp in combined_logprobs_lists]
                ),
            )
            logprobs = logprobs_lists

        host_phases.mark("sample_rest")
        discard_sampled_tokens_req_indices = []
        num_reqs = self.input_batch.num_reqs
        req_ids = cast(list[str], self.input_batch.req_ids[:num_reqs])

        request_seq_lens = []
        for i, req_id in enumerate(req_ids):
            assert req_id is not None
            req_state = self.requests[req_id]
            seq_len = (
                req_state.num_computed_tokens
                + scheduler_output.num_scheduled_tokens[req_id]
            )
            # Ignore the sampled token from the partial request.
            # Rewind the generator state as if the token was not sampled.
            if seq_len < req_state.num_tokens:
                generator = self.input_batch.generators.get(i)
                if generator is not None:
                    # This relies on cuda-specific torch-internal impl details
                    generator.set_offset(generator.get_offset() - 4)
                # Record the index of the request that should not be sampled,
                # so that we could clear the sampled tokens before returning.
                discard_sampled_tokens_req_indices.append(i)
            else:
                request_seq_lens.append((i, req_state, seq_len, req_id))

        host_phases.mark("sample_req_loop")
        next_tokens_tpu = None
        copy_state = None
        if combined_selected_tokens:
            with self._stage_timing.stage("sampled_token_d2h"):
                copy_state = AsyncTPUCopyState.from_device_chunks(
                    combined_selected_tokens,
                    combined_selected_tokens_real_lens,
                    spec_logprobs=spec_logprobs_chunks,
                )

        # The previous step's sampled-token copy completes only behind this
        # step's forward, so waiting on it here holds the draft's host-side
        # preparation and launch until the forward finishes. Nothing the
        # draft reads depends on the rollback it feeds (the draft seeds on
        # device; host tokens are read for partial prefills only, i.e. from
        # the prompt), so wait after the launch instead. With a KV connector
        # keep the early wait by default; opt-in
        # VLLM_TPU_DEFER_PREV_RESULTS_WAIT_CONSUMER enables deferral strictly
        # on pure kv_consumer (decode) workers while still running
        # _modify_prev_results() before maybe_wait_for_kv_save() and
        # get_finished_kv_transfers().
        defer_prev_wait = _should_defer_prev_results_wait(
            async_scheduling=bool(self.scheduler_config.async_scheduling),
            has_kv_transfer=has_kv_transfer_group(),
            vllm_config=getattr(self, "vllm_config", None),
        )
        host_phases.mark("token_d2h_bookkeeping")
        if envs.QWEN4_EXP_PD_DEFER_LOAD_SUBMIT or envs.QWEN4_EXP_PD_LANDX_DEFER_REPACK:
            # The forward and sampling are dispatched and the wait below holds
            # the host until the forward ends: submit the step's loads now.
            self._submit_deferred_kv_loads()
            host_phases.mark("kv_load_submit")
        if envs.QWEN4_EXP_PD_EARLY_POLL and self._kv_early_poll():
            self._early_poll_kv_connector(scheduler_output)
            host_phases.mark("kv_poll_early")
        if self.scheduler_config.async_scheduling and not defer_prev_wait:
            self._modify_prev_results()

        # Unified eagle3 draft propose -- ONE call serving both sync and async
        # (mirrors the tpu-inference reference, where a single
        # propose_draft_token_ids call runs every step and an async bool only
        # picks the return form). Seeds on-device from this step's rejection
        # output (spec step) or the just-sampled tokens (non-spec / prefill
        # step), so neither mode waits on a host copy of the sampled tokens.
        # Async gets the raw [num_reqs, K] device tensor back (consumed by the
        # substitution assemblers below); sync caches the host list in the
        # manager for take_draft_token_ids(). ngram has no device path and
        # keeps proposing from the host-materialized output in the sync block
        # below.
        is_async = bool(self.scheduler_config.async_scheduling)
        if _pparf.enabled() and self._pp_last_async_output:
            # q38 PPARF: under PP last async output the prefill-only drafter
            # returns its device drafts (the async return form), so its graph
            # is not forced through a blocking host copy; the copy-gate fence
            # below enqueues it without waiting. is_async picks only the
            # return form here.
            is_async = True
        eagle3_drafts = None
        if (
            self._is_async_drafter
            and combined_selected_tokens
            and not self._is_dspark_pd_producer
        ):
            if is_spec_step:
                with self._stage_timing.stage("draft_propose"):
                    eagle3_drafts = self.spec_decode_manager.propose_draft_token_ids(
                        sampled_token_ids=None,
                        discard_sampled_tokens_req_indices=discard_sampled_tokens_req_indices,
                        num_rejected_tokens_np=None,
                        scheduler_output=scheduler_output,
                        return_device=is_async,
                        next_tokens_per_chunk=next_tokens_per_chunk,
                    )
            else:
                # Seed = the just-sampled tokens, kept on-device (no D2H):
                # propose takes the sync seed path but reads the seed from
                # `device_seed`.
                device_seed: torch.Tensor | list[torch.Tensor]
                if getattr(self._async_drafter, "bucketed_drafts", False):
                    # One bucketed tensor per chunk; the drafter masks the
                    # padded tail on device (no exact-count slice here).
                    device_seed = [sel.view(-1) for sel in combined_selected_tokens]
                else:
                    flat_seed = torch.cat(
                        [
                            sel.view(-1)[:n]
                            for sel, n in zip(
                                combined_selected_tokens,
                                combined_selected_tokens_real_lens,
                            )
                        ]
                    )
                    if self._mtp_prefill_only:
                        # The producer's sample at the prompt boundary is
                        # thrown away; the draft row there takes the token the
                        # consumer computes, carried by this step's published
                        # send.
                        flat_seed = handoff_seed_tokens(
                            flat_seed, req_ids, scheduler_output.kv_connector_metadata
                        )
                    device_seed = flat_seed
                with self._stage_timing.stage("draft_propose"):
                    eagle3_drafts = self.spec_decode_manager.propose_draft_token_ids(
                        sampled_token_ids=[],
                        discard_sampled_tokens_req_indices=discard_sampled_tokens_req_indices,
                        num_rejected_tokens_np=None,
                        scheduler_output=scheduler_output,
                        return_device=is_async,
                        device_seed=device_seed,
                    )

        # VLLM_TPU_SPEC_TAIL_DENSE_STEP0 self-check: this step's drafts were
        # stacked here (the reason is logged here, not as the drafter's).
        self._draft_steps_stacked = False
        if isinstance(eagle3_drafts, DraftStepTokens):
            stack_reason = self._draft_steps_stack_reason(
                is_spec_step, copy_state, scheduler_output
            )
            if stack_reason is not None:
                if is_spec_step:
                    self._spec_tail_dense0_not_used(
                        f"drafts stacked before the spec tail: {stack_reason}"
                    )
                self._draft_steps_stacked = True
                eagle3_drafts = eagle3_drafts.materialize()
        host_phases.mark("draft_propose")
        if defer_prev_wait:
            self._modify_prev_results()

        host_phases.mark("modify_prev_results")
        if self._is_dspark_pd_producer:
            assert isinstance(self.drafter, DFlashProposer)
            self.drafter.prepare_prefill_handoff()
            # Context projections are deferred TPU graphs. A hardware-only
            # barrier does not materialize their writes before Raiden reads.
            synchronize_tensors()

        if copy_state is not None and _pparf.enabled() and self._copygate_registers_ahead:
            # q38 PPARF copy-gate fence (port of HIGHC-PPAE1's
            # TPU_PP_COPYGATE_FENCE mode 1): enqueue without waiting the
            # drafter's graph (through its bucketed per-chunk drafts, one call
            # each, as the synchronous .cpu() materializes them) and every
            # KV-writing root registered for this step, then re-arm the gate,
            # before the unwaited return. Applies to every producer that
            # registers ahead, with or without a drafter
            # (pp_last_async_drafter docstring).
            _pparf_drafts = (
                [eagle3_drafts]
                if isinstance(eagle3_drafts, torch.Tensor)
                else list(eagle3_drafts or ())
            )
            _pparf_roots = _pparf.take_roots(self)
            _pparf.fence(
                copy_state,
                _pparf_drafts,
                _pparf_roots,
                synchronize=lambda ts: synchronize_tensors(ts, wait=False),
                skip_dispatch=False,
                skip_fence=False,
            )
        elif copy_state is not None and self._fence_spec_kv_under_token_copy:
            # A Raiden producer registers a request's KV blocks ahead of its
            # finish, so a consumer may pull as soon as the first token is
            # out, while the drafter's KV writes above are still deferred.
            # Enqueue the drafter's graph now through its own output (the
            # draft tokens depend on the draft-layer attention that performs
            # those writes) and move the sampled-token copy's ready event
            # behind it, so the host sees this step's tokens only once every
            # KV write of the step has executed. Rooting the enqueue on the
            # draft tokens keeps the graph to the drafter itself; rooting it
            # on the KV cache tensors was measured to enqueue work the size
            # of the whole forward again.
            if isinstance(eagle3_drafts, torch.Tensor):
                synchronize_tensors([eagle3_drafts], wait=False)
            copy_state.fence_pending_device_work()

        # Save, poll and clear the KV connector only after the drafter. Its
        # forward above writes the draft layers' KV into the blocks the target
        # just filled; a save taken before it, or the save fence
        # TPURaidenOffloadingConnector records in get_finished, would miss
        # those writes. (vLLM likewise defers wait_for_save and the metadata
        # clear past its drafter.) ngram drafts below from host tokens and
        # writes no KV. The wait above also proves the previous forward
        # finished, so a store deferred behind it can be handed to raiden in
        # this step rather than the next.
        self.maybe_wait_for_kv_save()
        (
            finished_sending,
            finished_recving,
            kv_worker_meta,
            invalid_block_ids,
            invalid_block_group_index,
            kv_connector_stats,
        ) = self.get_finished_kv_transfers(scheduler_output)

        kv_connector_output = (
            None
            if (
                finished_sending is None
                and finished_recving is None
                and kv_worker_meta is None
                and not invalid_block_ids
                and kv_connector_stats is None
                and not getattr(self, "_kv_failed_recving", None)
            )
            else _build_kv_connector_output(
                finished_sending=finished_sending,
                finished_recving=finished_recving,
                kv_connector_worker_meta=kv_worker_meta,
                invalid_block_ids=invalid_block_ids,
                invalid_block_group_index=invalid_block_group_index,
                kv_connector_stats=kv_connector_stats,
                failed_recving=getattr(self, "_kv_failed_recving", None),
            )
        )

        if self.scheduler_config.async_scheduling:
            # A replicated (draft_tp=1) drafter proposes independently per TP
            # rank and the proposals are not bit-identical; async verifies
            # each rank's OWN drafts (no driver round-trip like sync), so the
            # ranks drift apart and the output corrupts. Pin every rank to
            # rank 0's proposal; sharded drafters skip this.
            eagle3_drafts = self._sync_replicated_drafts_across_tp(eagle3_drafts)

            if (
                eagle3_drafts is not None
                and scheduler_output.has_structured_output_requests
            ):
                # The deferred grammar-bitmask will fetch these drafts via
                # take_draft_token_ids() to replace the async scheduler's -1
                # splaceholders. Stage after the TP pin above so the host
                # copy matches what gets substituted on device.
                self.spec_decode_manager.stage_draft_token_ids_for_host(
                    eagle3_drafts, state.num_reqs_list
                )

            # Build the async substitution source from the drafts proposed
            # above: the [bonus, draft_1..K] source + 1+K next_token_indices,
            # and the per-request rejected count to park.
            spec_num_rejected = None
            num_draft_per_req = None
            if is_spec_step:
                (
                    next_tokens_tpu_chunks,
                    next_token_indices,
                    spec_num_rejected,
                    num_draft_per_req,
                ) = self._assemble_async_spec_substitution(
                    eagle3_drafts, next_tokens_per_chunk, state
                )
            elif self._is_async_drafter and next_tokens_tpu_chunks:
                # Prefill / pure-non-spec eagle3 bootstrap: the non-spec sampling
                # branch parked a stride-1 source (sampled token only). Rebuild
                # it as a stride-(1+K) [bonus, draft_1..K] source carrying real
                # prompt-context drafts so the NEXT step's verify gets real
                # drafts instead of placeholders.
                (
                    next_tokens_tpu_chunks,
                    next_token_indices,
                    spec_num_rejected,
                    num_draft_per_req,
                ) = self._assemble_async_prefill_bootstrap(
                    eagle3_drafts,
                    combined_selected_tokens,
                    combined_selected_tokens_real_lens,
                )
            req_id_to_index_copy = {}
            if not self.is_pooling_model:
                req_id_to_index_copy = self._update_placeholder(
                    discard_sampled_tokens_req_indices,
                    request_seq_lens,
                    next_token_indices,
                    num_draft_per_req,
                )
            if next_tokens_tpu_chunks:
                if len(next_tokens_tpu_chunks) == 1:
                    next_tokens_tpu = next_tokens_tpu_chunks[0]
                else:
                    next_tokens_tpu = torch.cat(next_tokens_tpu_chunks, dim=0)
                # Bound the async-spec source length so the torch.compiled
                # _substitute_placeholder_token (next step) sees a fixed shape
                # instead of recompiling per real num_reqs. Append-pad to the
                # max stride-(1+K) span: the substitution only reads
                # [position*stride .. +n_sched-1] for real reqs (positions <
                # num_reqs), so the appended tail is never indexed -- real
                # positions are unchanged. Spec only (stride 1+K); pure-non-spec
                # async keeps its stride-1 source + existing precompile.
                if spec_num_rejected is not None:
                    assert self.speculative_config is not None
                    bound = self.max_num_reqs * (
                        1 + self.speculative_config.num_speculative_tokens
                    )
                    if next_tokens_tpu.shape[0] < bound:
                        next_tokens_tpu = torch.nn.functional.pad(
                            next_tokens_tpu, (0, bound - next_tokens_tpu.shape[0])
                        )
                self._pre_async_results = AsyncPreResults(
                    req_ids=req_ids,
                    next_tokens_tpu=next_tokens_tpu,
                    request_seq_lens=request_seq_lens,
                    discard_sampled_tokens_req_indices=discard_sampled_tokens_req_indices,
                    req_id_to_index_copy=req_id_to_index_copy,
                    copy_state=copy_state,
                    spec_decode_num_rejected_tokens=spec_num_rejected,
                    num_draft_per_req=num_draft_per_req,
                    num_chunks=len(next_tokens_tpu_chunks),
                )
            else:
                self._pre_async_results = None

        pooler_output: list[torch.Tensor | None] = []
        if self.is_pooling_model:
            for out in state.pooler_output_list:
                if isinstance(out, StaticPoolerChunkOutput):
                    pooler_output.extend(unpack_static_pool_output(out))
                    continue
                # Move to CPU as expected by vLLM
                if isinstance(out, torch.Tensor):
                    pooler_output.extend(list(out.cpu().unbind(dim=0)))
                elif isinstance(out, list):
                    for item in out:
                        if isinstance(item, torch.Tensor):
                            pooler_output.append(item.cpu())
                        else:
                            pooler_output.append(item)
                elif out is not None:
                    pooler_output.extend(out)

        lean_nonoutput = (
            envs.VLLM_TPU_NONOUTPUT_RANK_LEAN_REPLY
            and self.scheduler_config.async_scheduling
            and self.parallel_config.pipeline_parallel_size == 1
            and self.parallel_config.rank != 0
            and has_kv_transfer_group()
            and not self.is_pooling_model
            and not self._pp_last_async_output
        )

        with self._stage_timing.host_stage("output_assembly"):
            if lean_nonoutput:
                # Non-output TP ranks only contribute kv_connector_output to
                # KVOutputAggregator; keep self._pre_async_results intact for
                # step N+1 while skipping redundant D2H wait + serialization on
                # the worker response path.
                model_runner_output = ModelRunnerOutput(
                    req_ids=[],
                    req_id_to_index={},
                    sampled_token_ids=[],
                    logprobs=None,
                    prompt_logprobs_dict={},
                    pooler_output=[],
                    kv_connector_output=kv_connector_output,
                )
                async_output = AsyncTPUModelRunnerOutput(
                    model_runner_output=model_runner_output,
                    copy_state=None,
                    discard_sampled_tokens_req_indices=[],
                )
            else:
                prompt_logprobs_dict = (
                    {}
                    if envs.VLLM_TPU_NONOUTPUT_RANK_LEAN_REPLY
                    else {req_id: None for req_id in req_ids}
                )
                model_runner_output = ModelRunnerOutput(
                    req_ids=req_ids,
                    # Snapshot of the req_id_to_index for the VLLM scheduler.
                    req_id_to_index=dict(self.input_batch.req_id_to_index),
                    sampled_token_ids=[],  # Filled in AsyncTPUModelRunnerOutput get_output
                    logprobs=logprobs,
                    prompt_logprobs_dict=prompt_logprobs_dict,
                    pooler_output=pooler_output,
                    kv_connector_output=kv_connector_output,
                )

                async_output = AsyncTPUModelRunnerOutput(
                    model_runner_output=model_runner_output,
                    copy_state=copy_state,
                    discard_sampled_tokens_req_indices=discard_sampled_tokens_req_indices,
                )

        if self._pp_last_async_output:
            # The worker's output thread waits on the copy before it replies;
            # the tokens reach this stage through the next step's
            # _update_states.
            host_phases.mark("sample_tail")
            return async_output

        if not self.scheduler_config.async_scheduling:
            final_output = async_output.get_output()
            if not self.is_pooling_model:
                for i, req_state, seq_len, req_id in request_seq_lens:
                    if i in discard_sampled_tokens_req_indices:
                        continue
                    valid_tokens = final_output.sampled_token_ids[i]
                    if not valid_tokens:
                        continue
                    req_idx = self.input_batch.req_id_to_index[req_id]

                    # Update the persistent batch.
                    start_tok_idx = self.input_batch.num_tokens_no_spec[req_idx]
                    end_tok_idx = start_tok_idx + len(valid_tokens)
                    self.input_batch.token_ids_cpu[
                        req_idx, start_tok_idx:end_tok_idx
                    ] = valid_tokens
                    self.input_batch.num_tokens_no_spec[req_idx] = end_tok_idx

                    req_state.output_token_ids.extend(valid_tokens)

            if self.speculative_config and self.speculative_config.method == "ngram":
                # ngram drafts on the host from the committed token ids, so it
                # must run after materialization; eagle3/dflash were already proposed
                # from device state by the unified call above.
                self.spec_decode_manager.propose_draft_token_ids(
                    sampled_token_ids=final_output.sampled_token_ids,
                    discard_sampled_tokens_req_indices=discard_sampled_tokens_req_indices,
                    num_rejected_tokens_np=None,
                    scheduler_output=scheduler_output,
                )

            host_phases.mark("sample_tail_sync")
            return final_output

        host_phases.mark("sample_tail")
        return async_output

    def load_model(self) -> None:
        from vllm_torchtpu.runner import host_copy_check
        from vllm_torchtpu.runner.model_adapters import select_model_adapter

        host_copy_check.start()

        self.model_adapter = select_model_adapter(self)
        self.kv_cache_manager.model_adapter = self.model_adapter
        self.device_config.device = torch.device("tpu")
        self.device = self.device_config.device
        self.vllm_config.device_config = self.device_config

        # Set TPU-specific quantization config before model loading.
        # This ensures that TPU-compatible quantization methods are used
        # instead of the default GPU-based ones (e.g., MXFP4 for MoE models).
        # For unquantized models (quantization=None), we still need to apply
        # our TPU config to override vLLM's default UnquantizedFusedMoEMethod
        # which uses torch_xla.
        logger.info(
            "Setting TPU quantization config for: %s", self.model_config.quantization
        )
        self.vllm_config.quant_config = get_tpu_quantization_config(self.vllm_config)

        model_loader = get_model_loader(self.load_config)
        logger.info("Loading model from scratch...")
        with (
            set_vllm_model_wrapper_context(
                mesh=self.mesh, vllm_config=self.vllm_config
            ),
            set_current_vllm_config(self.vllm_config),
        ):
            load_model = cast(Callable[..., torch.nn.Module], model_loader.load_model)
            model = load_model(
                vllm_config=self.vllm_config, model_config=self.model_config
            )
        validate_online_fp8(model, self.vllm_config.quant_config)
        self.model = model
        if self.is_pooling_model:
            self._resolve_static_pooler()
        if self.parallel_config.pipeline_parallel_size > 1:
            # A sparse model's layers share one top-k index table, and under a
            # pipeline the layer that writes it and the layers that reuse it
            # can sit on different chips. Hand the table between stages
            # instead.
            self._pp_topk_buffer = _find_topk_indices_buffer(self.model)
            if self._pp_topk_buffer is not None:
                # -1 is "no token": a row of it attends to nothing.
                self._pp_topk_buffer.fill_(-1)
        if self.model_adapter is not None:
            self.model_adapter.bind_model(model)
        if envs.TPU_ROPE_CACHE_TRUNCATE:
            self._truncate_rope_caches()
        if envs.TPU_ROPE_CACHE_ROW_MAJOR:
            runner_utils.relayout_rope_caches(self.model)
        if envs.TPU_MOE_HASH_TABLE_ROW_MAJOR:
            runner_utils.relayout_hash_tables(self.model)
        if envs.TPU_QWEN4_HC_UP_ROW_MAJOR:
            runner_utils.relayout_hc_up_weights(self.model)
        if (
            envs.TPU_GREEDY_TOP_TOKENS
            and self._pp_is_last
            and not self.is_pooling_model
        ):
            self._greedy_head_owner = greedy_top_tokens.resolve_head_owner(
                self.model, self._dp_lockstep_enabled()
            )
        if (
            envs.VLLM_TPU_CANDIDATE_SAMPLING
            and self._pp_is_last
            and not self.is_pooling_model
        ):
            self._init_candidate_sampling()
        if (
            envs.VLLM_TPU_VERIFY_SHARD_TOPK
            and self._pp_is_last
            and not self.is_pooling_model
        ):
            self._shard_head_owner = self._resolve_shard_head_owner()

        if envs.VLLM_TPU_QSA_SEL_DUMP:
            from vllm_torchtpu.models.vllm.qwen4_exp import selection_dump

            selection_dump.bind(self.model)
        if envs.VLLM_TPU_LAYER_DIGEST:
            from vllm_torchtpu.models.vllm.qwen4_exp import layer_digest

            layer_digest.bind(self.model)

        # If using eagle3/mtp or dflash speculative decoding, load the draft model and
        # share the target's embeddings / LM head (if the draft requires it).
        if self._is_async_drafter:
            self._async_drafter.load_model(self.model)
            # A model-owned cache binds and names the draft's own layers.
            bind_draft = getattr(self.model_adapter, "bind_draft", None)
            if bind_draft is not None:
                bind_draft(self.drafter)
            # The draft reuses the target's Pallas ops (cached by op name),
            # which were traced against the target's relayouted tables. Its
            # own rope caches and hash tables need the same layout, or the
            # shared op rejects them with RuntimeProgramInputMismatch while
            # precompiling the draft buckets.
            self._relayout_tables(getattr(self.drafter, "draft_model", None))

        # After the drafter, so its MTP layer is armed too.
        if envs.FUSED_MOE_DECODE_KERNEL:
            from vllm_torchtpu.layers.adapter.fused_moe_decode import arm_runner_models

            arm_runner_models(self)

        # q38 AR-FIX (VLLM_TPU_DECODE_TP_AR, default off): a no-op unless set; raises if set and it cannot arm.
        from vllm_torchtpu.layers.adapter import tp_ar_decode

        tp_ar_decode.arm(self)

        if envs.VLLM_TPU_FUSED_OPROJ_AR_HC:
            from vllm_torchtpu.layers.adapter.fused_oproj_ar_hc import (
                arm_fused_oproj_ar_hc,
            )

            arm_fused_oproj_ar_hc(self)

        # After the drafter: an MTP draft re-reads the target checkpoint.
        from vllm_torchtpu.model_loader_patches import evict_loaded_weights_page_cache

        evict_loaded_weights_page_cache()

        # Ensure attention custom ops exist before any compile/inference path,
        self._initialize_pallas_kernels()
        from vllm_torchtpu import megakernel_runtime

        self._megakernel = megakernel_runtime.maybe_create(self)

        from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_mxfp4 import (  # noqa: E501
            VllmCompressedTensorsW4ANMxfp4MoEMethod,
        )

        uses_mxfp4_moe = any(
            isinstance(
                getattr(module, "quant_method", None),
                VllmCompressedTensorsW4ANMxfp4MoEMethod,
            )
            for module in self.model.modules()
        )
        if envs.TPU_MOE_SKIP_PADDED_TOKENS or uses_mxfp4_moe:
            self._token_padding_state = token_padding.TokenPaddingState.create(
                self.max_num_tokens, self.device
            )
            token_padding.set_padding_state(self._token_padding_state)

        # Last: arming needs the drafter's MTP layer and the padding mask.
        if envs.USE_MOE_TP_DECODE_KERNEL:
            from vllm_torchtpu.layers.adapter.moe_tp_decode import arm

            draft = self._async_drafter.draft_model if self._is_async_drafter else None
            arm(self.model, draft)

        from vllm_torchtpu.runner.weight_digest import maybe_log_weight_digests

        draft = self._async_drafter.draft_model if self._is_async_drafter else None
        models = {"target": self.model, "draft": draft}
        host_copy_check.finish(models)
        maybe_log_weight_digests(models)

    def _initialize_pallas_kernels(self):
        self._initialize_attention_kernels()
        self._initialize_quantization_kernels()

    def _initialize_quantization_kernels(self):
        from vllm_torchtpu.layers.adapter.linear_common import (
            _get_quantized_matmul_fp4_op,
            _get_quantized_matmul_op,
        )

        with set_current_vllm_config(self.vllm_config):
            # Pre-warm FP8 quantized-matmul lock; Dynamo can't trace Lock.
            _get_quantized_matmul_op()
            # Same for the NVFP4 W4A16 matmul op.
            _get_quantized_matmul_fp4_op()

    def _initialize_attention_kernels(self, force: bool = False) -> None:
        """Pre-build Pallas RPA and custom attention kernels before torch.compile."""
        if self._attention_kernels_initialized and not force:
            return
        from vllm_torchtpu.layers.adapter.attention import (
            _DRAFT_KV_BLOCK_CAP,
            PallasAttentionBackendImpl,
            _pallas_rpa_kernel_local,
        )

        # Only draft proposers expose _draft_attn_layer_names; NgramProposer
        # operates purely on token IDs. no draft attention layers to relocate.
        spec_drafter = self.drafter
        draft_attn_names = (
            getattr(spec_drafter, "_draft_attn_layer_names", None) or set()
        )

        layers = get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase)
        initialized_count = 0
        decode_query_sizes = []
        layer_widths = []
        with set_vllm_model_wrapper_context(
            mesh=self.mesh, vllm_config=self.vllm_config
        ):
            for name, attn_layer in layers.items():
                impl = getattr(attn_layer, "impl", None)
                if isinstance(impl, PallasAttentionBackendImpl):
                    is_draft = name in draft_attn_names
                    pre_w = impl.decode_query_size
                    # Keep a sharded draft at its K+1 decode tile. The drafter's
                    # first pass attends with the TARGET's request_distribution
                    # (eagle3 `_build_draft_attn_metadata`, step_idx == 0), so
                    # with reorder_batch_threshold > 1 its K+1-token verify
                    # windows sit in the DECODE bucket, and a 1-wide DECODE tile
                    # there drops all but one query token per sequence (MTP
                    # acceptance ~0.5% on Qwen3.5 DCP4 + MTP3). Loop steps (one
                    # token) are fine in a K+1 tile.
                    # A REPLICATED (tp=1) draft moves to the LOCAL (non-shard_map)
                    # kernel, which is 1-wide; its width is folded into the
                    # threshold below.
                    replicated_draft = False
                    if is_draft:
                        assert self.speculative_config is not None
                        replicated_draft = (
                            self.speculative_config.draft_tensor_parallel_size == 1
                        )
                    if replicated_draft:
                        impl.decode_query_size = 1
                        # Instance attrs shadow the ClassVars; unique prefix
                        # keeps the local kernel op out of the sharded
                        # registry.
                        # pyrefly: ignore[read-only]
                        impl._kernel_entry = _pallas_rpa_kernel_local
                        # pyrefly: ignore[read-only]
                        impl._kernel_op_prefix = "pallas::rpa_kernel_local"
                        logger.info(
                            "Draft attn %s -> LOCAL (non-shard_map) RPA "
                            "kernel | DRAFT_KV_BLOCK_CAP=%d",
                            name,
                            _DRAFT_KV_BLOCK_CAP,
                        )
                    impl.initialize_kernel(cast(AttentionLayer, attn_layer))
                    layer_widths.append(
                        (
                            "draft" if is_draft else "target",
                            type(impl).__name__,
                            pre_w,
                            impl.decode_query_size,
                            getattr(impl, "head_size", None),
                        )
                    )
                    # Draft layers count too. `reorder_batch_threshold` shapes
                    # the target's request_distribution, and the drafter's
                    # first pass attends with that same distribution, so every
                    # layer that consumes it needs a DECODE tile at least as
                    # wide as the widest window the threshold puts there.
                    decode_query_sizes.append(impl.decode_query_size)
                    initialized_count += 1

            # Pre-build custom attention, compressor, and indexer kernels
            # (e.g. DeepSeek-V4 SWA/CSA/HCA)
            def _prebuild_module_ops(root) -> None:
                nonlocal initialized_count
                for module in root.modules():
                    if hasattr(module, "_build_attn_op") and hasattr(module, "attn_op"):
                        module.__dict__.pop("_attn_op_instance", None)
                        _ = module.attn_op
                        initialized_count += 1
                    if hasattr(module, "_build_compressor_op") and hasattr(
                        module, "compressor_op"
                    ):
                        module.__dict__.pop("_compressor_op_instance", None)
                        _ = module.compressor_op
                        initialized_count += 1
                    if hasattr(module, "_build_indexer_op") and hasattr(
                        module, "indexer_op"
                    ):
                        _ = module.indexer_op
                        initialized_count += 1
                    for op_name in (
                        "mhc_ops",
                        "mhc_post_op",
                        "qnorm_rope_op",
                        "kv_rope_op",
                        "o_proj_op",
                    ):
                        if hasattr(type(module), op_name):
                            _ = getattr(module, op_name)
                            initialized_count += 1

            if hasattr(self, "model") and self.model is not None:
                _prebuild_module_ops(self.model)
            draft_model = getattr(spec_drafter, "draft_model", None)
            if draft_model is not None:
                _prebuild_module_ops(draft_model)
        self.reorder_batch_threshold = min(decode_query_sizes, default=1)
        # State it, don't infer it: a target-only [4] and an undetected-draft
        # [4] print identically, so the draft count is the only way to tell
        # whether any draft layer was detected.
        from collections import Counter

        logger.info(
            "Attn layer census (role, impl, width_before_init, "
            "width_after_init, head_size) -> count: %s | draft names known=%d",
            dict(Counter(layer_widths)),
            len(draft_attn_names),
        )
        logger.info(
            "Pre-built attention/indexing kernels for %d layers/modules. "
            "decode_query_size=%s -> reorder_batch_threshold=%d "
            "(>1 means speculative verify runs in the RPAd decode stage).",
            initialized_count,
            sorted(set(decode_query_sizes)),
            self.reorder_batch_threshold,
        )
        self._attention_kernels_initialized = True

    @torch.no_grad()
    @_pp_step
    def _dummy_run(
        self,
        num_tokens: int,
        num_reqs: int,
        num_blocks: int,
        use_max_model_len: bool = True,
        dp_lockstep: bool = False,
        profile_prefix: int | None = None,
        through_handoff: bool = False,
    ) -> float | None:
        """Run the forward at one bucket shape.

        With ``profile_prefix`` the batch is one prefill request of
        ``num_tokens`` tokens behind that many computed tokens (the same
        program: only the metadata values differ), and the forward's wall
        time in ms is returned once its outputs have materialized.

        With ``through_handoff`` a pipeline stage takes its input from the
        hand-off and passes its output on, as a serving step does; every
        stage must then run the same sequence of forwards, and the caller
        settles the hand-off afterwards.
        """
        # Same fence discipline as a serving chunk: release the previous
        # chunk's host sources, then fence this one's before its forward.
        self._wait_input_staging_fence()
        if (adapter := getattr(self, "model_adapter", None)) is not None:
            return adapter.dummy_run(
                num_tokens,
                num_reqs,
                profile_prefix,
                dp_lockstep=dp_lockstep,
                through_handoff=through_handoff,
            )
        kv_cache_initialized = self.kv_cache_config is not None
        profiling = profile_prefix is not None

        # A profile batch carries random values so every token row routes
        # on its own, as real tokens do; a warmup batch traces shapes only.
        profile_query_lens: list[int] = []
        if profiling:
            input_ids = self._profile_input("ids", (self.max_num_tokens,), torch.int32)[
                :num_tokens
            ].to(self.device)
            # One prefill request, or several of at most the model length
            # when a bucket exceeds it.
            left = num_tokens
            while left > 0:
                profile_query_lens.append(min(left, self.max_model_len))
                left -= profile_query_lens[-1]
            actual_num_reqs = len(profile_query_lens)
            assert actual_num_reqs <= num_reqs, (
                f"profiling {num_tokens} tokens needs {actual_num_reqs} "
                f"requests, the batch holds {num_reqs}"
            )
        else:
            input_ids = torch.zeros((num_tokens), dtype=torch.int32).to(self.device)
            actual_num_reqs = min(num_tokens, num_reqs)
        inputs_embeds = None
        if self.uses_mrope:
            position_ids = torch.zeros((3, num_tokens), dtype=torch.int32).to(
                self.device
            )
        else:
            position_ids = torch.zeros(num_tokens, dtype=torch.int32).to(self.device)
        if profiling:
            query_lens = profile_query_lens + [0] * (num_reqs - actual_num_reqs)
        else:
            query_lens = [1] * actual_num_reqs + [0] * (num_reqs - actual_num_reqs)
        query_start_loc = torch.cumsum(
            torch.tensor([0] + query_lens, dtype=torch.int32), dim=0, dtype=torch.int32
        ).to(self.device)
        seq_lens_cpu = torch.ones((num_reqs,), dtype=torch.int32)
        if profiling:
            for i, q in enumerate(profile_query_lens):
                seq_lens_cpu[i] = q
            seq_lens_cpu[0] += profile_prefix
        seq_lens = seq_lens_cpu.to(self.device)
        # V3: request_distribution = [decode_end, prefill_end, mixed_end].
        # Dummy runs use one scheduled token per active request, so model
        # them as pure decode to match the real single-chip path; a profile
        # run holds mixed requests, as a real prefill chunk does.
        distribution = [0, 0, actual_num_reqs] if profiling else [actual_num_reqs] * 3
        request_distribution = torch.tensor(distribution, dtype=torch.int32).to(
            self.device
        )
        dummy_layout_plan = _get_sequence_layout_planner_for_runner(self).prepare_dummy(
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            kv_cache_initialized=kv_cache_initialized,
        )

        if self.kv_cache_config is not None:
            # Dummy compact-mamba slot ids (all null slot 0): the dummy run
            # only traces shapes/HBM, so the recurrent state read/written is
            # never consumed. Shape must match the GDN op's max_reqs
            # (= seq_lens length = num_reqs).
            dummy_mamba_state_indices = (
                torch.zeros((num_reqs,), dtype=torch.int32).to(self.device)
                if self._has_mamba_state
                else None
            )
            # Match _prepare_inputs: the spec-decode mamba fields are set iff
            # the model has mamba layers and spec decoding is enabled, so the
            # dummy runs compile the same GDN program signature — including
            # the two distributions being views of one [6] base tensor (see
            # _combined_request_distribution_cpu for why).
            dummy_mamba_request_distribution = None
            if self.mamba_slot_read_offsets is not None:
                combined_device = torch.tensor(distribution * 2, dtype=torch.int32).to(
                    self.device
                )
                request_distribution = combined_device[0:3]
                dummy_mamba_request_distribution = combined_device[3:6]
            self._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
                num_reqs=num_reqs,
                start_index=0,
                use_max_model_len=use_max_model_len,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                request_distribution=request_distribution,
                position_ids_override=position_ids,
                mamba_state_indices=dummy_mamba_state_indices,
                mamba_slot_read_offsets=self.mamba_slot_read_offsets,
                mamba_ckpt_window=self._mamba_ckpt_window,
                mamba_request_distribution=dummy_mamba_request_distribution,
                mamba_prefill_ckpt=(
                    self._mamba_prefill_ckpt_zero(num_reqs)
                    if self._mamba_tail_fold
                    else None
                ),
                sequence_layout_descriptor=dummy_layout_plan.descriptor,
            )
            slot_mappings = self.empty_slot_mappings
            per_layer_attn_metadata, _unused_spec_decode_common_attn_metadata = (
                self._build_attention_metadata(
                    num_tokens=num_tokens,
                    num_reqs=num_reqs,
                    max_query_len=1,
                    num_tokens_padded=num_tokens,
                    num_reqs_padded=num_reqs,
                    slot_mappings=slot_mappings,
                )
            )
        else:
            # Pre-init path (called before initialize_kv_cache): use the
            # caller-supplied num_blocks and a single shared metadata.
            if self._attn_layer_names is None:
                self._attn_layer_names = list(
                    get_layers_from_vllm_config(
                        self.vllm_config, (AttentionLayerBase, MambaBase)
                    ).keys()
                )
            block_tables = torch.zeros((num_reqs * num_blocks,), dtype=torch.int32).to(
                self.device
            )
            attn_metadata = AttentionMetadata(
                input_positions=position_ids,
                block_tables=block_tables,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                request_distribution=request_distribution,
                sequence_layout_kind=(dummy_layout_plan.descriptor.kind.value),
                sequence_layout_protocol=(dummy_layout_plan.descriptor.protocol),
                sequence_layout_version=(dummy_layout_plan.descriptor.version),
            )

            per_layer_attn_metadata = {
                layer_name: attn_metadata for layer_name in self._attn_layer_names
            }

        padding_state = getattr(self, "_token_padding_state", None)
        if padding_state is not None:
            # Every row of a warmup step is padding; every row of a profile
            # step is a real token.
            padding_state.update(num_tokens if profiling else 0, num_tokens)
        self._record_input_staging_fence()
        intermediate_tensors = None
        if through_handoff:
            assert self._pp_wave is not None and not profiling
            intermediate_tensors = self._pp_wave.start_forward(num_tokens)
            self._pp_take_topk_indices(intermediate_tensors, num_tokens)
        elif not self._pp_is_first:
            intermediate_tensors = self._pp_intermediate_tensors(
                num_tokens, zeros=not profiling, random=profiling
            )
            self._pp_take_topk_indices(intermediate_tensors, num_tokens)
        with (
            self.maybe_select_dummy_loras(
                self.lora_config, np.array([num_tokens], dtype=np.int32)
            ),
            (_ffc.fast_set_forward_context if _ffc.enabled() else set_forward_context)(
                per_layer_attn_metadata,
                self.vllm_config,
                num_tokens=num_tokens if dp_lockstep else 0,
                num_tokens_across_dp=self._dp_num_tokens_across_dp(num_tokens)
                if dp_lockstep
                else None,
            ),
            set_vllm_model_wrapper_context(
                mesh=self.mesh,
                vllm_config=self.vllm_config,
                kv_cache_bundle=self._kv_cache_bundle,
            ),
        ):
            if self.supports_mm_inputs and self._pp_is_first:
                input_ids, inputs_embeds = self._get_model_inputs(input_ids, None)
            if profiling:
                # The inputs reach the device before the clock starts.
                inputs = [t for t in (input_ids, inputs_embeds) if t is not None]
                if intermediate_tensors is not None:
                    inputs += list(intermediate_tensors.tensors.values())
                if self._pp_topk_buffer is not None:
                    inputs.append(self._pp_topk_buffer)
                synchronize_tensors(inputs)
            started = time.perf_counter()
            out, _ = self.forward_model(
                input_ids=input_ids,
                positions=position_ids,
                inputs_embeds=inputs_embeds,
                intermediate_tensors=intermediate_tensors,
            )
            if isinstance(out, IntermediateTensors):
                if through_handoff:
                    # The output leaves padded to the hand-off buffer; it is
                    # submitted without waiting, as between serving steps.
                    assert self._pp_wave is not None
                    self._pp_wave.end_forward(
                        self._pp_outgoing_tensors(out.tensors, num_tokens), num_tokens
                    )
                    synchronize_tensors(None, wait=False)
                    return None
                # A stage before the last produces no logits; nothing
                # consumes its output in a warmup.
                synchronize_tensors(list(out.tensors.values()))
                return (time.perf_counter() - started) * 1000.0 if profiling else None
            if through_handoff:
                assert self._pp_wave is not None
                self._pp_wave.end_forward(None, num_tokens)
            if dp_lockstep:
                # Idle DP engines must issue the same TP logits collective as
                # busy engines before the next DP synchronization.
                _idx = torch.zeros(num_reqs, dtype=torch.int32, device=out.device)
                _ = self.compute_selected_logits(out, _idx)
            if not dp_lockstep:
                synchronize_tensors(out)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._hidden_states_dtype = out.dtype
        return elapsed_ms if profiling else None

    def _profile_input(
        self, name: str, shape: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        """Random host tensor for profile runs: token ids over the vocabulary
        or normal activations; built once per name."""
        cached = self._profile_inputs.get(name)
        if cached is None or tuple(cached.shape) != tuple(shape):
            if dtype == torch.int32:
                cached = torch.randint(0, self.vocab_size, shape, dtype=torch.int32)
            else:
                cached = torch.randn(shape, dtype=dtype)
            self._profile_inputs[name] = cached
        return cached

    def _attention_schedule_capacity(
        self, use_max_model_len: bool = True
    ) -> dict[str, tuple[int, int, int]] | None:
        """(pairs, bq, bkv) the batched attention kernel can schedule in
        one step, per kernel mode ("decode", "mixed"), for the sequence and
        page counts the kernel is called with in the context bucket; None
        when no attention layer runs that kernel."""
        if self._attention_runs_batched_kernel is None:
            layers = get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase)
            impls = [getattr(layer, "impl", None) for layer in layers.values()]
            self._attention_runs_batched_kernel = any(
                impl.runs_batched_rpa_schedule()
                for impl in impls
                if isinstance(impl, PallasAttentionBackendImpl)
            )
        if not self._attention_runs_batched_kernel:
            return None
        num_seqs, pages_per_seq, page_size = self._attention_kernel_shapes(
            use_max_model_len
        )
        capacity = self._attention_capacity.get((num_seqs, pages_per_seq))
        if capacity is None:
            layout = KV_LAYOUT_BY_VLLM_LAYOUT[
                self.cache_config.get_resolved_kv_cache_layout()
            ]
            shared = dict(
                num_q_heads=self.model_config.get_num_attention_heads(
                    self.parallel_config
                ),
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_size,
                num_seqs=num_seqs,
                pages_per_seq=pages_per_seq,
                page_size=page_size,
                dtype_q=jax.numpy.dtype(
                    str(self.model_config.dtype).removeprefix("torch.")
                ),
                dtype_kv=jax.numpy.dtype(
                    str(self.kv_cache_dtype).removeprefix("torch.")
                ),
                kv_layout=layout,
            )
            capacity = {
                "decode": rpa_batched.schedule_capacity(
                    mode=rpa_configs.RpaCase.DECODE, **shared
                ),
                "mixed": rpa_batched.schedule_capacity(
                    mode=rpa_configs.RpaCase.MIXED, **shared
                ),
            }
            logger.info(
                "Batched attention schedule capacity per step: decode %s, "
                "mixed %s (pairs, query tile, KV tile) for %d seqs x %d "
                "pages of %d tokens, %d q heads, %d kv heads, head dim %d",
                capacity["decode"],
                capacity["mixed"],
                num_seqs,
                pages_per_seq,
                page_size,
                shared["num_q_heads"],
                shared["num_kv_heads"],
                shared["head_dim"],
            )
            self._attention_capacity[(num_seqs, pages_per_seq)] = capacity
        return capacity

    def _attention_kernel_shapes(self, use_max_model_len: bool) -> tuple[int, int, int]:
        """(sequences, pages per sequence, page size) the batched attention
        kernel is called with in the max- or most-model-len bucket: the
        sequence count the bucket pads to and the block table width it
        slices."""
        page_size = self._attention_kernel_block_size or self.cache_config.block_size
        if use_max_model_len or self.most_model_len is None:
            num_seqs = self.num_reqs_max_model_len
            group_id = self._attention_kv_cache_group_id
            if group_id is not None:
                pages_per_seq = self.input_batch.block_table[
                    group_id
                ].max_num_blocks_per_req
            else:
                pages_per_seq = cdiv(self.max_model_len, page_size)
        else:
            assert self.num_reqs_most_model_len is not None
            num_seqs = self.num_reqs_most_model_len
            group_id = self._attention_kv_cache_group_id
            if group_id is not None and getattr(self, "kv_cache_config", None):
                pages_per_seq = attention_block_table_width(
                    self.input_batch.block_table[group_id],
                    self.kv_cache_config.kv_cache_groups[group_id].kv_cache_spec,
                    self.vllm_config,
                    self.most_model_len,
                )
            else:
                pages_per_seq = cdiv(self.most_model_len, page_size)
        return num_seqs, pages_per_seq, page_size

    def _check_attention_schedule(
        self,
        num_reqs: int,
        q_lens: np.ndarray,
        num_decode: int,
        use_max_model_len: bool = True,
    ) -> None:
        """Refuse a step whose attention schedule would overrun the
        batched kernel's SMEM, which halts the TPU core. The first
        ``num_decode`` requests run in the decode kernel, the rest in the
        mixed kernel; each has its own capacity."""
        capacity = self._attention_schedule_capacity(use_max_model_len)
        if capacity is None or num_reqs <= 0:
            return
        from vllm_torchtpu.core.pp_chunks import schedule_pairs

        kv_lens = self.seq_lens_np[:num_reqs]
        for mode, lo, hi in (
            ("decode", 0, num_decode),
            ("mixed", num_decode, num_reqs),
        ):
            if hi <= lo:
                continue
            pairs, bq, bkv = capacity[mode]
            need = schedule_pairs(q_lens[lo:hi], kv_lens[lo:hi], bq, bkv)
            if need > pairs:
                raise RuntimeError(
                    f"This step's {mode} attention needs {need} (query "
                    f"block, KV block) pairs but the batched attention "
                    f"kernel's SMEM schedule holds {pairs} (tiles {bq}x"
                    f"{bkv}); running it would halt the TPU core. Use a "
                    "smaller --max-num-batched-tokens or fewer long-context "
                    "requests per step."
                )

    def _add_pipeline_chunk_buckets(self) -> None:
        """Compile a token bucket at every chunk granule multiple, so a step
        the pipeline chunk scheduler shortens pads to its own size. Runs once
        the KV block size is final."""
        from vllm_torchtpu.core.pp_chunk_scheduler import uses_dynamic_chunks
        from vllm_torchtpu.core.pp_chunks import chunk_buckets, chunk_granularity

        if (
            not uses_dynamic_chunks(self.vllm_config)
            or self._pp_chunk_granularity is not None
        ):
            return
        # The scheduler clips a prefill chunk at a mamba block boundary under
        # this same condition, so a granule that is not a whole block would
        # clip a lone prompt's first chunk to nothing.
        block_aligned = (
            self.kv_cache_config is not None
            and self.kv_cache_config.has_mamba_layers
            and self.cache_config.mamba_cache_mode == "align"
        )
        granularity = chunk_granularity(
            self.cache_config.block_size, self.max_num_tokens, block_aligned
        )
        if self._pcp_enabled:
            # A context-parallel step holds whole query blocks on every rank.
            from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa import (
                PCP_STREAMING_RPA_LOCAL_COMPILE_TOKEN_MULTIPLE,
            )

            query_block = PCP_STREAMING_RPA_LOCAL_COMPILE_TOKEN_MULTIPLE
            granularity = -(-granularity // query_block) * query_block
        self._pp_chunk_granularity = granularity
        extra = sorted(
            set(chunk_buckets(self.max_num_tokens, granularity))
            - set(self.num_tokens_paddings)
        )
        if extra:
            self.num_tokens_paddings = sorted(
                set(self.num_tokens_paddings) | set(extra)
            )
            self.vllm_config.compilation_config.compile_sizes = list(
                self.num_tokens_paddings
            )
            # The draft compiles under its own copy of the compilation
            # config, taken when it was loaded. The last stage pads the
            # hidden states it drafts from to these buckets, so the draft
            # needs a graph for every one of them.
            if isinstance(self.drafter, Eagle3Proposer):
                self.drafter.draft_vllm_config.compilation_config.compile_sizes = list(
                    self.num_tokens_paddings
                )
        logger.info(
            "Pipeline chunks: granularity %d tokens (KV block %d, block "
            "aligned %s), buckets added %s",
            granularity,
            self.cache_config.block_size,
            block_aligned,
            extra,
        )

    def profile_pipeline_chunks(self) -> dict[str, Any]:
        """Time this stage's forward at the points the pipeline chunk
        scheduler fits its step cost model from. Returns the chunk
        granularity and (tokens, prefix, ms) samples."""
        from vllm_torchtpu.core.pp_chunks import chunk_pairs, profile_points

        capacity = self._attention_schedule_capacity()
        schedule = None if capacity is None else capacity["mixed"]
        if schedule is not None:
            need = chunk_pairs(schedule, self.max_num_tokens, 0)
            if need > schedule[0]:
                raise RuntimeError(
                    f"A full step of {self.max_num_tokens} tokens from one "
                    f"request needs {need} (query block, KV block) pairs "
                    f"but the batched attention kernel's SMEM schedule "
                    f"holds {schedule[0]}; running it would halt the TPU "
                    "core. Use a smaller --max-num-batched-tokens, or "
                    "fewer --max-num-seqs or a shorter --max-model-len."
                )
        # A bucket counts this rank's rows; under prefill context parallelism
        # a step of that many rows per rank is pcp times as long, and the
        # scheduler sizes steps in tokens.
        pcp = (
            self.parallel_config.prefill_context_parallel_size
            if self._pcp_enabled
            else 1
        )
        step = self.scheduler_config.max_num_batched_tokens
        buckets = [b for b in self.num_tokens_paddings if b * pcp <= step]
        points = profile_points(
            buckets, self.max_num_tokens, self.max_model_len, schedule
        )
        samples = []
        started = time.perf_counter()
        for tokens, prefix in points:
            # Each point is timed twice; the faster run is kept.
            timings = []
            for _ in range(2):
                elapsed_ms = self._dummy_run(
                    tokens,
                    self.num_reqs_max_model_len,
                    self.max_num_blocks_per_req,
                    use_max_model_len=True,
                    profile_prefix=prefix,
                )
                assert elapsed_ms is not None
                timings.append(elapsed_ms)
            ms = min(timings)
            samples.append((int(tokens) * pcp, int(prefix), float(ms)))
        logger.info(
            "Pipeline step profile (%d points, %.1f s): %s",
            len(samples),
            time.perf_counter() - started,
            ", ".join(f"{t}+{p}: {ms:.1f} ms" for t, p, ms in samples),
        )
        granularity = self._pp_chunk_granularity
        assert granularity is not None
        return {
            # The scheduler sizes steps in tokens, like the samples above.
            "granularity": int(granularity) * pcp,
            "samples": samples,
            "schedule": schedule,
        }

    def _spec_verify_bucket_reachable(self, num_tokens: int, num_reqs: int) -> bool:
        """Whether a spec-decode verify step can land in this bucket pair.

        get_spec_decode_metadata samples num_draft_tokens + 1 positions per
        request with 0 <= num_draft_tokens <= K, so n real requests give
        n <= logits length <= n * (K + 1). A (padded_logits_length,
        padded_num_reqs) pair is reachable only if the ranges it pads overlap:
        n in (prev_num_reqs, num_reqs] and length in (prev_num_tokens,
        num_tokens]. E.g. with K=3, num_reqs=8 covers at most 32 positions, so
        padded_logits_length=768 never pairs with it.
        """
        assert self.speculative_config is not None
        k = self.speculative_config.num_speculative_tokens
        tokens_paddings = sorted(self.num_tokens_paddings)
        idx = bisect.bisect_left(tokens_paddings, num_tokens)
        prev_num_tokens = tokens_paddings[idx - 1] if idx > 0 else 0
        idx = bisect.bisect_left(self.num_reqs_paddings, num_reqs)
        prev_num_reqs = self.num_reqs_paddings[idx - 1] if idx > 0 else 0
        max_positions = num_reqs * (k + 1)
        return prev_num_reqs < num_tokens and prev_num_tokens < max_positions

    @contextlib.contextmanager
    def _precompile_timed(self, name: str):
        """Common boilerplate for each AOT bucket precompile pass."""
        logger.info("Compiling %s with different input shapes.", name)
        start = time.perf_counter()
        with _serving_torch_threads():
            yield
        logger.info("Compilation finished in %.2f [secs].", time.perf_counter() - start)
        self._update_num_xla_graphs(name)

    def _dummy_logits(self, num_reqs: int) -> torch.Tensor:
        return torch.zeros(
            (num_reqs, self.vocab_size),
            dtype=self._hidden_states_dtype,
        ).to(self.device)

    def _precompile_compute_selected_logits(self) -> None:
        hsize = self.model_config.get_hidden_size()
        # Serving calls this under execute_model's no_grad, and dynamo guards on
        # grad mode: warmed outside it, every entry missed and each bucket
        # recompiled on its first served step (~1 s each, ~130 per hour at c32).
        grad = (
            torch.no_grad()
            if envs.VLLM_TPU_WARM_SPEC_LOGITS_LENGTHS
            else contextlib.nullcontext()
        )
        with self._precompile_timed("compute_selected_logits"), grad:
            for num_tokens in self.num_tokens_paddings:
                dummy_hidden = torch.zeros(
                    (num_tokens, hsize),
                    dtype=self._hidden_states_dtype,
                ).to(self.device)
                for num_reqs in self.num_reqs_paddings:
                    indices = torch.zeros(num_reqs, dtype=torch.int32).to(self.device)
                    out = self.compute_selected_logits(dummy_hidden, indices)
                    synchronize_tensors(out)
                    if self._candidate_bounds is not None:
                        out = self.compute_selected_local_logits(dummy_hidden, indices)
                        synchronize_tensors(out)
                    logger.info(
                        "  -- num_tokens: %d, num_seqs: %d", num_tokens, num_reqs
                    )
                    if num_reqs >= min(num_tokens, self.max_num_reqs):
                        break
            # A spec-decode verify step samples final_logits_indices, whose
            # length is padded with num_tokens_paddings up to
            # max_num_reqs * (K + 1), not with num_reqs_paddings; with
            # max_num_reqs below that bound those lengths were never warmed
            # and compiled on first use while serving (~1 s each).
            if (
                self.speculative_config is not None
                and envs.VLLM_TPU_WARM_SPEC_LOGITS_LENGTHS
            ):
                k = self.speculative_config.num_speculative_tokens
                max_logits_len = _get_padded_token_len(
                    self.num_tokens_paddings,
                    min(self.max_num_reqs * (k + 1), self.num_tokens_paddings[-1]),
                )
                warmed = set(self.num_reqs_paddings)
                for length in self.num_tokens_paddings:
                    if length > max_logits_len or length in warmed:
                        continue
                    indices = torch.zeros(length, dtype=torch.int32).to(self.device)
                    for num_tokens in self.num_tokens_paddings:
                        if num_tokens < length:
                            continue
                        dummy_hidden = torch.zeros(
                            (num_tokens, hsize),
                            dtype=self._hidden_states_dtype,
                        ).to(self.device)
                        out = self.compute_selected_logits(dummy_hidden, indices)
                        synchronize_tensors(out)
                        if self._candidate_bounds is not None:
                            out = self.compute_selected_local_logits(
                                dummy_hidden, indices
                            )
                            synchronize_tensors(out)
                        logger.info(
                            "  -- num_tokens: %d, logits rows: %d", num_tokens, length
                        )

    def _precompile_compute_logits_from_hidden_states(self) -> None:
        hsize = self.model_config.get_hidden_size()
        # Served from execute_model's no_grad; dynamo guards on grad mode.
        with (
            self._precompile_timed("compute_logits_from_hidden_states"),
            torch.no_grad(),
        ):
            for num_reqs in self.num_reqs_paddings:
                dummy_hidden = torch.zeros(
                    (num_reqs, hsize),
                    dtype=self._hidden_states_dtype,
                ).to(self.device)
                out = self.compute_logits_from_hidden_states(dummy_hidden)
                synchronize_tensors(out)
                if self._candidate_bounds is not None:
                    out = self.compute_local_logits_from_hidden_states(dummy_hidden)
                    synchronize_tensors(out)
                logger.info("  -- num_seqs: %d", num_reqs)

    def _precompile_compute_selected_candidates(self) -> None:
        """The candidate logits program (VLLM_TPU_VERIFY_SHARD_TOPK) at every
        (hidden rows, logits rows) pair a spec verify chunk can bring: logits
        rows padded with num_tokens_paddings up to max_num_reqs * (K + 1)."""
        if self._shard_head_owner is None:
            return
        assert self.speculative_config is not None
        hsize = self.model_config.get_hidden_size()
        k = self.speculative_config.num_speculative_tokens
        max_logits_len = _get_padded_token_len(
            self.num_tokens_paddings,
            min(self.max_num_reqs * (k + 1), self.num_tokens_paddings[-1]),
        )
        lengths = sorted(
            {n for n in self.num_tokens_paddings if n <= max_logits_len}
            | {n for n in self.num_reqs_paddings if n <= max_logits_len}
        )
        with self._precompile_timed("compute_selected_candidates"), torch.no_grad():
            for num_tokens in self.num_tokens_paddings:
                dummy_hidden = torch.zeros(
                    (num_tokens, hsize),
                    dtype=self._hidden_states_dtype,
                ).to(self.device)
                for length in lengths:
                    if length > num_tokens:
                        break
                    indices = torch.zeros(length, dtype=torch.int32).to(self.device)
                    out = self.compute_selected_candidates(dummy_hidden, indices)
                    synchronize_tensors(out)
                    logger.info(
                        "  -- num_tokens: %d, logits rows: %d", num_tokens, length
                    )

    def _precompile_verify_candidates(
        self,
        num_tokens: int,
        bonus_logits_indices: torch.Tensor,
        target_logits_indices: torch.Tensor,
        draft_token_ids: torch.Tensor,
        draft_lengths: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        warm_accept_u: torch.Tensor,
        dummy_logits: torch.Tensor,
    ) -> None:
        """`_verify_candidates_compiled` (and, under
        VLLM_TPU_VERIFY_SHARD_CHECK, `_check_candidates_compiled`) at one
        (padded_logits_length, padded_num_reqs) bucket, at the dtypes
        `_sample_spec_verify_candidates` passes."""
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        assert self._shard_tie_counts is not None
        num_reqs = bonus_logits_indices.shape[0]
        width = self._shard_topk
        ranks = cast(Any, self._shard_head_owner).lm_head.tp_size
        candidates = torch.zeros(
            (num_tokens, ranks * 2 * width), dtype=torch.float32
        ).to(self.device)
        temps = torch.ones((num_reqs, 1), dtype=self._hidden_states_dtype).to(
            self.device
        )
        top_k = torch.zeros((num_reqs, 1), dtype=torch.int32).to(self.device)
        top_p = torch.ones((num_reqs, 1), dtype=torch.float32).to(self.device)
        bonus_u = torch.zeros((num_reqs, width), dtype=torch.float32).to(self.device)
        recover_u = torch.zeros((num_tokens, width), dtype=torch.float32).to(
            self.device
        )
        verify_cand_fn = (
            _direct(_verify_candidates_compiled, "verify_candidates")
            if envs.VLLM_TPU_VERIFY_DIRECT_EXEC
            else _verify_candidates_compiled
        )
        out, _ = verify_cand_fn(
            candidates,
            bonus_logits_indices,
            target_logits_indices,
            temps,
            top_k,
            top_p,
            bonus_u,
            warm_accept_u,
            recover_u,
            draft_token_ids,
            draft_lengths,
            segment_ids,
            group_indices,
            self.rejection_sampler.synthetic_conditional_rates,
            torch.zeros(2, dtype=torch.int32).to(self.device),
            self.speculative_config.num_speculative_tokens,
            self.rejection_sampler.synthetic_mode,
            width,
        )
        synchronize_tensors(out)
        if envs.VLLM_TPU_VERIFY_SHARD_CHECK:
            rows, emitted = _check_candidates_compiled(
                dummy_logits,
                candidates,
                out,
                bonus_logits_indices,
                target_logits_indices,
                temps,
                top_k,
                top_p,
                bonus_u,
                warm_accept_u,
                recover_u,
                draft_token_ids,
                draft_lengths,
                segment_ids,
                group_indices,
                self.rejection_sampler.synthetic_conditional_rates,
                torch.tensor(0, dtype=torch.int32).to(self.device),
                self.speculative_config.num_speculative_tokens,
                self.rejection_sampler.synthetic_mode,
                self._topk_candidate_blocks(),
                width,
            )
            synchronize_tensors(rows)
            synchronize_tensors(emitted)

    def _precompile_compute_top_tokens(self) -> None:
        if self._greedy_head_owner is None:
            return
        hsize = self.model_config.get_hidden_size()
        with self._precompile_timed("compute_selected_top_tokens"), torch.no_grad():
            for num_tokens in self.num_tokens_paddings:
                dummy_hidden = torch.zeros(
                    (num_tokens, hsize),
                    dtype=self._hidden_states_dtype,
                ).to(self.device)
                for num_reqs in self.num_reqs_paddings:
                    indices = torch.zeros(num_reqs, dtype=torch.int32).to(self.device)
                    out = self.compute_selected_top_tokens(dummy_hidden, indices)
                    synchronize_tensors(out)
                    if num_reqs >= min(num_tokens, self.max_num_reqs):
                        break
        if not _get_sequence_layout_planner_for_runner(
            self
        ).uses_selected_logits_hidden_states:
            return
        with (
            self._precompile_timed("compute_top_tokens_from_hidden_states"),
            torch.no_grad(),
        ):
            for num_reqs in self.num_reqs_paddings:
                dummy_hidden = torch.zeros(
                    (num_reqs, hsize),
                    dtype=self._hidden_states_dtype,
                ).to(self.device)
                out = self.compute_top_tokens_from_hidden_states(dummy_hidden)
                synchronize_tensors(out)

    def _precompile_structured_decoding(self) -> None:
        with self._precompile_timed("structured_decoding"):
            arange = self.structured_decoding_manager.structured_decode_arange
            for num_reqs in self.num_reqs_paddings:
                out = self.structured_decoding_manager.structured_decode(
                    self.structured_decoding_manager.require_structured_out_cpu[
                        :num_reqs
                    ].to(self.device),
                    self.structured_decoding_manager.grammar_bitmask_cpu[:num_reqs].to(
                        self.device
                    ),
                    self._dummy_logits(num_reqs),
                    arange,
                )
                synchronize_tensors(out)
                logger.info("  -- num_seqs: %d", num_reqs)
            # Prefill-only MTP skips _precompile_rejection_sampler(), so
            # we skip it here as well.
            if self.speculative_config is None or self._mtp_prefill_only:
                return
            # For spec decoding, target logits have padded_logits_length rows.
            max_target_rows = (
                self.structured_decoding_manager.target_grammar_bitmask_cpu.shape[0]
            )
            for num_tokens in self.num_tokens_paddings:
                if num_tokens > max_target_rows:
                    break
                out = self.structured_decoding_manager.structured_decode(
                    self.structured_decoding_manager.require_structured_out_target_cpu[
                        :num_tokens
                    ].to(self.device),
                    self.structured_decoding_manager.target_grammar_bitmask_cpu[
                        :num_tokens
                    ].to(self.device),
                    self._dummy_logits(num_tokens),
                    arange,
                )
                synchronize_tensors(out)
                logger.info("  -- target_logits_length: %d", num_tokens)

    def _precompile_sample_from_logits(self) -> None:
        with self._precompile_timed("sample_from_logits"):
            for num_reqs in self.num_reqs_paddings:
                dummy_logits = self._dummy_logits(num_reqs)
                dummy_temperatures = torch.ones(
                    (num_reqs, 1), dtype=self._hidden_states_dtype
                ).to(self.device)
                dummy_u = torch.rand_like(dummy_logits, dtype=torch.float32)
                dummy_top_k = torch.zeros((num_reqs, 1), dtype=torch.int32).to(
                    self.device
                )
                dummy_top_p = torch.ones((num_reqs, 1), dtype=torch.float32).to(
                    self.device
                )
                variants = [(False, 0), (True, 0)]
                if blocks := self._topk_candidate_blocks():
                    variants.append((False, blocks))
                for all_greedy, topk_candidates in variants:
                    out = self.sample_from_logits_func(
                        dummy_logits,
                        dummy_temperatures,
                        dummy_u,
                        dummy_top_k,
                        dummy_top_p,
                        all_greedy=all_greedy,
                        topk_candidates=topk_candidates,
                    )
                    synchronize_tensors(out)
                logger.info("  -- num_seqs: %d", num_reqs)

    def _precompile_gather_logprobs(self) -> None:
        with self._precompile_timed("gather_logprobs"):
            for num_reqs in self.num_reqs_paddings:
                out = self.gather_logprobs(
                    self._dummy_logits(num_reqs),
                    torch.zeros((num_reqs, 1), dtype=torch.int64).to(self.device),
                )
                synchronize_tensors(out.logprobs)
                logger.info("  -- num_seqs: %d", num_reqs)

    def _precompile_spec_logprobs(self) -> None:
        """Warm the logprobs graphs of a spec-decode verify step.

        A verify step with logprobs runs `spec_logprob_row_tokens` at every
        (padded_logits_length, padded_num_reqs) bucket the rejection sampler
        sees, then `gather_logprobs` over padded_logits_length rows, which
        `_precompile_gather_logprobs` (num_reqs buckets) does not cover.
        """
        assert self.speculative_config is not None
        k = self.speculative_config.num_speculative_tokens
        max_logits_len = _get_padded_token_len(
            self.num_tokens_paddings,
            min(self.max_num_reqs * (k + 1), self.num_tokens_paddings[-1]),
        )
        with self._precompile_timed("spec_logprobs"):
            for num_tokens in self.num_tokens_paddings:
                if num_tokens > max_logits_len:
                    break
                final_logits_indices = torch.zeros(
                    num_tokens, dtype=torch.int32, device=self.device
                )
                row_tokens = None
                for num_reqs in self.num_reqs_paddings:
                    if not self._spec_verify_bucket_reachable(num_tokens, num_reqs):
                        continue
                    row_tokens = self.spec_logprob_row_tokens(
                        torch.zeros(
                            (num_reqs, k + 1), dtype=torch.int32, device=self.device
                        ),
                        torch.zeros(num_reqs, dtype=torch.int32, device=self.device),
                        torch.zeros(num_reqs, dtype=torch.int32, device=self.device),
                        final_logits_indices,
                    )
                if row_tokens is None:
                    continue
                synchronize_tensors(row_tokens)
                out = self.gather_logprobs(self._dummy_logits(num_tokens), row_tokens)
                synchronize_tensors(out.logprobs)

    def _precompile_substitute_placeholder_token(self) -> None:
        if not self.scheduler_config.async_scheduling:
            return
        # next_tokens source lengths the runtime produces: stride-1 num_reqs
        # buckets (non-spec / pure-async), plus the bounded stride-(1+K) span
        # async eagle3 parks (max_num_reqs*(1+K); see sample_tokens) so the spec
        # substitute doesn't recompile per real num_reqs.
        next_lens = self._substitute_next_lens()
        # Served from execute_model's no_grad; dynamo guards on grad mode.
        grad = (
            torch.no_grad()
            if envs.VLLM_TPU_WARM_SPEC_LOGITS_LENGTHS
            else contextlib.nullcontext()
        )
        with self._precompile_timed("substitute_placeholder_token"), grad:
            for num_tokens in self.num_tokens_paddings:
                input_ids = torch.zeros(num_tokens, dtype=torch.int32).to(self.device)
                cur_input_indices = torch.zeros(num_tokens, dtype=torch.int32).to(
                    self.device
                )
                # -1 sentinel marks every slot as padding so the precompiled
                # program is byte-identical to the runtime JIT call.
                pre_next_tokens_indices = torch.full(
                    (num_tokens,), -1, dtype=torch.int32
                ).to(self.device)
                for nlen in next_lens:
                    next_tokens = torch.zeros(nlen, dtype=torch.int64).to(self.device)
                    out = _substitute_placeholder_token(
                        input_ids,
                        cur_input_indices,
                        pre_next_tokens_indices,
                        next_tokens,
                    )
                    synchronize_tensors(out)
                    if (
                        envs.VLLM_TPU_SUBST_FRESH_IDS
                        and self._fast_token_substitution
                        and nlen >= num_tokens
                    ):
                        # Steady-decode fast path: the source's dtype is the
                        # sampler's (int32 spec source, int64 otherwise).
                        for src_dtype in (torch.int32, torch.int64):
                            synchronize_tensors(
                                _subst_prefix_compiled(
                                    next_tokens.to(src_dtype),
                                    num_tokens,
                                    input_ids.dtype,
                                )
                            )
                            if envs.VLLM_TPU_SUBST_EXTRACT_FUSED:
                                # Steady verify: both index vectors are the
                                # padded logits length, = num_tokens here.
                                idx = torch.zeros(
                                    num_tokens, dtype=torch.int32, device=self.device
                                )
                                synchronize_tensors(
                                    _subst_prefix_extract_compiled(
                                        next_tokens.to(src_dtype),
                                        num_tokens,
                                        input_ids.dtype,
                                        idx,
                                        idx,
                                    )
                                )
                    logger.info("  -- num_tokens: %d, next_len: %d", num_tokens, nlen)

    def _precompile_rejection_sampler(self) -> None:
        """Warm the spec-decode verify path so it doesn't recompile at runtime.

        The rejection sampler is ``@torch.compile(backend="tpu",
        dynamic=False)`` -> a fresh graph per input shape, and the
        ``logits[...]`` gathers around it are eager. None are covered by
        ``_precompile_sampling_subgraphs`` (non-spec sampling only) or
        ``drafter.precompile()`` (draft forward only), so they recompile every
        time the verify length (``padded_logits_length``) lands in a new
        num-tokens bucket as requests finish and the batch shrinks. Replay the
        verify inner body (``_sample_spec_verify_chunk``) at every
        ``(padded_logits_length, padded_num_reqs)`` bucket the runtime can
        produce so the real call is a cache hit. Shared sync + async.

        Both verify sub-branches are distinct ``dynamic=False`` graphs, so warm
        each: greedy (``do_sampling=False`` ->
        ``_greedy_rejection_sample_with_segment``, prelude
        ``spec_bonus_and_target_logits``) and non-greedy (``do_sampling=True``
        -> ``_random_rejection_sample_with_segment``, prelude
        ``spec_gather_bonus_and_target_logits``). Which one runs is decided per
        step by ``input_batch.all_greedy`` and ``grammar_output``, so both are
        reachable and must be pre-compiled here; the greedy + structured-output
        combination reuses graphs warmed by these two passes.
        """
        if not (self._is_async_drafter):
            return
        assert self.speculative_config is not None
        assert self.rejection_sampler is not None
        k = self.speculative_config.num_speculative_tokens
        # The verify chunk samples at most num_reqs*(K+1) positions; bound the
        # padded_logits_length sweep to the bucket that covers the full batch.
        # Use min here because num_reqs*(K+1) can exceed max_num_batched_tokens
        # (which is the largest bucket), and logits rows never exceed the largest
        # bucket.
        max_logits_len = _get_padded_token_len(
            self.num_tokens_paddings,
            min(self.max_num_reqs * (k + 1), self.num_tokens_paddings[-1]),
        )
        with self._precompile_timed("rejection_sampler"):
            # The (padded_logits_length, padded_num_reqs) buckets, in the order the
            # nested sweep visits them.
            buckets = []
            for num_tokens in self.num_tokens_paddings:
                if num_tokens > max_logits_len:
                    break
                for num_reqs in self.num_reqs_paddings:
                    if not self._spec_verify_bucket_reachable(num_tokens, num_reqs):
                        continue
                    buckets.append((num_tokens, num_reqs))
                    if num_reqs >= min(num_tokens, self.max_num_reqs):
                        break
            # VLLM_TPU_PRECOMPILE_ROTATE_SPEC_VERIFY=1: each local rank starts the
            # sweep at a different bucket. Every rank compiles every bucket's graphs
            # here, in lockstep by default; rotated, a rank's later buckets are
            # mostly ones a peer has already put in the host's Tier-2 compile
            # cache. The warmups are rank-local (no collectives), so the order is
            # free; the set of buckets is unchanged.
            buckets = rotate_for_local_rank(buckets)
            for num_tokens, num_reqs in buckets:
                # padded_logits_length-shaped inputs; dtypes mirror
                # get_spec_decode_metadata so the graph is byte-identical.
                dummy_logits = torch.zeros(
                    (num_tokens, self.vocab_size),
                    dtype=self._hidden_states_dtype,
                ).to(self.device)
                draft_token_ids = torch.zeros(num_tokens, dtype=torch.int32).to(
                    self.device
                )
                target_logits_indices = torch.zeros(num_tokens, dtype=torch.int32).to(
                    self.device
                )
                segment_ids = torch.zeros(num_tokens, dtype=torch.int64).to(self.device)
                group_indices = torch.zeros(num_tokens, dtype=torch.int32).to(
                    self.device
                )
                # padded_num_reqs-shaped inputs.
                draft_lengths = torch.zeros(num_reqs, dtype=torch.int32).to(
                    self.device
                )
                bonus_logits_indices = torch.zeros(num_reqs, dtype=torch.int32).to(
                    self.device
                )
                warm_accept_u = torch.zeros(num_tokens, dtype=torch.float32).to(
                    self.device
                )
                # --- greedy verify path (do_sampling=False) ---
                bonus_token_ids, target_logits_warm = (
                    self.spec_bonus_and_target_logits(
                        dummy_logits, bonus_logits_indices, target_logits_indices
                    )
                )
                out = self.rejection_sampler(
                    draft_token_ids=draft_token_ids,
                    num_draft_tokens=draft_lengths,
                    target_logits=target_logits_warm,
                    bonus_token_ids=bonus_token_ids,
                    segment_ids=segment_ids,
                    group_indices=group_indices,
                    max_draft_tokens=k,
                    accept_u=(
                        warm_accept_u
                        if self.rejection_sampler.synthetic_mode
                        else None
                    ),
                )
                synchronize_tensors(out)
                if self._greedy_head_owner is not None:
                    self._precompile_top_token_verify(
                        num_tokens,
                        draft_token_ids,
                        target_logits_indices,
                        segment_ids,
                        group_indices,
                        draft_lengths,
                        bonus_logits_indices,
                        warm_accept_u,
                    )
                # --- non-greedy verify path (do_sampling=True) ---
                _, target_logits_ng = self.spec_gather_bonus_and_target_logits(
                    dummy_logits, bonus_logits_indices, target_logits_indices
                )
                warm_temps = torch.zeros(
                    (num_tokens, 1),
                    dtype=self._hidden_states_dtype,
                ).to(self.device)
                warm_top_k = torch.zeros((num_tokens, 1), dtype=torch.int32).to(
                    self.device
                )
                warm_top_p = torch.ones((num_tokens, 1), dtype=torch.float32).to(
                    self.device
                )
                warm_recover_u = torch.zeros(
                    (num_tokens, self.vocab_size),
                    dtype=torch.float32,
                ).to(self.device)
                out = self.rejection_sampler(
                    draft_token_ids=draft_token_ids,
                    num_draft_tokens=draft_lengths,
                    target_logits=target_logits_ng,
                    bonus_token_ids=bonus_token_ids,
                    segment_ids=segment_ids,
                    group_indices=group_indices,
                    max_draft_tokens=k,
                    temperatures=warm_temps,
                    top_k=warm_top_k,
                    top_p=warm_top_p,
                    accept_u=warm_accept_u,
                    recover_u=warm_recover_u,
                    do_sampling=True,
                )
                synchronize_tensors(out)
                if (
                    blocks := self._topk_candidate_blocks()
                ) and self._separate_candidates_verify_warm_needed():
                    out = self.rejection_sampler(
                        draft_token_ids=draft_token_ids,
                        num_draft_tokens=draft_lengths,
                        target_logits=target_logits_ng,
                        bonus_token_ids=bonus_token_ids,
                        segment_ids=segment_ids,
                        group_indices=group_indices,
                        max_draft_tokens=k,
                        temperatures=warm_temps,
                        top_k=warm_top_k,
                        top_p=warm_top_p,
                        accept_u=warm_accept_u,
                        recover_u=warm_recover_u,
                        do_sampling=True,
                        topk_candidates=blocks,
                    )
                    synchronize_tensors(out)
                    blocks = self._topk_candidate_blocks()
                    if blocks and self._separate_candidates_verify_warm_needed():
                        out = self.rejection_sampler(
                            draft_token_ids=draft_token_ids,
                            num_draft_tokens=draft_lengths,
                            target_logits=target_logits_ng,
                            bonus_token_ids=bonus_token_ids,
                            segment_ids=segment_ids,
                            group_indices=group_indices,
                            max_draft_tokens=k,
                            temperatures=warm_temps,
                            top_k=warm_top_k,
                            top_p=warm_top_p,
                            accept_u=warm_accept_u,
                            recover_u=warm_recover_u,
                            do_sampling=True,
                            topk_candidates=blocks,
                            candidates_only=self._sampler_candidates_only(blocks),
                        )
                        synchronize_tensors(out)
                    if envs.VLLM_TPU_VERIFY_FUSED:
                        self._precompile_verify_fused(
                            dummy_logits,
                            bonus_logits_indices,
                            target_logits_indices,
                            draft_token_ids,
                            draft_lengths,
                            segment_ids,
                            group_indices,
                            warm_accept_u,
                            warm_recover_u,
                        )
                    if self._candidate_bounds is not None:
                        self._precompile_candidate_verify(
                            num_tokens,
                            num_reqs,
                            draft_token_ids,
                            draft_lengths,
                            target_logits_indices,
                            bonus_logits_indices,
                            segment_ids,
                            group_indices,
                        )
                    if self._shard_head_owner is not None:
                        self._precompile_verify_candidates(
                            num_tokens,
                            bonus_logits_indices,
                            target_logits_indices,
                            draft_token_ids,
                            draft_lengths,
                            segment_ids,
                            group_indices,
                            warm_accept_u,
                            dummy_logits,
                        )
                    logger.info(
                        "  -- padded_logits_length: %d, num_seqs: %d",
                        num_tokens,
                        num_reqs,
                    )

    def _precompile_candidate_verify(
        self,
        num_tokens: int,
        num_reqs: int,
        draft_token_ids: torch.Tensor,
        draft_lengths: torch.Tensor,
        target_logits_indices: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
    ) -> None:
        """Warm the candidate verify program (VLLM_TPU_CANDIDATE_SAMPLING) at
        one (padded_logits_length, padded_num_reqs) bucket."""
        head = self._candidate_head
        assert head is not None
        warm_md = SpecDecodeMetadata(
            draft_token_ids=draft_token_ids,
            draft_lengths=draft_lengths,
            draft_lengths_cpu=np.zeros(num_reqs, dtype=np.int32),
            target_logits_indices=target_logits_indices,
            bonus_logits_indices=bonus_logits_indices,
            final_logits_indices=target_logits_indices,
            segment_ids=segment_ids,
            group_indices=group_indices,
        )
        warm_local = torch.zeros(
            (num_tokens, head.num_embeddings_per_partition),
            dtype=self._hidden_states_dtype,
        ).to(self.device)
        if not envs.VLLM_TPU_CANDIDATE_VERIFY_PROGRAM:
            out = self._sample_spec_verify_candidates(
                warm_local, warm_md, 0, 0, self._get_sampling_generator()
            )
            synchronize_tensors(out)
            return
        # The one-program verify at this bucket; serving runs it only at the
        # keys compiled here. The read-offset fold needs the slot-group
        # layouts of the real spec-decode warmup, so remember the bucket
        # (shapes only) for `_precompile_candidate_verify_ro`.
        self._cvp_compiling = True
        try:
            out = self._sample_spec_verify_candidates(
                warm_local, warm_md, 0, 0, self._get_sampling_generator(), False
            )
            synchronize_tensors(out)
        finally:
            self._cvp_compiling = False
        if (
            envs.VLLM_TPU_CANDIDATE_VERIFY_RO
            and self.mamba_slot_read_offsets is not None
        ):
            self.__dict__.setdefault("_cvro_buckets", []).append(
                (num_tokens, num_reqs)
                + tuple(
                    (tuple(t.shape), t.dtype)
                    for t in (
                        draft_token_ids,
                        draft_lengths,
                        target_logits_indices,
                        bonus_logits_indices,
                        segment_ids,
                        group_indices,
                    )
                )
            )

    def _precompile_candidate_verify_ro(self) -> None:
        """VLLM_TPU_CANDIDATE_VERIFY_RO: compile the candidate verify +
        read-offset scatter program at every bucket
        `_precompile_candidate_verify` warmed, for every slot-group layout the
        real spec-decode warmup produced, at every width a chunk can have
        (num_reqs_max_model_len, num_reqs_most_model_len and the recorded
        ones). Runs after `_warmup_spec_decode`; the scatter writes a scratch
        copy, so the live offsets are untouched. A chunk at any other key
        keeps the separate scatter (`_candidate_verify_one_program`)."""
        if not (
            envs.VLLM_TPU_CANDIDATE_VERIFY_PROGRAM
            and envs.VLLM_TPU_CANDIDATE_VERIFY_RO
            and envs.VLLM_TPU_FUSED_READ_OFFSET_UPDATE
            and self._candidate_bounds is not None
            and self.mamba_slot_read_offsets is not None
            and _on_tpu(self.mamba_slot_read_offsets)
        ):
            return
        head = self._candidate_head
        assert head is not None
        structures = sorted(self.__dict__.get("_cvro_structures", set()), key=repr)
        widths = sorted(
            {
                w
                for w in (self.num_reqs_max_model_len, self.num_reqs_most_model_len)
                if w
            }
            | self.__dict__.get("_cvro_widths", set())
        )
        buckets = list(dict.fromkeys(self.__dict__.get("_cvro_buckets", [])))
        self._cvro_warmed = True  # stop recording layouts
        if not structures or not buckets:
            logger.warning(
                "CANDIDATE_VERIFY_RO: no %s seen during warmup; every candidate "
                "verify chunk keeps the separate read-offset scatter",
                "read-offset slot groups" if not structures else "verify buckets",
            )
            return
        start = time.perf_counter()
        count = 0
        with self._precompile_timed("candidate verify + read-offset scatter"):
            scratch = self.mamba_slot_read_offsets.clone()
            self._cvp_compiling = True
            try:
                for num_tokens, num_reqs, *shapes in buckets:
                    (
                        draft_token_ids,
                        draft_lengths,
                        target_logits_indices,
                        bonus_logits_indices,
                        segment_ids,
                        group_indices,
                    ) = (
                        torch.zeros(shape, dtype=dtype).to(self.device)
                        for shape, dtype in shapes
                    )
                    warm_md = SpecDecodeMetadata(
                        draft_token_ids=draft_token_ids,
                        draft_lengths=draft_lengths,
                        draft_lengths_cpu=np.zeros(num_reqs, dtype=np.int32),
                        target_logits_indices=target_logits_indices,
                        bonus_logits_indices=bonus_logits_indices,
                        final_logits_indices=target_logits_indices,
                        segment_ids=segment_ids,
                        group_indices=group_indices,
                    )
                    warm_local = torch.zeros(
                        (num_tokens, head.num_embeddings_per_partition),
                        dtype=self._hidden_states_dtype,
                    ).to(self.device)
                    for (dtype, leads, alias), width in itertools.product(
                        structures, widths
                    ):
                        groups: list[torch.Tensor] = []
                        for i, lead in enumerate(leads):
                            groups.append(
                                groups[alias[i]]
                                if alias[i] != i
                                else torch.zeros((*lead, width), dtype=dtype).to(
                                    self.device
                                )
                            )
                        out = self._sample_spec_verify_candidates(
                            warm_local,
                            warm_md,
                            0,
                            0,
                            self._get_sampling_generator(),
                            (scratch, groups, 1),
                        )
                        synchronize_tensors(out)
                        count += 1
            finally:
                self._cvp_compiling = False
        logger.info(
            "CANDIDATE_VERIFY_RO warmup: %d candidate verify + scatter programs "
            "in %.1f s (%d buckets x widths %s x %d slot-group layouts %s)",
            count,
            time.perf_counter() - start,
            len(buckets),
            widths,
            len(structures),
            [(len(leads), leads[0] if leads else ()) for _, leads, _ in structures],
        )

    def _precompile_verify_fused(
        self,
        dummy_logits: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        target_logits_indices: torch.Tensor,
        draft_token_ids: torch.Tensor,
        draft_lengths: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        warm_accept_u: torch.Tensor,
        warm_recover_u: torch.Tensor,
    ) -> None:
        """`_verify_fused_compiled` at one (padded_logits_length,
        padded_num_reqs) bucket, with and without top-k candidates, at the
        dtypes `_sample_spec_verify_fused` passes."""
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        num_reqs = bonus_logits_indices.shape[0]
        temps = torch.ones((num_reqs, 1), dtype=dummy_logits.dtype).to(self.device)
        top_k = torch.zeros((num_reqs, 1), dtype=torch.int32).to(self.device)
        top_p = torch.ones((num_reqs, 1), dtype=torch.float32).to(self.device)
        bonus_u = torch.zeros((num_reqs, self.vocab_size), dtype=torch.float32).to(
            self.device
        )
        candidates = [0]
        if blocks := self._topk_candidate_blocks():
            candidates.append(blocks)
        # With the read-offset fold on, only the num_reqs variant runs.
        fold_ro = bool(
            envs.VLLM_TPU_VERIFY_FUSED_READ_OFFSETS
            and self.mamba_slot_read_offsets is not None
        )
        if envs.VLLM_TPU_VERIFY_ONE_DRAW:
            # The flat-draw variant, at the flat length the step draws.
            base_fn = _verify_fused_one_draw_compiled
            fn = (
                _direct(base_fn, "verify_one_draw")
                if envs.VLLM_TPU_VERIFY_DIRECT_EXEC
                else base_fn
            )
            uniforms: tuple[torch.Tensor, ...] = (
                torch.zeros(
                    _verify_uniforms_count(
                        num_reqs,
                        dummy_logits.shape[-1],
                        tuple(draft_token_ids.shape),
                        target_logits_indices.shape[0],
                    ),
                    dtype=torch.float32,
                ).to(self.device),
            )
        else:
            base_fn = _verify_fused_compiled
            fn = (
                _direct(base_fn, "verify_fused")
                if envs.VLLM_TPU_VERIFY_DIRECT_EXEC
                else base_fn
            )
            uniforms = (bonus_u, warm_accept_u, warm_recover_u)
        for topk_candidates in candidates:
            args = (
                dummy_logits,
                bonus_logits_indices,
                target_logits_indices,
                temps,
                top_k,
                top_p,
                *uniforms,
                draft_token_ids,
                draft_lengths,
                segment_ids,
                group_indices,
                self.rejection_sampler.synthetic_conditional_rates,
                self.speculative_config.num_speculative_tokens,
                self.rejection_sampler.synthetic_mode,
                topk_candidates,
                self._sampler_candidates_only(topk_candidates),
            )
            # VLLM_TPU_SAMPLER_LOGITS_BLOCKS: the step passes the mode as a
            # static arg on every one-draw call, so warm that variant.
            logits_blocks = (
                self._sampler_logits_blocks() if envs.VLLM_TPU_VERIFY_ONE_DRAW else 0
            )
            if fold_ro:
                if logits_blocks:
                    synchronize_tensors(
                        fn(*args, self._num_reqs_tensor(1), logits_blocks)
                    )
                else:
                    synchronize_tensors(fn(*args, self._num_reqs_tensor(1)))
                continue
            if logits_blocks:
                synchronize_tensors(fn(*args, None, logits_blocks))
            else:
                synchronize_tensors(fn(*args))
        if (
            envs.VLLM_TPU_VERIFY_RO_INGRAPH
            and envs.VLLM_TPU_VERIFY_ONE_DRAW
            and self.mamba_slot_read_offsets is not None
        ):
            # The verify + scatter variant needs the slot-group layout, which
            # only the real spec-decode warmup produces; remember this bucket
            # (shapes and dtypes only, no device memory held) for
            # `_precompile_verify_ro_ingraph`.
            self.__dict__.setdefault("_ro_ingraph_buckets", []).append(
                tuple(
                    (tuple(t.shape), t.dtype)
                    for t in (
                        dummy_logits,
                        bonus_logits_indices,
                        target_logits_indices,
                        draft_token_ids,
                        draft_lengths,
                        segment_ids,
                        group_indices,
                    )
                )
            )
        if envs.VLLM_TPU_VERIFY_ONE_DRAW and not getattr(
            self, "_verify_one_draw_stream_checked", False
        ):
            self._verify_one_draw_stream_checked = True
            self._log_verify_one_draw_stream(
                num_reqs,
                dummy_logits.shape[-1],
                tuple(draft_token_ids.shape),
                target_logits_indices.shape[0],
            )

    def _precompile_verify_ro_ingraph(self) -> None:
        """VLLM_TPU_VERIFY_RO_INGRAPH: compile the verify + read-offset
        scatter program at every verify bucket `_precompile_verify_fused`
        warmed, for every slot-group layout the real spec-decode warmup
        produced, at every width a step can have (num_reqs_max_model_len,
        num_reqs_most_model_len). Runs after `_warmup_spec_decode`; from then
        on a step takes the in-graph path only at a key compiled here
        (`_ro_ingraph_warmed_for`). The scatter writes a scratch copy, so the
        live offsets are untouched."""
        if not (
            envs.VLLM_TPU_VERIFY_RO_INGRAPH
            and envs.VLLM_TPU_VERIFY_ONE_DRAW
            and self.mamba_slot_read_offsets is not None
        ):
            return
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        structures = sorted(
            self.__dict__.get("_ro_ingraph_structures", set()), key=repr
        )
        widths = sorted(
            {
                w
                for w in (self.num_reqs_max_model_len, self.num_reqs_most_model_len)
                if w
            }
            | self.__dict__.get("_ro_ingraph_widths", set())
        )
        buckets = list(dict.fromkeys(self.__dict__.get("_ro_ingraph_buckets", [])))
        warmed: set = set()
        if not structures or not buckets:
            self._ro_ingraph_warmed = warmed
            logger.warning(
                "VERIFY_RO_INGRAPH: no %s seen during warmup; the in-graph path "
                "stays off and every step keeps the fold/separate path",
                "read-offset slot groups" if not structures else "verify buckets",
            )
            return
        candidates = [0]
        if blocks := self._topk_candidate_blocks():
            candidates.append(blocks)
        logits_blocks = self._sampler_logits_blocks()
        start = time.perf_counter()
        with self._precompile_timed("verify + read-offset scatter"):
            scratch = self.mamba_slot_read_offsets.clone()
            ro_num_reqs = self._num_reqs_tensor(1)
            for bucket in buckets:
                (
                    dummy_logits,
                    bonus_logits_indices,
                    target_logits_indices,
                    draft_token_ids,
                    draft_lengths,
                    segment_ids,
                    group_indices,
                ) = (
                    torch.zeros(shape, dtype=dtype).to(self.device)
                    for shape, dtype in bucket
                )
                num_reqs = bonus_logits_indices.shape[0]
                temps = torch.ones((num_reqs, 1), dtype=dummy_logits.dtype).to(
                    self.device
                )
                top_k = torch.zeros((num_reqs, 1), dtype=torch.int32).to(self.device)
                top_p = torch.ones((num_reqs, 1), dtype=torch.float32).to(self.device)
                u = torch.zeros(
                    _verify_uniforms_count(
                        num_reqs,
                        dummy_logits.shape[-1],
                        tuple(draft_token_ids.shape),
                        target_logits_indices.shape[0],
                    ),
                    dtype=torch.float32,
                ).to(self.device)
                for topk_candidates in candidates:
                    call_args = (
                        dummy_logits,
                        bonus_logits_indices,
                        target_logits_indices,
                        temps,
                        top_k,
                        top_p,
                        u,
                        draft_token_ids,
                        draft_lengths,
                        segment_ids,
                        group_indices,
                        self.rejection_sampler.synthetic_conditional_rates,
                        self.speculative_config.num_speculative_tokens,
                        self.rejection_sampler.synthetic_mode,
                        topk_candidates,
                        self._sampler_candidates_only(topk_candidates),
                    )
                    for (dtype, leads, alias), width in itertools.product(
                        structures, widths
                    ):
                        groups: list[torch.Tensor] = []
                        for i, lead in enumerate(leads):
                            groups.append(
                                groups[alias[i]]
                                if alias[i] != i
                                else torch.zeros((*lead, width), dtype=dtype).to(
                                    self.device
                                )
                            )
                        key = _ro_ingraph_key(groups, call_args, logits_blocks)
                        if key in warmed:
                            continue
                        direct = envs.VLLM_TPU_VERIFY_DIRECT_EXEC
                        if logits_blocks:
                            out = (
                                _direct(_verify_one_draw_ro_lb_compiled, "verify_ro_lb")
                                if direct
                                else _verify_one_draw_ro_lb_compiled
                            )(
                                scratch,
                                groups,
                                ro_num_reqs,
                                logits_blocks,
                                *call_args,
                            )
                        else:
                            out = (
                                _direct(_verify_one_draw_ro_compiled, "verify_ro")
                                if direct
                                else _verify_one_draw_ro_compiled
                            )(scratch, groups, ro_num_reqs, *call_args)
                        synchronize_tensors(out)
                        warmed.add(key)
        self._ro_ingraph_warmed = warmed
        logger.info(
            "VERIFY_RO_INGRAPH warmup: %d verify + scatter programs in %.1f s "
            "(%d verify buckets x %d top-k variants x widths %s x %d slot-group "
            "layouts %s)",
            len(warmed),
            time.perf_counter() - start,
            len(buckets),
            len(candidates),
            widths,
            len(structures),
            [(len(leads), leads[0] if leads else ()) for _, leads, _ in structures],
        )

    def _log_verify_one_draw_stream(
        self,
        bonus_rows: int,
        vocab: int,
        accept_shape: tuple[int, ...],
        recover_rows: int,
    ) -> None:
        """VLLM_TPU_VERIFY_ONE_DRAW: log once whether one flat draw reproduces
        the three separate draws bit for bit on this backend (two scratch
        generators, same seed; the serving generator is not touched). Equal:
        the selected tokens match the three-draw path exactly. Not equal: the
        same distribution, a different random stream."""
        try:
            seed = int(self.model_config.seed or 0)
            g_sep = torch.Generator(device=self.device)
            g_sep.manual_seed(seed)
            g_one = torch.Generator(device=self.device)
            g_one.manual_seed(seed)
            sep = [
                torch.rand(
                    shape, dtype=torch.float32, device=self.device, generator=g_sep
                ).reshape(-1)
                for shape in ((bonus_rows, vocab), accept_shape, (recover_rows, vocab))
            ]
            one = torch.rand(
                (_verify_uniforms_count(bonus_rows, vocab, accept_shape, recover_rows),),
                dtype=torch.float32,
                device=self.device,
                generator=g_one,
            )
            equal = bool(torch.equal(torch.cat(sep).cpu(), one.cpu()))
        except Exception as e:  # noqa: BLE001 - diagnostic only
            logger.info("VERIFY_ONE_DRAW stream check unavailable: %r", e)
            return
        logger.info(
            "VERIFY_ONE_DRAW stream check (rows %d, vocab %d): one draw %s the "
            "three separate draws",
            bonus_rows,
            vocab,
            "bit-equals" if equal else "DIFFERS from",
        )

    def _precompile_top_token_verify(
        self,
        num_tokens: int,
        draft_token_ids: torch.Tensor,
        target_logits_indices: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        draft_lengths: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        warm_accept_u: torch.Tensor,
    ) -> None:
        """The greedy verify path on greedy tokens (TPU_GREEDY_TOP_TOKENS)."""
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        tokens = torch.zeros((num_tokens, 1), dtype=torch.int64).to(self.device)
        bonus_token_ids, target_argmax = self.spec_bonus_and_target_tokens(
            tokens, bonus_logits_indices, target_logits_indices
        )
        out = self.rejection_sampler(
            draft_token_ids=draft_token_ids,
            num_draft_tokens=draft_lengths,
            target_logits=None,
            bonus_token_ids=bonus_token_ids,
            segment_ids=segment_ids,
            group_indices=group_indices,
            max_draft_tokens=self.speculative_config.num_speculative_tokens,
            accept_u=warm_accept_u if self.rejection_sampler.synthetic_mode else None,
            target_argmax=target_argmax,
        )
        synchronize_tensors(out)

    def _precompile_sampling_subgraphs(self) -> None:
        """Compile sampling-path subgraphs so their bottom-HBM reservations
        are visible to vLLM's available-memory probe in profile_run."""
        if self.is_pooling_model:
            # Pooling never computes logits or samples; the pooler has its
            # own precompile (_precompile_pooler_subgraphs).
            return
        if not self._pp_is_last:
            # Only the last stage holds the lm_head and samples.
            return
        self._precompile_compute_selected_logits()
        if _get_sequence_layout_planner_for_runner(
            self
        ).uses_selected_logits_hidden_states:
            self._precompile_compute_logits_from_hidden_states()
        self._precompile_compute_top_tokens()
        self._precompile_compute_selected_candidates()
        self._precompile_structured_decoding()
        self._precompile_sample_from_logits()
        self._precompile_gather_logprobs()

    def _resolve_static_pooler(self) -> None:
        """Pick the static compiled pooler for eligible embed poolers."""
        if envs.VLLM_TPU_STATIC_POOLER:
            self._static_pooler_spec, self._static_pooler_reason = (
                resolve_static_pooler_spec(self.model, self.model_config)
            )
        else:
            self._static_pooler_spec = None
            self._static_pooler_reason = "disabled by VLLM_TPU_STATIC_POOLER=0"
        if self._static_pooler_spec is not None:
            logger.info("Static pooler enabled: %s", self._static_pooler_spec)
        else:
            logger.info(
                "Static pooler disabled (%s); using the eager pooler.",
                self._static_pooler_reason,
            )
        if not self.enforce_eager and not envs.TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT:
            logger.warning(
                "Pooling model in compiled mode without "
                "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT: the pooler and other "
                "helper executables are recompiled on every start."
            )

    def _precompile_pooler_subgraphs(self) -> None:
        """AOT-compile the static pooler over the reachable (token, request)
        bucket grid.

        Uses the runtime buckets (num_tokens_paddings x num_reqs_paddings) with
        the logits precompile's pruning, and runs under no_grad like
        execute_model so the Dynamo guards match at serve time.
        """
        if not self.is_pooling_model or not self._pp_is_last:
            return
        spec = self._static_pooler_spec
        if spec is None:
            logger.info("Skipping pooler precompile: %s", self._static_pooler_reason)
            return
        hsize = self.model_config.get_hidden_size()
        with self._precompile_timed("static pooler"), torch.no_grad():
            dummy_hidden = None
            for num_tokens, num_reqs in iter_pooler_precompile_grid(
                self.num_tokens_paddings, self.num_reqs_paddings, self.max_num_reqs
            ):
                if dummy_hidden is None or dummy_hidden.shape[0] != num_tokens:
                    dummy_hidden = torch.zeros(
                        (num_tokens, hsize),
                        device=self.device,
                        dtype=self._hidden_states_dtype,
                    )
                inputs = build_dummy_static_pool_inputs(
                    spec, num_tokens, num_reqs, self.device
                )
                synchronize_tensors(static_pool(dummy_hidden, inputs, spec))
                logger.info("  -- num_tokens: %d, num_seqs: %d", num_tokens, num_reqs)

    def pp_handoff_hbm_reserve_bytes(self) -> int:
        """Device memory the ring hand-off's buffers can take beyond the
        model and the KV cache, allocated after profile_run
        (``pp_ring.hbm_reserve_bytes``); 0 without a pipeline or with the
        wave."""
        if self.parallel_config.pipeline_parallel_size <= 1 or not ring_handoff():
            return 0
        from vllm_torchtpu.core.pp_chunk_scheduler import uses_dynamic_chunks
        from vllm_torchtpu.core.pp_chunks import chunk_buckets, chunk_granularity

        if self._pp_intermediate_template is None:
            self._pp_intermediate_tensors(1, zeros=True)
        assert self._pp_intermediate_template is not None
        # The ring keeps a zero residual per token bucket a forward is padded
        # to. The chunk buckets join the paddings once the KV block size is
        # final (_add_pipeline_chunk_buckets); counted at the finest granule
        # here, they bound that sum from above.
        rows = set(self.num_tokens_paddings)
        if uses_dynamic_chunks(self.vllm_config):
            granularity = chunk_granularity(
                self.cache_config.block_size, self.max_num_tokens, False
            )
            rows |= set(chunk_buckets(self.max_num_tokens, granularity))
        return hbm_reserve_bytes(
            self.max_num_tokens,
            self._pp_intermediate_template,
            envs.TPU_PP_RING_DEPTH,
            sum(rows),
        )

    def capture_model(self) -> None:
        """Precompile every torch.compile subgraph across all input buckets."""
        self._add_pipeline_chunk_buckets()
        if self.parallel_config.pipeline_parallel_size > 1 and self._pp_wave is None:
            self._pp_intermediate_tensors(1, zeros=True)
            assert self._pp_intermediate_template is not None
            if (
                self._pp_topk_buffer is not None
                and self._pp_topk_buffer.shape[0] < self.max_num_tokens
            ):
                raise RuntimeError(
                    "the shared top-k table holds "
                    f"{self._pp_topk_buffer.shape[0]} rows, fewer than the "
                    f"{self.max_num_tokens} tokens a hand-off carries"
                )
            if ring_handoff():
                self._pp_wave = PPRing(
                    self.device,
                    self.max_num_tokens,
                    self._pp_intermediate_template,
                    depth=envs.TPU_PP_RING_DEPTH,
                )
            else:
                self._pp_wave = PPWave(
                    self.device, self.max_num_tokens, self._pp_intermediate_template
                )
            self._pp_wave.warmup()
        if self._megakernel is not None:
            self._megakernel.bind_and_warmup(self)
        if envs.VLLM_TPU_MK_MTP_PERSISTENT:
            from vllm_torchtpu.megakernel_runtime.qwen38_mtp_persistent import (
                attach_mtp_persistent,
            )

            attach_mtp_persistent(self)
        if self.enforce_eager:
            return
        with self.maybe_setup_dummy_loras(self.lora_config):
            with self._precompile_timed("model backbone"):
                self._precompile_backbone()

            self._precompile_sampling_subgraphs()
            self._precompile_pooler_subgraphs()
            self._precompile_mamba_rollback_helpers()
            self._precompile_spec_boundary_pairs()
            self._precompile_subtract_rejected()
            self._precompile_extract_drafts()
            self._precompile_sampling_copies()
            self._precompile_spec_tail()
            model_adapter = getattr(self, "model_adapter", None)
            precompile_inputs = getattr(model_adapter, "precompile_fused_inputs", None)
            if precompile_inputs is not None:
                with self._precompile_timed("fused model-adapter inputs"):
                    precompile_inputs(
                        self.num_tokens_paddings,
                        (self.num_reqs_max_model_len, self.num_reqs_most_model_len),
                    )
            self._precompile_prep_fold()

            # Precompile multimodal vision encoder graphs
            self.encoder_cudagraph_manager = maybe_create_mm_encoder_manager(
                self.vllm_config, self.device, self.model
            )
            if self.encoder_cudagraph_manager is not None:
                with self._precompile_timed("multimodal vision encoder"):
                    self.encoder_cudagraph_manager.precompile_vision_encoder()

            # Warm the drafter's forward + sampling subgraphs at every
            # bucket shape it may see at runtime.
            if self._mtp_prefill_only:
                if self._is_async_drafter:
                    self._async_drafter.precompile()
                    logger.info(
                        "Skipping rejection replay and decode/verify warmup "
                        "for prefill-only MTP"
                    )
                # Every pipeline stage takes part: the synthetic prefill
                # goes through the hand-off like a served one.
                self._warmup_mtp_prefill()
                # After the warmup, not before: only the last stage holds a
                # drafter, and a stage that raised first would leave the
                # others waiting at the warmup's hand-off barrier.
                self._check_draft_buckets()
            elif self._is_async_drafter:
                self._async_drafter.precompile()
                self._precompile_rejection_sampler()
                self._precompile_spec_logprobs()
                # The isolated precompiles above emit standalone fused
                # programs; the real per-step propose+verify+sampling
                # dispatch fuses them differently, so the first real
                # request would otherwise compile new graphs. Warm those
                # through the real two-phase spec-decode path.
                self._warmup_spec_decode()
                # Needs the slot-group layout the real warmup above produced.
                self._precompile_verify_ro_ingraph()
                self._precompile_candidate_verify_ro()

    def _check_draft_buckets(self) -> None:
        """Refuses to start a producer whose draft lacks a target bucket.

        The draft runs on the target's padded hidden states, so a step can
        reach it at any bucket in ``num_tokens_paddings``. It compiles one
        graph per size in its own copy of the compilation config, and with
        compile ranges disabled a size with no graph fails an assert in
        ``PiecewiseBackend`` on the first live step that pads to it. The
        warmup drives only the smallest bucket and cannot catch that.
        """
        if not isinstance(self.drafter, Eagle3Proposer):
            return
        draft_sizes = sorted(
            int(size)
            for size in self.drafter.draft_vllm_config.compilation_config.compile_sizes
            or ()
        )
        missing = sorted(set(self.num_tokens_paddings) - set(draft_sizes))
        if missing:
            raise RuntimeError(
                f"the MTP draft has no compiled graph for token buckets {missing}: "
                f"target buckets {self.num_tokens_paddings}, draft compile "
                f"sizes {draft_sizes}"
            )

    def _warmup_mtp_prefill(self) -> None:
        """Warm the real prefill-only MTP K1 proposal and nothing else.

        The real path may fail once while its draft forward is being cold
        compiled. Run one bounded retry during startup so no live request
        becomes the compiler probe.

        This lifecycle is intentionally separate from ``_warmup_spec_decode``:
        a prefill-only producer must never synthesize decode/verify work.

        The prompt lengths fill every per-rank token bucket
        (``num_tokens_paddings`` are per rank; a context-parallel step
        spreads the prompt over the ranks), so no live prompt is the first to
        run its bucket. The KV profile never runs the draft, so the largest
        bucket is where the draft's own program temporaries, such as an MoE
        token gather, first have to fit.

        Under a pipeline every stage runs the synthetic prefills, since the
        last stage's forward takes its input from the hand-off, and there is
        no retry: a stage retrying alone would leave the others waiting. A
        stage's output leaves it on its next launch (see ``PPWave``), and
        one forward alone has none, so each stage settles the burst right
        after each forward; those launches carry the prefill on to the last
        stage, whose forward waits for it.

        With TPU_PP_MTP_WARMUP_BARRIER the stages also meet at the host
        barrier of ``_pp_warmup_barrier`` before each prompt length. The last
        stage cold-compiles its draft inside the first one, after it has
        posted that step's receive; without the barrier the stages ahead of
        it send the next prompt's hand-off and wait for its receive on the
        ring's cross-host descriptor, whose store times out after 300 s.
        """
        if not envs.SPEC_WARMUP:
            return
        if self.enforce_eager or self.speculative_config is None:
            return
        pcp = (
            max(1, int(self.parallel_config.prefill_context_parallel_size))
            if self._pcp_enabled
            else 1
        )
        longest = min(
            self.max_model_len, int(self.scheduler_config.max_num_batched_tokens)
        )
        prompt_lens = sorted(
            {min(int(bucket) * pcp, longest) for bucket in self.num_tokens_paddings}
        )
        n0 = self.num_xla_graphs
        pipeline = self.parallel_config.pipeline_parallel_size > 1
        with (
            _suspend_kv_transfer_group(),
            self._precompile_timed("MTP real prefill warmup"),
        ):
            for P in prompt_lens:
                if pipeline:
                    assert self._pp_wave is not None
                    if envs.TPU_PP_MTP_WARMUP_BARRIER:
                        # q38 HIGHC-PPRING: every stage has finished the previous
                        # prompt, the last stage's draft compile included, before
                        # any stage sends this one's hand-off (x1c r j-ab73d6ff).
                        self._pp_warmup_barrier(f"MTP prefill warmup P={P}")
                    try:
                        warmed = self._warmup_one_mtp_prefill(P)
                    finally:
                        self._pp_wave.settle()
                    if not warmed:
                        raise RuntimeError(
                            f"MTP prefill warmup failed at P={P}; refusing to "
                            "start a producer whose first live proposal would "
                            "hit the same failure"
                        )
                elif not self._warmup_one_mtp_prefill(P, quiet=True):  # noqa: SIM102 (retry)
                    if not self._warmup_one_mtp_prefill(P):
                        raise RuntimeError(
                            f"MTP prefill warmup failed at P={P} after retry; "
                            "refusing to start a producer whose first live "
                            "proposal would hit the same failure"
                        )
        logger.info(
            "MTP prefill warmup at P=%s compiled %d graphs",
            prompt_lens,
            self.num_xla_graphs - n0,
        )

    def _warmup_one_mtp_prefill(self, P: int, quiet: bool = False) -> bool:
        """Run one synthetic prefill through target sampling + K1 propose."""
        from vllm.sampling_params import SamplingParams
        from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

        rid = "__mtp_prefill_warmup__"
        max_pos = min(self.max_model_len, P + 1)
        assert self.kv_cache_config is not None
        top = int(self.kv_cache_config.num_blocks)
        vllm_cfg = getattr(self, "vllm_config", None)
        group_nblks = []
        for group in self.kv_cache_config.kv_cache_groups:
            spec = group.kv_cache_spec
            if vllm_cfg is not None and hasattr(spec, "max_num_blocks_per_req"):
                n = min(
                    int(spec.max_num_blocks_per_req(vllm_cfg, max_pos)),
                    int(spec.max_num_blocks_per_req(vllm_cfg, self.max_model_len)),
                )
            else:
                size = int(spec.block_size)
                n = min(cdiv(max_pos, size), cdiv(self.max_model_len, size))
            group_nblks.append(n)
        max_nblk = sum(group_nblks)
        if top <= max_nblk + 1:
            raise RuntimeError(
                "MTP prefill warmup has not enough KV blocks for its "
                f"synthetic request: num_blocks={top}, required>{max_nblk + 1}"
            )
        # The top of the pool, one disjoint range per group.
        block_ids_per_group = _spec_warmup_block_ids(group_nblks, top - max_nblk)

        attempt_succeeded = True
        try:
            request = NewRequestData(
                req_id=rid,
                prompt_token_ids=[0] * P,
                mm_features=[],
                sampling_params=SamplingParams(temperature=0.0),
                pooling_params=None,
                block_ids=tuple(block_ids_per_group),
                num_computed_tokens=0,
                lora_request=None,
            )
            scheduler_output = SchedulerOutput.make_empty()
            scheduler_output.scheduled_new_reqs = [request]
            scheduler_output.num_scheduled_tokens = {rid: P}
            scheduler_output.total_num_scheduled_tokens = P
            self.execute_model(scheduler_output)
            self.sample_tokens(None)
            self.take_draft_token_ids()
        except Exception:
            attempt_succeeded = False
            if quiet:
                logger.warning(
                    "MTP prefill warmup P=%d first attempt failed; retrying once.",
                    P,
                    exc_info=True,
                )
            else:
                logger.exception("MTP prefill warmup P=%d failed", P)
        finally:
            cleanup_succeeded = self._warmup_spec_decode_cleanup(rid)

        if not cleanup_succeeded:
            raise RuntimeError(
                "MTP prefill warmup cleanup failed; refusing to retry or "
                "start with residual synthetic request state"
            )
        return attempt_succeeded

    def _precompile_backbone(self) -> None:
        """Compile the backbone for every token bucket.

        One trace serves the whole ladder unless the model's structure depends
        on the token count, in which case a bucket the current graph cannot
        serve gets a trace of its own and hands its executable back, leaving
        one executable per bucket either way (see
        vllm_torchtpu.compilation.shape_variants).
        """
        with shape_variants.warmup() as buckets:
            for num_tokens in self.num_tokens_paddings:
                logger.info("  -- num_tokens: %d", num_tokens)
                if buckets.needs_retrace(num_tokens):
                    shape_variants.retrace(self.model, self.vllm_config, num_tokens)
                self._dummy_run(
                    num_tokens,
                    self.num_reqs_max_model_len,
                    self.max_num_blocks_per_req,
                    use_max_model_len=True,
                )
                if self.most_model_len is not None:
                    assert self.num_reqs_most_model_len is not None
                    assert self.num_blocks_per_most_len_req is not None
                    self._dummy_run(
                        num_tokens,
                        self.num_reqs_most_model_len,
                        self.num_blocks_per_most_len_req,
                        use_max_model_len=False,
                    )
            if buckets.refused:
                # A refusal that no trace picked up leaves a raising closure in
                # the live graph, which would surface as a failed request. Fail
                # the start instead, where it can be read.
                raise shape_variants.ShapeSpecializationError(
                    f"warmup left token buckets uncompiled: {sorted(buckets.refused)}"
                )
        if self._pp_wave is not None:
            self._warmup_handoff_forwards()

    def _warmup_handoff_forwards(self) -> None:
        """Run every token bucket once through the pipeline hand-off.

        A stage's serving forward reads a slice of the received buffer and
        pads its output into the sent one, and those ops fuse with the
        forward's first and last programs; the standalone pass above leaves
        them to compile at the first serving step of each bucket, with every
        stage waiting. The stages run this pass in step, so it comes after
        the standalone pass, where each stage compiles its backbone on its
        own.
        """
        assert self._pp_wave is not None
        if envs.TPU_PP_WARMUP_BARRIER:
            self._pp_warmup_barrier()
        started = time.perf_counter()
        for num_tokens in self.num_tokens_paddings:
            self._dummy_run(
                num_tokens,
                self.num_reqs_max_model_len,
                self.max_num_blocks_per_req,
                use_max_model_len=True,
                through_handoff=True,
            )
            if self.most_model_len is not None:
                assert self.num_reqs_most_model_len is not None
                assert self.num_blocks_per_most_len_req is not None
                self._dummy_run(
                    num_tokens,
                    self.num_reqs_most_model_len,
                    self.num_blocks_per_most_len_req,
                    use_max_model_len=False,
                    through_handoff=True,
                )
        self._pp_wave.settle()
        synchronize_device()
        logger.info(
            "Pipeline hand-off warmup: %d buckets in %.1f s",
            len(self.num_tokens_paddings),
            time.perf_counter() - started,
        )

    def _pp_warmup_barrier(self, what: str = "hand-off warmup") -> None:
        """Meet every pipeline stage before the hand-off warmup
        (TPU_PP_WARMUP_BARRIER), or before one prompt length of the MTP
        prefill warmup (TPU_PP_MTP_WARMUP_BARRIER); ``what`` names it in
        the log line.

        Each stage compiles its standalone forwards on its own, so stages
        reach the hand-off warmup as far apart as their compile times. The
        warmup's first transfer then waits on the ring's cross-host
        descriptor, whose store times out after 300 s. A barrier on the
        world group's CPU (gloo) group, after this stage's device work has
        drained, absorbs that skew under the process group's own timeout,
        so the warmup starts with every stage compiled.
        """
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_world_group

        started = time.perf_counter()
        synchronize_device()
        dist.barrier(group=get_world_group().cpu_group)
        logger.info(
            "Pipeline %s barrier: waited %.1f s for the other stages",
            what,
            time.perf_counter() - started,
        )

    def _precompile_mamba_state_seed_copies(self) -> None:
        """Warm the seed-copy program for every raw-pool set at every bucket
        length, so the first real block-boundary crossing does not compile
        mid-serving. Runs right after the pool zero-fill sync: the pools must
        be quiescent when their donation is first compiled (see the note in
        initialize_kv_cache). All-zero indices copy the null block onto
        itself; src and dst are distinct tensors (dynamo specializes on
        src-is-dst otherwise).
        """
        if not self._mamba_copy_plan and not self.kv_cache_raw_tensors:
            return
        raw_sets: dict[tuple[int, ...], list[torch.Tensor]] = {}
        for _, raws in self._mamba_copy_plan:
            raw_sets.setdefault(tuple(id(r) for r in raws), raws)
        if self.kv_cache_raw_tensors:
            raw_sets.setdefault(
                tuple(id(r) for r in self.kv_cache_raw_tensors),
                self.kv_cache_raw_tensors,
            )
        # Serving calls the program under execute_model's no_grad, and dynamo
        # guards on grad mode: compile it the same way.
        with self._precompile_timed("mamba state seed copies"), torch.no_grad():
            num_groups = max(
                1,
                len(self._mamba_copy_plan),
                len(self.kv_cache_config.kv_cache_groups)
                if self.kv_cache_config is not None
                else 0,
            )
            limit = self._bucket_len(
                num_groups * self.max_num_reqs * self._pool_block_split
            )
            n = 8
            while n <= limit:
                src = torch.zeros(n, dtype=torch.int32).to(self.device)
                dst = torch.zeros(n, dtype=torch.int32).to(self.device)
                for raws in raw_sets.values():
                    self._copy_mamba_state_blocks(raws, src, dst)
                n *= 4
            for raws in raw_sets.values():
                synchronize_tensors(raws)

    def _precompile_subtract_rejected(self) -> None:
        """VLLM_TPU_SUBTRACT_REJECTED_COMPILED: compile the rejected-count
        correction for steady spec decode at every request count (exact and
        bucketed source rows), this step's request slots, and the token bucket
        that holds `rows * (1 + K)` verify tokens; with
        VLLM_TPU_SUBTRACT_REJECTED_PAD_ROWS also `max_num_reqs` rows at every
        token bucket (prefill/mixed steps). Other shapes (a prefill joining)
        stay on the eager ops; see `_subtract_compiled_shapes`."""
        if not (
            envs.VLLM_TPU_SUBTRACT_REJECTED_COMPILED
            and self.speculative_config
            and self.scheduler_config.async_scheduling
        ):
            return
        targets = {
            n for n in (self.num_reqs_max_model_len, self.num_reqs_most_model_len) if n
        }
        pad_rows = envs.VLLM_TPU_SUBTRACT_REJECTED_PAD_ROWS
        shapes = _subtract_rejected_shapes(
            self.max_num_reqs,
            1 + self.speculative_config.num_speculative_tokens,
            self.num_tokens_paddings,
            targets,
            pad_rows,
        )
        # Serving calls both programs under execute_model's no_grad, and dynamo
        # guards on grad mode: warmed outside it, every shape compiled again on
        # its first served step.
        grad = (
            torch.no_grad()
            if envs.VLLM_TPU_SUBTRACT_REJECTED_WARM_NO_GRAD
            else contextlib.nullcontext()
        )
        with self._precompile_timed("async-spec rejected-count correction"), grad:
            if pad_rows:
                # The row pad itself is an eager op, one program per row count.
                for n in range(1, self.max_num_reqs):
                    synchronize_tensors(
                        _pad_rejected_rows_compiled(
                            torch.zeros(n, dtype=torch.int32).to(self.device),
                            self.max_num_reqs,
                        )
                    )
            for rows, tokens, target in sorted(shapes):
                synchronize_tensors(
                    _subtract_num_rejected_tokens_compiled(
                        torch.zeros(target, dtype=torch.int32).to(self.device),
                        torch.zeros(tokens, dtype=torch.int32).to(self.device),
                        torch.zeros(rows, dtype=torch.int32).to(self.device),
                        torch.full((target,), -1, dtype=torch.int32).to(self.device),
                        torch.full((tokens,), -1, dtype=torch.int32).to(self.device),
                    )
                )
        self._subtract_compiled_shapes = frozenset(shapes)

    def _precompile_extract_drafts(self) -> None:
        """VLLM_TPU_EXTRACT_DRAFTS_COMPILED: compile the verified-draft gather
        for every (token bucket, padded logits length) pair a verify step can
        reach, under no_grad like execute_model, so serving never compiles it."""
        if not (
            envs.VLLM_TPU_EXTRACT_DRAFTS_COMPILED
            and self.speculative_config
            and self.scheduler_config.async_scheduling
        ):
            return
        k = self.speculative_config.num_speculative_tokens
        max_logits_len = _get_padded_token_len(
            self.num_tokens_paddings,
            min(self.max_num_reqs * (k + 1), self.num_tokens_paddings[-1]),
        )
        shapes = _extract_drafts_shapes(self.num_tokens_paddings, max_logits_len)
        with (
            self._precompile_timed(f"verified-draft gather ({len(shapes)} shapes)"),
            torch.no_grad(),
        ):
            for num_tokens, logits_len in shapes:
                # dtypes mirror serving: int32 input ids (input_ids_cpu) and
                # int32 logits indices (get_spec_decode_metadata).
                synchronize_tensors(
                    _extract_drafts_compiled(
                        torch.zeros(num_tokens, dtype=torch.int32).to(self.device),
                        torch.zeros(logits_len, dtype=torch.int32).to(self.device),
                        torch.zeros(logits_len, dtype=torch.int32).to(self.device),
                    )
                )

    def _precompile_sampling_copies(self) -> None:
        """VLLM_TPU_SAMPLING_COPIES_WHOLE: run InputBatch's whole-buffer
        sampling refresh once per buffer, so its single shape compiles here and
        not on the first served batch change. It copies the CPU buffers'
        current values, exactly what the next refresh copies anyway."""
        if not envs.VLLM_TPU_SAMPLING_COPIES_WHOLE:
            return
        input_batch = getattr(self, "input_batch", None)
        pairs = [
            (getattr(input_batch, dev, None), getattr(input_batch, cpu, None))
            for dev, cpu in _SAMPLING_COPY_PAIRS
        ]
        pairs = [
            (d, c)
            for d, c in pairs
            if isinstance(d, torch.Tensor) and isinstance(c, torch.Tensor)
        ]
        if not pairs:
            return
        with self._precompile_timed("whole sampling-buffer copies"), torch.no_grad():
            for dev, cpu in pairs:
                synchronize_tensors(_copy_slice_whole(cpu, dev, dev.shape[0]))

    def _precompile_spec_tail(self) -> None:
        """VLLM_TPU_SPEC_TAIL_COMPILED / VLLM_TPU_SPEC_TAIL_STACK: compile the
        one-chunk spec tail (and unstacked-drafts variant for SPEC_TAIL_COMPILED
        or GLUE_FOLD) for every live request count, so serving never compiles
        it."""
        want_spec_tail = bool(envs.VLLM_TPU_SPEC_TAIL_COMPILED)
        want_glue_stack = bool(envs.VLLM_TPU_GLUE_FOLD and envs.VLLM_TPU_SPEC_TAIL_STACK)
        if not (
            (want_spec_tail or want_glue_stack)
            and self.speculative_config
            and self.scheduler_config.async_scheduling
        ):
            return
        k = self.speculative_config.num_speculative_tokens
        bound = self.max_num_reqs * (1 + k)
        bucketed = getattr(getattr(self, "drafter", None), "bucketed_drafts", False)
        # VLLM_TPU_SPEC_TAIL_STACK: the unstacked-drafts variant at the
        # drafter's loop bucket p for each request count.
        stack_bucket = (
            getattr(getattr(self, "drafter", None), "_loop_bucket", None)
            if envs.VLLM_TPU_SPEC_TAIL_STACK and not bucketed
            else None
        )
        if not want_spec_tail and stack_bucket is None:
            return
        # VLLM_TPU_SPEC_TAIL_DENSE_STEP0: the step-0 base lengths serving can
        # hand over -- MK draft step 0's token is [capacity] long, the chunk's
        # request capacity (`Eagle3Proposer._draft_rows_len`).
        dense_step0_caps = (
            sorted(
                {
                    int(c)
                    for c in (
                        getattr(self, "num_reqs_max_model_len", None),
                        getattr(self, "num_reqs_most_model_len", None),
                    )
                    if c
                }
            )
            if stack_bucket is not None and envs.VLLM_TPU_SPEC_TAIL_DENSE_STEP0
            else []
        )
        # VLLM_TPU_MK_DRAFT_STEP0_LOOP_PROGRAM: that program's K tokens are all
        # [capacity] long (its loop runs at the request capacity), not [p].
        step0_loop_caps = (
            sorted(
                {
                    int(c)
                    for c in (
                        getattr(self, "num_reqs_max_model_len", None),
                        getattr(self, "num_reqs_most_model_len", None),
                    )
                    if c
                }
            )
            if stack_bucket is not None and envs.VLLM_TPU_MK_DRAFT_STEP0_LOOP_PROGRAM
            else []
        )
        with self._precompile_timed("async-spec substitution tail"):
            for num_reqs in range(1, self.max_num_reqs + 1):
                rows = _get_padded_num_reqs_with_upper_limit(
                    num_reqs, self.max_num_reqs
                )
                next_tokens = torch.full((rows, k + 1), -1, dtype=torch.int32).to(
                    self.device
                )
                drafts = torch.zeros(
                    (rows if bucketed else num_reqs, k), dtype=torch.int32
                ).to(self.device)
                draft_lengths = torch.zeros(rows, dtype=torch.int32).to(self.device)
                if want_spec_tail:
                    synchronize_tensors(
                        _spec_tail_compiled(
                            next_tokens,
                            drafts,
                            draft_lengths,
                            rows if bucketed else num_reqs,
                            None if bucketed else num_reqs,
                            bound,
                        )
                    )
                if stack_bucket is not None:
                    # The drafter's K per-step [p] tokens (int32, as
                    # greedy_draft_token returns them).
                    steps = [
                        torch.zeros(stack_bucket(num_reqs), dtype=torch.int32).to(
                            self.device
                        )
                        for _ in range(k)
                    ]
                    if want_spec_tail:
                        synchronize_tensors(
                            _spec_tail_stack_compiled(
                                next_tokens,
                                draft_lengths,
                                num_reqs,
                                num_reqs,
                                bound,
                                num_reqs,
                                *steps,
                            )
                        )
                        self._spec_tail_stack_keys.add(
                            _spec_tail_stack_key(
                                next_tokens, draft_lengths, num_reqs, steps
                            )
                        )
                    if want_glue_stack:
                        bonus = torch.zeros((num_reqs, 1), dtype=torch.int32).to(
                            self.device
                        )
                        synchronize_tensors(
                            _glue_assemble_stack_compiled(
                                bonus,
                                num_reqs,
                                num_reqs,
                                bound,
                                *steps,
                            )
                        )
                        self._glue_assemble_stack_keys.add(
                            _glue_assemble_stack_key(bonus, num_reqs, num_reqs, steps)
                        )
                    for cap in step0_loop_caps:
                        if cap <= steps[0].shape[0]:
                            continue  # the [p] key above already
                        cap_steps = [
                            torch.zeros(cap, dtype=torch.int32).to(self.device)
                            for _ in range(k)
                        ]
                        synchronize_tensors(
                            _spec_tail_stack_compiled(
                                next_tokens,
                                draft_lengths,
                                num_reqs,
                                num_reqs,
                                bound,
                                num_reqs,
                                *cap_steps,
                            )
                        )
                        self._spec_tail_stack_keys.add(
                            _spec_tail_stack_key(
                                next_tokens, draft_lengths, num_reqs, cap_steps
                            )
                        )
                    for cap in dense_step0_caps:
                        if cap < steps[0].shape[0]:
                            continue
                        # VLLM_TPU_SPEC_TAIL_DENSE_STEP0: step 0 as a [:p]
                        # view of a [cap] int32 base (MK draft step 0's
                        # token at the chunk's request capacity).
                        base = torch.zeros(cap, dtype=torch.int32).to(self.device)
                        step0 = base[: steps[0].shape[0]]
                        synchronize_tensors(
                            _spec_tail_stack_dense0_compiled(
                                next_tokens,
                                draft_lengths,
                                num_reqs,
                                num_reqs,
                                bound,
                                num_reqs,
                                step0.shape[0],
                                base,
                                *steps[1:],
                            )
                        )
                        self._spec_tail_stack_keys.add(
                            _spec_tail_stack_dense0_key(
                                next_tokens,
                                draft_lengths,
                                num_reqs,
                                [step0, *steps[1:]],
                                base,
                            )
                        )

    def _precompile_prep_fold(self) -> None:
        """VLLM_TPU_PREFWD_PREP_FOLD: compile the folded prep program for every
        steady verify step it can serve (`_prep_fold_shapes`, both source
        dtypes, each request-slot count), under no_grad like execute_model, and
        record the keys: serving folds only these, so it never compiles."""
        adapter = getattr(self, "model_adapter", None)
        if not (
            envs.VLLM_TPU_PREFWD_PREP_FOLD
            and self.speculative_config
            and self.scheduler_config.async_scheduling
            and adapter is not None
            and getattr(adapter, "prep_fold_supported", lambda: False)()
        ):
            return
        start = time.perf_counter()
        k = self.speculative_config.num_speculative_tokens
        bound = self.max_num_reqs * (1 + k)
        targets = {
            n for n in (self.num_reqs_max_model_len, self.num_reqs_most_model_len) if n
        }
        width = 1 + k
        paths = {
            "1:1 slice": (
                _prep_fold_shapes(self.max_num_reqs, width, self.num_tokens_paddings),
                False,
            ),
            "scatter": (
                _prep_fold_scatter_shapes(
                    self.max_num_reqs, width, self.num_tokens_paddings
                ),
                True,
            ),
        }
        keys: set[tuple] = set()
        counts: dict[str, int] = {}

        def dev(shape, dtype, fill=0):
            return torch.full(shape, fill, dtype=dtype).to(self.device)

        with torch.no_grad():
            for target in sorted(targets):
                starts = dev((target + 1,), self.query_start_loc_cpu.dtype)
                state = dev((target,), torch.int32)
                adapter_args, static = adapter.prep_fold_warm_args(starts, state)
                for path, (shapes, scatter) in paths.items():
                    for rows, tokens in sorted(shapes):
                        if rows > target:
                            continue
                        subst_args = (
                            (
                                dev((tokens,), self.input_ids_cpu.dtype),
                                torch.arange(tokens, dtype=torch.int32).to(self.device),
                                dev((tokens,), torch.int32, -1),
                            )
                            if scatter
                            else ()
                        )
                        for src_dtype in (torch.int32, torch.int64):
                            args = (
                                dev((target,), self.seq_lens_cpu.dtype),
                                dev((tokens,), self.positions_cpu.dtype),
                                dev((rows,), torch.int32),
                                dev((target,), torch.int32, -1),
                                dev((tokens,), torch.int32, -1),
                                dev((bound,), src_dtype),
                                dev((tokens,), torch.int32),
                                dev((tokens,), torch.int32),
                                *adapter_args,
                                *subst_args,
                            )
                            kw = dict(
                                num_tokens=tokens, ids_dtype=self.input_ids_cpu.dtype
                            )
                            kw.update(static)
                            out = (
                                _direct(_prep_fold_compiled, "prep_fold")
                                if envs.VLLM_TPU_FOLD_DIRECT_EXEC
                                else _prep_fold_compiled
                            )(*args, **kw)
                            synchronize_tensors([*out[:-1], *out[-1]])
                            key = _prep_fold_key(args, kw)
                            if key not in keys:
                                keys.add(key)
                                counts[path] = counts.get(path, 0) + 1
        self._prep_fold_keys = frozenset(keys)
        logger.info(
            "PREFWD_PREP_FOLD: warmed %d keys (%s) in %.1f s",
            len(keys),
            ", ".join(f"{path}: {counts.get(path, 0)}" for path in paths),
            time.perf_counter() - start,
        )

    def _precompile_mamba_rollback_helpers(self) -> None:
        """Warm the compiled rollback scatters at every bucket length.

        Mamba block-boundary crossings do not occur during the synthetic
        warmup request (unlike the reset scatter, which the real warmup
        path exercises), so without this the first real crossing would
        compile XLA mid-serving while lockstep peers wait at their next
        collective. All-zero indices write the null slot, moving no state.
        Crossings accumulate across every mamba group in a step, and the
        prefix-hit CoW pairs `_apply_kv_cache_block_copies` migrates are at
        most one per (request, kv-cache group) per step, so the ladder tops
        out at num_groups * max_num_reqs; src and dst must be DISTINCT
        tensors or dynamo specializes the migrate graph on src-is-dst and
        the real two-tensor call retraces mid-serving.

        Both callers run under execute_model's no_grad, and dynamo guards on
        grad mode: warmed outside it, every entry missed and each bucket
        recompiled on its first served use (~50 ms, all ranks in lockstep).
        """
        offsets = self.mamba_slot_read_offsets
        if offsets is None:
            return
        with self._precompile_timed("mamba rollback helpers"), torch.no_grad():
            num_groups = max(
                1,
                len(self._mamba_copy_plan),
                len(self.kv_cache_config.kv_cache_groups)
                if self.kv_cache_config is not None
                else 0,
            )
            limit = max(128, self._bucket_len(num_groups * self.max_num_reqs))
            n = 8
            while n <= limit:
                src = torch.zeros(n, dtype=torch.long).to(offsets.device)
                dst = torch.zeros(n, dtype=torch.long).to(offsets.device)
                _rollback_offsets_seed_compiled(offsets, dst)
                _rollback_offsets_migrate_compiled(offsets, src, dst)
                n *= 4
            synchronize_tensors(offsets)

    def _precompile_spec_boundary_pairs(self) -> None:
        """Warm the boundary-copy pair program at every candidate count
        `_plan_spec_boundary_copies` pads to; the copies themselves reuse
        the precompiled seed-copy lengths. All-zero entries name no copy.
        """
        if not self._copies_spec_boundary_states():
            return
        width = self._mamba_ckpt_window + 1
        num_cols = 3 + len(self._mamba_copy_plan) * width
        sizes = {
            min(self._bucket_len(n), max(n, self.max_num_reqs))
            for n in range(1, self.max_num_reqs + 1)
        }
        # Not under no_grad: the one caller (`_copy_spec_boundary_states`)
        # runs in sample_tokens, which keeps grad mode on, and dynamo guards
        # on grad mode.
        with self._precompile_timed("mamba boundary-state pairs"):
            for n in sorted(sizes):
                entries = torch.zeros((n, num_cols), dtype=torch.int32).to(self.device)
                seq_lens = torch.zeros(n, dtype=torch.int32).to(self.device)
                num_valid = torch.zeros(n, dtype=torch.int32).to(self.device)
                _spec_boundary_pairs_compiled(
                    entries, seq_lens, num_valid, self._mamba_column_stride(), width
                )

    def _warmup_spec_decode(self) -> None:
        """Warm the real spec-decode dispatch so the first request doesn't recompile.

        The isolated AOT precompile (``drafter.precompile`` /
        ``_precompile_rejection_sampler``) emits *standalone* fused programs, but
        torch-tpu's DEFER_AND_FUSE fuses the per-step propose + verify + sampling
        ops into *combined* programs that depend on the live dispatch sequence —
        which an isolated precompile cannot reproduce. The only way to emit those
        exact fused programs is to run the real two-phase execute path once. We
        do that here on synthetic requests -- both greedy and non-greedy
        (do_sampling=True), since the two verify+sample paths fuse into distinct
        programs -- then fully tear each request down so serving starts from a
        clean batch. execute_model / sample_tokens
        branch internally on async_scheduling, so this same body warms whichever
        mode the process is configured for: in async it auto-routes through the
        real async dispatch (the unified device-seeded propose,
        _assemble_async_spec_substitution, cross-step subtract/extract), which
        an isolated precompile likewise can't
        reproduce. The contiguous prefill + >=2 decode steps form the async
        cross-step chain (step N reads the AsyncPreResults parked by step N-1).

        Bounded + value-insensitive: only shapes matter, so token/position VALUES
        are irrelevant. Wrapped so any failure degrades to "no warmup" (the first
        request just pays the bounded recompiles, as before) rather than breaking
        serving.
        """
        if not envs.SPEC_WARMUP:
            return  # escape hatch / A-B toggle
        if self.enforce_eager:
            return
        if not (self._is_async_drafter):
            return
        if self.input_batch.num_reqs != 0:
            logger.warning("skip spec-decode warmup: input_batch not empty")
            return

        n0 = self.num_xla_graphs
        # These SchedulerOutputs are built locally and therefore have no
        # scheduler-generated kv_connector_metadata. They must not start real
        # PD transfers or bind synthetic requests into the connector.
        with (
            _suspend_kv_transfer_group(),
            self._precompile_timed("spec-decode real warmup"),
        ):
            # (1) First-pass / first-decode shapes depend on the prompt length:
            # sweep one synthetic request per prompt-token bucket at nr=1. Each
            # runs the REAL two-phase propose+verify+sampling dispatch, so
            # torch-tpu emits the same fused programs serving will hit.
            for i, P in enumerate(self.num_tokens_paddings):
                # A single request's prompt can't exceed max_model_len; skip
                # token buckets above it (they only arise as batched totals,
                # covered by the num_reqs sweep below). Without this, a P >
                # max_model_len synthetic prompt overflows token_ids_cpu
                # (shape [.., max_model_len]) when max_num_batched_tokens >
                # max_model_len, e.g. small max_model_len configs.
                if int(P) > self.max_model_len:
                    continue
                # Greedy and non-greedy (do_sampling=True) verify+sample are
                # DISTINCT fused programs, so sweep both at every prompt bucket.
                for kw in _warmup_sampling_kwargs(self._shard_head_owner is not None):
                    if not self._warmup_one_spec_request(
                        int(P), idx=i, quiet=True, **kw
                    ):
                        # First attempt cold-compiles the draft forward; a
                        # SymInt from that cold compile can leak into the
                        # dynamic=False gather wrapper on the first bucket. Retry
                        # once now that the forward is compiled and returns
                        # concrete-shaped tensors (this attempt logs loudly if it
                        # also fails).
                        self._warmup_one_spec_request(int(P), idx=i, **kw)
            # (2) Batched spec steps. A bucketed-draft proposer depends on no
            # exact request count, so one count per program-bucket combination
            # (`_spec_warmup_bucket_grid`), each with a short decode run and a
            # mixed verify+prefill step, covers every count serving visits.
            # Other drafters keep the full count sweep below.
            if self.scheduler_config.max_num_seqs > 1 and getattr(
                getattr(self, "drafter", None), "bucketed_drafts", False
            ):
                P_small = int(self.num_tokens_paddings[0])
                sweep = self._spec_warmup_bucket_grid(mixed=True)
                logger.info(
                    "spec-decode warmup: bucket grid of %d request counts %s",
                    len(sweep),
                    sweep,
                )
                for R in sweep:
                    for kw in _warmup_sampling_kwargs(
                        self._shard_head_owner is not None
                    ):
                        self._warmup_spec_batch(
                            int(R), P_small, short=True, mixed=True, **kw
                        )
            elif self.scheduler_config.max_num_seqs > 1:
                max_reqs = int(self.scheduler_config.max_num_seqs)
                prompt_buckets = [
                    int(P)
                    for P in self.num_tokens_paddings
                    if int(P) <= self.max_model_len
                ]
                paddings = [
                    int(R) for R in self.num_reqs_paddings if 1 < int(R) <= max_reqs
                ]
                counts = (
                    range(2, max_reqs + 1)
                    if self.scheduler_config.async_scheduling
                    else paddings
                )
                variants = _warmup_sampling_kwargs(self._shard_head_owner is not None)
                for R in counts:
                    for kw in variants:
                        self._warmup_spec_batch(R, prompt_buckets[0], **kw)
                if prompt_buckets[-1] != prompt_buckets[0]:
                    for R in paddings:
                        for kw in variants:
                            self._warmup_spec_batch(R, prompt_buckets[-1], **kw)
        logger.info("spec-decode warmup compiled %d graphs", self.num_xla_graphs - n0)

    def _spec_warmup_bucket_grid(self, mixed: bool) -> list[int]:
        """Request counts to warm: the first count at which any program bucket
        of a verify step changes (request pad, token bucket, logits-row bucket,
        draft-row bucket), for decode-only steps and, with `mixed`,
        verify+prefill steps. With bucketed drafts the programs are keyed on
        these buckets only, so one count per combination covers every count."""
        assert self.speculative_config is not None
        K = self.speculative_config.num_speculative_tokens
        drafter = self.drafter
        block = int(getattr(drafter, "block_size", K + 1))
        max_reqs = int(self.max_num_reqs)
        budget = int(self.max_num_tokens)
        pads = list(self.num_tokens_paddings)

        def tok_bucket(n: int) -> int:
            return _get_padded_token_len(pads, n) if n <= pads[-1] else pads[-1]

        seen: set[tuple] = set()
        grid: list[int] = []
        for R in range(1, max_reqs + 1):
            keys = []
            if budget >= R * (1 + K):
                keys.append(
                    (
                        "decode",
                        _get_padded_num_reqs_with_upper_limit(R, max_reqs),
                        tok_bucket(R * (1 + K)),
                        tok_bucket(R * block),
                    )
                )
            if mixed and max_reqs >= R + 1 and budget >= R * (1 + K) + 1:
                keys.append(
                    (
                        "mixed",
                        _get_padded_num_reqs_with_upper_limit(R + 1, max_reqs),
                        tok_bucket(R * (1 + K) + 1),
                        tok_bucket((R + 1) * block),
                    )
                )
            new = [k for k in keys if k not in seen]
            if new:
                seen.update(new)
                grid.append(R)
        return grid

    def _warmup_spec_batch(
        self,
        R: int,
        P: int,
        greedy: bool = True,
        *,
        short: bool = False,
        mixed: bool = False,
        candidates: bool = False,
    ) -> None:
        """Warm an nr=R decode batch: prefill R synthetic requests then decode
        them together so the multi-request fused programs are compiled.

        greedy=False routes the non-greedy (do_sampling=True) verify+sample
        fusion, which is a distinct set of programs from the greedy path."""
        from vllm.v1.core.sched.output import (
            CachedRequestData,
            NewRequestData,
            SchedulerOutput,
        )

        assert self.speculative_config is not None
        assert self.kv_cache_config is not None
        K = self.speculative_config.num_speculative_tokens
        room = self.max_model_len - P
        n_decode = min(3 if short else max(5, K + 2), max(0, room // (1 + K) - 1))
        max_pos = min(self.max_model_len, P + n_decode * (1 + K))
        # Per-group block counts in the group's own block-table units (see
        # _warmup_one_spec_request); a request's groups take back-to-back
        # ranges (_spec_warmup_block_ids), so ids stay disjoint across groups
        # and requests.
        group_nblks = [
            group.kv_cache_spec.max_num_blocks_per_req(self.vllm_config, max_pos)
            for group in self.kv_cache_config.kv_cache_groups
        ]
        nblk = sum(group_nblks)
        top = int(self.kv_cache_config.num_blocks)
        if top <= R * nblk + 1:
            logger.warning("skip spec-decode warmup R=%d: not enough kv blocks", R)
            return
        rids = [f"__spec_warmup_b{R}_{j}__" for j in range(R)]
        mix_rid = f"__spec_warmup_b{R}_mix"
        mix_ids: list[str] = []
        sp = _warmup_sampling_params(greedy, self._shard_topk - 1 if candidates else 0)
        logger.info(
            "spec-decode warmup batch: R=%d P=%d greedy=%s candidates=%s",
            R,
            P,
            greedy,
            candidates,
        )
        try:
            # Match the low-block working set used by the LIFO BlockPool
            # workaround. High physical block ids can trigger the v7x SC2
            # indexed-KV halt even though they are inside the allocated pool.
            # Warmup runs before serving, with no live scheduler requests;
            # reserve block 0 and keep each synthetic request's range disjoint.
            new_reqs = []
            for j, rid in enumerate(rids):
                lo = 1 + j * nblk
                new_reqs.append(
                    NewRequestData(
                        req_id=rid,
                        prompt_token_ids=[0] * P,
                        mm_features=[],
                        sampling_params=sp,
                        pooling_params=None,
                        block_ids=_spec_warmup_block_ids(group_nblks, lo),
                        num_computed_tokens=0,
                        lora_request=None,
                    )
                )
            # Prefill in chunks that respect the pre-allocated host token buffers.
            # A single R*P prefill overflows positions_np ([max_num_tokens]) when
            # Decode below schedules R*(1+K) <= max_num_tokens, so only
            # the prefill needs chunking; the nr=R decode shape is unchanged.
            reqs_per_chunk = max(1, self.max_num_tokens // P)
            for c0 in range(0, R, reqs_per_chunk):
                chunk = new_reqs[c0 : c0 + reqs_per_chunk]
                so = SchedulerOutput.make_empty()
                so.scheduled_new_reqs = chunk
                so.num_scheduled_tokens = {r.req_id: P for r in chunk}
                so.total_num_scheduled_tokens = len(chunk) * P
                assert self.execute_model(so) is None
                self.sample_tokens(None)
                self.take_draft_token_ids()
            # ---- decode all R together: real nr=R propose + verify + sample ---
            nct = [P] * R
            for t in range(n_decode):
                all_token_ids = _spec_warmup_all_token_ids(rids, nct)
                creq = CachedRequestData(
                    req_ids=list(rids),
                    resumed_req_ids=set(),
                    new_token_ids=[],
                    all_token_ids=all_token_ids,
                    new_block_ids=[None] * R,
                    num_computed_tokens=list(nct),
                    num_output_tokens=[t + 1] * R,
                )
                so = SchedulerOutput.make_empty()
                so.scheduled_cached_reqs = creq
                so.num_scheduled_tokens = {rid: 1 + K for rid in rids}
                so.total_num_scheduled_tokens = R * (1 + K)
                so.scheduled_spec_decode_tokens = {rid: [0] * K for rid in rids}
                assert self.execute_model(so) is None
                self.sample_tokens(None)
                self.take_draft_token_ids()
                nct = [x + 1 for x in nct]
            if (
                mixed
                and self.max_num_reqs >= R + 1
                and int(self.max_num_tokens) - R * (1 + K) >= P
            ):
                # Mixed verify+prefill steps at the full step budget: R verify
                # windows plus one prefill chunk filling the budget, then two
                # prefill requests sharing the step while the first finishes.
                # Saturated serving runs both shapes; the decode-only steps
                # above never compile them.
                P_mix = int(self.max_num_tokens) - R * (1 + K)
                P_mix = max(P, min(P_mix, self.max_model_len - (1 + K) - 1))
                mix_nblks = [
                    min(
                        cdiv(P_mix + 1 + K, int(g.kv_cache_spec.block_size)),
                        cdiv(self.max_model_len, int(g.kv_cache_spec.block_size)),
                    )
                    for g in self.kv_cache_config.kv_cache_groups
                ]
                mix_nblk = sum(mix_nblks)
                variants = [[P_mix]]
                if self.max_num_reqs >= R + 2 and P_mix >= 2 * P:
                    variants.append([P_mix // 2, P_mix - P_mix // 2])
                prev_ids: list[str] = []
                base_lo = 1 + R * nblk
                for vi, plist in enumerate(variants):
                    if top <= base_lo + (vi + 1) * len(plist) * mix_nblk + 1:
                        break
                    extras = []
                    for k_, Pk in enumerate(plist):
                        lo = base_lo + (vi * 2 + k_) * mix_nblk
                        extras.append(
                            NewRequestData(
                                req_id=f"{mix_rid}{vi}_{k_}",
                                prompt_token_ids=[0] * Pk,
                                mm_features=[],
                                sampling_params=sp,
                                pooling_params=None,
                                block_ids=_spec_warmup_block_ids(mix_nblks, lo),
                                num_computed_tokens=0,
                                lora_request=None,
                            )
                        )
                    mix_ids.extend(e.req_id for e in extras)
                    all_token_ids = _spec_warmup_all_token_ids(rids, nct)
                    creq = CachedRequestData(
                        req_ids=list(rids),
                        resumed_req_ids=set(),
                        new_token_ids=[],
                        all_token_ids=all_token_ids,
                        new_block_ids=[None] * R,
                        num_computed_tokens=list(nct),
                        num_output_tokens=[n_decode + 1 + vi] * R,
                    )
                    so = SchedulerOutput.make_empty()
                    so.scheduled_new_reqs = extras
                    so.scheduled_cached_reqs = creq
                    so.num_scheduled_tokens = {rid: 1 + K for rid in rids}
                    for e, Pk in zip(extras, plist):
                        so.num_scheduled_tokens[e.req_id] = Pk
                    so.total_num_scheduled_tokens = R * (1 + K) + sum(plist)
                    so.scheduled_spec_decode_tokens = {rid: [0] * K for rid in rids}
                    # The previous variant's prefill requests finish in this
                    # step, as a prompt's last chunk does in serving.
                    so.finished_req_ids = set(prev_ids)
                    assert self.execute_model(so) is None
                    self.sample_tokens(None)
                    self.take_draft_token_ids()
                    nct = [x + 1 for x in nct]
                    prev_ids = [e.req_id for e in extras]
        except Exception:
            logger.exception("spec-decode warmup R=%d failed; continuing", R)
        finally:
            self._warmup_spec_decode_cleanup(rids + mix_ids)

    def _warmup_one_spec_request(
        self,
        P: int,
        idx: int,
        quiet: bool = False,
        greedy: bool = True,
        candidates: bool = False,
    ) -> bool:
        """Run one synthetic spec-decode request (prefill P + decodes).

        Returns True on success, False if the warmup raised (and was caught).
        The caller retries a failed bucket once: the first attempt cold-compiles
        the draft forward, and a SymInt from that cold compile can leak into the
        dynamic=False gather wrapper on the very first bucket; the retry runs with
        the forward already compiled (returning concrete-shaped tensors).
        """
        from vllm.v1.core.sched.output import (
            CachedRequestData,
            NewRequestData,
            SchedulerOutput,
        )

        rid = f"__spec_warmup_{idx}__"
        assert self.speculative_config is not None
        assert self.kv_cache_config is not None
        K = self.speculative_config.num_speculative_tokens
        # The contexts (num_computed_tokens) to run decode steps at: a short walk
        # near the prefill.
        room = self.max_model_len - P
        n_dec = min(max(5, K + 2), max(0, room // (1 + K) - 1))
        decode_ncts = [P + t for t in range(n_dec)]
        # Reuse low physical block ids, as in _warmup_spec_batch and the LIFO
        # BlockPool workaround, rather than exercising the SC2-sensitive end
        # of the pool. Warmup runs before serving and tears down each request;
        # real requests overwrite their valid KV positions on first prefill.
        # Cover the highest context this request reaches, reserving block 0.
        # Count blocks per kv-cache group the way vLLM sizes that group's
        # block-table row: groups differ on hybrid models (mamba vs
        # attention), an attention block spans block_size x DCP tokens of
        # context, and the runner-level self.block_size predates the
        # executor's post-load block-size finalization.
        # Groups get disjoint ranges (_spec_warmup_block_ids).
        max_pos = min(self.max_model_len, max([P] + decode_ncts) + (1 + K))
        top = int(self.kv_cache_config.num_blocks)
        group_nblks = [
            group.kv_cache_spec.max_num_blocks_per_req(self.vllm_config, max_pos)
            for group in self.kv_cache_config.kv_cache_groups
        ]
        if top <= sum(group_nblks) + 1:
            logger.warning("skip spec-decode warmup P=%d: not enough kv blocks", P)
            return False
        block_ids = _spec_warmup_block_ids(group_nblks, 1)
        sp = _warmup_sampling_params(greedy, self._shard_topk - 1 if candidates else 0)
        try:
            # ---- prefill ----
            new_req = NewRequestData(
                req_id=rid,
                prompt_token_ids=[0] * P,
                mm_features=[],
                sampling_params=sp,
                pooling_params=None,
                block_ids=block_ids,
                num_computed_tokens=0,
                lora_request=None,
            )
            so = SchedulerOutput.make_empty()
            so.scheduled_new_reqs = [new_req]
            so.num_scheduled_tokens = {rid: P}
            so.total_num_scheduled_tokens = P
            assert self.execute_model(so) is None
            self.sample_tokens(None)
            d = self.take_draft_token_ids()
            cur = d.draft_token_ids[0] if d and d.draft_token_ids else [0] * K
            # ---- decode steps (real propose + verify + sampling) ----
            for t, nct in enumerate(decode_ncts):
                all_token_ids = _spec_warmup_all_token_ids([rid], [nct])
                creq = CachedRequestData(
                    req_ids=[rid],
                    resumed_req_ids=set(),
                    new_token_ids=[],
                    all_token_ids=all_token_ids,
                    new_block_ids=[None],
                    num_computed_tokens=[nct],
                    num_output_tokens=[t + 1],
                )
                so = SchedulerOutput.make_empty()
                so.scheduled_cached_reqs = creq
                so.num_scheduled_tokens = {rid: 1 + K}
                so.total_num_scheduled_tokens = 1 + K
                so.scheduled_spec_decode_tokens = {rid: [int(x) for x in list(cur)[:K]]}
                assert self.execute_model(so) is None
                self.sample_tokens(None)
                d = self.take_draft_token_ids()
                if d and d.draft_token_ids:
                    cur = d.draft_token_ids[0]
        except (MegakernelSetupError, MegakernelConfigError):
            # A requested MK program failed (compile or run): fatal unless
            # VLLM_TPU_MK_ALLOW_FALLBACK=1. "Continuing" served a dead draft
            # (exos j-5ac1be1f: all requests failed after the warmup swallowed it).
            if not envs.VLLM_TPU_MK_ALLOW_FALLBACK:
                raise
            logger.exception("spec-decode warmup P=%d: MK failed; continuing", P)
            return False
        except Exception:
            if quiet:
                # First attempt: a SymInt from the draft forward's cold compile
                # can leak into the dynamic=False gather wrapper. The caller
                # retries once (forward now compiled -> concrete shapes), so log
                # quietly and let the retry surface a genuine failure.
                # WARNING, not DEBUG: this except catches a *rank-local*
                # exception raised inside a *collective* region. The raising
                # rank unwinds and retries while its peers stay blocked in
                # the collective, so a swallowed failure here surfaces as a
                # cluster-wide hang with no log line to explain it. Keep it
                # visible even on the quiet first attempt.
                logger.warning(
                    "spec-decode warmup P=%d first attempt failed; retrying. "
                    "Under DP/EP this can desynchronize ranks — if startup "
                    "hangs after this line, that is the cause.",
                    P,
                    exc_info=True,
                )
            else:
                logger.exception("spec-decode warmup P=%d failed; continuing", P)
            return False
        finally:
            self._warmup_spec_decode_cleanup(rid)
        return True

    def _warmup_spec_decode_cleanup(self, rids) -> bool:
        """Tear down the synthetic warmup request(s) so serving starts clean."""
        from vllm.v1.core.sched.output import SchedulerOutput

        cleanup_succeeded = True
        if isinstance(rids, str):
            rids = [rids]
        # Reset the two-phase guard: a half-finished step would otherwise make
        # the first real execute_model raise the "State error".
        self.execute_model_state = None
        # The last async warmup step parks an AsyncPreResults (in-flight D2H copy
        # + optimistic 1+K placeholders) with no follower step to drain it.
        # Finish the copy and null it BEFORE the drain below so the drain's
        # _flush_disjoint_async_results early-returns instead of issuing a stray
        # D2H / placeholder rollback on the torn-down synthetic request, and no
        # in-flight copy host buffer is freed mid-transfer (defensive: covers the
        # `if present:`-skip path). No-op in sync (always None).
        if self._pre_async_results is not None:
            try:
                self._pre_async_results.wait_for_copy()
            except Exception:
                cleanup_succeeded = False
                logger.exception("spec-decode warmup async copy wait failed")
            self._pre_async_results = None
        try:
            idx_map = self.input_batch.req_id_to_index
            present = {r for r in rids if r in self.requests or r in idx_map}
            if present:
                so = SchedulerOutput.make_empty()
                so.finished_req_ids = set(present)
                # total==0 -> _update_states removes + condenses, then early
                # return (no forward / sample_tokens needed).
                self.execute_model(so)
                self.execute_model_state = None
        except Exception:
            cleanup_succeeded = False
            logger.exception("spec-decode warmup drain failed")
        # Belt-and-suspenders: drop any synthetic state defensively.
        for r in rids:
            try:
                self.requests.pop(r, None)
            except Exception:
                cleanup_succeeded = False
                logger.exception("spec-decode warmup request cleanup failed")
        for attr in ("_draft_token_ids",):
            try:
                if hasattr(self.spec_decode_manager, attr):
                    setattr(self.spec_decode_manager, attr, None)
            except Exception:
                cleanup_succeeded = False
                logger.exception("spec-decode warmup draft cleanup failed")
        try:
            if isinstance(self.drafter, (DFlashProposer, Eagle3Proposer)):
                self.drafter.draft_chunks = None
        except Exception:
            cleanup_succeeded = False
            logger.exception("spec-decode warmup chunk cleanup failed")
        self._pre_async_results = None
        self.mm_embed_inputs = None
        if self.input_batch.num_reqs != 0:
            cleanup_succeeded = False
            logger.warning(
                "spec-decode warmup left batch non-empty (%d)",
                self.input_batch.num_reqs,
            )
        remaining = {
            r
            for r in rids
            if r in self.requests or r in self.input_batch.req_id_to_index
        }
        if remaining:
            cleanup_succeeded = False
            logger.warning(
                "spec-decode warmup state still contains %s", sorted(remaining)
            )
        return cleanup_succeeded

    @contextmanager
    def _profile_isolated_cache(self) -> Iterator[None]:
        # Isolate the kv=0-specialized profile compile into a dedicated
        # subdirectory ("profile_cache") so it can be cached across warm
        # restarts without colliding with the real serving cache (kv > 0)
        # or across different models / TP sizes / dtypes.
        import hashlib

        from vllm.compilation.caching import aot_compile_hash_factors

        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        cc = self.vllm_config.compilation_config
        base_cache_dir = cc.cache_dir or vllm_envs.VLLM_CACHE_ROOT
        factors = aot_compile_hash_factors(self.vllm_config)
        factors.append(compute_tpu_compilation_hash(self.vllm_config))
        hash_key = hashlib.sha256(str(factors).encode()).hexdigest()[:10]
        saved_cache_dir = cc.cache_dir
        cc.cache_dir = os.path.join(base_cache_dir, "profile_cache", hash_key)
        os.makedirs(cc.cache_dir, exist_ok=True)
        try:
            yield
        finally:
            cc.cache_dir = saved_cache_dir

    def profile_run(
        self,
        num_tokens: int,
    ) -> None:
        from vllm.compilation.wrapper import reset_compile_wrapper

        from vllm_torchtpu.layers.adapter.linear_common import (
            _get_quantized_matmul_fp4_op,
            _get_quantized_matmul_op,
        )

        # set_current_vllm_config is required for the post-reset compile
        # path: reset_compile_wrapper restores the wrapper's original
        # forward code, so the next trace re-instantiates CustomOps that
        # call get_current_vllm_config().
        cc = self.vllm_config.compilation_config
        saved_cache = (cc.cache_dir, cc.local_cache_dir)
        saved_sizes = cc.compile_sizes
        with set_current_vllm_config(self.vllm_config):
            self._initialize_attention_kernels()
            # Pre-warm FP8 quantized-matmul lock; Dynamo can't trace Lock.
            _get_quantized_matmul_op()
            # Same for the NVFP4 W4A16 matmul op.
            _get_quantized_matmul_fp4_op()

            # Compile backbone here so XLA materializes the FP8 activation
            # slab; vLLM's post-probe sees the real HBM. Cache writes are
            # disabled so the kv=0-specialized graph never lands in the
            # persistent serving cache. Compile only the max token bucket:
            # every program loaded on the TPU holds a permanent bottom-of-HBM
            # program-region reservation, and the kv=0-specialized graphs are
            # dead after the dynamo reset below — one throwaway program keeps
            # the region within budget for capture_model's full bucket ladder.
            with self._profile_isolated_cache():
                cc.compile_sizes = [num_tokens]
                self._dummy_run(
                    num_tokens, self.num_reqs_max_model_len, self.max_num_blocks_per_req
                )
            reset_compile_wrapper(self.model)
            # reset_compile_wrapper wipes cache_dir; restore so
            # capture_model can read/write the persistent cache.
            cc.cache_dir, cc.local_cache_dir = saved_cache
            cc.compile_sizes = saved_sizes
            torch._dynamo.reset()
            direct_dispatch.reset()
            synchronize_device()

            # Sampling subgraphs (Phase A) — uses the restored cache_dir.
            # Pooling models compile their pooler grid here instead.
            if not self.enforce_eager:
                with self.maybe_setup_dummy_loras(self.lora_config):
                    self._precompile_sampling_subgraphs()
                    self._precompile_pooler_subgraphs()

    def _resolve_tpu_group_backend(
        self,
        layer_names: list[str],
        kv_cache_spec: KVCacheSpec,
    ) -> type[Any]:
        layer_type = cast(type[Any], AttentionLayerBase)
        layers = get_layers_from_vllm_config(self.vllm_config, layer_type, layer_names)
        if layer_names and layer_names[0] in layers:
            return cast(type[Any], layers[layer_names[0]].get_attn_backend())
        if isinstance(kv_cache_spec, (AttentionSpec, MambaSpec)):
            return cast(type[Any], PallasAttentionBackend)
        raise NotImplementedError(f"Unsupported KV cache spec: {type(kv_cache_spec)!r}")

    def _refresh_smem_request_caps(
        self, kv_cache_config: KVCacheConfig | None = None
    ) -> None:
        """Use the widest attention table each kernel invocation will prefetch.

        Startup initially has a placeholder table. Refresh after vLLM installs
        the final cache groups so DCP and kernel block splitting are reflected.
        """
        groups = (
            kv_cache_config
            if kv_cache_config is not None
            else getattr(self, "kv_cache_config", None)
        )
        attention_groups = (
            [
                (gid, group.kv_cache_spec)
                for gid, group in enumerate(groups.kv_cache_groups)
                if isinstance(
                    group.kv_cache_spec.first_spec
                    if isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs)
                    else group.kv_cache_spec,
                    AttentionSpec,
                )
            ]
            if groups is not None
            else []
        )

        def widest_table(model_len: int | None) -> int:
            if attention_groups:
                return max(
                    attention_block_table_width(
                        self.input_batch.block_table[gid],
                        spec,
                        self.vllm_config,
                        model_len,
                    )
                    for gid, spec in attention_groups
                )
            # Before final specs are available, retain the conservative budget.
            if model_len is None:
                return self.max_num_blocks_per_req
            return cdiv(model_len, self.block_size)

        self.num_reqs_max_model_len = min(
            PallasAttentionBackend.get_max_num_seqs_for_pages(widest_table(None)),
            self.max_num_reqs,
            self.max_num_tokens,
        )
        self.num_reqs_most_model_len = None
        if self.most_model_len is not None:
            pages = widest_table(self.most_model_len)
            self.num_reqs_most_model_len = min(
                PallasAttentionBackend.get_max_num_seqs_for_pages(pages),
                self.max_num_reqs,
                self.max_num_tokens,
            )
            self.num_blocks_per_most_len_req = pages
        self._attention_capacity.clear()
        self._decode_device_cache_key = None
        # __init__ calls this before the steady-decode cache exists (it is created later in __init__).
        steady_cache = self.__dict__.get("_steady_decode_cache")
        if steady_cache is not None:
            steady_cache.invalidate()

    def may_reinitialize_input_batch(
        self,
        kv_cache_config: KVCacheConfig,
        kernel_block_sizes: list[int] | None = None,
    ) -> None:
        """Override to keep TPUModelRunner block accounting in sync with upstream.

        Upstream vLLM's `GPUModelRunner.may_reinitialize_input_batch` may
        re-create `self.input_batch` (and its internal `BlockTable` instances)
        if block sizes change or under specific sharding/prefix-caching layouts.
        When that happens, `max_num_blocks_per_req` inside the underlying
        `BlockTable` may change (for example, shrinking from 8 to 5 blocks).

        We must immediately sync `TPUModelRunner.max_num_blocks_per_req` and
        resize `block_table_cpu` so TPU staging and spec-decode warmup block
        allocations perfectly match the new underlying `BlockTable` capacity.
        """
        parent = cast(Any, super()).may_reinitialize_input_batch
        # vLLM 0.32 dropped the kernel_block_sizes argument.
        if len(inspect.signature(parent).parameters) >= 2:
            parent(kv_cache_config, kernel_block_sizes)
        else:
            parent(kv_cache_config)
        if self.input_batch.block_table:
            self.max_num_blocks_per_req = self.input_batch.block_table[
                0
            ].max_num_blocks_per_req
            if self.block_table_cpu.shape != (
                self.max_num_reqs,
                self.max_num_blocks_per_req,
            ):
                self.block_table_cpu = torch.zeros(
                    (self.max_num_reqs, self.max_num_blocks_per_req),
                    dtype=torch.int32,
                    device="cpu",
                )
        self._refresh_smem_request_caps(kv_cache_config)

    def _token_padding_update(self, num_tokens_padded: int) -> None:
        """Record which of this step's token rows are padding."""
        padding_state = getattr(self, "_token_padding_state", None)
        if padding_state is None:
            return
        plan = self._last_sequence_layout_plan
        if plan is not None and plan.kind is SequenceLayoutKind.ALL:
            num_valid_tokens = min(plan.local_num_tokens, num_tokens_padded)
        else:
            # Padding-mask support is currently limited to the ALL layout.
            num_valid_tokens = num_tokens_padded
        padding_state.update(num_valid_tokens, num_tokens_padded)

    def _ensure_input_ids_cpu(self) -> None:
        """Materialize deferred `input_ids_cpu` host gather if still pending."""
        pending = self._deferred_input_ids_fill
        if pending is None:
            return
        self._deferred_input_ids_fill = None
        req_indices, total_tokens, padded_tokens = pending
        positions_np = self.positions_np[:total_tokens]
        token_indices = (
            positions_np + req_indices * self.input_batch.token_ids_cpu.shape[1]
        )
        torch.index_select(
            self.input_batch.token_ids_cpu_tensor.flatten(),
            0,
            torch.from_numpy(token_indices),
            out=self.input_ids_cpu[:total_tokens],
        )
        if padded_tokens > total_tokens:
            self.input_ids_cpu[total_tokens:padded_tokens] = 0

    def _forward_in_contexts(
        self,
        attn_metadata,
        num_reqs: int,
        num_tokens_padded: int,
        trace_kwargs: dict[str, Any],
        input_ids,
        inputs_embeds,
        intermediate_tensors,
        model_kwargs,
    ):
        """The main forward inside its trace annotation, vLLM forward
        context, model wrapper context and stage timing."""
        trace_name = f"ModelForward: {num_reqs} reqs, {num_tokens_padded} toks"
        if "min_kv_len" in trace_kwargs:
            trace_name += (
                f", kv_len min={trace_kwargs['min_kv_len']} "
                f"avg={trace_kwargs['avg_kv_len']} "
                f"max={trace_kwargs['max_kv_len']}"
            )
        with (
            TraceAnnotation(
                name=trace_name,
                num_reqs=num_reqs,
                **trace_kwargs,
            ),
            (_ffc.fast_set_forward_context if _ffc.enabled() else set_forward_context)(
                attn_metadata,
                self.vllm_config,
                num_tokens=num_tokens_padded,
                num_tokens_across_dp=self._dp_num_tokens_across_dp(
                    num_tokens_padded
                ),
            ),
            set_vllm_model_wrapper_context(
                mesh=self.mesh,
                vllm_config=self.vllm_config,
                kv_cache_bundle=self._kv_cache_bundle,
            ),
            self._stage_timing.stage("main_forward"),
        ):
            if hostdiet.MARKS:
                host_phases.mark("fd_enter")
            out = self.forward_model(
                input_ids=input_ids,
                positions=self.position_ids,
                inputs_embeds=inputs_embeds,
                intermediate_tensors=intermediate_tensors,
                model_kwargs=model_kwargs,
            )
            if hostdiet.MARKS:
                host_phases.mark("fd_model")
            return out

    def _forward_scope_static_ok(self) -> bool:
        """VLLM_TPU_FORWARD_CTX_PREBUILT: the per-run half of the check, once:
        vLLM's set_forward_context is the source `_PrebuiltForwardScope`
        replicates, and this configuration never builds DP metadata (no DP,
        no sequence-parallel MoE, so `set_forward_context` skips that branch,
        and `_dp_num_tokens_across_dp` is None)."""
        ok = self.__dict__.get("_forward_scope_ok")
        if ok is None:
            pc = self.vllm_config.parallel_config
            builds_dp_metadata = (
                pc.data_parallel_size > 1
                or getattr(pc, "use_sequence_parallel_moe", False)
            ) and getattr(pc, "is_moe_model", None) is not False
            reason = None
            if not _forward_ctx_source_matches():
                reason = "vLLM set_forward_context differs from the replicated one"
            elif builds_dp_metadata or self._dp_lockstep_enabled():
                reason = "DP metadata is built per forward"
            ok = self._forward_scope_ok = reason is None
            logger.info(
                "FORWARD_CTX_PREBUILT: %s",
                "on" if ok else f"off ({reason}); the main forward keeps its "
                "context stack",
            )
        return ok

    def _prebuilt_forward_scope(
        self, attn_metadata, num_tokens_padded: int, trace_kwargs: dict
    ) -> "_PrebuiltForwardScope | None":
        """VLLM_TPU_FORWARD_CTX_PREBUILT: the scope that stands in for
        `_forward_in_contexts`' stack this step, or None to run the stack.

        Exact only when each dropped piece would have done nothing: the trace
        annotation records only while a profiler is on (its name and kwargs
        are unused otherwise), stage timing does nothing without a sink
        (`_has_sink` is called here as `stage()` would call it, keeping its
        side effect), batch-size tracking is off, and the runner's context
        functions are the ones `_PrebuiltForwardScope` replicates (not
        patched). The ForwardContext is a new object every step, built from
        the same arguments by vLLM's own create_forward_context, because the
        forward writes into it (e.g. vLLM's MoE layer index) and its
        attn_metadata changes every step. The VllmModelWrapperContext has the
        same fields as the stack's but is reused while its inputs are the
        same objects.
        """
        if trace_kwargs or TraceAnnotation.is_enabled():
            return None
        if (
            set_forward_context is not _vllm_forward_context.set_forward_context
            or set_vllm_model_wrapper_context
            is not _wrapper_ctx.set_vllm_model_wrapper_context
            or _vllm_forward_context.track_batchsize
            or not self._forward_scope_static_ok()
            or self._stage_timing._has_sink()
        ):
            return None
        vllm_config = self.vllm_config
        none_mode = CUDAGraphMode.NONE
        platform = _vllm_forward_context.current_platform
        additional_kwargs = platform.set_additional_forward_context(
            attn_metadata=attn_metadata,
            vllm_config=vllm_config,
            dp_metadata=None,
            num_tokens=num_tokens_padded,
            num_tokens_across_dp=None,
            cudagraph_runtime_mode=none_mode,
            batch_descriptor=None,
            ubatch_slices=None,
        )
        fc = _vllm_forward_context.create_forward_context(
            attn_metadata,
            vllm_config,
            None,
            none_mode,
            None,
            None,
            None,
            additional_kwargs,
            False,
            is_padding=None,
        )
        # The wrapper context is read-only to everything under it (nothing
        # assigns its fields) and depends only on these three objects, so one
        # built from the same objects is kept across steps.
        mesh, bundle = self.mesh, self._kv_cache_bundle
        cached = self.__dict__.get("_forward_scope_wrapper")
        if (
            cached is None
            or cached.mesh is not mesh
            or cached.vllm_config is not vllm_config
            or cached.kv_cache_bundle is not bundle
        ):
            cached = self._forward_scope_wrapper = VllmModelWrapperContext(
                kv_caches=None,
                mesh=mesh,
                layer_name_to_kvcache_index=None,
                vllm_config=vllm_config,
                kv_cache_bundle=bundle,
            )
        return _PrebuiltForwardScope(fc, cached)

    def forward_model(
        self,
        input_ids,
        positions,
        inputs_embeds=None,
        intermediate_tensors=None,
        model_kwargs=None,
    ):
        megakernel = getattr(self, "_megakernel", None)
        if megakernel is not None:
            extra = (
                {"model_kwargs": model_kwargs}
                if getattr(megakernel, "takes_model_kwargs", False)
                else {}
            )
            hit, out = megakernel.try_forward(
                self, input_ids, positions, inputs_embeds, intermediate_tensors, **extra
            )
            if hit:
                # A driver may return (hidden_states, aux_hidden_states).
                if isinstance(out, tuple) and len(out) == 2:
                    return out
                return out, None

        # @support_torch_compile annotations will be put on the vLLM model if it
        # supports torch.compile
        kwargs = {} if model_kwargs is None else dict(model_kwargs)
        if intermediate_tensors is not None:
            kwargs["intermediate_tensors"] = intermediate_tensors
        out = self.model(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        # A stage before the last returns the tensors the next stage
        # consumes rather than hidden states to sample from.
        if isinstance(out, IntermediateTensors):
            return out, None
        # @support_torch_compile may wrap a single tensor in a 1-element
        # list/tuple; unwrap that first.
        if isinstance(out, (list, tuple)) and len(out) == 1:
            out = out[0]
        # Draft Models: the target model's forward returns
        # (hidden_states, aux_hidden_states) when aux layers are registered.
        aux_hidden_states = None
        if isinstance(out, (list, tuple)) and len(out) == 2:
            out, aux_hidden_states = out
        return out, aux_hidden_states

    def _pp_intermediate_tensors(
        self, num_tokens: int, zeros: bool, random: bool = False
    ) -> IntermediateTensors:
        """Buffers shaped like this stage's input from the previous stage:
        zeros, uninitialized, or random values."""
        if self._pp_intermediate_template is None:
            probe = cast("SupportsPP", self.model).make_empty_intermediate_tensors(
                batch_size=1,
                dtype=cast(torch.dtype, self.model_config.dtype),
                device=self.device,
            )
            template = {
                key: (tuple(tensor.shape[1:]), tensor.dtype)
                for key, tensor in probe.items()
            }
            if self._pp_topk_buffer is not None:
                template[_TOPK_INDICES] = (
                    tuple(self._pp_topk_buffer.shape[1:]),
                    self._pp_topk_buffer.dtype,
                )
            self._pp_intermediate_template = template
        tensors: dict[str, torch.Tensor] = {}
        for key, (shape, dtype) in self._pp_intermediate_template.items():
            fill = _PP_CARRIED_FILL.get(key)
            if fill is not None:
                tensors[key] = torch.full(
                    (num_tokens, *shape), fill, dtype=dtype, device=self.device
                )
            elif random:
                tensors[key] = self._profile_input(
                    key, (self.max_num_tokens, *shape), dtype
                )[:num_tokens].to(self.device)
            else:
                alloc = torch.zeros if zeros else torch.empty
                tensors[key] = alloc(
                    (num_tokens, *shape), dtype=dtype, device=self.device
                )
        return IntermediateTensors(tensors)

    def _pp_take_topk_indices(
        self, intermediate_tensors: IntermediateTensors | None, rows: int
    ) -> None:
        """Take the incoming top-k table into the buffer this stage's sparse
        layers read from.
        """
        if self._pp_topk_buffer is None or intermediate_tensors is None:
            return
        received = intermediate_tensors.tensors.pop(_TOPK_INDICES, None)
        if received is None:
            raise RuntimeError(
                "a pipeline stage of a sparse model was handed no top-k "
                "indices; every stage passes them on"
            )
        self._pp_topk_buffer[:rows].copy_(received)

    def _pp_outgoing_tensors(
        self, tensors: dict[str, torch.Tensor], rows: int
    ) -> dict[str, torch.Tensor]:
        """What this stage hands the next one: the model's activations, plus
        the top-k table whether this stage chose it or passed it through.
        """
        if self._pp_topk_buffer is None:
            return tensors
        return {**tensors, _TOPK_INDICES: self._pp_topk_buffer[:rows].clone()}

    def pp_push(self) -> None:
        """A pipeline hand-off that carries nothing, so the forwards in
        flight move one stage further; a no-op without a pipeline."""
        if self._pp_wave is not None:
            self._pp_wave.push()

    def pp_settle(self) -> None:
        """Close the pipeline hand-off burst once nothing is in flight; a
        no-op without a pipeline."""
        if self._pp_wave is not None:
            self._pp_wave.settle()

    def _sample_tokens_pp_intermediate_stage(self) -> ModelRunnerOutput:
        """Sampling runs on the last stage only; earlier stages report just
        their KV-connector progress so the aggregated step output is
        complete."""
        scheduler_output = self._pp_pending_scheduler_output
        self._pp_pending_scheduler_output = None
        if scheduler_output is None:
            return EMPTY_MODEL_RUNNER_OUTPUT
        self.maybe_wait_for_kv_save()
        (
            finished_sending,
            finished_recving,
            kv_worker_meta,
            invalid_block_ids,
            invalid_block_group_index,
            kv_connector_stats,
        ) = self.get_finished_kv_transfers(scheduler_output)
        if (
            finished_sending is None
            and finished_recving is None
            and kv_worker_meta is None
            and not invalid_block_ids
            and kv_connector_stats is None
        ):
            return EMPTY_MODEL_RUNNER_OUTPUT
        output = copy.copy(EMPTY_MODEL_RUNNER_OUTPUT)
        output.kv_connector_output = _build_kv_connector_output(
            finished_sending=finished_sending,
            finished_recving=finished_recving,
            kv_connector_worker_meta=kv_worker_meta,
            invalid_block_ids=invalid_block_ids,
            invalid_block_group_index=invalid_block_group_index,
            kv_connector_stats=kv_connector_stats,
            failed_recving=getattr(self, "_kv_failed_recving", None),
        )
        return output

    def _draw_verify_uniforms(
        self,
        bonus_shape: tuple[int, ...],
        accept_shape: tuple[int, ...],
        recover_shape: tuple[int, ...],
        device: Any,
        sampling_generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draw `(bonus_u, accept_u, recover_u)`; under `VLLM_TPU_VERIFY_FUSE_PRNG`
        issues 1 flat `torch.rand` + `.view()` slices instead of 3 separate RNG launches."""
        if not envs.VLLM_TPU_VERIFY_FUSE_PRNG or envs.VLLM_TPU_VERIFY_FUSED:
            bonus_u = torch.rand(
                bonus_shape,
                dtype=torch.float32,
                device=device,
                generator=sampling_generator,
            )
            accept_u = torch.rand(
                accept_shape,
                dtype=torch.float32,
                device=device,
                generator=sampling_generator,
            )
            recover_u = torch.rand(
                recover_shape,
                dtype=torch.float32,
                device=device,
                generator=sampling_generator,
            )
            return bonus_u, accept_u, recover_u
        n_b = 1
        for d in bonus_shape:
            n_b *= int(d)
        n_a = 1
        for d in accept_shape:
            n_a *= int(d)
        n_r = 1
        for d in recover_shape:
            n_r *= int(d)
        flat = torch.rand(
            (n_b + n_a + n_r,),
            dtype=torch.float32,
            device=device,
            generator=sampling_generator,
        )
        return (
            flat[:n_b].view(bonus_shape),
            flat[n_b : n_b + n_a].view(accept_shape),
            flat[n_b + n_a :].view(recover_shape),
        )

    def _padded_sampling_params_fast(
        self,
        cur_start_idx: int,
        cur_end_idx: int,
        padded_num_reqs: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast sampling-param cache for `VLLM_TPU_VERIFY_FUSE_PRNG`."""
        if not envs.VLLM_TPU_VERIFY_FUSE_PRNG:
            return self._padded_sampling_params(
                cur_start_idx, cur_end_idx, padded_num_reqs, dtype, device
            )
        t_slice = self.input_batch.temperature_cpu_tensor[cur_start_idx:cur_end_idx]
        k_slice = self.input_batch.top_k_cpu_tensor[cur_start_idx:cur_end_idx]
        p_slice = self.input_batch.top_p_cpu_tensor[cur_start_idx:cur_end_idx]
        key = (
            cur_start_idx,
            cur_end_idx,
            padded_num_reqs,
            dtype,
            int(self.vocab_size),
            t_slice.float().numpy().tobytes(),
            k_slice.numpy().tobytes(),
            p_slice.numpy().tobytes(),
        )
        cache = self.__dict__.get("_verify_sp_cache")
        if cache is not None and cache[0] == key:
            return cache[1]
        res = self._padded_sampling_params(
            cur_start_idx, cur_end_idx, padded_num_reqs, dtype, device
        )
        self._verify_sp_cache = (key, res)
        return res

    def _build_padded_sampling_params(
        self,
        cur_start_idx: int,
        cur_end_idx: int,
        logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._padded_sampling_params_fast(
            cur_start_idx, cur_end_idx, logits.shape[0], logits.dtype, logits.device
        )

    def _padded_sampling_params(
        self,
        cur_start_idx: int,
        cur_end_idx: int,
        padded_num_reqs: int,
        dtype: torch.dtype,
        device: torch.device,
        pad_top_k: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if pad_top_k and not envs.VLLM_TPU_CANDIDATE_VERIFY_PROGRAM:
            # Candidate verify: padding rows keep top_k = pad_top_k so every
            # row has a top-k cutoff. Memoized only with
            # VLLM_TPU_CANDIDATE_VERIFY_PROGRAM (pad_top_k is in the key).
            return TPUModelRunner._padded_sampling_params_uncached(
                self,
                cur_start_idx,
                cur_end_idx,
                padded_num_reqs,
                dtype,
                device,
                pad_top_k=pad_top_k,
            )
        if envs.VLLM_TPU_SAMPLING_PARAMS_MEMO:
            # The result is a function of these arguments and the requests'
            # host sampling values only: while those bytes repeat (steady
            # decode), hand back the previous step's device tensors without
            # the ~10 CPU tensor ops and three uploads below.
            ib = self.input_batch
            s, e = cur_start_idx, cur_end_idx
            slot = (s, e, padded_num_reqs, dtype, str(device), pad_top_k)
            values = (
                ib.temperature_cpu[s:e].tobytes(),
                ib.top_k_cpu[s:e].tobytes(),
                ib.top_p_cpu[s:e].tobytes(),
            )
            memo = self.__dict__.setdefault("_sampling_params_memo", {})
            hit = memo.get(slot)
            if hit is not None and hit[0] == values:
                return hit[1]
            out = TPUModelRunner._padded_sampling_params_uncached(
                self,
                cur_start_idx,
                cur_end_idx,
                padded_num_reqs,
                dtype,
                device,
                pad_top_k=pad_top_k,
            )
            if len(memo) > 16:
                memo.clear()
            memo[slot] = (values, out)
            return out
        return TPUModelRunner._padded_sampling_params_uncached(
            self,
            cur_start_idx,
            cur_end_idx,
            padded_num_reqs,
            dtype,
            device,
            pad_top_k=pad_top_k,
        )

    def _padded_sampling_params_uncached(
        self,
        cur_start_idx: int,
        cur_end_idx: int,
        padded_num_reqs: int,
        dtype: torch.dtype,
        device: torch.device,
        pad_top_k: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Stage [padded_num_reqs] on CPU with neutral padding, then use one
        # fixed-shape H2D copy per tensor to keep decode shape-stable.
        num_active_reqs = cur_end_idx - cur_start_idx
        temps_cpu = torch.ones(padded_num_reqs, dtype=dtype)
        top_k_cpu = torch.full((padded_num_reqs,), pad_top_k, dtype=torch.int32)
        top_p_cpu = torch.ones(padded_num_reqs, dtype=torch.float32)

        temps_cpu[:num_active_reqs].copy_(
            self.input_batch.temperature_cpu_tensor[cur_start_idx:cur_end_idx]
        )
        active_top_k = self.input_batch.top_k_cpu_tensor[cur_start_idx:cur_end_idx]
        top_k_cpu[:num_active_reqs].copy_(
            torch.where(
                active_top_k >= self.vocab_size,
                torch.zeros_like(active_top_k),
                active_top_k,
            )
        )
        top_p_cpu[:num_active_reqs].copy_(
            self.input_batch.top_p_cpu_tensor[cur_start_idx:cur_end_idx]
        )

        if envs.VLLM_TPU_SAMPLING_PARAMS_REUSE:
            # Requests' sampling parameters rarely change between steps: reuse
            # the previous uploads while the values match (keyed in float32,
            # as numpy has no bfloat16).
            return (
                self._upload_keyed(
                    "sampling_temps",
                    temps_cpu.unsqueeze(1),
                    temps_cpu.float().numpy().tobytes(),
                ),
                self._upload_unless_unchanged(
                    "sampling_top_k" if not pad_top_k else f"sampling_top_k_p{pad_top_k}",
                    top_k_cpu.unsqueeze(1),
                ),
                self._upload_unless_unchanged("sampling_top_p", top_p_cpu.unsqueeze(1)),
            )
        return (
            stage_h2d_upload(self, temps_cpu.unsqueeze(1)),
            stage_h2d_upload(self, top_k_cpu.unsqueeze(1)),
            stage_h2d_upload(self, top_p_cpu.unsqueeze(1)),
        )

    def _topk_candidate_blocks(self) -> int:
        """Returns TPU_SAMPLER_TOPK_CANDIDATES if the vocab allows it, else 0."""
        num_blocks = envs.TPU_SAMPLER_TOPK_CANDIDATES
        if (
            num_blocks <= 0
            or self.vocab_size % CANDIDATE_BLOCK != 0
            or num_blocks > self.vocab_size // CANDIDATE_BLOCK
        ):
            return 0
        return num_blocks

    def _sampler_topk_candidates(
        self,
        cur_start_idx: int,
        cur_end_idx: int,
        grammar_output: object | None,
    ) -> int:
        """Returns candidate blocks for this chunk's top-k sampling, or 0.

        Candidates match the full-vocab result only when every active request
        keeps 1 <= top_k <= num_blocks // 2 and no grammar mask applies.
        """
        num_blocks = self._topk_candidate_blocks()
        if num_blocks == 0 or grammar_output is not None:
            return 0
        if envs.VLLM_TPU_SAMPLING_PARAMS_MEMO:
            # Same rule on the numpy view, memoized on the top-k bytes.
            raw = self.input_batch.top_k_cpu[cur_start_idx:cur_end_idx]
            key = (num_blocks, raw.tobytes())
            hit = self.__dict__.get("_topk_candidates_memo")
            if hit is not None and hit[0] == key:
                return hit[1]
            ok = bool(((raw >= 1) & (raw <= num_blocks // 2)).all())
            result = num_blocks if ok else 0
            self._topk_candidates_memo = (key, result)
            if ok:
                logger.info_once(
                    "Sampler top-k filters vocab to %d candidate blocks of %d logits.",
                    num_blocks,
                    CANDIDATE_BLOCK,
                )
            return result
        top_k = self.input_batch.top_k_cpu_tensor[cur_start_idx:cur_end_idx]
        if not bool(((top_k >= 1) & (top_k <= num_blocks // 2)).all()):
            return 0
        logger.info_once(
            "Sampler top-k filters vocab to %d candidate blocks of %d logits.",
            num_blocks,
            CANDIDATE_BLOCK,
        )
        return num_blocks

    def _separate_candidates_verify_reachable(self) -> bool:
        """Whether a step can run the separate (non-fused) verify with top-k
        candidates. `_sample_spec_verify_chunk` takes the fused verify for
        every non-greedy step without a grammar when VLLM_TPU_VERIFY_FUSED is
        on and the logits are on a TPU; a grammar step gets no candidates
        (`_sampler_topk_candidates`); greedy steps never sample. Only the
        fused check (VLLM_TPU_VERIFY_FUSED_CHECK) reruns the separate path."""
        return separate_candidates_verify_reachable(
            envs.VLLM_TPU_VERIFY_FUSED,
            envs.VLLM_TPU_VERIFY_FUSED_CHECK,
            self._verify_device_type(),
        )

    def _verify_device_type(self) -> str:
        """Device type of the verify logits (the runner's device)."""
        device = self.device
        if not isinstance(device, torch.device):
            device = torch.device(device)
        return device.type

    def _separate_candidates_verify_warm_needed(self) -> bool:
        """VLLM_TPU_RS_WARMUP_SKIP_SEPARATE_CANDIDATES: warm the separate
        candidates verify unless it is unreachable (flag off: always warm)."""
        if not envs.VLLM_TPU_RS_WARMUP_SKIP_SEPARATE_CANDIDATES:
            return True
        return self._separate_candidates_verify_reachable()

    @staticmethod
    def _sampler_logits_blocks() -> int:
        """VLLM_TPU_SAMPLER_LOGITS_BLOCKS mode for the fused one-draw verify;
        VLLM_TPU_SAMPLER_TOPP_NARROW (needs mode 2) selects mode 3."""
        mode = min(envs.VLLM_TPU_SAMPLER_LOGITS_BLOCKS, 2)
        if mode == 2 and envs.VLLM_TPU_SAMPLER_TOPP_NARROW:
            return 3
        return mode

    @staticmethod
    def _sampler_candidates_only(topk_candidates: int) -> bool:
        """VLLM_TPU_SAMPLER_CANDIDATES_ONLY, for a chunk on top-k candidates."""
        return topk_candidates > 0 and envs.VLLM_TPU_SAMPLER_CANDIDATES_ONLY

    def _call_logits_direct(self, key: str, method: Any, *args: torch.Tensor) -> torch.Tensor:
        """VLLM_TPU_LOGITS_DIRECT_EXEC: dispatch compiled logits/topk methods via cached
        `DirectCall(..., allow_held=True)` bypassing Dynamo guards & AOTAutograd wrappers."""
        if not envs.VLLM_TPU_LOGITS_DIRECT_EXEC:
            return method(*args)
        from vllm_torchtpu.compilation.direct_exec import _DIRECT_CALLS, DirectCall

        cache = self.__dict__.setdefault("_logits_direct_calls", {})
        dc = cache.get(key)
        if dc is None:
            dc = DirectCall(method, f"logits_{key}", allow_held=True)
            cache[key] = dc
            _DIRECT_CALLS[id(dc.fn)] = dc
        return dc(*args)

    def _call_selected_candidates_direct(
        self, hidden_states: torch.Tensor, logits_indices: torch.Tensor
    ) -> torch.Tensor:
        """VLLM_TPU_LMHEAD_TOPK_DIRECT_CALL / VLLM_TPU_LOGITS_DIRECT_EXEC."""
        if envs.VLLM_TPU_LMHEAD_TOPK_DIRECT_CALL and self._shard_head_owner is not None:
            from vllm_torchtpu.layers.adapter.fused_lmhead_topk import (
                DEFAULT_V_TILE,
                can_run_fused_lmhead_topk,
            )

            owner = self._shard_head_owner
            processor = getattr(owner, "logits_processor", None)
            head = getattr(owner, "lm_head", None)
            if (
                processor is not None
                and head is not None
                and can_run_fused_lmhead_topk(
                    processor, head, hidden_states, self._shard_topk
                )
            ):
                num_pad = int(head.shard_indices.num_org_vocab_padding)
                return _direct(_fused_lmhead_topk_selected_compiled, "lmhead_topk_selected")(
                    hidden_states,
                    logits_indices,
                    head.weight,
                    self._shard_topk,
                    num_pad,
                    DEFAULT_V_TILE,
                    int(head.shard_indices.org_vocab_start_index),
                    int(head.tp_size),
                )
        return self._call_logits_direct(
            "candidates_selected",
            self.compute_selected_candidates,
            hidden_states,
            logits_indices,
        )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def compute_selected_logits(
        self, hidden_states: torch.Tensor, indices_do_sample: torch.Tensor
    ) -> torch.Tensor:
        if self.is_pooling_model:
            return torch.empty((0,), device=hidden_states.device)
        selected = torch.index_select(hidden_states, 0, indices_do_sample)
        return self.model.compute_logits(selected)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def compute_logits_from_hidden_states(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        return self.model.compute_logits(hidden_states)

    def _greedy_top_tokens_this_step(self) -> bool:
        return self._greedy_head_owner is not None and greedy_top_tokens.step_eligible(
            self.input_batch, self.requests
        )

    # --- VLLM_TPU_CANDIDATE_SAMPLING (port of PR #2821 049bb029b) ---------

    def _init_candidate_sampling(self) -> None:
        """Arms candidate verify sampling when the LM head's vocab shards are
        contiguous equal slices of an untouched vocabulary (the full-vocab
        fallback inside the program concatenates them)."""
        reason = None
        head = None
        owner = None
        if self.speculative_config is None:
            reason = "no speculative decoding"
        elif self.lora_config is not None:
            reason = "LoRA"
        else:
            try:
                owner = greedy_top_tokens.resolve_head_owner(
                    self.model, self._dp_lockstep_enabled()
                )
            except NotImplementedError as e:
                reason = str(e)
        if owner is not None:
            head = owner.lm_head
            processor = owner.logits_processor
            si = head.shard_indices
            width = head.num_embeddings_per_partition
            vocab = head.org_vocab_size
            if head.tp_size < 2:
                reason = "TP size 1"
            elif si.org_vocab_start_index != head.tp_rank * width:
                reason = f"vocab shard {si.org_vocab_start_index} not at rank x {width}"
            elif head.num_embeddings != vocab or vocab > 2**24:
                reason = "added vocabulary or vocab above 2**24"
            elif (
                getattr(processor, "logits_as_input", False)
                or processor.scale != 1.0
                or getattr(processor, "soft_cap", None) is not None
                or getattr(head, "bias", None) is not None
            ):
                reason = "logits processor scale / soft cap / bias"
        if reason is not None:
            logger.info("VLLM_TPU_CANDIDATE_SAMPLING: off (%s)", reason)
            return
        assert head is not None
        self._candidate_head = head
        self._candidate_bounds = torch.tensor(
            [si.org_vocab_start_index, si.org_vocab_end_index], dtype=torch.int32
        ).to(self.device)
        logger.info(
            "VLLM_TPU_CANDIDATE_SAMPLING: on | vocab %d over %d shards, %d "
            "candidates per row, top_k <= %d",
            head.org_vocab_size,
            head.tp_size,
            candidate_width(head.tp_size),
            MAX_TOP_K,
        )

    def _samples_candidates(self, scheduler_output: "SchedulerOutput") -> bool:
        """Whether this step's non-greedy verify chunks sample from per-shard
        candidates: not all greedy, every request greedy or keeping at most
        MAX_TOP_K tokens, and nothing reads the full logits (logprobs,
        grammar)."""
        if (
            self._candidate_bounds is None
            or self.input_batch.all_greedy
            or self.input_batch.max_num_logprobs is not None
            or scheduler_output.has_structured_output_requests
        ):
            return False
        n = self.input_batch.num_reqs
        if envs.VLLM_TPU_CANDIDATE_VERIFY_PROGRAM:
            # The batch's numpy views: same values, without the per-step CPU
            # tensor ops.
            temps = self.input_batch.temperature_cpu[:n]
            top_k = self.input_batch.top_k_cpu[:n]
        else:
            temps = self.input_batch.temperature_cpu_tensor[:n]
            top_k = self.input_batch.top_k_cpu_tensor[:n]
        ok = bool(((temps == 0) | ((top_k >= 1) & (top_k <= MAX_TOP_K))).all())
        if ok:
            logger.info_once(
                "VLLM_TPU_CANDIDATE_SAMPLING: a verify step sampled from "
                "vocab-shard candidates"
            )
        return ok

    def _local_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's [rows, vocab shard] logits: the LM head projection that
        LogitsProcessor all-gathers (scale 1, no soft cap, no bias, checked
        at arming). Padding columns past the vocab are masked by the bounds
        inside the candidate program."""
        head = self._candidate_head
        assert head is not None
        return head.quant_method.apply(head, hidden_states, bias=None)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def compute_selected_local_logits(
        self, hidden_states: torch.Tensor, indices_do_sample: torch.Tensor
    ) -> torch.Tensor:
        selected = torch.index_select(hidden_states, 0, indices_do_sample)
        return self._local_logits(selected)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def compute_local_logits_from_hidden_states(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        return self._local_logits(hidden_states)

    def _sample_spec_verify_candidates(
        self,
        local_logits: torch.Tensor,
        md: SpecDecodeMetadata,
        cur_start_idx: int,
        cur_end_idx: int,
        sampling_generator: torch.Generator | None,
        ro_fold: tuple | bool = True,
    ) -> torch.Tensor:
        """`_sample_spec_verify_chunk` for a non-greedy step from this rank's
        logits shard: the same distributions, drawn over per-shard top-64
        candidates (layers/core/candidate_sampling.py); the draws differ
        from the gathered-logits path. `ro_fold` (warmup only) replaces the
        chunk's read-offset fold operands (`_candidate_ro_fold`): a
        (buffer, groups, rows) tuple, or False for none."""
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        assert self._candidate_bounds is not None
        head = self._candidate_head
        assert head is not None
        assert md.draft_token_ids is not None
        num_bonus = md.bonus_logits_indices.shape[0]
        num_targets = md.target_logits_indices.shape[0]
        device = local_logits.device
        # Padding rows keep top_k = 1, so every row has a top-k cutoff.
        temps, top_k, top_p = self._padded_sampling_params(
            cur_start_idx,
            cur_end_idx,
            num_bonus,
            local_logits.dtype,
            device,
            pad_top_k=1,
        )
        host_phases.mark("vfy_params")
        width = candidate_width(head.tp_size)
        if envs.VLLM_TPU_CANDIDATE_VERIFY_PROGRAM:
            out = self._candidate_verify_one_program(
                local_logits,
                md,
                temps,
                top_k,
                top_p,
                width,
                sampling_generator,
                self._candidate_ro_fold() if ro_fold is True else ro_fold or None,
            )
            if out is not None:
                return out
        bonus_u = torch.rand(
            (num_bonus, width),
            dtype=local_logits.dtype,
            device=device,
            generator=sampling_generator,
        )
        accept_u = torch.rand(
            md.draft_token_ids.shape,
            dtype=torch.float32,
            device=device,
            generator=sampling_generator,
        )
        recover_u = torch.rand(
            (num_targets, width),
            dtype=torch.float32,
            device=device,
            generator=sampling_generator,
        )
        # Key for the full-vocabulary draws of a step whose candidates are
        # not exact (ties at the cutoff that fill one shard's candidates).
        seed = (
            torch.rand(2, device=device, generator=sampling_generator) * (1 << 24)
        ).to(torch.int32)
        synthetic = self.rejection_sampler.synthetic_mode
        rates = (
            self.rejection_sampler.synthetic_conditional_rates[
                md.group_indices.to(torch.int64)
            ]
            if synthetic
            else accept_u
        )
        host_phases.mark("vfy_rand")
        bonus_rows, target_rows = self.spec_gather_bonus_and_target_logits(
            local_logits, md.bonus_logits_indices, md.target_logits_indices
        )
        bonus_token_ids, accepted, recovered, _ = candidate_verify_decisions(
            bonus_rows,
            target_rows,
            self._candidate_bounds,
            md.draft_token_ids,
            temps,
            top_k,
            top_p,
            temps[md.segment_ids],
            top_k[md.segment_ids],
            top_p[md.segment_ids],
            bonus_u,
            accept_u,
            recover_u,
            rates,
            seed,
            vocab_size=head.org_vocab_size,
            synthetic=synthetic,
        )
        return candidate_rejection_output(
            accepted,
            recovered,
            md.draft_token_ids,
            md.draft_lengths,
            bonus_token_ids,
            md.segment_ids,
            md.group_indices,
            self.speculative_config.num_speculative_tokens,
        )

    def _candidate_verify_one_program(
        self,
        local_logits: torch.Tensor,
        md: SpecDecodeMetadata,
        temps: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        width: int,
        sampling_generator: torch.Generator | None,
        ro_fold: tuple | None,
    ) -> torch.Tensor | None:
        """VLLM_TPU_CANDIDATE_VERIFY_PROGRAM: the candidate verify chunk as
        one flat uniform draw and one compiled program; with `ro_fold`
        (buffer, slot groups, rows) the program also scatters the chunk's
        read offsets and marks them applied. Outside warmup it runs only at
        a key warmup compiled: a fold key that was not warmed drops the fold,
        and a plain key that was not warmed returns None (the caller keeps
        the separate programs), each with one WARNING per key."""
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        assert md.draft_token_ids is not None
        head = self._candidate_head
        assert head is not None
        synthetic = self.rejection_sampler.synthetic_mode
        compiling = self.__dict__.get("_cvp_compiling", False)
        warmed = self.__dict__.setdefault("_cvp_warmed", set())
        missed = self.__dict__.setdefault("_cvp_missed", set())
        groups = None if ro_fold is None else list(ro_fold[1])
        key = _candidate_program_key(local_logits, md, synthetic, groups)
        if not compiling and key not in warmed:
            if key not in missed:
                missed.add(key)
                logger.warning(
                    "CANDIDATE_VERIFY_PROGRAM: key %s was not warmed; it keeps "
                    "the %s (%d unwarmed keys so far)",
                    key,
                    "separate read-offset scatter"
                    if groups is not None
                    else "separate candidate verify programs",
                    len(missed),
                )
            if groups is None:
                return None
            return self._candidate_verify_one_program(
                local_logits,
                md,
                temps,
                top_k,
                top_p,
                width,
                sampling_generator,
                None,
            )
        num_bonus = md.bonus_logits_indices.shape[0]
        num_targets = md.target_logits_indices.shape[0]
        u = torch.rand(
            (
                _candidate_uniforms_count(
                    num_bonus, md.draft_token_ids.numel(), num_targets, width
                ),
            ),
            dtype=torch.float32,
            device=local_logits.device,
            generator=sampling_generator,
        )
        host_phases.mark("vfy_rand")
        args = (
            local_logits,
            md.bonus_logits_indices,
            md.target_logits_indices,
            self._candidate_bounds,
            md.draft_token_ids,
            temps,
            top_k,
            top_p,
            md.segment_ids,
            md.group_indices,
            self.rejection_sampler.synthetic_conditional_rates if synthetic else None,
            u,
            width,
            md.draft_lengths,
            self.speculative_config.num_speculative_tokens,
        )
        program = _candidate_verify_program(
            head.org_vocab_size, synthetic, groups is not None
        )
        if groups is None:
            out = program(*args)
        else:
            buffer, _, rows = ro_fold
            out = program(buffer, groups, self._num_reqs_tensor(rows), *args)
            self._fused_read_offsets_applied = True
        if compiling:
            warmed.add(key)
        elif not self.__dict__.get("_cvp_logged"):
            self._cvp_logged = True
            logger.info(
                "CANDIDATE_VERIFY_PROGRAM: candidate verify as one program%s",
                ""
                if groups is None
                else f" with the read-offset scatter ({len(groups)} slot groups "
                f"of shape {sorted({tuple(g.shape) for g in groups})})",
            )
        return out

    def _candidate_ro_fold(self) -> tuple | None:
        """VLLM_TPU_CANDIDATE_VERIFY_RO: (read-offset buffer, slot groups,
        rows) of this verify chunk for the in-program scatter, or None to
        scatter after it (`_update_mamba_slot_read_offsets`, whose compiled
        path the fold replaces)."""
        groups, rows = self._fused_read_offsets
        if (
            not envs.VLLM_TPU_CANDIDATE_VERIFY_RO
            or not envs.VLLM_TPU_FUSED_READ_OFFSET_UPDATE
            or self.mamba_slot_read_offsets is None
            or not groups
            or not _on_tpu(self.mamba_slot_read_offsets)
        ):
            return None
        return self.mamba_slot_read_offsets, list(groups), rows

    def _record_candidate_ro_layout(self, groups: list[torch.Tensor]) -> None:
        """VLLM_TPU_CANDIDATE_VERIFY_RO: until the fold is warmed, remember the
        slot-group layout and width of each verify chunk (the real spec-decode
        warmup walks them); `_precompile_candidate_verify_ro` compiles those."""
        if "_cvro_warmed" in self.__dict__ or not groups:
            return
        self.__dict__.setdefault("_cvro_structures", set()).add(
            _ro_ingraph_structure(list(groups))
        )
        self.__dict__.setdefault("_cvro_widths", set()).add(int(groups[0].shape[-1]))

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)

    def _resolve_shard_head_owner(self) -> torch.nn.Module:
        """The LM-head owner for VLLM_TPU_VERIFY_SHARD_TOPK; raises when the
        model or layout cannot take the candidate verify."""
        width = envs.VLLM_TPU_VERIFY_SHARD_TOPK
        if self.speculative_config is None:
            raise NotImplementedError(
                "VLLM_TPU_VERIFY_SHARD_TOPK applies to the speculative verify; "
                "unset it without a speculative config."
            )
        if _get_sequence_layout_planner_for_runner(
            self
        ).uses_selected_logits_hidden_states:
            raise NotImplementedError(
                "VLLM_TPU_VERIFY_SHARD_TOPK: this sequence layout samples from "
                "selected hidden states; unset VLLM_TPU_VERIFY_SHARD_TOPK."
            )
        owner = greedy_top_tokens.resolve_head_owner(
            self.model, self._dp_lockstep_enabled()
        )
        head = cast(Any, owner).lm_head
        shard_width = head.weight.shape[0] - head.shard_indices.num_org_vocab_padding
        if width > shard_width:
            raise ValueError(
                f"VLLM_TPU_VERIFY_SHARD_TOPK={width} exceeds the LM-head shard "
                f"of {shard_width} ids."
            )
        self._shard_topk = width
        if envs.VLLM_TPU_FUSED_LMHEAD_TOPK:
            from vllm_torchtpu.layers.adapter.fused_lmhead_topk import (
                arm_fused_lmhead_topk,
            )

            arm_fused_lmhead_topk(owner, width)
        self._shard_tie_counts = torch.zeros(2, dtype=torch.int32).to(self.device)
        logger.info(
            "Spec verify reads %d vocabulary-shard candidates per row on steps "
            "where every request samples greedily or with top_k < %d "
            "(VLLM_TPU_VERIFY_SHARD_TOPK); other steps gather the full logits.",
            width,
            width,
        )
        return owner

    def _shard_candidates_this_step(self) -> bool:
        return self._shard_head_owner is not None and vocab_shard_verify.step_eligible(
            self.input_batch, self.requests, self._shard_topk
        )

    def _count_shard_step(self, candidate: bool) -> None:
        """Counts a spec step by verify path and logs the counters every
        _VERIFY_SHARD_LOG_STEPS spec steps."""
        self._shard_steps[0 if candidate else 1] += 1
        if sum(self._shard_steps) % _VERIFY_SHARD_LOG_STEPS == 0:
            self._log_shard_counters()

    def _log_shard_counters(self) -> None:
        assert self._shard_tie_counts is not None
        flagged, masked = self._shard_tie_counts.tolist()
        logger.info(
            "VERIFY_SHARD spec_steps candidate=%d full_logits=%d "
            "tie_flagged_rows=%d masked_rows=%d width=%d",
            self._shard_steps[0],
            self._shard_steps[1],
            flagged,
            masked,
            self._shard_topk,
        )

    @tpu_compile
    def compute_selected_candidates(
        self, hidden_states: torch.Tensor, indices_do_sample: torch.Tensor
    ) -> torch.Tensor:
        assert self._shard_head_owner is not None
        selected = torch.index_select(hidden_states, 0, indices_do_sample)
        return vocab_shard_verify.shard_candidates(
            self._shard_head_owner, selected, self._shard_topk
        )

    @tpu_compile
    def compute_selected_top_tokens(
        self, hidden_states: torch.Tensor, indices_do_sample: torch.Tensor
    ) -> torch.Tensor:
        assert self._greedy_head_owner is not None
        selected = torch.index_select(hidden_states, 0, indices_do_sample)
        return greedy_top_tokens.top_tokens(self._greedy_head_owner, selected)

    @tpu_compile
    def compute_top_tokens_from_hidden_states(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        assert self._greedy_head_owner is not None
        return greedy_top_tokens.top_tokens(self._greedy_head_owner, hidden_states)

    @tpu_compile
    def spec_bonus_and_target_logits(
        self,
        logits: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        target_logits_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Spec-decode verify prelude: gather the bonus-token logits + argmax, and
        # gather the target_logits rows for the rejection sampler, in ONE compiled
        # region keyed on [num_tokens, num_reqs] shapes. Run raw (the
        # logits[indices] gathers + argmax at the verify site), these are eager
        # ops torch-tpu's DEFER_AND_FUSE fuses with the live per-step dispatch
        # into per-context programs (the cold target-side recompiles). index_select
        # is value-identical to logits[indices]. Same pattern as the draft wraps.
        bonus_token_ids = torch.argmax(
            torch.index_select(logits, 0, bonus_logits_indices), dim=-1
        )
        target_logits = torch.index_select(logits, 0, target_logits_indices)
        return bonus_token_ids, target_logits

    @tpu_compile
    def spec_bonus_and_target_tokens(
        self,
        tokens: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        target_logits_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # spec_bonus_and_target_logits on the greedy tokens ([rows, 1]) of
        # TPU_GREEDY_TOP_TOKENS: the same rows, already argmaxed.
        bonus_token_ids = torch.index_select(tokens, 0, bonus_logits_indices)
        target_argmax = torch.index_select(tokens, 0, target_logits_indices)
        return bonus_token_ids.view(-1), target_argmax.view(-1)

    @tpu_compile
    def spec_gather_bonus_and_target_logits(
        self,
        logits: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        target_logits_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Non-greedy verify prelude: gather the bonus-token logits and the
        # target_logits rows in ONE compiled region keyed on [num_reqs,
        # num_tokens] shapes. Unlike the greedy spec_bonus_and_target_logits,
        # the bonus row is kept as FULL logits (not argmax'd) because the
        # non-greedy path samples the bonus token from them. Run raw, the
        # logits[indices] gathers are eager ops torch-tpu's DEFER_AND_FUSE fuses
        # with the live per-step dispatch into per-context programs (cold
        # recompiles).index_select is value-identical to logits[indices].
        bonus_logits = torch.index_select(logits, 0, bonus_logits_indices)
        target_logits = torch.index_select(logits, 0, target_logits_indices)
        return bonus_logits, target_logits

    def _apply_temperature(
        self, logits: torch.Tensor, temperatures: torch.Tensor
    ) -> torch.Tensor:
        return _apply_temperature_impl(logits, temperatures)

    # TODO: Under SPMD mode, sample_from_logits has correctness issue.
    #       Re-enable the torch.compile once the issue is fixed in torchxla.
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def sample_from_logits(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        u: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        all_greedy: bool = False,
        topk_candidates: int = 0,
    ) -> torch.Tensor:
        """
        Sample with xla-friendly function. This function is to be traced
        separately from `forward` for lighter compilation overhead.
        """
        if all_greedy:
            return torch.argmax(logits, dim=-1, keepdim=True)
        return _sample_from_logits_impl(
            logits, temperatures, u, top_k, top_p, topk_candidates
        )

    @tpu_compile
    def spec_logprob_row_tokens(
        self,
        next_tokens: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        draft_lengths: torch.Tensor,
        final_logits_indices: torch.Tensor,
    ) -> torch.Tensor:
        return _spec_logprob_row_tokens(
            next_tokens, bonus_logits_indices, draft_lengths, final_logits_indices
        )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def gather_logprobs(
        self, logits: torch.Tensor, sampled_tokens: torch.Tensor
    ) -> LogprobsTensors:
        """
        Gather the top_logprobs with corresponding tokens. Use a fixed number
        of logprobs as an alternative to having multiple pre-compiled graphs.
        Select the number of logprobs actually demanded by each request on CPU.
        """
        token_ids = sampled_tokens.to(torch.int64)
        token_logits = logits.gather(-1, token_ids)
        token_ranks = (logits >= token_logits).sum(dim=-1, dtype=torch.int32)
        # Normalize in FP32: a BF16 logsumexp/subtraction can round the selected
        # token's logprob to 0.0 and make the top-k probabilities sum to > 1.
        # Only the [N, 1] normalizer is materialized in FP32; the upcast feeds
        # straight into the reduction and the FP32 subtraction is done on the
        # gathered [N, k] values rather than on a full-vocab log_softmax.
        log_normalizers = torch.logsumexp(
            logits.to(torch.float32), dim=-1, keepdim=True
        )
        token_logprobs = token_logits.to(torch.float32) - log_normalizers

        max_logprobs = self.model_config.max_logprobs
        if max_logprobs > 0:
            topk_logits, topk_indices = torch.topk(logits, max_logprobs, dim=-1)
            topk_logprobs = topk_logits.to(torch.float32) - log_normalizers
            logprob_token_ids = torch.cat((token_ids, topk_indices), dim=1)
            logprobs = torch.cat((token_logprobs, topk_logprobs), dim=1)
        else:
            logprob_token_ids = token_ids
            logprobs = token_logprobs

        return LogprobsTensors(
            logprob_token_ids=logprob_token_ids.to(torch.int32),
            logprobs=logprobs,
            selected_token_ranks=token_ranks,
        )


def _get_req_paddings(min_req_size: int, max_req_size: int) -> list[int]:
    logger.info("Preparing request paddings:")
    # assert min_req_size is power of 2
    assert (min_req_size & (min_req_size - 1) == 0) and min_req_size > 0
    paddings: list = []
    num = max(MIN_NUM_SEQS, min_req_size)
    while num <= max_req_size and (len(paddings) == 0 or paddings[-1] != num):
        paddings.append(num)
        logger.info("    %d", num)
        num = _get_padded_num_reqs_with_upper_limit(num + 1, max_req_size)
    return paddings


def fill_step_seq_lens(
    seq_lens_np, num_computed, num_scheduled, *, zero_padded: bool = False
) -> None:
    """This step's per-request sequence lengths; with ``zero_padded`` also zero
    for every padded slot.

    Without it the padded slots keep the lengths of earlier, longer steps.
    Kernels mask them by their zero query length, but a batch-wide maximum (the
    QSA indexer's short-context / visible-group bypass, ``max(seq_lens) //
    ratio <= k``) reads the stale values and can take the scored path for a
    short step (VLLM_TPU_ZERO_PADDED_SEQ_LENS).
    """
    n = len(num_scheduled)
    seq_lens_np[:n] = num_computed + num_scheduled
    if zero_padded:
        seq_lens_np[n:] = 0


def _get_padded_num_reqs_with_upper_limit(x: int, upper_limit: int) -> int:
    res = MIN_NUM_SEQS if x <= MIN_NUM_SEQS else 1 << (x - 1).bit_length()
    return min(res, upper_limit)


def separate_candidates_verify_reachable(
    verify_fused: bool, fused_check: int, device_type: str
) -> bool:
    """Whether `_sample_spec_verify_chunk` can run the separate (non-fused)
    rejection sampler with top-k candidates: only when the fused verify is
    off or not on a TPU, or when VLLM_TPU_VERIFY_FUSED_CHECK reruns the
    separate path as its reference."""
    return not (verify_fused and fused_check <= 0 and device_type == "tpu")


def _get_padded_token_len(paddings: list[int], x: int) -> int:
    """Return the first element in paddings list greater or equal to x."""
    if not paddings:
        raise ValueError(
            f"Cannot determine padded token length for {x}: paddings list is empty"
        )
    index = bisect.bisect_left(paddings, x)
    if index >= len(paddings):
        raise ValueError(
            f"Requested token length {x} exceeds the maximum compiled padding "
            f"bucket {paddings[-1]} (available paddings: {paddings})"
        )
    return paddings[index]


def _get_padded_num_kv_cache_update_slices(
    num_tokens: int, max_num_reqs: int, page_size: int
) -> int:
    """Calculates the padded number of KV cache update slices to avoid
    recompilation."""
    # NOTE(chengjiyao): let's say R_i is the token num for i-th request,
    # so it occupies most 2 + R_i // page_size pages. The total maximum
    # possible number of pages needed is sum(2 + R_i // page_size), which
    # is <= 2 * max_num_reqs + sum(R_i) // page_size
    # = 2 * max_num_reqs + num_tokens // page_size
    padded_num_slices = 2 * max_num_reqs + num_tokens // page_size
    padded_num_slices = min(padded_num_slices, num_tokens)
    return padded_num_slices


def _prev_power_of_2(n: int) -> int:
    """The previous power of 2 (inclusive)"""
    if n <= 0:
        return 0
    return 1 << (n.bit_length() - 1)


def _get_num_slices_per_kv_cache_update_block(page_size_bytes: int) -> int:
    """Find the optimum number of slices to copy per Pallas program instance.

    Increasing the number of slices copied in one instance of the kernel program
    will increase HBM bandwidth utilization via more in-flight DMAs.

    However, it will also use more VMEM, and experimentally, we observed
    performance regression at 128 slices on v6e, likely due to running
    out of scalar registers. Thus this function will limit the number of
    slices to 64.
    """
    # The default vmem_limit_bytes of a pallas kernel is 32MB. Here we
    # calculate num_slices_per_block based on 16MB in case any register spills.
    vmem_limit = 16 * 1024 * 1024
    num_slices_per_block = vmem_limit // page_size_bytes
    assert num_slices_per_block > 0, "Number of slices should be positive"
    num_slices_per_block = _prev_power_of_2(num_slices_per_block)
    if num_slices_per_block > 64:
        num_slices_per_block = 64
    return num_slices_per_block


# VLLM_TPU_STARTUP_TRACE=1: Perfetto slices for the startup path (see startup_trace).
from vllm_torchtpu import startup_trace as _startup_trace  # noqa: E402

_startup_trace.install_runner(TPUModelRunner)


def rotate_for_local_rank(items: list) -> list:
    """``items`` started at this local rank's eighth, with
    VLLM_TPU_PRECOMPILE_ROTATE_SPEC_VERIFY=1; unchanged otherwise.

    For rank-local precompile sweeps whose graphs are identical on every rank:
    the ranks of a host then compile different entries first and find most of
    the rest in the host's shared Tier-2 cache, instead of all compiling the
    same entry at the same time.
    """
    if os.environ.get("VLLM_TPU_PRECOMPILE_ROTATE_SPEC_VERIFY", "0") not in ("1", "true"):
        return items
    try:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "8")) or 8
    except ValueError:
        return items
    if not items:
        return items
    shift = (local_rank % local_world) * len(items) // local_world
    return items[shift:] + items[:shift]


# VLLM_TPU_SHARED_BACKEND_CACHE: share plain backend="tpu" compiles across ranks (see tpu_compiler).
from vllm_torchtpu.compilation import tpu_compiler as _tpu_compiler  # noqa: E402

_tpu_compiler.install_shared_backend_cache()


# q38 DEC-STEP-3 (VLLM_TPU_GLUE_FOLD, default off): async spec step integer glue
# folded into four compiled programs, bitwise identical to the stock path.
_GLUE_STATS_EVERY = 2000


def _glue_post_verify_impl(
    read_offsets: torch.Tensor,
    groups: list[torch.Tensor],
    next_tokens: torch.Tensor,
    num_reqs: torch.Tensor,
    draft_lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _update_read_offsets_impl(read_offsets, groups, next_tokens, num_reqs)
    rows = draft_lengths.shape[0]
    nt = next_tokens[:rows]
    num_valid = (nt != INVALID_TOKEN_ID).sum(dim=1)
    num_rejected = (draft_lengths - num_valid + 1).clamp(min=0).to(torch.int32)
    last_valid_col = (nt != INVALID_TOKEN_ID).sum(dim=1).clamp(min=1) - 1
    bonus = nt.gather(1, last_valid_col.unsqueeze(1))
    return num_rejected, bonus


def _glue_assemble_impl(
    bonus: torch.Tensor, drafts: torch.Tensor, bound: int
) -> torch.Tensor:
    src = torch.cat([bonus.to(drafts.dtype), drafts], dim=1).reshape(-1)
    if src.shape[0] < bound:
        src = torch.nn.functional.pad(src, (0, bound - src.shape[0]))
    return src


def _glue_assemble_stack_impl(
    bonus: torch.Tensor, rows: int, n: int, bound: int, *steps: torch.Tensor
) -> torch.Tensor:
    """VLLM_TPU_GLUE_FOLD + VLLM_TPU_SPEC_TAIL_STACK: stack and slice the
    drafter's K per-step `[p]` tokens inside the folded assemble program."""
    drafts = fit_rows(torch.stack(steps, dim=1)[:n], rows)
    return _glue_assemble_impl(bonus, drafts, bound)


def _glue_assemble_stack_key(bonus: torch.Tensor, rows: int, n: int, steps) -> tuple:
    return (
        tuple(bonus.shape),
        bonus.dtype,
        rows,
        n,
        tuple((tuple(t.shape), t.dtype) for t in steps),
    )


def _glue_pre_impl(
    input_ids: torch.Tensor,
    cur_input_indices: torch.Tensor,
    pre_next_tokens_indices: torch.Tensor,
    next_tokens: torch.Tensor,
    final_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    warm: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if warm:
        flat = next_tokens.reshape(-1).to(torch.int64)
        if warm > flat.shape[0]:
            flat = torch.nn.functional.pad(flat, (0, warm - flat.shape[0]))
        next_tokens = flat
    mask = pre_next_tokens_indices > -1
    safe_idx = torch.clamp_min(pre_next_tokens_indices, 0)
    new_token_values = next_tokens[safe_idx].to(input_ids.dtype)
    original_values = input_ids[cur_input_indices]
    update_values = torch.where(mask, new_token_values, original_values)
    input_ids.scatter_(0, cur_input_indices, update_values)
    drafts = input_ids[final_logits_indices[target_logits_indices + 1]]
    return input_ids, drafts


def _glue_pre_identity_impl(
    next_tokens: torch.Tensor,
    like: torch.Tensor,
    final_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    ids = next_tokens.flatten().to(like.dtype)[: like.shape[0]]
    drafts = ids[final_logits_indices[target_logits_indices + 1]]
    return ids, drafts


_glue_post_verify_compiled = _static_shape_args(_tpu_compile(_glue_post_verify_impl))
_glue_assemble_compiled = _static_shape_args(_tpu_compile(_glue_assemble_impl))
_glue_assemble_stack_compiled = _static_shape_args(_tpu_compile(_glue_assemble_stack_impl))
_glue_pre_compiled = _static_shape_args(_tpu_compile(_glue_pre_impl))
_glue_pre_identity_compiled = _static_shape_args(_tpu_compile(_glue_pre_identity_impl))
_glue_subtract_compiled = None


def _glue_on_tpu(t: torch.Tensor) -> bool:
    return t.device.type == "tpu"


def _glue_count(runner: Any, name: str) -> None:
    st = runner.__dict__.get("_glue_stats")
    if st is None:
        st = runner._glue_stats = dict(steps=0, post=0, asm=0, pre=0, pre_id=0, sub=0)
        logger.info(
            "q38 GLUE_FOLD engaged=1 (post / asm / sub / pre programs; RNG draws eager; "
            "check=%d)",
            envs.VLLM_TPU_GLUE_FOLD_CHECK,
        )
    st[name] += 1
    if name == "post":
        st["steps"] += 1
        if st["steps"] == envs.VLLM_TPU_GLUE_FOLD_CHECK:
            _glue_check_report(runner)
        if st["steps"] % _GLUE_STATS_EVERY == 0:
            logger.info(
                "q38 GLUE_FOLD steps=%d post=%d asm=%d sub=%d pre=%d pre_id=%d",
                st["steps"], st["post"], st["asm"], st["sub"], st["pre"], st["pre_id"],
            )


def _glue_check_on(runner: Any) -> bool:
    st = runner.__dict__.get("_glue_stats")
    steps = 0 if st is None else st["steps"]
    return steps < envs.VLLM_TPU_GLUE_FOLD_CHECK


def _glue_check_add(runner: Any, name: str, bad: torch.Tensor) -> None:
    acc = runner.__dict__.get("_glue_check_bad")
    if acc is None:
        acc = runner._glue_check_bad = {}
    acc[name] = acc[name] + bad if name in acc else bad.to(torch.int64)
    n = runner.__dict__.setdefault("_glue_check_n", {})
    n[name] = n.get(name, 0) + 1


def _glue_check_report(runner: Any) -> None:
    acc = runner.__dict__.get("_glue_check_bad") or {}
    n = runner.__dict__.get("_glue_check_n") or {}
    vals = {k: int(v.item()) for k, v in acc.items()}
    logger.info(
        "q38 GLUE_FOLD check: %s (mismatches / checked folds; must be 0)",
        " ".join(f"{k}={vals[k]}/{n[k]}" for k in sorted(vals)),
    )
    runner._glue_check_bad = {}
    runner._glue_check_n = {}


@torch.no_grad()
def _glue_post_verify(
    runner: Any, mamba_indices: Any, next_tokens: torch.Tensor, num_reqs: int, md: Any, state: Any
) -> bool:
    runner.__dict__.pop("_glue_post_extras", None)
    if (
        not runner.scheduler_config.async_scheduling
        or not runner._is_async_drafter
        or runner.mamba_slot_read_offsets is None
        or not mamba_indices
        or not envs.VLLM_TPU_FUSED_READ_OFFSET_UPDATE
        or len(state.spec_decode_metadata_list) != 1
        or md is None
    ):
        return False
    bucketed = getattr(getattr(runner, "drafter", None), "bucketed_drafts", False)
    rows = next_tokens.shape[0] if bucketed else num_reqs
    draft_lengths = fit_rows(md.draft_lengths, rows)
    groups = list(mamba_indices)
    num_reqs_t = runner._num_reqs_tensor(num_reqs)
    check = _glue_check_on(runner)
    if check:
        ref_offsets = runner.mamba_slot_read_offsets.clone()
    fn = (
        _glue_post_verify_compiled
        if _glue_on_tpu(runner.mamba_slot_read_offsets)
        else _glue_post_verify_impl
    )
    rejected, bonus = fn(
        runner.mamba_slot_read_offsets, groups, next_tokens, num_reqs_t, draft_lengths
    )
    runner._glue_post_extras = (next_tokens, rejected, bonus, rows)
    if check:
        from vllm_torchtpu.runner.tpu_runner_async_output import compute_num_rejected

        _update_read_offsets_impl(ref_offsets, groups, next_tokens, num_reqs_t)
        ref_rej = compute_num_rejected(next_tokens, draft_lengths)
        nt = next_tokens[:rows]
        ref_bonus = nt.gather(
            1, ((nt != INVALID_TOKEN_ID).sum(dim=1).clamp(min=1) - 1).unsqueeze(1)
        )
        bad = (ref_offsets != runner.mamba_slot_read_offsets).sum()
        bad = bad + (ref_rej != rejected).sum() + (ref_bonus != bonus).sum()
        _glue_check_add(runner, "post", bad)
    _glue_count(runner, "post")
    return True


@torch.no_grad()
def _glue_assemble(runner: Any, drafts: Any, next_tokens_per_chunk: list, state: Any):
    extras = runner.__dict__.pop("_glue_post_extras", None)
    if (
        extras is None
        or drafts is None
        or len(next_tokens_per_chunk) != 1
        or extras[0] is not next_tokens_per_chunk[0]
        or len(state.num_reqs_list) != 1
        or state.spec_decode_metadata_list[0] is None
    ):
        return None
    nt, rejected, bonus, rows = extras
    num_reqs = state.num_reqs_list[0]
    md = state.spec_decode_metadata_list[0]
    assert runner.speculative_config is not None
    bound = runner.max_num_reqs * (1 + runner.speculative_config.num_speculative_tokens)
    bucketed = getattr(getattr(runner, "drafter", None), "bucketed_drafts", False)
    drafts_chunk = None
    if isinstance(drafts, DraftStepTokens):
        use_stack = not bucketed and drafts.num_reqs == num_reqs
        if use_stack and _glue_on_tpu(nt):
            key = _glue_assemble_stack_key(bonus, rows, num_reqs, drafts.steps)
            if key not in getattr(runner, "_glue_assemble_stack_keys", ()):
                logger.warning_once(
                    "SPEC_TAIL_STACK (GLUE_FOLD): key %s was not precompiled; stacking eagerly.",
                    key,
                )
                use_stack = False
        if use_stack:
            fn_stack = (
                _glue_assemble_stack_compiled
                if _glue_on_tpu(nt)
                else _glue_assemble_stack_impl
            )
            src = fn_stack(bonus, rows, num_reqs, bound, *drafts.steps)
        else:
            drafts_chunk = fit_rows(drafts.materialize(), rows)
            fn = _glue_assemble_compiled if _glue_on_tpu(nt) else _glue_assemble_impl
            src = fn(bonus, drafts_chunk, bound)
    else:
        drafts_chunk = fit_rows(runner._drafts_per_chunk(drafts, state.num_reqs_list)[0], rows)
        fn = _glue_assemble_compiled if _glue_on_tpu(nt) else _glue_assemble_impl
        src = fn(bonus, drafts_chunk, bound)
    _glue_count(runner, "asm")
    if _glue_check_on(runner):
        from vllm_torchtpu.runner.tpu_runner_async_output import assemble_spec_next_tokens

        if drafts_chunk is None:
            drafts_chunk = fit_rows(drafts.materialize(), rows)
        ref = assemble_spec_next_tokens(nt, drafts_chunk, None if bucketed else num_reqs)
        if ref.shape[0] < bound:
            ref = torch.nn.functional.pad(ref, (0, bound - ref.shape[0]))
        _glue_check_add(runner, "asm", (ref != src).sum())
    next_token_indices = {r: r for r in range(num_reqs)}
    num_draft_per_req = {r: int(md.draft_lengths_cpu[r]) for r in range(num_reqs)}
    return [src], next_token_indices, rejected, num_draft_per_req


def _glue_subtract_fn():
    global _glue_subtract_compiled
    if _glue_subtract_compiled is None:
        from vllm_torchtpu.runner.tpu_runner_async_output import (
            subtract_num_rejected_tokens,
        )

        _glue_subtract_compiled = _static_shape_args(
            _tpu_compile(subtract_num_rejected_tokens)
        )
    return _glue_subtract_compiled


def _glue_subtract(runner: Any, seq_lens, positions, rejected, seq_idx, pos_idx):
    from vllm_torchtpu.runner.tpu_runner_async_output import (
        subtract_num_rejected_tokens,
    )

    fn = _glue_subtract_fn() if _glue_on_tpu(seq_lens) else subtract_num_rejected_tokens
    out = fn(seq_lens, positions, rejected, seq_idx, pos_idx)
    _glue_count(runner, "sub")
    if _glue_check_on(runner):
        ref = subtract_num_rejected_tokens(seq_lens, positions, rejected, seq_idx, pos_idx)
        _glue_check_add(
            runner, "sub", (ref[0] != out[0]).sum() + (ref[1] != out[1]).sum()
        )
    return out


def _glue_warm_target(runner: Any, next_tokens: torch.Tensor) -> int:
    if not envs.VLLM_TPU_WARMED_SUBSTITUTE_SOURCE:
        return 0
    n = next_tokens.numel()
    lens = runner.__dict__.get("_substitute_lens_cache")
    if lens is None:
        lens = runner._substitute_next_lens()
        runner._substitute_lens_cache = lens
    target = next((m for m in lens if m >= n), None)
    if target is None:
        return 0
    if next_tokens.dim() == 1 and n == target and next_tokens.dtype == torch.int64:
        return 0
    return target


def _glue_pre(
    runner: Any,
    input_ids: torch.Tensor,
    cur_input_indices: torch.Tensor | None,
    pre_next_tokens_indices: torch.Tensor | None,
    md: Any,
) -> torch.Tensor:
    nxt = runner._pre_async_results.next_tokens_tpu
    check = _glue_check_on(runner)
    on_tpu = _glue_on_tpu(input_ids)
    if cur_input_indices is None:
        fn = _glue_pre_identity_compiled if on_tpu else _glue_pre_identity_impl
        ids, drafts = fn(nxt, input_ids, md.final_logits_indices, md.target_logits_indices)
        _glue_count(runner, "pre_id")
        if check:
            ref = nxt.flatten().to(input_ids.dtype)[: len(input_ids)]
            ref_d = ref[md.final_logits_indices[md.target_logits_indices + 1]]
            _glue_check_add(runner, "pre", (ref != ids).sum() + (ref_d != drafts).sum())
    else:
        warm = _glue_warm_target(runner, nxt)
        if check:
            ref_in = input_ids.clone()
        fn = _glue_pre_compiled if on_tpu else _glue_pre_impl
        ids, drafts = fn(
            input_ids,
            cur_input_indices,
            pre_next_tokens_indices,
            nxt,
            md.final_logits_indices,
            md.target_logits_indices,
            warm,
        )
        _glue_count(runner, "pre")
        if check:
            src = runner._warmed_next_tokens(nxt) if envs.VLLM_TPU_WARMED_SUBSTITUTE_SOURCE else nxt
            ref = _substitute_placeholder_token(
                ref_in, cur_input_indices, pre_next_tokens_indices, src
            ) if on_tpu else _glue_substitute_eager(
                ref_in, cur_input_indices, pre_next_tokens_indices, src
            )
            ref_d = ref[md.final_logits_indices[md.target_logits_indices + 1]]
            _glue_check_add(runner, "pre", (ref != ids).sum() + (ref_d != drafts).sum())
    md.draft_token_ids = drafts
    runner._glue_pre_done = True
    return ids


def _glue_substitute_eager(input_ids, cur, pre, next_tokens):
    fn = getattr(_substitute_placeholder_token, "_torchdynamo_orig_callable", None)
    return (fn or _substitute_placeholder_token)(input_ids, cur, pre, next_tokens)
