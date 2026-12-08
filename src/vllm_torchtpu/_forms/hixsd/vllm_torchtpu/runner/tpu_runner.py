# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ensure environment overrides are applied before any other imports,
# especially torch_tpu which might read them at import time.
import functools

import vllm_torchtpu.env_override  # noqa: F401  # isort: skip

import bisect
import contextlib
import copy
import dataclasses
import math
import os
import time
from collections import deque
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Concatenate, cast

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

from vllm_torchtpu.core import q38mm_tokhash as _q38mm_tokhash
from vllm_torchtpu import envs, stall_watchdog, utils
from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed import utils as dist_utils
from vllm_torchtpu.distributed.kv_transfer.tpu_connector_stats import (
    TpuKVConnectorStats,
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
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    RejectionSampler,
    _random_rejection_sample_impl,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    CANDIDATE_BLOCK,
    apply_top_k_top_p,
)
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionMetadataBuilderContext,
    attention_block_table_width,
    stage_block_table_uploads,
)
from vllm_torchtpu.layers.core.sequence_layout import (
    SequenceLayoutKind,
    create_sequence_layout_planner,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.parallel_requirements import requires_dp_collectives
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.platforms.pcp_validation import PcpStaticSupportValidator
from vllm_torchtpu.platforms.tpu_block_size_utils import unified_kv_layout_enabled
from vllm_torchtpu.runner import greedy_top_tokens, vps_wiring
from vllm_torchtpu.runner import l4_agree as _l4agree
from vllm_torchtpu.runner import vfy_one as _vfy_one
from vllm_torchtpu.runner import l4_samp2 as _l4_samp2
from vllm_torchtpu.runner import utils as runner_utils
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager
from vllm_torchtpu.runner.mm_encoder_manager import (
    MMEncoderManager,
    maybe_create_mm_encoder_manager,
)
from vllm_torchtpu.runner.mm_video_chunking import chunked_video_encoding
from vllm_torchtpu.runner.speculative_decoding_manager import (
    SpecDecodeMetadata,
    SpeculativeDecodingManager,
)
from vllm_torchtpu.runner.prompt_tail import (
    MIN_TOKENS_BELOW_COMPUTED,
    PromptTail,
    PromptTailError,
    WorkerTailStats,
    check_admissible,
)
from vllm_torchtpu.runner.stage_timing import RunnerStageTiming
from vllm_torchtpu.runner import host_phases
# q38 L4 SEEDFIX (VLLM_TPU_SEEDED_SAMPLING): per-request generators for seeded rows.
from vllm_torchtpu.runner import seedfix as _seedfix
# q38 L4 D98 / X-H14-D98R: the fast compiled call's per-rank engagement tick (None, and
# the module not imported, unless VLLM_TPU_FAST_COMPILED_CALL is on).
_d98_fastcall = None
if envs.VLLM_TPU_FAST_COMPILED_CALL:
    from vllm_torchtpu.compilation import fast_compiled_call as _d98_fastcall
# q38 L4 EAGER-FIX: the eager-shape log and the full-length InputBatch sampling
# copies (both default off; with both off nothing is imported or patched).
_eager_shape_log = None
if envs.VLLM_TPU_EAGER_SHAPE_LOG:
    from vllm_torchtpu.runner import eager_shape_log as _eager_shape_log
if envs.VLLM_TPU_SAMPLING_COPY_FULL or envs.VLLM_TPU_EAGER_SHAPE_LOG:
    from vllm_torchtpu.runner import sampling_copy_full as _sampling_copy_full

    _sampling_copy_full.install()
from vllm_torchtpu.core import l6_gcadmit as _l6_gcadmit
from vllm_torchtpu.core import l6_gccensus as _l6_gccensus
from vllm_torchtpu.core import host_knobs as _host_knobs
from vllm_torchtpu.core import l6_ab as _l6_ab
from vllm_torchtpu.core import l6_eos_canary as _l6_eos
from vllm_torchtpu.core import l6_envcache as _l6_envcache
from vllm_torchtpu.core import l6_jitter as _l6_jitter
from vllm_torchtpu.runner import fast_forward_context as _ffc
from vllm_torchtpu.runner import l4_vpshost as _l4_vpshost
from vllm_torchtpu.runner import l6_steady as _l6_steady
from vllm_torchtpu.runner import l6_pmeter as _l6_pmeter
from vllm_torchtpu.runner import l6_nodefer as _l6_nodefer
from vllm_torchtpu.runner import decode_carry as _decode_carry
from vllm_torchtpu.runner import l6_ptrims as _l6_ptrims
from vllm_torchtpu.runner import adapt_carry as _adapt_carry
from vllm_torchtpu.runner import l6_prep_short as _l6_pshort
from vllm_torchtpu.compilation import l6_aotskip as _l6_aot
from vllm_torchtpu.runner import l6_fskip as _l6_fskip
from vllm_torchtpu.core import d1n_ab as _d1n_ab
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
from vllm_torchtpu.runner import pp_last_stage_output as _pp_last_out
from vllm_torchtpu.runner import draft_stash as _draft_stash  # q38 L1-DSTASH
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncPreResults,
    AsyncTPUCopyState,
    AsyncTPUModelRunnerOutput,
    SpecLogprobsChunk,
    l6_main_rows,
    subtract_substitute_extract,
)
from vllm_torchtpu.runner.owned_args import static_shape_args_owned
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.dspark import DSparkProposer
from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer, _static_shape_args
from vllm_torchtpu.spec_decode.utils import (
    DraftChunkInputs,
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
    # logits_list holds the greedy tokens ([rows, 1]), not logits
    # (TPU_GREEDY_TOP_TOKENS).
    top_tokens: bool = False
    # Per chunk: logits_list holds the rank's vocab shard of the target logits
    # (VLLM_TPU_VPS_VERIFY, runner/vps_wiring.py). Empty = no VPS chunk.
    vps_chunks: list[bool] = field(default_factory=list)
    # Per chunk: the static fallback row count F of a VPS chunk (PD DEC-FB-2,
    # VLLM_TPU_VPS_FALLBACK_ROWS); empty when every chunk uses 0.
    vps_fallback: list[int] = field(default_factory=list)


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
    width = groups[0].shape[0]
    rows = next_tokens.shape[0]
    if rows >= width:
        next_tokens = next_tokens[:width]
    else:
        next_tokens = torch.nn.functional.pad(
            next_tokens, (0, 0, 0, width - rows), value=INVALID_TOKEN_ID
        )
    num_valid = (next_tokens != INVALID_TOKEN_ID).sum(dim=1)
    valid = torch.arange(width, device=read_offsets.device) < num_reqs
    offsets = torch.where(valid, (num_valid - 1).clamp(min=0), 0).to(
        read_offsets.dtype
    )
    indices = torch.cat(groups, dim=0).long() if len(groups) > 1 else groups[0].long()
    read_offsets.index_put_((indices,), offsets.repeat(len(groups)))


def _read_offset_scatter_operands(
    next_tokens: torch.Tensor,
    num_reqs: torch.Tensor,
    groups: list[torch.Tensor],
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """q38 L4 D83 (VLLM_TPU_VPS_FUSED_READ_OFFSETS): `_update_read_offsets_impl`
    up to its scatter, op for op, traced inside the VPS verify program: (indices
    [G * width] int64, offsets [G * width] in the read-offset buffer's `dtype`).
    The pad / truncate to the groups' width, the cast and the per-group
    concatenation all happen in the program, so the runner applies the result
    with one eager `read_offsets.index_put_((indices,), offsets)`."""
    width = groups[0].shape[0]
    rows = next_tokens.shape[0]
    if rows >= width:
        next_tokens = next_tokens[:width]
    else:
        next_tokens = torch.nn.functional.pad(
            next_tokens, (0, 0, 0, width - rows), value=INVALID_TOKEN_ID
        )
    num_valid = (next_tokens != INVALID_TOKEN_ID).sum(dim=1)
    valid = torch.arange(width, device=next_tokens.device) < num_reqs
    offsets = torch.where(valid, (num_valid - 1).clamp(min=0), 0).to(dtype)
    indices = torch.cat(groups, dim=0).long() if len(groups) > 1 else groups[0].long()
    return indices, offsets.repeat(len(groups))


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


# q38 L4 D83: log the read-offset fold's engagement line at the first fold and
# every N folds (VLLM_TPU_VPS_FUSED_READ_OFFSETS on only).
_Q38_RO_FOLD_LOG_EVERY = 2000

_tpu_compile = torch.compile(backend="tpu", fullgraph=True, dynamic=False)
_reset_read_offsets_compiled = _tpu_compile(_reset_read_offsets_impl)
_update_read_offsets_compiled = _tpu_compile(_update_read_offsets_impl)
_rollback_offsets_seed_compiled = _tpu_compile(_rollback_offsets_seed_impl)
_rollback_offsets_migrate_compiled = _tpu_compile(_rollback_offsets_migrate_impl)
_spec_seed_rows_compiled = _tpu_compile(_spec_seed_rows_impl)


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
    num_reqs: torch.Tensor | None = None,
):
    """Non-greedy spec verify of one chunk as one program
    (VLLM_TPU_VERIFY_FUSED): the bonus/target logit gathers, the bonus-token
    sample, the per-position sampling-parameter gathers and the rejection
    sampler, op for op the same as `_sample_spec_verify_chunk`'s separate
    programs. The uniforms come from the caller's eager draws, in the same
    order and shapes, so the random stream is unchanged."""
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


def _vps_verify_impl(
    local_logits: torch.Tensor,
    shard_offset: int,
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
    ro_groups: list[torch.Tensor] | None = None,
    ro_num_reqs: torch.Tensor | None = None,
    ro_dtype: torch.dtype | None = None,
):
    """VLLM_TPU_VPS_VERIFY: `_verify_fused_impl` on the rank's vocab shard
    (layers/adapter/sample/vp_sampler.py): local top-32 candidates, one small
    all-gather of (value, id) candidates, the stock verify on the candidates
    with the same uniforms gathered at the candidate ids. With `ro_groups`
    (q38 L4 D83, VLLM_TPU_VPS_FUSED_READ_OFFSETS) it also returns the mamba
    read-offset scatter operands (`_read_offset_scatter_operands`)."""
    from vllm.distributed import tensor_model_parallel_all_gather

    from vllm_torchtpu.layers.adapter.sample import vp_sampler

    out = vp_sampler.vp_verify_from_local(
        local_logits,
        shard_offset,
        lambda x: tensor_model_parallel_all_gather(x, dim=-1),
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
    )
    if ro_groups is None:
        return out
    return out, *_read_offset_scatter_operands(out, ro_num_reqs, ro_groups, ro_dtype)


# q38 L6 NODEFER census (runner/l6_nodefer.py): census + ~vr_draw / ~vr_call around exactly the call;
# a pass-through unless the nodefer lever or the HOSTSUBS / HOSTSLOW census is on.
_vps_verify_compiled = _l6_nodefer.wrap(_static_shape_args(_tpu_compile(_vps_verify_impl)))


def _vps_verify_fb_impl(
    local_logits: torch.Tensor,
    shard_offset: int,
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
    num_active: torch.Tensor,
    fallback_rows: int,
    cand_draws: bool,
    fb_u: torch.Tensor | None,
    ro_groups: list[torch.Tensor] | None = None,
    ro_num_reqs: torch.Tensor | None = None,
    ro_dtype: torch.dtype | None = None,
):
    """PD DEC-FB-2 (VLLM_TPU_VPS_FALLBACK_ROWS / _TIEGAP_SLOTS / _DRAWS): `_vps_verify_impl` with the per-row
    full-vocabulary fallback and optional per-candidate draws (vp_sampler.vp_verify_fb). Returns (tokens, stats [3]:
    flagged, covered, uncovered rows). With `ro_groups` (q38 L4 D83, VLLM_TPU_VPS_FUSED_READ_OFFSETS) it returns
    (tokens, stats, read-offset indices, read-offset values) (`_read_offset_scatter_operands`)."""
    from vllm.distributed import tensor_model_parallel_all_gather

    from vllm_torchtpu.layers.adapter.sample import vp_sampler

    out = vp_sampler.vp_verify_fb(
        local_logits,
        shard_offset,
        lambda x: tensor_model_parallel_all_gather(x, dim=-1),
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
        num_active,
        fallback_rows=fallback_rows,
        cand_draws=cand_draws,
        fb_u=fb_u,
    )
    if ro_groups is None:
        return out
    tokens, stats = out
    return (
        tokens,
        stats,
        *_read_offset_scatter_operands(tokens, ro_num_reqs, ro_groups, ro_dtype),
    )


_vps_verify_fb_compiled = _l6_nodefer.wrap(_static_shape_args(_tpu_compile(_vps_verify_fb_impl)))


def _hxs_al_i32(out, num_active, draft_lengths, rows):
    """q38 HXSMALL VERIFY_FUSE: `_vps_verify_rng_impl`'s al = [accepted drafts, drafted tokens, spec rows] over the
    active requests with int32 sums (each term is at most rows * (K + 1) < 2**31, so the int64 sums' values)."""
    active = torch.arange(rows, device=out.device, dtype=torch.int32) < num_active.reshape(()).to(torch.int32)
    emitted = (out != INVALID_TOKEN_ID).sum(dim=1, dtype=torch.int32)
    dl = draft_lengths[:rows].to(torch.int32)
    spec = active & (dl > 0)
    return torch.stack(
        [
            torch.where(spec, (emitted - 1).clamp(min=0), 0).sum(dtype=torch.int32),
            torch.where(active, dl, 0).sum(dtype=torch.int32),
            spec.sum(dtype=torch.int32),
        ]
    )


def _vps_verify_rng_impl(
    local_logits: torch.Tensor,
    shard_offset: int,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    counter: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_lengths: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    max_draft_tokens: int,
    synthetic_mode: bool,
    num_active: torch.Tensor,
    fallback_rows: int,
    fb_path: bool,
    full_vocab: int,
    ro_groups: list[torch.Tensor] | None = None,
    ro_num_reqs: torch.Tensor | None = None,
    ro_dtype: torch.dtype | None = None,
):
    """q38 L4 VRNG-VPS (VLLM_TPU_VPS_INGRAPH_RNG): `_vps_verify_fb_impl` (fb_path) or `_vps_verify_impl` with every
    uniform computed in-graph from the device int32 `counter` (layers/adapter/sample/vps_rng.py: the entries the
    verify reads of the full-vocabulary draws, VLLM_TPU_VPS_DRAWS=full semantics), so no eager uniform program runs
    and no [rows, vocab] draw is an input. Returns (tokens, stats [3] int32 (zeros off the fallback path),
    [read-offset indices, read-offset values,] al [3] int32 = [accepted draft tokens, drafted tokens, spec rows]
    over the active requests, counter + 1); the read-offset operands (q38 L4 D83) only with `ro_groups`."""
    from vllm.distributed import tensor_model_parallel_all_gather

    from vllm_torchtpu.layers.adapter.sample import vp_sampler, vps_rng

    draws = (counter, full_vocab, vps_rng.counter_uniform_at)
    common = (
        bonus_logits_indices,
        target_logits_indices,
        temperatures,
        top_k,
        top_p,
        None,
        None,
        None,
        draft_token_ids,
        draft_lengths,
        segment_ids,
        group_indices,
        synthetic_conditional_rates,
        max_draft_tokens,
        synthetic_mode,
    )
    gather = lambda x: tensor_model_parallel_all_gather(x, dim=-1)  # noqa: E731
    if fb_path:
        out, stats = vp_sampler.vp_verify_fb(
            local_logits, shard_offset, gather, *common, num_active,
            fallback_rows=fallback_rows, cand_draws=False, fb_u=None, draws=draws,
        )
    else:
        out = vp_sampler.vp_verify_from_local(local_logits, shard_offset, gather, *common, draws=draws)
        stats = torch.zeros(3, dtype=torch.int32, device=out.device)
    rows = out.shape[0]
    if vp_sampler._HXS_ON:  # q38 HXSMALL VERIFY_FUSE: the al canary in int32 (counts < 2**31; same values)
        al = _hxs_al_i32(out, num_active, draft_lengths, rows)
    else:
        active = torch.arange(rows, device=out.device) < num_active.reshape(()).to(torch.int64)
        emitted = (out != INVALID_TOKEN_ID).sum(dim=1)
        dl = draft_lengths[:rows].to(torch.int64)
        spec = active & (dl > 0)
        al = torch.stack(
            [
                torch.where(spec, (emitted - 1).clamp(min=0), 0).sum(),
                torch.where(active, dl, 0).sum(),
                spec.sum(),
            ]
        ).to(torch.int32)
    if ro_groups is None:
        return out, stats, al, counter + 1
    return (
        out,
        stats,
        *_read_offset_scatter_operands(out, ro_num_reqs, ro_groups, ro_dtype),
        al,
        counter + 1,
    )


_vps_verify_rng_compiled = _static_shape_args(_tpu_compile(_vps_verify_rng_impl))


def _vfy_one_impl(
    vh,
    hidden_states: torch.Tensor,
    logits_indices: torch.Tensor | None,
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
    num_active: torch.Tensor,
    fallback_rows: int,
    cand_draws: bool,
    fb_u: torch.Tensor | None,
    ro_groups: list[torch.Tensor],
    ro_num_reqs: torch.Tensor,
    ro_dtype: torch.dtype,
    stats_acc: torch.Tensor,
    seed_fn=None,
    *seed_args,
):
    """q38 L4 VFY-ONE (VLLM_TPU_VPS_VFY_ONE, runner/vfy_one.py): one VPS step's verify as ONE program.
    The rows `compute_selected_local_logits` selects (index_select at `logits_indices`; None = the
    layout planner's pre-selected rows, as `compute_local_logits_from_hidden_states`), the rank's
    vocab-shard logits (vps_wiring.local_logits), `_vps_verify_fb_impl` with D83's read-offset
    operands, and the fallback stats accumulated into `stats_acc` (the runner's `_vps_fb_stats`, as
    `_vps_verify_fb` adds them, in int64). The uniforms are the caller's eager draws. Returns (tokens,
    stats_acc + stats, read-offset indices, read-offset values); with `seed_fn` (DH-C, value 2) also
    `seed_fn(tokens, *seed_args)`, the drafter's fused seed outputs."""
    if logits_indices is None:
        selected = hidden_states
    else:
        selected = torch.index_select(hidden_states, 0, logits_indices)
    local_logits = vps_wiring.local_logits(vh, selected)
    tokens, stats, ro_idx, ro_vals = _vps_verify_fb_impl(
        local_logits,
        vh.shard_offset,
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
        num_active,
        fallback_rows,
        cand_draws,
        fb_u,
        ro_groups,
        ro_num_reqs,
        ro_dtype,
    )
    acc = stats_acc + stats.to(torch.int64)
    if seed_fn is None:
        return tokens, acc, ro_idx, ro_vals
    return tokens, acc, ro_idx, ro_vals, *seed_fn(tokens, *seed_args)


_vfy_one_compiled = _static_shape_args(_tpu_compile(_vfy_one_impl))


def _vfy_one_rng_impl(
    vh,
    hidden_states: torch.Tensor,
    logits_indices: torch.Tensor | None,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    counter: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_lengths: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    max_draft_tokens: int,
    synthetic_mode: bool,
    num_active: torch.Tensor,
    fallback_rows: int,
    ro_groups: list[torch.Tensor],
    ro_num_reqs: torch.Tensor,
    ro_dtype: torch.dtype,
    stats_acc: torch.Tensor,
    seed_fn=None,
    *seed_args,
):
    """q38 L4 VRNG-VPS x VFY-ONE (T1-NODEFER-VFY route (a)): `_vfy_one_impl` with its uniforms drawn in-graph from the
    device counter (`_vps_verify_rng_impl`'s draws) instead of the eager draws in front of the program, so the VFY
    call takes no deferred draw argument. Returns (tokens, stats_acc + stats, read-offset indices, read-offset
    values, al, counter + 1[, seed_fn(tokens, *seed_args)])."""
    if logits_indices is None:
        selected = hidden_states
    else:
        selected = torch.index_select(hidden_states, 0, logits_indices)
    local_logits = vps_wiring.local_logits(vh, selected)
    tokens, stats, ro_idx, ro_vals, al, nxt = _vps_verify_rng_impl(
        local_logits,
        vh.shard_offset,
        bonus_logits_indices,
        target_logits_indices,
        temperatures,
        top_k,
        top_p,
        counter,
        draft_token_ids,
        draft_lengths,
        segment_ids,
        group_indices,
        synthetic_conditional_rates,
        max_draft_tokens,
        synthetic_mode,
        num_active,
        fallback_rows,
        True,
        vh.full_vocab,
        ro_groups,
        ro_num_reqs,
        ro_dtype,
    )
    acc = stats_acc + stats.to(torch.int64)
    if seed_fn is None:
        return tokens, acc, ro_idx, ro_vals, al, nxt
    return tokens, acc, ro_idx, ro_vals, al, nxt, *seed_fn(tokens, *seed_args)


_vfy_one_rng_compiled = _static_shape_args(_tpu_compile(_vfy_one_rng_impl))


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
        n = min(
            int(spec.max_num_blocks_per_req(vllm_config, max_pos)),
            int(spec.max_num_blocks_per_req(vllm_config, max_model_len)),
        )
        ids.append(list(range(top - n, top)))
        most = max(most, n)
    return ids, most


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _substitute_placeholder_token(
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


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _postfwd_subst_compiled(*args: torch.Tensor):
    """VLLM_TPU_POSTFWD_FUSED: `subtract_substitute_extract` as one program."""
    return subtract_substitute_extract(*args)


def _postfwd_subst_fused(*args: torch.Tensor):
    """`_postfwd_subst_compiled` called with dynamo's mark_dynamic stamps
    stripped from its arguments by an owned alias (`static_shape_args_owned`,
    runner/owned_args.py, port of dongruizi's 1e044e7d7 for VLLM_TPU_SUBST_STATIC_ARGS).
    vLLM stamps the forward's input_ids / positions, a stamp outranks
    dynamic=False, and a stamped argument would make dynamo trace a dynamic dim
    and compile the same shape again mid-serve. The owned alias, unlike a view,
    costs no execute_as_strided program. The compiled program is looked up by
    name on each call."""
    return static_shape_args_owned(_postfwd_subst_compiled)(*args)


def _spec_tail(next_tokens, drafts, draft_lengths, rows, num_reqs, bound, rej_rows=0):
    """One async-spec step's substitution source, padded to `bound`, and its
    per-request rejected count: `assemble_spec_next_tokens`,
    `compute_num_rejected`, the row fits and the source pad in one function.

    `rej_rows` (q38 L4 EAGER-FIX E-a, VLLM_TPU_SPEC_TAIL_REJ_PAD): pad the
    rejected count with zeros to that many rows; the next step only indexes
    rows of live requests, so the values read are unchanged."""
    from vllm_torchtpu.runner.tpu_runner_async_output import (
        assemble_spec_next_tokens,
        compute_num_rejected,
    )
    from vllm_torchtpu.spec_decode.utils import fit_rows

    src = assemble_spec_next_tokens(next_tokens, fit_rows(drafts, rows), num_reqs)
    num_rejected = compute_num_rejected(next_tokens, fit_rows(draft_lengths, rows))
    if src.shape[0] < bound:
        src = torch.nn.functional.pad(src, (0, bound - src.shape[0]))
    if num_rejected.shape[0] < rej_rows:
        num_rejected = torch.nn.functional.pad(
            num_rejected, (0, rej_rows - num_rejected.shape[0])
        )
    return src, num_rejected


_spec_tail_compiled = static_shape_args_owned(
    torch.compile(_spec_tail, backend="tpu", fullgraph=True, dynamic=False)
)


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
# q38 DEC-FB-3 (log only, host only): FAST_METADATA_BUILD engagement. Every metadata walk with the flag on counts
# as inline (the inlined walk built it) or fallback (the ordinary per-group walk ran: no staged tables, a
# position_ids_override, or a group the inline walk declines); every _FAST_METADATA_LOG_EVERY walks one line is logged.
_FAST_METADATA_LOG_EVERY = 1000


def _count_fast_metadata(runner, inline: bool) -> None:
    c = runner.__dict__.setdefault("_fast_metadata_counts", [0, 0, 0])
    c[0 if inline else 1] += 1
    c[2] += 1
    if c[2] % _FAST_METADATA_LOG_EVERY == 0:
        logger.info(
            "FAST_METADATA_BUILD: inline=%d fallback=%d steps=%d", c[0], c[1], c[2]
        )


def _vfy_rss_bytes() -> int | None:
    """q38 L4 VFY-ONE warm-up: this process's resident set (Linux /proc/self/statm), or None."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except Exception:  # noqa: BLE001 - not Linux
        return None


def _vfy_warm_alias(spec: Any, draft_lengths: torch.Tensor) -> tuple[Any, bool]:
    """q38 STALL-HUNT (VLLM_TPU_VFY_WARM_ALIAS; reports/v8_stall_hunt_1116.md): the VFY-ONE warm-up seed with
    serving's argument aliasing. Serving's `_vfy_verify` passes ONE tensor as the verify's draft_lengths and as
    the seed's num_draft (execute_model builds DraftChunkInputs.draft_lengths from the spec metadata's
    draft_lengths, and both eagle3's and DRAFT-ASM's seed take num_draft first), while the warm-up seed built
    its own zero tensor. Dynamo guards a warm entry on no tensor aliasing, so serving missed it and compiled
    the aliased graph at the first serving step of every token bucket (v8 T94u: 11 recompiles of ~9 s). Returns
    (the spec with num_draft = `draft_lengths`, True), or (the spec as given, False) when its first argument is
    not a tensor of draft_lengths' shape and dtype (the program key, runner/vfy_one.key, is unchanged)."""
    args = spec.args
    first = args[0] if args else None
    if (
        not isinstance(first, torch.Tensor)
        or tuple(first.shape) != tuple(draft_lengths.shape)
        or first.dtype != draft_lengths.dtype
    ):
        return spec, False
    base = spec.base_args
    if base and base[0] is first:
        base = (draft_lengths, *base[1:])
    return dataclasses.replace(spec, args=(draft_lengths, *args[1:]), base_args=base), True


def l6_defer_ok(runner, combined_selected_tokens, discard_sampled_tokens_req_indices) -> bool:
    """q38 L6 lever defer: may the previous-results rollback wait move after the draft launch
    under a KV connector? Only on a pure consumer (kv_role kv_consumer: no KV save follows on
    this rank), with an async drafter seeding on device, a sampled step, and no discarded
    (partial-prefill) token, mirroring the Qwen3.5 lane's rule (38805fb21)."""
    if not has_kv_transfer_group():
        return False
    cfg = getattr(runner.vllm_config, "kv_transfer_config", None)
    if cfg is None or getattr(cfg, "kv_role", None) != "kv_consumer":
        return False
    return bool(
        getattr(runner, "_is_async_drafter", False)
        and combined_selected_tokens
        and not discard_sampled_tokens_req_indices
    )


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
    # Default for a runner built without __init__.
    _pp_wave: PPWave | PPRing | None = None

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
        transfer_config = self.vllm_config.kv_transfer_config
        return (
            transfer_config is not None
            and bool(transfer_config.is_kv_producer)
            and dist_utils.get_stage3_register_ahead_enabled()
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
        pcp_config = PcpStaticSupportValidator.from_vllm_config(vllm_config)
        self._pcp_enabled = pcp_config.enabled
        self._mtp_enabled = pcp_config.speculative_method == "mtp"
        # Pipeline parallelism: this worker runs one stage's layer slice.
        # Stages before the last hand their hidden states to the next stage
        # instead of sampling; stages after the first take them as input.
        self._pp_is_first, self._pp_is_last = pp_rank_flags(vllm_config.parallel_config)
        self._mtp_prefill_only = self._prefill_only_mtp(
            vllm_config.parallel_config, self._pcp_enabled, self._mtp_enabled
        )
        if self._mtp_prefill_only:
            logger.info("q38 F2-PADFIX armed: prefill-only MTP strips all -1 draft-placeholder rows padded onto a "
                        "final prompt token (IX 69c56a021, ported)")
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
        # CPU staging for compact-mamba per-request recurrent-slot ids; H2D
        # copied each step into `AttentionMetadata.mamba_state_indices`.
        self.mamba_state_indices_cpu = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device="cpu"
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
        self._block_table_stage_cpu: torch.Tensor | None = None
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
        # Snapshot of the in-flight uploads from the host staging tensors
        # (input_ids_cpu, positions_cpu, seq_lens_cpu, ...); the next chunk
        # waits on it before rewriting them.
        self._input_staging_fence: Any = None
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
        # q38 L1-G1 GDN-COMMIT1 (VLLM_TPU_MK_GDN_COMMIT1): the whole step hands its GDN checkpoints to the runner, which
        # commits the accepted one per request after the read-offset update (megakernel_runtime/qwen38_gdn_commit.py).
        self._g1_on: bool = bool(envs.VLLM_TPU_MK_GDN_COMMIT1)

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

        self._init_phased_profiling()
        self._stage_timing = RunnerStageTiming(profiler_rank)
        host_phases.set_rank(profiler_rank)
        if _d98_fastcall is not None:
            # q38 L4 D98R: an instance attribute, so execute_model names no new
            # module global (EAGER-FIX lesson: test fakes re-execute that code).
            _d98_fastcall.set_rank(profiler_rank)
            self._d98_step_tick = _d98_fastcall.step_tick
        if _eager_shape_log is not None:
            # q38 L4 EAGER-FIX: the draw / fallback sites log through this (an
            # instance attribute, so their code names no new module global).
            self._eager_shape_note = _eager_shape_log.note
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
        host_phases.sub("kc_pre")
        kv_connector.handle_preemptions(scheduler_output.kv_connector_metadata)
        kv_connector.bind_connector_metadata(scheduler_output.kv_connector_metadata)
        host_phases.sub("kc_bind")
        # forward_context is unused by TPUConnector; pass None.
        if wait_for_completion:
            kv_connector.start_load_kv(
                None, wait_for_completion=True, report_completion=report_completion
            )
        else:
            kv_connector.start_load_kv(None)
        host_phases.sub("kc_start_load")

    def maybe_wait_for_kv_save(self) -> None:
        if has_kv_transfer_group():
            get_kv_transfer_group().wait_for_save()

    def _submit_deferred_kv_loads(self) -> bool:
        """Submits the KV loads the connector held back until after this step's forward
        (q38 L6-S3ASYNC S3-DEFER-AR, lever s3defer); a no-op (False) otherwise.
        Ported from Benliang Wang's _submit_deferred_kv_loads (benliangw/q38fh-integ-pin-5b44702aea,
        09b6990cb; there QWEN4_EXP_PD_DEFER_LOAD_SUBMIT), credited."""
        if not has_kv_transfer_group():
            return False
        # Only the Qwen PD connector defers; other connectors lack the method.
        submit = getattr(get_kv_transfer_group(), "submit_deferred_loads", None)
        return bool(submit()) if submit is not None else False

    def get_finished_kv_transfers(self, scheduler_output):
        if not has_kv_transfer_group():
            self._stage_timing.take_samples()
            return None, None, None, set(), None, None
        # S3-DEFER-AR: a step without a forward (or not yet submitted) submits here,
        # before the poll clears the metadata.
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
        self._verify_fused_checks_done = 0
        self._vps_head: vps_wiring.VpsHead | None = None
        self._vps_checks_left, self._vps_check_faults = vps_wiring.check_counts()
        # PD DEC-FB-2: per-row fallback / per-candidate draws (vps_wiring).
        self._vps_fb_path = vps_wiring.fallback_path()
        self._vps_fb_max = vps_wiring.fallback_max()
        self._vps_tiegap = vps_wiring.tiegap_slots()
        self._vps_cand_draws = vps_wiring.cand_draws()
        # q38 L4 VRNG-VPS (VLLM_TPU_VPS_INGRAPH_RNG): built with the VPS head (runner/l4_samp2.py).
        self._vrng: _l4_samp2.VrngCtl | None = None
        self._vps_fb_stats: torch.Tensor | None = None
        self._vps_fb_chunks = 0
        # q38 L4 T-2 stage 1 SAMP-SNAP: per-batch snapshot of the VPS verify's host inputs.
        self._samp_snap = _l4_vpshost.SampSnap()
        # q38 L4 T-1(i) STATS-ASYNC: VPS_FALLBACK counts in flight to the host.
        self._vps_fb_async = _l4_vpshost.AsyncCounts()
        self._vps_checks_done = 0
        self._vps_mismatches: torch.Tensor | None = None
        self._verify_fused_mismatches: torch.Tensor | None = None
        self._verify_fused_ro_mismatches: torch.Tensor | None = None
        self._num_reqs_device: dict[int, torch.Tensor] = {}
        self._fused_read_offsets: tuple = (None, 0)
        self._fused_read_offsets_applied = False
        # q38 L4 D83: the VPS verify program also computes the mamba read
        # offsets (one eager scatter instead of `_update_read_offsets_compiled`).
        self._vps_ro_fold = envs.VLLM_TPU_VPS_FUSED_READ_OFFSETS
        self._vps_ro_checks_left = envs.VLLM_TPU_VPS_FUSED_READ_OFFSETS_CHECK
        self._vps_ro_check_faults = envs.VLLM_TPU_VPS_FUSED_READ_OFFSETS_CHECK_FAULT
        self._vps_ro_checks_done = 0
        self._vps_ro_mismatches: torch.Tensor | None = None
        self._vps_ro_folds = 0
        # (num groups, width) pairs the warm-up compiled the fold for.
        self._vps_ro_warmed: set[tuple[int, int]] = set()
        # q38 L4 VFY-ONE (VLLM_TPU_VPS_VFY_ONE; runner/vfy_one.py): None when off.
        self._vfy = _vfy_one.from_env(envs)
        if self._vfy is not None:
            # q38 L4 AGREE (runner/l4_agree.py): VFY-ONE agrees on the runner's engine-step clock.
            _l4agree.register(self, self._vfy)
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
        """vLLM's batch reorder inside `_update_states`. q38 L6-STEADY: skipped
        when every request is in its decode region, where it swaps nothing
        (`_l6_steady.upstream_reorder_noop`); unchanged with the lever off."""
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

        host_phases.sub("am_entry")
        steady = getattr(ctx, "steady_seq_lens_hi", None) is not None
        attempt = None
        if steady:
            # q38 L6-STEADY: the last full walk's tables, mamba products and
            # metadata, when nothing they depend on changed (runner/l6_steady.py).
            attempt = _l6_steady.am_try(self, ctx, effective_num_reqs_padded)
            if attempt is not None and attempt[0] == "fast":
                host_phases.sub("am_steady")
                return attempt[1], None
        if ctx.staged_block_tables is None:
            # One batched H2D for every group's block table (zero-filled for
            # dummy runs); see `stage_block_table_uploads`.
            stage_block_table_uploads(self, ctx, effective_num_reqs_padded)
        host_phases.sub("am_stage_bt")

        if (
            envs.VLLM_TPU_FAST_METADATA_BUILD
            and ctx.staged_block_tables is not None
            and ctx.position_ids_override is None
        ):
            fast = self._build_attention_metadata_staged(ctx)
            _count_fast_metadata(self, fast is not None)
            if fast is not None:
                if steady:
                    _l6_steady.am_record(
                        self, ctx, effective_num_reqs_padded, fast, attempt
                    )
                return fast, None
        elif envs.VLLM_TPU_FAST_METADATA_BUILD:
            _count_fast_metadata(self, False)
        if steady:
            _l6_steady.am_record(self, ctx, effective_num_reqs_padded, None, attempt)
        common = SimpleNamespace(num_reqs=effective_num_reqs_padded)
        per_layer_attn_metadata: dict[str, AttentionMetadata] = {}
        for group_list in self.attn_groups:
            for group in group_list:
                builder = cast(AttentionMetadataBuilder, group.metadata_builders[0])
                built = builder.build(
                    common_prefix_len=0,
                    common_attn_metadata=common,
                )
                if host_phases.slow_enabled():
                    host_phases.sub("am_" + type(builder).__name__)
                for layer_name in group.layer_names:
                    per_layer_attn_metadata[layer_name] = built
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
            logger.info(
                "FAST_METADATA_BUILD: inline metadata walk over %d groups (%d mamba)",
                len(groups),
                sum(1 for _, is_mamba, _ in groups if is_mamba),
            )
        staged = ctx.staged_block_tables
        compact = ctx.mamba_state_indices
        unified = compact is None and self._unified_kv_layout
        products = ctx.staged_mamba_products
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
        for gid, is_mamba, layer_names in plan[1]:
            if is_mamba:
                ckpt = None
                if compact is not None:
                    state = compact
                elif unified:
                    state, ckpt = products[gid]
                else:
                    state = None
                if unified and ctx.unified_mamba_state_indices is not None:
                    ctx.unified_mamba_state_indices.append(state)
                built = AttentionMetadata(
                    block_tables=staged[gid],
                    mamba_state_indices=state,
                    mamba_slot_read_offsets=ctx.mamba_slot_read_offsets,
                    mamba_ckpt_indices=ckpt,
                    mamba_request_distribution=ctx.mamba_request_distribution,
                    **shared,
                )
            else:
                built = AttentionMetadata(block_tables=staged[gid], **shared)
            for layer_name in layer_names:
                per_layer[layer_name] = built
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
        self,
        start_index: int,
        num_reqs: int,
        target_num_reqs: int,
        reuse_slot: str | None = None,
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
        # A scheduling gap does not release the request's recurrent state.
        # Preemption/resume invalidation is handled by _update_states.
        live_req_ids = self.requests.keys()
        for req_id in list(self._mamba_slot_by_req_id.keys()):
            if req_id not in live_req_ids:
                self._free_mamba_slots.append(self._mamba_slot_by_req_id.pop(req_id))
                self._mamba_offset_seeded.discard(req_id)

        indices = self.mamba_state_indices_cpu[:target_num_reqs]
        indices.fill_(0)
        req_ids = self.input_batch.req_ids
        num_live = max(0, min(num_reqs, len(req_ids) - start_index))
        if _l6_ab.ACTIVE and _l6_ptrims.on(self):
            # q38 L6 lever ptrims: the same slots, one numpy write.
            _l6_ptrims.mamba_slots(self, indices, start_index, num_live)
        else:
            for i in range(num_live):
                req_id = req_ids[start_index + i]
                assert req_id is not None
                slot = self._mamba_slot_by_req_id.get(req_id)
                if slot is None:
                    # The scheduler bounds running requests by max_num_reqs;
                    # preempted owners release their slots in _update_states.
                    slot = self._free_mamba_slots.pop()
                    self._mamba_slot_by_req_id[req_id] = slot
                indices[i] = slot
        if reuse_slot is not None:
            # q38 L6 lever carry: reuse the previous upload while unchanged.
            return _decode_carry.reuse_upload(self, reuse_slot, indices, "mamba")
        _l6_fskip.S.n += 1  # q38 L6 fskip: an H2D upload (runner/l6_fskip.py)
        return indices.to(self.device, non_blocking=True)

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
            return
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
        _d1n_ab.note("steps")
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
        try:
            cp_world_size = get_pcp_group().world_size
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
        for i in range(num_reqs):
            row = start_index + i
            req_id = req_ids[row]
            assert req_id is not None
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
                if end_position // col_stride != (end_position - drafts) // col_stride:
                    if sampled_cpu is None:
                        # q38 L6-INSTR PR-0 (HOSTSUBS / HOSTSLOW; no-ops when off):
                        # ~pi_seed_sync is exactly the blocking copy wait.
                        host_phases.sub("pi_collect")
                        sampled_cpu = previous.wait_for_copy()
                        host_phases.sub("pi_seed_sync")
                        _d1n_ab.note("syncs")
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
        host_phases.sub("pi_collect")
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
        window = self._mamba_ckpt_window
        spec_seed = self.mamba_slot_read_offsets is not None and window > 1

        # Keyed by the set of raw buffers a group lives on; groups sharing
        # the same buffers are seeded by one program.
        per_raw: dict[
            tuple[int, ...], tuple[list[torch.Tensor], list[int], list[int]]
        ] = {}
        # Speculative crossings of every group on the same buffers, as
        # `_spec_seed_rows` rows: one upload and one program per buffer set
        # (per-group eager selection cost ~10 programs per group, c32 g05).
        per_raw_spec: dict[tuple[int, ...], tuple[list[torch.Tensor], list[list[int]]]] = {}
        # Manager-level (src, dst) block pairs across mamba groups: without
        # spec decoding the per-block read offsets just follow the state to
        # the request's new state block.
        offset_pairs: list[tuple[int, int]] = []
        spec_dsts: list[int] = []
        for gid, raws in self._mamba_copy_plan:
            bt = self.input_batch.block_table[gid].get_cpu_tensor()
            row_width = bt.shape[1]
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
                    spec_rows.append([src, int(new_owner), 1, dst, *row_ckpts])
            if not pairs:
                continue
            if spec_seed:
                spec_dsts.extend(d for _, d in pairs)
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

        if _d1n_ab.arm_on("gdncopy", envs.VLLM_TPU_GDN_SEED_COPY_PACKED):
            self._apply_gdn_seed_copies_packed(
                spec_seed, spec_dsts, offset_pairs, per_raw_spec, per_raw, window
            )
            return
        if spec_seed and spec_dsts:
            # The seeded checkpoint is checkpoint 0 of the new group.
            dst_t = torch.tensor(self._pad_to_bucket(spec_dsts), dtype=torch.long).to(
                self.device, non_blocking=True
            )
            _l6_fskip.S.n += 1  # q38 L6 fskip
            assert self.mamba_slot_read_offsets is not None
            _rollback_offsets_seed(self.mamba_slot_read_offsets, dst_t)
        elif self.mamba_slot_read_offsets is not None and offset_pairs:
            # Migrate the read offsets with the state: gather at the old
            # blocks, scatter at the new ones (both device-side, before the
            # forward that reads the buffer). Padding with (0, 0) null-block
            # self-copies keeps the shapes on the seed-copy bucket ladder.
            offset_pairs = self._pad_to_bucket(offset_pairs, pad=(0, 0))
            src_t = torch.tensor([s for s, _ in offset_pairs], dtype=torch.long).to(
                self.device, non_blocking=True
            )
            _l6_fskip.S.n += 1  # q38 L6 fskip
            dst_t = torch.tensor([d for _, d in offset_pairs], dtype=torch.long).to(
                self.device, non_blocking=True
            )
            _rollback_offsets_migrate(self.mamba_slot_read_offsets, src_t, dst_t)

        for raws, rows in per_raw_spec.values():
            src_t, dst_t = self._spec_seed_copies(rows, window)
            self._pending_mamba_state_copies.append((raws, src_t, dst_t))

        for raws, srcs, dsts in per_raw.values():
            src_t = torch.tensor(self._pad_to_bucket(srcs), dtype=torch.int32).to(
                self.device, non_blocking=True
            )
            _l6_fskip.S.n += 1  # q38 L6 fskip
            dst_t = torch.tensor(self._pad_to_bucket(dsts), dtype=torch.int32).to(
                self.device, non_blocking=True
            )
            self._pending_mamba_state_copies.append((raws, src_t, dst_t))

    def _gdn_seed_uploads(
        self, spec_seed, spec_dsts, offset_pairs, per_raw_spec, per_raw, window
    ) -> list:
        """q38 D1-norm L-GDNCOPY: the host index arrays the per-tensor path below
        uploads, with the same values, dtypes and shapes, keyed by their consumer."""
        ups = []
        if spec_seed and spec_dsts:
            ups.append(
                ("seed_dst", torch.tensor(self._pad_to_bucket(spec_dsts), dtype=torch.long))
            )
        elif self.mamba_slot_read_offsets is not None and offset_pairs:
            pairs = self._pad_to_bucket(offset_pairs, pad=(0, 0))
            ups.append(("mig_src", torch.tensor([s for s, _ in pairs], dtype=torch.long)))
            ups.append(("mig_dst", torch.tensor([d for _, d in pairs], dtype=torch.long)))
        for i, (_raws, rows) in enumerate(per_raw_spec.values()):
            rows = self._pad_to_bucket(rows, pad=[0, 1, 0, 0] + [0] * window)
            ups.append((("spec", i), torch.tensor(rows, dtype=torch.long)))
        for i, (_raws, srcs, dsts) in enumerate(per_raw.values()):
            ups.append(
                (("raw_src", i), torch.tensor(self._pad_to_bucket(srcs), dtype=torch.int32))
            )
            ups.append(
                (("raw_dst", i), torch.tensor(self._pad_to_bucket(dsts), dtype=torch.int32))
            )
        return ups

    def _gdn_packed_upload(self, ups: list) -> dict:
        """One H2D per dtype: concatenate the flattened arrays, upload once, and
        return a device view per array with its original shape."""
        by_dtype: dict = {}
        for key, t in ups:
            by_dtype.setdefault(t.dtype, []).append((key, t))
        out = {}
        for items in by_dtype.values():
            flat = torch.cat([t.reshape(-1) for _, t in items])
            dev = flat.to(self.device, non_blocking=True)
            _l6_fskip.S.n += 1  # q38 L6 fskip
            off = 0
            for key, t in items:
                n = t.numel()
                out[key] = dev[off : off + n].view(t.shape)
                off += n
        self._gdn_packed_uploads = getattr(self, "_gdn_packed_uploads", 0) + len(by_dtype)
        return out

    def _apply_gdn_seed_copies_packed(
        self, spec_seed, spec_dsts, offset_pairs, per_raw_spec, per_raw, window
    ) -> None:
        """q38 D1-norm L-GDNCOPY (VLLM_TPU_GDN_SEED_COPY_PACKED): the per-tensor
        path's device work with the index tensors uploaded once per dtype. Every
        consumer gets the same values in the same shapes, so the read-offset
        seed / migrate programs, the spec seed-row program and the state copies
        are unchanged; only the number of uploads drops."""
        ups = self._gdn_seed_uploads(
            spec_seed, spec_dsts, offset_pairs, per_raw_spec, per_raw, window
        )
        dev = self._gdn_packed_upload(ups)
        check = envs.VLLM_TPU_GDN_SEED_COPY_PACKED_CHECK
        if check and getattr(self, "_gdn_packed_checked", 0) < check:
            self._gdn_packed_checked = getattr(self, "_gdn_packed_checked", 0) + 1
            for key, t in ups:
                got = dev[key].cpu()
                if got.dtype != t.dtype or got.shape != t.shape or not torch.equal(got, t):
                    raise RuntimeError(
                        f"q38 L-GDNCOPY CHECK mismatch at {key}: packed {got.tolist()} "
                        f"!= per-tensor {t.tolist()}"
                    )
        if "seed_dst" in dev:
            assert self.mamba_slot_read_offsets is not None
            _rollback_offsets_seed(self.mamba_slot_read_offsets, dev["seed_dst"])
        elif "mig_src" in dev:
            _rollback_offsets_migrate(
                self.mamba_slot_read_offsets, dev["mig_src"], dev["mig_dst"]
            )
        for i, (raws, _rows) in enumerate(per_raw_spec.values()):
            packed = dev[("spec", i)]
            fn = (
                _spec_seed_rows_compiled
                if packed.device.type == "tpu"
                else _spec_seed_rows_impl
            )
            src_t, dst_t = fn(self.mamba_slot_read_offsets, packed, self._pool_block_split)
            self._pending_mamba_state_copies.append((raws, src_t, dst_t))
        for i, (raws, _srcs, _dsts) in enumerate(per_raw.values()):
            self._pending_mamba_state_copies.append(
                (raws, dev[("raw_src", i)], dev[("raw_dst", i)])
            )
        _d1n_ab.note("vectorized")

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
        packed = torch.tensor(rows, dtype=torch.long).to(self.device, non_blocking=True)
        _l6_fskip.S.n += 1  # q38 L6 fskip
        fn = (
            _spec_seed_rows_compiled
            if packed.device.type == "tpu"
            else _spec_seed_rows_impl
        )
        return fn(offsets, packed, self._pool_block_split)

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
            mgr_src_t = torch.tensor([s for s, _ in mgr_pairs], dtype=torch.long).to(
                self.device, non_blocking=True
            )
            mgr_dst_t = torch.tensor([d for _, d in mgr_pairs], dtype=torch.long).to(
                self.device, non_blocking=True
            )
            _l6_fskip.S.n += 1  # q38 L6 fskip
            _rollback_offsets_migrate(read_offsets, mgr_src_t, mgr_dst_t)

        split = self._pool_block_split
        pairs = [
            (block_copy.src_block_id * split + j, block_copy.dst_block_id * split + j)
            for block_copy in copies
            for j in range(split)
        ]
        pairs = self._pad_to_bucket(pairs, pad=(0, 0))
        src_t = torch.tensor([src for src, _ in pairs], dtype=torch.int32).to(
            self.device, non_blocking=True
        )
        dst_t = torch.tensor([dst for _, dst in pairs], dtype=torch.int32).to(
            self.device, non_blocking=True
        )
        _l6_fskip.S.n += 1  # q38 L6 fskip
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
            src_t = torch.tensor([s for s, _ in pairs], dtype=torch.int32).to(
                self.device, non_blocking=True
            )
            dst_t = torch.tensor([d for _, d in pairs], dtype=torch.int32).to(
                self.device, non_blocking=True
            )
            _l6_fskip.S.n += 1  # q38 L6 fskip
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

    def _dstash_create(self) -> "_draft_stash.DraftStash | None":
        """q38 L1-DSTASH: the runner's draft stash (runner/draft_stash.py), or None
        (logged once) where it cannot apply: no async speculative decoding,
        prefill context parallelism, or a multi-stage pipeline."""
        why = None
        if not (self.scheduler_config.async_scheduling and self.speculative_config):
            why = "needs async scheduling with speculative decoding"
        elif self.__dict__.get("_pcp_enabled", False):
            why = "prefill context parallelism (request-major MTP inputs) is not covered"
        elif not (
            self.__dict__.get("_pp_is_first", True)
            and self.__dict__.get("_pp_is_last", True)
        ):
            why = "a multi-stage pipeline is not covered"
        if why is not None:
            self._dstash_refused = why
            logger.warning("q38 DSTASH refused: %s; the stash stays off", why)
            return None
        k = int(self.speculative_config.num_speculative_tokens)
        st = _draft_stash.DraftStash(k, int(envs.VLLM_TPU_DECODE_TRIM_LOG))
        self._dstash = st
        logger.info(
            "q38 DSTASH on: k %d, source stride %d, warmed source %s, window %d steps",
            k,
            st.stride,
            bool(envs.VLLM_TPU_WARMED_SUBSTITUTE_SOURCE),
            st.log_every,
        )
        return st

    def _dstash_apply(
        self,
        scheduler_output: "SchedulerOutput",
        start_index: int,
        num_reqs: int,
        num_scheduled_tokens_per_req: np.ndarray,
    ) -> None:
        """q38 L1-DSTASH: fill re-entering requests' input slots of this chunk
        from their stashed [bonus, draft_1..K] rows, before any other
        substitution, with the warmed `_substitute_placeholder_token` program."""
        st = self._dstash
        if not st.entries:
            return
        pre = self._pre_async_results
        groups = st.plan(
            self.input_batch.req_ids,
            start_index,
            num_reqs,
            num_scheduled_tokens_per_req,
            pre.req_id_to_index_copy if pre is not None else None,
            self._last_sequence_layout_plan,
            bool(getattr(scheduler_output, "has_structured_output_requests", False)),
        )
        if not groups:
            return
        input_ids = self.input_ids
        length = int(input_ids.shape[0])
        warmed = bool(envs.VLLM_TPU_WARMED_SUBSTITUTE_SOURCE)
        for src, cur, src_idx in groups:
            cur_np, src_np = _draft_stash.padded_indices(cur, src_idx, length)
            _l6_fskip.S.n += 1  # q38 L6 fskip: the cur index upload below (S3A-ENG FSKIP 2-mark)
            _l6_fskip.S.n += 1  # q38 L6 fskip: the src index upload below (S3A-ENG FSKIP 2-mark)
            # Called exactly as _apply_async_token_substitution calls it.
            input_ids = _substitute_placeholder_token(
                input_ids,
                torch.from_numpy(cur_np).to(self.device, non_blocking=True),
                torch.from_numpy(src_np).to(self.device, non_blocking=True),
                self._warmed_next_tokens(src) if warmed else src,
            )
        self.input_ids = input_ids
        self._dstash_chunk = start_index

    def _prepare_async_token_substitution_indices(
        self, start_index: int, num_reqs: int, num_scheduled_tokens_per_req: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._pre_async_results is None:
            return np.array([], dtype=np.int32), np.array([], dtype=np.int32)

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
                next_tpu = self._pre_async_results.next_tokens_tpu.flatten().to(
                    input_ids.dtype
                )
                if len(next_tpu) >= len(input_ids):
                    return next_tpu[: len(input_ids)]

            # Fast path 2: Cache persistent device indices to eliminate per-step
            # H2D uploads
            # Avoids Eager XLA overhead by relying on the compiled kernel + cached
            # index tensors
            subst_key = (
                len(input_ids),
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

                cur_input_indices = torch.from_numpy(
                    padded_token_in_tpu_cur_input_indices
                ).to(self.device, non_blocking=True)
                pre_next_tokens_indices = torch.from_numpy(
                    padded_token_in_tpu_pre_next_tokens_indices
                ).to(self.device, non_blocking=True)
                _l6_fskip.S.n += 1  # q38 L6 fskip
                self._cached_subst_key = subst_key
                self._cached_cur_input_indices = cur_input_indices
                self._cached_pre_next_tokens_indices = pre_next_tokens_indices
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

            cur_input_indices = torch.from_numpy(
                padded_token_in_tpu_cur_input_indices
            ).to(self.device, non_blocking=True)
            pre_next_tokens_indices = torch.from_numpy(
                padded_token_in_tpu_pre_next_tokens_indices
            ).to(self.device, non_blocking=True)
            _l6_fskip.S.n += 1  # q38 L6 fskip

        return _substitute_placeholder_token(
            input_ids,
            cur_input_indices,
            pre_next_tokens_indices,
            self._warmed_next_tokens(self._pre_async_results.next_tokens_tpu)
            if envs.VLLM_TPU_WARMED_SUBSTITUTE_SOURCE
            else self._pre_async_results.next_tokens_tpu,
        )

    def _substitute_next_lens(self) -> list[int]:
        """next_tokens lengths `_precompile_substitute_placeholder_token` warms."""
        next_lens = list(self.num_reqs_paddings)
        if self._is_async_drafter:
            assert self.speculative_config is not None
            next_lens.append(
                self.max_num_reqs * (1 + self.speculative_config.num_speculative_tokens)
            )
        return sorted(set(next_lens))

    def _postfwd_subst_indices(
        self, input_len: int, cur_np: np.ndarray, pre_np: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """VLLM_TPU_POSTFWD_FUSED: the padded device substitution indices,
        built as `_apply_async_token_substitution` builds them (real slots,
        then every other slot with a -1 source), cached by value."""
        key = (input_len, cur_np.tobytes(), pre_np.tobytes())
        cached = self.__dict__.get("_postfwd_subst_cache")
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        missing = np.ones(input_len, dtype=bool)
        missing[cur_np] = False
        cur = np.concatenate((cur_np, np.flatnonzero(missing).astype(np.int32)))
        pre = np.pad(pre_np, (0, input_len - len(pre_np)), mode="constant", constant_values=-1)
        cur_dev = torch.from_numpy(cur).to(self.device, non_blocking=True)
        pre_dev = torch.from_numpy(pre).to(self.device, non_blocking=True)
        _l6_fskip.S.n += 1  # q38 L6 fskip
        self._postfwd_subst_cache = (key, cur_dev, pre_dev)
        return cur_dev, pre_dev

    def _postfwd_fused_prepare(
        self,
        seq_lens: torch.Tensor,
        pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        start_index: int,
        num_reqs: int,
        num_scheduled_tokens_per_req: np.ndarray,
        spec_decode_metadata: Any,
        l6: Any = None,
        adc: Any = None,
    ) -> torch.Tensor:
        """VLLM_TPU_POSTFWD_FUSED: run the deferred rejected-draft subtraction,
        and with it this chunk's placeholder substitution and draft-token
        extraction, as one program (`_postfwd_subst_fused`); park the
        substituted input_ids and drafts for execute_model. Falls back to the
        separate subtraction (and leaves substitution / extraction to
        execute_model) when the chunk has no substitution or drafts, or when
        serving would compile a shape the warmup did not. Returns seq_lens and
        sets self.position_ids, as the separate path.

        `l6` (q38 L6 lever carry, runner/decode_carry.py): this chunk's carry
        context; the carry program runs instead on a carried chunk.
        `adc` (q38 L6 lever adcarry, runner/adapt_carry.py): this chunk's merge
        context; the merged program (this one plus the model adapter's input
        program) runs instead when its shape is warm."""
        if l6 is not None:
            return _decode_carry.fused_prepare(
                self,
                seq_lens,
                pending,
                start_index,
                num_reqs,
                num_scheduled_tokens_per_req,
                spec_decode_metadata,
                l6,
                adc,
            )
        num_rejected, seq_idx, pos_idx = pending
        pre = self._pre_async_results
        cur_np, pre_np = self._prepare_async_token_substitution_indices(
            start_index, num_reqs, num_scheduled_tokens_per_req
        )
        host_phases.sub("pp_subst_idx")
        args = None
        key = None
        if (
            spec_decode_metadata is not None
            and len(cur_np) > 0
            and pre is not None
            and pre.next_tokens_tpu is not None
            and pre.next_tokens_tpu.dim() == 1
        ):
            cur_dev, pre_dev = self._postfwd_subst_indices(
                int(self.input_ids.shape[0]), cur_np, pre_np
            )
            args = (
                seq_lens,
                self.position_ids,
                num_rejected,
                seq_idx,
                pos_idx,
                self.input_ids,
                cur_dev,
                pre_dev,
                pre.next_tokens_tpu,
                spec_decode_metadata.final_logits_indices,
                spec_decode_metadata.target_logits_indices,
            )
            key = tuple((tuple(a.shape), a.dtype) for a in args)
            warm = self.__dict__.setdefault("_postfwd_warm_keys", set())
            if key not in warm and getattr(self, "warmup_done", False):
                args = None  # serving: never compile a new shape here
        host_phases.sub("pp_key")
        stats = self.__dict__.setdefault("_postfwd_stats", [0, 0])
        if args is None:
            stats[1] += 1
            note = getattr(self, "_eager_shape_note", None)
            if note is not None:
                note(
                    "postfwd_separate",
                    key
                    if key is not None
                    else (tuple(num_rejected.shape), tuple(seq_lens.shape)),
                )
            from vllm_torchtpu.runner.tpu_runner_async_output import (
                subtract_num_rejected_tokens,
            )

            seq_lens, self.position_ids = subtract_num_rejected_tokens(
                seq_lens, self.position_ids, num_rejected, seq_idx, pos_idx
            )
        else:
            out = (
                _adapt_carry.run_merged(self, adc, "postfwd", args, key)
                if adc is not None
                else None
            )
            if out is None:
                out = _postfwd_subst_fused(*args)
            seq_lens, self.position_ids, input_ids, draft_token_ids = out
            # Warm (and count) only once the call returned: a warmup compile
            # that raises leaves the shape unwarmed, so serving takes the
            # separate calls for it instead of retrying the compile on the
            # step path.
            warm.add(key)
            stats[0] += 1
            self._postfwd_fused_out = (start_index, input_ids, draft_token_ids)
        host_phases.sub("pp_fused")
        n = stats[0] + stats[1]
        if n == 1 or n % 5000 == 0:
            logger.info(
                "q38 POSTFWD_FUSED: %d fused, %d separate (chunks with a "
                "deferred subtraction); %d warmed shapes",
                stats[0],
                stats[1],
                len(self.__dict__.get("_postfwd_warm_keys", ())),
            )
        return seq_lens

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
        # q38 L1-DSTASH (VLLM_TPU_DECODE_TRIM_DRAFT_STASH + VLLM_TPU_DECODE_TRIM):
        # stash the source rows of requests held back this step, before the
        # base update drops them from the persistent batch.
        # q38 S3A-ENG T4 (VLLM_TPU_DSTASH_STATE_LOG, host-only, compile-ignored): one state line per rank at its first
        # _update_states, on every rank (logger.info, never info_once). enabled is the gate the hook below evaluates
        # at this first call (no stash yet, not refused), i.e. draft_stash.enabled() = DRAFT_STASH and trim_on().
        if "_q38_dst_state_seen" not in self.__dict__:
            self._q38_dst_state_seen = True
            if envs.VLLM_TPU_DSTASH_STATE_LOG:
                logger.info(
                    "q38 DSTASH state rank=%d: enabled=%d draft_stash=%d decode_trim=%s",
                    int(self.__dict__.get("_profiler_rank", -1)), int(_draft_stash.enabled()),
                    int(bool(envs.VLLM_TPU_DECODE_TRIM_DRAFT_STASH)), "set" if _draft_stash.trim_on() else "unset",
                )
        dstash = self.__dict__.get("_dstash")
        if (
            dstash is None
            and "_dstash_refused" not in self.__dict__
            and _draft_stash.enabled()
        ):
            dstash = self._dstash_create()
        if dstash is not None:
            dstash.capture(
                self._pre_async_results,
                scheduler_output,
                invalidated_req_ids,
                self.requests,
                self.input_batch.req_id_to_index,
            )
        # q38 L1-DSTASH end
        # Disable vLLM's native GPU async spec-decode num_computed_tokens
        # correction. The TPU runner does its own async rejection correction,
        # so letting the base also correct would double-count.
        for req_state in self.requests.values():
            req_state.prev_num_draft_len = 0
        self._install_spec_token_room_guard()
        if host_phases.slow_enabled():
            host_phases.sub("us_inval")
            self._note_admissions(scheduler_output)
        self._prepare_prompt_tails(scheduler_output)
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
        result = super()._update_states(base_output)
        host_phases.sub("us_base")
        if _q38mm_tokhash._ON:  # q38mm DM: worker-side prompt-id identity log (default off)
            _q38mm_tokhash.log_new_requests(self.input_batch, scheduler_output)
        # Copy after the base zeroes new blocks (the CoW dst is one of them).
        if use_page_local_copy:
            self._apply_kv_cache_block_copies(copies)
        elif use_dense_copy:
            self._apply_dense_kv_cache_block_copies(copies)
        host_phases.sub("us_copies")
        return result

    def _prepare_prompt_tails(self, scheduler_output: "SchedulerOutput") -> None:
        """q38 ADM-P (VLLM_TPU_PD_PROMPT_TAIL): accept prompts shipped as a
        PromptTail, and make sure no request is (re)added that would read a
        prompt position below its tail.

        New requests: refuse a PromptTail when this worker's flag is off, and
        re-check the engine core's trim conditions (check_admissible). Cached
        requests re-entering the persistent batch (resumed after preemption,
        or unscheduled last step) keep the PromptTail of their first
        admission; one that now needs earlier positions gets its full prompt
        back from the scheduler's all_token_ids, which vLLM ships for every
        request not scheduled in the previous step, or the step fails.
        """
        tail_on = envs.VLLM_TPU_PD_PROMPT_TAIL > 0
        spec_method = (
            self.speculative_config.method if self.speculative_config else None
        )
        for new_req in scheduler_output.scheduled_new_reqs:
            if isinstance(new_req.prompt_token_ids, PromptTail):
                if not tail_on:
                    raise PromptTailError(
                        f"request {new_req.req_id} arrived with a "
                        f"{new_req.prompt_token_ids!r} but this worker's "
                        "VLLM_TPU_PD_PROMPT_TAIL is 0"
                    )
                check_admissible(new_req, new_req.num_computed_tokens, spec_method)
                if WorkerTailStats.record(new_req.prompt_token_ids):
                    logger.info(
                        "PD prompt tail (worker): accepted %d tails, %d prompt "
                        "tokens not received (latest %r)",
                        WorkerTailStats.accepted,
                        WorkerTailStats.tokens_not_received,
                        new_req.prompt_token_ids,
                    )
        if not tail_on:
            return
        cached = scheduler_output.scheduled_cached_reqs
        in_batch = self.input_batch.req_id_to_index
        all_token_ids = getattr(cached, "all_token_ids", None) or {}
        for i, req_id in enumerate(cached.req_ids):
            state = self.requests.get(req_id)
            if state is None or not isinstance(state.prompt_token_ids, PromptTail):
                continue
            tail = state.prompt_token_ids
            if req_id in in_batch and req_id not in cached.resumed_req_ids:
                continue
            if cached.num_computed_tokens[i] - tail.start >= MIN_TOKENS_BELOW_COMPUTED:
                continue
            full = all_token_ids.get(req_id)
            if full is None or len(full) < tail.length:
                raise PromptTailError(
                    f"request {req_id} re-enters the batch at num_computed_tokens "
                    f"{cached.num_computed_tokens[i]}, below its {tail!r}, and the "
                    "scheduler did not ship its token ids"
                )
            state.prompt_token_ids = list(full[: tail.length])
        self._install_prompt_tail_add_request()

    def _install_prompt_tail_add_request(self) -> None:
        """Wrap the live InputBatch.add_request: a PromptTail is copied as a
        zero-strided full-length stand-in (O(length) memset, no Python loop)
        and then its tail is written at [start, length). The logits-processor
        record keeps the PromptTail, so a prompt reader there fails loudly."""
        batch = self.input_batch
        if getattr(batch, "_q38_prompt_tail_wrapped", False):
            return
        orig = batch.add_request

        def tail_add_request(request, *args, **kwargs):
            tail = getattr(request, "prompt_token_ids", None)
            if not isinstance(tail, PromptTail):
                return orig(request, *args, **kwargs)
            request.prompt_token_ids = tail.zeros()
            try:
                index = orig(request, *args, **kwargs)
            finally:
                request.prompt_token_ids = tail
            batch.token_ids_cpu[index, tail.start : tail.length] = tail.tail
            builder = getattr(batch, "batch_update_builder", None)
            added = getattr(builder, "added", None)
            if added and len(added[-1]) == 4 and added[-1][0] == index:
                row, params, _prompt, output = added[-1]
                added[-1] = (row, params, tail, output)
            return index

        batch.add_request = tail_add_request
        batch._q38_prompt_tail_wrapped = True

    def _note_admissions(self, scheduler_output: "SchedulerOutput") -> None:
        """Slow-step dump context (host_phases.note): the batch, the requests
        admitted this step with their prompt and computed lengths, and the
        cumulative host time of InputBatch.add_request (timed by a wrapper
        installed on the current input batch)."""
        batch = self.input_batch
        if not getattr(batch, "_q38_add_request_timed", False):
            orig = batch.add_request

            def timed_add_request(*args, **kwargs):
                t0 = time.perf_counter_ns()
                try:
                    return orig(*args, **kwargs)
                finally:
                    host_phases.charge("add_request", time.perf_counter_ns() - t0)

            batch.add_request = timed_add_request
            batch._q38_add_request_timed = True
        new = scheduler_output.scheduled_new_reqs
        host_phases.note(
            f"reqs={batch.num_reqs} sched={scheduler_output.total_num_scheduled_tokens}"
            f" new={len(new)} resumed="
            f"{len(scheduler_output.scheduled_cached_reqs.resumed_req_ids)}"
        )
        for r in new:
            prompt = r.prompt_token_ids
            host_phases.note(
                f"admit:prompt={len(prompt) if prompt is not None else -1}"
                f":computed={r.num_computed_tokens}"
                f":blocks={sum(len(g) for g in r.block_ids)}"
                f":tail={prompt.start if isinstance(prompt, PromptTail) else '-'}"
            )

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
        # q38 L6 P-METER (log-only): ~mpr_wait is exactly the blocking copy wait, so
        # dp_entry (where this runs with a KV connector) splits into wait and work;
        # the P-METER ring stamps the wait's start and return.
        # q38 L1-V6 composition: K1FUSE's HOSTSUBS bracket (VFY-ONE on) opens before
        # P-METER's and closes after it, so ~mpr_wait stays exactly the wait.
        if self.__dict__.get("_vfy") is not None:
            host_phases.sub("k1_mp_head")  # q38 L4 T1-K1FUSE: HOSTSUBS bracket of the sampled-token D2H wait
        host_phases.sub("mpr_pre")
        _l6_pmeter.wait_begin()
        pre_next_tokens_cpu = self._pre_async_results.wait_for_copy()
        _l6_pmeter.wait_end()
        host_phases.sub("mpr_wait")
        if self.__dict__.get("_vfy") is not None:
            host_phases.sub("k1_nt_wait")
        assert pre_next_tokens_cpu is not None

        pre_next_tokens_cpu = pre_next_tokens_cpu[: len(pre_req_ids)]
        max_gen_len = pre_next_tokens_cpu.shape[-1]

        pre_copy_state = getattr(self._pre_async_results, "copy_state", None)
        if (
            isinstance(pre_copy_state, AsyncTPUCopyState)
            and pre_copy_state.l6_lists
            and pre_next_tokens_cpu.dim() == 2
        ):
            # q38 L6-H2 TOKEN-LISTS-ONCE (lever toklists): the copy's Python rows, converted
            # once and shared with get_output on the output thread (IX a46d91d20, J. Dotzel).
            valid_sampled_token_ids = l6_main_rows(
                pre_copy_state, len(pre_req_ids), max_gen_len, pre_next_tokens_cpu
            )
        elif max_gen_len == 1:
            valid_sampled_token_ids = pre_next_tokens_cpu.tolist()
        else:
            valid_mask = pre_next_tokens_cpu != INVALID_TOKEN_ID
            gen_lens = valid_mask.sum(dim=1).tolist()
            valid_sampled_token_ids = [
                seq.tolist() for seq in pre_next_tokens_cpu[valid_mask].split(gen_lens)
            ]

        for i in pre_discard_sampled_tokens_req_indices:
            valid_sampled_token_ids[i].clear()

        dstash = self.__dict__.get("_dstash")  # q38 L1-DSTASH counters
        if dstash is not None and dstash.pending_accept:
            dstash.note_committed(pre_request_seq_lens, valid_sampled_token_ids)

        # q38 L6 end-token canary (log-only): rank 0 counts the step's end-token emissions (core/l6_eos_canary.py).
        if _l6_eos.ON:
            _l6_eos.count(valid_sampled_token_ids)

        # q38 L6 lever carry: the per-request rejected count, for the next
        # step's host check (runner/decode_carry.py).
        carry_rej: dict[str, int] | None = {} if _decode_carry.on() else None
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
            if carry_rej is not None:
                carry_rej[req_id] = n_placeholder - len(sampled_ids)
            # At most (1 bonus + num_draft) tokens can commit this step, so the
            # optimistic placeholder count must cover the real sampled count.
            # num_sampled_tokens <= pre_num_placeholder_tokens guard.
            assert len(sampled_ids) <= n_placeholder, (
                f"req {req_id}: sampled {len(sampled_ids)} tokens > "
                f"{n_placeholder} optimistic placeholders -- output_token_ids "
                "rollback would drop the wrong elements"
            )
            del req_state.output_token_ids[-n_placeholder:]
            req_state.output_token_ids.extend(sampled_ids)

            if req_id not in self.input_batch.req_id_to_index:
                continue

            req_idx = self.input_batch.req_id_to_index[req_id]

            # num_tokens_no_spec was advanced to (start_tok_idx + n_placeholder)
            # optimistically; roll back the over-count (= num_rejected) so it
            # reflects the real committed length (start_idx + len(sampled_ids)).
            end_idx = self.input_batch.num_tokens_no_spec[req_idx]
            start_idx = end_idx - n_placeholder
            end_tok_idx = start_idx + len(sampled_ids)
            self.input_batch.num_tokens_no_spec[req_idx] = end_tok_idx

            target_slice = slice(start_idx, end_tok_idx)
            # The committed tokens must fit within token_ids_cpu
            # ([num_reqs, max_model_len]); writing past the end is a sizing bug.
            assert end_tok_idx <= self.input_batch.token_ids_cpu.shape[1], (
                f"req {req_id}: write end {end_tok_idx} exceeds max_model_len "
                f"{self.input_batch.token_ids_cpu.shape[1]}"
            )
            self.input_batch.token_ids_cpu[req_idx, target_slice] = sampled_ids
        if carry_rej is not None:
            _decode_carry.record_rejected(self, self._pre_async_results, carry_rej)
        host_phases.sub("mpr_post")

    def _update_placeholder(
        self,
        discard_sampled_tokens_req_indices,
        request_seq_lens,
        next_token_indices: dict[int, int],
        num_draft_per_req: dict[int, int] | None = None,
    ):
        placeholder_req_id_to_index: dict[str, int] = {}
        discard_set = set(discard_sampled_tokens_req_indices)
        for req_idx, req_state, _seq_len, req_id in request_seq_lens:
            if req_idx in discard_set:
                continue

            actual_idx = self.input_batch.req_id_to_index[req_id]
            assert actual_idx == req_idx, (req_id, actual_idx, req_idx)

            # Async spec: optimistically advance by 1 (bonus) + num_draft;
            # the over-count is rolled back in _modify_prev_results once true
            # draft acceptance is sampled from the device.
            n_draft = num_draft_per_req.get(req_idx, 0) if num_draft_per_req else 0
            n_new = 1 + n_draft
            start_tok_idx = self.input_batch.num_tokens_no_spec[actual_idx]
            end_idx = start_tok_idx + n_new
            self.input_batch.num_tokens_no_spec[actual_idx] = end_idx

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
        out = []
        off = 0
        for n in num_reqs_list:
            out.append(drafts[off : off + n])
            off += n
        return out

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

        assert drafts is not None, (
            "async spec substitution requires the eagle3 drafts proposed "
            "earlier in sample_tokens"
        )
        # q38 L4 DRAFT-ASM: a folded propose already made this chunk's source and
        # rejected count (spec_decode/draft_asm.py); store them, no spec tail.
        draft_asm = getattr(getattr(self, "drafter", None), "_draft_asm", None)
        if draft_asm is not None:
            tail, drafts = draft_asm.assemble_tail(
                self, drafts, next_tokens_per_chunk, state
            )
            if tail is not None:
                return tail
        drafts_per_chunk = self._drafts_per_chunk(drafts, state.num_reqs_list)
        # Bucketed drafters keep the sampler's padded rows (an exact-count slice
        # would compile a program per request count); others keep exact rows.
        bucketed = getattr(getattr(self, "drafter", None), "bucketed_drafts", False)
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
                *self._spec_tail_rej_extra(),
            )
            if draft_asm is not None:
                draft_asm.check_tail(src, num_rejected)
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
            self._pad_rejected(torch.cat(num_rejected_chunks))
            if num_rejected_chunks
            else None
        )
        return (
            next_tokens_tpu_chunks,
            next_token_indices,
            spec_num_rejected,
            num_draft_per_req,
        )

    def _spec_tail_rej_extra(self) -> tuple[int, ...]:
        """q38 L4 EAGER-FIX E-a: `_spec_tail`'s `rej_rows` argument, passed the
        same way at serving and in `_precompile_spec_tail` (one program per
        request count either way); empty when VLLM_TPU_SPEC_TAIL_REJ_PAD is off,
        so the flag-off call and program are unchanged."""
        return (self.max_num_reqs,) if envs.VLLM_TPU_SPEC_TAIL_REJ_PAD else ()

    def _pad_rejected(self, num_rejected: torch.Tensor) -> torch.Tensor:
        """q38 L4 EAGER-FIX E-a: the rejected count of the multi-chunk path at
        max_num_reqs rows (zeros past the live requests), like the compiled
        tail's; unchanged when the flag is off or it is already that long."""
        if envs.VLLM_TPU_SPEC_TAIL_REJ_PAD and num_rejected.shape[0] < self.max_num_reqs:
            return torch.nn.functional.pad(
                num_rejected, (0, self.max_num_reqs - num_rejected.shape[0])
            )
        return num_rejected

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
        if num_rejected_chunks and envs.VLLM_TPU_SPEC_TAIL_REJ_PAD:
            # q38 L4 EAGER-FIX E-a: all zeros, at max_num_reqs rows (or more).
            spec_num_rejected = torch.zeros(
                max(padded_req_offset, self.max_num_reqs),
                dtype=torch.int32,
                device=num_rejected_chunks[0].device,
            )
        else:
            spec_num_rejected = (
                torch.cat(num_rejected_chunks) if num_rejected_chunks else None
            )
        return (
            next_tokens_tpu_chunks,
            next_token_indices,
            spec_num_rejected,
            num_draft_per_req,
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
        if envs.VLLM_TPU_POSTFWD_FUSED:
            # A fused result lives only from this call to its execute_model use.
            self.__dict__.pop("_postfwd_fused_out", None)
        assert self.reorder_batch_threshold is not None
        rpa_num_decode_reqs = (
            num_windowed_reqs if self.reorder_batch_threshold > 1 else num_decode_reqs
        )
        assert scheduler_output.total_num_scheduled_tokens > 0
        num_reqs = self.input_batch.num_reqs
        assert num_reqs > 0
        assert start_index < num_reqs
        host_phases.sub("pi_entry")
        self._wait_input_staging_fence()
        host_phases.sub("pi_fence")
        # q38 L6 lever pshort (runner/l6_prep_short.py): a carried steady step's short
        # path returns here; None runs the code below.
        if _l6_ab.ACTIVE and (short := _l6_pshort.run(self, scheduler_output, start_index, num_decode_reqs, num_windowed_reqs, rpa_num_decode_reqs)) is not None:  # noqa: E501
            return short
        # q38 L6 lever ptrims (runner/l6_ptrims.py): None (the stock code below)
        # unless the lever is on for this step.
        l6pt = _l6_ptrims.begin(self) if _l6_ab.ACTIVE else None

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

        sequence_layout_planner = _get_sequence_layout_planner_for_runner(self)
        sequence_layout_planner.reserve_host_token_capacity(
            self, int(total_num_scheduled_tokens)
        )

        if self.uses_mrope:
            self._calc_mrope_positions(scheduler_output)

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
            # token_indices = positions + req_index * max_model_len
            token_indices = (
                positions_np + req_indices * self.input_batch.token_ids_cpu.shape[1]
            )
            torch.index_select(
                self.input_batch.token_ids_cpu_tensor.flatten(),
                0,
                torch.from_numpy(token_indices),
                out=self.input_ids_cpu[:num_reqs],
            )
        elif l6pt is not None:
            # q38 L6 lever ptrims: the general path from cached index arrays.
            _l6_ptrims.tokens(
                self,
                l6pt,
                start_index,
                num_reqs,
                num_scheduled_tokens_per_req,
                int(total_num_scheduled_tokens),
            )
        else:
            # General path: mixed prefill + decode.
            # Get request indices.
            req_indices = np.repeat(
                self.arange_np[start_index : start_index + num_reqs],
                num_scheduled_tokens_per_req,
            )

            # Get batched arange.
            # E.g., [2, 5, 3] -> [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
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

            # Get token indices.
            token_indices = (
                positions_np + req_indices * self.input_batch.token_ids_cpu.shape[1]
            )

            torch.index_select(
                self.input_batch.token_ids_cpu_tensor.flatten(),
                0,
                torch.from_numpy(token_indices),
                out=self.input_ids_cpu[:total_num_scheduled_tokens],
            )

        host_phases.sub("pi_tokens")
        # Prepare the attention metadata.
        self.query_start_loc_np[0] = 0
        np.cumsum(
            num_scheduled_tokens_per_req, out=self.query_start_loc_np[1 : num_reqs + 1]
        )
        # Keep padded entries equal to the last valid location so padded
        # requests have zero length instead of a negative q_len.
        self.query_start_loc_np[num_reqs + 1 :] = self.query_start_loc_np[num_reqs]

        fill_step_seq_lens(
            self.seq_lens_np,
            self.input_batch.num_computed_tokens_cpu[start_index : start_index + num_reqs],
            num_scheduled_tokens_per_req,
        )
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
            request_major_input_ids = request_major_input_ids_cpu_padded.to(
                self.device, non_blocking=True
            )
            _l6_fskip.S.n += 1  # q38 L6 fskip
        local_total_num_scheduled_tokens = layout_plan.local_num_tokens
        local_padded_total_num_scheduled_tokens = layout_plan.local_padded_num_tokens
        local_token_slice = layout_plan.token_slice
        if layout_plan.kind is SequenceLayoutKind.ALL:
            # Zero out to avoid spurious values from prev iteration.
            self.input_ids_cpu[
                total_num_scheduled_tokens:padded_total_num_scheduled_tokens
            ] = 0
        # q38 L6-INSTR PR-0: the former ~pi_layout = ~pi_lhost + ~pi_carry + ~pi_h2d.
        host_phases.sub("pi_lhost")
        # q38 L6 lever carry (runner/decode_carry.py): a steady async-spec chunk
        # skips the three uploads below and carries the previous step's
        # corrected device tensors into the fused program instead.
        l6 = (
            _decode_carry.begin(
                self,
                start_index=start_index,
                num_reqs=num_reqs,
                nsched=num_scheduled_tokens_per_req,
                total=int(total_num_scheduled_tokens),
                padded_total=int(padded_total_num_scheduled_tokens),
                target=target_num_reqs,
                layout_plan=layout_plan,
            )
            if _decode_carry.on()
            else None
        )
        host_phases.sub("pi_carry")
        if l6 is not None and l6.carry is not None:
            self.input_ids = l6.carry.input_ids
            self.position_ids = l6.carry.positions
            seq_lens = l6.carry.seq_lens
            _l6_fskip.S.carried = True  # q38 L6 fskip: this chunk was carried
        else:
            _l6_fskip.S.n += 1  # q38 L6 fskip: input ids / positions / seq_lens uploads
            self.input_ids = self.input_ids_cpu[local_token_slice].to(
                self.device, non_blocking=True
            )
            if "_dstash" in self.__dict__:  # q38 L1-DSTASH: re-entering requests' drafts
                self._dstash_apply(
                    scheduler_output, start_index, num_reqs, num_scheduled_tokens_per_req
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

        host_phases.sub("pi_h2d")
        # Async spec: seq_lens/positions were advanced optimistically (every
        # draft from the previous step assumed accepted). Subtract the real
        # per-request rejected count on-device, keyed by req position.
        # req_id_to_index_copy is empty for zero-token results that
        # _flush_disjoint_async_results() keeps until sample_tokens() waits on
        # their copy. Nothing maps then, and under PCP the full-size index arrays
        # below would not match this rank's shard of position_ids.
        postfwd_pending = None
        if (
            self.scheduler_config.async_scheduling
            and self.speculative_config
            and self._pre_async_results is not None
            and self._pre_async_results.spec_decode_num_rejected_tokens is not None
            and self._pre_async_results.req_id_to_index_copy
        ):
            from vllm_torchtpu.runner.tpu_runner_async_output import (
                subtract_num_rejected_tokens,
            )

            if l6 is not None and l6.carry is not None and l6.carry.map_same:
                # q38 L6 lever carry: the recorded step had this step's requests,
                # tokens and source positions, so its index uploads hold these
                # values (the carry check implies the deferred path below).
                postfwd_pending = (
                    self._pre_async_results.spec_decode_num_rejected_tokens,
                    l6.carry.seq_idx_dev,
                    l6.carry.pos_idx_dev,
                )
            else:
                seq_idx_np = np.full(target_num_reqs, -1, dtype=np.int32)
                pos_idx_np = np.full(
                    padded_total_num_scheduled_tokens, -1, dtype=np.int32
                )
                acc = 0
                for i in range(num_reqs):
                    req_id = self.input_batch.req_ids[start_index + i]
                    n_sched = int(num_scheduled_tokens_per_req[i])
                    pos = self._pre_async_results.req_id_to_index_copy.get(req_id)
                    if pos is not None:
                        seq_idx_np[i] = pos
                        pos_idx_np[acc : acc + n_sched] = pos
                    acc += n_sched
                if envs.VLLM_TPU_POSTFWD_FUSED and self.position_ids.ndim == 1:
                    # Deferred to _postfwd_fused_prepare below (seq_lens and
                    # position_ids are not read before the metadata builder).
                    postfwd_pending = (
                        self._pre_async_results.spec_decode_num_rejected_tokens,
                        self._upload_unless_unchanged(
                            "rejected_seq_idx", torch.from_numpy(seq_idx_np)
                        ),
                        self._upload_unless_unchanged(
                            "rejected_pos_idx", torch.from_numpy(pos_idx_np)
                        ),
                    )
                else:
                    seq_lens, self.position_ids = subtract_num_rejected_tokens(
                        seq_lens,
                        self.position_ids,
                        self._pre_async_results.spec_decode_num_rejected_tokens,
                        self._upload_unless_unchanged(
                            "rejected_seq_idx", torch.from_numpy(seq_idx_np)
                        ),
                        self._upload_unless_unchanged(
                            "rejected_pos_idx", torch.from_numpy(pos_idx_np)
                        ),
                    )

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
            num_draft_tokens = np.array(
                [
                    len(scheduler_output.scheduled_spec_decode_tokens.get(req_id, ()))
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
            if (
                l6 is not None
                and l6.carry is not None
                and l6.carry.qsl_dev is not None
                and spec_decode_metadata is not None
            ):
                # q38 L6 lever carry: same scheduled tokens and request bucket as
                # the recorded step, so the same query_start_loc values.
                query_start_loc = l6.carry.qsl_dev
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

            if spec_decode_metadata is not None:
                logits_indices = spec_decode_metadata.final_logits_indices
            elif layout_plan.logits_indices_cpu is not None:
                logits_indices = layout_plan.logits_indices_cpu.to(
                    self.device, non_blocking=True
                )
                _l6_fskip.S.n += 1  # q38 L6 fskip
            else:
                # Indices at which we sample (positions of last token in the
                # sequence). Padded to avoid recompiling when `num_reqs` varies.
                logits_indices = (
                    self.query_start_loc_cpu[1 : padded_num_reqs + 1] - 1
                ).to(self.device, non_blocking=True)
                _l6_fskip.S.n += 1  # q38 L6 fskip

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
                _l6_fskip.S.n += 1  # q38 L6 fskip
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

        if l6 is not None:
            l6.qsl_dev = query_start_loc
        host_phases.sub("pi_spec_qsl")
        # Compact-mamba: per-request recurrent-slot ids for this chunk. Only
        # built for hybrid models (slot pool initialized in
        # initialize_kv_cache); None otherwise so non-mamba models are
        # unaffected.
        if not self._has_mamba_state:
            mamba_state_indices = None
        elif l6 is None:
            mamba_state_indices = self._build_mamba_state_indices(
                start_index, num_reqs, target_num_reqs
            )
        else:
            # q38 L6 lever carry: reuse the previous upload while unchanged.
            mamba_state_indices = self._build_mamba_state_indices(
                start_index,
                num_reqs,
                target_num_reqs,
                reuse_slot="l6_mamba_state_indices",
            )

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
            combined = self._combined_request_distribution_cpu
            if l6pt is not None:
                # q38 L6 lever ptrims: the same six values, one numpy write.
                _l6_ptrims.comb(
                    self, l6pt, combined, chunk_num_decode, chunk_num_windowed, num_reqs
                )
            else:
                combined[0] = chunk_num_decode
                combined[1] = chunk_num_decode
                combined[2] = num_reqs
                combined[3] = chunk_num_windowed
                combined[4] = chunk_num_windowed
                combined[5] = num_reqs
            if getattr(self, "_fast_token_substitution", False):
                chunk_comb_key = (chunk_num_decode, chunk_num_windowed, num_reqs)
                if (
                    not hasattr(self, "_cached_comb_dev")
                    or getattr(self, "_cached_comb_key", None) != chunk_comb_key
                ):
                    self._cached_comb_dev = combined.to(self.device, non_blocking=True)
                    _l6_fskip.S.n += 1  # q38 L6 fskip
                    self._cached_comb_key = chunk_comb_key
                combined_device = self._cached_comb_dev
            elif l6 is not None:
                # q38 L6 lever carry: reuse the previous upload while unchanged.
                combined_device = _decode_carry.reuse_upload(
                    self, "l6_comb_request_distribution", combined, "comb"
                )
            else:
                combined_device = combined.to(self.device, non_blocking=True)
                _l6_fskip.S.n += 1  # q38 L6 fskip
            request_distribution = combined_device[0:3]
            mamba_request_distribution = combined_device[3:6]
        assert request_distribution is not None
        # q38 L6-INSTR PR-0 pi_post sub-marks (~pp_*; no-ops when off).
        host_phases.sub("pp_mamba")

        if postfwd_pending is not None:
            # q38 L6 lever adcarry (runner/adapt_carry.py): this chunk may run the
            # model adapter's input program inside the post-forward / carry one.
            adc = (
                _adapt_carry.begin(
                    self,
                    start_index=start_index,
                    num_reqs=num_reqs,
                    nsched=num_scheduled_tokens_per_req,
                    query_start_loc=query_start_loc,
                    state_indices=mamba_state_indices,
                )
                if _adapt_carry.on()
                else None
            )
            seq_lens = self._postfwd_fused_prepare(
                seq_lens,
                postfwd_pending,
                start_index,
                num_reqs,
                num_scheduled_tokens_per_req,
                spec_decode_metadata,
                l6=l6,
                adc=adc,
            )
        elif l6 is not None and l6.carry is not None:
            seq_lens = _decode_carry.late_upload(self, l6)
        host_phases.sub("pp_rest")
        host_phases.mark("prep_host_and_uploads")
        steady_hi, steady_k = None, 0
        if (
            _l6_ab.ACTIVE
            and start_index == 0
            and num_reqs == self.input_batch.num_reqs
            and _l6_steady.on(self)
        ):
            # q38 L6-STEADY: a single-chunk step may reuse the last full walk.
            steady_hi, steady_k = _l6_steady.seq_lens_bound(
                self, start_index, num_reqs, num_scheduled_tokens_per_req
            )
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
            # Unified pool + spec decode: the mamba group builders append
            # their per-request state block ids here for the post-sampling
            # read-offset scatter.
            unified_mamba_state_indices=(
                []
                if self._unified_kv_layout and self.mamba_slot_read_offsets is not None
                else None
            ),
            sequence_layout_descriptor=layout_plan.descriptor,
            steady_seq_lens_hi=steady_hi,
            steady_max_rejected=steady_k,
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
        if l6 is not None and l6.subst_out is not None:
            # q38 L6 lever carry: the fused program's own (equal by construction).
            cur_input_indices, pre_next_tokens_indices = l6.subst_out
        else:
            cur_input_indices, pre_next_tokens_indices = (
                self._prepare_async_token_substitution_indices(
                    start_index, num_reqs, num_scheduled_tokens_per_req
                )
            )
        # q38 L6-INSTR PR-0 sub-marks of prepare_inputs (no-ops when off).
        host_phases.sub("pi_subst2")

        self._collect_mamba_state_seed_copies(scheduler_output, start_index, num_reqs)
        host_phases.sub("pi_cross")
        if l6 is not None:
            _decode_carry.end(self, l6)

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

    def _record_input_staging_fence(self) -> None:
        """Fence the uploads issued from the reusable host staging tensors.

        Every `.to(self.device, non_blocking=True)` of a staging tensor keeps
        reading its host memory until the transfer completes, and the same
        tensors are rewritten by the next chunk's input preparation. The
        event is recorded before the forward is dispatched, so waiting on it
        never waits for the forward itself.
        """
        if _l6_fskip.skip():
            # q38 L6 fskip (runner/l6_fskip.py): a carried chunk that issued no
            # upload since the previous record site has nothing to fence.
            return
        fence = torch.tpu.Event()
        fence.record()
        self._input_staging_fence = fence

    def _wait_input_staging_fence(self) -> None:
        fence = self._input_staging_fence
        if fence is not None:
            fence.synchronize()
            self._input_staging_fence = None

    def _upload_keyed(self, slot: str, host: torch.Tensor, values: bytes) -> torch.Tensor:
        """`_upload_unless_unchanged` with the caller's value key (for dtypes
        numpy cannot view)."""
        key = (host.dtype, tuple(host.shape), values)
        prev = self._h2d_reuse.get(slot)
        if prev is not None and prev[0] == key:
            return prev[1]
        dev = host.to(self.device, non_blocking=True)
        _l6_fskip.S.n += 1  # q38 L6 fskip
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
        _l6_fskip.S.n += 1  # q38 L6 fskip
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

    def _l6_gate_step(self, scheduler_output: "SchedulerOutput") -> None:
        """q38 L6-GATE (VLLM_TPU_L6_CARRY_MIN_REQS / VLLM_TPU_L6_STEADY_MIN_REQS,
        core/l6_ab.py gate_step): execute_model calls this right after
        begin_step, only when a gate is set. A gated lever is off for this
        step: CARRY and STEADY take their lever-off paths, and STEADY's caches
        are dropped, as on a step of an off window.

        The count is this step's scheduled requests,
        len(scheduler_output.num_scheduled_tokens): the batch _update_states
        is about to build (it keeps exactly the scheduled requests), which
        _prepare_inputs then sees as input_batch.num_reqs. It must not be
        self.input_batch.num_reqs: at this point, before _update_states, that
        is still the previous step's batch (without this step's admissions,
        and with the requests that finished)."""
        if _l6_ab.ACTIVE and "steady" in _l6_ab.gate_step(
            len(scheduler_output.num_scheduled_tokens)
        ):
            _l6_steady.drop(self)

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
        return trimmed

    @torch.no_grad()
    @_pp_step
    def execute_model(
        self,
        scheduler_output: "SchedulerOutput",
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput | AsyncTPUModelRunnerOutput | None:
        # q38 L6 P-METER: the SchedulerOutput dequeue stamp (no-op unless an L6 lever is set).
        _l6_pmeter.deq()
        if self.execute_model_state is not None:
            raise RuntimeError(
                "State error: sample_tokens() must be called "
                "after execute_model() returns None."
            )
        if self.__dict__.get("_mtp_prefill_only", False):
            # IX 69c56a021 (ported, q38 L1 #11): drop all -1 draft-placeholder rows vLLM padded onto a final prompt
            # token before any hook reads this step's scheduled tokens; the bare refusal below stays for real overruns.
            _q38_trim = self._strip_prefill_only_padding(scheduler_output)
            if _q38_trim:
                self.__dict__["_q38_padfix_trims"] = self.__dict__.get("_q38_padfix_trims", 0) + _q38_trim
                logger.info("q38 F2-PADFIX trimmed %d request(s) this step (total %d)", _q38_trim,
                            self.__dict__["_q38_padfix_trims"])
        if getattr(self, "_g1_on", False):
            # q38 L1-G1: staging no sample_tokens committed goes to the pool in full before any seed copy or forward.
            from vllm_torchtpu.megakernel_runtime import qwen38_gdn_commit as _g1

            _g1.flush_pending(self, why="execute_model")
        host_phases.begin_step(); _q38_side_rt().before_execute(self, scheduler_output)  # noqa: E702  q38 HIX700 GDN-SIDECAR (no-op off)
        _d98_tick = self.__dict__.get("_d98_step_tick")
        if _d98_tick is not None:
            _d98_tick()
        if _host_knobs.ENABLED:
            _host_knobs.on_step("worker")
        if _l6_ab.ACTIVE or _l6_envcache.CENSUS:
            # q38 L6-HOST: step-time host levers (core/l6_ab.py) and the env census.
            _l6_ab.begin_step(fp_fn=lambda: _l6_ab.sched_fingerprint(scheduler_output))
            _l6_envcache.on_step()
            _l6_jitter.on_step()
            if _l6_ab.ACTIVE and not _l6_steady.on(self):
                _l6_steady.drop(self)
            if _l6_ab.ACTIVE:
                # q38 L6 P-METER: close the last step's stamps, fix this step's inject spin.
                _l6_pmeter.on_step()
            if _l6_aot._handles:
                # q38 L6-H2 CF-2 AOTSKIP-AB: this step's guard-check state for the kept artifacts.
                _l6_aot.on_step()
            if _l6_ab.GATE:
                # q38 L6-GATE: CARRY / STEADY off on this step if its batch is small.
                self._l6_gate_step(scheduler_output)
        _vfy = self.__dict__.get("_vfy")
        if _vfy is not None:
            # q38 L4 VFY-ONE: serving step count (its agreement is the engine-step clock's, below).
            _vfy.begin_step(self)
        _agree = self.__dict__.get("_l4_agree")
        if _agree is not None:
            # q38 L4 AGREE (runner/l4_agree.py): one tick per engine step (never inside a K-step burst); at a
            # boundary, one CPU-group all_gather carries every registered lever's vector (DRAFT-ASM, VFY-ONE).
            _agree.tick(self)
        pending_sync = self.__dict__.get("_pp_last_out_pending")
        if pending_sync:
            # TPU_PP_LAST_STAGE_ASYNC_OUTPUT: commit the deferred tokens of
            # earlier steps first; this waits only for a step that holds a
            # request this step schedules (pp_last_stage_output).
            _pp_last_out.flush_pending(
                pending_sync,
                scheduler_output.num_scheduled_tokens,
                lambda p, toks: _pp_last_out.commit_sampled_tokens(
                    self.input_batch, self.requests, p, toks
                ),
            )
        # Update cached state
        self._update_states(scheduler_output)
        if _l6_gcadmit.ON:  # q38 L6 GC-ADMIT-FREEZE: freeze this step's admitted state (core/l6_gcadmit.py)
            _l6_gcadmit.after_update_states(self, scheduler_output)
        if _l6_gccensus.ON:  # q38 L6 gen-2 heap type census (log-only; core/l6_gccensus.py)
            _l6_gccensus.on_step(self)
        host_phases.mark("update_states")
        stall_watchdog.note_step(self.input_batch.num_reqs)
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
        if _l6_ab.ACTIVE and _l6_steady.on(self):
            # q38 L6-STEADY: the last full step's results on an unchanged batch.
            (
                num_decode_reqs,
                num_windowed_reqs,
                local_num_chunks,
                local_max_chunk_reqs,
            ) = _l6_steady.reorder_and_count(self, scheduler_output)
        else:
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
        draft_chunks: list[DraftChunkInputs] = []
        is_draft_model = self._is_async_drafter
        top_tokens = self._greedy_top_tokens_this_step()
        vps_list: list[bool] = []
        vps_fb_list: list[int] = []
        vps_step = (
            getattr(self, "_vps_head", None) is not None
            and not top_tokens
            and vps_wiring.step_eligible(self.input_batch, self.requests)
        )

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

            # Seed newly-advanced mamba state blocks before the forward reads
            # them (chunk boundaries, decode crossings, prefix-cache resumes).
            self._flush_mamba_state_seed_copies()

            # A recycled slot/block still carries the previous request's read
            # offset; clear it before this chunk's forward gathers it.
            self._reset_read_offsets_for_new_requests(start_index, num_reqs)

            postfwd_out = self.__dict__.pop("_postfwd_fused_out", None)
            if postfwd_out is not None and (
                postfwd_out[0] != start_index or spec_decode_metadata is None
            ):
                postfwd_out = None  # not this chunk's: the separate calls run
            if postfwd_out is not None:
                # VLLM_TPU_POSTFWD_FUSED: _prepare_inputs already substituted
                # and extracted this chunk's drafts in the fused program.
                input_ids = postfwd_out[1]
                spec_decode_metadata.draft_token_ids = postfwd_out[2]
            else:
                input_ids = self._apply_async_token_substitution(
                    self.input_ids, cur_input_indices, pre_next_tokens_indices
                )
            host_phases.mark("seed_reset_subst")
            # q38 L1-DSTASH: this chunk's input_ids carry stashed drafts.
            dstash_chunk = self.__dict__.pop("_dstash_chunk", None) == start_index
            # Async spec: the drafts the target verifies live in the substituted
            # input_ids (host input_ids_cpu holds placeholders), so re-source the
            # rejection sampler's draft_token_ids from the device.
            if postfwd_out is not None:
                pass
            elif (
                self.scheduler_config.async_scheduling
                and spec_decode_metadata is not None
                and (len(cur_input_indices) > 0 or dstash_chunk)
            ):
                from vllm_torchtpu.runner.tpu_runner_async_output import (
                    extract_draft_token_ids,
                )

                spec_decode_metadata.draft_token_ids = extract_draft_token_ids(
                    input_ids,
                    spec_decode_metadata.final_logits_indices,
                    spec_decode_metadata.target_logits_indices,
                )
            elif (
                spec_decode_metadata is not None
                and spec_decode_metadata.draft_token_ids is None
            ):
                # Nothing substituted this chunk, so the host drafts are real.
                spec_decode_metadata.draft_token_ids = (
                    spec_decode_metadata.upload_deferred_draft_token_ids(self.device)
                )
            # q38 L6-INSTR PR-0 adapter_prepare_inputs sub-marks (no-ops when off).
            host_phases.sub("ap_drafts")
            draft_input_ids_src = input_ids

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

            self._record_input_staging_fence()
            host_phases.sub("ap_fence")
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

            host_phases.sub("ap_inputs")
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

            host_phases.sub("ap_rest")
            host_phases.mark("adapter_prepare_inputs")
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
                # q38 L6 P-METER: inject spin (l6_ab classes inject / injectall) and the
                # forward enqueue stamp; no-ops unless those levers are on this step.
                _l6_pmeter.before_forward()
                hidden_states, aux_hidden_states = self.forward_model(
                    input_ids=input_ids,
                    positions=self.position_ids,
                    inputs_embeds=inputs_embeds,
                    intermediate_tensors=intermediate_tensors,
                    model_kwargs=model_kwargs,
                )
            host_phases.mark("forward_dispatch")
            if envs.VLLM_TPU_PDENSE_COUNT:
                # P-DENSE engagement (debug, log-only): the step's padded rows, on the host.
                from vllm_torchtpu.models.vllm.qwen4_exp.pdense_engagement import count_step

                count_step(int(num_tokens_padded), envs.VLLM_TPU_PDENSE_COUNT)
            if envs.VLLM_TPU_HC_DECODE_COUNT:
                # DEC-HC engagement (debug, log-only): the target forward's padded rows, on the host.
                from vllm_torchtpu.models.vllm.qwen4_exp import hc_engagement

                hc_engagement.count_step(
                    int(num_tokens_padded), envs.VLLM_TPU_HC_DECODE_COUNT,
                    mk=bool(getattr(self, "_q38_mk_hit", False)),   # q38 PORT-BL HC: fold count only
                )
            if envs.VLLM_TPU_GDN_LEAN_GLUE3 and envs.VLLM_TPU_GDN_LEAN_GLUE3_COUNT:
                # q38 PORT-BL GDN (debug, log-only): stock forwards that ran the lean pooled GDN op.
                from vllm_torchtpu.layers.adapter.custom_ops import gdn_lean_engagement

                gdn_lean_engagement.count_step(
                    int(num_tokens_padded), envs.VLLM_TPU_GDN_LEAN_GLUE3_COUNT,
                    mk=bool(getattr(self, "_q38_mk_hit", False)),
                )
            if envs.VLLM_TPU_Q38_STACK_ROUTE_COUNT:
                # q38 STACK-MARK (debug, log-only): per-bucket route counts on the host, after dispatch.
                from vllm_torchtpu.models.vllm.qwen4_exp import stack_route

                stack_route.count_step(
                    self.model, model_kwargs, int(num_tokens_padded), envs.VLLM_TPU_Q38_STACK_ROUTE_COUNT,
                    mk=bool(getattr(self, "_q38_mk_hit", False)),
                )
            if envs.VLLM_TPU_QSA_PREFILL_UNION_COUNT and envs.VLLM_TPU_QSA_PREFILL_UNION_WALK:
                # D2 engagement (debug, log-only): the step's padded rows and longest sequence, on the host.
                from vllm_torchtpu.kernels.qwen4_exp.qsa_union_dense import (
                    count_union_walk_step,
                    count_union_walk_step_runtime,
                )

                longest = int(self.seq_lens_np[:num_reqs].max(initial=0))
                count_union_walk_step(
                    int(num_tokens_padded),
                    longest,
                    envs.VLLM_TPU_QSA_PREFILL_UNION_COUNT,
                )
                # The same count by the run-time rule: valid on compile-cache-hit engines, which never trace.
                count_union_walk_step_runtime(
                    int(num_tokens_padded),
                    longest,
                    envs.VLLM_TPU_QSA_PREFILL_UNION_COUNT,
                    group=envs.VLLM_TPU_QSA_PREFILL_UNION_WALK,
                    min_context=envs.VLLM_TPU_QSA_PREFILL_UNION_MIN_CONTEXT,
                    # QWEN4_EXP_DENSE_MAIN_KV is defined only on the T10 line; off (False) everywhere else.
                    dense_page=bool(getattr(envs, "QWEN4_EXP_DENSE_MAIN_KV", False)),
                    gathered=bool(envs.VLLM_TPU_QSA_PREFILL_UNION_GATHERED),
                )

            # q38 L4 host sub-marks (VLLM_TPU_HOST_PHASES_SUBS; no-ops when off).
            host_phases.sub("pf_counters")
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
            # q38 L4 T-2 stage 0 FB-ORDER (l6_ab lever sampfb): on the fallback path the
            # block below decides vps_chunk itself and overwrites the top-k candidate
            # test, so the test is skipped there (bitwise by construction).
            vps_skip_topk = self._vps_fb_path and _l6_ab.on("sampfb")
            vps_chunk = (
                vps_step
                and not vps_skip_topk
                and spec_decode_metadata is not None
                and self._sampler_topk_candidates(start_index, end_index, None) > 0
            )
            vps_fb = 0
            if vps_step and spec_decode_metadata is not None and self._vps_fb_path:
                # PD DEC-FB-2: the fallback decides eligibility itself (range rows
                # through F fallback rows, or today's path when F would not fit).
                fb_rows = self._vps_fallback_rows(start_index, end_index)
                vps_chunk = fb_rows is not None
                vps_fb = fb_rows or 0
            if vps_skip_topk and vps_step and spec_decode_metadata is not None:
                _l6_ab.note("sampfb", "skip")
            # q38 L4 VFY-ONE: an agreed, single-chunk VPS step hands its hidden states to the VFY
            # program in sample_tokens instead of computing the local logits here.
            vfy_defer = (
                vps_chunk
                and spec_decode_metadata is not None
                and self.__dict__.get("_vfy") is not None
                and self._vfy.decide(self, target_num_chunks == 1)
            )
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
                if vfy_defer:
                    # q38 L4 VFY-ONE: the chunk's rows go to the VFY program in sample_tokens.
                    logits, hidden_states = self._vfy_defer_logits(
                        sequence_layout_planner,
                        layout_plan,
                        hidden_states,
                        sample_hidden_states,
                        logits_indices,
                    )
                else:
                    # The dispatch without VFY-ONE (tests/q38mm_dstock/test_vps_wiring.py runs this `if` alone).
                    if sample_hidden_states is None:
                        hidden_states = sequence_layout_planner.finalize_hidden_states(
                            hidden_states,
                            layout_plan,
                        )
                        if vps_chunk:
                            logits = self.compute_selected_local_logits(
                                hidden_states, logits_indices
                            )
                        elif top_tokens:
                            logits = self.compute_selected_top_tokens(
                                hidden_states, logits_indices
                            )
                        else:
                            logits = self.compute_selected_logits(
                                hidden_states, logits_indices
                            )
                    elif vps_chunk:
                        logits = self.compute_local_logits_from_hidden_states(
                            sample_hidden_states
                        )
                    elif top_tokens:
                        logits = self.compute_top_tokens_from_hidden_states(
                            sample_hidden_states
                        )
                    else:
                        logits = self.compute_logits_from_hidden_states(
                            sample_hidden_states
                        )

            host_phases.sub("pf_logits")
            logits_list.append(logits)
            vps_list.append(bool(vps_chunk))
            vps_fb_list.append(int(vps_fb) if vps_chunk else 0)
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
            top_tokens=top_tokens,
            vps_chunks=vps_list if any(vps_list) else [],
            vps_fallback=vps_fb_list if any(vps_fb_list) else [],
        )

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
        t = self._num_reqs_device.get(num_reqs)
        if t is None:
            t = torch.tensor(num_reqs, dtype=torch.int64, device=self.device)
            self._num_reqs_device[num_reqs] = t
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
        _l6_fskip.S.n += 1  # q38 L6 fskip
        # Stack groups and reset offsets across all groups in one compiled program.
        stacked = torch.stack(groups) if len(groups) > 1 else groups[0].unsqueeze(0)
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
        vps: bool = False,
        vps_fallback: int = 0,
    ) -> torch.Tensor:
        """Bonus-token sampling + draft rejection for one spec-verify chunk.

        Returns the rejection sampler's [num_reqs, 1 + num_spec_tokens]
        selected tokens for the chunk. With ``top_tokens``, ``logits`` holds
        each row's greedy token instead.
        """
        assert md.draft_token_ids is not None, "deferred draft_token_ids never filled"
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
        if vps:
            # The chunk's logits are the rank's vocab shard (VLLM_TPU_VPS_VERIFY).
            return self._sample_spec_verify_vps(
                logits, md, cur_start_idx, cur_end_idx, sampling_generator, vps_fallback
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
                host_phases.mark("vfy_params")
                bonus_u = torch.rand_like(
                    bonus_logits, dtype=torch.float32, generator=sampling_generator
                )
                seed_plan = getattr(self, "_seed_plan", None)
                if seed_plan is not None:
                    _seedfix.overlay_rows(self, seed_plan, bonus_u, cur_start_idx, cur_end_idx)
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
        seed_plan = getattr(self, "_seed_plan", None)
        if seed_plan is not None:
            _seedfix.overlay_targets(
                self, seed_plan, accept_u, recover_u, cur_start_idx, cur_end_idx, md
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
        )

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
        temps, top_k, top_p = self._padded_sampling_params(
            cur_start_idx, cur_end_idx, padded_num_reqs, logits.dtype, logits.device
        )
        topk_candidates = self._sampler_topk_candidates(cur_start_idx, cur_end_idx, None)
        host_phases.mark("vfy_params")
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
        seed_plan = getattr(self, "_seed_plan", None)
        if seed_plan is not None:
            _seedfix.overlay_verify(
                self, seed_plan, bonus_u, accept_u, recover_u, cur_start_idx, cur_end_idx, md
            )
        note = getattr(self, "_eager_shape_note", None)
        if note is not None:
            note(
                "fused_draws",
                (tuple(bonus_u.shape), tuple(accept_u.shape), tuple(recover_u.shape)),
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
        )
        ro_groups, ro_num_reqs = self._fused_read_offsets
        fold_ro = (
            envs.VLLM_TPU_VERIFY_FUSED_READ_OFFSETS
            and self.mamba_slot_read_offsets is not None
            and bool(ro_groups)
            and envs.VLLM_TPU_FUSED_READ_OFFSET_UPDATE
            and self.mamba_slot_read_offsets.device.type == "tpu"
        )
        if fold_ro:
            out, row_offsets = _verify_fused_compiled(
                *args, self._num_reqs_tensor(ro_num_reqs)
            )
            # Pad/truncate to the slot groups' width and scatter eagerly, instead
            # of a compiled program that mutates the slot buffer (and its aot
            # mutation epilogue). Padded rows' slots are the null block.
            groups = list(ro_groups)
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
            out = _verify_fused_compiled(*args)
        if self._verify_fused_checks_left > 0:
            self._check_verify_fused(out, args)
        return out

    def _sample_spec_verify_vps(
        self,
        local_logits: torch.Tensor,
        md: SpecDecodeMetadata,
        cur_start_idx: int,
        cur_end_idx: int,
        sampling_generator: torch.Generator | None,
        fallback_rows: int = 0,
    ) -> torch.Tensor:
        """`_sample_spec_verify_fused` on the rank's vocab shard (VLLM_TPU_VPS_VERIFY).

        The three uniform draws are the fused path's, in the same order and at
        the full vocabulary width, so the random stream is unchanged; the read
        offsets take the separate update in sample_tokens, or with
        VLLM_TPU_VPS_FUSED_READ_OFFSETS (q38 L4 D83) come out of the verify
        program and are applied here (`_apply_folded_read_offsets`)."""
        if not isinstance(local_logits, torch.Tensor) and self._vfy is not None:
            # q38 L4 VFY-ONE: a VfyChunk; the chunk's local logits were deferred to the VFY program.
            return self._vfy_verify(
                local_logits, md, cur_start_idx, cur_end_idx, sampling_generator, fallback_rows
            )
        vh = self._vps_head
        assert vh is not None and md.draft_token_ids is not None
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        padded_num_reqs = md.bonus_logits_indices.shape[0]
        vocab = vh.full_vocab
        if self._vps_cand_draws:
            # PD DEC-FB-2 VPB: one uniform per candidate column (TP x KC), no
            # full-vocabulary draws (VLLM_TPU_VPS_DRAWS=candidate).
            from vllm_torchtpu.layers.adapter.sample import vp_sampler

            vocab = vh.tp_size * vp_sampler.VP_KC
        if self._vps_fb_path and _l6_ab.on("sampsnap"):
            # q38 L4 T-2 stage 1 SAMP-SNAP (l6_ab lever sampsnap): the padded parameter
            # uploads from the batch snapshot (built by _padded_sampling_params on a miss).
            temps, top_k, top_p = self._samp_snap.params(
                self, cur_start_idx, cur_end_idx, padded_num_reqs, local_logits.dtype, local_logits.device
            )
        else:
            temps, top_k, top_p = self._padded_sampling_params(
                cur_start_idx, cur_end_idx, padded_num_reqs, local_logits.dtype, local_logits.device
            )
        host_phases.mark("vfy_params")
        # q38 L4 VRNG-VPS: the controller picks this call's program (runner/l4_samp2.py); with
        # the VRNG program the uniforms are drawn inside it and the generator is not advanced.
        vrng = getattr(self, "_vrng", None)
        use_vrng = vrng is not None and vrng.begin(
            self,
            vrng.key(
                local_logits,
                padded_num_reqs,
                md.target_logits_indices.shape[0],
                tuple(md.draft_token_ids.shape),
                self._vps_fb_path,
                fallback_rows,
                self._vrng_ro_key(),
            ),
            cur_start_idx,
            cur_end_idx,
        )
        if use_vrng:
            bonus_u = accept_u = recover_u = None
        else:
            bonus_u = torch.rand(
                (padded_num_reqs, vocab),
                dtype=torch.float32,
                device=local_logits.device,
                generator=sampling_generator,
            )
            accept_u = torch.rand(
                md.draft_token_ids.shape,
                dtype=torch.float32,
                device=local_logits.device,
                generator=sampling_generator,
            )
            recover_u = torch.rand(
                (md.target_logits_indices.shape[0], vocab),
                dtype=torch.float32,
                device=local_logits.device,
                generator=sampling_generator,
            )
            seed_plan = getattr(self, "_seed_plan", None)
            if seed_plan is not None:
                _seedfix.overlay_verify(
                    self, seed_plan, bonus_u, accept_u, recover_u, cur_start_idx, cur_end_idx, md,
                    self._vps_cand_draws,
                )
                seed_plan.chunk = (cur_start_idx, cur_end_idx, md, local_logits.dtype)
            note = getattr(self, "_eager_shape_note", None)
            if note is not None:
                note(
                    "vps_draws",
                    (tuple(bonus_u.shape), tuple(accept_u.shape), tuple(recover_u.shape)),
                )
        host_phases.mark("vfy_rand")
        args = (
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
        )
        ro = None
        if getattr(self, "_vps_ro_fold", False):
            # q38 L4 D83: the verify program also returns the read-offset scatter
            # operands. The flag is read first, so with it off this path reads no
            # runner state the stack's own path does not.
            ro_groups, ro_num_reqs = self._fused_read_offsets
            if ro_groups and self.mamba_slot_read_offsets is not None:
                ro = (
                    list(ro_groups),
                    self._num_reqs_tensor(ro_num_reqs),
                    self.mamba_slot_read_offsets.dtype,
                )
        if use_vrng:
            out = self._vps_verify_vrng(
                local_logits, args, cur_start_idx, cur_end_idx, fallback_rows, sampling_generator, ro
            )
        elif self._vps_fb_path:
            out = self._vps_verify_fb(
                local_logits, args, cur_end_idx - cur_start_idx, fallback_rows, sampling_generator, ro
            )
        elif ro is not None:
            out, ro_idx, ro_vals = _vps_verify_compiled(local_logits, vh.shard_offset, *args, *ro)
            self._apply_folded_read_offsets(out, ro, ro_idx, ro_vals)
        else:
            out = _vps_verify_compiled(local_logits, vh.shard_offset, *args)
        if vrng is not None:
            vrng.note_call(use_vrng, md, cur_end_idx - cur_start_idx)
            vrng.maybe_log()
        if self._vps_checks_left > 0 and not use_vrng:
            self._check_vps(out, local_logits, args, cur_start_idx, cur_end_idx)
        return out

    def _vrng_ro_key(self) -> tuple:
        """q38 L4 VRNG-VPS: the read-offset part of the D83-chain VRNG key (what `ro` will be on this step)."""
        if not getattr(self, "_vps_ro_fold", False):
            return ()
        ro_groups, _ = self._fused_read_offsets
        if not ro_groups or self.mamba_slot_read_offsets is None:
            return ()
        return _vfy_one.key(list(ro_groups), self.mamba_slot_read_offsets.dtype)

    def _vps_verify_vrng(
        self,
        local_logits: torch.Tensor,
        args: tuple,
        cur_start_idx: int,
        cur_end_idx: int,
        fallback_rows: int,
        sampling_generator: torch.Generator | None,
        ro: tuple | None,
    ) -> torch.Tensor:
        """q38 L4 VRNG-VPS: the chunk's VPS verify through `_vps_verify_rng_compiled` (args as
        `_vps_verify_compiled`'s, with None for the three uniforms; `ro` = D83's operands or None).
        On the fallback path the program runs inside `_vps_verify_fb` (same stats and lines).
        VLLM_TPU_VPS_CHECK: the stock fused verify on the gathered logits with the counter's full
        draws (vps_rng.full_draws) must give the same tokens, and the device counter must equal the
        host's count (else a local disable)."""
        from vllm_torchtpu.layers.adapter.sample import vps_rng

        vrng = self._vrng
        vh = self._vps_head
        assert vrng is not None and vh is not None
        num_active = cur_end_idx - cur_start_idx
        counter = vrng.device_counter()
        checking = self._vps_checks_left > 0
        if checking:
            full = vps_rng.full_draws(
                counter, args[0].shape[0], tuple(args[8].shape), args[1].shape[0], vh.full_vocab
            )
            if int(counter.item()) != vrng.counter_word():
                vrng.disable_locally("device counter != host count")
        if self._vps_fb_path:
            out = self._vps_verify_fb(
                local_logits, args, num_active, fallback_rows, sampling_generator, ro, vrng=vrng
            )
        else:
            n_active = self._upload_unless_unchanged(
                "vps_num_active", torch.tensor([num_active], dtype=torch.int32)
            )
            res = _vps_verify_rng_compiled(
                local_logits,
                vh.shard_offset,
                *args[:5],
                counter,
                *args[8:],
                n_active,
                0,
                False,
                vh.full_vocab,
                *(ro or ()),
            )
            if ro is None:
                out, _stats, al, nxt = res
            else:
                out, _stats, ro_idx, ro_vals, al, nxt = res
                self._apply_folded_read_offsets(out, ro, ro_idx, ro_vals)
            vrng.advanced(nxt)
            vrng.add_al(al)
        if checking:
            self._check_vps(
                out,
                local_logits,
                args[:5] + full + args[8:],
                cur_start_idx,
                cur_end_idx,
                force_full=True,
            )
        return out

    def _vps_fallback_rows(self, cur_start_idx: int, cur_end_idx: int) -> int | None:
        """PD DEC-FB-2: the chunk's static fallback row count F (0 = none), or
        None when the chunk needs more than VLLM_TPU_VPS_FALLBACK_ROWS rows and
        keeps today's path. Host side, from the active requests' CPU params.
        q38 L4 T-2 stage 1 SAMP-SNAP (l6_ab lever sampsnap): kept in the batch snapshot."""
        snap = self._samp_snap if _l6_ab.on("sampsnap") else None
        if snap is not None:
            rows = snap.get_rows(self, cur_start_idx, cur_end_idx)
            if rows is not _l4_vpshost.MISS:
                return rows
        from vllm_torchtpu.layers.adapter.sample import vp_sampler

        assert self.speculative_config is not None
        need = vps_wiring.range_rows(
            self.input_batch.top_k_cpu_tensor[cur_start_idx:cur_end_idx],
            self.input_batch.temperature_cpu_tensor[cur_start_idx:cur_end_idx],
            self.vocab_size,
            vp_sampler.VP_KC,
            self.speculative_config.num_speculative_tokens + 1,
        )
        rows = vps_wiring.fallback_slots(
            need, self._vps_tiegap, max(self._vps_fb_max, self._vps_tiegap)
        )
        if snap is not None:
            snap.put_rows(self, cur_start_idx, cur_end_idx, rows)
        return rows

    def _vps_verify_fb(
        self,
        local_logits: torch.Tensor,
        args: tuple,
        num_active: int,
        fallback_rows: int,
        sampling_generator: torch.Generator | None,
        ro: tuple | None = None,
        vrng=None,
    ) -> torch.Tensor:
        """PD DEC-FB-2: `_vps_verify_fb_compiled` on the chunk (args as
        `_vps_verify_compiled`'s). Under per-candidate draws the F fallback rows
        draw their own full-vocabulary uniforms, after the three stock draws.
        The [flagged, covered, uncovered] row counts accumulate on device and
        are logged as VPS_FALLBACK every VLLM_TPU_VPS_STATS_EVERY chunks.
        `ro` (q38 L4 D83): (slot groups, num_reqs tensor, buffer dtype); the
        program then also returns the read-offset scatter operands, applied
        here."""
        # q38 L4 VRNG-VPS: with `vrng` (runner/l4_samp2.VrngCtl) the chunk runs
        # `_vps_verify_rng_compiled` instead (no eager draw at all).
        vh = self._vps_head
        assert vh is not None
        fb_u = None
        if self._vps_cand_draws and fallback_rows > 0 and vrng is None:
            fb_u = torch.rand(
                (fallback_rows, vh.full_vocab),
                dtype=torch.float32,
                device=local_logits.device,
                generator=sampling_generator,
            )
            seed_plan = getattr(self, "_seed_plan", None)
            if seed_plan is not None:
                _seedfix.overlay_fb(self, seed_plan, fb_u, fallback_rows)
            note = getattr(self, "_eager_shape_note", None)
            if note is not None:
                note("vps_fb_u", tuple(fb_u.shape))
        if _l6_ab.on("sampsnap"):
            # q38 L4 T-2 stage 1 SAMP-SNAP: one upload per num_active value.
            n_active = self._samp_snap.num_active(self, num_active)
        else:
            n_active = self._upload_unless_unchanged(
                "vps_num_active", torch.tensor([num_active], dtype=torch.int32)
            )
        if vrng is not None:
            res = _vps_verify_rng_compiled(
                local_logits,
                vh.shard_offset,
                *args[:5],
                vrng.device_counter(),
                *args[8:],
                n_active,
                fallback_rows,
                True,
                vh.full_vocab,
                *(ro or ()),
            )
            if ro is None:
                out, stats, al, nxt = res
            else:
                out, stats, ro_idx, ro_vals, al, nxt = res
                self._apply_folded_read_offsets(out, ro, ro_idx, ro_vals)
            vrng.advanced(nxt)
            vrng.add_al(al)
        elif ro is None:
            out, stats = _vps_verify_fb_compiled(
                local_logits,
                vh.shard_offset,
                *args,
                n_active,
                fallback_rows,
                self._vps_cand_draws,
                fb_u,
            )
        else:
            out, stats, ro_idx, ro_vals = _vps_verify_fb_compiled(
                local_logits,
                vh.shard_offset,
                *args,
                n_active,
                fallback_rows,
                self._vps_cand_draws,
                fb_u,
                *ro,
            )
            self._apply_folded_read_offsets(out, ro, ro_idx, ro_vals)
        stats = stats.to(torch.int64)
        self._vps_fb_stats = stats if self._vps_fb_stats is None else self._vps_fb_stats + stats
        self._vps_fb_chunks += 1
        pend = self._vps_fb_async
        if pend.pending:
            # q38 L4 T-1(i): earlier windows whose non-blocking copy has landed.
            for chunks, counts in pend.ready():
                self._log_vps_fallback(chunks, counts)
        every = vps_wiring.stats_every()
        if every and self._vps_fb_chunks % every == 0:
            if _l6_ab.on("statsasync"):
                # q38 L4 T-1(i) STATS-ASYNC (l6_ab lever statsasync): copy the counts
                # without blocking the host on the device; a later chunk logs the
                # same line once the copy has landed.
                pend.issue(self._vps_fb_chunks, self._vps_fb_stats)
                _l6_ab.note("statsasync", "issued")
            else:
                # Copies still in flight (from statsasync windows) are logged first, in order.
                for chunks, counts in pend.ready(wait=True):
                    self._log_vps_fallback(chunks, counts)
                self._log_vps_fallback(self._vps_fb_chunks, self._vps_fb_stats.tolist())
        return out

    def _apply_folded_read_offsets(
        self,
        tokens: torch.Tensor,
        ro: tuple,
        indices: torch.Tensor,
        offsets: torch.Tensor,
    ) -> None:
        """q38 L4 D83 (VLLM_TPU_VPS_FUSED_READ_OFFSETS): apply the read-offset
        scatter operands the VPS verify program returned, with one eager
        index_put_ (indices and values are program outputs at bucketed shapes,
        so this eager program is compiled once per shape at warm-up), and mark
        the chunk so sample_tokens skips `_update_read_offsets_compiled`.
        VLLM_TPU_VPS_FUSED_READ_OFFSETS_CHECK=N: the first N chunks also run the
        separate `_update_read_offsets_impl` on a copy of the buffer taken
        before the scatter (`_check_folded_read_offsets`)."""
        buf = self.mamba_slot_read_offsets
        assert buf is not None
        ref = buf.clone() if self._vps_ro_checks_left > 0 else None
        buf.index_put_((indices,), offsets)
        self._fused_read_offsets_applied = True
        self._vps_ro_folds += 1
        if self._vps_ro_folds == 1 or self._vps_ro_folds % _Q38_RO_FOLD_LOG_EVERY == 0:
            groups = ro[0]
            key = (len(groups), int(groups[0].shape[0]))
            logger.info(
                "q38 VPS_FUSED_READ_OFFSETS: folded %d chunks (groups=%d width=%d "
                "warmed=%s)",
                self._vps_ro_folds,
                key[0],
                key[1],
                key in self._vps_ro_warmed,
            )
        if ref is not None:
            self._check_folded_read_offsets(ref, tokens, ro)

    def _check_folded_read_offsets(
        self, ref: torch.Tensor, tokens: torch.Tensor, ro: tuple
    ) -> None:
        """VLLM_TPU_VPS_FUSED_READ_OFFSETS_CHECK: `_update_read_offsets_impl`
        (the separate program's body) on `ref`, the pre-scatter copy, with the
        verify's tokens; mismatching slots against the folded scatter are
        counted on device and logged every 100 checks and at the last. The
        first VLLM_TPU_VPS_FUSED_READ_OFFSETS_CHECK_FAULT checks perturb the
        compared copy (a positive control that must be caught)."""
        groups, num_reqs, _ = ro
        _update_read_offsets_impl(ref, groups, tokens, num_reqs)
        faulted = self._vps_ro_checks_done < self._vps_ro_check_faults
        if faulted:
            ref[:1] += 1
        mismatches = (ref != self.mamba_slot_read_offsets).sum().to(torch.int64)
        # [clean mismatched slots, faulted checks that were caught]
        delta = torch.stack(
            [
                mismatches * (0 if faulted else 1),
                (mismatches > 0).to(torch.int64) * (1 if faulted else 0),
            ]
        )
        self._vps_ro_mismatches = (
            delta if self._vps_ro_mismatches is None else self._vps_ro_mismatches + delta
        )
        self._vps_ro_checks_left -= 1
        self._vps_ro_checks_done += 1
        if self._vps_ro_checks_done % 100 == 0 or self._vps_ro_checks_left == 0:
            clean, caught = self._vps_ro_mismatches.tolist()
            logger.info(
                "VPS_RO_FOLD_CHECK checks=%d clean_mismatched_slots=%d "
                "faulted_checks=%d faulted_caught=%d",
                self._vps_ro_checks_done,
                clean,
                min(self._vps_ro_checks_done, self._vps_ro_check_faults),
                caught,
            )

    def _log_vps_fallback(self, chunks: int, counts: list[int]) -> None:
        """The VPS_FALLBACK line: the [flagged, covered, uncovered] fallback row
        counts accumulated over the first `chunks` fallback chunks."""
        flagged, covered, uncovered = counts
        logger.info(
            "VPS_FALLBACK chunks=%d flagged_rows=%d covered_rows=%d "
            "uncovered_rows=%d max_rows=%d tiegap_slots=%d draws=%s",
            chunks,
            flagged,
            covered,
            uncovered,
            self._vps_fb_max,
            self._vps_tiegap,
            "candidate" if self._vps_cand_draws else "full",
        )

    def _vfy_defer_logits(
        self, planner, layout_plan, hidden_states, sample_hidden_states, logits_indices
    ) -> tuple:
        """q38 L4 VFY-ONE (execute_model): (VfyChunk, hidden_states) in place of the local logits, with
        hidden_states finalized exactly where the dispatch below finalizes it (the layout planner's
        pre-selected rows keep the chunk's hidden_states as they are)."""
        if sample_hidden_states is not None:
            return _vfy_one.VfyChunk(sample_hidden_states, None), hidden_states
        hidden_states = planner.finalize_hidden_states(hidden_states, layout_plan)
        return _vfy_one.VfyChunk(hidden_states, logits_indices), hidden_states

    def _vfy_chunk_logits(self, chunk: "_vfy_one.VfyChunk") -> torch.Tensor:
        """q38 L4 VFY-ONE: the chunk's local logits as execute_model would have computed them."""
        if chunk.indices is None:
            return self.compute_local_logits_from_hidden_states(chunk.hidden)
        return self.compute_selected_local_logits(chunk.hidden, chunk.indices)

    def _vfy_fb_draw(
        self,
        fallback_rows: int,
        sampling_generator: torch.Generator | None,
        device: torch.device,
    ) -> torch.Tensor | None:
        """q38 L4 VFY-ONE: `_vps_verify_fb`'s fallback-row draw, the same call at the same point of
        the stream (after the three stock draws)."""
        vh = self._vps_head
        assert vh is not None
        if not (self._vps_cand_draws and fallback_rows > 0):
            return None
        fb_u = torch.rand(
            (fallback_rows, vh.full_vocab),
            dtype=torch.float32,
            device=device,
            generator=sampling_generator,
        )
        seed_plan = getattr(self, "_seed_plan", None)
        if seed_plan is not None:
            _seedfix.overlay_fb(self, seed_plan, fb_u, fallback_rows)
        note = getattr(self, "_eager_shape_note", None)
        if note is not None:
            note("vps_fb_u", tuple(fb_u.shape))
        return fb_u

    def _vfy_chain(
        self,
        local_logits: torch.Tensor,
        args: tuple,
        num_active: int,
        fallback_rows: int,
        fb_u: torch.Tensor | None,
        ro: tuple | None,
        vrng=None,
    ) -> torch.Tensor:
        """q38 L4 VFY-ONE: the D83 chain from `_vps_verify_fb`'s program call on, statement for statement,
        on the uniforms `_vfy_verify` already drew (its fallback / CHECK steps): the program (with D83's
        operands when `ro`), D83's fold, the stats accumulate, the chunk count and VPS_FALLBACK line.
        q38 L4 VRNG-VPS: with `vrng` the chain's program is `_vps_verify_rng_compiled` (in-graph draws)."""
        vh = self._vps_head
        assert vh is not None
        if _l6_ab.on("sampsnap"):
            # q38 L4 v5 composition (V5COMP-BUILD): `_vps_verify_fb`'s SAMP-SNAP num_active upload.
            n_active = self._samp_snap.num_active(self, num_active)
        else:
            n_active = self._upload_unless_unchanged(
                "vps_num_active", torch.tensor([num_active], dtype=torch.int32)
            )
        if vrng is not None:
            res = _vps_verify_rng_compiled(
                local_logits,
                vh.shard_offset,
                *args[:5],
                vrng.device_counter(),
                *args[8:],
                n_active,
                fallback_rows,
                True,
                vh.full_vocab,
                *(ro or ()),
            )
            if ro is None:
                out, stats, al, nxt = res
            else:
                out, stats, ro_idx, ro_vals, al, nxt = res
                self._apply_folded_read_offsets(out, ro, ro_idx, ro_vals)
            vrng.advanced(nxt)
            vrng.add_al(al)
        elif ro is None:
            out, stats = _vps_verify_fb_compiled(
                local_logits,
                vh.shard_offset,
                *args,
                n_active,
                fallback_rows,
                self._vps_cand_draws,
                fb_u,
            )
        else:
            out, stats, ro_idx, ro_vals = _vps_verify_fb_compiled(
                local_logits,
                vh.shard_offset,
                *args,
                n_active,
                fallback_rows,
                self._vps_cand_draws,
                fb_u,
                *ro,
            )
            self._apply_folded_read_offsets(out, ro, ro_idx, ro_vals)
        stats = stats.to(torch.int64)
        self._vps_fb_stats = stats if self._vps_fb_stats is None else self._vps_fb_stats + stats
        self._vfy_fb_tick()
        return out

    def _vfy_meta_draws(self, call: tuple) -> tuple:
        """q38 L4 VRNG-VPS x VFY-ONE: `call` (a `_vfy_one_compiled` call with None draws) with meta-tensor
        stand-ins of the draws the base program takes, for its warm key (key() reads shapes / dtypes only)."""
        vh = self._vps_head
        b, t = call[3].shape[0], call[4].shape[0]
        width = vh.full_vocab
        if self._vps_cand_draws:
            from vllm_torchtpu.layers.adapter.sample import vp_sampler

            width = vh.tp_size * vp_sampler.VP_KC
        meta = lambda *shape: torch.empty(shape, dtype=torch.float32, device="meta")  # noqa: E731
        draft = call[11]
        rows = call[19]
        fb_u = meta(rows, vh.full_vocab) if (self._vps_cand_draws and rows > 0) else None
        return (*call[:8], meta(b, width), meta(*draft.shape), meta(t, width), *call[11:21], fb_u, *call[22:])

    def _vfy_rng_call(self, call: tuple, counter: torch.Tensor) -> tuple:
        """q38 L4 VRNG-VPS x VFY-ONE: a `_vfy_one_compiled` call as the `_vfy_one_rng_compiled` call: the three
        draws -> the counter; cand_draws and fb_u dropped (the counter draws are full-vocabulary)."""
        return (*call[:8], counter, *call[11:20], *call[22:])

    def _vfy_vrng_key(self, chunk, md, temps, top_k, top_p, fallback_rows: int, spec) -> tuple:
        """q38 L4 VRNG-VPS x VFY-ONE: the VRNG warm key of this VFY step, ("vfy", key of the composed program's
        call), built before the draws from the step's shapes; a step without D83's operands gets a key that is
        never warmed (the base path serves it)."""
        vh = self._vps_head
        ro_groups, ro_num_reqs = self._fused_read_offsets
        if not ro_groups or self.mamba_slot_read_offsets is None:
            return ("vfy", "no_ro")
        ro = (list(ro_groups), self._num_reqs_tensor(ro_num_reqs), self.mamba_slot_read_offsets.dtype)
        n_active = torch.empty(1, dtype=torch.int32, device="meta")
        acc = torch.empty(3, dtype=torch.int64, device="meta")
        counter = torch.empty((), dtype=torch.int32, device="meta")
        call = (
            vh, chunk.hidden, chunk.indices, md.bonus_logits_indices, md.target_logits_indices, temps, top_k, top_p,
            counter, md.draft_token_ids, md.draft_lengths, md.segment_ids, md.group_indices,
            self.rejection_sampler.synthetic_conditional_rates, self.speculative_config.num_speculative_tokens,
            self.rejection_sampler.synthetic_mode, n_active, fallback_rows, *ro, acc,
        )
        if spec is not None:
            call = (*call, spec.fn, *spec.args)
        return ("vfy",) + _vfy_one.key(*call[1:])

    def _vfy_fb_tick(self) -> None:
        """q38 L4 VFY-ONE: `_vps_verify_fb`'s chunk count and VPS_FALLBACK line, unchanged (with the
        v5 composition, V5COMP-BUILD: its T-1(i) STATS-ASYNC tail, statement for statement)."""
        self._vps_fb_chunks += 1
        pend = self._vps_fb_async
        if pend.pending:
            # q38 L4 T-1(i): earlier windows whose non-blocking copy has landed.
            for chunks, counts in pend.ready():
                self._log_vps_fallback(chunks, counts)
        every = vps_wiring.stats_every()
        if every and self._vps_fb_chunks % every == 0:
            if _l6_ab.on("statsasync"):
                # q38 L4 T-1(i) STATS-ASYNC (l6_ab lever statsasync): copy the counts
                # without blocking the host on the device; a later chunk logs the
                # same line once the copy has landed.
                pend.issue(self._vps_fb_chunks, self._vps_fb_stats)
                _l6_ab.note("statsasync", "issued")
            else:
                # Copies still in flight (from statsasync windows) are logged first, in order.
                for chunks, counts in pend.ready(wait=True):
                    self._log_vps_fallback(chunks, counts)
                self._log_vps_fallback(self._vps_fb_chunks, self._vps_fb_stats.tolist())

    def _vfy_seed_spec(self, num_reqs: int):
        """q38 L4 VFY-ONE value 2 (DH-C): the drafter's fused seed for this step's one chunk, or None."""
        vfy = self._vfy
        if vfy.mode != 2 or not vfy.seed_on(self):
            return None
        drafter = self._async_drafter
        chunks = getattr(drafter, "draft_chunks", None) or []
        if len(chunks) != 1:
            return None
        return drafter.vfy_seed_spec(chunks[0], num_reqs)

    def _vfy_verify(
        self,
        chunk: "_vfy_one.VfyChunk",
        md: SpecDecodeMetadata,
        cur_start_idx: int,
        cur_end_idx: int,
        sampling_generator: torch.Generator | None,
        fallback_rows: int,
    ) -> torch.Tensor:
        """q38 L4 VFY-ONE (runner/vfy_one.py): `_sample_spec_verify_vps` + `_vps_verify_fb` of the
        D83 chain with the local logits, the verify, D83's read-offset operands and the stats
        accumulate in ONE program (`_vfy_one_compiled`), then D83's one index_put_. The prologue
        (sampling params, the three uniform draws, the fallback rows' draw) is the D83 chain's, in the
        same order and shapes, so the random stream is unchanged. A step whose program key was never
        warmed, or with no read-offset groups, computes its logits here and runs the D83 chain on the
        same draws (counted cold / no_ro). A CHECK step runs the D83 chain for its results and the
        program beside it. Value 2 also stashes the drafter's seed outputs (`_vfy_seed`)."""
        vfy = self._vfy
        vh = self._vps_head
        assert vfy is not None and vh is not None and md.draft_token_ids is not None
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        mode = vfy.step_mode
        dtype = vfy.logits_dtype
        if dtype is None:  # no VFY warm-up ran: the D83 chain, draws included
            vfy.note("cold")
            return self._sample_spec_verify_vps(
                self._vfy_chunk_logits(chunk), md, cur_start_idx, cur_end_idx,
                sampling_generator, fallback_rows,
            )
        device = chunk.hidden.device
        padded_num_reqs = md.bonus_logits_indices.shape[0]
        vocab = vh.full_vocab
        if self._vps_cand_draws:
            from vllm_torchtpu.layers.adapter.sample import vp_sampler

            vocab = vh.tp_size * vp_sampler.VP_KC
        if self._vps_fb_path and _l6_ab.on("sampsnap"):
            # q38 L4 v5 composition (V5COMP-BUILD): `_sample_spec_verify_vps`'s SAMP-SNAP parameter uploads.
            temps, top_k, top_p = self._samp_snap.params(
                self, cur_start_idx, cur_end_idx, padded_num_reqs, dtype, device
            )
        else:
            temps, top_k, top_p = self._padded_sampling_params(
                cur_start_idx, cur_end_idx, padded_num_reqs, dtype, device
            )
        host_phases.mark("vfy_params")
        # q38 L4 VRNG-VPS x VFY-ONE (T1-NODEFER-VFY route (a)): the controller picks the uniform source
        # before the draws; with VRNG the VFY program (or, on its cold / CHECK steps, the D83 chain's
        # VRNG program) draws in-graph from the device counter and the generator is not advanced.
        vrng = getattr(self, "_vrng", None)
        # With VRNG on, the drafter's seed spec is built once, here, for the key and for the call.
        spec_early = self._vfy_seed_spec(cur_end_idx - cur_start_idx) if vrng is not None else None
        use_vrng = vrng is not None and vrng.begin(
            self,
            self._vfy_vrng_key(chunk, md, temps, top_k, top_p, fallback_rows, spec_early),
            cur_start_idx,
            cur_end_idx,
        )
        if use_vrng:
            bonus_u = accept_u = recover_u = None
        else:
            bonus_u = torch.rand(
                (padded_num_reqs, vocab),
                dtype=torch.float32,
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
                (md.target_logits_indices.shape[0], vocab),
                dtype=torch.float32,
                device=device,
                generator=sampling_generator,
            )
            seed_plan = getattr(self, "_seed_plan", None)
            if seed_plan is not None:
                _seedfix.overlay_verify(
                    self, seed_plan, bonus_u, accept_u, recover_u, cur_start_idx, cur_end_idx, md,
                    self._vps_cand_draws,
                )
                seed_plan.chunk = (cur_start_idx, cur_end_idx, md, dtype)
            note = getattr(self, "_eager_shape_note", None)
            if note is not None:
                note(
                    "vps_draws",
                    (tuple(bonus_u.shape), tuple(accept_u.shape), tuple(recover_u.shape)),
                )
        host_phases.mark("vfy_rand")
        args = (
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
        )
        ro = None
        ro_groups, ro_num_reqs = self._fused_read_offsets
        if ro_groups and self.mamba_slot_read_offsets is not None:
            ro = (
                list(ro_groups),
                self._num_reqs_tensor(ro_num_reqs),
                self.mamba_slot_read_offsets.dtype,
            )
        num_active = cur_end_idx - cur_start_idx
        fb_u = None if use_vrng else self._vfy_fb_draw(fallback_rows, sampling_generator, device)
        rng = vrng if use_vrng else None
        if vrng is not None:
            vrng.note_call(use_vrng, md, num_active)
            vrng.maybe_log()
        if ro is None:
            vfy.note("no_ro")
            return self._vfy_chain(
                self._vfy_chunk_logits(chunk), args, num_active, fallback_rows, fb_u, None, rng
            )
        if _l6_ab.on("sampsnap"):
            # q38 L4 v5 composition (V5COMP-BUILD): `_vps_verify_fb`'s SAMP-SNAP num_active upload.
            n_active = self._samp_snap.num_active(self, num_active)
        else:
            n_active = self._upload_unless_unchanged(
                "vps_num_active", torch.tensor([num_active], dtype=torch.int32)
            )
        spec = spec_early if vrng is not None else self._vfy_seed_spec(num_active)
        acc = self._vps_fb_stats
        if acc is None:
            if vfy.acc_zero is None:
                vfy.acc_zero = torch.zeros(3, dtype=torch.int64, device=device)
            acc = vfy.acc_zero
        call = (
            vh,
            chunk.hidden,
            chunk.indices,
            *args,
            n_active,
            fallback_rows,
            self._vps_cand_draws,
            fb_u,
            *ro,
            acc,
        )
        if spec is not None:
            call = (*call, spec.fn, *spec.args)
        # q38 L4 v5 composition (V5COMP-BUILD): KEYLITE x VRNG-VPS. The warm verdict is computed on the key call
        # VRNG-VPS checks (`kcall`: the meta-draw stand-ins of the draws the base program takes, with `rng`): the
        # raw `call` carries None draws, whose key is never warmed, so every VRNG step would run cold. `kcall`'s
        # key is the base program's key at the same shape, so a VRNG step and a base step share one KEYLITE memo
        # verdict correctly (the full-key audit sees equal keys).
        if rng is not None:
            # The VFY program's own key, from shape stand-ins of the draws it would take (meta tensors).
            kcall = self._vfy_meta_draws(call)
            rcall = self._vfy_rng_call(call, rng.device_counter())
        else:
            kcall = call
        # q38 L4 KEYLITE (VLLM_TPU_VPS_VFY_ONE_KEYLITE): the warm verdict from the scheduler integers.
        lite = None
        if vfy.keylite:
            lite = _vfy_one.lite_key(chunk.hidden, chunk.indices, padded_num_reqs, md, fallback_rows, ro[0], spec)
        if not vfy.warm_check(kcall, lite, mode == "check"):
            vfy.note("cold")
            local_cold = self._vfy_chunk_logits(chunk)
            return self._vfy_chain(local_cold, args, num_active, fallback_rows, fb_u, ro, rng)
        if mode == "check":
            buf = self.mamba_slot_read_offsets
            pre = buf.clone()
            local_check = self._vfy_chunk_logits(chunk)
            if rng is not None:
                # Composed CHECK: the VFY counter program against the D83 chain's VRNG program on the
                # same counter value (the chain's result serves; its counter step is kept).
                out = self._vfy_chain(local_check, args, num_active, fallback_rows, None, ro, rng)
                res = _vfy_one_rng_compiled(*rcall)
                self._vfy_check(res[:4] + res[6:], out, pre, spec)
            else:
                out = self._vfy_chain(local_check, args, num_active, fallback_rows, fb_u, ro)
                self._vfy_check(_vfy_one_compiled(*call), out, pre, spec)
            vfy.note("check")
            return out
        if rng is not None:
            res = _vfy_one_rng_compiled(*rcall)
            out, acc, ro_idx, ro_vals, al, nxt = res[:6]
            rng.advanced(nxt)
            rng.add_al(al)
            res = res[:4] + res[6:]
            vfy.note("vfy_vrng")
        else:
            # q38 L4 v6 composition (V6COMP-BUILD): K1 replaces only the eager-uniform VFY program; a VRNG step
            # (above) never reaches it, and K1 refuses the whole run while VRNG-VPS is configured (k1fuse.py).
            if (
                k1 := getattr(getattr(getattr(self, "drafter", None), "_draft_asm", None), "k1_verify", None)
            ) is not None and (res := k1(self, chunk, call, spec, num_active)) is not None:
                pass  # q38 L4 T1-K1FUSE (spec_decode/k1fuse.py): the verify and this step's draft ran as one program
            else:
                res = _vfy_one_compiled(*call)
            out, acc, ro_idx, ro_vals = res[:4]
        self._apply_folded_read_offsets(out, ro, ro_idx, ro_vals)
        self._vps_fb_stats = acc
        self._vfy_fb_tick()
        if spec is not None:
            # DH-C: the drafter's seed block takes these on full identity, if no seed input was written
            # in place since (in-place version counters of the tokens and of every seed argument).
            self._vfy_seed = (
                spec, out, tuple(res[4:]), _vfy_one.versions((out, *spec.args, *spec.base_args))
            )
        vfy.note("vfy")
        return out

    def _vfy_check(self, res: tuple, out: torch.Tensor, pre: torch.Tensor, spec) -> None:
        """VLLM_TPU_VPS_VFY_ONE_CHECK: the VFY program's outputs (`res`, on the step's own draws and
        the pre-step stats) against the D83 chain's: tokens, the accumulated stats, the read-offset
        buffer after its scatter (applied to `pre`, the pre-step copy) and, at value 2, the seed
        outputs against the seed body run on the chain's tokens. One D2H; mismatches count, and the
        next agreement keeps every rank on the D83 chain if any rank saw one."""
        vfy = self._vfy
        tokens, acc, ro_idx, ro_vals = res[:4]
        mism = (tokens != out).sum().to(torch.int64) + (acc != self._vps_fb_stats).sum().to(torch.int64)
        pre.index_put_((ro_idx,), ro_vals)
        mism = mism + (pre != self.mamba_slot_read_offsets).sum().to(torch.int64)
        if spec is not None:
            ref = spec.fn(out, *spec.args)
            if len(ref) != len(res) - 4:
                mism = mism + 1
            for a, b in zip(res[4:], ref):
                mism = mism + (a != b).sum().to(torch.int64)
        n = int(mism.item())
        vfy.check_mismatches += n
        if n:
            logger.error(
                "q38 VPS_VFY_ONE CHECK: %d mismatching entries at serving step %d (TP rank %d); the "
                "next agreement keeps every rank on the D83 chain",
                n, vfy.serving, vfy._rank(),
            )

    def _check_vps(
        self,
        out: torch.Tensor,
        local_logits: torch.Tensor,
        args: tuple,
        cur_start_idx: int,
        cur_end_idx: int,
        force_full: bool = False,
    ) -> None:
        """VLLM_TPU_VPS_CHECK: the stock fused verify on the all-gathered logits
        with the same inputs and uniforms; mismatching token positions are
        counted on device and logged. The first VLLM_TPU_VPS_CHECK_FAULT checks
        perturb the compared copy (a positive control that must be caught)."""
        # force_full (q38 L4 VRNG-VPS): the args carry full-vocabulary uniforms
        # whatever VLLM_TPU_VPS_DRAWS says, so the check runs.
        from vllm.distributed import tensor_model_parallel_all_gather

        if self._vps_cand_draws and not force_full:
            # Per-candidate draws are not the stock draws: no token identity to check.
            logger.warning_once("VLLM_TPU_VPS_CHECK: skipped under VLLM_TPU_VPS_DRAWS=candidate")
            return
        vh = self._vps_head
        assert vh is not None
        full = tensor_model_parallel_all_gather(local_logits, dim=-1)[..., : vh.full_vocab]
        topk_candidates = self._sampler_topk_candidates(cur_start_idx, cur_end_idx, None)
        ref = _verify_fused_compiled(full, *args, topk_candidates)
        faulted = self._vps_checks_done < self._vps_check_faults
        compared = out
        if faulted:
            compared = out.clone()
            compared[0, 0] = compared[0, 0] + 1
        mismatches = (compared != ref).sum().to(torch.int64)
        # [clean mismatched positions, faulted checks that were caught]
        delta = torch.stack(
            [
                mismatches * (0 if faulted else 1),
                (mismatches > 0).to(torch.int64) * (1 if faulted else 0),
            ]
        )
        self._vps_mismatches = (
            delta if self._vps_mismatches is None else self._vps_mismatches + delta
        )
        self._vps_checks_left -= 1
        self._vps_checks_done += 1
        if self._vps_checks_done % 100 == 0 or self._vps_checks_left == 0:
            clean, caught = self._vps_mismatches.tolist()
            logger.info(
                "VPS_CHECK checks=%d clean_mismatched_positions=%d "
                "faulted_checks=%d faulted_caught=%d",
                self._vps_checks_done,
                clean,
                min(self._vps_checks_done, self._vps_check_faults),
                caught,
            )

    def _check_verify_fused(self, fused: torch.Tensor, args: tuple) -> None:
        """VLLM_TPU_VERIFY_FUSED_CHECK: rerun the separate programs on the
        same inputs and uniforms, count mismatching positions on device, and
        log the running counts every 500 checks. The first
        VLLM_TPU_VERIFY_FUSED_CHECK_FAULT checks perturb the compared copy
        only (a positive control that must be caught); the rest must be
        clean."""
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
        faulted = self._verify_fused_checks_done < envs.VLLM_TPU_VERIFY_FUSED_CHECK_FAULT
        compared = fused
        if faulted:
            compared = fused.clone()
            compared[0, 0] = compared[0, 0] + 1
        mismatches = (compared != ref).sum().to(torch.int64)
        # [clean mismatched positions, faulted checks that were caught]
        delta = torch.stack(
            [mismatches * (0 if faulted else 1), (mismatches > 0).to(torch.int64) * (1 if faulted else 0)]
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
                min(self._verify_fused_checks_done, envs.VLLM_TPU_VERIFY_FUSED_CHECK_FAULT),
                caught,
                ro,
            )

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
        # q38 L4 SEEDFIX (runner/seedfix.py): requests with their own seed overwrite
        # their slices of the shared draws with their own generator's pieces (drawn
        # here, one fixed set per request and step). No seeded request: one check.
        self._seed_plan = (
            _seedfix.build_plan(self, scheduler_output)
            if self.input_batch.generators
            else None
        )
        # q38 L6-INSTR T-5 census (no-ops when off): ~ss_draft_chunks is the
        # hand-over below, which drops the previous step's DraftChunkInputs
        # (walk products, metadata objects, hidden tensors).
        host_phases.sub("ss_attrs")

        # Hand the per-chunk draft inputs to the drafter.
        if self._is_async_drafter:
            self._async_drafter.draft_chunks = state.draft_chunks
        host_phases.sub("ss_draft_chunks")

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
        assert not state.vps_chunks or (grammar_output is None and not needs_logprobs)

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
            vps_chunks = state.vps_chunks or [False] * len(state.logits_list)
            vps_fbs = state.vps_fallback or [0] * len(state.logits_list)
            for logits, num_reqs, md, mamba_indices, vps_chunk, vps_fb in zip(
                state.logits_list,
                state.num_reqs_list,
                state.spec_decode_metadata_list,
                mamba_idx_list,
                vps_chunks,
                vps_fbs,
            ):
                cur_end_idx = cur_start_idx + num_reqs
                if md is not None:
                    host_phases.sub("ss_rest")
                    host_phases.mark("sample_setup")
                    self._fused_read_offsets = (mamba_indices, num_reqs)
                    self._fused_read_offsets_applied = False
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
                            vps=vps_chunk,
                            vps_fallback=vps_fb,
                        )
                    # q38 L6 NODEFER: ~vr_post = vfy_rejection after the VFY call (~vr_draw /
                    # ~vr_call sit around the call itself, runner/l6_nodefer.py).
                    host_phases.sub("vr_post")
                    host_phases.mark("vfy_rejection")
                    combined_selected_tokens.append(next_tokens)
                    combined_selected_tokens_real_lens.append(num_reqs)
                    next_tokens_per_chunk.append(next_tokens)
                    if not self._fused_read_offsets_applied:
                        self._update_mamba_slot_read_offsets(
                            mamba_indices, next_tokens, num_reqs
                        )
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
                            if self._seed_plan is not None:
                                _seedfix.overlay_rows(
                                    self, self._seed_plan, u, cur_start_idx, cur_end_idx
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
                        if self._seed_plan is not None:
                            _seedfix.overlay_rows(
                                self, self._seed_plan, u, cur_start_idx, cur_end_idx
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

        self._seed_plan = None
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
                # q38 L4 SEEDFIX: with the flag on a partial row drew nothing (seedfix
                # build_plan), so there is nothing to rewind.
                if generator is not None and not _seedfix.enabled():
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
        if _q38_side_rt().after_sample(self, self.__dict__.get("_q38_side_hit") == 16) is None and getattr(self, "_g1_on", False):  # q38 HIX700 GDN-SIDECAR (no-op off; returns None)
            # q38 L1-G1: every chunk's read offsets are applied and the sampled-token D2H is issued; write the accepted
            # GDN checkpoint of each whole-step call (after the D2H, so the token copy never waits on the commit).
            from vllm_torchtpu.megakernel_runtime import qwen38_gdn_commit as _g1

            _g1.commit_pending(self)

        # The previous step's sampled-token copy completes only behind this
        # step's forward, so waiting on it here holds the draft's host-side
        # preparation and launch until the forward finishes. Nothing the
        # draft reads depends on the rollback it feeds (the draft seeds on
        # device; host tokens are read for partial prefills only, i.e. from
        # the prompt), so wait after the launch instead. With a KV connector
        # keep the early wait: the save below relies on it.
        defer_prev_wait = (
            self.scheduler_config.async_scheduling
            and envs.VLLM_TPU_DEFER_PREV_RESULTS_WAIT
            and not has_kv_transfer_group()
        )
        if (
            not defer_prev_wait
            and self.scheduler_config.async_scheduling
            and _l6_ab.on("defer")
            and l6_defer_ok(self, combined_selected_tokens, discard_sampled_tokens_req_indices)
        ):
            # q38 L6 lever defer: on a pure KV consumer the rollback's wait for the previous
            # step's sampled tokens moves after the draft launch (the Qwen3.5 lane runs it there
            # under its connector, Haibo Huang 38805fb21). It still precedes the connector's
            # save / poll / clear and _update_placeholder below, as the off path's early wait does.
            defer_prev_wait = True
            _l6_ab.note("defer", "deferred")
        host_phases.mark("token_d2h_bookkeeping")
        # q38 L6-S3ASYNC S3-DEFER-AR (Benliang Wang's placement, 09b6990cb, credited): the
        # forward and sampling are dispatched and the wait below holds the host until the
        # forward ends, so the step's deferred Stage-3 submit runs now. A no-op unless lever
        # s3defer deferred it in start_load_kv; the phase mark appears only then, so
        # HOSTPHASES is unchanged with the lever off.
        if self._submit_deferred_kv_loads():
            host_phases.mark("kv_load_submit")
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

        host_phases.mark("draft_propose")
        if self.__dict__.get("_vfy_seed") is not None:
            # q38 L4 VFY-ONE value 2: a seed the drafter did not take is dropped here.
            self.__dict__.pop("_vfy_seed")
            self._vfy.note("seed_unused")
        if defer_prev_wait:
            self._modify_prev_results()

        host_phases.mark("modify_prev_results")
        if self._is_dspark_pd_producer:
            assert isinstance(self.drafter, DFlashProposer)
            self.drafter.prepare_prefill_handoff()
            # Context projections are deferred TPU graphs. A hardware-only
            # barrier does not materialize their writes before Raiden reads.
            synchronize_tensors()

        if copy_state is not None and self._fence_spec_kv_under_token_copy:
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

        host_phases.sub("st_kvconn_out")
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
                )
            else:
                self._pre_async_results = None

        host_phases.sub("st_async")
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

        with self._stage_timing.host_stage("output_assembly"):
            model_runner_output = ModelRunnerOutput(
                req_ids=req_ids,
                # Snapshot of the req_id_to_index for the VLLM scheduler.
                req_id_to_index=dict(self.input_batch.req_id_to_index),
                sampled_token_ids=[],  # Filled in AsyncTPUModelRunnerOutput get_output
                logprobs=logprobs,
                prompt_logprobs_dict={req_id: None for req_id in req_ids},
                pooler_output=pooler_output,
                kv_connector_output=kv_connector_output,
            )

            async_output = AsyncTPUModelRunnerOutput(
                model_runner_output=model_runner_output,
                copy_state=copy_state,
                discard_sampled_tokens_req_indices=discard_sampled_tokens_req_indices,
            )

        host_phases.sub("st_assembly")
        if (
            not self.scheduler_config.async_scheduling
            and _pp_last_out.mode_for_runner(self) == _pp_last_out.ON
        ):
            # Last pipeline stage under synchronous scheduling: return without
            # waiting for the step. The worker's output thread waits for the
            # copy and replies; the runner commits the tokens at a later
            # execute_model (pp_last_stage_output.flush_pending).
            self.__dict__.setdefault("_pp_last_out_pending", deque()).append(
                _pp_last_out.PendingSyncOutput(
                    copy_state=copy_state,
                    request_seq_lens=request_seq_lens,
                    discard_indices=discard_sampled_tokens_req_indices,
                )
            )
            host_phases.mark("sample_tail_deferred")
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
        from vllm_torchtpu.runner.model_adapters import select_model_adapter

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
        if (
            envs.TPU_GREEDY_TOP_TOKENS
            and self._pp_is_last
            and not self.is_pooling_model
        ):
            self._greedy_head_owner = greedy_top_tokens.resolve_head_owner(
                self.model, self._dp_lockstep_enabled()
            )
        if (
            vps_wiring.verify_enabled()
            and self._pp_is_last
            and not self.is_pooling_model
            and self.speculative_config is not None
        ):
            from vllm_torchtpu.layers.adapter.sample import vp_sampler

            self._vps_head, why = vps_wiring.resolve_vps_head(
                self.model,
                vp_sampler.VP_BLOCK,
                vp_sampler.VP_KC,
                dp_lockstep=self._dp_lockstep_enabled(),
            )
            if self._vps_head is None:
                logger.warning("VLLM_TPU_VPS_VERIFY: off for this model (%s)", why)
            else:
                if envs.VLLM_TPU_VPS_INGRAPH_RNG:
                    self._vrng = _l4_samp2.VrngCtl(self.model_config.seed, self.device)
                    # q38 L4 AGREE (v5 composition, V5COMP-BUILD): VRNG-VPS agrees on the runner's engine-step clock.
                    _l4agree.register(self, self._vrng)
                logger.info(
                    "VLLM_TPU_VPS_VERIFY: verify chunks run vocabulary-parallel "
                    "(shard %d at offset %d of %d, TP%d); checks=%d faults=%d",
                    self._vps_head.shard_width,
                    self._vps_head.shard_offset,
                    self._vps_head.full_vocab,
                    self._vps_head.tp_size,
                    self._vps_checks_left,
                    self._vps_check_faults,
                )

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

        # q38 L4 LMH-STREAM stage 0 (VLLM_TPU_LMH_HIDDEN_MAJOR_DRAFT / _VERIFY, default off;
        # PR 2821's TPU_LM_HEAD_HIDDEN_MAJOR): after the drafter, which borrows the target's
        # head module, and before any program traces either head.
        if (
            envs.VLLM_TPU_LMH_HIDDEN_MAJOR_DRAFT or envs.VLLM_TPU_LMH_HIDDEN_MAJOR_VERIFY
        ) and self._pp_is_last and not self.is_pooling_model:
            runner_utils.arm_lm_head_hidden_major(
                self.model,
                self._async_drafter.draft_model if self._is_async_drafter else None,
                draft=envs.VLLM_TPU_LMH_HIDDEN_MAJOR_DRAFT,
                verify=envs.VLLM_TPU_LMH_HIDDEN_MAJOR_VERIFY,
            )

        # After the drafter, so its MTP layer is armed too.
        if envs.FUSED_MOE_DECODE_KERNEL:
            from vllm_torchtpu.layers.adapter.fused_moe_decode import arm_runner_models

            arm_runner_models(self)

        # q38 AR-FIX (VLLM_TPU_DECODE_TP_AR, default off): a no-op unless set; raises if set and it cannot arm.
        from vllm_torchtpu.layers.adapter import tp_ar_decode

        tp_ar_decode.arm(self)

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
            set_forward_context(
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
        pcp = self.parallel_config.prefill_context_parallel_size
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
                        logger.info(
                            "  -- num_tokens: %d, logits rows: %d", num_tokens, length
                        )

    def _precompile_compute_logits_from_hidden_states(self) -> None:
        hsize = self.model_config.get_hidden_size()
        with self._precompile_timed("compute_logits_from_hidden_states"):
            for num_reqs in self.num_reqs_paddings:
                dummy_hidden = torch.zeros(
                    (num_reqs, hsize),
                    dtype=self._hidden_states_dtype,
                ).to(self.device)
                out = self.compute_logits_from_hidden_states(dummy_hidden)
                synchronize_tensors(out)
                logger.info("  -- num_seqs: %d", num_reqs)

    def _precompile_compute_top_tokens(self) -> None:
        if self._greedy_head_owner is None:
            return
        hsize = self.model_config.get_hidden_size()
        with self._precompile_timed("compute_selected_top_tokens"):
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
        with self._precompile_timed("compute_top_tokens_from_hidden_states"):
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
                # q38 L4 SEEDFIX: the seeded-row overlay of `u` at this bucket.
                _seedfix.warm_rows(self, num_reqs, dummy_logits.shape[-1])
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
        # VLLM_TPU_SPEC_VERIFY_PRECOMPILE_MAX_SEQS=N (0 = off): warm only the
        # buckets up to N requests (precompile only; max_num_seqs is unchanged,
        # so a larger request count compiles lazily at serve time).
        max_reqs = self.max_num_reqs
        cap = int(envs.VLLM_TPU_SPEC_VERIFY_PRECOMPILE_MAX_SEQS or 0)
        if cap > 0:
            max_reqs = min(max_reqs, cap)
        # The request bucket that covers max_reqs (a step with up to max_reqs
        # requests pads to it), so the cap never drops a reachable bucket.
        req_bucket = next(
            (b for b in self.num_reqs_paddings if b >= max_reqs),
            self.num_reqs_paddings[-1],
        )
        # VLLM_TPU_SPEC_VERIFY_PRECOMPILE_SERVED_ONLY (0 = off): warm only the
        # verify program a non-greedy, no-logprobs, no-grammar step runs: the
        # VPS verify at its in-range fallback width when a VPS head exists,
        # else the fused verify. The greedy and separate sampling programs (and
        # the fused verify under VPS) then compile lazily if a greedy, logprobs
        # or grammar step, or a VPS chunk needing fallback rows, ever arrives.
        # With neither VPS nor the fused verify the knob does nothing (the
        # separate sampler is the served path). Precompile only.
        vps_on = getattr(self, "_vps_head", None) is not None
        served_only = bool(envs.VLLM_TPU_SPEC_VERIFY_PRECOMPILE_SERVED_ONLY)
        if served_only and not (vps_on or envs.VLLM_TPU_VERIFY_FUSED):
            logger.warning(
                "VLLM_TPU_SPEC_VERIFY_PRECOMPILE_SERVED_ONLY needs a VPS head or "
                "VLLM_TPU_VERIFY_FUSED; warming every verify program"
            )
            served_only = False
        if served_only:
            logger.info(
                "SPEC_VERIFY_PRECOMPILE_SERVED_ONLY: warming %s only",
                "the VPS verify at its served fallback width" if vps_on else "the fused verify",
            )
        max_logits_len = _get_padded_token_len(
            self.num_tokens_paddings,
            min(max_reqs * (k + 1), self.num_tokens_paddings[-1]),
        )
        seed_fb_rows = (
            vps_wiring.fallback_variants(self._vps_fb_max, self._vps_tiegap)
            if vps_on and getattr(self, "_vps_cand_draws", False)
            else ()
        )
        with self._precompile_timed("rejection_sampler"):
            for num_tokens in self.num_tokens_paddings:
                if num_tokens > max_logits_len:
                    break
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
                for num_reqs in self.num_reqs_paddings:
                    if num_reqs > req_bucket:
                        break
                    if not self._spec_verify_bucket_reachable(num_tokens, num_reqs):
                        continue
                    # q38 L4 SEEDFIX: the seeded-row overlay's eager programs at this
                    # bucket (no-op with VLLM_TPU_SEEDED_SAMPLING off).
                    _seedfix.warm_bucket(self, num_tokens, num_reqs, seed_fb_rows)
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
                    if not served_only:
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
                    if not (served_only and vps_on):
                        # The separate non-greedy sampler and the fused verify
                        # read it; the VPS verify draws its own.
                        warm_recover_u = torch.zeros(
                            (num_tokens, self.vocab_size),
                            dtype=torch.float32,
                        ).to(self.device)
                    if not served_only:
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
                        if blocks := self._topk_candidate_blocks():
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
                    if envs.VLLM_TPU_VERIFY_FUSED and not (served_only and vps_on):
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
                    if vps_on:
                        self._precompile_vps_verify(
                            dummy_logits,
                            bonus_logits_indices,
                            target_logits_indices,
                            draft_token_ids,
                            draft_lengths,
                            segment_ids,
                            group_indices,
                            warm_accept_u,
                            served_only=served_only,
                        )
                    logger.info(
                        "  -- padded_logits_length: %d, num_seqs: %d",
                        num_tokens,
                        num_reqs,
                    )
                    if num_reqs >= min(num_tokens, self.max_num_reqs):
                        break
            full_draft = (
                self._spec_verify_full_draft_pairs(
                    max_reqs, req_bucket, max_logits_len, served_only, vps_on
                )
                if getattr(envs, "VLLM_TPU_SPEC_VERIFY_PRECOMPILE_FULL_DRAFT_MAX_SEQS", 0)
                else ()
            )
            for num_tokens, num_reqs in full_draft:
                _seedfix.warm_bucket(self, num_tokens, num_reqs, seed_fb_rows)
                self._precompile_vps_verify(
                    torch.zeros(
                        (num_tokens, self.vocab_size), dtype=self._hidden_states_dtype
                    ).to(self.device),
                    torch.zeros(num_reqs, dtype=torch.int32).to(self.device),
                    torch.zeros(num_tokens, dtype=torch.int32).to(self.device),
                    torch.zeros(num_tokens, dtype=torch.int32).to(self.device),
                    torch.zeros(num_reqs, dtype=torch.int32).to(self.device),
                    torch.zeros(num_tokens, dtype=torch.int64).to(self.device),
                    torch.zeros(num_tokens, dtype=torch.int32).to(self.device),
                    torch.zeros(num_tokens, dtype=torch.float32).to(self.device),
                    served_only=True,
                )
                logger.info(
                    "  -- full-draft VPS verify: padded_logits_length: %d, num_seqs: %d",
                    num_tokens,
                    num_reqs,
                )

    def _spec_verify_full_draft_pairs(
        self,
        max_reqs: int,
        req_bucket: int,
        max_logits_len: int,
        served_only: bool,
        vps_on: bool,
    ) -> list[tuple[int, int]]:
        """q38 L4 EAGER-FIX E-d (VLLM_TPU_SPEC_VERIFY_PRECOMPILE_FULL_DRAFT_MAX_SEQS=N):
        the (padded_logits_length, padded_num_reqs) pairs a step of n in
        (max_reqs, N] live requests with every draft (n * (K+1) logits) lands
        in, minus those the capped sweep already warmed. Only under SERVED_ONLY
        with a VPS head, where a bucket's served verify is exactly
        `_precompile_vps_verify` (same dtypes as the sweep's dummies)."""
        n_max = min(
            int(envs.VLLM_TPU_SPEC_VERIFY_PRECOMPILE_FULL_DRAFT_MAX_SEQS or 0),
            self.max_num_reqs,
        )
        if n_max <= max_reqs:
            return []
        if not (served_only and vps_on):
            logger.warning(
                "VLLM_TPU_SPEC_VERIFY_PRECOMPILE_FULL_DRAFT_MAX_SEQS needs "
                "SPEC_VERIFY_PRECOMPILE_SERVED_ONLY and a VPS head; ignored"
            )
            return []
        assert self.speculative_config is not None
        k = self.speculative_config.num_speculative_tokens
        pairs = set()
        for n in range(max_reqs + 1, n_max + 1):
            num_tokens = _get_padded_token_len(
                self.num_tokens_paddings, min(n * (k + 1), self.num_tokens_paddings[-1])
            )
            num_reqs = _get_padded_num_reqs_with_upper_limit(n, self.max_num_reqs)
            if num_tokens <= max_logits_len and num_reqs <= req_bucket:
                continue  # the capped sweep warmed it
            if self._spec_verify_bucket_reachable(num_tokens, num_reqs):
                pairs.add((num_tokens, num_reqs))
        return sorted(pairs)

    def _precompile_vps_verify(
        self,
        dummy_logits: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        target_logits_indices: torch.Tensor,
        draft_token_ids: torch.Tensor,
        draft_lengths: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        warm_accept_u: torch.Tensor,
        served_only: bool = False,
    ) -> None:
        """VLLM_TPU_VPS_VERIFY (PD DEC-FB-2 warm-up): the VPS verify program at
        one (padded_logits_length, padded_num_reqs) bucket, at the dtypes
        `_sample_spec_verify_vps` passes: today's `_vps_verify_compiled`, or
        with the fallback / draw flags `_vps_verify_fb_compiled` at every
        fallback row count the chunk dispatch can pick."""
        from vllm_torchtpu.layers.adapter.sample import vp_sampler

        vh = self._vps_head
        assert vh is not None
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        num_reqs = bonus_logits_indices.shape[0]
        width = vh.tp_size * vp_sampler.VP_KC if self._vps_cand_draws else vh.full_vocab
        local = torch.zeros(
            (dummy_logits.shape[0], vh.shard_width), dtype=dummy_logits.dtype
        ).to(self.device)
        temps = torch.ones((num_reqs, 1), dtype=dummy_logits.dtype).to(self.device)
        top_k = torch.zeros((num_reqs, 1), dtype=torch.int32).to(self.device)
        top_p = torch.ones((num_reqs, 1), dtype=torch.float32).to(self.device)
        bonus_u = torch.zeros((num_reqs, width), dtype=torch.float32).to(self.device)
        recover_u = torch.zeros(
            (target_logits_indices.shape[0], width), dtype=torch.float32
        ).to(self.device)
        args = (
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
            self.speculative_config.num_speculative_tokens,
            self.rejection_sampler.synthetic_mode,
        )
        # q38 L4 D83: with the read-offset fold on, only the fold variant runs.
        fold = (
            self._vps_ro_fold_warmup_args() if getattr(self, "_vps_ro_fold", False) else []
        )
        if not self._vps_fb_path:
            if not fold:
                synchronize_tensors(_vps_verify_compiled(local, vh.shard_offset, *args))
            for ro in fold:
                out, ro_idx, ro_vals = _vps_verify_compiled(
                    local, vh.shard_offset, *args, *ro
                )
                synchronize_tensors(out)
                self._warm_folded_scatter(ro_idx, ro_vals)
            if getattr(envs, "VLLM_TPU_VPS_WARM_DRAWS", 0):
                self._warm_vps_draws(
                    num_reqs, draft_token_ids, target_logits_indices, width, ()
                )
            if getattr(self, "_vrng", None) is not None:
                for ro in fold or [None]:
                    self._precompile_vps_vrng(local, args, num_reqs, 0, ro)
            return
        n_active = torch.tensor([num_reqs], dtype=torch.int32).to(self.device)
        variants = vps_wiring.fallback_variants(self._vps_fb_max, self._vps_tiegap)
        if served_only:
            # The width a step whose every request has an in-range top_k gets
            # (need 0, as `_vps_fallback_rows` computes it); others compile lazily.
            served = vps_wiring.fallback_slots(
                0, self._vps_tiegap, max(self._vps_fb_max, self._vps_tiegap)
            )
            variants = [v for v in variants if v == served]
        for rows in variants:
            fb_u = None
            if self._vps_cand_draws and rows > 0:
                fb_u = torch.zeros((rows, vh.full_vocab), dtype=torch.float32).to(
                    self.device
                )
            for ro in fold:
                out, stats, ro_idx, ro_vals = _vps_verify_fb_compiled(
                    local,
                    vh.shard_offset,
                    *args,
                    n_active,
                    rows,
                    self._vps_cand_draws,
                    fb_u,
                    *ro,
                )
                synchronize_tensors(out)
                synchronize_tensors(stats)
                self._warm_folded_scatter(ro_idx, ro_vals)
            if not fold:
                out, stats = _vps_verify_fb_compiled(
                    local,
                    vh.shard_offset,
                    *args,
                    n_active,
                    rows,
                    self._vps_cand_draws,
                    fb_u,
                )
                synchronize_tensors(out)
                synchronize_tensors(stats)
            # EAGER-FIX E-b's draws run at every fallback width with the fold on
            # or off (q38 L4 D83 on the stack: a `continue` here skipped them).
            if getattr(envs, "VLLM_TPU_VPS_WARM_DRAWS", 0):
                self._warm_vps_draws(
                    num_reqs,
                    draft_token_ids,
                    target_logits_indices,
                    width,
                    ((rows, vh.full_vocab),) if self._vps_cand_draws and rows > 0 else (),
                )
            if getattr(self, "_vrng", None) is not None:
                for ro in fold or [None]:
                    self._precompile_vps_vrng(local, args, num_reqs, rows, ro)

    def _precompile_vps_vrng(
        self, local: torch.Tensor, args: tuple, num_reqs: int, rows: int, ro: tuple | None
    ) -> None:
        """q38 L4 VRNG-VPS warm-up (SAB dual-path): the D83 chain's VRNG program beside the base program
        just warmed, at the same bucket, fallback width and read-offset operands, with a dummy counter
        (the serving counter is never touched); the shape key is recorded so serving runs the VRNG
        program only at warmed keys."""
        vrng = self._vrng
        vh = self._vps_head
        assert vrng is not None and vh is not None
        counter = torch.zeros((), dtype=torch.int32).to(self.device)
        n_active = torch.tensor([num_reqs], dtype=torch.int32).to(self.device)
        res = _vps_verify_rng_compiled(
            local,
            vh.shard_offset,
            *args[:5],
            counter,
            *args[8:],
            n_active,
            rows,
            self._vps_fb_path,
            vh.full_vocab,
            *(ro or ()),
        )
        synchronize_tensors(res)
        extra = () if ro is None else _vfy_one.key(ro[0], ro[2])
        vrng.warm_key(
            vrng.key(local, num_reqs, args[1].shape[0], tuple(args[8].shape), self._vps_fb_path, rows, extra)
        )

    def _warm_vps_draws(
        self,
        num_reqs: int,
        draft_token_ids: torch.Tensor,
        target_logits_indices: torch.Tensor,
        width: int,
        fb_shapes: tuple,
    ) -> None:
        """q38 L4 EAGER-FIX E-b (VLLM_TPU_VPS_WARM_DRAWS=N): issue a served step's
        eager uniform draws at this bucket N times, in the serving order (bonus,
        accept, recover, then fb_u), with the shapes, dtype and device
        `_sample_spec_verify_vps` / `_vps_verify_fb` use, so torch_tpu compiles
        their eager programs before serving. The draws use a scratch generator
        (the device RNG state is a runtime input of the eager program, so the
        program is the generator's, not the stream's); the sampling generator is
        never touched, so the served random stream is unchanged. N > 1 covers
        the state-materialization phases (torch_tpu materializes the generator
        state every 4 updates, and a served step makes 3 or 4 draws)."""
        rounds = envs.VLLM_TPU_VPS_WARM_DRAWS
        if not rounds:
            return
        gen = self.__dict__.get("_vps_warm_generator")
        if gen is None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(0)
            self._vps_warm_generator = gen
        shapes = (
            (num_reqs, width),
            tuple(draft_token_ids.shape),
            (target_logits_indices.shape[0], width),
            *fb_shapes,
        )
        for _ in range(rounds):
            draws = [
                torch.rand(shape, dtype=torch.float32, device=self.device, generator=gen)
                for shape in shapes
            ]
            synchronize_tensors(draws)

    def _read_offset_fold_geometry(self) -> tuple[int, list[int]]:
        """q38 L4 D83 warm-up: (number of slot tensors, widths) of the slot
        groups sample_tokens hands the post-verify read-offset update (its
        `mamba_indices`). The compact pool passes its one shared slot tensor;
        the unified pool one state-block tensor per mamba group builder (each
        appends to ctx.unified_mamba_state_indices during the metadata build).
        The width is the metadata walk's target_num_reqs (`_prepare_inputs`):
        num_reqs_max_model_len, and num_reqs_most_model_len as well when
        VLLM_TPU_MOST_MODEL_LEN is set."""
        if self._has_mamba_state:
            num_groups = 1
        else:
            num_groups = sum(
                1
                for group_list in self.attn_groups
                for group in group_list
                if group.metadata_builders[0].is_mamba_group
            )
        widths = {self.num_reqs_max_model_len}
        if self.most_model_len is not None and self.num_reqs_most_model_len is not None:
            widths.add(self.num_reqs_most_model_len)
        return num_groups, sorted(widths)

    def _vps_ro_fold_warmup_args(self) -> list[tuple]:
        """q38 L4 D83 warm-up (VLLM_TPU_VPS_FUSED_READ_OFFSETS on): one `ro`
        tuple (as `_sample_spec_verify_vps` builds it) per width of
        `_read_offset_fold_geometry`, with distinct int32 zero slot tensors
        (dynamo specializes on aliased list entries, so one tensor repeated
        would warm a graph serving never calls). Empty when there is no read
        offset buffer or no mamba group feeds the update (serving then runs the
        plain variant)."""
        if self.mamba_slot_read_offsets is None:
            return []
        num_groups, widths = self._read_offset_fold_geometry()
        if num_groups == 0:
            return []
        out = []
        for width in widths:
            groups = [
                torch.zeros(width, dtype=torch.int32).to(self.device)
                for _ in range(num_groups)
            ]
            out.append(
                (groups, self._num_reqs_tensor(1), self.mamba_slot_read_offsets.dtype)
            )
            self._vps_ro_warmed.add((num_groups, width))
        return out

    def _warm_folded_scatter(self, indices: torch.Tensor, offsets: torch.Tensor) -> None:
        """q38 L4 D83 warm-up: compile the fold's eager index_put_ at this shape.
        It writes zeros at the warm-up groups' slots, all the null slot 0 (whose
        offset is 0 regardless, as `_reset_read_offsets_impl` relies on), so no
        live read offset changes."""
        assert self.mamba_slot_read_offsets is not None
        self.mamba_slot_read_offsets.index_put_((indices,), torch.zeros_like(offsets))
        synchronize_tensors(self.mamba_slot_read_offsets)

    def _vfy_precompile(self) -> None:
        """q38 L4 VFY-ONE warm-up: `_vfy_one_compiled` at every steady decode shape (n live requests
        with K drafts each, n = 1 .. max_num_reqs: hidden and logits rows T = the token bucket of
        n * (K + 1), B = the request bucket of n), at every fallback width the VPS warm-up compiles,
        every read-offset width, with and without the drafter's seed (value 2's variant is warmed at
        value 1 too, so the seed is switched on by value). Each call's key is recorded; serving runs a
        VFY program only at a recorded key. The D83 chain stays warmed by its own precompile."""
        vfy = self.__dict__.get("_vfy")
        if vfy is None or vfy.static(self):
            return
        from vllm_torchtpu.layers.adapter.sample import vp_sampler

        vh = self._vps_head
        assert vh is not None and self.rejection_sampler is not None
        assert self.speculative_config is not None
        k = self.speculative_config.num_speculative_tokens
        hsize = self.model_config.get_hidden_size()
        hdt = self._hidden_states_dtype
        dev = self.device
        # The local logits' dtype, from the program the D83 chain runs (warmed at this shape).
        probe = self.compute_selected_local_logits(
            torch.zeros((self.num_tokens_paddings[0], hsize), dtype=hdt).to(dev),
            torch.zeros(self.num_reqs_paddings[0], dtype=torch.int32).to(dev),
        )
        vfy.logits_dtype = probe.dtype
        vfy.acc_zero = torch.zeros(3, dtype=torch.int64).to(dev)
        width = vh.tp_size * vp_sampler.VP_KC if self._vps_cand_draws else vh.full_vocab
        variants = vps_wiring.fallback_variants(self._vps_fb_max, self._vps_tiegap)
        if envs.VLLM_TPU_SPEC_VERIFY_PRECOMPILE_SERVED_ONLY:
            served = vps_wiring.fallback_slots(
                0, self._vps_tiegap, max(self._vps_fb_max, self._vps_tiegap)
            )
            variants = [v for v in variants if v == served]
        num_groups, ro_widths = self._read_offset_fold_geometry()
        seed_on = vfy.seed_on(self)
        drafter = self._async_drafter if seed_on else None
        buf_dtype = self.mamba_slot_read_offsets.dtype
        rss0 = _vfy_rss_bytes()
        rates = self.rejection_sampler.synthetic_conditional_rates
        vrng = getattr(self, "_vrng", None)
        vrng_counter = torch.zeros((), dtype=torch.int32).to(dev) if vrng is not None else None
        vrng_programs = 0
        # The same request range the VPS verify sweep warms: VLLM_TPU_SPEC_VERIFY_PRECOMPILE_MAX_SEQS caps
        # it, E-d's _FULL_DRAFT_MAX_SEQS extends it; a step beyond runs the D83 chain (counted cold).
        n_max = self.max_num_reqs
        cap = int(getattr(envs, "VLLM_TPU_SPEC_VERIFY_PRECOMPILE_MAX_SEQS", 0) or 0)
        if cap > 0:
            n_max = min(n_max, max(cap, int(
                getattr(envs, "VLLM_TPU_SPEC_VERIFY_PRECOMPILE_FULL_DRAFT_MAX_SEQS", 0) or 0)))
        # q38 STALL-HUNT (VLLM_TPU_VFY_WARM_ALIAS): warm the seed variant with serving's draft_lengths aliasing.
        warm_alias = bool(getattr(envs, "VLLM_TPU_VFY_WARM_ALIAS", False))
        alias_counts = [0, 0]  # seed warm-up calls aliased, seed warm-up calls
        with self._precompile_timed("q38 VFY-ONE verify programs"):
            for n in range(1, n_max + 1):
                T = _get_padded_token_len(
                    self.num_tokens_paddings, min(n * (k + 1), self.num_tokens_paddings[-1])
                )
                B = _get_padded_num_reqs_with_upper_limit(n, self.max_num_reqs)
                hidden = torch.zeros((T, hsize), dtype=hdt).to(dev)
                idx = torch.zeros(T, dtype=torch.int32).to(dev)
                args = (
                    torch.zeros(B, dtype=torch.int32).to(dev),
                    torch.zeros(T, dtype=torch.int32).to(dev),
                    torch.ones((B, 1), dtype=vfy.logits_dtype).to(dev),
                    torch.zeros((B, 1), dtype=torch.int32).to(dev),
                    torch.ones((B, 1), dtype=torch.float32).to(dev),
                    torch.zeros((B, width), dtype=torch.float32).to(dev),
                    torch.zeros(T, dtype=torch.float32).to(dev),
                    torch.zeros((T, width), dtype=torch.float32).to(dev),
                    torch.zeros(T, dtype=torch.int32).to(dev),
                    torch.zeros(B, dtype=torch.int32).to(dev),
                    torch.zeros(T, dtype=torch.int64).to(dev),
                    torch.zeros(T, dtype=torch.int32).to(dev),
                    rates,
                    k,
                    self.rejection_sampler.synthetic_mode,
                )
                n_active = torch.tensor([n], dtype=torch.int32).to(dev)
                for rows in variants:
                    fb_u = None
                    if self._vps_cand_draws and rows > 0:
                        fb_u = torch.zeros((rows, vh.full_vocab), dtype=torch.float32).to(dev)
                    for ro_w in ro_widths:
                        if n > ro_w:
                            continue  # a metadata walk of width ro_w holds at most ro_w requests
                        groups = [
                            torch.zeros(ro_w, dtype=torch.int32).to(dev)
                            for _ in range(num_groups)
                        ]
                        call = (
                            vh, hidden, idx, *args, n_active, rows, self._vps_cand_draws, fb_u,
                            groups, self._num_reqs_tensor(1), buf_dtype, vfy.acc_zero,
                        )
                        calls = [call]
                        if drafter is not None:
                            spec = drafter.vfy_seed_warm_spec(T, B, ro_w, n)
                            if spec is not None:
                                if warm_alias:
                                    # q38 STALL-HUNT: the seed's num_draft is this call's draft_lengths, as in serving.
                                    spec, aliased = _vfy_warm_alias(spec, args[9])
                                    alias_counts[0] += int(aliased)
                                    alias_counts[1] += 1
                                calls.append((*call, spec.fn, *spec.args))
                        for c in calls:
                            kk = _vfy_one.key(*c[1:])
                            if kk in vfy.warm:
                                continue
                            synchronize_tensors(_vfy_one_compiled(*c))
                            vfy.warm.add(kk)
                            vfy.programs += 1
                            if vrng is not None:
                                # q38 L4 VRNG-VPS x VFY-ONE: the composed program at the same key, with a
                                # dummy counter (the serving counter is never touched).
                                rc = self._vfy_rng_call(c, vrng_counter)
                                synchronize_tensors(_vfy_one_rng_compiled(*rc))
                                vrng.warm_key(("vfy",) + _vfy_one.key(*rc[1:]))
                                vrng_programs += 1
        rss1 = _vfy_rss_bytes()
        if rss0 is not None and rss1 is not None:
            vfy.rss = [rss1 - rss0, vfy.programs]
        if warm_alias:
            logger.info(
                "q38 VFY_WARM_ALIAS: %d of %d seed warm-up calls take the verify's draft_lengths as num_draft "
                "(serving's aliasing) (TP rank %d)", alias_counts[0], alias_counts[1], vfy._rank(),
            )
        if vrng is not None:
            logger.info("q38 VRNG-VPS x VFY-ONE warm-up: %d composed programs (TP rank %d)", vrng_programs, vfy._rank())
        logger.info(
            "q38 VPS_VFY_ONE warm-up: %d programs (seed variant %s), logits dtype %s, RSS delta %s "
            "MiB (TP rank %d)",
            vfy.programs, "on" if drafter is not None else "off (%s)" % vfy.seed_reason,
            vfy.logits_dtype,
            "%.1f" % ((rss1 - rss0) / 2**20) if rss0 is not None and rss1 is not None else "n/a",
            vfy._rank(),
        )

    def _precompile_compute_local_logits(self) -> None:
        """VLLM_TPU_VPS_VERIFY (PD DEC-FB-2 warm-up): the shard-logits programs
        at the buckets `_precompile_compute_selected_logits` warms."""
        if getattr(self, "_vps_head", None) is None:
            return
        hsize = self.model_config.get_hidden_size()
        grad = (
            torch.no_grad()
            if envs.VLLM_TPU_WARM_SPEC_LOGITS_LENGTHS
            else contextlib.nullcontext()
        )
        with self._precompile_timed("compute_selected_local_logits"), grad:
            for num_tokens in self.num_tokens_paddings:
                dummy_hidden = torch.zeros(
                    (num_tokens, hsize),
                    dtype=self._hidden_states_dtype,
                ).to(self.device)
                for num_reqs in self.num_reqs_paddings:
                    indices = torch.zeros(num_reqs, dtype=torch.int32).to(self.device)
                    out = self.compute_selected_local_logits(dummy_hidden, indices)
                    synchronize_tensors(out)
                    if num_reqs >= min(num_tokens, self.max_num_reqs):
                        break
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
                        out = self.compute_selected_local_logits(dummy_hidden, indices)
                        synchronize_tensors(out)
        if not _get_sequence_layout_planner_for_runner(
            self
        ).uses_selected_logits_hidden_states:
            return
        with self._precompile_timed("compute_local_logits_from_hidden_states"):
            for num_reqs in self.num_reqs_paddings:
                dummy_hidden = torch.zeros(
                    (num_reqs, hsize),
                    dtype=self._hidden_states_dtype,
                ).to(self.device)
                out = self.compute_local_logits_from_hidden_states(dummy_hidden)
                synchronize_tensors(out)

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
        for topk_candidates in candidates:
            if fold_ro:
                synchronize_tensors(
                    _verify_fused_compiled(
                        dummy_logits,
                        bonus_logits_indices,
                        target_logits_indices,
                        temps,
                        top_k,
                        top_p,
                        bonus_u,
                        warm_accept_u,
                        warm_recover_u,
                        draft_token_ids,
                        draft_lengths,
                        segment_ids,
                        group_indices,
                        self.rejection_sampler.synthetic_conditional_rates,
                        self.speculative_config.num_speculative_tokens,
                        self.rejection_sampler.synthetic_mode,
                        topk_candidates,
                        self._num_reqs_tensor(1),
                    )
                )
                continue
            out = _verify_fused_compiled(
                dummy_logits,
                bonus_logits_indices,
                target_logits_indices,
                temps,
                top_k,
                top_p,
                bonus_u,
                warm_accept_u,
                warm_recover_u,
                draft_token_ids,
                draft_lengths,
                segment_ids,
                group_indices,
                self.rejection_sampler.synthetic_conditional_rates,
                self.speculative_config.num_speculative_tokens,
                self.rejection_sampler.synthetic_mode,
                topk_candidates,
            )
            synchronize_tensors(out)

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
        self._precompile_compute_local_logits()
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
            if getattr(self, "_g1_on", False):
                # q38 L1-G1: compile the commit and the full flush per whole-step bucket now, not mid-serving.
                from vllm_torchtpu.megakernel_runtime import qwen38_gdn_commit as _g1

                _g1.precompile(self)
            if envs.VLLM_TPU_MK_DRAFT_ATTN:
                # q38 L1-H3: the MTP draft's fused-loop attention kernel (after bind_and_warmup attached the tail,
                # before the draft is traced).
                from vllm_torchtpu.megakernel_runtime.qwen38_draft_attn import attach_draft_attn

                attach_draft_attn(self, self._megakernel)
        if self.enforce_eager:
            return
        with self.maybe_setup_dummy_loras(self.lora_config):
            with self._precompile_timed("model backbone"):
                self._precompile_backbone()

            self._precompile_sampling_subgraphs()
            self._precompile_pooler_subgraphs()
            self._precompile_mamba_rollback_helpers()
            self._precompile_spec_tail()
            precompile_inputs = getattr(
                self.model_adapter, "precompile_fused_inputs", None
            )
            if precompile_inputs is not None:
                with self._precompile_timed("fused model-adapter inputs"):
                    precompile_inputs(
                        self.num_tokens_paddings,
                        (self.num_reqs_max_model_len, self.num_reqs_most_model_len),
                    )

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
                if self.__dict__.get("_vfy") is not None:
                    # q38 L4 VFY-ONE: its verify programs beside the D83 chain's.
                    self._vfy_precompile()
                self._precompile_spec_logprobs()
                # The isolated precompiles above emit standalone fused
                # programs; the real per-step propose+verify+sampling
                # dispatch fuses them differently, so the first real
                # request would otherwise compile new graphs. Warm those
                # through the real two-phase spec-decode path.
                self._warmup_spec_decode()
                if _decode_carry.flag_set():
                    # q38 L6 lever carry: its program at every shape the fused
                    # program warmed, so an A/B window never compiles it live.
                    with self._precompile_timed("L6 decode carry"):
                        _decode_carry.precompile(self)
                if _adapt_carry.flag_set():
                    # q38 L6 lever adcarry: both merged programs at every shape
                    # the fused program warmed; serving never compiles them.
                    with self._precompile_timed("L6 adapt carry"):
                        _adapt_carry.precompile(self)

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
        pcp = max(1, int(self.parallel_config.prefill_context_parallel_size))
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
        block_ids_per_group, max_nblk = mtp_prefill_warmup_block_ids(
            self.kv_cache_config.kv_cache_groups, self.vllm_config, max_pos, self.max_model_len, top
        )
        if top <= max_nblk + 1:
            raise RuntimeError(
                "MTP prefill warmup has not enough KV blocks for its "
                f"synthetic request: num_blocks={top}, required>{max_nblk + 1}"
            )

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

    def _precompile_spec_tail(self) -> None:
        """VLLM_TPU_SPEC_TAIL_COMPILED: compile the one-chunk spec tail for
        every live request count (exact-count drafts, the sampler's padded
        rows), so serving never compiles it."""
        if not (
            envs.VLLM_TPU_SPEC_TAIL_COMPILED
            and self.speculative_config
            and self.scheduler_config.async_scheduling
        ):
            return
        k = self.speculative_config.num_speculative_tokens
        bound = self.max_num_reqs * (1 + k)
        bucketed = getattr(getattr(self, "drafter", None), "bucketed_drafts", False)
        with self._precompile_timed("async-spec substitution tail"):
            for num_reqs in range(1, self.max_num_reqs + 1):
                rows = _get_padded_num_reqs_with_upper_limit(num_reqs, self.max_num_reqs)
                next_tokens = torch.full((rows, k + 1), -1, dtype=torch.int32).to(
                    self.device
                )
                drafts = torch.zeros(
                    (rows if bucketed else num_reqs, k), dtype=torch.int32
                ).to(self.device)
                draft_lengths = torch.zeros(rows, dtype=torch.int32).to(self.device)
                synchronize_tensors(
                    _spec_tail_compiled(
                        next_tokens,
                        drafts,
                        draft_lengths,
                        rows if bucketed else num_reqs,
                        None if bucketed else num_reqs,
                        bound,
                        *self._spec_tail_rej_extra(),
                    )
                )

    def _precompile_mamba_rollback_helpers(self) -> None:
        """Warm the compiled rollback scatters at every bucket length.

        Mamba block-boundary crossings do not occur during the synthetic
        warmup request (unlike the reset scatter, which the real warmup
        path exercises), so without this the first real crossing would
        compile XLA mid-serving while lockstep peers wait at their next
        collective. All-zero indices write the null slot, moving no state.
        Crossings accumulate across every mamba group in a step, so the
        ladder tops out at num_groups * max_num_reqs; src and dst must be
        DISTINCT tensors or dynamo specializes the migrate graph on
        src-is-dst and the real two-tensor call retraces mid-serving.
        """
        offsets = self.mamba_slot_read_offsets
        if offsets is None:
            return
        with self._precompile_timed("mamba rollback helpers"):
            num_groups = max(
                1,
                len(self._mamba_copy_plan),
                len(self.kv_cache_config.kv_cache_groups)
                if self.kv_cache_config is not None
                else 0,
            )
            limit = self._bucket_len(num_groups * self.max_num_reqs)
            n = 8
            while n <= limit:
                src = torch.zeros(n, dtype=torch.long).to(offsets.device)
                dst = torch.zeros(n, dtype=torch.long).to(offsets.device)
                _rollback_offsets_seed_compiled(offsets, dst)
                _rollback_offsets_migrate_compiled(offsets, src, dst)
                n *= 4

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
                for greedy in (True, False):
                    if not self._warmup_one_spec_request(
                        int(P), idx=i, quiet=True, greedy=greedy
                    ):
                        # First attempt cold-compiles the draft forward; a
                        # SymInt from that cold compile can leak into the
                        # dynamic=False gather wrapper on the first bucket. Retry
                        # once now that the forward is compiled and returns
                        # concrete-shaped tensors (this attempt logs loudly if it
                        # also fails).
                        self._warmup_one_spec_request(int(P), idx=i, greedy=greedy)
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
                    self._warmup_spec_batch(
                        int(R), P_small, greedy=True, short=True, mixed=True
                    )
                    self._warmup_spec_batch(
                        int(R), P_small, greedy=False, short=True, mixed=True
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
                for R in counts:
                    self._warmup_spec_batch(R, prompt_buckets[0], greedy=True)
                    self._warmup_spec_batch(R, prompt_buckets[0], greedy=False)
                if prompt_buckets[-1] != prompt_buckets[0]:
                    for R in paddings:
                        self._warmup_spec_batch(R, prompt_buckets[-1], greedy=True)
                        self._warmup_spec_batch(R, prompt_buckets[-1], greedy=False)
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
    ) -> None:
        """Warm an nr=R decode batch: prefill R synthetic requests then decode
        them together so the multi-request fused programs are compiled.

        greedy=False routes the non-greedy (do_sampling=True) verify+sample
        fusion, which is a distinct set of programs from the greedy path."""
        from vllm.sampling_params import SamplingParams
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
        # _warmup_one_spec_request); the per-request stride uses the widest
        # group so every group's ranges stay disjoint across requests.
        group_nblks = [
            group.kv_cache_spec.max_num_blocks_per_req(self.vllm_config, max_pos)
            for group in self.kv_cache_config.kv_cache_groups
        ]
        nblk = max(group_nblks)
        top = int(self.kv_cache_config.num_blocks)
        if top <= R * nblk + 1:
            logger.warning("skip spec-decode warmup R=%d: not enough kv blocks", R)
            return
        rids = [f"__spec_warmup_b{R}_{j}__" for j in range(R)]
        mix_rid = f"__spec_warmup_b{R}_mix"
        mix_ids: list[str] = []
        sp = SamplingParams(temperature=0.0 if greedy else 1.0)
        logger.info("spec-decode warmup batch: R=%d P=%d greedy=%s", R, P, greedy)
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
                        block_ids=tuple(
                            list(range(lo, lo + g_nblk)) for g_nblk in group_nblks
                        ),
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
                mix_nblk = max(mix_nblks)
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
                                block_ids=tuple(
                                    list(range(lo, lo + g_nblk)) for g_nblk in mix_nblks
                                ),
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
        self, P: int, idx: int, quiet: bool = False, greedy: bool = True
    ) -> bool:
        """Run one synthetic spec-decode request (prefill P + decodes).

        Returns True on success, False if the warmup raised (and was caught).
        The caller retries a failed bucket once: the first attempt cold-compiles
        the draft forward, and a SymInt from that cold compile can leak into the
        dynamic=False gather wrapper on the very first bucket; the retry runs with
        the forward already compiled (returning concrete-shaped tensors).
        """
        from vllm.sampling_params import SamplingParams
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
        max_pos = min(self.max_model_len, max([P] + decode_ncts) + (1 + K))
        top = int(self.kv_cache_config.num_blocks)
        block_ids_per_group = []
        max_nblk = 0
        for group in self.kv_cache_config.kv_cache_groups:
            g_nblk = group.kv_cache_spec.max_num_blocks_per_req(
                self.vllm_config, max_pos
            )
            block_ids_per_group.append(list(range(1, 1 + g_nblk)))
            max_nblk = max(max_nblk, g_nblk)
        if top <= max_nblk + 1:
            logger.warning("skip spec-decode warmup P=%d: not enough kv blocks", P)
            return False
        block_ids = tuple(block_ids_per_group)
        sp = SamplingParams(temperature=0.0 if greedy else 1.0)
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

    def may_reinitialize_input_batch(
        self, kv_cache_config: KVCacheConfig, kernel_block_sizes: list[int]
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
        super().may_reinitialize_input_batch(kv_cache_config, kernel_block_sizes)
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

    def forward_model(
        self,
        input_ids,
        positions,
        inputs_embeds=None,
        intermediate_tensors=None,
        model_kwargs=None,
    ):
        # q38 PORT-BL HC: also kept for TPU_QWEN4_HC_DECODE_FOLD's engagement count (log-only).
        # q38 PORT-BL GDN: the lean-GDN engagement count needs the mark too. (q38 PORT-BL COMPOSE: union of both)
        q38_mk_mark = bool(
            envs.VLLM_TPU_Q38_STACK_ROUTE_COUNT
            or envs.TPU_QWEN4_HC_DECODE_FOLD
            or envs.VLLM_TPU_GDN_LEAN_GLUE3
        )
        if q38_mk_mark:
            self._q38_mk_hit = False  # q38 STACK-MARK (log-only): set when the megakernel takes this forward
        if getattr(self, "_g1_on", False):
            # q38 L1-G1: a forward never runs on uncommitted staging (multi-chunk steps, warmup / dummy runs).
            from vllm_torchtpu.megakernel_runtime import qwen38_gdn_commit as _g1

            _g1.flush_pending(self, why="forward")
        if _q38_side_rt().before_forward(self) is None and self._megakernel is not None:  # q38 HIX700 GDN-SIDECAR: set side_on (no-op off; returns None)
            extra = (
                {"model_kwargs": model_kwargs}
                if getattr(self._megakernel, "takes_model_kwargs", False)
                else {}
            )
            hit, out = self._megakernel.try_forward(
                self, input_ids, positions, inputs_embeds, intermediate_tensors, **extra
            )
            if hit and q38_mk_mark:
                self._q38_mk_hit = True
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

    def _build_padded_sampling_params(
        self,
        cur_start_idx: int,
        cur_end_idx: int,
        logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._padded_sampling_params(
            cur_start_idx, cur_end_idx, logits.shape[0], logits.dtype, logits.device
        )

    def _padded_sampling_params(
        self,
        cur_start_idx: int,
        cur_end_idx: int,
        padded_num_reqs: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Stage [padded_num_reqs] on CPU with neutral padding, then use one
        # fixed-shape H2D copy per tensor to keep decode shape-stable.
        num_active_reqs = cur_end_idx - cur_start_idx
        temps_cpu = torch.ones(padded_num_reqs, dtype=dtype)
        top_k_cpu = torch.zeros(padded_num_reqs, dtype=torch.int32)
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
                self._upload_unless_unchanged("sampling_top_k", top_k_cpu.unsqueeze(1)),
                self._upload_unless_unchanged("sampling_top_p", top_p_cpu.unsqueeze(1)),
            )
        _l6_fskip.S.n += 1  # q38 L6 fskip
        return (
            temps_cpu.unsqueeze(1).to(device, non_blocking=True),
            top_k_cpu.unsqueeze(1).to(device, non_blocking=True),
            top_p_cpu.unsqueeze(1).to(device, non_blocking=True),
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
        top_k = self.input_batch.top_k_cpu_tensor[cur_start_idx:cur_end_idx]
        if not bool(((top_k >= 1) & (top_k <= num_blocks // 2)).all()):
            return 0
        logger.info_once(
            "Sampler top-k filters vocab to %d candidate blocks of %d logits.",
            num_blocks,
            CANDIDATE_BLOCK,
        )
        return num_blocks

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

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def compute_selected_local_logits(
        self, hidden_states: torch.Tensor, indices_do_sample: torch.Tensor
    ) -> torch.Tensor:
        """VLLM_TPU_VPS_VERIFY: `compute_selected_logits` without the all-gather."""
        assert self._vps_head is not None
        selected = torch.index_select(hidden_states, 0, indices_do_sample)
        return vps_wiring.local_logits(self._vps_head, selected)

    # PD DEC-FB-2: compiled like compute_logits_from_hidden_states (6dcff75dc
    # left this one eager).
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def compute_local_logits_from_hidden_states(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """VLLM_TPU_VPS_VERIFY: `compute_logits_from_hidden_states` without the all-gather."""
        assert self._vps_head is not None
        return vps_wiring.local_logits(self._vps_head, hidden_states)

    def _greedy_top_tokens_this_step(self) -> bool:
        return self._greedy_head_owner is not None and greedy_top_tokens.step_eligible(
            self.input_batch, self.requests
        )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def compute_selected_top_tokens(
        self, hidden_states: torch.Tensor, indices_do_sample: torch.Tensor
    ) -> torch.Tensor:
        assert self._greedy_head_owner is not None
        selected = torch.index_select(hidden_states, 0, indices_do_sample)
        return greedy_top_tokens.top_tokens(self._greedy_head_owner, selected)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def compute_top_tokens_from_hidden_states(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        assert self._greedy_head_owner is not None
        return greedy_top_tokens.top_tokens(self._greedy_head_owner, hidden_states)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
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

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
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

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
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

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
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


def fill_step_seq_lens(seq_lens_np, num_computed, num_scheduled) -> None:
    """This step's per-request sequence lengths, and zero for every padded slot.

    The padded slots used to keep the lengths of earlier, longer steps. Kernels
    mask them by their zero query length, but a batch-wide maximum (the QSA
    indexer's short-context fast path, ``max(seq_lens) // ratio <= k``) read the
    stale values and could take the scored path for a short step.
    """
    n = len(num_scheduled)
    seq_lens_np[:n] = num_computed + num_scheduled
    seq_lens_np[n:] = 0


def _get_padded_num_reqs_with_upper_limit(x: int, upper_limit: int) -> int:
    res = MIN_NUM_SEQS if x <= MIN_NUM_SEQS else 1 << (x - 1).bit_length()
    return min(res, upper_limit)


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



# q38 HIX700 GDN-SIDECAR begin: the runtime policy module (megakernel_runtime/qwen38_gdn_sidecar_rt.py), imported lazily; its hooks are
# no-ops unless the whole-step module holds a sidecar (VLLM_TPU_MK_GDN_SIDECAR=1 and a 16-row bucket). Appended; three hook lines in place.
def _q38_side_rt():
    from vllm_torchtpu.megakernel_runtime import qwen38_gdn_sidecar_rt

    return qwen38_gdn_sidecar_rt
# q38 HIX700 GDN-SIDECAR end

# EXOS_HYBRID_KV_FAILED_RECVING_PATCH
_EXOS_SUPPORTS_FAILED_RECVING = (
    'failed_recving' in getattr(KVConnectorOutput, '__dataclass_fields__', {})
)
_exos_pending_failed_recving = set()

def _exos_pop_connector_failed_recving(conn):
    _out = set()
    _fn = getattr(conn, 'pop_exos_failed_recving', None)
    if _fn is not None:
        _out |= set(_fn() or ())
    for _child in getattr(conn, '_connectors', ()) or ():
        _out |= _exos_pop_connector_failed_recving(_child)
    return _out

if (
    _EXOS_SUPPORTS_FAILED_RECVING
    and not globals().get('_KV_CONNECTOR_OUTPUT_SUPPORTS_INVALID_BLOCK_GROUP', False)
    and 'TPUModelRunner' in globals()
    and '_build_kv_connector_output' in globals()
):
    _exos_orig_get_finished_kv = TPUModelRunner.get_finished_kv_transfers
    _exos_orig_build_kv_output = _build_kv_connector_output

    def _exos_get_finished_kv_transfers(self, scheduler_output):
        _res = _exos_orig_get_finished_kv(self, scheduler_output)
        if len(_res) == 7:
            (
                finished_sending,
                finished_recving,
                worker_meta,
                invalid_block_ids,
                _native_failed_recving,
                invalid_block_group_index,
                kv_connector_stats,
            ) = _res
            _has_7 = True
        else:
            (
                finished_sending,
                finished_recving,
                worker_meta,
                invalid_block_ids,
                invalid_block_group_index,
                kv_connector_stats,
            ) = _res
            _native_failed_recving = None
            _has_7 = False
        _num_groups = len(
            getattr(getattr(self, 'kv_cache_config', None), 'kv_cache_groups', ())
            or ()
        )
        if _num_groups > 1 and has_kv_transfer_group():
            _failed_reqs = _exos_pop_connector_failed_recving(get_kv_transfer_group())
            if _failed_reqs:
                if _has_7:
                    _native_failed_recving = set(_native_failed_recving or ()) | _failed_reqs
                else:
                    _exos_pending_failed_recving.update(_failed_reqs)
                if finished_recving is None:
                    finished_recving = set(_failed_reqs)
                else:
                    finished_recving = set(finished_recving) | _failed_reqs
            if invalid_block_ids:
                invalid_block_ids = set()
                invalid_block_group_index = None
        if _has_7:
            return (
                finished_sending,
                finished_recving,
                worker_meta,
                invalid_block_ids,
                _native_failed_recving,
                invalid_block_group_index,
                kv_connector_stats,
            )
        return (
            finished_sending,
            finished_recving,
            worker_meta,
            invalid_block_ids,
            invalid_block_group_index,
            kv_connector_stats,
        )

    def _exos_build_kv_connector_output(**kwargs):
        _out = _exos_orig_build_kv_output(**kwargs)
        if _exos_pending_failed_recving:
            _out.failed_recving = set(_exos_pending_failed_recving)
            _exos_pending_failed_recving.clear()
        return _out

    TPUModelRunner.get_finished_kv_transfers = _exos_get_finished_kv_transfers
    _build_kv_connector_output = _exos_build_kv_connector_output
