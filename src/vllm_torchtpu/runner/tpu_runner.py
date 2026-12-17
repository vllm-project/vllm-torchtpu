# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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

# Ensure environment overrides are applied before any other imports,
# especially torch_tpu which might read them at import time.
import vllm_torchtpu.env_override  # noqa: F401  # isort: skip

import bisect
import contextlib
import copy
import dataclasses
import functools
import math
import os
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Concatenate, cast

# TODO: Remove this after jax dependency is removed
import jax
import numpy as np
import torch
import torch.distributed as dist
import torch_tpu  # noqa: F401
import vllm.envs as vllm_envs

# TODO: Remove this after jax dependency is removed
from jax.sharding import Mesh
from packaging import version
from vllm.config import (
    CUDAGraphMode,
    ParallelConfig,
    SpeculativeConfig,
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
from vllm.distributed.parallel_state import get_world_group
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.rotary_embedding import (
    DeepseekScalingRotaryEmbedding,
    MRotaryEmbedding,
    RotaryEmbedding,
)
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.models import supports_lora
from vllm.model_executor.models.interfaces_base import VllmModelForPooling
from vllm.multimodal.utils import group_and_batch_mm_kwargs
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.attention.backend import AttentionLayer
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    DraftTokenIds,
    KVConnectorOutput,
    LogprobsTensors,
    ModelRunnerOutput,
)

from vllm_torchtpu import envs, rope_in_graph_flag, rope_patch, utils
from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout
from vllm_torchtpu.compilation import l6_aotskip as _l6_aot
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.compilation.helper_cache import helper_compile
from vllm_torchtpu.core import l6_ab as _l6_ab
from vllm_torchtpu.core import newreq_blkarr
from vllm_torchtpu.distributed import utils as dist_utils
from vllm_torchtpu.distributed.kv_transfer.connector_names import (
    RAIDEN_PD_CONNECTOR_NAMES,
)
from vllm_torchtpu.distributed.kv_transfer.kv_save_nan_check import (
    KVSaveNanCheck,
    begin_kv_save_nan_check,
    wait_for_save_with_nan_check,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_connector_stats import (
    TpuKVConnectorStats,
)
from vllm_torchtpu.distributed.pp_buffered import (
    PPBuffered,
    hbm_reserve_bytes,
    pp_rank_flags,
)
from vllm_torchtpu.distributed.pp_push import ring_handoff
from vllm_torchtpu.distributed.pp_ring import PPRing
from vllm_torchtpu.distributed.pp_ring import (
    hbm_reserve_bytes as ring_hbm_reserve_bytes,
)
from vllm_torchtpu.distributed.pp_wave import PPWave
from vllm_torchtpu.distributed.pp_wave import (
    hbm_reserve_bytes as wave_hbm_reserve_bytes,
)
from vllm_torchtpu.gdn_pool_layout import (
    PrefillCheckpointUnits,
    prefill_checkpoint_enabled,
)
from vllm_torchtpu.kernels.experimental.batched_rpa import configs as rpa_configs
from vllm_torchtpu.kernels.experimental.batched_rpa import wrapper as rpa_batched
from vllm_torchtpu.kernels.mla import dispatch as mla_dispatch
from vllm_torchtpu.layers.adapter import (
    dp_vocab_parallel,
    expert_placement,
    moe_skip_policy,
    token_padding,
)
from vllm_torchtpu.layers.adapter.attention import (
    KV_LAYOUT_BY_VLLM_LAYOUT,
    TPU_STR_DTYPE_TO_TORCH_DTYPE,
    PallasAttentionBackend,
    PallasAttentionBackendImpl,
)
from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4.deepseek_v4_indexer import (
    static_verify_q_len,
)
from vllm_torchtpu.layers.adapter.custom_ops.mamba_state_copy_op import (
    copy_mamba_state_blocks,
    copy_mamba_state_rows,
    copy_pool_blocks,
)
from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
    enable_pipelined_collective_and_compute,
)
from vllm_torchtpu.layers.adapter.quantization import get_tpu_quantization_config
from vllm_torchtpu.layers.adapter.quantization.online_fp8 import validate_online_fp8
from vllm_torchtpu.layers.adapter.quantization.unquantized import VllmUnquantizedConfig
from vllm_torchtpu.layers.adapter.sample import (
    distributed_sampling as distributed_sampling_ops,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    RejectionSampler,
    _random_rejection_sample_impl,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    CANDIDATE_BLOCK,
    SAMPLING_EPS,
    apply_top_k_top_p,
    gumbel_noise_from_uniform,
    random_sampler_variants,
    select_topk_candidates,
    should_apply_top_k_top_p,
    topk_candidate_blocks,
)
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionMetadataBuilderContext,
    HostScheduleSnapshot,
    attention_block_table_width,
    retain_h2d_source,
    stage_block_table_uploads,
    stage_h2d_upload,
    sync_stage_inc_flag,
    zeros_h2d_source,
)
from vllm_torchtpu.layers.core.sequence_layout import (
    SequenceLayoutKind,
    SequenceLayoutPlan,
    SequenceLayoutPlanner,
    create_sequence_layout_planner,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.lora.lora_manager import TPUWorkerLoRAManager
from vllm_torchtpu.megakernel import adapter as megakernel_adapter
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.platforms.pcp_validation import (
    PcpStaticSupportValidator,
    effective_step_token_budget,
)
from vllm_torchtpu.platforms.tpu_block_size_utils import unified_kv_layout_enabled
from vllm_torchtpu.runner import adapt_carry as _adapt_carry
from vllm_torchtpu.runner import (
    bounded_replay,
    chunk_processors,
    distributed_sampling,
    gc_worker,
    glue_fold,
    greedy_top_tokens,
    hostdiet,
    newreq_refresh,
    pp_last_async_drafter,
    pp_last_async_output,
    prompt_logprobs,
    routed_experts,
    spec_boundary_state,
    spec_seed_rows,
    step_buckets,
    thinking_budget_tracker,
    token_id_logprobs,
    trace_replay,
    vocab_shard_verify,
    vps_wiring,
)
from vllm_torchtpu.runner import decode_carry as _decode_carry
from vllm_torchtpu.runner import l4_agree as _l4agree
from vllm_torchtpu.runner import l4_samp2 as _l4_samp2
from vllm_torchtpu.runner import l4_vpshost as _l4_vpshost
from vllm_torchtpu.runner import l6_fskip as _l6_fskip
from vllm_torchtpu.runner import l6_prep_short as _l6_pshort
from vllm_torchtpu.runner import l6_seedspec as _l6_seedspec
from vllm_torchtpu.runner import l6_steady as _l6_steady
from vllm_torchtpu.runner import min_tokens as min_tokens_mask
from vllm_torchtpu.runner import repetition_penalty as repetition_penalty_tracker
from vllm_torchtpu.runner import seedfix as _seedfix
from vllm_torchtpu.runner import utils as runner_utils
from vllm_torchtpu.runner import vfy_one as _vfy_one
from vllm_torchtpu.runner.kernel_block_table import install_kernel_block_tables
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager
from vllm_torchtpu.runner.mm_encoder_manager import (
    MMEncoderManager,
    SupportsAudioEncoderWarmup,
    maybe_create_mm_encoder_manager,
)
from vllm_torchtpu.runner.mm_video_chunking import chunked_video_encoding
from vllm_torchtpu.runner.model_adapters import (
    ForwardInputs,
    ModelAdapter,
    ModelHooks,
    ModelInputSnapshot,
    VerifyChunk,
    model_hooks,
    run_model_setup,
    select_model_adapter,
)
from vllm_torchtpu.runner.owned_args import static_shape_args_owned
from vllm_torchtpu.runner.pcp import PcpManager, validate_pcp_manager_layers
from vllm_torchtpu.runner.pcp.sharding_plan import PcpDraftLayout
from vllm_torchtpu.runner.prompt_tail import (
    MIN_TOKENS_BELOW_COMPUTED,
    PromptTail,
    PromptTailError,
    WorkerTailStats,
    check_admissible,
)
from vllm_torchtpu.runner.speculative_decoding_manager import (
    SpecDecodeMetadata,
    SpeculativeDecodingManager,
)
from vllm_torchtpu.runner.stage_timing import RunnerStageTiming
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
    LogprobsChunk,
    compiled_extract_draft_token_ids,
    compiled_subtract_num_rejected_tokens,
    compiled_subtract_rejected_packed,
    l6_main_rows,
    subtract_substitute_extract,
)
from vllm_torchtpu.runner.vllm_v1.spec_decode.ngram_proposer import NgramProposer
from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import GPUModelRunner
from vllm_torchtpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
    StepCostTable,
)
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.dflash2 import DFlash2Proposer
from vllm_torchtpu.spec_decode.dflash2_architectures import (
    CANDIDATE_HEAD_DRAFT_ARCHITECTURES,
    DFLASH2_DRAFT_ARCHITECTURES,
)
from vllm_torchtpu.spec_decode.dspark import DSparkProposer
from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer, _static_shape_args
from vllm_torchtpu.spec_decode.proposer_registry import build_draft_proposer
from vllm_torchtpu.spec_decode.utils import (
    DraftChunkInputs,
    fit_rows,
    handoff_seed_tokens,
)
from vllm_torchtpu.structured_decoding import StructuredDecodingManager
from vllm_torchtpu.tpu_info import get_libtpu_version, get_tpu_library_path
from vllm_torchtpu.tracing.annotation import TraceAnnotation
from vllm_torchtpu.tracing.options import resolve_profile_dir_and_opts
from vllm_torchtpu.tracing.utils import (
    extract_kv_lens_for_tracing,
    extract_request_ids_for_tracing,
)
from vllm_torchtpu.utils import fresh_buffer, synchronize_device, synchronize_tensors

if TYPE_CHECKING:
    from vllm.model_executor.models.interfaces import SupportsPP
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput

if envs.VLLM_TPU_SAMPLING_COPY_FULL:
    from vllm_torchtpu.runner import sampling_copy_full as _sampling_copy_full

    _sampling_copy_full.install()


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
    # for the boundary-state copy after sampling; None when no row can.
    mamba_boundary_plans: list[spec_boundary_state.SpecBoundaryPlan | None] = field(
        default_factory=list
    )
    # logits_list holds the greedy tokens ([rows, 1]), not logits
    # (TPU_GREEDY_TOP_TOKENS).
    top_tokens: bool = False
    # Per chunk, the distributed sampling mode when logits_list[i] holds
    # selected hidden states ([rows, hidden_size]), or None for full logits.
    distributed_sampling_modes: list[
        distributed_sampling_ops.DistributedSamplingMode | None
    ] = field(default_factory=list)
    kv_save_nan_check: KVSaveNanCheck | None = None
    prompt_logprobs_chunks: list[prompt_logprobs.PromptLogprobsChunk] = field(
        default_factory=list
    )
    # Per chunk: logits_list holds the vocabulary-shard candidates
    # (VLLM_TPU_VERIFY_SHARD_TOPK), not logits.
    candidate_chunks: list[bool] = field(default_factory=list)
    # Per chunk, whether logits_list[i] holds vocab-shard local logits (or a
    # VfyChunk when VFY-ONE defers logits into the verify program).
    vps_chunks: list[bool] = field(default_factory=list)
    # Per chunk, static fallback row count F for VPS chunks (0 when unused).
    vps_fallback: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class _ChunkSamplingParams:
    """A sampled chunk's padded ``[rows, 1]`` sampling params. The rejection
    sampler reuses them to verify the chunk's drafts."""

    temperatures: torch.Tensor
    top_k: torch.Tensor
    top_p: torch.Tensor
    topk_candidates: int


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
) -> torch.Tensor:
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
    offsets = torch.where(valid, (num_valid - 1).clamp(min=0), 0).to(read_offsets.dtype)
    indices = torch.cat(groups, dim=0).long() if len(groups) > 1 else groups[0].long()
    read_offsets.index_put_((indices,), offsets.repeat(len(groups)))
    return offsets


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
    padded = TPUModelRunner._bucket_len(src.shape[0])
    if padded > src.shape[0]:
        pad = (0, padded - src.shape[0])
        src = torch.nn.functional.pad(src, pad)
        dst = torch.nn.functional.pad(dst, pad)
    return src, dst


def _read_offset_scatter_operands(
    next_tokens: torch.Tensor,
    num_reqs: torch.Tensor,
    groups: list[torch.Tensor],
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(indices, offsets)`` for a single eager ``index_put_`` into
    ``mamba_slot_read_offsets``, traced inside the VPS verify program."""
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


_RO_FOLD_LOG_EVERY = 2000

_reset_read_offsets_compiled = helper_compile("reset_read_offsets")(
    _reset_read_offsets_impl
)
_rollback_offsets_seed_compiled = helper_compile("rollback_offsets_seed")(
    _rollback_offsets_seed_impl
)
_update_read_offsets_compiled = helper_compile("update_read_offsets")(
    _update_read_offsets_impl
)
_rollback_offsets_migrate_compiled = helper_compile("rollback_offsets_migrate")(
    _rollback_offsets_migrate_impl
)
_spec_seed_rows_compiled = helper_compile("spec_seed_rows")(_spec_seed_rows_impl)

# Strip any dynamic-dim marks a caller's tensor carries (see eagle3).
_verify_candidates_compiled = _static_shape_args(
    helper_compile("verify_candidates")(vocab_shard_verify.verify_candidates_impl)
)
# Spec steps between VERIFY_SHARD counter lines.
_VERIFY_SHARD_LOG_STEPS = 200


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
    apply_topk_topp: bool = True,
) -> torch.Tensor:
    """Non-greedy body of `TPUModelRunner.sample_from_logits`: temperature,
    optional top-k/top-p, then the Gumbel-max draw on the caller's uniforms `u`."""
    is_greedy = temperatures <= SAMPLING_EPS
    scaled_logits = _apply_temperature_impl(logits, temperatures)
    masked_logits = (
        apply_top_k_top_p(scaled_logits, top_k, top_p, topk_candidates)
        if apply_topk_topp
        else scaled_logits
    )
    noisy_logits = masked_logits + gumbel_noise_from_uniform(u)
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
    apply_topk_topp: bool = True,
) -> torch.Tensor:
    """Non-greedy spec verify of one chunk as one program
    (VLLM_TPU_VERIFY_FUSED): the bonus/target logit gathers, the bonus-token
    sample, the per-position sampling-parameter gathers and the rejection
    sampler, op for op the same as `_sample_spec_verify_chunk`'s separate
    programs. The uniforms come from the caller's eager draws, in the same
    order and shapes, so the random stream is unchanged."""
    bonus_logits = torch.index_select(logits, 0, bonus_logits_indices)
    target_logits = torch.index_select(logits, 0, target_logits_indices)
    bonus_token_ids = _sample_from_logits_impl(
        bonus_logits,
        temperatures,
        bonus_u,
        top_k,
        top_p,
        topk_candidates,
        apply_topk_topp=apply_topk_topp,
    ).view(-1)
    return _random_rejection_sample_impl(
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
        apply_topk_topp=apply_topk_topp,
    )


# Strip any dynamic-dim marks a caller's tensor carries (see eagle3).
_verify_fused_compiled = _static_shape_args(
    helper_compile("verify_fused")(_verify_fused_impl)
)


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
    topk_keys: bool = False,
    topk_cutoff: bool = False,
    ro_groups: list[torch.Tensor] | None = None,
    ro_num_reqs: torch.Tensor | None = None,
    ro_dtype: torch.dtype | None = None,
):
    """Vocab-parallel spec verify on one rank's local logits shard."""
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
        topk_keys=topk_keys,
        topk_cutoff=topk_cutoff,
    )
    if ro_groups is None:
        return out
    assert ro_num_reqs is not None and ro_dtype is not None
    assert isinstance(out, torch.Tensor)
    return out, *_read_offset_scatter_operands(out, ro_num_reqs, ro_groups, ro_dtype)


_vps_verify_compiled = _static_shape_args(
    helper_compile("vps_verify")(_vps_verify_impl)
)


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
    topk_keys: bool = False,
    topk_cutoff: bool = False,
    verify_fuse: bool = False,
    ro_groups: list[torch.Tensor] | None = None,
    ro_num_reqs: torch.Tensor | None = None,
    ro_dtype: torch.dtype | None = None,
) -> Any:
    """Vocab-parallel spec verify with per-row full-vocab fallback."""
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
        topk_keys=topk_keys,
        topk_cutoff=topk_cutoff,
        verify_fuse=verify_fuse,
    )
    if ro_groups is None:
        return out
    assert ro_num_reqs is not None and ro_dtype is not None
    tokens, stats = out
    return (
        tokens,
        stats,
        *_read_offset_scatter_operands(tokens, ro_num_reqs, ro_groups, ro_dtype),
    )


_vps_verify_fb_compiled = _static_shape_args(
    helper_compile("vps_verify_fb")(_vps_verify_fb_impl)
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
    topk_keys: bool = False,
    topk_cutoff: bool = False,
    verify_fuse: bool = False,
    ro_groups: list[torch.Tensor] | None = None,
    ro_num_reqs: torch.Tensor | None = None,
    ro_dtype: torch.dtype | None = None,
) -> Any:
    """Vocab-parallel spec verify with in-graph counter-based uniforms."""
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

    def _gather(x: torch.Tensor) -> torch.Tensor:
        return tensor_model_parallel_all_gather(x, dim=-1)

    if fb_path:
        out, stats = vp_sampler.vp_verify_fb(
            local_logits,
            shard_offset,
            _gather,
            *common,
            num_active,
            fallback_rows=fallback_rows,
            cand_draws=False,
            fb_u=None,
            draws=draws,
            topk_keys=topk_keys,
            topk_cutoff=topk_cutoff,
            verify_fuse=verify_fuse,
        )
    else:
        res = vp_sampler.vp_verify_from_local(
            local_logits,
            shard_offset,
            _gather,
            *common,
            draws=draws,
            topk_keys=topk_keys,
            topk_cutoff=topk_cutoff,
        )
        assert isinstance(res, torch.Tensor)
        out = res
        stats = torch.zeros(3, dtype=torch.int32, device=out.device)
    rows = out.shape[0]
    if verify_fuse:
        al = vp_sampler.accept_stats_i32(out, num_active, draft_lengths, rows)
    else:
        active = torch.arange(rows, device=out.device) < num_active.reshape(()).to(
            torch.int64
        )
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
    assert ro_num_reqs is not None and ro_dtype is not None
    return (
        out,
        stats,
        *_read_offset_scatter_operands(out, ro_num_reqs, ro_groups, ro_dtype),
        al,
        counter + 1,
    )


_vps_verify_rng_compiled = _static_shape_args(
    helper_compile("vps_verify_rng")(_vps_verify_rng_impl)
)


def _vfy_one_impl(
    vh: vps_wiring.VpsHead,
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
    topk_keys: bool,
    topk_cutoff: bool,
    verify_fuse: bool,
    ro_groups: list[torch.Tensor],
    ro_num_reqs: torch.Tensor,
    ro_dtype: torch.dtype,
    stats_acc: torch.Tensor,
    seed_fn: Callable[..., Any] | None = None,
    *seed_args: Any,
):
    """Fused single-program VPS verify: logit selection, local LM head,
    ``vp_verify_fb``, folded read-offset operands, stats accumulate, and
    optional drafter seed body."""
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
        topk_keys,
        topk_cutoff,
        verify_fuse,
        ro_groups,
        ro_num_reqs,
        ro_dtype,
    )
    acc = stats_acc + stats.to(torch.int64)
    if seed_fn is None:
        return tokens, acc, ro_idx, ro_vals
    return tokens, acc, ro_idx, ro_vals, *seed_fn(tokens, *seed_args)


_vfy_one_compiled = _static_shape_args(helper_compile("vfy_one")(_vfy_one_impl))


def _vfy_one_rng_impl(
    vh: vps_wiring.VpsHead,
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
    topk_keys: bool,
    topk_cutoff: bool,
    verify_fuse: bool,
    ro_groups: list[torch.Tensor],
    ro_num_reqs: torch.Tensor,
    ro_dtype: torch.dtype,
    stats_acc: torch.Tensor,
    seed_fn: Callable[..., Any] | None = None,
    *seed_args: Any,
):
    """Fused VFY-ONE program with in-graph counter-based uniforms."""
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
        topk_keys,
        topk_cutoff,
        verify_fuse,
        ro_groups,
        ro_num_reqs,
        ro_dtype,
    )
    acc = stats_acc + stats.to(torch.int64)
    if seed_fn is None:
        return tokens, acc, ro_idx, ro_vals, al, nxt
    return tokens, acc, ro_idx, ro_vals, al, nxt, *seed_fn(tokens, *seed_args)


_vfy_one_rng_compiled = _static_shape_args(
    helper_compile("vfy_one_rng")(_vfy_one_rng_impl)
)


def _vfy_rss_bytes() -> int | None:
    """Process resident set size in bytes (Linux /proc/self/statm), or None."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except Exception:  # noqa: BLE001 - non-Linux or unavailable /proc
        return None


def _vfy_warm_alias(spec: Any, draft_lengths: torch.Tensor) -> tuple[Any, bool]:
    """Alias warmup seed's ``num_draft`` to ``draft_lengths`` to match serving's
    tensor aliasing and avoid a Dynamo aliasing guard recompile on step 1."""
    args = spec.args
    first = args[0] if args else None
    if first is None or not isinstance(first, torch.Tensor):
        return spec, False
    if (
        tuple(first.shape) != tuple(draft_lengths.shape)
        or first.dtype != draft_lengths.dtype
    ):
        return spec, False
    base = spec.base_args
    if base and base[0] is first:
        base = (draft_lengths, *base[1:])
    return (
        dataclasses.replace(spec, args=(draft_lengths, *args[1:]), base_args=base),
        True,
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
    to apply. Other mamba groups keep one checkpoint block per window position.
    Empty without speculative checkpoints.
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
    DCP-sharded spec a share."""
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


# The input ids reaching async substitution can carry the forward's
# mark_dynamic stamp, which outranks dynamic=False and recompiled the same shape
# mid-run; strip it with an owned alias (not eagle3's `a[:]` view): the program
# mutates the ids in place, and the caller gets its own tensor back, so the
# forward receives exactly the object it passed in.
@static_shape_args_owned
@helper_compile("substitute_placeholder_token")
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
        next_tokens: int tensor ([M] or [M, 1]) of tokens from the previous
            async step.
    Return:
        input_ids with real placeholders replaced; padding slots untouched.
    """
    # torch._assert, not assert or raise: it survives python -O, and under
    # torch.compile(fullgraph=True) the caller still sees this message.
    torch._assert(
        input_ids.shape[0]
        == token_in_tpu_cur_input_indices.shape[0]
        == token_in_tpu_pre_next_tokens_indices.shape[0],
        "placeholder substitution inputs must share one length: "
        f"input_ids.shape[0]={input_ids.shape[0]}, "
        "token_in_tpu_cur_input_indices.shape[0]="
        f"{token_in_tpu_cur_input_indices.shape[0]}, "
        "token_in_tpu_pre_next_tokens_indices.shape[0]="
        f"{token_in_tpu_pre_next_tokens_indices.shape[0]}",
    )
    mask = token_in_tpu_pre_next_tokens_indices > -1
    # clamp_min(0) gives a safe in-range gather index for the -1 sentinel
    # slots; their gathered values are discarded by `mask` in `where`.
    safe_idx = torch.clamp_min(token_in_tpu_pre_next_tokens_indices, 0)
    new_token_values = next_tokens.reshape(-1)[safe_idx].to(input_ids.dtype)
    original_values = input_ids[token_in_tpu_cur_input_indices]
    update_values = torch.where(mask, new_token_values, original_values)
    input_ids.scatter_(0, token_in_tpu_cur_input_indices, update_values)
    return input_ids


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _postfwd_subst_compiled(
    *args: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """VLLM_TPU_POSTFWD_FUSED: subtract_substitute_extract as one program."""
    return subtract_substitute_extract(*args)


def _postfwd_subst_fused(
    *args: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Call _postfwd_subst_compiled with mark_dynamic stamps stripped if available."""
    strip = globals().get("static_shape_args_owned")
    fn = (
        strip(_postfwd_subst_compiled) if strip is not None else _postfwd_subst_compiled
    )
    return fn(*args)


_d98_fastcall = None
if envs.VLLM_TPU_FAST_COMPILED_CALL:
    from vllm_torchtpu.compilation import fast_compiled_call as _d98_fastcall

logger = init_logger(__name__)


def _pp_step[**P, R](
    method: Callable[Concatenate[Any, P], R],
) -> Callable[Concatenate[Any, P], R]:
    """Brackets a runner call that traces device ops with the pipeline wave's
    step."""

    @functools.wraps(method)
    def wrapper(self: Any, *args: P.args, **kwargs: P.kwargs) -> R:
        wave = getattr(self, "_pp_wave", None)
        if wave is None:
            return method(self, *args, **kwargs)
        with wave.step():
            return method(self, *args, **kwargs)

    return wrapper


def _rotate_precompile_sweep(
    items: Collection[Any], sweep: str, *, force: bool = False
) -> list[Any]:
    """Start this local rank at its own share of a precompile sweep.

    Under TPU_PARALLEL_PRECOMPILE every rank walks every shape of the sweep.
    Starting each local rank at its own share (8 local ranks per host, as
    compile_all_ranges assumes) lets the ranks of a host compile different
    shapes first, so later shapes are mostly loads from the compile cache they
    share. Ranks then reach a given shape at different times, which is safe
    only for sweeps whose graphs hold no collective; the tests in
    tests/runner/test_rejection_sampler_sweep.py and
    tests/runner/test_sampler_sweeps.py trace them to check.
    """
    items = list(items)
    if not (envs.TPU_PARALLEL_PRECOMPILE or force) or not items:
        return items
    local_rank = int(os.environ.get("LOCAL_RANK", "0")) % 8
    start = local_rank * len(items) // 8
    logger.info(
        "Rotating the %s precompile sweep: local rank %d starts at shape %d of %d.",
        sweep,
        local_rank,
        start + 1,
        len(items),
    )
    return items[start:] + items[:start]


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


def _spec_warmup_num_output_tokens(requests: Any, req_ids: list[str]) -> list[int]:
    """Report each synthetic request's current output length.

    A smaller count truncates the request back to it, which under async
    scheduling drops the optimistic placeholders the next rollback expects.
    """
    return [len(requests[req_id].output_token_ids) for req_id in req_ids]


def _spec_warmup_block_ids(group_nblks: list[int], first: int) -> tuple[list[int], ...]:
    """Disjoint block ids for one synthetic warmup request, one range per
    kv-cache group, laid out back to back from ``first``.

    Ids must not repeat across groups, as serving's block pool never repeats
    them: in a unified pool (one memory pool behind every group) a block id is
    one pool page for every group, so a shared id makes the warmup request's
    groups (e.g. attention KV and GDN state) overwrite each other's pages.
    """
    ids, lo = [], first
    for g_nblk in group_nblks:
        ids.append(list(range(lo, lo + g_nblk)))
        lo += g_nblk
    return tuple(ids)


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


def _make_kv_connector_output(
    *,
    finished_sending: set[str] | None,
    finished_recving: set[str] | None,
    failed_recving: set[str],
    kv_connector_worker_meta: Any | None,
    invalid_block_ids: set[int],
    invalid_block_group_index: int | None,
    kv_connector_stats: Any | None = None,
) -> KVConnectorOutput:
    """Build the runner's KVConnectorOutput.

    ``failed_recving`` needs vLLM >= 0.31.
    ``invalid_block_group_index`` is passed only when ``KVConnectorOutput``
    has it. The pinned vLLM's does not, so it rejects block-level load failures
    on multi-group KV layouts; connectors for those layouts must report failed
    requests through ``failed_recving``.
    """
    kwargs: dict[str, Any] = {
        "finished_sending": finished_sending,
        "finished_recving": finished_recving,
        "failed_recving": failed_recving,
        "kv_connector_worker_meta": kv_connector_worker_meta,
        "invalid_block_ids": invalid_block_ids,
        "kv_connector_stats": kv_connector_stats,
    }
    if _KV_CONNECTOR_OUTPUT_SUPPORTS_INVALID_BLOCK_GROUP:
        kwargs["invalid_block_group_index"] = invalid_block_group_index
    return KVConnectorOutput(**kwargs)


# Smallest output size
MIN_NUM_SEQS = 8


def _step_has_min_tokens_or_rep_pen(runner: Any) -> bool:
    """True when any active request needs full logits for min_tokens or penalties."""
    return runner._min_tokens.any_in(
        runner.input_batch.req_id_to_index
    ) or runner._repetition_penalty.active(runner.input_batch)


def _compute_num_reqs_in_chunk(
    runner: Any,
    start_index: int,
    num_reqs: int,
    capacity: int,
    num_scheduled_tokens: list[int],
) -> int:
    """Number of requests in the chunk starting at `start_index`.

    A step's `num_reqs` requests may not fit one forward, so the runner runs
    them in chunks.

    start_index: first request of this chunk.
    num_reqs: requests in the step.
    capacity: requests the attention metadata holds per forward.
    num_scheduled_tokens: scheduled tokens of requests `[start_index, num_reqs)`.
    """
    pcp_manager = runner.pcp_manager
    if pcp_manager is None:
        return min(capacity, num_reqs - start_index)
    else:
        # pcp manager splits a prefill request into head tail chunks, which means
        # num_reqs - start_index is not the local chunks number.
        rows = slice(start_index, num_reqs)
        num_computed = runner.input_batch.num_computed_tokens_cpu[rows]
        q_lens = np.asarray(num_scheduled_tokens)
        seq_lens = num_computed + q_lens
        return pcp_manager.num_reqs_in_chunk(q_lens, seq_lens, capacity)


def _validate_libtpu_version() -> None:
    """Validate libtpu opportunistically if it is present."""
    library_path = get_tpu_library_path()
    if library_path is not None:
        # JAX loads TPU_LIBRARY_PATH in preference to the pip package and
        # treats a custom library as head, so its version is not checkable.
        logger.warning_once(
            "Using the libtpu library at TPU_LIBRARY_PATH=%s; skipping the "
            "libtpu package version check.",
            library_path,
        )
        return
    libtpu_version = get_libtpu_version()
    if libtpu_version is None:
        logger.warning_once(
            "libtpu package metadata not found (TPU_LIBRARY_PATH=%s); "
            "skipping the libtpu version check.",
            envs.TPU_LIBRARY_PATH or "",
        )
        return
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


def _is_async_spec_method(spec: SpeculativeConfig) -> bool:
    """Whether ``spec`` uses an async hidden-state drafter."""
    return bool(spec.use_eagle() or spec.method == "dflash")


# Recompilation-avoidance contract:
#   1. Input prep happens on CPU; H2D via `cpu_tensor.to(xla_device)`.
#   2. Forward is split into 4 compiled subgraphs (the backbone, then the
#      `tpu_compile` functions compute_selected_logits,
#      sample_from_logits/structured_decode and gather_logprobs) so _dummy_run
#      and execute_model trace identically.
#   3. `_dummy_run` exercises every padding bucket so all shapes are AOT-
#      compiled before the first real request.
# Per-process count of the prefill-only padding strip
# (TPUModelRunner._strip_prefill_only_padding); host Python only.
_PREFILL_ONLY_STRIP = {"requests": 0, "rows": 0}


def _group_uses_rpa_smem_page_table(
    vllm_config: VllmConfig, group: KVCacheGroupSpec
) -> bool:
    """Whether any attention layer in `group` stages full page tables in SMEM.

    Backends whose kernels never copy full block tables into TPU RPA SMEM
    (e.g., custom compressed or paged-window kernels) opt out by setting
    ``uses_rpa_smem_page_table = False`` on the backend class. Defaults to
    ``True`` when no attention layers resolve or a backend omits the flag.
    """
    layer_names = group.layer_names
    if not layer_names or not vllm_config.compilation_config.static_forward_context:
        return True
    layers = get_layers_from_vllm_config(
        vllm_config, cast(type[Any], AttentionLayerBase), layer_names
    )
    resolved = [layers[name] for name in layer_names if name in layers]
    if not resolved:
        return True
    # Upstream vLLM attention backends do not declare `uses_rpa_smem_page_table`,
    # so default to True (keep RPA SMEM request caps).
    return any(
        getattr(layer.get_attn_backend(), "uses_rpa_smem_page_table", True)
        for layer in resolved
    )


def _dflash_proposer_cls(
    architectures: list[str] | None,
) -> type[DFlashProposer]:
    """Select the proposer class for ``method == 'dflash'`` by architecture."""
    archs = set(architectures or ())
    if archs and archs <= DFLASH2_DRAFT_ARCHITECTURES:
        return DFlash2Proposer
    if archs & CANDIDATE_HEAD_DRAFT_ARCHITECTURES:
        raise NotImplementedError(
            "Unsupported DFlash2/candidate-head draft architectures on TPU: "
            f"{sorted(archs)}; pass only architectures from "
            f"{sorted(DFLASH2_DRAFT_ARCHITECTURES)} or run without "
            "--speculative-config."
        )
    return DFlashProposer


def _prefill_only_strip_log_due(requests: int) -> bool:
    """Log the running strip count at powers of two up to 1024, then every 1024."""
    return requests > 0 and (requests & (requests - 1) == 0 or requests % 1024 == 0)


def _pp_forward_handoff(runner: Any) -> PPBuffered | PPWave | PPRing | None:
    """Resolve the active pipeline hand-off on ``runner`` (works on both
    ``TPUModelRunner`` instances and ``SimpleNamespace`` test stand-ins that
    only set ``_pp_handoff``)."""
    handoff = getattr(runner, "_pp_handoff", None)
    return handoff if handoff is not None else getattr(runner, "_pp_wave", None)


class TPUModelRunner(GPUModelRunner):
    drafter: NgramProposer | DFlashProposer | Eagle3Proposer | None
    rejection_sampler: RejectionSampler | None
    model: torch.nn.Module
    # pyrefly: ignore[bad-override-mutable-attribute]
    input_ids: torch.Tensor
    empty_slot_mappings: dict[int, torch.Tensor]
    # Defaults for a runner built without __init__.
    _pp_handoff: PPBuffered | None = None
    _pp_wave: PPWave | PPRing | None = None
    _pp_last_async_output: bool = False
    # Mamba group ids whose state lives in checkpoint block 0 plus the GDN
    # draft log (VLLM_TPU_GDN_WINDOW_LOG); see `_build_mamba_copy_plan`.
    _mamba_window_log_gids: frozenset[int] = frozenset()
    _dp_step_other_decode: bool = False
    _bounded_replay: bounded_replay.BoundedReplayTracker | None = None
    _needs_host_schedule: bool = False
    _adaptive_verification: AdaptiveVerificationManager | None = None
    _thinking_budget: thinking_budget_tracker.ThinkingBudgetTracker | None = None
    _trace_replay: trace_replay.TraceReplayTracker | None = None
    _routed_experts: routed_experts.RoutedExpertsCapture | None = None
    # 1.0 on TP rank 0, else 0.0; set when TP > 1. Kept apart from the draft
    # pin's mask, whose dtype follows the draft tokens.
    _tp_rank0_confidence_mask: torch.Tensor | None = None

    @property
    def _pp_forward_handoff(self) -> PPBuffered | PPWave | PPRing | None:
        """The hand-off forwards go through: buffered (default), wave, or ring;
        None without a pipeline."""
        return _pp_forward_handoff(self)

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
        return _is_async_spec_method(self.speculative_config)

    @property
    def _fence_spec_kv_under_token_copy(self) -> bool:
        """A KV producer whose Stage-3 registration is published ahead of
        the finish must have every KV write of a step, the drafter's
        included, executed before that step's sampled tokens reach the
        host (the consumer pulls as soon as the first token is out)."""
        if not self._is_async_drafter:
            return False
        if pp_last_async_drafter.enabled():
            # The connector registers ahead for every pipeline producer,
            # regardless of TPU_RAIDEN_STAGE3_REGISTER_AHEAD.
            return self._copygate_registers_ahead
        transfer_config = self.vllm_config.kv_transfer_config
        return (
            transfer_config is not None
            and bool(transfer_config.is_kv_producer)
            and dist_utils.get_stage3_register_ahead_enabled()
        )

    @property
    def _copygate_registers_ahead(self) -> bool:
        """Whether this producer's Stage-3 send can be pulled before finish."""
        transfer_config = self.vllm_config.kv_transfer_config
        return transfer_config is not None and pp_last_async_drafter.registers_ahead(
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
        # A model's registered setup (runner/model_adapters.py): what it needs
        # registered before the runner builds.
        run_model_setup(vllm_config)
        # Slice-global rank/world used to label phased-profiler traces; the
        # worker resolves them from the TPU rank binding. Required rather than
        # defaulted, because the obvious default -- parallel_config -- is the
        # wrong scope and fails silently. See `_init_phased_profiling`.
        self._profiler_rank = profiler_rank
        self._profiler_world_size = profiler_world_size
        hostdiet.set_rank(profiler_rank)
        sync_stage_inc_flag()
        newreq_blkarr.patch_worker(self)
        newreq_refresh.patch_refresh_skip(self)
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
        pcp_manager: PcpManager | None = None
        if envs.USE_TPU_PCP_MANAGER:
            pcp_manager = PcpManager.from_vllm_config(vllm_config)
            sequence_layout_planner = None
        else:
            sequence_layout_planner = create_sequence_layout_planner(vllm_config)
        pcp_planner = (
            pcp_manager if pcp_manager is not None else sequence_layout_planner
        )
        assert pcp_planner is not None
        if pcp_planner.requires_backend_preinit:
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
                pcp_planner.backend_preinit_world_size,
                len(layout_devices),
            )
        # TPU does not use CUDA graphs; it precompiles AOT buckets
        # (_precompile_* methods) instead.
        vllm_config.compilation_config.cudagraph_capture_sizes = []
        vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        with _torch_tpu_wrapper():
            super().__init__(vllm_config, device)
        self.pcp_manager = pcp_manager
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
        if pp_last_async_drafter.enabled():
            pp_last_async_drafter.note_decision(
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

            from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import (
                InputBatch as GPUInputBatch,
            )

            # Monkeypatch: the replacement takes the batch positionally as `batch`,
            # not as `self`, which pyrefly cannot match to the method type.
            # pyrefly: ignore[bad-assignment]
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
        # Set by `get_kv_cache_spec` when pure-attention HMA sub-page packing
        # builds unpinned specs at a kernel block size.
        self._subpage_kernel_block_size: int | None = None

        # Compact-mamba sizing.
        # When set, mamba/GDN layers allocate only `_mamba_num_blocks`
        # recurrent slots (= max_num_reqs + 1, slot 0 = null block) instead of
        # the full attention `num_blocks`, and the per-request slot id is
        # carried in `AttentionMetadata.mamba_state_indices` instead of being
        # derived from the attention `block_tables[:, 0]`. None until
        # get_kv_cache_spec selects the compact layout (and stays None if it
        # does not, e.g. a KV connector or CPU-only tests) — in which case
        # mamba and attention share the uniform `num_blocks` as before.
        self._mamba_num_blocks: int | None = None
        # Optional model-owned inputs and cache (runner/model_adapters.py),
        # selected in load_model; None keeps the ordinary path.
        self.model_adapter: ModelAdapter | None = None
        # The model's runner hook points (no-ops unless a model registers
        # hooks; runner/model_adapters.py), set again in load_model.
        self.model_hooks: ModelHooks = ModelHooks()
        # req_id -> physical mamba slot id, plus the free-slot pool. Slots are
        # allocated when a request first appears and retained until its KV
        # ownership ends. Keying on req_id (rather than persistent-batch
        # position) makes the mapping immune to condense/swap reordering in
        # the V1 InputBatch (in-tree copy in runner/vllm_v1), which we do not
        # subclass.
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
        # Set by initialize_kv_cache when Mamba groups declare prefill
        # checkpoint blocks.
        self._prefill_ckpt_units: PrefillCheckpointUnits | None = None
        self._prefill_ckpt_offsets_cpu: torch.Tensor | None = None
        self._prefill_ckpt_zero_offsets: dict[int, torch.Tensor] = {}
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
        # Whether the lm_head is sharded over DP (TPU_DP_VOCAB_PARALLEL); set at
        # model load.
        self._dp_vocab_logits = False
        self._dp_step_num_chunks: int = 0
        self._dp_step_max_reqs: int = 0
        self._dp_step_has_encoder_inputs = False
        # The DP-wide maximum of the prompt rows an engine scores this step.
        self._dp_step_prompt_logprob_rows = 0
        # Whether another DP rank ran a decode this step; SrptPrefillScheduler
        # applies VLLM_TPU_SRPT_ATTN_WORK_CAP only while some rank decodes.
        self._dp_step_other_decode = False
        self.check_recompilation = vllm_envs.VLLM_XLA_CHECK_RECOMPILATION
        self.use_spmd = vllm_envs.VLLM_XLA_USE_SPMD

        # XLA graph tracker (TPU-specific debug aid).
        self.enforce_eager = self.model_config.enforce_eager
        if self.check_recompilation and not self.enforce_eager:
            # The graph counts say that Dynamo traced again. This log says
            # why, for example "GLOBAL_STATE changed: grad_mode".
            torch._logging.set_logs(recompiles=True)
        self.num_xla_graphs = 0
        self._update_num_xla_graphs("init")
        # torchTPU doesn't support SymInt yet, so widen Dynamo cache limits.
        torch._dynamo.config.cache_size_limit = 1024
        torch._dynamo.config.accumulated_recompile_limit = 1024

        # Override parent's kv_cache_dtype with the TPU mapping (handles
        # auto -> bfloat16 for our supported dtype set).
        cache_config = self.cache_config
        if cache_config.cache_dtype == "auto":
            model_dtype = self.dtype
            self.kv_cache_dtype = (
                TPU_STR_DTYPE_TO_TORCH_DTYPE[model_dtype]
                if isinstance(model_dtype, str)
                else model_dtype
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
        most_model_len = self.most_model_len
        self.num_blocks_per_most_len_req = (
            cdiv(most_model_len, self.block_size)
            if most_model_len is not None
            else None
        )
        # Why prompt logprobs cannot be computed, with the fix (None if they
        # can); set at model load.
        self._prompt_logprobs_unsupported: str | None = None
        # InputBatch needs to work with sampling tensors greater than padding
        # to avoid dynamic shapes. Also, avoid suboptimal alignment.
        self.max_num_reqs = max(self.max_num_reqs, MIN_NUM_SEQS)
        # Requests the attention metadata holds per step: the PCP manager
        # runs one scheduled request as up to `local_reqs_per_req` rank-local
        # ones, so its request bucket outgrows `max_num_reqs`.
        self.max_num_local_reqs = (
            self.max_num_reqs * self.pcp_manager.local_reqs_per_req
            if self.pcp_manager is not None
            else self.max_num_reqs
        )
        self._init_token_buckets_and_host_buffers(vllm_config)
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
        self._min_tokens = min_tokens_mask.MinTokensTracker()
        # Per-request bounded-replay start positions (evicted in _update_states).
        self._bounded_replay: bounded_replay.BoundedReplayTracker | None = (
            bounded_replay.BoundedReplayTracker()
        )
        self._thinking_budget = thinking_budget_tracker.ThinkingBudgetTracker(
            self.vllm_config.reasoning_config,
            max_num_reqs=self.max_num_reqs,
            device=self.device,
            # Synchronous: sample_tokens() runs after the input-staging fence.
            upload=lambda key, host: self._upload_unless_unchanged(
                key, host, non_blocking=False
            ),
        )
        if self.model_config.enable_trace_replay:
            # _validate_tpu_runner_features rejects a speculative config here.
            self._trace_replay = trace_replay.TraceReplayTracker(
                max_num_reqs=self.max_num_reqs,
                device=self.device,
                upload=lambda key, host: self._upload_unless_unchanged(
                    key, host, non_blocking=False
                ),
            )
        self._repetition_penalty = repetition_penalty_tracker.RepetitionPenaltyTracker(
            self.vocab_size,
            self.max_num_reqs,
            async_scheduling=bool(self.scheduler_config.async_scheduling),
            speculative_decoding=self.speculative_config is not None,
        )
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
        self.warmup_done: bool = False
        # Snapshot of the in-flight uploads from the host staging tensors
        # (input_ids_cpu, positions_cpu, seq_lens_cpu, ...); the next chunk
        # waits on it before rewriting them.
        self._input_staging_fence: Any = None
        # Per-call host sources of non-blocking uploads (block tables, mamba
        # slot ids), kept alive alongside their post-fence release callback
        # until a fence recorded after them has been waited on; see
        # `stage_h2d_upload` and `_record_input_staging_fence`.
        # TODO: Extract this non-blocking H2D buffer staging and recycling
        # lifecycle into a standalone helper class in a future refactor.
        self._unfenced_h2d_sources: list[tuple[torch.Tensor, Callable[[], None]]] = []
        self._fenced_h2d_sources: list[tuple[torch.Tensor, Callable[[], None]]] = []
        self._free_h2d_sources: dict[tuple[int, torch.dtype], list[torch.Tensor]] = {}
        self._registered_h2d_sources: set[int] = set()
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
            and transfer_config.kv_connector in RAIDEN_PD_CONNECTOR_NAMES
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

        # Hand-off between stages (pp_buffered); built in capture_model,
        # where every stage reaches the same point.
        self._pp_handoff = None
        # Hand-off between stages (TPU_PP_HANDOFF=wave/ring); built in
        # capture_model, where every stage reaches the same point.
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
        self._pp_pending_kv_save_nan_check: KVSaveNanCheck | None = None

        # Tracks token padding in each step.
        self._token_padding_state: token_padding.TokenPaddingState | None = None
        # BF16 MoE padded-token skipping policy, resolved before model loading
        # and MoE kernel prebuild.
        self._bf16_moe_skip_policy = moe_skip_policy.Bf16MoeSkipPolicy(enabled=False)
        # Set at load when TPU_GREEDY_TOP_TOKENS is on.
        self._greedy_head_owner: torch.nn.Module | None = None
        # Set at load when additional_config["tpu_vocab_parallel_sampling"] == "all".
        self._distributed_sampling_owner: torch.nn.Module | None = None
        # Set at load when VLLM_TPU_VERIFY_SHARD_TOPK is on: the LM-head owner,
        # the candidates per row, spec steps on the candidate path and on the
        # full logits, and the device tie counts (flagged rows, masked rows).
        self._shard_head_owner: torch.nn.Module | None = None
        self._shard_topk = 0
        self._shard_steps = [0, 0]
        self._shard_tie_counts: torch.Tensor | None = None

        self._init_phased_profiling()
        self._stage_timing = RunnerStageTiming(profiler_rank)
        if _d98_fastcall is not None:
            _d98_fastcall.set_rank(profiler_rank)
            self._d98_step_tick = _d98_fastcall.step_tick

    def _init_token_buckets_and_host_buffers(self, vllm_config: VllmConfig) -> None:
        """Resolves per-rank and global token buckets and pre-sizes CPU staging
        buffers."""
        # TPUPlatform sets compile_sizes to the token padding buckets, so they
        # are ints here; the config field's own type also admits str and None.
        compile_sizes = vllm_config.compilation_config.compile_sizes
        assert compile_sizes, "TPUPlatform sets compile_sizes"
        self.num_tokens_paddings: list[int] = [int(size) for size in compile_sizes]
        # Override parent's max_num_tokens with the last (largest) padding
        # bucket so all CPU staging buffers cover it.
        self.max_num_tokens = self.num_tokens_paddings[-1]
        # vLLM compiles the backbone for every compile size, but it runs on a
        # rank's local tokens, which PCP caps well below the global step.
        backbone_paddings = self._backbone_token_paddings()
        if (
            self.pcp_manager is not None
            and self.pcp_manager.local_compile_token_multiple > 1
        ):
            self.num_tokens_paddings = list(backbone_paddings)
            self.max_num_tokens = self.num_tokens_paddings[-1]
        if len(backbone_paddings) < len(compile_sizes):
            vllm_config.compilation_config.compile_sizes = list(backbone_paddings)

        # CPU staging tensors (TPU prepares inputs on CPU then transfers).
        # Under PcpManager, pre-size token staging buffers once for the full
        # request-major and rank-major packed step capacity.
        host_num_tokens = self.max_num_tokens
        if self.pcp_manager is not None:
            host_num_tokens = max(
                host_num_tokens,
                int(self.scheduler_config.max_num_batched_tokens),
                backbone_paddings[-1] * self.pcp_manager.sharding_plan.pcp_size,
            )
        self.input_ids_cpu = torch.zeros(
            host_num_tokens, dtype=torch.int32, device="cpu"
        )
        self.positions_cpu = torch.zeros(
            host_num_tokens, dtype=torch.int32, device="cpu"
        )
        self.positions_np = self.positions_cpu.numpy()
        if self.uses_mrope:
            # Override parent's int64 mrope buffer with int32 so the H2D copy is
            # dtype-identical to what the TPU model expects. Parent's
            # _calc_mrope_positions writes via .cpu and .np — both route here.
            self.mrope_positions = self._make_buffer(
                3, host_num_tokens + 1, dtype=torch.int32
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
        if self.supports_mm_inputs:
            self.is_mm_embed_cpu = torch.zeros(
                host_num_tokens,
                dtype=torch.bool,
                device="cpu",
                pin_memory=PIN_MEMORY,
            )
        self.arange_np = np.arange(host_num_tokens, dtype=np.int64)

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
        """Submits any KV loads held back by the connector until after this
        step's forward; a no-op when the connector does not defer loads."""
        if not has_kv_transfer_group():
            return
        submit = getattr(get_kv_transfer_group(), "submit_deferred_loads", None)
        if submit is not None:
            submit()

    def maybe_wait_for_kv_save(self, nan_check: KVSaveNanCheck | None = None) -> None:
        if has_kv_transfer_group():
            connector = get_kv_transfer_group()
            if nan_check is None:
                connector.wait_for_save()
            else:
                wait_for_save_with_nan_check(connector, nan_check)

    def get_finished_kv_transfers(self, scheduler_output):
        if not has_kv_transfer_group():
            self._stage_timing.take_samples()
            return None, None, set(), None, set(), None, None
        self._submit_deferred_kv_loads()
        kv_connector = get_kv_transfer_group()
        # get_transfer_results, not get_finished: only it carries
        # failed_recving, the per-request failure channel that multi-group
        # KV layouts require (vLLM rejects invalid_block_ids for them).
        transfer_results = kv_connector.get_transfer_results(
            scheduler_output.finished_req_ids
        )
        finished_sending = transfer_results.finished_sending or None
        finished_recving = transfer_results.finished_recving or None
        failed_recving = transfer_results.failed_recving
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
        # forever -> the engine busy-spins / hangs. Mirrors vLLM v0.33.0's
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
        # Mirror vLLM v0.33.0's KVConnectorModelRunnerMixin._get_kv_connector_output:
        # metadata is bound per-step and must be cleared after use.
        kv_connector.clear_connector_metadata()
        return (
            finished_sending,
            finished_recving,
            failed_recving,
            worker_meta,
            invalid_block_ids,
            invalid_block_group_index,
            kv_connector_stats,
        )

    def _build_kv_connector_output(
        self, scheduler_output: "SchedulerOutput"
    ) -> KVConnectorOutput | None:
        """This step's KV transfer report for the scheduler: finished sends and
        receives, failed loads, worker metadata and stats. None when vLLM's
        KVConnectorOutput.is_empty() finds nothing to report."""
        (
            finished_sending,
            finished_recving,
            failed_recving,
            kv_worker_meta,
            invalid_block_ids,
            invalid_block_group_index,
            kv_connector_stats,
        ) = self.get_finished_kv_transfers(scheduler_output)
        output = _make_kv_connector_output(
            finished_sending=finished_sending,
            finished_recving=finished_recving,
            failed_recving=failed_recving,
            kv_connector_worker_meta=kv_worker_meta,
            invalid_block_ids=invalid_block_ids,
            invalid_block_group_index=invalid_block_group_index,
            kv_connector_stats=kv_connector_stats,
        )
        return None if output.is_empty() else output

    def kv_connector_no_forward(
        self, scheduler_output, vllm_config
    ) -> ModelRunnerOutput:
        # Only Raiden inline mode blocks; otherwise the no-forward step returns
        # immediately and the scheduler re-polls get_finished each step until
        # the loads land.
        self.maybe_setup_kv_connector(
            scheduler_output, wait_for_completion=dist_utils.get_raiden_inline_load()
        )
        kv_connector_output = self._build_kv_connector_output(scheduler_output)
        if kv_connector_output is None:
            return EMPTY_MODEL_RUNNER_OUTPUT
        output = copy.copy(EMPTY_MODEL_RUNNER_OUTPUT)
        output.kv_connector_output = kv_connector_output
        return output

    def _init_vps_state(self) -> None:
        self._vps_head: vps_wiring.VpsHead | None = None
        self._seed_plan: _seedfix.SeedPlan | None = None
        self._vps_fb_path = vps_wiring.fallback_path()
        self._vps_fb_max = vps_wiring.fallback_max()
        self._vps_cand_draws = vps_wiring.cand_draws()
        self._vps_topk_keys = envs.VLLM_TPU_VPS_TOPK_KEYS
        self._vps_topk_cutoff = envs.VLLM_TPU_VPS_TOPK_CUTOFF
        self._vps_verify_fuse = vps_wiring.verify_fuse()
        self._vrng: _l4_samp2.VrngCtl | None = None
        self._vps_fb_stats: torch.Tensor | None = None
        self._vps_fb_chunks = 0
        self._samp_snap = _l4_vpshost.SampSnap()
        self._vps_fb_async = _l4_vpshost.AsyncCounts()
        self._fused_read_offsets_row_vals: torch.Tensor | None = None
        self._vps_ro_fold = envs.VLLM_TPU_VPS_FUSED_READ_OFFSETS
        self._vps_ro_folds = 0
        self._vps_ro_warmed: set[tuple[int, int]] = set()
        self._vfy: _vfy_one.VfyOne | None = _vfy_one.from_env(envs)
        if self._vfy is not None:
            _l4agree.register(self, self._vfy)

    def _init_speculative_decoding(self) -> None:
        self.drafter = None
        self.rejection_sampler = None
        self.warmup_done = False
        self._num_reqs_device: dict[int, torch.Tensor] = {}
        self._fused_read_offsets: tuple[list[torch.Tensor] | None, int] = (None, 0)
        self._fused_read_offsets_applied = False
        self._init_vps_state()
        # Full speculative verify windows (1 + K tokens) lead the verify
        # segment and their count goes into request_distribution[1]
        # (_reorder_batch_for_rpa, _build_attention_metadata). The length
        # comes from the one helper the DSv4 attention and indexer ops use
        # too, since only ops that implement the static query-length pass may
        # see rows in that segment; see static_verify_q_len for why.
        self._static_verify_q_len: int | None = static_verify_q_len(self.vllm_config)
        self._num_static_verify_reqs = 0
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
                draft_cfg = self.speculative_config.draft_model_config
                archs = draft_cfg.architectures if draft_cfg is not None else None
                self.drafter = _dflash_proposer_cls(archs)(self, self.vllm_config)
            elif self.speculative_config.method == "dspark":
                self.drafter = DSparkProposer(self, self.vllm_config)
            elif self.speculative_config.use_eagle():
                # A model directory may supply its own proposer for its draft
                # architecture; none registered builds the shared one.
                self.drafter = build_draft_proposer(self, self.vllm_config)
            else:
                raise NotImplementedError(
                    "Unsupported speculative decoding method: "
                    f"{self.speculative_config.method}"
                )

    def _patch_rope_in_graph(self, *models: torch.nn.Module | None) -> None:
        """Replace position-indexed rotary cache buffers on ``models`` in-graph."""
        live_models = [m for m in models if m is not None]
        if not live_models:
            return
        patched = sum(
            rope_patch.patch_in_graph_rotary_embedding(m, allow_table_recovery=False)
            for m in live_models
        )
        tier1_count = sum(
            1
            for _, sub in runner_utils.iter_unique_modules(*live_models)
            if getattr(sub, "_tpu_in_graph_tier1", False)
        )
        if tier1_count or patched:
            logger.info(
                "Enabled in-graph RoPE on %d Tier-1 and %d Tier-2 rotary module(s).",
                tier1_count,
                patched,
            )

    def _relayout_tables(self, model: torch.nn.Module | None) -> None:
        """Give ``model`` the table shapes and row-major layouts the env knobs ask for.

        ``load_model`` truncates and relayouts the target inline; this applies
        the same to the draft, which feeds the same cached Pallas ops and so
        must share the target's table shape and layout.
        """
        if model is None:
            return
        if envs.TPU_ROPE_CACHE_TRUNCATE:
            self._truncate_rope_caches(model)
        if envs.TPU_ROPE_CACHE_ROW_MAJOR:
            runner_utils.relayout_rope_caches(model)
        if envs.TPU_MOE_HASH_TABLE_ROW_MAJOR:
            runner_utils.relayout_hash_tables(model)
        if envs.TPU_QWEN4_HC_UP_ROW_MAJOR:
            runner_utils.relayout_hc_up_weights(model)

    def _truncate_rope_caches(self, model: torch.nn.Module) -> None:
        """Slice rotary cos_sin caches to max_model_len (plus speculative slack)
        which can reduce the overhead of xla layout data copy. Applicable to text-only.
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
        spec_cfg = self.speculative_config
        spec_tokens = int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0)
        max_len = self.model_config.max_model_len
        if spec_tokens > 0:
            # K > 1 MTP/EAGLE draft steps advance positions past max_model_len - 1
            # without clamping; keep speculative slack rounded up to an 8-row
            # sublane multiple so unchecked Pallas HBM DMAs (e.g. DeepSeek-V4
            # RoPE) stay in bounds and sublane-aligned.
            max_len = cdiv(max_len + spec_tokens, 8) * 8
        num_eligible = 0
        num_truncated = 0
        # Share one truncated tensor across modules that share a buffer.
        truncated_by_id: dict[int, torch.Tensor] = {}
        for name, module in model.named_modules():
            # isinstance, not an exact type match: on TPU these are the
            # out-of-tree subclasses from layers/adapter/rotary_embedding.py
            # and layers/adapter/custom_ops/mla_attention_op.py. DeepSeek
            # scaling (YaRN for MLA models, and DeepSeek-V4's subclass)
            # derives from RotaryEmbeddingBase, not RotaryEmbedding.
            if not isinstance(
                module,
                (
                    RotaryEmbedding,
                    MRotaryEmbedding,
                    DeepseekScalingRotaryEmbedding,
                ),
            ):
                continue
            for buf_name in ("cos_sin_cache", "cos_sin_cache_bf16"):
                buf = getattr(module, buf_name, None)
                if buf is None or not isinstance(buf, torch.Tensor):
                    continue
                num_eligible += 1
                if buf.ndim >= 1 and buf.shape[0] > max_len:
                    buf_id = id(buf)
                    truncated = truncated_by_id.get(buf_id)
                    if truncated is None:
                        truncated = buf[:max_len].clone(
                            memory_format=torch.contiguous_format
                        )
                        truncated_by_id[buf_id] = truncated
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
            logger.info(
                "Truncated %d of %d rope caches (%d unique buffers)",
                num_truncated,
                num_eligible,
                len(truncated_by_id),
            )
        elif not rope_in_graph_flag.in_graph_enabled(self.vllm_config):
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

    # Dynamo graphs counted by the previous report. A class attribute for the
    # same reason as _xla_graphs_checked_at.
    _num_dynamo_graphs = 0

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

    def _report_new_dynamo_graphs(self, case_str) -> None:
        """Logs the graphs Dynamo traced since the previous report.

        The XLA cache cannot show these. After a guard miss Dynamo traces the
        function again and the backend reuses the cached XLA program, so the
        entry count stays the same while the step still pays for the trace.
        """
        total_graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        new_graphs = total_graphs - self._num_dynamo_graphs
        self._num_dynamo_graphs = total_graphs
        if new_graphs > 0:
            logger.info(
                "Dynamo traced %d graphs since the last check (%d in total), case: %s",
                new_graphs,
                total_graphs,
                case_str,
            )

    def _update_num_xla_graphs(self, case_str):
        check_comp = self.check_recompilation and not self.enforce_eager
        if not check_comp:
            return

        # Runs before the XLA report, which returns early when the cache did
        # not grow. A retrace that reuses a cached XLA program is that case.
        self._report_new_dynamo_graphs(case_str)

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
        (see `AttentionMetadata.mamba_request_distribution`). With a static
        verify length, the windows of exactly that length lead the verify
        segment and `_num_static_verify_reqs` counts them.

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

        def partition(start: int, end: int, first) -> int:
            """Two-pointer partition of [start, end]: requests for which
            `first(req_id)` holds before the rest. Returns the first index of
            the second part."""
            i, j = start, end
            while i < j:
                i_req_id = self.input_batch.req_ids[i]
                j_req_id = self.input_batch.req_ids[j]
                assert i_req_id is not None
                assert j_req_id is not None
                if first(i_req_id):
                    i += 1
                elif not first(j_req_id):
                    j -= 1
                else:
                    self.input_batch.swap_states(i, j)
                    i += 1
                    j -= 1
            if i == j and first(self.input_batch.req_ids[i]):
                i += 1
            return i

        # Pass 1: 1-token decode requests to the front.
        num_decode = partition(0, num_reqs - 1, lambda r: segment(r) == 0)
        # Pass 2: speculative verify windows before prefill/mixed requests.
        num_windowed = num_decode
        if spec_decode_tokens and num_decode < num_reqs:
            num_windowed = partition(
                num_decode, num_reqs - 1, lambda r: segment(r) <= 1
            )
        # Pass 3: full-length verify windows first within the verify segment.
        self._num_static_verify_reqs = 0
        q_len = getattr(self, "_static_verify_q_len", None)
        if q_len is not None and num_decode < num_windowed:
            num_full = partition(
                num_decode,
                num_windowed - 1,
                lambda r: scheduler_output.num_scheduled_tokens[r] == q_len,
            )
            self._num_static_verify_reqs = num_full - num_decode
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
        steady = getattr(ctx, "steady_seq_lens_hi", None) is not None
        attempt = None
        if steady:
            # q38 L6-STEADY: the last full walk's tables, mamba products and
            # metadata, when nothing they depend on changed (runner/l6_steady.py).
            attempt = _l6_steady.am_try(self, ctx, effective_num_reqs_padded)
            if attempt is not None and attempt[0] == "fast":
                return attempt[1], None
        if self.model_adapter is not None:
            owned = self.model_adapter.build_attention_metadata(
                ctx, effective_num_reqs_padded
            )
            if owned is not None:
                if steady:
                    _l6_steady.am_record(
                        self, ctx, effective_num_reqs_padded, owned, attempt
                    )
                return owned, None

        if ctx.staged_block_tables is None:
            # One batched H2D for every group's block table (zero-filled for
            # dummy runs); see `stage_block_table_uploads`.
            stage_block_table_uploads(self, ctx, effective_num_reqs_padded)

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
        if steady:
            _l6_steady.am_record(
                self, ctx, effective_num_reqs_padded, per_layer_attn_metadata, attempt
            )
        return per_layer_attn_metadata, None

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
        if self.pcp_manager is not None:
            # After the model is built, before any compile.
            validate_pcp_manager_layers(
                get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase),
                self.pcp_manager.plan_name,
            )
        self._refresh_smem_request_caps()
        with set_current_vllm_config(self.vllm_config):
            return self.kv_cache_manager.get_kv_cache_spec()

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        self._init_prefill_checkpoint_units(kv_cache_config)
        model_hooks(self).on_kv_cache_config(self, kv_cache_config)
        with set_current_vllm_config(self.vllm_config):
            self.kv_cache_manager.initialize_kv_cache(kv_cache_config)
        if self.pcp_manager is not None:
            self.pcp_manager.configure_kv_cache(kv_cache_config)
        if self.vllm_config.aux_output_config.enabled:
            # Before warmup traces the backbone: a compiled forward keeps the
            # hooks bound when it was traced.
            self._routed_experts = routed_experts.RoutedExpertsCapture(
                self.vllm_config, self.model, kv_cache_config
            )

    @property
    def has_pending_kv_connector_caches(self) -> bool:
        return self.kv_cache_manager.has_pending_kv_connector_caches

    def register_kv_connector_caches(self) -> None:
        with set_current_vllm_config(self.vllm_config):
            registered = self.kv_cache_manager.register_kv_connector_caches()
        if registered:
            self._update_num_xla_graphs("register_kv_connector_caches")

    def close_routed_experts(self) -> None:
        """Closes the routed-experts connector at shutdown, as vLLM's runner
        does."""
        if self._routed_experts is not None:
            self._routed_experts.close()

    def _init_prefill_checkpoint_units(self, kv_cache_config: KVCacheConfig) -> None:
        """Initializes the units the worker places prefill checkpoints with.

        They must match the engine core's: the hash block and cache-hit
        alignment it resolved into kv_cache_config, the Mamba block at the
        column stride the metadata builder reads the block table with, the eagle
        bit including the TPU override, and the lookahead block hashes, which
        replace the eagle drop.
        """
        self._prefill_ckpt_units = None
        self._prefill_ckpt_offsets_cpu = None
        self._prefill_ckpt_zero_offsets = {}
        if not prefill_checkpoint_enabled(self.vllm_config):
            return
        specs = [
            group.kv_cache_spec
            for group in kv_cache_config.kv_cache_groups
            if isinstance(group.kv_cache_spec, MambaSpec)
            and group.kv_cache_spec.num_prefill_checkpoint_blocks > 0
        ]
        if not specs:
            return
        alignments = {spec.prefill_checkpoint_alignment for spec in specs}
        block_sizes = {spec.block_size for spec in specs}
        if len(alignments) != 1 or len(block_sizes) != 1:
            raise ValueError(
                "Mamba groups with prefill checkpoint blocks must share one "
                f"alignment and block size: alignments={alignments}, "
                f"block sizes={block_sizes}."
            )
        (alignment,) = alignments
        assert alignment is not None
        hash_block_size = kv_cache_config.hash_block_size
        cache_hit_alignment_tokens = kv_cache_config.cache_hit_alignment_tokens
        if hash_block_size is None or cache_hit_alignment_tokens is None:
            # MambaManager reserves a checkpoint block either way; a worker
            # that skipped the export would leave it hashed but unwritten.
            raise ValueError(
                "GDN prefill checkpoints need the hash_block_size and "
                "cache_hit_alignment_tokens the engine core resolves into "
                f"kv_cache_config; got {hash_block_size=} "
                f"{cache_hit_alignment_tokens=}."
            )
        speculative_config = self.vllm_config.speculative_config
        num_hash_lookahead_tokens = self.vllm_config.num_hash_lookahead_tokens
        units = PrefillCheckpointUnits(
            hash_block_size=hash_block_size,
            cache_hit_alignment_tokens=cache_hit_alignment_tokens,
            mamba_block_size=specs[0].block_size * get_pcp_group().world_size,
            alignment=alignment,
            drop_eagle_block=(
                speculative_config is not None
                and speculative_config.use_eagle_block_drop()
                and not num_hash_lookahead_tokens
            ),
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        self._prefill_ckpt_units = units
        self._prefill_ckpt_offsets_cpu = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device="cpu", pin_memory=PIN_MEMORY
        )
        logger.info(
            "GDN internal prefill checkpoints enabled: hash_block_size=%d "
            "cache_hit_alignment_tokens=%d mamba_block_size=%d alignment=%d "
            "drop_eagle_block=%s num_hash_lookahead_tokens=%d",
            units.hash_block_size,
            units.cache_hit_alignment_tokens,
            units.mamba_block_size,
            units.alignment,
            units.drop_eagle_block,
            units.num_hash_lookahead_tokens,
        )

    def _dummy_prefill_ckpt_offsets(self, num_reqs: int) -> torch.Tensor:
        """Returns cached all-zero prefill checkpoint offsets for a dummy batch
        bucket of size num_reqs."""
        offsets = self._prefill_ckpt_zero_offsets.get(num_reqs)
        if offsets is None:
            offsets = torch.zeros((num_reqs,), dtype=torch.int32).to(self.device)
            self._prefill_ckpt_zero_offsets[num_reqs] = offsets
        return offsets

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
        *,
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

        if reuse_slot is not None:
            host = self.__dict__.get("mamba_state_indices_cpu")
            if host is None or host.shape[0] < target_num_reqs:
                host = self.mamba_state_indices_cpu = torch.zeros(
                    max(self.max_num_reqs, target_num_reqs), dtype=torch.int32
                )
            indices = host[:target_num_reqs]
            indices.zero_()
        else:
            # Per-call buffer: draft steps rebuild this between fences, so a
            # shared scratch could be refilled while an upload is in flight.
            indices = zeros_h2d_source(self, target_num_reqs)
        req_ids = self.input_batch.req_ids
        num_live = max(0, min(num_reqs, len(req_ids) - start_index))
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
            return _decode_carry.reuse_upload(self, reuse_slot, indices, "mamba")
        return stage_h2d_upload(self, indices)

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
        # The last written column can be ahead of the committed token count
        # after draft rejection. Retain it while the request still owns KV.
        live_req_ids = self.requests.keys()
        for req_id in list(self._mamba_state_pos.keys()):
            if req_id not in live_req_ids:
                del self._mamba_state_pos[req_id]

        col_stride = self._mamba_column_stride()
        num_computed = self.input_batch.num_computed_tokens_cpu
        req_ids = self.input_batch.req_ids
        crossings: list[tuple[int, int, int]] = []
        previous = (
            self._pre_async_results
            if self.scheduler_config.async_scheduling and self.speculative_config
            else None
        )
        sampled_cpu: torch.Tensor | None = None
        _l6_seedspec.resolve(self, previous)
        seedspec_pend = self.__dict__.get("_seedspec_pending")
        # `req_id_to_index_copy` stores padded positions for bucketed drafters,
        # whereas `num_draft_per_req` and the trimmed `sampled_cpu` rows are
        # indexed by the unpadded `request_seq_lens` row index.
        previous_rows = (
            {rid: idx for idx, _, _, rid in previous.request_seq_lens}
            if previous is not None and previous.num_draft_per_req
            else None
        )
        for i in range(num_reqs):
            row = start_index + i
            req_id = req_ids[row]
            assert req_id is not None
            if seedspec_pend and req_id in seedspec_pend:
                _l6_seedspec.settle(self, req_id, previous)
            computed = int(num_computed[row])
            scheduled = scheduler_output.num_scheduled_tokens[req_id]
            end_position = computed + scheduled - 1
            if previous_rows is not None:
                assert previous is not None and previous.num_draft_per_req is not None
                previous_row = previous_rows.get(req_id)
                drafts = (
                    previous.num_draft_per_req.get(previous_row, 0)
                    if previous_row is not None
                    else 0
                )
                # Host positions assume every previous draft was accepted.
                # Only near a block edge can the correction change the seed
                # destination; reuse the pending sampling copy in that case.
                if end_position // col_stride != (
                    end_position - drafts
                ) // col_stride and not (
                    sampled_cpu is None
                    and _l6_seedspec.edge(
                        self,
                        req_id,
                        previous,
                        previous_row,
                        drafts,
                        end_position,
                        col_stride,
                    )
                ):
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
        # the device-side gather in `_spec_seed_sources`.
        # A window-log GDN group (VLLM_TPU_GDN_WINDOW_LOG) slides the same way,
        # but only checkpoint 0 holds a state: the resumed state is checkpoint
        # 0 with the first read-offset draft positions of its log applied.
        # Its copy is checkpoint 0 of the old group, whole block rows with the
        # log, and the offset moves with it rather than resetting.
        window = self._mamba_ckpt_window
        spec_seed = self.mamba_slot_read_offsets is not None and window > 1
        log_gids = getattr(self, "_mamba_window_log_gids", ())

        # Keyed by the set of raw buffers a group lives on; groups sharing
        # the same buffers are seeded by one program.
        per_raw: dict[
            tuple[int, ...], tuple[list[torch.Tensor], list[int], list[int]]
        ] = {}
        # Speculative crossings of every group on the same buffers, as
        # `_spec_seed_rows` rows: one upload and one program per buffer set.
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

        if envs.VLLM_TPU_GDN_SEED_COPY_PACKED:
            self._apply_gdn_seed_copies_packed(
                spec_seed,
                spec_dsts,
                log_offset_pairs,
                offset_pairs,
                per_raw_spec,
                per_raw,
                window,
            )
            return

        if spec_seed and log_offset_pairs:
            # Writes only new checkpoint 0 blocks, which no other crossing
            # reads, so it is free to run before the reset.
            log_offset_pairs = self._pad_to_bucket(log_offset_pairs, pad=(0, 0))
            src_t = stage_h2d_upload(
                self,
                torch.tensor([s for s, _ in log_offset_pairs], dtype=torch.long),
            )
            dst_t = stage_h2d_upload(
                self,
                torch.tensor([d for _, d in log_offset_pairs], dtype=torch.long),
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

    def _gdn_seed_uploads(
        self,
        spec_seed: bool,
        spec_dsts: list[int],
        log_offset_pairs: list[tuple[int, int]],
        offset_pairs: list[tuple[int, int]],
        per_raw_spec: dict[tuple[int, ...], tuple[list[torch.Tensor], list[list[int]]]],
        per_raw: dict[tuple[int, ...], tuple[list[torch.Tensor], list[int], list[int]]],
        window: int,
    ) -> list[tuple[Any, torch.Tensor]]:
        """Build host index arrays for packed mamba seed-copy uploads."""
        ups: list[tuple[Any, torch.Tensor]] = []
        if spec_seed and log_offset_pairs:
            log_pairs = self._pad_to_bucket(log_offset_pairs, pad=(0, 0))
            ups.append(
                (
                    "log_mig_src",
                    torch.tensor([s for s, _ in log_pairs], dtype=torch.long),
                )
            )
            ups.append(
                (
                    "log_mig_dst",
                    torch.tensor([d for _, d in log_pairs], dtype=torch.long),
                )
            )
        if spec_seed and spec_dsts:
            ups.append(
                (
                    "seed_dst",
                    torch.tensor(self._pad_to_bucket(spec_dsts), dtype=torch.long),
                )
            )
        elif self.mamba_slot_read_offsets is not None and offset_pairs:
            pairs = self._pad_to_bucket(offset_pairs, pad=(0, 0))
            ups.append(
                ("mig_src", torch.tensor([s for s, _ in pairs], dtype=torch.long))
            )
            ups.append(
                ("mig_dst", torch.tensor([d for _, d in pairs], dtype=torch.long))
            )
        for i, (_raws, rows) in enumerate(per_raw_spec.values()):
            rows = self._pad_to_bucket(rows, pad=[0, 1, 0, 0] + [0] * window)
            ups.append((("spec", i), torch.tensor(rows, dtype=torch.long)))
        for i, (_raws, srcs, dsts) in enumerate(per_raw.values()):
            ups.append(
                (
                    ("raw_src", i),
                    torch.tensor(self._pad_to_bucket(srcs), dtype=torch.int32),
                )
            )
            ups.append(
                (
                    ("raw_dst", i),
                    torch.tensor(self._pad_to_bucket(dsts), dtype=torch.int32),
                )
            )
        return ups

    def _gdn_packed_upload(
        self, ups: list[tuple[Any, torch.Tensor]]
    ) -> dict[Any, torch.Tensor]:
        """One H2D per dtype: concatenate flattened arrays, upload once, and
        return a device view per array with its original shape."""
        by_dtype: dict[torch.dtype, list[tuple[Any, torch.Tensor]]] = {}
        for key, t in ups:
            by_dtype.setdefault(t.dtype, []).append((key, t))
        out: dict[Any, torch.Tensor] = {}
        for items in by_dtype.values():
            flat = torch.cat([t.reshape(-1) for _, t in items])
            dev = stage_h2d_upload(self, flat)
            off = 0
            for key, t in items:
                n = t.numel()
                out[key] = dev[off : off + n].view(t.shape)
                off += n
        return out

    def _apply_gdn_seed_copies_packed(
        self,
        spec_seed: bool,
        spec_dsts: list[int],
        log_offset_pairs: list[tuple[int, int]],
        offset_pairs: list[tuple[int, int]],
        per_raw_spec: dict[tuple[int, ...], tuple[list[torch.Tensor], list[list[int]]]],
        per_raw: dict[tuple[int, ...], tuple[list[torch.Tensor], list[int], list[int]]],
        window: int,
    ) -> None:
        """Upload a step's mamba seed-copy index tensors once per dtype."""
        ups = self._gdn_seed_uploads(
            spec_seed,
            spec_dsts,
            log_offset_pairs,
            offset_pairs,
            per_raw_spec,
            per_raw,
            window,
        )
        dev = self._gdn_packed_upload(ups)
        check = envs.VLLM_TPU_GDN_SEED_COPY_PACKED_CHECK
        if check and getattr(self, "_gdn_packed_checked", 0) < check:
            self._gdn_packed_checked = getattr(self, "_gdn_packed_checked", 0) + 1
            for key, t in ups:
                got = dev[key].cpu()
                if (
                    got.dtype != t.dtype
                    or got.shape != t.shape
                    or not torch.equal(got, t)
                ):
                    raise RuntimeError(
                        f"GDN seed copy packed check mismatch at {key}: "
                        f"packed {got.tolist()} != per-tensor {t.tolist()}"
                    )
        if "log_mig_src" in dev:
            assert self.mamba_slot_read_offsets is not None
            _rollback_offsets_migrate(
                self.mamba_slot_read_offsets, dev["log_mig_src"], dev["log_mig_dst"]
            )
        if "seed_dst" in dev:
            assert self.mamba_slot_read_offsets is not None
            _rollback_offsets_seed(self.mamba_slot_read_offsets, dev["seed_dst"])
        elif "mig_src" in dev:
            assert self.mamba_slot_read_offsets is not None
            _rollback_offsets_migrate(
                self.mamba_slot_read_offsets, dev["mig_src"], dev["mig_dst"]
            )
        for i, (raws, _rows) in enumerate(per_raw_spec.values()):
            offsets = self.mamba_slot_read_offsets
            assert offsets is not None
            packed = dev[("spec", i)]
            fn = (
                _spec_seed_rows_compiled
                if packed.device.type == "tpu"
                else _spec_seed_rows_impl
            )
            src_t, dst_t = fn(offsets, packed, self._pool_block_split)
            self._pending_mamba_state_copies.append((raws, src_t, dst_t))
        for i, (raws, _srcs, _dsts) in enumerate(per_raw.values()):
            self._pending_mamba_state_copies.append(
                (raws, dev[("raw_src", i)], dev[("raw_dst", i)])
            )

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

    def _pad_dev_to_bucket(self, ids: torch.Tensor) -> torch.Tensor:
        """`_pad_to_bucket` for an already-on-device id tensor."""
        n = int(ids.shape[0])
        padded = self._bucket_len(n)
        if padded == n:
            return ids
        return torch.cat(
            [
                ids,
                torch.zeros(padded - n, dtype=ids.dtype, device=ids.device),
            ]
        )

    def _expand_pool_split(
        self, src: torch.Tensor, dst: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Device twin of the manager-block -> pool-block expansion.

        The pool is born at kernel granularity: a manager state block is
        `split` consecutive pool blocks.
        """
        split = self._pool_block_split
        if split <= 1:
            return src, dst
        j = torch.arange(split, dtype=src.dtype, device=src.device)
        return (
            (src.unsqueeze(1) * split + j).reshape(-1),
            (dst.unsqueeze(1) * split + j).reshape(-1),
        )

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

    def _mamba_column_stride(self) -> int:
        """Logical (whole-sequence) tokens per mamba block-table column, the
        allocator's stride."""
        # Three block sizes describe the mamba tables and only one is correct:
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
        return self._mamba_state_block_size * cp_world_size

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
        with self._precompile_timed("dense KV CoW copies"):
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
        """Vectorized rejected-count seq/pos index build for `_prepare_inputs`.

        Bitwise-identical to the per-request loop; returns False to leave the
        arrays untouched for the stock loop.
        """
        if num_reqs > seq_idx_np.shape[0] or num_reqs < hostdiet.REQVEC_MIN_REQS:
            return False
        ids = self.input_batch.req_ids[start_index : start_index + num_reqs]
        if len(ids) != num_reqs:
            return False
        n = np.asarray(num_scheduled_tokens_per_req[:num_reqs], dtype=np.int64)
        if n.shape[0] != num_reqs:
            return False
        assert self._pre_async_results is not None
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
        self,
        start_index: int,
        num_reqs: int,
        num_scheduled_tokens_per_req: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Vectorized `_prepare_async_token_substitution_indices` via numpy.

        Returns bitwise-identical int32 index arrays, or None to run stock loop.
        """
        pre = self._pre_async_results
        if pre is None or num_reqs < hostdiet.REQVEC_MIN_REQS:
            return None
        if self.pcp_manager is not None and self.pcp_manager.sharding_plan is not None:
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
        if hostdiet.reqvec_enabled():
            fast = self._hd_substitution_indices(
                start_index, num_reqs, num_scheduled_tokens_per_req
            )
            if fast is not None:
                return fast

        token_in_tpu_cur_input_indices_list = []
        token_in_tpu_pre_next_tokens_indices_list = []
        acc_cur_len = 0
        layout_plan = self._last_sequence_layout_plan
        pcp_manager = self.pcp_manager
        pcp_plan = None if pcp_manager is None else pcp_manager.sharding_plan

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
                if pcp_plan is not None:
                    cur_input_index = pcp_plan.local_index_for_request_major_token(
                        request_major_index
                    )
                elif layout_plan is None:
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

    def _postfwd_subst_indices(
        self, input_len: int, cur_np: np.ndarray, pre_np: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build padded device substitution indices cached by value."""
        key = (input_len, cur_np.tobytes(), pre_np.tobytes())
        cached = self.__dict__.get("_postfwd_subst_cache")
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        missing = np.ones(input_len, dtype=bool)
        missing[cur_np] = False
        cur = np.concatenate((cur_np, np.flatnonzero(missing).astype(np.int32)))
        pre = np.pad(
            pre_np, (0, input_len - len(pre_np)), mode="constant", constant_values=-1
        )
        cur_dev = stage_h2d_upload(self, torch.from_numpy(cur))
        pre_dev = stage_h2d_upload(self, torch.from_numpy(pre))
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
        """Run deferred rejected-draft subtraction, substitution, and draft
        extraction as one compiled program; fall back to separate calls if
        unwarmed during serving.
        """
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
                adc=adc,
            )
        num_rejected, seq_idx, pos_idx = pending
        pre = self._pre_async_results
        cur_np, pre_np = self._prepare_async_token_substitution_indices(
            start_index, num_reqs, num_scheduled_tokens_per_req
        )
        args = None
        key: Any = None
        warm: Any = None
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
            if key not in warm and self.warmup_done:
                args = None
        stats = self.__dict__.setdefault("_postfwd_stats", [0, 0])
        if args is None:
            stats[1] += 1
            seq_lens, self.position_ids = compiled_subtract_num_rejected_tokens(
                seq_lens, self.position_ids, num_rejected, seq_idx, pos_idx
            )
        else:
            merged = (
                _adapt_carry.run_merged(self, adc, "postfwd", args, key)
                if adc is not None
                else None
            )
            seq_lens, self.position_ids, input_ids, draft_token_ids = (
                merged if merged is not None else _postfwd_subst_fused(*args)
            )
            warm.add(key)
            stats[0] += 1
            self._postfwd_fused_out = (start_index, input_ids, draft_token_ids)
        n = stats[0] + stats[1]
        if n == 1 or n % 5000 == 0:
            logger.info(
                "POSTFWD_FUSED: %d fused, %d separate; %d warmed shapes",
                stats[0],
                stats[1],
                len(self.__dict__.get("_postfwd_warm_keys", ())),
            )
        return seq_lens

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
                    and self._pre_async_results.next_tokens_tpu.numel()
                    >= len(input_ids)
                ):
                    return glue_fold.glue_pre(
                        self,
                        input_ids,
                        None,
                        None,
                        self.__dict__.pop("_glue_pre_md"),
                    )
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

                _l6_fskip.S.n += 1
                cur_input_indices = torch.from_numpy(
                    padded_token_in_tpu_cur_input_indices
                ).to(self.device, non_blocking=True)
                pre_next_tokens_indices = torch.from_numpy(
                    padded_token_in_tpu_pre_next_tokens_indices
                ).to(self.device, non_blocking=True)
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

            _l6_fskip.S.n += 1
            cur_input_indices = torch.from_numpy(
                padded_token_in_tpu_cur_input_indices
            ).to(self.device, non_blocking=True)
            pre_next_tokens_indices = torch.from_numpy(
                padded_token_in_tpu_pre_next_tokens_indices
            ).to(self.device, non_blocking=True)

        glue_md = (
            self.__dict__.pop("_glue_pre_md", None) if envs.VLLM_TPU_GLUE_FOLD else None
        )
        if glue_md is not None:
            return glue_fold.glue_pre(
                self, input_ids, cur_input_indices, pre_next_tokens_indices, glue_md
            )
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

    def _unmap_disjoint_async_results(self) -> None:
        """Unmap the previous step's results when no request of this step
        continues one of its requests.

        This step then reads none of their outputs: the previous step's
        requests committed no tokens (partial prefill chunks) or left the batch
        (finished, preempted or not scheduled), as on every step of one-token
        requests. Their rollback records stay: a request that was not scheduled
        can return in a later step, and vLLM does not resend its tokens then
        (CachedRequestData carries no token history), so _modify_prev_results()
        must still settle its req_state.output_token_ids. Requests outside the
        batch skip the input_batch write there.

        Their D2H copy may still be in flight. Keep the results instead of
        waiting on it here, which would stall the host before this step's
        forward: sample_tokens() waits on them in _modify_prev_results() and
        replaces them, or execute_model() does on a zero-token step. Never drop
        them unsynchronized: on TP ranks other than the executor's output rank,
        vLLM may discard the AsyncTPUModelRunnerOutput when the RPC returns,
        leaving these results the only owner of the copy, whose buffers would
        be freed mid-transfer.
        """
        pre = self._pre_async_results
        if pre is None or not pre.req_id_to_index_copy:
            return
        current_req_ids = set(self.input_batch.req_ids[: self.input_batch.num_reqs])
        if any(req_id in current_req_ids for req_id in pre.req_id_to_index_copy):
            return
        # With nothing mapped, _prepare_inputs substitutes no tokens and skips
        # the rejected-token subtraction.
        pre.req_id_to_index_copy.clear()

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
        # Marker read back with getattr() above; InputBatch does not declare it.
        # pyrefly: ignore[missing-attribute]
        input_batch._tpu_spec_room_guard = True

    def _update_states(self, scheduler_output: "SchedulerOutput") -> Any:
        if self._pp_last_async_output:
            # sample_tokens returned without the tokens; they come back here.
            # Before the base update, which rebuilds resumed requests from
            # their output_token_ids.
            pp_last_async_output.apply_scheduled_token_ids(
                self.requests, self.input_batch, scheduler_output.scheduled_cached_reqs
            )
        # A resumed request was reported in preempted_req_ids in an earlier
        # step (vLLM schedules no waiting request in a step that preempts), so
        # it is already dropped.
        invalidated_req_ids = scheduler_output.finished_req_ids | (
            scheduler_output.preempted_req_ids or set()
        )
        for req_id in invalidated_req_ids:
            self._mamba_state_pos.pop(req_id, None)
            slot = self._mamba_slot_by_req_id.pop(req_id, None)
            if slot is not None:
                self._free_mamba_slots.append(slot)
        self._mamba_offset_seeded.difference_update(invalidated_req_ids)
        if self._bounded_replay is not None:
            self._bounded_replay.discard(invalidated_req_ids)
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
        # the copy field from it; state updates stay intact. The base never
        # zeroes `new_block_ids_to_zero` on TPU (`_zero_block_ids` needs a
        # `_kv_block_zeroer`, which only GPU workers build), and none is
        # needed. A request with no history: the GDN kernels read its state
        # only when `has_initial_state = (seq_lens - query_lens) > 0`
        # (kernels/gdn/v3/metadata.py) and use zeros otherwise
        # (kernels/gdn/v3/vmem_ldst.py). A request with history that moves
        # to a new state block (mamba align mode):
        # `_collect_mamba_state_seed_copies` stages a copy from the previous
        # block, which `_flush_mamba_state_seed_copies` runs before the forward.
        base_output = (
            dataclasses.replace(scheduler_output, kv_cache_block_copies=None)
            if use_page_local_copy or use_dense_copy
            else scheduler_output
        )
        result = super()._update_states(base_output)
        if gc_worker.is_policy_on():
            gc_worker.untrack_new(self.requests, scheduler_output)
        self._min_tokens.discard(scheduler_output.finished_req_ids)
        for new_req in scheduler_output.scheduled_new_reqs:
            self._min_tokens.add(new_req.req_id, new_req.sampling_params)
        if self._bounded_replay is not None:
            self._bounded_replay.update(scheduler_output)
        if self._thinking_budget is not None:
            self._thinking_budget.update_states(
                scheduler_output, self.input_batch.req_id_to_index, self.requests
            )
        if self._trace_replay is not None:
            self._trace_replay.update_states(scheduler_output)
        if use_page_local_copy:
            self._apply_kv_cache_block_copies(copies)
        elif use_dense_copy:
            self._apply_dense_kv_cache_block_copies(copies)
        return result

    def _prepare_prompt_tails(self, scheduler_output: "SchedulerOutput") -> None:
        """Accept prompts shipped as ``PromptTail`` (``VLLM_TPU_PD_PROMPT_TAIL``)
        and validate no admitted or re-entering request reads below its tail."""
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
        resumed = getattr(cached, "resumed_req_ids", ())
        all_token_ids = getattr(cached, "all_token_ids", None) or {}
        for i, req_id in enumerate(cached.req_ids):
            state = self.requests.get(req_id)
            if state is None or not isinstance(state.prompt_token_ids, PromptTail):
                continue
            tail = state.prompt_token_ids
            if req_id in in_batch and req_id not in resumed:
                continue
            if cached.num_computed_tokens[i] - tail.start >= MIN_TOKENS_BELOW_COMPUTED:
                continue
            full = all_token_ids.get(req_id)
            if full is None or len(full) < tail.length:
                raise PromptTailError(
                    f"request {req_id} re-enters the batch at num_computed_tokens "
                    f"{cached.num_computed_tokens[i]}, below its {tail!r}, and "
                    "the scheduler did not ship its token ids"
                )
            state.prompt_token_ids = list(full[: tail.length])
        self._install_prompt_tail_add_request()

    def _install_prompt_tail_add_request(self) -> None:
        """Wrap ``InputBatch.add_request`` to stage ``PromptTail`` via a
        zero-strided full-length view and then copy only ``[start, length)``."""
        batch = self.input_batch
        if getattr(batch, "_tpu_prompt_tail_wrapped", False):
            return
        orig = batch.add_request

        def tail_add_request(request: Any, *args: Any, **kwargs: Any) -> int:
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

        # pyrefly: ignore[bad-assignment]
        batch.add_request = tail_add_request
        # pyrefly: ignore[missing-attribute]
        batch._tpu_prompt_tail_wrapped = True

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

        # Wait even when there is nothing to roll back: every caller drops or
        # replaces these results afterwards, and on non-output TP ranks they can
        # be the only owner of the in-flight D2H copy.
        if gc_worker.is_log_on():
            gc_worker.step_wait()
        pre_next_tokens_cpu = self._pre_async_results.wait_for_copy()
        assert pre_next_tokens_cpu is not None

        pre_next_tokens_cpu = pre_next_tokens_cpu[: len(pre_req_ids)]
        max_gen_len = pre_next_tokens_cpu.shape[-1]

        hd_commit = (
            hostdiet.reqvec_enabled()
            and max_gen_len > 1
            and len(pre_request_seq_lens) >= hostdiet.REQVEC_MIN_REQS
            and pre_next_tokens_cpu.device.type == "cpu"
            and pre_next_tokens_cpu.dtype in (torch.int32, torch.int64)
            and not pre_next_tokens_cpu.requires_grad
        )
        hd_rows: list[int] = []
        hd_cols: list[int] = []
        hd_vals: list[int] = []
        pre_copy_state = getattr(self._pre_async_results, "copy_state", None)
        if (
            isinstance(pre_copy_state, AsyncTPUCopyState)
            and pre_copy_state.l6_lists
            and pre_next_tokens_cpu.dim() == 2
        ):
            # q38 L6-H2 TOKEN-LISTS-ONCE (lever toklists): the copy's Python
            # rows, converted once and shared with get_output on the output thread.
            valid_sampled_token_ids = l6_main_rows(
                pre_copy_state, len(pre_req_ids), max_gen_len, pre_next_tokens_cpu
            )
        elif hd_commit:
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
            if hd_commit and start_idx >= 0:
                n_s = end_tok_idx - start_idx
                hd_rows.extend([req_idx] * n_s)
                hd_cols.extend(range(start_idx, end_tok_idx))
                hd_vals.extend(sampled_ids)
                continue
            self.input_batch.token_ids_cpu[req_idx, target_slice] = sampled_ids
        if hd_commit and hd_rows:
            self.input_batch.token_ids_cpu[hd_rows, hd_cols] = hd_vals
        if carry_rej is not None:
            _decode_carry.record_rejected(self, self._pre_async_results, carry_rej)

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

    @helper_compile("tpu_pin_drafts_to_rank0")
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

    def _scheduled_draft_counts(
        self,
        req_offset: int,
        num_reqs: int,
        padded_num_reqs: int,
        md: SpecDecodeMetadata | None,
    ) -> torch.Tensor | None:
        """Each chunk row's scheduled draft count, or None when adaptive
        verification trimmed none of the chunk's drafts.

        The scheduler advanced positions by every draft it scheduled, so the
        async rollback counts a trimmed draft as rejected."""
        manager = self._adaptive_verification
        if manager is None or not manager.step_trimmed:
            return None
        req_ids = cast(
            list[str], self.input_batch.req_ids[req_offset : req_offset + num_reqs]
        )
        trimmed = np.fromiter(
            (manager.step_trimmed.get(r, 0) for r in req_ids),
            dtype=np.int32,
            count=num_reqs,
        )
        if not trimmed.any():
            return None
        if md is not None:
            trimmed += md.draft_lengths_cpu
        counts = zeros_h2d_source(self, padded_num_reqs)
        counts[:num_reqs] = torch.from_numpy(trimmed)
        # The copy is asynchronous, so the staging fence keeps its CPU source.
        return stage_h2d_upload(self, counts)

    def _record_draft_confidences(self) -> None:
        """Hand this step's proposal confidences to adaptive verification."""
        manager = self._adaptive_verification
        assert manager is not None and isinstance(self.drafter, DSparkProposer)
        confidences = self.drafter.take_draft_confidences()
        if confidences is None:
            return
        chunks = confidences.chunks
        if self._tp_rank0_confidence_mask is not None:
            # Every TP rank must trim alike, and drafters do not promise
            # bit-identical confidences across ranks.
            chunks = [
                self._tpu_pin_drafts_to_rank0(c, self._tp_rank0_confidence_mask)
                for c in chunks
            ]
        req_ids = [
            cast(str, req_id)
            for start, num_reqs in confidences.spans
            for req_id in self.input_batch.req_ids[start : start + num_reqs]
        ]
        manager.record_confidences(
            req_ids, chunks, [num_reqs for _, num_reqs in confidences.spans]
        )

    def _readmit_trimmed_drafts(
        self,
        scheduler_output: "SchedulerOutput",
        local_num_chunks: int,
        target_num_chunks: int,
    ) -> "tuple[SchedulerOutput, int, int] | None":
        """Under DP lockstep, carry this rank's trimmed drafts in the padding
        of the DP-wide bucket (`AdaptiveVerificationManager.expand`).

        Returns the expanded scheduler output, with the input batch's spec
        tokens and segment order updated to it, and its
        `(num_decode, num_windowed)` split; None when nothing changes."""
        manager = self._adaptive_verification
        if (
            manager is None
            or self._dp_target_bucket is None
            or not local_num_chunks == target_num_chunks == 1
        ):
            return None
        expanded = manager.expand(
            self._dp_target_bucket - scheduler_output.total_num_scheduled_tokens
        )
        if expanded is None:
            return None
        scheduler_output, changed_req_ids = expanded
        for req_id in changed_req_ids:
            self.input_batch.update_req_spec_token_ids(
                self.requests[req_id], scheduler_output.scheduled_spec_decode_tokens
            )
        num_decode_reqs, num_windowed_reqs = self._reorder_batch_for_rpa(
            scheduler_output
        )
        return scheduler_output, num_decode_reqs, num_windowed_reqs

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
            folded = glue_fold.glue_assemble(self, drafts, next_tokens_per_chunk, state)
            if folded is not None:
                return folded
        assert drafts is not None, (
            "async spec substitution requires the eagle3 drafts proposed "
            "earlier in sample_tokens"
        )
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
        next_tokens_tpu_chunks: list[torch.Tensor] = []
        next_token_indices: dict[int, int] = {}
        num_rejected_chunks: list[torch.Tensor] = []
        num_draft_per_req: dict[int, int] = {}
        req_offset = 0
        padded_req_offset = 0
        any_trimmed = False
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
            scheduled = self._scheduled_draft_counts(
                req_offset, num_reqs, chunk_padded_num_reqs, md
            )
            if scheduled is not None:
                any_trimmed = True
            if md is not None:
                if scheduled is None:
                    scheduled = fit_rows(md.draft_lengths, chunk_padded_num_reqs)
                num_rejected_chunks.append(compute_num_rejected(nt_chunk, scheduled))
                for r in range(num_reqs):
                    num_draft_per_req[req_offset + r] = int(md.draft_lengths_cpu[r])
            else:
                # No drafts were verified this step, so there is no
                # speculative output-placeholder rollback; drafts trimmed by
                # adaptive verification still roll back as rejected.
                num_rejected_chunks.append(
                    torch.zeros(
                        chunk_padded_num_reqs, dtype=torch.int32, device=nt_chunk.device
                    )
                    if scheduled is None
                    else scheduled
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
        md0 = (
            state.spec_decode_metadata_list[0]
            if state.spec_decode_metadata_list
            else None
        )
        if (
            envs.VLLM_TPU_GLUE_FOLD
            and spec_num_rejected is not None
            and len(num_rejected_chunks) == 1
            and md0 is not None
            and not any_trimmed
        ):
            glue_fold.glue_park_rejected(
                self, spec_num_rejected, (next_tokens_per_chunk[0], md0.draft_lengths)
            )
        if (
            draft_asm is not None
            and len(next_tokens_tpu_chunks) == 1
            and spec_num_rejected is not None
        ):
            draft_asm.check_tail(next_tokens_tpu_chunks[0], spec_num_rejected)
        return (
            next_tokens_tpu_chunks,
            next_token_indices,
            spec_num_rejected,
            num_draft_per_req,
        )

    def _pad_rejected(self, num_rejected: torch.Tensor) -> torch.Tensor:
        """Pad ``spec_num_rejected`` to ``max_num_reqs`` when
        ``VLLM_TPU_SPEC_TAIL_REJ_PAD`` is enabled so downstream substitution
        sees a fixed shape across live request counts."""
        if (
            envs.VLLM_TPU_SPEC_TAIL_REJ_PAD
            and num_rejected.shape[0] < self.max_num_reqs
        ):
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
        all_zero_rej = True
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
            # A step whose drafts adaptive verification trimmed entirely runs
            # here; the trimmed drafts roll back as rejected.
            scheduled = self._scheduled_draft_counts(
                req_offset, n, chunk_padded_num_reqs, None
            )
            if scheduled is not None:
                all_zero_rej = False
            num_rejected_chunks.append(
                torch.zeros(chunk_padded_num_reqs, dtype=torch.int32, device=src.device)
                if scheduled is None
                else scheduled
            )
            for r in range(n):
                next_token_indices[req_offset + r] = padded_req_offset + r
                # These drafts belong to the NEXT step. The current prefill
                # sampled one token and has only one output placeholder.
                num_draft_per_req[req_offset + r] = 0
            req_offset += n
            padded_req_offset += chunk_padded_num_reqs
        spec_num_rejected = (
            self._pad_rejected(torch.cat(num_rejected_chunks))
            if num_rejected_chunks
            else None
        )
        if envs.VLLM_TPU_GLUE_FOLD and spec_num_rejected is not None and all_zero_rej:
            glue_fold.glue_park_rejected(self, spec_num_rejected, None)
        return (
            next_tokens_tpu_chunks,
            next_token_indices,
            spec_num_rejected,
            num_draft_per_req,
        )

    # TODO: unify sequence_plan and pcp_manager so that
    # pcp manager own both pcp sharding plan.
    def get_pcp_planner(self) -> PcpManager | SequenceLayoutPlanner:
        if self.pcp_manager is not None:
            return self.pcp_manager
        assert self.sequence_layout_planner is not None
        return self.sequence_layout_planner

    def _finalize_hidden_states(
        self, hidden_states: torch.Tensor, layout_plan: Any
    ) -> torch.Tensor:
        if self.pcp_manager is not None:
            return self.pcp_manager.finalize_hidden_states(hidden_states)
        assert self.sequence_layout_planner is not None
        return self.sequence_layout_planner.finalize_hidden_states(
            hidden_states, layout_plan
        )

    def _maybe_select_logits_hidden_states(
        self,
        hidden_states: torch.Tensor,
        layout_plan: Any,
        logits_indices: torch.Tensor,
    ) -> torch.Tensor | None:
        if self.pcp_manager is not None:
            return self.pcp_manager.maybe_select_logits_hidden_states(hidden_states)
        assert self.sequence_layout_planner is not None
        return self.sequence_layout_planner.maybe_select_logits_hidden_states(
            hidden_states, layout_plan, logits_indices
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
        # q38 L6 lever pshort (runner/l6_prep_short.py): a carried steady step's
        # short path returns here; None runs the full path below.
        if (
            _l6_ab.ACTIVE
            and (
                short := _l6_pshort.run(
                    self,
                    scheduler_output,
                    start_index,
                    num_decode_reqs,
                    num_windowed_reqs,
                    rpa_num_decode_reqs,
                )
            )
            is not None
        ):
            return short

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
            chunk_capacity = self.num_reqs_max_model_len
        else:
            assert self.num_reqs_most_model_len is not None
            chunk_capacity = self.num_reqs_most_model_len
        chunk_num_reqs = _compute_num_reqs_in_chunk(
            self, start_index, num_reqs, chunk_capacity, num_scheduled_tokens_per_req
        )
        num_scheduled_tokens_per_req = num_scheduled_tokens_per_req[:chunk_num_reqs]
        end_index = start_index + chunk_num_reqs
        max_num_scheduled_tokens_all_reqs = max(num_scheduled_tokens_per_req)
        num_scheduled_tokens_per_req = np.array(
            num_scheduled_tokens_per_req, dtype=np.int32
        )
        total_num_scheduled_tokens = sum(num_scheduled_tokens_per_req)
        assert max_num_scheduled_tokens_all_reqs > 0

        num_reqs = len(num_scheduled_tokens_per_req)

        pcp_planner = self.get_pcp_planner()
        required_host_tokens = int(total_num_scheduled_tokens)
        if self.uses_mrope:
            # _calc_mrope_positions writes positions for all requests in the step.
            required_host_tokens = max(
                required_host_tokens, int(scheduler_output.total_num_scheduled_tokens)
            )
        pcp_planner.reserve_host_token_capacity(self, required_host_tokens)

        if self.uses_mrope:
            self._calc_mrope_positions(scheduler_output)
            if start_index > 0:
                mrope_offset = sum(
                    int(scheduler_output.num_scheduled_tokens[req_id])
                    for req_id in self.input_batch.req_ids[:start_index]
                    if req_id is not None
                    and req_id in scheduler_output.num_scheduled_tokens
                )
                if mrope_offset > 0:
                    chunk_tokens = int(total_num_scheduled_tokens)
                    end_col = mrope_offset + chunk_tokens
                    mrope_cols = int(self.mrope_positions.cpu.shape[1])
                    if end_col > mrope_cols:
                        raise ValueError(
                            f"mrope_positions buffer ({mrope_cols} cols) is smaller "
                            f"than chunk end offset {end_col}."
                        )
                    self.mrope_positions.cpu[:, :chunk_tokens] = (
                        self.mrope_positions.cpu[:, mrope_offset:end_col].clone()
                    )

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
        else:
            # General path: mixed prefill + decode.
            # Get request indices.
            req_indices = np.repeat(
                self.arange_np[start_index : start_index + num_reqs],
                num_scheduled_tokens_per_req,
            )

            # Get batched arange.
            # E.g., [2, 5, 3] -> [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
            if hostdiet.reqvec_enabled() and num_reqs >= hostdiet.REQVEC_MIN_REQS:
                hostdiet.count("reqvec_arange")
                n64 = num_scheduled_tokens_per_req.astype(np.int64)
                arange = np.arange(
                    int(n64.sum()), dtype=self.arange_np.dtype
                ) - np.repeat(np.cumsum(n64) - n64, n64).astype(self.arange_np.dtype)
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
            self.input_batch.num_computed_tokens_cpu[
                start_index : start_index + num_reqs
            ],
            num_scheduled_tokens_per_req,
        )
        if self._prefill_ckpt_units is not None:
            assert self._prefill_ckpt_offsets_cpu is not None
            self._prefill_ckpt_units.fill_offsets(
                self._prefill_ckpt_offsets_cpu.numpy(),
                self.seq_lens_np[:num_reqs],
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

        if self.pcp_manager is not None:
            self.pcp_manager.prepare_real(
                runner=self,
                scheduler_output=scheduler_output,
                start_index=start_index,
                num_reqs=num_reqs,
                num_scheduled_tokens_per_req=num_scheduled_tokens_per_req,
                total_num_scheduled_tokens=int(total_num_scheduled_tokens),
                target_num_reqs=target_num_reqs,
                padded_num_reqs=padded_num_reqs,
            )
            pcp_plan = self.pcp_manager.sharding_plan
            layout_plan = (
                self.pcp_manager.draft_layout()
                if self.speculative_config is not None
                else None
            )
            layout_descriptor = self.pcp_manager.sequence_layout_descriptor
            meta_num_reqs = pcp_plan.local_num_reqs
            global_num_tokens = pcp_plan.global_num_tokens
            padded_total_num_scheduled_tokens = pcp_plan.global_padded_num_tokens
            local_total_num_scheduled_tokens = pcp_plan.local_num_tokens
            local_padded_total_num_scheduled_tokens = pcp_plan.local_padded_num_tokens
            local_token_slice = pcp_plan.token_slice
            logits_indices_cpu = pcp_plan.logits_indices_cpu
            # Tokens are repacked rank-major, so there is no padding tail.
            zero_pad_tail = False
            self._last_sequence_layout_plan = None
        else:
            assert self.sequence_layout_planner is not None
            layout_plan = self.sequence_layout_planner.prepare_real(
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
            pcp_plan = None
            layout_descriptor = layout_plan.descriptor
            meta_num_reqs = num_reqs
            global_num_tokens = layout_plan.global_num_tokens
            padded_total_num_scheduled_tokens = layout_plan.global_padded_num_tokens
            local_total_num_scheduled_tokens = layout_plan.local_num_tokens
            local_padded_total_num_scheduled_tokens = (
                layout_plan.local_padded_num_tokens
            )
            local_token_slice = layout_plan.token_slice
            logits_indices_cpu = layout_plan.logits_indices_cpu
            zero_pad_tail = layout_plan.kind is SequenceLayoutKind.ALL
            self._last_sequence_layout_plan = layout_plan
        request_major_input_ids = None
        if self._pcp_enabled and self._mtp_enabled:
            assert request_major_input_ids_cpu is not None
            request_major_input_ids_cpu_padded = torch.zeros(
                padded_total_num_scheduled_tokens,
                dtype=request_major_input_ids_cpu.dtype,
            )
            request_major_input_ids_cpu_padded.narrow(0, 0, global_num_tokens).copy_(
                request_major_input_ids_cpu
            )
            _l6_fskip.S.n += 1
            request_major_input_ids = request_major_input_ids_cpu_padded.to(
                self.device, non_blocking=True
            )
        if zero_pad_tail:
            # Zero out to avoid spurious values from prev iteration.
            self.input_ids_cpu[
                total_num_scheduled_tokens:padded_total_num_scheduled_tokens
            ] = 0
        if use_max_model_len:
            target_num_reqs = self.num_reqs_max_model_len
        else:
            assert self.num_reqs_most_model_len is not None
            target_num_reqs = self.num_reqs_most_model_len
        subtract_rejected = bool(
            self.scheduler_config.async_scheduling
            and self.speculative_config
            and self._pre_async_results is not None
            and self._pre_async_results.spec_decode_num_rejected_tokens is not None
            and self._pre_async_results.req_id_to_index_copy
        )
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
        # On a TPU step that subtracts the rejected counts, 1-D positions and
        # seq_lens go up as one transfer, split inside the compiled
        # subtract (`compiled_subtract_rejected_packed`).
        packed_rejected = (
            subtract_rejected
            and not self.uses_mrope
            and self.device.type == "tpu"
            and not envs.VLLM_TPU_POSTFWD_FUSED
            and not (l6 is not None and l6.carry is not None)
        )
        seq_lens: torch.Tensor | None = None
        if l6 is not None and l6.carry is not None:
            self.input_ids = l6.carry.input_ids
            self.position_ids = l6.carry.positions
            seq_lens = l6.carry.seq_lens
            _l6_fskip.S.carried = True
        else:
            _l6_fskip.S.n += 1
            self.input_ids = self.input_ids_cpu[local_token_slice].to(
                self.device, non_blocking=True
            )
            if self.uses_mrope:
                if zero_pad_tail:
                    self.mrope_positions.cpu[
                        :, total_num_scheduled_tokens:padded_total_num_scheduled_tokens
                    ] = 0
                self.position_ids = self.mrope_positions.cpu[:, local_token_slice].to(
                    self.device, non_blocking=True
                )
            elif not packed_rejected:
                self.position_ids = self.positions_cpu[local_token_slice].to(
                    self.device, non_blocking=True
                )
            if not packed_rejected:
                seq_lens = self.seq_lens_cpu[:target_num_reqs].to(
                    self.device, non_blocking=True
                )

        # Async spec: seq_lens/positions were advanced optimistically (every
        # draft from the previous step assumed accepted). Subtract the real
        # per-request rejected count on-device, keyed by req position.
        # req_id_to_index_copy is empty for results that no request of this step
        # continues, which _unmap_disjoint_async_results() keeps until
        # sample_tokens() waits on their copy. Nothing maps then, and under PCP
        # the full-size index arrays below would not match this rank's shard of
        # position_ids.
        postfwd_pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if subtract_rejected:
            assert self._pre_async_results is not None
            num_rejected = self._pre_async_results.spec_decode_num_rejected_tokens
            assert num_rejected is not None
            if l6 is not None and l6.carry is not None and l6.carry.map_same:
                postfwd_pending = (
                    num_rejected,
                    l6.carry.seq_idx_dev,
                    l6.carry.pos_idx_dev,
                )
            else:
                seq_idx_np = np.full(target_num_reqs, -1, dtype=np.int32)
                pos_idx_np = np.full(
                    padded_total_num_scheduled_tokens, -1, dtype=np.int32
                )
                acc = 0
                if hostdiet.reqvec_enabled() and self._hd_rejected_index(
                    seq_idx_np,
                    pos_idx_np,
                    start_index,
                    num_reqs,
                    num_scheduled_tokens_per_req,
                ):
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
                if envs.VLLM_TPU_POSTFWD_FUSED and self.position_ids.ndim == 1:
                    postfwd_pending = (num_rejected, *subtract_idx)
                elif packed_rejected:
                    seq_lens, self.position_ids = compiled_subtract_rejected_packed(
                        self._stage_seq_lens_positions(
                            self.seq_lens_cpu[:target_num_reqs],
                            self.positions_cpu[local_token_slice],
                        ),
                        target_num_reqs,
                        num_rejected,
                        *subtract_idx,
                    )
                else:
                    assert seq_lens is not None
                    subtract_fn = (
                        functools.partial(glue_fold.glue_subtract, self)
                        if envs.VLLM_TPU_GLUE_FOLD
                        else compiled_subtract_num_rejected_tokens
                    )
                    seq_lens, self.position_ids = subtract_fn(
                        seq_lens, self.position_ids, num_rejected, *subtract_idx
                    )
        assert seq_lens is not None

        # For decode-only case, cache constant device tensors to skip H2D.
        # query_start_loc, logits_indices, and request_distribution don't
        # change between decode steps for a given (num_reqs, padded_num_reqs).
        is_decode_only = max_num_scheduled_tokens_all_reqs == 1
        decode_cache_key = (
            num_reqs,
            padded_num_reqs,
            use_max_model_len,
            layout_descriptor.cache_key,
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
            and logits_indices_cpu is None
        )

        # For the V3 kernel, request_distribution is
        # [decode_end, prefill_end, mixed_end]. We put decode requests first,
        # no dedicated prefill-only bucket, and all remaining requests in
        # mixed mode.
        chunk_num_decode = max(0, min(rpa_num_decode_reqs - start_index, num_reqs))
        # [decode_end, static-q verify end, mixed_end]; the middle
        # segment is empty unless static-q verify windows are present
        # (see _init_speculative_decoding).
        chunk_static_verify_end = max(
            chunk_num_decode,
            min(
                num_decode_reqs
                + getattr(self, "_num_static_verify_reqs", 0)
                - start_index,
                num_reqs,
            ),
        )
        rd_num_reqs = num_reqs
        if pcp_plan is not None:
            chunk_num_decode, rd_num_reqs = pcp_plan.request_distribution_counts(
                chunk_num_decode, num_reqs
            )
            # The PCP manager has no spec decode, so no static-q verify
            # windows either.
            chunk_static_verify_end = chunk_num_decode
        if self.mamba_slot_read_offsets is None:
            self._request_distribution_cpu[0] = chunk_num_decode
            self._request_distribution_cpu[1] = chunk_static_verify_end
            self._request_distribution_cpu[2] = rd_num_reqs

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
            if l6 is not None and l6.carry is not None and l6.carry.qsl_dev is not None:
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
            elif logits_indices_cpu is not None:
                _l6_fskip.S.n += 1
                logits_indices = logits_indices_cpu.to(self.device, non_blocking=True)
            else:
                # Indices at which we sample (positions of last token in the
                # sequence). Padded to avoid recompiling when `num_reqs` varies.
                _l6_fskip.S.n += 1
                logits_indices = (
                    self.query_start_loc_cpu[1 : padded_num_reqs + 1] - 1
                ).to(self.device, non_blocking=True)

            if self.mamba_slot_read_offsets is None:
                _l6_fskip.S.n += 1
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

        if l6 is not None:
            l6.qsl_dev = query_start_loc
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
                    _l6_fskip.S.n += 1
                    self._cached_comb_dev = combined.to(self.device, non_blocking=True)
                    self._cached_comb_key = chunk_comb_key
                combined_device = self._cached_comb_dev
            elif l6 is not None:
                # q38 L6 lever carry: reuse the previous upload while unchanged.
                combined_device = _decode_carry.reuse_upload(
                    self, "l6_comb_request_distribution", combined, "comb"
                )
            else:
                _l6_fskip.S.n += 1
                combined_device = combined.to(self.device, non_blocking=True)
            request_distribution = combined_device[0:3]
            mamba_request_distribution = combined_device[3:6]
        assert request_distribution is not None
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
        if postfwd_pending is not None:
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

        prefill_ckpt_offsets = None
        if self._prefill_ckpt_units is not None:
            # Always pass an offsets tensor (including all-zeros during decode)
            # to keep the GDN op signature static across steps.
            assert self._prefill_ckpt_offsets_cpu is not None
            prefill_ckpt_offsets = self._upload_unless_unchanged(
                "prefill_ckpt_offsets",
                self._prefill_ckpt_offsets_cpu[:target_num_reqs],
            )

        is_all_layout = (
            self.pcp_manager is None
            and layout_descriptor.kind is SequenceLayoutKind.ALL
        )
        host_schedule = (
            bounded_replay.build_host_schedule_snapshot(
                query_start_loc_np=self.query_start_loc_np,
                seq_lens_np=self.seq_lens_np,
                num_prompt_tokens=self.input_batch.num_prompt_tokens,
                req_ids=self.input_batch.req_ids,
                start_index=start_index,
                num_reqs=num_reqs,
                target_num_reqs=target_num_reqs,
                replay_tracker=self._bounded_replay,
            )
            if self._needs_host_schedule and is_all_layout
            else None
        )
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
            num_reqs=meta_num_reqs,
            start_index=start_index,
            use_max_model_len=use_max_model_len,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
            host_schedule=host_schedule,
            mamba_state_indices=mamba_state_indices,
            mamba_slot_read_offsets=self.mamba_slot_read_offsets,
            mamba_ckpt_window=self._mamba_ckpt_window,
            mamba_request_distribution=mamba_request_distribution,
            mamba_prefill_ckpt_offsets=prefill_ckpt_offsets,
            # Unified pool + spec decode: the mamba group builders append
            # their per-request state block ids here for the post-sampling
            # read-offset scatter.
            unified_mamba_state_indices=(
                []
                if self._unified_kv_layout and self.mamba_slot_read_offsets is not None
                else None
            ),
            sequence_layout_descriptor=layout_descriptor,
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

        if self.lora_config is not None:
            # Map this chunk's tokens and logits rows to adapter ids, padded
            # with 0 (no adapter) to the lengths the compiled graph reads.
            req_lora_ids = self.input_batch.request_lora_mapping[
                start_index : start_index + num_reqs
            ]
            token_lora_ids = np.repeat(req_lora_ids, num_scheduled_tokens_per_req)
            token_mapping = np.pad(
                token_lora_ids,
                (0, padded_total_num_scheduled_tokens - total_num_scheduled_tokens),
            )
            prompt_mapping = np.pad(req_lora_ids, (0, padded_num_reqs - num_reqs))
            self._set_active_loras(
                tuple(prompt_mapping.tolist()),
                tuple(token_mapping.tolist()),
                set(self.input_batch.lora_id_to_lora_request.values()),
            )

        # Prepare token substitution indices
        if l6 is not None and l6.subst_out is not None:
            cur_input_indices, pre_next_tokens_indices = l6.subst_out
        else:
            cur_input_indices, pre_next_tokens_indices = (
                self._prepare_async_token_substitution_indices(
                    start_index, num_reqs, num_scheduled_tokens_per_req
                )
            )

        self._collect_mamba_state_seed_copies(scheduler_output, start_index, num_reqs)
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

        Per-call host sources staged since the previous fence (see
        `stage_h2d_upload`) become covered by this one; `_wait_input_staging_fence`
        releases them once it has synchronized.
        """
        if self._unfenced_h2d_sources:
            _l6_fskip.S.n += 1
        if _l6_fskip.skip():
            return
        fence = torch.tpu.Event()
        fence.record()
        self._input_staging_fence = fence
        self._fenced_h2d_sources.extend(self._unfenced_h2d_sources)
        self._unfenced_h2d_sources.clear()

    def _wait_input_staging_fence(self) -> None:
        fence = self._input_staging_fence
        if fence is not None:
            fence.synchronize()
            self._input_staging_fence = None
            for _, release_cb in self._fenced_h2d_sources:
                release_cb()
            self._fenced_h2d_sources.clear()

    def _upload_keyed(
        self,
        slot: str,
        host: torch.Tensor,
        values: bytes,
        non_blocking: bool = True,
    ) -> torch.Tensor:
        """`_upload_unless_unchanged` with the caller's value key (for dtypes
        numpy cannot view)."""
        key = (host.dtype, tuple(host.shape), values)
        prev = self._h2d_reuse.get(slot)
        if prev is not None and prev[0] == key:
            return prev[1]
        dev = host.to(self.device, non_blocking=non_blocking)
        self._h2d_reuse[slot] = (key, dev, host)
        return dev

    def _upload_unless_unchanged(
        self, slot: str, host: torch.Tensor, non_blocking: bool = True
    ) -> torch.Tensor:
        """`host.to(self.device)`, reusing `slot`'s previous upload when the
        values have not changed.

        Spec-decode steps miss the decode-only cache in `_prepare_inputs`, yet
        in steady decode most of their small index tensors repeat step after
        step. One entry per slot keeps memory bounded however the values vary.
        The entry also holds `host`, so a temporary array stays alive while its
        non-blocking upload may still be reading it. Code that runs after the
        input-staging fence, such as `sample_tokens()`, passes
        `non_blocking=False`.
        """
        key = (host.dtype, tuple(host.shape), host.numpy().tobytes())
        prev = self._h2d_reuse.get(slot)
        if prev is not None and prev[0] == key:
            return prev[1]
        dev = host.to(self.device, non_blocking=non_blocking)
        if non_blocking:
            _l6_fskip.S.n += 1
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

            # _gather_mm_embeddings returns is_mm_embed on the host, sized to
            # the number of scheduled tokens, but TPU pads input_ids to a fixed
            # bucket. Pad the multimodal mask (False for pad positions) so it
            # aligns with the padded inputs_embeds, and keep it on the host as
            # vLLM's runner does: the merge reads it there. Models may upload
            # it with non_blocking=True (vLLM's _embed_text_input_ids, Gemma 4),
            # so the staging fence keeps it alive.
            if is_mm_embed is not None:
                n = input_ids.shape[0]
                if is_mm_embed.shape[0] < n:
                    pad = torch.zeros(
                        n - is_mm_embed.shape[0],
                        dtype=is_mm_embed.dtype,
                        device=is_mm_embed.device,
                    )
                    is_mm_embed = torch.cat([is_mm_embed, pad])
                retain_h2d_source(self, is_mm_embed)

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
        return utils.dp_engines_in_lockstep(self.parallel_config)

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
            num_scheduled_tokens = []
            for i in range(start_index, num_reqs):
                req_id = self.input_batch.req_ids[i]
                assert req_id is not None
                num_tokens = scheduler_output.num_scheduled_tokens[req_id]
                num_scheduled_tokens.append(num_tokens)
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
            this_chunk_reqs = _compute_num_reqs_in_chunk(
                self, start_index, num_reqs, chunk_reqs, num_scheduled_tokens
            )
            max_chunk_reqs = max(max_chunk_reqs, this_chunk_reqs)
            start_index += this_chunk_reqs
            num_chunks += 1
        return num_chunks, max_chunk_reqs

    def _pp_forward_rows(self, scheduler_output: "SchedulerOutput") -> list[int]:
        """The padded token count of each forward this step runs, in order,
        as _prepare_inputs sizes them, without staging any tensors."""
        planner = self.sequence_layout_planner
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
            if self.pcp_manager is not None:
                padded = self.pcp_manager.chunk_local_padded_num_tokens(
                    runner=self,
                    scheduler_output=scheduler_output,
                    start_index=start_index,
                    num_scheduled_tokens_per_req=np.array(counts, dtype=np.int32),
                )
            else:
                assert planner is not None
                padded = planner.padded_num_tokens(
                    runner=self,
                    scheduler_output=scheduler_output,
                    start_index=start_index,
                    num_scheduled_tokens_per_req=np.array(counts, dtype=np.int32),
                )
            rows.append(padded)
            start_index += len(counts)
        return rows

    def _dp_coordinated_step(
        self,
        local_num_tokens: int,
        local_num_chunks: int,
        local_num_reqs: int = 0,
        has_encoder_inputs: bool = False,
        local_any_decode: bool = False,
        local_prompt_logprob_rows: int = 0,
    ) -> "tuple[int | None, int]":
        """Return the DP-wide padded token bucket and forward chunk count."""
        self._dp_step_other_decode = False
        self._dp_step_prompt_logprob_rows = 0
        if not self._dp_lockstep_enabled():
            return None, local_num_chunks
        from vllm.distributed.parallel_state import get_dp_group

        dp_group = get_dp_group()
        dp_rank, dp_size = dp_group.rank_in_group, dp_group.world_size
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
                # The highest and the lowest decoding rank, so each rank can
                # tell under a MAX reduction whether another one decodes.
                int(local_any_decode) * (dp_rank + 1),
                int(local_any_decode) * (dp_size - dp_rank),
                int(local_prompt_logprob_rows),
            ],
            dtype=torch.int64,
            device="cpu",
        )
        torch.distributed.all_reduce(
            t, op=torch.distributed.ReduceOp.MAX, group=dp_group.cpu_group
        )
        bucket = _get_padded_token_len(self.num_tokens_paddings, int(t[0].item()))
        # Spec-decode draft forwards size themselves off the step's DP-wide
        # max per-chunk request count (see DFlashProposer), riding this same
        # all-reduce instead of paying the theoretical max bucket or a
        # second collective.
        self._dp_step_max_reqs = int(t[2].item())
        self._dp_step_has_encoder_inputs = bool(t[3].item())
        self._dp_step_prompt_logprob_rows = int(t[6].item())
        highest, lowest = int(t[4].item()) - 1, dp_size - int(t[5].item())
        self._dp_step_other_decode = highest >= 0 and (
            highest != lowest or highest != dp_rank
        )
        return bucket, int(t[1].item())

    def _any_decode(self, scheduler_output: "SchedulerOutput") -> bool:
        """Whether this step schedules a request past its prompt; computed
        only for the SRPT attention work cap, which reads it."""
        if not envs.VLLM_TPU_SRPT_ATTN_WORK_CAP:
            return False
        batch = self.input_batch
        indices = [
            batch.req_id_to_index[r] for r in scheduler_output.num_scheduled_tokens
        ]
        return bool(
            (
                batch.num_computed_tokens_cpu[indices]
                >= batch.num_prompt_tokens[indices]
            ).any()
        )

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
        if self._pp_is_last:
            # Only the last pipeline stage scores prompt rows.
            self._dp_prompt_logprob_dummies(
                self._dp_prompt_logprob_calls(bucket, num_chunks), bucket
            )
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

    def _strip_prefill_only_padding(
        self, scheduler_output: "SchedulerOutput"
    ) -> "SchedulerOutput":
        """Drop draft-placeholder rows vLLM padded onto a final prompt token.

        Applies only to a request whose placeholders are all -1 and whose step
        would cross the prompt by exactly those rows. Returns a shallow copy
        when trimming so UniProcExecutor does not mutate the scheduler's
        SchedulerOutput in place.
        """
        spec = getattr(scheduler_output, "scheduled_spec_decode_tokens", None)
        if not spec:
            return scheduler_output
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
                getattr(cached, "req_ids", ()) or (),
                getattr(cached, "num_computed_tokens", ()) or (),
            ):
                idx = self.input_batch.req_id_to_index.get(req_id)
                prompt = (
                    int(self.input_batch.num_prompt_tokens[idx])
                    if idx is not None
                    else None
                )
                info[req_id] = (int(computed), prompt)
        num_scheduled: dict[str, int] | None = None
        new_spec: dict[str, list[int]] | None = None
        total = scheduler_output.total_num_scheduled_tokens
        for req_id, drafts in spec.items():
            if not drafts or any(int(t) != -1 for t in drafts):
                continue
            n = scheduler_output.num_scheduled_tokens.get(req_id)
            computed, prompt = info.get(req_id, (None, None))
            if n is None or computed is None or prompt is None or n <= len(drafts):
                continue
            if computed + n > prompt and computed + n - len(drafts) <= prompt:
                if num_scheduled is None:
                    num_scheduled = dict(scheduler_output.num_scheduled_tokens)
                    new_spec = dict(spec)
                assert new_spec is not None
                num_scheduled[req_id] = n - len(drafts)
                total -= len(drafts)
                del new_spec[req_id]
                logger.warning_once(
                    "Prefill-only MTP: dropped %d draft-placeholder row(s) padded "
                    "onto the final prompt token of request %s "
                    "(num_computed_tokens=%d, num_prompt_tokens=%d).",
                    len(drafts),
                    req_id,
                    computed,
                    prompt,
                )
                _PREFILL_ONLY_STRIP["requests"] += 1
                _PREFILL_ONLY_STRIP["rows"] += len(drafts)
                if _prefill_only_strip_log_due(_PREFILL_ONLY_STRIP["requests"]):
                    logger.info(
                        "Prefill-only MTP padding strip: %d request(s), %d "
                        "draft-placeholder row(s) trimmed in this process so far",
                        _PREFILL_ONLY_STRIP["requests"],
                        _PREFILL_ONLY_STRIP["rows"],
                    )
        if num_scheduled is None:
            return scheduler_output
        assert new_spec is not None
        return dataclasses.replace(
            scheduler_output,
            num_scheduled_tokens=num_scheduled,
            total_num_scheduled_tokens=total,
            scheduled_spec_decode_tokens=new_spec,
        )

    def _l6_begin_step(self, scheduler_output: "SchedulerOutput") -> None:
        """q38 L6-HOST: fix this step's host lever states (core/l6_ab.py).

        Called first in execute_model, only when an L6 lever is set.
        """
        _l6_ab.begin_step(fp_fn=lambda: _l6_ab.sched_fingerprint(scheduler_output))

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
        if _l6_ab.ACTIVE:
            self._l6_begin_step(scheduler_output)
            if not _l6_steady.on(self):
                _l6_steady.drop(self)
            if _l6_aot._handles:
                _l6_aot.on_step()
        _vfy = self.__dict__.get("_vfy")
        if _vfy is not None:
            _vfy.begin_step(self)
        _agree = self.__dict__.get("_l4_agree")
        if _agree is not None:
            _agree.tick(self)
        if hostdiet.any_enabled():
            hostdiet.step()
        _d98_tick = self.__dict__.get("_d98_step_tick")
        if _d98_tick is not None:
            _d98_tick()
        if self._adaptive_verification is not None:
            # Before anything reads the step layout, the DP token sync
            # included: the rest of the step runs on the trimmed copy.
            scheduler_output = self._adaptive_verification.trim(scheduler_output)
        if pp_last_async_drafter.enabled():
            pp_last_async_drafter.take_roots(self)
        if getattr(self, "_mtp_prefill_only", False):
            scheduler_output = self._strip_prefill_only_padding(scheduler_output)
        # Update cached state
        self._update_states(scheduler_output)
        if self._routed_experts is not None:
            # Before the zero-token return below: a step that schedules no
            # tokens can still be the only one that reports some requests as
            # finished, and the connector releases a request only when it sees
            # that report.
            self._routed_experts.begin_step(
                scheduler_output.aux_output_connector_metadata
            )
        if self.scheduler_config.async_scheduling:
            self._unmap_disjoint_async_results()
        if scheduler_output.total_num_scheduled_tokens == 0:
            if (
                self.scheduler_config.async_scheduling
                and self._pre_async_results is not None
            ):
                # No sample_tokens() follows a zero-token step, so settle the
                # previous step's results now. A request this step left out can
                # return later, after vLLM has rolled its rejected drafts out of
                # num_computed_tokens and num_output_tokens; results still
                # pending then would subtract them again. No forward overlaps
                # the wait here.
                self._modify_prev_results()
                self._pre_async_results = None
            if not has_kv_transfer_group():
                return EMPTY_MODEL_RUNNER_OUTPUT
            # Even for a zero-token step and if DP lockstep is enabled, we must
            # still execute the KV coordination logic so the Raiden KV connector
            # can submit and poll KV transfers in disaggregated serving. This is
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
        dp_local_num_tokens = scheduler_output.total_num_scheduled_tokens
        if self.pcp_manager is not None and self._dp_lockstep_enabled():
            # Clear the prior step's DP bucket before sizing this step's
            # rank-local token count against the narrowed PCP compile buckets.
            self._dp_target_bucket = None
            dp_local_num_tokens = (
                self.pcp_manager.step_global_padded_num_tokens(
                    runner=self, scheduler_output=scheduler_output
                )
                // self.pcp_manager.sharding_plan.pcp_size
            )
        self._dp_target_bucket, target_num_chunks = self._dp_coordinated_step(
            dp_local_num_tokens,
            local_num_chunks,
            local_num_reqs=local_max_chunk_reqs,
            has_encoder_inputs=bool(scheduler_output.scheduled_encoder_inputs),
            local_any_decode=self._any_decode(scheduler_output),
            local_prompt_logprob_rows=self._dp_local_prompt_logprob_rows(
                scheduler_output
            ),
        )
        self._dp_step_num_chunks = target_num_chunks
        readmitted = self._readmit_trimmed_drafts(
            scheduler_output, local_num_chunks, target_num_chunks
        )
        if readmitted is not None:
            scheduler_output, num_decode_reqs, num_windowed_reqs = readmitted
        if self._pp_handoff is not None and not self._pp_is_first:
            # Post this step's receives first, so the previous stage can send
            # while this one prepares its inputs.
            self._pp_handoff.begin_step(self._pp_forward_rows(scheduler_output))
        pp_wave = getattr(self, "_pp_wave", None)
        if isinstance(pp_wave, PPRing) and not self._pp_is_first:
            # Post this step's receives first, so the previous stage can send
            # while this one prepares its inputs.
            pp_wave.begin_step(self._pp_forward_rows(scheduler_output))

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

        # Profile the current batch composition (prefill vs decode) if phased profiling
        # is enabled.
        batch_composition_stats = None
        if self.phase_based_profiler:
            self.batch_counter += 1
            if self.pcp_manager is not None:
                padded_total_tokens = self.pcp_manager.step_global_padded_num_tokens(
                    runner=self,
                    scheduler_output=scheduler_output,
                )
            else:
                padded_total_tokens = _get_padded_token_len(
                    self.num_tokens_paddings,
                    scheduler_output.total_num_scheduled_tokens,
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
        mamba_boundary_plans: list[spec_boundary_state.SpecBoundaryPlan | None] = []
        draft_chunks: list[DraftChunkInputs] = []
        prompt_logprobs_chunks: list[
            tuple[prompt_logprobs.PromptLogprobsChunk, torch.Tensor]
        ] = []
        is_draft_model = self._is_async_drafter
        top_tokens = self._greedy_top_tokens_this_step()
        can_use_distributed = (
            not top_tokens and self._distributed_sampling_step_eligible()
        )
        vps_step = (
            not top_tokens and not can_use_distributed and self._vps_step_eligible()
        )
        vps_list: list[bool] = []
        vps_fb_list: list[int] = []
        distributed_sampling_modes: list[
            distributed_sampling_ops.DistributedSamplingMode | None
        ] = []
        candidate_step = not top_tokens and self._shard_candidates_this_step()
        candidate_chunks: list[bool] = []

        # NOTE: setup current batch's metadata for kv connector.
        # Verified with TPURaidenConnector, TPUConnector, OffloadingConnector
        with set_forward_context(None, self.vllm_config):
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

        nan_check = (
            begin_kv_save_nan_check(get_kv_transfer_group())
            if has_kv_transfer_group()
            else None
        )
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

            # Seed newly-advanced mamba state blocks before the forward reads
            # them (chunk boundaries, decode crossings, prefix-cache resumes).
            self._flush_mamba_state_seed_copies()

            # A recycled slot/block still carries the previous request's read
            # offset; clear it before this chunk's forward gathers it.
            self._reset_read_offsets_for_new_requests(start_index, num_reqs)

            postfwd_out = self.__dict__.pop("_postfwd_fused_out", None)
            if (
                postfwd_out is not None
                and spec_decode_metadata is not None
                and postfwd_out[0] == start_index
            ):
                input_ids = postfwd_out[1]
                spec_decode_metadata.draft_token_ids = postfwd_out[2]
            else:
                postfwd_out = None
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
            # Async spec: the drafts the target verifies live in the substituted
            # input_ids (host input_ids_cpu holds placeholders), so re-source the
            # rejection sampler's draft_token_ids from the device.
            if postfwd_out is not None:
                pass
            elif (
                self.scheduler_config.async_scheduling
                and spec_decode_metadata is not None
                and len(cur_input_indices) > 0
                and not (
                    envs.VLLM_TPU_GLUE_FOLD
                    and self.__dict__.pop("_glue_pre_done", False)
                )
            ):
                spec_decode_metadata.draft_token_ids = compiled_extract_draft_token_ids(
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
            pp_handoff = _pp_forward_handoff(self)
            if pp_handoff is not None:
                intermediate_tensors = pp_handoff.start_forward(num_tokens_padded)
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

            model_kwargs = None
            if self.model_adapter is not None:
                assert step_token_store is not None
                assert input_ids is not None
                model_kwargs = self.model_adapter.prepare_inputs(
                    ModelInputSnapshot(
                        token_store=step_token_store,
                        row_start=start_index,
                        num_requests=num_reqs,
                        num_tokens_padded=num_tokens_padded,
                        attention_metadata=attn_metadata,
                        input_ids=input_ids,
                    )
                )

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
                set_forward_context(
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
                hidden_states, aux_hidden_states = self.forward_model(
                    input_ids=input_ids,
                    positions=self.position_ids,
                    inputs_embeds=inputs_embeds,
                    intermediate_tensors=intermediate_tensors,
                    model_kwargs=model_kwargs,
                )
            if self._routed_experts is not None:
                self._routed_experts.take_forward(
                    num_tokens_padded, int(self.query_start_loc_np[num_reqs])
                )

            if nan_check is not None:
                assert isinstance(hidden_states, (torch.Tensor, IntermediateTensors)), (
                    "KV store NaN checking requires forward hidden states or "
                    "intermediate tensors"
                )
                local_to_request_major: np.ndarray | None = None
                if self.pcp_manager is not None:
                    local_to_request_major = (
                        self.pcp_manager.local_to_request_major_token_indices
                    )
                    assert local_to_request_major is not None, (
                        "KV store NaN checking requires PCP local-to-request-major "
                        "token indices."
                    )
                else:
                    plan = self._last_sequence_layout_plan
                    assert plan is not None, (
                        "A real forward chunk must have a sequence layout plan"
                    )
                    packed_to_request = plan._packed_to_request_major_token_indices
                    if packed_to_request is not None:
                        local_to_request_major = packed_to_request[plan.token_slice]
                nan_check.record(
                    hidden_states,
                    tuple(self.input_batch.req_ids[start_index:end_index]),
                    self.query_start_loc_np[: num_reqs + 1],
                    local_to_request_major,
                )

            if not self._pp_is_last:
                # The next stage continues this chunk; logits and sampling
                # happen on the last stage.
                assert pp_handoff is not None
                pp_handoff.end_forward(
                    self._pp_outgoing_tensors(hidden_states.tensors, num_tokens_padded),
                    num_tokens_padded,
                )
                start_index = end_index
                chunk_index += 1
                continue
            if pp_handoff is not None:
                pp_handoff.end_forward(None, num_tokens_padded)
            # The last stage returns the final hidden states, not
            # IntermediateTensors.
            hidden_states = cast(torch.Tensor, hidden_states)

            layout_plan = self._last_sequence_layout_plan
            chunk_dist_mode: distributed_sampling_ops.DistributedSamplingMode | None = (
                None
            )
            use_candidates = False
            vps_chunk = False
            vps_fb = 0
            if vps_step and spec_decode_metadata is not None:
                fb_rows = self._vps_fallback_rows(start_index, end_index)
                vps_chunk = fb_rows is not None
                vps_fb = fb_rows or 0
            vfy_defer = (
                vps_chunk
                and spec_decode_metadata is not None
                and self.__dict__.get("_vfy") is not None
                and self._vfy is not None
                and self._vfy.decide(self, target_num_chunks == 1)
            )
            if self.is_pooling_model:
                hidden_states = self._finalize_hidden_states(hidden_states, layout_plan)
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
                if can_use_distributed:
                    chunk_dist_mode = distributed_sampling.select_chunk_mode(
                        self.input_batch, start_index, end_index, self.vocab_size
                    )
                sample_hidden_states = self._maybe_select_logits_hidden_states(
                    hidden_states, layout_plan, logits_indices
                )
                # The owner is resolved only for layouts that sample from the
                # full hidden states, so a candidate chunk never takes the
                # selected-hidden-states branch.
                use_candidates = (
                    candidate_step
                    and spec_decode_metadata is not None
                    and sample_hidden_states is None
                )
                if vfy_defer:
                    logits, hidden_states = self._vfy_defer_logits(
                        layout_plan,
                        hidden_states,
                        sample_hidden_states,
                        logits_indices,
                    )
                elif sample_hidden_states is None:
                    hidden_states = self._finalize_hidden_states(
                        hidden_states, layout_plan
                    )
                    if vps_chunk:
                        logits = self.compute_selected_local_logits(
                            hidden_states, logits_indices
                        )
                    elif top_tokens:
                        logits = self.compute_selected_top_tokens(
                            hidden_states, logits_indices
                        )
                    elif chunk_dist_mode is not None:
                        logits = self.select_sample_hidden_states(
                            hidden_states, logits_indices
                        )
                    elif use_candidates:
                        logits = self.compute_selected_candidates(
                            hidden_states, logits_indices
                        )
                    else:
                        logits = None
                        if (
                            spec_decode_metadata is not None
                            and self.input_batch.max_num_logprobs is None
                        ):
                            # A model may compute its verify logits itself
                            # (e.g. vocab-shard local for its own sampler);
                            # gather_logprobs reads full stock logits.
                            logits = model_hooks(self).verify_logits(
                                self,
                                scheduler_output,
                                hidden_states,
                                logits_indices,
                                md=spec_decode_metadata,
                                cur_start_idx=start_index,
                                cur_end_idx=end_index,
                            )
                        if logits is None:
                            logits = self._logits_at_dp_vocab_rows(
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
                elif chunk_dist_mode is not None:
                    logits = sample_hidden_states
                else:
                    logits = self.compute_logits_from_hidden_states(
                        sample_hidden_states
                    )
                if self.num_prompt_logprobs:
                    assert isinstance(hidden_states, torch.Tensor)
                    prompt_chunk = self._prompt_logprobs_chunk(
                        scheduler_output, start_index, num_reqs
                    )
                    if prompt_chunk is not None:
                        prompt_logprobs_chunks.append((prompt_chunk, hidden_states))

            logits_list.append(logits)
            vps_list.append(vps_chunk)
            vps_fb_list.append(vps_fb)
            distributed_sampling_modes.append(chunk_dist_mode)
            if not self.is_pooling_model:
                candidate_chunks.append(use_candidates)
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
                spec_boundary_state.plan_copies(
                    self, scheduler_output, start_index, num_reqs, ctx.seq_lens
                )
            )
            if is_draft_model:
                assert isinstance(hidden_states, torch.Tensor)
                # Capture this chunk's draft inputs while they are valid.
                if self.pcp_manager is not None:
                    if not isinstance(draft_sequence_layout_plan, PcpDraftLayout):
                        raise NotImplementedError(
                            "Active PCP sharding plan does not support "
                            "speculative decoding."
                        )
                    pcp_draft_layout: PcpDraftLayout | None = draft_sequence_layout_plan
                else:
                    assert not isinstance(draft_sequence_layout_plan, PcpDraftLayout)
                    pcp_draft_layout = _pcp_draft_layout_from_sequence_layout_plan(
                        draft_sequence_layout_plan
                    )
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
                    pcp_draft_layout=pcp_draft_layout,
                )
                draft_chunks.append(draft_chunk)

            start_index = end_index
            chunk_index += 1

        if not self._pp_is_last:
            self._pp_pending_scheduler_output = scheduler_output
            self._pp_pending_kv_save_nan_check = nan_check
            return None
        if prompt_logprobs_chunks or self._dp_step_prompt_logprob_rows:
            self._score_prompt_logprobs(prompt_logprobs_chunks)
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
            distributed_sampling_modes=distributed_sampling_modes,
            kv_save_nan_check=nan_check,
            prompt_logprobs_chunks=[chunk for chunk, _ in prompt_logprobs_chunks],
            candidate_chunks=candidate_chunks,
            vps_chunks=vps_list if any(vps_list) else [],
            vps_fallback=vps_fb_list if any(vps_list) else [],
        )
        if self._shard_head_owner is not None and any(
            md is not None for md in spec_decode_metadata_list
        ):
            self._count_shard_step(candidate_step)

        if self.is_pooling_model:
            return self.sample_tokens(None)
        return None

    def _prompt_logprobs_unsupported_reason(self) -> str | None:
        """Why this runner cannot compute prompt logprobs, with the fix; None if
        it can. Read from the PCP manager when USE_TPU_PCP_MANAGER replaces the
        sequence layout planner."""
        return prompt_logprobs.unsupported_reason(
            selected_logits_hidden_states=(
                self.get_pcp_planner().uses_selected_logits_hidden_states
            ),
            lora=self.lora_config is not None,
        )

    def _prompt_logprobs_chunk(
        self,
        scheduler_output: "SchedulerOutput",
        start_index: int,
        num_reqs: int,
    ) -> prompt_logprobs.PromptLogprobsChunk | None:
        """Plan the prompt rows of this chunk's prompt-logprob requests;
        _score_prompt_logprobs scores them after the chunk loop."""
        if self._prompt_logprobs_unsupported is not None:
            # TODO: support them in these configurations. Skipping returns the
            # request without prompt logprobs, as before they were computed,
            # where raising here would stop the engine and every request in it.
            logger.warning_once(
                "prompt_logprobs (also set by echo=True) are not supported with "
                "%s; those requests get no prompt logprobs.",
                self._prompt_logprobs_unsupported,
            )
            return None
        end_index = start_index + num_reqs
        spans = prompt_logprobs.plan_chunk(
            cast(list[str], self.input_batch.req_ids[start_index:end_index]),
            self.query_start_loc_np[: num_reqs + 1],
            self.input_batch.num_computed_tokens_cpu[start_index:end_index],
            scheduler_output.num_scheduled_tokens,
            self.requests,
            self.num_prompt_logprobs,
        )
        return prompt_logprobs.PromptLogprobsChunk(spans) if spans else None

    def _score_prompt_logprobs(
        self,
        chunks: list[tuple[prompt_logprobs.PromptLogprobsChunk, torch.Tensor]],
    ) -> None:
        """Score the step's planned prompt rows, each chunk's from its hidden
        states, through compute_selected_logits and gather_logprobs in calls of
        at most _prompt_logprob_rows_per_call rows.

        Under DP lockstep (DP with expert parallelism) every DP engine must
        issue the same logits collectives each step (see _dummy_run), at the
        same shapes under TPU_DP_VOCAB_PARALLEL, so every engine runs the same
        number of these calls, after its chunks: this engine pads its own with
        dummy calls up to the DP-wide bound, and idle engines run the bound in
        _run_dp_idle_pairing.
        """
        lockstep = self._dp_lockstep_enabled()
        num_calls = 0
        for chunk, hidden_states in chunks:
            rows, targets = prompt_logprobs.rows_and_targets(chunk.spans, self.requests)
            rows_per_call = self._prompt_logprob_rows_per_call(hidden_states.shape[0])
            for lo in range(0, rows.shape[0], rows_per_call):
                n = min(rows_per_call, rows.shape[0] - lo)
                # Lockstep engines must match shapes; otherwise a partial call
                # pads only to its own request bucket.
                padded = (
                    rows_per_call
                    if lockstep
                    else _get_padded_num_reqs_with_upper_limit(n, self.max_num_reqs)
                )
                indices = np.zeros(padded, dtype=np.int32)
                indices[:n] = rows[lo : lo + n]
                target_ids = np.zeros((padded, 1), dtype=np.int64)
                target_ids[:n, 0] = targets[lo : lo + n]
                logits = self.compute_selected_logits(
                    hidden_states, torch.from_numpy(indices).to(self.device)
                )
                tensors = self.gather_logprobs(
                    logits, torch.from_numpy(target_ids).to(self.device)
                )
                chunk.slices.append((tensors, n))
                num_calls += 1
        if lockstep:
            bucket = self._dp_target_bucket
            assert bucket is not None
            # Every chunk is raised to the DP-wide bucket, so every engine's
            # calls have the same shapes.
            assert all(hidden.shape[0] == bucket for _, hidden in chunks)
            bound = self._dp_prompt_logprob_calls(bucket, self._dp_step_num_chunks)
            assert num_calls <= bound, (num_calls, bound)
            self._dp_prompt_logprob_dummies(bound - num_calls, bucket)

    def _prompt_logprob_rows_per_call(self, num_tokens: int) -> int:
        """The prompt rows one logits call scores in a chunk of `num_tokens`
        padded tokens: the largest request bucket compute_selected_logits is
        precompiled for at that token bucket."""
        return _get_padded_num_reqs_with_upper_limit(
            min(num_tokens, self.max_num_reqs), self.max_num_reqs
        )

    def _dp_local_prompt_logprob_rows(self, scheduler_output: "SchedulerOutput") -> int:
        """The prompt rows this engine scores this step, for the DP-wide bound
        under DP lockstep; 0 without it and on stages before the last, which
        score none."""
        if not (
            self._dp_lockstep_enabled()
            and self._pp_is_last
            and self.num_prompt_logprobs
            and self._prompt_logprobs_unsupported is None
        ):
            return 0
        num_reqs = self.input_batch.num_reqs
        # Only the row count matters here, and it does not depend on where the
        # rows sit in the chunk, so all-zero offsets (query_start_loc) will do.
        spans = prompt_logprobs.plan_chunk(
            cast(list[str], self.input_batch.req_ids[:num_reqs]),
            np.zeros(num_reqs + 1, dtype=np.int32),
            self.input_batch.num_computed_tokens_cpu[:num_reqs],
            scheduler_output.num_scheduled_tokens,
            self.requests,
            self.num_prompt_logprobs,
        )
        return sum(span.num_rows for span in spans)

    def _dp_prompt_logprob_calls(self, bucket: int, num_chunks: int) -> int:
        """The prompt-logprob logits calls every DP engine runs this step under
        DP lockstep: no engine needs more for the DP-wide maximum of prompt rows
        that _dp_coordinated_step all-reduces."""
        return prompt_logprobs.max_logits_calls(
            self._dp_step_prompt_logprob_rows,
            self._prompt_logprob_rows_per_call(bucket),
            num_chunks,
        )

    def _dp_prompt_logprob_dummies(self, num_calls: int, bucket: int) -> None:
        """Run `num_calls` dummy prompt-logprob logits calls at the DP-wide
        bucket, pairing with other engines' real ones."""
        if num_calls == 0:
            return
        hidden_states = torch.empty(
            (bucket, self.model_config.get_hidden_size()),
            dtype=self._hidden_states_dtype,
            device=self.device,
        )
        indices = torch.zeros(
            self._prompt_logprob_rows_per_call(bucket),
            dtype=torch.int32,
            device=self.device,
        )
        for _ in range(num_calls):
            self.compute_selected_logits(hidden_states, indices)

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
        default_layout = self.pcp_manager is None and (
            layout_plan is None
            or (
                getattr(layout_plan, "kind", SequenceLayoutKind.ALL)
                is SequenceLayoutKind.ALL
                and getattr(layout_plan, "logits_indices_cpu", None) is None
            )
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

        Initialized eagerly in ``load_model`` (with a lazy fallback for unit
        tests) from ``model_config.seed`` -- the same value on every worker --
        then advanced naturally by the draws (never reseeded per step). A
        replica's TP ranks run in lockstep (same ``SchedulerOutput`` -> same
        bucketed draw shapes each step), so with the same seed they stay at the
        same offset in the stream and sample identical tokens -- the property
        spec decode needs to keep the TP ranks from diverging. (DP replicas
        share the same base sequence but draw at their own pace on independent
        request streams, so they decorrelate, which is fine.)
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
    ) -> torch.Tensor | None:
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
        its state block (the checkpoint of its last accepted token). Returns
        the offsets, one per batch position.
        """
        if self.mamba_slot_read_offsets is None or not indices_per_group:
            return None
        if (
            next_tokens is not None
            and envs.VLLM_TPU_FUSED_READ_OFFSET_UPDATE
            and self.mamba_slot_read_offsets.device.type == "tpu"
        ):
            return _update_read_offsets_compiled(
                self.mamba_slot_read_offsets,
                list(indices_per_group),
                next_tokens,
                self._num_reqs_tensor(num_reqs),
            )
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
        return offsets

    def _num_reqs_tensor(self, num_reqs: int) -> torch.Tensor:
        """Cached 0-d int64 device tensor holding ``num_reqs``."""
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
        _l6_fskip.S.n += 1
        keep_dev.copy_(keep, non_blocking=True)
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

    def _min_tokens_batch_state(self) -> min_tokens_mask.MinTokensState:
        """This step's batch rows still below min_tokens (empty if none)."""
        if not self._min_tokens:
            return {}
        self._settle_draft_placeholders_for_min_tokens()
        return self._min_tokens.batch_state(
            self.input_batch.req_id_to_index, self._num_output_tokens
        )

    def _num_output_tokens(self, req_id: str) -> int | None:
        req_state = self.requests.get(req_id)
        return None if req_state is None else len(req_state.output_token_ids)

    def _settle_draft_placeholders_for_min_tokens(self) -> None:
        """Under async scheduling a request's output still ends with the
        previous step's 1 + n optimistic placeholders, which overcount it by
        the rejected drafts (0..n) until _modify_prev_results rolls them back.
        Roll back now, before the mask, if that can change what a tracked
        request in this batch masks this step. Far from min_tokens every row
        is masked either way and nothing waits. (vLLM's MinTokens counts the
        optimistic placeholders, so near min_tokens it can let a stop through
        early under async spec decoding; this is stricter.)"""
        pre = self._pre_async_results
        if pre is None or not pre.num_draft_per_req:
            return
        tracked = self._min_tokens.requests
        in_batch = self.input_batch.req_id_to_index
        max_ahead = (
            self.speculative_config.num_speculative_tokens
            if self.speculative_config is not None
            else 0
        )
        for req_idx, req_state, _seq_len, req_id in pre.request_seq_lens:
            req = tracked.get(req_id)
            num_draft = pre.num_draft_per_req.get(req_idx, 0)
            if req is None or not num_draft or req_id not in in_batch:
                continue
            num_output = len(req_state.output_token_ids)
            if num_output - num_draft < req.min_tokens <= num_output + max_ahead:
                # Deliberate stall: this waits for the previous step's D2H copy
                # before any of this step's sampling is enqueued. Bounded to the
                # few steps per request where min_tokens falls in this window.
                self._modify_prev_results()
                self._pre_async_results = None
                return

    def _mask_min_tokens(
        self,
        logits: torch.Tensor,
        rows: min_tokens_mask.StateRows,
        min_toks: min_tokens_mask.MinTokensState,
    ) -> torch.Tensor:
        """Masks the stop tokens of the rows still below min_tokens; `rows` as
        in `min_tokens.build_stop_table`. Returns `logits` when none is."""
        if not rows:
            return logits
        table = min_tokens_mask.build_stop_table(min_toks, rows, logits.shape[0])
        if table is None:
            return logits
        return min_tokens_mask.apply_stop_table(logits, *table)

    def _sample_chunk_logits(
        self,
        logits: torch.Tensor,
        *,
        cur_start_idx: int,
        cur_end_idx: int,
        all_greedy: bool,
        grammar_output: "GrammarOutput | None",
        sampling_generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, _ChunkSamplingParams | None]:
        """Samples one token per row of a chunk's ``[rows, vocab]`` logits.

        Returns the ``[rows, 1]`` token IDs and, for a sampled (not all-greedy)
        chunk, the padded sampling params that drew them.
        """
        if all_greedy:
            return self._greedy_sample(logits), None
        temperatures, top_k, top_p = self._build_padded_sampling_params(
            cur_start_idx, cur_end_idx, logits
        )
        params = _ChunkSamplingParams(
            temperatures,
            top_k,
            top_p,
            self._sampler_topk_candidates(cur_start_idx, cur_end_idx, grammar_output),
        )
        u = torch.rand_like(logits, dtype=torch.float32, generator=sampling_generator)
        if _seedfix.enabled() and self._seed_plan is not None:
            _seedfix.overlay_rows(self, self._seed_plan, u, cur_start_idx, cur_end_idx)
        token_ids = self.sample_from_logits_func(
            logits,
            temperatures,
            u,
            top_k,
            top_p,
            all_greedy=False,
            topk_candidates=params.topk_candidates,
            apply_topk_topp=self._sampler_applies_topk_topp(),
        )
        return token_ids, params

    def _plain_chunk_processors(
        self,
        tb_step: thinking_budget_tracker.ThinkingBudgetStepState | None,
        start_idx: int,
        end_idx: int,
        scheduler_output: "SchedulerOutput",
        discard_req_ids: set[str],
    ) -> tuple[chunk_processors.PlainChunkProcessor, ...]:
        """The thinking-budget and trace-replay handles of a plain chunk."""
        processors: list[chunk_processors.PlainChunkProcessor] = []
        req_ids = self.input_batch.req_ids
        if tb_step is not None:
            tb_chunk = tb_step.plain_chunk(req_ids, start_idx, end_idx)
            if tb_chunk is not None:
                processors.append(tb_chunk)
        if self._trace_replay:
            trace_chunk = self._trace_replay.plain_chunk(
                req_ids,
                start_idx,
                end_idx,
                self.requests,
                scheduler_output.num_scheduled_tokens,
                discard_req_ids,
            )
            if trace_chunk is not None:
                processors.append(trace_chunk)
        return tuple(processors)

    def _sample_plain_chunk(
        self,
        logits: torch.Tensor,
        *,
        cur_start_idx: int,
        cur_end_idx: int,
        top_tokens: bool,
        distributed_mode: (
            distributed_sampling_ops.DistributedSamplingMode | None
        ) = None,
        all_greedy: bool,
        sampling_generator: torch.Generator | None,
        grammar_output: "GrammarOutput | None",
        scheduler_output: "SchedulerOutput",
        is_spec_step: bool,
        min_toks: min_tokens_mask.MinTokensState,
        rep_pen: bool = False,
        processors: Sequence[chunk_processors.PlainChunkProcessor] = (),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mask and sample a plain chunk ``[cur_start_idx, cur_end_idx)``.

        ``is_spec_step`` marks a draft-less chunk inside a speculative step,
        whose grammar rows follow ``scheduled_spec_decode_tokens``. With
        ``top_tokens``, ``logits`` holds each row's greedy token instead; with
        ``distributed_mode``, ``logits`` holds the selected hidden states
        ``[rows, hidden_size]``.
        ``rep_pen`` is ``RepetitionPenaltyTracker.begin_step`` for this step.
        ``processors`` run after the ``min_tokens`` mask and the repetition
        penalty, in order
        (``chunk_processors.PlainChunkProcessor``).

        Returns ``(selected_token_ids, logprob_logits)``. Logprobs come from the
        logits before the min_tokens mask and the repetition penalty, as vLLM's
        default raw_logprobs mode precedes its logits processors (the TPU runner
        has no logprobs_mode).
        """
        if distributed_mode is not None:
            assert (
                not top_tokens
                and grammar_output is None
                and not is_spec_step
                and not min_toks
                and not rep_pen
                and not processors
            )
            with self._stage_timing.stage("sample"):
                selected = self._sample_distributed(
                    logits,
                    distributed_mode,
                    cur_start_idx,
                    cur_end_idx,
                    sampling_generator,
                )
            return selected, logits
        if grammar_output is not None:
            if is_spec_step:
                _, logits = self.structured_decoding_manager.mask_spec_logits(
                    None,
                    logits,
                    grammar_output,
                    scheduler_output.scheduled_spec_decode_tokens,
                    None,
                    cur_start_idx,
                    cur_end_idx,
                )
            else:
                logits = self.structured_decoding_manager.mask_logits(
                    logits, grammar_output, cur_start_idx, cur_end_idx
                )
        logprob_logits = logits
        min_tokens_rows = min_tokens_mask.plain_rows(
            min_toks, cur_start_idx, cur_end_idx
        )
        if min_tokens_rows:
            # _greedy_top_tokens_this_step keeps a step with a request below
            # min_tokens on the full logits.
            assert not top_tokens
            logits = self._mask_min_tokens(logits, min_tokens_rows, min_toks)
        if rep_pen:
            # _greedy_top_tokens_this_step keeps a step with a penalized
            # request on the full logits.
            assert not top_tokens
            logits = self._repetition_penalty.apply(
                logits,
                self.input_batch,
                self.requests,
                cur_start_idx,
                cur_end_idx,
            )
        if not top_tokens:
            for proc in processors:
                logits = proc.apply(logits)
        with self._stage_timing.stage("sample"):
            if top_tokens:
                selected = logits
                for proc in processors:
                    selected = proc.override_top_tokens(selected)
            else:
                selected, _ = self._sample_chunk_logits(
                    logits,
                    cur_start_idx=cur_start_idx,
                    cur_end_idx=cur_end_idx,
                    all_greedy=all_greedy,
                    grammar_output=grammar_output,
                    sampling_generator=sampling_generator,
                )
            for proc in processors:
                proc.on_sampled(selected)
        return selected, logprob_logits

    def _sample_spec_verify_chunk(
        self,
        logits: Any,
        md: SpecDecodeMetadata,
        grammar_output: "GrammarOutput | None",
        scheduler_output: "SchedulerOutput",
        cur_start_idx: int,
        cur_end_idx: int,
        all_greedy: bool,
        sampling_generator: torch.Generator | None,
        top_tokens: bool = False,
        min_toks: min_tokens_mask.MinTokensState | None = None,
        processors: Sequence[chunk_processors.SpecChunkProcessor] = (),
        candidates: bool = False,
        vps: bool = False,
        vps_fallback: int = 0,
        chunk_context: tuple[Any, int, Any] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Bonus-token sampling + draft rejection for one spec-verify chunk.

        Returns the rejection sampler's [num_reqs, 1 + num_spec_tokens]
        selected tokens for the chunk. With ``top_tokens``, ``logits`` holds
        each row's greedy token instead (no request is below min_tokens then);
        with ``candidates``, each row's vocabulary-shard candidates.
        ``processors`` prepare the target and bonus rows and the drafts before
        the rejection sampler runs, then ``finish`` on its output
        (``chunk_processors.SpecChunkProcessor``). A model's
        `ModelHooks.sample_verify_chunk` may sample the chunk itself.
        ``chunk_context`` (sample_tokens' verify loop): the chunk's
        (mamba_indices, num_reqs, draft_chunk) for that hook; with it the hook
        may return (tokens, read_offsets).
        """
        mamba_indices, chunk_num_reqs, draft_chunk = chunk_context or (None, 0, None)
        owned = model_hooks(self).sample_verify_chunk(
            self,
            VerifyChunk(
                mamba_indices=mamba_indices,
                num_reqs=chunk_num_reqs,
                draft_chunk=draft_chunk,
                logits=logits,
                md=md,
                grammar_output=grammar_output,
                scheduler_output=scheduler_output,
                cur_start_idx=cur_start_idx,
                cur_end_idx=cur_end_idx,
                all_greedy=all_greedy,
                sampling_generator=sampling_generator,
                top_tokens=top_tokens,
                min_toks=min_toks,
                processors=processors,
            ),
        )
        if owned is not None:
            return owned
        assert md.draft_token_ids is not None, "deferred draft_token_ids never filled"
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        if vps:
            assert (
                not top_tokens
                and grammar_output is None
                and not min_toks
                and not processors
            ), (
                "VPS verify chosen with top_tokens, grammar, min_tokens, "
                "or chunk processors"
            )
            return self._sample_spec_verify_vps(
                logits,
                md,
                cur_start_idx,
                cur_end_idx,
                sampling_generator,
                fallback_rows=vps_fallback,
            )
        max_draft_tokens = self.speculative_config.num_speculative_tokens
        draft_token_ids = md.draft_token_ids
        target_logits: torch.Tensor | None = None
        target_argmax: torch.Tensor | None = None
        params: _ChunkSamplingParams | None = None
        if candidates:
            assert grammar_output is None and not all_greedy
            return self._sample_spec_verify_candidates(
                logits, md, cur_start_idx, cur_end_idx, sampling_generator
            )
        if top_tokens:
            bonus_token_ids, target_argmax = self.spec_bonus_and_target_tokens(
                logits, md.bonus_logits_indices, md.target_logits_indices
            )
            for proc in processors:
                target_argmax, bonus_token_ids, draft_token_ids = proc.prepare_tokens(
                    target_argmax,
                    bonus_token_ids,
                    draft_token_ids,
                    md.segment_ids,
                    md.group_indices,
                    max_draft_tokens,
                )
        elif (
            envs.VLLM_TPU_VERIFY_FUSED
            and not all_greedy
            and grammar_output is None
            and not min_toks
            and not processors
            and logits.device.type == "tpu"
        ):
            return self._sample_spec_verify_fused(
                logits, md, cur_start_idx, cur_end_idx, sampling_generator
            )
        else:
            min_toks = min_toks or {}
            min_tokens_rows = None
            if min_toks and any(cur_start_idx <= i < cur_end_idx for i in min_toks):
                draft_lengths = md.draft_lengths_cpu[: cur_end_idx - cur_start_idx]
                if grammar_output is None:
                    # Mask before the gathers, so a greedy chunk keeps the fused
                    # verify prelude.
                    logits = self._mask_min_tokens(
                        logits,
                        min_tokens_mask.verify_logits_rows(
                            min_toks, cur_start_idx, draft_lengths.tolist()
                        ),
                        min_toks,
                    )
                else:
                    # After the grammar mask, which the structured-output
                    # restore needs to see.
                    min_tokens_rows = min_tokens_mask.verify_rows(
                        min_toks, cur_start_idx, draft_lengths.tolist()
                    )
            if all_greedy and grammar_output is None and not processors:
                bonus_token_ids, target_logits = self.spec_bonus_and_target_logits(
                    logits, md.bonus_logits_indices, md.target_logits_indices
                )
            else:
                bonus_logits, target_logits = self.spec_gather_bonus_and_target_logits(
                    logits, md.bonus_logits_indices, md.target_logits_indices
                )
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
                if min_tokens_rows is not None:
                    target_rows, bonus_rows = min_tokens_rows
                    target_logits = self._mask_min_tokens(
                        target_logits, target_rows, min_toks
                    )
                    bonus_logits = self._mask_min_tokens(
                        bonus_logits, bonus_rows, min_toks
                    )
                for proc in processors:
                    target_logits, bonus_logits, draft_token_ids = proc.prepare_logits(
                        target_logits,
                        bonus_logits,
                        draft_token_ids,
                        md.segment_ids,
                        md.group_indices,
                        max_draft_tokens,
                    )
                bonus_token_ids, params = self._sample_chunk_logits(
                    bonus_logits,
                    cur_start_idx=cur_start_idx,
                    cur_end_idx=cur_end_idx,
                    all_greedy=all_greedy,
                    grammar_output=grammar_output,
                    sampling_generator=sampling_generator,
                )
                bonus_token_ids = bonus_token_ids.view(-1)
        # Greedy chunks (and the top-tokens path, whose steps are all greedy)
        # draw acceptance noise only for synthetic acceptance; sampled chunks
        # also draw the recovery noise and verify on their sampling params.
        do_sampling = params is not None
        accept_u = None
        if self.rejection_sampler.synthetic_mode or do_sampling:
            accept_u = torch.rand(
                draft_token_ids.shape,
                dtype=torch.float32,
                device=logits.device,
                generator=sampling_generator,
            )
        temperatures = top_k = top_p = recover_u = None
        topk_candidates = 0
        apply_topk_topp = True
        if do_sampling:
            assert params is not None and target_logits is not None
            temperatures = params.temperatures[md.segment_ids]
            top_k = params.top_k[md.segment_ids]
            top_p = params.top_p[md.segment_ids]
            topk_candidates = params.topk_candidates
            apply_topk_topp = self._sampler_applies_topk_topp()
            recover_u = torch.rand_like(
                target_logits, dtype=torch.float32, generator=sampling_generator
            )
        if _seedfix.enabled() and self._seed_plan is not None:
            _seedfix.overlay_targets(
                self,
                self._seed_plan,
                accept_u,
                recover_u,
                cur_start_idx,
                cur_end_idx,
                md,
            )
        next_tokens = self.rejection_sampler(
            draft_token_ids=draft_token_ids,
            num_draft_tokens=md.draft_lengths,
            target_logits=target_logits,
            bonus_token_ids=bonus_token_ids,
            segment_ids=md.segment_ids,
            group_indices=md.group_indices,
            max_draft_tokens=max_draft_tokens,
            temperatures=temperatures,
            top_k=top_k,
            top_p=top_p,
            accept_u=accept_u,
            recover_u=recover_u,
            do_sampling=do_sampling,
            topk_candidates=topk_candidates,
            target_argmax=target_argmax,
            apply_topk_topp=apply_topk_topp,
        )
        for proc in processors:
            proc.finish(next_tokens)
        return next_tokens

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
        topk_candidates = self._sampler_topk_candidates(
            cur_start_idx, cur_end_idx, None
        )
        apply_topk_topp = self._sampler_applies_topk_topp()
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
                self,
                seed_plan,
                bonus_u,
                accept_u,
                recover_u,
                cur_start_idx,
                cur_end_idx,
                md,
            )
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
            apply_topk_topp,
        )
        out = _verify_fused_compiled(*args)
        return out

    def _sample_spec_verify_candidates(
        self,
        candidates: torch.Tensor,
        md: SpecDecodeMetadata,
        cur_start_idx: int,
        cur_end_idx: int,
        sampling_generator: torch.Generator | None,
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
        temps, top_k, top_p = self._padded_sampling_params(
            cur_start_idx,
            cur_end_idx,
            padded_num_reqs,
            self._hidden_states_dtype,
            candidates.device,
        )
        bonus_u = torch.rand(
            (padded_num_reqs, width),
            dtype=torch.float32,
            device=candidates.device,
            generator=sampling_generator,
        )
        accept_u = torch.rand(
            md.draft_token_ids.shape,
            dtype=torch.float32,
            device=candidates.device,
            generator=sampling_generator,
        )
        recover_u = torch.rand(
            (md.target_logits_indices.shape[0], width),
            dtype=torch.float32,
            device=candidates.device,
            generator=sampling_generator,
        )
        out, self._shard_tie_counts = _verify_candidates_compiled(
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
        return out

    def _sample_spec_verify_vps(
        self,
        local_logits: Any,
        md: SpecDecodeMetadata,
        cur_start_idx: int,
        cur_end_idx: int,
        sampling_generator: torch.Generator | None,
        fallback_rows: int = 0,
    ) -> torch.Tensor:
        """Vocab-parallel spec verify on the rank's vocab shard."""
        if not isinstance(local_logits, torch.Tensor) and self._vfy is not None:
            return self._vfy_verify(
                local_logits,
                md,
                cur_start_idx,
                cur_end_idx,
                sampling_generator,
                fallback_rows,
            )
        vh = self._vps_head
        assert vh is not None and md.draft_token_ids is not None
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        padded_num_reqs = md.bonus_logits_indices.shape[0]
        vocab = vh.full_vocab
        if self._vps_cand_draws:
            from vllm_torchtpu.layers.adapter.sample import vp_sampler

            vocab = vh.tp_size * vp_sampler.VP_KC
        if self._vps_fb_path and envs.VLLM_TPU_L4_SAMP_SNAP:
            temps, top_k, top_p = self._samp_snap.params(
                self,
                cur_start_idx,
                cur_end_idx,
                padded_num_reqs,
                local_logits.dtype,
                local_logits.device,
            )
        else:
            temps, top_k, top_p = self._padded_sampling_params(
                cur_start_idx,
                cur_end_idx,
                padded_num_reqs,
                local_logits.dtype,
                local_logits.device,
            )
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
            if _seedfix.enabled() and self._seed_plan is not None:
                _seedfix.overlay_verify(
                    self,
                    self._seed_plan,
                    bonus_u,
                    accept_u,
                    recover_u,
                    cur_start_idx,
                    cur_end_idx,
                    md,
                    self._vps_cand_draws,
                )
                self._seed_plan.chunk = (
                    cur_start_idx,
                    cur_end_idx,
                    md,
                    local_logits.dtype,
                )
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
            ro_groups, ro_num_reqs = self._fused_read_offsets
            if ro_groups and self.mamba_slot_read_offsets is not None:
                ro = (
                    list(ro_groups),
                    self._num_reqs_tensor(ro_num_reqs),
                    self.mamba_slot_read_offsets.dtype,
                )
        if use_vrng:
            out = self._vps_verify_vrng(
                local_logits,
                args,
                cur_start_idx,
                cur_end_idx,
                fallback_rows,
                sampling_generator,
                ro,
            )
        elif self._vps_fb_path:
            out = self._vps_verify_fb(
                local_logits,
                args,
                cur_end_idx - cur_start_idx,
                fallback_rows,
                sampling_generator,
                ro,
            )
        elif ro is not None:
            out, ro_idx, ro_vals = _vps_verify_compiled(
                local_logits,
                vh.shard_offset,
                *args,
                self._vps_topk_keys,
                self._vps_topk_cutoff,
                *ro,
            )
            self._apply_folded_read_offsets(ro, ro_idx, ro_vals)
        else:
            out = _vps_verify_compiled(
                local_logits,
                vh.shard_offset,
                *args,
                self._vps_topk_keys,
                self._vps_topk_cutoff,
            )
        if vrng is not None:
            vrng.note_call(use_vrng, md, cur_end_idx - cur_start_idx)
            vrng.maybe_log()
        return out

    def _vrng_ro_key(self) -> tuple[Any, ...]:
        if not getattr(self, "_vps_ro_fold", False):
            return ()
        ro_groups, _ = self._fused_read_offsets
        if not ro_groups or self.mamba_slot_read_offsets is None:
            return ()
        return _vfy_one.key(list(ro_groups), self.mamba_slot_read_offsets.dtype)

    def _vps_verify_vrng(
        self,
        local_logits: torch.Tensor,
        args: tuple[Any, ...],
        cur_start_idx: int,
        cur_end_idx: int,
        fallback_rows: int,
        sampling_generator: torch.Generator | None,
        ro: tuple[Any, ...] | None,
    ) -> torch.Tensor:
        vrng = self._vrng
        vh = self._vps_head
        assert vrng is not None and vh is not None
        num_active = cur_end_idx - cur_start_idx
        if self._vps_fb_path:
            return self._vps_verify_fb(
                local_logits,
                args,
                num_active,
                fallback_rows,
                sampling_generator,
                ro,
                vrng=vrng,
            )
        n_active = self._upload_unless_unchanged(
            "vps_num_active", torch.tensor([num_active], dtype=torch.int32)
        )
        res = _vps_verify_rng_compiled(
            local_logits,
            vh.shard_offset,
            *args[:5],
            vrng.device_counter(),
            *args[8:],
            n_active,
            0,
            False,
            vh.full_vocab,
            self._vps_topk_keys,
            self._vps_topk_cutoff,
            self._vps_verify_fuse,
            *(ro or ()),
        )
        if ro is None:
            out, _stats, al, nxt = res
        else:
            out, _stats, ro_idx, ro_vals, al, nxt = res
            self._apply_folded_read_offsets(ro, ro_idx, ro_vals)
        vrng.advanced(nxt)
        vrng.add_al(al)
        return out

    def _vps_fallback_rows(self, cur_start_idx: int, cur_end_idx: int) -> int | None:
        """Static fallback row count F (0 = none), or None if exceeding max."""
        snap = self._samp_snap if envs.VLLM_TPU_L4_SAMP_SNAP else None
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
        rows = vps_wiring.fallback_slots(need, self._vps_fb_max)
        if snap is not None:
            snap.put_rows(self, cur_start_idx, cur_end_idx, rows)
        return rows

    def _vps_verify_fb(
        self,
        local_logits: torch.Tensor,
        args: tuple[Any, ...],
        num_active: int,
        fallback_rows: int,
        sampling_generator: torch.Generator | None,
        ro: tuple[Any, ...] | None = None,
        vrng: _l4_samp2.VrngCtl | None = None,
    ) -> torch.Tensor:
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
            if _seedfix.enabled() and self._seed_plan is not None:
                _seedfix.overlay_fb(self, self._seed_plan, fb_u, fallback_rows)
        if envs.VLLM_TPU_L4_SAMP_SNAP:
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
                self._vps_topk_keys,
                self._vps_topk_cutoff,
                self._vps_verify_fuse,
                *(ro or ()),
            )
            if ro is None:
                out, stats, al, nxt = res
            else:
                out, stats, ro_idx, ro_vals, al, nxt = res
                self._apply_folded_read_offsets(ro, ro_idx, ro_vals)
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
                self._vps_topk_keys,
                self._vps_topk_cutoff,
                self._vps_verify_fuse,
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
                self._vps_topk_keys,
                self._vps_topk_cutoff,
                self._vps_verify_fuse,
                *ro,
            )
            self._apply_folded_read_offsets(ro, ro_idx, ro_vals)
        stats64 = stats.to(torch.int64)
        self._vps_fb_stats = (
            stats64 if self._vps_fb_stats is None else self._vps_fb_stats + stats64
        )
        self._vfy_fb_tick()
        return out

    def _apply_folded_read_offsets(
        self,
        ro: tuple[Any, ...],
        indices: torch.Tensor,
        offsets: torch.Tensor,
    ) -> None:
        buf = self.mamba_slot_read_offsets
        assert buf is not None
        buf.index_put_((indices,), offsets)
        groups = ro[0]
        width = int(groups[0].shape[0])
        self._fused_read_offsets_applied = True
        self._fused_read_offsets_row_vals = offsets[:width]
        self._vps_ro_folds += 1
        if self._vps_ro_folds == 1 or self._vps_ro_folds % _RO_FOLD_LOG_EVERY == 0:
            key = (len(groups), width)
            logger.info(
                "VLLM_TPU_VPS_FUSED_READ_OFFSETS: folded %d chunks "
                "(groups=%d width=%d warmed=%s)",
                self._vps_ro_folds,
                key[0],
                key[1],
                key in self._vps_ro_warmed,
            )

    def _log_vps_fallback(self, chunks: int, counts: list[int]) -> None:
        flagged, covered, uncovered = counts
        if uncovered > 0:
            logger.warning_once(
                "VPS_FALLBACK encountered uncovered flagged rows "
                "(uncovered_rows=%d, max_rows=%d); those rows fell back to "
                "candidate-only sampling and may differ from full-vocab verify.",
                uncovered,
                self._vps_fb_max,
            )
        logger.info(
            "VPS_FALLBACK chunks=%d flagged_rows=%d covered_rows=%d "
            "uncovered_rows=%d max_rows=%d draws=%s",
            chunks,
            flagged,
            covered,
            uncovered,
            self._vps_fb_max,
            "candidate" if self._vps_cand_draws else "full",
        )

    def _vfy_defer_logits(
        self,
        layout_plan: Any,
        hidden_states: torch.Tensor,
        sample_hidden_states: torch.Tensor | None,
        logits_indices: torch.Tensor,
    ) -> tuple[_vfy_one.VfyChunk, torch.Tensor]:
        if sample_hidden_states is not None:
            return _vfy_one.VfyChunk(sample_hidden_states, None), hidden_states
        hidden_states = self._finalize_hidden_states(hidden_states, layout_plan)
        return _vfy_one.VfyChunk(hidden_states, logits_indices), hidden_states

    def _vfy_chunk_logits(self, chunk: _vfy_one.VfyChunk) -> torch.Tensor:
        if chunk.indices is None:
            return self.compute_local_logits_from_hidden_states(chunk.hidden)
        return self.compute_selected_local_logits(chunk.hidden, chunk.indices)

    def _vfy_fb_draw(
        self,
        fallback_rows: int,
        sampling_generator: torch.Generator | None,
        device: torch.device,
    ) -> torch.Tensor | None:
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
        if _seedfix.enabled() and self._seed_plan is not None:
            _seedfix.overlay_fb(self, self._seed_plan, fb_u, fallback_rows)
        return fb_u

    def _vfy_chain(
        self,
        local_logits: torch.Tensor,
        args: tuple[Any, ...],
        num_active: int,
        fallback_rows: int,
        fb_u: torch.Tensor | None,
        ro: tuple[Any, ...] | None,
        vrng: _l4_samp2.VrngCtl | None = None,
    ) -> torch.Tensor:
        vh = self._vps_head
        assert vh is not None
        if envs.VLLM_TPU_L4_SAMP_SNAP:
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
                self._vps_topk_keys,
                self._vps_topk_cutoff,
                self._vps_verify_fuse,
                *(ro or ()),
            )
            if ro is None:
                out, stats, al, nxt = res
            else:
                out, stats, ro_idx, ro_vals, al, nxt = res
                self._apply_folded_read_offsets(ro, ro_idx, ro_vals)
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
                self._vps_topk_keys,
                self._vps_topk_cutoff,
                self._vps_verify_fuse,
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
                self._vps_topk_keys,
                self._vps_topk_cutoff,
                self._vps_verify_fuse,
                *ro,
            )
            self._apply_folded_read_offsets(ro, ro_idx, ro_vals)
        stats64 = stats.to(torch.int64)
        self._vps_fb_stats = (
            stats64 if self._vps_fb_stats is None else self._vps_fb_stats + stats64
        )
        self._vfy_fb_tick()
        return out

    def _vfy_meta_draws(self, call: tuple[Any, ...]) -> tuple[Any, ...]:
        vh = self._vps_head
        assert vh is not None
        b, t = call[3].shape[0], call[4].shape[0]
        width = vh.full_vocab
        if self._vps_cand_draws:
            from vllm_torchtpu.layers.adapter.sample import vp_sampler

            width = vh.tp_size * vp_sampler.VP_KC

        def _meta(*shape: int) -> torch.Tensor:
            return torch.empty(shape, dtype=torch.float32, device="meta")

        draft = call[11]
        rows = call[19]
        fb_u = (
            _meta(rows, vh.full_vocab) if (self._vps_cand_draws and rows > 0) else None
        )
        return (
            *call[:8],
            _meta(b, width),
            _meta(*draft.shape),
            _meta(t, width),
            *call[11:21],
            fb_u,
            *call[22:],
        )

    def _vfy_rng_call(
        self, call: tuple[Any, ...], counter: torch.Tensor
    ) -> tuple[Any, ...]:
        return (*call[:8], counter, *call[11:20], *call[22:])

    def _vfy_vrng_key(
        self,
        chunk: _vfy_one.VfyChunk,
        md: SpecDecodeMetadata,
        temps: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        fallback_rows: int,
        spec: _vfy_one.VfySeedSpec | None,
    ) -> tuple[Any, ...]:
        vh = self._vps_head
        assert vh is not None and self.rejection_sampler is not None
        assert self.speculative_config is not None
        ro_groups, ro_num_reqs = self._fused_read_offsets
        if not ro_groups or self.mamba_slot_read_offsets is None:
            return ("vfy", "no_ro")
        ro = (
            list(ro_groups),
            self._num_reqs_tensor(ro_num_reqs),
            self.mamba_slot_read_offsets.dtype,
        )
        n_active = torch.empty(1, dtype=torch.int32, device="meta")
        acc = torch.empty(3, dtype=torch.int64, device="meta")
        counter = torch.empty((), dtype=torch.int32, device="meta")
        call: tuple[Any, ...] = (
            vh,
            chunk.hidden,
            chunk.indices,
            md.bonus_logits_indices,
            md.target_logits_indices,
            temps,
            top_k,
            top_p,
            counter,
            md.draft_token_ids,
            md.draft_lengths,
            md.segment_ids,
            md.group_indices,
            self.rejection_sampler.synthetic_conditional_rates,
            self.speculative_config.num_speculative_tokens,
            self.rejection_sampler.synthetic_mode,
            n_active,
            fallback_rows,
            self._vps_topk_keys,
            self._vps_topk_cutoff,
            self._vps_verify_fuse,
            *ro,
            acc,
        )
        if spec is not None:
            call = (*call, spec.fn, *spec.args)
        return ("vfy",) + _vfy_one.key(*call[1:])

    def _vfy_fb_tick(self) -> None:
        self._vps_fb_chunks += 1
        pend = self._vps_fb_async
        if pend.pending:
            for chunks, counts in pend.ready():
                self._log_vps_fallback(chunks, counts)
        every = vps_wiring.stats_every()
        if every and self._vps_fb_chunks % every == 0:
            assert self._vps_fb_stats is not None
            if envs.VLLM_TPU_L4_VPS_STATS_ASYNC:
                pend.issue(self._vps_fb_chunks, self._vps_fb_stats)
            else:
                for chunks, counts in pend.ready(wait=True):
                    self._log_vps_fallback(chunks, counts)
                self._log_vps_fallback(self._vps_fb_chunks, self._vps_fb_stats.tolist())

    def _vfy_seed_spec(self, num_reqs: int) -> _vfy_one.VfySeedSpec | None:
        vfy = self._vfy
        if vfy is None or vfy.mode != 2 or not vfy.seed_on(self):
            return None
        drafter = self._async_drafter
        chunks = getattr(drafter, "draft_chunks", None) or []
        if len(chunks) != 1:
            return None
        # pyrefly: ignore[missing-attribute]
        return drafter.vfy_seed_spec(chunks[0], num_reqs)

    def _vfy_verify(
        self,
        chunk: _vfy_one.VfyChunk,
        md: SpecDecodeMetadata,
        cur_start_idx: int,
        cur_end_idx: int,
        sampling_generator: torch.Generator | None,
        fallback_rows: int,
    ) -> torch.Tensor:
        vfy = self._vfy
        vh = self._vps_head
        assert vfy is not None and vh is not None and md.draft_token_ids is not None
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        dtype = vfy.logits_dtype
        if dtype is None:
            vfy.note("cold")
            return self._sample_spec_verify_vps(
                self._vfy_chunk_logits(chunk),
                md,
                cur_start_idx,
                cur_end_idx,
                sampling_generator,
                fallback_rows,
            )
        device = chunk.hidden.device
        padded_num_reqs = md.bonus_logits_indices.shape[0]
        vocab = vh.full_vocab
        if self._vps_cand_draws:
            from vllm_torchtpu.layers.adapter.sample import vp_sampler

            vocab = vh.tp_size * vp_sampler.VP_KC
        if self._vps_fb_path and envs.VLLM_TPU_L4_SAMP_SNAP:
            temps, top_k, top_p = self._samp_snap.params(
                self, cur_start_idx, cur_end_idx, padded_num_reqs, dtype, device
            )
        else:
            temps, top_k, top_p = self._padded_sampling_params(
                cur_start_idx, cur_end_idx, padded_num_reqs, dtype, device
            )
        vrng = getattr(self, "_vrng", None)
        spec_early = (
            self._vfy_seed_spec(cur_end_idx - cur_start_idx)
            if vrng is not None
            else None
        )
        use_vrng = vrng is not None and vrng.begin(
            self,
            self._vfy_vrng_key(
                chunk, md, temps, top_k, top_p, fallback_rows, spec_early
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
            if _seedfix.enabled() and self._seed_plan is not None:
                _seedfix.overlay_verify(
                    self,
                    self._seed_plan,
                    bonus_u,
                    accept_u,
                    recover_u,
                    cur_start_idx,
                    cur_end_idx,
                    md,
                    self._vps_cand_draws,
                )
                self._seed_plan.chunk = (cur_start_idx, cur_end_idx, md, dtype)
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
        fb_u = (
            None
            if use_vrng
            else self._vfy_fb_draw(fallback_rows, sampling_generator, device)
        )
        rng = vrng if use_vrng else None
        if vrng is not None:
            vrng.note_call(use_vrng, md, num_active)
            vrng.maybe_log()
        if ro is None:
            vfy.note("no_ro")
            return self._vfy_chain(
                self._vfy_chunk_logits(chunk),
                args,
                num_active,
                fallback_rows,
                fb_u,
                None,
                rng,
            )
        if envs.VLLM_TPU_L4_SAMP_SNAP:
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
        call: tuple[Any, ...] = (
            vh,
            chunk.hidden,
            chunk.indices,
            *args,
            n_active,
            fallback_rows,
            self._vps_cand_draws,
            fb_u,
            self._vps_topk_keys,
            self._vps_topk_cutoff,
            self._vps_verify_fuse,
            *ro,
            acc,
        )
        if spec is not None:
            call = (*call, spec.fn, *spec.args)
        if rng is not None:
            kcall = self._vfy_meta_draws(call)
            rcall = self._vfy_rng_call(call, rng.device_counter())
        else:
            kcall = call
            rcall = ()
        if not vfy.warm_check(kcall):
            vfy.note("cold")
            local_cold = self._vfy_chunk_logits(chunk)
            return self._vfy_chain(
                local_cold, args, num_active, fallback_rows, fb_u, ro, rng
            )
        if rng is not None:
            res = _vfy_one_rng_compiled(*rcall)
            out, acc, ro_idx, ro_vals, al, nxt = res[:6]
            rng.advanced(nxt)
            rng.add_al(al)
            seed_outs = res[6:]
            vfy.note("vfy_vrng")
        else:
            res = _vfy_one_compiled(*call)
            out, acc, ro_idx, ro_vals = res[:4]
            seed_outs = res[4:]
        self._apply_folded_read_offsets(ro, ro_idx, ro_vals)
        self._vps_fb_stats = acc
        self._vfy_fb_tick()
        if spec is not None:
            # pyrefly: ignore[missing-attribute]
            self._vfy_seed = (
                spec,
                out,
                tuple(seed_outs),
                _vfy_one.versions((out, *spec.args, *spec.base_args)),
            )
        vfy.note("vfy")
        return out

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
        rep_pen = self._repetition_penalty.begin_step(self.input_batch)
        min_toks = self._min_tokens_batch_state()

        # Used to keep rand draws consistent across TP ranks.
        sampling_generator = self._get_sampling_generator()
        # Seeded sampling overlay (runner/seedfix.py): requests with their own
        # seed overwrite their slices of the shared draws with their own
        # generator's pieces (drawn here, one fixed set per request and step).
        self._seed_plan = (
            _seedfix.build_plan(self, scheduler_output)
            if self.input_batch.generators
            else None
        )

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
        logprob_plan = (
            token_id_logprobs.plan_step(
                self.input_batch,
                self.model_config.max_logprobs,
                _get_padded_token_len,
            )
            if token_id_logprobs.has_active(self.input_batch.logprob_token_ids)
            else token_id_logprobs.StepPlan()
        )
        needs_logprobs = (max_num_logprobs is not None) or (logprob_plan.width > 0)
        # step_eligible keeps grammar and logprobs steps on the full logits.
        assert not state.top_tokens or (
            grammar_output is None
            and not needs_logprobs
            and not min_toks
            and not rep_pen
        ), (
            "top_tokens chosen with grammar, logprobs, a request below min_tokens, "
            "or repetition_penalty"
        )
        dist_modes = state.distributed_sampling_modes or [None] * len(state.logits_list)
        has_distributed_sampling = any(mode is not None for mode in dist_modes)
        assert not has_distributed_sampling or (
            grammar_output is None
            and not needs_logprobs
            and not min_toks
            and not rep_pen
        ), (
            "distributed_sampling chosen with grammar, logprobs, a request below "
            "min_tokens, or repetition_penalty"
        )
        assert not getattr(state, "vps_chunks", None) or (
            grammar_output is None
            and not needs_logprobs
            and not min_toks
            and not rep_pen
        ), (
            "VPS verify chosen with grammar, logprobs, a request below "
            "min_tokens, or repetition_penalty"
        )

        # Per-chunk bucketed (padded) tensors plus their real (unpadded)
        # request counts; kept at bucketed shapes so the async D2H copy hits
        # a precompiled program. Host-side trim happens in AsyncTPUCopyState.
        combined_selected_tokens: list[torch.Tensor] = []
        combined_selected_tokens_real_lens: list[int] = []
        next_tokens_tpu_chunks: list[torch.Tensor] = []
        next_token_indices: dict[int, int] = {}
        next_tokens_tpu_offset = 0
        # Per-chunk logprobs, cut to each request's generated tokens once they
        # reach the host (AsyncTPUModelRunnerOutput.get_output).
        logprobs_chunks: list[LogprobsChunk] = []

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
        # Partial-prefill requests discard their sampled token. They are known
        # before sampling, for per-chunk processors; their generators are
        # rewound after sampling, below.
        discard_sampled_tokens_req_indices: list[int] = []
        discard_sampled_tokens_req_ids: set[str] = set()
        req_ids = cast(list[str], self.input_batch.req_ids[: self.input_batch.num_reqs])
        request_seq_lens = []
        for i, req_id in enumerate(req_ids):
            assert req_id is not None
            req_state = self.requests[req_id]
            seq_len = (
                req_state.num_computed_tokens
                + scheduler_output.num_scheduled_tokens[req_id]
            )
            if seq_len < req_state.num_tokens:
                # Record the index of the request that should not be sampled,
                # so that we could clear the sampled tokens before returning.
                discard_sampled_tokens_req_indices.append(i)
                discard_sampled_tokens_req_ids.add(req_id)
            else:
                request_seq_lens.append((i, req_state, seq_len, req_id))

        tb_step = None
        if not self.is_pooling_model and state.logits_list and self._thinking_budget:
            if self._pre_async_results is not None:
                in_flight = set(self._pre_async_results.req_ids)
                if self._thinking_budget.needs_output_reseed(
                    r for r in req_ids if r in in_flight
                ):
                    self._modify_prev_results()
                    self._pre_async_results = None
            tb_step = self._thinking_budget.step_state(
                req_ids, self.requests, discard_sampled_tokens_req_ids
            )
        if self.is_pooling_model:
            self._update_num_xla_graphs("pooling_step")
        elif is_spec_step:
            assert not has_distributed_sampling, (
                "distributed_sampling chosen on a speculative verify step"
            )
            cur_start_idx = 0
            all_greedy = self.input_batch.all_greedy
            candidate_chunks = state.candidate_chunks or [False] * len(
                state.logits_list
            )
            vps_chunks = getattr(state, "vps_chunks", None) or [False] * len(
                state.logits_list
            )
            vps_fbs = getattr(state, "vps_fallback", None) or [0] * len(
                state.logits_list
            )
            # Main's verify loop hands each chunk's draft inputs to a model's
            # ModelHooks.sample_verify_chunk (chunk_context below).
            draft_chunks = (
                state.draft_chunks
                if len(state.draft_chunks) == len(state.logits_list)
                else [None] * len(state.logits_list)
            )
            for (
                logits,
                num_reqs,
                md,
                mamba_indices,
                boundary_plan,
                candidates,
                vps_chunk,
                vps_fb,
                draft_chunk,
            ) in zip(
                state.logits_list,
                state.num_reqs_list,
                state.spec_decode_metadata_list,
                mamba_idx_list,
                boundary_plans,
                candidate_chunks,
                vps_chunks,
                vps_fbs,
                draft_chunks,
            ):
                cur_end_idx = cur_start_idx + num_reqs
                if md is not None:
                    spec_processors: list[chunk_processors.SpecChunkProcessor] = []
                    if tb_step is not None:
                        tb_chunk = tb_step.spec_chunk(
                            self.input_batch.req_ids, cur_start_idx, cur_end_idx
                        )
                        if tb_chunk is not None:
                            spec_processors.append(tb_chunk)
                    self._fused_read_offsets = (mamba_indices, num_reqs)
                    self._fused_read_offsets_applied = False
                    self._fused_read_offsets_row_vals = None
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
                            min_toks,
                            spec_processors,
                            candidates,
                            vps=vps_chunk,
                            vps_fallback=vps_fb,
                            chunk_context=(mamba_indices, num_reqs, draft_chunk),
                        )
                    owned_offsets = None
                    if isinstance(next_tokens, tuple):
                        # The model's verify also wrote the read offsets.
                        next_tokens, owned_offsets = next_tokens
                    combined_selected_tokens.append(next_tokens)
                    combined_selected_tokens_real_lens.append(num_reqs)
                    next_tokens_per_chunk.append(next_tokens)
                    if owned_offsets is not None:
                        read_offsets = owned_offsets
                    elif self._fused_read_offsets_applied:
                        read_offsets = self._fused_read_offsets_row_vals
                    else:
                        read_offsets = (
                            glue_fold.glue_post_verify(
                                self, mamba_indices, next_tokens, num_reqs, md, state
                            )
                            if envs.VLLM_TPU_GLUE_FOLD
                            else None
                        )
                        if read_offsets is None:
                            read_offsets = self._update_mamba_slot_read_offsets(
                                mamba_indices, next_tokens, num_reqs
                            )
                    spec_boundary_state.copy_states(self, boundary_plan, read_offsets)
                    if needs_logprobs:
                        # Raw verify logits, one row per draft slot and bonus
                        # slot; each row paired with the token its slot chose.
                        row_tokens = self.spec_logprob_row_tokens(
                            next_tokens,
                            md.bonus_logits_indices,
                            md.draft_lengths,
                            md.final_logits_indices,
                        )
                        verify_row_starts = np.concatenate(
                            ([0], np.cumsum(md.draft_lengths_cpu + 1)[:-1])
                        )
                        logprobs_chunks.append(
                            LogprobsChunk(
                                tensors=token_id_logprobs.gather_chunk_logprobs(
                                    self,
                                    logits,
                                    row_tokens,
                                    cur_start_idx=cur_start_idx,
                                    num_reqs=num_reqs,
                                    plan=logprob_plan,
                                    row_starts=verify_row_starts,
                                    row_counts=md.draft_lengths_cpu + 1,
                                ),
                                row_starts=verify_row_starts,
                            )
                        )
                else:
                    selected, logprob_logits = self._sample_plain_chunk(
                        logits,
                        cur_start_idx=cur_start_idx,
                        cur_end_idx=cur_end_idx,
                        top_tokens=state.top_tokens,
                        all_greedy=all_greedy,
                        sampling_generator=sampling_generator,
                        grammar_output=grammar_output,
                        scheduler_output=scheduler_output,
                        is_spec_step=True,
                        min_toks=min_toks,
                        rep_pen=rep_pen,
                        processors=self._plain_chunk_processors(
                            tb_step,
                            cur_start_idx,
                            cur_end_idx,
                            scheduler_output,
                            discard_sampled_tokens_req_ids,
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
                        logprobs_chunks.append(
                            LogprobsChunk(
                                tensors=token_id_logprobs.gather_chunk_logprobs(
                                    self,
                                    logprob_logits,
                                    selected,
                                    cur_start_idx=cur_start_idx,
                                    num_reqs=num_reqs,
                                    plan=logprob_plan,
                                ),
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
            all_greedy = self.input_batch.all_greedy
            for logits, num_reqs, mamba_indices, dist_mode in zip(
                state.logits_list, state.num_reqs_list, mamba_idx_list, dist_modes
            ):
                cur_end_idx = cur_start_idx + num_reqs
                # Non-spec step (prefill / plain decode): reset the mamba
                # read offsets so the next step resumes from the group base.
                self._update_mamba_slot_read_offsets(mamba_indices, None, num_reqs)
                selected_token_ids, logprob_logits = self._sample_plain_chunk(
                    logits,
                    cur_start_idx=cur_start_idx,
                    cur_end_idx=cur_end_idx,
                    top_tokens=state.top_tokens,
                    distributed_mode=dist_mode,
                    all_greedy=all_greedy,
                    sampling_generator=sampling_generator,
                    grammar_output=grammar_output,
                    scheduler_output=scheduler_output,
                    is_spec_step=False,
                    min_toks=min_toks,
                    rep_pen=rep_pen,
                    processors=self._plain_chunk_processors(
                        tb_step,
                        cur_start_idx,
                        cur_end_idx,
                        scheduler_output,
                        discard_sampled_tokens_req_ids,
                    ),
                )
                # NOTE (NickLucche) Use the original logits (before any penalties or
                # temperature scaling) for the top-k logprobs. We can't enforce it
                # due to recompilations outside torch.compiled code, so just make
                # sure `sample_from_logits` does not modify the logits in-place.
                if needs_logprobs:
                    logprobs_chunks.append(
                        LogprobsChunk(
                            tensors=token_id_logprobs.gather_chunk_logprobs(
                                self,
                                logprob_logits,
                                selected_token_ids,
                                cur_start_idx=cur_start_idx,
                                num_reqs=num_reqs,
                                plan=logprob_plan,
                            ),
                            row_starts=np.arange(num_reqs),
                        )
                    )

                # Keep the bucketed (padded) tensor; trim happens on the host
                # inside AsyncTPUCopyState to avoid per-`num_reqs` recompiles.
                combined_selected_tokens.append(selected_token_ids)
                combined_selected_tokens_real_lens.append(num_reqs)
                if self.scheduler_config.async_scheduling:
                    # Keep the [num_reqs, 1] base buffer; _substitute_placeholder_token
                    # flattens inside the compiled graph so torch_tpu does not emit a
                    # standalone as_strided view program at step 1.
                    next_tokens_tpu_chunks.append(selected_token_ids)
                    for req_idx in range(cur_start_idx, cur_end_idx):
                        next_token_indices[req_idx] = (
                            next_tokens_tpu_offset + req_idx - cur_start_idx
                        )
                    next_tokens_tpu_offset += selected_token_ids.shape[0]

                self._update_num_xla_graphs("decoding_step")
                cur_start_idx = cur_end_idx

        # NOTE: current kv load and save get h2d/d2h copies involved.
        # Those copies are blocking. Once they become async., kv_save
        # should be called right after each single forward pass,
        # instead of the forwards of the entire input batch.

        # Ignore the sampled token from the partial request.
        # Rewind the generator state as if the token was not sampled.
        for i in discard_sampled_tokens_req_indices:
            generator = self.input_batch.generators.get(i)
            # Seeded sampling: with the flag on a partial row drew nothing
            # (seedfix.build_plan), so there is nothing to rewind.
            if generator is not None and not _seedfix.enabled():
                # This relies on cuda-specific torch-internal impl details
                generator.set_offset(generator.get_offset() - 4)

        next_tokens_tpu = None
        copy_state = None
        if combined_selected_tokens:
            with self._stage_timing.stage("sampled_token_d2h"):
                copy_state = AsyncTPUCopyState.from_device_chunks(
                    combined_selected_tokens,
                    combined_selected_tokens_real_lens,
                    logprobs=logprobs_chunks,
                    logprobs_max_cols=logprob_plan.max_cols,
                )
        routed_experts_output = None
        if self._routed_experts is not None:
            routed_experts_output = self._routed_experts.prepare_output(
                req_ids,
                scheduler_output.num_scheduled_tokens,
                scheduler_output.scheduled_spec_decode_tokens,
                self.input_batch.num_computed_tokens_cpu[: len(req_ids)],
            )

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
        if has_kv_transfer_group():
            self._submit_deferred_kv_loads()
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
        if pp_last_async_drafter.enabled() and self._pp_last_async_output:
            # Under PP last async output the prefill-only drafter returns its
            # device drafts (the async return form), so its graph is not forced
            # through a blocking host copy; the copy-gate fence below enqueues
            # it without waiting. is_async selects only the return form here.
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
        if self.__dict__.pop("_vfy_seed", None) is not None and self._vfy is not None:
            self._vfy.note("seed_unused")
        if self._adaptive_verification is not None:
            self._record_draft_confidences()

        if defer_prev_wait:
            self._modify_prev_results()

        if self._is_dspark_pd_producer:
            assert isinstance(self.drafter, DFlashProposer)
            self.drafter.prepare_prefill_handoff()
            # Context projections are deferred TPU graphs. A hardware-only
            # barrier does not materialize their writes before Raiden reads.
            synchronize_tensors()

        if (
            copy_state is not None
            and pp_last_async_drafter.enabled()
            and self._copygate_registers_ahead
        ):
            # Copy-gate fence: enqueue without waiting the drafter's graph
            # (through its bucketed per-chunk drafts, one call each, as the
            # synchronous .cpu() materializes them) and every KV-writing root
            # registered for this step, then re-arm the gate before the
            # unwaited return. Applies to every producer that registers ahead,
            # with or without a drafter.
            drafter_drafts = (
                [eagle3_drafts]
                if isinstance(eagle3_drafts, torch.Tensor)
                else list(eagle3_drafts or ())
            )
            drafter_roots = pp_last_async_drafter.take_roots(self)
            pp_last_async_drafter.fence(
                copy_state,
                drafter_drafts,
                drafter_roots,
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
        # TPURaidenOffloadingConnector records in get_transfer_results, would
        # miss those writes. (vLLM likewise defers wait_for_save and the
        # metadata clear past its drafter.) ngram drafts below from host tokens
        # and writes no KV. The wait above also proves the previous forward
        # finished, so a store deferred behind it can be handed to raiden in
        # this step rather than the next. Note that state.kv_save_nan_check
        # snapshots only the target forward chunks from execute_model(), not
        # the drafter's KV writes above.
        self.maybe_wait_for_kv_save(state.kv_save_nan_check)
        kv_connector_output = self._build_kv_connector_output(scheduler_output)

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
                # Park the source at a warmed length: spec (stride 1+K) via
                # _park_async_spec_source, several non-spec chunks below.
                if spec_num_rejected is not None:
                    next_tokens_tpu, spec_num_rejected = self._park_async_spec_source(
                        next_tokens_tpu, spec_num_rejected
                    )
                elif len(next_tokens_tpu_chunks) > 1:
                    # Several chunks' [num_reqs, 1] sources concatenated: pad
                    # to a warmed row count so the substitution does not
                    # compile mid-run. A single chunk parks a warmed bucket.
                    next_tokens_tpu = self._pad_substitute_source(next_tokens_tpu)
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
                sampled_token_ids=[],  # Filled in AsyncTPUModelRunnerOutput get_output
                logprobs=None,  # Filled in AsyncTPUModelRunnerOutput get_output
                prompt_logprobs_dict=prompt_logprobs.emit(
                    state.prompt_logprobs_chunks,
                    self.requests,
                    self.num_prompt_logprobs,
                ),
                pooler_output=pooler_output,
                kv_connector_output=kv_connector_output,
            )
            # Read by SrptPrefillScheduler.update_from_output.
            # pyrefly: ignore[missing-attribute]
            model_runner_output.other_rank_decoding = self._dp_step_other_decode

            async_output = AsyncTPUModelRunnerOutput(
                model_runner_output=model_runner_output,
                copy_state=copy_state,
                discard_sampled_tokens_req_indices=discard_sampled_tokens_req_indices,
                routed_experts=routed_experts_output,
            )

        if self._pp_last_async_output:
            # The worker's output thread waits on the copy before it replies;
            # the tokens reach this stage through the next step's
            # _update_states.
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

            return final_output

        return async_output

    def _check_model_adapter_support(self) -> None:
        """Reject configurations the model adapter path does not support.

        Supported: one pipeline stage (or multiple stages when the adapter sets
        `supports_pipeline_parallel = True`), no LoRA, text-only inputs, and
        speculative decoding only through the async (hidden-state) drafter,
        whose layers the adapter binds with `bind_draft` on the last stage,
        without adaptive verification (its decode-shaped profile runs are not
        supported).
        """
        adapter = self.model_adapter
        supports_pp = adapter is not None and adapter.supports_pipeline_parallel
        pp_size = self.parallel_config.pipeline_parallel_size
        unsupported = []
        if pp_size != 1 and not supports_pp:
            unsupported.append("pipeline parallelism")
        if self.lora_config is not None:
            unsupported.append("LoRA")
        if self.supports_mm_inputs:
            unsupported.append("multimodal inputs")
        spec = self.speculative_config
        if spec is not None and not self._is_async_drafter:
            # Under PP only the last stage hosts the drafter, so
            # _is_async_drafter is False on earlier stages even though
            # speculative_config is set on every stage.
            non_last_pp_async_spec = (
                supports_pp
                and pp_size > 1
                and not self._pp_is_last
                and _is_async_spec_method(spec)
            )
            if not non_last_pp_async_spec:
                unsupported.append(f"speculative decoding method {spec.method!r}")
        if spec is not None and spec.enable_adaptive_verification:
            unsupported.append("adaptive verification")
        if unsupported:
            raise NotImplementedError(
                f"The model adapter for {self.model_config.architecture} does "
                f"not support {', '.join(unsupported)}"
            )

    def load_model(self) -> None:
        # The registered hooks (no-ops without a registration) and, when they
        # own the inputs and cache, the adapter.
        hooks = select_model_adapter(self)
        self.model_hooks = hooks if hooks is not None else ModelHooks()
        self.model_adapter = hooks if isinstance(hooks, ModelAdapter) else None
        if self.model_adapter is not None:
            self._check_model_adapter_support()
        self.kv_cache_manager.model_adapter = self.model_adapter
        self.device_config.device = torch.device("tpu")
        self.device = self.device_config.device
        self.vllm_config.device_config = self.device_config
        if not self.is_pooling_model:
            # Allocate and seed the device RNG before any non_blocking=True H2D
            # transfer runs: THPGenerator_pynew / manual_seed block in
            # TpuMallocAndMemcpyHtoD while holding the GIL, which deadlocks if
            # libtpu's DMA completion thread is waiting on the GIL to decref a
            # host tensor from an in-flight async H2D copy.
            self._get_sampling_generator()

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
        # Resolve BF16 MoE padded-token skipping before model loading so the
        # MoE layers, kernel prebuild and TokenPaddingState share one mode.
        self._bf16_moe_skip_policy = self._resolve_bf16_moe_skip_policy()

        # No placed layers or target depth left over from an earlier load.
        expert_placement.reset_model_state()

        model_loader = get_model_loader(self.load_config)
        logger.info("Loading model from scratch...")
        with (
            set_vllm_model_wrapper_context(
                mesh=self.mesh, vllm_config=self.vllm_config
            ),
            set_current_vllm_config(self.vllm_config),
            moe_skip_policy.bf16_policy_scope(self._bf16_moe_skip_policy),
        ):
            load_model = cast(Callable[..., torch.nn.Module], model_loader.load_model)
            model = load_model(
                vllm_config=self.vllm_config, model_config=self.model_config
            )
        validate_online_fp8(model, self.vllm_config.quant_config)
        self.model = model
        if envs.VLLM_TPU_PADDING_STATE_BEFORE_ARM:
            # Before the model adapter's bind_model and arm_runner_models arm
            # the fused MoE decode kernel: FUSED_MOE_DECODE_KERNEL_PADDING_MASK
            # takes over the padded-row masks only if this state exists then.
            self._create_token_padding_state()
        if self.model_adapter is not None:
            self.model_adapter.bind_model(model)
        if self.lora_config is not None:
            self.model = self.load_lora_model(self.model, self.vllm_config, self.device)
        self._dp_vocab_logits = dp_vocab_parallel.check_layers_sharded_over_dp(
            self.model
        )
        # Only compute_selected_logits is padded to the DP-wide row count; a
        # layout that selects the logits rows itself (context parallelism,
        # which TPU_DP_VOCAB_PARALLEL turns off) would bypass the padding.
        assert not (
            self._dp_vocab_logits
            and self.get_pcp_planner().uses_selected_logits_hidden_states
        ), "TPU_DP_VOCAB_PARALLEL does not support selected logits hidden states"
        self._prompt_logprobs_unsupported = self._prompt_logprobs_unsupported_reason()
        if self.is_pooling_model:
            self._resolve_static_pooler()
        self._needs_host_schedule = isinstance(self.model, utils.HostScheduleModel)
        if self.parallel_config.pipeline_parallel_size > 1:
            # A sparse model's layers share one top-k index table, and under a
            # pipeline the layer that writes it and the layers that reuse it
            # can sit on different chips. Hand the table between stages
            # instead.
            self._pp_topk_buffer = _find_topk_indices_buffer(self.model)
            if self._pp_topk_buffer is not None:
                # -1 is "no token": a row of it attends to nothing.
                self._pp_topk_buffer.fill_(-1)
        if envs.TPU_ROPE_CACHE_TRUNCATE:
            self._truncate_rope_caches(self.model)
        if envs.TPU_ROPE_CACHE_ROW_MAJOR:
            runner_utils.relayout_rope_caches(self.model)
        if envs.TPU_MOE_HASH_TABLE_ROW_MAJOR:
            runner_utils.relayout_hash_tables(self.model)
        if envs.TPU_QWEN4_HC_UP_ROW_MAJOR:
            runner_utils.relayout_hc_up_weights(self.model)
        vp_sampling = distributed_sampling.get_vocab_parallel_sampling_config(
            self.vllm_config
        )
        if self._pp_is_last and not self.is_pooling_model:
            if envs.TPU_GREEDY_TOP_TOKENS:
                self._greedy_head_owner = greedy_top_tokens.resolve_head_owner(
                    self.model, self._dp_lockstep_enabled()
                )
            elif vp_sampling in (
                distributed_sampling.VocabParallelSamplingConfig.GREEDY,
                distributed_sampling.VocabParallelSamplingConfig.ALL,
            ):
                self._greedy_head_owner = (
                    distributed_sampling.resolve_greedy_head_owner(
                        self.model, self._dp_lockstep_enabled(), vp_sampling
                    )
                )
            if vp_sampling is distributed_sampling.VocabParallelSamplingConfig.ALL:
                self._distributed_sampling_owner = (
                    distributed_sampling.resolve_head_owner(
                        self.model,
                        self._dp_lockstep_enabled(),
                        speculative=self.speculative_config is not None,
                    )
                )
            if envs.VLLM_TPU_VERIFY_SHARD_TOPK:
                self._shard_head_owner = self._resolve_shard_head_owner()
            if vps_wiring.verify_enabled() and self.speculative_config is not None:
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
                        self._vrng = _l4_samp2.VrngCtl(
                            self.model_config.seed, self.device
                        )
                        _l4agree.register(self, self._vrng)
                    logger.info(
                        "VLLM_TPU_VPS_VERIFY: verify chunks run vocabulary-parallel "
                        "(shard %d at offset %d of %d, TP%d)",
                        self._vps_head.shard_width,
                        self._vps_head.shard_offset,
                        self._vps_head.full_vocab,
                        self._vps_head.tp_size,
                    )
                    if self._vps_verify_fuse:
                        if self._vps_fb_path or self._vrng is not None:
                            logger.info(vps_wiring.VERIFY_FUSE_ENGAGED)
                        else:
                            logger.warning(
                                "VLLM_TPU_HXS_VERIFY_FUSE=1 is inert: it packs the "
                                "fallback verify (VLLM_TPU_VPS_FALLBACK_ROWS > 0 or "
                                "VLLM_TPU_VPS_DRAWS=candidate) and the in-graph RNG "
                                "verify (VLLM_TPU_VPS_INGRAPH_RNG) only"
                            )

        # If using eagle3/mtp or dflash speculative decoding, load the draft model and
        # share the target's embeddings / LM head (if the draft requires it).
        if self._is_async_drafter:
            self._load_async_drafter()
            # A model-owned cache binds and names the draft's own layers.
            if self.model_adapter is not None:
                self.model_adapter.bind_draft(self.drafter)
            # The draft reuses the target's Pallas ops (cached by op name),
            # which were traced against the target's relayouted tables. Its
            # own rope caches and hash tables need the same layout, or the
            # shared op rejects them with RuntimeProgramInputMismatch while
            # precompiling the draft buckets.
            self._relayout_tables(getattr(self.drafter, "draft_model", None))
            if isinstance(self.drafter, DSparkProposer) and (
                self.drafter.use_confidence_head
            ):
                from vllm.distributed import (
                    get_tensor_model_parallel_rank,
                    get_tensor_model_parallel_world_size,
                )

                assert self.speculative_config is not None
                tp_size = get_tensor_model_parallel_world_size()
                self._adaptive_verification = AdaptiveVerificationManager(
                    self.speculative_config.num_speculative_tokens,
                    draft_block_size=self.drafter.block_size,
                    async_scheduling=bool(self.scheduler_config.async_scheduling),
                    calibrate_overhead=tp_size == 1,
                )
                if tp_size > 1:
                    self._tp_rank0_confidence_mask = torch.tensor(
                        1.0 if get_tensor_model_parallel_rank() == 0 else 0.0,
                        dtype=torch.float32,
                        device=self.device,
                    )

        if rope_in_graph_flag.in_graph_enabled(self.vllm_config):
            # After any draft loads, so the sweep also covers the draft model.
            self._patch_rope_in_graph(
                self.model,
                self._async_drafter.draft_model if self._is_async_drafter else None,
            )

        # After the drafter: every placed MoE layer, the drafter's too, must
        # have had its router renumbered with its experts.
        expert_placement.check_routers_permuted()

        # After the drafter, so its MTP layer is armed too.
        if envs.FUSED_MOE_DECODE_KERNEL:
            from vllm_torchtpu.layers.adapter.fused_moe_decode import arm_runner_models

            arm_runner_models(self)

        # After the drafter: an MTP draft re-reads the target checkpoint.
        from vllm_torchtpu.model_loader_patches import evict_loaded_weights_page_cache

        evict_loaded_weights_page_cache()

        # Ensure attention custom ops exist before any compile/inference path,
        self._initialize_pallas_kernels()
        self._megakernel = megakernel_adapter.maybe_create(self)

        if not envs.VLLM_TPU_PADDING_STATE_BEFORE_ARM:
            self._create_token_padding_state()

        # Last: arming needs the drafter's MTP layer and the padding mask.
        if envs.USE_MOE_TP_DECODE_KERNEL:
            from vllm_torchtpu.layers.adapter.moe_tp_decode import arm

            draft = self._async_drafter.draft_model if self._is_async_drafter else None
            arm(self.model, draft)
        self._install_model_all_reduce()
        self._arm_hier_reduce_scatter()
        # Loading builds programs of its own, and which ones differs from run
        # to run. Report them here, so that the next report holds only what a
        # precompile case read.
        self._update_num_xla_graphs("load_model")
        model_hooks(self).on_load(self)

    def _create_token_padding_state(self) -> None:
        """Creates and installs the MoE padded-row state when the target's MoE
        skips padded tokens (TPU_MOE_SKIP_PADDED_TOKENS or MXFP4 experts)."""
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
            max_padded_tokens = self.max_num_tokens
            if isinstance(self.drafter, DFlashProposer):
                # A DFlash draft forward can outgrow the largest target
                # bucket (DFlashProposer._draft_token_paddings); it never
                # exceeds a block per request. The proposer exists from
                # __init__, before its draft model loads.
                max_padded_tokens = max(
                    max_padded_tokens, self.max_num_reqs * self.drafter.block_size
                )
            sequence_parallel = {}
            if self.vllm_config.parallel_config.use_sequence_parallel_moe:
                from vllm.distributed.parallel_state import get_tp_group

                tp_group = get_tp_group()
                sequence_parallel = dict(
                    sequence_parallel_rank=int(tp_group.rank_in_group),
                    sequence_parallel_size=int(tp_group.world_size),
                )
            self._token_padding_state = token_padding.TokenPaddingState.create(
                max_padded_tokens,
                self.device,
                track_valid_tokens=self._bf16_moe_skip_policy.enabled,
                **sequence_parallel,
            )
            token_padding.set_padding_state(self._token_padding_state)

    def _install_model_all_reduce(self) -> None:
        """Off unless the model supplies its own all-reduce
        (`tpu_communicator.SupportsModelAllReduce`). Its setup may run
        collectives, so after the load."""
        from vllm_torchtpu.distributed.tpu_communicator import install_model_all_reduce

        install_model_all_reduce(self.model, self.vllm_config, self.device)

    def _arm_hier_reduce_scatter(self) -> None:
        """Arms TPU_MOE_EP_HIER_RS once, outside Dynamo: it runs collectives."""
        from vllm_torchtpu.distributed.hier_reduce_scatter import (
            prebuild_hier_reduce_scatter,
        )

        spec = self.speculative_config
        prebuild_hier_reduce_scatter(
            draft_model=spec is not None and spec.method != "ngram"
        )

    def load_lora_model(
        self,
        model: torch.nn.Module,
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> torch.nn.Module:
        """Wraps the model's layers for LoRA. load_model calls it when LoRA is
        enabled. It does what vLLM's runner mixin does, but creates
        TPUWorkerLoRAManager, so each adapter swap writes its TPU slot with
        one program."""
        if not supports_lora(model):
            raise ValueError(f"{model.__class__.__name__} does not support LoRA yet.")
        self.lora_manager = TPUWorkerLoRAManager(
            vllm_config, device, model.embedding_modules, self.max_num_tokens
        )
        return self.lora_manager.create_lora_manager(model, vllm_config)

    def lora_slot_write_hbm_bytes(self) -> int:
        """HBM an adapter swap takes while it runs, which the KV cache budget
        must leave free; 0 without LoRA."""
        if self.lora_config is None:
            return 0
        lora_manager = self.lora_manager
        assert isinstance(lora_manager, TPUWorkerLoRAManager)
        return lora_manager.slot_write_hbm_bytes()

    def post_profile_hbm_reserves(self) -> utils.HbmReserves:
        """HBM that profile_run does not see, which the KV cache budget must
        leave free.

        TPUWorker.determine_available_memory and the KV cache manager's
        block-count overrides both subtract it. Without one shared source, a
        reserve added to only one of them would let the other fill that HBM
        with KV blocks.
        """
        return utils.HbmReserves(
            kv_connector=utils.estimate_kv_connector_hbm_reserve(self.vllm_config),
            lora_slot_write=self.lora_slot_write_hbm_bytes(),
            pp_handoff=self.pp_handoff_hbm_reserve_bytes(),
            routed_experts=routed_experts.hbm_reserve_bytes(
                self.vllm_config,
                self.num_tokens_paddings,
                # A max-model-len forward holds the fewest requests.
                max_forwards_per_step=cdiv(
                    self.max_num_reqs, self.num_reqs_max_model_len
                ),
            ),
            megakernel=self.megakernel_hbm_reserve_bytes(),
            draft_step=(
                self.drafter.draft_step_hbm_bytes()
                if isinstance(self.drafter, DFlash2Proposer)
                else 0
            ),
        )

    def megakernel_hbm_reserve_bytes(self) -> int:
        """HBM the megakernel's compiled steps and bind buffers take, which the
        KV cache budget must leave free; 0 without a megakernel."""
        if self._megakernel is None:
            return 0
        return self._megakernel.hbm_reserve_bytes(self)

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
                    # A REPLICATED (tp=1) draft moves to the LOCAL
                    # (non-shard_map) kernel, which is 1-wide; its width is
                    # folded into the threshold below. The local kernel takes
                    # no kv_layout or block_major, so it refuses a
                    # seq-along-lane (HND) or block-major pool when it is
                    # built. Under a tp=1 target the draft is not replicated
                    # relative to the target, and on such a pool it keeps the
                    # target's kernel, which reads the pool as allocated.
                    replicated_draft = False
                    if is_draft:
                        assert self.speculative_config is not None
                        keeps_target_kernel = (
                            self.parallel_config.tensor_parallel_size == 1
                            and (
                                impl._pool_is_seq_along_lane
                                # Unreachable while the block-major pool refuses
                                # speculative decoding; right once it admits it.
                                or impl._bm_kernel
                                # Keep a K+1-wide Eagle/MTP decode tile so
                                # reorder_batch_threshold stays at K+1;
                                # DFlash/DSpark stay on the local kernel.
                                or (
                                    isinstance(self.drafter, Eagle3Proposer)
                                    and impl.decode_query_size > 1
                                )
                            )
                        )
                        replicated_draft = (
                            self.speculative_config.draft_tensor_parallel_size == 1
                            and not keeps_target_kernel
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
        profile_decode_query_lens: Sequence[int] | None = None,
    ) -> float | None:
        """Run the forward at one bucket shape.

        With ``profile_prefix`` the batch is one prefill request of
        ``num_tokens`` tokens behind that many computed tokens (the same
        program: only the metadata values differ), and the forward's wall
        time in ms is returned once its outputs have materialized.

        With ``profile_decode_query_lens`` as well, the profile batch is
        decode-shaped instead: requests of those query lengths, each behind
        ``profile_prefix`` computed tokens, in the step layout's order
        (single tokens, then full verify windows, then the rest). Their sum
        is the real token count; the rest of ``num_tokens`` is padding,
        marked as a serving step marks it.

        With ``through_handoff`` a pipeline stage takes its input from the
        hand-off and passes its output on, as a serving step does; every
        stage must then run the same sequence of forwards.
        """
        # Same fence discipline as a serving chunk: release the previous
        # chunk's host sources, then fence this one's before its forward.
        self._wait_input_staging_fence()
        if self.model_adapter is not None:
            # The adapter owns its dummy-run geometry: it lays out the batch
            # from num_tokens and num_reqs against its own cache, so
            # num_blocks and use_max_model_len (which only size the runner's
            # block tables) are not passed on. Decode-shaped profiles are not
            # supported, and pipeline hand-offs require an adapter that opts in
            # via supports_pipeline_parallel.
            if profile_decode_query_lens is not None:
                raise NotImplementedError(
                    "A model adapter's dummy run does not support "
                    "profile_decode_query_lens"
                )
            if through_handoff:
                if not self.model_adapter.supports_pipeline_parallel:
                    raise NotImplementedError(
                        "A model adapter's dummy run does not support "
                        "through_handoff unless supports_pipeline_parallel is True"
                    )
                return self.model_adapter.dummy_run(
                    num_tokens,
                    num_reqs,
                    profile_prefix,
                    dp_lockstep=dp_lockstep,
                    through_handoff=True,
                )
            return self.model_adapter.dummy_run(
                num_tokens, num_reqs, profile_prefix, dp_lockstep=dp_lockstep
            )
        kv_cache_initialized = self.kv_cache_config is not None
        profiling = profile_prefix is not None
        assert profile_decode_query_lens is None or profiling

        # A profile batch carries random values so every token row routes
        # on its own, as real tokens do; a warmup batch traces shapes only.
        profile_query_lens: list[int] = []
        if profiling:
            input_ids = self._profile_input("ids", (self.max_num_tokens,), torch.int32)[
                :num_tokens
            ].to(self.device)
            if profile_decode_query_lens is not None:
                profile_query_lens = list(profile_decode_query_lens)
                assert sum(profile_query_lens) <= num_tokens, (
                    profile_query_lens,
                    num_tokens,
                )
            else:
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
        if profile_prefix is not None:
            for i, q in enumerate(profile_query_lens):
                seq_lens_cpu[i] = q
            if profile_decode_query_lens is not None:
                seq_lens_cpu[:actual_num_reqs] += profile_prefix
            else:
                seq_lens_cpu[0] += profile_prefix
        seq_lens = seq_lens_cpu.to(self.device)
        # V3: request_distribution = [decode_end, prefill_end, mixed_end].
        # Dummy runs use one scheduled token per active request, so model
        # them as pure decode to match the real single-chip path; a profile
        # run holds mixed requests, as a real prefill chunk does, and a
        # decode-shaped profile run the segments a verify step has.
        if profile_decode_query_lens is not None:
            num_single = sum(q == 1 for q in profile_query_lens)
            num_static = sum(q == self._static_verify_q_len for q in profile_query_lens)
            distribution = [num_single, num_single + num_static, actual_num_reqs]
        elif profiling:
            distribution = [0, 0, actual_num_reqs]
        else:
            distribution = [actual_num_reqs] * 3
        request_distribution = torch.tensor(distribution, dtype=torch.int32).to(
            self.device
        )
        if self.pcp_manager is not None:
            self.pcp_manager.prepare_dummy(
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                max_num_tokens=int(self.num_tokens_paddings[-1]),
            )
            dummy_layout_descriptor = self.pcp_manager.sequence_layout_descriptor
        else:
            assert self.sequence_layout_planner is not None
            dummy_layout_descriptor = self.sequence_layout_planner.prepare_dummy(
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                kv_cache_initialized=kv_cache_initialized,
            ).descriptor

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
            dummy_prefill_ckpt_offsets = (
                self._dummy_prefill_ckpt_offsets(num_reqs)
                if self._prefill_ckpt_units is not None
                else None
            )
            self._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
                num_reqs=num_reqs,
                start_index=0,
                use_max_model_len=use_max_model_len,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                request_distribution=request_distribution,
                position_ids_override=position_ids,
                # Emit an all-zero snapshot on idle dp_lockstep non-profiling
                # ALL-layout ranks for models that read host_schedule; leave
                # None on PARTIAL layouts, warmup, and profiling dummy runs.
                host_schedule=(
                    HostScheduleSnapshot.zeros(num_reqs)
                    if (
                        self._needs_host_schedule
                        and dp_lockstep
                        and not profiling
                        and dummy_layout_descriptor.kind is SequenceLayoutKind.ALL
                    )
                    else None
                ),
                mamba_state_indices=dummy_mamba_state_indices,
                mamba_slot_read_offsets=self.mamba_slot_read_offsets,
                mamba_ckpt_window=self._mamba_ckpt_window,
                mamba_request_distribution=dummy_mamba_request_distribution,
                mamba_prefill_ckpt_offsets=dummy_prefill_ckpt_offsets,
                sequence_layout_descriptor=dummy_layout_descriptor,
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
            pcp_metadata = (
                self.pcp_manager.build_metadata(
                    runner=self,
                    block_table_obj=None,
                    target_num_reqs=num_reqs,
                    target_num_blocks=num_blocks,
                    split_block_tables=block_tables,
                )
                if self.pcp_manager is not None
                else None
            )
            attn_metadata = AttentionMetadata(
                input_positions=position_ids,
                block_tables=block_tables,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                request_distribution=request_distribution,
                pcp_metadata=pcp_metadata,
                sequence_layout_kind=(dummy_layout_descriptor.kind.value),
                sequence_layout_protocol=(dummy_layout_descriptor.protocol),
                sequence_layout_version=(dummy_layout_descriptor.version),
            )

            per_layer_attn_metadata = {
                layer_name: attn_metadata for layer_name in self._attn_layer_names
            }

        padding_state = getattr(self, "_token_padding_state", None)
        if padding_state is not None:
            # Every row of a warmup step is padding; a profile step's real
            # tokens are its requests' query tokens.
            padding_state.update(
                sum(profile_query_lens) if profiling else 0, num_tokens
            )
        self._record_input_staging_fence()
        intermediate_tensors = None
        pp_handoff = _pp_forward_handoff(self)
        if through_handoff:
            assert pp_handoff is not None and not profiling
            intermediate_tensors = pp_handoff.start_forward(num_tokens)
            self._pp_take_topk_indices(intermediate_tensors, num_tokens)
        elif not self._pp_is_first:
            intermediate_tensors = self._pp_intermediate_tensors(
                num_tokens, zeros=not profiling, random=profiling
            )
            self._pp_take_topk_indices(intermediate_tensors, num_tokens)
        # Populate DPMetadata on warmup/profile dummy runs too (dp_lockstep=False)
        # so set_forward_context skips coordinate_batch_across_dp(0) and matches
        # serving's active DP forward context (unconditional num_tokens matches
        # execute_model for dp_size=1 sequence-parallel MoE as well).
        with (
            self.maybe_select_dummy_loras(
                self.lora_config, np.array([num_tokens], dtype=np.int32)
            ),
            set_forward_context(
                per_layer_attn_metadata,
                self.vllm_config,
                num_tokens=num_tokens,
                num_tokens_across_dp=self._dp_num_tokens_across_dp(num_tokens),
            ),
            set_vllm_model_wrapper_context(
                mesh=self.mesh,
                vllm_config=self.vllm_config,
                kv_cache_bundle=self._kv_cache_bundle,
            ),
            # Dummy, precompile and profile forwards always run (and so
            # compile) the stock model, even where the megakernel would serve.
            megakernel_adapter.suppressed(self),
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
                    # The output leaves at the bucket's row count; it is
                    # submitted without waiting, as between serving steps.
                    assert pp_handoff is not None
                    pp_handoff.end_forward(
                        self._pp_outgoing_tensors(out.tensors, num_tokens), num_tokens
                    )
                    synchronize_tensors(None, wait=False)
                    return None
                # A stage before the last produces no logits; nothing
                # consumes its output in a warmup.
                synchronize_tensors(list(out.tensors.values()))
                return (time.perf_counter() - started) * 1000.0 if profiling else None
            if through_handoff:
                assert pp_handoff is not None
                pp_handoff.end_forward(None, num_tokens)
            if dp_lockstep:
                # Idle DP engines must issue the same TP logits collective as
                # busy engines before the next DP synchronization. Reuse the
                # precompiled request-bucket rule so idle logits shapes stay
                # in-grid with _precompile_compute_selected_logits.
                logits_num_reqs = (
                    self._dp_vocab_logits_rows()
                    if self._dp_vocab_logits
                    else self._prompt_logprob_rows_per_call(num_tokens)
                )
                # Build on CPU and transfer via .to(out.device), matching
                # _precompile_compute_selected_logits, so the first idle step
                # does not compile an eager device-side zeros XLA graph.
                _idx = torch.zeros(
                    logits_num_reqs,
                    dtype=torch.int32,
                ).to(out.device)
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

    def pipeline_chunk_limits(self) -> dict[str, Any]:
        """The chunk granularity and the batched attention kernel's
        (pairs, bq, bkv) schedule capacity the pipeline chunk scheduler
        sizes chunks with. Refuses a full step from one request that would
        overrun the kernel's SMEM schedule."""
        from vllm_torchtpu.core.pp_chunks import chunk_pairs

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
        granularity = self._pp_chunk_granularity
        assert granularity is not None
        return {"granularity": int(granularity) * pcp, "schedule": schedule}

    def profile_pipeline_chunks(self) -> dict[str, Any]:
        """Time this stage's forward at the points the pipeline chunk
        scheduler fits its step cost model from. Returns the chunk limits
        (`pipeline_chunk_limits`) and (tokens, prefix, ms) samples."""
        from vllm_torchtpu.core.pp_chunks import profile_points

        limits = self.pipeline_chunk_limits()
        pcp = self.parallel_config.prefill_context_parallel_size
        step = self.scheduler_config.max_num_batched_tokens
        buckets = [b for b in self.num_tokens_paddings if b * pcp <= step]
        points = profile_points(
            buckets, self.max_num_tokens, self.max_model_len, limits["schedule"]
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
        return {**limits, "samples": samples}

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
        """Times one AOT bucket precompile pass and runs it under no_grad.

        Serving runs under no_grad and Dynamo guards on grad mode. A pass that
        traces with grad enabled is traced again at the first request.
        """
        logger.info("Compiling %s with different input shapes.", name)
        start = time.perf_counter()
        with torch.no_grad():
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
        # recompiled on its first served step.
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
            # and compiled on first use while serving.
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
        """`_verify_candidates_compiled` at one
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
        out, _ = _verify_candidates_compiled(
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
        if not self.get_pcp_planner().uses_selected_logits_hidden_states:
            return
        with self._precompile_timed("compute_top_tokens_from_hidden_states"):
            for num_reqs in self.num_reqs_paddings:
                dummy_hidden = torch.zeros(
                    (num_reqs, hsize),
                    dtype=self._hidden_states_dtype,
                ).to(self.device)
                out = self.compute_top_tokens_from_hidden_states(dummy_hidden)
                synchronize_tensors(out)

    def _precompile_compute_local_logits(self) -> None:
        """Precompile vocab-shard local-logits programs for VPS verify."""
        if getattr(self, "_vps_head", None) is None:
            return
        hsize = self.model_config.get_hidden_size()
        with self._precompile_timed("compute_selected_local_logits"):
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
            if self.speculative_config is not None:
                warmed = set(self.num_reqs_paddings)
                for length in self._verify_logits_paddings():
                    if length in warmed:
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
        if not self.get_pcp_planner().uses_selected_logits_hidden_states:
            return
        with self._precompile_timed("compute_local_logits_from_hidden_states"):
            for num_reqs in self.num_reqs_paddings:
                dummy_hidden = torch.zeros(
                    (num_reqs, hsize),
                    dtype=self._hidden_states_dtype,
                ).to(self.device)
                out = self.compute_local_logits_from_hidden_states(dummy_hidden)
                synchronize_tensors(out)

    def _precompile_distributed_sampling(self) -> None:
        if self._distributed_sampling_owner is None:
            return
        hsize = self.model_config.get_hidden_size()
        if not self.get_pcp_planner().uses_selected_logits_hidden_states:
            with self._precompile_timed("select_sample_hidden_states"):
                for num_tokens in self.num_tokens_paddings:
                    dummy_hidden = torch.zeros(
                        (num_tokens, hsize),
                        dtype=self._hidden_states_dtype,
                        device=self.device,
                    )
                    for num_reqs in self.num_reqs_paddings:
                        indices = torch.zeros(
                            num_reqs, dtype=torch.int32, device=self.device
                        )
                        out = self.select_sample_hidden_states(dummy_hidden, indices)
                        synchronize_tensors(out)
                        if num_reqs >= min(num_tokens, self.max_num_reqs):
                            break
        tp_size, shard_vocab = distributed_sampling.head_tp_and_shard_vocab(
            self._distributed_sampling_owner
        )
        mode = distributed_sampling_ops.DistributedSamplingMode
        topk_topp_width = distributed_sampling_ops.rng_width(
            mode.TOPK_TOPP, tp_size, shard_vocab
        )
        pure_temp_width = distributed_sampling_ops.rng_width(
            mode.PURE_TEMP, tp_size, shard_vocab
        )
        # Iterate unrotated: distributed sampling graphs contain TP all-gathers,
        # so every TP rank must warm buckets in identical order.
        with self._precompile_timed("distributed_sampling"):
            for num_reqs in self.num_reqs_paddings:
                dummy_hidden = torch.zeros(
                    (num_reqs, hsize),
                    dtype=self._hidden_states_dtype,
                    device=self.device,
                )
                dummy_temperatures = torch.ones(
                    (num_reqs, 1),
                    dtype=torch.float32,
                    device=self.device,
                )
                dummy_top_k = torch.full(
                    (num_reqs, 1), 64, dtype=torch.int32, device=self.device
                )
                dummy_top_p = torch.full(
                    (num_reqs, 1),
                    0.95,
                    dtype=torch.float32,
                    device=self.device,
                )
                topk_topp_u = torch.rand(
                    (num_reqs, topk_topp_width),
                    dtype=torch.float32,
                    device=self.device,
                )
                out_topk = self.sample_distributed_topk_topp(
                    dummy_hidden,
                    dummy_temperatures,
                    dummy_top_k,
                    dummy_top_p,
                    topk_topp_u,
                )
                synchronize_tensors(out_topk)
                pure_temp_u = torch.rand(
                    (num_reqs, pure_temp_width),
                    dtype=torch.float32,
                    device=self.device,
                )
                out_pure = self.sample_distributed_pure_temp(
                    dummy_hidden, dummy_temperatures, pure_temp_u
                )
                synchronize_tensors(out_pure)
                out_mix = self.select_mixed_distributed_tokens(
                    dummy_top_k, out_topk, out_pure
                )
                synchronize_tensors(out_mix)
                logger.info("  -- num_seqs: %d", num_reqs)

    def _precompile_structured_decoding(self) -> None:
        with self._precompile_timed("structured_decoding"):
            arange = self.structured_decoding_manager.structured_decode_arange
            for num_reqs in _rotate_precompile_sweep(
                self.num_reqs_paddings, "structured_decoding"
            ):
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
            for num_tokens in self._verify_logits_paddings():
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

    def _verify_logits_paddings(self) -> list[int]:
        """Row counts a verify chunk's logits and its target rows are padded
        to; empty when no step verifies drafts. Prefill-only MTP skips
        _precompile_rejection_sampler(), so it has none either."""
        if self.speculative_config is None or self._mtp_prefill_only:
            return []
        max_target_rows = (
            self.structured_decoding_manager.target_grammar_bitmask_cpu.shape[0]
        )
        return [n for n in self.num_tokens_paddings if n <= max_target_rows]

    def _precompile_thinking_budget(self) -> None:
        if self._thinking_budget is None or not self._thinking_budget.enabled:
            return
        max_draft_tokens = (
            self.speculative_config.num_speculative_tokens
            if self.speculative_config is not None and not self._mtp_prefill_only
            else 0
        )
        verify_logits_paddings = self._verify_logits_paddings()
        with self._precompile_timed("thinking_budget"):
            self._thinking_budget.precompile(
                num_reqs_paddings=_rotate_precompile_sweep(
                    self.num_reqs_paddings, "thinking_budget"
                ),
                verify_logits_paddings=_rotate_precompile_sweep(
                    verify_logits_paddings, "thinking_budget_verify_logits"
                ),
                max_draft_tokens=max_draft_tokens,
                dummy_logits_fn=self._dummy_logits,
                precompile_top_tokens=self._greedy_head_owner is not None,
            )

    def _precompile_trace_replay(self) -> None:
        if self._trace_replay is None:
            return
        with self._precompile_timed("trace_replay"):
            self._trace_replay.precompile(
                num_reqs_paddings=_rotate_precompile_sweep(
                    self.num_reqs_paddings, "trace_replay"
                ),
                dummy_logits_fn=self._dummy_logits,
                precompile_top_tokens=self._greedy_head_owner is not None,
            )

    def _precompile_min_tokens_mask(self) -> None:
        with self._precompile_timed("min_tokens_mask"):
            row_counts = set(self.num_reqs_paddings)
            row_counts.update(self._verify_logits_paddings())
            for num_rows in sorted(row_counts):
                logits = self._dummy_logits(num_rows)
                out = min_tokens_mask.restore_all_masked_rows(
                    logits,
                    min_tokens_mask.mask_stop_tokens(
                        logits,
                        torch.full(
                            (num_rows, min_tokens_mask.STOP_IDS_WIDTH),
                            -1,
                            dtype=torch.int32,
                        ).to(self.device),
                    ),
                    torch.zeros((num_rows,), dtype=torch.bool).to(self.device),
                )
                synchronize_tensors(out)
                logger.info("  -- num_rows: %d", num_rows)

    def _precompile_repetition_penalty(self) -> None:
        if not self._repetition_penalty.supported:
            return
        with self._precompile_timed("repetition_penalty"):
            for num_rows in _rotate_precompile_sweep(
                self.num_reqs_paddings, "repetition_penalty"
            ):
                out = self._repetition_penalty.warmup(self._dummy_logits(num_rows))
                synchronize_tensors(out)
                logger.info("  -- num_rows: %d", num_rows)

    def _precompile_sample_from_logits(self) -> None:
        with self._precompile_timed("sample_from_logits"):
            for num_reqs in _rotate_precompile_sweep(
                self.num_reqs_paddings, "sample_from_logits"
            ):
                dummy_logits = self._dummy_logits(num_reqs)
                dummy_temperatures = torch.ones(
                    (num_reqs, 1), dtype=self._hidden_states_dtype
                ).to(self.device)
                dummy_u = torch.rand_like(dummy_logits, dtype=torch.float32)
                # Seeded sampling: warm up the seeded-row overlay of `u`.
                _seedfix.warm_rows(self, num_reqs, dummy_logits.shape[-1])
                dummy_top_k = torch.zeros((num_reqs, 1), dtype=torch.int32).to(
                    self.device
                )
                dummy_top_p = torch.ones((num_reqs, 1), dtype=torch.float32).to(
                    self.device
                )
                # (all_greedy, topk_candidates, apply_topk_topp): each graph the
                # random path picks from (random_sampler_variants; per step,
                # _sampler_topk_candidates and _sampler_applies_topk_topp
                # choose), then the all-greedy one (_greedy_sample).
                variants = [
                    (False, *variant)
                    for variant in random_sampler_variants(
                        self._topk_candidate_blocks()
                    )
                ]
                variants.append((True, 0, True))
                for all_greedy, topk_candidates, apply_topk_topp in variants:
                    out = self.sample_from_logits_func(
                        dummy_logits,
                        dummy_temperatures,
                        dummy_u,
                        dummy_top_k,
                        dummy_top_p,
                        all_greedy=all_greedy,
                        topk_candidates=topk_candidates,
                        apply_topk_topp=apply_topk_topp,
                    )
                    synchronize_tensors(out)
                logger.info("  -- num_seqs: %d", num_reqs)

    def _precompile_gather_logprobs(self) -> None:
        widths = token_id_logprobs.static_widths(self.model_config.max_logprobs)
        with self._precompile_timed("gather_logprobs"):
            for num_reqs in _rotate_precompile_sweep(
                self.num_reqs_paddings, "gather_logprobs"
            ):
                dummy_logits = self._dummy_logits(num_reqs)
                dummy_tokens = torch.zeros((num_reqs, 1), dtype=torch.int64).to(
                    self.device
                )
                out = self.gather_logprobs(dummy_logits, dummy_tokens)
                synchronize_tensors(out.logprobs)
                token_id_logprobs.precompile_for_rows(
                    self,
                    dummy_logits,
                    dummy_tokens,
                    widths,
                    sync_fn=synchronize_tensors,
                )
                logger.info("  -- num_seqs: %d", num_reqs)

    def _stage_seq_lens_positions(
        self, seq_lens_cpu: torch.Tensor, positions_cpu: torch.Tensor
    ) -> torch.Tensor:
        """This step's host seq_lens then positions in one pinned staging
        buffer, uploaded as one transfer. Like `seq_lens_cpu` and
        `positions_cpu`, the buffer persists across steps."""
        staging = self.__dict__.get("_seq_lens_positions_cpu")
        if staging is None:
            # Lazily: runners built without __init__ (tests) have none yet.
            staging = torch.zeros(
                self.max_num_tokens + self.positions_cpu.shape[0],
                dtype=torch.int32,
                pin_memory=PIN_MEMORY,
            )
            self._seq_lens_positions_cpu = staging
        num_seq = seq_lens_cpu.shape[0]
        staged = staging[: num_seq + positions_cpu.shape[0]]
        staged[:num_seq].copy_(seq_lens_cpu)
        staged[num_seq:].copy_(positions_cpu)
        return staged.to(self.device, non_blocking=True)

    def _park_async_spec_source(
        self, next_tokens: torch.Tensor, num_rejected: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The async-spec source and rejected counts a step parks for the
        next step, at one fixed length however many chunks and rows it had.

        The torch.compiled `_substitute_placeholder_token` and
        `compiled_subtract_num_rejected_tokens` of the next step then see one shape
        instead of recompiling per real num_reqs. Both are append-padded:
        the substitution only reads [position*stride .. +n_sched-1] for real
        requests (positions < num_reqs), and the subtract reads the counts by
        request position, so the tail is never indexed and real positions
        are unchanged. The source is padded to `_async_spec_source_rows`
        windows of stride 1+K, the counts to `_async_spec_source_rows`.
        """
        assert self.speculative_config is not None
        rows = self._async_spec_source_rows()
        bound = rows * (1 + self.speculative_config.num_speculative_tokens)
        if next_tokens.shape[0] < bound:
            next_tokens = torch.nn.functional.pad(
                next_tokens, (0, bound - next_tokens.shape[0])
            )
        elif next_tokens._base is not None:
            # A full single chunk parks the flattened view of its source; the
            # precompile warms a plain tensor, and a view input compiles
            # another program per bucket. clone() may alias the view's base
            # buffer on torch_tpu; fresh_buffer forces a buffer of its own.
            next_tokens = fresh_buffer(next_tokens)
        if num_rejected.shape[0] < rows:
            num_rejected = torch.nn.functional.pad(
                num_rejected, (0, rows - num_rejected.shape[0])
            )
        return next_tokens, num_rejected

    def _chunk_request_capacities(self) -> list[int]:
        """Requests one target chunk holds: max-model-len chunks and, if
        configured, most-model-len chunks."""
        capacities = [self.num_reqs_max_model_len]
        if self.most_model_len is not None:
            assert self.num_reqs_most_model_len is not None
            capacities.append(self.num_reqs_most_model_len)
        return sorted(set(capacities))

    def _async_spec_source_rows(self) -> int:
        """Request rows the async-spec step parks for the next step (the
        substitution source and the rejected counts), one fixed count.

        Each chunk contributes its padded request count, so a step split into
        several chunks can park more than max_num_reqs rows. Bounded by the
        most chunks a step holds times the largest chunk pad."""
        max_seqs = int(self.scheduler_config.max_num_seqs)
        capacities = self._chunk_request_capacities()
        num_chunks = cdiv(max_seqs, min(capacities))
        chunk_pad = max(
            _get_padded_num_reqs_with_upper_limit(c, self.max_num_reqs)
            for c in capacities
        )
        return max(self.max_num_reqs, num_chunks * chunk_pad)

    def _async_spec_glue_shapes(
        self,
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Static shapes of the async-spec glue around the verify forward:
        `(num_tokens, chunk_reqs)` for `compiled_subtract_num_rejected_tokens`
        and `(num_tokens, padded_logits_length)` for
        `compiled_extract_draft_token_ids`.

        A step's token bucket and its request side vary independently (a
        prefill chunk of any length rides along with any number of verify
        requests), so this is the full product, restricted to logits
        lengths that fit the token bucket, out of the verify logits lengths
        (`_verify_logits_paddings`). A verify step has at least two logits
        rows (one draft and its bonus), so a logits length of 1 is never
        warmed: the extract would read past it."""
        assert self.speculative_config is not None
        pads = list(self.num_tokens_paddings)
        capacities = self._chunk_request_capacities()
        subtract = [(t, c) for t in pads for c in capacities]
        extract = [
            (t, length)
            for t in pads
            for length in self._verify_logits_paddings()
            if 2 <= length <= t
        ]
        return subtract, extract

    @torch.no_grad()
    def _precompile_async_spec_glue(self) -> None:
        """Warm `compiled_subtract_num_rejected_tokens` and
        `compiled_extract_draft_token_ids` at every shape in
        `_async_spec_glue_shapes`. Neither holds a collective, so both sweeps
        rotate per local rank (`_rotate_precompile_sweep`).

        Both read the step's token axis next to a request-side shape. The
        real spec-decode warmup only pairs large token buckets with a single
        request, so a step that brings a long prefill chunk next to a batch
        of verify requests would compile them mid-serving, and each such
        compile allocates HBM scratch next to a full KV cache."""
        if not (self.scheduler_config.async_scheduling and self._is_async_drafter):
            return
        subtract, extract = self._async_spec_glue_shapes()
        rows = self._async_spec_source_rows()
        device = self.device

        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, dtype=torch.int32).to(device)

        with self._precompile_timed("async spec glue"):
            num_rejected = zeros(rows)
            for num_tokens, chunk_reqs in _rotate_precompile_sweep(
                subtract, "async_spec_subtract"
            ):
                if self.uses_mrope:
                    out = compiled_subtract_num_rejected_tokens(
                        zeros(chunk_reqs),
                        zeros(3, num_tokens),
                        num_rejected,
                        zeros(chunk_reqs),
                        zeros(num_tokens),
                    )
                else:
                    # The packed form serving runs (`_stage_seq_lens_positions`).
                    out = compiled_subtract_rejected_packed(
                        zeros(chunk_reqs + num_tokens),
                        chunk_reqs,
                        num_rejected,
                        zeros(chunk_reqs),
                        zeros(num_tokens),
                    )
                synchronize_tensors(list(out))
            for num_tokens, logits_len in _rotate_precompile_sweep(
                extract, "async_spec_extract"
            ):
                out = compiled_extract_draft_token_ids(
                    zeros(num_tokens), zeros(logits_len), zeros(logits_len)
                )
                synchronize_tensors(out)
            logger.info(
                "  -- subtract shapes: %d, extract shapes: %d",
                len(subtract),
                len(extract),
            )

    def _precompile_glue_subtract(self) -> None:
        """Warm the GLUE_FOLD subtract at every operand shape it can receive."""
        if not (
            envs.VLLM_TPU_GLUE_FOLD
            and self.scheduler_config.async_scheduling
            and self.speculative_config is not None
        ):
            return
        with self._precompile_timed("glue_fold subtract"):
            calls = glue_fold.glue_subtract_warm(self)
        logger.info("glue_fold subtract: %d operand shapes", calls)

    def _precompile_spec_logprobs(self) -> None:
        """Warm the logprobs graphs of a spec-decode verify step.

        A verify step with logprobs runs `spec_logprob_row_tokens` at every
        (padded_logits_length, padded_num_reqs) bucket the rejection sampler
        sees, then `gather_logprobs` (and the `logprob_token_ids` variants) over
        padded_logits_length rows, which `_precompile_gather_logprobs`
        (num_reqs buckets) does not cover.
        """
        assert self.speculative_config is not None
        k = self.speculative_config.num_speculative_tokens
        widths = token_id_logprobs.static_widths(self.model_config.max_logprobs)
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
                dummy_logits = self._dummy_logits(num_tokens)
                out = self.gather_logprobs(dummy_logits, row_tokens)
                synchronize_tensors(out.logprobs)
                token_id_logprobs.precompile_for_rows(
                    self,
                    dummy_logits,
                    row_tokens,
                    widths,
                    sync_fn=synchronize_tensors,
                )

    def _substitute_source_rows(self) -> list[int]:
        """Row counts of the [rows, 1] stride-1 sources the substitution is
        warmed for: the num_reqs buckets one chunk parks, plus the most rows
        several chunks concatenated can park (`_async_spec_source_rows`)."""
        return sorted({*self.num_reqs_paddings, self._async_spec_source_rows()})

    def _pad_substitute_source(self, next_tokens: torch.Tensor) -> torch.Tensor:
        """A [rows, 1] source padded with zero rows to the next warmed row
        count. The substitution never reads past the real rows; a source
        already warmed, larger than every warmed count, or not [rows, 1], is
        unchanged."""
        if next_tokens.dim() != 2:
            return next_tokens
        rows = next_tokens.shape[0]
        target = next((n for n in self._substitute_source_rows() if n >= rows), rows)
        return fit_rows(next_tokens, target)

    def _precompile_substitute_placeholder_token(self) -> None:
        if not self.scheduler_config.async_scheduling:
            return
        # next_tokens sources the runtime produces: [rows, 1] stride-1 sources
        # from non-spec sampling (kept 2D to avoid an eager view program; a
        # multi-chunk one is padded to one of these rows,
        # `_pad_substitute_source`), plus the bounded 1D stride-(1+K) span an
        # async drafter parks (`_async_spec_source_rows()` * (1+K); see
        # `_park_async_spec_source`), so the substitute doesn't
        # recompile per real num_reqs. The span carries the drafter's token
        # dtype (int32 for eagle3 drafts), so it is warmed as int32 and int64.
        next_sources: list[tuple[tuple[int, ...], torch.dtype]] = [
            (
                (rows,) if envs.VLLM_TPU_WARMED_SUBSTITUTE_SOURCE else (rows, 1),
                torch.int64,
            )
            for rows in self._substitute_source_rows()
        ]
        if self._is_async_drafter:
            assert self.speculative_config is not None
            span = self._async_spec_source_rows() * (
                1 + self.speculative_config.num_speculative_tokens
            )
            next_sources += [((span,), torch.int64), ((span,), torch.int32)]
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
                for shape, dtype in next_sources:
                    next_tokens = torch.zeros(shape, dtype=dtype).to(self.device)
                    out = _substitute_placeholder_token(
                        input_ids,
                        cur_input_indices,
                        pre_next_tokens_indices,
                        next_tokens,
                    )
                    synchronize_tensors(out)
                    logger.info(
                        "  -- num_tokens: %d, next_len: %d", num_tokens, shape[0]
                    )

    def _precompile_rejection_sampler(self) -> None:
        """Warm the spec-decode verify path so it doesn't recompile at runtime.

        The rejection sampler is compiled with ``tpu_compile``
        (``dynamic=False``) -> a fresh graph per input shape, and the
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
        max_reqs = self.max_num_reqs
        cap = int(envs.VLLM_TPU_SPEC_VERIFY_PRECOMPILE_MAX_SEQS or 0)
        if cap > 0:
            if cap < max_reqs:
                logger.warning(
                    "VLLM_TPU_SPEC_VERIFY_PRECOMPILE_MAX_SEQS=%d < max_num_reqs=%d; "
                    "verify buckets above %d will compile lazily if served.",
                    cap,
                    max_reqs,
                    cap,
                )
            max_reqs = min(max_reqs, cap)
        req_bucket = next(
            (b for b in self.num_reqs_paddings if b >= max_reqs),
            self.num_reqs_paddings[-1],
        )
        vps_on = getattr(self, "_vps_head", None) is not None
        served_only = bool(envs.VLLM_TPU_SPEC_VERIFY_PRECOMPILE_SERVED_ONLY)
        if served_only and not vps_on:
            logger.warning(
                "VLLM_TPU_SPEC_VERIFY_PRECOMPILE_SERVED_ONLY requires a VPS "
                "head; warming every verify program"
            )
            served_only = False
        if served_only:
            logger.info(
                "SPEC_VERIFY_PRECOMPILE_SERVED_ONLY: warming VPS verify at its "
                "served fallback width only"
            )
        # The verify chunk samples at most max_reqs*(K+1) positions; bound the
        # padded_logits_length sweep to the bucket that covers the batch.
        max_logits_len = _get_padded_token_len(
            self.num_tokens_paddings,
            min(max_reqs * (k + 1), self.num_tokens_paddings[-1]),
        )
        # The (padded_logits_length, padded_num_reqs) shapes, in the order
        # the runtime buckets follow.
        pairs = []
        for num_tokens in self.num_tokens_paddings:
            if num_tokens > max_logits_len:
                break
            for num_reqs in self.num_reqs_paddings:
                if num_reqs > req_bucket:
                    break
                if not self._spec_verify_bucket_reachable(num_tokens, num_reqs):
                    continue
                pairs.append((num_tokens, num_reqs))
                if num_reqs >= min(num_tokens, self.max_num_reqs):
                    break
        # VPS programs issue TP all-gathers, so every TP rank must warm buckets
        # in identical order.
        if not vps_on:
            pairs = _rotate_precompile_sweep(pairs, "rejection_sampler")
        seed_fb_rows = (
            vps_wiring.fallback_variants(self._vps_fb_max)
            if vps_on and _seedfix.enabled() and self._vps_cand_draws
            else ()
        )
        with self._precompile_timed("rejection_sampler"):
            # padded_logits_length-shaped inputs, rebuilt when the length
            # changes; dtypes mirror get_spec_decode_metadata so the graph is
            # byte-identical.
            token_inputs: tuple[torch.Tensor, ...] = ()
            for num_tokens, num_reqs in pairs:
                if not token_inputs or token_inputs[0].shape[0] != num_tokens:
                    token_inputs = (
                        torch.zeros(
                            (num_tokens, self.vocab_size),
                            dtype=self._hidden_states_dtype,
                        ).to(self.device),
                        torch.zeros(num_tokens, dtype=torch.int32).to(self.device),
                        torch.zeros(num_tokens, dtype=torch.int32).to(self.device),
                        torch.zeros(num_tokens, dtype=torch.int64).to(self.device),
                        torch.zeros(num_tokens, dtype=torch.int32).to(self.device),
                    )
                (
                    dummy_logits,
                    draft_token_ids,
                    target_logits_indices,
                    segment_ids,
                    group_indices,
                ) = token_inputs
                # Seeded sampling: warm up the overlay's eager programs at
                # this bucket (no-op with VLLM_TPU_SEEDED_SAMPLING off).
                _seedfix.warm_bucket(self, num_tokens, num_reqs, seed_fb_rows)
                # padded_num_reqs-shaped inputs.
                draft_lengths = torch.zeros(num_reqs, dtype=torch.int32).to(self.device)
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
                    # Each graph the random path picks from, as in
                    # _precompile_sample_from_logits.
                    for topk_candidates, apply_topk_topp in random_sampler_variants(
                        self._topk_candidate_blocks()
                    ):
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
                            topk_candidates=topk_candidates,
                            apply_topk_topp=apply_topk_topp,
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
            full_draft = (
                self._spec_verify_full_draft_pairs(
                    max_reqs, req_bucket, max_logits_len, served_only, vps_on
                )
                if envs.VLLM_TPU_SPEC_VERIFY_PRECOMPILE_FULL_DRAFT_MAX_SEQS
                else ()
            )
            for num_tokens, num_reqs in full_draft:
                _seedfix.warm_bucket(self, num_tokens, num_reqs, seed_fb_rows)
                self._precompile_vps_verify(
                    torch.zeros(
                        (num_tokens, self.vocab_size),
                        dtype=self._hidden_states_dtype,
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
                    "  -- full-draft VPS verify: padded_logits_length: %d, "
                    "num_seqs: %d",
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
        """Compute additional full-draft ``(num_tokens, num_reqs)`` pairs in
        ``(max_reqs, VLLM_TPU_SPEC_VERIFY_PRECOMPILE_FULL_DRAFT_MAX_SEQS]``."""
        n_max = min(
            int(envs.VLLM_TPU_SPEC_VERIFY_PRECOMPILE_FULL_DRAFT_MAX_SEQS or 0),
            self.max_num_reqs,
        )
        if n_max <= max_reqs:
            return []
        if not (served_only and vps_on):
            logger.warning(
                "VLLM_TPU_SPEC_VERIFY_PRECOMPILE_FULL_DRAFT_MAX_SEQS requires "
                "VLLM_TPU_SPEC_VERIFY_PRECOMPILE_SERVED_ONLY and a VPS head; "
                "ignored"
            )
            return []
        assert self.speculative_config is not None
        k = self.speculative_config.num_speculative_tokens
        pairs: set[tuple[int, int]] = set()
        for n in range(max_reqs + 1, n_max + 1):
            num_tokens = _get_padded_token_len(
                self.num_tokens_paddings,
                min(n * (k + 1), self.num_tokens_paddings[-1]),
            )
            num_reqs = _get_padded_num_reqs_with_upper_limit(n, self.max_num_reqs)
            if num_tokens <= max_logits_len and num_reqs <= req_bucket:
                continue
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
        fold = (
            self._vps_ro_fold_warmup_args()
            if getattr(self, "_vps_ro_fold", False)
            else []
        )
        if not self._vps_fb_path:
            if not fold:
                synchronize_tensors(
                    _vps_verify_compiled(
                        local,
                        vh.shard_offset,
                        *args,
                        self._vps_topk_keys,
                        self._vps_topk_cutoff,
                    )
                )
            for ro in fold:
                out, ro_idx, ro_vals = _vps_verify_compiled(
                    local,
                    vh.shard_offset,
                    *args,
                    self._vps_topk_keys,
                    self._vps_topk_cutoff,
                    *ro,
                )
                synchronize_tensors(out)
                self._warm_folded_scatter(ro_idx, ro_vals)
            if envs.VLLM_TPU_VPS_WARM_DRAWS:
                self._warm_vps_draws(
                    num_reqs, draft_token_ids, target_logits_indices, width, ()
                )
            if getattr(self, "_vrng", None) is not None:
                for ro in fold or [None]:
                    self._precompile_vps_vrng(local, args, num_reqs, 0, ro)
            return
        n_active = torch.tensor([num_reqs], dtype=torch.int32).to(self.device)
        variants = vps_wiring.fallback_variants(self._vps_fb_max)
        if served_only:
            served = vps_wiring.fallback_slots(0, self._vps_fb_max)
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
                    self._vps_topk_keys,
                    self._vps_topk_cutoff,
                    self._vps_verify_fuse,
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
                    self._vps_topk_keys,
                    self._vps_topk_cutoff,
                    self._vps_verify_fuse,
                )
                synchronize_tensors(out)
                synchronize_tensors(stats)
            if envs.VLLM_TPU_VPS_WARM_DRAWS:
                self._warm_vps_draws(
                    num_reqs,
                    draft_token_ids,
                    target_logits_indices,
                    width,
                    ((rows, vh.full_vocab),)
                    if self._vps_cand_draws and rows > 0
                    else (),
                )
            if getattr(self, "_vrng", None) is not None:
                for ro in fold or [None]:
                    self._precompile_vps_vrng(local, args, num_reqs, rows, ro)

    def _precompile_vps_vrng(
        self,
        local: torch.Tensor,
        args: tuple[Any, ...],
        num_reqs: int,
        rows: int,
        ro: tuple[Any, ...] | None,
    ) -> None:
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
            self._vps_topk_keys,
            self._vps_topk_cutoff,
            self._vps_verify_fuse,
            *(ro or ()),
        )
        synchronize_tensors(res)
        extra = () if ro is None else _vfy_one.key(ro[0], ro[2])
        vrng.warm_key(
            vrng.key(
                local,
                num_reqs,
                args[1].shape[0],
                tuple(args[8].shape),
                self._vps_fb_path,
                rows,
                extra,
            )
        )

    def _warm_vps_draws(
        self,
        num_reqs: int,
        draft_token_ids: torch.Tensor,
        target_logits_indices: torch.Tensor,
        width: int,
        fb_shapes: tuple[tuple[int, ...], ...],
    ) -> None:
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
                torch.rand(
                    shape, dtype=torch.float32, device=self.device, generator=gen
                )
                for shape in shapes
            ]
            synchronize_tensors(draws)

    def _read_offset_fold_geometry(self) -> tuple[int, list[int]]:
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

    def _vps_ro_fold_warmup_args(self) -> list[tuple[Any, ...]]:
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
                (
                    groups,
                    self._num_reqs_tensor(1),
                    self.mamba_slot_read_offsets.dtype,
                )
            )
            self._vps_ro_warmed.add((num_groups, width))
        return out

    def _warm_folded_scatter(
        self, indices: torch.Tensor, offsets: torch.Tensor
    ) -> None:
        assert self.mamba_slot_read_offsets is not None
        self.mamba_slot_read_offsets.index_put_((indices,), torch.zeros_like(offsets))
        synchronize_tensors(self.mamba_slot_read_offsets)

    def _vfy_precompile(self) -> None:
        vfy = self.__dict__.get("_vfy")
        if vfy is None or vfy.static(self):
            return
        from vllm_torchtpu.layers.adapter.sample import vp_sampler

        vh = self._vps_head
        assert vh is not None and self.rejection_sampler is not None
        assert self.speculative_config is not None
        assert self.mamba_slot_read_offsets is not None
        k = self.speculative_config.num_speculative_tokens
        hsize = self.model_config.get_hidden_size()
        hdt = self._hidden_states_dtype
        dev = self.device
        probe = self.compute_selected_local_logits(
            torch.zeros((self.num_tokens_paddings[0], hsize), dtype=hdt).to(dev),
            torch.zeros(self.num_reqs_paddings[0], dtype=torch.int32).to(dev),
        )
        vfy.logits_dtype = probe.dtype
        vfy.acc_zero = torch.zeros(3, dtype=torch.int64).to(dev)
        width = vh.tp_size * vp_sampler.VP_KC if self._vps_cand_draws else vh.full_vocab
        variants = vps_wiring.fallback_variants(self._vps_fb_max)
        if envs.VLLM_TPU_SPEC_VERIFY_PRECOMPILE_SERVED_ONLY:
            served = vps_wiring.fallback_slots(0, self._vps_fb_max)
            variants = [v for v in variants if v == served]
        num_groups, ro_widths = self._read_offset_fold_geometry()
        if num_groups == 0:
            return
        seed_on = vfy.seed_on(self)
        drafter = self._async_drafter if seed_on else None
        buf_dtype = self.mamba_slot_read_offsets.dtype
        rss0 = _vfy_rss_bytes()
        rates = self.rejection_sampler.synthetic_conditional_rates
        vrng = getattr(self, "_vrng", None)
        vrng_counter = (
            torch.zeros((), dtype=torch.int32).to(dev) if vrng is not None else None
        )
        vrng_programs = 0
        n_max = self.max_num_reqs
        cap = int(envs.VLLM_TPU_SPEC_VERIFY_PRECOMPILE_MAX_SEQS or 0)
        if cap > 0:
            n_max = min(
                n_max,
                max(
                    cap,
                    int(envs.VLLM_TPU_SPEC_VERIFY_PRECOMPILE_FULL_DRAFT_MAX_SEQS or 0),
                ),
            )
        warm_alias = bool(envs.VLLM_TPU_VFY_WARM_ALIAS)
        alias_counts = [0, 0]
        with self._precompile_timed("VFY-ONE verify programs"):
            for n in range(1, n_max + 1):
                t_pad = _get_padded_token_len(
                    self.num_tokens_paddings,
                    min(n * (k + 1), self.num_tokens_paddings[-1]),
                )
                b_pad = _get_padded_num_reqs_with_upper_limit(n, self.max_num_reqs)
                hidden = torch.zeros((t_pad, hsize), dtype=hdt).to(dev)
                idx = torch.zeros(t_pad, dtype=torch.int32).to(dev)
                args = (
                    torch.zeros(b_pad, dtype=torch.int32).to(dev),
                    torch.zeros(t_pad, dtype=torch.int32).to(dev),
                    torch.ones((b_pad, 1), dtype=vfy.logits_dtype).to(dev),
                    torch.zeros((b_pad, 1), dtype=torch.int32).to(dev),
                    torch.ones((b_pad, 1), dtype=torch.float32).to(dev),
                    torch.zeros((b_pad, width), dtype=torch.float32).to(dev),
                    torch.zeros(t_pad, dtype=torch.float32).to(dev),
                    torch.zeros((t_pad, width), dtype=torch.float32).to(dev),
                    torch.zeros(t_pad, dtype=torch.int32).to(dev),
                    torch.zeros(b_pad, dtype=torch.int32).to(dev),
                    torch.zeros(t_pad, dtype=torch.int64).to(dev),
                    torch.zeros(t_pad, dtype=torch.int32).to(dev),
                    rates,
                    k,
                    self.rejection_sampler.synthetic_mode,
                )
                n_active = torch.tensor([n], dtype=torch.int32).to(dev)
                for rows in variants:
                    fb_u = None
                    if self._vps_cand_draws and rows > 0:
                        fb_u = torch.zeros(
                            (rows, vh.full_vocab), dtype=torch.float32
                        ).to(dev)
                    for ro_w in ro_widths:
                        if n > ro_w:
                            continue
                        groups = [
                            torch.zeros(ro_w, dtype=torch.int32).to(dev)
                            for _ in range(num_groups)
                        ]
                        call: tuple[Any, ...] = (
                            vh,
                            hidden,
                            idx,
                            *args,
                            n_active,
                            rows,
                            self._vps_cand_draws,
                            fb_u,
                            self._vps_topk_keys,
                            self._vps_topk_cutoff,
                            self._vps_verify_fuse,
                            groups,
                            self._num_reqs_tensor(1),
                            buf_dtype,
                            vfy.acc_zero,
                        )
                        calls = [call]
                        if drafter is not None:
                            # pyrefly: ignore[missing-attribute]
                            spec = drafter.vfy_seed_warm_spec(t_pad, b_pad, ro_w, n)
                            if spec is not None:
                                if warm_alias:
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
                            if vrng is not None and vrng_counter is not None:
                                rc = self._vfy_rng_call(c, vrng_counter)
                                synchronize_tensors(_vfy_one_rng_compiled(*rc))
                                vrng.warm_key(("vfy",) + _vfy_one.key(*rc[1:]))
                                vrng_programs += 1
        rss1 = _vfy_rss_bytes()
        if rss0 is not None and rss1 is not None:
            vfy.rss = [rss1 - rss0, vfy.programs]
        if warm_alias:
            logger.info(
                "VLLM_TPU_VFY_WARM_ALIAS: %d/%d seed warmup calls aliased "
                "draft_lengths (TP rank %d)",
                alias_counts[0],
                alias_counts[1],
                vfy._rank(),
            )
        if vrng is not None:
            logger.info(
                "VPS in-graph RNG x VFY-ONE warmup: %d composed programs (TP rank %d)",
                vrng_programs,
                vfy._rank(),
            )
        logger.info(
            "VLLM_TPU_VPS_VFY_ONE warmup: %d programs (seed=%s), logits_dtype=%s, "
            "RSS delta=%s MiB (TP rank %d)",
            vfy.programs,
            "on" if drafter is not None else f"off ({vfy.seed_reason})",
            vfy.logits_dtype,
            f"{(rss1 - rss0) / 2**20:.1f}"
            if rss0 is not None and rss1 is not None
            else "n/a",
            vfy._rank(),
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
        for topk_candidates, apply_topk_topp in random_sampler_variants(
            self._topk_candidate_blocks()
        ):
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
                apply_topk_topp,
            )
            synchronize_tensors(out)

    def _spec_verify_warm_pairs(self) -> list[tuple[int, int]]:
        """The (padded_logits_length, padded_num_reqs) shapes the verify
        warm-up sweeps, in the order the runtime buckets follow."""
        assert self.speculative_config is not None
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
        pairs = []
        for num_tokens in self.num_tokens_paddings:
            if num_tokens > max_logits_len:
                break
            for num_reqs in self.num_reqs_paddings:
                if not self._spec_verify_bucket_reachable(num_tokens, num_reqs):
                    continue
                pairs.append((num_tokens, num_reqs))
                if num_reqs >= min(num_tokens, self.max_num_reqs):
                    break
        return pairs

    def _precompile_verify(self) -> None:
        """The verify warm-up: the stock rejection-sampler sweep unless the
        model's `ModelHooks.skip_verify_precompile` skips it (the model then
        warms its verify programs in `ModelHooks.precompile`), and the
        top-tokens verify sweep whenever `_greedy_head_owner` is set."""
        if not model_hooks(self).skip_verify_precompile(self):
            # Also warms the top-tokens verify at each shape when
            # `_greedy_head_owner` is set.
            self._precompile_rejection_sampler()
        elif self._greedy_head_owner is not None:
            self._precompile_top_token_verify_sweep()

    def _precompile_top_token_verify_sweep(self) -> None:
        """The greedy verify path on greedy tokens (TPU_GREEDY_TOP_TOKENS) at
        every shape of `_precompile_rejection_sampler`'s sweep, with inputs
        of the same dtypes."""
        pairs = _rotate_precompile_sweep(
            self._spec_verify_warm_pairs(), "top_token_verify"
        )

        def zeros(n: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(n, dtype=dtype).to(self.device)

        with self._precompile_timed("top_token_verify"):
            for num_tokens, num_reqs in pairs:
                self._precompile_top_token_verify(
                    num_tokens,
                    draft_token_ids=zeros(num_tokens, torch.int32),
                    target_logits_indices=zeros(num_tokens, torch.int32),
                    segment_ids=zeros(num_tokens, torch.int64),
                    group_indices=zeros(num_tokens, torch.int32),
                    draft_lengths=zeros(num_reqs, torch.int32),
                    bonus_logits_indices=zeros(num_reqs, torch.int32),
                    warm_accept_u=zeros(num_tokens, torch.float32),
                )
                logger.info(
                    "  -- padded_logits_length: %d, num_seqs: %d",
                    num_tokens,
                    num_reqs,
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
        if self.get_pcp_planner().uses_selected_logits_hidden_states:
            self._precompile_compute_logits_from_hidden_states()
        self._precompile_compute_top_tokens()
        self._precompile_compute_local_logits()
        self._precompile_distributed_sampling()
        self._precompile_compute_selected_candidates()
        self._precompile_structured_decoding()
        self._precompile_min_tokens_mask()
        self._precompile_thinking_budget()
        self._precompile_trace_replay()
        self._precompile_repetition_penalty()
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
        the logits precompile's pruning.
        """
        if not self.is_pooling_model or not self._pp_is_last:
            return
        spec = self._static_pooler_spec
        if spec is None:
            logger.info("Skipping pooler precompile: %s", self._static_pooler_reason)
            return
        hsize = self.model_config.get_hidden_size()
        with self._precompile_timed("static pooler"):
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
        """Device memory the hand-off's buffers can take beyond the model and
        the KV cache, allocated after profile_run: buffered
        (``pp_buffered.hbm_reserve_bytes``), ring
        (``pp_ring.hbm_reserve_bytes``), or wave
        (``pp_wave.hbm_reserve_bytes``); 0 without a pipeline."""
        if self.parallel_config.pipeline_parallel_size <= 1:
            return 0
        from vllm_torchtpu.core.pp_chunk_scheduler import uses_dynamic_chunks
        from vllm_torchtpu.core.pp_chunks import chunk_buckets, chunk_granularity

        if self._pp_intermediate_template is None:
            self._pp_intermediate_tensors(1, zeros=True)
        assert self._pp_intermediate_template is not None
        buffered = envs.TPU_PP_HANDOFF == "buffered"
        if not (buffered or ring_handoff()):
            return wave_hbm_reserve_bytes(
                self.max_num_tokens, self._pp_intermediate_template
            )
        # The hand-off keeps a zero residual per token bucket a forward is
        # padded to. The chunk buckets join the paddings once the KV block size
        # is final (_add_pipeline_chunk_buckets); counted at the finest granule
        # here, they bound that sum from above.
        rows = set(self.num_tokens_paddings)
        if uses_dynamic_chunks(self.vllm_config):
            granularity = chunk_granularity(
                self.cache_config.block_size, self.max_num_tokens, False
            )
            rows |= set(chunk_buckets(self.max_num_tokens, granularity))
        reserve_fn = hbm_reserve_bytes if buffered else ring_hbm_reserve_bytes
        return reserve_fn(
            self.max_num_tokens,
            self._pp_intermediate_template,
            envs.TPU_PP_HANDOFF_DEPTH if buffered else envs.TPU_PP_RING_DEPTH,
            sum(rows),
        )

    def capture_model(self) -> None:
        """Precompile every torch.compile subgraph across all input buckets,
        between the model's `before_capture` and `after_warmup` hooks."""
        self._add_pipeline_chunk_buckets()
        # Once the token buckets are final.
        model_hooks(self).before_capture(self)
        if (
            self.parallel_config.pipeline_parallel_size > 1
            and self._pp_handoff is None
            and getattr(self, "_pp_wave", None) is None
        ):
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
            if envs.TPU_PP_HANDOFF == "buffered":
                self._pp_handoff = PPBuffered(
                    self.device,
                    self.max_num_tokens,
                    self._pp_intermediate_template,
                    depth=envs.TPU_PP_HANDOFF_DEPTH,
                )
                self._pp_handoff.warmup()
            else:
                if ring_handoff():
                    self._pp_wave = PPRing(
                        self.device,
                        self.max_num_tokens,
                        self._pp_intermediate_template,
                        depth=envs.TPU_PP_RING_DEPTH,
                    )
                else:
                    self._pp_wave = PPWave(
                        self.device,
                        self.max_num_tokens,
                        self._pp_intermediate_template,
                    )
                self._pp_wave.warmup()
        if self._megakernel is not None:
            self._megakernel.bind_and_warmup(self)
        if self.enforce_eager:
            model_hooks(self).after_warmup(self)
            return
        if self.lora_config is not None:
            lora_manager = self.lora_manager
            assert isinstance(lora_manager, TPUWorkerLoRAManager)
            with self._precompile_timed("LoRA adapter activation"):
                lora_manager.precompile_activation()
        model_precompiled = False
        with self.maybe_setup_dummy_loras(self.lora_config):
            with self._precompile_timed("model backbone"):
                self._precompile_backbone()

            self._precompile_sampling_subgraphs()
            self._precompile_pooler_subgraphs()
            self._precompile_mamba_rollback_helpers()
            self._precompile_spec_boundary_copies()
            if self.model_adapter is not None:
                with self._precompile_timed("fused model-adapter inputs"):
                    self.model_adapter.precompile_fused_inputs(
                        self.num_tokens_paddings,
                        (self.num_reqs_max_model_len, self.num_reqs_most_model_len),
                    )

            # Precompile multimodal vision encoder graphs
            self.encoder_cudagraph_manager = maybe_create_mm_encoder_manager(
                self.vllm_config, self.device, self.model
            )
            # nn.Module.__getattr__ makes the overlap check fire; the protocol
            # only tests that the model has precompile_audio_encoder.
            audio_model = (
                self.model
                # pyrefly: ignore[unsafe-overlap]
                if isinstance(self.model, SupportsAudioEncoderWarmup)
                else None
            )
            if self.encoder_cudagraph_manager is not None or audio_model is not None:
                max_step_tokens = (
                    self.mm_budget.get_encoder_budget()
                    if self.mm_budget is not None
                    else self.scheduler_config.max_num_encoder_input_tokens
                )
                if self.encoder_cudagraph_manager is not None:
                    with self._precompile_timed("multimodal vision encoder"):
                        self.encoder_cudagraph_manager.precompile_vision_encoder(
                            max_step_tokens=max_step_tokens
                        )
                if audio_model is not None:
                    with self._precompile_timed("multimodal audio encoder"):
                        audio_model.precompile_audio_encoder(
                            max_step_tokens=max_step_tokens
                        )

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
                self._precompile_verify()
                if self.__dict__.get("_vfy") is not None:
                    self._vfy_precompile()
                self._precompile_spec_logprobs()
                self._precompile_glue_subtract()
                self._precompile_async_spec_glue()
                with self._precompile_timed("model hooks"):
                    model_hooks(self).precompile(self)
                model_precompiled = True
                # The isolated precompiles above emit standalone fused
                # programs; the real per-step propose+verify+sampling
                # dispatch fuses them differently, so the first real
                # request would otherwise compile new graphs. Warm those
                # through the real two-phase spec-decode path.
                self._warmup_spec_decode()
                if _decode_carry.flag_set():
                    with self._precompile_timed("L6 decode carry"):
                        _decode_carry.precompile(self)
                if _adapt_carry.flag_set():
                    with self._precompile_timed("L6 adapt carry"):
                        _adapt_carry.precompile(self)
                if self._adaptive_verification is not None:
                    self._init_adaptive_verification()
            if not model_precompiled:
                with self._precompile_timed("model hooks"):
                    model_hooks(self).precompile(self)
        model_hooks(self).after_warmup(self)
        self.warmup_done = True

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
        no retry: a stage retrying alone would leave the others waiting.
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
                    if envs.TPU_PP_MTP_WARMUP_BARRIER:
                        self._pp_warmup_barrier(f"MTP prefill warmup P={P}")
                    if self._pp_wave is not None:
                        try:
                            warmed = self._warmup_one_mtp_prefill(P)
                        finally:
                            self._pp_wave.settle()
                    else:
                        warmed = self._warmup_one_mtp_prefill(P)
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
        block_ids_per_group, _ = mtp_prefill_warmup_block_ids(
            self.kv_cache_config.kv_cache_groups,
            getattr(self, "vllm_config", None),
            max_pos,
            self.max_model_len,
            top,
        )
        group_nblks = [len(ids) for ids in block_ids_per_group]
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
                prefill_token_ids=[0] * P,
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

    def _backbone_token_paddings(self) -> list[int]:
        """Token buckets the backbone can run at on this rank."""
        multiple = (
            self.pcp_manager.local_compile_token_multiple
            if self.pcp_manager is not None
            else 1
        )
        cap = (
            self.pcp_manager.max_local_num_tokens
            if self.pcp_manager is not None
            else None
        )
        if multiple > 1:
            paddings = [n for n in self.num_tokens_paddings if n % multiple == 0]
            min_bucket = cap if cap is not None else multiple
            if not paddings or paddings[-1] < min_bucket:
                budget_hint = ""
                if paddings and min_bucket > multiple:
                    budget_flag, _ = effective_step_token_budget(self.scheduler_config)
                    budget_hint = f" or lower {budget_flag}"
                raise ValueError(
                    f"PCP sharding plan requires a compile_sizes entry divisible "
                    f"by {multiple} and >= {min_bucket} (got "
                    f"{self.num_tokens_paddings}); add a {min_bucket} bucket to "
                    f"--compilation-config compile_sizes{budget_hint}."
                )
        else:
            paddings = self.num_tokens_paddings
        if cap is None or cap >= paddings[-1]:
            return paddings
        top = _get_padded_token_len(paddings, cap)
        return [n for n in paddings if n <= top]

    def _precompile_backbone(self) -> None:
        """Compile the backbone for every token bucket.

        One trace serves the whole ladder unless the model's structure depends
        on the token count, in which case a bucket the current graph cannot
        serve gets a trace of its own and hands its executable back, leaving
        one executable per bucket either way (see
        vllm_torchtpu.compilation.shape_variants).

        With TPU_PRECOMPILE_TRACE_FIRST the ladder first only traces: every
        bucket group is traced back to back with its compiles deferred, then
        all buckets of all traces compile in one pass (spread over the host's
        ranks under peer replay), and a second pass runs each bucket.
        """
        trace_first = envs.TPU_PRECOMPILE_TRACE_FIRST
        if trace_first and not envs.TPU_PARALLEL_PRECOMPILE:
            raise ValueError(
                "TPU_PRECOMPILE_TRACE_FIRST=1 needs TPU_PARALLEL_PRECOMPILE=1"
            )
        if trace_first and vllm_envs.VLLM_USE_MEGA_AOT_ARTIFACT:
            raise ValueError(
                "TPU_PRECOMPILE_TRACE_FIRST=1 is incompatible with "
                "VLLM_USE_MEGA_AOT_ARTIFACT=1: save_aot_compiled_function runs "
                "before deferred compiles finish, writing an empty artifact. "
                "Set VLLM_USE_MEGA_AOT_ARTIFACT=0 (the TPU default)."
            )
        with shape_variants.warmup() as buckets:
            with (
                shape_variants.trace_only() if trace_first else contextlib.nullcontext()
            ) as deferred:
                for num_tokens in self._backbone_token_paddings():
                    logger.info("  -- num_tokens: %d", num_tokens)
                    if buckets.needs_retrace(num_tokens):
                        shape_variants.retrace(self.model, self.vllm_config, num_tokens)
                    self._backbone_dummy_runs(num_tokens)
                if buckets.refused:
                    # A refusal that no trace picked up leaves a raising
                    # closure in the live graph, which would surface as a
                    # failed request. Fail the start instead, where it can be
                    # read.
                    raise shape_variants.ShapeSpecializationError(
                        "warmup left token buckets uncompiled: "
                        f"{sorted(buckets.refused)}"
                    )
            if deferred is not None:
                started = time.perf_counter()
                deferred.compile()
                logger.info(
                    "Deferred precompile of %d traces took %.1f s",
                    buckets.traces + 1,
                    time.perf_counter() - started,
                )
        if trace_first:
            for num_tokens in self._backbone_token_paddings():
                self._backbone_dummy_runs(num_tokens)
        if _pp_forward_handoff(self) is not None:
            self._warmup_handoff_forwards()

    def _resolve_bf16_moe_skip_policy(self) -> moe_skip_policy.Bf16MoeSkipPolicy:
        """Resolve BF16 MoE padded-token skipping before model loading.

        Gated here, ahead of ``VllmUnquantizedFusedMoEMethod`` construction,
        GMM kernel prebuild, and the first backbone trace. The BF16 MoE layers
        log a fallback when they are built.
        """
        return moe_skip_policy.resolve_bf16_moe_skip_policy(
            skip_flag=bool(envs.TPU_MOE_SKIP_PADDED_TOKENS),
            parallel_config=self.parallel_config,
            pipelined_collective=enable_pipelined_collective_and_compute(),
            fused_decode_kernel=bool(
                envs.USE_MOE_TP_DECODE_KERNEL or envs.FUSED_MOE_DECODE_KERNEL
            ),
            has_speculative=(
                self.speculative_config is not None or self.drafter is not None
            ),
            has_lora=self.lora_config is not None,
            is_unquantized_model=isinstance(
                self.vllm_config.quant_config, VllmUnquantizedConfig
            ),
        )

    def _load_async_drafter(self) -> None:
        """Load the draft model under the target's BF16 MoE skipping policy.

        The draft's BF16 MoE layers must take the runner's policy: it is off
        under speculative decoding, so draft forwards keep the stock path.
        """
        with moe_skip_policy.bf16_policy_scope(self._bf16_moe_skip_policy):
            self._async_drafter.load_model(self.model)

    def _backbone_dummy_runs(self, num_tokens: int) -> None:
        """One warmup forward of the backbone per context bucket."""
        self._dummy_run(
            num_tokens,
            self.num_reqs_max_model_len,
            self.max_num_blocks_per_req,
            use_max_model_len=True,
        )
        if self._routed_experts is not None:
            self._routed_experts.check_forward(num_tokens)
        if self.most_model_len is not None:
            assert self.num_reqs_most_model_len is not None
            assert self.num_blocks_per_most_len_req is not None
            self._dummy_run(
                num_tokens,
                self.num_reqs_most_model_len,
                self.num_blocks_per_most_len_req,
                use_max_model_len=False,
            )
            if self._routed_experts is not None:
                self._routed_experts.check_forward(num_tokens)

    def _warmup_handoff_forwards(self) -> None:
        """Run every token bucket once through the pipeline hand-off.

        A stage's serving forward reads the tensors it received and sums
        the ones it hands on, and those ops fuse with the forward's first
        and last programs; the standalone pass above leaves
        them to compile at the first serving step of each bucket, with every
        stage waiting. The stages run this pass in step, so it comes after
        the standalone pass, where each stage compiles its backbone on its
        own.
        """
        assert (
            getattr(self, "_pp_handoff", None) is not None
            or getattr(self, "_pp_wave", None) is not None
        )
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
        if self._pp_wave is not None:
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
        reach the hand-off warmup as far apart as their compile times. A
        barrier on the world group's CPU (gloo) group, after this stage's
        device work has drained, absorbs that skew under the process group's
        own timeout so the warmup starts with every stage compiled.
        """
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
        with self._precompile_timed("mamba state seed copies"):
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
                if self._mamba_ckpt_window > 1:
                    packed = torch.zeros(
                        (n, 4 + self._mamba_ckpt_window), dtype=torch.long
                    ).to(offsets.device)
                    seed_src, seed_dst = _spec_seed_rows_compiled(
                        offsets, packed, self._pool_block_split
                    )
                    synchronize_tensors([seed_src, seed_dst])
                n *= 4
            synchronize_tensors(offsets)

    def _precompile_spec_boundary_copies(self) -> None:
        """Run the boundary copies at every entries shape
        `spec_boundary_state.plan_copies` stages, for every batch-row count
        of the sequence lengths, so serving compiles none of their graphs.
        All-zero entries name no copy: the null block is copied onto itself.
        """
        if not spec_boundary_state.enabled(self):
            return
        shapes = {
            spec_boundary_state.entries_shape(self, n)
            for n in range(1, self.max_num_reqs + 1)
        }
        num_rows = {self.num_reqs_max_model_len, self.num_reqs_most_model_len}
        block_size = self._mamba_column_stride()
        with self._precompile_timed("mamba boundary-state copies"):
            for rows in sorted(r for r in num_rows if r is not None):
                seq_lens = torch.zeros(rows, dtype=torch.int32).to(self.device)
                read_offsets = torch.zeros(rows, dtype=torch.int32).to(self.device)
                for shape in sorted(shapes):
                    entries = torch.zeros(shape, dtype=torch.int32).to(self.device)
                    plan = spec_boundary_state.SpecBoundaryPlan(
                        entries, seq_lens, block_size
                    )
                    spec_boundary_state.copy_states(self, plan, read_offsets)
            for _, raws in spec_boundary_state.copy_plan(self):
                synchronize_tensors(raws)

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
        real async dispatch (the unified device-seeded propose and
        _assemble_async_spec_substitution), which an isolated precompile
        likewise can't reproduce. The cross-step subtract/extract are compiled
        programs keyed on shapes alone, so `_precompile_async_spec_glue` warms
        them at every step shape, reading sources parked at one fixed length
        (`_async_spec_source_rows()`, `_park_async_spec_source`). The
        contiguous prefill + >=2 decode steps form the async cross-step chain
        (step N reads the AsyncPreResults parked by step N-1).

        Bounded + value-insensitive: only shapes matter, so token/position VALUES
        are irrelevant. Wrapped so a failure degrades to "no warmup" (the first
        request just pays the bounded recompiles, as before) rather than breaking
        serving, unless the model's `ModelHooks.warmup_failure_is_fatal` says
        that failure is fatal: then it is re-raised after the synthetic
        requests are torn down.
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
        # A step holds at most max_num_seqs requests, and the input batch may
        # hold no more. self.max_num_reqs is raised to MIN_NUM_SEQS for request
        # padding, so it caps the pad, as in serving, but not the count.
        max_seqs = int(self.scheduler_config.max_num_seqs)
        max_reqs = int(self.max_num_reqs)
        budget = int(self.max_num_tokens)
        pads = list(self.num_tokens_paddings)

        def tok_bucket(n: int) -> int:
            return _get_padded_token_len(pads, n) if n <= pads[-1] else pads[-1]

        seen: set[tuple] = set()
        grid: list[int] = []
        for R in range(1, max_seqs + 1):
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
            if mixed and max_seqs >= R + 1 and budget >= R * (1 + K) + 1:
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

    def _init_adaptive_verification(self) -> None:
        """Profile the step costs adaptive verification budgets against, then
        warm the trimmed verify steps it can schedule."""
        manager = self._adaptive_verification
        assert manager is not None
        warmup_plan, max_num_reqs = self._adaptive_verification_warmup_plan()
        manager.max_num_reqs = max_num_reqs
        manager.cost_table = self._profile_adaptive_verification_costs(max_num_reqs)
        self._warmup_adaptive_verification(warmup_plan)
        manager.reset()

    def _profile_adaptive_verification_costs(self, max_num_reqs: int) -> StepCostTable:
        """Time the decode-shaped verify steps of
        `_adaptive_verification_profile_plan` and the draft forward at every
        draft bucket.

        Every TP rank must choose the same budget, so the ranks agree on the
        slowest timing of each point."""
        import vllm.envs as vllm_envs
        from vllm.distributed.parallel_state import get_tp_group

        assert self.speculative_config is not None
        drafter = self.drafter
        assert isinstance(drafter, DSparkProposer)
        K = self.speculative_config.num_speculative_tokens
        pads = list(self.num_tokens_paddings)
        # Every request sits behind the profiled context, as far as the
        # model length leaves room for a full window.
        context_len = vllm_envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN
        prefix = max(0, min(context_len, self.max_model_len - (1 + K)))
        plan = self._adaptive_verification_profile_plan(max_num_reqs)
        draft_buckets = drafter.draft_forward_buckets()
        timings: list[float] = []
        with self._precompile_timed("adaptive verification cost profile"):
            for _, num_tokens, query_lens in plan:
                runs = []
                # The first run may still compile; keep the fastest.
                for _ in range(3):
                    elapsed_ms = self._dummy_run(
                        _get_padded_token_len(pads, num_tokens),
                        # The attention metadata's request rows, as in a
                        # serving step and the backbone warmup; the query
                        # lengths say how many are live.
                        self.num_reqs_max_model_len,
                        self.max_num_blocks_per_req,
                        use_max_model_len=True,
                        profile_prefix=prefix,
                        profile_decode_query_lens=query_lens,
                    )
                    assert elapsed_ms is not None
                    runs.append(elapsed_ms)
                timings.append(min(runs))
            timings.extend(drafter.profile_draft_ms(b) for b in draft_buckets)
        synced = torch.tensor(timings, dtype=torch.float64)
        tp_group = get_tp_group()
        if tp_group.world_size > 1:
            torch.distributed.all_reduce(
                synced, op=torch.distributed.ReduceOp.MAX, group=tp_group.cpu_group
            )
        verify = [
            (num_reqs, num_tokens, ms)
            for (num_reqs, num_tokens, _), ms in zip(plan, synced[: len(plan)].tolist())
        ]
        draft = list(zip(draft_buckets, synced[len(plan) :].tolist()))
        by_reqs: dict[int, list[str]] = {}
        for num_reqs, num_tokens, ms in verify:
            by_reqs.setdefault(num_reqs, []).append(f"{num_tokens}: {ms:.2f}")
        logger.info(
            "Adaptive verification step costs (ms by tokens): verify %s; draft %s",
            "; ".join(f"{n} reqs {', '.join(v)}" for n, v in by_reqs.items()),
            ", ".join(f"{b}: {ms:.2f}" for b, ms in draft),
        )
        return StepCostTable.from_samples(pads, verify, draft)

    def _adaptive_verification_profile_plan(
        self, max_num_reqs: int
    ) -> list[tuple[int, int, list[int]]]:
        """(request count, real tokens, query lengths) of each decode-shaped
        verify step the cost profile times, for steps of up to `max_num_reqs`
        requests.

        Request counts run in powers of two up to the most a trimmed step
        holds, so neighbors differ by at most 2 <= 1 + K and their token spans
        overlap (see `StepCostTable.verify_cost`). For each, the token counts
        run from one token per request to a full window each, at both ends of
        every token bucket on the way. A step's drafts are spread evenly over
        its requests."""
        assert self.speculative_config is not None
        K = self.speculative_config.num_speculative_tokens
        pads = list(self.num_tokens_paddings)
        max_window_tokens = min(pads[-1], int(self.max_num_tokens))
        max_reqs = min(max_num_reqs, int(self.num_reqs_max_model_len))
        grid = sorted({1 << i for i in range(max_reqs.bit_length())} | {max_reqs})
        plan: list[tuple[int, int, list[int]]] = []
        for num_reqs in grid:
            lo, hi = num_reqs, min(num_reqs * (1 + K), max_window_tokens)
            points = {lo, hi}
            for bucket in pads:
                if lo <= bucket < hi:
                    points.update((bucket, bucket + 1))
            for num_tokens in sorted(points):
                drafts, extra = divmod(num_tokens - num_reqs, num_reqs)
                query_lens = [2 + drafts] * extra + [1 + drafts] * (num_reqs - extra)
                # The step layout's order: single tokens, full verify
                # windows, then partial ones.
                query_lens.sort(key=lambda q: (q != 1, q != self._static_verify_q_len))
                plan.append((num_reqs, num_tokens, query_lens))
        return plan

    def _adaptive_verification_warmup_plan(
        self,
    ) -> tuple[list[tuple[int, int]], int]:
        """(request count, draft budget) pairs covering the program buckets of
        every trimmed decode step that the full-window warmup leaves cold, and
        the most requests a step may hold to be trimmed.

        A trimmed step keeps its request pad and draft-row bucket but drops to
        a lower token (and logits-row) bucket, or verifies no draft at all and
        takes the non-spec sampling path. The pairs run through full windows,
        so they reach only request counts whose full windows fit the largest
        token bucket. A step with more requests, whose windows the token
        budget cut short, is trimmed only while every shape trimming can give
        it is already warmed."""
        assert self.speculative_config is not None
        K = self.speculative_config.num_speculative_tokens
        drafter = self.drafter
        assert isinstance(drafter, DSparkProposer)
        pads = list(self.num_tokens_paddings)
        max_reqs = int(self.max_num_reqs)

        # The same program-bucket key as `_spec_warmup_bucket_grid`'s decode
        # steps, plus whether any draft is verified.
        def key(num_reqs: int, budget: int) -> tuple:
            return (
                budget > 0,
                _get_padded_num_reqs_with_upper_limit(num_reqs, max_reqs),
                _get_padded_token_len(pads, num_reqs + budget),
                _get_padded_token_len(pads, num_reqs * drafter.block_size),
            )

        max_window_tokens = min(pads[-1], int(self.max_num_tokens))
        max_seqs = int(self.scheduler_config.max_num_seqs)
        counts = [
            num_reqs
            for num_reqs in range(1, max_seqs + 1)
            if num_reqs * (1 + K) <= max_window_tokens
        ]
        warmed = {key(num_reqs, num_reqs * K) for num_reqs in counts}
        plan: list[tuple[int, int]] = []
        for num_reqs in counts:
            for budget in range(num_reqs * K):
                if (k := key(num_reqs, budget)) not in warmed:
                    warmed.add(k)
                    plan.append((num_reqs, budget))
        max_num_reqs = len(counts)
        for num_reqs in range(max_num_reqs + 1, min(max_seqs, max_window_tokens) + 1):
            # Such a step schedules at most the drafts that fit beside its
            # tokens, and a trimmed one verifies fewer.
            if num_reqs * drafter.block_size > pads[-1] or any(
                key(num_reqs, budget) not in warmed
                for budget in range(max_window_tokens - num_reqs)
            ):
                break
            max_num_reqs = num_reqs
        return plan, max_num_reqs

    def _warmup_adaptive_verification(self, plan: list[tuple[int, int]]) -> None:
        """Run `_adaptive_verification_warmup_plan`'s pairs through the real
        spec-decode path, the manager forced to each pair's budget."""
        manager = self._adaptive_verification
        assert manager is not None
        if not envs.SPEC_WARMUP:
            return
        logger.info(
            "adaptive verification warmup: %d (requests, drafts) steps %s",
            len(plan),
            plan,
        )
        P = int(self.num_tokens_paddings[0])
        n0 = self.num_xla_graphs
        with (
            _suspend_kv_transfer_group(),
            self._precompile_timed("adaptive verification warmup"),
        ):
            for R, budget in plan:
                manager.forced_budget = budget
                try:
                    for kw in _warmup_sampling_kwargs(
                        self._shard_head_owner is not None
                    ):
                        self._warmup_spec_batch(R, P, short=True, **kw)
                finally:
                    manager.forced_budget = None
        logger.info(
            "adaptive verification warmup compiled %d graphs",
            self.num_xla_graphs - n0,
        )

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
        # The most requests one step may hold (see _spec_warmup_bucket_grid).
        max_seqs = int(self.scheduler_config.max_num_seqs)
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
            # Match the low-block working set that vLLM's LIFO reuse of freed
            # blocks keeps in service. High physical block ids can trigger the v7x SC2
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
                        prefill_token_ids=[0] * P,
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
                creq = CachedRequestData(
                    req_ids=list(rids),
                    new_token_ids=[],
                    new_block_ids=[None] * R,
                    num_computed_tokens=list(nct),
                    num_output_tokens=_spec_warmup_num_output_tokens(
                        self.requests, rids
                    ),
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
                and max_seqs >= R + 1
                and int(self.max_num_tokens) - R * (1 + K) >= P
            ):
                # Mixed verify+prefill steps at the full step budget: R verify
                # windows plus one prefill chunk filling the budget, then two
                # prefill requests sharing the step while the first finishes.
                # Saturated serving runs both shapes; the decode-only steps
                # above never compile them.
                P_mix = int(self.max_num_tokens) - R * (1 + K)
                P_mix = max(P, min(P_mix, self.max_model_len - (1 + K) - 1))
                mix_pos = min(P_mix + 1 + K, self.max_model_len)
                mix_nblks = [
                    g.kv_cache_spec.max_num_blocks_per_req(self.vllm_config, mix_pos)
                    for g in self.kv_cache_config.kv_cache_groups
                ]
                mix_nblk = sum(mix_nblks)
                variants = [[P_mix]]
                if max_seqs >= R + 2 and P_mix >= 2 * P:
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
                                prefill_token_ids=[0] * Pk,
                            )
                        )
                    mix_ids.extend(e.req_id for e in extras)
                    creq = CachedRequestData(
                        req_ids=list(rids),
                        new_token_ids=[],
                        new_block_ids=[None] * R,
                        num_computed_tokens=list(nct),
                        num_output_tokens=_spec_warmup_num_output_tokens(
                            self.requests, rids
                        ),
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
        except Exception as exc:
            if model_hooks(self).warmup_failure_is_fatal(self, exc):
                raise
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
        # Reuse low physical block ids, as in _warmup_spec_batch and vLLM's
        # LIFO reuse of freed blocks, rather than exercising the SC2-sensitive end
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
                prefill_token_ids=[0] * P,
            )
            # The drafts each step proposes are verified by the next one, so
            # every step asks for K of them (a dynamic speculative decoding
            # schedule trims host drafts to num_spec_tokens_to_schedule).
            so = SchedulerOutput.make_empty()
            so.scheduled_new_reqs = [new_req]
            so.num_scheduled_tokens = {rid: P}
            so.total_num_scheduled_tokens = P
            so.num_spec_tokens_to_schedule = K
            assert self.execute_model(so) is None
            self.sample_tokens(None)
            d = self.take_draft_token_ids()
            cur = d.draft_token_ids[0] if d and d.draft_token_ids else [0] * K
            # ---- decode steps (real propose + verify + sampling) ----
            for t, nct in enumerate(decode_ncts):
                creq = CachedRequestData(
                    req_ids=[rid],
                    new_token_ids=[],
                    new_block_ids=[None],
                    num_computed_tokens=[nct],
                    num_output_tokens=_spec_warmup_num_output_tokens(
                        self.requests, [rid]
                    ),
                )
                so = SchedulerOutput.make_empty()
                so.scheduled_cached_reqs = creq
                so.num_scheduled_tokens = {rid: 1 + K}
                so.total_num_scheduled_tokens = 1 + K
                so.num_spec_tokens_to_schedule = K
                so.scheduled_spec_decode_tokens = {rid: [int(x) for x in list(cur)[:K]]}
                assert self.execute_model(so) is None
                self.sample_tokens(None)
                d = self.take_draft_token_ids()
                if d and d.draft_token_ids:
                    cur = d.draft_token_ids[0]
        except Exception as exc:
            if self._spec_warmup_failure_is_fatal(exc) or model_hooks(
                self
            ).warmup_failure_is_fatal(self, exc, will_retry=quiet):
                raise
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

    def _spec_warmup_failure_is_fatal(self, exc: Exception) -> bool:
        """Hook: whether a synthetic spec-decode request's failure stops the
        warmup instead of being logged and skipped. None by default; a model
        runner subclass raises the failures it must not serve past."""
        return False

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
        # + optimistic 1+K placeholders) with no follower step to drain it. This
        # function drops it on every path, so wait on its copy first: dropped
        # unsynchronized, it could free a host buffer the copy is still writing.
        # No-op in sync (always None).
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
        from vllm_torchtpu.compilation.tpu_compiler import tpu_compilation_cache_subdir

        cc = self.vllm_config.compilation_config
        saved_cache_dir = cc.cache_dir
        cc.cache_dir = tpu_compilation_cache_subdir(
            self.vllm_config, "profile_cache", include_kv=True
        )
        os.makedirs(cc.cache_dir, exist_ok=True)
        try:
            yield
        finally:
            cc.cache_dir = saved_cache_dir

    def _on_dynamo_reset(self) -> None:
        """Hook: profile_run just called `torch._dynamo.reset()`. A subclass
        drops whatever holds on to the graphs that reset dropped."""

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
        # The request caps already reflect the finalized block size: vLLM
        # calls get_kv_cache_spec() (which refreshes them) before
        # determine_available_memory() reaches this profile run.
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
            num_tokens = min(num_tokens, self._backbone_token_paddings()[-1])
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
            self._on_dynamo_reset()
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
        # `TpuPlatform.update_block_size_for_backend` may raise
        # `cache_config.block_size` after `__init__` captured it (e.g. hybrid
        # attention+SSM models); re-sync so the caps below use the finalized
        # value. It is unset until the platform finalizes it.
        cache_config = getattr(self, "cache_config", None)
        block_size = getattr(cache_config, "block_size", None)
        block_size_changed = block_size is not None and block_size != self.block_size
        if block_size_changed:
            self.block_size = block_size
        groups = (
            kv_cache_config
            if kv_cache_config is not None
            else getattr(self, "kv_cache_config", None)
        )
        all_attention_groups = (
            [
                (gid, group, group.kv_cache_spec)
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
        attention_groups: list[tuple[int, KVCacheSpec]] = []
        skipped_gids: list[int] = []
        for gid, group, spec in all_attention_groups:
            if _group_uses_rpa_smem_page_table(self.vllm_config, group):
                attention_groups.append((gid, spec))
            else:
                skipped_gids.append(gid)
        all_opted_out = bool(all_attention_groups) and not attention_groups
        # Before the final cache groups exist, `max_num_blocks_per_req` is the
        # placeholder block table's width (synced in `__init__`). Re-derive it
        # only when the block size moved, so an unchanged size keeps the width
        # the table and `block_table_cpu` were actually allocated with.
        if not all_attention_groups and block_size_changed:
            self.max_num_blocks_per_req = cdiv(self.max_model_len, self.block_size)

        def widest_table(
            model_len: int | None,
            target_groups: list[tuple[int, KVCacheSpec]] | None = None,
        ) -> int:
            active_groups = attention_groups if target_groups is None else target_groups
            if active_groups:
                return max(
                    attention_block_table_width(
                        self.input_batch.block_table[gid],
                        spec,
                        self.vllm_config,
                        model_len,
                    )
                    for gid, spec in active_groups
                )
            # Before final specs are available, retain the conservative budget.
            if model_len is None:
                return self.max_num_blocks_per_req
            return cdiv(model_len, self.block_size)

        max_num_local_reqs = self.max_num_local_reqs
        if all_opted_out:
            self.num_reqs_max_model_len = min(max_num_local_reqs, self.max_num_tokens)
        else:
            self.num_reqs_max_model_len = min(
                PallasAttentionBackend.get_max_num_seqs_for_pages(widest_table(None)),
                max_num_local_reqs,
                self.max_num_tokens,
            )
        self.num_reqs_most_model_len = None
        if self.most_model_len is not None:
            if all_opted_out:
                pages = widest_table(
                    self.most_model_len,
                    [(gid, spec) for gid, _group, spec in all_attention_groups],
                )
                self.num_reqs_most_model_len = min(
                    max_num_local_reqs, self.max_num_tokens
                )
            else:
                pages = widest_table(self.most_model_len)
                self.num_reqs_most_model_len = min(
                    PallasAttentionBackend.get_max_num_seqs_for_pages(pages),
                    max_num_local_reqs,
                    self.max_num_tokens,
                )
            self.num_blocks_per_most_len_req = pages
        self._attention_capacity.clear()
        self._decode_device_cache_key = None
        if skipped_gids:
            logger.info_once(
                "Skipped RPA SMEM request caps for KV-cache groups %s "
                "(uses_rpa_smem_page_table=False); requests per forward: "
                "%d (max_model_len), %s (most_model_len)",
                tuple(skipped_gids),
                self.num_reqs_max_model_len,
                self.num_reqs_most_model_len,
            )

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

        Groups whose kernel block is smaller than their manager block get a
        `KernelBlockTable`, so the block tables hold the kernel block ids TPU
        attention reads. `kernel_block_sizes` is required; its `None` default
        only matches the base `GPUModelRunner` signature.
        """
        if kernel_block_sizes is None:
            raise ValueError("kernel_block_sizes is required on TPU")
        super().may_reinitialize_input_batch(kv_cache_config)
        install_kernel_block_tables(self.input_batch.block_table, kernel_block_sizes)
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

    @property
    def megakernel_forward(self) -> bool:
        """Whether `forward_model` hands steps to the megakernel (`try_forward`).

        False when a subclass overrides `forward_model`: the megakernel then
        declines at startup instead of building, binding and never serving.
        """
        return type(self).forward_model is TPUModelRunner.forward_model

    def forward_model(
        self,
        input_ids,
        positions,
        inputs_embeds=None,
        intermediate_tensors=None,
        model_kwargs=None,
    ):
        return TPUModelRunner._forward_model_with_kwargs(
            self,
            input_ids,
            positions,
            inputs_embeds,
            intermediate_tensors,
            model_kwargs,
        )

    def _forward_model_with_kwargs(
        self,
        input_ids,
        positions,
        inputs_embeds,
        intermediate_tensors,
        model_kwargs: dict[str, Any] | None,
    ):
        """forward_model plus the kwargs a model adapter prepared."""
        owned = model_hooks(self).try_forward(
            self,
            ForwardInputs(
                input_ids=input_ids,
                positions=positions,
                inputs_embeds=inputs_embeds,
                intermediate_tensors=intermediate_tensors,
                model_kwargs=model_kwargs,
            ),
        )
        if owned is not None:
            return owned
        hit, out = False, None
        if self._megakernel is not None:
            # A megakernel step returns what the stock model would; both go
            # through the normalization below. It declines steps that carry
            # model-adapter kwargs it can't consume.
            hit, out = self._megakernel.try_forward(
                self,
                megakernel_adapter.StepContext(
                    input_ids=input_ids,
                    positions=positions,
                    inputs_embeds=inputs_embeds,
                    intermediate_tensors=intermediate_tensors,
                    model_kwargs=model_kwargs,
                ),
            )

        if not hit:
            # @support_torch_compile annotations will be put on the vLLM model
            # if it supports torch.compile
            kwargs = {} if model_kwargs is None else dict(model_kwargs)
            if intermediate_tensors is not None:
                kwargs["intermediate_tensors"] = intermediate_tensors
            out = self.model(
                input_ids=input_ids,
                positions=positions,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )
        assert out is not None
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
        # A buffer of its own: torch_tpu may satisfy a clone of a view by
        # aliasing the table's buffer (fresh_buffer documents this for copy_),
        # and the next forward donates that buffer while this transfer can
        # still be queued, so the send would fail with "called on deleted or
        # donated buffer".
        return {**tensors, _TOPK_INDICES: fresh_buffer(self._pp_topk_buffer[:rows])}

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

    def pp_drains_before_handoff(self) -> bool:
        """Whether this stage drains its device before each wave hand-off."""
        return bool(self._pp_wave is not None and self._pp_wave.drain_before_handoff)

    def _sample_tokens_pp_intermediate_stage(self) -> ModelRunnerOutput:
        """Sampling runs on the last stage only; earlier stages report just
        their KV-connector progress so the aggregated step output is
        complete."""
        scheduler_output = self._pp_pending_scheduler_output
        nan_check = self._pp_pending_kv_save_nan_check
        self._pp_pending_scheduler_output = None
        self._pp_pending_kv_save_nan_check = None
        if scheduler_output is None:
            return EMPTY_MODEL_RUNNER_OUTPUT
        self.maybe_wait_for_kv_save(nan_check)
        kv_connector_output = self._build_kv_connector_output(scheduler_output)
        if kv_connector_output is None:
            return EMPTY_MODEL_RUNNER_OUTPUT
        output = copy.copy(EMPTY_MODEL_RUNNER_OUTPUT)
        output.kv_connector_output = kv_connector_output
        return output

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
            # as numpy has no bfloat16). Blocking copies because sample_tokens()
            # runs after the input-staging fence.
            return (
                self._upload_keyed(
                    "sampling_temps",
                    temps_cpu.unsqueeze(1),
                    temps_cpu.float().numpy().tobytes(),
                    non_blocking=False,
                ),
                self._upload_unless_unchanged(
                    "sampling_top_k", top_k_cpu.unsqueeze(1), non_blocking=False
                ),
                self._upload_unless_unchanged(
                    "sampling_top_p", top_p_cpu.unsqueeze(1), non_blocking=False
                ),
            )
        _l6_fskip.S.n += 1
        return (
            temps_cpu.unsqueeze(1).to(device, non_blocking=True),
            top_k_cpu.unsqueeze(1).to(device, non_blocking=True),
            top_p_cpu.unsqueeze(1).to(device, non_blocking=True),
        )

    def _build_padded_sampling_params(
        self,
        cur_start_idx: int,
        cur_end_idx: int,
        logits: torch.Tensor,
        *,
        temp_dtype: torch.dtype | None = None,
        padded_num_reqs: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # `logits` gives the dtype and device, and the row count unless
        # `padded_num_reqs` is given (spec_verify_inputs.verify_inputs passes
        # a chunk's full logits).
        return self._padded_sampling_params(
            cur_start_idx,
            cur_end_idx,
            logits.shape[0] if padded_num_reqs is None else padded_num_reqs,
            temp_dtype or logits.dtype,
            logits.device,
        )

    def _topk_candidate_blocks(self) -> int:
        """`topk_candidate_blocks` for TPU_SAMPLER_TOPK_CANDIDATES and this
        model's vocabulary."""
        return topk_candidate_blocks(envs.TPU_SAMPLER_TOPK_CANDIDATES, self.vocab_size)

    def _sampler_applies_topk_topp(self) -> bool:
        """`should_apply_top_k_top_p` for the running requests."""
        return should_apply_top_k_top_p(
            self.input_batch.no_top_k, self.input_batch.no_top_p
        )

    def _sampler_topk_candidates(
        self,
        cur_start_idx: int,
        cur_end_idx: int,
        grammar_output: object | None,
    ) -> int:
        """`select_topk_candidates` for this chunk's requests."""
        num_blocks = select_topk_candidates(
            self.input_batch.top_k_cpu_tensor[cur_start_idx:cur_end_idx],
            self._topk_candidate_blocks(),
            grammar_output is not None,
        )
        if num_blocks:
            logger.info_once(
                "Sampler top-k filters vocab to %d candidate blocks of %d logits.",
                num_blocks,
                CANDIDATE_BLOCK,
            )
        return num_blocks

    def _dp_vocab_logits_rows(self) -> int:
        """The logits batch every DP rank pads to this step under
        TPU_DP_VOCAB_PARALLEL: the request bucket of the DP-wide largest chunk,
        which _dp_coordinated_step all-reduces on busy and idle ranks alike.
        No chunk's padded request count exceeds it."""
        return _get_padded_num_reqs_with_upper_limit(
            self._dp_step_max_reqs, self.max_num_reqs
        )

    def _logits_at_dp_vocab_rows(
        self, hidden_states: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        """`compute_selected_logits` with `indices` padded to the step's
        TPU_DP_VOCAB_PARALLEL row count, and the logits sliced back after.

        An lm_head sharded over DP runs collectives across DP engines, and
        TorchTPU pairs those by program: every rank must enter the compiled
        logits program with the same shapes. The pad and the slice run as
        rank-local programs of their own, outside it.
        """
        if not self._dp_vocab_logits:
            return self.compute_selected_logits(hidden_states, indices)
        rows = self._dp_vocab_logits_rows()
        num_rows = indices.shape[0]
        if num_rows > rows:
            raise ValueError(
                f"logits batch of {num_rows} rows exceeds TPU_DP_VOCAB_PARALLEL's "
                f"{rows}"
            )
        if num_rows == rows:
            return self.compute_selected_logits(hidden_states, indices)
        padded = torch.nn.functional.pad(indices, (0, rows - num_rows))
        return self.compute_selected_logits(hidden_states, padded)[:num_rows]

    @helper_compile("compute_selected_logits")
    def compute_selected_logits(
        self, hidden_states: torch.Tensor, indices_do_sample: torch.Tensor
    ) -> torch.Tensor:
        if self.is_pooling_model:
            return torch.empty((0,), device=hidden_states.device)
        selected = torch.index_select(hidden_states, 0, indices_do_sample)
        return self.model.compute_logits(selected)

    @helper_compile("compute_logits_from_hidden_states")
    def compute_logits_from_hidden_states(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        return self.model.compute_logits(hidden_states)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def compute_selected_local_logits(
        self, hidden_states: torch.Tensor, indices_do_sample: torch.Tensor
    ) -> torch.Tensor:
        """``compute_selected_logits`` keeping the rank's vocab shard."""
        assert self._vps_head is not None
        selected = torch.index_select(hidden_states, 0, indices_do_sample)
        return vps_wiring.local_logits(self._vps_head, selected)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def compute_local_logits_from_hidden_states(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """``compute_logits_from_hidden_states`` keeping the rank's vocab shard."""
        assert self._vps_head is not None
        return vps_wiring.local_logits(self._vps_head, hidden_states)

    def _vps_step_eligible(self) -> bool:
        return (
            self._vps_head is not None
            and vps_wiring.step_eligible(self.input_batch, self.requests)
            and not _step_has_min_tokens_or_rep_pen(self)
            and not (
                self._thinking_budget
                and any(
                    req_id in self._thinking_budget.requests
                    for req_id in self.input_batch.req_id_to_index
                )
            )
        )

    def _distributed_sampling_step_eligible(self) -> bool:
        return (
            self._distributed_sampling_owner is not None
            and distributed_sampling.step_eligible(self.input_batch, self.requests)
            and not (_seedfix.enabled() and bool(self.input_batch.generators))
            and not _step_has_min_tokens_or_rep_pen(self)
            and not (
                self._thinking_budget
                and any(
                    req_id in self._thinking_budget.requests
                    for req_id in self.input_batch.req_id_to_index
                )
            )
            and not (
                self._trace_replay is not None
                and self._trace_replay.active_in(self.input_batch.req_id_to_index)
            )
        )

    @helper_compile("select_sample_hidden_states")
    def select_sample_hidden_states(
        self, hidden_states: torch.Tensor, indices_do_sample: torch.Tensor
    ) -> torch.Tensor:
        return torch.index_select(hidden_states, 0, indices_do_sample)

    @helper_compile("sample_distributed_topk_topp")
    def sample_distributed_topk_topp(
        self,
        hidden_states: torch.Tensor,
        temperatures: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        u: torch.Tensor,
    ) -> torch.Tensor:
        if self._distributed_sampling_owner is None:
            raise RuntimeError(
                "distributed sampling path requires a resolved head owner"
            )
        return distributed_sampling_ops.sample_topk_topp(
            self._distributed_sampling_owner,
            hidden_states,
            temperatures,
            top_k,
            top_p,
            u,
        )

    @helper_compile("sample_distributed_pure_temp")
    def sample_distributed_pure_temp(
        self,
        hidden_states: torch.Tensor,
        temperatures: torch.Tensor,
        u: torch.Tensor,
    ) -> torch.Tensor:
        if self._distributed_sampling_owner is None:
            raise RuntimeError(
                "distributed sampling path requires a resolved head owner"
            )
        return distributed_sampling_ops.sample_pure_temp(
            self._distributed_sampling_owner, hidden_states, temperatures, u
        )

    @helper_compile("select_mixed_distributed_tokens")
    def select_mixed_distributed_tokens(
        self,
        top_k: torch.Tensor,
        topk_tokens: torch.Tensor,
        pure_temp_tokens: torch.Tensor,
    ) -> torch.Tensor:
        return torch.where(top_k > 0, topk_tokens, pure_temp_tokens)

    def _sample_distributed(
        self,
        sample_hidden_states: torch.Tensor,
        mode: distributed_sampling_ops.DistributedSamplingMode,
        cur_start_idx: int,
        cur_end_idx: int,
        sampling_generator: torch.Generator | None,
    ) -> torch.Tensor:
        assert self._distributed_sampling_owner is not None
        distributed_sampling.log_step_path(mode, self.input_batch.req_ids)
        temperatures, top_k, top_p = self._build_padded_sampling_params(
            cur_start_idx,
            cur_end_idx,
            sample_hidden_states,
            temp_dtype=torch.float32,
        )
        tp_size, shard_vocab = distributed_sampling.head_tp_and_shard_vocab(
            self._distributed_sampling_owner
        )
        rows = sample_hidden_states.shape[0]
        device = sample_hidden_states.device
        modes = distributed_sampling_ops.DistributedSamplingMode

        def _draw_u(draw_mode: distributed_sampling_ops.DistributedSamplingMode):
            width = distributed_sampling_ops.rng_width(draw_mode, tp_size, shard_vocab)
            return torch.rand(
                (rows, width),
                dtype=torch.float32,
                device=device,
                generator=sampling_generator,
            )

        if mode is modes.TOPK_TOPP:
            return self.sample_distributed_topk_topp(
                sample_hidden_states,
                temperatures,
                top_k,
                top_p,
                _draw_u(modes.TOPK_TOPP),
            )
        if mode is modes.PURE_TEMP:
            return self.sample_distributed_pure_temp(
                sample_hidden_states, temperatures, _draw_u(modes.PURE_TEMP)
            )
        topk_tokens = self.sample_distributed_topk_topp(
            sample_hidden_states,
            temperatures,
            top_k,
            top_p,
            _draw_u(modes.TOPK_TOPP),
        )
        pure_tokens = self.sample_distributed_pure_temp(
            sample_hidden_states, temperatures, _draw_u(modes.PURE_TEMP)
        )
        return self.select_mixed_distributed_tokens(top_k, topk_tokens, pure_tokens)

    def _greedy_top_tokens_this_step(self) -> bool:
        # A request below min_tokens or with repetition_penalty needs the full
        # logits before picking a token.
        return (
            self._greedy_head_owner is not None
            and greedy_top_tokens.step_eligible(self.input_batch, self.requests)
            and not _step_has_min_tokens_or_rep_pen(self)
        )

    def _resolve_shard_head_owner(self) -> torch.nn.Module:
        """The LM-head owner for VLLM_TPU_VERIFY_SHARD_TOPK; raises when the
        model or layout cannot take the candidate verify."""
        from vllm.lora.layers import LogitsProcessorWithLoRA

        width = envs.VLLM_TPU_VERIFY_SHARD_TOPK
        if width < 2:
            raise ValueError(
                f"VLLM_TPU_VERIFY_SHARD_TOPK must be >= 2 (got {width}); "
                "candidate verify requires 1 <= top_k < width."
            )
        if self.speculative_config is None:
            raise NotImplementedError(
                "VLLM_TPU_VERIFY_SHARD_TOPK applies to the speculative verify; "
                "unset it without a speculative config."
            )
        if self.get_pcp_planner().uses_selected_logits_hidden_states:
            raise NotImplementedError(
                "VLLM_TPU_VERIFY_SHARD_TOPK: this sequence layout samples from "
                "selected hidden states; unset VLLM_TPU_VERIFY_SHARD_TOPK."
            )
        try:
            owner = greedy_top_tokens.resolve_head_owner(
                self.model, self._dp_lockstep_enabled()
            )
        except NotImplementedError as exc:
            raise NotImplementedError(
                str(exc).replace("TPU_GREEDY_TOP_TOKENS", "VLLM_TPU_VERIFY_SHARD_TOPK")
            ) from exc
        if isinstance(cast(Any, owner).logits_processor, LogitsProcessorWithLoRA):
            raise NotImplementedError(
                "VLLM_TPU_VERIFY_SHARD_TOPK is not supported with an lm_head "
                "LoRA (LogitsProcessorWithLoRA cannot skip the TP gather); "
                "unset VLLM_TPU_VERIFY_SHARD_TOPK."
            )
        head = cast(Any, owner).lm_head
        shard_width = (
            head.num_embeddings_per_partition - head.shard_indices.num_org_vocab_padding
        )
        if width > shard_width:
            raise ValueError(
                f"VLLM_TPU_VERIFY_SHARD_TOPK={width} exceeds the LM-head shard "
                f"of {shard_width} ids."
            )
        self._shard_topk = width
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
        return (
            self._shard_head_owner is not None
            and vocab_shard_verify.step_eligible(
                self.input_batch, self.requests, self._shard_topk
            )
            and not _step_has_min_tokens_or_rep_pen(self)
            and not (
                self._thinking_budget
                and any(
                    req_id in self._thinking_budget.requests
                    for req_id in self.input_batch.req_id_to_index
                )
            )
        )

    def _count_shard_step(self, candidate: bool) -> None:
        """Counts a spec step by verify path and logs the counters every
        _VERIFY_SHARD_LOG_STEPS spec steps."""
        self._shard_steps[0 if candidate else 1] += 1
        if sum(self._shard_steps) % _VERIFY_SHARD_LOG_STEPS == 0:
            self._log_shard_counters()

    def _log_shard_counters(self) -> None:
        import logging

        # Avoid a blocking device-to-host sync on the hot execute_model path
        # unless DEBUG logging is explicitly enabled.
        if logger.isEnabledFor(logging.DEBUG) and self._shard_tie_counts is not None:
            flagged, masked = self._shard_tie_counts.tolist()
            logger.debug(
                "VERIFY_SHARD spec_steps candidate=%d full_logits=%d "
                "tie_flagged_rows=%d masked_rows=%d width=%d",
                self._shard_steps[0],
                self._shard_steps[1],
                flagged,
                masked,
                self._shard_topk,
            )
            return
        logger.info(
            "VERIFY_SHARD spec_steps candidate=%d full_logits=%d width=%d",
            self._shard_steps[0],
            self._shard_steps[1],
            self._shard_topk,
        )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def compute_selected_candidates(
        self, hidden_states: torch.Tensor, indices_do_sample: torch.Tensor
    ) -> torch.Tensor:
        assert self._shard_head_owner is not None
        selected = torch.index_select(hidden_states, 0, indices_do_sample)
        return vocab_shard_verify.shard_candidates(
            self._shard_head_owner, selected, self._shard_topk
        )

    @helper_compile("compute_selected_top_tokens")
    def compute_selected_top_tokens(
        self, hidden_states: torch.Tensor, indices_do_sample: torch.Tensor
    ) -> torch.Tensor:
        # Callers gate on _greedy_top_tokens_this_step, so this only narrows the
        # type; a missing head owner is object state, hence RuntimeError.
        if self._greedy_head_owner is None:
            raise RuntimeError("greedy top-token path requires a greedy head owner")
        selected = torch.index_select(hidden_states, 0, indices_do_sample)
        return greedy_top_tokens.top_tokens(self._greedy_head_owner, selected)

    @helper_compile("compute_top_tokens_from_hidden_states")
    def compute_top_tokens_from_hidden_states(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        # Callers gate on _greedy_top_tokens_this_step, so this only narrows the
        # type; a missing head owner is object state, hence RuntimeError.
        if self._greedy_head_owner is None:
            raise RuntimeError("greedy top-token path requires a greedy head owner")
        return greedy_top_tokens.top_tokens(self._greedy_head_owner, hidden_states)

    @helper_compile("spec_bonus_and_target_logits")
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

    @helper_compile("spec_bonus_and_target_tokens")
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

    @helper_compile("spec_gather_bonus_and_target_logits")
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

    @helper_compile("sample_from_logits")
    def sample_from_logits(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        u: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        all_greedy: bool = False,
        topk_candidates: int = 0,
        apply_topk_topp: bool = True,
    ) -> torch.Tensor:
        """
        Sample with xla-friendly function. This function is to be traced
        separately from `forward` for lighter compilation overhead.
        """
        if all_greedy:
            return torch.argmax(logits, dim=-1, keepdim=True)
        is_greedy = temperatures <= SAMPLING_EPS
        scaled_logits = self._apply_temperature(logits, temperatures)
        if apply_topk_topp:
            masked_logits = apply_top_k_top_p(
                scaled_logits, top_k, top_p, topk_candidates
            )
        else:
            # No request sets top-k/top-p: skip the two 32-step vocabulary
            # bisections (separate graph, warmed in the precompile).
            masked_logits = scaled_logits
        noisy_logits = masked_logits + gumbel_noise_from_uniform(u)
        final_logits = torch.where(is_greedy, logits, noisy_logits)
        return torch.argmax(final_logits, dim=-1, keepdim=True)

    @helper_compile("spec_logprob_row_tokens")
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

    @helper_compile("gather_logprobs")
    def gather_logprobs(
        self, logits: torch.Tensor, sampled_tokens: torch.Tensor
    ) -> LogprobsTensors:
        """
        Gather the top_logprobs with corresponding tokens. Use a fixed number
        of logprobs as an alternative to having multiple pre-compiled graphs.
        Select the number of logprobs actually demanded by each request on CPU.
        """
        return token_id_logprobs.gather_logprobs(
            logits,
            sampled_tokens,
            max_logprobs=self.model_config.max_logprobs,
            include_topk=True,
        )

    @helper_compile("gather_logprobs_for_token_ids")
    def gather_logprobs_for_token_ids(
        self,
        logits: torch.Tensor,
        sampled_tokens: torch.Tensor,
        target_token_ids: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> LogprobsTensors:
        """Gather `[sampled_token, target_token_ids]` logprobs (width `1 + width`)."""
        return token_id_logprobs.gather_logprobs(
            logits,
            sampled_tokens,
            include_topk=False,
            target_token_ids=target_token_ids,
            valid_mask=valid_mask,
        )

    @helper_compile("gather_logprobs_with_token_ids")
    def gather_logprobs_with_token_ids(
        self,
        logits: torch.Tensor,
        sampled_tokens: torch.Tensor,
        target_token_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        use_custom: torch.Tensor,
    ) -> LogprobsTensors:
        """Gather mixed top-k and `logprob_token_ids` logprobs (width `1 + width`)."""
        return token_id_logprobs.gather_logprobs(
            logits,
            sampled_tokens,
            max_logprobs=self.model_config.max_logprobs,
            include_topk=True,
            target_token_ids=target_token_ids,
            valid_mask=valid_mask,
            use_custom=use_custom,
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
    mask them by their zero query length, but a batch-wide maximum (e.g. a
    short-context fast path) read the stale values and could take the scored
    path for a short step.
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


def _pcp_draft_layout_from_sequence_layout_plan(
    plan: SequenceLayoutPlan | None,
) -> PcpDraftLayout | None:
    """Convert a legacy partial SequenceLayoutPlan to a PcpDraftLayout."""
    if plan is None or plan.kind is SequenceLayoutKind.ALL:
        return None
    packed_to_request = plan._packed_to_request_major_token_indices
    request_to_packed = plan._request_major_to_packed_token_indices
    if packed_to_request is None or request_to_packed is None:
        return None
    local_start = int(plan.token_slice.start or 0)
    local_end = int(plan.token_slice.stop)
    return PcpDraftLayout.from_mappings(
        local_to_request_major=packed_to_request[local_start:local_end],
        request_to_packed=request_to_packed,
        local_start=local_start,
        local_end=local_end,
        global_padded_num_tokens=plan.global_padded_num_tokens,
    )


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
