# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
from importlib import metadata as importlib_metadata
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, cast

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
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.rotary_embedding import (
    MRotaryEmbedding,
    RotaryEmbedding,
)
from vllm.model_executor.layers.rotary_embedding.mrope_interleaved import (
    MRotaryEmbeddingInterleaved,
)
from vllm.model_executor.model_loader import get_model_architecture, get_model_loader
from vllm.model_executor.models.interfaces import supports_multimodal
from vllm.multimodal.utils import group_and_batch_mm_kwargs
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.attention.backend import AttentionLayer
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    CircularBufferSpec,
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

from vllm_torchtpu import envs, expert_relayout, gc_policy, utils
from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.compilation.direct_call import DirectCompiled, direct_compile
from vllm_torchtpu.distributed import dp_step
from vllm_torchtpu.distributed import utils as dist_utils
from vllm_torchtpu.distributed.kv_transfer.tpu_connector_stats import (
    TpuKVConnectorStats,
)
from vllm_torchtpu.distributed.pp_wave import PPWave, pp_rank_flags
from vllm_torchtpu.kernels.experimental.batched_rpa import configs as rpa_configs
from vllm_torchtpu.kernels.experimental.batched_rpa import wrapper as rpa_batched
from vllm_torchtpu.kernels.logits_head import PAIR_MAX_ROWS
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
from vllm_torchtpu.layers.adapter.sample import uniform_draws
from vllm_torchtpu.layers.adapter.sample.fused_greedy_head import (
    FusedGreedyHead,
    GreedyTokenIds,
    RowTokenIds,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    SAMPLING_EPS,
    RejectionSampler,
    SampledDrafts,
    gumbel_sample,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    MASK_FLAG_COMBINATIONS,
    masks_in_use,
)
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadata,
    AttentionMetadataBuilderContext,
    stage_block_table_uploads,
    stage_h2d_upload,
    zeros_h2d_source,
)
from vllm_torchtpu.layers.core.sequence_layout import (
    SequenceLayoutKind,
    create_sequence_layout_planner,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.model_loader_patches import runai_metadata_cache
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.platforms.pcp_validation import PcpStaticSupportValidator
from vllm_torchtpu.platforms.tpu_block_size_utils import unified_kv_layout_enabled
from vllm_torchtpu.runner import dsv41_indexer_schedule, dsv41_shared_scoring
from vllm_torchtpu.runner import min_tokens as min_tokens_mask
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
from vllm_torchtpu.runner.stage_timing import RunnerStageTiming
from vllm_torchtpu.runner.structured_decoding_manager import StructuredDecodingManager
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncPreResults,
    AsyncTPUCopyState,
    AsyncTPUModelRunnerOutput,
    SpecLogprobsChunk,
    split_valid_token_ids,
)
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.dspark import DSparkProposer
from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer
from vllm_torchtpu.spec_decode.utils import (
    DraftChunkInputs,
    fit_rows,
    normalize_draft_config,
)
from vllm_torchtpu.tracing.annotation import TraceAnnotation
from vllm_torchtpu.tracing.options import resolve_profile_dir_and_opts
from vllm_torchtpu.tracing.utils import (
    extract_kv_lens_for_tracing,
    extract_request_ids_for_tracing,
)
from vllm_torchtpu.utils import synchronize_device, synchronize_tensors

if TYPE_CHECKING:
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput



@dataclass
class ExecuteModelState:
    scheduler_output: "SchedulerOutput"
    logits_list: list[torch.Tensor | GreedyTokenIds | RowTokenIds]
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


@dataclass(frozen=True)
class PaddedSamplingParams:
    """A chunk's sampling parameters on the device, padded to its logits rows.

    use_top_k and use_top_p say whether any row applies top-k or top-p; the
    samplers take them as static arguments and leave out a search no row uses.
    """

    temperatures: torch.Tensor
    top_k: torch.Tensor
    top_p: torch.Tensor
    use_top_k: bool
    use_top_p: bool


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


_tpu_compile = torch.compile(backend="tpu", fullgraph=True, dynamic=False)
_reset_read_offsets_compiled = _tpu_compile(_reset_read_offsets_impl)
_rollback_offsets_seed_compiled = _tpu_compile(_rollback_offsets_seed_impl)
_rollback_offsets_migrate_compiled = _tpu_compile(_rollback_offsets_migrate_impl)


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


@direct_compile(backend="tpu")
def _pad_indices(indices: torch.Tensor, rows: int) -> torch.Tensor:
    """Row ``indices`` padded with row 0 to ``rows`` of them."""
    return torch.nn.functional.pad(indices, (0, rows - indices.shape[0]))


@direct_compile(backend="tpu")
def _first_rows(logits: torch.Tensor, rows: int) -> torch.Tensor:
    return logits[:rows]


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


def _upload_unchanged(runner, slot: str, values: np.ndarray) -> torch.Tensor:
    """The device copy of small host `values`, uploaded only when they differ
    from the last values uploaded for `slot` by this runner.

    A steady decode batch rebuilds the same per-step index vectors every step;
    each upload is a separate host dispatch on the step's critical path. The
    upload reads a private copy of the values, which `stage_h2d_upload` keeps
    alive until a fence recorded after it has been waited on, so the caller may
    refill its buffer and a replaced copy outlives its transfer. The cache is
    created on first use, so runners built without `__init__` (tests) work.
    """
    cache = runner.__dict__.setdefault("_unchanged_uploads", {})
    entry = cache.get(slot)
    if (
        entry is not None
        and entry[0].dtype == values.dtype
        and entry[0].shape == values.shape
        and np.array_equal(entry[0], values)
    ):
        return entry[1]
    host = values.copy()
    device = stage_h2d_upload(runner, torch.from_numpy(host))
    cache[slot] = (host, device)
    return device


def _previous_step_rows(
    req_ids: list[str | None], req_id_to_index_copy: dict[str, int]
) -> np.ndarray:
    """Each request's row in the previous step's async results, -1 for one the
    previous step did not sample. int64 [len(req_ids)]."""
    assert None not in req_ids
    return np.fromiter(
        (req_id_to_index_copy.get(req_id, -1) for req_id in req_ids),
        dtype=np.int64,
        count=len(req_ids),
    )


def _substitute_placeholder(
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


_substitute_placeholder_token = direct_compile(_substitute_placeholder, backend="tpu")


@direct_compile(backend="tpu")
def _substitute_placeholder_token_and_drafts(
    input_ids: torch.Tensor,
    token_in_tpu_cur_input_indices: torch.Tensor,
    token_in_tpu_pre_next_tokens_indices: torch.Tensor,
    next_tokens: torch.Tensor,
    logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The substitution and `extract_draft_token_ids` on its output, as one
    program: the draft gather is otherwise an eager program of its own."""
    from vllm_torchtpu.runner.tpu_runner_async_output import (
        extract_draft_token_ids,
    )

    input_ids = _substitute_placeholder(
        input_ids,
        token_in_tpu_cur_input_indices,
        token_in_tpu_pre_next_tokens_indices,
        next_tokens,
    )
    drafts = extract_draft_token_ids(input_ids, logits_indices, target_logits_indices)
    return input_ids, drafts


logger = init_logger(__name__)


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


def _spec_warmup_block_plan(
    request_group_counts: list[list[int]], num_blocks: int
) -> list[tuple[list[int], ...]] | None:
    """Assign disjoint request/group ranges, reserving physical null block 0.

    Cache groups share physical storage, so capacity is the sum of all counts.
    Return None before allocating any ranges if the complete plan cannot fit.
    """
    if num_blocks < 1 or any(
        count < 0 for counts in request_group_counts for count in counts
    ):
        raise ValueError(
            "synthetic warmup requires nonnegative counts and a null block"
        )
    if sum(sum(counts) for counts in request_group_counts) > num_blocks - 1:
        return None
    cursor = 1
    plan = []
    for counts in request_group_counts:
        groups = []
        for count in counts:
            groups.append(list(range(cursor, cursor + count)))
            cursor += count
        plan.append(tuple(groups))
    return plan


# A top-k and a top-p that a synthetic warmup request sets to turn on that
# mask's search; any top_k in (0, vocab size) and top_p in (0, 1) would do.
_SPEC_WARMUP_TOP_K = 8
_SPEC_WARMUP_TOP_P = 0.9

# The (greedy, (use_top_k, use_top_p)) sampling of the synthetic requests:
# the greedy path, and the non-greedy path with each pair of mask flags, since
# each pair is a distinct sampler program in the fused verify step.
_SPEC_WARMUP_SAMPLING = ((True, (False, False)),) + tuple(
    (False, flags) for flags in MASK_FLAG_COMBINATIONS
)


def _spec_warmup_sampling_params(
    greedy: bool, mask_flags: tuple[bool, bool]
) -> "SamplingParams":
    """SamplingParams of a synthetic warmup request.

    Non-greedy requests set a top-k and a top-p where mask_flags asks for that
    search, so _build_padded_sampling_params gives the step those flags.
    """
    from vllm.sampling_params import SamplingParams

    if greedy:
        return SamplingParams(temperature=0.0)
    use_top_k, use_top_p = mask_flags
    return SamplingParams(
        temperature=1.0,
        top_k=_SPEC_WARMUP_TOP_K if use_top_k else 0,
        top_p=_SPEC_WARMUP_TOP_P if use_top_p else 1.0,
    )


def _spec_warmup_group_num_blocks(runner: Any, group: Any, max_pos: int) -> int:
    """Return the KV block count a synthetic warmup request needs in ``group``.

    Fixed-capacity groups such as ``CircularBufferSpec`` (e.g. DeepSeek-V4.1's
    compressor state ring, ``block_size=8``) hold 1 block per request for their
    entire lifetime (``max_num_blocks_per_req == 1``), and their worker
    ``BlockTable`` is sized to that cap rather than ``cdiv(max_model_len, gbs)``.
    Block-outer layouts wrap such groups in ``UniformTypeKVCacheSpecs``; the
    cap is read from the wrapped layer spec.
    """
    spec = group.kv_cache_spec
    max_len = min(max_pos, runner.max_model_len)
    g_nblk = cdiv(max_len, int(spec.block_size))
    if isinstance(spec, UniformTypeKVCacheSpecs):
        spec = spec.first_spec
    if isinstance(spec, CircularBufferSpec):
        return min(
            g_nblk,
            int(
                cast(Any, spec).max_num_blocks_per_req(
                    getattr(runner, "vllm_config", None), max_len
                )
            ),
        )
    return g_nblk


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


def _build_kv_connector_output(
    *,
    finished_sending: set[str] | None,
    finished_recving: set[str] | None,
    kv_connector_worker_meta: Any | None,
    invalid_block_ids: set[int],
    invalid_block_group_index: int | None,
    kv_connector_stats: Any | None = None,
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
    return KVConnectorOutput(**kwargs)


# Smallest output size
MIN_NUM_SEQS = 8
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
    """Alias torch.cuda.* to torch.tpu.* during inherited GPUModelRunner init.

    Mirrors vllm/v1/worker/xpu_model_runner.py:_torch_cuda_wrapper. The parent
    GPUModelRunner constructs torch.cuda.Stream/Event for comm and async copy;
    this wrapper makes those resolve to the TPU equivalents (verified present
    on torch.tpu: Stream, Event, current_stream, default_stream, stream,
    set_stream, synchronize, set_device, current_device, device_count).

    The 5 APIs not on torch.tpu are stubbed:
      - mem_get_info -> torch.accelerator.get_memory_info (works on TPU)
      - empty_cache  -> no-op (XLA manages HBM)
      - graph / CUDAGraph / graph_pool_handle -> never reached because we
        disable cudagraphs in __init__ via compilation_config overrides.
    """
    saved = {}
    aliased = (
        "Stream",
        "Event",
        "current_stream",
        "default_stream",
        "stream",
        "set_stream",
        "synchronize",
        "set_device",
        "current_device",
        "device_count",
        "is_available",
    )
    for name in aliased:
        saved[name] = getattr(torch.cuda, name, None)
        setattr(torch.cuda, name, getattr(torch.tpu, name))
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
    # The language model whose vocab-parallel heads compute the target's
    # logits, set after load (`_init_vocab_parallel_logits`).
    _vocab_parallel_model: torch.nn.Module | None = None
    # Shared index scoring of a DeepSeek V4.1 prefill server.
    _shared_scoring: dsv41_shared_scoring.SharedScoring | None = None
    # The target's LM head split over the chip pair, a program of its own, set
    # after load (`_init_logits_head_pair`).
    _paired_logits: DirectCompiled | None = None

    @property
    def _async_drafter(self) -> DFlashProposer | Eagle3Proposer:
        drafter = self.drafter
        assert isinstance(drafter, (DFlashProposer, Eagle3Proposer))
        return drafter

    @property
    def _is_deepseek_v41(self) -> bool:
        return "DeepseekV41ForCausalLM" in (
            self.model_config.hf_config.architectures or []
        )

    @property
    def _is_async_drafter(self) -> bool:
        if not self.speculative_config:
            return False
        return (
            self.speculative_config.use_eagle()
            or self.speculative_config.method == "dflash"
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
        # The parent resolves the multimodal model class, and upstream model
        # modules annotate with ``torch.cuda.Stream | None``. Import them
        # before the wrapper aliases torch.cuda.Stream to the torch.tpu.Stream
        # factory method, which is not a type (google-pytorch/torch_tpu#6158).
        # TODO: drop once torch-tpu ships torch_tpu#6189 (Stream/Event classes).
        get_model_architecture(vllm_config.model_config)
        with _torch_tpu_wrapper():
            super().__init__(vllm_config, device)
        self.sequence_layout_planner = sequence_layout_planner
        _validate_libtpu_version()
        self.is_pooling_model = (
            self.model_config is not None and self.model_config.runner_type == "pooling"
        )

        if self.is_pooling_model:
            from vllm_torchtpu.runner.tpu_pooling import (
                build_pooling_metadata,
                install_tpu_pooling_patches,
            )

            install_tpu_pooling_patches()

            def get_pooling_metadata(batch):
                return build_pooling_metadata(batch, getattr(self, "requests", None))

            from vllm.v1.worker.gpu_input_batch import InputBatch as GPUInputBatch
            from vllm.v1.worker.tpu_input_batch import InputBatch as TPUInputBatch

            TPUInputBatch.get_pooling_metadata = get_pooling_metadata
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
        self._mamba_num_blocks: int | None = None
        # req_id -> physical mamba slot id, plus the free-slot pool. Slots are
        # allocated when a request first appears and returned when it leaves
        # the persistent batch. Keying on req_id (rather than persistent-batch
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
        # True while _dummy_run is executing forward_model so lookback and
        # host Engram capture never read stale self.input_batch state.
        self._in_dummy_run: bool = False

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
        # Spec-decode warmup only: a DP-wide request count every rank claims,
        # so a rank warms its local bucket under a larger peer's draft bucket.
        self._warmup_dp_reqs_floor: int = 0
        self._draft_proposals_needed: bool = True
        self._draft_context_needed: bool = True
        # Whether every rank samples this step's target rows on the vocabulary
        # slices (`_shard_samples_eligible`).
        self._dp_step_shard_samples: bool = False
        self._dp_step_has_encoder_inputs = False
        # The agreement ahead of each step (dp_step.py), created at the first
        # lockstep step; the bound this rank publishes after the open step's
        # launches; and whether a step is open (between _dp_coordinated_step
        # and _dp_end_step) and was agreed ahead.
        self._dp_agreement: dp_step.StepAgreement | None = None
        self._dp_next_bound: dp_step.StepShape | None = None
        self._dp_step_open = False
        self._dp_step_agreed_ahead = False
        # The coordinated step counter (one per _dp_coordinated_step call,
        # identical on every rank) and the dynamic expert re-layout
        # controller the worker arms after warm-up (expert_relayout.py).
        self._dp_step_index: int = 0
        self._expert_relayout: Any = None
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
        # Block-table-derived mamba state: the state-block position each
        # request's state currently lives at, the mamba-group -> raw-pool
        # mapping (built in initialize_kv_cache), and the block-seed copies
        # staged by _prepare_inputs and flushed before the forward.
        self._mamba_state_pos: dict[str, int] = {}
        # SWA bounded replay (DeepSeek-V4.1): the first position each request
        # holds sliding-window KV for, fixed when the scheduler admits it.
        self._replay_starts: dict[str, int] = {}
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
        self._init_num_reqs_caps()
        self._indexer_schedule = (
            dsv41_indexer_schedule.long_first_swaps
            if self._is_deepseek_v41
            and envs.TPU_DEEPSEEK_V41_IMPL == "v2"
            and envs.TPU_DEEPSEEK_V41_INDEXER_SCHEDULE == "long_first"
            else None
        )

        self.sample_from_logits_func = self.sample_from_logits

        # TPU async-scheduling state (passed between execute_model and
        # sample_tokens, mirroring vLLM's async path).
        self.mm_embed_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None
        self.execute_model_state: ExecuteModelState | None = None
        self._pre_async_results: AsyncPreResults | None = None
        # Results whose requests all left the batch, until those requests
        # return or finish.
        self._owed_async_results: list[AsyncPreResults] = []
        # Run by the worker once the warm-up's host memory is released.
        self.after_warmup: list[Callable[[], None]] = []
        self._min_tokens = min_tokens_mask.MinTokensTracker()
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
        # Per-call host sources of non-blocking uploads (block tables, mamba
        # slot ids), kept alive alongside their post-fence release callback
        # until a fence recorded after them has been waited on; see
        # `stage_h2d_upload` and `_record_input_staging_fence`.
        self._unfenced_h2d_sources: list[tuple[torch.Tensor, Callable[[], None]]] = []
        self._fenced_h2d_sources: list[tuple[torch.Tensor, Callable[[], None]]] = []
        self._free_h2d_sources: dict[tuple[int, torch.dtype], list[torch.Tensor]] = {}
        self._registered_h2d_sources: set[int] = set()
        self._cached_query_start_loc: torch.Tensor | None = None
        self._cached_logits_indices: torch.Tensor | None = None
        self._cached_request_distribution: torch.Tensor | None = None

        self.speculative_config = self.vllm_config.speculative_config
        # Maximum query length to be considered a decode.
        self.reorder_batch_threshold = 1
        self.spec_decode_manager = SpeculativeDecodingManager(self)
        self._init_speculative_decoding()
        self.structured_decoding_manager = StructuredDecodingManager(self)
        self.kv_cache_manager = KVCacheManager(self)

        # Dedicated RNG for non-greedy sampling, to keep the draws consistent
        # across a replica's TP ranks (else they diverge -> collective hang).
        self._sampling_generator: torch.Generator | None = None
        self._verify_rng_state: torch.Tensor | None = None
        # This rank's draws for sampling on its vocabulary slice.
        self._shard_rng_state: torch.Tensor | None = None
        self._target_row_params: tuple[tuple, torch.Tensor, torch.Tensor] | None = None
        # JAX Mesh for shard_map ops in TPU kernels. Real DP is vLLM
        # multi-engine DP, so this per-worker mesh only has a model axis.
        self.mesh = self._create_mesh_for_parallelism()
        self.batch_counter = 0

        # Pipeline parallelism: this worker runs one stage's layer slice.
        # Stages before the last hand their hidden states to the next stage
        # instead of sampling; stages after the first take them as input.
        self._pp_is_first, self._pp_is_last = pp_rank_flags(self.parallel_config)
        # Hand-off wave over ICI; built in capture_model, where every stage
        # reaches the same point.
        self._pp_wave: PPWave | None = None
        # A sparse model's shared top-k index table, when this stage's layers
        # cannot all recompute it; set at load time under a pipeline.
        self._pp_topk_buffer: torch.Tensor | None = None
        # Token granule the pipeline chunk scheduler cuts at; set with the
        # extra buckets once the KV block size is final.
        self._pp_chunk_granularity: int | None = None
        # (pairs, bq, bkv) per kernel mode for the batched attention
        # kernel, per (sequences, pages per sequence) it is called with;
        # computed once the KV block size is final.
        self._attention_capacity: dict[
            tuple[int, int], dict[str, tuple[int, int, int]]
        ] = {}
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
        # `_dummy_run` inputs of an idle DP rank, by (tokens, reqs, max-len):
        # at most one per lockstep token bucket, each holding zeroed block
        # tables of num_reqs_max_model_len rows for every KV group.
        self._dp_idle_inputs: dict[tuple[int, int, bool], tuple] = {}
        # Per-key (trailing shape, dtype) of the tensors a stage receives.
        self._pp_intermediate_template: (
            dict[str, tuple[tuple[int, ...], torch.dtype]] | None
        ) = None
        # The step whose KV-connector progress an intermediate stage still
        # owes in sample_tokens.
        self._pp_pending_scheduler_output: SchedulerOutput | None = None

        # Tracks token padding in each step.
        self._token_padding_state: token_padding.TokenPaddingState | None = None
        # Last sampling params per (rows, dtype): host copies of the active
        # rows, the padded device tensors and their host sources
        # (_build_padded_sampling_params).
        self._padded_sampling_params: dict[
            tuple[int, torch.dtype],
            tuple[
                tuple[np.ndarray, ...],
                PaddedSamplingParams,
                tuple[torch.Tensor, ...],
            ],
        ] = {}

        self._init_phased_profiling()
        # The timings reach a metrics sink only through the KV connector's
        # stats (get_finished_kv_transfers); without a connector they would be
        # recorded on the serving thread every step and then discarded.
        self._stage_timing = RunnerStageTiming(
            profiler_rank,
            enabled=self.vllm_config.kv_transfer_config is not None,
        )

    def _init_num_reqs_caps(self) -> None:
        # Pallas SMEM-aware num_reqs caps. DeepSeek-V4.1 v2
        # (TORCH_TPU_DEEPSEEK_V41) gathers KV blocks via SparseCore / VMEM and
        # does not prefetch [max_num_seqs, pages_per_seq] into SMEM.
        uses_rpa_smem_page_table = not (
            self._is_deepseek_v41 and envs.TPU_DEEPSEEK_V41_IMPL == "v2"
        )
        self.num_reqs_most_model_len = (
            min(
                (
                    PallasAttentionBackend.get_max_num_seqs(
                        self.most_model_len, self.block_size
                    )
                    if uses_rpa_smem_page_table
                    else self.max_num_reqs
                ),
                self.max_num_reqs,
                self.max_num_tokens,
            )
            if self.most_model_len is not None
            else None
        )
        self.num_reqs_max_model_len = min(
            (
                PallasAttentionBackend.get_max_num_seqs(
                    self.max_model_len, self.block_size
                )
                if uses_rpa_smem_page_table
                else self.max_num_reqs
            ),
            self.max_num_reqs,
            self.max_num_tokens,
        )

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
        additional_config = self.vllm_config.additional_config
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

    def maybe_wait_for_kv_save(self) -> None:
        if has_kv_transfer_group():
            get_kv_transfer_group().wait_for_save()

    def get_finished_kv_transfers(self, scheduler_output):
        if not has_kv_transfer_group():
            self._stage_timing.take_samples()
            return None, None, None, set(), None, None
        kv_connector = get_kv_transfer_group()
        finished_sending, finished_recving = kv_connector.get_finished(
            scheduler_output.finished_req_ids
        )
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
        )
        if kv_connector_output.is_empty():
            return EMPTY_MODEL_RUNNER_OUTPUT
        output = copy.copy(EMPTY_MODEL_RUNNER_OUTPUT)
        output.kv_connector_output = kv_connector_output
        return output

    def _init_speculative_decoding(self) -> None:
        self.drafter = None
        self.rejection_sampler = None
        if self.speculative_config:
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
        super()._may_reorder_batch(scheduler_output)
        # vLLM refreshes sampling metadata immediately after this hook.
        batch = self.input_batch
        num_reqs = batch.num_reqs
        sharing = self._shared_scoring
        if sharing is not None and sharing.masks is not None:
            # A rank gives the last chunks of this request: they are consumed last,
            # when their ids are back.
            heaviest = dsv41_shared_scoring.heaviest(
                self._computed_and_scheduled(scheduler_output)
            )
            if heaviest not in (None, num_reqs - 1):
                batch.swap_states(heaviest, num_reqs - 1)
        if self._indexer_schedule is None:
            return
        drafts = scheduler_output.scheduled_spec_decode_tokens
        if num_reqs < 2 or len(drafts) < num_reqs:
            return
        from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.tuned import (
            PACKED_FP8_MQA_CONFIG,
        )

        width = PACKED_FP8_MQA_CONFIG.query_tile
        scheduled = scheduler_output.num_scheduled_tokens
        if any(
            req not in drafts or scheduled[req] != width
            for req in batch.req_ids[:num_reqs]
        ):
            return
        lengths = [int(n) + width for n in batch.num_computed_tokens_cpu[:num_reqs]]
        for dst, src in self._indexer_schedule(lengths):
            batch.swap_states(dst, src)

    def _computed_and_scheduled(
        self, scheduler_output: "SchedulerOutput"
    ) -> list[tuple[int, int]]:
        """Every request's computed and scheduled tokens, in batch order."""
        batch = self.input_batch
        return [
            (int(computed), scheduler_output.num_scheduled_tokens[req_id])
            for req_id, computed in zip(
                batch.req_ids[: batch.num_reqs], batch.num_computed_tokens_cpu
            )
        ]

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

        if ctx.staged_block_tables is None:
            # One batched H2D for every group's block table (zero-filled for
            # dummy runs); see `stage_block_table_uploads`.
            stage_block_table_uploads(self, ctx, effective_num_reqs_padded)

        common = SimpleNamespace(num_reqs=effective_num_reqs_padded)
        per_layer_attn_metadata: dict[str, AttentionMetadata] = {}
        for group_list in self.attn_groups:
            for group in group_list:
                built = group.metadata_builders[0].build(
                    common_prefix_len=0,
                    common_attn_metadata=common,
                )
                for layer_name in group.layer_names:
                    per_layer_attn_metadata[layer_name] = built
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
                    group.metadata_builders[0].kv_cache_group_id
                    for group, _ in selected_groups
                },
            )
        common = SimpleNamespace(num_reqs=num_reqs_padded)
        metadata: dict[str, AttentionMetadata] = {}
        for group, selected in selected_groups:
            built = group.metadata_builders[0].build(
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

        Reconciles the req_id->slot map against the live persistent batch:
          * frees slots whose req_id is no longer present (request finished),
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
        live_req_ids = set(self.input_batch.req_id_to_index.keys())
        # Free slots for requests that left the batch.
        for req_id in list(self._mamba_slot_by_req_id.keys()):
            if req_id not in live_req_ids:
                self._free_mamba_slots.append(self._mamba_slot_by_req_id.pop(req_id))
                self._mamba_offset_seeded.discard(req_id)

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
                # New request: take a fresh unique slot. The pool is sized to
                # max_num_reqs + 1, so it can never be exhausted while the
                # batch holds at most max_num_reqs requests.
                slot = self._free_mamba_slots.pop()
                self._mamba_slot_by_req_id[req_id] = slot
            indices[i] = slot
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
        live_req_ids = set(self.input_batch.req_id_to_index.keys())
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
        for i in range(num_reqs):
            row = start_index + i
            req_id = req_ids[row]
            assert req_id is not None
            computed = int(num_computed[row])
            scheduled = scheduler_output.num_scheduled_tokens[req_id]
            curr = (computed + scheduled - 1) // col_stride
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
        window = self._mamba_ckpt_window
        spec_seed = self.mamba_slot_read_offsets is not None and window > 1

        # Keyed by the set of raw buffers a group lives on; groups sharing
        # the same buffers are seeded by one program.
        per_raw: dict[
            tuple[int, ...], tuple[list[torch.Tensor], list[int], list[int]]
        ] = {}
        per_raw_dev: dict[
            tuple[int, ...],
            tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
        ] = {}
        # Manager-level (src, dst) block pairs across mamba groups: without
        # spec decoding the per-block read offsets just follow the state to
        # the request's new state block.
        offset_pairs: list[tuple[int, int]] = []
        spec_dsts: list[int] = []
        for gid, raws in self._mamba_copy_plan:
            bt = self.input_batch.block_table[gid].get_cpu_tensor()
            row_width = bt.shape[1]
            pairs: list[tuple[int, int]] = []
            state_srcs: list[int] = []
            new_owners: list[bool] = []
            ckpt_rows: list[list[int]] = []
            for row, prev, curr in crossings:
                src = int(bt[row, prev])
                dst = int(bt[row, curr])
                if src == dst or src == 0 or dst == 0:
                    continue
                pairs.append((src, dst))
                if spec_seed:
                    state_srcs.append(src)
                    new_owners.append(req_ids[row] not in self._mamba_offset_seeded)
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
                    ckpt_rows.append(row_ckpts)
            if not pairs:
                continue
            if spec_seed:
                dsts_g = [d for _, d in pairs]
                spec_dsts.extend(dsts_g)
                src_t = self._spec_seed_sources(state_srcs, ckpt_rows, new_owners)
                dst_t = stage_h2d_upload(self, torch.tensor(dsts_g, dtype=torch.int32))
                src_t, dst_t = self._expand_pool_split(src_t, dst_t)
                key = tuple(id(raw) for raw in raws)
                entry = per_raw_dev.setdefault(key, (raws, [], []))
                entry[1].append(src_t)
                entry[2].append(dst_t)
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

        for raws, srcs_dev, dsts_dev in per_raw_dev.values():
            src_t = self._pad_dev_to_bucket(torch.cat(srcs_dev))
            dst_t = self._pad_dev_to_bucket(torch.cat(dsts_dev))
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

    def _spec_seed_sources(
        self,
        state_srcs: list[int],
        ckpt_rows: list[list[int]],
        new_owners: list[bool],
    ) -> torch.Tensor:
        """Seed source per crossing: the checkpoint being resumed from.

        `mamba_slot_read_offsets` is device-resident and indexed by block
        id, so which of the window's blocks holds the last accepted token's
        state is only known on device — the choice is a gather there rather
        than a CPU lookup.
        """
        offsets = self.mamba_slot_read_offsets
        assert offsets is not None
        state_t = stage_h2d_upload(self, torch.tensor(state_srcs, dtype=torch.long))
        ckpt_t = stage_h2d_upload(self, torch.tensor(ckpt_rows, dtype=torch.int32))
        off = offsets[state_t].long().clamp_(0, ckpt_t.shape[1] - 1)
        # PD and prefix-cache restores provide committed state in checkpoint 0.
        # A recycled source block can retain another request's MTP offset.
        # The first-forward reset clears the destination, after this source
        # selection, so ignore that stale offset here without mutating the
        # source block (which may be shared). Live requests retain their offset.
        new_owner_t = stage_h2d_upload(self, torch.tensor(new_owners, dtype=torch.bool))
        off = torch.where(new_owner_t, 0, off)
        return ckpt_t.gather(1, off.unsqueeze(1)).squeeze(1)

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

    def _prepare_async_token_substitution_indices(
        self,
        start_index: int,
        num_reqs: int,
        num_scheduled_tokens_per_req: np.ndarray,
        previous_positions: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Input slots the previous step's device tokens fill, and their sources.

        Every scheduled slot of a request the previous step sampled maps, in
        order, to the source span `[position * stride, ...)` of the previous
        step's `[bonus, draft_1..K]` rows (stride 1 + K for spec decode, else
        1). Slots outside this rank's layout slice are dropped.
        """
        empty = np.array([], dtype=np.int32)
        if self._pre_async_results is None or num_reqs == 0:
            return empty, empty
        if previous_positions is None:
            previous_positions = _previous_step_rows(
                self.input_batch.req_ids[start_index : start_index + num_reqs],
                self._pre_async_results.req_id_to_index_copy,
            )

        # 1+K for spec — `[bonus, draft_1..K]`), so a request's source span
        # starts at `position * stride`.
        stride = 1
        if (
            self.speculative_config is not None
            and self._pre_async_results.spec_decode_num_rejected_tokens is not None
        ):
            stride = 1 + self.speculative_config.num_speculative_tokens

        n_sched = np.asarray(num_scheduled_tokens_per_req[:num_reqs], dtype=np.int64)
        span = int(n_sched[0])
        if previous_positions.min() >= 0 and (n_sched == span).all():
            # Steady decode: every request was sampled and schedules 1 + K.
            request_major = np.arange(num_reqs * span)
            sources = (previous_positions[:, None] * stride + np.arange(span)).ravel()
        else:
            keep = previous_positions >= 0
            kept_n = n_sched[keep]
            num_kept = int(kept_n.sum())
            if num_kept == 0:
                return empty, empty
            # Offset of each kept slot inside its request's span.
            offsets = np.arange(num_kept) - np.repeat(
                np.cumsum(kept_n) - kept_n, kept_n
            )
            request_starts = np.cumsum(n_sched) - n_sched
            request_major = np.repeat(request_starts[keep], kept_n) + offsets
            sources = np.repeat(previous_positions[keep] * stride, kept_n) + offsets

        layout_plan = self._last_sequence_layout_plan
        if layout_plan is not None:
            cur = layout_plan.local_indices_for_request_major_tokens(request_major)
            local = cur >= 0
            cur, sources = cur[local], sources[local]
        else:
            cur = request_major
        if cur.size == 0:
            return empty, empty
        return cur.astype(np.int32), sources.astype(np.int32)

    def _apply_async_token_substitution(
        self,
        input_ids: torch.Tensor,
        token_in_tpu_cur_input_indices: np.ndarray,
        token_in_tpu_pre_next_tokens_indices: np.ndarray,
        draft_rows: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply async token substitution if needed.

        With ``draft_rows`` (the spec metadata's final and target logits
        indices), also gather the drafts the target verifies from the
        substituted ids (``extract_draft_token_ids``), in the substitution's
        program where it runs one; else returns None for them.
        """
        from vllm_torchtpu.runner.tpu_runner_async_output import (
            extract_draft_token_ids,
        )

        def with_drafts(ids: torch.Tensor):
            if draft_rows is None:
                return ids, None
            return ids, extract_draft_token_ids(ids, *draft_rows)

        if len(token_in_tpu_cur_input_indices) == 0:
            return with_drafts(input_ids)

        if (
            self._pre_async_results is None
            or self._pre_async_results.next_tokens_tpu is None
        ):
            return with_drafts(input_ids)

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
                    return with_drafts(next_tpu[: len(input_ids)])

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

            cur_input_indices = _upload_unchanged(
                self, "substitution_cur", padded_token_in_tpu_cur_input_indices
            )
            pre_next_tokens_indices = _upload_unchanged(
                self,
                "substitution_pre_next",
                padded_token_in_tpu_pre_next_tokens_indices,
            )

        # The combined program is warmed where the verify's padded logits
        # length equals the input bucket (decode steps); a mixed step whose
        # logits bucket is smaller keeps the separate gather.
        if draft_rows is not None and draft_rows[0].shape == input_ids.shape:
            return _substitute_placeholder_token_and_drafts(
                input_ids,
                cur_input_indices,
                pre_next_tokens_indices,
                self._pre_async_results.next_tokens_tpu,
                *draft_rows,
            )
        return with_drafts(
            _substitute_placeholder_token(
                input_ids,
                cur_input_indices,
                pre_next_tokens_indices,
                self._pre_async_results.next_tokens_tpu,
            )
        )

    def _set_aside_disjoint_async_results(self) -> None:
        """Set aside the previous step's results when this step's batch holds
        none of their requests, so this step reads nothing from them.

        Settling results waits for the device to finish the step that sampled
        them, and every DP rank waits for a rank that does. Only a request that
        comes back needs its tokens on this side, so results wait for that.
        """
        if self._pre_async_results is None:
            return
        current_req_ids = set(self.input_batch.req_ids[: self.input_batch.num_reqs])
        previous_req_ids = self._pre_async_results.req_id_to_index_copy
        if any(req_id in current_req_ids for req_id in previous_req_ids):
            return
        self._owed_async_results.append(self._pre_async_results)
        self._pre_async_results = None

    def _settle_owed_async_results(self, scheduler_output: "SchedulerOutput") -> None:
        """Settle the results of the requests that come back in this step: the
        batch rebuilds a request from its cached tokens."""
        still_owed = []
        for results in self._owed_async_results:
            if any(
                req_id in results.req_id_to_index_copy
                for req_id in scheduler_output.num_scheduled_tokens
            ):
                self._modify_prev_results(results)
            else:
                still_owed.append(results)
        self._owed_async_results = still_owed

    def _forget_async_results(self, req_ids: set[str]) -> None:
        """Drop these requests from the results of earlier steps: they belong to
        freed KV state. Other requests keep their source rows."""
        pending = self._owed_async_results
        if self._pre_async_results is not None:
            pending = [*pending, self._pre_async_results]
        for results in pending:
            for req_id in req_ids:
                results.req_id_to_index_copy.pop(req_id, None)
            results.request_seq_lens = [
                record
                for record in results.request_seq_lens
                if record[3] not in req_ids
            ]
        still_owed = []
        for results in self._owed_async_results:
            if results.req_id_to_index_copy:
                still_owed.append(results)
            else:
                # Its host buffer may not go before the copy lands. It has: a
                # request finishes on the output of this step.
                results.wait_for_copy()
        self._owed_async_results = still_owed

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

    def _prefix_replay_tokens(self) -> int:
        config = self.kv_cache_config
        if config is None:
            return 0
        return max(
            (
                group.kv_cache_spec.prefix_replay_tokens
                for group in config.kv_cache_groups
            ),
            default=0,
        )

    def _record_replay_starts(self, scheduler_output: "SchedulerOutput") -> None:
        """Keep each admitted request's SWA bounded replay start.

        The scheduler rewinds a prefix hit by the replay window and resumes the
        request at the replay start, so a resumed request (sent without the
        field under the V1 runner) starts at its computed-token count.
        """
        if not self._prefix_replay_tokens():
            return
        for new_req in scheduler_output.scheduled_new_reqs:
            if new_req.replay_start:
                assert new_req.replay_start == new_req.num_computed_tokens
                self._replay_starts[new_req.req_id] = new_req.replay_start
        cached = scheduler_output.scheduled_cached_reqs
        for req_id, num_computed in zip(cached.req_ids, cached.num_computed_tokens):
            if req_id in cached.resumed_req_ids and num_computed:
                self._replay_starts[req_id] = num_computed

    def _prepare_lookback_token_ids(self, num_reqs: int) -> torch.Tensor:
        """Upstream's lookback gather, widened on a replayed admission step.

        Upstream reads prompt ids only, since generated slots may hold async
        placeholders. A request resumed at its SWA bounded replay start past
        its prompt has all of its tokens committed on that step, and the SWA
        group holding the older history is not prefix-cached.
        """
        buf = self.lookback_token_ids
        assert buf is not None
        buf.np.fill(-1)
        if num_reqs > 0:
            depth = buf.np.shape[1]
            starts = self.input_batch.num_computed_tokens_cpu[:num_reqs, None]
            pos = starts - np.arange(1, depth + 1)
            limit = self.input_batch.num_prompt_tokens[:num_reqs, None].copy()
            for row, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
                if self._replay_starts.get(req_id) == starts[row, 0]:
                    limit[row, 0] = self.input_batch.num_tokens_no_spec[row]
            valid = (pos >= 0) & (pos < limit)
            rows = np.arange(num_reqs)[:, None]
            ids = self.input_batch.token_ids_cpu[rows, np.clip(pos, 0, None)]
            buf.np[:num_reqs] = np.where(valid, ids, -1)
        # A decoding request's lookback stays -1 once it is past its prompt, so
        # the table rarely changes; the upload copies the host buffer, which
        # the next step refills, before it is issued.
        return _upload_unchanged(self, "lookback_token_ids", buf.np)

    def _update_states(self, scheduler_output: "SchedulerOutput") -> Any:
        invalidated_req_ids = (
            scheduler_output.finished_req_ids
            | (scheduler_output.preempted_req_ids or set())
            | scheduler_output.scheduled_cached_reqs.resumed_req_ids
        )
        for req_id in invalidated_req_ids:
            self._mamba_state_pos.pop(req_id, None)
            self._replay_starts.pop(req_id, None)
        self._mamba_offset_seeded.difference_update(invalidated_req_ids)
        if invalidated_req_ids:
            # Including a finished ID resubmitted in this step.
            self._forget_async_results(invalidated_req_ids)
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
        own_state = self.scheduler_config.async_scheduling and self._pp_is_last
        if own_state:
            self._keep_committed_outputs(scheduler_output)
        result = super()._update_states(base_output)
        if own_state:
            self._keep_committed_counts(scheduler_output)
        self._min_tokens.discard(scheduler_output.finished_req_ids)
        for new_req in scheduler_output.scheduled_new_reqs:
            self._min_tokens.add(new_req.req_id, new_req.sampling_params)
        self._record_replay_starts(scheduler_output)
        # Copy after the base zeroes new blocks (the CoW dst is one of them).
        if use_page_local_copy:
            self._apply_kv_cache_block_copies(copies)
        elif use_dense_copy:
            self._apply_dense_kv_cache_block_copies(copies)
        return result

    def _keep_committed_outputs(self, scheduler_output: "SchedulerOutput") -> None:
        """Rebuild a request that returns to the batch from this side's tokens.

        vLLM rebuilds it from the scheduler's. With more than two steps in
        flight the scheduler may still count the request's last step as
        placeholders, while this side committed that step's tokens before it
        launched the step after the next. Fewer tokens there than here mean
        that the scheduler dropped some, and stand.
        """
        cached = scheduler_output.scheduled_cached_reqs
        in_batch = self.input_batch.req_id_to_index
        for i, req_id in enumerate(cached.req_ids):
            if req_id in in_batch or req_id in cached.resumed_req_ids:
                continue
            outputs = self.requests[req_id].output_token_ids
            if cached.num_output_tokens[i] >= len(outputs):
                cached.num_output_tokens[i] = len(outputs)
                cached.all_token_ids[req_id] = outputs

    def _keep_committed_counts(self, scheduler_output: "SchedulerOutput") -> None:
        """Start a running request at this side's computed-token count.

        The scheduler charges every step it has not resolved in full, so its
        count exceeds the tokens this side committed by the rejected drafts of
        each such step. This side knows all but the last step's, whose count
        the device subtracts (`_prepare_inputs`): its committed tokens plus
        that step's placeholders, less the token still to compute. At vLLM's
        depth of two the counts are equal.
        """
        cached = scheduler_output.scheduled_cached_reqs
        batch = self.input_batch
        for req_id in cached.req_ids:
            if req_id in cached.resumed_req_ids:
                continue
            row = batch.req_id_to_index[req_id]
            committed = int(batch.num_tokens_no_spec[row]) - 1
            if committed < batch.num_computed_tokens_cpu[row]:
                batch.num_computed_tokens_cpu[row] = committed
                self.requests[req_id].num_computed_tokens = committed

    def _modify_prev_results(self, results: AsyncPreResults | None = None) -> None:
        """Commit the sampled tokens of `results`, by default the previous
        step's, over the placeholders of their requests."""
        results = results or self._pre_async_results
        if results is None:
            return

        pre_req_ids = results.req_ids
        pre_request_seq_lens = results.request_seq_lens
        if not pre_request_seq_lens:
            if getattr(results, "copy_state", None) is not None:
                results.wait_for_copy()
            return
        pre_discard_sampled_tokens_req_indices = (
            results.discard_sampled_tokens_req_indices
        )
        # Per-request draft count from the previous step (keyed by the
        # request_seq_lens index); sizes the optimistic-placeholder rollback
        # below. None/absent -> 0 drafts (non-spec or a non-spec mixed chunk).
        pre_num_draft_per_req = results.num_draft_per_req

        pre_next_tokens_cpu = results.wait_for_copy()
        assert pre_next_tokens_cpu is not None

        pre_next_tokens_cpu = pre_next_tokens_cpu[: len(pre_req_ids)]
        max_gen_len = pre_next_tokens_cpu.shape[-1]

        if max_gen_len == 1:
            valid_sampled_token_ids = pre_next_tokens_cpu.tolist()
        else:
            valid_sampled_token_ids, _ = split_valid_token_ids(pre_next_tokens_cpu)

        for i in pre_discard_sampled_tokens_req_indices:
            valid_sampled_token_ids[i].clear()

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

    def _async_spec_source_len(self) -> int:
        """The fixed length of the async-spec substitution source: the max
        stride-(1+K) span, so the next step's substitution keeps one shape."""
        assert self.speculative_config is not None
        return self.max_num_reqs * (1 + self.speculative_config.num_speculative_tokens)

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
            spec_chunk_next_inputs,
        )

        assert drafts is not None, (
            "async spec substitution requires the eagle3 drafts proposed "
            "earlier in sample_tokens"
        )
        drafts_per_chunk = self._drafts_per_chunk(drafts, state.num_reqs_list)
        # Bucketed drafters keep the sampler's padded rows (an exact-count slice
        # would compile a program per request count); others keep exact rows.
        bucketed = getattr(getattr(self, "drafter", None), "bucketed_drafts", False)
        # A lone chunk's source comes out of its program already padded to the
        # bound sample_tokens pads to (no separate pad program).
        pad_to = self._async_spec_source_len() if len(next_tokens_per_chunk) == 1 else 0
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
            num_rejected = None
            if md is not None and envs.TPU_FUSED_SPEC_NEXT_INPUTS:
                src, num_rejected = spec_chunk_next_inputs(
                    nt_chunk,
                    drafts_chunk,
                    md.draft_lengths,
                    chunk_padded_num_reqs,
                    None if bucketed else num_reqs,
                    pad_to,
                )
            else:
                drafts_chunk = fit_rows(drafts_chunk, chunk_padded_num_reqs)
                src = assemble_spec_next_tokens(
                    nt_chunk, drafts_chunk, None if bucketed else num_reqs
                )
            if md is not None:
                if num_rejected is None:
                    num_rejected = compute_num_rejected(
                        nt_chunk, fit_rows(md.draft_lengths, chunk_padded_num_reqs)
                    )
                num_rejected_chunks.append(num_rejected)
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
        if envs.TPU_FUSED_SPEC_NEXT_INPUTS and len(num_rejected_chunks) == 1:
            spec_num_rejected = num_rejected_chunks[0]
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
        elif num_reqs == 1:
            # Fast path for single-request prefill chunk: copy contiguous slice
            # directly without np.repeat / np.concatenate / torch.index_select.
            start_pos = int(self.input_batch.num_computed_tokens_cpu[start_index])
            positions_np = self.positions_np[:total_num_scheduled_tokens]
            np.add(
                start_pos,
                self.arange_np[:total_num_scheduled_tokens],
                out=positions_np,
                casting="unsafe",
            )
            self.input_ids_cpu[:total_num_scheduled_tokens].copy_(
                self.input_batch.token_ids_cpu_tensor[
                    start_index,
                    start_pos : start_pos + total_num_scheduled_tokens,
                ]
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

        # Prepare the attention metadata.
        self.query_start_loc_np[0] = 0
        np.cumsum(
            num_scheduled_tokens_per_req, out=self.query_start_loc_np[1 : num_reqs + 1]
        )
        # Keep padded entries equal to the last valid location so padded
        # requests have zero length instead of a negative q_len.
        self.query_start_loc_np[num_reqs + 1 :] = self.query_start_loc_np[num_reqs]

        self.seq_lens_np[:num_reqs] = (
            self.input_batch.num_computed_tokens_cpu[
                start_index : start_index + num_reqs
            ]
            + num_scheduled_tokens_per_req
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
        local_total_num_scheduled_tokens = layout_plan.local_num_tokens
        local_padded_total_num_scheduled_tokens = layout_plan.local_padded_num_tokens
        local_token_slice = layout_plan.token_slice
        if layout_plan.kind is SequenceLayoutKind.ALL:
            # Zero out to avoid spurious values from prev iteration.
            self.input_ids_cpu[
                total_num_scheduled_tokens:padded_total_num_scheduled_tokens
            ] = 0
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

        previous_positions = None
        # Async spec: seq_lens/positions were advanced optimistically (every
        # draft from the previous step assumed accepted). Subtract the real
        # per-request rejected count on-device, keyed by req position.
        if (
            self.scheduler_config.async_scheduling
            and self.speculative_config
            and self._pre_async_results is not None
            and self._pre_async_results.spec_decode_num_rejected_tokens is not None
        ):
            from vllm_torchtpu.runner.tpu_runner_async_output import (
                subtract_num_rejected_tokens,
                subtract_num_rejected_tokens_fused,
            )

            subtract = (
                subtract_num_rejected_tokens_fused
                if envs.TPU_FUSED_SPEC_NEXT_INPUTS
                else subtract_num_rejected_tokens
            )

            previous_positions = _previous_step_rows(
                self.input_batch.req_ids[start_index : start_index + num_reqs],
                self._pre_async_results.req_id_to_index_copy,
            )
            seq_idx_np = np.full(target_num_reqs, -1, dtype=np.int32)
            pos_idx_np = np.full(padded_total_num_scheduled_tokens, -1, dtype=np.int32)
            seq_idx_np[:num_reqs] = previous_positions
            pos_idx_np[:total_num_scheduled_tokens] = np.repeat(
                previous_positions, num_scheduled_tokens_per_req
            )
            seq_lens, self.position_ids = subtract(
                seq_lens,
                self.position_ids,
                self._pre_async_results.spec_decode_num_rejected_tokens,
                _upload_unchanged(self, "rejected_seq_idx", seq_idx_np),
                _upload_unchanged(self, "rejected_pos_idx", pos_idx_np),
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

        # Prepare token substitution indices
        cur_input_indices, pre_next_tokens_indices = (
            self._prepare_async_token_substitution_indices(
                start_index, num_reqs, num_scheduled_tokens_per_req, previous_positions
            )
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
                        # execute_model gathers them from the substituted ids.
                        drafts_on_device=self.scheduler_config.async_scheduling
                        and len(cur_input_indices) > 0,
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
            request_distribution = self._cached_request_distribution
            assert query_start_loc is not None
            assert logits_indices is not None
            assert request_distribution is not None
        else:
            # Compute and copy to device (first call or shape changed).
            if use_max_model_len:
                bound_reqs = self.num_reqs_max_model_len
            else:
                assert self.num_reqs_most_model_len is not None
                bound_reqs = self.num_reqs_most_model_len
            query_start_loc = _upload_unchanged(
                self, "query_start_loc", self.query_start_loc_np[: bound_reqs + 1]
            )

            if spec_decode_metadata is not None:
                logits_indices = spec_decode_metadata.final_logits_indices
            elif layout_plan.logits_indices_cpu is not None:
                logits_indices = layout_plan.logits_indices_cpu.to(
                    self.device, non_blocking=True
                )
            else:
                # Indices at which we sample (positions of last token in the
                # sequence). Padded to avoid recompiling when `num_reqs` varies.
                logits_indices = (
                    self.query_start_loc_cpu[1 : padded_num_reqs + 1] - 1
                ).to(self.device, non_blocking=True)

            # For the V3 kernel, request_distribution is
            # [decode_end, prefill_end, mixed_end]. We put decode requests first,
            # no dedicated prefill-only bucket, and all remaining requests in
            # mixed mode.
            chunk_num_decode = max(0, min(rpa_num_decode_reqs - start_index, num_reqs))
            self._request_distribution_cpu[0] = chunk_num_decode
            self._request_distribution_cpu[1] = chunk_num_decode
            self._request_distribution_cpu[2] = num_reqs
            request_distribution = _upload_unchanged(
                self, "request_distribution", self._request_distribution_cpu.numpy()
            )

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
        mamba_state_indices = (
            self._build_mamba_state_indices(start_index, num_reqs, target_num_reqs)
            if self._has_mamba_state
            else None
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
                    self._cached_comb_dev = combined.to(self.device, non_blocking=True)
                    self._cached_comb_key = chunk_comb_key
                combined_device = self._cached_comb_dev
            else:
                combined_device = combined.to(self.device, non_blocking=True)
            request_distribution = combined_device[0:3]
            mamba_request_distribution = combined_device[3:6]

        self._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
            num_reqs=num_reqs,
            start_index=start_index,
            use_max_model_len=use_max_model_len,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
            query_start_loc_cpu=(
                tuple(int(v) for v in self.query_start_loc_np[: target_num_reqs + 1])
                if layout_plan.kind is SequenceLayoutKind.ALL
                else None
            ),
            seq_lens_cpu=(
                (
                    tuple(int(v) for v in self.seq_lens_np[:num_reqs])
                    + (0,) * (target_num_reqs - num_reqs)
                )
                if layout_plan.kind is SequenceLayoutKind.ALL
                else None
            ),
            prompt_lens_cpu=(
                (
                    tuple(
                        int(v)
                        for v in self.input_batch.num_prompt_tokens[
                            start_index : start_index + num_reqs
                        ]
                    )
                    + (0,) * (target_num_reqs - num_reqs)
                )
                if layout_plan.kind is SequenceLayoutKind.ALL
                else None
            ),
            replay_starts_cpu=(
                (
                    tuple(
                        self._replay_starts.get(req_id, 0)
                        for req_id in self.input_batch.req_ids[
                            start_index : start_index + num_reqs
                        ]
                    )
                    + (0,) * (target_num_reqs - num_reqs)
                )
                if layout_plan.kind is SequenceLayoutKind.ALL
                else None
            ),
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
            # We need to respect padding when activating LoRA adapters
            padded_num_scheduled_tokens_per_req = np.copy(
                num_scheduled_tokens_per_req
            )  # Copying to avoid accidental state corruption bugs
            padded_num_scheduled_tokens_per_req[-1] += (
                padded_total_num_scheduled_tokens - total_num_scheduled_tokens
            )

            self.set_active_loras(self.input_batch, padded_num_scheduled_tokens_per_req)

        self._collect_mamba_state_seed_copies(scheduler_output, start_index, num_reqs)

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

            if self.model.requires_raw_input_tokens:
                return input_ids, inputs_embeds
            return None, inputs_embeds
        else:
            # For text-only models, we use token ids as input.
            # While it is possible to use embeddings as input just like the
            # multimodal models, it is not desirable for performance since
            # then the embedding layer is not included in the CUDA graph.
            return input_ids, None

    def _dp_lockstep_enabled(self) -> bool:
        # EP combine reduces partial expert outputs across DP engines; those
        # ranks must enter the same collectives with matching token buckets.
        # Non-EP DP engines remain independently schedulable.
        return dp_step.lockstep_enabled(self.parallel_config)

    def _count_input_chunks(self, tokens_per_req: Sequence[int]) -> tuple[int, int]:
        """Match _prepare_inputs chunking without staging any tensors.

        `tokens_per_req` holds each request's scheduled tokens in batch order.
        Returns (num_chunks, max_chunk_reqs). The second value is the exact
        maximum request count of any chunk — a most-model-len chunk holds up
        to num_reqs_most_model_len requests, which can exceed
        num_reqs_max_model_len, so no batch-level clamp is a safe substitute.
        """
        num_reqs = len(tokens_per_req)
        start_index = 0
        num_chunks = 0
        max_chunk_reqs = 0
        while start_index < num_reqs:
            use_max_model_len = self.most_model_len is None
            for i in range(start_index, num_reqs):
                num_tokens = tokens_per_req[i]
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

    def _chunk_samples(
        self, scheduler_output: "SchedulerOutput", start: int, end: int
    ) -> bool:
        """Whether a request of batch rows [start, end) keeps its sampled
        token, by sample_tokens' discard rule."""
        for req_id in self.input_batch.req_ids[start:end]:
            assert req_id is not None
            state = self.requests[req_id]
            count = scheduler_output.num_scheduled_tokens[req_id]
            if state.num_computed_tokens + count >= state.num_tokens:
                return True
        return False

    def _unsampled_logits(self, rows: int) -> torch.Tensor:
        """Zero logits at the precompiled sampling shape (`_dummy_logits`)."""
        return torch.zeros(
            (rows, self.vocab_size), dtype=self._hidden_states_dtype, device=self.device
        )

    def _reaches_prompt_tail(
        self,
        scheduler_output: "SchedulerOutput",
        rows: int,
        skip_single_token: bool = False,
    ) -> bool:
        """Whether a request's scheduled tokens end within its last ``rows``
        prompt tokens or past the prompt. ``skip_single_token`` leaves out
        requests that stop at their first token."""
        for req_id, count in scheduler_output.num_scheduled_tokens.items():
            params = (
                self.requests[req_id].sampling_params if skip_single_token else None
            )
            if params is not None and params.max_tokens == 1:
                continue
            index = self.input_batch.req_id_to_index[req_id]
            end = int(self.input_batch.num_computed_tokens_cpu[index]) + count
            if end > int(self.input_batch.num_prompt_tokens[index]) - rows:
                return True
        return False

    def _needs_draft_proposals(self, scheduler_output: "SchedulerOutput") -> bool:
        """DFlash/DSpark candidates are useful only once a prompt is complete.

        A PD producer never decodes past the prompt: its one sampled token is
        dropped and the consumer drafts for itself. It only needs the draft
        context (`prepare_prefill_handoff`), not a ~0.5 s propose on every
        request's last prefill chunk.
        """
        if not isinstance(self.drafter, DFlashProposer):
            return True
        kv_transfer_config = self.vllm_config.kv_transfer_config
        producer = (
            kv_transfer_config is not None
            and kv_transfer_config.is_kv_producer
            and not kv_transfer_config.is_kv_consumer
        )
        if producer and not self.vllm_config.scheduler_config.async_scheduling:
            return False
        # Async scheduling substitutes the drafts proposed on the final prefill
        # step into the next step. A producer's request that stops at its first
        # token has none, and drafting for it would write draft KV past the
        # prompt into the pages the producer publishes.
        return self._reaches_prompt_tail(
            scheduler_output, 1, skip_single_token=producer
        )

    def _needs_draft_context(self, scheduler_output: "SchedulerOutput") -> bool:
        """Whether this step's draft context rows are ever read.

        A context update writes rows of this step only, and a draft with a
        context window reads only the last ``context_window`` prompt rows
        and later ones.
        """
        if not isinstance(self.drafter, DFlashProposer):
            return True
        window = self.drafter.context_window
        return window is None or self._reaches_prompt_tail(scheduler_output, window)

    def _dp_coordinated_step(
        self,
        local_num_tokens: int,
        local_num_chunks: int,
        local_num_reqs: int = 0,
        has_encoder_inputs: bool = False,
        needs_draft_proposals: bool = True,
        needs_draft_context: bool = True,
        # True for an idle rank (execute_dummy_batch): it must not veto. An
        # all-idle step reduces to True but runs no target chunk (0 chunks).
        shard_samples: bool = True,
        requests: Sequence[tuple[int, int]] = (),
    ) -> "tuple[int | None, int]":
        """Return the DP-wide padded token bucket and forward chunk count.

        Opens the step that `_dp_end_step` closes after its last launch.
        ``requests``: (computed, scheduled) tokens of the batch, for
        `dsv41_shared_scoring`.
        """
        self._draft_proposals_needed = needs_draft_proposals
        self._draft_context_needed = needs_draft_context
        self._dp_step_open = True
        if not self._dp_lockstep_enabled():
            return None, local_num_chunks
        # The model forward below receives the agreed shape explicitly as
        # num_tokens_across_dp, so set_forward_context does not run a second
        # DP synchronization.
        agreement = self._dp_step_agreement()
        sharing = self._shared_scoring
        agreed = agreement.begin(
            dp_step.StepShape.local(
                int(local_num_tokens),
                int(local_num_chunks),
                int(local_num_reqs),
                encoder=has_encoder_inputs,
                proposals=needs_draft_proposals,
                context=needs_draft_context,
                shard=shard_samples,
            ),
            sharing.extra(requests, local_num_chunks) if sharing is not None else (),
        )
        if sharing is not None and agreement.extra:
            sharing.agree(agreement.extra)
        if not agreement.synchronous:
            logger.info_once(
                "DP lockstep: steps are agreed %d steps ahead, by an all-reduce "
                "that runs behind the launches",
                dp_step.AHEAD,
            )
        self._dp_step_agreed_ahead = not agreement.synchronous
        self._dp_step_index += 1
        bucket = _get_padded_token_len(self.num_tokens_paddings, agreed.tokens)
        controller = self._expert_relayout
        if controller is not None:
            # The dynamic expert re-layout's fields (expert_relayout.py) ride
            # the closing all-reduce of the step dp_step.AHEAD steps back.
            controller.on_step(
                self._dp_step_index,
                agreement.relayout,
                phase=expert_relayout.step_phase(
                    bucket,
                    max_tokens=agreed.tokens,
                    min_tokens=agreed.min_tokens,
                    num_chunks=agreed.chunks,
                    max_reqs=agreed.reqs,
                    min_reqs=agreed.min_reqs,
                    max_num_reqs=int(self.max_num_reqs),
                ),
            )
        # Spec-decode draft forwards size themselves off the step's DP-wide
        # max per-chunk request count (see DFlashProposer), riding this same
        # agreement instead of paying the theoretical max bucket or a
        # second collective.
        self._dp_step_max_reqs = max(agreed.reqs, self._warmup_dp_reqs_floor)
        self._dp_step_has_encoder_inputs = agreed.encoder
        self._draft_proposals_needed = agreed.proposals
        self._draft_context_needed = agreed.context
        self._dp_step_shard_samples = agreed.shard
        return bucket, agreed.chunks

    def _dp_end_step(self) -> None:
        """Close the open step after its last launch; idle steps included."""
        if not self._dp_step_open:
            return
        self._dp_step_open = False
        self._dp_step_agreed_ahead = False
        if self._shared_scoring is not None:
            self._shared_scoring.reset()
        # Every rank reaches this point once per step, so a step-cadenced
        # collection lands on all of them at the same step index (at most
        # dp_step.AHEAD steps apart in time) instead of 32 independent pauses,
        # while the device runs the step just launched.
        gc_policy.on_coordinated_step()
        if not self._dp_lockstep_enabled():
            return
        controller = self._expert_relayout
        self._dp_step_agreement().end(
            self._dp_next_bound,
            controller.fields() if controller is not None else (0, 0, 0),
        )

    def _publish_dp_agreed_rows(self, num_tokens: int) -> None:
        """Tell the model, in a step agreed ahead, that every DP rank runs
        each of this forward's stages at `num_tokens` rows."""
        if self._dp_step_agreed_ahead:
            get_forward_context().additional_kwargs[dp_step.AGREED_ROWS] = num_tokens
        if self._shared_scoring is not None:
            self._shared_scoring.publish(self.device)

    def _dp_step_agreement(self) -> dp_step.StepAgreement:
        if self._dp_agreement is None:
            from vllm.distributed.parallel_state import get_dp_group

            group = get_dp_group()
            blocking_reduce = None
            if envs.VLLM_TPU_SHM_DP_ALLREDUCE:
                from vllm_torchtpu.distributed.shm_allreduce import dp_all_reduce_max

                blocking_reduce = functools.partial(
                    dp_all_reduce_max, group=group, site="step_start"
                )
            # vLLM's CPU DP group, or every step on its shared-memory table.
            self._dp_agreement = dp_step.StepAgreement(group.cpu_group, blocking_reduce)
        return self._dp_agreement

    def _dp_bound_next_step(
        self, scheduler_output: "SchedulerOutput"
    ) -> dp_step.StepShape | None:
        """This rank's bound on the lockstep step dp_step.AHEAD steps on
        (dp_step.py), from its scheduler; one without the admission gate
        leaves it unbounded."""
        if not self._dp_lockstep_enabled():
            return None
        return dp_step.next_step_bound(
            getattr(scheduler_output, dp_step.NEXT_STEP_TOKENS, None),
            self.max_num_tokens,
            self._count_input_chunks,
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
        relayout = self._expert_relayout
        if relayout is not None:
            relayout.after_dispatch()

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
        # Phase 2: all DRAFT dummy forwards (num_chunks * K).
        # use_eagle() covers every hidden-state drafter, dflash included.
        spec = self.speculative_config
        if num_chunks > 0 and spec is not None and spec.use_eagle():
            drafter = self._async_drafter
            if isinstance(drafter, DFlashProposer) and not self._draft_proposals_needed:
                if self._draft_context_needed:
                    drafter.run_dp_dummy_context(num_chunks)
            else:
                drafter.run_dp_dummy_draft(num_chunks)

    def _dp_num_tokens_across_dp(self, num_tokens: int) -> torch.Tensor | None:
        if not self._dp_lockstep_enabled():
            return None
        return torch.full(
            (utils.get_dp_size(self.parallel_config),),
            num_tokens,
            dtype=torch.int32,
            device="cpu",
        )

    @torch.no_grad()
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
        if self._owed_async_results:
            self._settle_owed_async_results(scheduler_output)
        # Update cached state
        self._update_states(scheduler_output)
        self._set_aside_disjoint_async_results()
        # Published after this step's launches, by this step or, on a step
        # with nothing scheduled, by the idle step that runs instead.
        self._dp_next_bound = self._dp_bound_next_step(scheduler_output)
        if scheduler_output.total_num_scheduled_tokens == 0:
            if not has_kv_transfer_group():
                return EMPTY_MODEL_RUNNER_OUTPUT
            # Even for a zero-token step and if DP lockstep is enabled, we must
            # still execute the KV coordination logic so the background ZMQ/SHM
            # threads can start KV transfer in disaggregated serving. This is
            # safe to do for a zero-token step since no collectives are
            # triggered.
            return self.kv_connector_no_forward(scheduler_output, self.vllm_config)
        if self._pcp_enabled and self._mtp_enabled:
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
                        "PCP + MTP only supports prefill and the first output "
                        "token; refusing decode/verify for "
                        f"request {req_id!r}: num_computed_tokens={num_computed}, "
                        f"num_scheduled_tokens={num_tokens}, "
                        f"num_prompt_tokens={num_prompt}. "
                        "Set SamplingParams(max_tokens=1) at the service entry."
                    )
        num_decode_reqs, num_windowed_reqs = self._reorder_batch_for_rpa(
            scheduler_output
        )
        local_num_chunks, local_max_chunk_reqs = self._count_input_chunks(
            [
                scheduler_output.num_scheduled_tokens[req_id]
                for req_id in self.input_batch.req_ids[: self.input_batch.num_reqs]
            ]
        )
        self._dp_target_bucket, target_num_chunks = self._dp_coordinated_step(
            scheduler_output.total_num_scheduled_tokens,
            local_num_chunks,
            local_num_reqs=local_max_chunk_reqs,
            has_encoder_inputs=bool(scheduler_output.scheduled_encoder_inputs),
            needs_draft_proposals=self._needs_draft_proposals(scheduler_output),
            needs_draft_context=self._needs_draft_context(scheduler_output),
            shard_samples=self._shard_samples_eligible(
                scheduler_output, local_num_chunks
            ),
            requests=self._computed_and_scheduled(scheduler_output),
        )
        self._dp_step_num_chunks = target_num_chunks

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

            # Async spec: the drafts the target verifies live in the substituted
            # input_ids (host input_ids_cpu holds placeholders), so re-source the
            # rejection sampler's draft_token_ids from the device.
            draft_rows = None
            if (
                self.scheduler_config.async_scheduling
                and spec_decode_metadata is not None
                and len(cur_input_indices) > 0
            ):
                draft_rows = (
                    spec_decode_metadata.final_logits_indices,
                    spec_decode_metadata.target_logits_indices,
                )
            input_ids, device_drafts = self._apply_async_token_substitution(
                self.input_ids, cur_input_indices, pre_next_tokens_indices, draft_rows
            )
            if device_drafts is not None:
                assert spec_decode_metadata is not None
                spec_decode_metadata.draft_token_ids = device_drafts
            # Metadata built with drafts_on_device holds an empty placeholder.
            assert (
                spec_decode_metadata is None
                or spec_decode_metadata.draft_token_ids.numel() > 0
            ), "drafts_on_device metadata without device drafts"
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
                self._publish_dp_agreed_rows(num_tokens_padded)
                hidden_states, aux_hidden_states = self.forward_model(
                    input_ids=input_ids,
                    positions=self.position_ids,
                    inputs_embeds=inputs_embeds,
                    intermediate_tensors=intermediate_tensors,
                )
            # The dynamic expert re-layout's device legs go behind this
            # step's launches (expert_relayout.py), never ahead of them.
            relayout = self._expert_relayout
            if relayout is not None:
                relayout.after_dispatch()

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

                # Slice to this chunk's request window. When the batch runs as a
                # single chunk this is a no-op ([0:num_reqs]); with multiple
                # chunks, unsliced metadata would not match the cursor below.
                pooling_metadata = self.input_batch.get_pooling_metadata()[
                    start_index : start_index + num_reqs
                ]
                # num_scheduled_tokens_np, seq_lens_cpu for this chunk
                req_ids = self.input_batch.req_ids[start_index : start_index + num_reqs]
                num_scheduled_tokens_np = np.array(
                    [
                        scheduler_output.num_scheduled_tokens[req_id]
                        for req_id in req_ids
                    ],
                    dtype=np.int32,
                )
                total_scheduled_tokens = int(num_scheduled_tokens_np.sum())
                unpadded_hidden_states = hidden_states[:total_scheduled_tokens]

                num_scheduled_tokens_cpu = torch.from_numpy(num_scheduled_tokens_np)
                seq_lens_cpu = (
                    self.input_batch.num_computed_tokens_cpu_tensor[
                        start_index : start_index + num_reqs
                    ]
                    + num_scheduled_tokens_cpu
                )
                pooling_metadata.build_pooling_cursor(
                    num_scheduled_tokens_np=num_scheduled_tokens_np,
                    seq_lens_cpu=seq_lens_cpu,
                    device=self.device,
                )
                pooler_output = self.model.pooler(
                    hidden_states=unpadded_hidden_states,
                    pooling_metadata=pooling_metadata,
                )
                pooler_output_list.append(pooler_output)
            else:
                sample_hidden_states = (
                    sequence_layout_planner.maybe_select_logits_hidden_states(
                        hidden_states, layout_plan, logits_indices
                    )
                )
                # A chunk of partial prefills only: sample_tokens discards
                # each token it samples, so it samples zeros, not the head;
                # a paired head runs anyway, as the chip-mate waits in it.
                samples = self._logits_paired(num_tokens_padded) or self._chunk_samples(
                    scheduler_output, start_index, end_index
                )
                if sample_hidden_states is None:
                    hidden_states = sequence_layout_planner.finalize_hidden_states(
                        hidden_states,
                        layout_plan,
                    )
                    if not samples:
                        logits = self._unsampled_logits(logits_indices.shape[0])
                    elif self._can_use_fused_greedy_head(
                        scheduler_output, spec_decode_metadata, logits_indices.shape[0]
                    ):
                        logits = GreedyTokenIds(
                            self.compute_selected_greedy_ids(
                                hidden_states, logits_indices
                            )
                        )
                    else:
                        logits = self._compute_target_output(
                            hidden_states,
                            logits_indices,
                            spec_decode_metadata,
                            start_index,
                            num_reqs,
                        )
                else:
                    if not samples:
                        logits = self._unsampled_logits(sample_hidden_states.shape[0])
                    elif self._can_use_fused_greedy_head(
                        scheduler_output,
                        spec_decode_metadata,
                        sample_hidden_states.shape[0],
                    ):
                        logits = GreedyTokenIds(
                            self.compute_greedy_ids(sample_hidden_states)
                        )
                    else:
                        logits = self._compute_target_output(
                            sample_hidden_states,
                            None,
                            spec_decode_metadata,
                            start_index,
                            num_reqs,
                        )

            logits_list.append(logits)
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
            # Its last launch is behind it, and an executor need not call
            # sample_tokens on a stage that samples nothing.
            self._dp_end_step()
            return None
        self.execute_model_state = ExecuteModelState(
            scheduler_output=scheduler_output,
            logits_list=logits_list,
            pooler_output_list=pooler_output_list,
            num_reqs_list=num_reqs_list,
            spec_decode_metadata_list=spec_decode_metadata_list,
            draft_chunks=draft_chunks,
            mamba_state_indices_list=mamba_state_indices_list,
        )

        if self.is_pooling_model:
            return self.sample_tokens(None)
        return None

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

    def _get_verify_rng_state(self) -> torch.Tensor:
        """The fused non-greedy verify's generator state (``uniform_draws``).

        Seeded lazily from ``model_config.seed``, like the sampling generator,
        and replaced by the state each verify returns, so TP ranks stay in
        lockstep the same way.
        """
        if self._verify_rng_state is None:
            self._verify_rng_state = torch.from_numpy(
                uniform_draws.initial_state(int(self.model_config.seed or 0))
            ).to(self.device)
        return self._verify_rng_state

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

    def _fused_verify_drafts(
        self,
        logits: torch.Tensor,
        md: SpecDecodeMetadata,
        cur_start_idx: int,
        cur_end_idx: int,
    ) -> SampledDrafts | None:
        """The sampled drafts' distribution when the chunk verifies them in
        one program (``sample_and_verify``), else None: a request filters
        with top-k / top-p (the accept test would need filtered rows of p and
        q), or the drafter has no single-chunk cache to read."""
        params = self._build_padded_sampling_params(
            cur_start_idx,
            cur_end_idx,
            logits,
            padded_num_reqs=md.bonus_logits_indices.shape[0],
        )
        if params.use_top_k or params.use_top_p:
            return None
        return self.drafter.sampled_drafts(
            self.input_batch.req_ids[cur_start_idx:cur_end_idx],
            md.draft_lengths_cpu,
            md.draft_token_ids,
        )

    def _sample_spec_verify_chunk(
        self,
        logits: torch.Tensor | GreedyTokenIds | RowTokenIds,
        md: SpecDecodeMetadata,
        grammar_output: "GrammarOutput | None",
        scheduler_output: "SchedulerOutput",
        cur_start_idx: int,
        cur_end_idx: int,
        all_greedy: bool,
        sampling_generator: torch.Generator | None,
        min_toks: min_tokens_mask.MinTokensState | None = None,
    ) -> torch.Tensor:
        """Bonus-token sampling + draft rejection for one spec-verify chunk.

        Returns the rejection sampler's [num_reqs, 1 + num_spec_tokens]
        selected tokens for the chunk.
        """
        min_toks = min_toks or {}
        min_tokens_rows = None
        if min_toks and any(cur_start_idx <= i < cur_end_idx for i in min_toks):
            assert isinstance(logits, torch.Tensor), (
                "greedy IDs chosen below min_tokens"
            )
            draft_lengths = md.draft_lengths_cpu[: cur_end_idx - cur_start_idx]
            if grammar_output is None:
                logits = self._mask_min_tokens(
                    logits,
                    min_tokens_mask.verify_logits_rows(
                        min_toks, cur_start_idx, draft_lengths.tolist()
                    ),
                    min_toks,
                )
            else:
                min_tokens_rows = min_tokens_mask.verify_rows(
                    min_toks, cur_start_idx, draft_lengths.tolist()
                )
        params: PaddedSamplingParams | None = None
        if isinstance(logits, GreedyTokenIds):
            assert all_greedy and grammar_output is None
        if isinstance(logits, RowTokenIds):
            assert self.rejection_sampler is not None
            assert grammar_output is None
            assert all_greedy or self.rejection_sampler.synthetic_mode
        if isinstance(logits, RowTokenIds) and self.rejection_sampler.synthetic_mode:
            assert self.speculative_config is not None
            next_tokens, self._verify_rng_state = (
                self.rejection_sampler.synthetic_from_head_ids(
                    md.draft_token_ids,
                    md.draft_lengths,
                    logits.token_ids,
                    md.bonus_logits_indices,
                    md.target_logits_indices,
                    md.segment_ids,
                    md.group_indices,
                    self.speculative_config.num_speculative_tokens,
                    self._get_verify_rng_state(),
                )
            )
            return next_tokens
        head_ids = not isinstance(logits, torch.Tensor)
        drafts = None
        if (
            getattr(self.drafter, "fused_verify", False)
            and grammar_output is None
            and not (all_greedy or head_ids)
        ):
            drafts = self._fused_verify_drafts(logits, md, cur_start_idx, cur_end_idx)
        if (all_greedy or head_ids) and grammar_output is None:
            assert self.rejection_sampler is not None
            assert self.speculative_config is not None
            accept_u = (
                torch.rand(
                    md.draft_token_ids.shape,
                    dtype=torch.float32,
                    device=md.draft_token_ids.device,
                    generator=sampling_generator,
                )
                if self.rejection_sampler.synthetic_mode
                else None
            )
            if not isinstance(logits, torch.Tensor):
                # Row selection runs inside the validation program.
                return self.rejection_sampler.greedy_from_head_ids(
                    draft_token_ids=md.draft_token_ids,
                    num_draft_tokens=md.draft_lengths,
                    head_token_ids=logits.token_ids,
                    bonus_indices=md.bonus_logits_indices,
                    target_indices=md.target_logits_indices,
                    segment_ids=md.segment_ids,
                    group_indices=md.group_indices,
                    max_draft_tokens=self.speculative_config.num_speculative_tokens,
                    accept_u=accept_u,
                )
            bonus_token_ids, target_token_ids = self.spec_bonus_and_target_token_ids(
                logits, md.bonus_logits_indices, md.target_logits_indices
            )
            return self.rejection_sampler.greedy_from_token_ids(
                draft_token_ids=md.draft_token_ids,
                num_draft_tokens=md.draft_lengths,
                target_token_ids=target_token_ids,
                bonus_token_ids=bonus_token_ids,
                segment_ids=md.segment_ids,
                group_indices=md.group_indices,
                max_draft_tokens=self.speculative_config.num_speculative_tokens,
                accept_u=accept_u,
            )
        elif grammar_output is None and (
            drafts is not None or not getattr(self.drafter, "sampled_draft", False)
        ):
            assert isinstance(logits, torch.Tensor)
            assert self.rejection_sampler is not None
            assert self.speculative_config is not None
            params = self._build_padded_sampling_params(
                cur_start_idx,
                cur_end_idx,
                logits,
                padded_num_reqs=md.bonus_logits_indices.shape[0],
            )
            next_tokens, self._verify_rng_state = (
                self.rejection_sampler.sample_and_verify(
                    logits,
                    md.bonus_logits_indices,
                    md.target_logits_indices,
                    md.draft_token_ids,
                    md.draft_lengths,
                    md.segment_ids,
                    md.group_indices,
                    self.speculative_config.num_speculative_tokens,
                    params.temperatures,
                    params.top_k if params.use_top_k else None,
                    params.top_p if params.use_top_p else None,
                    self._get_verify_rng_state(),
                    drafts,
                )
            )
            return next_tokens
        else:
            # Grammar-masked chunks (the masks apply between the gather and
            # the samplers) and sampled DSpark drafts outside the fused verify
            # (verified against their draft distribution) keep the separate
            # programs.
            assert isinstance(logits, torch.Tensor)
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
                bonus_logits = self._mask_min_tokens(bonus_logits, bonus_rows, min_toks)
            if all_greedy:
                bonus_token_ids = self._greedy_sample(bonus_logits).view(-1)
            else:
                params = self._build_padded_sampling_params(
                    cur_start_idx, cur_end_idx, bonus_logits
                )
                bonus_u = torch.rand_like(
                    bonus_logits, dtype=torch.float32, generator=sampling_generator
                )
                bonus_token_ids = self.sample_from_logits_func(
                    bonus_logits,
                    params.temperatures,
                    bonus_u,
                    params.top_k,
                    params.top_p,
                    all_greedy=False,
                    use_top_k=params.use_top_k,
                    use_top_p=params.use_top_p,
                ).view(-1)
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
        assert params is not None
        recover_u = torch.rand_like(
            target_logits, dtype=torch.float32, generator=sampling_generator
        )
        # Sampled DSpark drafts (draft_sample_method="probabilistic"): verify
        # against the draft distribution the tokens were drawn from.
        draft_logits = draft_valid = None
        if getattr(self.drafter, "sampled_draft", False):
            draft_rows = self.drafter.sampled_draft_rows(
                self.input_batch.req_ids[cur_start_idx:cur_end_idx],
                md.draft_lengths_cpu,
                md.draft_token_ids,
            )
            if draft_rows is not None:
                draft_logits, draft_valid = draft_rows
        return self.rejection_sampler(
            draft_token_ids=md.draft_token_ids,
            num_draft_tokens=md.draft_lengths,
            target_logits=target_logits,
            bonus_token_ids=bonus_token_ids,
            segment_ids=md.segment_ids,
            group_indices=md.group_indices,
            max_draft_tokens=self.speculative_config.num_speculative_tokens,
            temperatures=params.temperatures[md.segment_ids],
            top_k=params.top_k[md.segment_ids],
            top_p=params.top_p[md.segment_ids],
            accept_u=accept_u,
            recover_u=recover_u,
            do_sampling=True,
            draft_logits=draft_logits,
            draft_valid=draft_valid,
            use_top_k=params.use_top_k,
            use_top_p=params.use_top_p,
        )

    def sample_tokens(
        self, grammar_output: "GrammarOutput | None"
    ) -> ModelRunnerOutput | AsyncTPUModelRunnerOutput:
        output = self._sample_tokens(grammar_output)
        # The step's last launch (the draft) is behind it.
        self._dp_end_step()
        return output

    def _sample_tokens(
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
        min_toks = self._min_tokens_batch_state()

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
        assert not min_toks or not any(
            isinstance(logits, GreedyTokenIds) for logits in state.logits_list
        ), "greedy IDs chosen with a request below min_tokens"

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
        elif is_spec_step:
            cur_start_idx = 0
            all_greedy = self.input_batch.all_greedy
            for logits, num_reqs, md, mamba_indices in zip(
                state.logits_list,
                state.num_reqs_list,
                state.spec_decode_metadata_list,
                mamba_idx_list,
            ):
                cur_end_idx = cur_start_idx + num_reqs
                if md is not None:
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
                            min_toks,
                        )
                    combined_selected_tokens.append(next_tokens)
                    combined_selected_tokens_real_lens.append(num_reqs)
                    next_tokens_per_chunk.append(next_tokens)
                    self._update_mamba_slot_read_offsets(
                        mamba_indices, next_tokens, num_reqs
                    )
                    if needs_logprobs:
                        assert isinstance(logits, torch.Tensor)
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
                    assert isinstance(logits, torch.Tensor)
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
                    # Preserve raw logprobs before applying the stop-token mask.
                    logprob_logits = logits
                    if min_toks:
                        logits = self._mask_min_tokens(
                            logits,
                            min_tokens_mask.plain_rows(
                                min_toks, cur_start_idx, cur_end_idx
                            ),
                            min_toks,
                        )
                    with self._stage_timing.stage("sample"):
                        if all_greedy:
                            selected = self._greedy_sample(logits)
                        else:
                            params = self._build_padded_sampling_params(
                                cur_start_idx, cur_end_idx, logits
                            )
                            u = torch.rand_like(
                                logits,
                                dtype=torch.float32,
                                generator=sampling_generator,
                            )
                            selected = self.sample_from_logits_func(
                                logits,
                                params.temperatures,
                                u,
                                params.top_k,
                                params.top_p,
                                all_greedy=False,
                                use_top_k=params.use_top_k,
                                use_top_p=params.use_top_p,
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
                                tensors=self.gather_logprobs(logprob_logits, selected),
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
                assert isinstance(logits, torch.Tensor)
                # Non-spec step (prefill / plain decode): reset the mamba
                # read offsets so the next step resumes from the group base.
                self._update_mamba_slot_read_offsets(mamba_indices, None, num_reqs)
                if grammar_output is not None:
                    logits = self.structured_decoding_manager.mask_logits(
                        logits, grammar_output, cur_start_idx, cur_end_idx
                    )
                # Preserve raw logprobs before applying the stop-token mask.
                logprob_logits = logits
                if min_toks:
                    logits = self._mask_min_tokens(
                        logits,
                        min_tokens_mask.plain_rows(
                            min_toks, cur_start_idx, cur_end_idx
                        ),
                        min_toks,
                    )
                with self._stage_timing.stage("sample"):
                    if all_greedy:
                        selected_token_ids = self._greedy_sample(logits)
                    else:
                        params = self._build_padded_sampling_params(
                            cur_start_idx, cur_end_idx, logits
                        )
                        u = torch.rand_like(
                            logits, dtype=torch.float32, generator=sampling_generator
                        )
                        selected_token_ids = self.sample_from_logits_func(
                            logits,
                            params.temperatures,
                            u,
                            params.top_k,
                            params.top_p,
                            all_greedy=all_greedy,
                            use_top_k=params.use_top_k,
                            use_top_p=params.use_top_p,
                        )
                # NOTE (NickLucche) Use the original logits (before any penalties or
                # temperature scaling) for the top-k logprobs. We can't enforce it
                # due to recompilations outside torch.compiled code, so just make
                # sure `sample_from_logits` does not modify the logits in-place.
                logprobs = (
                    self.gather_logprobs(logprob_logits, selected_token_ids)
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

        logprobs = []
        if needs_logprobs and len(combined_logprobs) and request_seq_lens:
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

        next_tokens_tpu = None
        copy_state = None
        if combined_selected_tokens and (request_seq_lens or spec_logprobs_chunks):
            with self._stage_timing.stage("sampled_token_d2h"):
                copy_state = AsyncTPUCopyState.from_device_chunks(
                    combined_selected_tokens,
                    combined_selected_tokens_real_lens,
                    spec_logprobs=spec_logprobs_chunks,
                )

        if self.scheduler_config.async_scheduling:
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
        context_only_draft = (
            self._is_async_drafter
            and isinstance(self.drafter, DFlashProposer)
            and not self._draft_proposals_needed
        )
        if self._is_async_drafter and combined_selected_tokens:
            if context_only_draft:
                assert isinstance(self.drafter, DFlashProposer)
                if self._draft_context_needed:
                    with self._stage_timing.stage("draft_context_update"):
                        self.drafter.prepare_prefill_handoff()
            elif is_spec_step:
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
                    device_seed = [sel.view(-1) for sel in combined_selected_tokens]
                else:
                    device_seed = torch.cat(
                        [
                            sel.view(-1)[:n]
                            for sel, n in zip(
                                combined_selected_tokens,
                                combined_selected_tokens_real_lens,
                            )
                        ]
                    )
                with self._stage_timing.stage("draft_propose"):
                    eagle3_drafts = self.spec_decode_manager.propose_draft_token_ids(
                        sampled_token_ids=[],
                        discard_sampled_tokens_req_indices=discard_sampled_tokens_req_indices,
                        num_rejected_tokens_np=None,
                        scheduler_output=scheduler_output,
                        return_device=is_async,
                        device_seed=device_seed,
                    )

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
            )
            else _build_kv_connector_output(
                finished_sending=finished_sending,
                finished_recving=finished_recving,
                kv_connector_worker_meta=kv_worker_meta,
                invalid_block_ids=invalid_block_ids,
                invalid_block_group_index=invalid_block_group_index,
                kv_connector_stats=kv_connector_stats,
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
            elif (
                self._is_async_drafter
                and next_tokens_tpu_chunks
                and not context_only_draft
            ):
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
            if next_tokens_tpu_chunks and (
                request_seq_lens or spec_num_rejected is not None
            ):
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
                    bound = self._async_spec_source_len()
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

        pooler_output: list[torch.Tensor | None] = []
        if self.is_pooling_model:
            for out in state.pooler_output_list:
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

    @runai_metadata_cache()
    def load_model(self) -> None:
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
        self._init_fused_greedy_head()
        self._init_vocab_parallel_logits()
        self._init_engram_column_parallel()
        self._init_output_projection_pairs()
        self._init_q_projection_pairs()
        self._init_shared_scoring()
        self._init_logits_head_pair()
        if self._is_deepseek_v41:
            depth = getattr(model, "token_lookback_depth", 0)
            self.lookback_token_ids = (
                self._make_buffer(self.max_num_reqs, depth, dtype=torch.int32)
                if depth
                else None
            )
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
            self._truncate_rope_caches()
        if envs.TPU_ROPE_CACHE_ROW_MAJOR:
            runner_utils.relayout_rope_caches(self.model)
        runner_utils.relayout_rope_tables(self.model)
        if envs.TPU_MOE_HASH_TABLE_ROW_MAJOR:
            runner_utils.relayout_hash_tables(self.model)

        # If using eagle3/mtp or dflash speculative decoding, load the draft model and
        # share the target's embeddings / LM head (if the draft requires it).
        if self._is_async_drafter:
            self._async_drafter.load_model(self.model)
            draft_model = getattr(self._async_drafter, "draft_model", None)
            if draft_model is not None:
                # Draft layers own compact RoPE tables too; executables are
                # compiled against row-major tables, so a {0,1} draft table
                # fails at launch with RuntimeProgramInputMismatch.
                runner_utils.relayout_rope_tables(draft_model)
                self._init_draft_projection_pairs(draft_model)
                self._init_draft_logits_head_pair(draft_model)

        # After the drafter: an MTP draft re-reads the target checkpoint.
        from vllm_torchtpu.model_loader_patches import evict_loaded_weights_page_cache

        evict_loaded_weights_page_cache()

        # Ensure attention custom ops exist before any compile/inference path,
        self._initialize_pallas_kernels()

        self._init_token_padding_state()

    def _init_token_padding_state(self) -> None:
        """Allocate the runner-side mask only for MoE layers that read it.

        A fused EP layer derives its mask in-graph from the stage's attention
        metadata, so allocating the persistent buffer for it only buys the
        per-step host allocation and H2D copy of `TokenPaddingState.update`.
        Layers on the legacy routing path still need the buffer.
        """
        from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase

        from vllm_torchtpu.layers.adapter.fused_moe_ep import fused_moe_ep_supported

        uses_runner_mask = any(
            isinstance(getattr(module, "quant_method", None), FusedMoEMethodBase)
            and not fused_moe_ep_supported(getattr(module, "quant_method", None))
            for module in self.model.modules()
        )
        if envs.TPU_MOE_SKIP_PADDED_TOKENS and uses_runner_mask:
            self._token_padding_state = token_padding.TokenPaddingState.create(
                self.max_num_tokens, self.device
            )
            token_padding.set_padding_state(self._token_padding_state)
        else:
            self._token_padding_state = None
            token_padding.set_padding_state(None)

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
        kv_cache_initialized = self.kv_cache_config is not None
        profiling = profile_prefix is not None

        # An idle DP participant's padding forward reads the same inputs every
        # step: build them, and stage their zeroed block tables, once per shape.
        idle_key = (
            (num_tokens, num_reqs, use_max_model_len)
            if dp_lockstep and not profiling and kv_cache_initialized
            else None
        )
        cached = self._dp_idle_inputs.get(idle_key) if idle_key else None
        if cached is None:
            built = self._dummy_run_inputs(
                num_tokens,
                num_reqs,
                num_blocks,
                use_max_model_len,
                dp_lockstep,
                profile_prefix,
            )
            if idle_key is not None:
                self._dp_idle_inputs[idle_key] = built
            input_ids, position_ids, per_layer_attn_metadata, _ = built
        else:
            (
                input_ids,
                position_ids,
                per_layer_attn_metadata,
                self._attn_metadata_builder_ctx,
            ) = cached
        inputs_embeds = None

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
            set_forward_context(
                per_layer_attn_metadata,
                self.vllm_config,
                # Startup warmup has real padded model rows too. Passing zero
                # makes DP metadata describe an empty batch, while model-local
                # collectives (e.g. sharded embeddings) consume this bucket.
                num_tokens=num_tokens if self._dp_lockstep_enabled() else 0,
                num_tokens_across_dp=self._dp_num_tokens_across_dp(num_tokens),
            ),
            set_vllm_model_wrapper_context(
                mesh=self.mesh,
                vllm_config=self.vllm_config,
                kv_cache_bundle=self._kv_cache_bundle,
            ),
        ):
            self._publish_dp_agreed_rows(num_tokens)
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
            prev_in_dummy_run = self._in_dummy_run
            self._in_dummy_run = True
            try:
                out, _ = self.forward_model(
                    input_ids=input_ids,
                    positions=position_ids,
                    inputs_embeds=inputs_embeds,
                    intermediate_tensors=intermediate_tensors,
                )
            finally:
                self._in_dummy_run = prev_in_dummy_run
            if isinstance(out, IntermediateTensors):
                if through_handoff:
                    # The output leaves padded to the hand-off buffer; it is
                    # submitted without waiting, as between serving steps.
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
                self._pp_wave.end_forward(None, num_tokens)
            if dp_lockstep:
                # Idle DP engines must issue the same TP logits collective as
                # busy engines before the next DP synchronization; with the
                # vocab-parallel head, at the busy ranks' row count.
                dp_rows = self._dp_logits_rows(0)
                if dp_rows is None:
                    # The S1 vocab-parallel head pairs its collectives by row
                    # count too (_vocab_parallel_rows).
                    _idx = torch.zeros(
                        self._vocab_parallel_rows() or num_reqs,
                        dtype=torch.int32,
                        device=out.device,
                    )
                    _ = self._selected_logits(out, _idx)
                elif self._dp_step_shard_samples:
                    # Rows at temperature 0: greedy, nothing sampled. Distinct
                    # zero tensors, as precompiled: an alias would recompile.
                    _idx = torch.zeros(dp_rows, dtype=torch.int32, device=out.device)
                    _drafts = torch.zeros_like(_idx)
                    _, self._shard_rng_state = self.compute_tokens_vocab_parallel(
                        out,
                        _idx,
                        dp_rows,
                        torch.zeros((2, dp_rows), dtype=torch.int32, device=out.device),
                        _drafts,
                        self._get_shard_rng_state(),
                    )
                else:
                    _idx = torch.zeros(dp_rows, dtype=torch.int32, device=out.device)
                    _ = self.compute_logits_vocab_parallel(out, _idx, dp_rows)
            if not dp_lockstep:
                synchronize_tensors(out)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._hidden_states_dtype = out.dtype
        return elapsed_ms if profiling else None

    def _dummy_run_inputs(
        self,
        num_tokens: int,
        num_reqs: int,
        num_blocks: int,
        use_max_model_len: bool,
        dp_lockstep: bool,
        profile_prefix: int | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        dict[str, AttentionMetadata],
        AttentionMetadataBuilderContext | None,
    ]:
        """Token ids, positions, per-layer attention metadata and the builder
        context (installed on the runner; None before the KV cache exists) of
        one `_dummy_run` batch."""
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
            # Warmup and idle DP ranks own no request: every row is padding,
            # as the padding state below records. Their zero block tables
            # point at block 0, the null page of every cache group; under
            # block-outer packing layers of different dtypes share it, so a
            # dummy KV write there reads back as nonfinite values in other
            # layers. Empty requests read and write no cache rows.
            actual_num_reqs = 0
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
        seq_lens_cpu = torch.full((num_reqs,), int(profiling), dtype=torch.int32)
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
                # An idle DP participant has no decoder replay rows. Missing
                # host metadata means startup warmup to CED, which would force
                # every peer to run the entire bucket through the decoder.
                # Keep warmup/profiling full-sized; serving idle ranks contribute
                # zero and still join the decoder bucket required by busy peers.
                query_start_loc_cpu=(
                    (0,) * (num_reqs + 1) if dp_lockstep and not profiling else None
                ),
                seq_lens_cpu=(0,) * num_reqs if dp_lockstep and not profiling else None,
                prompt_lens_cpu=(0,) * num_reqs
                if dp_lockstep and not profiling
                else None,
                replay_starts_cpu=(0,) * num_reqs
                if dp_lockstep and not profiling
                else None,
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
            ctx = self._attn_metadata_builder_ctx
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
            ctx = None
        return input_ids, position_ids, per_layer_attn_metadata, ctx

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
        block_aligned = (
            self._has_mamba_state and self.cache_config.mamba_cache_mode == "align"
        )
        granularity = chunk_granularity(
            self.cache_config.block_size, self.max_num_tokens, block_aligned
        )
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
        points = profile_points(
            self.num_tokens_paddings, self.max_num_tokens, self.max_model_len, schedule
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
            samples.append((int(tokens), int(prefix), float(ms)))
        logger.info(
            "Pipeline step profile (%d points, %.1f s): %s",
            len(samples),
            time.perf_counter() - started,
            ", ".join(f"{t}+{p}: {ms:.1f} ms" for t, p, ms in samples),
        )
        granularity = self._pp_chunk_granularity
        assert granularity is not None
        return {
            "granularity": int(granularity),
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

    @torch.no_grad()
    def _precompile_compute_selected_logits(self) -> None:
        # The target heads only run under no_grad (execute_model, _dummy_run)
        # and dynamo guards on grad mode: a head compiled with grad enabled
        # is traced and loaded again on its first serving call, every rank.
        hsize = self.model_config.get_hidden_size()
        logits_shapes = self._vocab_parallel_logits_shapes()
        with self._precompile_timed("compute_selected_logits"):
            for num_tokens in self.num_tokens_paddings:
                dummy_hidden = torch.zeros(
                    (num_tokens, hsize),
                    dtype=self._hidden_states_dtype,
                ).to(self.device)
                if self._logits_paired(num_tokens):
                    for rows in sorted(
                        {*self.num_reqs_paddings, *self.num_tokens_paddings}
                    ):
                        if rows > num_tokens:
                            break
                        indices = torch.zeros(rows, dtype=torch.int32).to(self.device)
                        synchronize_tensors(
                            self._selected_logits(dummy_hidden, indices)
                        )
                        logger.info(
                            "  -- num_tokens: %d, logits rows: %d, chip pair",
                            num_tokens,
                            rows,
                        )
                    continue
                for rows, padded in logits_shapes:
                    indices = torch.zeros(rows, dtype=torch.int32).to(self.device)
                    out = self.compute_selected_logits(
                        dummy_hidden, indices, padded_rows=padded
                    )
                    synchronize_tensors(out)
                    logger.info(
                        "  -- num_tokens: %d, logits rows: %d, padded: %d",
                        num_tokens,
                        rows,
                        padded,
                    )
                if logits_shapes:
                    continue
                for num_reqs in self.num_reqs_paddings:
                    indices = torch.zeros(num_reqs, dtype=torch.int32).to(self.device)
                    out = self.compute_selected_logits(dummy_hidden, indices)
                    synchronize_tensors(out)
                    logger.info(
                        "  -- num_tokens: %d, num_seqs: %d", num_tokens, num_reqs
                    )
                    if num_reqs >= min(num_tokens, self.max_num_reqs):
                        break
        if self._vocab_parallel_model is not None:
            self._precompile_compute_logits_vocab_parallel()

    @torch.no_grad()
    def _precompile_compute_logits_vocab_parallel(self) -> None:
        """Every (hidden bucket, local rows, DP-wide rows) the vocab-parallel
        head can see. Each call runs the head's collectives, so every rank
        runs this same sequence."""
        assert self._vocab_parallel_model is not None
        heads = self._vocab_parallel_model.vocab_parallel_heads
        hsize = self.model_config.get_hidden_size()
        dp_rows_ladder = [
            r for r in self.num_tokens_paddings if heads.supports_target_rows(r)
        ]
        # Local rows: padded request counts (non-spec) or logits counts (spec).
        local_ladder = sorted({*self.num_reqs_paddings, *self.num_tokens_paddings})
        # Rows sampled on the slices are spec logits counts (`_compute_target_output`).
        samples = self.rejection_sampler is not None and self._samples_on_slices()
        with self._precompile_timed("compute_logits_vocab_parallel"):
            for num_tokens in self.num_tokens_paddings:
                dummy_hidden = torch.zeros(
                    (num_tokens, hsize), dtype=self._hidden_states_dtype
                ).to(self.device)
                for dp_rows in dp_rows_ladder:
                    for rows in local_ladder:
                        # An idle rank's replay selects dp_rows rows of any
                        # bucket; a busy rank's rows fit its bucket.
                        if rows > dp_rows or (rows > num_tokens and rows != dp_rows):
                            continue
                        indices = torch.zeros(rows, dtype=torch.int32).to(self.device)
                        out = self.compute_logits_vocab_parallel(
                            dummy_hidden, indices, dp_rows
                        )
                        synchronize_tensors(out)
                        if samples and rows in self.num_tokens_paddings:
                            synchronize_tensors(
                                self._precompile_tokens_vocab_parallel(
                                    dummy_hidden, indices, dp_rows
                                )
                            )
                        logger.info(
                            "  -- num_tokens: %d, rows: %d, DP-wide rows: %d",
                            num_tokens,
                            rows,
                            dp_rows,
                        )
            if not _get_sequence_layout_planner_for_runner(
                self
            ).uses_selected_logits_hidden_states:
                return
            # Rows the layout planner selected inside the model.
            for dp_rows in dp_rows_ladder:
                for rows in local_ladder:
                    if rows > dp_rows:
                        continue
                    dummy_hidden = torch.zeros(
                        (rows, hsize), dtype=self._hidden_states_dtype
                    ).to(self.device)
                    out = self.compute_logits_vocab_parallel(
                        dummy_hidden, None, dp_rows
                    )
                    synchronize_tensors(out)
                    if samples and rows in self.num_tokens_paddings:
                        synchronize_tensors(
                            self._precompile_tokens_vocab_parallel(
                                dummy_hidden, None, dp_rows
                            )
                        )

    def _precompile_tokens_vocab_parallel(
        self, hidden: torch.Tensor, indices: torch.Tensor | None, dp_rows: int
    ) -> torch.Tensor:
        """One `compute_tokens_vocab_parallel` variant; the draw state it
        returns is dropped, leaving the serving stream where it was."""
        rows = hidden.shape[0] if indices is None else indices.shape[0]
        tokens, _ = self.compute_tokens_vocab_parallel(
            hidden,
            indices,
            dp_rows,
            torch.zeros((2, rows), dtype=torch.int32).to(self.device),
            torch.zeros(rows, dtype=torch.int32).to(self.device),
            self._get_shard_rng_state(),
        )
        return tokens

    @torch.no_grad()
    def _precompile_compute_logits_from_hidden_states(self) -> None:
        hsize = self.model_config.get_hidden_size()
        shapes = self._vocab_parallel_logits_shapes() or [
            (num_reqs, None) for num_reqs in self.num_reqs_paddings
        ]
        with self._precompile_timed("compute_logits_from_hidden_states"):
            for rows, padded in shapes:
                dummy_hidden = torch.zeros(
                    (rows, hsize),
                    dtype=self._hidden_states_dtype,
                ).to(self.device)
                out = self.compute_logits_from_hidden_states(
                    dummy_hidden, padded_rows=padded
                )
                synchronize_tensors(out)
                logger.info("  -- num_seqs: %d, padded: %s", rows, padded)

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
        if self.speculative_config is None or (self._pcp_enabled and self._mtp_enabled):
            return []
        max_target_rows = (
            self.structured_decoding_manager.target_grammar_bitmask_cpu.shape[0]
        )
        return [n for n in self.num_tokens_paddings if n <= max_target_rows]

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
                variants = [(True, True, True)] + [
                    (False, use_top_k, use_top_p)
                    for use_top_k, use_top_p in MASK_FLAG_COMBINATIONS
                ]
                for all_greedy, use_top_k, use_top_p in variants:
                    out = self.sample_from_logits_func(
                        dummy_logits,
                        dummy_temperatures,
                        dummy_u,
                        dummy_top_k,
                        dummy_top_p,
                        all_greedy=all_greedy,
                        use_top_k=use_top_k,
                        use_top_p=use_top_p,
                    )
                    synchronize_tensors(out)
                if (
                    self._is_deepseek_v41
                    and self.parallel_config.tensor_parallel_size == 1
                ):
                    # Exercise the same eager producer and greedy consumer as a
                    # discarded partial-prefill step at each padded request size.
                    synchronize_tensors(
                        self._greedy_sample(self._unsampled_logits(num_reqs))
                    )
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
        next_lens = list(self.num_reqs_paddings)
        if self._is_async_drafter:
            assert self.speculative_config is not None
            next_lens.append(
                self.max_num_reqs * (1 + self.speculative_config.num_speculative_tokens)
            )
        with self._precompile_timed("substitute_placeholder_token"):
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
                    if self._is_async_drafter:
                        # The spec step's variant, which also gathers the
                        # drafts at the verify's padded logits length.
                        # Two tensors: the call key tells aliased args apart.
                        logits_rows, target_rows = (
                            torch.zeros(num_tokens, dtype=torch.int32).to(self.device)
                            for _ in range(2)
                        )
                        out = _substitute_placeholder_token_and_drafts(
                            input_ids,
                            cur_input_indices,
                            pre_next_tokens_indices,
                            next_tokens,
                            logits_rows,
                            target_rows,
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
        ``_greedy_rejection_sample_from_token_ids``, prelude
        ``spec_bonus_and_target_token_ids``) and non-greedy (``do_sampling=True``
        -> ``_random_rejection_sample_with_segment``, prelude
        ``spec_gather_bonus_and_target_logits``). Which one runs is decided per
        step by ``input_batch.all_greedy`` and ``grammar_output``, so both are
        reachable and must be pre-compiled here; the greedy + structured-output
        combination additionally warms the full-logits greedy sampler. The
        non-greedy graph is warmed once per MASK_FLAG_COMBINATIONS entry, since
        each step passes whether any row applies top-k and top-p as static
        arguments.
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
            if self._fused_greedy_head is not None:
                rows = self._fused_greedy_head.rows
                hidden = torch.zeros(
                    (rows, self.model_config.get_hidden_size()),
                    dtype=self._hidden_states_dtype,
                    device=self.device,
                )
                indices = torch.arange(rows, dtype=torch.int32, device=self.device)
                synchronize_tensors(self.compute_selected_greedy_ids(hidden, indices))
                synchronize_tensors(self.compute_greedy_ids(hidden))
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
                    if not self._spec_verify_bucket_reachable(num_tokens, num_reqs):
                        continue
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
                    if self._samples_on_slices() or (
                        self._fused_greedy_head is not None
                        and num_tokens == self._fused_greedy_head.rows
                    ):
                        logger.info(
                            "Rejection warmup: stage=head_ids rows=%d reqs=%d",
                            num_tokens,
                            num_reqs,
                        )
                        # The fused head's int32 [rows] IDs; the row selection
                        # and validation compile as one program.
                        # Match runtime's distinct inputs to avoid an alias guard.
                        head_token_ids = torch.zeros_like(draft_token_ids)
                        synchronize_tensors(
                            self.rejection_sampler.greedy_from_head_ids(
                                draft_token_ids=draft_token_ids,
                                num_draft_tokens=draft_lengths,
                                head_token_ids=head_token_ids,
                                bonus_indices=bonus_logits_indices,
                                target_indices=target_logits_indices,
                                segment_ids=segment_ids,
                                group_indices=group_indices,
                                max_draft_tokens=k,
                                accept_u=(
                                    warm_accept_u
                                    if self.rejection_sampler.synthetic_mode
                                    else None
                                ),
                            )
                        )
                    if (
                        self._samples_on_slices()
                        and self.rejection_sampler.synthetic_mode
                    ):
                        # Slice-sampled row tokens under synthetic acceptance;
                        # the returned state is dropped (serving stream kept).
                        out, _ = self.rejection_sampler.synthetic_from_head_ids(
                            draft_token_ids,
                            draft_lengths,
                            torch.zeros_like(draft_token_ids),
                            bonus_logits_indices,
                            target_logits_indices,
                            segment_ids,
                            group_indices,
                            k,
                            self._get_verify_rng_state(),
                        )
                        synchronize_tensors(out)
                    # --- greedy verify path (do_sampling=False) ---
                    logger.info(
                        "Rejection warmup: stage=greedy_ids rows=%d reqs=%d",
                        num_tokens,
                        num_reqs,
                    )
                    bonus_token_ids, target_token_ids_warm = (
                        self.spec_bonus_and_target_token_ids(
                            dummy_logits, bonus_logits_indices, target_logits_indices
                        )
                    )
                    out = self.rejection_sampler.greedy_from_token_ids(
                        draft_token_ids=draft_token_ids,
                        num_draft_tokens=draft_lengths,
                        target_token_ids=target_token_ids_warm,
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
                    # --- non-greedy verify path (do_sampling=True) ---
                    logger.info(
                        "Rejection warmup: stage=gather_logits rows=%d reqs=%d",
                        num_tokens,
                        num_reqs,
                    )
                    bonus_logits_ng, target_logits_ng = (
                        self.spec_gather_bonus_and_target_logits(
                            dummy_logits, bonus_logits_indices, target_logits_indices
                        )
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
                    warm_bonus_temps = torch.ones(
                        (num_reqs, 1), dtype=self._hidden_states_dtype
                    ).to(self.device)
                    warm_bonus_top_k = torch.zeros((num_reqs, 1), dtype=torch.int32).to(
                        self.device
                    )
                    warm_bonus_top_p = torch.ones(
                        (num_reqs, 1), dtype=torch.float32
                    ).to(self.device)
                    warm_bonus_u = torch.zeros(
                        (num_reqs, self.vocab_size), dtype=torch.float32
                    ).to(self.device)
                    # Grammar masks are applied before greedy reduction.
                    logger.info(
                        "Rejection warmup: stage=grammar_greedy rows=%d reqs=%d",
                        num_tokens,
                        num_reqs,
                    )
                    grammar_out = self.rejection_sampler(
                        draft_token_ids=draft_token_ids,
                        num_draft_tokens=draft_lengths,
                        target_logits=target_logits_ng,
                        bonus_token_ids=self._greedy_sample(bonus_logits_ng).view(-1),
                        segment_ids=segment_ids,
                        group_indices=group_indices,
                        max_draft_tokens=k,
                        accept_u=(
                            warm_accept_u
                            if self.rejection_sampler.synthetic_mode
                            else None
                        ),
                    )
                    synchronize_tensors(grammar_out)
                    for use_top_k, use_top_p in MASK_FLAG_COMBINATIONS:
                        logger.info(
                            "Rejection warmup: stage=random rows=%d reqs=%d "
                            "top_k=%s top_p=%s",
                            num_tokens,
                            num_reqs,
                            use_top_k,
                            use_top_p,
                        )
                        # The bonus token comes from sample_from_logits, as in
                        # _sample_spec_verify_chunk: int64, unlike the greedy
                        # prelude's int32 IDs.
                        sampled_bonus_ids = self.sample_from_logits_func(
                            bonus_logits_ng,
                            warm_bonus_temps,
                            warm_bonus_u,
                            warm_bonus_top_k,
                            warm_bonus_top_p,
                            all_greedy=False,
                            use_top_k=use_top_k,
                            use_top_p=use_top_p,
                        ).view(-1)
                        out = self.rejection_sampler(
                            draft_token_ids=draft_token_ids,
                            num_draft_tokens=draft_lengths,
                            target_logits=target_logits_ng,
                            bonus_token_ids=sampled_bonus_ids,
                            segment_ids=segment_ids,
                            group_indices=group_indices,
                            max_draft_tokens=k,
                            temperatures=warm_temps,
                            top_k=warm_top_k,
                            top_p=warm_top_p,
                            accept_u=warm_accept_u,
                            recover_u=warm_recover_u,
                            do_sampling=True,
                            draft_logits=None,
                            draft_valid=None,
                            use_top_k=use_top_k,
                            use_top_p=use_top_p,
                        )
                        synchronize_tensors(out)
                        if not getattr(self.drafter, "sampled_draft", False):
                            continue
                        logger.info(
                            "Rejection warmup: stage=random_sampled_draft rows=%d "
                            "reqs=%d top_k=%s top_p=%s",
                            num_tokens,
                            num_reqs,
                            use_top_k,
                            use_top_p,
                        )
                        out = self.rejection_sampler(
                            draft_token_ids=draft_token_ids,
                            num_draft_tokens=draft_lengths,
                            target_logits=target_logits_ng,
                            bonus_token_ids=sampled_bonus_ids,
                            segment_ids=segment_ids,
                            group_indices=group_indices,
                            max_draft_tokens=k,
                            temperatures=warm_temps,
                            top_k=warm_top_k,
                            top_p=warm_top_p,
                            accept_u=warm_accept_u,
                            recover_u=warm_recover_u,
                            do_sampling=True,
                            draft_logits=torch.zeros(
                                (num_tokens, self.vocab_size), dtype=torch.bfloat16
                            ).to(self.device),
                            draft_valid=torch.ones(num_tokens, dtype=torch.bool).to(
                                self.device
                            ),
                            use_top_k=use_top_k,
                            use_top_p=use_top_p,
                        )
                        synchronize_tensors(out)
                    # The single-program non-greedy verify (no grammar, no
                    # sampled drafts), whose sampling params are per request.
                    if not getattr(self.drafter, "sampled_draft", False):
                        logger.info(
                            "Rejection warmup: stage=sample_and_verify rows=%d reqs=%d",
                            num_tokens,
                            num_reqs,
                        )
                        warm_req_temps = torch.zeros(
                            (num_reqs, 1), dtype=self._hidden_states_dtype
                        ).to(self.device)
                        warm_req_top_k = torch.zeros(
                            (num_reqs, 1), dtype=torch.int32
                        ).to(self.device)
                        warm_req_top_p = torch.ones(
                            (num_reqs, 1), dtype=torch.float32
                        ).to(self.device)
                        # The verify returns the next state; dropping it here
                        # leaves the serving stream where it was.
                        warm_rng_state = self._get_verify_rng_state()
                        for use_top_k, use_top_p in MASK_FLAG_COMBINATIONS:
                            out, _ = self.rejection_sampler.sample_and_verify(
                                dummy_logits,
                                bonus_logits_indices,
                                target_logits_indices,
                                draft_token_ids,
                                draft_lengths,
                                segment_ids,
                                group_indices,
                                k,
                                warm_req_temps,
                                warm_req_top_k if use_top_k else None,
                                warm_req_top_p if use_top_p else None,
                                warm_rng_state,
                                None,
                            )
                            synchronize_tensors(out)
                    # Sampled drafts verified in one program (no top-k /
                    # top-p): one per shape of the drafter's cache.
                    if getattr(self.drafter, "fused_verify", False):
                        logger.info(
                            "Rejection warmup: stage=fused_sampled_verify rows=%d "
                            "reqs=%d",
                            num_tokens,
                            num_reqs,
                        )
                        warm_req_temps = torch.zeros(
                            (num_reqs, 1), dtype=self._hidden_states_dtype
                        ).to(self.device)
                        for drafts in self.drafter.dummy_sampled_drafts(num_tokens):
                            out, _ = self.rejection_sampler.sample_and_verify(
                                dummy_logits,
                                bonus_logits_indices,
                                target_logits_indices,
                                draft_token_ids,
                                draft_lengths,
                                segment_ids,
                                group_indices,
                                k,
                                warm_req_temps,
                                None,
                                None,
                                self._get_verify_rng_state(),
                                drafts,
                            )
                            synchronize_tensors(out)
                    logger.info(
                        "  -- padded_logits_length: %d, num_seqs: %d",
                        num_tokens,
                        num_reqs,
                    )
                    if num_reqs >= min(num_tokens, self.max_num_reqs):
                        break

    def _precompile_sampling_subgraphs(self) -> None:
        """Compile sampling-path subgraphs so their bottom-HBM reservations
        are visible to vLLM's available-memory probe in profile_run."""
        if not self._pp_is_last:
            # Only the last stage holds the lm_head and samples.
            return
        self._precompile_compute_selected_logits()
        if _get_sequence_layout_planner_for_runner(
            self
        ).uses_selected_logits_hidden_states:
            self._precompile_compute_logits_from_hidden_states()
        self._precompile_structured_decoding()
        self._precompile_min_tokens_mask()
        self._precompile_sample_from_logits()
        self._precompile_gather_logprobs()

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
            self._pp_wave = PPWave(
                self.device, self.max_num_tokens, self._pp_intermediate_template
            )
            self._pp_wave.warmup()
        if self.enforce_eager:
            return
        with self.maybe_setup_dummy_loras(self.lora_config):
            with (
                self._precompile_timed("model backbone"),
                set_current_vllm_config(self.vllm_config),
            ):
                self._precompile_backbone()

            self._precompile_sampling_subgraphs()
            self._precompile_mamba_rollback_helpers()

            # Precompile multimodal vision encoder graphs
            self.encoder_cudagraph_manager = maybe_create_mm_encoder_manager(
                self.vllm_config, self.device, self.model
            )
            if self.encoder_cudagraph_manager is not None:
                with self._precompile_timed("multimodal vision encoder"):
                    self.encoder_cudagraph_manager.precompile_vision_encoder()

            # Warm the drafter's forward + sampling subgraphs at every
            # bucket shape it may see at runtime.
            if self._is_async_drafter:
                self._async_drafter.precompile()
                if self._pcp_enabled and self._mtp_enabled:
                    logger.info(
                        "Skipping rejection replay and decode/verify warmup "
                        "for prefill-only PCP MTP K1"
                    )
                    self._warmup_pcp_mtp_prefill()
                else:
                    self._precompile_rejection_sampler()
                    self._precompile_spec_logprobs()
                    # The isolated precompiles above emit standalone fused
                    # programs; the real per-step propose+verify+sampling
                    # dispatch fuses them differently, so the first real
                    # request would otherwise compile new graphs. Warm those
                    # through the real two-phase spec-decode path.
                    self._warmup_spec_decode()

    def _warmup_pcp_mtp_prefill(self) -> None:
        """Warm the real PCP MTP K1 prefill proposal and nothing else.

        The real path may fail once while its draft forward is being cold
        compiled. Run one bounded retry during startup so no live request
        becomes the compiler probe.

        This lifecycle is intentionally separate from ``_warmup_spec_decode``:
        a prefill-only producer must never synthesize decode/verify work.
        """
        if not envs.SPEC_WARMUP:
            return
        if self.enforce_eager or not self._is_async_drafter:
            return
        P = min(int(self.num_tokens_paddings[0]), self.max_model_len)
        n0 = self.num_xla_graphs
        with (
            _suspend_kv_transfer_group(),
            self._precompile_timed("PCP MTP real prefill warmup"),
        ):
            if not self._warmup_one_pcp_mtp_prefill(P, quiet=True):  # noqa: SIM102 (retry)
                if not self._warmup_one_pcp_mtp_prefill(P):
                    raise RuntimeError(
                        "PCP MTP prefill warmup failed after retry; refusing "
                        "to start a producer whose first live proposal would "
                        "hit the same failure"
                    )
        logger.info(
            "PCP MTP prefill warmup compiled %d graphs", self.num_xla_graphs - n0
        )

    def _warmup_one_pcp_mtp_prefill(self, P: int, quiet: bool = False) -> bool:
        """Run one synthetic PCP prefill through target sampling + K1 propose."""
        from vllm.sampling_params import SamplingParams
        from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

        rid = "__pcp_mtp_warmup__"
        max_pos = min(self.max_model_len, P + 1)
        assert self.kv_cache_config is not None
        top = int(self.kv_cache_config.num_blocks)
        group_counts = [
            _spec_warmup_group_num_blocks(self, group, max_pos)
            for group in self.kv_cache_config.kv_cache_groups
        ]
        block_plan = _spec_warmup_block_plan([group_counts], top)
        if block_plan is None:
            raise RuntimeError(
                "PCP MTP prefill warmup has not enough KV blocks for its "
                f"synthetic request: num_blocks={top}, required={1 + sum(group_counts)}"
            )
        block_ids_per_group = block_plan[0]

        attempt_succeeded = True
        try:
            request = NewRequestData(
                req_id=rid,
                prompt_token_ids=[0] * P,
                mm_features=[],
                sampling_params=SamplingParams(temperature=0.0),
                pooling_params=None,
                block_ids=block_ids_per_group,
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
                    "PCP MTP prefill warmup P=%d first attempt failed; retrying once.",
                    P,
                    exc_info=True,
                )
            else:
                logger.exception("PCP MTP prefill warmup P=%d retry failed", P)
        finally:
            cleanup_succeeded = self._warmup_spec_decode_cleanup(rid)

        if not cleanup_succeeded:
            raise RuntimeError(
                "PCP MTP prefill warmup cleanup failed; refusing to retry or "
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

        With eligible local peers the ladder first only traces: every
        bucket group is traced back to back with its compiles deferred, then
        all buckets of all traces compile in one pass (spread over the host's
        ranks under peer replay), and a second pass runs each bucket.
        """
        trace_first = shape_variants.peer_compile_slot() is not None
        with shape_variants.warmup() as buckets:
            with (
                shape_variants.trace_only() if trace_first else contextlib.nullcontext()
            ) as deferred:
                for num_tokens in self.num_tokens_paddings:
                    logger.info("  -- num_tokens: %d", num_tokens)
                    if buckets.needs_retrace(num_tokens):
                        shape_variants.retrace(self.model, self.vllm_config)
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
            for num_tokens in self.num_tokens_paddings:
                self._backbone_dummy_runs(num_tokens)
        if self._pp_wave is not None:
            self._warmup_handoff_forwards()

    def _backbone_dummy_runs(self, num_tokens: int) -> None:
        """One warmup forward of the backbone per context bucket."""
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
        programs, and the non-greedy one once per MASK_FLAG_COMBINATIONS entry,
        whose sampler programs differ too -- then fully tear each request down
        so serving starts from a clean batch. execute_model / sample_tokens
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
                # DISTINCT fused programs, and so is each pair of top-k/top-p
                # flags of the non-greedy one: sweep all at every prompt bucket.
                for greedy, mask_flags in _SPEC_WARMUP_SAMPLING:
                    if not self._warmup_one_spec_request(
                        int(P), idx=i, quiet=True, greedy=greedy, mask_flags=mask_flags
                    ):
                        # First attempt cold-compiles the draft forward; a
                        # SymInt from that cold compile can leak into the
                        # dynamic=False gather wrapper on the first bucket. Retry
                        # once now that the forward is compiled and returns
                        # concrete-shaped tensors (this attempt logs loudly if it
                        # also fails).
                        self._warmup_one_spec_request(
                            int(P), idx=i, greedy=greedy, mask_flags=mask_flags
                        )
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
                    for greedy, mask_flags in _SPEC_WARMUP_SAMPLING:
                        self._warmup_spec_batch(
                            int(R),
                            P_small,
                            greedy=greedy,
                            short=True,
                            mixed=True,
                            mask_flags=mask_flags,
                        )
                # Under EP-DP lockstep the draft bucket follows the DP-wide
                # request count while the local programs follow this rank's:
                # a rank down to 8 requests beside a peer at 12 otherwise
                # compiles the DFlash input builder and the spec next-inputs
                # program mid-serving (~140 ms, every rank waiting).
                if self._dp_lockstep_enabled():
                    max_reqs = int(self.max_num_reqs)
                    peers = sorted(
                        {
                            _get_padded_num_reqs_with_upper_limit(n, max_reqs)
                            for n in self.num_reqs_paddings
                        }
                    )
                    try:
                        for R in sweep:
                            local = _get_padded_num_reqs_with_upper_limit(
                                int(R), max_reqs
                            )
                            for peer in (p for p in peers if p > local):
                                self._warmup_dp_reqs_floor = peer
                                for greedy, mask_flags in _SPEC_WARMUP_SAMPLING:
                                    self._warmup_spec_batch(
                                        int(R),
                                        P_small,
                                        greedy=greedy,
                                        short=True,
                                        mask_flags=mask_flags,
                                    )
                    finally:
                        self._warmup_dp_reqs_floor = 0
            elif self.scheduler_config.max_num_seqs > 1:
                P_small = int(self.num_tokens_paddings[0])
                for R in self.num_reqs_paddings:
                    if int(R) > 1:
                        for greedy, mask_flags in _SPEC_WARMUP_SAMPLING:
                            self._warmup_spec_batch(
                                int(R), P_small, greedy=greedy, mask_flags=mask_flags
                            )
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
        top_p: float = 1.0,
        short: bool = False,
        mixed: bool = False,
        mask_flags: tuple[bool, bool] = (False, False),
    ) -> None:
        """Warm an nr=R decode batch: prefill R synthetic requests then decode
        them together so the multi-request fused programs are compiled.

        greedy=False routes the non-greedy (do_sampling=True) verify+sample
        fusion, which is a distinct set of programs from the greedy path;
        mask_flags picks its (use_top_k, use_top_p) variant."""
        from vllm.v1.core.sched.output import (
            CachedRequestData,
            NewRequestData,
            SchedulerOutput,
        )

        assert self.speculative_config is not None
        assert self.kv_cache_config is not None
        K = self.speculative_config.num_speculative_tokens
        room = self.max_model_len - P
        steps = max(0, room // (1 + K) - 1)
        n_decode = min(3 if short else max(5, K + 2), steps)
        # Mixed verify+prefill steps at the full step budget: R verify windows
        # plus one prefill chunk filling the budget, then two prefill requests
        # sharing the step while the first finishes. Saturated serving runs
        # both shapes; the decode-only steps below never compile them. A
        # prompt's last chunk shorter than the budget puts the step in a
        # smaller token bucket, whose programs serving would otherwise compile
        # on first use: one prefill filling each.
        variants: list[list[int]] = []
        P_mix = 0
        if (
            mixed
            and self.max_num_reqs >= R + 1
            and int(self.max_num_tokens) - R * (1 + K) >= P
        ):
            P_mix = int(self.max_num_tokens) - R * (1 + K)
            P_mix = max(P, min(P_mix, self.max_model_len - (1 + K) - 1))
            variants = [[P_mix]]
            if self.max_num_reqs >= R + 2 and P_mix >= 2 * P:
                variants.append([P_mix // 2, P_mix - P_mix // 2])
            variants += [
                [int(b) - R * (1 + K)]
                for b in self.num_tokens_paddings
                if P <= int(b) - R * (1 + K) < P_mix
            ]
        # Each mixed step also advances the decode requests by one window.
        variants = variants[: max(0, steps - n_decode)]
        max_pos = min(self.max_model_len, P + (n_decode + len(variants)) * (1 + K))
        # All request/group pairs share one physical block pool.
        group_nblks = [
            _spec_warmup_group_num_blocks(self, group, max_pos)
            for group in self.kv_cache_config.kv_cache_groups
        ]
        top = int(self.kv_cache_config.num_blocks)
        request_group_counts = [group_nblks] * R
        block_plan = _spec_warmup_block_plan(request_group_counts, top)
        if block_plan is None:
            logger.warning("skip spec-decode warmup R=%d: not enough kv blocks", R)
            return
        rids = [f"__spec_warmup_b{R}_{j}__" for j in range(R)]
        mix_rid = f"__spec_warmup_b{R}_mix"
        mix_ids: list[str] = []
        sp = _spec_warmup_sampling_params(greedy, mask_flags)
        logger.info(
            "spec-decode warmup batch: R=%d P=%d greedy=%s top_k=%s top_p=%s",
            R,
            P,
            greedy,
            *mask_flags,
        )
        try:
            # Match the low-block working set used by the LIFO BlockPool
            # workaround. High physical block ids can trigger the v7x SC2
            # indexed-KV halt even though they are inside the allocated pool.
            # Warmup runs before serving, with no live scheduler requests;
            # reserve block 0 and keep each synthetic request's range disjoint.
            new_reqs = []
            for j, rid in enumerate(rids):
                new_reqs.append(
                    NewRequestData(
                        req_id=rid,
                        prompt_token_ids=[0] * P,
                        mm_features=[],
                        sampling_params=sp,
                        pooling_params=None,
                        block_ids=block_plan[j],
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
            if variants:
                mix_nblks = [
                    _spec_warmup_group_num_blocks(self, g, P_mix + 1 + K)
                    for g in self.kv_cache_config.kv_cache_groups
                ]
                prev_ids: list[str] = []
                for vi, plist in enumerate(variants):
                    # The prior variant is retired in this same step;
                    # keep its blocks disjoint until that handoff completes.
                    next_counts = request_group_counts + [mix_nblks] * len(plist)
                    next_plan = _spec_warmup_block_plan(next_counts, top)
                    if next_plan is None:
                        logger.warning(
                            "skip mixed spec-decode warmup R=%d P=%d variant=%d: "
                            "not enough kv blocks (num_blocks=%d, required=%d)",
                            R,
                            P,
                            vi,
                            top,
                            1 + sum(sum(counts) for counts in next_counts),
                        )
                        break
                    extra_plan = next_plan[len(request_group_counts) :]
                    request_group_counts = next_counts
                    extras = []
                    for k_, Pk in enumerate(plist):
                        extras.append(
                            NewRequestData(
                                req_id=f"{mix_rid}{vi}_{k_}",
                                prompt_token_ids=[0] * Pk,
                                mm_features=[],
                                sampling_params=sp,
                                pooling_params=None,
                                block_ids=extra_plan[k_],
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
        mask_flags: tuple[bool, bool] = (False, False),
    ) -> bool:
        """Run one synthetic spec-decode request (prefill P + decodes).

        A non-greedy request sets top-k and top-p as mask_flags says.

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
        # Count blocks per kv-cache group at that group's own block size:
        # groups differ on hybrid models (mamba vs attention), and the
        # runner-level self.block_size predates the executor's post-load
        # block-size finalization.
        # The drafter writes num_lookahead_tokens past the verify window, as
        # the scheduler reserves; an unallocated page maps to the null block.
        lookahead = self.vllm_config.num_lookahead_tokens
        max_pos = min(self.max_model_len, max([P] + decode_ncts) + (1 + K) + lookahead)
        top = int(self.kv_cache_config.num_blocks)
        group_counts = [
            _spec_warmup_group_num_blocks(self, group, max_pos)
            for group in self.kv_cache_config.kv_cache_groups
        ]
        block_plan = _spec_warmup_block_plan([group_counts], top)
        if block_plan is None:
            logger.warning("skip spec-decode warmup P=%d: not enough kv blocks", P)
            return False
        block_ids = block_plan[0]
        sp = _spec_warmup_sampling_params(greedy, mask_flags)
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
        # _set_aside_disjoint_async_results early-returns instead of issuing a stray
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
        self._owed_async_results.clear()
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
            if not self.enforce_eager:
                with self.maybe_setup_dummy_loras(self.lora_config):
                    self._precompile_sampling_subgraphs()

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
        if (
            hasattr(self, "input_batch")
            and self.input_batch is not None
            and hasattr(self.input_batch, "block_table")
        ):
            try:
                self.max_num_blocks_per_req = int(
                    self.input_batch.block_table[0].get_cpu_tensor().shape[1]
                )
                if (
                    self.block_table_cpu.shape[0] != self.max_num_reqs
                    or self.block_table_cpu.shape[1] != self.max_num_blocks_per_req
                ):
                    self.block_table_cpu = torch.zeros(
                        (self.max_num_reqs, self.max_num_blocks_per_req),
                        dtype=torch.int32,
                        device="cpu",
                    )
            except (IndexError, TypeError, AttributeError, KeyError):
                pass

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
        self, input_ids, positions, inputs_embeds=None, intermediate_tensors=None
    ):
        # @support_torch_compile annotations will be put on the vLLM model if it
        # supports torch.compile
        kwargs = {}
        if intermediate_tensors is not None:
            kwargs["intermediate_tensors"] = intermediate_tensors
        if self._is_deepseek_v41 and self.lookback_token_ids is not None:
            # Request-sized history retains its fixed shape across token buckets.
            # Dummy/idle runs do not execute self.input_batch, so pass 0
            # requests rather than reading stale request rows from a prior step.
            lookback_num_reqs = 0 if self._in_dummy_run else self.input_batch.num_reqs
            kwargs["lookback_token_ids"] = self._prepare_lookback_token_ids(
                lookback_num_reqs
            )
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
            probe = self.model.make_empty_intermediate_tensors(
                batch_size=1, dtype=self.model_config.dtype, device=self.device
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
        )
        return output

    def _build_padded_sampling_params(
        self,
        cur_start_idx: int,
        cur_end_idx: int,
        logits: torch.Tensor,
        padded_num_reqs: int | None = None,
    ) -> PaddedSamplingParams:
        # Stage [padded_num_reqs] (default: one per logits row) on CPU with
        # neutral padding, then use one fixed-shape H2D copy per tensor to keep
        # decode shape-stable. ``logits`` gives the dtype and device.
        if padded_num_reqs is None:
            padded_num_reqs = logits.shape[0]
        num_active_reqs = cur_end_idx - cur_start_idx
        # A batch keeps its sampling params from step to step: reuse the last
        # upload when the active rows are unchanged (the consumers only read).
        # The check reads numpy views; torch ops on tiny CPU tensors cost more
        # host time than the whole comparison.
        batch = self.input_batch
        active = slice(cur_start_idx, cur_end_idx)
        host = (
            batch.temperature_cpu_tensor.numpy()[active],
            batch.top_k_cpu_tensor.numpy()[active],
            batch.top_p_cpu_tensor.numpy()[active],
        )
        key = (padded_num_reqs, logits.dtype)
        cached = self._padded_sampling_params.get(key)
        # A changed active row count changes the lengths, so it misses too.
        if cached is not None and all(map(np.array_equal, cached[0], host)):
            return cached[1]

        temps_cpu = torch.ones(padded_num_reqs, dtype=logits.dtype)
        top_k_cpu = torch.zeros(padded_num_reqs, dtype=torch.int32)
        top_p_cpu = torch.ones(padded_num_reqs, dtype=torch.float32)
        temps_cpu[:num_active_reqs].copy_(torch.from_numpy(host[0]))
        active_top_k = torch.from_numpy(host[1])
        top_k_cpu[:num_active_reqs].copy_(
            torch.where(
                active_top_k >= self.vocab_size,
                torch.zeros_like(active_top_k),
                active_top_k,
            )
        )
        top_p_cpu[:num_active_reqs].copy_(torch.from_numpy(host[2]))

        use_top_k, use_top_p = masks_in_use(top_k_cpu, top_p_cpu)
        params = PaddedSamplingParams(
            temperatures=temps_cpu.unsqueeze(1).to(logits.device, non_blocking=True),
            top_k=top_k_cpu.unsqueeze(1).to(logits.device, non_blocking=True),
            top_p=top_p_cpu.unsqueeze(1).to(logits.device, non_blocking=True),
            use_top_k=use_top_k,
            use_top_p=use_top_p,
        )
        # The host rows are rewritten in place each step; the cache owns a copy.
        # The entry also holds the padded host tensors: TorchTPU reads the
        # source of a non-blocking upload asynchronously.
        self._padded_sampling_params[key] = (
            tuple(h.copy() for h in host),
            params,
            (temps_cpu, top_k_cpu, top_p_cpu),
        )
        return params

    def _init_fused_greedy_head(self) -> None:
        self._fused_greedy_head: FusedGreedyHead | None = None
        backend = envs.TPU_GREEDY_HEAD_BACKEND
        if backend == "logits":
            return

        from vllm_torchtpu.models.vllm.deepseek_v41.common import (
            vocab_parallel_head,
        )
        from vllm_torchtpu.models.vllm.deepseek_v41.v2.model import (
            DeepseekV41ForCausalLM,
        )

        # A multimodal wrapper computes logits with its language model's head.
        model = (
            self.model.get_language_model()
            if supports_multimodal(self.model)
            else self.model
        )
        if vocab_parallel_head.is_vocab_parallel(getattr(model, "lm_head", None)):
            logger.info(
                "Greedy head: logits, because the LM head is vocab-parallel and "
                "the fused greedy head reads the whole vocab"
            )
            return
        spec = self.speculative_config
        if (
            isinstance(model, DeepseekV41ForCausalLM)
            and self.parallel_config.tensor_parallel_size == 1
            and self.parallel_config.pipeline_parallel_size == 1
            and self.lora_config is None
            and spec is not None
            and spec.method == "dspark"
        ):
            rows = self.max_num_reqs * (spec.num_speculative_tokens + 1)
            if FusedGreedyHead.is_supported(model.lm_head.weight, rows):
                self._fused_greedy_head = FusedGreedyHead(model.lm_head.weight, rows)
                logger.info(
                    "Greedy head: backend=%s, rows=%d, "
                    "reusing original weight shape=%s",
                    backend,
                    rows,
                    tuple(self._fused_greedy_head.weight.shape),
                )
                return
        assert backend != "pallas", (
            "Forced fused greedy head requires DSV4.1, TPU v7, TP1/PP1, no LoRA, "
            "DSpark decoding and a tuned BF16 shape; "
            "use TPU_GREEDY_HEAD_BACKEND=auto or logits for other configurations"
        )
        logger.warning_once(
            "Greedy head: auto uses logits outside the qualified envelope "
            "(model=%s, TP=%d, PP=%d, max_num_reqs=%d, LoRA=%s, speculative=%s)",
            type(model).__name__,
            self.parallel_config.tensor_parallel_size,
            self.parallel_config.pipeline_parallel_size,
            self.max_num_reqs,
            self.lora_config is not None,
            spec is not None,
        )

    def _can_use_fused_greedy_head(
        self,
        scheduler_output: "SchedulerOutput",
        metadata: SpecDecodeMetadata | None,
        rows: int,
    ) -> bool:
        return (
            self._fused_greedy_head is not None
            and rows == self._fused_greedy_head.rows
            and metadata is not None
            and self.input_batch.all_greedy
            and not scheduler_output.has_structured_output_requests
            and self.input_batch.max_num_logprobs is None
            and not self._min_tokens.any_in(self.input_batch.req_id_to_index)
        )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def compute_selected_greedy_ids(
        self, hidden_states: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        assert self._fused_greedy_head is not None
        return self._fused_greedy_head(torch.index_select(hidden_states, 0, indices))

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def compute_greedy_ids(self, hidden_states: torch.Tensor) -> torch.Tensor:
        assert self._fused_greedy_head is not None
        return self._fused_greedy_head(hidden_states)

    def _init_vocab_parallel_logits(self) -> None:
        # A multimodal wrapper computes logits with its language model's head.
        model = (
            self.model.get_language_model()
            if supports_multimodal(self.model)
            else self.model
        )
        self._vocab_parallel_model = (
            model if getattr(model, "vocab_parallel_heads", None) is not None else None
        )
        if self._vocab_parallel_model is None:
            return
        if not self._dp_lockstep_enabled():
            raise ValueError(
                "Vocab-parallel heads need EP-DP lockstep (DP > 1 with expert "
                "parallelism): every rank must run the head's collectives"
            )
        # Every rank must take the same head each step; a greedy-only batch
        # on one rank cannot use a rank-local fused head while others shard.
        if self._fused_greedy_head is not None:
            logger.info("Greedy head: the vocab-parallel head replaces the fused one")
        self._fused_greedy_head = None

    def _init_engram_column_parallel(self) -> None:
        if envs.TPU_DEEPSEEK_V41_ENGRAM_COLUMN_PARALLEL:
            self._lockstep_deepseek_v41(
                "TPU_DEEPSEEK_V41_ENGRAM_COLUMN_PARALLEL"
            ).shard_engram_projections()

    def _init_output_projection_pairs(self) -> None:
        if envs.TPU_DEEPSEEK_V41_OPROJ_CHIP_SPLIT:
            self._lockstep_deepseek_v41(
                "TPU_DEEPSEEK_V41_OPROJ_CHIP_SPLIT"
            ).pair_output_projections()

    def _init_q_projection_pairs(self) -> None:
        if envs.TPU_DEEPSEEK_V41_QB_CHIP_SPLIT:
            self._lockstep_deepseek_v41(
                "TPU_DEEPSEEK_V41_QB_CHIP_SPLIT"
            ).pair_q_projections()

    def _init_shared_scoring(self) -> None:
        enabled = envs.TPU_DEEPSEEK_V41_SHARED_INDEX_SCORING
        transfer = self.vllm_config.kv_transfer_config
        if not (
            self._is_deepseek_v41
            and self._dp_lockstep_enabled()
            and utils.get_dp_size(self.parallel_config) == dsv41_shared_scoring.RANKS
            and transfer is not None
            and transfer.is_kv_producer
            and not transfer.is_kv_consumer
        ):
            if enabled:
                raise ValueError(
                    "TPU_DEEPSEEK_V41_SHARED_INDEX_SCORING=1 is for a DeepSeek-V4.1 "
                    "prefill server of 8 lockstep ranks"
                )
            return
        from vllm_torchtpu.distributed.ep_mesh import ep_mesh_index
        from vllm_torchtpu.models.vllm.deepseek_v41.v2 import csa2_adapter

        masks = csa2_adapter.build_shared_selection() if enabled else None
        # With the flag off too: every rank's agreement is as long as its peers'.
        rank = cast(int, ep_mesh_index())
        self._shared_scoring = dsv41_shared_scoring.SharedScoring(rank, masks)

    def _init_draft_projection_pairs(self, draft_model) -> None:
        """TPU_DEEPSEEK_V41_OPROJ_CHIP_SPLIT and TPU_DEEPSEEK_V41_QB_CHIP_SPLIT
        for the draft's DeepSeek-V4.1 attention layers, when every lockstep
        rank runs the draft forward at the same token bucket (a draft with EP
        collectives)."""
        split_o = envs.TPU_DEEPSEEK_V41_OPROJ_CHIP_SPLIT
        split_q = envs.TPU_DEEPSEEK_V41_QB_CHIP_SPLIT
        if not (split_o or split_q):
            return
        drafter = self._async_drafter
        if not (isinstance(drafter, DFlashProposer) and drafter._dp_lockstep_sharded()):
            logger.info("Draft projections stay replicated: no lockstep draft")
            return
        from vllm_torchtpu.models.vllm.deepseek_v41.v2.attention import (
            DeepseekV41Attention,
        )

        layers = [
            module
            for module in draft_model.modules()
            if isinstance(module, DeepseekV41Attention)
        ]
        paired_o = [layer for layer in layers if split_o and layer._fused_wo_b]
        paired_q = [layer for layer in layers if split_q and layer._fused_preprocess]
        for layer in paired_o:
            layer.pair_output_projection()
        for layer in paired_q:
            layer.pair_q_projection()
        logger.info(
            "Draft projections split over chip pairs: %d output, %d Q-B",
            len(paired_o),
            len(paired_q),
        )

    def _init_logits_head_pair(self) -> None:
        if not envs.TPU_DEEPSEEK_V41_LOGITS_CHIP_SPLIT:
            return
        flag = "TPU_DEEPSEEK_V41_LOGITS_CHIP_SPLIT"
        if self._pcp_enabled or self.max_num_reqs > self.num_tokens_paddings[0]:
            raise ValueError(
                f"{flag}=1 needs token buckets that hold a row of every request "
                f"({self.max_num_reqs}), and no PCP"
            )
        model = self._lockstep_deepseek_v41(flag)
        model.pair_logits_head()

        def paired_logits(
            hidden_states: torch.Tensor, indices: torch.Tensor
        ) -> torch.Tensor:
            return model.compute_paired_logits(
                torch.index_select(hidden_states, 0, indices)
            )

        self._paired_logits = DirectCompiled(paired_logits, backend="tpu")

    def _init_draft_logits_head_pair(self, draft_model) -> None:
        if not envs.TPU_DEEPSEEK_V41_DSPARK_LOGITS_CHIP_SPLIT:
            return
        drafter = self._async_drafter
        if not (isinstance(drafter, DFlashProposer) and drafter._dp_lockstep_sharded()):
            raise ValueError(
                "TPU_DEEPSEEK_V41_DSPARK_LOGITS_CHIP_SPLIT=1 needs a lockstep DSpark "
                "draft"
            )
        draft_model.pair_logits_head()

    def _lockstep_deepseek_v41(self, flag: str):
        """The DeepSeek-V4.1 model, for a flag whose collectives every EP
        rank must run."""
        from vllm_torchtpu.models.vllm.deepseek_v41.v2.model import (
            DeepseekV41ForCausalLM,
        )

        model = (
            self.model.get_language_model()
            if supports_multimodal(self.model)
            else self.model
        )
        if not isinstance(model, DeepseekV41ForCausalLM):
            raise ValueError(f"{flag}=1 applies to DeepSeek-V4.1")
        if not self._dp_lockstep_enabled():
            raise ValueError(
                f"{flag}=1 needs EP-DP lockstep (DP > 1 with expert "
                "parallelism): every rank must run the projection's collectives"
            )
        return model

    def _dp_logits_rows(self, local_rows: int) -> int | None:
        """Rows every lockstep rank's vocab-parallel target head runs this
        step, or None for the replicated head.

        Bounded by the step's DP-wide max per-chunk request count: times the
        rows a request samples (a spec-decode logits count), or padded like a
        request count (a non-spec step's logits rows), whichever is larger,
        then padded like a logits count; that covers every rank's rows."""
        if self._vocab_parallel_model is None:
            return None
        spec = self.speculative_config
        per_req = 1 + (spec.num_speculative_tokens if spec is not None else 0)
        max_reqs = max(1, self._dp_step_max_reqs)
        bound = max(
            max_reqs * per_req,
            _get_padded_num_reqs_with_upper_limit(max_reqs, self.max_num_reqs),
        )
        if bound > self.num_tokens_paddings[-1]:
            return None
        rows = _get_padded_token_len(self.num_tokens_paddings, bound)
        heads = self._vocab_parallel_model.vocab_parallel_heads
        if not heads.supports_target_rows(rows):
            return None
        assert local_rows <= rows, (
            f"{local_rows} logits rows exceed the DP-wide head rows {rows}"
        )
        return rows

    def _compute_target_logits(
        self, hidden_states: torch.Tensor, indices: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The target's logits of ``hidden_states[indices]`` (all rows when
        ``indices`` is None), through the vocab-parallel head when it runs."""
        rows = hidden_states.shape[0] if indices is None else indices.shape[0]
        dp_rows = self._dp_logits_rows(rows)
        if indices is None:
            if dp_rows is None:
                return self._logits_from_hidden(hidden_states)
            return self.compute_logits_vocab_parallel(hidden_states, None, dp_rows)
        if dp_rows is None:
            return self._selected_logits(hidden_states, indices)
        return self.compute_logits_vocab_parallel(hidden_states, indices, dp_rows)

    def _shard_samples_eligible(
        self, scheduler_output: "SchedulerOutput", local_num_chunks: int
    ) -> bool:
        """Whether this rank's step can sample its target rows on the
        vocabulary slices (`_compute_target_output`): FP8 head slices, one
        chunk with drafts to verify, acceptance that reads no target
        probabilities (synthetic, or all rows greedy), and nothing that needs
        full logits rows (grammar, logprobs, top-k / top-p)."""
        if (
            not self._samples_on_slices()
            or self.rejection_sampler is None
            or local_num_chunks != 1
            or scheduler_output.has_structured_output_requests
            or not any(scheduler_output.scheduled_spec_decode_tokens.values())
        ):
            return False
        batch = self.input_batch
        if batch.max_num_logprobs is not None:
            return False
        active = slice(0, batch.num_reqs)
        top_k = batch.top_k_cpu_tensor.numpy()[active]
        if ((top_k > 0) & (top_k < self.vocab_size)).any():
            return False
        if (batch.top_p_cpu_tensor.numpy()[active] < 1.0).any():
            return False
        # Sampled drafts under the fused verify read p and q in both modes.
        synthetic = self.rejection_sampler.synthetic_mode and not getattr(
            self.drafter, "fused_verify", False
        )
        return synthetic or batch.all_greedy

    def _samples_on_slices(self) -> bool:
        """Whether the vocab-parallel heads sample on their slices: with the
        FP8 slices only. On BF16 slices the same sampling halted the
        SparseCores minutes into served synthetic-acceptance runs, cause not
        found; FP8 served clean."""
        model = self._vocab_parallel_model
        return model is not None and model.vocab_parallel_heads.fp8

    def _compute_target_output(
        self,
        hidden_states: torch.Tensor,
        indices: torch.Tensor | None,
        metadata: SpecDecodeMetadata | None,
        start_index: int,
        num_reqs: int,
    ) -> torch.Tensor | RowTokenIds:
        """`_compute_target_logits`, or, on a step whose ranks all sample on
        the vocabulary slices, each row's token."""
        rows = hidden_states.shape[0] if indices is None else indices.shape[0]
        dp_rows = self._dp_logits_rows(rows)
        if not self._dp_step_shard_samples or dp_rows is None:
            return self._compute_target_logits(hidden_states, indices)
        assert metadata is not None
        logger.info_once("Target rows sampled on the vocabulary slices")
        tokens, self._shard_rng_state = self.compute_tokens_vocab_parallel(
            hidden_states,
            indices,
            dp_rows,
            self._target_row_params_for(metadata, start_index, num_reqs, rows),
            metadata.draft_token_ids,
            self._get_shard_rng_state(),
        )
        return RowTokenIds(tokens)

    def _target_row_params_for(
        self,
        metadata: SpecDecodeMetadata,
        start_index: int,
        num_reqs: int,
        rows: int,
    ) -> torch.Tensor:
        """[2, rows] int32 per target logits row: its request's temperature
        (float32 bits, in the logits' BF16 as the full-row samplers read it,
        0 for a greedy request) and its slot in ``draft_token_ids`` (-1 for a
        bonus row). A request's rows are its drafts' rows, then its bonus
        row; padding rows are greedy."""
        draft_lengths = metadata.draft_lengths_cpu
        temperatures = self.input_batch.temperature_cpu_tensor.numpy()[
            start_index : start_index + num_reqs
        ]
        key = (start_index, rows, draft_lengths.tobytes(), temperatures.tobytes())
        cached = self._target_row_params
        if cached is not None and cached[0] == key:
            return cached[2]
        drafts = draft_lengths.astype(np.int64)
        per_request = drafts + 1
        request = np.repeat(np.arange(drafts.shape[0]), per_request)
        position = np.arange(request.shape[0]) - np.repeat(
            np.cumsum(per_request) - per_request, per_request
        )
        slot = np.where(
            position < drafts[request],
            np.repeat(np.cumsum(drafts) - drafts, per_request) + position,
            -1,
        )
        temperature = torch.from_numpy(temperatures).to(torch.bfloat16).float().numpy()
        temperature = np.where(temperature <= SAMPLING_EPS, 0.0, temperature)
        host = np.zeros((2, rows), dtype=np.int32)
        host[0, : request.shape[0]] = (
            temperature[request].astype(np.float32).view(np.int32)
        )
        host[1] = -1
        host[1, : request.shape[0]] = slot
        host_tensor = torch.from_numpy(host)
        # The host tensor stays referenced: the upload reads it asynchronously.
        device = host_tensor.to(self.device, non_blocking=True)
        self._target_row_params = (key, host_tensor, device)
        return device

    def _get_shard_rng_state(self) -> torch.Tensor:
        """This rank's [1, 2] draw (key, counter) for sampling on its
        vocabulary slice: a key per rank, so the slices draw independently."""
        if self._shard_rng_state is None:
            assert self._vocab_parallel_model is not None
            heads = self._vocab_parallel_model.vocab_parallel_heads
            seed = int(self.model_config.seed or 0) * heads.world + heads.rank
            key = int(uniform_draws.initial_state(seed)[0])
            self._shard_rng_state = torch.tensor(
                [[key, 0]], dtype=torch.int32, device=self.device
            )
        return self._shard_rng_state

    def compute_tokens_vocab_parallel(
        self,
        hidden_states: torch.Tensor,
        indices: torch.Tensor | None,
        dp_rows: int,
        row_params: torch.Tensor,
        draft_token_ids: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Each selected row's token, sampled on the vocabulary slices
        (`VocabParallelHeads.target_samples`), with the rows padded to the
        DP-wide ``dp_rows``; and the next draw state. ``row_params`` is
        `_target_row_params_for`'s; a row's draw skips its draft token.

        One compiled program called directly (``DirectCompiled``): every
        rank runs it on every decode step, where Dynamo's per-call wrapper
        costs host time. It reads the vocab-parallel heads, whose weights a
        reload copies in place; it must read no attribute that is reassigned,
        since the direct call does not guard on them.
        """
        program = self.__dict__.get("_direct_tokens_vocab_parallel")
        if program is None:
            runner = self

            def tokens_vocab_parallel(*args):
                return runner._tokens_vocab_parallel(*args)

            program = DirectCompiled(tokens_vocab_parallel, backend="tpu")
            self._direct_tokens_vocab_parallel = program
        return program(
            hidden_states, indices, dp_rows, row_params, draft_token_ids, state
        )

    def _tokens_vocab_parallel(
        self,
        hidden_states: torch.Tensor,
        indices: torch.Tensor | None,
        dp_rows: int,
        row_params: torch.Tensor,
        draft_token_ids: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        selected = (
            hidden_states
            if indices is None
            else torch.index_select(hidden_states, 0, indices)
        )
        rows = selected.shape[0]
        slot = row_params[1]
        excluded = torch.where(
            slot >= 0, torch.index_select(draft_token_ids, 0, slot.clamp(min=0)), -1
        )
        params = torch.stack([row_params[0], excluded], dim=1)
        pad = dp_rows - rows
        selected = torch.nn.functional.pad(selected, (0, 0, 0, pad))
        params = torch.nn.functional.pad(params, (0, 0, 0, pad))
        assert self._vocab_parallel_model is not None
        heads = self._vocab_parallel_model.vocab_parallel_heads
        tokens, state = heads.target_samples(selected, params, state)
        return tokens[:rows, 0], state

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def compute_logits_vocab_parallel(
        self,
        hidden_states: torch.Tensor,
        indices: torch.Tensor | None,
        dp_rows: int,
    ) -> torch.Tensor:
        """Logits of the selected rows, padded to the DP-wide ``dp_rows`` for
        the vocab-parallel head's collectives, then cut back."""
        selected = (
            hidden_states
            if indices is None
            else torch.index_select(hidden_states, 0, indices)
        )
        rows = selected.shape[0]
        selected = torch.nn.functional.pad(selected, (0, 0, 0, dp_rows - rows))
        assert self._vocab_parallel_model is not None
        logits = self._vocab_parallel_model.compute_logits_vocab_parallel(selected)
        return logits[:rows]

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def compute_selected_logits(
        self,
        hidden_states: torch.Tensor,
        indices_do_sample: torch.Tensor,
        padded_rows: int | None = None,
    ) -> torch.Tensor:
        if self.is_pooling_model:
            return torch.empty((0,), device=hidden_states.device)
        selected = torch.index_select(hidden_states, 0, indices_do_sample)
        return self._compute_padded_logits(selected, padded_rows)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def compute_logits_from_hidden_states(
        self, hidden_states: torch.Tensor, padded_rows: int | None = None
    ) -> torch.Tensor:
        return self._compute_padded_logits(hidden_states, padded_rows)

    def _compute_padded_logits(
        self, hidden_states: torch.Tensor, padded_rows: int | None
    ) -> torch.Tensor:
        """Logits of ``hidden_states``, computed over ``padded_rows`` rows
        (zero rows after them) and cut back, inside the compiled graph."""
        rows = hidden_states.shape[0]
        if padded_rows is None or padded_rows == rows:
            return self.model.compute_logits(hidden_states)
        padded = torch.nn.functional.pad(hidden_states, (0, 0, 0, padded_rows - rows))
        return self.model.compute_logits(padded)[:rows]

    def _uses_vocab_parallel_head(self) -> bool:
        from vllm_torchtpu.models.vllm.deepseek_v41.common import (
            vocab_parallel_head,
        )

        model = (
            self.model.get_language_model()
            if supports_multimodal(self.model)
            else self.model
        )
        return self._dp_lockstep_enabled() and vocab_parallel_head.is_vocab_parallel(
            getattr(model, "lm_head", None)
        )

    def _vocab_parallel_rows_for(self, max_reqs: int) -> int:
        """The logits rows of a step whose DP-wide largest chunk has
        ``max_reqs`` requests: each request yields at most 1 + K logits rows,
        padded as the spec-decode rows are, and at least the padded request
        count."""
        max_reqs = max(1, max_reqs)
        spec = self.speculative_config
        rows_per_req = 1 + (spec.num_speculative_tokens if spec is not None else 0)
        rows = min(max_reqs * rows_per_req, self.num_tokens_paddings[-1])
        return max(
            _get_padded_token_len(self.num_tokens_paddings, rows),
            _get_padded_num_reqs_with_upper_limit(max_reqs, self.max_num_reqs),
        )

    def _vocab_parallel_rows(self) -> int | None:
        """The logits row count every DP rank uses this step when the LM head
        is vocab-parallel (common/vocab_parallel_head.py), else None.

        The head's collectives pair across ranks, so all ranks score the same
        number of rows: the bound for the step's DP-wide largest chunk."""
        if not self._uses_vocab_parallel_head():
            return None
        return self._vocab_parallel_rows_for(self._dp_step_max_reqs)

    def _vocab_parallel_logits_shapes(self) -> list[tuple[int, int]]:
        """Every (logits rows, padded rows) pair a vocab-parallel head is
        called with, which warmup compiles; empty when the head is whole.

        A chunk of n requests has the padded request count of logits rows, or
        with speculative decoding a token bucket of n to n * (1 + K) rows, and
        pads them to the bound of any DP-wide largest chunk max_reqs >= n. An
        idle rank calls the head with the bound itself."""
        if not self._uses_vocab_parallel_head():
            return []
        spec = self.speculative_config
        paddings = self.num_tokens_paddings
        rows: set[int] = set()
        shapes: set[tuple[int, int]] = set()
        for max_reqs in range(1, self.max_num_reqs + 1):
            rows.add(_get_padded_num_reqs_with_upper_limit(max_reqs, self.max_num_reqs))
            if spec is not None:
                most = max_reqs * (1 + spec.num_speculative_tokens)
                low = _get_padded_token_len(paddings, max_reqs)
                high = _get_padded_token_len(paddings, min(most, paddings[-1]))
                rows.update(p for p in paddings if low <= p <= high)
            padded = self._vocab_parallel_rows_for(max_reqs)
            shapes.update((r, padded) for r in rows)
            shapes.add((padded, padded))
        return sorted(shapes)

    def _padded_logits_rows(self, rows: int) -> int | None:
        padded = self._vocab_parallel_rows()
        if padded is None:
            return None
        if rows > padded:
            raise RuntimeError(
                f"Vocab-parallel LM head: {rows} logits rows exceed the DP-wide "
                f"bound {padded}; the ranks' collectives would not pair"
            )
        return padded

    def _logits_paired(self, bucket: int) -> bool:
        """Whether a step of ``bucket`` tokens per rank computes the target's
        logits with the chip-mate (TPU_DEEPSEEK_V41_LOGITS_CHIP_SPLIT). Every
        rank does then, whatever rows it samples."""
        return self._paired_logits is not None and bucket <= PAIR_MAX_ROWS

    def _selected_logits(
        self, hidden_states: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        bucket, rows = hidden_states.shape[0], indices.shape[0]
        if self._logits_paired(bucket):
            # The chip-mates write into each other's buffers, so the head is a
            # program of the bucket alone: the same one on every rank.
            assert self._paired_logits is not None
            if rows == bucket:
                return self._paired_logits(hidden_states, indices)
            padded_indices = _pad_indices(indices, bucket)
            return _first_rows(self._paired_logits(hidden_states, padded_indices), rows)
        padded = self._padded_logits_rows(rows)
        return self.compute_selected_logits(hidden_states, indices, padded_rows=padded)

    def _logits_from_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        padded = self._padded_logits_rows(hidden_states.shape[0])
        return self.compute_logits_from_hidden_states(hidden_states, padded_rows=padded)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def spec_bonus_and_target_token_ids(
        self,
        logits: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        target_logits_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Reduce before gathering: greedy verification only consumes token IDs.
        token_ids = torch.argmax(logits, dim=-1).to(torch.int32)
        return (
            torch.index_select(token_ids, 0, bonus_logits_indices),
            torch.index_select(token_ids, 0, target_logits_indices),
        )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def spec_gather_bonus_and_target_logits(
        self,
        logits: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        target_logits_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Non-greedy verify prelude: gather the bonus-token logits and the
        # target_logits rows in ONE compiled region keyed on [num_reqs,
        # num_tokens] shapes. Unlike the greedy spec_bonus_and_target_token_ids,
        # the bonus row is kept as FULL logits (not argmax'd) because the
        # non-greedy path samples the bonus token from them. Run raw, the
        # logits[indices] gathers are eager ops torch-tpu's DEFER_AND_FUSE fuses
        # with the live per-step dispatch into per-context programs (cold
        # recompiles).index_select is value-identical to logits[indices].
        bonus_logits = torch.index_select(logits, 0, bonus_logits_indices)
        target_logits = torch.index_select(logits, 0, target_logits_indices)
        return bonus_logits, target_logits

    # TODO: Under SPMD mode, sample_from_logits has correctness issue.
    #       Re-enable the torch.compile once the issue is fixed in torchxla.
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def sample_from_logits(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        u: torch.Tensor,
        top_k: torch.Tensor | None,
        top_p: torch.Tensor | None,
        all_greedy: bool = False,
        use_top_k: bool = True,
        use_top_p: bool = True,
    ) -> torch.Tensor:
        """
        Sample with xla-friendly function. This function is to be traced
        separately from `forward` for lighter compilation overhead.
        use_top_k and use_top_p are False when no row applies that mask.
        """
        if all_greedy:
            return torch.argmax(logits, dim=-1, keepdim=True)
        return gumbel_sample(
            logits,
            temperatures,
            u,
            top_k,
            top_p,
            use_top_k=use_top_k,
            use_top_p=use_top_p,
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


def _get_padded_num_reqs_with_upper_limit(x: int, upper_limit: int) -> int:
    res = MIN_NUM_SEQS if x <= MIN_NUM_SEQS else 1 << (x - 1).bit_length()
    return min(res, upper_limit)


def _get_padded_token_len(paddings: list[int], x: int) -> int:
    """Return the first element in paddings list greater or equal to x."""
    index = bisect.bisect_left(paddings, x)
    assert index < len(paddings)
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
