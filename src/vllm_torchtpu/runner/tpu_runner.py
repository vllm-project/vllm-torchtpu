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
import functools
import itertools

import vllm_torchtpu.env_override  # noqa: F401  # isort: skip

import bisect
import contextlib
import copy
import dataclasses
import math
import os
import time
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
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

from vllm_torchtpu import envs, utils
from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.compilation.helper_cache import helper_compile
from vllm_torchtpu.compilation.tpu_compiler import (
    fused_post_xla_options,
    xla_options_context,
)
from vllm_torchtpu.core import partitioned_block_pool, prefill_async
from vllm_torchtpu.distributed import utils as dist_utils
from vllm_torchtpu.distributed.kv_transfer.kv_save_nan_check import (
    KVSaveNanCheck,
    begin_kv_save_nan_check,
    wait_for_save_with_nan_check,
)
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
    page_table_entry_bytes,
    page_table_smem_budget,
)
from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4.deepseek_v4_indexer import (
    static_verify_q_len,
)
from vllm_torchtpu.layers.adapter.custom_ops.mamba_state_copy_op import (
    copy_mamba_state_blocks,
    copy_mamba_state_rows,
    copy_pool_blocks,
)
from vllm_torchtpu.layers.adapter.custom_ops.row_gather_op import (
    spec_row_gather_op as _spec_row_gather_op,
)
from vllm_torchtpu.layers.adapter.quantization import get_tpu_quantization_config
from vllm_torchtpu.layers.adapter.quantization.online_fp8 import validate_online_fp8
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    RejectionSampler,
    _random_rejection_sample_keyed_impl,
    _synthetic_sample_and_assemble_rng_impl,
    _synthetic_sample_rows_and_assemble_keyed_impl,
    _synthetic_verify_rows_rng_impl,
    initial_rng_counter,
    random_rejection_sample_keyed,
    synthetic_sample_and_assemble,
    synthetic_sample_and_assemble_keyed,
    synthetic_sample_and_assemble_rng,
    synthetic_sample_rows_and_assemble,
    synthetic_sample_rows_and_assemble_keyed,
    synthetic_sample_rows_shards_and_assemble,
    synthetic_sample_shards_and_assemble,
    synthetic_verify_rows,
    synthetic_verify_rows_rng,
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
    stage_h2d_upload,
    zeros_h2d_source,
)
from vllm_torchtpu.layers.core.sequence_layout import (
    AllSequenceLayoutPlanner,
    SequenceLayoutKind,
    create_sequence_layout_planner,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.lora.lora_manager import TPUWorkerLoRAManager
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.platforms import prefill_only_buckets
from vllm_torchtpu.platforms.pcp_validation import PcpStaticSupportValidator
from vllm_torchtpu.platforms.tpu_block_size_utils import unified_kv_layout_enabled
from vllm_torchtpu.runner import fwd_direct, greedy_top_tokens, row_sharded_hidden
from vllm_torchtpu.runner import min_tokens as min_tokens_mask
from vllm_torchtpu.runner import utils as runner_utils
from vllm_torchtpu.runner.bucket_stats import BucketStats
from vllm_torchtpu.runner.host_path import GuardEvalSkipper
from vllm_torchtpu.runner.kernel_block_table import install_kernel_block_tables
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager
from vllm_torchtpu.runner.mm_encoder_manager import (
    MMEncoderManager,
    maybe_create_mm_encoder_manager,
)
from vllm_torchtpu.runner.mm_video_chunking import chunked_video_encoding
from vllm_torchtpu.runner.speculative_decoding_manager import (
    SpecDecodeMetadata,
    SpeculativeDecodingManager,
    coarse_pad_enabled,
    verify_logits_paddings,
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
    SpecLogprobsChunk,
    TokenCopyHandoff,
    _spec_substitution_glue_impl,
)
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.dspark import DSparkProposer
from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer
from vllm_torchtpu.spec_decode.utils import (
    DraftChunkInputs,
    fit_rows,
    handoff_seed_tokens,
    normalize_draft_config,
)
from vllm_torchtpu.structured_decoding import StructuredDecodingManager
from vllm_torchtpu.tpu_info import get_libtpu_version, get_tpu_library_path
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
    kv_save_nan_check: KVSaveNanCheck | None = None
    # TPU_SPEC_FUSED_POST_BACKBONE: the verify head's inputs, left for the
    # fused post-backbone program (logits_list then holds None).
    fused_post: "FusedPostHead | None" = None


def _uncompiled(fn):
    """The body of a ``torch.compile``d function (itself otherwise), for
    tracing inline in another compiled program."""
    return getattr(fn, "_torchdynamo_orig_callable", fn)


class FusedPostHead(NamedTuple):
    """The inputs of `compute_selected_logits` a TPU_SPEC_FUSED_POST_BACKBONE
    step hands to sample_tokens instead of its logits."""

    hidden_states: torch.Tensor
    logits_indices: torch.Tensor
    # TPU_SPEC_FUSED_POST_SPLIT_HEAD: the program runs the split verify
    # head and the keyed row split (`_fused_post_split_consts`).
    split_head: bool = False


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


@helper_compile("fit_verify_rows")
def _fit_verify_rows(t: torch.Tensor, rows: int) -> torch.Tensor:
    """`t` with its leading (verify row) dim zero-padded or cut to ``rows``
    (TPU_SPEC_VERIFY_COARSE_PAD)."""
    n = t.shape[0]
    if n >= rows:
        return t[:rows]
    pad = [0, 0] * (t.dim() - 1) + [0, rows - n]
    return torch.nn.functional.pad(t, pad)


def _verify_logit_rows_select_enabled(runner: Any) -> bool:
    """Whether `_verify_logit_rows_fit` accepts hidden_states.shape[0] >
    logits_indices.shape[0] (or row_shards > 1) by gathering the verify rows
    via `select_verify_hidden_rows` before `compute_verify_logit_rows`.
    Defaults ON for partitioned KV (DDP3, kv_rank_partitions > 1) where DP=8
    pads hidden_states to 8 * max_part_tokens > total_verify_tokens; explicitly
    controllable via TPU_SPEC_VERIFY_ROW_SPLIT_SELECT=0/1."""
    raw = os.environ.get("TPU_SPEC_VERIFY_ROW_SPLIT_SELECT", "").strip().lower()
    if raw:
        return raw not in ("0", "false", "no", "off")
    vllm_config = getattr(runner, "vllm_config", None)
    if vllm_config is None:
        return False
    return partitioned_block_pool.partitions_from_config(vllm_config) > 1


class VerifyLogitRows(NamedTuple):
    """A verify chunk's logits when the row-split verify takes them as row
    blocks (`compute_verify_logit_rows`): the bonus rows, full vocabulary,
    and this rank's block of the target rows, full vocabulary. With
    ``bonus_split`` (model_plan spec_verify_bonus_rows) ``bonus`` is this
    rank's block of the bonus rows too."""

    bonus: torch.Tensor
    target_rows: torch.Tensor
    bonus_split: bool = False


def _verify_logit_rows_from_shards(
    shard: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    vocab: int,
    tp: int,
    all_gather: Callable[[torch.Tensor], torch.Tensor],
    all_to_all: Callable[[torch.Tensor], torch.Tensor],
    split_bonus: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`compute_verify_logit_rows` past the LM head: from this rank's vocab
    shard of every logits row ``[rows, shard_vocab]``, the bonus rows' full
    logits (``all_gather`` along the vocab) and this rank's block of the
    target rows, full vocabulary (``all_to_all`` of ``[tp, rows / tp,
    shard_vocab]``: block d to rank d, block r of the result from rank r).
    Pad columns past ``vocab`` dropped, as the gathered head does.

    ``split_bonus`` (model_plan spec_verify_bonus_rows): the bonus rows go
    in the same all-to-all, block d of them (``reqs / tp`` rows, the target
    split's partition) appended to target block d, so the bonus result is
    this rank's bonus block ``[reqs / tp, vocab]``; no all-gather."""
    if split_bonus:
        num_rows, num_reqs = (
            target_logits_indices.shape[0],
            bonus_logits_indices.shape[0],
        )
        per_t, per_b = num_rows // tp, num_reqs // tp
        idx = torch.cat(
            [
                target_logits_indices.reshape(tp, per_t),
                bonus_logits_indices.reshape(tp, per_b),
            ],
            dim=1,
        ).reshape(-1)
        sel = torch.index_select(shard, 0, idx)
        shard_vocab = sel.shape[1]
        recv = all_to_all(sel.reshape(tp, per_t + per_b, shard_vocab).contiguous())
        rows = recv.permute(1, 0, 2).reshape(per_t + per_b, tp * shard_vocab)
        return rows[per_t:, :vocab], rows[:per_t, :vocab]
    bonus = all_gather(torch.index_select(shard, 0, bonus_logits_indices))[:, :vocab]
    target = torch.index_select(shard, 0, target_logits_indices)
    num_rows, shard_vocab = target.shape
    recv = all_to_all(target.reshape(tp, num_rows // tp, shard_vocab).contiguous())
    rows = recv.permute(1, 0, 2).reshape(num_rows // tp, tp * shard_vocab)
    return bonus, rows[:, :vocab]


def _pad_lanes_128(x: torch.Tensor) -> torch.Tensor:
    """``x [rows, w]`` zero-padded to a multiple of 128 columns."""
    pad = -x.shape[-1] % 128
    return torch.nn.functional.pad(x, (0, pad)) if pad else x


def _tp_all_to_all(x: torch.Tensor) -> torch.Tensor:
    """``all_to_all_single`` of ``x [tp, ...]`` over the TP group: the armed
    Pallas all-to-all (`pallas_all_reduce.tp_all_to_all`) when it takes x,
    else torch's functional collective."""
    from torch.distributed import _functional_collectives as funcol
    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed import pallas_all_reduce

    out = pallas_all_reduce.tp_all_to_all(x)
    if out is not None:
        return out
    group = get_tp_group().device_group
    out = funcol.all_to_all_single(x.contiguous(), None, None, group)
    if isinstance(out, funcol.AsyncCollectiveTensor):
        out = funcol.wait_tensor(out)
    return out


def _verify_rows_uniform(
    md: SpecDecodeMetadata,
    shape: tuple[int, ...],
    device: torch.device,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """`torch.rand(shape)` for a tensor over a verify chunk's padded rows
    (``shape[0]`` = padded_logits_length).

    Under TPU_SPEC_VERIFY_COARSE_PAD the draw is taken at the token-bucket
    row count (`md.rng_rows`) and zero-padded (or cut) to ``shape[0]``: the
    generator advances exactly as without the switch, and every real row
    gets the same uniforms. The rows past the real ones are padding the
    verify programs never read into a real request's result."""
    rows = getattr(md, "rng_rows", None)
    if rows is None or rows == shape[0]:
        return torch.rand(
            shape, dtype=torch.float32, device=device, generator=generator
        )
    u = torch.rand(
        (rows, *shape[1:]), dtype=torch.float32, device=device, generator=generator
    )
    if rows > shape[0]:
        return u[: shape[0]]
    pad = [0, 0] * (len(shape) - 1) + [0, shape[0] - rows]
    return torch.nn.functional.pad(u, pad)


def _fixed_shape_copy_slice(
    from_tensor: torch.Tensor, to_tensor: torch.Tensor, length: int
) -> torch.Tensor:
    """vLLM's `copy_slice` for a device target: copy the whole staging
    tensor, not its first `length` rows, and return the same `[:length]`
    view. The rows past `length` are never read, so every read value is
    the one `copy_slice` writes."""
    if to_tensor.device.type == "cpu" or from_tensor.shape != to_tensor.shape:
        from vllm.v1.utils import copy_slice

        return copy_slice(from_tensor, to_tensor, length)
    to_tensor.copy_(from_tensor, non_blocking=True)
    return to_tensor[:length]


def install_fixed_shape_sampling_copies() -> None:
    """Route upstream InputBatch's sampling-metadata uploads
    (`_make_sampling_metadata`: temperature, top_p, top_k, penalties)
    through `_fixed_shape_copy_slice` (TPU_SAMPLING_METADATA_FIXED_SHAPE_COPIES).

    Upstream writes `device[:num_reqs].copy_(cpu[:num_reqs])`, an in-place
    write into a view whose length is the live request count. On TPU each
    new count compiles an eager `copy_ + as_strided_inverse` program, so a
    served run compiled one per request count after warmup (c48: 48, c64:
    64), each mid-serving. A full-length copy is one program."""
    from vllm.v1.worker import gpu_input_batch

    gpu_input_batch.copy_slice = _fixed_shape_copy_slice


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
        next_tokens: int tensor of tokens from the previous async step.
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
    new_token_values = next_tokens[safe_idx].to(input_ids.dtype)
    original_values = input_ids[token_in_tpu_cur_input_indices]
    update_values = torch.where(mask, new_token_values, original_values)
    input_ids.scatter_(0, token_in_tpu_cur_input_indices, update_values)
    return input_ids


logger = init_logger(__name__)


# Built eagerly in load_model (TPU_SPEC_GATHER_IN_BOUNDS) by
# `_spec_row_gather_op` (custom_ops/row_gather_op.py) and kept in this module
# global: Dynamo cannot build a jax_op inside a traced function.
_SPEC_ROW_GATHER_OP = None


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


def _rotate_precompile_sweep(items: Collection[Any], sweep: str) -> list[Any]:
    """Start this local rank at its own share of a precompile sweep.

    Under TPU_PARALLEL_PRECOMPILE every rank walks every shape of the sweep.
    Starting each local rank at its own share (8 local ranks per host, as
    compile_all_ranges assumes) lets the ranks of a host compile different
    shapes first, so later shapes are mostly loads from the compile cache they
    share. Ranks then reach a given shape at different times, which is safe
    only for shapes whose graphs hold no collective (callers keep the others
    out of the rotation); the tests in
    tests/runner/test_rejection_sampler_sweep.py and
    tests/runner/test_sampler_sweeps.py trace them to check.
    """
    items = list(items)
    if not envs.TPU_PARALLEL_PRECOMPILE or not items:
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


# The sampler variants of the synthetic one-row verify, in warm-up order: a
# step picks one from its requests' sampling params
# (`_sampler_topk_candidates`, `_sampler_applies_topk_topp`,
# `_sampler_applies_top_k`), and each is its own compiled program.
SAMPLER_VARIANTS = ("full", "no_topk_topp", "top_p", "topk_candidates")


def sampler_variant_name(
    topk_candidates: int, apply_topk_topp: bool, apply_top_k: bool
) -> str:
    """The SAMPLER_VARIANTS name of a sampler call's static arguments."""
    if topk_candidates:
        return "topk_candidates"
    if not apply_topk_topp:
        return "no_topk_topp"
    if not apply_top_k:
        return "top_p"
    return "full"


def default_sampler_variant(
    defaults: dict[str, Any], vocab_size: int, candidate_blocks: int
) -> str:
    """The sampler variant a batch of requests that all keep the default
    sampling params ``defaults`` (ModelConfig.get_diff_sampling_param) picks,
    with speculative decoding on. Mirrors SamplingParams (greedy drops top-k
    and top-p), InputBatch.add_request (top-k is set only for
    0 < top_k < vocab_size, top-p for top_p < 1) and the runner's three
    variant choices."""
    temperature = defaults.get("temperature", 1.0)
    top_k = defaults.get("top_k") or 0
    top_p = defaults.get("top_p", 1.0)
    if temperature is not None and temperature < 1e-5:
        return "no_topk_topp"
    has_top_k = 0 < top_k < vocab_size
    has_top_p = top_p is not None and top_p < 1
    if not has_top_k:
        return "top_p" if has_top_p else "no_topk_topp"
    if candidate_blocks and 1 <= top_k <= candidate_blocks // 2:
        return "topk_candidates"
    return "full"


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


def _spec_warmup_num_output_tokens(
    requests: Mapping[str, Any], req_ids: list[str]
) -> list[int]:
    """Output-token counts for synthetic async spec-decode cached requests.

    A real async scheduler reports ``num_output_tokens`` as its real outputs
    plus the placeholders of the steps in flight, which is never below the
    runner's optimistic ``output_token_ids`` (each step appends 1 + num_draft
    placeholders that ``_modify_prev_results`` rolls back later). A smaller
    count makes ``_update_states`` truncate ``output_token_ids`` and rewind
    ``num_tokens_no_spec`` under the in-flight step; its roll-back then starts
    before the request's first token and writes an empty (or wrong) slice of
    ``token_ids_cpu`` ("could not broadcast input array from shape (2,) into
    shape (0,)"). Report the runner's own count, as the scheduler would.
    """
    return [len(requests[req_id].output_token_ids) for req_id in req_ids]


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
    failed_recving: set[str],
    kv_connector_worker_meta: Any | None,
    invalid_block_ids: set[int],
    invalid_block_group_index: int | None,
    kv_connector_stats: Any | None = None,
) -> KVConnectorOutput:
    """Build the runner's KVConnectorOutput.

    ``failed_recving`` needs vLLM >= 0.31 (the pin is v0.32.0).
    ``invalid_block_group_index`` is passed only when ``KVConnectorOutput``
    has it. v0.32.0 does not, so it rejects block-level load failures on
    multi-group KV layouts; connectors for those layouts must report failed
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
SAMPLING_EPS = 1e-5


def _get_sequence_layout_planner_for_runner(runner: Any):
    return runner.sequence_layout_planner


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


# top_p of a padding request under TPU_SAMPLER_TOP_P_SKIP_PAD
# (kernels/top_p_sample.PAD_TOP_P).
_PAD_TOP_P = 2.0


def _verify_target_rows(rows: int, num_reqs: int, k: int, tp: int) -> int:
    """The leading rows of a split verify's ``rows`` target rows (the token
    bucket's length) that requests can fill, rounded up to whole row-split
    blocks of ``tp``: at most ``k`` per padded request, and at most ``k`` of
    every ``k + 1`` tokens of the bucket (each request's bonus token takes
    one). The rest only pad the target rows (index 0, the padding segment);
    dropping them takes every rank's block down alike, the all-to-all of the
    split head with it. Real rows keep their indices, so their keyed draws
    and the verify's output are the same. ``rows`` when that is no fewer or
    the row split would not take them. Relies on
    `get_spec_decode_metadata`'s layout: real target rows first, at most
    ``k`` a request, padding only at the tail."""
    need = min(k * num_reqs, rows * k // (k + 1))
    live = -(-need // tp) * tp
    if live >= rows or live < envs.TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS:
        return rows
    return live


def _verify_bonus_rows(num_reqs: int, rows: int, k: int, tp: int) -> int:
    """The leading bonus rows (one per padded request) of a split verify
    whose ``rows`` target rows fill a token bucket: the requests it can
    hold, rounded up to whole row-split blocks of ``tp``; ``num_reqs`` when
    that is no fewer. The rest are padding requests'. Each request takes
    ``k + 1`` of the bucket's tokens: the fused post program only takes
    steps whose every request has ``k`` drafts (`_fused_post_reject`,
    "draft_len"); with shorter drafts more requests would fit."""
    live = -(-min(num_reqs, rows // (k + 1)) // tp) * tp
    return min(live, num_reqs)


def _fused_post_over_cap(num_reqs: int, k: int) -> bool:
    """Whether a decode step of `num_reqs` requests at `k` drafts is past
    TPU_SPEC_FUSED_POST_BACKBONE_MAX_TOKENS (0: no cap)."""
    cap = envs.TPU_SPEC_FUSED_POST_BACKBONE_MAX_TOKENS
    return cap > 0 and num_reqs * (1 + k) > cap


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
    # Default for a runner built without __init__.
    _pp_wave: PPWave | PPRing | None = None
    _pp_timing: Any = None

    def _pp_forward_timing(self) -> Any:
        """Per-stage forward timing of a pipeline (`distributed.pp_timing`)."""
        if self._pp_timing is None:
            from vllm.distributed.parallel_state import get_pp_group

            from vllm_torchtpu.distributed.pp_timing import PPForwardTiming

            self._pp_timing = PPForwardTiming(get_pp_group().rank_in_group)
        return self._pp_timing

    _dp_step_other_decode: bool = False
    # TPU_SPEC_FUSED_POST_BACKBONE: the verify logits' dtype (the keyed
    # sampling params take it), known once the warm-up ran the head; the
    # fused path stays off until then.
    _fused_post_logits_dtype: torch.dtype | None = None
    _fused_post_bodies: tuple | None = None
    # The split verify head's body (`_fused_post_backbone` on split steps).
    _fused_post_split_head: Any = None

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

    def _dspark_handoff_sync_tensors(self) -> list[torch.Tensor] | None:
        """What a DSpark PD producer waits for after building the draft
        context: None (the whole device) by default.

        A pipeline producer that registers its Stage-3 sends ahead of the
        finish (MiniMax M3 plan knob pp_register_ahead) waits for its draft
        layers' KV caches only. A whole-device wait also waits for every
        Raiden DMA in flight, so one long push held the last stage, and the
        pipeline behind it, for up to the transfer timeout. Waiting on the
        draft caches still materializes the context writes before the
        step's tokens, and so the finish, can reach the consumer."""
        cached = getattr(self, "_dspark_handoff_sync_cache", False)
        if cached is not False:
            return cached
        tensors: list[torch.Tensor] | None = None
        from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
            _minimax_pipeline_registers_ahead,
        )

        if _minimax_pipeline_registers_ahead(self.vllm_config):
            names = getattr(self.drafter, "_draft_attn_layer_names", None) or ()
            context = self.vllm_config.compilation_config.static_forward_context
            found: list[torch.Tensor] = []
            for name in sorted(names):
                cache = getattr(context.get(name), "kv_cache", None)
                if isinstance(cache, (list, tuple)):
                    cache = cache[0] if cache else None
                if isinstance(cache, torch.Tensor) and cache.numel() > 0:
                    found.append(cache)
            if found:
                tensors = found
            else:
                logger.warning(
                    "DSpark PD producer: no draft KV caches found for %s; "
                    "keeping the whole-device sync after the draft context",
                    sorted(names),
                )
        self._dspark_handoff_sync_cache = tensors
        return tensors

    def _dspark_handoff_enqueue_only(self) -> bool:
        """Whether the DSpark PD handoff only enqueues the draft context
        writes (plan knob pp_dspark_handoff_async): a pipeline producer that
        registers its Stage-3 sends ahead with packed staging, whose
        transfers read the staging rows. The pack fills them after these
        writes in device order and syncs them before the send registers."""
        cached = getattr(self, "_dspark_handoff_enqueue_only_cache", None)
        if cached is None:
            from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
                _minimax_pipeline_registers_ahead,
                pd_staging_rows,
            )
            from vllm_torchtpu.platforms.pp_validation import (
                pp_dspark_handoff_async,
            )

            cached = bool(
                pd_staging_rows(self.vllm_config) > 0
                and _minimax_pipeline_registers_ahead(self.vllm_config)
                and pp_dspark_handoff_async(self.vllm_config)
            )
            self._dspark_handoff_enqueue_only_cache = cached
        return cached

    @property
    def _dspark_handoff_nonblocking(self) -> bool:
        """prefill_async on a DSpark PD producer under async scheduling: the
        prefill handoff does not wait for the drafter's KV writes; they are
        fenced under the sampled-token copy instead."""
        return bool(
            self._is_dspark_pd_producer
            and self.scheduler_config.async_scheduling
            and prefill_async.enabled(self.vllm_config)
        )

    def _materialize_dspark_handoff(self, copy_state: AsyncTPUCopyState | None) -> bool:
        """Materializes a DSpark PD producer's drafter context-KV writes
        before Raiden can read them; returns whether they are fenced under
        the sampled-token copy (no host wait)."""
        # Context projections are deferred TPU graphs. A hardware-only
        # barrier does not materialize their writes before Raiden reads.
        if self._dspark_handoff_nonblocking and copy_state is not None:
            # prefill_async: enqueue them (and the packed staging of the
            # sends registered ahead in this step, which must read them)
            # without waiting. The ready event of the sampled-token copy
            # moves behind all of it, and a consumer pulls only once the
            # first token is out.
            synchronize_tensors(None, wait=False)
            self._drain_ahead_sends_after_forward(fenced=True)
            copy_state.fence_pending_device_work()
            return True
        # The draft KV caches only, and enqueue-only on a pipeline's last
        # stage, when the model asks (`_dspark_handoff_sync_tensors`,
        # `_dspark_handoff_enqueue_only`); else the whole device.
        synchronize_tensors(
            self._dspark_handoff_sync_tensors(),
            wait=not self._dspark_handoff_enqueue_only(),
        )
        if self._dspark_handoff_nonblocking:
            # No token copy to fence under: pack with a host wait.
            self._drain_ahead_sends_after_forward(fenced=False)
        return False

    def _drain_ahead_sends_after_forward(self, *, fenced: bool) -> None:
        """Lets each KV connector enqueue device work for the sends published
        ahead of this step's finish (packed staging) after the step's KV
        writes (prefill_async). ``fenced``: the caller fences everything
        enqueued so far under the sampled-token copy, so the connector need
        not wait for that work on the host."""
        if not has_kv_transfer_group():
            return
        connector = get_kv_transfer_group()
        for child in (connector, *getattr(connector, "_connectors", ())):
            drain = getattr(child, "drain_ahead_sends_after_forward", None)
            if drain is not None:
                drain(fenced=fenced)

    @property
    def _fence_spec_kv_under_token_copy(self) -> bool:
        """A KV producer whose Stage-3 registration is published ahead of
        the finish must have every KV write of a step, the drafter's
        included, executed before that step's sampled tokens reach the
        host (the consumer pulls as soon as the first token is out)."""
        if not self._is_async_drafter:
            return False
        transfer_config = self.vllm_config.kv_transfer_config
        if (
            envs.TPU_SPEC_KV_FENCE_SKIP_OFFLOAD
            and transfer_config is not None
            and getattr(transfer_config, "kv_connector", None)
            == "TPURaidenOffloadingConnector"
        ):
            # Offloading only (kv_both): no consumer pulls on the first
            # token, and the connector's save fence follows the drafter.
            return False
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

        if envs.TPU_SAMPLING_METADATA_FIXED_SHAPE_COPIES:
            install_fixed_shape_sampling_copies()
            logger.info(
                "TPU_SAMPLING_METADATA_FIXED_SHAPE_COPIES=1: sampling metadata "
                "uploads at full length"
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
        # Whether another DP rank ran a decode this step; SrptPrefillScheduler
        # applies VLLM_TPU_SRPT_ATTN_WORK_CAP only while some rank decodes.
        self._dp_step_other_decode = False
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
        # Debug only (TPU_LM_HEAD_E4M3_DUMP): saves the LM head inputs.
        self._lm_head_dump = None
        self._pre_async_results: AsyncPreResults | None = None
        # Debug: per-step emitted tokens by batch size / row position
        # (additional-config spec_al_debug_every, steps between logs; 0 = off).
        from vllm_torchtpu.runner.tpu_runner_async_output import (
            SpecTokensPerStepStats,
        )

        SpecTokensPerStepStats.every = int(
            (self.vllm_config.additional_config or {}).get("spec_al_debug_every", 0)
        )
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
        # TODO: Extract this non-blocking H2D buffer staging and recycling
        # lifecycle into a standalone helper class in a future refactor.
        self._unfenced_h2d_sources: list[tuple[torch.Tensor, Callable[[], None]]] = []
        self._fenced_h2d_sources: list[tuple[torch.Tensor, Callable[[], None]]] = []
        self._free_h2d_sources: dict[tuple[int, torch.dtype], list[torch.Tensor]] = {}
        # TPU_REUSE_UNCHANGED_BLOCK_TABLES: per metadata walk, the last packed
        # block tables' bytes and their device copy.
        self._staged_block_tables_reuse: dict[tuple, tuple[tuple, torch.Tensor]] = {}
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
        from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
            raiden_connector_extra_config,
            supports_dspark_pd_producer_without_unified_pool,
        )
        from vllm_torchtpu.platforms.pp_validation import admits_pp_dspark_producer

        prefill_async.check_async_scheduling(self.vllm_config)
        # prefill_async on a DSpark PD producer under async scheduling: the
        # handoff enqueues the drafter's KV writes without a host wait and
        # fences them under the sampled-token copy (sample_tokens).
        self._is_dspark_pd_producer = bool(
            transfer_config is not None
            and transfer_config.is_kv_producer
            and raiden_connector_extra_config(self.vllm_config) is not None
            and speculative_config is not None
            and speculative_config.method == "dspark"
        )
        if self._is_dspark_pd_producer:
            if not self._unified_kv_layout and not (
                supports_dspark_pd_producer_without_unified_pool(self.vllm_config)
            ):
                raise ValueError(
                    "DSpark PD requires the unified block pool or an admitted "
                    "Stage-3 connector with --disable-hybrid-kv-cache-manager."
                )
            prefill_async.check_dspark_producer_scheduling(self.vllm_config)
            if self.parallel_config.pipeline_parallel_size != 1 and not (
                admits_pp_dspark_producer(self.vllm_config)
            ):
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
        # Device counter of the synthetic verify's in-graph uniforms
        # (TPU_SPEC_SYNTHETIC_INGRAPH_RNG); seeded like the generator.
        self._synthetic_rng_counter: torch.Tensor | None = None
        # TPU_SAMPLER_SHARD_LAYOUT: the LM head's (shard width, vocab), set
        # when the shard-layout top-p kernel is armed.
        self._sampler_shard_geometry: tuple[int, int] | None = None
        self._spec_glue_logged: set[str] = set()
        # JAX Mesh for shard_map ops in TPU kernels. Real DP is vLLM
        # multi-engine DP, so this per-worker mesh only has a model axis.
        self.mesh = self._create_mesh_for_parallelism()
        self.batch_counter = 0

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
        self._pp_pending_kv_save_nan_check: KVSaveNanCheck | None = None

        # Tracks token padding in each step.
        self._token_padding_state: token_padding.TokenPaddingState | None = None
        # Set at load when TPU_GREEDY_TOP_TOKENS is on.
        self._greedy_head_owner: torch.nn.Module | None = None
        # This rank's TP rank (int32 [1]) when the synthetic one-row verify
        # splits its requests' rows over the TP ranks; set at load.
        self._synthetic_row_rank: torch.Tensor | None = None
        # Whether the model returns the final hidden states of some steps
        # row-sharded over TP (`_shard_final_hidden_states`); set at load.
        self._final_rows_sharded = False

        self._init_phased_profiling()
        self._guard_eval_skipper = GuardEvalSkipper(
            envs.TPU_HOST_SKIP_GUARD_EVAL_AFTER_STEPS
        )
        # TPU_HOST_SAMPLING_PARAMS_REUSE: (key, device tuple, host sources).
        self._sampling_params_reuse: tuple | None = None
        self._stage_timing = RunnerStageTiming(
            profiler_rank, device_events=not envs.TPU_HOST_STAGE_TIMING_HOST_ONLY
        )
        self._bucket_stats = BucketStats(enabled=profiler_rank == 0)
        self._token_copy_handoff = (
            TokenCopyHandoff() if envs.VLLM_TPU_TOKEN_COPY_HANDOFF else None
        )
        if self._token_copy_handoff is not None:
            logger.info(
                "TokenCopyHandoff: on (VLLM_TPU_TOKEN_COPY_HANDOFF=1; async "
                "scheduling=%s)",
                self.scheduler_config.async_scheduling,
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

    def maybe_wait_for_kv_save(self, nan_check: KVSaveNanCheck | None = None) -> None:
        if has_kv_transfer_group():
            from vllm_torchtpu.distributed import pp_timing

            connector = get_kv_transfer_group()
            with pp_timing.host_span("kvsave"):
                if nan_check is None:
                    connector.wait_for_save()
                else:
                    wait_for_save_with_nan_check(connector, nan_check)

    def maybe_overlap_kv_connector_drain(self, scheduler_output) -> None:
        """Runs the Stage-3 packed load drain while the forward is in flight.

        Off unless TPU_RAIDEN_STAGE3_OVERLAP_LOAD_DRAIN is set. Every TP rank
        reaches this call at the same point of the step, which the drain's
        collectives need.
        """
        if (
            not dist_utils.get_stage3_overlap_load_drain_enabled()
            or not has_kv_transfer_group()
        ):
            return
        connector = get_kv_transfer_group()
        for child in (connector, *getattr(connector, "_connectors", ())):
            drain = getattr(child, "overlap_stage3_load_drain", None)
            if drain is not None:
                drain(scheduler_output.finished_req_ids)

    def get_finished_kv_transfers(self, scheduler_output):
        if not has_kv_transfer_group():
            self._stage_timing.take_samples()
            return None, None, set(), None, set(), None, None
        kv_connector = get_kv_transfer_group()
        # get_transfer_results, not get_finished: only it carries
        # failed_recving, the per-request failure channel that multi-group
        # KV layouts require (vLLM rejects invalid_block_ids for them).
        from vllm_torchtpu.distributed import pp_timing

        with pp_timing.host_span("kvfin"):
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
            failed_recving,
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
            failed_recving,
            worker_meta,
            invalid_block_ids,
            invalid_block_group_index,
            kv_connector_stats,
        ) = self.get_finished_kv_transfers(scheduler_output)
        kv_connector_output = _build_kv_connector_output(
            finished_sending=finished_sending,
            finished_recving=finished_recving,
            failed_recving=failed_recving,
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
        # TPU_SPEC_VERIFY_COARSE_PAD: verify rows padded to a coarse ladder,
        # not the token buckets (`verify_logits_paddings`).
        self._spec_verify_coarse_pad = bool(
            self.speculative_config and coarse_pad_enabled()
        )
        if self._spec_verify_coarse_pad:
            logger.info(
                "TPU_SPEC_VERIFY_COARSE_PAD=1: verify rows padded to %s",
                verify_logits_paddings(self),
            )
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
            # isinstance, not an exact type match: on TPU these are the
            # out-of-tree subclasses from layers/adapter/rotary_embedding.py.
            if not isinstance(
                module,
                (
                    RotaryEmbedding,
                    MRotaryEmbedding,
                    MRotaryEmbeddingInterleaved,
                ),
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
        self._refresh_smem_request_caps()
        with set_current_vllm_config(self.vllm_config):
            return self.kv_cache_manager.get_kv_cache_spec()

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        with set_current_vllm_config(self.vllm_config):
            self.kv_cache_manager.initialize_kv_cache(kv_cache_config)
        if envs.TPU_DRAFT_ATTEND_MERGE and self._is_async_drafter:
            # Its self-test runs on the bound draft caches' page shape.
            from vllm_torchtpu.layers.adapter.cp_draft_attention import (
                arm_attend_merge,
            )

            arm_attend_merge(self._async_drafter.draft_model)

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
        # A scheduling gap does not release the request's recurrent state.
        # Preemption/resume invalidation is handled by _update_states.
        live_req_ids = self.requests.keys()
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
                # The scheduler bounds running requests by max_num_reqs;
                # preempted owners release their slots in _update_states.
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
        assert self.kv_cache_config is not None
        num_blocks = self.kv_cache_config.num_blocks
        pool_sets: dict[int, list[torch.Tensor]] = {}
        seen: set[int] = set()
        from vllm_torchtpu.core import draft_window

        window = draft_window.worker()
        for cache in self.kv_caches:
            if id(cache) in seen:
                continue
            seen.add(id(cache))
            if window is not None and window.is_draft_tensor(cache):
                # pp_draft_kv_window side cache: a copy-on-write tail inside
                # the window is cut from the hit (`DraftWindowPool.cap_local`).
                continue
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
        self, start_index: int, num_reqs: int, num_scheduled_tokens_per_req: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._pre_async_results is None or num_reqs <= 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

        layout_plan = self._last_sequence_layout_plan
        req_id_to_index = self._pre_async_results.req_id_to_index_copy
        req_ids = self.input_batch.req_ids

        # 1+K for spec — `[bonus, draft_1..K]`), so a request's source span
        # starts at `position * stride`.
        stride = 1
        if (
            self.speculative_config is not None
            and self._pre_async_results.spec_decode_num_rejected_tokens is not None
        ):
            stride = 1 + self.speculative_config.num_speculative_tokens

        n_sched_arr = np.asarray(num_scheduled_tokens_per_req[:num_reqs], dtype=np.int32)
        ends = np.cumsum(n_sched_arr, dtype=np.int32)
        starts = ends - n_sched_arr

        matched_starts: list[int] = []
        matched_lens: list[int] = []
        matched_srcs: list[int] = []
        for i in range(num_reqs):
            req_id = req_ids[start_index + i]
            assert req_id is not None
            pos = req_id_to_index.get(req_id)
            if pos is None:
                continue
            n_sched = int(n_sched_arr[i])
            if n_sched <= 0:
                continue
            matched_starts.append(int(starts[i]))
            matched_lens.append(n_sched)
            matched_srcs.append(int(pos) * stride)

        if not matched_starts:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

        m_starts = np.asarray(matched_starts, dtype=np.int32)
        m_lens = np.asarray(matched_lens, dtype=np.int32)
        m_srcs = np.asarray(matched_srcs, dtype=np.int32)
        if len(m_lens) == 1 or bool(np.all(m_lens == m_lens[0])):
            k = int(m_lens[0])
            offsets = np.arange(k, dtype=np.int32)
            req_major = (m_starts[:, None] + offsets[None, :]).reshape(-1)
            src_indices = (m_srcs[:, None] + offsets[None, :]).reshape(-1)
        else:
            total = int(m_lens.sum())
            seg_ends = np.cumsum(m_lens, dtype=np.int32)
            seg_starts = seg_ends - m_lens
            offsets = np.arange(total, dtype=np.int32) - np.repeat(seg_starts, m_lens)
            req_major = np.repeat(m_starts, m_lens) + offsets
            src_indices = np.repeat(m_srcs, m_lens) + offsets

        if layout_plan is None:
            return req_major, src_indices

        token_slice = layout_plan.token_slice
        if token_slice.step not in (None, 1):
            raise RuntimeError(
                "SequenceLayoutPlan only supports contiguous "
                "token slices for local index mapping."
            )
        if token_slice.stop is None:
            raise RuntimeError(
                "SequenceLayoutPlan requires a finite "
                "token_slice stop for local index mapping."
            )
        remap = layout_plan._request_major_to_packed_token_indices
        if remap is not None:
            packed = np.asarray(remap, dtype=np.int32)[req_major]
        else:
            packed = req_major
        local_start = int(token_slice.start or 0)
        local_end = int(token_slice.stop)
        mask = (packed >= local_start) & (packed < local_end)
        if not bool(mask.any()):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        return (
            (packed[mask] - local_start).astype(np.int32, copy=False),
            src_indices[mask].astype(np.int32, copy=False),
        )

    def _prefix_substitution_source(
        self,
        input_ids: torch.Tensor,
        token_in_tpu_cur_input_indices: np.ndarray,
        token_in_tpu_pre_next_tokens_indices: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """(parked source, prefix length as a 0-d device tensor) when the
        substitution writes input rows ``[0, m)`` in order from the source's
        first ``m`` rows (``m`` up to every row), else None."""
        n = len(input_ids)
        m = len(token_in_tpu_cur_input_indices)
        if (
            not getattr(self, "_fast_token_substitution", False)
            or self._pre_async_results is None
            or self._pre_async_results.next_tokens_tpu is None
            or m > n
        ):
            return None
        arange = np.arange(m, dtype=np.int32)
        if not (
            np.array_equal(token_in_tpu_cur_input_indices, arange)
            and np.array_equal(token_in_tpu_pre_next_tokens_indices, arange)
        ):
            return None
        src = self._pre_async_results.next_tokens_tpu
        if src.numel() < n:
            return None
        prefix_len = self._upload_unless_unchanged(
            "subst_prefix_len", torch.tensor(m, dtype=torch.int32)
        )
        return src, prefix_len

    def _drafts_from_async_source(
        self,
        input_ids: torch.Tensor,
        spec_decode_metadata: SpecDecodeMetadata,
        token_in_tpu_cur_input_indices: np.ndarray,
        token_in_tpu_pre_next_tokens_indices: np.ndarray,
    ) -> torch.Tensor | None:
        """TPU_SPEC_DRAFT_EXTRACT_FIXED_SHAPE: `extract_draft_token_ids` for a
        chunk with prefill tokens, without a program shaped by the chunk's
        token bucket. None keeps the eager gather.

        The eager gather over ``input_ids`` is a lazy graph keyed on the token
        bucket and the logits bucket; a chunk mixing decodes into a prefill
        meets a new pair often, and each new pair traced and compiled a fresh
        program inside the input-staging fence (~65 ms with the device idle).
        Decode-only chunks keep the eager gather, whose few shapes are warm.
        """
        positions = spec_decode_metadata.draft_positions_cpu
        pre = self._pre_async_results
        host_image = getattr(self, "_input_ids_host_image", None)
        if (
            positions is None
            or pre is None
            or pre.next_tokens_tpu is None
            or pre.next_tokens_tpu.dim() != 1
            or host_image is None
            or host_image.shape[0] != input_ids.shape[0]
            or input_ids.shape[0] <= positions.shape[0]
        ):
            return None
        from vllm_torchtpu.runner.tpu_runner_async_output import (
            gather_drafts_from_async_source,
            plan_drafts_from_async_source,
        )

        host_np = host_image.numpy()
        gather_index = plan_drafts_from_async_source(
            positions,
            host_np,
            token_in_tpu_cur_input_indices,
            token_in_tpu_pre_next_tokens_indices,
            pre.next_tokens_tpu.shape[0],
        )
        if gather_index is None:
            return None
        self._log_spec_glue_once("TPU_SPEC_DRAFT_EXTRACT_FIXED_SHAPE")
        host_values = np.ascontiguousarray(
            host_np[np.clip(positions, 0, host_np.shape[0] - 1)]
        )
        return gather_drafts_from_async_source(
            pre.next_tokens_tpu,
            stage_h2d_upload(self, torch.from_numpy(host_values)),
            stage_h2d_upload(self, torch.from_numpy(gather_index)),
            input_ids.dtype,
        )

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

        return _substitute_placeholder_token(
            input_ids,
            cur_input_indices,
            pre_next_tokens_indices,
            self._pre_async_results.next_tokens_tpu,
        )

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

    def _skip_device_sampling_metadata(self) -> None:
        """TPU_SKIP_DEVICE_SAMPLING_METADATA: stop upstream InputBatch from
        rebuilding ``sampling_metadata`` on every batch change. The TPU
        samplers read the CPU sampling tensors (`_padded_sampling_params`)
        and min_tokens has its own tracker, so nothing here reads the
        metadata, but each rebuild uploads temperature/top_p/top_k into their
        device copies (`copy_slice`, f32[num_reqs] into f32[max_num_reqs]):
        one program per distinct num_reqs compiled online, and host-to-device
        copies that queue behind KV-offload loads."""
        input_batch = self.input_batch
        if input_batch.is_pooling_model or getattr(
            input_batch, "_tpu_skips_sampling_metadata", False
        ):
            return
        input_batch._make_sampling_metadata = lambda: input_batch.sampling_metadata
        input_batch._tpu_skips_sampling_metadata = True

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
        # Disable vLLM's native GPU async spec-decode num_computed_tokens
        # correction. The TPU runner does its own async rejection correction,
        # so letting the base also correct would double-count.
        for req_state in self.requests.values():
            req_state.prev_num_draft_len = 0
        self._install_spec_token_room_guard()
        if envs.TPU_SKIP_DEVICE_SAMPLING_METADATA:
            self._skip_device_sampling_metadata()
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
        self._min_tokens.discard(scheduler_output.finished_req_ids)
        for new_req in scheduler_output.scheduled_new_reqs:
            self._min_tokens.add(new_req.req_id, new_req.sampling_params)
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
        pre_next_tokens_cpu = self._pre_async_results.wait_for_copy()
        assert pre_next_tokens_cpu is not None

        copy_state = self._pre_async_results.copy_state
        if envs.TPU_HOST_ASYNC_PARSE_ONCE and copy_state is not None:
            # One parse per step, shared with get_output().
            valid_sampled_token_ids, _ = copy_state.parse_valid_token_ids(
                len(pre_req_ids)
            )
        else:
            pre_next_tokens_cpu = pre_next_tokens_cpu[: len(pre_req_ids)]
            max_gen_len = pre_next_tokens_cpu.shape[-1]

            if max_gen_len == 1:
                valid_sampled_token_ids = pre_next_tokens_cpu.tolist()
            else:
                valid_mask = pre_next_tokens_cpu != INVALID_TOKEN_ID
                gen_lens = valid_mask.sum(dim=1).tolist()
                valid_sampled_token_ids = [
                    seq.tolist()
                    for seq in pre_next_tokens_cpu[valid_mask].split(gen_lens)
                ]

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
        drafts_per_chunk = self._drafts_per_chunk(drafts, state.num_reqs_list)
        # Bucketed drafters keep the sampler's padded rows (an exact-count slice
        # would compile a program per request count); others keep exact rows.
        bucketed = getattr(getattr(self, "drafter", None), "bucketed_drafts", False)
        if (
            envs.TPU_SPEC_GLUE_FUSION
            and len(next_tokens_per_chunk) == 1
            and state.spec_decode_metadata_list[0] is not None
        ):
            fused = self._fused_spec_substitution(
                drafts_per_chunk[0],
                next_tokens_per_chunk[0],
                state.num_reqs_list[0],
                state.spec_decode_metadata_list[0],
                bucketed,
            )
            if fused is not None:
                return fused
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

    def _spec_glue_rejected_len(self) -> int:
        """Fixed length of the parked rejected count under
        TPU_SPEC_GLUE_FUSION, so the next step's subtract program depends only
        on (padded num_reqs, padded num_tokens)."""
        return max(self.num_reqs_paddings)

    def _fused_spec_substitution(self, drafts_chunk, nt_chunk, num_reqs, md, bucketed):
        """`_assemble_async_spec_substitution` for a single verify chunk as one
        compiled program (TPU_SPEC_GLUE_FUSION); None when the chunk does not
        fit the fixed rejected-count length."""
        from vllm_torchtpu.runner.tpu_runner_async_output import (
            spec_substitution_glue,
        )

        assert self.speculative_config is not None
        rows = nt_chunk.shape[0] if bucketed else num_reqs
        rejected_len = self._spec_glue_rejected_len()
        if rows > rejected_len:
            return None
        self._log_spec_glue_once("TPU_SPEC_GLUE_FUSION")
        src_len = self.max_num_reqs * (
            1 + self.speculative_config.num_speculative_tokens
        )
        glue = spec_substitution_glue
        if envs.TPU_HOST_DYNAMO_DIRECT:
            from vllm_torchtpu.runner.dynamo_direct import direct_function

            glue = direct_function(
                spec_substitution_glue,
                lambda *a: TPUModelRunner._compiled_call(
                    self, "spec_substitution_glue", spec_substitution_glue, *a
                ),
            )
        src, spec_num_rejected = glue(
            nt_chunk,
            drafts_chunk,
            md.draft_lengths,
            rows,
            None if bucketed else num_reqs,
            src_len,
            rejected_len,
        )
        num_draft_per_req = {r: int(md.draft_lengths_cpu[r]) for r in range(num_reqs)}
        next_token_indices = {r: r for r in range(num_reqs)}
        return [src], next_token_indices, spec_num_rejected, num_draft_per_req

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
            zeros_len = chunk_padded_num_reqs
            if (
                envs.TPU_SPEC_GLUE_FUSION
                and len(combined_real_lens) == 1
                and chunk_padded_num_reqs <= self._spec_glue_rejected_len()
            ):
                # Same fixed length as the fused verify path, so the next
                # step's subtract program sees one rejected-count shape.
                zeros_len = self._spec_glue_rejected_len()
            num_rejected_chunks.append(
                torch.zeros(zeros_len, dtype=torch.int32, device=src.device)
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
        if (bucket_stats := getattr(self, "_bucket_stats", None)) is not None:
            bucket_stats.record(
                local_padded_total_num_scheduled_tokens,
                local_total_num_scheduled_tokens,
            )
        local_token_slice = layout_plan.token_slice
        if layout_plan.kind is SequenceLayoutKind.ALL:
            # Zero out to avoid spurious values from prev iteration.
            self.input_ids_cpu[
                total_num_scheduled_tokens:padded_total_num_scheduled_tokens
            ] = 0
        async_subtract = bool(
            self.scheduler_config.async_scheduling
            and self.speculative_config
            and self._pre_async_results is not None
            and self._pre_async_results.spec_decode_num_rejected_tokens is not None
            and self._pre_async_results.req_id_to_index_copy
        )
        packed = (
            async_subtract
            and envs.TPU_HOST_PACK_PREP_UPLOAD
            and envs.TPU_SPEC_GLUE_FUSION
            and not self.uses_mrope
            and self.input_ids_cpu[local_token_slice].shape[0]
            == padded_total_num_scheduled_tokens
        )
        if envs.TPU_SPEC_DRAFT_EXTRACT_FIXED_SHAPE:
            # Host image of the upload; not rewritten before the next chunk's
            # input-staging fence wait, after this chunk's drafts are planned.
            self._input_ids_host_image = self.input_ids_cpu[local_token_slice]
        if packed:
            target_num_reqs = (
                self.num_reqs_max_model_len
                if use_max_model_len
                else self.num_reqs_most_model_len
            )
            assert target_num_reqs is not None
            seq_idx_np, pos_idx_np = self._rejected_subtract_indices(
                target_num_reqs,
                padded_total_num_scheduled_tokens,
                num_reqs,
                start_index,
                num_scheduled_tokens_per_req,
            )
            self.input_ids, seq_lens, self.position_ids = self._packed_prep_upload(
                local_token_slice, target_num_reqs, seq_idx_np, pos_idx_np
            )
        else:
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

        # Async spec: seq_lens/positions were advanced optimistically (every
        # draft from the previous step assumed accepted). Subtract the real
        # per-request rejected count on-device, keyed by req position.
        # req_id_to_index_copy is empty for zero-token results that
        # _flush_disjoint_async_results() keeps until sample_tokens() waits on
        # their copy. Nothing maps then, and under PCP the full-size index arrays
        # below would not match this rank's shard of position_ids.
        if async_subtract and not packed:
            from vllm_torchtpu.runner.tpu_runner_async_output import (
                subtract_num_rejected_tokens,
                subtract_num_rejected_tokens_compiled,
            )

            subtract = subtract_num_rejected_tokens
            if envs.TPU_SPEC_GLUE_FUSION:
                self._log_spec_glue_once("TPU_SPEC_GLUE_FUSION")
                subtract = subtract_num_rejected_tokens_compiled
                if envs.TPU_HOST_DYNAMO_DIRECT:
                    from vllm_torchtpu.runner.dynamo_direct import direct_function

                    subtract = direct_function(
                        subtract_num_rejected_tokens_compiled,
                        lambda *a: TPUModelRunner._compiled_call(
                            self,
                            "subtract_num_rejected_tokens_compiled",
                            subtract_num_rejected_tokens_compiled,
                            *a,
                        ),
                    )

            seq_idx_np, pos_idx_np = self._rejected_subtract_indices(
                target_num_reqs,
                padded_total_num_scheduled_tokens,
                num_reqs,
                start_index,
                num_scheduled_tokens_per_req,
            )
            seq_lens, self.position_ids = subtract(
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
        if self.mamba_slot_read_offsets is None:
            self._request_distribution_cpu[0] = chunk_num_decode
            self._request_distribution_cpu[1] = chunk_static_verify_end
            self._request_distribution_cpu[2] = num_reqs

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
            if use_max_model_len:
                qsl_host = self.query_start_loc_cpu[: self.num_reqs_max_model_len + 1]
            else:
                assert self.num_reqs_most_model_len is not None
                qsl_host = self.query_start_loc_cpu[: self.num_reqs_most_model_len + 1]
            query_start_loc = self._upload_unless_unchanged("query_start_loc", qsl_host)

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

            if self.mamba_slot_read_offsets is None:
                request_distribution = self._upload_request_distribution()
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
        assert request_distribution is not None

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
        cur_input_indices, pre_next_tokens_indices = (
            self._prepare_async_token_substitution_indices(
                start_index, num_reqs, num_scheduled_tokens_per_req
            )
        )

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

    def _rejected_subtract_indices(
        self,
        target_num_reqs: int,
        num_tokens: int,
        num_reqs: int,
        start_index: int,
        num_scheduled_tokens_per_req,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Index of each seq_lens slot / position slot into the previous
        async step's rejected counts (-1: unchanged)."""
        seq_idx_np = np.full(target_num_reqs, -1, dtype=np.int32)
        pos_idx_np = np.full(num_tokens, -1, dtype=np.int32)
        assert self._pre_async_results is not None
        index_of = self._pre_async_results.req_id_to_index_copy
        acc = 0
        for i in range(num_reqs):
            req_id = self.input_batch.req_ids[start_index + i]
            n_sched = int(num_scheduled_tokens_per_req[i])
            pos = index_of.get(req_id)
            if pos is not None:
                seq_idx_np[i] = pos
                pos_idx_np[acc : acc + n_sched] = pos
            acc += n_sched
        return seq_idx_np, pos_idx_np

    def _packed_prep_upload(
        self,
        token_slice: slice,
        num_reqs: int,
        seq_idx_np: np.ndarray,
        pos_idx_np: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """TPU_HOST_PACK_PREP_UPLOAD: input_ids, positions, seq_lens and the
        rejected-count indices in one host buffer and one H2D copy (instead of
        three to five); `subtract_packed` splits it on device and applies the
        async-spec rejected-token subtraction. Returns (input_ids, seq_lens,
        positions) as the unpacked path computes them."""
        from vllm_torchtpu.runner.tpu_runner_async_output import subtract_packed

        assert self._pre_async_results is not None
        ids = self.input_ids_cpu[token_slice]
        t = ids.shape[0]
        r = num_reqs
        host = zeros_h2d_source(self, 3 * t + 2 * r, torch.int32)
        host[:t].copy_(ids)
        host[t : 2 * t].copy_(self.positions_cpu[token_slice])
        host[2 * t : 2 * t + r].copy_(self.seq_lens_cpu[:r])
        hn = host.numpy()
        hn[2 * t + r : 2 * t + 2 * r] = seq_idx_np
        hn[2 * t + 2 * r :] = pos_idx_np
        packed = stage_h2d_upload(self, host)
        fn = subtract_packed
        if envs.TPU_HOST_DYNAMO_DIRECT:
            from vllm_torchtpu.runner.dynamo_direct import direct_function

            fn = direct_function(
                subtract_packed,
                lambda *a: TPUModelRunner._compiled_call(
                    self, "subtract_packed", subtract_packed, *a
                ),
            )
        self._log_spec_glue_once("TPU_HOST_PACK_PREP_UPLOAD")
        return fn(
            packed, self._pre_async_results.spec_decode_num_rejected_tokens, t, r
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

    def _upload_request_distribution(self) -> torch.Tensor:
        """The device copy of `_request_distribution_cpu`; TPU_HOST_PREP_REUSE
        reuses the previous upload while the values repeat (steady spec decode)."""
        if envs.TPU_HOST_PREP_REUSE:
            return self._upload_unless_unchanged(
                "request_distribution", self._request_distribution_cpu
            )
        return self._request_distribution_cpu.to(self.device, non_blocking=True)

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
        # EP combine reduces partial expert outputs across DP engines; those
        # ranks must enter the same collectives with matching token buckets.
        # Non-EP DP engines remain independently schedulable.
        return (
            utils.get_dp_size(self.parallel_config) > 1
            and self.parallel_config.enable_expert_parallel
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
        local_any_decode: bool = False,
    ) -> "tuple[int | None, int]":
        """Return the DP-wide padded token bucket and forward chunk count."""
        self._dp_step_other_decode = False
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

    def _refuse_past_prompt(self, scheduler_output, who: str) -> None:
        """Validate the actual scheduled span before any forward/collective.

        Ending exactly at the prompt boundary produces the first output;
        consuming any generated token would enter unsupported decode or target
        verification. Let the engine's fatal-error path handle it.
        """
        for req_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
            req_index = self.input_batch.req_id_to_index[req_id]
            num_computed = int(self.input_batch.num_computed_tokens_cpu[req_index])
            num_prompt = int(self.input_batch.num_prompt_tokens[req_index])
            if num_computed + num_tokens > num_prompt:
                raise RuntimeError(
                    f"{who} supports prefill and the first output "
                    "token; refusing decode/verify for "
                    f"request {req_id!r}: num_computed_tokens={num_computed}, "
                    f"num_scheduled_tokens={num_tokens}, "
                    f"num_prompt_tokens={num_prompt}. "
                    "Set SamplingParams(max_tokens=1) at the service entry."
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
        if self._token_copy_handoff is not None:
            self._token_copy_handoff.begin_step()
        if self._lm_head_dump is not None:
            # Debug only: the previous step's LM head inputs.
            self._lm_head_dump.save()
        # Update cached state
        self._update_states(scheduler_output)
        if self.scheduler_config.async_scheduling:
            self._flush_disjoint_async_results()
        if scheduler_output.total_num_scheduled_tokens == 0:
            if self._token_copy_handoff is not None:
                self._token_copy_handoff.finish_step()
            if not has_kv_transfer_group():
                return EMPTY_MODEL_RUNNER_OUTPUT
            # Even for a zero-token step and if DP lockstep is enabled, we must
            # still execute the KV coordination logic so the background ZMQ/SHM
            # threads can start KV transfer in disaggregated serving. This is
            # safe to do for a zero-token step since no collectives are
            # triggered.
            return self.kv_connector_no_forward(scheduler_output, self.vllm_config)
        # Only count real forward steps toward arming skip_guard_eval_unsafe;
        # empty kv_connector_no_forward polls must not arm the stance before
        # serving / offload staging graphs have executed.
        if self._guard_eval_skipper.pending:
            self._guard_eval_skipper.step()
        if self._mtp_prefill_only:
            self._refuse_past_prompt(scheduler_output, "Prefill-only MTP")
        elif self._is_dspark_pd_producer and self.scheduler_config.async_scheduling:
            # Async scheduling verifies placeholder drafts in the step after a
            # request's first token; this producer proposes none and compiles
            # no verify programs (sync serves such a step as a plain decode).
            self._refuse_past_prompt(
                scheduler_output, "A DSpark PD producer under async scheduling"
            )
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
            local_any_decode=self._any_decode(scheduler_output),
        )
        self._dp_step_num_chunks = target_num_chunks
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
        fused_post: FusedPostHead | None = None
        is_draft_model = self._is_async_drafter
        top_tokens = self._greedy_top_tokens_this_step()
        synthetic_verify = not top_tokens and self._synthetic_verify_this_step(
            scheduler_output
        )
        # model_plan spec_verify_row_scoped_logits: the keyed verify's row
        # blocks (verify and bonus rows); the unkeyed opt-in excludes it.
        verify_row_scoped = (
            not top_tokens
            and not synthetic_verify
            and self._verify_row_scoped_this_step(scheduler_output)
        )
        verify_logit_rows = verify_row_scoped or (
            not top_tokens
            and not synthetic_verify
            and self._verify_logit_rows_this_step(scheduler_output)
        )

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

            fused_src = None
            if (
                envs.TPU_SPEC_SUBST_EXTRACT_FUSION
                and self.scheduler_config.async_scheduling
                and spec_decode_metadata is not None
                and len(cur_input_indices) > 0
            ):
                fused_src = self._prefix_substitution_source(
                    self.input_ids, cur_input_indices, pre_next_tokens_indices
                )
            if fused_src is not None:
                from vllm_torchtpu.runner.tpu_runner_async_output import (
                    substitute_and_extract_drafts,
                )

                assert spec_decode_metadata is not None
                self._log_spec_glue_once("TPU_SPEC_SUBST_EXTRACT_FUSION")
                src, prefix_len = fused_src
                input_ids, spec_decode_metadata.draft_token_ids = (
                    substitute_and_extract_drafts(
                        src,
                        self.input_ids,
                        prefix_len,
                        spec_decode_metadata.final_logits_indices,
                        spec_decode_metadata.target_logits_indices,
                    )
                )
            else:
                input_ids = self._apply_async_token_substitution(
                    self.input_ids, cur_input_indices, pre_next_tokens_indices
                )
            # Async spec: the drafts the target verifies live in the substituted
            # input_ids (host input_ids_cpu holds placeholders), so re-source the
            # rejection sampler's draft_token_ids from the device.
            if (
                fused_src is None
                and self.scheduler_config.async_scheduling
                and spec_decode_metadata is not None
                and len(cur_input_indices) > 0
            ):
                from vllm_torchtpu.runner.tpu_runner_async_output import (
                    extract_draft_token_ids,
                )

                draft_token_ids = None
                if envs.TPU_SPEC_DRAFT_EXTRACT_FIXED_SHAPE:
                    draft_token_ids = self._drafts_from_async_source(
                        input_ids,
                        spec_decode_metadata,
                        cur_input_indices,
                        pre_next_tokens_indices,
                    )
                if draft_token_ids is None:
                    draft_token_ids = extract_draft_token_ids(
                        input_ids,
                        spec_decode_metadata.final_logits_indices,
                        spec_decode_metadata.target_logits_indices,
                    )
                spec_decode_metadata.draft_token_ids = draft_token_ids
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
            intermediate_tensors = None
            if self._pp_wave is not None:
                from vllm_torchtpu.distributed import pp_timing

                pp_timing.mark("pre")
                self._pp_forward_timing().start()
                with pp_timing.host_span("in"):
                    intermediate_tensors = self._pp_wave.start_forward(
                        num_tokens_padded
                    )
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
                hidden_states, aux_hidden_states = self.forward_model(
                    input_ids=input_ids,
                    positions=self.position_ids,
                    inputs_embeds=inputs_embeds,
                    intermediate_tensors=intermediate_tensors,
                    direct=fwd_direct.ACTIVE,
                )
            row_shards = (
                row_sharded_hidden.row_shards_of(hidden_states, num_tokens_padded)
                if self._final_rows_sharded
                else 1
            )

            if self._pp_wave is not None:
                from vllm_torchtpu.distributed import pp_timing

                pp_timing.mark("fw")
            if nan_check is not None:
                assert isinstance(hidden_states, (torch.Tensor, IntermediateTensors)), (
                    "KV store NaN checking requires forward hidden states or "
                    "intermediate tensors"
                )
                plan = self._last_sequence_layout_plan
                assert plan is not None, (
                    "A real forward chunk must have a sequence layout plan"
                )
                nan_check.record(
                    row_sharded_hidden.all_rows(hidden_states, row_shards),
                    tuple(self.input_batch.req_ids[start_index:end_index]),
                    self.query_start_loc_np[: num_reqs + 1],
                    plan,
                )

            if not self._pp_is_last:
                # The next stage continues this chunk; logits and sampling
                # happen on the last stage.
                assert self._pp_wave is not None
                from vllm_torchtpu.distributed import pp_timing

                with pp_timing.host_span("out"):
                    self._pp_wave.end_forward(
                        self._pp_outgoing_tensors(
                            hidden_states.tensors, num_tokens_padded
                        ),
                        num_tokens_padded,
                    )
                self._pp_forward_timing().end(num_tokens_padded)
                start_index = end_index
                chunk_index += 1
                continue
            if self._pp_wave is not None:
                self._pp_wave.end_forward(None, num_tokens_padded)
                self._pp_forward_timing().end(num_tokens_padded)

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
                if sample_hidden_states is None:
                    hidden_states = sequence_layout_planner.finalize_hidden_states(
                        hidden_states,
                        layout_plan,
                    )
                    fine_indices = (
                        spec_decode_metadata.fine_logits_indices
                        if spec_decode_metadata is not None
                        else None
                    )
                    if top_tokens and fine_indices is not None:
                        # TPU_SPEC_VERIFY_COARSE_PAD: the head at the
                        # token-bucket rows, then zero rows up to the coarse
                        # count.
                        logits = _fit_verify_rows(
                            self.compute_selected_top_tokens(
                                hidden_states, fine_indices, row_shards
                            ),
                            logits_indices.shape[0],
                        )
                    elif top_tokens:
                        logits = self.compute_selected_top_tokens(
                            hidden_states, logits_indices, row_shards
                        )
                    elif synthetic_verify and spec_decode_metadata is not None:
                        if self._synthetic_head_fusion_applies(
                            hidden_states, spec_decode_metadata, row_shards
                        ):
                            logits = self._run_synthetic_verify_head(
                                hidden_states,
                                spec_decode_metadata,
                                start_index,
                                end_index,
                                row_shards,
                            )
                        else:
                            logits = self._synthetic_verify_logits(
                                hidden_states,
                                spec_decode_metadata,
                                start_index,
                                end_index,
                                row_shards,
                            )
                    elif fine_indices is not None:
                        # TPU_SPEC_VERIFY_COARSE_PAD: the LM head at the
                        # token-bucket row count (its per-row results depend
                        # on the row count on TPU), then zero rows up to the
                        # coarse count.
                        logits = _fit_verify_rows(
                            self.compute_selected_logits(
                                hidden_states, fine_indices, row_shards
                            ),
                            logits_indices.shape[0],
                        )
                    elif (
                        envs.TPU_SPEC_FUSED_POST_BACKBONE
                        and envs.TPU_SPEC_FUSED_POST_SPLIT_HEAD
                        and row_shards == 1
                        and spec_decode_metadata is not None
                        and self._verify_split_head_applies(
                            spec_decode_metadata,
                            hidden_states.shape[0],
                            logits_indices.shape[0],
                        )
                        and self._fused_post_split_rows(
                            int(spec_decode_metadata.target_logits_indices.shape[0])
                        )
                        and self._fused_post_tally(
                            self._fused_post_eligible(
                                scheduler_output,
                                spec_decode_metadata,
                                target_num_chunks,
                                num_reqs,
                                self._attn_metadata_builder_ctx,
                                split_rows=True,
                                row_shards=row_shards,
                            )
                        )
                    ):
                        # TPU_SPEC_FUSED_POST_SPLIT_HEAD: the split head runs
                        # inside the fused post-backbone program.
                        fused_post = FusedPostHead(hidden_states, logits_indices, True)
                        logits = None
                    elif (
                        verify_logit_rows
                        and spec_decode_metadata is not None
                        and self._verify_logit_rows_fit(
                            hidden_states,
                            logits_indices,
                            spec_decode_metadata,
                            row_shards,
                        )
                        # The keyed row blocks take the bonus rows split too.
                        and (
                            not verify_row_scoped
                            or self._verify_bonus_rows_fit(
                                int(spec_decode_metadata.bonus_logits_indices.shape[0])
                            )
                        )
                    ):
                        if envs.TPU_SPEC_FUSED_POST_BACKBONE:
                            self._fused_post_last_reason = "split_head"
                            self._fused_post_tally(False)
                        # model_plan spec_verify_bonus_rows: the bonus rows
                        # as row blocks too, when they divide over the ranks
                        # (always for spec_verify_row_scoped_logits).
                        bonus_split = verify_row_scoped or (
                            getattr(self, "_verify_bonus_rows_on", False)
                            and self._verify_bonus_rows_fit(
                                int(spec_decode_metadata.bonus_logits_indices.shape[0])
                            )
                        )
                        if (
                            int(hidden_states.shape[0]) != int(logits_indices.shape[0])
                            or row_shards != 1
                        ):
                            verify_hidden = self.select_verify_hidden_rows(
                                hidden_states, logits_indices, row_shards
                            )
                            verify_logits_idx = self._verify_identity_indices(
                                int(logits_indices.shape[0])
                            )
                        else:
                            verify_hidden = hidden_states
                            verify_logits_idx = logits_indices
                        logits = VerifyLogitRows(
                            *self.compute_verify_logit_rows(
                                verify_hidden,
                                verify_logits_idx,
                                spec_decode_metadata.bonus_logits_indices,
                                spec_decode_metadata.target_logits_indices,
                                # Only when set: the call is unchanged otherwise.
                                **({"split_bonus": True} if bonus_split else {}),
                            ),
                            bonus_split=bonus_split,
                        )
                    elif envs.TPU_SPEC_FUSED_POST_BACKBONE and self._fused_post_tally(
                        self._fused_post_eligible(
                            scheduler_output,
                            spec_decode_metadata,
                            target_num_chunks,
                            num_reqs,
                            self._attn_metadata_builder_ctx,
                            row_shards=row_shards,
                        )
                    ):
                        # The head runs inside the fused post-backbone
                        # program (sample_tokens).
                        fused_post = FusedPostHead(hidden_states, logits_indices)
                        logits = None
                    else:
                        logits = self.compute_selected_logits(
                            hidden_states, logits_indices, row_shards
                        )
                elif top_tokens:
                    logits = self.compute_top_tokens_from_hidden_states(
                        sample_hidden_states
                    )
                else:
                    logits = self.compute_logits_from_hidden_states(
                        sample_hidden_states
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
                    # Row shards are the LM head's alone
                    # (`_shard_final_hidden_states`).
                    hidden_states=hidden_states if row_shards == 1 else None,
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
            self._pp_pending_kv_save_nan_check = nan_check
            return None
        self.execute_model_state = ExecuteModelState(
            scheduler_output=scheduler_output,
            logits_list=logits_list,
            pooler_output_list=pooler_output_list,
            num_reqs_list=num_reqs_list,
            spec_decode_metadata_list=spec_decode_metadata_list,
            draft_chunks=draft_chunks,
            mamba_state_indices_list=mamba_state_indices_list,
            top_tokens=top_tokens,
            kv_save_nan_check=nan_check,
            fused_post=fused_post,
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

    def _get_synthetic_rng_counter(self) -> torch.Tensor:
        """The device int32 counter of the synthetic verify's in-graph
        uniforms, created on first use from ``model_config.seed`` (the same
        value on every worker, so a replica's TP ranks draw alike)."""
        if self._synthetic_rng_counter is None:
            self._synthetic_rng_counter = torch.tensor(
                initial_rng_counter(int(self.model_config.seed or 0)),
                dtype=torch.int32,
            ).to(self.device)
        return self._synthetic_rng_counter

    def _log_spec_glue_once(self, flag: str) -> None:
        if flag not in self._spec_glue_logged:
            self._spec_glue_logged.add(flag)
            logger.info("%s=1: spec-decode glue path active", flag)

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

    def _synthetic_verify_this_step(self, scheduler_output: "SchedulerOutput") -> bool:
        """Whether this step's verify chunks take the synthetic one-row path:
        synthetic rejection sampling with nothing that needs every verify
        row's logits (grammar masks, logprobs, min_tokens masks)."""
        return (
            envs.TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY
            and self.rejection_sampler is not None
            and self.rejection_sampler.synthetic_mode
            and not scheduler_output.has_structured_output_requests
            and self.input_batch.max_num_logprobs is None
            and not self._min_tokens.any_in(self.input_batch.req_id_to_index)
        )

    def _plan_synthetic_verify(self, md: SpecDecodeMetadata) -> torch.Tensor:
        """Decide the chunk's synthetic accepts and return the hidden-state
        row to compute logits for, one per padded request."""
        assert md.draft_token_ids is not None
        assert self.rejection_sampler is not None
        assert self.rejection_sampler.synthetic_conditional_rates is not None
        if envs.TPU_SPEC_SYNTHETIC_INGRAPH_RNG:
            self._log_spec_glue_once("TPU_SPEC_SYNTHETIC_INGRAPH_RNG")
            accepted_count, rows, recover_draft, self._synthetic_rng_counter = (
                synthetic_verify_rows_rng(
                    md.draft_token_ids,
                    md.draft_lengths,
                    md.segment_ids,
                    md.group_indices,
                    md.target_logits_indices,
                    md.bonus_logits_indices,
                    md.final_logits_indices,
                    self._get_synthetic_rng_counter(),
                    self.rejection_sampler.synthetic_conditional_rates,
                )
            )
            md.synthetic_verify = (accepted_count, recover_draft)
            return rows
        accept_u = _verify_rows_uniform(
            md,
            tuple(md.draft_token_ids.shape),
            md.draft_token_ids.device,
            self._get_sampling_generator(),
        )
        accepted_count, rows, recover_draft = synthetic_verify_rows(
            md.draft_token_ids,
            md.draft_lengths,
            md.segment_ids,
            md.group_indices,
            md.target_logits_indices,
            md.bonus_logits_indices,
            md.final_logits_indices,
            accept_u,
            self.rejection_sampler.synthetic_conditional_rates,
        )
        md.synthetic_verify = (accepted_count, recover_draft)
        return rows

    def _synthetic_row_split_rank(self) -> torch.Tensor | None:
        """This rank's TP rank as a device tensor when the synthetic verify's
        rows can be split over the TP ranks (the model computes its LM head
        shard, the TP group spans the step), else None."""
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        if not (
            envs.TPU_SPEC_SYNTHETIC_ROW_SPLIT
            and self.speculative_config is not None
            and self._pp_is_last
            and not self.is_pooling_model
            and hasattr(self.model, "compute_logits_shard")
            and get_tensor_model_parallel_world_size() > 1
            # An idle lockstep engine replays the busy ranks' collectives;
            # its dummy steps issue the gathered path's.
            and not self._dp_lockstep_enabled()
        ):
            return None
        logger.info(
            "Synthetic verify: request rows split over %d TP ranks.",
            get_tensor_model_parallel_world_size(),
        )
        return torch.tensor(
            [get_tensor_model_parallel_rank()], dtype=torch.int32, device=self.device
        )

    def _verify_row_split(self) -> tuple[torch.Tensor, int] | None:
        """TPU_SPEC_VERIFY_ROW_SPLIT: (this rank as a device tensor, TP size)
        for the rejection sampler, which then runs the non-greedy verify's
        vocabulary-wide row work on 1/tp of the rows and all-gathers the
        per-row results; None when off or the TP group does not span the
        step."""
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        tp = get_tensor_model_parallel_world_size()
        if not (
            envs.TPU_SPEC_VERIFY_ROW_SPLIT
            and self.speculative_config is not None
            and self._pp_is_last
            and not self.is_pooling_model
            and tp > 1
            # An idle lockstep engine replays the busy ranks' collectives.
            and not self._dp_lockstep_enabled()
        ):
            return None
        logger.info("Spec verify: sampler rows split over %d TP ranks.", tp)
        rank = torch.tensor(
            [get_tensor_model_parallel_rank()], dtype=torch.int32, device=self.device
        )
        return rank, tp

    def _verify_logit_rows_opt_in(self) -> bool:
        """The model opts in (MiniMax M3 model_plan `spec_verify_logit_rows`,
        or TPU_SPEC_VERIFY_ROW_SPLIT_HEAD=1) and the row-split verify is on:
        the full verify then takes its target logits as this rank's row block
        (`compute_verify_logit_rows`)."""
        opt_in = getattr(self.model, "verify_logit_rows", None)
        if not (
            (callable(opt_in) and bool(opt_in()))
            or envs.TPU_SPEC_VERIFY_ROW_SPLIT_HEAD
        ):
            return False
        if (
            self.rejection_sampler is None
            or self.rejection_sampler.verify_row_split is None
            or not hasattr(self.model, "compute_logits_shard")
        ):
            logger.warning(
                "spec_verify_logit_rows requested but the row-split "
                "verify is off; verify logits stay gathered."
            )
            return False
        logger.info(
            "Spec verify: target logits as per-rank row blocks (all-to-all), "
            "bonus rows gathered."
        )
        return True

    def _verify_bonus_rows_opt_in(self) -> bool:
        """The model opts in (MiniMax M3 model_plan `spec_verify_bonus_rows`,
        or TPU_SPEC_VERIFY_ROW_SPLIT_BONUS=1) on top of
        `spec_verify_logit_rows`: the bonus rows then come as this rank's row
        block too and are sampled in the rejection sampler."""
        opt_in = getattr(self.model, "verify_bonus_rows", None)
        if not (
            (callable(opt_in) and bool(opt_in()))
            or envs.TPU_SPEC_VERIFY_ROW_SPLIT_BONUS
        ):
            return False
        if not getattr(self, "_verify_logit_rows_on", False):
            logger.warning(
                "spec_verify_bonus_rows requested without spec_verify_logit_rows "
                "(or its row-split verify); bonus rows stay gathered."
            )
            return False
        logger.info(
            "Spec verify: bonus rows as per-rank row blocks, sampled in the "
            "rejection sampler."
        )
        return True

    def _verify_bonus_rows_fit(self, num_bonus_rows: int) -> bool:
        """The bonus rows (padded requests) of a chunk that takes the target
        row blocks divide over the TP ranks, as the target split's rows must;
        else they stay gathered and the bonus sampler runs on all of them."""
        assert self.rejection_sampler is not None
        split = self.rejection_sampler.verify_row_split
        return split is not None and num_bonus_rows % int(split[1]) == 0

    def _verify_logit_rows_this_step(self, scheduler_output: "SchedulerOutput") -> bool:
        """Whether this step's full verify chunks take their logits as row
        blocks: opted in, a non-greedy unkeyed verify, and nothing that reads
        every verify row's full logits (grammar masks, logprobs, min_tokens
        masks). The same host state on every rank, so all ranks agree."""
        return (
            getattr(self, "_verify_logit_rows_on", False)
            and not self.input_batch.all_greedy
            and not (envs.TPU_SAMPLER_KEYED_RNG and self._keyed_real_verify())
            and not scheduler_output.has_structured_output_requests
            and self.input_batch.max_num_logprobs is None
            and not self._min_tokens.any_in(self.input_batch.req_id_to_index)
        )

    def _verify_row_scoped_opt_in(self) -> bool:
        """The model opts in (MiniMax M3 model_plan
        `spec_verify_row_scoped_logits`) and the keyed row-split verify
        samples (TPU_SAMPLER_KEYED_RNG, TPU_SAMPLER_KEYED_ROW_SPLIT and the
        row-split verify): its LM head then sends each rank only the logits
        rows its sampler reads, its block of the verify rows and of the bonus
        rows, in one all-to-all of the vocab shards
        (`compute_verify_logit_rows` with ``split_bonus``), instead of
        all-gathering every row and gathering the target and bonus rows."""
        opt_in = getattr(self.model, "verify_row_scoped_logits", None)
        if not (
            (callable(opt_in) and bool(opt_in()))
            or (
                envs.TPU_SPEC_VERIFY_ROW_SPLIT_HEAD
                and envs.TPU_SPEC_VERIFY_ROW_SPLIT_BONUS
            )
        ):
            return False
        if not (
            envs.TPU_SAMPLER_KEYED_ROW_SPLIT
            and self._keyed_real_verify()
            and self.rejection_sampler is not None
            and self.rejection_sampler.verify_row_split is not None
            and hasattr(self.model, "compute_logits_shard")
        ):
            logger.warning(
                "spec_verify_row_scoped_logits requested but the keyed "
                "row-split verify is off; verify logits stay gathered."
            )
            return False
        logger.info(
            "Spec verify (keyed): verify and bonus logits as per-rank row "
            "blocks (all-to-all)."
        )
        return True

    def _verify_row_scoped_this_step(
        self, scheduler_output: "SchedulerOutput"
    ) -> bool:
        """Whether this step's keyed full verify chunks take their logits as
        row blocks (`_verify_row_scoped_opt_in`): a non-greedy batch and
        nothing that reads every verify row's full logits (grammar masks,
        logprobs, min_tokens masks). The same host state on every rank."""
        return (
            getattr(self, "_verify_row_scoped_on", False)
            and not self.input_batch.all_greedy
            and not scheduler_output.has_structured_output_requests
            and self.input_batch.max_num_logprobs is None
            and not self._min_tokens.any_in(self.input_batch.req_id_to_index)
        )

    def _verify_logit_rows_fit(
        self,
        hidden_states: torch.Tensor,
        logits_indices: torch.Tensor,
        md: SpecDecodeMetadata,
        row_shards: int = 1,
    ) -> bool:
        """A decode-only verify chunk (every hidden row is a logits row, the
        precompiled shapes; no coarse-pad rows) whose target rows the sampler
        splits. Under partitioned KV (DDP3, kv_rank_partitions > 1) or
        TPU_SPEC_VERIFY_ROW_SPLIT_SELECT=1, also accepts padded hidden_states
        whose row count exceeds logits_indices.shape[0] by selecting the verify
        rows first via `select_verify_hidden_rows` (bit-exact, reuses the
        precompiled `compute_verify_logit_rows` / `lm_head_stream_a2a`)."""
        assert self.rejection_sampler is not None
        rows = int(md.target_logits_indices.shape[0])
        idx_rows = int(logits_indices.shape[0])
        if md.fine_logits_indices is not None or idx_rows != rows:
            return False
        if int(hidden_states.shape[0]) != idx_rows or row_shards != 1:
            if not _verify_logit_rows_select_enabled(self):
                return False
            if int(hidden_states.shape[0]) * row_shards < idx_rows:
                return False
        proxy = torch.empty((rows, 1), device="meta")
        return bool(self.rejection_sampler._row_split_args(proxy, None))

    def _verify_identity_indices(self, rows: int) -> torch.Tensor:
        """Cached device int32 ``[0, 1, ..., rows - 1]`` for post-select
        `compute_verify_logit_rows` calls (distinct from `target_logits_indices`
        so Dynamo aliasing guards match `_precompile_verify_logit_rows`)."""
        cache = getattr(self, "_verify_identity_indices_cache", None)
        if cache is None:
            cache = {}
            self._verify_identity_indices_cache = cache
        ident = cache.get(rows)
        if ident is None:
            ident = torch.arange(rows, dtype=torch.int32, device=self.device)
            cache[rows] = ident
        return ident

    def _verify_split_head_applies(
        self,
        md: SpecDecodeMetadata | None,
        hidden_rows: int,
        logits_rows: int,
    ) -> bool:
        """Whether this verify chunk's rows divide over the TP ranks on a
        decode-only chunk (hidden rows == logits rows == target rows)."""
        if md is None or self.rejection_sampler is None:
            return False
        rows = int(md.target_logits_indices.shape[0])
        return hidden_rows == logits_rows == rows and self._verify_rows_split(rows)

    def _verify_rows_split(self, rows: int) -> bool:
        """Whether the rejection sampler splits a verify of ``rows`` rows
        over the TP ranks."""
        split = getattr(self.rejection_sampler, "verify_row_split", None)
        return (
            split is not None
            and rows % int(split[1]) == 0
            and rows >= envs.TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS
        )

    def _fused_post_split_rows(self, rows: int) -> bool:
        """TPU_SPEC_FUSED_POST_SPLIT_HEAD: whether the fused post-backbone
        program runs a full-bucket verify of ``rows`` rows on the split head
        and the keyed row split. Preserves full verify work when
        ``synthetic_mode=True`` only with
        ``TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER=1``."""
        sampler = self.rejection_sampler
        return bool(
            envs.TPU_SPEC_FUSED_POST_SPLIT_HEAD
            and (
                envs.TPU_SPEC_VERIFY_ROW_SPLIT_HEAD
                or getattr(self, "_verify_row_scoped_on", False)
            )
            and envs.TPU_SAMPLER_KEYED_RNG
            and envs.TPU_SAMPLER_KEYED_ROW_SPLIT
            and not envs.TPU_SPEC_VERIFY_COARSE_PAD
            and sampler is not None
            and getattr(sampler, "verify_row_split", None) is not None
            and not sampler.block_mode
            and (
                not sampler.synthetic_mode
                or envs.TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER
            )
            and self._verify_rows_split(rows)
        )

    def _fused_post_split_consts(self, md: Any) -> tuple:
        """The trailing arguments of `_fused_post_backbone` on a row-split
        step (TPU_SPEC_FUSED_POST_SPLIT_HEAD): (split_head, split_bonus,
        keyed row_split tuple)."""
        assert self.rejection_sampler is not None
        rows = int(md.target_logits_indices.shape[0])
        split = self.rejection_sampler.verify_row_split
        assert split is not None and self._fused_post_split_rows(rows)
        proxy = torch.empty((rows, 1), device="meta")
        row_split_base = self.rejection_sampler._row_split_args(proxy, None)
        if not row_split_base:
            raise ValueError(
                f"TPU_SPEC_FUSED_POST_SPLIT_HEAD: {rows} verify rows do not "
                "take the keyed row split"
            )
        num_bonus = int(md.bonus_logits_indices.shape[0])
        opt_in_bonus = getattr(getattr(self, "model", None), "verify_bonus_rows", None)
        want_bonus_split = bool(
            envs.TPU_SPEC_VERIFY_ROW_SPLIT_BONUS
            or getattr(self, "_verify_row_scoped_on", False)
            or getattr(self, "_verify_bonus_rows_on", False)
            or (callable(opt_in_bonus) and bool(opt_in_bonus()))
        )
        split_bonus = want_bonus_split and self._verify_bonus_rows_fit(num_bonus)
        if split_bonus:
            self._log_spec_glue_once("TPU_SPEC_VERIFY_ROW_SPLIT_BONUS")
            row_split: tuple = (*row_split_base, True, True)
        else:
            row_split = (*row_split_base, False, False, True)
        self._log_spec_glue_once("TPU_SPEC_FUSED_POST_SPLIT_HEAD")
        return (True, split_bonus, row_split)

    def _synthetic_verify_logits(
        self,
        hidden_states: torch.Tensor,
        md: SpecDecodeMetadata,
        cur_start_idx: int | None = None,
        cur_end_idx: int | None = None,
        row_shards: int = 1,
    ) -> torch.Tensor:
        """Plan the synthetic verify and compute its logits: one row per
        padded request (`compute_selected_logits`), or this rank's block of
        those rows when they split over the TP ranks
        (`compute_selected_logit_rows`, marked on ``md``). Under
        TPU_SAMPLER_SHARD_LAYOUT, when the top-p kernel samples the step, the
        gathered vocab shards without the relayout (marked on ``md``)."""
        rows = self._plan_synthetic_verify(md)
        split = self._synthetic_rows_split(rows.shape[0])
        md.synthetic_shards = self._synthetic_shard_layout(
            split, cur_start_idx, cur_end_idx
        )
        if not split:
            md.synthetic_row_rank = None
            if md.synthetic_shards is not None:
                return self.compute_selected_logits_shards(
                    hidden_states, rows, row_shards
                )
            return self.compute_selected_logits(hidden_states, rows, row_shards)
        md.synthetic_row_rank = self._synthetic_row_rank
        if md.synthetic_shards is not None:
            return self.compute_selected_logit_rows_shards(
                hidden_states, rows, row_shards
            )
        return self.compute_selected_logit_rows(hidden_states, rows, row_shards)

    def _synthetic_shard_layout(
        self, split: bool, cur_start_idx: int | None, cur_end_idx: int | None
    ) -> tuple[int, int] | None:
        """The head's (shard width, vocab) when this synthetic verify's
        sampler takes the gathered shards (TPU_SAMPLER_SHARD_LAYOUT): the
        shard kernel is armed for the head and samples the step (no top-k,
        so the dense kernel would too), and the uniforms can be made in the
        shards' layout (keyed, or the in-graph counter draw unsplit)."""
        if not envs.TPU_SAMPLER_SHARD_LAYOUT:
            return None
        geometry = self._sampler_shard_geometry
        if geometry is None or cur_start_idx is None or cur_end_idx is None:
            return None
        from vllm_torchtpu.layers.adapter.sample import top_p_sample

        if not top_p_sample.shards_armed(*geometry):
            return None
        if self._sampler_topk_candidates(cur_start_idx, cur_end_idx, None):
            return None
        if self._sampler_applies_topk_topp() and self._sampler_applies_top_k():
            return None
        if not envs.TPU_SAMPLER_KEYED_RNG and (
            split or not envs.TPU_SPEC_SYNTHETIC_INGRAPH_RNG
        ):
            return None
        return geometry

    def _sampler_shard_geometry_of_model(self) -> tuple[int, int] | None:
        """(vocab shard width, vocab) of the target's vocab-parallel LM head
        for TPU_SAMPLER_SHARD_LAYOUT, or None when it has no shard path."""
        from vllm.distributed import get_tensor_model_parallel_world_size

        tp = get_tensor_model_parallel_world_size()
        lm_head = getattr(self.model, "lm_head", None)
        processor = getattr(self.model, "logits_processor", None)
        width = getattr(lm_head, "num_embeddings_per_partition", None)
        vocab = getattr(processor, "org_vocab_size", None)
        if (
            tp <= 1
            or not hasattr(self.model, "compute_logits_shard")
            or width is None
            or vocab is None
            or width * tp < vocab
            or vocab <= width * (tp - 1)
        ):
            return None
        return int(width), int(vocab)

    def _synthetic_rows_split(self, padded_num_reqs: int) -> bool:
        """Whether a synthetic verify of ``padded_num_reqs`` rows splits them
        over the TP ranks (`_synthetic_verify_logits`)."""
        from vllm.distributed import get_tensor_model_parallel_world_size

        tp = get_tensor_model_parallel_world_size()
        return (
            self._synthetic_row_rank is not None
            and padded_num_reqs % tp == 0
            and padded_num_reqs // tp
            >= max(1, envs.TPU_SPEC_SYNTHETIC_ROW_SPLIT_MIN_ROWS)
        )

    def _synthetic_head_fusion_applies(
        self,
        hidden_states: torch.Tensor,
        md: SpecDecodeMetadata,
        row_shards: int = 1,
    ) -> bool:
        """TPU_SPEC_SYNTHETIC_HEAD_FUSION on a decode-only verify chunk: every
        hidden-state row is a verify row, so the fused program's shapes are
        the (padded_logits_length, padded_num_reqs) pairs the precompile
        warms."""
        return (
            envs.TPU_SPEC_SYNTHETIC_HEAD_FUSION
            and envs.TPU_SPEC_SYNTHETIC_INGRAPH_RNG
            and md.draft_token_ids is not None
            and hidden_states.shape[0] * row_shards == md.draft_token_ids.shape[0]
        )

    def _run_synthetic_verify_head(
        self,
        hidden_states: torch.Tensor,
        md: SpecDecodeMetadata,
        cur_start_idx: int,
        cur_end_idx: int,
        row_shards: int,
    ) -> torch.Tensor:
        """`_plan_synthetic_verify` + `compute_selected_logits` +
        `_sample_synthetic_verify` as one program (synthetic_verify_head).
        Parks the rejection output on ``md`` for `_sample_spec_verify_chunk`
        and returns it in place of the step's logits."""
        assert md.draft_token_ids is not None
        assert self.rejection_sampler is not None
        assert self.rejection_sampler.synthetic_conditional_rates is not None
        assert self.speculative_config is not None
        self._log_spec_glue_once("TPU_SPEC_SYNTHETIC_HEAD_FUSION")
        temperatures, top_k, top_p = self._padded_sampling_params(
            cur_start_idx,
            cur_end_idx,
            md.draft_lengths.shape[0],
            torch.float32,
            hidden_states.device,
        )
        topk_candidates = self._sampler_topk_candidates(
            cur_start_idx, cur_end_idx, None
        )
        apply_topk_topp = self._sampler_applies_topk_topp()
        apply_top_k = self._sampler_applies_top_k()
        self._note_sampler_variant(topk_candidates, apply_topk_topp, apply_top_k)
        head_args = (
            hidden_states,
            md.draft_token_ids,
            md.draft_lengths,
            md.segment_ids,
            md.group_indices,
            md.target_logits_indices,
            md.bonus_logits_indices,
            md.final_logits_indices,
            self._get_synthetic_rng_counter(),
            self.rejection_sampler.synthetic_conditional_rates,
        )
        sample_args = (
            temperatures,
            top_k,
            top_p,
            self.speculative_config.num_speculative_tokens,
            topk_candidates,
            apply_topk_topp,
            apply_top_k,
        )
        if self._synthetic_head_rows_split(md.draft_lengths.shape[0]):
            out, self._synthetic_rng_counter = self.synthetic_verify_head_rows(
                *head_args, self._synthetic_row_rank, *sample_args, row_shards
            )
        else:
            out, self._synthetic_rng_counter = self.synthetic_verify_head(
                *head_args, *sample_args, row_shards
            )
        md.synthetic_output = out
        return out

    def _sample_synthetic_verify(
        self,
        logits: torch.Tensor,
        md: SpecDecodeMetadata,
        cur_start_idx: int,
        cur_end_idx: int,
        sampling_generator: torch.Generator | None,
    ) -> torch.Tensor:
        """`_sample_spec_verify_chunk` for a chunk planned by
        `_plan_synthetic_verify`: ``logits`` holds one row per request."""
        assert md.synthetic_verify is not None and md.draft_token_ids is not None
        assert self.speculative_config is not None
        accepted_count, recover_draft = md.synthetic_verify
        padded_num_reqs = md.draft_lengths.shape[0]
        temperatures, top_k, top_p = self._padded_sampling_params(
            cur_start_idx, cur_end_idx, padded_num_reqs, logits.dtype, logits.device
        )
        topk_candidates = self._sampler_topk_candidates(
            cur_start_idx, cur_end_idx, None
        )
        apply_topk_topp = self._sampler_applies_topk_topp()
        apply_top_k = self._sampler_applies_top_k()
        self._note_sampler_variant(topk_candidates, apply_topk_topp, apply_top_k)
        if getattr(md, "synthetic_shards", None) is not None:
            return self._sample_synthetic_verify_shards(
                logits,
                md,
                accepted_count,
                recover_draft,
                temperatures,
                top_p,
                apply_topk_topp,
            )
        if envs.TPU_SAMPLER_KEYED_RNG:
            # Keyed in-graph uniforms, gathered or split alike: no eager
            # [padded_reqs, vocab] draw and no row slice of it.
            self._log_spec_glue_once("TPU_SAMPLER_KEYED_RNG")
            common = (
                recover_draft,
                accepted_count,
                temperatures,
                top_k,
                top_p,
                self._get_synthetic_rng_counter(),
                md.draft_token_ids,
                md.draft_lengths,
                md.segment_ids,
                md.group_indices,
                self.speculative_config.num_speculative_tokens,
            )
            options = dict(
                topk_candidates=topk_candidates,
                apply_topk_topp=apply_topk_topp,
                apply_top_k=apply_top_k,
            )
            if md.synthetic_row_rank is None:
                out, self._synthetic_rng_counter = synthetic_sample_and_assemble_keyed(
                    logits, *common, **options
                )
            else:
                out, self._synthetic_rng_counter = (
                    synthetic_sample_rows_and_assemble_keyed(
                        logits, md.synthetic_row_rank, *common, **options
                    )
                )
            return out
        # The in-graph draw covers the gathered (unsplit) rows; a TP row
        # split keeps the generator's uniforms (synthetic_sample_rows_and_assemble).
        if envs.TPU_SPEC_SYNTHETIC_INGRAPH_RNG and md.synthetic_row_rank is None:
            out, self._synthetic_rng_counter = synthetic_sample_and_assemble_rng(
                logits,
                recover_draft,
                accepted_count,
                temperatures,
                top_k,
                top_p,
                self._get_synthetic_rng_counter(),
                md.draft_token_ids,
                md.draft_lengths,
                md.segment_ids,
                md.group_indices,
                self.speculative_config.num_speculative_tokens,
                topk_candidates=topk_candidates,
                apply_topk_topp=apply_topk_topp,
                apply_top_k=apply_top_k,
            )
            return out
        # Every request's uniforms, drawn alike on every rank.
        recover_u = torch.rand(
            (padded_num_reqs, logits.shape[-1]),
            dtype=torch.float32,
            device=logits.device,
            generator=sampling_generator,
        )
        if md.synthetic_row_rank is None:
            sample, rows_args = synthetic_sample_and_assemble, ()
        else:
            sample = synthetic_sample_rows_and_assemble
            rows_args = (md.synthetic_row_rank,)
        return sample(
            logits,
            *rows_args,
            recover_draft,
            accepted_count,
            temperatures,
            top_k,
            top_p,
            recover_u,
            md.draft_token_ids,
            md.draft_lengths,
            md.segment_ids,
            md.group_indices,
            self.speculative_config.num_speculative_tokens,
            topk_candidates=topk_candidates,
            apply_topk_topp=apply_topk_topp,
            apply_top_k=apply_top_k,
        )

    def _sample_synthetic_verify_shards(
        self,
        logits: torch.Tensor,
        md: SpecDecodeMetadata,
        accepted_count: torch.Tensor,
        recover_draft: torch.Tensor,
        temperatures: torch.Tensor,
        top_p: torch.Tensor,
        apply_topk_topp: bool,
    ) -> torch.Tensor:
        """`_sample_synthetic_verify` on gathered vocab shards
        (TPU_SAMPLER_SHARD_LAYOUT, `_synthetic_shard_layout`)."""
        assert md.synthetic_shards is not None and self.speculative_config
        self._log_spec_glue_once("TPU_SAMPLER_SHARD_LAYOUT")
        row_width, vocab = md.synthetic_shards
        common = (
            recover_draft,
            accepted_count,
            temperatures,
            top_p,
            self._get_synthetic_rng_counter(),
            md.draft_token_ids,
            md.draft_lengths,
            md.segment_ids,
            md.group_indices,
            self.speculative_config.num_speculative_tokens,
            row_width,
            vocab,
        )
        if md.synthetic_row_rank is None:
            out, self._synthetic_rng_counter = synthetic_sample_shards_and_assemble(
                logits, *common, envs.TPU_SAMPLER_KEYED_RNG, apply_topk_topp
            )
        else:
            out, self._synthetic_rng_counter = (
                synthetic_sample_rows_shards_and_assemble(
                    logits, md.synthetic_row_rank, *common, apply_topk_topp
                )
            )
        return out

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
        min_toks: min_tokens_mask.MinTokensState | None = None,
    ) -> torch.Tensor:
        """Bonus-token sampling + draft rejection for one spec-verify chunk.

        Returns the rejection sampler's [num_reqs, 1 + num_spec_tokens]
        selected tokens for the chunk. With ``top_tokens``, ``logits`` holds
        each row's greedy token instead (no request is below min_tokens then).
        """
        assert md.draft_token_ids is not None, "deferred draft_token_ids never filled"
        if md.synthetic_output is not None:
            return md.synthetic_output
        if md.synthetic_verify is not None:
            return self._sample_synthetic_verify(
                logits, md, cur_start_idx, cur_end_idx, sampling_generator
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
                    _verify_rows_uniform(
                        md,
                        tuple(md.draft_token_ids.shape),
                        logits.device,
                        sampling_generator,
                    )
                    if self.rejection_sampler.synthetic_mode
                    else None
                ),
                target_argmax=target_argmax,
            )
        req_temperatures = req_top_k = req_top_p = None
        topk_candidates = 0
        min_toks = min_toks or {}
        min_tokens_rows = None
        # model_plan spec_verify_logit_rows: the bonus rows and this rank's
        # block of the target rows (`compute_verify_logit_rows`). The forward
        # chose it only for a non-greedy unkeyed verify with no grammar,
        # logprobs or min_tokens rows; anything else here is a bug.
        target_split = isinstance(logits, VerifyLogitRows)
        # model_plan spec_verify_bonus_rows: the bonus rows came as this
        # rank's block too; the rejection sampler samples them.
        bonus_split = target_split and logits.bonus_split
        keyed = bool(envs.TPU_SAMPLER_KEYED_RNG and self._keyed_real_verify())
        # model_plan spec_verify_row_scoped_logits: the keyed verify takes
        # its verify and bonus row blocks (`_verify_row_scoped_this_step`).
        rows_scoped = (
            keyed and bonus_split and getattr(self, "_verify_row_scoped_on", False)
        )
        if target_split and (
            all_greedy
            or grammar_output is not None
            or (min_toks and any(cur_start_idx <= i < cur_end_idx for i in min_toks))
            or (keyed and not rows_scoped)
        ):
            raise RuntimeError(
                "verify logits came as row blocks for a chunk that needs the "
                "full logits"
            )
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
                # After the grammar mask, which the structured-output restore
                # needs to see.
                min_tokens_rows = min_tokens_mask.verify_rows(
                    min_toks, cur_start_idx, draft_lengths.tolist()
                )
        if all_greedy and grammar_output is None:
            bonus_token_ids, target_logits = self.spec_bonus_and_target_logits(
                logits, md.bonus_logits_indices, md.target_logits_indices
            )
        else:
            if target_split:
                bonus_logits, target_logits = logits.bonus, logits.target_rows
            elif envs.TPU_HOST_DYNAMO_DIRECT and hasattr(
                type(self), "spec_gather_bonus_and_target_logits"
            ):
                from vllm_torchtpu.runner.dynamo_direct import direct_method

                bonus_logits, target_logits = direct_method(
                    self, "spec_gather_bonus_and_target_logits"
                )(self, logits, md.bonus_logits_indices, md.target_logits_indices)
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
                bonus_logits = self._mask_min_tokens(bonus_logits, bonus_rows, min_toks)
            if all_greedy:
                bonus_token_ids = self._greedy_sample(bonus_logits).view(-1)
            elif keyed:
                # TPU_SAMPLER_KEYED_RNG: the bonus sample, accept and recover
                # draws all run in one program on keyed uniforms.
                return self._sample_real_verify_keyed(
                    bonus_logits,
                    target_logits,
                    md,
                    grammar_output,
                    cur_start_idx,
                    cur_end_idx,
                    # Only when set: the call is unchanged otherwise.
                    **({"rows_scoped": True} if rows_scoped else {}),
                )
            elif bonus_split:
                # The same params and bonus draw as below, on the unsplit
                # bonus shape; the rejection sampler samples this rank's
                # block of the rows (`bonus_rows`) instead of
                # `sample_from_logits` on all of them.
                num_bonus = int(md.bonus_logits_indices.shape[0])
                req_temperatures, req_top_k, req_top_p = self._padded_sampling_params(
                    cur_start_idx,
                    cur_end_idx,
                    num_bonus,
                    bonus_logits.dtype,
                    bonus_logits.device,
                )
                topk_candidates = self._sampler_topk_candidates(
                    cur_start_idx, cur_end_idx, grammar_output
                )
                bonus_u = torch.rand(
                    (num_bonus, int(bonus_logits.shape[-1])),
                    dtype=torch.float32,
                    device=bonus_logits.device,
                    generator=sampling_generator,
                )
                bonus_token_ids = None
            else:
                req_temperatures, req_top_k, req_top_p = (
                    self._build_padded_sampling_params(
                        cur_start_idx, cur_end_idx, bonus_logits
                    )
                )
                topk_candidates = self._sampler_topk_candidates(
                    cur_start_idx, cur_end_idx, grammar_output
                )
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
                    apply_topk_topp=self._sampler_applies_topk_topp(),
                    apply_top_k=self._sampler_applies_top_k(),
                ).view(-1)
        accept_u = None
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        if self.rejection_sampler.synthetic_mode or not all_greedy:
            accept_u = _verify_rows_uniform(
                md,
                tuple(md.draft_token_ids.shape),
                target_logits.device,
                sampling_generator,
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
        # The unsplit target logits' shape: recover_u keeps it (the same
        # draws whether or not the logits came as row blocks).
        target_shape = (
            (int(md.target_logits_indices.shape[0]), int(target_logits.shape[-1]))
            if target_split
            else tuple(target_logits.shape)
        )
        if getattr(md, "rng_rows", None) is None:
            if target_split:
                recover_u = torch.rand(
                    target_shape,
                    dtype=torch.float32,
                    device=target_logits.device,
                    generator=sampling_generator,
                )
            else:
                recover_u = torch.rand_like(
                    target_logits, dtype=torch.float32, generator=sampling_generator
                )
        else:
            recover_u = _verify_rows_uniform(
                md, target_shape, target_logits.device, sampling_generator
            )
        self._note_real_verify_variant(
            topk_candidates,
            self._sampler_applies_topk_topp(),
            self._sampler_applies_top_k(),
        )
        draft_probs, draft_probs_split = self._verify_draft_probs(
            md,
            torch.empty(target_shape, device="meta") if target_split else target_logits,
            cur_start_idx,
            cur_end_idx,
        )
        if envs.TPU_SPEC_FULL_VERIFY_KERNEL:
            self._log_full_verify_kernel_once(
                target_logits,
                topk_candidates,
                int(md.draft_token_ids.shape[0]),
                draft_probs=draft_probs,
            )
        return self.rejection_sampler(
            draft_token_ids=md.draft_token_ids,
            num_draft_tokens=md.draft_lengths,
            target_logits=target_logits,
            bonus_token_ids=bonus_token_ids,
            segment_ids=md.segment_ids,
            group_indices=md.group_indices,
            max_draft_tokens=self.speculative_config.num_speculative_tokens,
            draft_probs=draft_probs,
            draft_probs_split=draft_probs_split,
            # Only when set, so the call is unchanged with the knob off.
            **({"target_logits_split": True} if target_split else {}),
            **(
                {
                    "bonus_rows": (
                        bonus_logits,
                        bonus_u,
                        req_temperatures,
                        req_top_k,
                        req_top_p,
                    )
                }
                if bonus_split
                else {}
            ),
            temperatures=req_temperatures[md.segment_ids],
            top_k=req_top_k[md.segment_ids],
            top_p=req_top_p[md.segment_ids],
            accept_u=accept_u,
            recover_u=recover_u,
            do_sampling=True,
            topk_candidates=topk_candidates,
            apply_topk_topp=self._sampler_applies_topk_topp(),
            apply_top_k=self._sampler_applies_top_k(),
        )

    def _verify_draft_probs(
        self,
        md: SpecDecodeMetadata,
        target_logits: torch.Tensor,
        cur_start_idx: int,
        cur_end_idx: int,
    ) -> tuple[torch.Tensor | None, bool]:
        """q of a probabilistic drafter for this chunk's draft rows and
        whether it holds only this rank's row block: shaped like
        ``target_logits``, or its row block when q comes from the vocab
        shards and the block verify splits the rows over the TP ranks.
        (None, False) for greedy drafting (one-hot q)."""
        take = getattr(getattr(self, "drafter", None), "take_draft_probs", None)
        if take is None or not getattr(self.drafter, "probabilistic", False):
            return None, False
        assert md.draft_token_ids is not None
        assert self.rejection_sampler is not None
        num_reqs = cur_end_idx - cur_start_idx
        split_tp = 0
        if getattr(self.drafter, "_vocab_parallel_markov", False):
            # The sampler's own split decision for a block verify with q.
            split = self.rejection_sampler._row_split_args(target_logits, target_logits)
            split_tp = int(split[1]) if split else 0
        q = take(
            list(self.input_batch.req_ids[cur_start_idx:cur_end_idx]),
            [int(n) for n in md.draft_lengths_cpu[:num_reqs]],
            target_logits.shape[0],
            split_tp,
        )
        if q is None:
            return None, False
        vocab = target_logits.shape[-1]
        if q.shape[-1] < vocab:
            q = torch.nn.functional.pad(q, (0, vocab - q.shape[-1]))
        elif q.shape[-1] > vocab:
            q = q[:, :vocab]
        return q, split_tp > 0

    def _log_full_verify_kernel_once(
        self,
        target_logits: torch.Tensor,
        topk_candidates: int,
        rows: int,
        path: str = "eager",
        draft_probs: torch.Tensor | None = None,
    ) -> None:
        """Proof line, once per verify row count, that the full verify runs
        on the dense-row kernel (TPU_SPEC_FULL_VERIFY_KERNEL) and whether
        its rows split over the TP ranks."""
        from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
            _full_verify_kernel_applies,
        )

        key = f"TPU_SPEC_FULL_VERIFY_KERNEL:{rows}"
        if key in self._spec_glue_logged:
            return
        self._spec_glue_logged.add(key)
        sampler = self.rejection_sampler
        assert sampler is not None
        armed = (
            (not sampler.synthetic_mode or envs.TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER)
            and _full_verify_kernel_applies(
                target_logits,
                topk_candidates,
                self._sampler_applies_topk_topp(),
                draft_probs,
                self._sampler_applies_top_k(),
            )
        )
        tp = 1 if sampler.verify_row_split is None else sampler.verify_row_split[1]
        proxy = torch.empty((rows, 1), device="meta")
        split = armed and bool(sampler._row_split_args(proxy, None))
        logger.info(
            "TPU_SPEC_FULL_VERIFY_KERNEL: verify rows=%d synthetic=%s kernel=%s "
            "row_split=%s (tp=%d, %d rows/rank) path=%s",
            rows,
            sampler.synthetic_mode,
            armed,
            split,
            tp,
            rows // tp if split else rows,
            path,
        )

    def _keyed_real_verify(self) -> bool:
        """TPU_SAMPLER_KEYED_RNG on a non-greedy real verify: no draft
        probabilities (greedy drafting) and nothing else needs the eager
        draws."""
        return (
            envs.TPU_SAMPLER_KEYED_RNG
            and self.rejection_sampler is not None
            # Block verification runs in the generic sampler program.
            and not self.rejection_sampler.block_mode
            # Probabilistic drafts pass q, which the keyed program does not take.
            and not getattr(getattr(self, "drafter", None), "probabilistic", False)
        )

    def _sample_real_verify_keyed(
        self,
        bonus_logits: torch.Tensor,
        target_logits: torch.Tensor,
        md: SpecDecodeMetadata,
        grammar_output: "GrammarOutput | None",
        cur_start_idx: int,
        cur_end_idx: int,
        rows_scoped: bool = False,
    ) -> torch.Tensor:
        """The non-greedy verify's bonus sample + rejection sampling as one
        program on keyed in-graph uniforms (`random_rejection_sample_keyed`):
        replaces the eager bonus, accept and recover draws and the separate
        bonus-sampler program. ``rows_scoped`` (model_plan
        spec_verify_row_scoped_logits): ``target_logits`` and ``bonus_logits``
        are this rank's blocks of the verify and bonus rows."""
        assert self.rejection_sampler is not None and self.speculative_config
        assert md.draft_token_ids is not None
        self._log_spec_glue_once("TPU_SAMPLER_KEYED_RNG")
        if rows_scoped:
            self._log_spec_glue_once("spec_verify_row_scoped_logits (keyed)")
            # Per request, as the unsplit bonus rows: the program slices them.
            req_temperatures, req_top_k, req_top_p = self._padded_sampling_params(
                cur_start_idx,
                cur_end_idx,
                int(md.bonus_logits_indices.shape[0]),
                bonus_logits.dtype,
                bonus_logits.device,
            )
            row_split_args = self._keyed_row_scoped_args(
                int(md.draft_token_ids.shape[0])
            )
        else:
            req_temperatures, req_top_k, req_top_p = (
                self._build_padded_sampling_params(
                    cur_start_idx, cur_end_idx, bonus_logits
                )
            )
            row_split_args = self._keyed_row_split_args(target_logits, bonus_logits)
        topk_candidates = self._sampler_topk_candidates(
            cur_start_idx, cur_end_idx, grammar_output
        )
        apply_topk_topp = self._sampler_applies_topk_topp()
        apply_top_k = self._sampler_applies_top_k()
        self._note_real_verify_variant(topk_candidates, apply_topk_topp, apply_top_k)
        if envs.TPU_SPEC_FULL_VERIFY_KERNEL:
            self._log_full_verify_kernel_once(
                target_logits,
                topk_candidates,
                int(md.draft_token_ids.shape[0]),
                path="keyed",
            )
        out, self._synthetic_rng_counter = TPUModelRunner._sample_compiled_call(
            self,
            "random_rejection_sample_keyed",
            random_rejection_sample_keyed,
            md.draft_token_ids,
            target_logits,
            bonus_logits,
            md.draft_lengths,
            md.segment_ids,
            md.group_indices,
            self.speculative_config.num_speculative_tokens,
            req_temperatures,
            req_top_k,
            req_top_p,
            self._get_synthetic_rng_counter(),
            self.rejection_sampler.synthetic_conditional_rates,
            self.rejection_sampler.synthetic_mode,
            topk_candidates,
            apply_topk_topp,
            apply_top_k,
            *row_split_args,
        )
        return out

    def _sample_compiled_call(self, name: str, fn, *args):
        """`_compiled_call` for a module-level torch.compile'd function of the
        sample path; under TPU_HOST_DYNAMO_DIRECT through the cached Dynamo
        entry (runner/dynamo_direct.py), `_compiled_call` on a miss."""
        if not envs.TPU_HOST_DYNAMO_DIRECT:
            return TPUModelRunner._compiled_call(self, name, fn, *args)
        from vllm_torchtpu.runner.dynamo_direct import direct_function

        return direct_function(
            fn, lambda *a: TPUModelRunner._compiled_call(self, name, fn, *a)
        )(*args)

    def _compiled_call(self, name: str, fn, *args):
        """``fn(*args)``; a cache miss under an armed GuardEvalSkipper
        disarms and retries cleanly (`GuardEvalSkipper.call`)."""
        skipper = getattr(self, "_guard_eval_skipper", None)
        if skipper is None:
            return fn(*args)
        return skipper.call(name, fn, *args)

    def _keyed_row_scoped_args(self, num_rows: int) -> tuple[torch.Tensor, int, bool, bool]:
        """`random_rejection_sample_keyed`'s row split for logits that hold
        only this rank's verify and bonus row blocks (model_plan
        spec_verify_row_scoped_logits): the split of ``num_rows`` verify
        rows, ``bonus_rows_split`` and ``rows_scoped``."""
        assert self.rejection_sampler is not None
        proxy = torch.empty((num_rows, 1), device="meta")
        split = self.rejection_sampler._row_split_args(proxy, None)
        assert split, "the row-scoped verify needs the row split"
        return (*split, True, True)

    def _keyed_row_split_args(
        self, target_logits: torch.Tensor, bonus_logits: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int] | tuple[torch.Tensor, int, bool] | tuple[()]:
        """TPU_SAMPLER_KEYED_ROW_SPLIT: the rejection sampler's row split
        (`RejectionSampler._row_split_args`) for `random_rejection_sample_keyed`;
        no extra arguments when off. The model's `verify_bonus_rows` opt-in
        (MiniMax M3 model_plan spec_verify_bonus_rows) adds
        ``bonus_rows_split`` when the verify splits and the bonus rows
        divide over the ranks (each rank samples its block of them); else
        the arguments are unchanged."""
        assert self.rejection_sampler is not None
        if not envs.TPU_SAMPLER_KEYED_ROW_SPLIT:
            return ()
        split = self.rejection_sampler._row_split_args(target_logits, None)
        if split:
            self._log_spec_glue_once("TPU_SAMPLER_KEYED_ROW_SPLIT")
            opt_in = getattr(self.model, "verify_bonus_rows", None)
            if (
                ((callable(opt_in) and bool(opt_in())) or envs.TPU_SPEC_VERIFY_ROW_SPLIT_BONUS)
                and bonus_logits is not None
                and bonus_logits.shape[0] % int(split[1]) == 0
            ):
                self._log_spec_glue_once("spec_verify_bonus_rows (keyed)")
                return (*split, True)
        return split

    # --- TPU_SPEC_FUSED_POST_BACKBONE ---------------------------------------

    # Steps between the TPU_SPEC_FUSED_POST_BACKBONE tally log lines.
    _FUSED_POST_TALLY_EVERY = 2000

    def _fused_post_tally(self, fused: bool) -> bool:
        """Count the spec decode steps that reach the fused-path decision and
        log the fused / fallback split every `_FUSED_POST_TALLY_EVERY` of them."""
        n = getattr(self, "_fused_post_counts", None)
        if n is None:
            n = self._fused_post_counts = [0, 0]
            self._fused_post_reasons: dict[str, int] = {}
        n[0] += 1
        n[1] += int(fused)
        if not fused:
            reason = getattr(self, "_fused_post_last_reason", None) or "?"
            self._fused_post_reasons[reason] = (
                self._fused_post_reasons.get(reason, 0) + 1
            )
        if n[0] % self._FUSED_POST_TALLY_EVERY == 0:
            logger.info(
                "TPU_SPEC_FUSED_POST_BACKBONE tally: fused %d / %d spec decode "
                "steps (fallback %.1f%%; reasons %s)",
                n[1],
                n[0],
                100.0 * (n[0] - n[1]) / n[0],
                dict(sorted(self._fused_post_reasons.items(), key=lambda kv: -kv[1])),
            )
        return fused

    def _fused_post_eligible(self, *args: Any, **kwargs: Any) -> bool:
        """`_fused_post_reject` (same arguments) is None; records the reason
        for the tally."""
        reason = TPUModelRunner._fused_post_reject(self, *args, **kwargs)
        self._fused_post_last_reason = reason
        return reason is None

    def _fused_post_reject(
        self,
        scheduler_output: "SchedulerOutput",
        md: "SpecDecodeMetadata | None",
        num_chunks: int,
        num_reqs: int,
        attn_ctx: Any,
        top_tokens: bool = False,
        synthetic_verify: bool = False,
        split_head: bool = False,
        split_rows: bool = False,
        row_shards: int = 1,
    ) -> str | None:
        """Whether this step's post-backbone programs (verify head, row
        gather, keyed verify, draft context-KV write, folded draft step,
        substitution glue) run as one program (TPU_SPEC_FUSED_POST_BACKBONE).

        Supports BOTH real non-block keyed verify AND synthetic AL=4.04 with
        ``TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER=1`` (where
        ``synthetic_verify`` is False because one-row synthetic is off, and
        ``_random_rejection_sample_keyed_impl`` preserves full verify work).
        Cleanly falls back (returns ``"keyed"``) for ``block_mode`` (GSM8K)
        and probabilistic drafters."""
        if not envs.TPU_SPEC_FUSED_POST_BACKBONE:
            return "off"
        if self._fused_post_logits_dtype is None:
            return "unwarmed"
        if row_shards != 1:
            return "row_shards"
        if (
            not self.scheduler_config.async_scheduling
            or not self._pp_is_last
            or self.is_pooling_model
            or not self._is_async_drafter
            or self._mtp_prefill_only
        ):
            return "sched"
        drafter = self.drafter
        spec = self.speculative_config
        if (
            not isinstance(drafter, DFlashProposer)
            or not getattr(drafter, "bucketed_drafts", False)
            or getattr(drafter, "use_confidence_head", False)
            or spec is None
            or getattr(spec, "draft_tensor_parallel_size", 1) == 1
        ):
            return "drafter"
        if num_chunks != 1 or md is None or num_reqs <= 0:
            return "chunks"
        if _fused_post_over_cap(num_reqs, spec.num_speculative_tokens):
            return "cap"
        if top_tokens or synthetic_verify or split_head:
            return "mode"
        if (
            md.draft_token_ids is None
            or md.fine_logits_indices is not None
            or getattr(md, "synthetic_output", None) is not None
            or getattr(md, "synthetic_verify", None) is not None
        ):
            return "md"
        draft_lengths = np.asarray(md.draft_lengths_cpu)[:num_reqs]
        if draft_lengths.shape[0] != num_reqs or not bool(
            (draft_lengths == spec.num_speculative_tokens).all()
        ):
            return "draft_len"
        if self.input_batch.all_greedy:
            return "greedy"
        if not (envs.TPU_SAMPLER_KEYED_RNG and self._keyed_real_verify()):
            return "keyed"
        if split_rows:
            if not self._fused_post_split_rows(int(md.draft_token_ids.shape[0])):
                return "row_split"
        elif envs.TPU_SAMPLER_KEYED_ROW_SPLIT and self._verify_rows_split(
            int(md.draft_token_ids.shape[0])
        ):
            return "row_split"
        if (
            not envs.TPU_SPEC_GLUE_FUSION
            or md.draft_lengths.shape[0] > self._spec_glue_rejected_len()
        ):
            return "glue"
        if not drafter._fold_applies(SimpleNamespace(attn_ctx=attn_ctx)):
            return "fold"
        if (
            scheduler_output.has_structured_output_requests
            or self.input_batch.max_num_logprobs is not None
            or self._min_tokens
        ):
            return "features"
        if (
            self._is_dspark_pd_producer
            or self._fence_spec_kv_under_token_copy
            or self.mamba_slot_read_offsets is not None
            or self._dp_lockstep_enabled()
            or getattr(self, "_lm_head_dump", None) is not None
        ):
            return "misc"
        return None

    def _fused_post_body_fns(self) -> tuple:
        """The uncompiled bodies `_fused_post_backbone` traces inline: the
        verify head, the row gather, the draft context-KV write and the
        folded draft step."""
        if self._fused_post_bodies is None:
            cls = type(self)
            drafter = self._async_drafter
            assert isinstance(drafter, DFlashProposer)
            self._fused_post_bodies = (
                _uncompiled(cls.compute_selected_logits),
                _uncompiled(cls.spec_gather_bonus_and_target_logits),
                *drafter.fused_post_bodies(),
            )
        if envs.TPU_SPEC_FUSED_POST_SPLIT_HEAD and (
            getattr(self, "_fused_post_split_head", None) is None
        ):
            self._fused_post_split_head = _uncompiled(
                type(self).compute_verify_logit_rows
            )
        return self._fused_post_bodies

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _fused_post_backbone(
        self,
        hidden_states: torch.Tensor,
        logits_indices: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        target_logits_indices: torch.Tensor,
        draft_token_ids: torch.Tensor,
        draft_lengths: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        req_temperatures: torch.Tensor,
        req_top_k: torch.Tensor,
        req_top_p: torch.Tensor,
        rng_counter: torch.Tensor,
        synthetic_conditional_rates: torch.Tensor | None,
        aux_hidden_states: list[torch.Tensor],
        positions: torch.Tensor,
        draft_md_tuple: tuple,
        seq_lens_buffer: torch.Tensor,
        max_draft_tokens: int,
        synthetic_mode: bool,
        topk_candidates: int,
        apply_topk_topp: bool,
        apply_top_k: bool,
        block_size: int,
        padded_len: int,
        mask_token_id: int,
        invalid_token_id: int,
        rows: int,
        src_len: int,
        rejected_len: int,
        split_head: bool = False,
        split_bonus: bool = False,
        row_split: tuple = (),
    ) -> tuple[torch.Tensor, ...]:
        """The post-backbone programs of a spec decode step as one program
        (TPU_SPEC_FUSED_POST_BACKBONE): verify head (or split head via
        `compute_verify_logit_rows`), row gather, keyed verify
        (`_random_rejection_sample_keyed_impl`, preserving full verify work
        under `TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER=1`), draft context-KV
        write, folded draft step, and substitution glue."""
        head, gather, context_kv, folded_draft = self._fused_post_bodies
        drafter = self.drafter
        if split_head != bool(row_split):
            raise ValueError("the split verify head needs the keyed row split")
        if split_head:
            tp = int(row_split[1])
            bucket_rows = target_logits_indices.shape[0]
            live = _verify_target_rows(
                bucket_rows, bonus_logits_indices.shape[0], max_draft_tokens, tp
            )
            target_logits_indices = target_logits_indices[:live]
            draft_token_ids = draft_token_ids[:live]
            segment_ids = segment_ids[:live]
            group_indices = group_indices[:live]
            head_bonus = bonus_logits_indices
            if split_bonus and row_split[3]:
                # Rows-scoped bonus blocks: send only the requests the
                # bucket can hold; the keyed bonus sample pads each block
                # back (`_keyed_bonus_block`).
                head_bonus = bonus_logits_indices[
                    : _verify_bonus_rows(
                        bonus_logits_indices.shape[0],
                        bucket_rows,
                        max_draft_tokens,
                        tp,
                    )
                ]
            bonus_logits, target_logits = self._fused_post_split_head(
                self,
                hidden_states,
                logits_indices,
                head_bonus,
                target_logits_indices,
                split_bonus,
            )
        else:
            logits = head(self, hidden_states, logits_indices)
            bonus_logits, target_logits = gather(
                self, logits, bonus_logits_indices, target_logits_indices
            )
        out, rng_counter = _random_rejection_sample_keyed_impl(
            draft_token_ids,
            target_logits,
            bonus_logits,
            draft_lengths,
            segment_ids,
            group_indices,
            max_draft_tokens,
            req_temperatures,
            req_top_k,
            req_top_p,
            rng_counter,
            synthetic_conditional_rates,
            synthetic_mode,
            topk_candidates,
            apply_topk_topp,
            apply_top_k,
            *row_split,
        )
        context_kv(drafter, aux_hidden_states, positions, draft_md_tuple)
        draft_md = draft_md_tuple[0]
        drafts, _ = folded_draft(
            drafter,
            out,
            draft_md.query_start_loc,
            draft_md.seq_lens,
            draft_lengths,
            draft_md.request_distribution,
            seq_lens_buffer,
            block_size,
            padded_len,
            mask_token_id,
            invalid_token_id,
        )
        src, num_rejected = _spec_substitution_glue_impl(
            out, drafts, draft_lengths, rows, None, src_len, rejected_len
        )
        return out, rng_counter, src, num_rejected

    def _fused_post_launch(self, state: ExecuteModelState) -> tuple:
        """Host prep, then the one launch of `_fused_post_backbone`, then the
        RNG counter rebind. Returns (verify tokens, substitution source,
        rejected count)."""
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        head = state.fused_post
        md = state.spec_decode_metadata_list[0]
        assert head is not None and md is not None
        assert md.draft_token_ids is not None
        num_reqs = state.num_reqs_list[0]
        chunk = state.draft_chunks[0]
        drafter = self._async_drafter
        assert isinstance(drafter, DFlashProposer)
        k = self.speculative_config.num_speculative_tokens
        self._log_spec_glue_once("TPU_SPEC_FUSED_POST_BACKBONE")
        assert self._fused_post_logits_dtype is not None
        req_temperatures, req_top_k, req_top_p = self._padded_sampling_params(
            0,
            num_reqs,
            int(md.bonus_logits_indices.shape[0]),
            self._fused_post_logits_dtype,
            self.device,
        )
        topk_candidates = self._sampler_topk_candidates(0, num_reqs, None)
        apply_topk_topp = self._sampler_applies_topk_topp()
        apply_top_k = self._sampler_applies_top_k()
        self._note_real_verify_variant(topk_candidates, apply_topk_topp, apply_top_k)
        counter = self._get_synthetic_rng_counter()
        split_consts = (
            self._fused_post_split_consts(md)
            if getattr(head, "split_head", False)
            else ()
        )
        aux_hidden_states, positions, draft_md_tuple = (
            drafter.fused_context_kv_args(chunk)
        )
        block_size = drafter.block_size
        padded_len, seq_lens_buffer, draft_attn_metadata = (
            drafter.fused_draft_host_prep(chunk, block_size)
        )
        self._fused_post_body_fns()
        with (
            drafter.fold_contexts(draft_attn_metadata, padded_len),
            self._stage_timing.stage("fused_post_backbone"),
            xla_options_context(fused_post_xla_options(head.hidden_states.shape[0])),
        ):
            call_args = (
                head.hidden_states,
                head.logits_indices,
                md.bonus_logits_indices,
                md.target_logits_indices,
                md.draft_token_ids,
                md.draft_lengths,
                md.segment_ids,
                md.group_indices,
                req_temperatures,
                req_top_k,
                req_top_p,
                counter,
                self.rejection_sampler.synthetic_conditional_rates,
                aux_hidden_states,
                positions,
                draft_md_tuple,
                seq_lens_buffer,
                k,
                self.rejection_sampler.synthetic_mode,
                topk_candidates,
                apply_topk_topp,
                apply_top_k,
                block_size,
                padded_len,
                drafter.mask_token_id,
                INVALID_TOKEN_ID,
                int(md.draft_lengths.shape[0]),
                self.max_num_reqs * (1 + k),
                self._spec_glue_rejected_len(),
                *split_consts,
            )
            if envs.TPU_HOST_DYNAMO_DIRECT:
                from vllm_torchtpu.runner.dynamo_direct import direct_method

                out, counter, src, num_rejected = TPUModelRunner._compiled_call(
                    self,
                    "fused_post_backbone",
                    direct_method(self, "_fused_post_backbone"),
                    self,
                    *call_args,
                )
            else:
                out, counter, src, num_rejected = TPUModelRunner._compiled_call(
                    self,
                    "fused_post_backbone",
                    self._fused_post_backbone,
                    *call_args,
                )
        self._synthetic_rng_counter = counter
        return out, src, num_rejected

    def _fused_post_logits_now(self, state: ExecuteModelState) -> None:
        """A step execute_model left to the fused program that sample_tokens
        cannot take (grammar, min_tokens): compute the full unsplit logits now
        (grammar/min_tokens require full logits), then run today's path."""
        head = state.fused_post
        assert head is not None
        state.logits_list[0] = self.compute_selected_logits(
            head.hidden_states, head.logits_indices
        )
        state.fused_post = None

    def _sample_tokens_fused_post(
        self, state: ExecuteModelState
    ) -> AsyncTPUModelRunnerOutput:
        """`_sample_tokens` of a TPU_SPEC_FUSED_POST_BACKBONE step."""
        assert self.speculative_config is not None
        scheduler_output = state.scheduler_output
        md = state.spec_decode_metadata_list[0]
        assert md is not None
        chunk_num_reqs = state.num_reqs_list[0]
        out, src, spec_num_rejected = self._fused_post_launch(state)

        mamba_indices = (state.mamba_state_indices_list or [None])[0]
        self._update_mamba_slot_read_offsets(mamba_indices, out, chunk_num_reqs)
        self._update_num_xla_graphs("spec_step")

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
            if seq_len < req_state.num_tokens:
                generator = self.input_batch.generators.get(i)
                if generator is not None:
                    generator.set_offset(generator.get_offset() - 4)
                discard_sampled_tokens_req_indices.append(i)
            else:
                request_seq_lens.append((i, req_state, seq_len, req_id))

        with self._stage_timing.stage("sampled_token_d2h"):
            copy_state = AsyncTPUCopyState.from_device_chunks(
                [out],
                [chunk_num_reqs],
                spec_logprobs=[],
                handoff=self._token_copy_handoff,
            )

        # Overlap Stage-3 / offload drain while the fused program runs on TPU.
        self.maybe_overlap_kv_connector_drain(scheduler_output)
        self._modify_prev_results()

        self.maybe_wait_for_kv_save(state.kv_save_nan_check)
        (
            finished_sending,
            finished_recving,
            failed_recving,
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
                and not failed_recving
                and kv_worker_meta is None
                and not invalid_block_ids
                and kv_connector_stats is None
            )
            else _build_kv_connector_output(
                finished_sending=finished_sending,
                finished_recving=finished_recving,
                failed_recving=failed_recving,
                kv_connector_worker_meta=kv_worker_meta,
                invalid_block_ids=invalid_block_ids,
                invalid_block_group_index=invalid_block_group_index,
                kv_connector_stats=kv_connector_stats,
            )
        )

        num_draft_per_req = {
            r: int(md.draft_lengths_cpu[r]) for r in range(chunk_num_reqs)
        }
        next_token_indices = {r: r for r in range(chunk_num_reqs)}
        req_id_to_index_copy = self._update_placeholder(
            discard_sampled_tokens_req_indices,
            request_seq_lens,
            next_token_indices,
            num_draft_per_req,
        )
        next_tokens_tpu = src
        bound = self.max_num_reqs * (1 + self.speculative_config.num_speculative_tokens)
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

        with self._stage_timing.host_stage("output_assembly"):
            model_runner_output = ModelRunnerOutput(
                req_ids=req_ids,
                req_id_to_index=dict(self.input_batch.req_id_to_index),
                sampled_token_ids=[],
                logprobs=[],
                prompt_logprobs_dict={req_id: None for req_id in req_ids},
                pooler_output=[],
                kv_connector_output=kv_connector_output,
            )
            # pyrefly: ignore[missing-attribute]
            model_runner_output.other_rank_decoding = self._dp_step_other_decode
            return AsyncTPUModelRunnerOutput(
                model_runner_output=model_runner_output,
                copy_state=copy_state,
                discard_sampled_tokens_req_indices=discard_sampled_tokens_req_indices,
            )

    @_pp_step
    def sample_tokens(
        self, grammar_output: "GrammarOutput | None"
    ) -> ModelRunnerOutput | AsyncTPUModelRunnerOutput:
        try:
            return self._sample_tokens(grammar_output)
        finally:
            if self._token_copy_handoff is not None:
                self._token_copy_handoff.finish_step()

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

        if getattr(state, "fused_post", None) is not None:
            if grammar_output is None and not min_toks:
                return self._sample_tokens_fused_post(state)
            # A host condition execute_model could not see: compute full
            # logits now, then run today's path.
            self._fused_post_logits_now(state)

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
        assert not state.top_tokens or (
            grammar_output is None and not needs_logprobs and not min_toks
        ), "top_tokens chosen with grammar, logprobs or a request below min_tokens"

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
                            state.top_tokens,
                            min_toks,
                        )
                    combined_selected_tokens.append(next_tokens)
                    combined_selected_tokens_real_lens.append(num_reqs)
                    next_tokens_per_chunk.append(next_tokens)
                    self._update_mamba_slot_read_offsets(
                        mamba_indices, next_tokens, num_reqs
                    )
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
                    # Logprobs come from the logits before the min_tokens mask,
                    # as vLLM's default raw_logprobs mode precedes its logits
                    # processors (the TPU runner has no logprobs_mode).
                    logprob_logits = logits
                    if min_toks and not state.top_tokens:
                        logits = self._mask_min_tokens(
                            logits,
                            min_tokens_mask.plain_rows(
                                min_toks, cur_start_idx, cur_end_idx
                            ),
                            min_toks,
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
                                apply_topk_topp=self._sampler_applies_topk_topp(),
                                apply_top_k=self._sampler_applies_top_k(),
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
                # Non-spec step (prefill / plain decode): reset the mamba
                # read offsets so the next step resumes from the group base.
                self._update_mamba_slot_read_offsets(mamba_indices, None, num_reqs)
                if grammar_output is not None:
                    logits = self.structured_decoding_manager.mask_logits(
                        logits, grammar_output, cur_start_idx, cur_end_idx
                    )
                # Logprobs come from the logits before the min_tokens mask, as
                # vLLM's default raw_logprobs mode precedes its logits processors
                # (the TPU runner has no logprobs_mode).
                logprob_logits = logits
                if min_toks and not state.top_tokens:
                    logits = self._mask_min_tokens(
                        logits,
                        min_tokens_mask.plain_rows(
                            min_toks, cur_start_idx, cur_end_idx
                        ),
                        min_toks,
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
                            apply_topk_topp=self._sampler_applies_topk_topp(),
                            apply_top_k=self._sampler_applies_top_k(),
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

        next_tokens_tpu = None
        copy_state = None
        if combined_selected_tokens:
            with self._stage_timing.stage("sampled_token_d2h"):
                copy_state = AsyncTPUCopyState.from_device_chunks(
                    combined_selected_tokens,
                    combined_selected_tokens_real_lens,
                    spec_logprobs=spec_logprobs_chunks,
                    handoff=(
                        self._token_copy_handoff
                        if self.scheduler_config.async_scheduling
                        and self._token_copy_handoff is not None
                        else None
                    ),
                )

        is_async = bool(self.scheduler_config.async_scheduling)
        run_async_drafter = (
            self._is_async_drafter
            and bool(combined_selected_tokens)
            and not self._is_dspark_pd_producer
        )
        # Device-fused DFlash/DSpark drafters read only device tensors and
        # draft_chunks (no dependency on _modify_prev_results or Stage-3 drain).
        # Enqueuing draft before maybe_overlap_kv_connector_drain keeps the TPU
        # executing Forward -> Sampler -> Draft back-to-back while the host
        # drains Stage-3/offload work.
        enqueue_draft_early = (
            is_async
            and run_async_drafter
            and envs.TPU_ASYNC_DRAFT_BEFORE_CONNECTOR_DRAIN
            and isinstance(self._async_drafter, DFlashProposer)
        )

        def _invoke_async_drafter():
            if is_spec_step:
                with self._stage_timing.stage("draft_propose"):
                    return self.spec_decode_manager.propose_draft_token_ids(
                        sampled_token_ids=None,
                        discard_sampled_tokens_req_indices=discard_sampled_tokens_req_indices,
                        num_rejected_tokens_np=None,
                        scheduler_output=scheduler_output,
                        return_device=is_async,
                        next_tokens_per_chunk=next_tokens_per_chunk,
                    )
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
                return self.spec_decode_manager.propose_draft_token_ids(
                    sampled_token_ids=[],
                    discard_sampled_tokens_req_indices=discard_sampled_tokens_req_indices,
                    num_rejected_tokens_np=None,
                    scheduler_output=scheduler_output,
                    return_device=is_async,
                    device_seed=device_seed,
                )

        defer_prev_results = is_async and envs.TPU_HOST_DEFER_PREV_RESULTS
        eagle3_drafts = None
        if enqueue_draft_early:
            eagle3_drafts = _invoke_async_drafter()

        if is_async:
            # The forward (and for DFlash/DSpark, the draft) is in flight and
            # the next line blocks on the device, so connector host work done
            # here is hidden.
            self.maybe_overlap_kv_connector_drain(scheduler_output)
            if not defer_prev_results:
                self._modify_prev_results()

        if run_async_drafter and not enqueue_draft_early:
            eagle3_drafts = _invoke_async_drafter()

        handoff_fenced = False
        if self._is_dspark_pd_producer:
            from vllm_torchtpu.distributed import pp_timing

            pp_timing.mark("smp")
            assert isinstance(self.drafter, DFlashProposer)
            self.drafter.prepare_prefill_handoff()
            pp_timing.mark("dft")
            with pp_timing.host_span("hsync"):
                handoff_fenced = self._materialize_dspark_handoff(copy_state)

        if (
            copy_state is not None
            and self._fence_spec_kv_under_token_copy
            and not handoff_fenced
        ):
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
        # and writes no KV. Under sync scheduling the wait above also proves
        # the previous forward finished, so a store deferred behind it can be
        # handed to raiden in this step rather than the next. Note that
        # state.kv_save_nan_check snapshots only the target forward chunks from
        # execute_model(), not the drafter's KV writes above.
        self.maybe_wait_for_kv_save(state.kv_save_nan_check)
        (
            finished_sending,
            finished_recving,
            failed_recving,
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
                and not failed_recving
                and kv_worker_meta is None
                and not invalid_block_ids
                and kv_connector_stats is None
            )
            else _build_kv_connector_output(
                finished_sending=finished_sending,
                finished_recving=finished_recving,
                failed_recving=failed_recving,
                kv_connector_worker_meta=kv_worker_meta,
                invalid_block_ids=invalid_block_ids,
                invalid_block_group_index=invalid_block_group_index,
                kv_connector_stats=kv_connector_stats,
            )
        )

        if defer_prev_results:
            # TPU_HOST_DEFER_PREV_RESULTS: the propose above and the KV poll
            # read no host token state; the rollback must still precede this
            # step's _update_placeholder below.
            self._modify_prev_results()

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
                and not self._is_dspark_pd_producer
            ):
                # Prefill / pure-non-spec eagle3 bootstrap: the non-spec sampling
                # branch parked a stride-1 source (sampled token only). Rebuild
                # it as a stride-(1+K) [bonus, draft_1..K] source carrying real
                # prompt-context drafts so the NEXT step's verify gets real
                # drafts instead of placeholders. A DSpark PD producer proposes
                # no drafts and never verifies (its requests finish at the
                # first token), so it keeps the stride-1 source.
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
            # Read by SrptPrefillScheduler.update_from_output.
            # pyrefly: ignore[missing-attribute]
            model_runner_output.other_rank_decoding = self._dp_step_other_decode

            async_output = AsyncTPUModelRunnerOutput(
                model_runner_output=model_runner_output,
                copy_state=copy_state,
                discard_sampled_tokens_req_indices=discard_sampled_tokens_req_indices,
            )
            from vllm_torchtpu.runner.tpu_runner_async_output import (
                SpecTokensPerStepStats,
            )

            if SpecTokensPerStepStats.every > 0:
                n = len(req_ids)
                ctx = self.input_batch.num_computed_tokens_cpu[:n].copy()
                async_output.al_debug_ctx_len = ctx
                async_output.al_debug_out_pos = (
                    ctx - self.input_batch.num_prompt_tokens[:n]
                )

        if not self.scheduler_config.async_scheduling:
            from vllm_torchtpu.distributed import pp_timing

            with pp_timing.host_span("getout"):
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

    def load_model(self) -> None:
        if envs.TPU_SPEC_VERIFY_ROW_SPLIT and envs.TPU_SPEC_VERIFY_ROW_SPLIT_SLICE:
            from vllm_torchtpu.layers.adapter.sample import rejection_sampler

            # Eager: Dynamo cannot build a jax_op inside a traced function.
            rejection_sampler.arm_row_block_slice()
            logger.info(
                "TPU_SPEC_VERIFY_ROW_SPLIT_SLICE=1: row-split verify slices its "
                "[rows, vocab] block with one dynamic slice."
            )
        if envs.TPU_SPEC_GATHER_IN_BOUNDS:
            global _SPEC_ROW_GATHER_OP
            _SPEC_ROW_GATHER_OP = (
                _spec_row_gather_op()
            )  # built eagerly: Dynamo cannot build a jax_op
            logger.info(
                "TPU_SPEC_GATHER_IN_BOUNDS=1: non-greedy verify gathers its "
                "bonus/target logits rows with one in-bounds JAX gather op."
            )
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
        if self.lora_config is not None:
            self.model = self.load_lora_model(self.model, self.vllm_config, self.device)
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
        self._synthetic_row_rank = self._synthetic_row_split_rank()
        if self.rejection_sampler is not None:
            self.rejection_sampler.verify_row_split = self._verify_row_split()
        self._verify_logit_rows_on = self._verify_logit_rows_opt_in()
        self._verify_bonus_rows_on = self._verify_bonus_rows_opt_in()
        self._verify_row_scoped_on = self._verify_row_scoped_opt_in()

        # If using eagle3/mtp or dflash speculative decoding, load the draft model and
        # share the target's embeddings / LM head (if the draft requires it).
        if self._is_async_drafter:
            self._async_drafter.load_model(self.model)
            # The draft reuses the target's Pallas ops (cached by op name),
            # which were traced against the target's relayouted tables. Its
            # own rope caches and hash tables need the same layout, or the
            # shared op rejects them with RuntimeProgramInputMismatch while
            # precompiling the draft buckets.
            self._relayout_tables(getattr(self.drafter, "draft_model", None))
        # After the drafter, which may read the final hidden states.
        self._final_rows_sharded = self._shard_final_hidden_states()

        if envs.TPU_SAMPLER_TOPP_CANDIDATES:
            from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
                arm_topp_kernel,
            )

            arm_topp_kernel()

        if envs.TPU_SAMPLER_TOPP_VMEM_KERNEL:
            from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
                arm_topp_vmem_kernel,
            )

            arm_topp_vmem_kernel()

        if envs.TPU_SAMPLER_BONUS_VMEM_KERNEL:
            from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
                arm_bonus_vmem_kernel,
            )

            arm_bonus_vmem_kernel(self.model.logits_processor.org_vocab_size)

        from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
            arm_topp_row_chunks,
            topp_row_chunk,
        )

        if topp_row_chunk():
            arm_topp_row_chunks()

        if envs.TPU_SAMPLER_TOP_P_KERNEL:
            from vllm_torchtpu.layers.adapter.sample import top_p_sample

            if envs.TPU_SAMPLER_SHARD_LAYOUT:
                self._sampler_shard_geometry = self._sampler_shard_geometry_of_model()
            top_p_sample.arm(self._sampler_shard_geometry)
            if top_p_sample.full_armed() and self.rejection_sampler is not None:
                logger.info(
                    "TPU_SPEC_FULL_VERIFY_KERNEL armed: full verify on the "
                    "dense-row top-p kernel (row split by "
                    "TPU_SPEC_VERIFY_ROW_SPLIT: %s)",
                    self.rejection_sampler.verify_row_split is not None,
                )

        # After the drafter, which shares the target's LM head.
        if envs.TPU_LM_HEAD_E4M3:
            from vllm_torchtpu.layers.adapter import lm_head_e4m3

            if (
                lm_head_e4m3.arm(self.model, getattr(self.drafter, "draft_model", None))
                and envs.TPU_LM_HEAD_E4M3_DUMP
            ):
                self._lm_head_dump = lm_head_e4m3.HeadDump.maybe_create(
                    self.model.lm_head, envs.TPU_LM_HEAD_E4M3_DUMP
                )
        # After the drafter (shares the head) and the e4m3 head (replaces it).
        if envs.TPU_LM_HEAD_STREAM and self._pp_is_last:
            from vllm_torchtpu.layers.adapter import lm_head_stream

            lm_head_stream.arm(self.model)

        # After the drafter, so its MTP layer is armed too.
        if envs.FUSED_MOE_DECODE_KERNEL:
            from vllm_torchtpu.layers.adapter.fused_moe_decode import arm_runner_models

            arm_runner_models(self)
        if envs.TPU_MOE_DUAL_LAYOUT_MAX_TOKENS:
            from vllm_torchtpu.layers.adapter.dense_fp4_dual import arm_dense_fp4_dual

            arm_dense_fp4_dual(self.model, "target model")

        # After the drafter: an MTP draft re-reads the target checkpoint.
        from vllm_torchtpu.model_loader_patches import evict_loaded_weights_page_cache

        evict_loaded_weights_page_cache()

        # Ensure attention custom ops exist before any compile/inference path,
        self._initialize_pallas_kernels()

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
                # exceeds a block per request.
                max_padded_tokens = max(
                    max_padded_tokens, self.max_num_reqs * self.drafter.block_size
                )
            self._token_padding_state = token_padding.TokenPaddingState.create(
                max_padded_tokens, self.device
            )
            token_padding.set_padding_state(self._token_padding_state)

        # Last: arming needs the drafter's MTP layer and the padding mask.
        if envs.USE_MOE_TP_DECODE_KERNEL:
            from vllm_torchtpu.layers.adapter.moe_tp_decode import arm

            draft = self._async_drafter.draft_model if self._is_async_drafter else None
            arm(self.model, draft)
        if envs.TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES > 0:
            from vllm_torchtpu.distributed import pallas_all_reduce

            pallas_all_reduce.arm(self.model_config.get_hidden_size(), self.device)
        if envs.TPU_LM_HEAD_STREAM_A2A and envs.TPU_LM_HEAD_STREAM and self._pp_is_last:
            # After the Pallas all-reduce: the fused head runs over its mesh.
            from vllm_torchtpu.layers.adapter import lm_head_stream

            lm_head_stream.arm_all_to_all(self.model, self.device)
        # A model's own arming after load (default: none), after the Pallas
        # all-reduce: its kernels may run over that op's mesh and rank.
        arm_after_load = getattr(self.model, "arm_after_load", None)
        if callable(arm_after_load):
            arm_after_load()
        if envs.TPU_DRAFT_DCP_PAIR_MERGE and self._is_async_drafter:
            # After the Pallas all-reduce: the exchange runs over its mesh.
            from vllm_torchtpu.layers.adapter.cp_draft_attention import (
                arm_pair_merge,
            )

            arm_pair_merge(self._async_drafter.draft_model)
        draft_arm = (
            getattr(self._async_drafter.draft_model, "arm_after_load", None)
            if self._is_async_drafter
            else None
        )
        if callable(draft_arm):
            # After the Pallas all-reduce: a draft model's own kernels may run
            # over that op's mesh (MiniMax M3 DSpark: the draft AR + norm +
            # MLP kernel, TPU_DSPARK_DRAFT_AR_MLP; the context fc's RH gather,
            # TPU_DSPARK_CONTEXT_RH_GATHER). The model reads no env vars.
            pallas_ar = envs.TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES > 0
            draft_arm(
                ar_mlp=bool(envs.TPU_DSPARK_DRAFT_AR_MLP and pallas_ar),
                context_rh_gather=bool(envs.TPU_DSPARK_CONTEXT_RH_GATHER and pallas_ar),
            )
        if envs.TPU_VOCAB_EMBED_REPLICATED:
            from vllm_torchtpu.layers.adapter import replicated_embedding

            draft = [self._async_drafter.draft_model] if self._is_async_drafter else []
            replicated_embedding.arm(
                [self.model, *draft], self.cache_config.kv_cache_memory_bytes or 0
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
            kv_connector=utils.estimate_kv_connector_hbm_reserve(self.vllm_config)
            + self._raiden_staging_hbm_reserve_bytes(),
            lora_slot_write=self.lora_slot_write_hbm_bytes(),
            pp_handoff=self.pp_handoff_hbm_reserve_bytes(),
        )

    def _raiden_staging_hbm_reserve_bytes(self) -> int:
        """The Raiden staging rows allocated in register_kv_caches /
        register_runner, after the memory profile."""
        from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
            pd_staging_hbm_reserve_bytes,
            pd_staging_rows,
        )
        from vllm_torchtpu.offload.raiden_staging import (
            runner_staging_hbm_reserve_bytes,
            staging_extra_config,
        )

        need_offload = staging_extra_config(self.vllm_config) is not None
        need_pd = pd_staging_rows(self.vllm_config) > 0
        if not need_offload and not need_pd:
            return 0
        kv_cache_spec = self.get_kv_cache_spec()
        reserve = 0
        if need_offload:
            # Partitioned offload with a drafter stages the drafter's layers
            # in gathered rows of their own (offload/gathered_draft.py).
            drafter = getattr(self, "drafter", None)
            full_layers = getattr(drafter, "_draft_attn_layer_names", None) or ()
            reserve += runner_staging_hbm_reserve_bytes(
                self.vllm_config, kv_cache_spec, full_layers
            )
        if need_pd:
            reserve += pd_staging_hbm_reserve_bytes(self.vllm_config, kv_cache_spec)
        return reserve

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
                row_shards = (
                    row_sharded_hidden.row_shards_of(out, num_tokens)
                    if self._final_rows_sharded
                    else 1
                )
                _ = self.compute_selected_logits(out, _idx, row_shards)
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
        tokens_paddings = sorted(verify_logits_paddings(self))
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
        heap_phases = envs.TPU_HOST_HEAP_REPORT >= 4
        if heap_phases:
            from vllm_torchtpu.worker import host_heap_report

            host_heap_report.set_phase(name)
        start = time.perf_counter()
        yield
        logger.info("Compilation finished in %.2f [secs].", time.perf_counter() - start)
        self._update_num_xla_graphs(name)
        if heap_phases:
            from torch.compiler._cache import CacheArtifactManager

            # The per-compile artifact record is dropped after warm-up anyway;
            # drop it per pass so each pass's heap delta is what it keeps.
            CacheArtifactManager.clear()
            host_heap_report.phase_end(name, host_heap_report._rank)
            host_heap_report.set_phase(f"after {name}")

    def _dummy_logits(self, num_reqs: int) -> torch.Tensor:
        return torch.zeros(
            (num_reqs, self.vocab_size),
            dtype=self._hidden_states_dtype,
        ).to(self.device)

    def _shard_final_hidden_states(self) -> bool:
        """Has a target that can hand over the final hidden states of its
        sequence-parallel steps row-sharded over TP do so, when only the LM
        head programs read them (`row_sharded_hidden.select_rows`): no
        pooler, no sequence layout that gathers them, no pipeline, and no
        eagle3 / MTP drafter (they read them; DFlash reads the aux states)."""
        if not (
            isinstance(self.model, row_sharded_hidden.RowShardedFinalTarget)
            and not self.is_pooling_model
            and isinstance(self.sequence_layout_planner, AllSequenceLayoutPlanner)
            and self.parallel_config.pipeline_parallel_size == 1
            and not isinstance(self.drafter, Eagle3Proposer)
        ):
            return False
        self.model.shard_final_hidden_states()
        logger.info(
            "Final hidden states of sequence-parallel steps stay row-sharded "
            "over TP; the LM head gathers the rows it reads."
        )
        return True

    def _dummy_final_hidden(self, num_tokens: int) -> tuple[torch.Tensor, int]:
        """Zero final hidden states of a compiled forward of ``num_tokens``,
        as the LM head programs take them (`_shard_final_hidden_states`), and
        their row shards."""
        rows = num_tokens
        if self._final_rows_sharded:
            rows = self.model.final_hidden_state_rows(num_tokens)
        hidden = torch.zeros(
            (rows, self.model_config.get_hidden_size()),
            dtype=self._hidden_states_dtype,
        ).to(self.device)
        return hidden, num_tokens // rows

    def _precompile_compute_selected_logits(self) -> None:
        with self._precompile_timed("compute_selected_logits"):
            for num_tokens in self.num_tokens_paddings:
                dummy_hidden, row_shards = self._dummy_final_hidden(num_tokens)
                for num_reqs in self.num_reqs_paddings:
                    indices = torch.zeros(num_reqs, dtype=torch.int32).to(self.device)
                    out = self.compute_selected_logits(
                        dummy_hidden, indices, row_shards
                    )
                    synchronize_tensors(out)
                    if self._synthetic_rows_split(num_reqs):
                        out = self.compute_selected_logit_rows(
                            dummy_hidden, indices, row_shards
                        )
                        synchronize_tensors(out)
                    if (
                        envs.TPU_SAMPLER_SHARD_LAYOUT
                        and self._sampler_shard_geometry is not None
                    ):
                        # TPU_SAMPLER_SHARD_LAYOUT's heads, next to the ones
                        # they replace (a step picks per sampler variant).
                        if self._synthetic_rows_split(num_reqs):
                            if envs.TPU_SAMPLER_KEYED_RNG:
                                out = self.compute_selected_logit_rows_shards(
                                    dummy_hidden, indices, row_shards
                                )
                                synchronize_tensors(out)
                        else:
                            out = self.compute_selected_logits_shards(
                                dummy_hidden, indices, row_shards
                            )
                            synchronize_tensors(out)
                    logger.info(
                        "  -- num_tokens: %d, num_seqs: %d", num_tokens, num_reqs
                    )
                    if num_reqs >= min(num_tokens, self.max_num_reqs):
                        break
            # TPU_SPEC_VERIFY_COARSE_PAD's padding of full-logits verify rows.
            for fine_rows, rows in self._verify_rows_fits():
                out = _fit_verify_rows(self._dummy_logits(fine_rows), rows)
                synchronize_tensors(out)

    def _verify_rows_fits(self) -> list[tuple[int, int]]:
        """(token-bucket rows, coarse rows) pairs `_fit_verify_rows` takes
        under TPU_SPEC_VERIFY_COARSE_PAD: every verify row count up to a full
        batch, where the two paddings differ."""
        if not getattr(self, "_spec_verify_coarse_pad", False):
            return []
        if getattr(self, "_is_dspark_pd_producer", False) and (
            prefill_only_buckets.enabled(self.vllm_config)
        ):
            # A DSpark PD producer never verifies (capture_model skips the
            # verify warmup too), so these programs are never run.
            return []
        assert self.speculative_config is not None
        k = self.speculative_config.num_speculative_tokens
        fine = list(self.num_tokens_paddings)
        coarse = verify_logits_paddings(self)
        most = min(self.max_num_reqs * (1 + k), fine[-1])
        pairs = {
            (_get_padded_token_len(fine, n), _get_padded_token_len(coarse, n))
            for n in range(1, most + 1)
        }
        return sorted(p for p in pairs if p[0] != p[1])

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
                dummy_hidden, row_shards = self._dummy_final_hidden(num_tokens)
                for num_reqs in self.num_reqs_paddings:
                    indices = torch.zeros(num_reqs, dtype=torch.int32).to(self.device)
                    out = self.compute_selected_top_tokens(
                        dummy_hidden, indices, row_shards
                    )
                    synchronize_tensors(out)
                    if num_reqs >= min(num_tokens, self.max_num_reqs):
                        break
            # TPU_SPEC_VERIFY_COARSE_PAD's padding of full verify rows;
            # dummy_hidden is the largest token bucket here.
            for fine_rows, rows in self._verify_rows_fits():
                indices = torch.zeros(fine_rows, dtype=torch.int32).to(self.device)
                out = _fit_verify_rows(
                    self.compute_selected_top_tokens(dummy_hidden, indices, row_shards),
                    rows,
                )
                synchronize_tensors(out)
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
        to; empty when no step verifies drafts. Prefill-only MTP and DSpark PD
        producers skip _precompile_rejection_sampler(), so they have none."""
        if (
            self.speculative_config is None
            or self._mtp_prefill_only
            or self._is_dspark_pd_producer
        ):
            return []
        max_target_rows = (
            self.structured_decoding_manager.target_grammar_bitmask_cpu.shape[0]
        )
        return [n for n in verify_logits_paddings(self) if n <= max_target_rows]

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
            for num_reqs in _rotate_precompile_sweep(
                self.num_reqs_paddings, "sample_from_logits"
            ):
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
                # (all_greedy, topk_candidates, apply_topk_topp, apply_top_k):
                # under speculative decoding the random path has a
                # no-top-k/top-p graph and a top-p-only graph next to the full
                # one (_sampler_applies_topk_topp, _sampler_applies_top_k).
                variants = [(False, 0, True, True), (True, 0, True, True)]
                if self.speculative_config is not None:
                    variants.insert(1, (False, 0, False, True))
                    variants.insert(2, (False, 0, True, False))
                if blocks := self._topk_candidate_blocks():
                    variants.append((False, blocks, True, True))
                for (
                    all_greedy,
                    topk_candidates,
                    apply_topk_topp,
                    apply_top_k,
                ) in variants:
                    out = self.sample_from_logits_func(
                        dummy_logits,
                        dummy_temperatures,
                        dummy_u,
                        dummy_top_k,
                        dummy_top_p,
                        all_greedy=all_greedy,
                        topk_candidates=topk_candidates,
                        apply_topk_topp=apply_topk_topp,
                        apply_top_k=apply_top_k,
                    )
                    synchronize_tensors(out)
                logger.info("  -- num_seqs: %d", num_reqs)

    def _precompile_gather_logprobs(self) -> None:
        with self._precompile_timed("gather_logprobs"):
            for num_reqs in _rotate_precompile_sweep(
                self.num_reqs_paddings, "gather_logprobs"
            ):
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
        verify_pads = verify_logits_paddings(self)
        max_logits_len = _get_padded_token_len(
            verify_pads,
            min(self.max_num_reqs * (k + 1), verify_pads[-1]),
        )
        with self._precompile_timed("spec_logprobs"):
            for num_tokens in verify_pads:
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
        verify_pads = verify_logits_paddings(self)
        max_logits_len = _get_padded_token_len(
            verify_pads,
            min(self.max_num_reqs * (k + 1), verify_pads[-1]),
        )
        # The (padded_logits_length, padded_num_reqs) shapes, in the order
        # the runtime buckets follow.
        pairs = []
        for num_tokens in verify_pads:
            if num_tokens > max_logits_len:
                break
            for num_reqs in self.num_reqs_paddings:
                if not self._spec_verify_bucket_reachable(num_tokens, num_reqs):
                    continue
                pairs.append((num_tokens, num_reqs))
                if num_reqs >= min(num_tokens, self.max_num_reqs):
                    break
        head_pairs = list(pairs)
        if self.rejection_sampler.verify_row_split is not None:
            # TPU_SPEC_VERIFY_ROW_SPLIT: the non-greedy verify graphs hold the
            # per-row all-gather, so every rank walks the shapes in one order.
            logger.info("rejection_sampler precompile sweep not rotated (row split).")
        else:
            # A synthetic verify that splits its rows over the TP ranks samples
            # with collectives (the tokens' all-gather): every rank warms those
            # shapes last, in the same order, after its rotated share.
            rotated, split_pairs = [], []
            for pair in pairs:
                split = self.rejection_sampler.synthetic_mode and (
                    self._synthetic_rows_split(pair[1])
                )
                (split_pairs if split else rotated).append(pair)
            pairs = _rotate_precompile_sweep(rotated, "rejection_sampler") + split_pairs
        # Steps that can take the synthetic one-row verify never reach the
        # full rejection sampler, so with TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY
        # only the synthetic verify programs are warmed. A step that falls
        # back to the full path (logprobs, grammar, min_tokens) compiles its
        # verify graphs on first use instead.
        synthetic_only = (
            envs.TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY
            and envs.TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY
            and self.rejection_sampler.synthetic_mode
            and self._greedy_head_owner is None
        )
        if synthetic_only:
            logger.info(
                "TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY=1: warming only the "
                "synthetic one-row verify at %d rejection-sampler buckets",
                len(pairs),
            )
        if (
            envs.TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS
            and envs.TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY
            and self.rejection_sampler.synthetic_mode
        ):
            logger.info(
                "TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS=%s: warming synthetic "
                "verify sampler variants %s and the row selection on serving's "
                "inputs",
                envs.TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS,
                ",".join(self._warm_sampler_variant_names()),
            )
        if (
            envs.TPU_SPEC_PRECOMPILE_REAL_VERIFY_VARIANTS
            and envs.TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS
        ):
            logger.info(
                "TPU_SPEC_PRECOMPILE_REAL_VERIFY_VARIANTS=1: full-row verify "
                "warms sampler variants %s; unkeyed rejection sampler %s",
                ",".join(
                    sampler_variant_name(*v) for v in self._real_verify_variants()
                ),
                "warmed" if self._real_verify_variants(unkeyed=True) else "skipped",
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
                # padded_num_reqs-shaped inputs.
                draft_lengths = torch.zeros(num_reqs, dtype=torch.int32).to(self.device)
                bonus_logits_indices = torch.zeros(num_reqs, dtype=torch.int32).to(
                    self.device
                )
                warm_accept_u = torch.zeros(num_tokens, dtype=torch.float32).to(
                    self.device
                )
                if synthetic_only:
                    self._precompile_synthetic_verify(
                        draft_token_ids,
                        target_logits_indices,
                        segment_ids,
                        group_indices,
                        draft_lengths,
                        bonus_logits_indices,
                        warm_accept_u,
                    )
                    logger.info(
                        "  -- padded_logits_length: %d, num_seqs: %d",
                        num_tokens,
                        num_reqs,
                    )
                    continue
                # --- greedy verify path (do_sampling=False) ---
                bonus_token_ids, target_logits_warm = self.spec_bonus_and_target_logits(
                    dummy_logits, bonus_logits_indices, target_logits_indices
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
                        warm_accept_u if self.rejection_sampler.synthetic_mode else None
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
                # A probabilistic drafter's verify takes its q
                # (`_verify_draft_probs`), a separate program per bucket.
                warm_draft_probs, warm_split = None, False
                drafter = getattr(self, "drafter", None)
                if getattr(drafter, "probabilistic", False):
                    from vllm_torchtpu.spec_decode.dspark import draft_probs_softmax

                    shape = tuple(target_logits_ng.shape)
                    if getattr(drafter, "_vocab_parallel_markov", False):
                        split = self.rejection_sampler._row_split_args(
                            target_logits_ng, target_logits_ng
                        )
                        if split:
                            warm_split = True
                            shape = (shape[0] // int(split[1]), shape[1])
                    warm_draft_probs = draft_probs_softmax(
                        torch.zeros(shape, dtype=torch.bfloat16).to(self.device)
                    )
                    # The q gather itself (`take_draft_probs`), keyed on the
                    # draft bucket of this bucket's request counts.
                    warm_q = getattr(self.drafter, "precompile_draft_probs", None)
                    if warm_q is not None:
                        warm_q(
                            num_tokens,
                            max(
                                (p for p in self.num_reqs_paddings if p < num_reqs),
                                default=0,
                            )
                            + 1,
                            num_reqs,
                        )
                # The variants: full, without top-k/top-p (no request sets
                # them), top-p only (no request sets top-k), top-k candidates.
                # The keyed verify replaces this program in serving.
                for (
                    topk_candidates,
                    apply_topk_topp,
                    apply_top_k,
                ) in self._real_verify_variants(unkeyed=True):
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
                        apply_top_k=apply_top_k,
                        draft_probs=warm_draft_probs,
                        draft_probs_split=warm_split,
                    )
                    synchronize_tensors(out)
                if getattr(self, "_verify_logit_rows_on", False):
                    self._precompile_verify_logit_rows(
                        num_tokens,
                        draft_token_ids,
                        target_logits_indices,
                        segment_ids,
                        group_indices,
                        draft_lengths,
                        bonus_logits_indices,
                        bonus_token_ids,
                        warm_accept_u,
                        warm_temps,
                        warm_top_k,
                        warm_top_p,
                        warm_recover_u,
                        warm_draft_probs,
                        warm_split,
                    )
                if envs.TPU_SAMPLER_KEYED_RNG:
                    # For non-synthetic steps, `_sample_spec_verify_chunk`
                    # routes non-greedy verify to `_sample_real_verify_keyed`
                    # when TPU_SAMPLER_KEYED_RNG is set, so the unkeyed
                    # `do_sampling=True` path is unreachable at serving time.
                    self._precompile_real_verify_keyed(
                        dummy_logits,
                        target_logits_ng,
                        draft_token_ids,
                        segment_ids,
                        group_indices,
                        draft_lengths,
                    )
                    if getattr(self, "_verify_row_scoped_on", False):
                        self._precompile_verify_row_scoped(
                            num_tokens,
                            draft_token_ids,
                            target_logits_indices,
                            segment_ids,
                            group_indices,
                            draft_lengths,
                            bonus_logits_indices,
                        )
                if (
                    envs.TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY
                    and self.rejection_sampler.synthetic_mode
                ):
                    self._precompile_synthetic_verify(
                        draft_token_ids,
                        target_logits_indices,
                        segment_ids,
                        group_indices,
                        draft_lengths,
                        bonus_logits_indices,
                        warm_accept_u,
                    )
                logger.info(
                    "  -- padded_logits_length: %d, num_seqs: %d",
                    num_tokens,
                    num_reqs,
                )
        self._precompile_synthetic_verify_heads(head_pairs)
        self._precompile_select_verify_hidden_rows(head_pairs)

    def _precompile_select_verify_hidden_rows(
        self, head_pairs: list[tuple[int, int]]
    ) -> None:
        """Warm `select_verify_hidden_rows` for (hidden_tokens, logits_rows)
        pairs where DDP3 unequal-partition padding makes hidden_states larger
        than logits_indices (or final hidden states are row-sharded)."""
        if (
            self.rejection_sampler is None
            or not getattr(self, "_verify_logit_rows_on", False)
            or not _verify_logit_rows_select_enabled(self)
        ):
            return
        split_logits_lens = sorted(
            {
                num_tokens
                for num_tokens, _ in head_pairs
                if self.rejection_sampler._row_split_args(
                    torch.empty((num_tokens, 1), device="meta"), None
                )
            }
        )
        if not split_logits_lens:
            return
        local_pairs: list[tuple[int, int]] = []
        collective_pairs: list[tuple[int, int, int]] = []
        for num_tokens in self.num_tokens_paddings:
            dummy_hidden, row_shards = self._dummy_final_hidden(num_tokens)
            hidden_rows = int(dummy_hidden.shape[0])
            for logits_len in split_logits_lens:
                if logits_len > num_tokens:
                    break
                if hidden_rows == logits_len and row_shards == 1:
                    continue
                if row_shards == 1:
                    local_pairs.append((num_tokens, logits_len))
                else:
                    collective_pairs.append((num_tokens, logits_len, row_shards))
        if not local_pairs and not collective_pairs:
            return
        rotated_local = _rotate_precompile_sweep(
            local_pairs, "select_verify_hidden_rows"
        )
        with self._precompile_timed("select_verify_hidden_rows"):
            hidden_cache: dict[int, tuple[torch.Tensor, int]] = {}
            idx_cache: dict[int, torch.Tensor] = {}
            for num_tokens, logits_len in rotated_local:
                if num_tokens not in hidden_cache:
                    hidden_cache[num_tokens] = self._dummy_final_hidden(num_tokens)
                if logits_len not in idx_cache:
                    idx_cache[logits_len] = torch.zeros(
                        logits_len, dtype=torch.int32, device=self.device
                    )
                dummy_hidden, row_shards = hidden_cache[num_tokens]
                out = self.select_verify_hidden_rows(
                    dummy_hidden, idx_cache[logits_len], row_shards
                )
                synchronize_tensors(out)
            for num_tokens, logits_len, row_shards in collective_pairs:
                if num_tokens not in hidden_cache:
                    hidden_cache[num_tokens] = self._dummy_final_hidden(num_tokens)
                if logits_len not in idx_cache:
                    idx_cache[logits_len] = torch.zeros(
                        logits_len, dtype=torch.int32, device=self.device
                    )
                dummy_hidden, _ = hidden_cache[num_tokens]
                out = self.select_verify_hidden_rows(
                    dummy_hidden, idx_cache[logits_len], row_shards
                )
                synchronize_tensors(out)
            for logits_len in split_logits_lens:
                self._verify_identity_indices(logits_len)

    def _precompile_verify_logit_rows(
        self,
        num_tokens: int,
        draft_token_ids: torch.Tensor,
        target_logits_indices: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        draft_lengths: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        bonus_token_ids: torch.Tensor,
        accept_u: torch.Tensor,
        temps: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        recover_u: torch.Tensor,
        draft_probs: torch.Tensor | None,
        draft_probs_split: bool,
    ) -> None:
        """model_plan spec_verify_logit_rows at one (padded_logits_length,
        padded_num_reqs) pair: the row-block head on a decode-only chunk
        (``num_tokens`` hidden rows, all logits rows) and the rejection
        sampler on its target block, in every unkeyed sampler variant. With
        model_plan spec_verify_bonus_rows and bonus rows that divide over the
        ranks, the bonus-block head and sampler (`bonus_rows`) instead, the
        programs serving runs at that pair."""
        assert self.rejection_sampler is not None
        proxy = torch.empty((num_tokens, 1), device="meta")
        if not self.rejection_sampler._row_split_args(proxy, None):
            return
        num_reqs = int(bonus_logits_indices.shape[0])
        bonus_split = getattr(
            self, "_verify_bonus_rows_on", False
        ) and self._verify_bonus_rows_fit(num_reqs)
        hidden = torch.zeros(
            (num_tokens, self.model_config.get_hidden_size()),
            dtype=self._hidden_states_dtype,
        ).to(self.device)
        bonus_logits, target_rows = self.compute_verify_logit_rows(
            hidden,
            target_logits_indices,
            bonus_logits_indices,
            target_logits_indices,
            **({"split_bonus": True} if bonus_split else {}),
        )
        synchronize_tensors([bonus_logits, target_rows])
        bonus_kw = {}
        if bonus_split:
            # Per-request params and the full bonus draw, as
            # `_sample_spec_verify_chunk` builds them (dtypes included).
            vocab = int(bonus_logits.shape[-1])
            bonus_kw["bonus_rows"] = (
                bonus_logits,
                torch.zeros((num_reqs, vocab), dtype=torch.float32).to(self.device),
                torch.ones((num_reqs, 1), dtype=bonus_logits.dtype).to(self.device),
                torch.zeros((num_reqs, 1), dtype=torch.int32).to(self.device),
                torch.ones((num_reqs, 1), dtype=torch.float32).to(self.device),
            )
            bonus_token_ids = None
        for topk_candidates, apply_topk_topp, apply_top_k in self._real_verify_variants(
            unkeyed=True
        ):
            out = self.rejection_sampler(
                draft_token_ids=draft_token_ids,
                num_draft_tokens=draft_lengths,
                target_logits=target_rows,
                bonus_token_ids=bonus_token_ids,
                segment_ids=segment_ids,
                group_indices=group_indices,
                max_draft_tokens=self.speculative_config.num_speculative_tokens,
                temperatures=temps,
                top_k=top_k,
                top_p=top_p,
                accept_u=accept_u,
                recover_u=recover_u,
                do_sampling=True,
                topk_candidates=topk_candidates,
                apply_topk_topp=apply_topk_topp,
                apply_top_k=apply_top_k,
                draft_probs=draft_probs,
                draft_probs_split=draft_probs_split,
                target_logits_split=True,
                **bonus_kw,
            )
            synchronize_tensors(out)

    def _precompile_verify_row_scoped(
        self,
        num_tokens: int,
        draft_token_ids: torch.Tensor,
        target_logits_indices: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        draft_lengths: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
    ) -> None:
        """model_plan spec_verify_row_scoped_logits at one
        (padded_logits_length, padded_num_reqs) pair: the row-block head with
        the bonus rows split (`compute_verify_logit_rows`) on a decode-only
        chunk and the keyed verify on its blocks, in every sampler variant,
        where the forward can pick them (the rows split and the bonus rows
        divide over the ranks)."""
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        proxy = torch.empty((num_tokens, 1), device="meta")
        if not self.rejection_sampler._row_split_args(proxy, None):
            return
        num_reqs = int(bonus_logits_indices.shape[0])
        if not self._verify_bonus_rows_fit(num_reqs):
            return
        hidden = torch.zeros(
            (num_tokens, self.model_config.get_hidden_size()),
            dtype=self._hidden_states_dtype,
        ).to(self.device)
        bonus_block, target_block = self.compute_verify_logit_rows(
            hidden,
            target_logits_indices,
            bonus_logits_indices,
            target_logits_indices,
            split_bonus=True,
        )
        synchronize_tensors([bonus_block, target_block])
        # Per-request params, as `_sample_real_verify_keyed` builds them.
        temps = torch.ones((num_reqs, 1), dtype=bonus_block.dtype).to(self.device)
        top_k = torch.zeros((num_reqs, 1), dtype=torch.int32).to(self.device)
        top_p = torch.ones((num_reqs, 1), dtype=torch.float32).to(self.device)
        counter = torch.zeros((), dtype=torch.int32).to(self.device)
        split_args = self._keyed_row_scoped_args(int(draft_token_ids.shape[0]))
        for (
            topk_candidates,
            apply_topk_topp,
            apply_top_k,
        ) in self._real_verify_variants():
            out, _ = random_rejection_sample_keyed(
                draft_token_ids,
                target_block,
                bonus_block,
                draft_lengths,
                segment_ids,
                group_indices,
                self.speculative_config.num_speculative_tokens,
                temps,
                top_k,
                top_p,
                counter,
                self.rejection_sampler.synthetic_conditional_rates,
                self.rejection_sampler.synthetic_mode,
                topk_candidates,
                apply_topk_topp,
                apply_top_k,
                *split_args,
            )
            synchronize_tensors(out)

    def _precompile_real_verify_keyed(
        self,
        dummy_logits: torch.Tensor,
        target_logits: torch.Tensor,
        draft_token_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        draft_lengths: torch.Tensor,
    ) -> None:
        """`random_rejection_sample_keyed` (TPU_SAMPLER_KEYED_RNG's non-greedy
        real verify) at one (padded_logits_length, padded_num_reqs) pair, in
        every sampler variant it can take."""
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        num_reqs = draft_lengths.shape[0]
        bonus_logits = torch.zeros(
            (num_reqs, dummy_logits.shape[-1]), dtype=dummy_logits.dtype
        ).to(self.device)
        temps = torch.ones((num_reqs, 1), dtype=self._hidden_states_dtype).to(
            self.device
        )
        top_k = torch.zeros((num_reqs, 1), dtype=torch.int32).to(self.device)
        top_p = torch.ones((num_reqs, 1), dtype=torch.float32).to(self.device)
        counter = torch.zeros((), dtype=torch.int32).to(self.device)
        for (
            topk_candidates,
            apply_topk_topp,
            apply_top_k,
        ) in self._real_verify_variants():
            out, _ = random_rejection_sample_keyed(
                draft_token_ids,
                target_logits,
                bonus_logits,
                draft_lengths,
                segment_ids,
                group_indices,
                self.speculative_config.num_speculative_tokens,
                temps,
                top_k,
                top_p,
                counter,
                self.rejection_sampler.synthetic_conditional_rates,
                self.rejection_sampler.synthetic_mode,
                topk_candidates,
                apply_topk_topp,
                apply_top_k,
                *self._keyed_row_split_args(target_logits, bonus_logits),
            )
            synchronize_tensors(out)

    def _precompile_synthetic_verify(
        self,
        draft_token_ids: torch.Tensor,
        target_logits_indices: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        draft_lengths: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        warm_accept_u: torch.Tensor,
    ) -> None:
        """The synthetic one-row verify (`_plan_synthetic_verify`,
        `_sample_synthetic_verify`) at one (padded_logits_length,
        padded_num_reqs) pair, in every sampler variant the step can pick.
        Its logits come from compute_selected_logits at padded_num_reqs rows,
        which `_precompile_compute_selected_logits` warms."""
        assert self.rejection_sampler is not None
        assert self.rejection_sampler.synthetic_conditional_rates is not None
        assert self.speculative_config is not None
        num_reqs = draft_lengths.shape[0]
        # Serving passes final_logits_indices as its own int32 tensor. Passed
        # as target_logits_indices again, Dynamo dedups the aliased input and
        # guards on it, so serving never runs the warmed row selection. With
        # TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS set, warm it on serving's
        # inputs instead, and only the in-graph RNG one when that is on.
        runtime_rows = bool(envs.TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS)
        final_logits_indices = (
            torch.zeros_like(target_logits_indices)
            if runtime_rows
            else target_logits_indices
        )
        if not (runtime_rows and envs.TPU_SPEC_SYNTHETIC_INGRAPH_RNG):
            accepted_count, _, recover_draft = synthetic_verify_rows(
                draft_token_ids,
                draft_lengths,
                segment_ids,
                group_indices,
                target_logits_indices,
                bonus_logits_indices,
                final_logits_indices,
                warm_accept_u,
                self.rejection_sampler.synthetic_conditional_rates,
            )
        logits = torch.zeros(
            (num_reqs, self.vocab_size), dtype=self._hidden_states_dtype
        ).to(self.device)
        temps = torch.ones((num_reqs, 1), dtype=self._hidden_states_dtype).to(
            self.device
        )
        top_k = torch.zeros((num_reqs, 1), dtype=torch.int32).to(self.device)
        top_p = torch.ones((num_reqs, 1), dtype=torch.float32).to(self.device)
        recover_u = torch.zeros((num_reqs, self.vocab_size), dtype=torch.float32).to(
            self.device
        )
        variants = self._warm_sampler_variants()
        if envs.TPU_SPEC_SYNTHETIC_INGRAPH_RNG:
            # A dummy counter: warming must not advance the serving one.
            counter = torch.zeros((), dtype=torch.int32).to(self.device)
            accepted_count, _, recover_draft, _ = synthetic_verify_rows_rng(
                draft_token_ids,
                draft_lengths,
                segment_ids,
                group_indices,
                target_logits_indices,
                bonus_logits_indices,
                final_logits_indices,
                counter,
                self.rejection_sampler.synthetic_conditional_rates,
            )
            for variant in variants:
                out, _ = synthetic_sample_and_assemble_rng(
                    logits,
                    recover_draft,
                    accepted_count,
                    temps,
                    top_k,
                    top_p,
                    counter,
                    draft_token_ids,
                    draft_lengths,
                    segment_ids,
                    group_indices,
                    self.speculative_config.num_speculative_tokens,
                    **variant,
                )
                synchronize_tensors(out)
        samplers: list[tuple] = []
        if not envs.TPU_SPEC_SYNTHETIC_INGRAPH_RNG:
            samplers.append((synthetic_sample_and_assemble, logits, ()))
        if self._synthetic_rows_split(num_reqs):
            from vllm.distributed import get_tensor_model_parallel_world_size

            rows = logits[: num_reqs // get_tensor_model_parallel_world_size()]
            samplers.append(
                (synthetic_sample_rows_and_assemble, rows, (self._synthetic_row_rank,))
            )
        for (sample, sample_logits, rows_args), variant in itertools.product(
            samplers, variants
        ):
            out = sample(
                sample_logits,
                *rows_args,
                recover_draft,
                accepted_count,
                temps,
                top_k,
                top_p,
                recover_u,
                draft_token_ids,
                draft_lengths,
                segment_ids,
                group_indices,
                self.speculative_config.num_speculative_tokens,
                **variant,
            )
            synchronize_tensors(out)
        if envs.TPU_SAMPLER_KEYED_RNG or envs.TPU_SAMPLER_SHARD_LAYOUT:
            self._precompile_synthetic_sampler_cuts(
                logits,
                recover_draft,
                accepted_count,
                temps,
                top_k,
                top_p,
                draft_token_ids,
                draft_lengths,
                segment_ids,
                group_indices,
                variants,
            )

    def _precompile_synthetic_sampler_cuts(
        self,
        logits: torch.Tensor,
        recover_draft: torch.Tensor,
        accepted_count: torch.Tensor,
        temps: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        draft_token_ids: torch.Tensor,
        draft_lengths: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        variants: list[dict],
    ) -> None:
        """The synthetic samplers of TPU_SAMPLER_KEYED_RNG (gathered and row
        split, every variant) and TPU_SAMPLER_SHARD_LAYOUT (the variants the
        top-p kernel serves), at one padded_num_reqs."""
        assert self.speculative_config is not None
        if not (envs.TPU_SAMPLER_KEYED_RNG or self._sampler_shard_geometry):
            return
        from vllm.distributed import get_tensor_model_parallel_world_size

        k = self.speculative_config.num_speculative_tokens
        num_reqs = draft_lengths.shape[0]
        split = self._synthetic_rows_split(num_reqs)
        tp = get_tensor_model_parallel_world_size()
        counter = torch.zeros((), dtype=torch.int32).to(self.device)
        tail = (draft_token_ids, draft_lengths, segment_ids, group_indices, k)
        if envs.TPU_SAMPLER_KEYED_RNG:
            for variant in variants:
                if split:
                    out, _ = synthetic_sample_rows_and_assemble_keyed(
                        logits[: num_reqs // tp],
                        self._synthetic_row_rank,
                        recover_draft,
                        accepted_count,
                        temps,
                        top_k,
                        top_p,
                        counter,
                        *tail,
                        **variant,
                    )
                else:
                    out, _ = synthetic_sample_and_assemble_keyed(
                        logits,
                        recover_draft,
                        accepted_count,
                        temps,
                        top_k,
                        top_p,
                        counter,
                        *tail,
                        **variant,
                    )
                synchronize_tensors(out)
        geometry = self._sampler_shard_geometry
        if geometry is None or (split and not envs.TPU_SAMPLER_KEYED_RNG):
            return
        if not split and not (
            envs.TPU_SAMPLER_KEYED_RNG or envs.TPU_SPEC_SYNTHETIC_INGRAPH_RNG
        ):
            return
        row_width, vocab = geometry
        lanes = -(-row_width // 128) * 128
        for variant in variants:
            if variant.get("topk_candidates") or not (
                variant.get("apply_topk_topp") is False
                or variant.get("apply_top_k") is False
            ):
                continue  # the dense samplers above serve it
            apply_topk_topp = variant.get("apply_topk_topp", True)
            if split:
                shards = torch.zeros(
                    (tp, num_reqs // tp, lanes), dtype=logits.dtype
                ).to(self.device)
                out, _ = synthetic_sample_rows_shards_and_assemble(
                    shards,
                    self._synthetic_row_rank,
                    recover_draft,
                    accepted_count,
                    temps,
                    top_p,
                    counter,
                    *tail,
                    row_width,
                    vocab,
                    apply_topk_topp,
                )
            else:
                shards = torch.zeros((tp, num_reqs, lanes), dtype=logits.dtype).to(
                    self.device
                )
                out, _ = synthetic_sample_shards_and_assemble(
                    shards,
                    recover_draft,
                    accepted_count,
                    temps,
                    top_p,
                    counter,
                    *tail,
                    row_width,
                    vocab,
                    envs.TPU_SAMPLER_KEYED_RNG,
                    apply_topk_topp,
                )
            synchronize_tensors(out)

    def _precompile_synthetic_verify_heads(self, pairs: list[tuple[int, int]]) -> None:
        """synthetic_verify_head (synthetic_verify_head_rows at the shapes
        whose rows split over the TP ranks) at every (padded_logits_length,
        padded_num_reqs) pair of the rejection-sampler sweep, on
        padded_logits_length hidden rows (a decode-only chunk), in every
        sampler variant. Both hold collectives (the vocab all-gather; the
        all-to-all and the tokens' all-gather), so unlike the
        rejection-sampler sweep this one is not rotated: every rank compiles
        and runs the shapes in the same order."""
        if not (
            envs.TPU_SPEC_SYNTHETIC_HEAD_FUSION
            and envs.TPU_SPEC_SYNTHETIC_INGRAPH_RNG
            and envs.TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY
            and self.rejection_sampler is not None
            and self.rejection_sampler.synthetic_mode
        ):
            return
        assert self.rejection_sampler.synthetic_conditional_rates is not None
        assert self.speculative_config is not None
        variants = self._warm_sampler_variants()
        counter = torch.zeros((), dtype=torch.int32).to(self.device)
        with self._precompile_timed("synthetic_verify_head"):
            for num_tokens, num_reqs in pairs:
                self._precompile_synthetic_verify_head(
                    num_tokens, num_reqs, counter, variants
                )

    def _precompile_synthetic_verify_head(
        self,
        num_tokens: int,
        num_reqs: int,
        counter: torch.Tensor,
        variants: list[dict],
    ) -> None:
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        hidden, row_shards = self._dummy_final_hidden(num_tokens)
        draft_token_ids = torch.zeros(num_tokens, dtype=torch.int32).to(self.device)
        target_logits_indices = torch.zeros(num_tokens, dtype=torch.int32).to(
            self.device
        )
        segment_ids = torch.zeros(num_tokens, dtype=torch.int64).to(self.device)
        group_indices = torch.zeros(num_tokens, dtype=torch.int32).to(self.device)
        draft_lengths = torch.zeros(num_reqs, dtype=torch.int32).to(self.device)
        bonus_logits_indices = torch.zeros(num_reqs, dtype=torch.int32).to(self.device)
        temps = torch.ones((num_reqs, 1), dtype=torch.float32).to(self.device)
        top_k = torch.zeros((num_reqs, 1), dtype=torch.int32).to(self.device)
        top_p = torch.ones((num_reqs, 1), dtype=torch.float32).to(self.device)
        # Serving's final_logits_indices is its own tensor (see
        # `_precompile_synthetic_verify`).
        final_logits_indices = (
            torch.zeros_like(target_logits_indices)
            if envs.TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS
            else target_logits_indices
        )
        head_args = (
            hidden,
            draft_token_ids,
            draft_lengths,
            segment_ids,
            group_indices,
            target_logits_indices,
            bonus_logits_indices,
            final_logits_indices,
            counter,
            self.rejection_sampler.synthetic_conditional_rates,
        )
        split = self._synthetic_head_rows_split(num_reqs)
        for variant in variants:
            sample_args = (
                temps,
                top_k,
                top_p,
                self.speculative_config.num_speculative_tokens,
                variant.get("topk_candidates", 0),
                variant.get("apply_topk_topp", True),
                variant.get("apply_top_k", True),
            )
            if split:
                out, _ = self.synthetic_verify_head_rows(
                    *head_args, self._synthetic_row_rank, *sample_args, row_shards
                )
            else:
                out, _ = self.synthetic_verify_head(
                    *head_args, *sample_args, row_shards
                )
            synchronize_tensors(out)

    def _precompile_spec_glue(self) -> None:
        """The two TPU_SPEC_GLUE_FUSION programs at every bucket the runtime
        can produce: the substitution source + rejected count per padded
        request count, and the next step's subtract per (padded num_reqs,
        padded num_tokens)."""
        if not (
            envs.TPU_SPEC_GLUE_FUSION
            and self.scheduler_config.async_scheduling
            and self.speculative_config is not None
        ):
            return
        from vllm_torchtpu.runner.tpu_runner_async_output import (
            spec_substitution_glue,
            subtract_num_rejected_tokens_compiled,
        )

        k = self.speculative_config.num_speculative_tokens
        rejected_len = self._spec_glue_rejected_len()
        src_len = self.max_num_reqs * (1 + k)
        with self._precompile_timed("spec_glue"):
            for rows in self.num_reqs_paddings:
                next_tokens = torch.zeros((rows, 1 + k), dtype=torch.int32).to(
                    self.device
                )
                num_draft = torch.zeros(rows, dtype=torch.int32).to(self.device)
                for dtype in (torch.int64, torch.int32):
                    drafts = torch.zeros((rows, k), dtype=dtype).to(self.device)
                    out = spec_substitution_glue(
                        next_tokens,
                        drafts,
                        num_draft,
                        rows,
                        None,
                        src_len,
                        rejected_len,
                    )
                    synchronize_tensors(out)
            if envs.TPU_SPEC_SUBST_EXTRACT_FUSION:
                from vllm_torchtpu.runner.tpu_runner_async_output import (
                    substitute_and_extract_drafts,
                )

                # Sources of int64 drafts (the DSpark Markov kernel's) and int32.
                srcs = [
                    torch.zeros(src_len, dtype=dtype).to(self.device)
                    for dtype in (torch.int64, torch.int32)
                ]
                prefix_len = torch.zeros((), dtype=torch.int32).to(self.device)
                verify_pads = verify_logits_paddings(self)
                for num_tokens in self.num_tokens_paddings:
                    if num_tokens > src_len:
                        break
                    ids = torch.zeros(num_tokens, dtype=self.input_ids_cpu.dtype).to(
                        self.device
                    )
                    # Verify rows: the token bucket itself, plus under
                    # TPU_SPEC_VERIFY_COARSE_PAD each coarse row count a
                    # decode-only step of this bucket can pad to.
                    lengths = {num_tokens}
                    if self._spec_verify_coarse_pad:
                        prev = max(
                            [p for p in self.num_tokens_paddings if p < num_tokens],
                            default=0,
                        )
                        lengths.update(
                            _get_padded_token_len(verify_pads, n)
                            for n in range(prev + 1, num_tokens + 1)
                        )
                    for length in sorted(lengths):
                        idx = torch.zeros(length, dtype=torch.int32).to(self.device)
                        for src in srcs:
                            out = substitute_and_extract_drafts(
                                src, ids, prefix_len, idx, idx
                            )
                            synchronize_tensors(out)
            num_rejected = torch.zeros(rejected_len, dtype=torch.int32).to(self.device)
            for num_tokens in self.num_tokens_paddings:
                positions = torch.zeros(num_tokens, dtype=self.positions_cpu.dtype).to(
                    self.device
                )
                pos_idx = torch.full((num_tokens,), -1, dtype=torch.int32).to(
                    self.device
                )
                for num_reqs in self.num_reqs_paddings:
                    if num_reqs > num_tokens:
                        break
                    seq_lens = torch.zeros(num_reqs, dtype=self.seq_lens_cpu.dtype).to(
                        self.device
                    )
                    seq_idx = torch.full((num_reqs,), -1, dtype=torch.int32).to(
                        self.device
                    )
                    out = subtract_num_rejected_tokens_compiled(
                        seq_lens, positions, num_rejected, seq_idx, pos_idx
                    )
                    synchronize_tensors(out)
                    if envs.TPU_HOST_PACK_PREP_UPLOAD:
                        from vllm_torchtpu.runner.tpu_runner_async_output import (
                            subtract_packed,
                        )

                        packed = torch.zeros(
                            3 * num_tokens + 2 * num_reqs, dtype=torch.int32
                        ).to(self.device)
                        out = subtract_packed(
                            packed, num_rejected, num_tokens, num_reqs
                        )
                        synchronize_tensors(out)

    def _fused_post_warm_keys(self) -> list[tuple[int, int, int, int]]:
        """(token bucket, verify rows, padded requests, draft bucket) of every
        decode-only step of 1..max chunk requests at K drafts each."""
        assert self.speculative_config is not None
        drafter = self._async_drafter
        assert isinstance(drafter, DFlashProposer)
        k = self.speculative_config.num_speculative_tokens
        block_size = drafter.block_size
        rejected_len = self._spec_glue_rejected_len()
        verify_pads = verify_logits_paddings(self)
        keys: list[tuple[int, int, int, int]] = []
        for num_reqs in range(1, drafter._max_chunk_reqs() + 1):
            n = num_reqs * (1 + k)
            if n > self.num_tokens_paddings[-1] or n > verify_pads[-1]:
                break
            if _fused_post_over_cap(num_reqs, k):
                break
            tokens = _get_padded_token_len(self.num_tokens_paddings, n)
            rows = (
                _get_padded_token_len(verify_pads, n)
                if getattr(self, "_spec_verify_coarse_pad", False)
                else tokens
            )
            if rows != tokens:
                continue
            padded_num_reqs = _get_padded_num_reqs_with_upper_limit(
                num_reqs, self.max_num_reqs
            )
            if padded_num_reqs > rejected_len:
                continue
            if (
                envs.TPU_SAMPLER_KEYED_ROW_SPLIT
                and self._verify_rows_split(rows)
                and not (
                    envs.TPU_SPEC_FUSED_POST_SPLIT_HEAD
                    and self._fused_post_split_rows(rows)
                )
            ):
                continue
            key = (
                tokens,
                rows,
                padded_num_reqs,
                drafter._get_padded_len(num_reqs * block_size),
            )
            if key not in keys:
                keys.append(key)
        return keys

    def _precompile_fused_post_backbone(self) -> None:
        """`_fused_post_backbone` (TPU_SPEC_FUSED_POST_BACKBONE) at every key
        of `_fused_post_warm_keys`, in each `_real_verify_variants` and for
        the max- and most-model-len block-table geometries."""
        if not (
            envs.TPU_SPEC_FUSED_POST_BACKBONE
            and self.scheduler_config.async_scheduling
            and self._is_async_drafter
            and not self._mtp_prefill_only
            and isinstance(self.drafter, DFlashProposer)
            and envs.TPU_SAMPLER_KEYED_RNG
            and envs.TPU_SPEC_GLUE_FUSION
            and envs.TPU_DSPARK_DRAFT_GLUE_FOLD
            and self.rejection_sampler is not None
            and not self.rejection_sampler.block_mode
            and not getattr(self.drafter, "probabilistic", False)
            and self.speculative_config is not None
            and self.drafter.draft_model is not None
            and not self.drafter._dp_lockstep_sharded()
        ):
            if envs.TPU_SPEC_FUSED_POST_BACKBONE:
                logger.warning(
                    "TPU_SPEC_FUSED_POST_BACKBONE=1 needs async scheduling, a "
                    "non-probabilistic DSpark/DFlash drafter, non-block keyed "
                    "verify (TPU_SAMPLER_KEYED_RNG), TPU_SPEC_GLUE_FUSION and "
                    "TPU_DSPARK_DRAFT_GLUE_FOLD; every step keeps the unfused "
                    "programs."
                )
            return
        drafter = self.drafter
        sampler = self.rejection_sampler
        k = self.speculative_config.num_speculative_tokens
        device = self.device
        hsize = self.model_config.get_hidden_size()
        probe = self.compute_selected_logits(
            torch.zeros(
                (self.num_tokens_paddings[0], hsize), dtype=self._hidden_states_dtype
            ).to(device),
            torch.zeros(self.num_reqs_paddings[0], dtype=torch.int32).to(device),
        )
        logits_dtype = probe.dtype
        self._fused_post_body_fns()
        num_layers = len(drafter.draft_model.model.layers)
        geometries = [(True, self.num_reqs_max_model_len, self.max_num_blocks_per_req)]
        if self.most_model_len is not None:
            assert self.num_reqs_most_model_len is not None
            assert self.num_blocks_per_most_len_req is not None
            geometries.append(
                (
                    False,
                    self.num_reqs_most_model_len,
                    self.num_blocks_per_most_len_req,
                )
            )
        variants = self._real_verify_variants()
        keys = self._fused_post_warm_keys()
        logger.info(
            "TPU_SPEC_FUSED_POST_BACKBONE=1: warming the fused post-backbone "
            "program at %d (tokens, verify rows, padded reqs, draft bucket) "
            "keys %s x %d geometries x %d sampler variants",
            len(keys),
            keys,
            len(geometries),
            len(variants),
        )
        with self._precompile_timed("fused_post_backbone"):
            for tokens, rows, padded_num_reqs, padded_len in keys:
                verify = self._fused_post_warm_verify_args(
                    tokens, rows, padded_num_reqs, hsize, logits_dtype
                )
                counter = torch.zeros((), dtype=torch.int32).to(device)
                split_consts = (
                    self._fused_post_split_consts(
                        SimpleNamespace(
                            target_logits_indices=verify.target_logits_indices,
                            bonus_logits_indices=verify.bonus_logits_indices,
                        )
                    )
                    if self._fused_post_split_rows(rows)
                    else ()
                )
                for use_max, target_rows, num_blocks in geometries:
                    aux, kv_md = drafter._dummy_kv_update_inputs(
                        tokens, target_rows, num_blocks
                    )
                    aux = self._fused_post_warm_aux(aux)
                    positions = cast(torch.Tensor, kv_md.input_positions)[:tokens]
                    (
                        _,
                        _,
                        draft_lengths,
                        _,
                        seq_lens_buffer,
                        draft_md,
                    ) = drafter.dummy_fold_inputs(padded_len, padded_num_reqs, use_max)
                    drafter._fold_step_body = drafter._draft_step_body()
                    for topk_candidates, apply_topk_topp, apply_top_k in variants:
                        with (
                            drafter.fold_contexts(draft_md, padded_len),
                            xla_options_context(fused_post_xla_options(tokens)),
                        ):
                            out = self._fused_post_backbone(
                                verify.hidden_states,
                                verify.logits_indices,
                                verify.bonus_logits_indices,
                                verify.target_logits_indices,
                                verify.draft_token_ids,
                                draft_lengths,
                                verify.segment_ids,
                                verify.group_indices,
                                verify.req_temperatures,
                                verify.req_top_k,
                                verify.req_top_p,
                                counter,
                                sampler.synthetic_conditional_rates,
                                aux,
                                positions,
                                tuple([kv_md] * num_layers),
                                seq_lens_buffer,
                                k,
                                sampler.synthetic_mode,
                                topk_candidates,
                                apply_topk_topp,
                                apply_top_k,
                                drafter.block_size,
                                padded_len,
                                drafter.mask_token_id,
                                INVALID_TOKEN_ID,
                                padded_num_reqs,
                                self.max_num_reqs * (1 + k),
                                self._spec_glue_rejected_len(),
                                *split_consts,
                            )
                            synchronize_tensors(out)
                logger.info(
                    "  -- tokens: %d, verify rows: %d, padded reqs: %d, draft "
                    "bucket: %d%s",
                    tokens,
                    rows,
                    padded_num_reqs,
                    padded_len,
                    " (split head)" if split_consts else "",
                )
        self._fused_post_logits_dtype = logits_dtype

    def _fused_post_warm_verify_args(
        self,
        tokens: int,
        rows: int,
        padded_num_reqs: int,
        hsize: int,
        logits_dtype: torch.dtype,
    ) -> SimpleNamespace:
        """The verify arguments of `_fused_post_backbone` at one warm key,
        one distinct tensor each."""
        device = self.device

        def zeros(n: int, dtype: torch.dtype = torch.int32) -> torch.Tensor:
            return torch.zeros(n, dtype=dtype).to(device)

        return SimpleNamespace(
            hidden_states=torch.zeros(
                (tokens, hsize), dtype=self._hidden_states_dtype
            ).to(device),
            logits_indices=zeros(rows),
            bonus_logits_indices=zeros(padded_num_reqs),
            target_logits_indices=zeros(rows),
            draft_token_ids=zeros(rows),
            segment_ids=zeros(rows, torch.int64),
            group_indices=zeros(rows),
            req_temperatures=torch.ones((padded_num_reqs, 1), dtype=logits_dtype).to(
                device
            ),
            req_top_k=torch.zeros((padded_num_reqs, 1), dtype=torch.int32).to(device),
            req_top_p=torch.ones((padded_num_reqs, 1), dtype=torch.float32).to(device),
        )

    def _fused_post_warm_aux(self, aux: list[torch.Tensor]) -> list[torch.Tensor]:
        """The warm-up's aux hidden states laid out as the target hands them
        at this token count."""
        model = self.model
        if hasattr(model, "get_language_model"):
            model = model.get_language_model()
        stacked = getattr(model, "stacked_aux_hidden_states", None)
        n = stacked(aux[0].shape[0]) if stacked is not None else 0
        if not n:
            return aux
        last = aux[-1]
        tail = torch.zeros((n, *last.shape), dtype=last.dtype, device=last.device)
        return [*aux[:-n], *tail.unbind(0)]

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
        self._precompile_structured_decoding()
        self._precompile_min_tokens_mask()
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
        (``pp_ring.hbm_reserve_bytes``), for this stage's place in the
        pipeline: the first stage receives nothing and the last sends
        nothing; 0 without a pipeline or with the wave."""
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
            first=self._pp_is_first,
            last=self._pp_is_last,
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
        if self.enforce_eager:
            return
        if self.lora_config is not None:
            lora_manager = self.lora_manager
            assert isinstance(lora_manager, TPUWorkerLoRAManager)
            with self._precompile_timed("LoRA adapter activation"):
                lora_manager.precompile_activation()
        with self.maybe_setup_dummy_loras(self.lora_config):
            with self._precompile_timed("model backbone"):
                self._precompile_backbone()

            self._precompile_sampling_subgraphs()
            self._precompile_pooler_subgraphs()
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
            elif self._is_dspark_pd_producer:
                if self._is_async_drafter:
                    self._async_drafter.precompile()
                    logger.info(
                        "Skipping rejection replay and decode/verify warmup "
                        "for DSpark PD producer"
                    )
            elif self._is_async_drafter:
                self._async_drafter.precompile()
                self._precompile_rejection_sampler()
                self._precompile_spec_logprobs()
                self._precompile_spec_glue()
                self._precompile_fused_post_backbone()
                # The isolated precompiles above emit standalone fused
                # programs; the real per-step propose+verify+sampling
                # dispatch fuses them differently, so the first real
                # request would otherwise compile new graphs. Warm those
                # through the real two-phase spec-decode path.
                self._warmup_spec_decode()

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
        block_ids_per_group = []
        max_nblk = 0
        for group in self.kv_cache_config.kv_cache_groups:
            group_block_size = int(group.kv_cache_spec.block_size)
            group_num_blocks = min(
                cdiv(max_pos, group_block_size),
                cdiv(self.max_model_len, group_block_size),
            )
            block_ids_per_group.append(list(range(top - group_num_blocks, top)))
            max_nblk = max(max_nblk, group_num_blocks)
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
                    # Greedy only: the non-greedy sampler programs are keyed
                    # on the logits rows, not on the step's token bucket.
                    self._warmup_spec_batch(
                        int(R),
                        P_small,
                        greedy=True,
                        short=True,
                        mixed=True,
                        sweep_token_buckets=True,
                    )
                    self._warmup_spec_batch(
                        int(R), P_small, greedy=False, short=True, mixed=True
                    )
                if envs.TPU_SPEC_WARMUP_FULL_GRID:
                    # Prefill-only steps of several requests at the full step
                    # budget seed the draft (`_tpu_build_dflash_inputs_seed`)
                    # at (request pad, budget, draft bucket); the grid's
                    # batches prefill at P_small and never reach the budget.
                    full = self._spec_warmup_full_budget_prefill_counts()
                    logger.info(
                        "spec-decode warmup: full-budget prefill of %d request "
                        "counts %s",
                        len(full),
                        full,
                    )
                    for N in full:
                        self._warmup_spec_batch(
                            int(N),
                            int(self.max_num_tokens) // int(N),
                            greedy=True,
                            short=True,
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
        # A step holds at most max_num_seqs requests, and the input batch may
        # hold no more. self.max_num_reqs is raised to MIN_NUM_SEQS for request
        # padding, so it caps the pad, as in serving, but not the count.
        max_seqs = int(self.scheduler_config.max_num_seqs)
        max_reqs = int(self.max_num_reqs)
        budget = int(self.max_num_tokens)
        pads = list(self.num_tokens_paddings)

        def tok_bucket(n: int) -> int:
            return _get_padded_token_len(pads, n) if n <= pads[-1] else pads[-1]

        draft_bucket = _spec_warmup_draft_bucket_fn(drafter, block, tok_bucket)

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
                        draft_bucket(R),
                    )
                )
            if mixed and max_seqs >= R + 1 and budget >= R * (1 + K) + 1:
                keys.append(
                    (
                        "mixed",
                        _get_padded_num_reqs_with_upper_limit(R + 1, max_reqs),
                        tok_bucket(R * (1 + K) + 1),
                        draft_bucket(R + 1),
                    )
                )
            new = [k for k in keys if k not in seen]
            if new:
                seen.update(new)
                grid.append(R)
        return grid

    def _spec_warmup_full_budget_prefill_counts(self) -> list[int]:
        """TPU_SPEC_WARMUP_FULL_GRID: request counts N >= 2, one per (request
        pad, draft bucket) pair, whose prefill-only step fills the token
        budget's bucket (N prompts of budget // N tokens). Serving packs
        several prompt chunks into one budget-sized step; its seeded draft
        builder is keyed on those buckets and was compiled mid-serving."""
        drafter = self.drafter
        block = int(getattr(drafter, "block_size", 1))
        max_seqs = int(self.scheduler_config.max_num_seqs)
        max_reqs = int(self.max_num_reqs)
        budget = int(self.max_num_tokens)
        pads = list(self.num_tokens_paddings)
        top = pads[-1]

        def tok_bucket(n: int) -> int:
            return _get_padded_token_len(pads, n) if n <= top else top

        draft_bucket = _spec_warmup_draft_bucket_fn(drafter, block, tok_bucket)
        seen: set[tuple] = set()
        counts: list[int] = []
        for N in range(2, max_seqs + 1):
            P = budget // N
            if not 1 <= P < self.max_model_len:
                continue
            if tok_bucket(N * P) != tok_bucket(budget):
                continue
            pad = _get_padded_num_reqs_with_upper_limit(N, max_reqs)
            key = (pad, draft_bucket(N))
            if key not in seen:
                seen.add(key)
                counts.append(N)
        return counts

    def _warmup_spec_batch(
        self,
        R: int,
        P: int,
        greedy: bool = True,
        *,
        short: bool = False,
        mixed: bool = False,
        sweep_token_buckets: bool = False,
    ) -> None:
        """Warm an nr=R decode batch: prefill R synthetic requests then decode
        them together so the multi-request fused programs are compiled.

        greedy=False routes the non-greedy (do_sampling=True) verify+sample
        fusion, which is a distinct set of programs from the greedy path.

        With `mixed` and `sweep_token_buckets`, a mixed step runs at every
        token bucket, not only the full budget: the selected-logits, draft-input
        builder, draft-token extraction and rejected-count programs are keyed
        on (token bucket, logits rows), and serving's partial prefill chunks
        reach every bucket."""
        from vllm.sampling_params import SamplingParams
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
        verify_tokens = R * (1 + K)
        # One prefill chunk filling each token bucket below the full budget
        # (the full-budget step follows as before).
        bucket_prefills = (
            [
                int(T) - verify_tokens
                for T in self.num_tokens_paddings
                if verify_tokens < int(T) < int(self.max_num_tokens)
                and int(T) - verify_tokens <= self.max_model_len - (1 + K) - 1
            ]
            if mixed and sweep_token_buckets and max_seqs >= R + 1
            else []
        )
        # Every mixed step advances the R verify windows by one token.
        max_pos = min(
            self.max_model_len,
            P + (n_decode + len(bucket_prefills) + 2) * (1 + K),
        )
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
                mix_nblks = [
                    min(
                        cdiv(P_mix + 1 + K, int(g.kv_cache_spec.block_size)),
                        cdiv(self.max_model_len, int(g.kv_cache_spec.block_size)),
                    )
                    for g in self.kv_cache_config.kv_cache_groups
                ]
                mix_nblk = max(mix_nblks)
                variants = [[p] for p in bucket_prefills if p >= P] + [[P_mix]]
                if max_seqs >= R + 2 and P_mix >= 2 * P:
                    variants.append([P_mix // 2, P_mix - P_mix // 2])
                prev_ids: list[str] = []
                base_lo = 1 + R * nblk
                for vi, plist in enumerate(variants):
                    # A variant's requests finish in the next variant's step,
                    # so variants alternate between two disjoint block ranges.
                    slot = (vi % 2) * 2
                    if top <= base_lo + (slot + len(plist)) * mix_nblk + 1:
                        break
                    extras = []
                    for k_, Pk in enumerate(plist):
                        lo = base_lo + (slot + k_) * mix_nblk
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
                    num_output_tokens=_spec_warmup_num_output_tokens(
                        self.requests, [rid]
                    ),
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
        # Before the final cache groups exist, `max_num_blocks_per_req` is the
        # placeholder block table's width (synced in `__init__`). Re-derive it
        # only when the block size moved, so an unchanged size keeps the width
        # the table and `block_table_cpu` were actually allocated with.
        if not attention_groups and block_size_changed:
            self.max_num_blocks_per_req = cdiv(self.max_model_len, self.block_size)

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

        # Unit-test stub runners may carry no vllm_config.
        vllm_config = getattr(self, "vllm_config", None)
        entry_bytes = page_table_entry_bytes(vllm_config)
        smem_budget = page_table_smem_budget(vllm_config, entry_bytes)
        self.num_reqs_max_model_len = min(
            PallasAttentionBackend.get_max_num_seqs_for_pages(
                widest_table(None), entry_bytes, smem_budget
            ),
            self.max_num_reqs,
            self.max_num_tokens,
        )
        self.num_reqs_most_model_len = None
        if self.most_model_len is not None:
            pages = widest_table(self.most_model_len)
            self.num_reqs_most_model_len = min(
                PallasAttentionBackend.get_max_num_seqs_for_pages(
                    pages, entry_bytes, smem_budget
                ),
                self.max_num_reqs,
                self.max_num_tokens,
            )
            self.num_blocks_per_most_len_req = pages
        # Request-owned KV (kv_rank_partitions = P): the attention kernels
        # prefetch only the owner's rows of the table (at most the partitioned
        # pool's per-rank cap), not the whole batch's. When those rows fit the
        # budget, the table caps no forward below max_num_reqs.
        partitions = partitioned_block_pool.partitions_from_config(vllm_config)
        if partitions > 1:
            owner_rows = partitioned_block_pool.max_requests_per_partition(
                self.scheduler_config.max_num_seqs, partitions
            )
            if owner_rows * widest_table(None) * entry_bytes <= smem_budget:
                self.num_reqs_max_model_len = min(
                    self.max_num_reqs, self.max_num_tokens
                )
        self._attention_capacity.clear()
        self._decode_device_cache_key = None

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
        only matches the vLLM 0.32 base signature.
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

    def forward_model(
        self,
        input_ids,
        positions,
        inputs_embeds=None,
        intermediate_tensors=None,
        direct=None,
    ):
        # @support_torch_compile annotations will be put on the vLLM model if it
        # supports torch.compile
        kwargs = {}
        if intermediate_tensors is not None:
            kwargs["intermediate_tensors"] = intermediate_tensors
        # direct: TPU_HOST_FWD_DIRECT's switch (runner/fwd_direct.py), passed
        # only by execute_model's real forwards, never by dummy/precompile runs.
        if direct is not None:
            out = direct(
                self.model,
                input_ids=input_ids,
                positions=positions,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )
        else:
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
        nan_check = self._pp_pending_kv_save_nan_check
        self._pp_pending_scheduler_output = None
        self._pp_pending_kv_save_nan_check = None
        if scheduler_output is None:
            return EMPTY_MODEL_RUNNER_OUTPUT
        self.maybe_wait_for_kv_save(nan_check)
        (
            finished_sending,
            finished_recving,
            failed_recving,
            kv_worker_meta,
            invalid_block_ids,
            invalid_block_group_index,
            kv_connector_stats,
        ) = self.get_finished_kv_transfers(scheduler_output)
        if (
            finished_sending is None
            and finished_recving is None
            and not failed_recving
            and kv_worker_meta is None
            and not invalid_block_ids
            and kv_connector_stats is None
        ):
            return EMPTY_MODEL_RUNNER_OUTPUT
        output = copy.copy(EMPTY_MODEL_RUNNER_OUTPUT)
        output.kv_connector_output = _build_kv_connector_output(
            finished_sending=finished_sending,
            finished_recving=finished_recving,
            failed_recving=failed_recving,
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
        reuse_key = None
        if envs.TPU_HOST_SAMPLING_PARAMS_REUSE:
            # The three uploads are a function of these host values; steady
            # decode repeats them step after step. One entry: memory stays
            # bounded, and it keeps the host sources alive while their
            # non-blocking uploads may still read them.
            batch = self.input_batch
            reuse_key = (
                padded_num_reqs,
                num_active_reqs,
                dtype,
                str(device),
                batch.temperature_cpu_tensor[cur_start_idx:cur_end_idx]
                .numpy()
                .tobytes(),
                batch.top_k_cpu_tensor[cur_start_idx:cur_end_idx].numpy().tobytes(),
                batch.top_p_cpu_tensor[cur_start_idx:cur_end_idx].numpy().tobytes(),
            )
            prev = self._sampling_params_reuse
            if prev is not None and prev[0] == reuse_key:
                return prev[1]
        temps_cpu = torch.ones(padded_num_reqs, dtype=dtype)
        top_k_cpu = torch.zeros(padded_num_reqs, dtype=torch.int32)
        # TPU_SAMPLER_TOP_P_SKIP_PAD marks the padding rows for the top-p
        # kernel; any top_p >= 1 is no top-p on every sampler path.
        top_p_cpu = torch.full(
            (padded_num_reqs,),
            _PAD_TOP_P if envs.TPU_SAMPLER_TOP_P_SKIP_PAD else 1.0,
            dtype=torch.float32,
        )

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

        uploaded = (
            temps_cpu.unsqueeze(1).to(device, non_blocking=True),
            top_k_cpu.unsqueeze(1).to(device, non_blocking=True),
            top_p_cpu.unsqueeze(1).to(device, non_blocking=True),
        )
        if reuse_key is not None:
            self._sampling_params_reuse = (
                reuse_key,
                uploaded,
                (temps_cpu, top_k_cpu, top_p_cpu),
            )
        return uploaded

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

    def _real_verify_variants(
        self, unkeyed: bool = False
    ) -> list[tuple[int, bool, bool]]:
        """``(topk_candidates, apply_topk_topp, apply_top_k)`` of each
        sampler variant the full-row verify warms at one rejection-sampler
        bucket, in SAMPLER_VARIANTS order: all of them, or with
        TPU_SPEC_PRECOMPILE_REAL_VERIFY_VARIANTS the ones
        TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS names. ``unkeyed``: for the
        unkeyed rejection sampler, which serving never calls under
        TPU_SAMPLER_KEYED_RNG (`_keyed_real_verify`); none then."""
        follow = bool(
            envs.TPU_SPEC_PRECOMPILE_REAL_VERIFY_VARIANTS
            and envs.TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS
        )
        if follow and unkeyed and self._keyed_real_verify():
            return []
        variants: dict[str, tuple[int, bool, bool]] = {
            "full": (0, True, True),
            "no_topk_topp": (0, False, True),
            "top_p": (0, True, False),
        }
        if blocks := self._topk_candidate_blocks():
            variants["topk_candidates"] = (blocks, True, True)
        names = self._warm_sampler_variant_names() if follow else SAMPLER_VARIANTS
        return [variants[n] for n in SAMPLER_VARIANTS if n in variants and n in names]

    def _note_real_verify_variant(
        self, topk_candidates: int, apply_topk_topp: bool, apply_top_k: bool
    ) -> None:
        """`_note_sampler_variant` for the full-row verify, when its warm-up
        follows TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS."""
        if envs.TPU_SPEC_PRECOMPILE_REAL_VERIFY_VARIANTS:
            self._note_sampler_variant(topk_candidates, apply_topk_topp, apply_top_k)

    def _warm_sampler_variant_names(self) -> tuple[str, ...]:
        """The synthetic-verify sampler variants warm-up compiles, by
        TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS (empty: all of them)."""
        cached = getattr(self, "_warm_sampler_variant_names_cache", None)
        if cached is not None:
            return cached
        setting = envs.TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS
        if not setting:
            names: tuple[str, ...] = SAMPLER_VARIANTS
        elif setting == "auto":
            names = (
                default_sampler_variant(
                    self.model_config.get_diff_sampling_param(),
                    self.vocab_size,
                    self._topk_candidate_blocks(),
                ),
            )
        else:
            names = tuple(n.strip() for n in setting.split(",") if n.strip())
            unknown = [n for n in names if n not in SAMPLER_VARIANTS]
            if unknown:
                raise ValueError(
                    f"TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS: unknown {unknown}; "
                    f"expected 'auto' or a comma list of {SAMPLER_VARIANTS}"
                )
        self._warm_sampler_variant_names_cache = names
        return names

    def _warm_sampler_variants(self) -> list[dict]:
        """Keyword arguments of the synthetic-verify sampler variants to warm,
        in SAMPLER_VARIANTS order."""
        names = self._warm_sampler_variant_names()
        variants: dict[str, dict] = {
            "full": {},
            "no_topk_topp": {"apply_topk_topp": False},
            "top_p": {"apply_top_k": False},
        }
        if blocks := self._topk_candidate_blocks():
            variants["topk_candidates"] = {"topk_candidates": blocks}
        return [variants[n] for n in SAMPLER_VARIANTS if n in variants and n in names]

    def _note_sampler_variant(
        self, topk_candidates: int, apply_topk_topp: bool, apply_top_k: bool
    ) -> None:
        """Logs, once per variant, the synthetic-verify sampler variants
        serving runs and whether warm-up compiled them."""
        if not envs.TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS:
            return
        name = sampler_variant_name(topk_candidates, apply_topk_topp, apply_top_k)
        seen = getattr(self, "_sampler_variants_seen", None)
        if seen is None:
            seen = self._sampler_variants_seen = set()
        if name in seen:
            return
        seen.add(name)
        warmed = self._warm_sampler_variant_names()
        if name in warmed:
            logger.info(
                "TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS: serving runs sampler "
                "variant %s (warmed)",
                name,
            )
        else:
            logger.warning(
                "TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS: serving runs sampler "
                "variant %s, not warmed (warmed: %s); compiling it on first use",
                name,
                ",".join(warmed),
            )

    def _sampler_applies_topk_topp(self) -> bool:
        """False when speculative decoding is on and no running request sets
        top-k or top-p.

        `apply_top_k_top_p` runs two 31-step bisections over the whole
        vocabulary per row (7.5 ms for 512 verify rows on Flash) and is the
        identity for top_k == 0 and top_p == 1.0, the vLLM defaults; vLLM's
        GPU sampler skips it in the same case, keyed on the same
        `InputBatch.no_top_k` / `no_top_p`. The samplers skip it on a
        separate compiled graph that the precompiles warm next to the full
        one. Without speculative decoding the sampler keeps its single
        full-path graph.
        """
        if self.speculative_config is None:
            return True
        return not (self.input_batch.no_top_k and self.input_batch.no_top_p)

    def _sampler_applies_top_k(self) -> bool:
        """False when speculative decoding is on, top-p is applied and no
        running request sets top-k.

        Then `apply_top_k_top_p` would still run the top-k bisection (32
        reductions over the vocabulary per row) and discard it: every row's
        top_k is 0 (`_build_padded_sampling_params` maps the vLLM "unset"
        value, vocab_size, and the padding to 0). False drops it from the
        graph and keeps top-p. Returns True whenever the top-k/top-p step is
        skipped altogether or speculative decoding is off, so those paths keep
        their existing graphs.
        """
        if not self._sampler_applies_topk_topp() or self.speculative_config is None:
            return True
        return not self.input_batch.no_top_k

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

    @helper_compile("compute_selected_logits")
    def compute_selected_logits(
        self,
        hidden_states: torch.Tensor,
        indices_do_sample: torch.Tensor,
        row_shards: int = 1,
    ) -> torch.Tensor:
        """The logits of rows ``indices_do_sample`` of the step's hidden
        states, which come as this rank's block of ``row_shards`` row blocks
        (`row_sharded_hidden.row_shards_of`), as do every head's below."""
        if self.is_pooling_model:
            return torch.empty((0,), device=hidden_states.device)
        selected = row_sharded_hidden.select_rows(
            hidden_states, indices_do_sample, row_shards
        )
        fused = self._selected_logits_fused(selected)
        if fused is not None:
            return fused
        return self.model.compute_logits(selected)

    def _streamed_lm_head_a2a(self) -> torch.nn.Module | None:
        """The target's LM head when its fused all-to-all / all-gather ops are
        armed (TPU_LM_HEAD_STREAM_A2A), else None."""
        model = self.model
        if hasattr(model, "get_language_model"):
            model = model.get_language_model()
        head = getattr(model, "lm_head", None)
        # Checked first: an armed head means the module is already imported
        # (its import registers ops, which a traced program must not do).
        if getattr(getattr(head, "quant_method", None), "a2a", None) is None:
            return None
        return head

    def _selected_logits_fused(self, selected: torch.Tensor) -> torch.Tensor | None:
        """`compute_logits(selected)` from the streamed LM head with its
        all-gather fused in (TPU_LM_HEAD_STREAM_A2A), or None when it is not
        armed or the call does not fit it."""
        head = self._streamed_lm_head_a2a()
        if head is None:
            return None
        from vllm_torchtpu.layers.adapter import lm_head_stream

        recv = lm_head_stream.selected_logits_all_gather(head, selected)
        if recv is None:
            return None
        recv = recv[..., : head.weight.shape[0]]  # whole-chunk pad columns
        vocab = self.model.logits_processor.org_vocab_size
        return recv.permute(1, 0, 2).reshape(recv.shape[1], -1)[:, :vocab]

    @helper_compile("compute_selected_logit_rows")
    def compute_selected_logit_rows(
        self,
        hidden_states: torch.Tensor,
        indices_do_sample: torch.Tensor,
        row_shards: int = 1,
    ) -> torch.Tensor:
        """``compute_selected_logits`` split by rows over the TP ranks: this
        rank's block of the selected rows (block ``rank`` of ``tp``), full
        vocabulary. Each rank's LM head shard of every row goes out in one
        all-to-all, 1/tp of the all-gather's bytes."""
        return self._selected_logit_rows(hidden_states, indices_do_sample, row_shards)

    def _selected_logit_rows(
        self,
        hidden_states: torch.Tensor,
        indices_do_sample: torch.Tensor,
        row_shards: int,
    ) -> torch.Tensor:
        """`compute_selected_logit_rows`' body, for the programs that hold it."""
        from vllm.distributed import get_tp_group

        selected = row_sharded_hidden.select_rows(
            hidden_states, indices_do_sample, row_shards
        )
        tp = get_tp_group().world_size
        num_rows = selected.shape[0]
        # Row block d goes to rank d; block r of the result is rank r's shard.
        recv = self._fused_logit_rows_all_to_all(selected, pad_lanes=False)
        if recv is None:
            shard = self.model.compute_logits_shard(selected)  # [rows, vocab / tp]
            recv = _tp_all_to_all(shard.reshape(tp, num_rows // tp, shard.shape[1]))
        shard_vocab = recv.shape[2]
        logits = recv.permute(1, 0, 2).reshape(num_rows // tp, tp * shard_vocab)
        return logits[:, : self.model.logits_processor.org_vocab_size]

    def _fused_logit_rows_all_to_all(
        self, selected: torch.Tensor, pad_lanes: bool
    ) -> torch.Tensor | None:
        """The LM head shard of ``selected`` and the all-to-all of its row
        blocks as one kernel (TPU_LM_HEAD_STREAM_A2A,
        `lm_head_stream.logit_rows_all_to_all`), or None when it does not
        apply."""
        head = self._streamed_lm_head_a2a()
        if head is None:
            return None
        from vllm_torchtpu.layers.adapter import lm_head_stream

        return lm_head_stream.logit_rows_all_to_all(head, selected, pad_lanes)

    def _verify_split_logits_fused(
        self,
        selected: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        target_logits_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """`compute_verify_logit_rows`'s split-bonus outputs from the streamed
        LM head with the all-to-all fused in (TPU_LM_HEAD_STREAM_A2A): the
        rows each rank receives are picked before the head (each row's logits
        do not depend on the call's other rows: checked when it arms), so one
        kernel computes and sends them. None when it is not armed or the call
        does not fit it."""
        head = self._streamed_lm_head_a2a()
        if head is None:
            return None
        from vllm.distributed import get_tp_group

        from vllm_torchtpu.layers.adapter import lm_head_stream

        tp = get_tp_group().world_size
        num_rows = target_logits_indices.shape[0]
        num_bonus = bonus_logits_indices.shape[0]
        per_t, per_b = num_rows // tp, num_bonus // tp
        # Rank r's block: its target rows, then its bonus rows.
        idx = torch.cat(
            [
                target_logits_indices.reshape(tp, per_t),
                bonus_logits_indices.reshape(tp, per_b),
            ],
            dim=1,
        ).reshape(-1)
        send = torch.index_select(selected, 0, idx)
        recv = lm_head_stream.verify_rows_all_to_all(head, send)
        if recv is None:
            return None
        recv = recv[..., : head.weight.shape[0]]  # whole-chunk pad columns
        vocab = self.model.logits_processor.org_vocab_size
        block = recv.permute(1, 0, 2).reshape(recv.shape[1], -1)[:, :vocab]
        # Contiguous program outputs: views of `block` cost the next program
        # a separate strided-input relayout program.
        return block[per_t:].contiguous(), block[:per_t].contiguous()

    @helper_compile("select_verify_hidden_rows")
    def select_verify_hidden_rows(
        self,
        hidden_states: torch.Tensor,
        logits_indices: torch.Tensor,
        row_shards: int = 1,
    ) -> torch.Tensor:
        """Select the verify chunk's logits rows from padded hidden_states
        (e.g. DDP3 unequal-partition padding where hidden_states.shape[0] >
        logits_indices.shape[0]) so `compute_verify_logit_rows` +
        `lm_head_stream_a2a` runs on its already-precompiled (rows, rows)
        shape with zero extra LM-head compilations."""
        return row_sharded_hidden.select_rows(
            hidden_states, logits_indices, row_shards
        )

    @helper_compile("compute_verify_logit_rows")
    def compute_verify_logit_rows(
        self,
        hidden_states: torch.Tensor,
        logits_indices: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        target_logits_indices: torch.Tensor,
        split_bonus: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``compute_selected_logits`` + `spec_gather_bonus_and_target_logits`
        for a row-split verify (model_plan `spec_verify_logit_rows` or
        TPU_SPEC_VERIFY_ROW_SPLIT_HEAD): the bonus rows' logits ``[reqs,
        vocab]`` (all-gathered as before) and this rank's block of the target
        rows ``[rows / tp, vocab]`` by one all-to-all of the LM head shards,
        1/tp of the target rows' gather bytes. The head runs on the same
        selected rows as the gathered path, so every logit is the same value.
        ``split_bonus`` (model_plan `spec_verify_bonus_rows` /
        `spec_verify_row_scoped_logits` / TPU_SPEC_VERIFY_ROW_SPLIT_BONUS):
        the bonus rows as this rank's block ``[reqs / tp, vocab]`` too, in the
        same all-to-all (fused into `lm_head_stream_a2a` when armed and
        fitting VMEM)."""
        from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather

        tp_group = get_tp_group()
        selected = torch.index_select(hidden_states, 0, logits_indices)
        if split_bonus:
            fused = self._verify_split_logits_fused(
                selected, bonus_logits_indices, target_logits_indices
            )
            if fused is not None:
                return fused
        return _verify_logit_rows_from_shards(
            self.model.compute_logits_shard(selected),  # [rows, vocab / tp]
            bonus_logits_indices,
            target_logits_indices,
            self.model.logits_processor.org_vocab_size,
            tp_group.world_size,
            lambda x: tensor_model_parallel_all_gather(x, -1),
            _tp_all_to_all,
            split_bonus,
        )

    @helper_compile("compute_selected_logits_shards")
    def compute_selected_logits_shards(
        self,
        hidden_states: torch.Tensor,
        indices_do_sample: torch.Tensor,
        row_shards: int = 1,
    ) -> torch.Tensor:
        """``compute_selected_logits`` without the relayout
        (TPU_SAMPLER_SHARD_LAYOUT): the all-gathered vocab shards ``[tp, rows,
        lanes]``, each rank's shard padded to a multiple of 128 lanes (the
        pad columns are never read)."""
        from vllm.distributed import tensor_model_parallel_all_gather

        selected = row_sharded_hidden.select_rows(
            hidden_states, indices_do_sample, row_shards
        )
        shard = _pad_lanes_128(self.model.compute_logits_shard(selected))
        num_rows, lanes = shard.shape
        return tensor_model_parallel_all_gather(shard, 0).view(-1, num_rows, lanes)

    @helper_compile("compute_selected_logit_rows_shards")
    def compute_selected_logit_rows_shards(
        self,
        hidden_states: torch.Tensor,
        indices_do_sample: torch.Tensor,
        row_shards: int = 1,
    ) -> torch.Tensor:
        """``compute_selected_logit_rows`` without the relayout
        (TPU_SAMPLER_SHARD_LAYOUT): this rank's row block as the all-to-all
        delivers it, ``[tp, rows / tp, lanes]`` (shards padded to 128 lanes)."""
        from vllm.distributed import get_tp_group

        selected = row_sharded_hidden.select_rows(
            hidden_states, indices_do_sample, row_shards
        )
        recv = self._fused_logit_rows_all_to_all(selected, pad_lanes=True)
        if recv is not None:
            return recv
        shard = _pad_lanes_128(self.model.compute_logits_shard(selected))
        tp = get_tp_group().world_size
        num_rows, lanes = shard.shape
        return _tp_all_to_all(shard.reshape(tp, num_rows // tp, lanes))

    @helper_compile("synthetic_verify_head")
    def synthetic_verify_head(
        self,
        hidden_states: torch.Tensor,
        draft_token_ids: torch.Tensor,
        draft_lengths: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        target_logits_indices: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        final_logits_indices: torch.Tensor,
        rng_counter: torch.Tensor,
        synthetic_conditional_rates: torch.Tensor,
        temperatures: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        max_draft_tokens: int,
        topk_candidates: int,
        apply_topk_topp: bool,
        apply_top_k: bool,
        row_shards: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """TPU_SPEC_SYNTHETIC_HEAD_FUSION: synthetic_verify_rows_rng, then
        compute_selected_logits on its rows, then
        synthetic_sample_and_assemble_rng, in one program. ``temperatures``
        arrive as float32 and are cast to the logits dtype, the value the
        unfused path stages on the host."""
        accepted_count, rows, recover_draft, rng_counter = (
            _synthetic_verify_rows_rng_impl(
                draft_token_ids,
                draft_lengths,
                segment_ids,
                group_indices,
                target_logits_indices,
                bonus_logits_indices,
                final_logits_indices,
                rng_counter,
                synthetic_conditional_rates,
            )
        )
        selected = row_sharded_hidden.select_rows(hidden_states, rows, row_shards)
        logits = self.model.compute_logits(selected)
        return _synthetic_sample_and_assemble_rng_impl(
            logits,
            recover_draft,
            accepted_count,
            temperatures.to(logits.dtype),
            top_k,
            top_p,
            rng_counter,
            draft_token_ids,
            draft_lengths,
            segment_ids,
            group_indices,
            max_draft_tokens,
            topk_candidates,
            apply_topk_topp,
            apply_top_k,
        )

    @helper_compile("synthetic_verify_head_rows")
    def synthetic_verify_head_rows(
        self,
        hidden_states: torch.Tensor,
        draft_token_ids: torch.Tensor,
        draft_lengths: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        target_logits_indices: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        final_logits_indices: torch.Tensor,
        rng_counter: torch.Tensor,
        synthetic_conditional_rates: torch.Tensor,
        rank: torch.Tensor,
        temperatures: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        max_draft_tokens: int,
        topk_candidates: int,
        apply_topk_topp: bool,
        apply_top_k: bool,
        row_shards: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`synthetic_verify_head` with the rows split over the TP ranks
        (`_synthetic_rows_split`, TPU_SAMPLER_KEYED_RNG):
        synthetic_verify_rows_rng, compute_selected_logit_rows on its rows,
        then synthetic_sample_rows_and_assemble_keyed, in one program."""
        accepted_count, rows, recover_draft, rng_counter = (
            _synthetic_verify_rows_rng_impl(
                draft_token_ids,
                draft_lengths,
                segment_ids,
                group_indices,
                target_logits_indices,
                bonus_logits_indices,
                final_logits_indices,
                rng_counter,
                synthetic_conditional_rates,
            )
        )
        logit_rows = self._selected_logit_rows(hidden_states, rows, row_shards)
        return _synthetic_sample_rows_and_assemble_keyed_impl(
            logit_rows,
            rank,
            recover_draft,
            accepted_count,
            temperatures.to(logit_rows.dtype),
            top_k,
            top_p,
            rng_counter,
            draft_token_ids,
            draft_lengths,
            segment_ids,
            group_indices,
            max_draft_tokens,
            topk_candidates,
            apply_topk_topp,
            apply_top_k,
        )

    def _synthetic_head_rows_split(self, padded_num_reqs: int) -> bool:
        """Whether the fused synthetic verify head splits its rows over the
        TP ranks: the row split applies and its sampler is the keyed one."""
        return bool(envs.TPU_SAMPLER_KEYED_RNG) and self._synthetic_rows_split(
            padded_num_reqs
        )

    @helper_compile("compute_logits_from_hidden_states")
    def compute_logits_from_hidden_states(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        return self.model.compute_logits(hidden_states)

    def _greedy_top_tokens_this_step(self) -> bool:
        # A request below min_tokens needs the full logits to mask its stops.
        return (
            self._greedy_head_owner is not None
            and greedy_top_tokens.step_eligible(self.input_batch, self.requests)
            and not self._min_tokens.any_in(self.input_batch.req_id_to_index)
        )

    @helper_compile("compute_selected_top_tokens")
    def compute_selected_top_tokens(
        self,
        hidden_states: torch.Tensor,
        indices_do_sample: torch.Tensor,
        row_shards: int = 1,
    ) -> torch.Tensor:
        # Callers gate on _greedy_top_tokens_this_step, so this only narrows the
        # type; a missing head owner is object state, hence RuntimeError.
        if self._greedy_head_owner is None:
            raise RuntimeError("greedy top-token path requires a greedy head owner")
        selected = row_sharded_hidden.select_rows(
            hidden_states, indices_do_sample, row_shards
        )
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
        if envs.TPU_SPEC_GATHER_IN_BOUNDS and _SPEC_ROW_GATHER_OP is not None:
            # One JAX op, in-bounds row gathers (TPU_SPEC_GATHER_IN_BOUNDS):
            # same rows, no out-of-bounds fill pass.
            return _SPEC_ROW_GATHER_OP(
                logits, bonus_logits_indices, target_logits_indices
            )
        bonus_logits = torch.index_select(logits, 0, bonus_logits_indices)
        target_logits = torch.index_select(logits, 0, target_logits_indices)
        return bonus_logits, target_logits

    def _apply_temperature(
        self, logits: torch.Tensor, temperatures: torch.Tensor
    ) -> torch.Tensor:
        safe_temperatures = torch.where(temperatures == 0.0, 1.0, temperatures)
        return logits / safe_temperatures

    # TODO: Under SPMD mode, sample_from_logits has correctness issue.
    #       Re-enable the torch.compile once the issue is fixed in torchxla.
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
        apply_top_k: bool = True,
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
                scaled_logits, top_k, top_p, topk_candidates, apply_top_k
            )
        else:
            # No request sets top-k/top-p: skip the two 31-step vocabulary
            # bisections (separate graph, warmed in the precompile).
            masked_logits = scaled_logits
        u_clamped = torch.clamp(
            u, min=torch.finfo(u.dtype).tiny, max=1.0 - torch.finfo(u.dtype).eps
        )
        gumbel_noise = -torch.log(-torch.log(u_clamped))
        noisy_logits = masked_logits + gumbel_noise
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


def _spec_warmup_draft_bucket_fn(drafter, block: int, tok_bucket):
    """The draft-row key of `_spec_warmup_bucket_grid`: the target's token
    bucket of ``n * block`` by default. With TPU_SPEC_WARMUP_FULL_GRID, the
    bucket the drafter really pads ``n`` requests to (`_get_padded_len`, fine
    draft buckets included), so every draft bucket serving reaches gets a
    request count in the grid. EP-DP lockstep drafters pad to a DP-wide bucket
    instead and keep the default."""

    def default(n: int) -> int:
        return tok_bucket(n * block)

    if not envs.TPU_SPEC_WARMUP_FULL_GRID:
        return default
    get_padded_len = getattr(drafter, "_get_padded_len", None)
    lockstep = getattr(drafter, "_dp_lockstep_sharded", None)
    if get_padded_len is None or (callable(lockstep) and lockstep()):
        return default

    def real(n: int) -> int:
        try:
            return int(get_padded_len(n * block))
        except RuntimeError:
            return default(n)

    return real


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
