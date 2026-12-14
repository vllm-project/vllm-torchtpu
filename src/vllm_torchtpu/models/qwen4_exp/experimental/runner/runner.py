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
"""Qwen3.8-Flash runner: `TPUModelRunner` with the model's step changes.

Registered for the Qwen4Exp architectures through `register_model_runner`
(see `models/qwen4_exp.register()`); every other model keeps `TPUModelRunner`. The
overrides are copies of the runner methods with these changes applied, so the
served programs and their order are those of the PR code:

- #2605 one compiled program for the post-verify read-offset update
  (`_update_mamba_slot_read_offsets`, `_update_read_offsets_impl`);
- #2722 launch the draft before waiting on the previous D2H copy
  (`sample_tokens`);
- #2607 speculative seed-copy sources selected in one compiled program
  (`_collect_mamba_state_seed_copies`, `_spec_seed_copies`,
  `_precompile_mamba_rollback_helpers`, `_spec_seed_rows_impl`);
- #2609 reuse unchanged sampling-parameter uploads and the num_reqs scalar
  (`_init_speculative_decoding`, `_upload_keyed`, `_num_reqs_tensor`,
  `_build_padded_sampling_params`, `_padded_sampling_params`,
  `_update_mamba_slot_read_offsets`);
- #2650 one compiled program for the one-chunk substitution tail
  (`_assemble_async_spec_substitution`, `_precompile_spec_tail`, run right
  after `_precompile_spec_boundary_copies` as in `capture_model`);
- #2651 token padding: skip the mask upload when its rows are unchanged
  (`SkipUnchangedTokenPaddingState`, swapped in after `load_model`);
- #2723 record stage timing only with a KV connector sink
  (`SinkStageTiming`, swapped in after `__init__`).

Re-sync the copies on rebases; tests/.../runner/test_runner.py checks that
every override still names a `TPUModelRunner` method.
"""

import contextlib
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from torch_tpu._internal.stream.streams import TpuEvent
from vllm.distributed import get_pcp_group
from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
)
from vllm.forward_context import set_forward_context
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput

from vllm_torchtpu import (  # experimental-env-read: shared runner flags
    envs as shared_envs,
)
from vllm_torchtpu import stall_watchdog
from vllm_torchtpu.compilation import l6_aotskip as _l6_aot
from vllm_torchtpu.core import l6_ab as _l6_ab
from vllm_torchtpu.distributed import utils as dist_utils
from vllm_torchtpu.distributed.kv_transfer.kv_save_nan_check import (
    begin_kv_save_nan_check,
)
from vllm_torchtpu.distributed.pp_ring import PPRing
from vllm_torchtpu.gdn_pool_layout import PrefillCheckpointUnits
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4.deepseek_v4_indexer import (
    static_verify_q_len,
)
from vllm_torchtpu.layers.adapter.sample import (
    distributed_sampling as distributed_sampling_ops,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import RejectionSampler
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import CANDIDATE_BLOCK
from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadataBuilderContext,
    stage_h2d_upload,
)
from vllm_torchtpu.layers.core.sequence_layout import (
    DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR,
    SequenceLayoutKind,
    SequenceLayoutPlan,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.megakernel.core.errors import MegakernelConfigError
from vllm_torchtpu.models.qwen4_exp.experimental import envs, gdn_batched_only
from vllm_torchtpu.models.qwen4_exp.experimental.compilation.direct_dispatch import (
    tpu_compile as _tpu_compile,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs as mk_envs
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.driver import (
    MegakernelSetupError,
)
from vllm_torchtpu.models.qwen4_exp.experimental.runner import (
    async_output as async_output_types,
)
from vllm_torchtpu.models.qwen4_exp.experimental.runner import (
    candidate,
    inbuild_seed,
    ple_prefetch,
    subst,
    verify,
)
from vllm_torchtpu.models.qwen4_exp.experimental.runner import (
    steady_decode_metadata as steady_md,
)
from vllm_torchtpu.models.qwen4_exp.experimental.runner.async_output import (
    QwenAsyncTPUCopyState,
)
from vllm_torchtpu.models.qwen4_exp.experimental.runner.consumer_defer import (
    kv_consumer_defer_refusals,
)
from vllm_torchtpu.models.qwen4_exp.experimental.sample.candidate_sampling import (
    MAX_TOP_K,
    VocabShardLogits,
    candidate_width,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.runner import (
    adapt_carry as _adapt_carry,
)
from vllm_torchtpu.runner import (
    decode_carry as _decode_carry,
)
from vllm_torchtpu.runner import (
    distributed_sampling,
    glue_fold,
    greedy_top_tokens,
    hostdiet,
    kvl_inwait,
    pp_last_async_drafter,
    prompt_logprobs,
    spec_boundary_state,
    step_buckets,
)

try:
    from vllm_torchtpu.runner import gc_worker
except ImportError:
    gc_worker = None
from vllm_torchtpu.runner import l6_fskip as _l6_fskip
from vllm_torchtpu.runner import l6_prep_short as _l6_pshort
from vllm_torchtpu.runner import l6_seedspec as _l6_seedspec
from vllm_torchtpu.runner import l6_steady as _l6_steady
from vllm_torchtpu.runner import seedfix as _seedfix
from vllm_torchtpu.runner import utils as runner_utils
from vllm_torchtpu.runner.model_adapters import ModelInputSnapshot
from vllm_torchtpu.runner.stage_timing import RunnerStageTiming, _PendingTiming
from vllm_torchtpu.runner.tpu_pooling import (
    StaticPoolerChunkOutput,
    unpack_static_pool_output,
)
from vllm_torchtpu.runner.tpu_runner import (
    ExecuteModelState,
    TPUModelRunner,
    _compute_num_reqs_in_chunk,
    _get_padded_num_reqs_with_upper_limit,
    _get_padded_token_len,
    _pp_step,
    _rollback_offsets_migrate,
    _rollback_offsets_migrate_compiled,
    _rollback_offsets_seed,
    _rollback_offsets_seed_compiled,
)
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncPreResults,
    AsyncTPUCopyState,
    AsyncTPUModelRunnerOutput,
    LogprobsChunk,
    compiled_extract_draft_token_ids,
    compiled_subtract_num_rejected_tokens,
    l6_main_rows,
)
from vllm_torchtpu.runner.vllm_v1.spec_decode.ngram_proposer import NgramProposer
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.dspark import DSparkProposer
from vllm_torchtpu.spec_decode.eagle3 import _static_shape_args
from vllm_torchtpu.spec_decode.proposer_registry import build_draft_proposer
from vllm_torchtpu.spec_decode.utils import (
    DraftChunkInputs,
    fit_rows,
    handoff_seed_tokens,
)
from vllm_torchtpu.tracing.annotation import TraceAnnotation
from vllm_torchtpu.tracing.utils import (
    extract_kv_lens_for_tracing,
    extract_request_ids_for_tracing,
)
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_torchtpu.runner import chunk_processors
    from vllm_torchtpu.runner import min_tokens as min_tokens_mask
    from vllm_torchtpu.runner.speculative_decoding_manager import (
        SpecDecodeMetadata,
    )

logger = init_logger(__name__)


def _steady_arange_i32(runner: Any, n: int) -> np.ndarray:
    """Return a cached read-only ``np.arange(n, dtype=np.int32)`` slice."""
    slices = runner.__dict__.get("_arange_i32_slices")
    if slices is not None:
        cached = slices.get(n)
        if cached is not None:
            return cached
    buf = runner.__dict__.get("_arange_i32_buf")
    if buf is None or len(buf) < n:
        cap = max(n, int(getattr(runner, "max_num_tokens", n) or n))
        buf = np.arange(cap, dtype=np.int32)
        buf.setflags(write=False)
        runner._arange_i32_buf = buf
        slices = {}
        runner._arange_i32_slices = slices
    elif slices is None:
        slices = {}
        runner._arange_i32_slices = slices
    view = buf[:n]
    view.setflags(write=False)
    slices[n] = view
    return view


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
    offset 0 (their slots are the null block). Returns the offsets, one per
    batch position."""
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
    indices = torch.cat(groups, dim=0).long()
    read_offsets.index_put_((indices,), offsets.repeat(len(groups)))
    return offsets


def _use_fused_read_offset_update(
    read_offsets: torch.Tensor, next_tokens: torch.Tensor | None
) -> bool:
    """Verify chunks take `_update_read_offsets_compiled`; non-verify chunks
    (`next_tokens is None`, offsets all 0) take the eager scatter. Serving
    buffers are always on TPU; the device check only routes the CPU unit tests,
    which the tpu backend cannot trace, to the eager path."""
    return next_tokens is not None and read_offsets.device.type == "tpu"


def _spec_seed_rows_impl(
    read_offsets: torch.Tensor,
    packed: torch.Tensor,
    split: int,
    out_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Seed-copy (src, dst) pool rows for a step's speculative crossings.

    `packed` is int64 [B, 4 + window], one row per crossing: state source block,
    new-owner flag, valid flag (0 on bucket padding), destination block, then the
    pre-crossing group's checkpoint blocks. The source is the checkpoint the
    request resumes from, picked by its device-resident read offset (checkpoint 0
    for a new owner: a recycled source block can carry another request's offset).
    Each manager block fans out to `split` consecutive pool blocks, sized to
    `out_len` on the seed-copy bucket ladder; padding rows become (0, 0)
    null-block self-copies.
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
    n = src.shape[0]
    if n < out_len:
        src = torch.nn.functional.pad(src, (0, out_len - n))
        dst = torch.nn.functional.pad(dst, (0, out_len - n))
    elif n > out_len:
        src = src[:out_len]
        dst = dst[:out_len]
    return src, dst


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


_update_read_offsets_compiled = _tpu_compile(_update_read_offsets_impl)
_spec_seed_rows_compiled = _tpu_compile(_spec_seed_rows_impl)
_spec_tail_compiled = _static_shape_args(
    torch.compile(_spec_tail, backend="tpu", fullgraph=True, dynamic=False)
)


# VLLM_TPU_PREFLAT_FWD_ARGS: per-key masks are kept for steps of at most this
# many padded rows (the decode and verify buckets), at most this many keys.
PREFLAT_MAX_PADDED_TOKENS = 64
PREFLAT_MAX_MASKS = 128


@dataclass
class SkipUnchangedTokenPaddingState(TokenPaddingState):
    """`TokenPaddingState` with the served reference's mask switches:

    - VLLM_TPU_TOKEN_PADDING_REUSE (#2651): `update` skips the H2D for
      unchanged rows;
    - VLLM_TPU_PREFLAT_FWD_ARGS: decode/verify-sized steps point the mask at
      an owned device buffer built once per (valid, padded) key instead of a
      host build and a synchronous H2D.

    A state that also tracks the valid-token count (main's MoE skip policy)
    keeps the shared write, which updates both."""

    _last_key: tuple[int, int] | None = None

    def update(self, local_valid_tokens: int, local_padded_tokens: int) -> None:
        """Write this rank's token padding mask."""
        if self.local_valid_tokens is not None:
            super().update(local_valid_tokens, local_padded_tokens)
            return
        key = (local_valid_tokens, local_padded_tokens)
        if envs.VLLM_TPU_PREFLAT_FWD_ARGS and self._preflat_swap(key):
            self.held = None
            return
        if "_preflat_base" in self.__dict__:
            self._preflat_restore()
        if envs.VLLM_TPU_HOST_LEAN:
            self._last_key = key
            self.write_lean(local_valid_tokens, local_padded_tokens)
            if "_preflat_base" in self.__dict__:
                self._preflat_base_key = key
            return
        self.held = None
        if envs.VLLM_TPU_TOKEN_PADDING_REUSE:
            # The mask only ever changes here, so the same rows as the last
            # write leave it exact: skip the synchronous H2D.
            if self._last_key == key:
                return
            self._last_key = key
        host = torch.zeros(self.local_padding_mask.shape[0], dtype=torch.bool)
        host[local_valid_tokens:local_padded_tokens] = True
        # Synchronous copy since the host tensor is temporary.
        self.local_padding_mask.copy_(host)
        if "_preflat_base" in self.__dict__:
            self._preflat_base_key = key

    def update_from_device(
        self,
        local_valid_tokens: int,
        local_padded_tokens: int,
        device_mask: Callable[[], torch.Tensor],
    ) -> None:
        """update(), but the mask comes from ``device_mask()`` (a cached device
        tensor of the same shape, e.g. Eagle3Proposer._device_constant) rather
        than a host build and a synchronous H2D. Keeps the REUSE and PREFLAT
        bookkeeping update() keeps (VLLM_TPU_MTP_DRAFT_PADDING_MASK)."""
        if self.local_valid_tokens is not None:
            self.update(local_valid_tokens, local_padded_tokens)
            return
        key = (local_valid_tokens, local_padded_tokens)
        if envs.VLLM_TPU_PREFLAT_FWD_ARGS and self._preflat_swap(key):
            self.held = None
            return
        if "_preflat_base" in self.__dict__:
            self._preflat_restore()
        if envs.VLLM_TPU_HOST_LEAN:
            self._last_key = key
            self.write_lean(local_valid_tokens, local_padded_tokens)
            if "_preflat_base" in self.__dict__:
                self._preflat_base_key = key
            return
        self.held = None
        if envs.VLLM_TPU_TOKEN_PADDING_REUSE:
            if self._last_key == key:
                return
            self._last_key = key
        self.local_padding_mask.copy_(device_mask())
        if "_preflat_base" in self.__dict__:
            self._preflat_base_key = key

    def _preflat_swap(self, key: tuple[int, int]) -> bool:
        """VLLM_TPU_PREFLAT_FWD_ARGS: point the mask at an owned device buffer
        built once for `key` (same shape, dtype and values as a write of
        `key` into the original buffer) instead of rebuilding a host mask and
        copying it synchronously. No device op runs, and a forward still in
        flight keeps reading the buffer it was given (nothing is written in
        place). False for keys past the cache bound (e.g. prefill row
        counts): the caller then writes the original buffer as before."""
        valid, padded = key
        if padded > PREFLAT_MAX_PADDED_TOKENS:
            return False
        d = self.__dict__
        if "_preflat_base" not in d:
            self._preflat_base = self.local_padding_mask
            # Unknown contents: the first fallback write must not be skipped.
            self._preflat_base_key = None
            self._preflat_masks: dict = {}
        if d.get("_preflat_key") == key and self.local_padding_mask is not (
            self._preflat_base
        ):
            return True
        masks = self._preflat_masks
        entry = masks.get(key)
        if entry is None:
            base = self._preflat_base
            host = torch.zeros(base.shape[0], dtype=torch.bool)
            host[valid:padded] = True
            # The cache keeps `host` alive, so the non-blocking upload never
            # reads freed memory, and nothing ever writes either tensor.
            _l6_fskip.S.n += 1
            entry = (host.to(base.device, non_blocking=True), host)
            if len(masks) >= PREFLAT_MAX_MASKS:
                masks.pop(next(iter(masks)))
            masks[key] = entry
        self.local_padding_mask = entry[0]
        self._preflat_key = key
        return True

    def _preflat_restore(self) -> None:
        """Back to the original buffer for a write past the cache bound (or
        the flag turned off). The REUSE skip may only trust the key that
        buffer itself last held."""
        if self.local_padding_mask is not self._preflat_base:
            self.local_padding_mask = self._preflat_base
            self._preflat_key = None
            self._last_key = self._preflat_base_key


class SinkStageTiming(RunnerStageTiming):
    """`RunnerStageTiming` that records only when a KV connector can report
    the samples (#2723)."""

    def __init__(self, rank: int):
        super().__init__(rank)
        # Whether a KV connector exists to report samples through.
        self._sink = False

    def _has_sink(self) -> bool:
        """Samples only reach the metrics through a KV connector's stats
        (`TPUModelRunner.get_finished_kv_transfers`); without one they are
        discarded every step, so skip recording them -- each device timing
        costs two TpuEvent records on the serving thread."""
        if not self._sink:
            # Re-checked until true: warmup can run before the connector exists.
            self._sink = has_kv_transfer_group()
        return self._sink

    @contextlib.contextmanager
    def host_stage(self, stage: str) -> Iterator[None]:
        if not self._has_sink():
            yield
            return
        cpu_start = time.perf_counter()
        yield
        self._cpu_samples.append((self._rank, stage, time.perf_counter() - cpu_start))

    @contextlib.contextmanager
    def stage(self, stage: str) -> Iterator[None]:
        if not self._has_sink():
            yield
            return
        if len(self._pending) >= self.MAX_IN_FLIGHT_DEVICE_TIMINGS:
            with self.host_stage(stage):
                yield
            return

        start = TpuEvent(enable_timing=True)
        end = TpuEvent(enable_timing=True)
        start.record()
        pending = _PendingTiming(stage, start, end)
        self._pending.append(pending)
        cpu_start = time.perf_counter()
        # Close the timing even when the stage body raises. An active outer
        # context can remain at the queue head while a nested context drains.
        try:
            yield
        finally:
            cpu_elapsed = time.perf_counter() - cpu_start
            end.record()
            pending.end_recorded = True
            self._cpu_samples.append((self._rank, stage, cpu_elapsed))


def _serving_num_threads() -> int:
    """Torch intra-op thread count serving runs at: what vLLM's
    `set_torch_threads_for_runtime` (called from compile_or_warm_up_model)
    leaves, i.e. 1 unless OMP_NUM_THREADS was set outside vLLM."""
    try:
        from vllm.utils.torch_utils import OMP_NUM_THREADS_SET_BY_VLLM
    except ImportError:
        OMP_NUM_THREADS_SET_BY_VLLM = "VLLM_OMP_NUM_THREADS_SET_BY_VLLM"
    omp = os.environ.get("OMP_NUM_THREADS")  # experimental-env-read: vLLM threads
    by_vllm = os.environ.get(OMP_NUM_THREADS_SET_BY_VLLM)  # experimental-env-read: same
    if omp is not None and by_vllm != "1":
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
    """VLLM_TPU_SAMPLING_COPIES_WHOLE: `copy_slice` (used by
    InputBatch._make_sampling_metadata) copying the whole 1-D device buffer.

    The shared helper writes `to_tensor[:length]`, a slice write that TorchTPU
    runs as an eager copy__as_strided_inverse program per `length` (the live
    request count), so each new batch size compiled one mid-serve. The whole
    buffer is one shape. The returned `[:length]` view holds the same values;
    only slots past `length`, which no reader indexes, change."""
    if (
        to_tensor.dim() != 1
        or from_tensor.shape != to_tensor.shape
        or from_tensor.dtype != to_tensor.dtype
    ):
        _l6_fskip.S.n += 1
        return to_tensor[:length].copy_(from_tensor[:length], non_blocking=True)
    _l6_fskip.S.n += 1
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
    """Point the runner's InputBatch at `_copy_slice_whole` (process-global,
    installed by Qwen38Runner only with VLLM_TPU_SAMPLING_COPIES_WHOLE).
    Returns False if the InputBatch no longer imports copy_slice."""
    from vllm_torchtpu.runner.vllm_v1.worker import gpu_input_batch

    if not hasattr(gpu_input_batch, "copy_slice"):
        return False
    gpu_input_batch.copy_slice = _copy_slice_whole
    return True


@dataclass(frozen=True, kw_only=True)
class SubstitutionInputSnapshot(ModelInputSnapshot):
    """`ModelInputSnapshot` with the runner's steady-decode substitution
    (VLLM_TPU_SUBST_IN_STEP_INPUTS): (next_tokens source, logits indices,
    target logits indices) for the adapter's input program to substitute
    and gather the verified drafts from, or None."""

    substitution: tuple | None = None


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


def kv_early_poll_refusals(transfer_config: Any, connector: Any) -> list[str]:
    """Why QWEN4_EXP_PD_EARLY_POLL cannot run with this KV connector (empty:
    it can). The early poll gives up the drafter-first order a save needs: a
    KV producer publishes and fences the drafter's KV writes, and an
    offloading connector records its save fence in get_finished. A Raiden PD
    consumer has neither (its wait_for_save is TPUConnector's no-op)."""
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
            "only with a Raiden PD consumer connector, not " + type(connector).__name__
        )
    elif type(connector).wait_for_save is not TPUConnector.wait_for_save:
        why.append(type(connector).__name__ + " has a save path (wait_for_save)")
    return why


class Qwen38Runner(TPUModelRunner):
    """`TPUModelRunner` with the Qwen3.8-Flash step changes (module docstring)."""

    def __init__(self, *args, **kwargs):
        # The adapter, draft proposer and compile cache key this model needs
        # are selected inside TPUModelRunner.__init__.
        from vllm_torchtpu.models.qwen4_exp.experimental import hooks

        hooks.register_runtime()
        # VLLM_TPU_INBUILD (runner/inbuild_seed.py): a no-op unless the switch is
        # on; refuses a collector whose source differs from the one it transcribes.
        inbuild_seed.install()
        super().__init__(*args, **kwargs)
        # #2723: stage timings are recorded only with a KV connector sink.
        self._stage_timing = SinkStageTiming(int(self._stage_timing._rank))
        # VLLM_TPU_STEADY_DECODE_METADATA: the previous chunk's reusable
        # batch-shape products (runner/steady_decode_metadata.py).
        self._steady_decode_cache = steady_md.SteadyDecodeMetadataCache()
        # VLLM_TPU_PLE_HOST_PREFETCH: the first stage's host PLE prefetch,
        # looked up at the first step (layers register at model load); False
        # until then.
        self._ple_prefetch: ple_prefetch.PLEHostPrefetch | None | bool = False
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
        # VLLM_TPU_CANDIDATE_SAMPLING: the LM head whose vocab shards feed
        # the candidate verify program and this rank's [start, end) shard
        # bounds (int32, device); None keeps the gathered-logits path.
        self._candidate_head: torch.nn.Module | None = None
        self._candidate_bounds: torch.Tensor | None = None
        # VLLM_TPU_SUBST_EXTRACT_FUSED / VLLM_TPU_SUBST_IN_STEP_INPUTS
        # (execute_model and `_apply_async_token_substitution`).
        self._subst_extract_out: torch.Tensor | None = None
        self._pending_substitution: tuple | None = None
        # VLLM_TPU_CANDIDATE_VERIFY_SEED: the drafter chunk of the verify
        # chunk being sampled (sample_tokens).
        self._verify_seed_chunk = None
        # VLLM_TPU_MEGAKERNEL / VLLM_TPU_W0: the Qwen3.8 megakernel driver.
        self._megakernel: Any = None
        self._w0_e_step = False
        # The W0 step's (token bucket, request pad): the full bucket, or a W0
        # 32-slot program's 128 rows and 32 requests (``W0.decide``).
        self._w0_e_bucket: tuple[int, int] = (
            int(self.max_num_tokens),
            int(self.max_num_reqs),
        )
        self._w0_decides = False
        self._w0_reports = False
        # Set once capture_model has warmed every program (see there).
        self.warmup_done = False

    def get_finished_kv_transfers(self, scheduler_output):
        early = self.__dict__.pop("_kv_early_poll_result", None)
        if early is not None:
            # QWEN4_EXP_PD_EARLY_POLL: this step's poll already ran before the
            # previous-results wait (_early_poll_kv_connector); hand its result
            # to the stock call site after the drafter.
            return early
        return super().get_finished_kv_transfers(scheduler_output)

    def _kv_early_poll(self) -> bool:
        """QWEN4_EXP_PD_EARLY_POLL engaged on this runner (decided once, at
        the first step that asks with a KV connector present; identical across
        ranks)."""
        on = self.__dict__.get("_kv_early_poll_on")
        if on is None:
            if not has_kv_transfer_group():
                # vLLM's memory-profiling dummy run reaches sample_tokens
                # before initialize_from_config creates the KV connector:
                # decide at the first step that has one.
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
            "q38 EARLY_POLL engaged=1 connector=%s "
            "(KV poll before the previous-results wait)",
            type(get_kv_transfer_group()).__name__,
        )
        return True

    def _prev_copy_landed(self) -> bool:
        """Whether the previous step's sampled-token copy has completed (no
        copy pending counts as landed)."""
        prev = self._pre_async_results
        state = getattr(prev, "copy_state", None) if prev is not None else None
        if state is None or state.completed:
            return True
        return not kvl_inwait.event_pending(state.copy_ready_event)

    def _early_poll_kv_connector(self, scheduler_output) -> None:
        """QWEN4_EXP_PD_EARLY_POLL: run sample_tokens' save and poll right
        after the step's deferred submit and before the previous-results wait.
        The stock call site after the drafter receives this result from
        get_finished_kv_transfers and builds the step's output as before."""
        self.maybe_wait_for_kv_save()
        self.__dict__.pop("_kv_early_poll_result", None)
        self._kv_early_poll_result = self.get_finished_kv_transfers(scheduler_output)

    def _on_dynamo_reset(self) -> None:
        # VLLM_TPU_DIRECT_DISPATCH: the direct calls call graphs the reset
        # dropped (the served reference resets them with torch._dynamo).
        from vllm_torchtpu.runner import direct_dispatch as shared_direct_dispatch

        from ..compilation import direct_dispatch

        direct_dispatch.reset()
        shared_direct_dispatch.reset()

    def load_model(self) -> None:
        super().load_model()
        if (
            envs.VLLM_TPU_CANDIDATE_SAMPLING
            and self._pp_is_last
            and not self.is_pooling_model
        ):
            self._init_candidate_sampling()
        # VLLM_TPU_MEGAKERNEL: the Qwen3.8 megakernel driver, or None (the
        # runtime and its driver are imported only when the megakernel is
        # requested).
        from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import (
            runtime as megakernel_runtime,
        )

        self._megakernel = megakernel_runtime.maybe_create(self)
        if (
            self._megakernel is None
            and shared_envs.VLLM_TPU_W0  # experimental-env-read: opt-in W0 mode
        ):
            from vllm_torchtpu.runner import w0_step

            self._megakernel = w0_step.maybe_create(self)
        self._w0_decides = bool(getattr(self._megakernel, "decides_steps", False))
        self._w0_reports = bool(getattr(self._megakernel, "reports", False))
        # #2651: the padding mask skips its upload when its rows are unchanged
        # (same mask tensor, so whatever captured it still reads it).
        # VLLM_TPU_TOKEN_PADDING_REUSE in the served reference.
        state = self._token_padding_state
        if state is not None and (
            envs.VLLM_TPU_TOKEN_PADDING_REUSE
            or envs.VLLM_TPU_PREFLAT_FWD_ARGS
            or envs.VLLM_TPU_MTP_DRAFT_PADDING_MASK
            or envs.VLLM_TPU_HOST_LEAN
        ):
            self._token_padding_state = SkipUnchangedTokenPaddingState(
                local_padding_mask=state.local_padding_mask,
                local_valid_tokens=state.local_valid_tokens,
            )
            token_padding.set_padding_state(self._token_padding_state)

    def capture_model(self) -> None:
        # The megakernel binds to the KV pools and compiles its programs
        # before the stock precompile, once the token buckets are final (the
        # pipeline-chunk buckets are added first; the call is idempotent).
        self._add_pipeline_chunk_buckets()
        megakernel = getattr(self, "_megakernel", None)
        if megakernel is not None:
            megakernel.bind_and_warmup(self)
        super().capture_model()
        # Warmup (dummy runs, spec-decode warmup requests) is over: steps from
        # here on serve real requests (read by the megakernel's check modes
        # and self-checks; the served reference's worker set it right after
        # capture_model).
        self.warmup_done = True

    def _warmup_spec_decode(self) -> None:
        super()._warmup_spec_decode()
        if getattr(self, "_w0_decides", False) and self._megakernel is not None:
            self._megakernel.warmup(self)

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
        return super().forward_model(
            input_ids,
            positions,
            inputs_embeds=inputs_embeds,
            intermediate_tensors=intermediate_tensors,
            model_kwargs=model_kwargs,
        )

    def _spec_warmup_failure_is_fatal(self, exc: Exception) -> bool:
        # A requested MK program failed (compile or run): fatal unless
        # VLLM_TPU_MK_ALLOW_FALLBACK=1. "Continuing" served a dead draft
        # (all requests failed after the warmup swallowed it).
        return isinstance(
            exc, (MegakernelSetupError, MegakernelConfigError)
        ) and not bool(mk_envs.VLLM_TPU_MK_ALLOW_FALLBACK)

    def _init_prefill_checkpoint_units(self, kv_cache_config: "KVCacheConfig") -> None:
        """VLLM_TPU_MAMBA_TAIL_FOLD: the pooled Mamba specs request the internal
        prefill checkpoint (`mamba_tail_fold.with_prefill_checkpoint`) also
        where the shared gate (`prefill_checkpoint_enabled`) keeps it off, e.g.
        with a fold unit finer than the Mamba block; the engine core then
        reserves the checkpoint blocks, so place the checkpoints with its units
        (the shared method's body past that gate)."""
        super()._init_prefill_checkpoint_units(kv_cache_config)
        if self._prefill_ckpt_units is not None or not envs.VLLM_TPU_MAMBA_TAIL_FOLD:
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

    def _precompile_spec_boundary_copies(self) -> None:
        super()._precompile_spec_boundary_copies()
        # As in the served reference's capture_model: the whole sampling-buffer
        # copies, then the one-chunk spec tail (#2650,
        # VLLM_TPU_SPEC_TAIL_COMPILED), right after the boundary copies.
        self._precompile_sampling_copies()
        if envs.VLLM_TPU_SPEC_TAIL_COMPILED:
            self._precompile_spec_tail()

    @contextlib.contextmanager
    def _precompile_timed(self, name: str):
        with super()._precompile_timed(name), _serving_torch_threads():
            yield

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
        with self._precompile_timed("whole sampling-buffer copies"):
            for dev, cpu in pairs:
                synchronize_tensors(_copy_slice_whole(cpu, dev, dev.shape[0]))

    def _init_speculative_decoding(self) -> None:
        self.drafter = None
        self.rejection_sampler = None
        if hasattr(self, "_init_vps_state"):
            self._init_vps_state()
        # Full speculative verify windows (1 + K tokens) lead the verify
        # segment and their count goes into request_distribution[1]
        # (_reorder_batch_for_rpa, _build_attention_metadata). The length
        # comes from the one helper the DSv4 attention and indexer ops use
        # too, since only ops that implement the static query-length pass may
        # see rows in that segment; see static_verify_q_len for why.
        self._static_verify_q_len: int | None = static_verify_q_len(self.vllm_config)
        self._num_static_verify_reqs = 0
        self._num_reqs_device: dict[int, torch.Tensor] = {}
        # VLLM_TPU_VERIFY_FUSED_READ_OFFSETS: the chunk's mamba slot groups and
        # request count for the fused verify, whether it already scattered the
        # read offsets, and the offsets it scattered.
        self._fused_read_offsets: tuple = (None, 0)
        self._fused_read_offsets_applied = False
        self._fused_row_offsets: torch.Tensor | None = None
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
                # The MTP draft architecture builds this directory's proposer
                # copy (registered by hooks.register_runtime).
                self.drafter = build_draft_proposer(self, self.vllm_config)
            else:
                raise NotImplementedError(
                    "Unsupported speculative decoding method: "
                    f"{self.speculative_config.method}"
                )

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
        if _use_fused_read_offset_update(self.mamba_slot_read_offsets, next_tokens):
            assert next_tokens is not None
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
        """A cached 0-d int64 device tensor holding `num_reqs` (read-only), so
        the per-step read-offset update does not upload a fresh scalar."""
        # Lazily created: runners built without __init__ (tests, partial
        # construction) have no cache yet.
        cache = self.__dict__.setdefault("_num_reqs_device", {})
        t = cache.get(num_reqs)
        if t is None:
            t = torch.tensor(num_reqs, dtype=torch.int64, device=self.device)
            cache[num_reqs] = t
        return t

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
        if non_blocking:
            _l6_fskip.S.n += 1
        dev = host.to(self.device, non_blocking=non_blocking)
        self._h2d_reuse[slot] = (key, dev, host)
        return dev

    def _build_padded_sampling_params(
        self,
        cur_start_idx: int,
        cur_end_idx: int,
        logits: torch.Tensor,
        *,
        temp_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._padded_sampling_params(
            cur_start_idx,
            cur_end_idx,
            logits.shape[0],
            temp_dtype or logits.dtype,
            logits.device,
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
        # Candidate verify passes pad_top_k: padding rows keep that top_k so
        # every row has a top-k cutoff.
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
            out = self._padded_sampling_params_uncached(
                cur_start_idx, cur_end_idx, padded_num_reqs, dtype, device, pad_top_k
            )
            if len(memo) > 16:
                memo.clear()
            memo[slot] = (values, out)
            return out
        return self._padded_sampling_params_uncached(
            cur_start_idx, cur_end_idx, padded_num_reqs, dtype, device, pad_top_k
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

        if device == self.device and envs.VLLM_TPU_SAMPLING_PARAMS_REUSE:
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
                    "sampling_top_k"
                    if not pad_top_k
                    else f"sampling_top_k_p{pad_top_k}",
                    top_k_cpu.unsqueeze(1),
                    non_blocking=False,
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

    def _sampler_topk_candidates(
        self,
        cur_start_idx: int,
        cur_end_idx: int,
        grammar_output: object | None,
    ) -> int:
        """VLLM_TPU_SAMPLING_PARAMS_MEMO: the shared rule on the numpy view of
        the requests' top-k, memoized on its bytes."""
        num_blocks = self._topk_candidate_blocks()
        if (
            not envs.VLLM_TPU_SAMPLING_PARAMS_MEMO
            or num_blocks == 0
            or grammar_output is not None
        ):
            return super()._sampler_topk_candidates(
                cur_start_idx, cur_end_idx, grammar_output
            )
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

    def _precompile_compute_selected_logits(self) -> None:
        hsize = self.model_config.get_hidden_size()
        # VLLM_TPU_WARM_SPEC_LOGITS_LENGTHS: serving calls this under
        # execute_model's no_grad, and dynamo guards on grad mode: warmed
        # outside it, every entry missed and each bucket recompiled on its
        # first served step.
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
        if inbuild_seed.ENABLED and inbuild_seed.stage(self, crossings):
            # VLLM_TPU_INBUILD: the same plan built from arrays, staged with the
            # same uploads and programs (speculative checkpoint path only).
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
        log_gids = getattr(self, "_mamba_window_log_gids", ())

        # Keyed by the set of raw buffers a group lives on; groups sharing
        # the same buffers are seeded by one program.
        per_raw: dict[
            tuple[int, ...], tuple[list[torch.Tensor], list[int], list[int]]
        ] = {}
        # Speculative crossings of every group on the same buffers, as
        # `_spec_seed_rows_impl` rows: one upload and one program per buffer
        # set.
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

    def _spec_seed_copies(
        self, rows: list[list[int]], window: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Seed-copy (src, dst) for speculative crossings, one program.

        `mamba_slot_read_offsets` is device-resident and indexed by block
        id, so which of the window's blocks holds the last accepted token's
        state is only known on device — the choice is a gather there rather
        than a CPU lookup (`_spec_seed_rows_impl`). Rows pad up to
        `ceil(out_len / split)` before the upload so `(in_len, out_len)` sits
        1-to-1 on the seed-copy bucket ladder.
        """
        offsets = self.mamba_slot_read_offsets
        assert offsets is not None
        split = self._pool_block_split
        out_len = self._bucket_len(len(rows) * split)
        in_len = (out_len + split - 1) // split
        pad = [0, 1, 0, 0] + [0] * window
        rows = rows + [pad] * (in_len - len(rows))
        packed = stage_h2d_upload(self, torch.tensor(rows, dtype=torch.long))
        fn = (
            _spec_seed_rows_compiled
            if packed.device.type == "tpu"
            else _spec_seed_rows_impl
        )
        return fn(offsets, packed, split, out_len)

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
            base_limit = self._bucket_len(num_groups * self.max_num_reqs)
            steady = bool(envs.VLLM_TPU_C128_STEADY_STEP)
            limit = max(128, base_limit) if steady else base_limit
            raw_sets: list[list[torch.Tensor]] = []
            if steady:
                raw_sets = [
                    list(raws)
                    for _, raws in getattr(self, "_mamba_copy_plan", ())
                    if raws
                ]
                if not raw_sets and getattr(self, "kv_cache_raw_tensors", None):
                    raw_sets = [list(self.kv_cache_raw_tensors)]
            n = 8
            while n <= limit:
                src = torch.zeros(n, dtype=torch.long).to(offsets.device)
                dst = torch.zeros(n, dtype=torch.long).to(offsets.device)
                _rollback_offsets_seed_compiled(offsets, dst)
                _rollback_offsets_migrate_compiled(offsets, src, dst)
                if steady:
                    synchronize_tensors(offsets)
                n *= 4
            window = getattr(self, "_mamba_ckpt_window", 1)
            if window > 1:
                split = self._pool_block_split
                spec_limit = self._bucket_len(num_groups * self.max_num_reqs * split)
                out_len = 8
                while out_len <= spec_limit:
                    in_len = (out_len + split - 1) // split
                    packed = torch.zeros((in_len, 4 + window), dtype=torch.long).to(
                        offsets.device
                    )
                    res = _spec_seed_rows_compiled(offsets, packed, split, out_len)
                    if steady:
                        synchronize_tensors(list(res))
                        if raw_sets:
                            dst0 = torch.zeros(out_len, dtype=torch.long).to(
                                offsets.device
                            )
                            _rollback_offsets_seed_compiled(offsets, dst0)
                            seed_src, seed_dst = _spec_seed_rows_compiled(
                                offsets, packed, split, out_len
                            )
                            for raws in raw_sets:
                                self._copy_mamba_state_blocks(
                                    raws, seed_src, seed_dst
                                )
                                synchronize_tensors(raws)
                            synchronize_tensors(offsets)
                    out_len *= 4

    def _assemble_async_spec_substitution(self, drafts, next_tokens_per_chunk, state):
        """Async-spec substitution assembler.

        From the already-proposed on-device ``drafts`` (the unified eagle3
        propose call in ``sample_tokens``), builds the per-request
        ``[bonus, draft_1..K]`` substitution source and the stride-``1+K``
        ``next_token_indices``, and computes the per-request rejected count.
        Returns ``(next_tokens_tpu_chunks, next_token_indices,
        spec_decode_num_rejected_tokens, num_draft_per_req)``.
        Without VLLM_TPU_SPEC_TAIL_COMPILED the shared assembler runs.
        """
        if not envs.VLLM_TPU_SPEC_TAIL_COMPILED:
            return super()._assemble_async_spec_substitution(
                drafts, next_tokens_per_chunk, state
            )
        from vllm_torchtpu.runner.tpu_runner_async_output import (
            assemble_spec_next_tokens,
            compute_num_rejected,
        )

        use_glue = shared_envs.VLLM_TPU_GLUE_FOLD  # experimental-env-read: glue fold
        if use_glue:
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
        md0 = (
            state.spec_decode_metadata_list[0]
            if len(next_tokens_per_chunk) == 1
            else None
        )
        if (
            md0 is not None
            and hasattr(self, "max_num_reqs")
            and self.speculative_config is not None
        ):
            # Steady decode (one chunk, drafts verified): build the source and
            # rejected count in one program, with the source already padded to
            # the bound `sample_tokens` would pad it to.
            nt_chunk = next_tokens_per_chunk[0]
            num_reqs = state.num_reqs_list[0]
            spec_tail_fn = (
                _spec_tail_compiled if nt_chunk.device.type == "tpu" else _spec_tail
            )
            src, num_rejected = spec_tail_fn(
                nt_chunk,
                drafts_per_chunk[0],
                md0.draft_lengths,
                nt_chunk.shape[0] if bucketed else num_reqs,
                None if bucketed else num_reqs,
                self.max_num_reqs
                * (1 + self.speculative_config.num_speculative_tokens),
            )
            if draft_asm is not None:
                draft_asm.check_tail(src, num_rejected)
            if use_glue:
                glue_fold.glue_park_rejected(
                    self, num_rejected, (nt_chunk, md0.draft_lengths)
                )
            return (
                [src],
                {r: r for r in range(num_reqs)},
                num_rejected,
                {r: int(md0.draft_lengths_cpu[r]) for r in range(num_reqs)},
            )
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
            torch.cat(num_rejected_chunks) if num_rejected_chunks else None
        )
        if (
            use_glue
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

    def _precompile_spec_tail(self) -> None:
        """Compile the one-chunk spec tail for every live request count
        (exact-count drafts or the sampler's padded rows), so serving never
        compiles it."""
        if not (
            self.device.type == "tpu"
            and self.speculative_config
            and self.scheduler_config.async_scheduling
        ):
            return
        k = self.speculative_config.num_speculative_tokens
        bound = self.max_num_reqs * (1 + k)
        bucketed = getattr(getattr(self, "drafter", None), "bucketed_drafts", False)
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

    def _sample_spec_verify_chunk(
        self,
        logits: torch.Tensor,
        md: "SpecDecodeMetadata",
        grammar_output: "GrammarOutput | None",
        scheduler_output: "SchedulerOutput",
        cur_start_idx: int,
        cur_end_idx: int,
        all_greedy: bool,
        sampling_generator: torch.Generator | None,
        top_tokens: bool = False,
        min_toks: "min_tokens_mask.MinTokensState | None" = None,
        processors: "Sequence[chunk_processors.SpecChunkProcessor]" = (),
        candidates: bool = False,
        vps: bool = False,
        vps_fallback: int = 0,
    ) -> torch.Tensor:
        """VLLM_TPU_VERIFY_FUSED: a non-greedy chunk without a grammar verifies
        in one program (`_sample_spec_verify_fused`), as in the served
        reference. Chunks with min_tokens rows or chunk processors (absent
        from the reference) and every other chunk take the shared path.
        VLLM_TPU_CANDIDATE_SAMPLING: a chunk whose logits stayed vocab-shard
        local verifies from per-shard candidates."""
        if isinstance(logits, VocabShardLogits):
            assert md.draft_token_ids is not None
            return self._sample_spec_verify_candidate_chunk(
                logits,
                md,
                scheduler_output,
                cur_start_idx,
                cur_end_idx,
                sampling_generator,
            )
        if (
            envs.VLLM_TPU_VERIFY_FUSED
            and not top_tokens
            and not candidates
            and not vps
            and not all_greedy
            and grammar_output is None
            and logits.device.type == "tpu"
            and not processors
            and not (
                min_toks and any(cur_start_idx <= i < cur_end_idx for i in min_toks)
            )
        ):
            assert md.draft_token_ids is not None
            return self._sample_spec_verify_fused(
                logits, md, cur_start_idx, cur_end_idx, sampling_generator
            )
        return super()._sample_spec_verify_chunk(
            logits,
            md,
            grammar_output,
            scheduler_output,
            cur_start_idx,
            cur_end_idx,
            all_greedy,
            sampling_generator,
            top_tokens,
            min_toks,
            processors,
            candidates=candidates,
            vps=vps,
            vps_fallback=vps_fallback,
        )

    def _sample_spec_verify_fused(
        self,
        logits: torch.Tensor,
        md: "SpecDecodeMetadata",
        cur_start_idx: int,
        cur_end_idx: int,
        sampling_generator: torch.Generator | None,
    ) -> torch.Tensor:
        """`_sample_spec_verify_chunk`'s non-greedy branch as one program
        (`verify._verify_fused_impl`). The three uniform draws stay eager, with
        the shapes, dtype and order of the separate path, so the random stream
        and the selected tokens are the same (one flat draw split in the
        program with VLLM_TPU_VERIFY_ONE_DRAW). With
        VLLM_TPU_VERIFY_FUSED_READ_OFFSETS the program also returns the
        per-row read offsets, scattered here instead of by
        `_update_mamba_slot_read_offsets`."""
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
        flat_u = None
        if envs.VLLM_TPU_VERIFY_ONE_DRAW:
            # One flat draw in the separate draws' order, split inside the
            # program (`_verify_fused_one_draw_impl`).
            accept_shape = tuple(md.draft_token_ids.shape)
            recover_rows = md.target_logits_indices.shape[0]
            flat_u = torch.rand(
                (
                    verify._verify_uniforms_count(
                        padded_num_reqs, vocab, accept_shape, recover_rows
                    ),
                ),
                dtype=torch.float32,
                device=logits.device,
                generator=sampling_generator,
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
            uniforms: tuple[torch.Tensor, ...] = (flat_u,)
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
            uniforms = (bonus_u, accept_u, recover_u)
        args = (
            logits,
            md.bonus_logits_indices,
            md.target_logits_indices,
            temps,
            top_k,
            top_p,
            *uniforms,
            md.draft_token_ids,
            md.draft_lengths,
            md.segment_ids,
            md.group_indices,
            self.rejection_sampler.synthetic_conditional_rates,
            self.speculative_config.num_speculative_tokens,
            self.rejection_sampler.synthetic_mode,
            topk_candidates,
            verify.sampler_candidates_only(topk_candidates),
        )
        fn = (
            verify._verify_fused_one_draw_compiled
            if flat_u is not None
            else verify._verify_fused_compiled
        )
        ro_groups, ro_num_reqs = self._fused_read_offsets
        fold_ro = (
            envs.VLLM_TPU_VERIFY_FUSED_READ_OFFSETS
            and self.mamba_slot_read_offsets is not None
            and bool(ro_groups)
            and envs.VLLM_TPU_FUSED_READ_OFFSET_UPDATE
            and self.mamba_slot_read_offsets.device.type == "tpu"
        )
        if not fold_ro:
            return fn(*args)
        out, row_offsets = fn(*args, self._num_reqs_tensor(ro_num_reqs))
        # Pad/truncate to the slot groups' width and scatter eagerly, instead
        # of a compiled program that mutates the slot buffer (and its aot
        # mutation epilogue). Padded rows' slots are the null block.
        groups = verify._flat_mamba_groups(list(ro_groups))
        width = groups[0].shape[0]
        rows = row_offsets.shape[0]
        vals = (
            row_offsets[:width]
            if rows >= width
            else torch.nn.functional.pad(row_offsets, (0, width - rows))
        ).to(self.mamba_slot_read_offsets.dtype)
        self._fused_row_offsets = vals
        if len(groups) > 1:
            idx = torch.cat(groups, dim=0).long()
            vals = vals.repeat(len(groups))
        else:
            idx = groups[0].long()
        self.mamba_slot_read_offsets.index_put_((idx,), vals)
        self._fused_read_offsets_applied = True
        return out

    def _precompile_rejection_sampler(self) -> None:
        """The shared verify warmup, then the fused verify program
        (VLLM_TPU_VERIFY_FUSED) at every (padded_logits_length,
        padded_num_reqs) bucket the shared sweep warms."""
        super()._precompile_rejection_sampler()
        if not self._is_async_drafter or not (
            envs.VLLM_TPU_VERIFY_FUSED or self._candidate_bounds is not None
        ):
            return
        assert self.speculative_config is not None
        k = self.speculative_config.num_speculative_tokens
        max_logits_len = _get_padded_token_len(
            self.num_tokens_paddings,
            min(self.max_num_reqs * (k + 1), self.num_tokens_paddings[-1]),
        )
        with self._precompile_timed("verify_fused"):
            for num_tokens in self.num_tokens_paddings:
                if num_tokens > max_logits_len:
                    break
                # dtypes mirror get_spec_decode_metadata.
                dummy_logits = torch.zeros(
                    (num_tokens, self.vocab_size), dtype=self._hidden_states_dtype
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
                warm_accept_u = torch.zeros(num_tokens, dtype=torch.float32).to(
                    self.device
                )
                warm_recover_u = torch.zeros(
                    (num_tokens, self.vocab_size), dtype=torch.float32
                ).to(self.device)
                for num_reqs in self.num_reqs_paddings:
                    if not self._spec_verify_bucket_reachable(num_tokens, num_reqs):
                        continue
                    if envs.VLLM_TPU_VERIFY_FUSED:
                        self._precompile_verify_fused(
                            dummy_logits,
                            torch.zeros(num_reqs, dtype=torch.int32).to(self.device),
                            target_logits_indices,
                            draft_token_ids,
                            torch.zeros(num_reqs, dtype=torch.int32).to(self.device),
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
                            torch.zeros(num_reqs, dtype=torch.int32).to(self.device),
                            target_logits_indices,
                            torch.zeros(num_reqs, dtype=torch.int32).to(self.device),
                            segment_ids,
                            group_indices,
                        )
                    if num_reqs >= min(num_tokens, self.max_num_reqs):
                        break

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
        """The fused verify program at one (padded_logits_length,
        padded_num_reqs) bucket, with and without top-k candidates, at the
        dtypes `_sample_spec_verify_fused` passes."""
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        num_reqs = bonus_logits_indices.shape[0]
        temps = torch.ones((num_reqs, 1), dtype=dummy_logits.dtype).to(self.device)
        top_k = torch.zeros((num_reqs, 1), dtype=torch.int32).to(self.device)
        top_p = torch.ones((num_reqs, 1), dtype=torch.float32).to(self.device)
        candidates = [0]
        if blocks := self._topk_candidate_blocks():
            candidates.append(blocks)
        # With the read-offset fold on, only the num_reqs variant runs.
        fold_ro = bool(
            envs.VLLM_TPU_VERIFY_FUSED_READ_OFFSETS
            and self.mamba_slot_read_offsets is not None
        )
        if envs.VLLM_TPU_VERIFY_ONE_DRAW:
            fn = verify._verify_fused_one_draw_compiled
            uniforms: tuple[torch.Tensor, ...] = (
                torch.zeros(
                    verify._verify_uniforms_count(
                        num_reqs,
                        dummy_logits.shape[-1],
                        tuple(draft_token_ids.shape),
                        target_logits_indices.shape[0],
                    ),
                    dtype=torch.float32,
                ).to(self.device),
            )
        else:
            fn = verify._verify_fused_compiled
            bonus_u = torch.zeros((num_reqs, self.vocab_size), dtype=torch.float32).to(
                self.device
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
                verify.sampler_candidates_only(topk_candidates),
            )
            if fold_ro:
                synchronize_tensors(fn(*args, self._num_reqs_tensor(1)))
            else:
                synchronize_tensors(fn(*args))

    # --- VLLM_TPU_CANDIDATE_SAMPLING (the served reference's port of PR
    # #2821 049bb029b; programs in runner/candidate.py) ---------------------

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
        # The numpy views of the host sampling arrays: a few us per step
        # where the CPU tensor ops cost tens.
        temps = self.input_batch.temperature_cpu[:n]
        top_k = self.input_batch.top_k_cpu[:n]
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

    @_tpu_compile
    def compute_selected_local_logits(
        self, hidden_states: torch.Tensor, indices_do_sample: torch.Tensor
    ) -> torch.Tensor:
        if self._candidate_head is None:
            return super().compute_selected_local_logits(
                hidden_states, indices_do_sample
            )
        selected = torch.index_select(hidden_states, 0, indices_do_sample)
        return self._local_logits(selected)

    def _sample_spec_verify_vocab_shard_candidates(
        self,
        local_logits: torch.Tensor | None,
        md: "SpecDecodeMetadata",
        cur_start_idx: int,
        cur_end_idx: int,
        sampling_generator: torch.Generator | None,
        read_offsets: tuple | None = None,
        hidden_rows: tuple[torch.Tensor, torch.Tensor] | None = None,
        seed_args: tuple | None = None,
    ) -> torch.Tensor | tuple:
        """`_sample_spec_verify_chunk` for a non-greedy step from this rank's
        logits shard: the same distributions, drawn over per-shard top-64
        candidates (kernels/candidate_sampling.py); the draws differ from the
        gathered-logits path. With `read_offsets` (see
        `_candidate_read_offsets`) the program also scatters the chunk's
        mamba read offsets and returns them after the tokens; with
        `hidden_rows` = (hidden states, logits indices) in place of
        `local_logits` it also projects the logits
        (VLLM_TPU_CANDIDATE_VERIFY_LOGITS); with `seed_args` (the drafter's
        `verify_seed_args`) it also returns the fused async seed's outputs
        (VLLM_TPU_CANDIDATE_VERIFY_SEED)."""
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        assert self._candidate_bounds is not None
        head = self._candidate_head
        assert head is not None
        assert md.draft_token_ids is not None
        num_bonus = md.bonus_logits_indices.shape[0]
        num_targets = md.target_logits_indices.shape[0]
        # The LM head keeps the hidden states' dtype.
        dtype_source = local_logits if hidden_rows is None else hidden_rows[0]
        assert dtype_source is not None
        device = dtype_source.device
        # Padding rows keep top_k = 1, so every row has a top-k cutoff.
        temps, top_k, top_p = self._padded_sampling_params(
            cur_start_idx,
            cur_end_idx,
            num_bonus,
            dtype_source.dtype,
            device,
            pad_top_k=1,
        )
        width = candidate_width(head.tp_size)
        # One draw for the bonus, accept and recover uniforms and the key of
        # the full-vocabulary draws (a step whose candidates are not exact:
        # ties at the cutoff that fill one shard's candidates).
        u = torch.rand(
            (
                candidate._candidate_uniforms_count(
                    num_bonus, md.draft_token_ids.numel(), num_targets, width
                ),
            ),
            dtype=torch.float32,
            device=device,
            generator=sampling_generator,
        )
        synthetic = self.rejection_sampler.synthetic_mode
        args = (
            local_logits,
            md.bonus_logits_indices,
            md.target_logits_indices,
            self._candidate_bounds,
            md.draft_token_ids,
            md.draft_lengths,
            temps,
            top_k,
            top_p,
            md.segment_ids,
            md.group_indices,
            self.rejection_sampler.synthetic_conditional_rates if synthetic else None,
            u,
            width,
            self.speculative_config.num_speculative_tokens,
        )
        if read_offsets is None and hidden_rows is None and seed_args is None:
            return candidate._candidate_verify_program(head.org_vocab_size, synthetic)(
                *args
            )
        ro_args: tuple = (None, None, None)
        if read_offsets is not None:
            # VLLM_TPU_CANDIDATE_VERIFY_RO: `read_offsets` is (buffer, slot
            # groups, rows).
            buffer, groups, rows = read_offsets
            ro_args = (buffer, list(groups), self._num_reqs_tensor(rows))
            logger.info_once(
                "CANDIDATE_VERIFY_RO: candidate verify and the read-offset "
                "scatter in one program"
            )
        logits_args: tuple = (None, None, None)
        if hidden_rows is not None:
            logits_args = (head, *hidden_rows)
            logger.info_once(
                "CANDIDATE_VERIFY_LOGITS: the LM head projection in the "
                "candidate verify program"
            )
        if seed_args is not None:
            logger.info_once(
                "CANDIDATE_VERIFY_SEED: the drafter's async seed in the "
                "candidate verify program"
            )
            # The seed's draft counts are the verify's (one tensor, so the
            # program does not see it twice).
            assert seed_args[0] is md.draft_lengths
        return candidate._candidate_verify_fused_program(
            head.org_vocab_size, synthetic
        )(*ro_args, *logits_args, *(seed_args or (None,) * 7)[1:], *args)

    def _candidate_seed_args(
        self, md: "SpecDecodeMetadata", scheduler_output: "SchedulerOutput"
    ) -> tuple | None:
        """VLLM_TPU_CANDIDATE_VERIFY_SEED: the drafter's fused async seed
        arguments for this verify chunk (`self._verify_seed_chunk`, set by
        sample_tokens), or None to leave the seed to the drafter. Folded only
        with the in-program LM head projection, so the verify warmup's keys
        cover it."""
        chunk = self.__dict__.get("_verify_seed_chunk")
        if not envs.VLLM_TPU_CANDIDATE_VERIFY_SEED or chunk is None:
            return None
        if not self._is_async_drafter:
            return None
        drafter = self._async_drafter
        if not hasattr(drafter, "verify_seed_args"):
            return None
        return drafter.verify_seed_args(
            chunk,
            md.bonus_logits_indices.shape[0],
            self._partial_request_indices(scheduler_output),
            scheduler_output,
        )

    def _partial_request_indices(
        self, scheduler_output: "SchedulerOutput"
    ) -> list[int]:
        """Batch rows of the requests this step leaves short of their tokens
        (a partial prefill chunk), whose sampled token sample_tokens
        discards. Computed once per step."""
        cached = self.__dict__.get("_partial_requests")
        if cached is not None and cached[0] is scheduler_output:
            return cached[1]
        out = []
        req_ids = self.input_batch.req_ids[: self.input_batch.num_reqs]
        for i, req_id in enumerate(req_ids):
            req_state = self.requests[req_id]
            seq_len = (
                req_state.num_computed_tokens
                + scheduler_output.num_scheduled_tokens[req_id]
            )
            if seq_len < req_state.num_tokens:
                out.append(i)
        self._partial_requests = (scheduler_output, out)
        return out

    @staticmethod
    def _verify_projects_logits(
        hidden_states: torch.Tensor, logits_indices: torch.Tensor
    ) -> bool:
        """VLLM_TPU_CANDIDATE_VERIFY_LOGITS: the candidate verify program
        projects this chunk's logits itself. Only for chunks with one hidden
        row per logits row (verify / decode steps), the shapes the verify
        warmup compiles; a mixed step's prefill-sized hidden states keep the
        separate projection."""
        return bool(
            envs.VLLM_TPU_CANDIDATE_VERIFY_LOGITS
            and hidden_states.shape[0] == logits_indices.shape[0]
            and hidden_states.device.type == "tpu"
        )

    def _ro_slot_group_shapes(self) -> set[tuple]:
        """The read-offset slot-group shape sets a verify chunk can hand the
        candidate verify program: on the unified pool, one [request
        capacity] tensor per mamba KV group (the staged walk's per-group
        state ids are as wide as the chunk's capacity, not its verify
        bucket), plus every set the walks recorded (keyed by that capacity,
        so each fits every verify bucket). Warmup's dummy walks take the
        compact path and record none."""
        recorded = self.__dict__.get("_ro_group_shapes", {})
        shapes = set().union(*recorded.values())
        if self._unified_kv_layout:
            mamba_groups = {
                group.metadata_builders[0].kv_cache_group_id
                for group_list in self.attn_groups
                for group in group_list
                if group.metadata_builders[0].is_mamba_group
            }
            capacities = (self.num_reqs_max_model_len, self.num_reqs_most_model_len)
            for capacity in capacities:
                if capacity and mamba_groups:
                    shapes.add(((capacity,),) * len(mamba_groups))
        return shapes

    def _candidate_read_offsets(self) -> tuple | None:
        """VLLM_TPU_CANDIDATE_VERIFY_RO: (read-offset buffer, slot groups,
        rows) for this verify chunk's in-program scatter, or None to scatter
        after it (`_update_mamba_slot_read_offsets`)."""
        groups, rows = self._fused_read_offsets
        if (
            not envs.VLLM_TPU_CANDIDATE_VERIFY_RO
            or not envs.VLLM_TPU_FUSED_READ_OFFSET_UPDATE
            or self.mamba_slot_read_offsets is None
            or self.mamba_slot_read_offsets.device.type != "tpu"
            or not groups
        ):
            return None
        if not self.__dict__.get("_ro_shapes_logged"):
            self._ro_shapes_logged = True
            logger.info(
                "CANDIDATE_VERIFY_RO serving slot groups: %d x %s",
                len(groups),
                sorted({tuple(g.shape) for g in groups}),
            )
        return self.mamba_slot_read_offsets, groups, rows

    def _sample_spec_verify_candidate_chunk(
        self,
        logits: "VocabShardLogits",
        md: "SpecDecodeMetadata",
        scheduler_output: "SchedulerOutput",
        cur_start_idx: int,
        cur_end_idx: int,
        sampling_generator: torch.Generator | None,
    ) -> torch.Tensor:
        """`_sample_spec_verify_chunk` for a chunk whose logits stayed
        vocab-shard local (`_logits_at_dp_vocab_rows`)."""
        read_offsets = self._candidate_read_offsets()
        hidden_rows = (
            None if logits.local is not None else (logits.hidden, logits.indices)
        )
        seed_args = None
        if hidden_rows is not None:
            seed_args = self._candidate_seed_args(md, scheduler_output)
        out = self._sample_spec_verify_vocab_shard_candidates(
            logits.local,
            md,
            cur_start_idx,
            cur_end_idx,
            sampling_generator,
            read_offsets,
            hidden_rows,
            seed_args,
        )
        if read_offsets is None and seed_args is None:
            return cast(torch.Tensor, out)
        out, *rest = out
        if read_offsets is not None:
            # The boundary state copies read the per-row offsets.
            self._fused_row_offsets = rest.pop(0)
            self._fused_read_offsets_applied = True
        if seed_args is not None:
            self._async_drafter.stash_verify_seed(
                self._verify_seed_chunk, out, tuple(rest)
            )
        return out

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
        from vllm_torchtpu.runner.speculative_decoding_manager import (
            SpecDecodeMetadata,
        )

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
        # Each program variant serving can run at this bucket: the folded
        # LM head projection (one hidden row per logits row) and the folded
        # read-offset scatter at every slot-group shape set a verify chunk
        # can hand it (into a scratch copy, so warmup leaves the live
        # offsets untouched).
        projections: list = [None]
        if envs.VLLM_TPU_CANDIDATE_VERIFY_LOGITS:
            projections.append(
                (
                    torch.zeros(
                        (num_tokens, self.model_config.get_hidden_size()),
                        dtype=self._hidden_states_dtype,
                    ).to(self.device),
                    torch.zeros(num_tokens, dtype=torch.int32).to(self.device),
                )
            )
        # With slot groups the fold always runs (see _candidate_read_offsets),
        # so the projection is warmed with the folded scatter only; the plain
        # program stays warmed as without the folds.
        read_offsets: list = [None]
        if (
            envs.VLLM_TPU_CANDIDATE_VERIFY_RO
            and envs.VLLM_TPU_FUSED_READ_OFFSET_UPDATE
            and self.mamba_slot_read_offsets is not None
            and self.mamba_slot_read_offsets.device.type == "tpu"
        ):
            scratch = self.mamba_slot_read_offsets.clone()
            warm_shapes = sorted(self._ro_slot_group_shapes())
            if not self.__dict__.get("_ro_warm_logged"):
                self._ro_warm_logged = True
                logger.info(
                    "CANDIDATE_VERIFY_RO warmup slot groups: %s",
                    [(len(s), sorted(set(s))) for s in warm_shapes],
                )
            read_offsets = [
                (
                    scratch,
                    [
                        torch.zeros(sh, dtype=torch.int32, device=self.device)
                        for sh in shapes
                    ],
                    1,
                )
                for shapes in warm_shapes
            ] or [None]
        # The folded async seed rides on the folded projection only, at the
        # seed keys a verify chunk of this bucket reaches.
        seeds: list = [None]
        if (
            envs.VLLM_TPU_CANDIDATE_VERIFY_SEED
            and envs.VLLM_TPU_CANDIDATE_VERIFY_LOGITS
            and self._is_async_drafter
            and hasattr(self._async_drafter, "async_seed_warm_args")
        ):
            seeds += [
                (warm_md.draft_lengths, *args[1:])
                for args in self._async_drafter.async_seed_warm_args(
                    num_tokens, bonus_logits_indices.shape[0]
                )
            ]
        for hidden_rows in projections:
            plain = hidden_rows is None and read_offsets[0] is not None
            for ro in [None, *read_offsets] if plain else read_offsets:
                for seed in seeds if hidden_rows is not None else [None]:
                    out = self._sample_spec_verify_vocab_shard_candidates(
                        warm_local if hidden_rows is None else None,
                        warm_md,
                        0,
                        0,
                        self._get_sampling_generator(),
                        ro,
                        hidden_rows,
                        seed,
                    )
                    synchronize_tensors(out)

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
                padded_num_reqs=self._w0_padded_num_reqs(num_reqs),
                rpa_num_decode_reqs=rpa_num_decode_reqs,
                num_windowed_reqs=num_windowed_reqs,
            )
        return cache.lookup(key), key, num_draft

    def _w0_padded_num_reqs(self, num_reqs: int) -> int:
        """The step's padded request count; a W0 step's tables are laid at
        its program's request slots (``_w0_e_bucket``)."""
        padded = _get_padded_num_reqs_with_upper_limit(num_reqs, self.max_num_reqs)
        if getattr(self, "_w0_e_step", False):
            padded = max(padded, self._w0_e_bucket[1])
        return padded

    def _steady_walk_margin(self) -> int:
        """Exclusive bound on how far below the host's optimistic seq_lens
        the async spec path's on-device rejected-token subtract can move a
        request (it removes at most the previous step's drafts)."""
        if not self.speculative_config:
            return 0
        return int(self.speculative_config.num_speculative_tokens) + 1

    def _refresh_smem_request_caps(
        self, kv_cache_config: "KVCacheConfig | None" = None
    ) -> None:
        super()._refresh_smem_request_caps(kv_cache_config)
        # VLLM_TPU_STEADY_DECODE_METADATA: the request caps key the cache.
        cache = self.__dict__.get("_steady_decode_cache")
        if cache is not None:
            cache.invalidate()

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
                    collect_seed_copies=not envs.VLLM_TPU_SEED_COPIES_LATE,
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

        pcp_planner = self.get_pcp_planner()
        pcp_planner.reserve_host_token_capacity(self, int(total_num_scheduled_tokens))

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
                if hostdiet.reqvec_enabled() and num_reqs >= hostdiet.REQVEC_MIN_REQS:
                    hostdiet.count("reqvec_arange")
                    n64 = num_scheduled_tokens_per_req.astype(np.int64)
                    arange = np.arange(
                        int(n64.sum()), dtype=self.arange_np.dtype
                    ) - np.repeat(np.cumsum(n64) - n64, n64).astype(
                        self.arange_np.dtype
                    )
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
        if steady is None:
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
            self.input_batch.num_computed_tokens_cpu[
                start_index : start_index + num_reqs
            ],
            num_scheduled_tokens_per_req,
            # L6 decode_carry / l6_carry_lean / l6_prep_short rely on
            # tpu_runner.fill_step_seq_lens's invariant that seq_lens_np[n:]
            # is zeroed every step; leaving stale padded values triggers
            # carry.why_pad and CARRY-LEAN CHECK mismatches on batch shrinks.
            zero_padded=envs.VLLM_TPU_ZERO_PADDED_SEQ_LENS or _decode_carry.on(),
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
        padded_num_reqs = self._w0_padded_num_reqs(num_reqs)

        prepare_kwargs = dict(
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
        if self.pcp_manager is not None:
            self.pcp_manager.prepare_real(**prepare_kwargs)
            pcp_plan = self.pcp_manager.sharding_plan
            layout_plan = None
            layout_descriptor = DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR
            meta_num_reqs = pcp_plan.local_num_reqs
            global_num_tokens = pcp_plan.global_num_tokens
            padded_total_num_scheduled_tokens = pcp_plan.global_padded_num_tokens
            local_total_num_scheduled_tokens = pcp_plan.local_num_tokens
            local_padded_total_num_scheduled_tokens = pcp_plan.local_padded_num_tokens
            local_token_slice = pcp_plan.token_slice
            logits_indices_cpu = pcp_plan.logits_indices_cpu
            # Tokens are repacked rank-major, so there is no padding tail.
            zero_pad_tail = False
        else:
            assert self.sequence_layout_planner is not None
            layout_plan = self.sequence_layout_planner.prepare_real(**prepare_kwargs)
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
        if l6 is not None and l6.carry is not None:
            self.input_ids = l6.carry.input_ids
            self.position_ids = l6.carry.positions
            seq_lens = l6.carry.seq_lens
            _l6_fskip.S.carried = True
        else:
            _l6_fskip.S.n += 1  # input ids / positions / seq_lens uploads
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
            else:
                self.position_ids = self.positions_cpu[local_token_slice].to(
                    self.device, non_blocking=True
                )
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
        if (
            self.scheduler_config.async_scheduling
            and self.speculative_config
            and self._pre_async_results is not None
            and self._pre_async_results.spec_decode_num_rejected_tokens is not None
            and self._pre_async_results.req_id_to_index_copy
        ):
            if l6 is not None and l6.carry is not None and l6.carry.map_same:
                postfwd_pending: (
                    tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
                ) = (
                    self._pre_async_results.spec_decode_num_rejected_tokens,
                    l6.carry.seq_idx_dev,
                    l6.carry.pos_idx_dev,
                )
            else:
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
                if subtract_idx is None:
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
                    if steady is not None:
                        steady.subtract_key = subtract_key
                        steady.subtract_idx = subtract_idx
                if (
                    shared_envs.VLLM_TPU_POSTFWD_FUSED  # experimental-env-read: shared
                    and self.position_ids.ndim == 1
                ):
                    postfwd_pending = (
                        self._pre_async_results.spec_decode_num_rejected_tokens,
                        subtract_idx[0],
                        subtract_idx[1],
                    )
                else:
                    postfwd_pending = None
                    if shared_envs.VLLM_TPU_GLUE_FOLD:  # experimental-env-read: glue
                        seq_lens, self.position_ids = glue_fold.glue_subtract(
                            self,
                            seq_lens,
                            self.position_ids,
                            self._pre_async_results.spec_decode_num_rejected_tokens,
                            *subtract_idx,
                        )
                    else:
                        seq_lens, self.position_ids = (
                            compiled_subtract_num_rejected_tokens(
                                seq_lens,
                                self.position_ids,
                                self._pre_async_results.spec_decode_num_rejected_tokens,
                                *subtract_idx,
                            )
                        )
        else:
            postfwd_pending = None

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
            steady_layout = (
                (layout_descriptor.cache_key, padded_total_num_scheduled_tokens)
                if steady is not None
                else None
            )
            if (
                l6 is not None
                and l6.carry is not None
                and l6.carry.qsl_dev is not None
            ):
                query_start_loc = l6.carry.qsl_dev
            elif (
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
                    # The same two views every step the upload is reused, so
                    # VLLM_TPU_STEADY_METADATA_REUSE sees unchanged inputs.
                    self._cached_comb_views = (
                        self._cached_comb_dev[0:3],
                        self._cached_comb_dev[3:6],
                    )
                request_distribution, mamba_request_distribution = (
                    self._cached_comb_views
                )
            elif l6 is not None:
                # q38 L6 lever carry: reuse the previous upload while unchanged.
                combined_device = _decode_carry.reuse_upload(
                    self, "l6_comb_request_distribution", combined, "comb"
                )
                request_distribution = combined_device[0:3]
                mamba_request_distribution = combined_device[3:6]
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
        # VLLM_TPU_STEADY_DECODE_METADATA (runner/metadata.py reads these).
        ctx = self._attn_metadata_builder_ctx
        ctx.steady_walk_bounds = (
            steady_md.walk_seq_bounds(
                self.seq_lens_np,
                num_reqs,
                target_num_reqs,
                self._steady_walk_margin(),
            )
            if steady is not None
            else None
        )
        ctx.steady_hit = steady_hit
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

        if not envs.VLLM_TPU_SEED_COPIES_LATE:
            self._collect_mamba_state_seed_copies(
                scheduler_output, start_index, num_reqs
            )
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
        if self._mtp_prefill_only:
            scheduler_output = self._strip_prefill_only_padding(scheduler_output)
        # Update cached state
        self._update_states(scheduler_output)
        # Stall watchdog (VLLM_TPU_STALL_WATCHDOG_S): zero-token steps do not
        # count as progress; an engine that keeps sending empty schedules
        # while requests are live is stalled too.
        if scheduler_output.total_num_scheduled_tokens > 0:
            stall_watchdog.note_step(self.input_batch.num_reqs)
        else:
            stall_watchdog.note_live(self.input_batch.num_reqs)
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
        if self._gdn_batched_only() and self.warmup_done:
            # Warm-up steps (spec-decode warmup's synthetic prefill and mixed
            # requests) pass: their values are not used.
            gdn_batched_only.check_step(
                self.input_batch, scheduler_output, num_windowed_reqs
            )
        self._dp_target_bucket, target_num_chunks = self._dp_coordinated_step(
            scheduler_output.total_num_scheduled_tokens,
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
        if getattr(self, "_w0_decides", False):
            # q38 W0: classify on host values; eligible steps raise to the full bucket.
            self._megakernel.decide(self, scheduler_output, target_num_chunks)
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
        mamba_boundary_plans: list[spec_boundary_state.SpecBoundaryPlan | None] = []
        draft_chunks: list[DraftChunkInputs] = []
        prompt_logprobs_chunks: list[
            tuple[prompt_logprobs.PromptLogprobsChunk, torch.Tensor]
        ] = []
        is_draft_model = self._is_async_drafter
        top_tokens = self._greedy_top_tokens_this_step()
        candidate_logits = not top_tokens and self._samples_candidates(scheduler_output)
        can_use_distributed = (
            not top_tokens and self._distributed_sampling_step_eligible()
        )
        vps_step = (
            not top_tokens
            and not candidate_logits
            and not can_use_distributed
            and self._vps_step_eligible()
        )
        vps_list: list[bool] = []
        vps_fb_list: list[int] = []
        distributed_sampling_modes: list[
            distributed_sampling_ops.DistributedSamplingMode | None
        ] = []
        candidate_step = (
            not top_tokens
            and not candidate_logits
            and self._shard_candidates_this_step()
        )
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

            seed_late = envs.VLLM_TPU_SEED_COPIES_LATE
            if not seed_late:
                # Seed newly-advanced mamba state blocks before the forward
                # reads them (chunk boundaries, decode crossings, prefix-cache
                # resumes).
                self._flush_mamba_state_seed_copies()

                # A recycled slot/block still carries the previous request's
                # read offset; clear it before this chunk's forward gathers it.
                self._reset_read_offsets_for_new_requests(start_index, num_reqs)

            self._subst_extract_out = None
            self._pending_substitution = None
            pending_extract = None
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
                fuse_extract = bool(
                    envs.VLLM_TPU_SUBST_EXTRACT_FUSED
                    and self.scheduler_config.async_scheduling
                    and spec_decode_metadata is not None
                    and len(cur_input_indices) > 0
                )
                if fuse_extract:
                    assert spec_decode_metadata is not None
                    self._subst_extract_req = (
                        spec_decode_metadata.final_logits_indices,
                        spec_decode_metadata.target_logits_indices,
                    )
                use_glue = shared_envs.VLLM_TPU_GLUE_FOLD  # experimental-env-read: glue
                if use_glue and not fuse_extract:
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
                self.__dict__.pop("_subst_extract_req", None)
                if use_glue:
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
            ):
                if self._subst_extract_out is not None:
                    # VLLM_TPU_SUBST_EXTRACT_FUSED: gathered by the
                    # substitution program itself.
                    spec_decode_metadata.draft_token_ids = self._subst_extract_out
                    self._subst_extract_out = None
                elif self._pending_substitution is not None:
                    # VLLM_TPU_SUBST_IN_STEP_INPUTS: set from the adapter's
                    # input program below.
                    pass
                elif (
                    shared_envs.VLLM_TPU_GLUE_FOLD  # experimental-env-read: glue fold
                    and self.__dict__.pop("_glue_pre_done", False)
                ):
                    pass
                else:
                    extract_args = (
                        input_ids,
                        spec_decode_metadata.final_logits_indices,
                        spec_decode_metadata.target_logits_indices,
                    )
                    if envs.VLLM_TPU_EXTRACT_AFTER_FORWARD:
                        # Only the rejection sampler reads the drafts:
                        # enqueue the gather once the forward is launched.
                        pending_extract = extract_args
                    else:
                        spec_decode_metadata.draft_token_ids = (
                            compiled_extract_draft_token_ids(*extract_args)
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

            ple_prefetched = self._maybe_prefetch_ple(
                input_ids,
                cur_input_indices,
                spec_decode_metadata,
                chunk_mm_inputs,
                start_index,
                num_reqs,
            )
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
            if self._pp_forward_handoff is not None:
                intermediate_tensors = self._pp_forward_handoff.start_forward(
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

            model_kwargs = None
            if self.model_adapter is not None:
                assert step_token_store is not None
                assert input_ids is not None
                model_kwargs = self.model_adapter.prepare_inputs(
                    SubstitutionInputSnapshot(
                        token_store=step_token_store,
                        row_start=start_index,
                        num_requests=num_reqs,
                        num_tokens_padded=num_tokens_padded,
                        attention_metadata=attn_metadata,
                        input_ids=input_ids,
                        substitution=self._pending_substitution,
                    )
                )
                if self._pending_substitution is not None:
                    assert spec_decode_metadata is not None
                    input_ids = model_kwargs.pop("substituted_input_ids")
                    spec_decode_metadata.draft_token_ids = model_kwargs.pop(
                        "verified_draft_token_ids"
                    )
                    draft_input_ids_src = input_ids
                    self._pending_substitution = None

            if seed_late:
                self._stage_seed_copies_late(scheduler_output, start_index, num_reqs)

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
            if ple_prefetched:
                self._ple_prefetch_taken()
            if pending_extract is not None:
                assert spec_decode_metadata is not None
                spec_decode_metadata.draft_token_ids = compiled_extract_draft_token_ids(
                    *pending_extract
                )
                logger.info_once(
                    "VLLM_TPU_EXTRACT_AFTER_FORWARD: verified drafts are gathered "
                    "after the forward launch"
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
                plan = self._last_sequence_layout_plan
                assert plan is not None, (
                    "A real forward chunk must have a sequence layout plan"
                )
                nan_check.record(
                    hidden_states,
                    tuple(self.input_batch.req_ids[start_index:end_index]),
                    self.query_start_loc_np[: num_reqs + 1],
                    plan,
                )

            if not self._pp_is_last:
                # The next stage continues this chunk; logits and sampling
                # happen on the last stage.
                assert self._pp_forward_handoff is not None
                self._pp_forward_handoff.end_forward(
                    self._pp_outgoing_tensors(hidden_states.tensors, num_tokens_padded),
                    num_tokens_padded,
                )
                start_index = end_index
                chunk_index += 1
                continue
            if self._pp_forward_handoff is not None:
                self._pp_forward_handoff.end_forward(None, num_tokens_padded)
            # The last stage returns the final hidden states, not
            # IntermediateTensors.
            hidden_states = cast(torch.Tensor, hidden_states)

            layout_plan = self._last_sequence_layout_plan
            chunk_dist_mode: distributed_sampling_ops.DistributedSamplingMode | None = (
                None
            )
            use_candidates = False
            vps_skip_topk = (
                self._vps_fb_path
                and shared_envs.VLLM_TPU_L4_SAMP_FB_ORDER  # experimental-env-read: vps
            )
            vps_chunk = (
                vps_step
                and not vps_skip_topk
                and spec_decode_metadata is not None
                and self._sampler_topk_candidates(start_index, end_index, None) > 0
            )
            vps_fb = 0
            if vps_step and spec_decode_metadata is not None and self._vps_fb_path:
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
                            hidden_states,
                            logits_indices,  # pyrefly: ignore[bad-argument-count]
                        )
                    elif top_tokens:
                        logits = self.compute_selected_top_tokens(
                            hidden_states, logits_indices
                        )
                    elif chunk_dist_mode is not None:
                        logits = self.select_sample_hidden_states(
                            hidden_states, logits_indices
                        )
                    elif candidate_logits and spec_decode_metadata is not None:
                        # This rank's vocab shard only; the verify program
                        # exchanges per-shard candidates instead of the full
                        # logits (VLLM_TPU_CANDIDATE_SAMPLING).
                        if self._verify_projects_logits(hidden_states, logits_indices):
                            logits = VocabShardLogits(
                                None, hidden_states, logits_indices
                            )
                        else:
                            logits = VocabShardLogits(
                                self.compute_selected_local_logits(
                                    hidden_states, logits_indices
                                )
                            )
                    elif use_candidates:
                        logits = self.compute_selected_candidates(
                            hidden_states, logits_indices
                        )
                    else:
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
                assert draft_sequence_layout_plan is not None, (
                    "the PCP manager does not support speculative decoding"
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
                    sequence_layout_plan=draft_sequence_layout_plan,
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

    def _prepare_async_token_substitution_indices(
        self,
        start_index: int,
        num_reqs: int,
        num_scheduled_tokens_per_req: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Zero-alloc steady-decode fast path under VLLM_TPU_C128_STEADY_STEP."""
        pre = self._pre_async_results
        if (
            envs.VLLM_TPU_C128_STEADY_STEP
            and envs.VLLM_TPU_SUBST_FRESH_IDS
            and getattr(self, "_fast_token_substitution", False)
            and start_index == 0
            and num_reqs > 0
            and pre is not None
        ):
            pcp_mgr = getattr(self, "pcp_manager", None)
            if pcp_mgr is None or pcp_mgr.sharding_plan is None:
                stride = 1
                if (
                    self.speculative_config is not None
                    and pre.spec_decode_num_rejected_tokens is not None
                ):
                    stride = 1 + int(self.speculative_config.num_speculative_tokens)
                total = num_reqs * stride
                layout_plan = self._last_sequence_layout_plan
                layout_identity = layout_plan is None or (
                    type(layout_plan) is SequenceLayoutPlan
                    and layout_plan._request_major_to_packed_token_indices is None
                    and layout_plan.token_slice.step in (None, 1)
                    and int(layout_plan.token_slice.start or 0) == 0
                    and layout_plan.token_slice.stop is not None
                    and int(layout_plan.token_slice.stop) >= total
                )
                if layout_identity:
                    sched = np.asarray(num_scheduled_tokens_per_req[:num_reqs])
                    if sched.shape == (num_reqs,) and bool((sched == stride).all()):
                        req_ids = self.input_batch.req_ids
                        copy_map = pre.req_id_to_index_copy
                        if len(req_ids) >= num_reqs and all(
                            id_ is not None and copy_map.get(id_) == idx
                            for idx, id_ in enumerate(req_ids[:num_reqs])
                        ):
                            idx_view = _steady_arange_i32(self, total)
                            return idx_view, idx_view
        return super()._prepare_async_token_substitution_indices(
            start_index, num_reqs, num_scheduled_tokens_per_req
        )

    def _apply_async_token_substitution(
        self,
        input_ids: torch.Tensor,
        token_in_tpu_cur_input_indices: np.ndarray,
        token_in_tpu_pre_next_tokens_indices: np.ndarray,
    ) -> torch.Tensor:
        """VLLM_TPU_SUBST_FRESH_IDS: fast token substitution's 1:1
        steady-decode source as one compiled slice (`runner/subst.py`), with
        the verified drafts gathered in the same program
        (VLLM_TPU_SUBST_EXTRACT_FUSED, `_subst_extract_req` set by
        execute_model) or the whole substitution left to the model adapter's
        input program (VLLM_TPU_SUBST_IN_STEP_INPUTS). Every other step takes
        the shared substitution."""
        n = len(input_ids)
        pre = self._pre_async_results
        ref_idx = (
            _steady_arange_i32(self, n) if envs.VLLM_TPU_C128_STEADY_STEP else None
        )
        if (
            envs.VLLM_TPU_SUBST_FRESH_IDS
            and getattr(self, "_fast_token_substitution", False)
            and pre is not None
            and pre.next_tokens_tpu is not None
            and pre.next_tokens_tpu.device.type == "tpu"
            and pre.next_tokens_tpu.numel() >= n
            and len(token_in_tpu_cur_input_indices) == n
            and (
                token_in_tpu_cur_input_indices is ref_idx
                or np.array_equal(
                    token_in_tpu_cur_input_indices,
                    ref_idx if ref_idx is not None else np.arange(n, dtype=np.int32),
                )
            )
            and (
                token_in_tpu_pre_next_tokens_indices is ref_idx
                or np.array_equal(
                    token_in_tpu_pre_next_tokens_indices,
                    ref_idx if ref_idx is not None else np.arange(n, dtype=np.int32),
                )
            )
        ):
            next_src = pre.next_tokens_tpu
            if not getattr(self, "_subst_fresh_ids_logged", False):
                self._subst_fresh_ids_logged = True
                logger.info(
                    "SUBST_FRESH_IDS: steady-decode input ids from one "
                    "compiled slice (%d of %d source tokens)",
                    n,
                    next_src.numel(),
                )
            req = self.__dict__.pop("_subst_extract_req", None)
            if req is not None and req[0].shape[0] == n and req[1].shape[0] == n:
                if self._substitution_in_step_inputs():
                    # The adapter's input program substitutes; `input_ids`
                    # only sizes the step until then.
                    self._pending_substitution = (next_src, *req)
                    logger.info_once(
                        "SUBST_IN_STEP_INPUTS: input ids and verified "
                        "drafts from the model adapter's input program"
                    )
                    return input_ids
                ids, drafts = subst._subst_prefix_extract_compiled(
                    next_src, n, input_ids.dtype, *req
                )
                self._subst_extract_out = drafts
                if not getattr(self, "_subst_extract_logged", False):
                    self._subst_extract_logged = True
                    logger.info(
                        "SUBST_EXTRACT_FUSED: input ids and verified "
                        "drafts from one compiled program (%d tokens)",
                        n,
                    )
                return ids
            return subst._subst_prefix_compiled(next_src, n, input_ids.dtype)
        return super()._apply_async_token_substitution(
            input_ids,
            token_in_tpu_cur_input_indices,
            token_in_tpu_pre_next_tokens_indices,
        )

    def _maybe_prefetch_ple(
        self,
        input_ids: torch.Tensor | None,
        cur_input_indices,
        spec_decode_metadata,
        chunk_mm_inputs,
        start_index: int,
        num_reqs: int,
    ) -> bool:
        """Gathers and uploads this forward's host PLE rows from host token
        ids (VLLM_TPU_PLE_HOST_PREFETCH); returns whether it did. Called
        before the input staging fence is recorded, so the next chunk's wait
        on that fence covers the rows' upload too."""
        if self._ple_prefetch is False:
            self._ple_prefetch = (
                ple_prefetch.PLEHostPrefetch.find(self.vllm_config)
                if self._pp_is_first
                else None
            )
        prefetch = self._ple_prefetch
        if not isinstance(prefetch, ple_prefetch.PLEHostPrefetch):
            return False
        layout_plan = self._last_sequence_layout_plan
        if (
            input_ids is None
            or len(cur_input_indices) > 0
            or spec_decode_metadata is not None
            or chunk_mm_inputs is not None
            or layout_plan is None
            or layout_plan.kind is not SequenceLayoutKind.ALL
        ):
            prefetch.skipped += 1
            return False
        prefetch.prepare(
            self, start_index, num_reqs, int(input_ids.shape[0]), self.device
        )
        return True

    def _ple_prefetch_taken(self) -> None:
        """Drops an offered PLE prefetch the forward did not take, so no later
        forward can read it."""
        from vllm_torchtpu.models.qwen4_exp.experimental import ple_offload

        prefetch = self._ple_prefetch
        assert isinstance(prefetch, ple_prefetch.PLEHostPrefetch)
        if ple_offload.drop_prefetch(prefetch.prefix):
            prefetch.skipped += 1
            logger.warning_once(
                "VLLM_TPU_PLE_HOST_PREFETCH: a forward did not take its "
                "prefetched PLE rows (%s)",
                prefetch.prefix,
            )

    def _substitution_in_step_inputs(self) -> bool:
        """VLLM_TPU_SUBST_IN_STEP_INPUTS: the steady-decode substitution runs
        inside the model adapter's input program (text-only first stage)."""
        accepts = getattr(self.model_adapter, "accepts_substitution", None)
        return bool(
            accepts is not None
            and accepts()
            and not self.supports_mm_inputs
            and self._pp_is_first
        )

    def _step_substitution_sources(self) -> list[tuple[int, torch.dtype]]:
        """(length, dtype) of the steady-decode substitution sources the
        adapter's input program is warmed for: the bounded async-spec source
        (int32, see `_park_async_spec_source`)."""
        if not (
            self._substitution_in_step_inputs()
            and envs.VLLM_TPU_SUBST_FRESH_IDS
            and envs.VLLM_TPU_SUBST_EXTRACT_FUSED
            and self._is_async_drafter
        ):
            return []
        assert self.speculative_config is not None
        k = self.speculative_config.num_speculative_tokens
        return [(self._async_spec_source_rows() * (1 + k), torch.int32)]

    def _precompile_substitute_placeholder_token(self) -> None:
        super()._precompile_substitute_placeholder_token()
        if not (
            self.scheduler_config.async_scheduling
            and envs.VLLM_TPU_SUBST_FRESH_IDS
            and getattr(self, "_fast_token_substitution", False)
            and self._is_async_drafter
        ):
            return
        # The steady-decode fast path reads the bounded stride-(1+K) source
        # the drafter parks, in the sampler's dtypes.
        assert self.speculative_config is not None
        span = self._async_spec_source_rows() * (
            1 + self.speculative_config.num_speculative_tokens
        )
        with self._precompile_timed("subst_fresh_ids"):
            for num_tokens in self.num_tokens_paddings:
                if num_tokens > span:
                    break
                idx = torch.zeros(num_tokens, dtype=torch.int32, device=self.device)
                for src_dtype in (torch.int32, torch.int64):
                    src = torch.zeros(span, dtype=src_dtype).to(self.device)
                    synchronize_tensors(
                        subst._subst_prefix_compiled(src, num_tokens, torch.int32)
                    )
                    if envs.VLLM_TPU_SUBST_EXTRACT_FUSED:
                        # Steady verify: both index vectors are the padded
                        # logits length, = num_tokens here.
                        synchronize_tensors(
                            list(
                                subst._subst_prefix_extract_compiled(
                                    src, num_tokens, torch.int32, idx, idx
                                )
                            )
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

        # Wait even when there is nothing to roll back: every caller drops or
        # replaces these results afterwards, and on non-output TP ranks they can
        # be the only owner of the in-flight D2H copy.
        if gc_worker is not None and gc_worker.is_log_on():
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
        elif envs.VLLM_TPU_HOST_TOKEN_LISTS:
            valid_sampled_token_ids = async_output_types.valid_token_lists(
                pre_next_tokens_cpu
            )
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

    def _gdn_batched_only(self) -> bool:
        """VLLM_TPU_GDN_DECODE_BATCHED_ONLY on this runner (gdn_batched_only.py),
        read once."""
        on = self.__dict__.get("_gdn_batched_only_on")
        if on is None:
            on = self._gdn_batched_only_on = gdn_batched_only.enabled()
        return on

    def _pd_consumer_defer(self) -> bool:
        """VLLM_TPU_PD_CONSUMER_DEFER engaged on this runner
        (runner/consumer_defer.py). Decided once, at the first step that asks,
        and the same on every rank (the key and the KV transfer config are). A
        refusal keeps the early wait and logs why, once."""
        on = self.__dict__.get("_pd_consumer_defer_on")
        if on is None:
            connector = get_kv_transfer_group()
            why = kv_consumer_defer_refusals(
                self.vllm_config.kv_transfer_config, connector
            )
            on = not why
            logger.info(
                "VLLM_TPU_PD_CONSUMER_DEFER engaged=%d connector=%s%s",
                int(on),
                type(connector).__name__,
                " (previous-results wait after the draft launch)"
                if on
                else " (early wait kept: " + "; ".join(why) + ")",
            )
            self._pd_consumer_defer_on = on
        return on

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
        min_toks = self._min_tokens_batch_state()

        # Used to keep rand draws consistent across TP ranks.
        sampling_generator = self._get_sampling_generator()
        # q38 L4 SEEDFIX (runner/seedfix.py): requests with their own seed
        # overwrite their slices of the shared draws with their own generator's
        # pieces (drawn here, one fixed set per request and step).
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
        needs_logprobs = max_num_logprobs is not None
        # step_eligible keeps grammar and logprobs steps on the full logits.
        assert not state.top_tokens or (
            grammar_output is None and not needs_logprobs and not min_toks
        ), "top_tokens chosen with grammar, logprobs or a request below min_tokens"
        rep_pen = not self.input_batch.no_penalties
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
        if self.is_pooling_model:
            req_ids = cast(
                list[str], self.input_batch.req_ids[: self.input_batch.num_reqs]
            )
            self._update_num_xla_graphs("pooling_step")
        elif is_spec_step:
            cur_start_idx = 0
            all_greedy = self.input_batch.all_greedy
            draft_chunks = (
                state.draft_chunks
                if len(state.draft_chunks) == len(state.logits_list)
                else [None] * len(state.logits_list)
            )
            candidate_chunks = state.candidate_chunks or [False] * len(
                state.logits_list
            )
            vps_chunks = getattr(state, "vps_chunks", None) or [False] * len(
                state.logits_list
            )
            vps_fbs = getattr(state, "vps_fallback", None) or [0] * len(
                state.logits_list
            )
            for (
                logits,
                num_reqs,
                md,
                mamba_indices,
                boundary_plan,
                chunk,
                candidates,
                vps_chunk,
                vps_fb,
            ) in zip(
                state.logits_list,
                state.num_reqs_list,
                state.spec_decode_metadata_list,
                mamba_idx_list,
                boundary_plans,
                draft_chunks,
                candidate_chunks,
                vps_chunks,
                vps_fbs,
            ):
                cur_end_idx = cur_start_idx + num_reqs
                if md is not None:
                    self._fused_read_offsets = (mamba_indices, num_reqs)
                    self._fused_read_offsets_applied = False
                    self._fused_row_offsets = None
                    self._fused_read_offsets_row_vals = None
                    self._verify_seed_chunk = chunk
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
                            candidates=candidates,
                            vps=vps_chunk,
                            vps_fallback=vps_fb,
                        )
                    self._verify_seed_chunk = None
                    combined_selected_tokens.append(next_tokens)
                    combined_selected_tokens_real_lens.append(num_reqs)
                    next_tokens_per_chunk.append(next_tokens)
                    if self._fused_read_offsets_applied:
                        read_offsets = (
                            self._fused_read_offsets_row_vals
                            if self._fused_read_offsets_row_vals is not None
                            else self._fused_row_offsets
                        )
                    else:
                        use_glue = (
                            shared_envs.VLLM_TPU_GLUE_FOLD  # experimental-env-read: gl
                        )
                        read_offsets = (
                            glue_fold.glue_post_verify(
                                self, mamba_indices, next_tokens, num_reqs, md, state
                            )
                            if use_glue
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
                        logprobs_chunks.append(
                            LogprobsChunk(
                                tensors=self.gather_logprobs(logits, row_tokens),
                                row_starts=np.concatenate(
                                    ([0], np.cumsum(md.draft_lengths_cpu + 1)[:-1])
                                ),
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
                selected_token_ids, logprob_logits = self._sample_plain_chunk(
                    logits,
                    cur_start_idx=cur_start_idx,
                    cur_end_idx=cur_end_idx,
                    top_tokens=state.top_tokens,
                    all_greedy=all_greedy,
                    sampling_generator=sampling_generator,
                    grammar_output=grammar_output,
                    scheduler_output=scheduler_output,
                    is_spec_step=False,
                    min_toks=min_toks,
                )
                # NOTE (NickLucche) Use the original logits (before any penalties or
                # temperature scaling) for the top-k logprobs. We can't enforce it
                # due to recompilations outside torch.compiled code, so just make
                # sure `sample_from_logits` does not modify the logits in-place.
                if needs_logprobs:
                    logprobs_chunks.append(
                        LogprobsChunk(
                            tensors=self.gather_logprobs(
                                logprob_logits, selected_token_ids
                            ),
                            row_starts=np.arange(num_reqs),
                        )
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
                # q38 L4 SEEDFIX: with the flag on a partial row drew nothing
                # (seedfix.build_plan), so there is nothing to rewind.
                if generator is not None and not _seedfix.enabled():
                    # This relies on cuda-specific torch-internal impl details
                    generator.set_offset(generator.get_offset() - 4)
                # Record the index of the request that should not be sampled,
                # so that we could clear the sampled tokens before returning.
                discard_sampled_tokens_req_indices.append(i)
            else:
                request_seq_lens.append((i, req_state, seq_len, req_id))

        next_tokens_tpu = None
        copy_state = None
        w0_report = (
            self._megakernel.take_report(self)
            if getattr(self, "_w0_reports", False)
            else None
        )
        if combined_selected_tokens:
            with self._stage_timing.stage("sampled_token_d2h"):
                copy_state = QwenAsyncTPUCopyState.from_device_chunks(
                    combined_selected_tokens,
                    combined_selected_tokens_real_lens,
                    logprobs=logprobs_chunks,
                    w0_report=w0_report,
                )

        # The previous step's sampled-token copy completes only behind this
        # step's forward, so waiting on it here holds the draft's host-side
        # preparation and launch until the forward finishes. Nothing the
        # draft reads depends on the rollback it feeds (the draft seeds on
        # device; host tokens are read for partial prefills only, i.e. from
        # the prompt), so wait after the launch instead. With a KV connector
        # keep the early wait: the save below relies on it, unless this is a
        # pure KV consumer with no save path (VLLM_TPU_PD_CONSUMER_DEFER).
        defer_prev_wait = self.scheduler_config.async_scheduling and (
            not has_kv_transfer_group()
            or (
                shared_envs.VLLM_TPU_PD_CONSUMER_DEFER  # experimental-env-read: shared
                and self._pd_consumer_defer()
            )
        )
        if envs.QWEN4_EXP_PD_DEFER_LOAD_SUBMIT or envs.QWEN4_EXP_PD_LANDX_DEFER_REPACK:
            self._submit_deferred_kv_loads()
        if envs.QWEN4_EXP_PD_EARLY_POLL and self._kv_early_poll():
            if kvl_inwait.ACTIVE and kvl_inwait.poll_defer_on():
                # VLLM_TPU_KVL_OFFTHREAD: a rank whose copy has landed defers
                # its Raiden poll.
                kvl_inwait.poll_point(self._prev_copy_landed())
            self._early_poll_kv_connector(scheduler_output)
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
                    rows = self._async_spec_source_rows()
                    bound = rows * (1 + self.speculative_config.num_speculative_tokens)
                    if next_tokens_tpu.shape[0] < bound:
                        next_tokens_tpu = torch.nn.functional.pad(
                            next_tokens_tpu, (0, bound - next_tokens_tpu.shape[0])
                        )
                    elif next_tokens_tpu._base is not None:
                        # A full single chunk parks the flattened view of its
                        # source; the precompile warms a plain tensor, and a
                        # view input compiles another program per bucket.
                        next_tokens_tpu = next_tokens_tpu.clone()
                    # Same for the rejected counts the next step's
                    # _subtract_num_rejected_tokens reads by request
                    # position: one fixed length, however many chunks and
                    # rows this step had. The tail is never indexed.
                    if spec_num_rejected.shape[0] < rows:
                        spec_num_rejected = torch.nn.functional.pad(
                            spec_num_rejected, (0, rows - spec_num_rejected.shape[0])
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
            if w0_report is not None and copy_state is None:
                # pyrefly: ignore[missing-attribute]
                model_runner_output.w0 = w0_report.finish()

            async_output = async_output_types.QwenAsyncTPUModelRunnerOutput(
                model_runner_output=model_runner_output,
                copy_state=copy_state,
                discard_sampled_tokens_req_indices=discard_sampled_tokens_req_indices,
            )

        if self._pp_last_async_output:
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
