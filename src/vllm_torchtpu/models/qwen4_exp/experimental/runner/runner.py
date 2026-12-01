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
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from torch_tpu._internal.stream.streams import TpuEvent
from vllm.distributed import get_pcp_group
from vllm.distributed.kv_transfer import has_kv_transfer_group
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.outputs import ModelRunnerOutput

from vllm_torchtpu.gdn_pool_layout import PrefillCheckpointUnits
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4.deepseek_v4_indexer import (
    static_verify_q_len,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import RejectionSampler
from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadataBuilderContext,
    stage_h2d_upload,
)
from vllm_torchtpu.layers.core.sequence_layout import (
    DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR,
    SequenceLayoutKind,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen4_exp.experimental import envs
from vllm_torchtpu.models.qwen4_exp.experimental.compilation.direct_dispatch import (
    tpu_compile as _tpu_compile,
)
from vllm_torchtpu.models.qwen4_exp.experimental.runner import (
    steady_decode_metadata as steady_md,
)
from vllm_torchtpu.models.qwen4_exp.experimental.runner import verify
from vllm_torchtpu.runner import (
    greedy_top_tokens,
    prompt_logprobs,
    spec_boundary_state,
)
from vllm_torchtpu.runner.stage_timing import RunnerStageTiming, _PendingTiming
from vllm_torchtpu.runner.tpu_pooling import (
    StaticPoolerChunkOutput,
    unpack_static_pool_output,
)
from vllm_torchtpu.runner.tpu_runner import (
    TPUModelRunner,
    _compute_num_reqs_in_chunk,
    _get_padded_num_reqs_with_upper_limit,
    _get_padded_token_len,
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
    compiled_subtract_num_rejected_tokens,
)
from vllm_torchtpu.runner.vllm_v1.spec_decode.ngram_proposer import NgramProposer
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.dspark import DSparkProposer
from vllm_torchtpu.spec_decode.eagle3 import _static_shape_args
from vllm_torchtpu.spec_decode.proposer_registry import build_draft_proposer
from vllm_torchtpu.spec_decode.utils import (
    fit_rows,
    handoff_seed_tokens,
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


@dataclass
class SkipUnchangedTokenPaddingState(TokenPaddingState):
    """`TokenPaddingState` whose `update` skips the H2D for unchanged rows
    (#2651)."""

    _last_key: tuple[int, int] | None = None

    def update(self, local_valid_tokens: int, local_padded_tokens: int) -> None:
        """Write this rank's token padding mask."""
        key = (local_valid_tokens, local_padded_tokens)
        # The mask only ever changes here, so the same rows as the last write
        # leave it exact: skip the synchronous H2D.
        if self._last_key == key:
            return
        host = torch.zeros(self.local_padding_mask.shape[0], dtype=torch.bool)
        host[local_valid_tokens:local_padded_tokens] = True
        # Synchronous copy since the host tensor is temporary.
        self.local_padding_mask.copy_(host)
        self._last_key = key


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


class Qwen38Runner(TPUModelRunner):
    """`TPUModelRunner` with the Qwen3.8-Flash step changes (module docstring)."""

    def __init__(self, *args, **kwargs):
        # The adapter, draft proposer and compile cache key this model needs
        # are selected inside TPUModelRunner.__init__.
        from vllm_torchtpu.models.qwen4_exp.experimental import hooks

        hooks.register_runtime()
        super().__init__(*args, **kwargs)
        # #2723: stage timings are recorded only with a KV connector sink.
        self._stage_timing = SinkStageTiming(int(self._stage_timing._rank))
        # VLLM_TPU_STEADY_DECODE_METADATA: the previous chunk's reusable
        # batch-shape products (runner/steady_decode_metadata.py).
        self._steady_decode_cache = steady_md.SteadyDecodeMetadataCache()

    def _on_dynamo_reset(self) -> None:
        # VLLM_TPU_DIRECT_DISPATCH: the direct calls call graphs the reset
        # dropped (the served reference resets them with torch._dynamo).
        from ..compilation import direct_dispatch

        direct_dispatch.reset()

    def load_model(self) -> None:
        super().load_model()
        # #2651: the padding mask skips its upload when its rows are unchanged
        # (same mask tensor, so whatever captured it still reads it).
        # VLLM_TPU_TOKEN_PADDING_REUSE in the served reference.
        state = self._token_padding_state
        if state is not None and envs.VLLM_TPU_TOKEN_PADDING_REUSE:
            self._token_padding_state = SkipUnchangedTokenPaddingState(
                local_padding_mask=state.local_padding_mask
            )
            token_padding.set_padding_state(self._token_padding_state)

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
        # #2650: `capture_model` compiles the one-chunk spec tail right after
        # the boundary copies (VLLM_TPU_SPEC_TAIL_COMPILED).
        if envs.VLLM_TPU_SPEC_TAIL_COMPILED:
            self._precompile_spec_tail()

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

        if device == self.device and envs.VLLM_TPU_SAMPLING_PARAMS_REUSE:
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
        return (
            temps_cpu.unsqueeze(1).to(device, non_blocking=True),
            top_k_cpu.unsqueeze(1).to(device, non_blocking=True),
            top_p_cpu.unsqueeze(1).to(device, non_blocking=True),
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
        # the device-side gather in `_spec_seed_copies`.
        window = self._mamba_ckpt_window
        spec_seed = self.mamba_slot_read_offsets is not None and window > 1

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
            limit = self._bucket_len(num_groups * self.max_num_reqs)
            n = 8
            while n <= limit:
                src = torch.zeros(n, dtype=torch.long).to(offsets.device)
                dst = torch.zeros(n, dtype=torch.long).to(offsets.device)
                _rollback_offsets_seed_compiled(offsets, dst)
                _rollback_offsets_migrate_compiled(offsets, src, dst)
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
                    _spec_seed_rows_compiled(offsets, packed, split, out_len)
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

        assert drafts is not None, (
            "async spec substitution requires the eagle3 drafts proposed "
            "earlier in sample_tokens"
        )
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
    ) -> torch.Tensor:
        """VLLM_TPU_VERIFY_FUSED: a non-greedy chunk without a grammar verifies
        in one program (`_sample_spec_verify_fused`), as in the served
        reference. Chunks with min_tokens rows or chunk processors (absent
        from the reference) and every other chunk take the shared path."""
        if (
            envs.VLLM_TPU_VERIFY_FUSED
            and not top_tokens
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
        if not (self._is_async_drafter and envs.VLLM_TPU_VERIFY_FUSED):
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
        return cache.lookup(key), key, num_draft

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
            zero_padded=envs.VLLM_TPU_ZERO_PADDED_SEQ_LENS,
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
            request_major_input_ids = request_major_input_ids_cpu_padded.to(
                self.device, non_blocking=True
            )
        if zero_pad_tail:
            # Zero out to avoid spurious values from prev iteration.
            self.input_ids_cpu[
                total_num_scheduled_tokens:padded_total_num_scheduled_tokens
            ] = 0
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
                for i in range(num_reqs):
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
            seq_lens, self.position_ids = compiled_subtract_num_rejected_tokens(
                seq_lens,
                self.position_ids,
                self._pre_async_results.spec_decode_num_rejected_tokens,
                *subtract_idx,
            )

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
                logits_indices = logits_indices_cpu.to(self.device, non_blocking=True)
            else:
                # Indices at which we sample (positions of last token in the
                # sequence). Padded to avoid recompiling when `num_reqs` varies.
                logits_indices = (
                    self.query_start_loc_cpu[1 : padded_num_reqs + 1] - 1
                ).to(self.device, non_blocking=True)

            if self.mamba_slot_read_offsets is None:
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
                    # The same two views every step the upload is reused, so
                    # VLLM_TPU_STEADY_METADATA_REUSE sees unchanged inputs.
                    self._cached_comb_views = (
                        self._cached_comb_dev[0:3],
                        self._cached_comb_dev[3:6],
                    )
                request_distribution, mamba_request_distribution = (
                    self._cached_comb_views
                )
            else:
                combined_device = combined.to(self.device, non_blocking=True)
                request_distribution = combined_device[0:3]
                mamba_request_distribution = combined_device[3:6]
        assert request_distribution is not None

        prefill_ckpt_offsets = None
        if self._prefill_ckpt_units is not None:
            # Always pass an offsets tensor (including all-zeros during decode)
            # to keep the GDN op signature static across steps.
            assert self._prefill_ckpt_offsets_cpu is not None
            prefill_ckpt_offsets = self._upload_unless_unchanged(
                "prefill_ckpt_offsets",
                self._prefill_ckpt_offsets_cpu[:target_num_reqs],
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
            for logits, num_reqs, md, mamba_indices, boundary_plan in zip(
                state.logits_list,
                state.num_reqs_list,
                state.spec_decode_metadata_list,
                mamba_idx_list,
                boundary_plans,
            ):
                cur_end_idx = cur_start_idx + num_reqs
                if md is not None:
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
                            min_toks,
                        )
                    combined_selected_tokens.append(next_tokens)
                    combined_selected_tokens_real_lens.append(num_reqs)
                    next_tokens_per_chunk.append(next_tokens)
                    if self._fused_read_offsets_applied:
                        read_offsets = self._fused_row_offsets
                    else:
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
                    logprobs=logprobs_chunks,
                )

        # The previous step's sampled-token copy completes only behind this
        # step's forward, so waiting on it here holds the draft's host-side
        # preparation and launch until the forward finishes. Nothing the
        # draft reads depends on the rollback it feeds (the draft seeds on
        # device; host tokens are read for partial prefills only, i.e. from
        # the prompt), so wait after the launch instead. With a KV connector
        # keep the early wait: the save below relies on it.
        defer_prev_wait = (
            self.scheduler_config.async_scheduling and not has_kv_transfer_group()
        )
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
                # Snapshot of the req_id_to_index for the VLLM scheduler.
                req_id_to_index=dict(self.input_batch.req_id_to_index),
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
