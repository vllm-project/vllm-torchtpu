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
# pyrefly: ignore-errors
"""Qwen3.8-Flash runner steps as generic runner hooks (`ModelHooks`).

`RunnerSteps` is mixed into the model adapter (`inputs.Qwen4ExpAdapter`),
which `hooks.register_runtime` registers for the Qwen4Exp architectures; the
runner is the stock `TPUModelRunner`. The generic runner optimizations the
served profiles use are default-off `SharedFeatures` fields this directory
turns on (`plan.shared_features`); what stays here is model-owned:

- candidate sampling over the LM head's vocab shards (`on_load`,
  `verify_logits`, `sample_verify_chunk`, `precompile`);
- the fused verify program and its read-offset scatter (`sample_verify_chunk`);
- the megakernel driver (`on_load`, `before_capture`, `try_forward`,
  `warmup_failure_is_fatal`) and the warmup flag (`after_warmup`);
- the GDN tail-fold prefill checkpoint units (`on_kv_cache_config`);
- the token padding mask switches (`SkipUnchangedTokenPaddingState`);
- the one-shot TP all-reduce (`get_model_all_reduce`).
"""

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from vllm.distributed import get_pcp_group
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_torchtpu.compilation import decorators
from vllm_torchtpu.gdn_pool_layout import PrefillCheckpointUnits
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.sample.candidate_sampling import (
    shard_width_supported,
)
from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState
from vllm_torchtpu.layers.core.attention_metadata import retain_h2d_source
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.megakernel import adapter as megakernel_adapter
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.errors import (
    MegakernelConfigError,
    MegakernelSetupError,
)
from vllm_torchtpu.models.qwen4_exp.experimental.runner import (
    candidate,
    verify,
)
from vllm_torchtpu.models.qwen4_exp.experimental.runner import (
    main_features as model_features,
)
from vllm_torchtpu.models.qwen4_exp.experimental.sample.candidate_sampling import (
    VocabShardLogits,
)
from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.eagle3 import (
    Eagle3Proposer as FolderEagle3Proposer,
)
from vllm_torchtpu.runner import (
    greedy_top_tokens,
    token_id_logprobs,
)
from vllm_torchtpu.runner.candidate_sampling import CANDIDATE_WIDTHS
from vllm_torchtpu.runner.model_adapters import ForwardInputs, ModelHooks, VerifyChunk
from vllm_torchtpu.runner.tpu_runner import (
    _get_padded_token_len,
)
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_torchtpu.runner.speculative_decoding_manager import (
        SpecDecodeMetadata,
    )
from .. import plan

# Not set by any served agentx config: the reference default.
# Not set by any served agentx config: the reference default.
VLLM_TPU_MK_ALLOW_FALLBACK = False

logger = init_logger(__name__)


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
      host build and a synchronous H2D."""

    _last_key: tuple[int, int] | None = None

    def update(self, local_valid_tokens: int, local_padded_tokens: int) -> None:
        """Write this rank's token padding mask."""
        key = (local_valid_tokens, local_padded_tokens)
        if plan.value("VLLM_TPU_PREFLAT_FWD_ARGS") and self._preflat_swap(key):
            return
        if "_preflat_base" in self.__dict__:
            self._preflat_restore()
        if plan.value("VLLM_TPU_TOKEN_PADDING_REUSE"):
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
        key = (local_valid_tokens, local_padded_tokens)
        if plan.value("VLLM_TPU_PREFLAT_FWD_ARGS") and self._preflat_swap(key):
            return
        if "_preflat_base" in self.__dict__:
            self._preflat_restore()
        if plan.value("VLLM_TPU_TOKEN_PADDING_REUSE"):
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


class RunnerSteps(ModelHooks):
    """The model's runner steps as `ModelHooks` (mixed into the model
    adapter, `inputs.Qwen4ExpAdapter`): what `TPUModelRunner` does not own for
    this model. The generic runner optimizations the served profiles use are
    `SharedFeatures` fields this directory turns on (`plan.shared_features`)."""

    runner: Any

    def _init_runner_steps(self) -> None:
        # VLLM_TPU_CANDIDATE_SAMPLING: the LM head whose vocab shards feed
        # the candidate verify program and this rank's [start, end) shard
        # bounds (int32, device); None keeps the gathered-logits path.
        self._candidate_head: torch.nn.Module | None = None
        self._candidate_bounds: torch.Tensor | None = None
        # VLLM_TPU_CANDIDATE_VERIFY_SEED: the drafter chunk of the verify
        # chunk being sampled (sample_verify_chunk).
        self._verify_seed_chunk = None
        # VLLM_TPU_VERIFY_FUSED_READ_OFFSETS: the chunk's mamba slot groups and
        # request count for the fused verify, whether it already scattered the
        # read offsets, and the offsets it scattered.
        self._fused_read_offsets: tuple = (None, 0)
        self._fused_read_offsets_applied = False
        self._fused_row_offsets: torch.Tensor | None = None
        # (scheduler output, the candidates per shard its verify chunks
        # sample from, or None for the full logits).
        self._candidates_step: tuple = (None, None)
        # VLLM_TPU_MEGAKERNEL: the Qwen3.8 megakernel driver (on_load). The
        # adapter owns it: `runner._megakernel` is the shared megakernel
        # adapter's slot, which the runner and worker call with that
        # adapter's interface.
        self._megakernel = None
        # Set once capture_model has warmed every program (after_warmup);
        # read by the megakernel's check modes and self-checks.
        self.runner.warmup_done = False

    # --- ModelHooks -----------------------------------------------------------

    def get_model_all_reduce(self, runner):
        """The served reference's one-shot TP all-reduce
        (VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS), else None."""
        from ..oneshot_all_reduce import model_all_reduce

        return model_all_reduce()

    def on_load(self, runner) -> None:
        if (
            plan.value("VLLM_TPU_CANDIDATE_SAMPLING")
            and runner._pp_is_last
            and not runner.is_pooling_model
        ):
            self._init_candidate_sampling()
        # VLLM_TPU_MEGAKERNEL: the Qwen3.8 megakernel driver, or None (the
        # runtime and its driver are imported only when the megakernel is
        # requested).
        from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import (
            runtime as megakernel_runtime,
        )

        self._megakernel = megakernel_runtime.maybe_create(runner)
        # This directory's driver replaces the shared megakernel adapter's.
        runner._megakernel = None
        # #2651: the padding mask skips its upload when its rows are unchanged
        # (same mask tensor, so whatever captured it still reads it).
        state = runner._token_padding_state
        if state is not None and (
            plan.value("VLLM_TPU_TOKEN_PADDING_REUSE")
            or plan.value("VLLM_TPU_PREFLAT_FWD_ARGS")
            or plan.value("VLLM_TPU_MTP_DRAFT_PADDING_MASK")
        ):
            runner._token_padding_state = SkipUnchangedTokenPaddingState(
                local_padding_mask=state.local_padding_mask,
                sequence_parallel_rank=state.sequence_parallel_rank,
                sequence_parallel_size=state.sequence_parallel_size,
            )
            token_padding.set_padding_state(runner._token_padding_state)

    def before_capture(self, runner) -> None:
        # The megakernel binds to the KV pools and compiles its programs
        # before the stock precompile, once the token buckets are final.
        if self._megakernel is not None:
            self._megakernel.bind_and_warmup(runner)

    def after_warmup(self, runner) -> None:
        # Warmup (dummy runs, spec-decode warmup requests) is over: steps from
        # here on serve real requests.
        runner.warmup_done = True

    def try_forward(self, runner, inputs: ForwardInputs) -> tuple | None:
        megakernel = self._megakernel
        if megakernel is None:
            return None
        if megakernel_adapter.is_suppressed(runner):
            # Dummy, precompile and profile forwards (`TPUModelRunner._dummy_run`
            # and the adapter's `_dummy_forward`) run the stock model, as the
            # shared megakernel adapter does: the driver would otherwise read
            # the last real step's verify state off the runner. Draft step 0
            # takes the MK call only right after a whole-step target forward,
            # which this forward is not.
            runner._mk_whole_step = False
            return None
        extra = (
            {"model_kwargs": inputs.model_kwargs}
            if getattr(megakernel, "takes_model_kwargs", False)
            else {}
        )
        hit, out = megakernel.try_forward(
            runner,
            inputs.input_ids,
            inputs.positions,
            inputs.inputs_embeds,
            inputs.intermediate_tensors,
            **extra,
        )
        if not hit:
            return None
        # A driver may return (hidden_states, aux_hidden_states).
        if isinstance(out, tuple) and len(out) == 2:
            return out
        return out, None

    def warmup_failure_is_fatal(
        self, runner, exc: Exception, *, will_retry: bool = False
    ) -> bool:
        # A requested MK program failed (compile or run): fatal unless
        # VLLM_TPU_MK_ALLOW_FALLBACK=1. "Continuing" served a dead draft
        # (all requests failed after the warmup swallowed it).
        return isinstance(
            exc, (MegakernelSetupError, MegakernelConfigError)
        ) and not bool(VLLM_TPU_MK_ALLOW_FALLBACK)

    def on_kv_cache_config(self, runner, kv_cache_config) -> None:
        self._tail_fold_prefill_units(kv_cache_config)

    def sample_verify_chunk(self, runner, chunk: VerifyChunk):
        """VLLM_TPU_VERIFY_FUSED: a non-greedy chunk without a grammar verifies
        in one program (`_sample_spec_verify_fused`). Chunks with min_tokens
        rows or chunk processors and every other chunk take the stock path.
        VLLM_TPU_CANDIDATE_SAMPLING: a chunk whose logits stayed vocab-shard
        local verifies from per-shard candidates. With
        VLLM_TPU_VERIFY_FUSED_READ_OFFSETS the read offsets the program
        scattered come back with the tokens."""
        self._fused_read_offsets = (chunk.mamba_indices, chunk.num_reqs)
        self._fused_read_offsets_applied = False
        self._verify_seed_chunk = chunk.draft_chunk
        try:
            tokens = self._sample_owned_verify_chunk(chunk)
        finally:
            self._verify_seed_chunk = None
        if tokens is None:
            return None
        if self._fused_read_offsets_applied and chunk.mamba_indices is not None:
            return tokens, self._fused_row_offsets
        return tokens

    def _sample_owned_verify_chunk(self, chunk: VerifyChunk) -> torch.Tensor | None:
        logits, md = chunk.logits, chunk.md
        if isinstance(logits, VocabShardLogits):
            assert md.draft_token_ids is not None
            return self._sample_spec_verify_candidate_chunk(
                logits,
                md,
                chunk.scheduler_output,
                chunk.cur_start_idx,
                chunk.cur_end_idx,
                chunk.sampling_generator,
            )
        min_toks = chunk.min_toks
        if (
            plan.value("VLLM_TPU_VERIFY_FUSED")
            and not chunk.top_tokens
            and not chunk.all_greedy
            and chunk.grammar_output is None
            and logits.device.type == "tpu"
            and not chunk.processors
            and not (
                min_toks
                and any(chunk.cur_start_idx <= i < chunk.cur_end_idx for i in min_toks)
            )
        ):
            assert md.draft_token_ids is not None
            return self._sample_spec_verify_fused(
                logits,
                md,
                chunk.cur_start_idx,
                chunk.cur_end_idx,
                chunk.sampling_generator,
            )
        return None

    def verify_logits(
        self,
        runner,
        scheduler_output,
        hidden_states,
        logits_indices,
        md=None,
        cur_start_idx=0,
        cur_end_idx=0,
    ):
        """VLLM_TPU_CANDIDATE_SAMPLING: this rank's vocab shard only; the
        verify program exchanges per-shard candidates instead of the full
        logits. Takes the shared hook's ``md`` and row range, which it does
        not need."""
        step, width = self._candidates_step
        if step is not scheduler_output:
            width = self._step_width(scheduler_output)
            self._candidates_step = (scheduler_output, width)
        if width is None:
            return None
        if self._verify_projects_logits(hidden_states, logits_indices):
            return VocabShardLogits(None, width, hidden_states, logits_indices)
        return VocabShardLogits(
            self.compute_selected_local_logits(hidden_states, logits_indices), width
        )

    def precompile(self, runner) -> None:
        self._precompile_verify_programs()
        self._precompile_local_logits()

    def _precompile_local_logits(self) -> None:
        """VLLM_TPU_CANDIDATE_SAMPLING: the vocab-shard local logits at the
        shapes `_precompile_compute_selected_logits` warms the gathered ones
        (and, with warm_spec_logits_lengths, every verify logits length)."""
        if self._candidate_bounds is None:
            return
        runner = self.runner
        hsize = runner.model_config.get_hidden_size()
        lengths: list[tuple[int, int]] = []
        for num_tokens in runner.num_tokens_paddings:
            for num_reqs in runner.num_reqs_paddings:
                lengths.append((num_tokens, num_reqs))
                if num_reqs >= min(num_tokens, runner.max_num_reqs):
                    break
        if (
            runner.speculative_config is not None
            and model_features.current().warm_spec_logits_lengths
        ):
            k = runner.speculative_config.num_speculative_tokens
            max_logits_len = _get_padded_token_len(
                runner.num_tokens_paddings,
                min(runner.max_num_reqs * (k + 1), runner.num_tokens_paddings[-1]),
            )
            warmed = set(runner.num_reqs_paddings)
            for length in runner.num_tokens_paddings:
                if length > max_logits_len or length in warmed:
                    continue
                for num_tokens in runner.num_tokens_paddings:
                    if num_tokens >= length:
                        lengths.append((num_tokens, length))
        with runner._precompile_timed("compute_selected_local_logits"):
            for num_tokens, rows in lengths:
                dummy_hidden = torch.zeros(
                    (num_tokens, hsize), dtype=runner._hidden_states_dtype
                ).to(runner.device)
                indices = torch.zeros(rows, dtype=torch.int32).to(runner.device)
                synchronize_tensors(
                    self.compute_selected_local_logits(dummy_hidden, indices)
                )

    # --- the model's verify programs ------------------------------------------

    def _tail_fold_prefill_units(self, kv_cache_config: "KVCacheConfig") -> None:
        """VLLM_TPU_MAMBA_TAIL_FOLD: the pooled Mamba specs request the internal
        prefill checkpoint (`mamba_tail_fold.with_prefill_checkpoint`) also
        where the shared gate (`prefill_checkpoint_enabled`) keeps it off, e.g.
        with a fold unit finer than the Mamba block; the engine core then
        reserves the checkpoint blocks, so place the checkpoints with its units
        (the shared method's body past that gate)."""
        if self.runner._prefill_ckpt_units is not None or not plan.value(
            "VLLM_TPU_MAMBA_TAIL_FOLD"
        ):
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
        speculative_config = self.runner.vllm_config.speculative_config
        num_hash_lookahead_tokens = self.runner.vllm_config.num_hash_lookahead_tokens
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
        self.runner._prefill_ckpt_units = units
        self.runner._prefill_ckpt_offsets_cpu = torch.zeros(
            self.runner.max_num_reqs,
            dtype=torch.int32,
            device="cpu",
            pin_memory=PIN_MEMORY,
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

    def _precompile_verify_programs(self) -> None:
        """The fused verify program (VLLM_TPU_VERIFY_FUSED) and the candidate
        verify at every (padded_logits_length, padded_num_reqs) bucket the
        shared verify sweep warms."""
        if not self.runner._is_async_drafter or not (
            plan.value("VLLM_TPU_VERIFY_FUSED") or self._candidate_bounds is not None
        ):
            return
        assert self.runner.speculative_config is not None
        k = self.runner.speculative_config.num_speculative_tokens
        max_logits_len = _get_padded_token_len(
            self.runner.num_tokens_paddings,
            min(
                self.runner.max_num_reqs * (k + 1), self.runner.num_tokens_paddings[-1]
            ),
        )
        with self.runner._precompile_timed("verify_fused"):
            for num_tokens in self.runner.num_tokens_paddings:
                if num_tokens > max_logits_len:
                    break
                # dtypes mirror get_spec_decode_metadata.
                dummy_logits = torch.zeros(
                    (num_tokens, self.runner.vocab_size),
                    dtype=self.runner._hidden_states_dtype,
                ).to(self.runner.device)
                draft_token_ids = torch.zeros(num_tokens, dtype=torch.int32).to(
                    self.runner.device
                )
                target_logits_indices = torch.zeros(num_tokens, dtype=torch.int32).to(
                    self.runner.device
                )
                segment_ids = torch.zeros(num_tokens, dtype=torch.int64).to(
                    self.runner.device
                )
                group_indices = torch.zeros(num_tokens, dtype=torch.int32).to(
                    self.runner.device
                )
                warm_accept_u = torch.zeros(num_tokens, dtype=torch.float32).to(
                    self.runner.device
                )
                warm_recover_u = torch.zeros(
                    (num_tokens, self.runner.vocab_size), dtype=torch.float32
                ).to(self.runner.device)
                for num_reqs in self.runner.num_reqs_paddings:
                    if not self.runner._spec_verify_bucket_reachable(
                        num_tokens, num_reqs
                    ):
                        continue
                    if plan.value("VLLM_TPU_VERIFY_FUSED"):
                        self._precompile_verify_fused(
                            dummy_logits,
                            torch.zeros(num_reqs, dtype=torch.int32).to(
                                self.runner.device
                            ),
                            target_logits_indices,
                            draft_token_ids,
                            torch.zeros(num_reqs, dtype=torch.int32).to(
                                self.runner.device
                            ),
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
                            torch.zeros(num_reqs, dtype=torch.int32).to(
                                self.runner.device
                            ),
                            target_logits_indices,
                            torch.zeros(num_reqs, dtype=torch.int32).to(
                                self.runner.device
                            ),
                            segment_ids,
                            group_indices,
                        )
                    if num_reqs >= min(num_tokens, self.runner.max_num_reqs):
                        break

    def _init_candidate_sampling(self) -> None:
        """Arms candidate verify sampling when the LM head's vocab shards are
        contiguous equal slices of an untouched vocabulary (the full-vocab
        fallback inside the program concatenates them)."""
        reason = None
        head = None
        owner = None
        si = None
        if self.runner.speculative_config is None:
            reason = "no speculative decoding"
        elif self.runner.lora_config is not None:
            reason = "LoRA"
        else:
            try:
                owner = greedy_top_tokens.resolve_head_owner(
                    self.runner.model, self.runner._dp_lockstep_enabled()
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
            elif not all(
                shard_width_supported(width, kc) for kc, _ in CANDIDATE_WIDTHS
            ):
                reason = f"vocab shard of {width} columns"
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
        assert head is not None and si is not None
        self._candidate_head = head
        self._candidate_bounds = torch.tensor(
            [si.org_vocab_start_index, si.org_vocab_end_index], dtype=torch.int32
        ).to(self.runner.device)
        logger.info(
            "VLLM_TPU_CANDIDATE_SAMPLING: on | vocab %d over %d shards, "
            "candidates per shard by the step's largest top_k: %s",
            head.org_vocab_size,
            head.tp_size,
            ", ".join(f"{kc} for top_k <= {cap}" for kc, cap in CANDIDATE_WIDTHS),
        )

    def _step_width(self, scheduler_output: "SchedulerOutput") -> int | None:
        """The candidates per shard this step's non-greedy verify chunks
        sample from, as the shared `candidate_sampling.step_width` picks it:
        the narrowest of CANDIDATE_WIDTHS whose top_k cap holds every sampled
        request's top_k. None for the full logits: all greedy, a sampled
        request without top_k or above every cap, or what needs the full
        logits: logprobs (top-n or token-id), grammar, min_tokens masking or
        a thinking budget (the candidate path applies neither)."""
        runner = self.runner
        batch = runner.input_batch
        thinking = runner._thinking_budget
        if (
            self._candidate_bounds is None
            or batch.all_greedy
            or batch.max_num_logprobs is not None
            or token_id_logprobs.has_active(batch.logprob_token_ids)
            or scheduler_output.has_structured_output_requests
            or runner._min_tokens.any_in(batch.req_id_to_index)
            or (
                thinking is not None
                and any(r in batch.req_id_to_index for r in thinking.requests)
            )
        ):
            return None
        n = self.runner.input_batch.num_reqs
        # The numpy views of the host sampling arrays: a few us per step
        # where the CPU tensor ops cost tens.
        temps = self.runner.input_batch.temperature_cpu[:n]
        top_k = self.runner.input_batch.top_k_cpu[:n][temps != 0]
        if not (top_k >= 1).all():
            return None
        max_top_k = int(top_k.max()) if top_k.size else 0
        for kc, cap in CANDIDATE_WIDTHS:
            if max_top_k <= cap:
                logger.info_once(
                    "VLLM_TPU_CANDIDATE_SAMPLING: a verify step sampled from "
                    "vocab-shard candidates"
                )
                return kc
        return None

    def _local_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's [rows, vocab shard] logits: the LM head projection that
        LogitsProcessor all-gathers (scale 1, no soft cap, no bias, checked
        at arming). Padding columns past the vocab are masked by the bounds
        inside the candidate program."""
        head = self._candidate_head
        assert head is not None
        return head.quant_method.apply(head, hidden_states, bias=None)

    @decorators.tpu_compile
    def compute_selected_local_logits(
        self, hidden_states: torch.Tensor, indices_do_sample: torch.Tensor
    ) -> torch.Tensor:
        selected = torch.index_select(hidden_states, 0, indices_do_sample)
        return self._local_logits(selected)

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
        assert self.runner.rejection_sampler is not None
        assert self.runner.speculative_config is not None
        padded_num_reqs = md.bonus_logits_indices.shape[0]
        vocab = logits.shape[-1]
        # [padded_num_reqs, 1] each: bonus_logits_indices gives the row count
        # and the device.
        temps, top_k, top_p = self.runner._build_padded_sampling_params(
            cur_start_idx, cur_end_idx, md.bonus_logits_indices, temp_dtype=logits.dtype
        )
        topk_candidates = self.runner._sampler_topk_candidates(
            cur_start_idx, cur_end_idx, None
        )
        flat_u = None
        if plan.value("VLLM_TPU_VERIFY_ONE_DRAW"):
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
            if not getattr(self.runner, "_verify_one_draw_logged", False):
                self.runner._verify_one_draw_logged = True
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
            self.runner.rejection_sampler.synthetic_conditional_rates,
            self.runner.speculative_config.num_speculative_tokens,
            self.runner.rejection_sampler.synthetic_mode,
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
            plan.value("VLLM_TPU_VERIFY_FUSED_READ_OFFSETS")
            and self.runner.mamba_slot_read_offsets is not None
            and bool(ro_groups)
            and model_features.current().fused_read_offset_update
            and self.runner.mamba_slot_read_offsets.device.type == "tpu"
        )
        if not fold_ro:
            return fn(*args)
        out, row_offsets = fn(*args, self.runner._num_reqs_tensor(ro_num_reqs))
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
        ).to(self.runner.mamba_slot_read_offsets.dtype)
        self._fused_row_offsets = vals
        if len(groups) > 1:
            idx = torch.cat(groups, dim=0).long()
            vals = vals.repeat(len(groups))
        else:
            idx = groups[0].long()
        self.runner.mamba_slot_read_offsets.index_put_((idx,), vals)
        self._fused_read_offsets_applied = True
        return out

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
        assert self.runner.rejection_sampler is not None
        assert self.runner.speculative_config is not None
        num_reqs = bonus_logits_indices.shape[0]
        temps = torch.ones((num_reqs, 1), dtype=dummy_logits.dtype).to(
            self.runner.device
        )
        top_k = torch.zeros((num_reqs, 1), dtype=torch.int32).to(self.runner.device)
        top_p = torch.ones((num_reqs, 1), dtype=torch.float32).to(self.runner.device)
        candidates = [0]
        if blocks := self.runner._topk_candidate_blocks():
            candidates.append(blocks)
        # With the read-offset fold on, only the num_reqs variant runs.
        fold_ro = bool(
            plan.value("VLLM_TPU_VERIFY_FUSED_READ_OFFSETS")
            and self.runner.mamba_slot_read_offsets is not None
            and model_features.current().fused_read_offset_update
        )
        if plan.value("VLLM_TPU_VERIFY_ONE_DRAW"):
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
                ).to(self.runner.device),
            )
        else:
            fn = verify._verify_fused_compiled
            bonus_u = torch.zeros(
                (num_reqs, self.runner.vocab_size), dtype=torch.float32
            ).to(self.runner.device)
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
                self.runner.rejection_sampler.synthetic_conditional_rates,
                self.runner.speculative_config.num_speculative_tokens,
                self.runner.rejection_sampler.synthetic_mode,
                topk_candidates,
                verify.sampler_candidates_only(topk_candidates),
            )
            if fold_ro:
                synchronize_tensors(fn(*args, self.runner._num_reqs_tensor(1)))
            else:
                synchronize_tensors(fn(*args))

    def _candidate_sampling_params(
        self,
        cur_start_idx: int,
        cur_end_idx: int,
        padded_num_reqs: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`TPUModelRunner._padded_sampling_params` with top_k 1 (not 0) on the
        padding rows: the candidate draw needs a cutoff on every row. Same memo
        (its own slot), uploads and reuse slots as the shared helper; the
        temperature and top_p slots are the shared ones (same values)."""
        runner = self.runner
        features = model_features.current()
        ib = runner.input_batch
        s, e = cur_start_idx, cur_end_idx
        memo = slot = values = None
        if features.sampling_params_memo:
            slot = (s, e, padded_num_reqs, dtype, str(device), 1)
            values = (
                ib.temperature_cpu[s:e].tobytes(),
                ib.top_k_cpu[s:e].tobytes(),
                ib.top_p_cpu[s:e].tobytes(),
            )
            memo = runner.__dict__.setdefault("_sampling_params_memo", {})
            hit = memo.get(slot)
            if hit is not None and hit[0] == values:
                return hit[1]
        num_active_reqs = e - s
        temps_cpu = torch.ones(padded_num_reqs, dtype=dtype)
        top_k_cpu = torch.ones(padded_num_reqs, dtype=torch.int32)
        top_p_cpu = torch.ones(padded_num_reqs, dtype=torch.float32)
        temps_cpu[:num_active_reqs].copy_(ib.temperature_cpu_tensor[s:e])
        active_top_k = ib.top_k_cpu_tensor[s:e]
        top_k_cpu[:num_active_reqs].copy_(
            torch.where(
                active_top_k >= runner.vocab_size,
                torch.zeros_like(active_top_k),
                active_top_k,
            )
        )
        top_p_cpu[:num_active_reqs].copy_(ib.top_p_cpu_tensor[s:e])
        out: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        if features.sampling_params_reuse and device.type == runner.device.type:
            # Blocking copies, as in the shared helper (after the input fence).
            out = (
                runner._upload_unless_unchanged(
                    f"sampling_temps_{s}",
                    temps_cpu.unsqueeze(1),
                    non_blocking=False,
                    values=temps_cpu.float().numpy().tobytes(),
                ),
                runner._upload_unless_unchanged(
                    f"sampling_top_k_{s}_p1",
                    top_k_cpu.unsqueeze(1),
                    non_blocking=False,
                ),
                runner._upload_unless_unchanged(
                    f"sampling_top_p_{s}",
                    top_p_cpu.unsqueeze(1),
                    non_blocking=False,
                ),
            )
        else:
            hosts = (
                temps_cpu.unsqueeze(1),
                top_k_cpu.unsqueeze(1),
                top_p_cpu.unsqueeze(1),
            )
            # The runner keeps each host source until a staging fence covers
            # its non-blocking copy (these locals go out of scope on return).
            for host in hosts:
                retain_h2d_source(runner, host)
            out = cast(
                "tuple[torch.Tensor, torch.Tensor, torch.Tensor]",
                tuple(host.to(device, non_blocking=True) for host in hosts),
            )
        if memo is not None:
            if len(memo) > 16:
                memo.clear()
            memo[slot] = (values, out)
        return out

    def _sample_spec_verify_candidates(
        self,
        local_logits: torch.Tensor | None,
        width: int,
        md: "SpecDecodeMetadata",
        cur_start_idx: int,
        cur_end_idx: int,
        sampling_generator: torch.Generator | None,
        read_offsets: tuple | None = None,
        hidden_rows: tuple[torch.Tensor, torch.Tensor] | None = None,
        seed_args: tuple | None = None,
    ) -> torch.Tensor | tuple:
        """`_sample_spec_verify_chunk` for a non-greedy step from this rank's
        logits shard: the same distributions, drawn over the ``width``
        largest logits of every shard, merged to as many
        (layers/core/candidate_sampling.py); the draws differ from the
        gathered-logits path. With `read_offsets` (see
        `_candidate_read_offsets`) the program also scatters the chunk's
        mamba read offsets and returns them after the tokens; with
        `hidden_rows` = (hidden states, logits indices) in place of
        `local_logits` it also projects the logits
        (VLLM_TPU_CANDIDATE_VERIFY_LOGITS); with `seed_args` (the drafter's
        `verify_seed_args`) it also returns the fused async seed's outputs
        (VLLM_TPU_CANDIDATE_VERIFY_SEED)."""
        assert self.runner.rejection_sampler is not None
        assert self.runner.speculative_config is not None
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
        temps, top_k, top_p = self._candidate_sampling_params(
            cur_start_idx, cur_end_idx, num_bonus, dtype_source.dtype, device
        )
        # One draw for the bonus, accept and recover uniforms and the key of
        # the full-vocabulary draws (a step whose candidates are not exact:
        # ties at the cutoff that fill the merged candidates).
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
        synthetic = self.runner.rejection_sampler.synthetic_mode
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
            self.runner.rejection_sampler.synthetic_conditional_rates
            if synthetic
            else None,
            u,
            self.runner.speculative_config.num_speculative_tokens,
        )
        if read_offsets is None and hidden_rows is None and seed_args is None:
            return candidate._candidate_verify_program(
                head.org_vocab_size, width, synthetic
            )(*args)
        ro_args: tuple = (None, None, None)
        if read_offsets is not None:
            # VLLM_TPU_CANDIDATE_VERIFY_RO: `read_offsets` is (buffer, slot
            # groups, rows).
            buffer, groups, rows = read_offsets
            ro_args = (buffer, list(groups), self.runner._num_reqs_tensor(rows))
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
            head.org_vocab_size, width, synthetic
        )(*ro_args, *logits_args, *(seed_args or (None,) * 7)[1:], *args)

    def _folder_async_drafter(self) -> FolderEagle3Proposer | None:
        """The async drafter when it is this folder's EAGLE/MTP proposer, the
        only one with a seed the verify program can fold
        (`verify_seed_args`, `async_seed_warm_args`, `stash_verify_seed`);
        None for core's proposers. The folder proposer becomes the
        registered drafter with #3218 (on #3380); until then this is None and
        the drafter runs its own seed."""
        if not self.runner._is_async_drafter:
            return None
        drafter = self.runner._async_drafter
        return drafter if isinstance(drafter, FolderEagle3Proposer) else None

    def _candidate_seed_args(
        self, md: "SpecDecodeMetadata", scheduler_output: "SchedulerOutput"
    ) -> tuple | None:
        """VLLM_TPU_CANDIDATE_VERIFY_SEED: the drafter's fused async seed
        arguments for this verify chunk (`self._verify_seed_chunk`, set by
        sample_tokens), or None to leave the seed to the drafter. Folded only
        with the in-program LM head projection, so the verify warmup's keys
        cover it."""
        # Set on these steps (the adapter) by sample_verify_chunk, not on the
        # runner.
        chunk = self._verify_seed_chunk
        if not plan.value("VLLM_TPU_CANDIDATE_VERIFY_SEED") or chunk is None:
            return None
        drafter = self._folder_async_drafter()
        if drafter is None:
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
        cached = self.runner.__dict__.get("_partial_requests")
        if cached is not None and cached[0] is scheduler_output:
            return cached[1]
        out = []
        req_ids = self.runner.input_batch.req_ids[: self.runner.input_batch.num_reqs]
        for i, req_id in enumerate(req_ids):
            req_state = self.runner.requests[req_id]
            seq_len = (
                req_state.num_computed_tokens
                + scheduler_output.num_scheduled_tokens[req_id]
            )
            if seq_len < req_state.num_tokens:
                out.append(i)
        self.runner._partial_requests = (scheduler_output, out)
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
            plan.value("VLLM_TPU_CANDIDATE_VERIFY_LOGITS")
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
        recorded = self.runner.__dict__.get("_ro_group_shapes", {})
        shapes = set().union(*recorded.values())
        if self.runner._unified_kv_layout:
            mamba_groups = {
                group.metadata_builders[0].kv_cache_group_id
                for group_list in self.runner.attn_groups
                for group in group_list
                if group.metadata_builders[0].is_mamba_group
            }
            capacities = (
                self.runner.num_reqs_max_model_len,
                self.runner.num_reqs_most_model_len,
            )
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
            not plan.value("VLLM_TPU_CANDIDATE_VERIFY_RO")
            or not model_features.current().fused_read_offset_update
            or self.runner.mamba_slot_read_offsets is None
            or self.runner.mamba_slot_read_offsets.device.type != "tpu"
            or not groups
        ):
            return None
        if not self.runner.__dict__.get("_ro_shapes_logged"):
            self.runner._ro_shapes_logged = True
            logger.info(
                "CANDIDATE_VERIFY_RO serving slot groups: %d x %s",
                len(groups),
                sorted({tuple(g.shape) for g in groups}),
            )
        return self.runner.mamba_slot_read_offsets, groups, rows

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
        out = self._sample_spec_verify_candidates(
            logits.local,
            logits.width,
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
            # seed_args come from the folder proposer (_candidate_seed_args).
            self.runner._async_drafter.stash_verify_seed(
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
        one (padded_logits_length, padded_num_reqs) bucket, at every width of
        CANDIDATE_WIDTHS."""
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
            dtype=self.runner._hidden_states_dtype,
        ).to(self.runner.device)
        # Each program variant serving can run at this bucket: the folded
        # LM head projection (one hidden row per logits row) and the folded
        # read-offset scatter at every slot-group shape set a verify chunk
        # can hand it (into a scratch copy, so warmup leaves the live
        # offsets untouched).
        projections: list = [None]
        if plan.value("VLLM_TPU_CANDIDATE_VERIFY_LOGITS"):
            projections.append(
                (
                    torch.zeros(
                        (num_tokens, self.runner.model_config.get_hidden_size()),
                        dtype=self.runner._hidden_states_dtype,
                    ).to(self.runner.device),
                    torch.zeros(num_tokens, dtype=torch.int32).to(self.runner.device),
                )
            )
        # With slot groups the fold always runs (see _candidate_read_offsets),
        # so the projection is warmed with the folded scatter only; the plain
        # program stays warmed as without the folds.
        read_offsets: list = [None]
        if (
            plan.value("VLLM_TPU_CANDIDATE_VERIFY_RO")
            and model_features.current().fused_read_offset_update
            and self.runner.mamba_slot_read_offsets is not None
            and self.runner.mamba_slot_read_offsets.device.type == "tpu"
        ):
            scratch = self.runner.mamba_slot_read_offsets.clone()
            warm_shapes = sorted(self._ro_slot_group_shapes())
            if not self.runner.__dict__.get("_ro_warm_logged"):
                self.runner._ro_warm_logged = True
                logger.info(
                    "CANDIDATE_VERIFY_RO warmup slot groups: %s",
                    [(len(s), sorted(set(s))) for s in warm_shapes],
                )
            read_offsets = [
                (
                    scratch,
                    [
                        torch.zeros(sh, dtype=torch.int32, device=self.runner.device)
                        for sh in shapes
                    ],
                    1,
                )
                for shapes in warm_shapes
            ] or [None]
        # The folded async seed rides on the folded projection only, at the
        # seed keys a verify chunk of this bucket reaches.
        seeds: list = [None]
        drafter = self._folder_async_drafter()
        if (
            plan.value("VLLM_TPU_CANDIDATE_VERIFY_SEED")
            and plan.value("VLLM_TPU_CANDIDATE_VERIFY_LOGITS")
            and drafter is not None
        ):
            seeds += [
                (warm_md.draft_lengths, *args[1:])
                for args in drafter.async_seed_warm_args(
                    num_tokens, bonus_logits_indices.shape[0]
                )
            ]
        for (kc, _), hidden_rows in itertools.product(CANDIDATE_WIDTHS, projections):
            plain = hidden_rows is None and read_offsets[0] is not None
            for ro in [None, *read_offsets] if plain else read_offsets:
                for seed in seeds if hidden_rows is not None else [None]:
                    out = self._sample_spec_verify_candidates(
                        warm_local if hidden_rows is None else None,
                        kc,
                        warm_md,
                        0,
                        0,
                        self.runner._get_sampling_generator(),
                        ro,
                        hidden_rows,
                        seed,
                    )
                    synchronize_tensors(out)
