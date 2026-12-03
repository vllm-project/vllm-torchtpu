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
"""The MiniMax M3 runner: the stock TPU runner plus the experimental tier's
runner-side registrations (`hooks.register_runtime`), which worker processes
need before the model loads, and the served reference's runner changes, each
behind its reference env flag:

- synthetic one-row verify (TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY, default on):
  under synthetic rejection sampling, decide the accepts before the LM head
  and compute one logits row per request; TPU_SPEC_SYNTHETIC_INGRAPH_RNG draws
  its uniforms in-graph, TPU_SPEC_SYNTHETIC_ROW_SPLIT (default on) splits the
  rows over the TP ranks, TPU_SPEC_SYNTHETIC_HEAD_FUSION runs it as one
  program; TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY /
  TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS choose what warm-up compiles;
- the top-p-only sampler variant (no request sets top-k) and
  TPU_SAMPLER_TOP_P_KERNEL (experimental `sample/`);
- the async spec glue in fewer programs (TPU_SPEC_GLUE_FUSION,
  TPU_SPEC_SUBST_EXTRACT_FUSION);
- host-path trims: TPU_SAMPLING_METADATA_FIXED_SHAPE_COPIES,
  TPU_SKIP_DEVICE_SAMPLING_METADATA, TPU_HOST_SAMPLING_PARAMS_REUSE,
  TPU_HOST_STAGE_TIMING_HOST_ONLY, TPU_REUSE_UNCHANGED_BLOCK_TABLES.
"""

import itertools
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.experimental import envs, hooks
from vllm_torchtpu.models.minimax_m3.experimental.runner_ops import (
    SAMPLER_VARIANTS,
    SYNTHETIC_ROW_SPLIT_MIN_ROWS,
    HostOnlyStageTiming,
    default_sampler_variant,
    install_fixed_shape_sampling_copies,
    sampler_variant_name,
)
from vllm_torchtpu.models.minimax_m3.experimental.sample.rejection_sampler import (
    RejectionSampler,
    _synthetic_sample_and_assemble_rng_impl,
    _synthetic_verify_rows_rng_impl,
    initial_rng_counter,
    synthetic_sample_and_assemble,
    synthetic_sample_and_assemble_rng,
    synthetic_sample_rows_and_assemble,
    synthetic_verify_rows,
    synthetic_verify_rows_rng,
)
from vllm_torchtpu.models.minimax_m3.experimental.sample.top_k_top_p import (
    apply_top_k_top_p,
)
from vllm_torchtpu.runner.speculative_decoding_manager import SpecDecodeMetadata
from vllm_torchtpu.runner.tpu_runner import (
    SAMPLING_EPS,
    TPUModelRunner,
    _get_padded_token_len,
    _rotate_precompile_sweep,
    gumbel_noise_from_uniform,
    stage_h2d_upload,
    synchronize_tensors,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput

    from vllm_torchtpu.runner import chunk_processors
    from vllm_torchtpu.runner import min_tokens as min_tokens_mask

logger = init_logger(__name__)


class _TopKRejectionSampler(RejectionSampler):
    """The reference sampler, whose non-greedy calls from the runner's own
    verify path take the step's `_sampler_applies_top_k` (the reference
    passes it at that call site)."""

    def __init__(self, runner: "MiniMaxM3Runner", *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._runner = runner

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        if "apply_top_k" not in kwargs:
            kwargs["apply_top_k"] = self._runner._verify_applies_top_k
        return super().__call__(*args, **kwargs)


class MiniMaxM3Runner(TPUModelRunner):
    def __init__(self, *args, **kwargs) -> None:
        hooks.register_runtime()
        super().__init__(*args, **kwargs)
        if envs.TPU_SAMPLING_METADATA_FIXED_SHAPE_COPIES:
            install_fixed_shape_sampling_copies()
            logger.info(
                "TPU_SAMPLING_METADATA_FIXED_SHAPE_COPIES=1: sampling metadata "
                "uploads at full length"
            )
        # TPU_REUSE_UNCHANGED_BLOCK_TABLES: per metadata walk, the last packed
        # block tables' bytes and their device copy.
        self._staged_block_tables_reuse: dict[tuple, tuple[tuple, torch.Tensor]] = {}
        # Device counter of the synthetic verify's in-graph uniforms
        # (TPU_SPEC_SYNTHETIC_INGRAPH_RNG); seeded like the generator.
        self._synthetic_rng_counter: torch.Tensor | None = None
        self._spec_glue_logged: set[str] = set()
        # This rank's TP rank (int32 [1]) when the synthetic one-row verify
        # splits its requests' rows over the TP ranks; set at load.
        self._synthetic_row_rank: torch.Tensor | None = None
        # TPU_HOST_SAMPLING_PARAMS_REUSE: (key, device tuple, host sources).
        self._sampling_params_reuse: tuple | None = None
        # The step's scheduler output, for `_spec_verify_chunk_logits`.
        self._step_scheduler_output: SchedulerOutput | None = None
        # True while the runner's own sampler sweeps warm the stock variants.
        self._warming_stock_sampler = False
        # apply_top_k of the runner's own non-greedy verify call this chunk.
        self._verify_applies_top_k = True
        self._sampler_variants_seen: set[str] = set()
        self._warm_sampler_variant_names_cache: tuple[str, ...] | None = None
        if envs.TPU_HOST_STAGE_TIMING_HOST_ONLY:
            self._stage_timing = HostOnlyStageTiming(self._profiler_rank)
        # The top-p-only sampler variant (`_sampler_applies_top_k`).
        self.sample_from_logits_func = self._sample_from_logits_top_k

    # --- load / spec-decode setup -------------------------------------------

    def _init_speculative_decoding(self) -> None:
        super()._init_speculative_decoding()
        if self.rejection_sampler is not None:
            # The served reference's sampler: the synthetic one-row verify
            # functions, apply_top_k and TPU_SAMPLER_TOP_P_KERNEL.
            assert self.speculative_config is not None
            self.rejection_sampler = _TopKRejectionSampler(
                self, self.speculative_config, self.device
            )

    def load_model(self) -> None:
        super().load_model()
        if envs.TPU_MINIMAX_M3_CANONICAL_BUFFERS:
            # Before any trace: a view parameter costs one eager as_strided
            # program per forward (canonical_buffers.py).
            from vllm_torchtpu.models.minimax_m3.experimental import (
                canonical_buffers,
            )

            canonical_buffers.canonicalize(self.model, "target")
            if self._is_async_drafter:
                draft = getattr(self._async_drafter, "draft_model", None)
                if draft is not None:
                    canonical_buffers.canonicalize(draft, "draft")
        self._synthetic_row_rank = self._synthetic_row_split_rank()
        if envs.TPU_SAMPLER_TOP_P_KERNEL:
            from vllm_torchtpu.models.minimax_m3.experimental.sample import (
                top_p_sample,
            )

            top_p_sample.arm()
        if envs.TPU_DRAFT_DCP_PAIR_MERGE and self._is_async_drafter:
            # After the Pallas all-reduce: the exchange runs over its mesh.
            from vllm_torchtpu.models.minimax_m3.experimental.cp_draft_attention import (  # noqa: E501
                arm_pair_merge,
            )

            arm_pair_merge(self._async_drafter.draft_model)

    # --- host path ------------------------------------------------------------

    def _install_spec_token_room_guard(self) -> None:
        super()._install_spec_token_room_guard()
        # `_update_states` calls this once per step, right where the
        # reference turns off the per-batch-change sampling metadata rebuild.
        if envs.TPU_SKIP_DEVICE_SAMPLING_METADATA:
            self._skip_device_sampling_metadata()

    def _skip_device_sampling_metadata(self) -> None:
        """TPU_SKIP_DEVICE_SAMPLING_METADATA: stop upstream InputBatch from
        rebuilding ``sampling_metadata`` on every batch change. The TPU
        samplers read the CPU sampling tensors (`_build_padded_sampling_params`)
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

    def _stage_block_tables(
        self, walk: tuple[int, ...], host: torch.Tensor
    ) -> torch.Tensor:
        """TPU_REUSE_UNCHANGED_BLOCK_TABLES: reuse ``walk``'s previous upload
        while its packed block tables repeat (they change only when a request
        gains or loses a block). The device tables are only read downstream."""
        if not envs.TPU_REUSE_UNCHANGED_BLOCK_TABLES:
            return super()._stage_block_tables(walk, host)
        key = (host.dtype, host.numpy().tobytes())
        prev = self._staged_block_tables_reuse.get(walk)
        if prev is not None and prev[0] == key:
            if id(host) in self._registered_h2d_sources:
                # No transfer reads this `zeros_h2d_source` buffer: free it.
                free_key = (host.numel(), host.dtype)
                self._free_h2d_sources.setdefault(free_key, []).append(host)
            return prev[1]
        dev = stage_h2d_upload(self, host)
        self._staged_block_tables_reuse[walk] = (key, dev)
        return dev

    def _build_padded_sampling_params(
        self,
        cur_start_idx: int,
        cur_end_idx: int,
        logits: torch.Tensor,
        *,
        temp_dtype: torch.dtype | None = None,
        padded_num_reqs: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if padded_num_reqs is None:
            padded_num_reqs = logits.shape[0]
        return self._padded_sampling_params(
            cur_start_idx,
            cur_end_idx,
            padded_num_reqs,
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
        batch = self.input_batch
        reuse_key = None
        if envs.TPU_HOST_SAMPLING_PARAMS_REUSE:
            # The three uploads are a function of these host values; steady
            # decode repeats them step after step. One entry: memory stays
            # bounded, and it keeps the host sources alive while their
            # non-blocking uploads may still read them.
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
        top_p_cpu = torch.ones(padded_num_reqs, dtype=torch.float32)

        temps_cpu[:num_active_reqs].copy_(
            batch.temperature_cpu_tensor[cur_start_idx:cur_end_idx]
        )
        active_top_k = batch.top_k_cpu_tensor[cur_start_idx:cur_end_idx]
        top_k_cpu[:num_active_reqs].copy_(
            torch.where(
                active_top_k >= self.vocab_size,
                torch.zeros_like(active_top_k),
                active_top_k,
            )
        )
        top_p_cpu[:num_active_reqs].copy_(
            batch.top_p_cpu_tensor[cur_start_idx:cur_end_idx]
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

    # --- sampler: top-p-only variant -----------------------------------------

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

    def _sample_from_logits_top_k(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        u: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        all_greedy: bool = False,
        topk_candidates: int = 0,
        apply_topk_topp: bool = True,
        apply_top_k: bool | None = None,
    ) -> torch.Tensor:
        """`sample_from_logits` with the step's `_sampler_applies_top_k`
        (the reference passes it at both sample_tokens call sites)."""
        if apply_top_k is None:
            apply_top_k = self._warming_stock_sampler or self._sampler_applies_top_k()
        return self.sample_from_logits_top_k(
            logits,
            temperatures,
            u,
            top_k,
            top_p,
            all_greedy=all_greedy,
            topk_candidates=topk_candidates,
            apply_topk_topp=apply_topk_topp,
            apply_top_k=apply_top_k,
        )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def sample_from_logits_top_k(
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
        """`TPUModelRunner.sample_from_logits` plus ``apply_top_k``."""
        if all_greedy:
            return torch.argmax(logits, dim=-1, keepdim=True)
        is_greedy = temperatures <= SAMPLING_EPS
        scaled_logits = self._apply_temperature(logits, temperatures)
        if apply_topk_topp:
            masked_logits = apply_top_k_top_p(
                scaled_logits, top_k, top_p, topk_candidates, apply_top_k
            )
        else:
            # No request sets top-k/top-p: skip the two 32-step vocabulary
            # bisections (separate graph, warmed in the precompile).
            masked_logits = scaled_logits
        noisy_logits = masked_logits + gumbel_noise_from_uniform(u)
        final_logits = torch.where(is_greedy, logits, noisy_logits)
        return torch.argmax(final_logits, dim=-1, keepdim=True)

    def _precompile_sample_from_logits(self) -> None:
        self._warming_stock_sampler = True
        try:
            super()._precompile_sample_from_logits()
        finally:
            self._warming_stock_sampler = False
        if self.speculative_config is None:
            return
        # The top-p-only graph next to the full one (_sampler_applies_top_k).
        with self._precompile_timed("sample_from_logits_top_p"):
            for num_reqs in _rotate_precompile_sweep(
                self.num_reqs_paddings, "sample_from_logits"
            ):
                dummy_logits = self._dummy_logits(num_reqs)
                out = self.sample_from_logits_func(
                    dummy_logits,
                    torch.ones((num_reqs, 1), dtype=self._hidden_states_dtype).to(
                        self.device
                    ),
                    torch.rand_like(dummy_logits, dtype=torch.float32),
                    torch.zeros((num_reqs, 1), dtype=torch.int32).to(self.device),
                    torch.ones((num_reqs, 1), dtype=torch.float32).to(self.device),
                    apply_top_k=False,
                )
                synchronize_tensors(out)

    # --- async spec glue ---------------------------------------------------------

    def _log_spec_glue_once(self, flag: str) -> None:
        if flag not in self._spec_glue_logged:
            self._spec_glue_logged.add(flag)
            logger.info("%s=1: spec-decode glue path active", flag)

    def _assemble_async_spec_substitution(self, drafts, next_tokens_per_chunk, state):
        if (
            envs.TPU_SPEC_GLUE_FUSION
            and drafts is not None
            and len(next_tokens_per_chunk) == 1
            and state.spec_decode_metadata_list[0] is not None
        ):
            bucketed = getattr(getattr(self, "drafter", None), "bucketed_drafts", False)
            (drafts_chunk,) = self._drafts_per_chunk(drafts, state.num_reqs_list)
            fused = self._fused_spec_substitution(
                drafts_chunk,
                next_tokens_per_chunk[0],
                state.num_reqs_list[0],
                state.spec_decode_metadata_list[0],
                bucketed,
            )
            if fused is not None:
                return fused
        return super()._assemble_async_spec_substitution(
            drafts, next_tokens_per_chunk, state
        )

    def _fused_spec_substitution(self, drafts_chunk, nt_chunk, num_reqs, md, bucketed):
        """`_assemble_async_spec_substitution` for a single verify chunk as one
        compiled program (TPU_SPEC_GLUE_FUSION); None when the chunk does not
        fit the parked length or adaptive verification trimmed its drafts.
        Both outputs come out at the length `_park_async_spec_source` parks."""
        from vllm_torchtpu.models.minimax_m3.experimental.runner_ops import (
            spec_substitution_glue,
        )

        assert self.speculative_config is not None
        rows = nt_chunk.shape[0] if bucketed else num_reqs
        rejected_len = self._async_spec_source_rows()
        if rows > rejected_len:
            return None
        if self._scheduled_draft_counts(0, num_reqs, rows, md) is not None:
            return None
        self._log_spec_glue_once("TPU_SPEC_GLUE_FUSION")
        src_len = rejected_len * (1 + self.speculative_config.num_speculative_tokens)
        src, spec_num_rejected = spec_substitution_glue(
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

    def _chunk_input_ids(
        self,
        cur_input_indices: np.ndarray,
        pre_next_tokens_indices: np.ndarray,
        spec_decode_metadata: SpecDecodeMetadata | None,
    ) -> torch.Tensor:
        if (
            envs.TPU_SPEC_SUBST_EXTRACT_FUSION
            and self.scheduler_config.async_scheduling
            and spec_decode_metadata is not None
            and len(cur_input_indices) > 0
        ):
            src = self._identity_substitution_source(
                self.input_ids, cur_input_indices, pre_next_tokens_indices
            )
            if src is not None:
                from vllm_torchtpu.models.minimax_m3.experimental.runner_ops import (
                    substitute_and_extract_drafts,
                )

                self._log_spec_glue_once("TPU_SPEC_SUBST_EXTRACT_FUSION")
                input_ids, spec_decode_metadata.draft_token_ids = (
                    substitute_and_extract_drafts(
                        src,
                        self.input_ids,
                        spec_decode_metadata.final_logits_indices,
                        spec_decode_metadata.target_logits_indices,
                    )
                )
                return input_ids
        return super()._chunk_input_ids(
            cur_input_indices, pre_next_tokens_indices, spec_decode_metadata
        )

    def _identity_substitution_source(
        self,
        input_ids: torch.Tensor,
        token_in_tpu_cur_input_indices: np.ndarray,
        token_in_tpu_pre_next_tokens_indices: np.ndarray,
    ) -> torch.Tensor | None:
        """The parked source when `_apply_async_token_substitution` would take
        its first fast path (every input row substituted, in order, from the
        source's first rows), else None."""
        n = len(input_ids)
        if (
            not getattr(self, "_fast_token_substitution", False)
            or self._pre_async_results is None
            or self._pre_async_results.next_tokens_tpu is None
            or len(token_in_tpu_cur_input_indices) != n
        ):
            return None
        arange = np.arange(n, dtype=np.int32)
        if not (
            np.array_equal(token_in_tpu_cur_input_indices, arange)
            and np.array_equal(token_in_tpu_pre_next_tokens_indices, arange)
        ):
            return None
        src = self._pre_async_results.next_tokens_tpu
        return src if src.numel() >= n else None

    def _precompile_spec_logprobs(self) -> None:
        super()._precompile_spec_logprobs()
        # capture_model runs the glue sweep right after the logprobs one.
        self._precompile_spec_glue()

    def _precompile_spec_glue(self) -> None:
        """The TPU_SPEC_GLUE_FUSION / TPU_SPEC_SUBST_EXTRACT_FUSION programs at
        every bucket the runtime can produce: the substitution source and
        rejected count per padded request count, and the substitution with
        the draft extraction per token bucket."""
        if not (
            (envs.TPU_SPEC_GLUE_FUSION or envs.TPU_SPEC_SUBST_EXTRACT_FUSION)
            and self.scheduler_config.async_scheduling
            and self.speculative_config is not None
        ):
            return
        from vllm_torchtpu.models.minimax_m3.experimental.runner_ops import (
            spec_substitution_glue,
            substitute_and_extract_drafts,
        )

        k = self.speculative_config.num_speculative_tokens
        rejected_len = self._async_spec_source_rows()
        src_len = rejected_len * (1 + k)
        with self._precompile_timed("spec_glue"):
            if envs.TPU_SPEC_GLUE_FUSION:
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
                src = torch.zeros(src_len, dtype=torch.int32).to(self.device)
                for num_tokens in self.num_tokens_paddings:
                    if num_tokens > src_len:
                        break
                    ids = torch.zeros(num_tokens, dtype=self.input_ids_cpu.dtype).to(
                        self.device
                    )
                    idx = torch.zeros(num_tokens, dtype=torch.int32).to(self.device)
                    out = substitute_and_extract_drafts(src, ids, idx, idx)
                    synchronize_tensors(out)

    # --- synthetic one-row verify ------------------------------------------------

    def execute_model(self, scheduler_output, *args, **kwargs):
        self._step_scheduler_output = scheduler_output
        return super().execute_model(scheduler_output, *args, **kwargs)

    def _synthetic_verify_this_step(self, scheduler_output: "SchedulerOutput") -> bool:
        """Whether this step's verify chunks take the synthetic one-row path:
        synthetic rejection sampling with nothing that needs every verify
        row's logits (grammar masks, logprobs, min_tokens masks, the thinking
        budget's verify processor, DP-vocab-parallel logits)."""
        return (
            envs.TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY
            and self.rejection_sampler is not None
            and self.rejection_sampler.synthetic_mode
            and not scheduler_output.has_structured_output_requests
            and self.input_batch.max_num_logprobs is None
            and not self._min_tokens.any_in(self.input_batch.req_id_to_index)
            and not self._thinking_budget
            and not self._dp_vocab_logits
        )

    def _spec_verify_chunk_logits(
        self,
        hidden_states: torch.Tensor,
        md: SpecDecodeMetadata,
        cur_start_idx: int,
        cur_end_idx: int,
    ) -> torch.Tensor | None:
        scheduler_output = self._step_scheduler_output
        if (
            scheduler_output is None
            or md.draft_token_ids is None
            or not self._synthetic_verify_this_step(scheduler_output)
        ):
            return None
        if self._synthetic_head_fusion_applies(hidden_states, md):
            return self._run_synthetic_verify_head(
                hidden_states, md, cur_start_idx, cur_end_idx
            )
        return self._synthetic_verify_logits(hidden_states, md)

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
        min_toks: "min_tokens_mask.MinTokensState | None" = None,
        processors: "Sequence[chunk_processors.SpecChunkProcessor]" = (),
    ) -> torch.Tensor:
        # A chunk `_spec_verify_chunk_logits` planned: already sampled by the
        # fused verify head, or one logits row per request.
        synthetic_output = getattr(md, "synthetic_output", None)
        if synthetic_output is not None:
            return synthetic_output
        if getattr(md, "synthetic_verify", None) is not None:
            return self._sample_synthetic_verify(
                logits, md, cur_start_idx, cur_end_idx, sampling_generator
            )
        self._verify_applies_top_k = self._sampler_applies_top_k()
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
        accept_u = torch.rand(
            tuple(md.draft_token_ids.shape),
            dtype=torch.float32,
            device=md.draft_token_ids.device,
            generator=self._get_sampling_generator(),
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

    def _synthetic_rows_split(self, padded_num_reqs: int) -> bool:
        """Whether a synthetic verify of ``padded_num_reqs`` rows splits them
        over the TP ranks (`_synthetic_verify_logits`)."""
        from vllm.distributed import get_tensor_model_parallel_world_size

        tp = get_tensor_model_parallel_world_size()
        return (
            self._synthetic_row_rank is not None
            and padded_num_reqs % tp == 0
            and padded_num_reqs // tp >= SYNTHETIC_ROW_SPLIT_MIN_ROWS
        )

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

    def _synthetic_verify_logits(
        self, hidden_states: torch.Tensor, md: SpecDecodeMetadata
    ) -> torch.Tensor:
        """Plan the synthetic verify and compute its logits: one row per
        padded request (`compute_selected_logits`), or this rank's block of
        those rows when they split over the TP ranks
        (`compute_selected_logit_rows`, marked on ``md``)."""
        rows = self._plan_synthetic_verify(md)
        if not self._synthetic_rows_split(rows.shape[0]):
            md.synthetic_row_rank = None
            return self.compute_selected_logits(hidden_states, rows)
        md.synthetic_row_rank = self._synthetic_row_rank
        return self.compute_selected_logit_rows(hidden_states, rows)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def compute_selected_logit_rows(
        self, hidden_states: torch.Tensor, indices_do_sample: torch.Tensor
    ) -> torch.Tensor:
        """``compute_selected_logits`` split by rows over the TP ranks: this
        rank's block of the selected rows (block ``rank`` of ``tp``), full
        vocabulary. Each rank's LM head shard of every row goes out in one
        all-to-all, 1/tp of the all-gather's bytes."""
        from torch.distributed import _functional_collectives as funcol
        from vllm.distributed import get_tp_group

        selected = torch.index_select(hidden_states, 0, indices_do_sample)
        shard = self.model.compute_logits_shard(selected)  # [rows, vocab / tp]
        tp_group = get_tp_group()
        tp = tp_group.world_size
        num_rows, shard_vocab = shard.shape
        # Row block d goes to rank d; block r of the result is rank r's shard.
        recv = funcol.all_to_all_single(
            shard.reshape(tp, num_rows // tp, shard_vocab).contiguous(),
            None,
            None,
            tp_group.device_group,
        )
        if isinstance(recv, funcol.AsyncCollectiveTensor):
            recv = funcol.wait_tensor(recv)
        logits = recv.permute(1, 0, 2).reshape(num_rows // tp, tp * shard_vocab)
        return logits[:, : self.model.logits_processor.org_vocab_size]

    def _synthetic_head_fusion_applies(
        self, hidden_states: torch.Tensor, md: SpecDecodeMetadata
    ) -> bool:
        """TPU_SPEC_SYNTHETIC_HEAD_FUSION on a decode-only verify chunk: every
        hidden-state row is a verify row, so the fused program's shapes are
        the (padded_logits_length, padded_num_reqs) pairs the precompile
        warms."""
        return (
            envs.TPU_SPEC_SYNTHETIC_HEAD_FUSION
            and envs.TPU_SPEC_SYNTHETIC_INGRAPH_RNG
            and md.draft_token_ids is not None
            and hidden_states.shape[0] == md.draft_token_ids.shape[0]
        )

    def _run_synthetic_verify_head(
        self,
        hidden_states: torch.Tensor,
        md: SpecDecodeMetadata,
        cur_start_idx: int,
        cur_end_idx: int,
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
        out, self._synthetic_rng_counter = self.synthetic_verify_head(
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
            temperatures,
            top_k,
            top_p,
            self.speculative_config.num_speculative_tokens,
            topk_candidates,
            apply_topk_topp,
            apply_top_k,
        )
        md.synthetic_output = out
        return out

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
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
        selected = torch.index_select(hidden_states, 0, rows)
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

    def _note_sampler_variant(
        self, topk_candidates: int, apply_topk_topp: bool, apply_top_k: bool
    ) -> None:
        """Logs, once per variant, the synthetic-verify sampler variants
        serving runs and whether warm-up compiled them."""
        if not envs.TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS:
            return
        name = sampler_variant_name(topk_candidates, apply_topk_topp, apply_top_k)
        if name in self._sampler_variants_seen:
            return
        self._sampler_variants_seen.add(name)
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

    # --- synthetic verify warm-up -----------------------------------------------

    def _precompile_compute_selected_logits(self) -> None:
        super()._precompile_compute_selected_logits()
        if not (
            envs.TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY
            and self._synthetic_row_rank is not None
            and self.rejection_sampler is not None
            and self.rejection_sampler.synthetic_mode
        ):
            return
        hsize = self.model_config.get_hidden_size()
        with self._precompile_timed("compute_selected_logit_rows"):
            for num_tokens in self.num_tokens_paddings:
                dummy_hidden = torch.zeros(
                    (num_tokens, hsize), dtype=self._hidden_states_dtype
                ).to(self.device)
                for num_reqs in self.num_reqs_paddings:
                    if self._synthetic_rows_split(num_reqs):
                        indices = torch.zeros(num_reqs, dtype=torch.int32).to(
                            self.device
                        )
                        out = self.compute_selected_logit_rows(dummy_hidden, indices)
                        synchronize_tensors(out)
                    if num_reqs >= min(num_tokens, self.max_num_reqs):
                        break

    def _rejection_sampler_pairs(self) -> list[tuple[int, int]]:
        """The (padded_logits_length, padded_num_reqs) pairs the runner's
        `_precompile_rejection_sampler` sweeps, unrotated."""
        assert self.speculative_config is not None
        k = self.speculative_config.num_speculative_tokens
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

    def _precompile_rejection_sampler(self) -> None:
        if not self._is_async_drafter:
            return
        assert self.rejection_sampler is not None
        synthetic = bool(
            envs.TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY
            and self.rejection_sampler.synthetic_mode
        )
        # Steps that can take the synthetic one-row verify never reach the
        # full rejection sampler, so with TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY
        # only the synthetic verify programs are warmed. A step that falls
        # back to the full path (logprobs, grammar, min_tokens) compiles its
        # verify graphs on first use instead.
        synthetic_only = (
            synthetic
            and envs.TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY
            and self._greedy_head_owner is None
        )
        if not synthetic_only:
            self._warming_stock_sampler = True
            self._verify_applies_top_k = True
            try:
                super()._precompile_rejection_sampler()
            finally:
                self._warming_stock_sampler = False
            self._precompile_rejection_sampler_top_p()
        head_pairs = self._rejection_sampler_pairs()
        if synthetic:
            if synthetic_only:
                logger.info(
                    "TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY=1: warming only "
                    "the synthetic one-row verify at %d rejection-sampler buckets",
                    len(head_pairs),
                )
            if envs.TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS:
                logger.info(
                    "TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS=%s: warming synthetic "
                    "verify sampler variants %s and the row selection on "
                    "serving's inputs",
                    envs.TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS,
                    ",".join(self._warm_sampler_variant_names()),
                )
            pairs = _rotate_precompile_sweep(head_pairs, "rejection_sampler")
            with self._precompile_timed("synthetic_verify"):
                for num_tokens, num_reqs in pairs:
                    self._precompile_synthetic_verify(
                        *self._verify_warm_inputs(num_tokens, num_reqs)
                    )
                    logger.info(
                        "  -- padded_logits_length: %d, num_seqs: %d",
                        num_tokens,
                        num_reqs,
                    )
        self._precompile_synthetic_verify_heads(head_pairs)

    def _verify_warm_inputs(
        self, num_tokens: int, num_reqs: int
    ) -> tuple[torch.Tensor, ...]:
        """Zero verify inputs at one (padded_logits_length, padded_num_reqs)
        pair, in `_precompile_synthetic_verify`'s argument order; dtypes
        mirror get_spec_decode_metadata."""

        def zeros(n: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(n, dtype=dtype).to(self.device)

        return (
            zeros(num_tokens, torch.int32),  # draft_token_ids
            zeros(num_tokens, torch.int32),  # target_logits_indices
            zeros(num_tokens, torch.int64),  # segment_ids
            zeros(num_tokens, torch.int32),  # group_indices
            zeros(num_reqs, torch.int32),  # draft_lengths
            zeros(num_reqs, torch.int32),  # bonus_logits_indices
            zeros(num_tokens, torch.float32),  # warm_accept_u
        )

    def _precompile_rejection_sampler_top_p(self) -> None:
        """The non-greedy rejection sampler with top-p only (no request sets
        top-k), next to the graphs the runner's sweep warms."""
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        k = self.speculative_config.num_speculative_tokens
        pairs = _rotate_precompile_sweep(
            self._rejection_sampler_pairs(), "rejection_sampler"
        )
        with self._precompile_timed("rejection_sampler_top_p"):
            for num_tokens, num_reqs in pairs:
                (
                    draft_token_ids,
                    target_logits_indices,
                    segment_ids,
                    group_indices,
                    draft_lengths,
                    bonus_logits_indices,
                    warm_accept_u,
                ) = self._verify_warm_inputs(num_tokens, num_reqs)
                dummy_logits = torch.zeros(
                    (num_tokens, self.vocab_size), dtype=self._hidden_states_dtype
                ).to(self.device)
                bonus_logits, target_logits = self.spec_gather_bonus_and_target_logits(
                    dummy_logits, bonus_logits_indices, target_logits_indices
                )
                temps = torch.ones((num_reqs, 1), dtype=self._hidden_states_dtype).to(
                    self.device
                )
                top_k = torch.zeros((num_reqs, 1), dtype=torch.int32).to(self.device)
                top_p = torch.ones((num_reqs, 1), dtype=torch.float32).to(self.device)
                bonus_u = torch.zeros(
                    (num_reqs, self.vocab_size), dtype=torch.float32
                ).to(self.device)
                bonus_token_ids = self.sample_from_logits_func(
                    bonus_logits, temps, bonus_u, top_k, top_p, apply_top_k=False
                ).view(-1)
                out = self.rejection_sampler(
                    draft_token_ids=draft_token_ids,
                    num_draft_tokens=draft_lengths,
                    target_logits=target_logits,
                    bonus_token_ids=bonus_token_ids,
                    segment_ids=segment_ids,
                    group_indices=group_indices,
                    max_draft_tokens=k,
                    temperatures=temps,
                    top_k=top_k,
                    top_p=top_p,
                    accept_u=warm_accept_u,
                    recover_u=torch.zeros_like(target_logits, dtype=torch.float32),
                    do_sampling=True,
                    apply_top_k=False,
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

    def _precompile_synthetic_verify_heads(self, pairs: list[tuple[int, int]]) -> None:
        """synthetic_verify_head at every (padded_logits_length,
        padded_num_reqs) pair of the rejection-sampler sweep, on
        padded_logits_length hidden rows (a decode-only chunk), in every
        sampler variant. The LM head inside holds the vocab all-gather, so
        unlike the rejection-sampler sweep this one is not rotated: every
        rank compiles and runs the shapes in the same order."""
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
        hsize = self.model_config.get_hidden_size()
        counter = torch.zeros((), dtype=torch.int32).to(self.device)
        with self._precompile_timed("synthetic_verify_head"):
            for num_tokens, num_reqs in pairs:
                self._precompile_synthetic_verify_head(
                    num_tokens, num_reqs, hsize, counter, variants
                )

    def _precompile_synthetic_verify_head(
        self,
        num_tokens: int,
        num_reqs: int,
        hsize: int,
        counter: torch.Tensor,
        variants: list[dict],
    ) -> None:
        assert self.rejection_sampler is not None
        assert self.speculative_config is not None
        hidden = torch.zeros((num_tokens, hsize), dtype=self._hidden_states_dtype).to(
            self.device
        )
        (
            draft_token_ids,
            target_logits_indices,
            segment_ids,
            group_indices,
            draft_lengths,
            bonus_logits_indices,
            _,
        ) = self._verify_warm_inputs(num_tokens, num_reqs)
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
        for variant in variants:
            out, _ = self.synthetic_verify_head(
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
                temps,
                top_k,
                top_p,
                self.speculative_config.num_speculative_tokens,
                variant.get("topk_candidates", 0),
                variant.get("apply_topk_topp", True),
                variant.get("apply_top_k", True),
            )
            synchronize_tensors(out)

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

    def _warm_sampler_variant_names(self) -> tuple[str, ...]:
        """The synthetic-verify sampler variants warm-up compiles, by
        TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS (empty: all of them)."""
        cached = self._warm_sampler_variant_names_cache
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
