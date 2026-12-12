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
"""MiniMax M3 runner hooks: the served reference's runner-side changes as
generic `ModelHooks` on the stock `TPUModelRunner` (no runner subclass).
`register()` registers `MiniMaxM3Hooks` for the MiniMax M3 architectures with
`hooks.register_runtime` as the runner setup (worker processes need those
registrations before the model loads).

The reference's generic host-path trims are default-off shared features this
directory turns on from its env flags (`minimax_m3.shared_features`): fixed-shape
sampling copies, no device sampling metadata, sampling-parameter upload
reuse, host-only stage timing, block-table upload reuse, and the async spec
glue in fewer programs (TPU_SPEC_GLUE_FUSION: `spec_tail_compiled`;
TPU_SPEC_SUBST_EXTRACT_FUSION: `subst_fresh_ids` + `subst_extract_fused`).
What stays here is model-owned, each behind its reference env flag:

- synthetic one-row verify (TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY, default on):
  under synthetic rejection sampling, decide the accepts before the LM head
  and compute one logits row per request (`verify_logits`,
  `sample_verify_chunk`); TPU_SPEC_SYNTHETIC_INGRAPH_RNG draws its uniforms
  in-graph, TPU_SPEC_SYNTHETIC_ROW_SPLIT (default on) splits the rows over the
  TP ranks, TPU_SPEC_SYNTHETIC_HEAD_FUSION runs it as one program;
  TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY /
  TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS choose what warm-up compiles
  (`skip_verify_precompile`, `precompile`);
- the top-p-only sampler variant in the rejection sampler (no request sets
  top-k; the stock sampler's is the shared `sampler_top_p_only` feature that
  `minimax_m3.shared_features` turns on) and TPU_SAMPLER_TOP_P_KERNEL
  (experimental `sample/`);
- the fused non-greedy verify the plan's ``spec_verify`` slot picks
  (`spec_verify.FusedSpecVerify`; `sample_verify_chunk`, `precompile`), on
  the runner's sampling parameters and draws (`runner/spec_verify_inputs.py`);
- canonical parameter buffers, the draft DCP pair merge (`on_load`).
"""

import itertools
from typing import TYPE_CHECKING, Any

import torch

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import random_sampler_variants
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.experimental import envs
from vllm_torchtpu.models.minimax_m3.experimental.runner_ops import (
    SAMPLER_VARIANTS,
    SYNTHETIC_ROW_SPLIT_MIN_ROWS,
    default_sampler_variant,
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
from vllm_torchtpu.runner.model_adapters import ModelHooks, VerifyChunk
from vllm_torchtpu.runner.spec_verify_inputs import verify_inputs, warm_verify_inputs
from vllm_torchtpu.runner.tpu_runner import (
    SAMPLING_EPS,
    _get_padded_token_len,
    _rotate_precompile_sweep,
    gumbel_noise_from_uniform,
    synchronize_tensors,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_torchtpu.models.minimax_m3.experimental.spec_verify import (
        FusedSpecVerify,
    )
    from vllm_torchtpu.runner.speculative_decoding_manager import SpecDecodeMetadata

logger = init_logger(__name__)


class _TopKRejectionSampler(RejectionSampler):
    """The reference sampler, whose non-greedy calls from the runner's own
    verify path take the step's top-k choice (`MiniMaxM3Hooks.verify_applies_top_k`;
    the reference passes it at that call site)."""

    def __init__(self, hooks: "MiniMaxM3Hooks", *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._hooks = hooks

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        if "apply_top_k" not in kwargs:
            kwargs["apply_top_k"] = self._hooks.verify_applies_top_k
        return super().__call__(*args, **kwargs)


def _apply_temperature(logits: torch.Tensor, temperatures: torch.Tensor):
    safe_temperatures = torch.where(temperatures == 0.0, 1.0, temperatures)
    return logits / safe_temperatures


@tpu_compile
def sample_from_logits_top_k(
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
    scaled_logits = _apply_temperature(logits, temperatures)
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


@tpu_compile
def compute_selected_logit_rows(
    model: torch.nn.Module, hidden_states: torch.Tensor, indices_do_sample: torch.Tensor
) -> torch.Tensor:
    """``compute_selected_logits`` split by rows over the TP ranks: this
    rank's block of the selected rows (block ``rank`` of ``tp``), full
    vocabulary. Each rank's LM head shard of every row goes out in one
    all-to-all, 1/tp of the all-gather's bytes."""
    from torch.distributed import _functional_collectives as funcol
    from vllm.distributed import get_tp_group

    selected = torch.index_select(hidden_states, 0, indices_do_sample)
    # pyrefly: ignore[not-callable]
    shard = model.compute_logits_shard(selected)  # [rows, vocab / tp]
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
    # pyrefly: ignore[missing-attribute]
    return logits[:, : model.logits_processor.org_vocab_size]


@tpu_compile
def synthetic_verify_head(
    model: torch.nn.Module,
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
    accepted_count, rows, recover_draft, rng_counter = _synthetic_verify_rows_rng_impl(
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
    selected = torch.index_select(hidden_states, 0, rows)
    # pyrefly: ignore[not-callable]
    logits = model.compute_logits(selected)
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


class MiniMaxM3Hooks(ModelHooks):
    """The served reference's model-owned runner steps (module docstring)."""

    def __init__(self, runner: Any = None) -> None:
        del runner
        # Device counter of the synthetic verify's in-graph uniforms
        # (TPU_SPEC_SYNTHETIC_INGRAPH_RNG); seeded like the generator.
        self.synthetic_rng_counter: torch.Tensor | None = None
        self._spec_glue_logged: set[str] = set()
        # This rank's TP rank (int32 [1]) when the synthetic one-row verify
        # splits its requests' rows over the TP ranks; set at load.
        self.synthetic_row_rank: torch.Tensor | None = None
        # apply_top_k of the runner's own non-greedy verify call this chunk.
        self.verify_applies_top_k = True
        self._sampler_variants_seen: set[str] = set()
        self._warm_sampler_variant_names_cache: tuple[str, ...] | None = None
        # The fused non-greedy verify (plan slot ``spec_verify``) on the last
        # PP stage under speculative decoding; None keeps the runner's verify.
        self.spec_verify: FusedSpecVerify | None = None

    # --- load ----------------------------------------------------------------

    def on_load(self, runner: Any) -> None:
        if runner.speculative_config is not None and runner._pp_is_last:
            from vllm_torchtpu.models.minimax_m3.experimental import plan

            fused = plan.selected(runner.vllm_config, "spec_verify")
            self.spec_verify = fused() if fused is not None else None
        if runner.rejection_sampler is not None:
            # The served reference's sampler: the synthetic one-row verify
            # functions, apply_top_k and TPU_SAMPLER_TOP_P_KERNEL.
            assert runner.speculative_config is not None
            runner.rejection_sampler = _TopKRejectionSampler(
                self, runner.speculative_config, runner.device
            )
        # Before any trace: a view parameter costs one eager as_strided
        # program per forward (canonical_buffers.py).
        from vllm_torchtpu.models.minimax_m3.experimental import canonical_buffers

        canonical_buffers.canonicalize(runner.model, "target")
        if runner._is_async_drafter:
            draft = getattr(runner._async_drafter, "draft_model", None)
            if draft is not None:
                canonical_buffers.canonicalize(draft, "draft")
        self.synthetic_row_rank = self._synthetic_row_split_rank(runner)
        if envs.TPU_SAMPLER_TOP_P_KERNEL:
            from vllm_torchtpu.models.minimax_m3.experimental.sample import (
                top_p_sample,
            )

            top_p_sample.arm()
        if envs.TPU_DRAFT_DCP_PAIR_MERGE and runner._is_async_drafter:
            # After the Pallas all-reduce: the exchange runs over its mesh.
            from vllm_torchtpu.models.minimax_m3.experimental.cp_draft_attention import (  # noqa: E501
                arm_pair_merge,
            )

            arm_pair_merge(runner._async_drafter.draft_model)

    # --- sampler: top-p-only variant -----------------------------------------

    @staticmethod
    def sampler_applies_top_k(runner: Any) -> bool:
        """False when speculative decoding is on, top-p is applied and no
        running request sets top-k.

        Then `apply_top_k_top_p` would still run the top-k bisection (32
        reductions over the vocabulary per row) and discard it: every row's
        top_k is 0 (`_padded_sampling_params` maps the vLLM "unset" value,
        vocab_size, and the padding to 0). False drops it from the graph and
        keeps top-p. Returns True whenever the top-k/top-p step is skipped
        altogether or speculative decoding is off, so those paths keep their
        existing graphs.
        """
        if not runner._sampler_applies_topk_topp() or runner.speculative_config is None:
            return True
        return not runner.input_batch.no_top_k

    # --- synthetic one-row verify ------------------------------------------------

    def _log_spec_glue_once(self, flag: str) -> None:
        if flag not in self._spec_glue_logged:
            self._spec_glue_logged.add(flag)
            logger.info("%s=1: spec-decode glue path active", flag)

    @staticmethod
    def synthetic_verify_this_step(
        runner: Any, scheduler_output: "SchedulerOutput"
    ) -> bool:
        """Whether this step's verify chunks take the synthetic one-row path:
        synthetic rejection sampling with nothing that needs every verify
        row's logits (grammar masks, logprobs, min_tokens masks, the thinking
        budget's verify processor, DP-vocab-parallel logits)."""
        return bool(
            envs.TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY
            and runner.rejection_sampler is not None
            and runner.rejection_sampler.synthetic_mode
            and not scheduler_output.has_structured_output_requests
            and runner.input_batch.max_num_logprobs is None
            and not runner._min_tokens.any_in(runner.input_batch.req_id_to_index)
            and not runner._thinking_budget
            and not runner._dp_vocab_logits
        )

    def verify_logits(
        self,
        runner: Any,
        scheduler_output: Any,
        hidden_states: torch.Tensor,
        logits_indices: torch.Tensor,
        md: Any = None,
        cur_start_idx: int = 0,
        cur_end_idx: int = 0,
    ) -> torch.Tensor | None:
        """The synthetic one-row verify's logits (or, with head fusion, its
        sampled output) for a verify chunk that takes it; None otherwise."""
        del logits_indices
        if (
            md is None
            or md.draft_token_ids is None
            or not self.synthetic_verify_this_step(runner, scheduler_output)
        ):
            return None
        if self._synthetic_head_fusion_applies(hidden_states, md):
            return self._run_synthetic_verify_head(
                runner, hidden_states, md, cur_start_idx, cur_end_idx
            )
        return self._synthetic_verify_logits(runner, hidden_states, md)

    def sample_verify_chunk(
        self, runner: Any, chunk: VerifyChunk
    ) -> torch.Tensor | None:
        """A chunk `verify_logits` planned: already sampled by the fused verify
        head, or one logits row per request. A non-greedy, grammar-free,
        processor-free chunk takes the fused verify (`spec_verify`) when the
        plan picks it; any other chunk the stock rejection sampler with the
        step's top-k choice."""
        md = chunk.md
        synthetic_output = getattr(md, "synthetic_output", None)
        if synthetic_output is not None:
            return synthetic_output
        if getattr(md, "synthetic_verify", None) is not None:
            return self._sample_synthetic_verify(
                runner,
                chunk.logits,
                md,
                chunk.cur_start_idx,
                chunk.cur_end_idx,
                chunk.sampling_generator,
            )
        self.verify_applies_top_k = self.sampler_applies_top_k(runner)
        if self.spec_verify is not None:
            inputs = verify_inputs(runner, chunk)
            if inputs is not None:
                return self.spec_verify.sample(inputs)
        return None

    def _plan_synthetic_verify(
        self, runner: Any, md: "SpecDecodeMetadata"
    ) -> torch.Tensor:
        """Decide the chunk's synthetic accepts and return the hidden-state
        row to compute logits for, one per padded request."""
        assert md.draft_token_ids is not None
        assert runner.rejection_sampler is not None
        rates = runner.rejection_sampler.synthetic_conditional_rates
        assert rates is not None
        if envs.TPU_SPEC_SYNTHETIC_INGRAPH_RNG:
            self._log_spec_glue_once("TPU_SPEC_SYNTHETIC_INGRAPH_RNG")
            accepted_count, rows, recover_draft, self.synthetic_rng_counter = (
                synthetic_verify_rows_rng(
                    md.draft_token_ids,
                    md.draft_lengths,
                    md.segment_ids,
                    md.group_indices,
                    md.target_logits_indices,
                    md.bonus_logits_indices,
                    md.final_logits_indices,
                    self._get_synthetic_rng_counter(runner),
                    rates,
                )
            )
            # pyrefly: ignore[missing-attribute]
            md.synthetic_verify = (accepted_count, recover_draft)
            return rows
        accept_u = torch.rand(
            tuple(md.draft_token_ids.shape),
            dtype=torch.float32,
            device=md.draft_token_ids.device,
            generator=runner._get_sampling_generator(),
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
            rates,
        )
        # pyrefly: ignore[missing-attribute]
        md.synthetic_verify = (accepted_count, recover_draft)
        return rows

    def _get_synthetic_rng_counter(self, runner: Any) -> torch.Tensor:
        """The device int32 counter of the synthetic verify's in-graph
        uniforms, created on first use from ``model_config.seed`` (the same
        value on every worker, so a replica's TP ranks draw alike)."""
        if self.synthetic_rng_counter is None:
            self.synthetic_rng_counter = torch.tensor(
                initial_rng_counter(int(runner.model_config.seed or 0)),
                dtype=torch.int32,
            ).to(runner.device)
        return self.synthetic_rng_counter

    def synthetic_rows_split(self, padded_num_reqs: int) -> bool:
        """Whether a synthetic verify of ``padded_num_reqs`` rows splits them
        over the TP ranks (`_synthetic_verify_logits`)."""
        from vllm.distributed import get_tensor_model_parallel_world_size

        tp = get_tensor_model_parallel_world_size()
        return (
            self.synthetic_row_rank is not None
            and padded_num_reqs % tp == 0
            and padded_num_reqs // tp >= SYNTHETIC_ROW_SPLIT_MIN_ROWS
        )

    @staticmethod
    def _synthetic_row_split_rank(runner: Any) -> torch.Tensor | None:
        """This rank's TP rank as a device tensor when the synthetic verify's
        rows can be split over the TP ranks (the model computes its LM head
        shard, the TP group spans the step), else None."""
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        if not (
            envs.TPU_SPEC_SYNTHETIC_ROW_SPLIT
            and runner.speculative_config is not None
            and runner._pp_is_last
            and not runner.is_pooling_model
            and hasattr(runner.model, "compute_logits_shard")
            and get_tensor_model_parallel_world_size() > 1
            # An idle lockstep engine replays the busy ranks' collectives;
            # its dummy steps issue the gathered path's.
            and not runner._dp_lockstep_enabled()
        ):
            return None
        logger.info(
            "Synthetic verify: request rows split over %d TP ranks.",
            get_tensor_model_parallel_world_size(),
        )
        return torch.tensor(
            [get_tensor_model_parallel_rank()], dtype=torch.int32, device=runner.device
        )

    def _synthetic_verify_logits(
        self, runner: Any, hidden_states: torch.Tensor, md: "SpecDecodeMetadata"
    ) -> torch.Tensor:
        """Plan the synthetic verify and compute its logits: one row per
        padded request (`compute_selected_logits`), or this rank's block of
        those rows when they split over the TP ranks
        (`compute_selected_logit_rows`, marked on ``md``)."""
        rows = self._plan_synthetic_verify(runner, md)
        if not self.synthetic_rows_split(rows.shape[0]):
            # pyrefly: ignore[missing-attribute]
            md.synthetic_row_rank = None
            return runner.compute_selected_logits(hidden_states, rows)
        # pyrefly: ignore[missing-attribute]
        md.synthetic_row_rank = self.synthetic_row_rank
        return compute_selected_logit_rows(runner.model, hidden_states, rows)

    @staticmethod
    def _synthetic_head_fusion_applies(
        hidden_states: torch.Tensor, md: "SpecDecodeMetadata"
    ) -> bool:
        """TPU_SPEC_SYNTHETIC_HEAD_FUSION on a decode-only verify chunk: every
        hidden-state row is a verify row, so the fused program's shapes are
        the (padded_logits_length, padded_num_reqs) pairs the precompile
        warms."""
        return bool(
            envs.TPU_SPEC_SYNTHETIC_HEAD_FUSION
            and envs.TPU_SPEC_SYNTHETIC_INGRAPH_RNG
            and md.draft_token_ids is not None
            and hidden_states.shape[0] == md.draft_token_ids.shape[0]
        )

    def _run_synthetic_verify_head(
        self,
        runner: Any,
        hidden_states: torch.Tensor,
        md: "SpecDecodeMetadata",
        cur_start_idx: int,
        cur_end_idx: int,
    ) -> torch.Tensor:
        """`_plan_synthetic_verify` + `compute_selected_logits` +
        `_sample_synthetic_verify` as one program (synthetic_verify_head).
        Parks the rejection output on ``md`` for `sample_verify_chunk` and
        returns it in place of the step's logits."""
        assert md.draft_token_ids is not None
        assert runner.rejection_sampler is not None
        rates = runner.rejection_sampler.synthetic_conditional_rates
        assert rates is not None
        assert runner.speculative_config is not None
        self._log_spec_glue_once("TPU_SPEC_SYNTHETIC_HEAD_FUSION")
        temperatures, top_k, top_p = runner._padded_sampling_params(
            cur_start_idx,
            cur_end_idx,
            md.draft_lengths.shape[0],
            torch.float32,
            hidden_states.device,
        )
        topk_candidates = runner._sampler_topk_candidates(
            cur_start_idx, cur_end_idx, None
        )
        apply_topk_topp = runner._sampler_applies_topk_topp()
        apply_top_k = self.sampler_applies_top_k(runner)
        self._note_sampler_variant(
            runner, topk_candidates, apply_topk_topp, apply_top_k
        )
        out, self.synthetic_rng_counter = synthetic_verify_head(
            runner.model,
            hidden_states,
            md.draft_token_ids,
            md.draft_lengths,
            md.segment_ids,
            md.group_indices,
            md.target_logits_indices,
            md.bonus_logits_indices,
            md.final_logits_indices,
            self._get_synthetic_rng_counter(runner),
            rates,
            temperatures,
            top_k,
            top_p,
            runner.speculative_config.num_speculative_tokens,
            topk_candidates,
            apply_topk_topp,
            apply_top_k,
        )
        # pyrefly: ignore[missing-attribute]
        md.synthetic_output = out
        return out

    def _sample_synthetic_verify(
        self,
        runner: Any,
        logits: torch.Tensor,
        md: "SpecDecodeMetadata",
        cur_start_idx: int,
        cur_end_idx: int,
        sampling_generator: torch.Generator | None,
    ) -> torch.Tensor:
        """`sample_verify_chunk` for a chunk planned by
        `_plan_synthetic_verify`: ``logits`` holds one row per request."""
        # pyrefly: ignore[missing-attribute]
        assert md.synthetic_verify is not None and md.draft_token_ids is not None
        assert runner.speculative_config is not None
        # pyrefly: ignore[not-iterable]
        accepted_count, recover_draft = md.synthetic_verify
        padded_num_reqs = md.draft_lengths.shape[0]
        temperatures, top_k, top_p = runner._padded_sampling_params(
            cur_start_idx, cur_end_idx, padded_num_reqs, logits.dtype, logits.device
        )
        topk_candidates = runner._sampler_topk_candidates(
            cur_start_idx, cur_end_idx, None
        )
        apply_topk_topp = runner._sampler_applies_topk_topp()
        apply_top_k = self.sampler_applies_top_k(runner)
        self._note_sampler_variant(
            runner, topk_candidates, apply_topk_topp, apply_top_k
        )
        k = runner.speculative_config.num_speculative_tokens
        # The in-graph draw covers the gathered (unsplit) rows; a TP row
        # split keeps the generator's uniforms (synthetic_sample_rows_and_assemble).
        # pyrefly: ignore[missing-attribute]
        if envs.TPU_SPEC_SYNTHETIC_INGRAPH_RNG and md.synthetic_row_rank is None:
            out, self.synthetic_rng_counter = synthetic_sample_and_assemble_rng(
                logits,
                recover_draft,
                accepted_count,
                temperatures,
                top_k,
                top_p,
                self._get_synthetic_rng_counter(runner),
                md.draft_token_ids,
                md.draft_lengths,
                md.segment_ids,
                md.group_indices,
                k,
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
        # pyrefly: ignore[missing-attribute]
        if md.synthetic_row_rank is None:
            sample, rows_args = synthetic_sample_and_assemble, ()
        else:
            sample = synthetic_sample_rows_and_assemble
            rows_args = (md.synthetic_row_rank,)
        return sample(
            logits,
            # pyrefly: ignore[bad-argument-type]
            *rows_args,
            recover_draft,
            accepted_count,
            temperatures,
            # pyrefly: ignore[bad-argument-count]
            top_k,
            top_p,
            recover_u,
            md.draft_token_ids,
            md.draft_lengths,
            md.segment_ids,
            md.group_indices,
            k,
            # pyrefly: ignore[bad-keyword-argument]
            topk_candidates=topk_candidates,
            # pyrefly: ignore[bad-keyword-argument]
            apply_topk_topp=apply_topk_topp,
            # pyrefly: ignore[bad-keyword-argument]
            apply_top_k=apply_top_k,
        )

    def _note_sampler_variant(
        self,
        runner: Any,
        topk_candidates: int,
        apply_topk_topp: bool,
        apply_top_k: bool,
    ) -> None:
        """Logs, once per variant, the synthetic-verify sampler variants
        serving runs and whether warm-up compiled them."""
        if not envs.TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS:
            return
        name = sampler_variant_name(topk_candidates, apply_topk_topp, apply_top_k)
        if name in self._sampler_variants_seen:
            return
        self._sampler_variants_seen.add(name)
        warmed = self.warm_sampler_variant_names(runner)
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

    def precompile(self, runner: Any) -> None:
        """The model's verify warm-up (`_precompile_verify`) when the runner
        warmed verify (an async drafter, not prefill-only MTP), then
        compute_selected_logit_rows at every (token bucket, request count) the
        synthetic verify's TP row split takes."""
        if runner._is_async_drafter and not runner._mtp_prefill_only:
            self._precompile_verify(runner)
        self._precompile_selected_logit_rows(runner)

    def _precompile_selected_logit_rows(self, runner: Any) -> None:
        if not (
            envs.TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY
            and self.synthetic_row_rank is not None
            and runner.rejection_sampler is not None
            and runner.rejection_sampler.synthetic_mode
        ):
            return
        hsize = runner.model_config.get_hidden_size()
        with runner._precompile_timed("compute_selected_logit_rows"):
            for num_tokens in runner.num_tokens_paddings:
                dummy_hidden = torch.zeros(
                    (num_tokens, hsize), dtype=runner._hidden_states_dtype
                ).to(runner.device)
                for num_reqs in runner.num_reqs_paddings:
                    if self.synthetic_rows_split(num_reqs):
                        indices = torch.zeros(num_reqs, dtype=torch.int32).to(
                            runner.device
                        )
                        out = compute_selected_logit_rows(
                            runner.model, dummy_hidden, indices
                        )
                        synchronize_tensors(out)
                    if num_reqs >= min(num_tokens, runner.max_num_reqs):
                        break

    @staticmethod
    def rejection_sampler_pairs(runner: Any) -> list[tuple[int, int]]:
        """The (padded_logits_length, padded_num_reqs) pairs the runner's
        `_precompile_rejection_sampler` sweeps, unrotated."""
        assert runner.speculative_config is not None
        k = runner.speculative_config.num_speculative_tokens
        max_logits_len = _get_padded_token_len(
            runner.num_tokens_paddings,
            min(runner.max_num_reqs * (k + 1), runner.num_tokens_paddings[-1]),
        )
        pairs = []
        for num_tokens in runner.num_tokens_paddings:
            if num_tokens > max_logits_len:
                break
            for num_reqs in runner.num_reqs_paddings:
                if not runner._spec_verify_bucket_reachable(num_tokens, num_reqs):
                    continue
                pairs.append((num_tokens, num_reqs))
                if num_reqs >= min(num_tokens, runner.max_num_reqs):
                    break
        return pairs

    @staticmethod
    def _synthetic_verify(runner: Any) -> bool:
        return bool(
            envs.TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY
            and runner.rejection_sampler is not None
            and runner.rejection_sampler.synthetic_mode
        )

    def skip_verify_precompile(self, runner: Any) -> bool:
        """Steps that can take the synthetic one-row verify never reach the
        full rejection sampler, so with TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY
        (and no greedy head) the runner's rejection-sampler sweep is skipped
        and only the synthetic verify programs are warmed (`precompile`). A
        step that falls back to the full path (logprobs, grammar, min_tokens)
        compiles its verify graphs on first use instead."""
        return bool(
            self._synthetic_verify(runner)
            and envs.TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY
            and runner._greedy_head_owner is None
        )

    def _precompile_verify(self, runner: Any) -> None:
        """The verify programs next to the runner's rejection-sampler sweep:
        its top-p-only variant when that sweep ran (`skip_verify_precompile`
        False); with the synthetic one-row verify, that verify and its fused
        heads. The runner's sweep warms the top-k graphs (the sampler's
        ``apply_top_k`` is the default True until the first verify step)."""
        assert runner.rejection_sampler is not None
        synthetic = self._synthetic_verify(runner)
        synthetic_only = self.skip_verify_precompile(runner)
        if not synthetic_only:
            self._precompile_rejection_sampler_top_p(runner)
            self._precompile_spec_verify(runner)
        head_pairs = self.rejection_sampler_pairs(runner)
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
                    ",".join(self.warm_sampler_variant_names(runner)),
                )
            pairs = _rotate_precompile_sweep(head_pairs, "rejection_sampler")
            with runner._precompile_timed("synthetic_verify"):
                for num_tokens, num_reqs in pairs:
                    self._precompile_synthetic_verify(
                        runner, *verify_warm_inputs(runner, num_tokens, num_reqs)
                    )
                    logger.info(
                        "  -- padded_logits_length: %d, num_seqs: %d",
                        num_tokens,
                        num_reqs,
                    )
        self._precompile_synthetic_verify_heads(runner, head_pairs)

    def _precompile_spec_verify(self, runner: Any) -> None:
        """Every fused-verify program `sample_verify_chunk` can pick, at each
        pair of the runner's rejection-sampler sweep (which runs whenever
        this does), for each of the runner's (topk_candidates,
        apply_topk_topp) choices."""
        if self.spec_verify is None:
            return
        variants = list(random_sampler_variants(runner._topk_candidate_blocks()))
        pairs = _rotate_precompile_sweep(
            self.rejection_sampler_pairs(runner), "rejection_sampler"
        )
        with runner._precompile_timed("spec_verify_fused"):
            for num_tokens, num_reqs in pairs:
                self.spec_verify.precompile(
                    warm_verify_inputs(runner, num_tokens, num_reqs), variants
                )

    def _precompile_rejection_sampler_top_p(self, runner: Any) -> None:
        """The non-greedy rejection sampler with top-p only (no request sets
        top-k), next to the graphs the runner's sweep warms."""
        assert runner.rejection_sampler is not None
        assert runner.speculative_config is not None
        k = runner.speculative_config.num_speculative_tokens
        device = runner.device
        pairs = _rotate_precompile_sweep(
            self.rejection_sampler_pairs(runner), "rejection_sampler"
        )
        with runner._precompile_timed("rejection_sampler_top_p"):
            for num_tokens, num_reqs in pairs:
                (
                    draft_token_ids,
                    target_logits_indices,
                    segment_ids,
                    group_indices,
                    draft_lengths,
                    bonus_logits_indices,
                    warm_accept_u,
                ) = verify_warm_inputs(runner, num_tokens, num_reqs)
                dummy_logits = torch.zeros(
                    (num_tokens, runner.vocab_size), dtype=runner._hidden_states_dtype
                ).to(device)
                bonus_logits, target_logits = (
                    runner.spec_gather_bonus_and_target_logits(
                        dummy_logits, bonus_logits_indices, target_logits_indices
                    )
                )
                temps = torch.ones((num_reqs, 1), dtype=runner._hidden_states_dtype).to(
                    device
                )
                top_k = torch.zeros((num_reqs, 1), dtype=torch.int32).to(device)
                top_p = torch.ones((num_reqs, 1), dtype=torch.float32).to(device)
                bonus_u = torch.zeros(
                    (num_reqs, runner.vocab_size), dtype=torch.float32
                ).to(device)
                bonus_token_ids = sample_from_logits_top_k(
                    bonus_logits, temps, bonus_u, top_k, top_p, apply_top_k=False
                ).view(-1)
                out = runner.rejection_sampler(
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
        runner: Any,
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
        which the runner's `_precompile_compute_selected_logits` warms."""
        assert runner.rejection_sampler is not None
        rates = runner.rejection_sampler.synthetic_conditional_rates
        assert rates is not None
        assert runner.speculative_config is not None
        device = runner.device
        k = runner.speculative_config.num_speculative_tokens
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
                rates,
            )
        logits = torch.zeros(
            (num_reqs, runner.vocab_size), dtype=runner._hidden_states_dtype
        ).to(device)
        temps = torch.ones((num_reqs, 1), dtype=runner._hidden_states_dtype).to(device)
        top_k = torch.zeros((num_reqs, 1), dtype=torch.int32).to(device)
        top_p = torch.ones((num_reqs, 1), dtype=torch.float32).to(device)
        recover_u = torch.zeros((num_reqs, runner.vocab_size), dtype=torch.float32).to(
            device
        )
        variants = self.warm_sampler_variants(runner)
        if envs.TPU_SPEC_SYNTHETIC_INGRAPH_RNG:
            # A dummy counter: warming must not advance the serving one.
            counter = torch.zeros((), dtype=torch.int32).to(device)
            accepted_count, _, recover_draft, _ = synthetic_verify_rows_rng(
                draft_token_ids,
                draft_lengths,
                segment_ids,
                group_indices,
                target_logits_indices,
                bonus_logits_indices,
                final_logits_indices,
                counter,
                rates,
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
                    k,
                    **variant,
                )
                synchronize_tensors(out)
        samplers: list[tuple] = []
        if not envs.TPU_SPEC_SYNTHETIC_INGRAPH_RNG:
            samplers.append((synthetic_sample_and_assemble, logits, ()))
        if self.synthetic_rows_split(num_reqs):
            from vllm.distributed import get_tensor_model_parallel_world_size

            rows = logits[: num_reqs // get_tensor_model_parallel_world_size()]
            samplers.append(
                (synthetic_sample_rows_and_assemble, rows, (self.synthetic_row_rank,))
            )
        for (sample, sample_logits, rows_args), variant in itertools.product(
            samplers, variants
        ):
            out = sample(
                sample_logits,
                *rows_args,
                # pyrefly: ignore[unbound-name]
                recover_draft,
                # pyrefly: ignore[unbound-name]
                accepted_count,
                temps,
                top_k,
                top_p,
                recover_u,
                draft_token_ids,
                draft_lengths,
                segment_ids,
                group_indices,
                k,
                **variant,
            )
            synchronize_tensors(out)

    def _precompile_synthetic_verify_heads(
        self, runner: Any, pairs: list[tuple[int, int]]
    ) -> None:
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
            and runner.rejection_sampler is not None
            and runner.rejection_sampler.synthetic_mode
        ):
            return
        assert runner.rejection_sampler.synthetic_conditional_rates is not None
        assert runner.speculative_config is not None
        variants = self.warm_sampler_variants(runner)
        hsize = runner.model_config.get_hidden_size()
        counter = torch.zeros((), dtype=torch.int32).to(runner.device)
        with runner._precompile_timed("synthetic_verify_head"):
            for num_tokens, num_reqs in pairs:
                self._precompile_synthetic_verify_head(
                    runner, num_tokens, num_reqs, hsize, counter, variants
                )

    def _precompile_synthetic_verify_head(
        self,
        runner: Any,
        num_tokens: int,
        num_reqs: int,
        hsize: int,
        counter: torch.Tensor,
        variants: list[dict],
    ) -> None:
        assert runner.rejection_sampler is not None
        assert runner.speculative_config is not None
        device = runner.device
        hidden = torch.zeros((num_tokens, hsize), dtype=runner._hidden_states_dtype).to(
            device
        )
        (
            draft_token_ids,
            target_logits_indices,
            segment_ids,
            group_indices,
            draft_lengths,
            bonus_logits_indices,
            _,
        ) = verify_warm_inputs(runner, num_tokens, num_reqs)
        temps = torch.ones((num_reqs, 1), dtype=torch.float32).to(device)
        top_k = torch.zeros((num_reqs, 1), dtype=torch.int32).to(device)
        top_p = torch.ones((num_reqs, 1), dtype=torch.float32).to(device)
        # Serving's final_logits_indices is its own tensor (see
        # `_precompile_synthetic_verify`).
        final_logits_indices = (
            torch.zeros_like(target_logits_indices)
            if envs.TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS
            else target_logits_indices
        )
        for variant in variants:
            out, _ = synthetic_verify_head(
                runner.model,
                hidden,
                draft_token_ids,
                draft_lengths,
                segment_ids,
                group_indices,
                target_logits_indices,
                bonus_logits_indices,
                final_logits_indices,
                counter,
                runner.rejection_sampler.synthetic_conditional_rates,
                temps,
                top_k,
                top_p,
                runner.speculative_config.num_speculative_tokens,
                variant.get("topk_candidates", 0),
                variant.get("apply_topk_topp", True),
                variant.get("apply_top_k", True),
            )
            synchronize_tensors(out)

    def warm_sampler_variants(self, runner: Any) -> list[dict]:
        """Keyword arguments of the synthetic-verify sampler variants to warm,
        in SAMPLER_VARIANTS order."""
        names = self.warm_sampler_variant_names(runner)
        variants: dict[str, dict] = {
            "full": {},
            "no_topk_topp": {"apply_topk_topp": False},
            "top_p": {"apply_top_k": False},
        }
        if blocks := runner._topk_candidate_blocks():
            variants["topk_candidates"] = {"topk_candidates": blocks}
        return [variants[n] for n in SAMPLER_VARIANTS if n in variants and n in names]

    def warm_sampler_variant_names(self, runner: Any) -> tuple[str, ...]:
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
                    runner.model_config.get_diff_sampling_param(),
                    runner.vocab_size,
                    runner._topk_candidate_blocks(),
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


def verify_warm_inputs(
    runner: Any, num_tokens: int, num_reqs: int
) -> tuple[torch.Tensor, ...]:
    """Zero verify inputs at one (padded_logits_length, padded_num_reqs)
    pair, in `_precompile_synthetic_verify`'s argument order; dtypes mirror
    get_spec_decode_metadata."""

    def zeros(n: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(n, dtype=dtype).to(runner.device)

    return (
        zeros(num_tokens, torch.int32),  # draft_token_ids
        zeros(num_tokens, torch.int32),  # target_logits_indices
        zeros(num_tokens, torch.int64),  # segment_ids
        zeros(num_tokens, torch.int32),  # group_indices
        zeros(num_reqs, torch.int32),  # draft_lengths
        zeros(num_reqs, torch.int32),  # bonus_logits_indices
        zeros(num_tokens, torch.float32),  # warm_accept_u
    )
