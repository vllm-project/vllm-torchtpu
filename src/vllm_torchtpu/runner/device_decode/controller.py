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
"""The opt-in device-decode path (VLLM_TPU_DEVICE_DECODE): which steps run on
the decode slots, the device step itself, and the stock steps' write-back.

A pure-decode step whose requests all own a decode-ready slot builds its
inputs on the device (`inputs`), runs the stock backbone and logits programs,
then samples, advances the slots and packs its outputs in one program (`head`)
that reaches the host in one copy. Any other step runs on the stock path,
draws its sampling noise from the same keyed RNG and writes its outcome back
into the slots, so a request samples the same token on either path.
"""

from __future__ import annotations

import contextlib
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from vllm.forward_context import set_forward_context
from vllm.v1.outputs import ModelRunnerOutput

from vllm_torchtpu import envs
from vllm_torchtpu.layers.core.sequence_layout import (
    AllSequenceLayoutPlanner,
    SequenceLayoutPlan,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.runner.device_decode.head import (
    PackedLayout,
    SamplerVariant,
    decode_head,
    head_key,
    precompile_head,
)
from vllm_torchtpu.runner.device_decode.inputs import (
    DecodeInputs,
    DecodeShape,
    WalkGeometry,
    build_decode_attention_metadata,
    precompile_prepare,
    prepare_decode_inputs,
)
from vllm_torchtpu.runner.device_decode.rng import counter_uniform_for_rows_impl
from vllm_torchtpu.runner.device_decode.slots import (
    MIRROR_MISMATCH,
    SLOT_NOT_READY,
    DecodeSlots,
    SlotConfig,
    StockChunkPlan,
)
from vllm_torchtpu.runner.tpu_runner_async_output import (
    AsyncTPUCopyState,
    AsyncTPUModelRunnerOutput,
    DeviceDecodeInvariantError,
)
from vllm_torchtpu.tracing.annotation import TraceAnnotation
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

# Why a step runs on the stock path, in the order they are checked; the
# slot checks (`slots.SLOT_NOT_READY`, `slots.MIRROR_MISMATCH`) come between
# ENCODER_OR_KV and UNREGISTERED_SHAPE.
NOT_PURE_DECODE = "not_pure_decode"
MULTI_CHUNK = "multi_chunk"
STRUCTURED_OUTPUT = "structured_output"
MIN_TOKENS = "min_tokens"
PROMPT_LOGPROBS = "prompt_logprobs"
UNSUPPORTED_SAMPLING = "unsupported_sampling"
ENCODER_OR_KV = "encoder_or_kv"
UNREGISTERED_SHAPE = "unregistered_shape"
# The other counter.
DEVICE_STEPS = "device_steps"

# Checked right after UNREGISTERED_SHAPE: the step's decode shape compiled,
# but VLLM_TPU_DEVICE_DECODE_SAMPLERS / _LOGPROBS left its sampler variant's
# head program out of the warmup, so the step runs on the stock path.
UNCOMPILED_SAMPLER = "uncompiled_sampler"

# A request whose slot disagrees with the runner on this many checks in a
# row points at a slot bug, not at a rollback the write-back repairs. A
# check where every mirror agrees ends the row; a step that never reaches
# the check leaves it as it is.
_MAX_MIRROR_MISMATCHES = 3


def stock_uniform_key(num_rows_padded: int, vocab_size: int) -> tuple:
    return ("stock_uniform", num_rows_padded, vocab_size)


def stock_uniform_impl(
    seed_lo: torch.Tensor,
    seed_hi: torch.Tensor,
    plan: torch.Tensor,
    vocab_size: int,
) -> torch.Tensor:
    """The plain body of `stock_uniform`."""
    return counter_uniform_for_rows_impl(
        seed_lo, seed_hi, plan[:, 0], plan[:, 1], vocab_size
    )


# The plan enters whole and is sliced inside the program, as the write-back
# slices it: its columns passed in would be strided views.
_stock_uniform_compiled = torch.compile(
    stock_uniform_impl, backend="tpu", fullgraph=True, dynamic=False
)


def stock_uniform(
    seed_lo: torch.Tensor,
    seed_hi: torch.Tensor,
    plan: torch.Tensor,
    vocab_size: int,
) -> torch.Tensor:
    """float32 [P, vocab_size] sampling noise for the rows of a stock
    chunk's plan (`StockChunkPlan.to_device`: int32 [P, 4] whose first two
    columns are the slot and the position), each row keyed by its slot's seed
    and its position, as the head keys it."""
    fn = _stock_uniform_compiled if plan.device.type == "tpu" else stock_uniform_impl
    with torch.no_grad():
        return fn(seed_lo, seed_hi, plan, vocab_size)


@dataclass(frozen=True)
class StockChunk:
    """A stock-sampled chunk's slot write-back plan, uploaded once for both
    its sampling noise and its write-back."""

    plan: StockChunkPlan
    # int32 [P, 4]: `plan.to_device`.
    plan_dev: torch.Tensor
    slots: DecodeSlots

    def uniform(self, vocab_size: int) -> torch.Tensor:
        """float32 [P, vocab_size] sampling noise, each row keyed by its
        request's seed and the position it samples at, as the head keys it."""
        return stock_uniform(
            self.slots.seed_lo, self.slots.seed_hi, self.plan_dev, vocab_size
        )


@dataclass
class DeviceDecodeState:
    """The `execute_model_state` a device step leaves for `sample_tokens`."""

    scheduler_output: Any
    shape: DecodeShape
    variant: SamplerVariant
    idx_mapping: torch.Tensor
    logits: torch.Tensor
    # int32 [num_reqs]: the input position of each request, before the step.
    expected_positions: np.ndarray


class DeviceDecodeController:
    """Owns the decode slots and decides, step by step, whether a step runs
    on the device (`try_execute`, `sample_tokens`) or on the stock path,
    whose chunks it then writes back (`stock_chunk_plan`,
    `after_stock_sampling`). Every decision is a function of the scheduler
    output and the host mirrors, so all TP ranks take the same path.

    `enabled` allows device steps; the slots, once built, serve the stock
    steps for the rest of the run even after a check turns device steps
    off."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.enabled = False
        self.disabled_reason: str | None = None
        self.slots: DecodeSlots | None = None
        self.geometry: WalkGeometry | None = None
        # Every program compiled at startup. A step whose programs are not in
        # it runs on the stock path instead of compiling mid-serving.
        self.registry: set[tuple] = set()
        self._counters: Counter[str] = Counter()
        # Live requests asking for logits processing the TPU samplers skip.
        self._logits_processor_reqs: set[str] = set()
        self._mirror_mismatches: tuple[str | None, int] = (None, 0)
        self._ones = np.ones(0, dtype=np.int32)

    @classmethod
    def maybe_create(cls, runner: Any) -> DeviceDecodeController | None:
        """A controller for `runner` when VLLM_TPU_DEVICE_DECODE is set."""
        return cls(runner) if envs.VLLM_TPU_DEVICE_DECODE else None

    def static_gate_failures(self) -> list[str]:
        """The configuration features the device path does not support."""
        r = self.runner
        parallel = r.parallel_config
        checks = (
            ("pooling", r.is_pooling_model),
            ("speculative decoding", r.speculative_config is not None),
            ("pipeline parallelism", parallel.pipeline_parallel_size > 1),
            (
                "prefill context parallelism",
                r.pcp_manager is not None
                or not isinstance(r.sequence_layout_planner, AllSequenceLayoutPlanner),
            ),
            ("decode context parallelism", parallel.decode_context_parallel_size > 1),
            ("M-RoPE", r.uses_mrope),
            ("multimodal", r.supports_mm_inputs),
            ("LoRA", r.lora_config is not None),
            ("KV transfer", r.vllm_config.kv_transfer_config is not None),
            ("DP lockstep", r._dp_lockstep_enabled()),
            ("VLLM_TPU_MOST_MODEL_LEN", r.most_model_len is not None),
            # Set by TPU_GREEDY_TOP_TOKENS, and by tpu_vocab_parallel_sampling
            # "greedy" or "all": greedy rows sample without the full logits.
            ("greedy top tokens", r._greedy_head_owner is not None),
            ("TPU_DP_VOCAB_PARALLEL", r._dp_vocab_logits),
            # tpu_vocab_parallel_sampling "all": random rows too. A device step
            # samples from the full logits.
            ("vocab-parallel sampling", r._distributed_sampling_owner is not None),
            # A device step returns no routed experts.
            ("routed experts", r.vllm_config.aux_output_config.enabled),
            ("enforce_eager", r.model_config.enforce_eager),
            # VLLM_TPU_DEVICE_DECODE_SAMPLERS and _LOGPROBS name no variant
            # this configuration reaches, e.g. only "top" at max_logprobs 0.
            ("no head program to compile", not self.head_variants()),
        )
        return [name for name, unsupported in checks if unsupported]

    def head_variants(self) -> list[SamplerVariant]:
        """The sampler variants the head compiles for: each one a batch can
        need under this configuration, kept to the sampler graphs and logprob
        widths VLLM_TPU_DEVICE_DECODE_SAMPLERS and _LOGPROBS name when set."""
        return SamplerVariant.all_variants(
            self.runner,
            envs.VLLM_TPU_DEVICE_DECODE_SAMPLERS,
            envs.VLLM_TPU_DEVICE_DECODE_LOGPROBS,
        )

    def precompile_heads(self) -> None:
        """Compiles the head and the stock-path noise programs. Runs from
        `_precompile_sampling_subgraphs`, as the stock sampler programs
        compile: in the profile run, when there is one, the memory probe sees
        their HBM before the KV cache is sized."""
        if self.static_gate_failures():
            return
        r = self.runner
        variants = self.head_variants()
        samplers = envs.VLLM_TPU_DEVICE_DECODE_SAMPLERS
        logprobs = envs.VLLM_TPU_DEVICE_DECODE_LOGPROBS
        if samplers is not None or logprobs is not None:
            reachable = SamplerVariant.all_variants(r)
            logger.info_once(
                "VLLM_TPU_DEVICE_DECODE_SAMPLERS=%s, "
                "VLLM_TPU_DEVICE_DECODE_LOGPROBS=%s: the device-decode head "
                "compiles %d of the %d sampler variants this configuration "
                "reaches (%s). A pure-decode step that needs another one runs "
                "on the stock path.",
                ",".join(samplers) if samplers is not None else "unset",
                ",".join(logprobs) if logprobs is not None else "unset",
                len(variants),
                len(reachable),
                ", ".join(
                    sorted({f"{v.sampler_kind}/{v.logprob_kind}" for v in variants})
                ),
            )
        self.registry.update(precompile_head(r, variants, r.num_reqs_paddings))
        self.registry.update(self._precompile_stock_uniform())

    def initialize_and_precompile(self) -> None:
        """Builds the slots and compiles the rest of the device-decode
        programs at the end of `capture_model`, or records why the path stays
        off."""
        failures = self.static_gate_failures()
        if failures:
            self.disabled_reason = "unsupported configuration: " + ", ".join(failures)
            logger.warning(
                "VLLM_TPU_DEVICE_DECODE is set, but every step runs on the "
                "stock decode path: %s.",
                self.disabled_reason,
            )
            return
        r = self.runner
        self.slots = DecodeSlots(SlotConfig.from_runner(r), r.device)
        self.geometry = WalkGeometry.from_runner(r)
        self._ones = np.ones(r.max_num_reqs, dtype=np.int32)
        shapes = DecodeShape.all_decode_shapes(r)
        with r._precompile_timed("device_decode_prepare"):
            self.registry.update(
                precompile_prepare(r, self.slots, self.geometry, shapes)
            )
        with r._precompile_timed("device_decode_slot_writes"):
            self.registry.update(self.slots.precompile(r))
        if r.device.type == "tpu":
            self._dry_steps(shapes)
        self.enabled = True
        logger.info(
            "Device decode is on: %d programs compiled for %d decode shapes.",
            len(self.registry),
            len(shapes),
        )

    def on_states_updated(self, scheduler_output: Any) -> None:
        """Follows the runner's requests after `_update_states`, on every
        step, also those without tokens: frees and allocates slots, then
        writes the slot rows that changed."""
        if self.slots is None:
            return
        # Finished and preempted requests leave, as their slots do. A
        # preempted request comes back as a new request when it resumes.
        self._logits_processor_reqs.difference_update(
            scheduler_output.finished_req_ids
            | (scheduler_output.preempted_req_ids or set())
        )
        for new_req in scheduler_output.scheduled_new_reqs:
            params = new_req.sampling_params
            if params is not None and (params.min_p > 0.0 or params.logit_bias):
                self._logits_processor_reqs.add(new_req.req_id)
            else:
                self._logits_processor_reqs.discard(new_req.req_id)
        self.slots.sync_from_runner(self.runner, scheduler_output)
        self.slots.apply_staged_writes(self.runner)

    def try_execute(self, scheduler_output: Any, target_num_chunks: int) -> bool:
        """Dispatches the step's forward and logits from the slots and leaves
        a `DeviceDecodeState` for `sample_tokens`, or returns False to leave
        the step to the stock path."""
        if not self.enabled:
            return False
        plan = self._plan_step(scheduler_output, target_num_chunks)
        if isinstance(plan, str):
            self._count_stock_step(plan)
            return False
        shape, variant = plan
        r = self.runner
        assert self.slots is not None and self.geometry is not None
        num_reqs = shape.num_reqs
        idx_np = self.slots.idx_mapping_host(r.input_batch.req_ids[:num_reqs])
        expected_positions = r.input_batch.num_computed_tokens_cpu[:num_reqs].astype(
            np.int32
        )
        r._wait_input_staging_fence()
        r.seq_lens_np[:num_reqs] = expected_positions + 1
        r._check_attention_schedule(num_reqs, self._ones[:num_reqs], num_reqs)
        idx_mapping = r._upload_unless_unchanged(
            "device_decode_idx", torch.from_numpy(idx_np)
        )
        offsets = self._prefill_ckpt_offsets(num_reqs, shape.target_rows)
        inputs = prepare_decode_inputs(
            self.slots, idx_mapping, shape, self.geometry, offsets
        )
        attn_metadata = build_decode_attention_metadata(r, inputs, shape, offsets)
        r._last_sequence_layout_plan = self._layout_plan(scheduler_output, shape)
        r._collect_mamba_state_seed_copies(scheduler_output, 0, num_reqs)
        r._flush_mamba_state_seed_copies()
        r._record_input_staging_fence()
        r._token_padding_update(shape.num_tokens_padded)
        logits = self._forward(
            attn_metadata, inputs, shape, r._stage_timing.stage("main_forward")
        )
        self.slots.note_device_step(idx_np[:num_reqs])
        self._counters[DEVICE_STEPS] += 1
        r.execute_model_state = DeviceDecodeState(
            scheduler_output=scheduler_output,
            shape=shape,
            variant=variant,
            idx_mapping=idx_mapping,
            logits=logits,
            expected_positions=expected_positions,
        )
        return True

    def sample_tokens(
        self, state: DeviceDecodeState, grammar_output: Any
    ) -> ModelRunnerOutput | AsyncTPUModelRunnerOutput:
        """The device step's head and single copy, then the bookkeeping
        `TPUModelRunner.sample_tokens` does for a plain one-chunk step."""
        assert grammar_output is None, "a structured-output step ran on the device"
        r = self.runner
        slots = self.slots
        assert slots is not None
        shape, variant = state.shape, state.variant
        with r._stage_timing.stage("sample"):
            tokens, packed = decode_head(
                state.logits,
                state.idx_mapping,
                slots.num_computed,
                slots.last_token,
                slots.temperature,
                slots.top_k,
                slots.top_p,
                slots.seed_lo,
                slots.seed_hi,
                variant=variant,
                null_slot=slots.config.null_slot,
            )
        layout = PackedLayout(shape.num_reqs_padded, variant.num_logprobs)
        with r._stage_timing.stage("sampled_token_d2h"):
            copy_state = AsyncTPUCopyState.from_packed(
                packed, layout, shape.num_reqs, state.expected_positions
            )
        r._update_num_xla_graphs("device_decode_step")
        return self._finish_step(state.scheduler_output, copy_state, tokens)

    def stock_chunk_plan(
        self,
        scheduler_output: Any,
        start: int,
        end: int,
        num_rows_padded: int,
    ) -> StockChunk:
        """The slot write-back of the stock chunk of batch rows [start, end),
        whose logits have `num_rows_padded` rows. Build it before the chunk is
        sampled: its rows key the chunk's sampling noise."""
        assert self.slots is not None
        r = self.runner
        plan = self.slots.plan_stock_chunk(
            r, scheduler_output, start, end, num_rows_padded
        )
        return StockChunk(plan, plan.to_device(r), self.slots)

    def after_stock_sampling(
        self, chunks: list[tuple[StockChunk, torch.Tensor]]
    ) -> None:
        """Writes a stock step's sampled chunks into the slots."""
        assert self.slots is not None
        for chunk, sampled in chunks:
            self.slots.write_back_stock_chunk(
                self.runner, chunk.plan, sampled, chunk.plan_dev
            )

    def counters(self) -> dict[str, int]:
        """Device steps and stock steps by reason. Only steps planned while
        device steps are on count: once a check turns them off, later steps
        are not counted."""
        return dict(self._counters)

    def _plan_step(
        self, scheduler_output: Any, target_num_chunks: int
    ) -> str | tuple[DecodeShape, SamplerVariant]:
        """The first reason the step must run on the stock path, or its
        device shape and sampler. A step with KV connector metadata also
        turns device steps off."""
        r = self.runner
        assert self.slots is not None
        input_batch = r.input_batch
        num_reqs = input_batch.num_reqs
        req_ids = input_batch.req_ids[:num_reqs]
        if scheduler_output.total_num_scheduled_tokens != num_reqs:
            return NOT_PURE_DECODE
        if target_num_chunks != 1:
            return MULTI_CHUNK
        if scheduler_output.has_structured_output_requests:
            return STRUCTURED_OUTPUT
        if r._min_tokens.any_in(input_batch.req_id_to_index):
            return MIN_TOKENS
        if r.num_prompt_logprobs and not r.num_prompt_logprobs.keys().isdisjoint(
            req_ids
        ):
            return PROMPT_LOGPROBS
        if self._unsupported_sampling(input_batch, req_ids):
            return UNSUPPORTED_SAMPLING
        # The stock sampler enforces thinking_token_budget; the head does not.
        thinking_budget = r._thinking_budget
        if thinking_budget and not thinking_budget.requests.keys().isdisjoint(req_ids):
            return UNSUPPORTED_SAMPLING
        if scheduler_output.scheduled_encoder_inputs:
            return ENCODER_OR_KV
        if scheduler_output.kv_connector_metadata is not None:
            # The static gates keep KV transfer off, so only a lifted gate
            # gets here. The slots follow a request's block ids by their count
            # alone (`DecodeSlots._stage_grown_block_rows`), which holds for
            # vLLM's own block updates; nothing checked it against a
            # connector's. Rather than read a block row the slots may not
            # have followed, device steps stop.
            self._disable(
                "a step carries KV connector metadata, and the decode slots "
                "follow only vLLM's own block updates"
            )
            return ENCODER_OR_KV
        mismatch = self.slots.mismatch_reason(r, num_reqs)
        if mismatch is not None:
            return mismatch
        self._mirror_mismatches = (None, 0)
        # A device step keeps every row's token and advances its slot, so a
        # row with tokens left to compute after this one (whose token the
        # stock path discards) runs on the stock path.
        if not np.array_equal(
            input_batch.num_tokens_no_spec[:num_reqs],
            input_batch.num_computed_tokens_cpu[:num_reqs] + 1,
        ):
            return SLOT_NOT_READY
        shape = DecodeShape.for_batch(r, num_reqs)
        variant = SamplerVariant.for_batch(r, num_reqs)
        if shape.program_key not in self.registry:
            return UNREGISTERED_SHAPE
        # A compiled variant has a head program for every request bucket.
        if head_key(shape.num_reqs_padded, variant) not in self.registry:
            logger.warning_once(
                "Pure-decode steps that need the device-decode head for the "
                "%s sampler graph and the %s logprob width run on the stock "
                "path: the warmup compiled no head program for them "
                "(VLLM_TPU_DEVICE_DECODE_SAMPLERS, "
                "VLLM_TPU_DEVICE_DECODE_LOGPROBS).",
                variant.sampler_kind,
                variant.logprob_kind,
            )
            return UNCOMPILED_SAMPLER
        return shape, variant

    def _unsupported_sampling(self, input_batch: Any, req_ids: list[str]) -> bool:
        """Sampling the head does not apply. It stays on the stock path, so it
        behaves as it does with the flag off."""
        max_num_logprobs = input_batch.max_num_logprobs
        return bool(
            not input_batch.no_penalties
            or not input_batch.no_allowed_token_ids
            or input_batch.bad_words_token_ids
            or input_batch.logprob_token_ids
            or (max_num_logprobs is not None and max_num_logprobs < 0)
            or not self._logits_processor_reqs.isdisjoint(req_ids)
        )

    def _count_stock_step(self, reason: str) -> None:
        self._counters[reason] += 1
        if reason != MIRROR_MISMATCH:
            return
        assert self.slots is not None
        req_id = self.slots.last_mismatch_req_id
        last_req_id, count = self._mirror_mismatches
        count = count + 1 if req_id == last_req_id else 1
        self._mirror_mismatches = (req_id, count)
        if count >= _MAX_MIRROR_MISMATCHES:
            self._disable(
                f"the slot of request {req_id!r} disagreed with the runner "
                f"on {count} checks in a row"
            )

    def _disable(self, reason: str) -> None:
        """Runs every later step on the stock path; with tensor parallelism,
        stops the engine instead, so the ranks never part. Stock steps keep
        the keyed noise and the slots, so no random stream changes source."""
        if self.runner.parallel_config.tensor_parallel_size > 1:
            raise DeviceDecodeInvariantError(
                f"Device decode failed a check ({reason}). Every tensor "
                "parallel rank must take the same decode path, so the engine "
                "stops; unset VLLM_TPU_DEVICE_DECODE to serve on the stock "
                "decode path."
            )
        logger.error(
            "Device decode is off for the rest of the run (%s); unset "
            "VLLM_TPU_DEVICE_DECODE to keep it off.",
            reason,
        )
        self.enabled = False
        self.disabled_reason = reason

    def _prefill_ckpt_offsets(
        self, num_reqs: int, target_rows: int
    ) -> torch.Tensor | None:
        """The GDN prefill checkpoint offsets of a decode step, as the stock
        `_prepare_inputs` derives and uploads them (zeros; reused while
        unchanged)."""
        r = self.runner
        if r._prefill_ckpt_units is None:
            return None
        offsets = r._prefill_ckpt_offsets_cpu
        r._prefill_ckpt_units.fill_offsets(
            offsets.numpy(), r.seq_lens_np[:num_reqs], self._ones[:num_reqs]
        )
        return r._upload_unless_unchanged("prefill_ckpt_offsets", offsets[:target_rows])

    def _layout_plan(
        self, scheduler_output: Any, shape: DecodeShape
    ) -> SequenceLayoutPlan:
        num_reqs = shape.num_reqs
        plan = self.runner.sequence_layout_planner.prepare_real(
            runner=self.runner,
            scheduler_output=scheduler_output,
            start_index=0,
            num_reqs=num_reqs,
            num_scheduled_tokens_per_req=self._ones[:num_reqs],
            total_num_scheduled_tokens=num_reqs,
            use_max_model_len=True,
            target_num_reqs=shape.target_rows,
            padded_num_reqs=shape.num_reqs_padded,
        )
        assert plan.local_padded_num_tokens == shape.num_tokens_padded, (plan, shape)
        return plan

    def _forward(
        self,
        attn_metadata: Any,
        inputs: DecodeInputs,
        shape: DecodeShape,
        stage: contextlib.AbstractContextManager,
    ) -> torch.Tensor:
        """The stock backbone and logits programs on device-built inputs."""
        r = self.runner
        num_tokens_padded = shape.num_tokens_padded
        with (
            TraceAnnotation(
                name=f"DeviceDecodeForward: {shape.num_reqs} reqs, "
                f"{num_tokens_padded} toks",
                num_reqs=shape.num_reqs,
            ),
            set_forward_context(
                attn_metadata,
                r.vllm_config,
                num_tokens=num_tokens_padded,
                num_tokens_across_dp=None,
            ),
            set_vllm_model_wrapper_context(
                mesh=r.mesh,
                vllm_config=r.vllm_config,
                kv_cache_bundle=r._kv_cache_bundle,
            ),
            stage,
        ):
            hidden_states, _ = r.forward_model(
                input_ids=inputs.input_ids, positions=inputs.positions
            )
        return r.compute_selected_logits(hidden_states, inputs.logits_indices)

    def _dry_steps(self, shapes: list[DecodeShape]) -> None:
        """Runs a device step's forward and logits once per decode shape, so
        a Dynamo guard the device-built inputs miss compiles at warmup, not
        at the first device step. Every live row reads slot 0, which is free
        and at its defaults during warmup: one token at position 0 on the
        null block and state slot, as in the stock dummy runs."""
        r = self.runner
        assert self.slots is not None and self.geometry is not None
        config = self.slots.config
        idx_np = np.full(config.max_num_reqs, config.null_slot, dtype=np.int32)
        with r._precompile_timed("device_decode_dry_steps"), torch.no_grad():
            for shape in shapes:
                idx_np.fill(config.null_slot)
                idx_np[: shape.num_reqs] = 0
                r._wait_input_staging_fence()
                idx_mapping = torch.from_numpy(idx_np.copy()).to(r.device)
                offsets = self._prefill_ckpt_offsets(0, shape.target_rows)
                inputs = prepare_decode_inputs(
                    self.slots, idx_mapping, shape, self.geometry, offsets
                )
                attn_metadata = build_decode_attention_metadata(
                    r, inputs, shape, offsets
                )
                r._last_sequence_layout_plan = self._layout_plan(None, shape)
                r._record_input_staging_fence()
                r._token_padding_update(shape.num_tokens_padded)
                logits = self._forward(
                    attn_metadata, inputs, shape, contextlib.nullcontext()
                )
                synchronize_tensors(logits)

    def _precompile_stock_uniform(self) -> list[tuple]:
        r = self.runner
        num_slots = r.max_num_reqs + 1
        keys = []
        with r._precompile_timed("device_decode_stock_uniform"), torch.no_grad():
            seed_lo = torch.zeros(num_slots, dtype=torch.int32).to(r.device)
            seed_hi = torch.zeros(num_slots, dtype=torch.int32).to(r.device)
            for num_rows in r.num_reqs_paddings:
                # Laid out as `StockChunkPlan.to_device`: a view of a flat upload.
                plan = (
                    torch.zeros(num_rows * 4, dtype=torch.int32)
                    .to(r.device)
                    .view(num_rows, 4)
                )
                uniform = stock_uniform(seed_lo, seed_hi, plan, r.vocab_size)
                synchronize_tensors(uniform)
                keys.append(stock_uniform_key(num_rows, r.vocab_size))
        return keys

    def _finish_step(
        self,
        scheduler_output: Any,
        copy_state: AsyncTPUCopyState,
        next_tokens: torch.Tensor,
    ) -> ModelRunnerOutput | AsyncTPUModelRunnerOutput:
        """The runner's `_finish_sampled_step` for a device step, the same
        bookkeeping a stock step does after sampling."""
        r = self.runner
        input_batch = r.input_batch
        num_reqs = input_batch.num_reqs
        req_ids = list(input_batch.req_ids[:num_reqs])
        # A device step keeps every token: `_plan_step` leaves a row whose
        # token the stock rule discards to the stock path.
        discard_sampled_tokens_req_indices: list[int] = []
        request_seq_lens = []
        for i, req_id in enumerate(req_ids):
            req_state = r.requests[req_id]
            seq_len = (
                req_state.num_computed_tokens
                + scheduler_output.num_scheduled_tokens[req_id]
            )
            if seq_len < req_state.num_tokens:
                raise DeviceDecodeInvariantError(
                    f"Device decode sampled request {req_id!r} and advanced "
                    "its slot, but the request still has tokens to compute, so "
                    "the stock rule would discard that token. Unset "
                    "VLLM_TPU_DEVICE_DECODE to serve on the stock decode path, "
                    "and report this."
                )
            request_seq_lens.append((i, req_state, seq_len, req_id))
        # The next step substitutes row i's token from row i of the step's
        # one chunk.
        return r._finish_sampled_step(
            scheduler_output,
            req_ids,
            request_seq_lens,
            discard_sampled_tokens_req_indices,
            copy_state,
            lambda: ([next_tokens], {i: i for i in range(num_reqs)}, None, None),
        )
