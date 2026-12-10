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
"""Retain device activations between layered prefill iterations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from vllm.distributed import get_pp_group
from vllm.distributed.utils import get_pp_indices
from vllm.sequence import IntermediateTensors
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT

from vllm_torchtpu.compilation.decorators import tpu_compile

if TYPE_CHECKING:
    from typing import Protocol

    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ModelRunnerOutput

    from vllm_torchtpu.runner.tpu_runner import ExecuteModelState, TPUModelRunner
    from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUModelRunnerOutput

    # vLLM #62690 extends the scheduler output on the opt-in execution path.
    class _LayeredStep(SchedulerOutput):
        layer_group_idx: int | None

    class _LayeredFields(Protocol):
        layered_prefill_outputs: list[_LayeredStep] | None
        layered_decode_output: SchedulerOutput | None
        layered_completion_output: SchedulerOutput | None


def validate_layered_prefill(config: VllmConfig, groups: int) -> None:
    scheduler = config.scheduler_config
    parallel = config.parallel_config
    model = config.model_config
    if (
        scheduler.async_scheduling is not False
        or scheduler.scheduler_cls is not None
        or not scheduler.enable_chunked_prefill
    ):
        raise ValueError(
            "TorchTPU layered prefill requires the built-in scheduler, "
            "--no-async-scheduling and chunked prefill."
        )
    if (
        parallel.pipeline_parallel_size > 2
        or parallel.data_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or config.speculative_config is not None
        or config.kv_transfer_config is not None
        or config.ec_transfer_config is not None
        or config.lora_config is not None
    ):
        raise ValueError(
            "TorchTPU layered prefill supports tensor parallelism within "
            "up to two pipeline stages and no speculation, KV/encoder transfer or LoRA."
        )
    if model is None:
        return
    if (
        model.runner_type != "generate"
        or model.is_multimodal_model
        or model.is_hybrid
        or model.is_attention_free
        or model.is_encoder_decoder
    ):
        raise ValueError(
            "TorchTPU layered prefill requires a decoder-only text model with "
            "attention."
        )
    for rank in range(parallel.pipeline_parallel_size):
        start, end = get_pp_indices(
            model.hf_text_config.num_hidden_layers,
            rank,
            parallel.pipeline_parallel_size,
        )
        if groups > end - start:
            raise ValueError("--num-layer-groups must fit inside each pipeline stage.")


class LayeredPrefill:
    def __init__(self, model: torch.nn.Module, num_groups: int, eager: bool):
        self.model = model
        self.num_groups = num_groups
        self.activations: dict[str, tuple[IntermediateTensors, int, int, int]] = {}

        def forward(input_ids, positions, intermediate_tensors):
            return model.forward(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
            )

        self.forward = forward if eager else tpu_compile(forward)

    def remove_requests(self, output: SchedulerOutput) -> None:
        for req_id in output.finished_req_ids | (output.preempted_req_ids or set()):
            self.activations.pop(req_id, None)

    def take(self, req_ids: Sequence[str], rows: int) -> IntermediateTensors:
        # Keep whole TPU buffers across groups. Only a different request
        # order, cancellation or a different chunk boundary needs repacking.
        source, start, end, valid = self.activations.pop(req_ids[0])
        spans = [(source, start, end)]
        for req_id in req_ids[1:]:
            source, start, end, _ = self.activations.pop(req_id)
            if spans[-1][0] is source and spans[-1][2] == start:
                spans[-1] = (source, spans[-1][1], end)
            else:
                spans.append((source, start, end))
        source, start, end = spans[0]
        if (
            len(spans) == 1
            and start == 0
            and end == valid
            and source.tensors["hidden_states"].shape[0] == rows
        ):
            return source
        padding = rows - sum(end - start for _, start, end in spans)
        assert padding >= 0
        packed = {}
        for key, tensor in source.tensors.items():
            pieces = [part.tensors[key][lo:hi] for part, lo, hi in spans]
            if padding:
                pieces.append(tensor.new_zeros((padding, *tensor.shape[1:])))
            packed[key] = torch.cat(pieces) if len(pieces) > 1 else pieces[0]
        return IntermediateTensors(packed)

    def save(
        self,
        tensors: IntermediateTensors,
        req_ids: Sequence[str],
        counts: dict[str, int],
    ) -> None:
        valid = sum(counts[req_id] for req_id in req_ids)
        start = 0
        for req_id in req_ids:
            end = start + counts[req_id]
            self.activations[req_id] = (tensors, start, end, valid)
            start = end

    def execute_group(
        self,
        output: SchedulerOutput,
        req_ids: Sequence[str],
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        first_rank: bool,
    ) -> torch.Tensor | None:
        from vllm.model_executor.layered_prefill import layer_group_context

        group = cast("_LayeredStep", output).layer_group_idx
        assert group is not None
        incoming = None
        if group or not first_rank:
            incoming = self.take(req_ids, input_ids.shape[0])
        with layer_group_context(self.model, group, self.num_groups):
            result = self.forward(input_ids, positions, incoming)
        if isinstance(result, IntermediateTensors):
            self.save(result, req_ids, output.num_scheduled_tokens)
            return None
        return result

    def execute(
        self, runner: TPUModelRunner, output: SchedulerOutput
    ) -> ModelRunnerOutput | AsyncTPUModelRunnerOutput | None:
        self.remove_requests(output)
        prefill_batch = runner._prefill_batch
        assert prefill_batch is not None
        plan = cast("_LayeredFields", output)
        stages = plan.layered_prefill_outputs
        decode_batch = runner.input_batch
        # Housekeeping runs in the active batch. Drop invalid IDs in the
        # other persistent batch too, including same-tick reuse of an ID.
        inactive = prefill_batch if stages is None else decode_batch
        for req_id in output.finished_req_ids | (output.preempted_req_ids or set()):
            inactive.remove_request(req_id)
        if stages is None:
            return runner.execute_model(output)

        rank = get_pp_group().rank_in_group
        stage = stages[rank]
        last_group = self.num_groups - 1
        decode = plan.layered_decode_output
        assert decode is not None
        complete = stages[-1].layer_group_idx == last_group
        joint = complete and bool(decode.num_scheduled_tokens)

        # PP=2: post the producer's completed batch before running our
        # current (possibly older) local group. Decode shares this channel.
        handoff = runner._pp_handoff
        transfer = stages[0]
        transfer_rows = 0
        if handoff is not None and transfer.layer_group_idx == last_group:
            from vllm_torchtpu.runner.tpu_runner import _get_padded_token_len

            transfer_rows = _get_padded_token_len(
                runner.num_tokens_paddings, transfer.total_num_scheduled_tokens
            )
            if not runner._pp_is_first:
                handoff.begin_step([transfer_rows])

        runner.input_batch = prefill_batch
        try:
            runner.execute_model(stage, joint_sampling=joint)
            prefill_state = runner.execute_model_state
            runner.execute_model_state = None
        finally:
            runner.input_batch = decode_batch

        if transfer_rows:
            assert handoff is not None
            counts = transfer.num_scheduled_tokens
            req_ids = list(counts)
            incoming = handoff.start_forward(transfer_rows)
            if runner._pp_is_first:
                outgoing = self.take(req_ids, transfer_rows)
                handoff.end_forward(outgoing.tensors, transfer_rows)
            else:
                assert incoming is not None
                self.save(incoming, req_ids, counts)
                handoff.end_forward(None, transfer_rows)

        if not (complete or decode.num_scheduled_tokens):
            return EMPTY_MODEL_RUNNER_OUTPUT
        runner.execute_model(decode, joint_sampling=joint)
        if prefill_state is not None:
            # Decode rows are already in their forward order. Append prefill
            # in its local forward order and sample both with the stock sampler.
            for req_id in prefill_batch.req_ids:
                decode_batch.add_request(runner.requests[req_id])
            decode_batch.refresh_metadata()
            # execute_model(decode) may have installed a new sampling state.
            state = cast("ExecuteModelState | None", runner.execute_model_state)
            if state is None:
                runner.execute_model_state = prefill_state
            else:
                assert plan.layered_completion_output is not None
                state.scheduler_output = plan.layered_completion_output
                state.logits_list.extend(prefill_state.logits_list)
                state.num_reqs_list.extend(prefill_state.num_reqs_list)
                state.spec_decode_metadata_list.extend(
                    prefill_state.spec_decode_metadata_list
                )
                state.distributed_sampling_modes.extend(
                    prefill_state.distributed_sampling_modes
                )
                state.mamba_state_indices_list.extend(
                    prefill_state.mamba_state_indices_list
                )
                state.mamba_boundary_plans.extend(prefill_state.mamba_boundary_plans)
                state.prompt_logprobs_chunks.extend(
                    prefill_state.prompt_logprobs_chunks
                )
        return None
