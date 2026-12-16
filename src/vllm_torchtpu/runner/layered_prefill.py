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

import hashlib
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.fx as fx
import vllm.envs as vllm_envs
from torch.utils._pytree import tree_flatten
from vllm.distributed import get_pp_group
from vllm.distributed.utils import get_pp_indices
from vllm.forward_context import set_forward_context
from vllm.model_executor.layered_prefill import layer_group_context
from vllm.sequence import IntermediateTensors
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)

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


def _input_meta(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return (
            str(value.dtype),
            tuple(int(d) for d in value.shape),
            tuple(int(d) for d in value.stride()),
            int(value.storage_offset()),
        )
    if isinstance(value, (bool, int, float, str)):
        return value
    return type(value).__name__


def _group_signature(graph: fx.GraphModule, inputs: list[Any]) -> tuple | None:
    """Match flat Dynamo programs by dataflow, ignoring layer-specific names."""
    indices = {}
    nodes = []
    for node in graph.graph.nodes:
        if node.op not in ("placeholder", "call_function", "call_method", "output"):
            # Module state and get_attr constants are not positional inputs.
            return None
        indices[node] = len(indices)
        target = None if node.op == "placeholder" else node.target
        leaves, spec = tree_flatten((node.args, node.kwargs))
        args: list[tuple[type, int | str]] = []
        for value in leaves:
            if isinstance(value, fx.Node):
                args.append((fx.Node, indices[value]))
            elif type(value) is slice and all(
                v is None or type(v) is int
                for v in (value.start, value.stop, value.step)
            ):
                args.append((slice, repr(value)))
            elif type(value) in (
                bool,
                int,
                float,
                str,
                type(None),
                type(Ellipsis),
                torch.dtype,
                torch.device,
                torch.layout,
                torch.memory_format,
            ):
                args.append((type(value), repr(value)))
            else:
                return None
        nodes.append((node.op, target, spec, tuple(args)))

    storages = {}
    metadata = []
    for x in inputs:
        if not isinstance(x, torch.Tensor):
            return None
        storage = x.untyped_storage()
        alias = storages.setdefault(storage, len(storages))
        metadata.append((type(x), x.device, x.requires_grad, alias, _input_meta(x)))
    return tuple(nodes), tuple(metadata)


@dataclass
class CachedPrefillPrep:
    sig: tuple[tuple[str, int, int], ...]
    req_ids: tuple[str, ...]
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    attn_metadata: Any
    logits_indices: torch.Tensor
    layout_plan: Any
    attn_ctx: Any
    num_tokens_padded: int
    num_reqs: int


class LayeredPrefill:
    def __init__(
        self,
        model: torch.nn.Module,
        num_groups: int,
        eager: bool,
        vllm_config: VllmConfig | None = None,
    ):
        self.model = model
        self.num_groups = num_groups
        self.eager = eager
        self.activations: dict[str, tuple[IntermediateTensors, int, int, int]] = {}
        self._group_forwards: dict[
            int, Callable[..., torch.Tensor | IntermediateTensors]
        ] = {}
        self._group_programs: dict[tuple, Callable[..., Any]] = {}
        self._gather_fn = self._make_gather_fn(eager)
        self._prefill_cache: CachedPrefillPrep | None = None
        self._cache_dir: str | None = None
        if (
            vllm_config is not None
            and not eager
            and not vllm_envs.VLLM_DISABLE_COMPILE_CACHE
        ):
            from vllm_torchtpu.compilation.tpu_compiler import (
                tpu_compilation_cache_subdir,
            )

            subdir = tpu_compilation_cache_subdir(
                vllm_config, "layered_prefill_cache", include_kv=False
            )
            pc = vllm_config.parallel_config
            self._cache_dir = os.path.join(
                subdir, f"rank_{pc.rank}_{pc.data_parallel_index}"
            )

    @staticmethod
    def _make_gather_fn(eager: bool):
        def gather_fn(
            tensor: torch.Tensor,
            idx: torch.Tensor,
            valid_mask: torch.Tensor,
        ) -> torch.Tensor:
            out = torch.index_select(tensor, 0, idx)
            return torch.where(valid_mask, out, out.new_zeros(()))

        if eager:
            return gather_fn
        gather_fn.__name__ = "layered_static_gather"
        return tpu_compile(gather_fn)

    def _make_group_backend(
        self, group: int
    ) -> str | Callable[[fx.GraphModule, list[Any]], Any]:
        if self._cache_dir is None:
            return "tpu"
        group_dir = os.path.join(self._cache_dir, f"group_{group}")

        def compile_group(graph: fx.GraphModule, example_inputs: list[Any]):
            from vllm_torchtpu.compilation.graph_fingerprint import _graph_fingerprint
            from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

            signature = _group_signature(graph, example_inputs)
            if signature is not None and signature in self._group_programs:
                return self._group_programs[signature]

            fingerprint = _graph_fingerprint(graph)
            if fingerprint is None:
                return torch._dynamo.lookup_backend("tpu")(graph, example_inputs)
            key = (
                f"lp_g{group}_"
                + hashlib.sha256(
                    json.dumps(
                        [fingerprint, [_input_meta(v) for v in example_inputs]],
                        default=str,
                    ).encode()
                ).hexdigest()[:24]
            )
            adaptor = TpuCompilerAdaptor()
            adaptor.initialize_cache(cache_dir=group_dir)
            compiled = adaptor.compile_keyed(graph, example_inputs, key)
            if signature is not None:
                self._group_programs[signature] = compiled
            return compiled

        compile_group.__name__ = f"tpu_layered_group_{group}"
        return compile_group

    def _get_group_forward(
        self, group: int
    ) -> Callable[..., torch.Tensor | IntermediateTensors]:
        fn = self._group_forwards.get(group)
        if fn is not None:
            return fn
        model = self.model

        def forward(input_ids, positions, intermediate_tensors):
            return model.forward(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
            )

        if not self.eager:
            forward.__name__ = f"layered_group_{group}"
            fn = tpu_compile(forward, backend=self._make_group_backend(group))
        else:
            fn = forward
        self._group_forwards[group] = fn
        return fn

    def forward_group(
        self,
        group: int,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        incoming: IntermediateTensors | None,
    ) -> torch.Tensor | IntermediateTensors:
        forward = self._get_group_forward(group)
        with layer_group_context(self.model, group, self.num_groups):
            return forward(input_ids, positions, incoming)

    def precompile(self, runner: TPUModelRunner) -> None:
        if self.eager:
            return
        from vllm_torchtpu.logger import init_logger

        _log = init_logger(__name__)
        paddings = runner._backbone_token_paddings()
        for num_tokens in paddings:
            _log.info("Precompiling layered groups for num_tokens=%d", num_tokens)
            prev: IntermediateTensors | None = None
            for group_idx in range(self.num_groups):
                if group_idx == 0 and not runner._pp_is_first:
                    prev = runner._pp_intermediate_tensors(num_tokens, zeros=True)
                out = runner._dummy_run(
                    num_tokens,
                    runner.num_reqs_max_model_len,
                    runner.max_num_blocks_per_req,
                    use_max_model_len=True,
                    layered_group=("group", group_idx, prev),
                )
                prev = out if isinstance(out, IntermediateTensors) else None
                runner.num_xla_graphs += 1

    def remove_requests(self, output: SchedulerOutput) -> None:
        for req_id in output.finished_req_ids | (output.preempted_req_ids or set()):
            self.activations.pop(req_id, None)

    def _take_spans(
        self, req_ids: Sequence[str]
    ) -> tuple[list[tuple[IntermediateTensors, int, int]], int]:
        spans: list[tuple[IntermediateTensors, int, int]] = []
        valid = 0
        for req_id in req_ids:
            source, start, end, src_valid = self.activations.pop(req_id)
            if spans and spans[-1][0] is source and spans[-1][2] == start:
                spans[-1] = (source, spans[-1][1], end)
            else:
                spans.append((source, start, end))
            valid = src_valid
        return spans, valid

    def take(self, req_ids: Sequence[str], rows: int) -> IntermediateTensors:
        # Keep whole TPU buffers across groups. Only a different request
        # order, cancellation or a different chunk boundary needs repacking.
        spans, valid = self._take_spans(req_ids)
        source, start, end = spans[0]
        if (
            len(spans) == 1
            and start == 0
            and end == valid
            and source.tensors["hidden_states"].shape[0] == rows
        ):
            return source
        total_valid = sum(end - start for _, start, end in spans)
        assert total_valid <= rows
        device = source.tensors["hidden_states"].device
        if all(part is source for part, _, _ in spans):
            idx_list = [i for _, lo, hi in spans for i in range(lo, hi)]
            pad = rows - len(idx_list)
            if pad:
                idx_list.extend([0] * pad)
            idx_dev = torch.tensor(idx_list, dtype=torch.int32, device=device)
            mask_cpu = torch.zeros((rows, 1), dtype=torch.bool)
            if total_valid:
                mask_cpu[:total_valid] = True
            mask_dev = mask_cpu.to(device)
            return IntermediateTensors(
                {
                    key: self._gather_fn(tensor, idx_dev, mask_dev)
                    for key, tensor in source.tensors.items()
                }
            )
        padding = rows - total_valid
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
        group = cast("_LayeredStep", output).layer_group_idx
        assert group is not None
        incoming = None
        if group or not first_rank:
            incoming = self.take(req_ids, input_ids.shape[0])
        result = self.forward_group(group, input_ids, positions, incoming)
        if isinstance(result, IntermediateTensors):
            self.save(result, req_ids, output.num_scheduled_tokens)
            return None
        return result

    @staticmethod
    def _prefill_sig(
        runner: TPUModelRunner, stage: SchedulerOutput
    ) -> tuple[tuple[str, int, int], ...] | None:
        requests = getattr(runner, "requests", None)
        if requests is None:
            return None
        new_ids = {r.req_id for r in stage.scheduled_new_reqs}
        items = []
        for req_id, count in stage.num_scheduled_tokens.items():
            if req_id in new_ids:
                items.append((req_id, count, -1))
                continue
            req_state = requests.get(req_id)
            if req_state is None:
                return None
            computed = getattr(req_state, "num_computed_tokens", None)
            if computed is None:
                return None
            items.append((req_id, count, computed))
        return tuple(items)

    def _execute_cached_stage(
        self,
        runner: TPUModelRunner,
        stage: _LayeredStep,
        cache: CachedPrefillPrep,
        *,
        joint_sampling: bool,
        joint_batches: Sequence[Any] | None,
    ) -> bool:
        from vllm_torchtpu.runner.tpu_runner import ExecuteModelState

        if (
            runner.execute_model_state is not None
            or stage.scheduled_new_reqs
            or runner.supports_mm_inputs
            or runner.num_prompt_logprobs
            or runner.is_pooling_model
            or runner._pp_handoff is not None
            or runner.model_adapter is not None
            or runner._routed_experts is not None
            or runner._adaptive_verification is not None
            or runner.speculative_config is not None
            or runner.phase_based_profiler is not None
            or getattr(runner, "_pcp_enabled", False)
        ):
            return False

        runner._apply_layered_housekeeping(stage)
        runner.input_ids = cache.input_ids
        runner.position_ids = cache.position_ids
        runner._last_sequence_layout_plan = cache.layout_plan
        runner._attn_metadata_builder_ctx = cache.attn_ctx
        runner._token_padding_update(cache.num_tokens_padded)

        with (
            set_forward_context(
                cache.attn_metadata,
                runner.vllm_config,
                num_tokens=cache.num_tokens_padded,
                num_tokens_across_dp=runner._dp_num_tokens_across_dp(
                    cache.num_tokens_padded
                ),
            ),
            set_vllm_model_wrapper_context(
                mesh=runner.mesh,
                vllm_config=runner.vllm_config,
                kv_cache_bundle=runner._kv_cache_bundle,
            ),
            runner._stage_timing.stage("main_forward"),
        ):
            hidden_states = self.execute_group(
                stage,
                cache.req_ids,
                cache.input_ids,
                cache.position_ids,
                runner._pp_is_first,
            )

        if hidden_states is None:
            return True

        if joint_batches is not None:
            top_tokens = runner._greedy_top_tokens_this_step_for_batches(joint_batches)
            can_use_distributed = (
                not top_tokens
                and runner._distributed_sampling_step_eligible_for_batches(
                    joint_batches
                )
            )
        else:
            top_tokens = not joint_sampling and runner._greedy_top_tokens_this_step()
            can_use_distributed = (
                not joint_sampling
                and not top_tokens
                and runner._distributed_sampling_step_eligible()
            )

        logits, chunk_dist_mode = runner._logits_for_step_chunk(
            stage,
            hidden_states,
            cache.logits_indices,
            0,
            cache.num_reqs,
            cache.layout_plan,
            top_tokens,
            can_use_distributed,
        )
        runner.execute_model_state = ExecuteModelState(
            scheduler_output=stage,
            logits_list=[logits],
            pooler_output_list=[],
            num_reqs_list=[cache.num_reqs],
            spec_decode_metadata_list=[None],
            distributed_sampling_modes=[chunk_dist_mode],
            mamba_state_indices_list=[None],
            mamba_boundary_plans=[None],
            top_tokens=top_tokens,
        )
        return True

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
            self._prefill_cache = None
            if getattr(prefill_batch, "num_reqs", 0):
                for req_id in output.num_scheduled_tokens:
                    prefill_batch.remove_request(req_id)
            return runner.execute_model(output)

        rank = get_pp_group().rank_in_group
        stage = stages[rank]
        last_group = self.num_groups - 1
        decode = plan.layered_decode_output
        assert decode is not None
        complete = stages[-1].layer_group_idx == last_group
        joint = complete and bool(decode.num_scheduled_tokens)
        joint_batches = (decode_batch, prefill_batch) if joint else None

        if stage.layer_group_idx == 0:
            # Unconditional invalidation at group 0 guarantees a new chunk of
            # an existing request never reuses the prior chunk's inputs.
            self._prefill_cache = None

        # PP=2: post the producer's completed batch before running our
        # current (possibly older) local group. Decode shares this channel.
        handoff = runner._pp_handoff
        transfer = stages[0]
        transfer_rows = 0
        if (
            handoff is not None
            and transfer.layer_group_idx == last_group
            and transfer.total_num_scheduled_tokens > 0
        ):
            from vllm_torchtpu.runner.tpu_runner import _get_padded_token_len

            transfer_rows = _get_padded_token_len(
                runner.num_tokens_paddings, transfer.total_num_scheduled_tokens
            )
            if not runner._pp_is_first:
                handoff.begin_step([transfer_rows])

        runner.input_batch = prefill_batch
        runner._layered_joint_batches = joint_batches
        try:
            cache = self._prefill_cache
            sig = self._prefill_sig(runner, stage)
            used_cache = False
            if (
                cache is not None
                and sig is not None
                and cache.sig == sig
                and stage.layer_group_idx not in (None, 0)
            ):
                used_cache = self._execute_cached_stage(
                    runner,
                    stage,
                    cache,
                    joint_sampling=joint,
                    joint_batches=joint_batches,
                )
            if not used_cache:
                if (
                    stage.layer_group_idx == 0
                    and getattr(runner, "_pp_handoff", None) is None
                ):
                    runner._layered_capture_prep = True
                try:
                    runner.execute_model(stage, joint_sampling=joint)
                finally:
                    captured = getattr(runner, "_layered_captured_prep", None)
                    runner._layered_capture_prep = False
                    runner._layered_captured_prep = None
                if captured is not None:
                    stage_clean = replace(
                        stage,
                        scheduled_new_reqs=[],
                        finished_req_ids=set(),
                        preempted_req_ids=set(),
                        new_block_ids_to_zero=None,
                        kv_cache_block_copies=None,
                        free_encoder_mm_hashes=[],
                    )
                    sig_post = self._prefill_sig(runner, stage_clean)
                    if sig_post is not None:
                        self._prefill_cache = CachedPrefillPrep(
                            sig=sig_post, **captured
                        )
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
                outgoing_fn = getattr(runner, "_pp_outgoing_tensors", None)
                wire_tensors = (
                    outgoing_fn(outgoing.tensors, transfer_rows)
                    if outgoing_fn is not None
                    else outgoing.tensors
                )
                handoff.end_forward(wire_tensors, transfer_rows)
            else:
                assert incoming is not None
                self.save(incoming, req_ids, counts)
                handoff.end_forward(None, transfer_rows)

        if not (complete or decode.num_scheduled_tokens):
            runner._layered_joint_batches = None
            return EMPTY_MODEL_RUNNER_OUTPUT
        try:
            runner.execute_model(decode, joint_sampling=joint)
        finally:
            runner._layered_joint_batches = None
        if prefill_state is not None:
            # Decode rows are already in their forward order. Append prefill
            # in its local forward order and sample both with the stock sampler.
            for req_id in prefill_batch.req_ids:
                decode_batch.add_request(runner.requests[req_id])
            decode_batch.refresh_metadata()
            # execute_model(decode) may have installed a new sampling state.
            state = cast("ExecuteModelState | None", runner.execute_model_state)
            assert plan.layered_completion_output is not None
            if state is None:
                prefill_state.scheduler_output = plan.layered_completion_output
                runner.execute_model_state = prefill_state
            else:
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
