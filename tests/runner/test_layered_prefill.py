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
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.fx as fx
from vllm.distributed import parallel_state
from vllm.sequence import IntermediateTensors
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_torchtpu.runner.layered_prefill import LayeredPrefill, _group_signature
from vllm_torchtpu.runner.tpu_runner import ExecuteModelState

requires_layered_scheduler = pytest.mark.skipif(
    "layer_group_idx" not in SchedulerOutput.__dataclass_fields__,
    reason="requires the layered scheduler in vllm-project/vllm#62690",
)


def plan(group, **counts):
    return replace(
        SchedulerOutput.make_empty(),
        layer_group_idx=group,
        num_scheduled_tokens=counts,
        total_num_scheduled_tokens=sum(counts.values()),
    )


class Decoder(torch.nn.Module):
    """A PP decoder with distinct noncommuting layers and a residual."""

    def __init__(self, start, end):
        super().__init__()
        self.start_layer, self.end_layer = start, end
        self.layers = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(6))

    def forward(self, input_ids, positions, intermediate_tensors=None):
        pp = parallel_state.get_pp_group()
        if pp.is_first_rank:
            hidden = torch.stack((input_ids, positions), dim=1).float()
            residual = torch.zeros_like(hidden)
        else:
            hidden = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
        for layer in self.layers[self.start_layer : self.end_layer]:
            hidden, residual = layer(hidden + residual), hidden
        if pp.is_last_rank:
            return hidden + residual
        return IntermediateTensors({"hidden_states": hidden, "residual": residual})


def rank(index, size):
    return SimpleNamespace(
        rank_in_group=index, is_first_rank=index == 0, is_last_rank=index == size - 1
    )


@requires_layered_scheduler
def test_layer_groups_match_full_forward_through_pp_with_reordered_requests():
    ids = torch.arange(4)
    positions = torch.tensor([0, 1, 2, 0])
    model = Decoder(0, 6)
    with patch.object(parallel_state, "_PP", rank(0, 1)):
        expected = model(ids, positions)
    # Split after layer 3, with two uneven groups per stage. The producer
    # runs A,B locally, the wire carries B,A, and the consumer runs A,B.
    wire = None
    for i in (0, 1):
        model.start_layer, model.end_layer = 3 * i, 3 * i + 3
        layered = LayeredPrefill(model, 2, eager=True)
        counts = {"b": 1, "a": 3}
        if i:
            layered.save(wire, ["b", "a"], counts)
        with patch.object(parallel_state, "_PP", rank(i, 2)):
            for group in range(2):
                result = layered.execute_group(
                    plan(group, **counts), ["a", "b"], ids, positions, i == 0
                )
                assert (model.start_layer, model.end_layer) == (3 * i, 3 * i + 3)
                if i == 0 or group == 0:
                    assert result is None
        if i == 0:
            wire = layered.take(["b", "a"], 4)
    torch.testing.assert_close(result, expected)


def test_contiguous_activations_reused_and_aborted_rows_removed():
    layered = LayeredPrefill(Decoder(0, 6), 2, eager=True)
    src = IntermediateTensors({"hidden_states": torch.arange(8)[:, None]})
    counts = {"a": 2, "b": 3, "c": 1}
    layered.save(src, list(counts), counts)
    assert layered.take(list(counts), 8) is src
    layered.save(src, list(counts), counts)
    layered.remove_requests(
        replace(SchedulerOutput.make_empty(), finished_req_ids={"b"})
    )
    assert layered.take(["c", "a"], 4)["hidden_states"].flatten().tolist() == [
        5,
        0,
        1,
        0,
    ]
    assert not layered.activations
    layered.save(src, list(counts), counts)
    assert layered.take(["a"], 8)["hidden_states"].flatten().tolist() == [
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
    ]


@requires_layered_scheduler
def test_last_stage_receives_next_batch_while_finishing_and_decoding():
    layered = LayeredPrefill(Decoder(3, 6), 2, eager=True)
    stage0, stage1 = plan(1, next_request=3), plan(1, a=2, b=1)
    decode = plan(None, d=1)
    completion = plan(None, d=1, a=2, b=1)
    output = replace(
        completion,
        layered_prefill_outputs=[stage0, stage1],
        layered_decode_output=decode,
        layered_completion_output=completion,
    )
    prefill_batch, decode_batch = Mock(), Mock()
    prefill_batch.req_ids = ["b", "a"]
    handoff = Mock()
    wire = IntermediateTensors({"hidden_states": torch.arange(4)[:, None]})
    handoff.start_forward.return_value = wire
    runner = SimpleNamespace(
        _prefill_batch=prefill_batch,
        input_batch=decode_batch,
        _pp_is_first=False,
        _pp_handoff=handoff,
        num_tokens_paddings=[4],
        execute_model_state=None,
        requests={"a": "a", "b": "b"},
    )
    events = []
    handoff.begin_step.side_effect = lambda rows: events.append(("post", rows))

    def execute(step, *, joint_sampling):
        assert joint_sampling and runner.execute_model_state is None
        is_prefill = step is stage1
        assert runner.input_batch is (prefill_batch if is_prefill else decode_batch)
        events.append(("forward", list(step.num_scheduled_tokens)))
        runner.execute_model_state = ExecuteModelState(
            scheduler_output=step,
            logits_list=[torch.tensor([2, 1] if is_prefill else [3])],
            pooler_output_list=[],
            num_reqs_list=[2 if is_prefill else 1],
            spec_decode_metadata_list=[None],
            distributed_sampling_modes=[None],
            mamba_state_indices_list=[None],
            mamba_boundary_plans=[None],
        )

    runner.execute_model = execute
    with patch.object(parallel_state, "_PP", rank(1, 2)):
        assert layered.execute(runner, output) is None
    assert events == [("post", [4]), ("forward", ["a", "b"]), ("forward", ["d"])]
    assert layered.take(["next_request"], 4) is wire
    assert [args.args for args in decode_batch.add_request.call_args_list] == [
        ("b",),
        ("a",),
    ]
    assert runner.input_batch is decode_batch
    state = runner.execute_model_state
    assert state.scheduler_output is completion
    assert state.num_reqs_list == [1, 2]
    assert torch.cat(state.logits_list).tolist() == [3, 2, 1]


@requires_layered_scheduler
def test_first_stage_sends_completed_prefill_in_wire_order_before_decode():
    stage = plan(1, a=1, b=2)
    decode = plan(None, d=1)
    output = replace(
        decode,
        layered_prefill_outputs=[stage, plan(0, old=1)],
        layered_decode_output=decode,
        layered_completion_output=decode,
    )
    layered = LayeredPrefill(Decoder(0, 3), 2, eager=True)
    src = IntermediateTensors({"hidden_states": torch.tensor([[20], [21], [10], [0]])})
    handoff = Mock()
    send = []
    handoff.end_forward.side_effect = lambda tensors, rows: send.append(
        tensors["hidden_states"].flatten().tolist()
    )
    primary, secondary = Mock(), Mock()
    runner = SimpleNamespace(
        input_batch=primary,
        _prefill_batch=secondary,
        execute_model_state=None,
        num_tokens_paddings=[4],
        _pp_is_first=True,
        _pp_handoff=handoff,
    )

    def execute(step, *, joint_sampling):
        assert not joint_sampling
        if step is stage:
            assert runner.input_batch is secondary
            layered.save(src, ["b", "a"], stage.num_scheduled_tokens)
        else:
            assert step is decode and runner.input_batch is primary
            assert send == [[10, 20, 21, 0]]

    runner.execute_model = execute
    with patch.object(parallel_state, "_PP", rank(0, 2)):
        assert layered.execute(runner, output) is None
    assert not layered.activations
    handoff.begin_step.assert_not_called()


@requires_layered_scheduler
def test_empty_transfer_and_empty_decode_completion():
    layered = LayeredPrefill(Decoder(0, 3), 2, eager=True)
    stage0 = plan(1)  # total_num_scheduled_tokens == 0
    stage1 = plan(1, a=2)
    decode = plan(None)  # empty decode
    completion = plan(None, a=2)
    output = replace(
        completion,
        layered_prefill_outputs=[stage0, stage1],
        layered_decode_output=decode,
        layered_completion_output=completion,
    )
    prefill_batch, decode_batch = Mock(), Mock()
    prefill_batch.req_ids = ["a"]
    handoff = Mock()
    runner = SimpleNamespace(
        _prefill_batch=prefill_batch,
        input_batch=decode_batch,
        _pp_is_first=True,
        _pp_handoff=handoff,
        num_tokens_paddings=[4],
        execute_model_state=None,
        requests={"a": "a"},
    )

    def execute(step, *, joint_sampling):
        assert not joint_sampling
        if step is stage0:
            runner.execute_model_state = ExecuteModelState(
                scheduler_output=step,
                logits_list=[torch.tensor([9])],
                pooler_output_list=[],
                num_reqs_list=[1],
                spec_decode_metadata_list=[None],
                distributed_sampling_modes=[None],
                mamba_state_indices_list=[None],
                mamba_boundary_plans=[None],
            )
        else:
            runner.execute_model_state = None

    runner.execute_model = execute
    with patch.object(parallel_state, "_PP", rank(0, 2)):
        assert layered.execute(runner, output) is None
    handoff.begin_step.assert_not_called()
    handoff.start_forward.assert_not_called()
    assert runner.execute_model_state.scheduler_output is completion


@requires_layered_scheduler
def test_cached_prefill_prep_invalidates_on_group_zero_and_chunk2():
    layered = LayeredPrefill(Decoder(0, 6), 3, eager=True)
    # Chunk 1 of req "a" has num_computed_tokens=0; chunk 2 has num_computed_tokens=512
    req_a = SimpleNamespace(num_computed_tokens=0)
    runner = SimpleNamespace(requests={"a": req_a})
    stage_c1 = plan(0, a=512)
    sig1 = layered._prefill_sig(runner, stage_c1)
    req_a.num_computed_tokens = 512
    stage_c2 = plan(0, a=512)
    sig2 = layered._prefill_sig(runner, stage_c2)
    assert sig1 != sig2


@requires_layered_scheduler
def test_cached_prefill_prep_hits_on_group_one_after_new_req_at_group_zero():
    import contextlib
    import sys

    layered = LayeredPrefill(Decoder(0, 6), 3, eager=True)
    new_req = SimpleNamespace(req_id="a", num_computed_tokens=0)
    stage0 = replace(plan(0, a=4), scheduled_new_reqs=[new_req])
    stage1 = plan(1, a=4)
    decode = plan(None, d=1)
    completion = plan(None, a=4)

    class _Runner:
        def __init__(self):
            self._prefill_batch = Mock()
            self._prefill_batch.req_ids = []
            self.input_batch = Mock()
            self._pp_is_first = True
            self._pp_is_last = True
            self._pp_handoff = None
            self.num_tokens_paddings = [4]
            self.execute_model_state = None
            self.requests = {}
            self.supports_mm_inputs = False
            self.num_prompt_logprobs = {}
            self.is_pooling_model = False
            self.model_adapter = None
            self._routed_experts = None
            self._adaptive_verification = None
            self.speculative_config = None
            self.phase_based_profiler = None
            self._pcp_enabled = False
            self._layered_capture_prep = False
            self._layered_captured_prep = None
            self.vllm_config = SimpleNamespace()
            self.mesh = None
            self._kv_cache_bundle = None
            self._stage_timing = SimpleNamespace(
                stage=lambda name: contextlib.nullcontext()
            )
            self.calls = []

        def _apply_layered_housekeeping(self, step):
            pass

        def _token_padding_update(self, n):
            pass

        def _dp_num_tokens_across_dp(self, n):
            return None

        def execute_model(self, step, *, joint_sampling=False):
            self.calls.append(step.layer_group_idx)
            if step is stage0:
                self.requests["a"] = SimpleNamespace(num_computed_tokens=0)
                if self._layered_capture_prep:
                    self._layered_captured_prep = {
                        "req_ids": ("a",),
                        "input_ids": torch.tensor([1, 2, 3, 4]),
                        "position_ids": torch.tensor([0, 1, 2, 3]),
                        "attn_metadata": {},
                        "logits_indices": torch.tensor([3]),
                        "layout_plan": None,
                        "attn_ctx": None,
                        "num_tokens_padded": 4,
                        "num_reqs": 1,
                    }
                layered.save(
                    IntermediateTensors(
                        {
                            "hidden_states": torch.ones((4, 2)),
                            "residual": torch.zeros((4, 2)),
                        }
                    ),
                    ("a",),
                    {"a": 4},
                )
            self.execute_model_state = None

    runner = _Runner()
    lp_mod = sys.modules[LayeredPrefill.__module__]
    with (
        patch.object(parallel_state, "_PP", rank(0, 1)),
        patch.object(
            lp_mod, "set_forward_context", lambda *a, **kw: contextlib.nullcontext()
        ),
        patch.object(
            lp_mod,
            "set_vllm_model_wrapper_context",
            lambda *a, **kw: contextlib.nullcontext(),
        ),
    ):
        layered.execute(
            runner,
            replace(
                completion,
                layered_prefill_outputs=[stage0],
                layered_decode_output=decode,
                layered_completion_output=completion,
            ),
        )
        assert runner.calls == [0, None]
        assert layered._prefill_cache is not None
        layered.execute(
            runner,
            replace(
                completion,
                layered_prefill_outputs=[stage1],
                layered_decode_output=decode,
                layered_completion_output=completion,
            ),
        )
        assert runner.calls == [0, None, None]


def test_group_signature_ignores_names_values_and_rejects_changes():
    def relu_one(x):
        return torch.relu(x) + 1

    def renamed(y):
        return torch.relu(y) + 1

    a = fx.symbolic_trace(relu_one)
    b = fx.symbolic_trace(renamed)
    x, y = torch.zeros(2, 3), torch.ones(2, 3)
    assert _group_signature(a, [x]) == _group_signature(b, [y])

    neg = fx.symbolic_trace(lambda z: torch.neg(z) + 1)
    assert _group_signature(neg, [x]) != _group_signature(a, [x])

    const = fx.symbolic_trace(lambda p, q: (p + 1) * q)
    ref = fx.symbolic_trace(lambda p, q: (p + q) * q)
    assert _group_signature(const, [x, y]) != _group_signature(ref, [x, y])

    assert _group_signature(a, [x]) != _group_signature(a, [torch.zeros(3, 2)])

    shared = torch.ones(4)
    view = shared.view(4)
    separate = torch.ones(4)
    add = fx.symbolic_trace(lambda p, q: p + q)
    assert _group_signature(add, [shared, view]) != _group_signature(
        add, [shared, separate]
    )

    class Captured(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.ones(2))

        def forward(self, value):
            return value * self.scale

    assert _group_signature(fx.symbolic_trace(Captured()), [x]) is None


def test_make_group_backend_compiles_once_and_passes_fresh_args(tmp_path):
    def relu_one(x):
        return torch.relu(x) + 1

    def renamed(y):
        return torch.relu(y) + 1

    layered = LayeredPrefill(Decoder(0, 6), 2, eager=True)
    layered._cache_dir = str(tmp_path)
    first_backend = layered._make_group_backend(0)
    second_backend = layered._make_group_backend(1)
    assert callable(first_backend) and callable(second_backend)
    compiled = Mock(side_effect=lambda tensor: tensor + 1)
    adaptor = Mock()
    adaptor.compile_keyed.return_value = compiled
    with (
        patch(
            "vllm_torchtpu.compilation.graph_fingerprint._graph_fingerprint",
            return_value="fp",
        ) as fingerprint,
        patch(
            "vllm_torchtpu.compilation.tpu_compiler.TpuCompilerAdaptor",
            return_value=adaptor,
        ),
    ):
        first = first_backend(fx.symbolic_trace(relu_one), [torch.zeros(2)])
        second = second_backend(fx.symbolic_trace(renamed), [torch.ones(2)])
        assert first is second is compiled
        assert fingerprint.call_count == 1
        assert adaptor.compile_keyed.call_count == 1
        fresh = torch.full((2,), 3.0)
        assert torch.equal(second(fresh), fresh + 1)
    assert compiled.call_args.args[0] is fresh
