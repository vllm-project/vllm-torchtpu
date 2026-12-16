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
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
import torch
from torch._dynamo.testing import CompileCounter
from vllm.distributed import parallel_state
from vllm.v1.worker import encoder_cudagraph
from vllm.v1.worker.encoder_cudagraph_defs import (
    ENCODER_CUDAGRAPH_AXIS_KEYS_KWARG,
    EncoderCudaGraphCaptureInputs,
    EncoderCudaGraphConfig,
    EncoderCudaGraphReplayBuffers,
    EncoderItemSpec,
)

from vllm_torchtpu import utils
from vllm_torchtpu.runner import mm_encoder_manager as mm


def _make_manager(
    capture_values,
    *,
    paths=None,
    budgets=(8, 4),
    forward=None,
    max_token_budget=None,
    budget_range=(64, 4096),
):
    model = Mock()
    model.use_data_parallel = False
    if forward is not None:
        model.encoder_cudagraph_forward = forward
    model.get_encoder_cudagraph_config.return_value = SimpleNamespace(
        capture_axes=(),
        padding_logics={},
        paths=paths
        or {"default": SimpleNamespace(min_token_budget=None, allow_zero_tokens=False)},
    )
    model.prepare_encoder_cudagraph_capture_inputs.side_effect = (
        lambda budget, *args, path: SimpleNamespace(values=capture_values(budget))
    )
    model.get_encoder_cudagraph_item_specs.return_value = [Mock(), Mock()]
    # Only read on the auto-budget path (budgets=None).
    model.get_encoder_cudagraph_budget_range.return_value = budget_range
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.float32,
            multimodal_config=SimpleNamespace(
                get_limit_per_prompt=lambda _: 0,
                mm_encoder_tp_mode="weights",
                video_pruning_rate=None,
            ),
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mm_encoder=True,
            encoder_cudagraph_token_budgets=None if budgets is None else list(budgets),
            encoder_cudagraph_max_token_budget=max_token_budget,
            encoder_cudagraph_max_vision_items_per_batch=2,
            encoder_cudagraph_max_frames_per_batch=0,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    return mm.MMEncoderManager(config, torch.device("cpu"), model)


@pytest.fixture
def compile_mock(monkeypatch):
    result = Mock(return_value=Mock())
    monkeypatch.setattr(mm.torch, "compile", result)
    return result


@pytest.fixture
def manager(compile_mock):
    return _make_manager(
        lambda budget: {
            "pixels": torch.zeros(budget, 2),
            "scalar": torch.tensor(0),
            "positions": torch.arange(budget),
        },
        paths={
            "global": SimpleNamespace(min_token_budget=None, allow_zero_tokens=False),
            "local": SimpleNamespace(min_token_budget=8, allow_zero_tokens=True),
        },
        budgets=(8, 4),
    )


def test_initialization_compiles_encoder_forward(manager, compile_mock):
    compile_mock.assert_called_once_with(
        manager.model.encoder_cudagraph_forward,
        backend="tpu",
        fullgraph=True,
        dynamic=False,
    )


def test_auto_budgets_initialize_power_of_two_xla_buckets(compile_mock):
    # With no user budgets, upstream's init builds them through the
    # manager's _generate_budgets / _item_multiple_budgets: power-of-2 buckets
    # instead of the subdivided CUDA-graph grid (34 budgets up to 4096).
    mgr = _make_manager(
        lambda budget: {"pixels": torch.zeros(budget, 2)},
        paths={
            "default": SimpleNamespace(min_token_budget=None, allow_zero_tokens=False),
            "fixed": SimpleNamespace(min_token_budget=256, allow_zero_tokens=False),
        },
        budgets=None,
    )
    powers = [64, 128, 256, 512, 1024, 2048, 4096]
    assert mgr.token_budgets == powers
    assert mgr.path_token_budgets == {"default": powers, "fixed": powers[2:]}
    assert {path: list(t) for path, t in mgr.budget_templates.items()} == {
        "default": powers,
        "fixed": powers[2:],
    }
    # TPU ignores upstream's cap (see test below).
    assert mm.MMEncoderManager._generate_budgets(64, 4096, cap=1500) == powers


def test_auto_budgets_ignore_default_max_token_budget_cap(compile_mock):
    # vLLM v0.34.0 caps auto budgets at encoder_cudagraph_max_token_budget
    # (5120 by default) and runs larger batches eagerly. On TPU that would
    # leave items above 5120 tokens without a compiled bucket, so the
    # buckets must still reach the model's max budget.
    mgr = _make_manager(
        lambda budget: {"pixels": torch.zeros(budget, 2)},
        budgets=None,
        max_token_budget=5120,
        budget_range=(64, 16384),
    )
    powers = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    assert mgr.token_budgets == powers
    assert mgr.path_token_budgets == {"default": powers}
    assert list(mgr.budget_templates["default"]) == powers
    assert mgr._find_smallest_fitting_budget_given_tokens(6000) == 8192


def test_initialization_builds_positive_budgets_per_path(manager):
    assert {
        path: list(templates) for path, templates in manager.budget_templates.items()
    } == {"global": [4, 8], "local": [8]}
    assert manager.graph_hits == manager.graph_misses == 0
    assert manager.model.prepare_encoder_cudagraph_capture_inputs.call_args_list == [
        call(4, 2, 0, torch.device("cpu"), torch.float32, path="global"),
        call(8, 2, 0, torch.device("cpu"), torch.float32, path="global"),
        call(8, 2, 0, torch.device("cpu"), torch.float32, path="local"),
    ]
    assert (
        manager.budget_templates["global"][8]["pixels"]
        is not (manager.budget_templates["local"][8]["pixels"])
    )


def test_padding_clears_previous_request_and_preserves_defaults(manager):
    template = manager.budget_templates["global"][4]
    template["pixels"].fill_(99)
    source = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    result = manager._pad_to_template(
        {"pixels": source, "scalar": torch.tensor(7)}, 4, "global"
    )
    torch.testing.assert_close(
        result["pixels"], torch.tensor([[1.0, 2.0], [3.0, 4.0], [0.0, 0.0], [0.0, 0.0]])
    )
    assert result["scalar"].item() == 7
    assert result["positions"] is template["positions"]
    assert result["pixels"] is template["pixels"]
    torch.testing.assert_close(source, torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    result = manager._pad_to_template({"pixels": torch.ones(1, 2)}, 4, "global")
    torch.testing.assert_close(result["pixels"][1:], torch.zeros(3, 2))


def test_exact_shape_uses_input_without_overwriting_template(manager):
    source = torch.ones(4, 2)
    result = manager._pad_to_template({"pixels": source}, 4, "global")
    assert result["pixels"] is source
    torch.testing.assert_close(
        manager.budget_templates["global"][4]["pixels"], torch.zeros(4, 2)
    )


def test_exact_shape_input_is_detached_to_match_template_guards(manager):
    source = torch.ones(4, 2, requires_grad=True)
    result = manager._pad_to_template({"pixels": source}, 4, "global")
    assert not result["pixels"].requires_grad
    assert result["pixels"].data_ptr() == source.data_ptr()


def test_templates_are_built_without_autograd(compile_mock):
    # Both parameter-derived tensors and pre-existing parameters / no-op .to()
    # tensors must be detached so replays built under no_grad match template
    # Dynamo guards; optional None metadata entries (e.g. Qwen2.5-VL
    # sequence_lengths_*) must pass through untouched.
    weight = torch.nn.Parameter(torch.ones(4, 2))
    mgr = _make_manager(
        lambda budget: {
            "pos_embeds": weight[:1].repeat(budget, 1),
            "raw_param": weight.to(torch.float32),
            "optional_meta": None,
        },
        budgets=(4,),
    )
    assert torch.is_grad_enabled()
    template = mgr.budget_templates["default"][4]
    assert not template["pos_embeds"].requires_grad
    assert not template["raw_param"].requires_grad
    assert template["optional_meta"] is None
    padded = mgr._pad_to_template({"optional_meta": None}, 4)
    assert padded["optional_meta"] is None


def test_exact_shape_replay_reuses_precompiled_dynamo_graph(monkeypatch):
    torch._dynamo.reset()
    counter = CompileCounter()
    real_compile = torch.compile
    monkeypatch.setattr(
        mm.torch,
        "compile",
        lambda fn, **kwargs: real_compile(fn, **{**kwargs, "backend": counter}),
    )
    monkeypatch.setattr(mm, "synchronize_tensors", lambda *args, **kwargs: None)
    weight = torch.nn.Parameter(torch.ones(4, 2))

    def forward(values, *, path):
        return values["pixels"] + values["pos_embeds"] + values["raw_param"]

    mgr = _make_manager(
        lambda budget: {
            "pixels": torch.zeros(budget, 2),
            "pos_embeds": weight[:1].repeat(budget, 1),
            "raw_param": weight.to(torch.float32),
        },
        budgets=(4,),
        forward=forward,
    )
    mgr.precompile_vision_encoder()
    assert counter.frame_count == 1

    mgr.model.prepare_encoder_cudagraph_replay_buffers.side_effect = (
        lambda *args, **kwargs: SimpleNamespace(
            values={
                "pixels": torch.ones(4, 2),
                "pos_embeds": weight[:1].repeat(4, 1),
                "raw_param": weight.to(torch.float32),
            }
        )
    )
    out = mgr._run_budget_graph({}, 4, allow_eager_fallback=False)
    assert out is not None
    assert counter.frame_count == 1
    torch._dynamo.reset()


@pytest.mark.parametrize(
    ("tokens", "slot"),
    [(0, 4), (1, 4), (4, 4), (5, 8), (8, 8), (9, 16), (16, 16), (17, 24)],
)
def test_gather_slot_is_padded_to_a_token_budget(manager, tokens, slot):
    # budgets are [4, 8]; beyond the largest, the next multiple of it.
    assert manager._gather_slot_tokens(tokens) == slot


def test_custom_padding_is_selected_per_key_and_path(manager):
    def pad(dst, src):
        dst.fill_(-1)
        dst[-src.shape[0] :].copy_(src)

    manager.config.padding_logics["pixels"] = pad
    result = manager._pad_to_template({"pixels": torch.ones(1, 2)}, 8, "local")
    torch.testing.assert_close(result["pixels"][:-1], -torch.ones(7, 2))
    torch.testing.assert_close(result["pixels"][-1:], torch.ones(1, 2))
    torch.testing.assert_close(
        manager.budget_templates["global"][8]["pixels"], torch.zeros(8, 2)
    )


def test_capture_preserves_template_mapping_and_registers_after_sync(
    manager, monkeypatch
):
    template = manager.budget_templates["global"][4]
    output = torch.ones(4, 2)

    def forward(values, *, path):
        assert not torch.is_grad_enabled()
        assert values is not template
        assert path == "global"
        values.pop("pixels")
        return output

    def synchronize(values, *, wait):
        assert values is output
        assert wait
        assert 4 not in manager.compiled_budgets["global"]

    manager._compiled_budget_forward.side_effect = forward
    monkeypatch.setattr(mm, "synchronize_tensors", synchronize)
    manager._capture_budget_graph(4, "global")
    assert 4 in manager.compiled_budgets["global"]
    assert "pixels" in template


@pytest.mark.parametrize("failure", ["forward", "synchronize"])
def test_capture_failure_leaves_budget_unregistered(manager, monkeypatch, failure):
    synchronize = Mock()
    target = manager._compiled_budget_forward if failure == "forward" else synchronize
    target.side_effect = RuntimeError("capture failed")
    monkeypatch.setattr(mm, "synchronize_tensors", synchronize)
    manager._capture_budget_graph(4, "global")
    assert 4 not in manager.compiled_budgets["global"]
    assert manager.graph_hits == manager.graph_misses == 0


def test_precompile_continues_after_one_budget_fails(manager, monkeypatch):
    manager._compiled_budget_forward.side_effect = [
        RuntimeError("compile"),
        torch.ones(8, 2),
        torch.ones(8, 2),
    ]
    synchronize = Mock()
    monkeypatch.setattr(mm, "synchronize_tensors", synchronize)
    manager.precompile_vision_encoder()
    assert manager._compiled_budget_forward.call_count == 3
    assert synchronize.call_count == 2
    assert manager.compiled_budgets["global"] == {8}
    assert manager.compiled_budgets["local"] == {8}


@pytest.mark.parametrize("path, budget", [("missing", 4), ("global", 16), ("local", 0)])
def test_missing_template_counts_items_without_replay(manager, path, budget):
    assert manager._run_budget_graph({}, budget, path) is None
    assert manager.graph_hits == 0
    assert manager.graph_misses == 2
    manager.model.prepare_encoder_cudagraph_replay_buffers.assert_not_called()
    manager._compiled_budget_forward.assert_not_called()


def test_replay_counts_items_and_passes_padded_values(manager):
    mm_kwargs = {"images": object()}
    manager.model.prepare_encoder_cudagraph_replay_buffers.return_value = (
        SimpleNamespace(values={"pixels": torch.ones(2, 2)})
    )
    output = torch.ones(4, 3)

    def forward(values, *, path):
        assert not torch.is_grad_enabled()
        assert path == "global"
        pixels = values.pop("pixels")
        torch.testing.assert_close(pixels[:2], torch.ones(2, 2))
        torch.testing.assert_close(pixels[2:], torch.zeros(2, 2))
        return output

    manager._compiled_budget_forward.side_effect = forward
    for _ in range(2):
        assert manager._run_budget_graph(mm_kwargs, 4, "global", axis_keys=()) is output
    assert manager.graph_hits == 4
    assert manager.graph_misses == 0
    assert "pixels" in manager.budget_templates["global"][4]
    manager.model.prepare_encoder_cudagraph_replay_buffers.assert_called_with(
        mm_kwargs, 2, 0, path="global"
    )
    manager.model.encoder_eager_forward.assert_not_called()


@pytest.mark.parametrize("allow_eager_fallback", [True, False])
def test_replay_failure_uses_original_inputs_for_eager_fallback(
    manager, allow_eager_fallback
):
    mm_kwargs = {"images": object()}
    manager.model.prepare_encoder_cudagraph_replay_buffers.return_value = (
        SimpleNamespace(values={"pixels": torch.ones(2, 2)})
    )
    manager._compiled_budget_forward.side_effect = RuntimeError("execute")
    output = torch.ones(2, 3)

    def eager(values, *, path):
        assert values is mm_kwargs
        assert path == "local"
        assert torch.is_inference_mode_enabled()
        return output

    manager.model.encoder_eager_forward.side_effect = eager
    if not allow_eager_fallback:
        with pytest.raises(RuntimeError, match="execute"):
            manager._run_budget_graph(mm_kwargs, 8, "local", allow_eager_fallback=False)
        manager.model.encoder_eager_forward.assert_not_called()
        return
    assert manager._run_budget_graph(mm_kwargs, 8, "local") is output
    assert manager.graph_hits == 0
    assert manager.graph_misses == 2


@pytest.fixture
def coordinated_manager(manager, monkeypatch):
    manager.path_token_budgets = {"default": [4, 8]}
    manager.budget_templates = {"default": manager.budget_templates["global"]}
    manager.config.out_hidden_size = 2
    synchronize = Mock()
    monkeypatch.setattr(mm, "synchronize_tensors", synchronize)
    monkeypatch.setattr(utils, "synchronize_tensors", synchronize)
    manager.model.get_encoder_cudagraph_item_specs.side_effect = lambda kwargs: [
        EncoderItemSpec(input_size=4 * count, output_tokens=count)
        for count in kwargs["tokens"]
    ]
    manager.model.select_encoder_cudagraph_items.side_effect = lambda kwargs, indices: {
        "tokens": [kwargs["tokens"][i] for i in indices]
    }
    manager._run_budget_graph = Mock(return_value=torch.zeros(8, 2))
    manager._compiled_budget_forward.return_value = torch.zeros(8, 2)

    def postprocess(graphs, indices, tokens, outputs, **kwargs):
        for index, count in zip(
            indices, kwargs["batch_mm_kwargs"]["tokens"], strict=True
        ):
            outputs[index] = torch.full((count, 2), float(count))

    manager.model.postprocess_encoder_output.side_effect = postprocess
    return manager


@pytest.mark.parametrize("active", [True, False])
def test_coordinated_encoder_matches_peer_buckets_and_restores_item_order(
    coordinated_manager, monkeypatch, active
):
    manager = coordinated_manager
    monkeypatch.setattr(
        parallel_state,
        "get_dp_group",
        lambda: SimpleNamespace(world_size=3, cpu_group=None),
    )

    def gather(plans, local, *, group):
        assert local == (None, [4, 4] if active else [], 8 if active else 0)
        plans[:] = [local, (None, [8, 8, 8], 24), (None, [], 0)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    counts = [3, 1, 4] if active else []
    outputs = manager.execute_dp_coordinated({"tokens": counts} if active else None)
    assert [o.shape[0] for o in outputs] == counts
    for count, output in zip(counts, outputs, strict=True):
        assert (output == count).all()
    assert manager._run_budget_graph.call_args_list == (
        [
            call({"tokens": [1, 3]}, 8, axis_keys=(), allow_eager_fallback=False),
            call({"tokens": [4]}, 8, axis_keys=(), allow_eager_fallback=False),
        ]
        if active
        else []
    )
    assert manager._compiled_budget_forward.call_count == (1 if active else 3)
    assert mm.synchronize_tensors.call_count == 3


def test_coordinated_encoder_propagates_peer_input_errors(
    coordinated_manager, monkeypatch
):
    monkeypatch.setattr(
        parallel_state,
        "get_dp_group",
        lambda: SimpleNamespace(world_size=2, cpu_group=None),
    )

    def gather(plans, local, *, group):
        plans[:] = [local, ("image exceeds largest bucket", [], 0)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(ValueError, match="image exceeds largest bucket"):
        coordinated_manager.execute_dp_coordinated(None)
    coordinated_manager._compiled_budget_forward.assert_not_called()


@pytest.mark.parametrize("counts", [[3, 1, 4], [3], []])
@pytest.mark.parametrize("rank", [0, 1])
def test_coordinated_encoder_dp_shards_and_gathers_empty_and_uneven_ranks(
    coordinated_manager, monkeypatch, counts, rank
):
    manager = coordinated_manager
    manager.use_dp = True
    tp = SimpleNamespace(world_size=2, rank_in_group=rank, all_gather=Mock())
    ep = SimpleNamespace(world_size=4, cpu_group=object())
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp)
    monkeypatch.setattr(parallel_state, "get_ep_group", lambda: ep)
    assignments = (
        [[2], [0, 1]] if len(counts) == 3 else [[0], []] if counts else [[], []]
    )

    def plans_gather(plans, local, *, group):
        assert group is ep.cpu_group
        local_tokens = sum(counts[i] for i in assignments[rank])
        assert local == (None, [4] if local_tokens else [], local_tokens)
        plans[:] = [local, (None, [8, 8], 12), (None, [], 0), (None, [], 0)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", plans_gather)
    # The largest peer share (12 tokens) is past the largest budget (8), so
    # each rank's slot is padded to the next multiple of it.
    slot = manager._gather_slot_tokens(12)
    assert slot == 16
    gathered = torch.zeros(2 * slot, 2)
    for peer, assigned in enumerate(assignments):
        offset = peer * slot
        for index in assigned:
            gathered[offset : offset + counts[index]] = counts[index]
            offset += counts[index]

    def tensors_gather(padded, *, dim):
        assert dim == 0
        torch.testing.assert_close(padded, gathered[rank * slot : (rank + 1) * slot])
        assert mm.synchronize_tensors.call_args == call(padded, wait=True)
        return gathered

    tp.all_gather.side_effect = tensors_gather
    outputs = manager.execute_dp_coordinated({"tokens": counts} if counts else None)
    assert [o.shape[0] for o in outputs] == counts
    for count, output in zip(counts, outputs, strict=True):
        assert (output == count).all()
    assert manager._compiled_budget_forward.call_count == (
        1 if assignments[rank] else 2
    )
    assert mm.synchronize_tensors.call_args == call(gathered, wait=True)
    tp.all_gather.assert_called_once()


@pytest.mark.parametrize(
    "counts, assignments", [([3, 1, 4], [[2], [0, 1]]), ([3], [[0], []])]
)
@pytest.mark.parametrize("rank", [0, 1])
def test_data_parallel_execute_gathers_between_synchronizations(
    coordinated_manager, monkeypatch, counts, assignments, rank
):
    """Ranks encode different image shares, so the all-gather runs on its own."""
    manager = coordinated_manager
    manager.use_dp = True
    largest = max(sum(counts[i] for i in assigned) for assigned in assignments)
    max_tokens = next(b for b in manager.token_budgets if b >= largest)
    tp = SimpleNamespace(world_size=2, rank_in_group=rank, all_gather=Mock())
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp)
    monkeypatch.setattr(
        encoder_cudagraph, "get_tensor_model_parallel_world_size", lambda: 2
    )
    monkeypatch.setattr(
        encoder_cudagraph, "get_tensor_model_parallel_rank", lambda: rank
    )
    monkeypatch.setattr(
        encoder_cudagraph,
        "tensor_model_parallel_all_gather",
        lambda tensor, dim: tp.all_gather(tensor, dim=dim),
    )
    gathered = torch.zeros(2 * max_tokens, 2)
    for peer, assigned in enumerate(assignments):
        offset = peer * max_tokens
        for index in assigned:
            gathered[offset : offset + counts[index]] = counts[index]
            offset += counts[index]

    def tensors_gather(padded, *, dim):
        assert dim == 0
        torch.testing.assert_close(
            padded, gathered[rank * max_tokens : (rank + 1) * max_tokens]
        )
        assert mm.synchronize_tensors.call_args == call(padded, wait=True)
        return gathered

    tp.all_gather.side_effect = tensors_gather
    outputs = manager.execute({"tokens": counts})
    assert [o.shape[0] for o in outputs] == counts
    for count, output in zip(counts, outputs, strict=True):
        assert (output == count).all()
    assert mm.synchronize_tensors.call_args == call(gathered, wait=True)
    tp.all_gather.assert_called_once()


@pytest.mark.parametrize(
    ("max_step_tokens", "expected"),
    [(0, [4, 8]), (8, [4, 8]), (9, [4, 8, 16]), (20, [4, 8, 16, 24])],
)
@pytest.mark.parametrize("use_dp", [True, False])
def test_precompile_gathers_every_budget_under_data_parallelism(
    coordinated_manager, monkeypatch, use_dp, max_step_tokens, expected
):
    """A new all-gather size compiles on first use, so startup warms reachable slots."""
    manager = coordinated_manager
    manager.use_dp = use_dp
    tp = SimpleNamespace(all_gather=Mock(side_effect=lambda t, *, dim: t.repeat(2, 1)))
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp)
    manager.precompile_vision_encoder(max_step_tokens=max_step_tokens)
    sizes = [c.args[0].shape[0] for c in tp.all_gather.call_args_list]
    assert sizes == (expected if use_dp else [])


class _AudioWarmupModel:
    def __init__(self):
        self.precompile_audio_encoder = Mock()


@pytest.mark.parametrize(("mm_budget_tokens", "expected"), [(24, 24), (None, 16)])
@pytest.mark.parametrize("audio_warmup", [True, False], ids=["audio", "no_audio"])
@pytest.mark.parametrize("replay", [True, False], ids=["replay", "no_replay"])
def test_capture_model_passes_encoder_step_budget_to_precompile(
    monkeypatch, mm_budget_tokens, expected, audio_warmup, replay
):
    """The vision manager and, for a model with the audio warmup capability,
    its audio warmup get the same budget. The audio warmup also runs without a
    manager (the default, cudagraph_mm_encoder=False); other models skip it."""
    from vllm_torchtpu.runner import tpu_runner

    encoder_mgr = Mock() if replay else None
    monkeypatch.setattr(
        tpu_runner, "maybe_create_mm_encoder_manager", lambda *_args: encoder_mgr
    )
    runner = MagicMock(spec=tpu_runner.TPUModelRunner)
    runner.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
    runner.enforce_eager = False
    runner.lora_config = None
    runner.vllm_config = runner.device = None
    runner.model = _AudioWarmupModel() if audio_warmup else SimpleNamespace()
    runner.model_adapter = None
    runner.mm_budget = (
        SimpleNamespace(get_encoder_budget=lambda: mm_budget_tokens)
        if mm_budget_tokens is not None
        else None
    )
    runner.scheduler_config = SimpleNamespace(max_num_encoder_input_tokens=16)
    runner._mtp_prefill_only = False
    runner._is_async_drafter = False
    runner._megakernel = None
    tpu_runner.TPUModelRunner.capture_model(runner)
    if replay:
        encoder_mgr.precompile_vision_encoder.assert_called_once_with(
            max_step_tokens=expected
        )
    assert isinstance(runner.model, mm.SupportsAudioEncoderWarmup) == audio_warmup
    if audio_warmup:
        runner.model.precompile_audio_encoder.assert_called_once_with(
            max_step_tokens=expected
        )


@pytest.mark.parametrize(
    "dp_size, expert_parallel",
    [(1, False), (2, False), (1, True), (2, True)],
    ids=["no_dp", "dp_no_ep", "ep_no_dp", "dp_ep"],
)
@pytest.mark.parametrize("image_limit", [1, 0], ids=["image", "no_image"])
@pytest.mark.parametrize("capture_axes", [(), ((1, 2),)])
@pytest.mark.parametrize(
    "enabled, supported", [(False, True), (True, False), (True, True)]
)
def test_factory_requires_enabled_and_supported(
    monkeypatch, enabled, supported, capture_axes, image_limit, dp_size, expert_parallel
):
    """A manager is built only for an enabled, supported model with one of its
    replayed modalities enabled; capture-axes models are skipped under lockstep
    attention DP, which needs both DP and EP."""
    limits = {"image": image_limit, "video": 0}
    mm_config = SimpleNamespace(get_limit_per_prompt=lambda m: limits[m])
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mm_encoder=enabled),
        model_config=SimpleNamespace(get_multimodal_config=lambda: mm_config),
        parallel_config=SimpleNamespace(
            data_parallel_size=dp_size,
            enable_expert_parallel=expert_parallel,
        ),
    )
    dp_lockstep = dp_size > 1 and expert_parallel
    model = Mock()
    model.get_encoder_cudagraph_config.return_value.capture_axes = capture_axes
    model.get_encoder_cudagraph_config.return_value.modalities = ["image"]
    device = torch.device("cpu")
    supports = Mock(return_value=supported)
    constructor = Mock()
    monkeypatch.setattr(mm, "supports_encoder_cudagraph", supports)
    monkeypatch.setattr(mm, "MMEncoderManager", constructor)
    result = mm.maybe_create_mm_encoder_manager(config, device, model)
    if enabled and supported and image_limit and not (capture_axes and dp_lockstep):
        assert result is constructor.return_value
        constructor.assert_called_once_with(config, device, model)
    else:
        assert result is None
        constructor.assert_not_called()
    if not enabled:
        supports.assert_not_called()


def test_execute_local_chunks_oversized_video_into_compiled_budgets(compile_mock):
    """Chunk an oversized video so each chunk hits a compiled budget graph."""
    # 4 patches per output token (e.g. spatial_merge_size = 2)
    mgr = _make_manager(
        lambda budget: {"pixel_values": torch.zeros(budget * 4, 2)},
        budgets=(4, 8),
    )
    model = mgr.model

    def get_item_specs(mm_kwargs):
        grid = mm_kwargs["video_grid_thw"]
        grid_list = grid.tolist() if hasattr(grid, "tolist") else list(grid)
        return [
            SimpleNamespace(
                input_size=int(t) * int(h) * int(w),
                output_tokens=int(t) * (int(h) // 2) * (int(w) // 2),
                get_path_output_tokens=lambda path, t=t, h=h, w=w: (
                    int(t) * (int(h) // 2) * (int(w) // 2)
                ),
            )
            for t, h, w in grid_list
        ]

    def select_items(mm_kwargs, indices):
        grid = mm_kwargs["video_grid_thw"]
        grid_list = grid.tolist() if hasattr(grid, "tolist") else list(grid)
        pixels = mm_kwargs["pixel_values_videos"]
        selected_grid = [grid_list[i] for i in indices]
        return {
            "pixel_values_videos": pixels,
            "video_grid_thw": torch.tensor(selected_grid, dtype=torch.int64),
        }

    def prepare_replay(mm_kwargs, *args, path):
        return SimpleNamespace(
            values={"pixel_values": mm_kwargs["pixel_values_videos"]}
        )

    def postprocess(
        outputs, indices, per_item_out_tokens, dest, clone, batch_mm_kwargs
    ):
        out = outputs["default"]
        offset = 0
        for idx in indices:
            n = per_item_out_tokens[idx]
            dest[idx] = out[offset : offset + n].clone()
            offset += n

    model.get_encoder_cudagraph_item_specs.side_effect = get_item_specs
    model.select_encoder_cudagraph_items.side_effect = select_items
    model.prepare_encoder_cudagraph_replay_buffers.side_effect = prepare_replay
    model.postprocess_encoder_output.side_effect = postprocess

    # Forward projects every group of 4 patch rows to 1 output token by summing
    def compiled_forward(values, *, path):
        pv = values["pixel_values"]
        return pv.reshape(-1, 4, 2).sum(dim=1)

    mgr._compiled_budget_forward.side_effect = compiled_forward

    # Video with t=5, h=4, w=4 -> 80 patches -> 20 output tokens (> max budget 8).
    # Max budget 8 tokens = 32 patches = 2 frames of 4x4, so chunks into:
    # t=2 (8 tokens, budget 8), t=2 (8 tokens, budget 8), t=1 (4 tokens, budget 4).
    pixels = torch.arange(160, dtype=torch.float32).reshape(80, 2)
    mm_kwargs = {
        "pixel_values_videos": pixels,
        "video_grid_thw": torch.tensor([[5, 4, 4]], dtype=torch.int64),
    }
    outputs = mgr._execute_local(mm_kwargs)
    assert len(outputs) == 1
    expected = pixels.reshape(20, 4, 2).sum(dim=1)
    torch.testing.assert_close(outputs[0], expected)
    assert mgr.graph_hits == 3
    assert mgr.graph_misses == 0
    model.encoder_eager_forward.assert_not_called()


def test_execute_local_splits_batch_into_compiled_budgets(coordinated_manager):
    """Upstream replays one budget per batch; split oversized batches first."""
    manager = coordinated_manager
    # Budgets [4, 8], max_batch_size 2: 26 tokens in 6 items exceeds both, so
    # upstream alone would encode the whole batch eagerly.
    counts = [3, 6, 9, 2, 5, 1]
    outputs = manager._execute_local({"tokens": counts})
    assert [o.shape[0] for o in outputs] == counts
    for count, output in zip(counts, outputs, strict=True):
        assert (output == count).all()
    # Fewest tokens first: {1, 2} -> 4, {3, 5} -> 8, {6} -> 8; upstream
    # orders each group's items largest first.
    assert manager._run_budget_graph.call_args_list == [
        call({"tokens": [2, 1]}, 4, path="default", axis_keys=()),
        call({"tokens": [5, 3]}, 8, path="default", axis_keys=()),
        call({"tokens": [6]}, 8, path="default", axis_keys=()),
    ]
    # Only the item above the largest budget runs eagerly, as in v0.33.0.
    manager.model.encoder_eager_forward.assert_called_once_with(
        {"tokens": [9]}, path="default"
    )


def test_execute_local_chunks_a_split_video_with_a_list_grid(compile_mock):
    """A batch split into groups reaches the chunker through
    `select_encoder_cudagraph_items`, which upstream Qwen-VL answers with a
    list grid; the video above the largest budget is chunked from it."""
    # 4 patches per output token (e.g. spatial_merge_size = 2)
    mgr = _make_manager(
        lambda budget: {"pixel_values": torch.zeros(budget * 4, 2)},
        budgets=(4, 8),
    )
    model = mgr.model
    replay_grids = []

    def grid_rows(mm_kwargs):
        grid = mm_kwargs["video_grid_thw"]
        return grid.tolist() if hasattr(grid, "tolist") else list(grid)

    def get_item_specs(mm_kwargs):
        return [
            EncoderItemSpec(input_size=t * h * w, output_tokens=t * (h // 2) * (w // 2))
            for t, h, w in grid_rows(mm_kwargs)
        ]

    def select_items(mm_kwargs, indices):
        # As upstream Qwen-VL: slice the pixels by cumulative patch counts and
        # return the selected grid rows as a list.
        rows = grid_rows(mm_kwargs)
        starts = [0]
        for t, h, w in rows:
            starts.append(starts[-1] + t * h * w)
        pixels = mm_kwargs["pixel_values_videos"]
        return {
            "pixel_values_videos": torch.cat(
                [pixels[starts[i] : starts[i + 1]] for i in indices]
            ),
            "video_grid_thw": [rows[i] for i in indices],
        }

    def prepare_replay(mm_kwargs, *args, path):
        replay_grids.append(mm_kwargs["video_grid_thw"])
        return SimpleNamespace(
            values={"pixel_values": mm_kwargs["pixel_values_videos"]}
        )

    def postprocess(
        outputs, indices, per_item_out_tokens, dest, clone, batch_mm_kwargs
    ):
        offset = 0
        for idx in indices:
            n = per_item_out_tokens[idx]
            dest[idx] = outputs["default"][offset : offset + n].clone()
            offset += n

    model.get_encoder_cudagraph_item_specs.side_effect = get_item_specs
    model.select_encoder_cudagraph_items.side_effect = select_items
    model.prepare_encoder_cudagraph_replay_buffers.side_effect = prepare_replay
    model.postprocess_encoder_output.side_effect = postprocess
    # Forward projects every group of 4 patch rows to 1 output token by summing
    mgr._compiled_budget_forward.side_effect = lambda values, *, path: (
        values["pixel_values"].reshape(-1, 4, 2).sum(dim=1)
    )

    # Video 0 (t=5, h=w=4) has 20 output tokens, above the largest budget (8),
    # so it gets a group of its own; video 1 (t=1) has 4.
    pixels = torch.arange(192, dtype=torch.float32).reshape(96, 2)
    outputs = mgr._execute_local(
        {
            "pixel_values_videos": pixels,
            "video_grid_thw": torch.tensor([[5, 4, 4], [1, 4, 4]], dtype=torch.int64),
        }
    )

    expected = pixels.reshape(24, 4, 2).sum(dim=1)
    assert len(outputs) == 2
    torch.testing.assert_close(outputs[0], expected[:20])
    torch.testing.assert_close(outputs[1], expected[20:])
    # Video 1 replays once; video 0 in chunks of 2, 2 and 1 temporal patches.
    assert replay_grids == [[[1, 4, 4]], [[2, 4, 4]], [[2, 4, 4]], [[1, 4, 4]]]
    assert mgr.graph_hits == 4
    assert mgr.graph_misses == 0
    model.encoder_eager_forward.assert_not_called()


_POOL = 2  # Patches per output token, as Gemma 4's pooling kernel.


def _encode(image):
    """The fake encoder's output for one image, computed without batching."""
    tokens = image.reshape(-1, _POOL).sum(-1)
    return torch.stack([tokens, -tokens], dim=-1)


class _RowWidthEncoder:
    """A Gemma 4-like image encoder: a batch pads its images, rows of `_POOL`
    patches per token, to the widest, whose tokens are the batch's capture
    axis key, and gathers each image's tokens from the pooled rows."""

    def __init__(self, capture_axes):
        self.capture_axes = capture_axes
        self.captures = []
        self.encoder_eager_forward = Mock()

    def get_encoder_cudagraph_config(self):
        def pad_pixels(dst, src):
            dst.zero_()
            dst[: src.shape[0], : src.shape[1]].copy_(src)

        return EncoderCudaGraphConfig(
            modalities=["image"],
            buffer_keys=["pixel_values", "gather_indices"],
            out_hidden_size=2,
            padding_logics={"pixel_values": pad_pixels},
            capture_axes=self.capture_axes,
        )

    def get_encoder_cudagraph_item_specs(self, mm_kwargs):
        images = mm_kwargs["pixel_values"]
        row_tokens = max((len(image) for image in images), default=0) // _POOL
        return [
            EncoderItemSpec(
                input_size=len(image),
                output_tokens=len(image) // _POOL,
                path_output_tokens={"default": row_tokens},
            )
            for image in images
        ]

    def select_encoder_cudagraph_items(self, mm_kwargs, indices):
        images = [mm_kwargs["pixel_values"][i] for i in indices]
        row_tokens = max((len(image) for image in images), default=0) // _POOL
        return {
            "pixel_values": images,
            ENCODER_CUDAGRAPH_AXIS_KEYS_KWARG: (row_tokens,),
        }

    def prepare_encoder_cudagraph_capture_inputs(
        self, budget, max_batch_size, max_frames, device, dtype, path, axis_keys
    ):
        self.captures.append((budget, axis_keys))
        (row_tokens,) = axis_keys
        rows = min(max(max_batch_size, max_frames), max(1, budget // row_tokens))
        return EncoderCudaGraphCaptureInputs(
            values={
                "pixel_values": torch.zeros(rows, _POOL * row_tokens, dtype=dtype),
                "gather_indices": torch.zeros(budget, dtype=torch.long),
            }
        )

    def prepare_encoder_cudagraph_replay_buffers(
        self, mm_kwargs, max_batch_size, max_frames, path
    ):
        images = mm_kwargs["pixel_values"]
        width = max(len(image) for image in images)
        pixels = torch.zeros(len(images), width)
        gather = []
        for row, image in enumerate(images):
            pixels[row, : len(image)] = image
            gather.append(row * (width // _POOL) + torch.arange(len(image) // _POOL))
        return EncoderCudaGraphReplayBuffers(
            values={"pixel_values": pixels, "gather_indices": torch.cat(gather)}
        )

    def encoder_cudagraph_forward(self, inputs, path):
        pixels = inputs["pixel_values"]
        tokens = pixels.reshape(pixels.shape[0], -1, _POOL).sum(-1).flatten()
        out = tokens[inputs["gather_indices"]]
        return torch.stack([out, -out], dim=-1)

    def postprocess_encoder_output(
        self, outputs, indices, per_item_out_tokens, dest, clone, batch_mm_kwargs
    ):
        # Upstream's default, `scatter_output_slices`.
        offset = 0
        for index in indices:
            count = per_item_out_tokens[index]
            dest[index] = outputs["default"][offset : offset + count].clone()
            offset += count


def _make_axis_manager(
    capture_axes=((2, 4),), budgets=(2, 4, 8, 16), max_items=2, max_frames=0, tp=1
):
    model = _RowWidthEncoder(capture_axes)
    model.use_data_parallel = tp > 1
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.float32,
            multimodal_config=SimpleNamespace(
                get_limit_per_prompt=lambda m: int(m == "video" and max_frames > 0),
                mm_encoder_tp_mode="weights",
            ),
        ),
        compilation_config=SimpleNamespace(
            encoder_cudagraph_token_budgets=list(budgets),
            encoder_cudagraph_max_token_budget=None,
            encoder_cudagraph_max_vision_items_per_batch=max_items,
            encoder_cudagraph_max_frames_per_batch=max_frames,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
    )
    return mm.MMEncoderManager(config, torch.device("cpu"), model)


@pytest.fixture
def compile_counter(monkeypatch):
    """Compile the encoder forward with Dynamo and a counting backend."""
    torch._dynamo.reset()
    counter = CompileCounter()
    real_compile = torch.compile
    monkeypatch.setattr(
        mm.torch,
        "compile",
        lambda fn, **kwargs: real_compile(fn, **{**kwargs, "backend": counter}),
    )
    monkeypatch.setattr(mm, "synchronize_tensors", lambda *args, **kwargs: None)
    yield counter
    torch._dynamo.reset()


def test_capture_axes_warm_up_compiles_each_key_and_serving_replays_it(
    compile_counter,
):
    """Warm-up compiles each (budget, key) graph a batch of that key reaches,
    from that key's templates; batches then replay their key's graph through
    upstream's `execute`, with nothing compiled while serving."""
    manager = _make_axis_manager()
    assert manager.budget_templates == {"default": {}}
    manager.precompile_vision_encoder()
    # At most 2 images a batch: 2-token rows fill budgets 2 and 4, and
    # 4-token rows 4 and 8; no batch reaches budget 16.
    assert manager.model.captures == [(2, (2,)), (4, (2,)), (4, (4,)), (8, (4,))]
    assert {
        keys: {budget: tuple(t["pixel_values"].shape) for budget, t in sets.items()}
        for (_, keys), sets in manager.axis_templates.items()
    } == {(2,): {2: (1, 4), 4: (2, 4)}, (4,): {4: (1, 8), 8: (2, 8)}}
    assert compile_counter.frame_count == 4

    wide, narrow, other = torch.arange(8.0), torch.arange(4.0) + 10, torch.arange(4.0)
    # A batch with a wide and a narrow image pads both to 4 tokens: budget 8.
    # Three images exceed max_batch_size=2 and split into two compiled groups.
    for images in (
        [wide],
        [narrow],
        [narrow, other],
        [narrow, wide],
        [wide, narrow, other],
    ):
        outputs = manager.execute({"pixel_values": images})
        for image, output in zip(images, outputs, strict=True):
            torch.testing.assert_close(output, _encode(image))
    assert compile_counter.frame_count == 4
    assert manager.graph_hits == 9
    assert manager.budget_templates == {"default": {}}
    manager.model.encoder_eager_forward.assert_not_called()


def test_capture_axes_graph_warm_up_skipped_compiles_once_on_first_use(
    compile_counter, monkeypatch
):
    """A batch of a key that is no capture axis key (8-token images) builds
    its template and compiles its graph once, with a warning."""
    manager = _make_axis_manager()
    monkeypatch.setattr(mm, "logger", Mock())
    manager.precompile_vision_encoder()
    mm.logger.warning.assert_not_called()
    images = [torch.arange(16.0), torch.arange(16.0) - 3]
    for _ in range(2):
        outputs = manager.execute({"pixel_values": images})
        for image, output in zip(images, outputs, strict=True):
            torch.testing.assert_close(output, _encode(image))
    assert compile_counter.frame_count == 5
    assert list(manager.axis_templates["default", (8,)]) == [16]
    mm.logger.warning.assert_called_once()
    assert mm.logger.warning.call_args.args[1:] == (16, "default", (8,))


@pytest.mark.parametrize(
    ("capture_axes", "budgets", "max_items", "max_frames", "expected"),
    [
        # Gemma 4 with 8 images a batch and 4096-token budgets: 12 of 21.
        (
            ((70, 140, 280),),
            (70, 140, 280, 560, 1120, 2240, 4096),
            8,
            0,
            {
                (70,): [70, 140, 280, 560],
                (140,): [140, 280, 560, 1120],
                (280,): [280, 560, 1120, 2240],
            },
        ),
        # Batches of up to 4 video frames also reach budget 8.
        (((2,),), (2, 4, 8, 16), 2, 4, {(2,): [2, 4, 8]}),
        # Other keys (MiniCPM-V's patch grids, several axes, bool/enum ints):
        # warm every positive budget without row-width pruning.
        ((((1, 2), (2, 2)),), (2, 4), 2, 0, {((1, 2),): [2, 4], ((2, 2),): [2, 4]}),
        (((2, 4), ("a",)), (2, 4), 2, 0, {(2, "a"): [2, 4], (4, "a"): [2, 4]}),
        (
            ((False, True),),
            (64, 128, 256),
            8,
            0,
            {(False,): [64, 128, 256], (True,): [64, 128, 256]},
        ),
        # With a 1-token budget (upstream then allows 1 item a batch), True
        # (== 1) would otherwise read as 1 token per row and keep budget 1 only.
        (
            ((False, True),),
            (1, 2, 4, 16),
            1,
            0,
            {(False,): [1, 2, 4, 16], (True,): [1, 2, 4, 16]},
        ),
        (
            ((0, 1, 2),),
            (64, 128, 256),
            8,
            0,
            {(0,): [64, 128, 256], (1,): [64, 128, 256], (2,): [64, 128, 256]},
        ),
    ],
)
def test_capture_axes_warm_up_skips_budgets_no_batch_of_a_row_width_reaches(
    compile_mock, capture_axes, budgets, max_items, max_frames, expected
):
    manager = _make_axis_manager(capture_axes, budgets, max_items, max_frames)
    assert manager._axis_warmup_plan() == [
        ("default", budget, keys) for keys, used in expected.items() for budget in used
    ]


@pytest.mark.parametrize(
    ("capture_axes", "budgets", "max_items", "expected"),
    [
        # Row-width key: 0 is skipped and does not change the reached budgets.
        (
            ((70, 140, 280),),
            (70, 140, 280, 560),
            2,
            {(70,): [70, 140], (140,): [140, 280], (280,): [280, 560]},
        ),
        # Keys that warm every budget (bool, patch-grid tuples): 0 is skipped.
        (
            ((False, True),),
            (64, 128),
            8,
            {(False,): [64, 128], (True,): [64, 128]},
        ),
        ((((1, 2), (2, 2)),), (2, 4), 2, {((1, 2),): [2, 4], ((2, 2),): [2, 4]}),
    ],
)
def test_capture_axes_warm_up_plan_skips_zero_budget(
    compile_mock, capture_axes, budgets, max_items, expected
):
    """Budget 0 (which `allow_zero_tokens` adds) is never planned for warm-up,
    for row-width keys and for keys that warm every budget alike."""
    manager = _make_axis_manager(capture_axes, budgets, max_items, 0)
    manager.path_token_budgets["default"] = [0, *budgets]
    assert manager._axis_warmup_plan() == [
        ("default", budget, keys) for keys, used in expected.items() for budget in used
    ]


@pytest.mark.parametrize(
    ("widths", "assignments"), [([4, 2, 2], [[0], [1, 2]]), ([4], [[0], []])]
)
@pytest.mark.parametrize("rank", [0, 1])
def test_capture_axes_data_parallel_ranks_replay_their_own_keys(
    compile_counter, monkeypatch, widths, assignments, rank
):
    """Under encoder data parallelism each rank replays its share with its
    share's key (rank 0 4-token rows, rank 1 2-token rows), and a rank with no
    image only joins the all-gather."""
    manager = _make_axis_manager(tp=2)
    assert manager.use_dp
    images = [
        torch.arange(_POOL * w, dtype=torch.float32) + i for i, w in enumerate(widths)
    ]
    tp = SimpleNamespace(all_gather=Mock())
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp)
    monkeypatch.setattr(
        encoder_cudagraph, "get_tensor_model_parallel_world_size", lambda: 2
    )
    monkeypatch.setattr(
        encoder_cudagraph, "get_tensor_model_parallel_rank", lambda: rank
    )
    # Each rank's slot holds 4 tokens, the smallest budget for any share.
    slots = torch.zeros(2, 4, 2)
    for peer, assigned in enumerate(assignments):
        if assigned:
            rows = torch.cat([_encode(images[i]) for i in assigned])
            slots[peer, : len(rows)] = rows

    def all_gather(padded, *, dim):
        torch.testing.assert_close(padded, slots[rank])
        return slots.flatten(0, 1)

    tp.all_gather.side_effect = all_gather
    outputs = manager.execute({"pixel_values": images})
    for image, output in zip(images, outputs, strict=True):
        torch.testing.assert_close(output, _encode(image))
    tp.all_gather.assert_called_once()
    assert compile_counter.frame_count == (1 if assignments[rank] else 0)


def test_capture_axes_failed_replay_raises_without_eager_fallback(compile_mock):
    """A capture-axes model's eager forward need not return the rows the
    graph does, so a failed replay raises instead of falling back."""
    manager = _make_axis_manager()
    manager._compiled_budget_forward.side_effect = RuntimeError("execute")
    with pytest.raises(RuntimeError, match="execute"):
        manager.execute({"pixel_values": [torch.ones(4)]})
    manager.model.encoder_eager_forward.assert_not_called()
    assert manager.budget_templates == {"default": {}}


def test_capture_axes_coordinated_encoding_raises_before_any_collective(
    compile_mock, monkeypatch
):
    manager = _make_axis_manager()
    gather = Mock()
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(NotImplementedError, match="capture axes"):
        manager.execute_dp_coordinated({"pixel_values": [torch.ones(4)]})
    gather.assert_not_called()


def test_capture_axes_failed_precompile_logs_axis_keys_and_drops_template(
    compile_mock, monkeypatch
):
    """A precompile error logs `axis_keys` and leaves the budget uncached so a
    later serving call does not think it was warmed up."""
    manager = _make_axis_manager()
    manager._compiled_budget_forward.side_effect = RuntimeError("boom")
    monkeypatch.setattr(mm, "logger", Mock())
    manager._capture_budget_graph(4, path="default", axis_keys=(2,))
    assert 4 not in manager.axis_templates.get(("default", (2,)), {})
    assert manager.budget_templates == {"default": {}}
    mm.logger.warning.assert_called_once()
    assert mm.logger.warning.call_args.args[1:4] == (4, "default", (2,))


def test_capture_axes_template_build_failure_is_skipped_at_warm_up(
    compile_mock, monkeypatch
):
    """A template that fails to build during warm-up is logged and skipped,
    like a failed compile, instead of failing startup."""
    manager = _make_axis_manager()

    def fail(*args, **kwargs):
        raise RuntimeError("build")

    monkeypatch.setattr(manager.model, "prepare_encoder_cudagraph_capture_inputs", fail)
    monkeypatch.setattr(mm, "logger", Mock())
    manager._capture_budget_graph(4, path="default", axis_keys=(2,))
    assert ("default", (2,)) not in manager.axis_templates
    assert manager.budget_templates == {"default": {}}
    assert 4 not in manager.compiled_budgets["default"]
    mm.logger.warning.assert_called_once()
    assert mm.logger.warning.call_args.args[1:4] == (4, "default", (2,))
    manager._compiled_budget_forward.assert_not_called()


def test_capture_axes_failed_precompile_keeps_an_existing_template(
    compile_counter, monkeypatch
):
    """A precompile error for a budget whose template an earlier capture built
    keeps that template."""
    manager = _make_axis_manager()
    manager._capture_budget_graph(4, path="default", axis_keys=(2,))
    template = manager.axis_templates["default", (2,)][4]
    manager._compiled_budget_forward = Mock(side_effect=RuntimeError("boom"))
    monkeypatch.setattr(mm, "logger", Mock())
    manager._capture_budget_graph(4, path="default", axis_keys=(2,))
    assert manager.axis_templates["default", (2,)][4] is template
    assert manager.budget_templates == {"default": {}}
    mm.logger.warning.assert_called_once()


def test_capture_axes_batch_without_axis_keys_raises(compile_mock):
    """A capture-axes batch without keys has no graph to replay, and its
    model's eager forward need not keep the graph's rows, so it raises."""
    manager = _make_axis_manager()
    with pytest.raises(ValueError, match="encoder_cudagraph_axis_keys"):
        manager._run_budget_graph({"pixel_values": [torch.ones(4)]}, 4)
    manager.model.encoder_eager_forward.assert_not_called()
    assert manager.axis_templates == {}


def test_capture_axes_zero_budget_counts_as_miss(compile_mock):
    """Budget 0 is never a compiled graph, even when `allow_zero_tokens` puts 0
    in `path_token_budgets`."""
    manager = _make_axis_manager()
    manager.path_token_budgets["default"] = [0, 2, 4]
    out = manager._run_budget_graph(
        {"pixel_values": [torch.ones(4)]}, 0, path="default", axis_keys=(2,)
    )
    assert out is None
    assert manager.graph_misses == 1
    assert ("default", (2,)) not in manager.axis_templates
    assert manager.model.captures == []
