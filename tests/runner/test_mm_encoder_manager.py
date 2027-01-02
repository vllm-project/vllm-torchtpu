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

import numpy as np
import pytest
import torch
from torch._dynamo.testing import CompileCounter
from vllm.distributed import ec_transfer, parallel_state
from vllm.model_executor.models.interfaces import SupportsEncoderCudaGraph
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
from vllm_torchtpu.runner import mm_encoder_rows


def _make_manager(
    capture_values,
    *,
    paths=None,
    budgets=(8, 4),
    forward=None,
    max_token_budget=None,
    budget_range=(64, 4096),
    model_cls=Mock,
    use_dp=False,
):
    model = model_cls()
    # None: no `use_data_parallel`, so `--mm-encoder-tp-mode data` decides.
    if use_dp is None:
        del model.use_data_parallel
    else:
        model.use_data_parallel = use_dp
    if forward is not None:
        model.encoder_cudagraph_forward = forward
    model.get_encoder_cudagraph_config.return_value = SimpleNamespace(
        modalities=["image", "video"],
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
            enforce_eager=False,
            multimodal_config=SimpleNamespace(
                get_limit_per_prompt=lambda _: 0,
                mm_encoder_tp_mode="weights" if use_dp is not None else "data",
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
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1 if use_dp is False else 2
        ),
    )
    return mm.MMEncoderManager(config, torch.device("cpu"), model)


class _BudgetInputsModel(Mock):
    """A model with the budget-inputs hook."""

    prepare_encoder_budget_inputs = Mock()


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


@pytest.mark.parametrize(
    "spans",
    [
        [(0, 5), (5, 11)],
        [(0, 16)],
        [(3, 4)],  # past the storage's start, shorter than a chunk
        [(4, 6), (6, 8)],
        [(9, 16)],
        [(2, 4), (7, 10)],  # a gap between the parts
        [(7, 10), (2, 4)],  # out of storage order, as batch packing gives
        [(0, 2), (30, 33)],  # one storage, wider than the budget
    ],
)
@pytest.mark.parametrize("one_storage", [True, False])
def test_host_rows_reach_the_device_at_the_template_shape(spans, one_storage):
    template = torch.zeros(16, 3, dtype=torch.bfloat16)
    storage = torch.randn(40, 3)
    parts = [storage[a:b] if one_storage else storage[a:b].clone() for a, b in spans]
    rows = torch.cat(parts)
    uploads = []
    out = mm.rows_to_device(
        mm.HostRowSlices(tuple(parts)),
        template,
        lambda host: uploads.append(host) or host.clone(),
    )
    *chunks, index = uploads
    assert [chunk.shape for chunk in chunks] == [(8, 3)] * mm.ROW_CHUNKS
    assert index.shape == (16,)
    assert all(host.is_contiguous() for host in uploads)
    assert out.shape == template.shape
    assert out.dtype == template.dtype
    torch.testing.assert_close(out[: len(rows)], rows.to(torch.bfloat16))
    assert not out[len(rows) :].any()


@pytest.mark.parametrize("host_batches", [True, False])
@pytest.mark.parametrize("serving", [True, False], ids=["run", "capture"])
def test_budget_inputs_reach_the_forward_at_the_template_shape(
    compile_mock, monkeypatch, host_batches, serving
):
    """Warm-up and serving pad the hook's pixels alike, from host slices or a
    device tensor. Host rows take the chunked upload only with host batches,
    through the runner's staging only while serving (warm-up waits on it)."""
    manager = _make_manager(
        lambda budget: {"pixels": torch.zeros(budget, 2)}, model_cls=_BudgetInputsModel
    )
    manager.takes_host_batches = manager.host_batches = host_batches
    rows = torch.arange(6.0).reshape(3, 2)
    on_host = host_batches or not serving  # the warm-up stand-in is on the host
    manager.model.prepare_encoder_budget_inputs = Mock(
        return_value={"pixels": mm.HostRowSlices((rows,)) if on_host else rows}
    )
    seen = []
    manager._compiled_budget_forward.side_effect = lambda values, *, path: (
        seen.append(values["pixels"]) or torch.ones(4, 3)
    )
    monkeypatch.setattr(mm, "synchronize_tensors", Mock())
    manager.upload = Mock(side_effect=torch.clone)  # The runner's staging.
    rows_to_device = Mock(side_effect=mm.rows_to_device)
    monkeypatch.setattr(mm, "rows_to_device", rows_to_device)
    mm_kwargs = {"images": object()}
    if serving:
        manager._run_budget_graph(mm_kwargs, 4)
    else:
        manager._capture_budget_graph(4)
    (pixels,) = seen
    assert pixels.shape == (4, 2)
    assert torch.equal(pixels[:3], rows)
    assert not pixels[3:].any()
    assert rows_to_device.called is host_batches
    assert manager.upload.called is (serving and host_batches)
    template = manager.budget_templates["default"][4]
    hook_args = (
        (mm_kwargs, template, manager.upload)
        if serving
        else (None, template, manager._upload_blocking)
    )
    manager.model.prepare_encoder_budget_inputs.assert_called_once_with(*hook_args)


def test_warm_up_leaves_the_hooks_host_values_on_the_host(compile_mock, monkeypatch):
    """Without host batches, warm-up uploads only the stand-in pixels, as vLLM
    uploads a served batch's; a host value of the hook reaches its host
    template from the host, as when serving."""
    manager = _make_manager(
        lambda budget: {
            "pixels": torch.zeros(budget, 2, device="meta"),
            "max_seqlen": torch.tensor(0),
        },
        model_cls=_BudgetInputsModel,
    )
    manager.device = torch.device("meta")  # The host cannot read it.
    manager.model.prepare_encoder_budget_inputs = Mock(
        return_value={
            "pixels": mm.HostRowSlices((torch.ones(3, 2),)),
            "max_seqlen": torch.tensor(3),
        }
    )
    seen = []
    manager._compiled_budget_forward.side_effect = lambda values, *, path: (
        seen.append(values) or torch.ones(4, 3)
    )
    monkeypatch.setattr(mm, "synchronize_tensors", Mock())
    manager._capture_budget_graph(4)
    (values,) = seen
    assert values["pixels"].is_meta
    assert values["pixels"].shape == (4, 2)
    assert values["max_seqlen"].item() == 3


def test_oversized_host_batch_chunks_on_the_host(compile_mock):
    """A video past the largest budget is chunked on the host: each chunk's
    budget graph gets its host rows, as a batch's does. An item no chunk fits
    runs eagerly on the batch vLLM would upload."""
    # 4 patches per output token (e.g. spatial_merge_size = 2)
    manager = _make_manager(
        lambda budget: {"pixel_values": torch.zeros(budget * 4, 2, device="meta")},
        budgets=(4, 8),
        model_cls=_BudgetInputsModel,
    )
    manager.device = torch.device("meta")  # The host cannot read it.
    manager.host_batches = True
    model = manager.model

    def grid_rows(mm_kwargs):
        return torch.as_tensor(mm_kwargs["video_grid_thw"]).tolist()

    def get_item_specs(mm_kwargs):
        return [
            EncoderItemSpec(input_size=t * h * w, output_tokens=t * (h // 2) * (w // 2))
            for t, h, w in grid_rows(mm_kwargs)
        ]

    def select_items(mm_kwargs, indices):
        # As the Qwen3-VL patch: host pixels stay host slices.
        pixels, rows = mm_kwargs["pixel_values_videos"], grid_rows(mm_kwargs)
        if isinstance(pixels, mm.HostRowSlices):
            parts = pixels.parts
        else:
            starts = np.cumsum([0] + [t * h * w for t, h, w in rows])
            parts = [pixels[starts[i] : starts[i + 1]] for i in range(len(rows))]
        selected = tuple(parts[i] for i in indices)
        on_host = isinstance(pixels, mm.HostRowSlices) or pixels.is_cpu
        return {
            "pixel_values_videos": (
                mm.HostRowSlices(selected) if on_host else torch.cat(selected)
            ),
            "video_grid_thw": [rows[i] for i in indices],
        }

    def postprocess(
        outputs, indices, per_item_out_tokens, dest, clone, batch_mm_kwargs
    ):
        offset = 0
        for idx in indices:
            n = per_item_out_tokens[idx]
            dest[idx] = outputs["default"][offset : offset + n]
            offset += n

    budget_inputs, eager_inputs = [], []
    model.get_encoder_cudagraph_item_specs.side_effect = get_item_specs
    model.select_encoder_cudagraph_items.side_effect = select_items
    model.postprocess_encoder_output.side_effect = postprocess
    model.prepare_encoder_budget_inputs = Mock(
        side_effect=lambda mm_kwargs, template, upload: (
            budget_inputs.append(mm_kwargs["video_grid_thw"])
            or {"pixel_values": mm_kwargs["pixel_values_videos"]}
        )
    )

    def eager(mm_kwargs, *, path):
        eager_inputs.append(mm_kwargs)
        return mm_kwargs["pixel_values_videos"].reshape(-1, 4, 2).sum(dim=1)

    model.encoder_eager_forward.side_effect = eager
    host_rows = []
    rows_to_device = mm.rows_to_device

    def record_rows(slices, template, upload):
        host_rows.append(slices.joined())
        return rows_to_device(slices, template, upload)

    manager._compiled_budget_forward.side_effect = lambda values, *, path: (
        values["pixel_values"].reshape(-1, 4, 2).sum(dim=1)
    )
    # Video 0 (t=5, h=w=4) has 20 output tokens, above the largest budget (8),
    # so it gets a group of its own; video 1 (t=1) has 4. Video 2 (h=w=8) has
    # 16 per frame, so no chunk of it fits.
    grid = torch.tensor([[5, 4, 4], [1, 4, 4], [2, 8, 8]])
    pixels = torch.arange(224 * 2, dtype=torch.float32).reshape(224, 2)
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(mm, "rows_to_device", record_rows)
        outputs = manager._execute_local(
            {"pixel_values_videos": pixels, "video_grid_thw": grid}
        )

    assert [output.shape for output in outputs] == [(20, 2), (4, 2), (32, 2)]
    # Video 1 replays once; video 0 in chunks of 2, 2 and 1 temporal patches,
    # each from its own host rows.
    assert budget_inputs == [[[1, 4, 4]], [[2, 4, 4]], [[2, 4, 4]], [[1, 4, 4]]]
    torch.testing.assert_close(
        torch.cat(host_rows), torch.cat([pixels[80:96], pixels[:80]])
    )
    # Video 2 runs eagerly a frame at a time, on the device.
    assert [kwargs["video_grid_thw"] for kwargs in eager_inputs] == [[[1, 8, 8]]] * 2
    assert all(kwargs["pixel_values_videos"].is_meta for kwargs in eager_inputs)


# Whether the manager takes host batches, the runner has the manager, and the
# step has a modality the manager does not encode.
@pytest.mark.parametrize(
    ("takes", "has_manager", "mixed"),
    [
        (True, True, False),
        (True, True, True),
        (False, True, False),
        (True, False, False),
    ],
    ids=["host", "mixed", "not_taken", "eager"],
)
def test_host_batches_only_for_steps_the_manager_encodes(
    compile_mock, monkeypatch, takes, has_manager, mixed
):
    """The runner's encoder step hands a manager that takes host batches the
    step's batches on the host. A step with a modality it does not encode, a
    manager that does not take them, and an eager runner upload as before."""
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    manager = _make_manager(lambda budget: {"pixels": torch.zeros(budget, 2)})
    manager.takes_host_batches = takes
    host = takes and has_manager and not mixed
    upstream = Mock()
    monkeypatch.setattr(mm.gpu_model_runner, "group_and_batch_mm_kwargs", upstream)
    item = {
        "pixel_values": SimpleNamespace(field=SimpleNamespace(keep_on_cpu=False)),
        "image_grid_thw": SimpleNamespace(field=SimpleNamespace(keep_on_cpu=True)),
    }
    items = [("image", item), *([("audio", {})] if mixed else [])]

    def vllm_encoder_step(runner, scheduler_output):
        mm.gpu_model_runner.group_and_batch_mm_kwargs(
            items, device="tpu", pin_memory=True
        )
        assert manager.host_batches is host

    vllm_runner = TPUModelRunner.__bases__[0]
    monkeypatch.setattr(vllm_runner, "_execute_mm_encoder", vllm_encoder_step)
    runner = object.__new__(TPUModelRunner)
    runner.encoder_cudagraph_manager = manager if has_manager else None
    runner.model = Mock()
    runner.model_config = SimpleNamespace(multimodal_config=None)
    TPUModelRunner._execute_mm_encoder(runner, None)
    assert mm.gpu_model_runner.group_and_batch_mm_kwargs is upstream
    assert not manager.host_batches
    if host:
        upstream.assert_called_once_with(items)
        assert manager.keep_on_cpu == {"image_grid_thw"}
    else:
        upstream.assert_called_once_with(items, device="tpu", pin_memory=True)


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
    assert manager.output_rows == {4: 4}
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


@pytest.mark.parametrize("host_batches", [False, True])
@pytest.mark.parametrize("allow_eager_fallback", [True, False])
def test_replay_failure_uses_original_inputs_for_eager_fallback(
    manager, allow_eager_fallback, host_batches
):
    mm_kwargs = {"images": object()}
    if host_batches:  # The eager forward takes the batch vLLM would upload.
        manager.device = torch.device("meta")
        manager.host_batches, manager.keep_on_cpu = True, {"image_grid_thw"}
        grid = torch.tensor([[1, 2, 2]])
        parts = (torch.ones(1, 2), torch.ones(3, 2))
        mm_kwargs = {"pixel_values": mm.HostRowSlices(parts), "image_grid_thw": grid}
    manager.model.prepare_encoder_cudagraph_replay_buffers.return_value = (
        SimpleNamespace(values={"pixels": torch.ones(2, 2)})
    )
    manager._compiled_budget_forward.side_effect = RuntimeError("execute")
    output = torch.ones(2, 3)

    def eager(values, *, path):
        if host_batches:
            assert values["pixel_values"].is_meta
            assert values["pixel_values"].shape == (4, 2)
            assert values["image_grid_thw"] is grid
        else:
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
    stage_h2d_upload = Mock()
    monkeypatch.setattr(tpu_runner, "stage_h2d_upload", stage_h2d_upload)
    # The row handles' warm-up reads the output sizes the vision warm-up sets.
    order = []
    monkeypatch.setattr(
        tpu_runner.mm_encoder_rows, "precompile", lambda r: order.append(("rows", r))
    )
    if replay:
        encoder_mgr.precompile_vision_encoder.side_effect = lambda **_: order.append(
            ("vision", None)
        )
    tpu_runner.TPUModelRunner.capture_model(runner)
    assert order == ([("vision", None), ("rows", runner)] if replay else [])
    if replay:
        # The hook's uploads take the runner's input staging.
        host = torch.ones(2)
        assert encoder_mgr.upload(host) is stage_h2d_upload.return_value
        stage_h2d_upload.assert_called_once_with(runner, host)
        runner._maybe_enable_host_batches.assert_called_once_with(encoder_mgr)
        encoder_mgr.precompile_vision_encoder.assert_called_once_with(
            max_step_tokens=expected
        )
    assert isinstance(runner.model, mm.SupportsAudioEncoderWarmup) == audio_warmup
    if audio_warmup:
        runner.model.precompile_audio_encoder.assert_called_once_with(
            max_step_tokens=expected
        )


_PATH = SimpleNamespace(min_token_budget=None, allow_zero_tokens=False)


def _gate_runner(manager, **config):
    """A runner whose encoder gates read `config` over a plain single-host one."""
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    runner = object.__new__(TPUModelRunner)
    runner.__dict__.update(
        {
            "speculative_config": None,
            "_pp_is_first": True,
            "_dp_lockstep_enabled": lambda: False,
            "is_multimodal_pruning_enabled": False,
            "requires_sequential_video_encoding": False,
            "lora_config": None,
            "mm_budget": SimpleNamespace(encoder_cache_size=64),
            "vllm_config": manager.vllm_config,
            "model": manager.model,
            "dtype": torch.float32,
            **config,
        }
    )
    return runner


@pytest.mark.parametrize(
    ("model_cls", "runner_config", "manager_kwargs", "host_batches"),
    [
        (_BudgetInputsModel, {}, {}, True),
        (Mock, {}, {}, False),
        (_BudgetInputsModel, {}, {"use_dp": True}, False),
        (_BudgetInputsModel, {}, {"use_dp": None}, False),
        (_BudgetInputsModel, {}, {"paths": dict.fromkeys("ab", _PATH)}, False),
        (_BudgetInputsModel, {"_dp_lockstep_enabled": lambda: True}, {}, False),
        (_BudgetInputsModel, {"is_multimodal_pruning_enabled": True}, {}, False),
        (_BudgetInputsModel, {"requires_sequential_video_encoding": True}, {}, False),
        (_BudgetInputsModel, {"lora_config": object()}, {}, False),
        (_BudgetInputsModel, {"mm_budget": None}, {}, False),
    ],
)
def test_host_batches_only_where_batches_run_in_budget_graphs(
    compile_mock, model_cls, runner_config, manager_kwargs, host_batches
):
    """Host batches reach only configs that encode through the budget graphs."""
    manager = _make_manager(
        lambda budget: {"pixels": torch.zeros(budget, 2)},
        model_cls=model_cls,
        **manager_kwargs,
    )
    _gate_runner(manager, **runner_config)._maybe_enable_host_batches(manager)
    assert manager.use_dp is (
        manager.vllm_config.parallel_config.tensor_parallel_size > 1
    )
    assert manager.takes_host_batches is host_batches


class _DefaultPostprocessModel(Mock):
    """A model with vLLM's default post-processing."""

    postprocess_encoder_output = SupportsEncoderCudaGraph.postprocess_encoder_output


class _BudgetOutputsModel(_DefaultPostprocessModel):
    """A model whose every encoder output comes from the budget graphs."""

    prepare_encoder_budget_inputs = Mock()


class _PostprocessingModel(_BudgetOutputsModel):
    def postprocess_encoder_output(self, *args, **kwargs):
        pass


@pytest.mark.parametrize(
    ("model_cls", "runner_config", "manager_kwargs", "row_handles"),
    [
        (_BudgetOutputsModel, {}, {}, True),
        (_DefaultPostprocessModel, {}, {}, False),
        (
            _BudgetOutputsModel,
            {"speculative_config": SimpleNamespace(method="ngram")},
            {},
            True,
        ),
        (_PostprocessingModel, {}, {}, False),
        (_BudgetOutputsModel, {"ec_transfer": True}, {}, False),
        (
            _BudgetOutputsModel,
            {"speculative_config": SimpleNamespace(method="eagle3")},
            {},
            True,
        ),
        (
            _BudgetOutputsModel,
            {"speculative_config": SimpleNamespace(method="dflash")},
            {},
            False,
        ),
        (_BudgetOutputsModel, {}, {"use_dp": True}, False),
        (_BudgetOutputsModel, {"lora_config": object()}, {}, False),
        (_BudgetOutputsModel, {"cudagraph_mm_encoder": False}, {}, False),
        (_BudgetOutputsModel, {"enforce_eager": True}, {}, False),
        (_BudgetOutputsModel, {"_pp_is_first": False}, {}, False),
    ],
)
def test_row_handles_only_where_outputs_need_no_tensors(
    compile_mock, monkeypatch, model_cls, runner_config, manager_kwargs, row_handles
):
    """Row handles reach only models whose every encoder output comes from the
    budget graphs, in configs whose output consumers take them as tensors do;
    profiling reserves their HBM."""
    config = dict(runner_config)
    replay = config.pop("cudagraph_mm_encoder", True)
    eager = config.pop("enforce_eager", False)
    monkeypatch.setattr(mm, "supports_encoder_cudagraph", lambda _: True)
    has_ec_transfer = config.pop("ec_transfer", False)
    monkeypatch.setattr(ec_transfer, "has_ec_transfer", lambda: has_ec_transfer)
    manager = _make_manager(
        lambda budget: {"pixels": torch.zeros(budget, 2)},
        model_cls=model_cls,
        **manager_kwargs,
    )
    manager.model.get_encoder_cudagraph_config.return_value.out_hidden_size = 3
    manager.vllm_config.compilation_config.cudagraph_mm_encoder = replay
    model_config = manager.vllm_config.model_config
    model_config.enforce_eager = eager
    model_config.get_multimodal_config = lambda: SimpleNamespace(
        get_limit_per_prompt=lambda _: 1
    )
    runner = _gate_runner(manager, **config)
    reserve = mm_encoder_rows.hbm_reserve_bytes(runner)
    runner._maybe_enable_host_batches(manager)
    assert manager.row_handles is row_handles
    assert reserve == (64 * 3 * 4 if row_handles else 0)


@pytest.mark.parametrize(
    "dp_size, expert_parallel",
    [(1, False), (2, False), (1, True), (2, True)],
    ids=["no_dp", "dp_no_ep", "ep_no_dp", "dp_ep"],
)
@pytest.mark.parametrize("image_limit", [1, 0], ids=["image", "no_image"])
@pytest.mark.parametrize(
    ("capture_axes", "non_row_widths"),
    [
        ((), False),
        (((1, 2),), False),
        ((((1, 2), (2, 2)),), True),
        (((0, 1),), True),
        (((True, 2),), True),
    ],
    ids=["no_axes", "row_widths", "patch_grids", "mixed_non_positive", "bool_axis"],
)
@pytest.mark.parametrize(
    "enabled, supported", [(False, True), (True, False), (True, True)]
)
def test_factory_requires_enabled_and_supported(
    monkeypatch,
    enabled,
    supported,
    capture_axes,
    non_row_widths,
    image_limit,
    dp_size,
    expert_parallel,
):
    """A manager is built only for an enabled, supported model with one of its
    replayed modalities enabled; capture-axes models replay only when every key
    is a positive non-bool row-width integer (patch grids, mixed non-positive
    ints, and bools stay eager), and are skipped under lockstep attention DP,
    which needs both DP and EP."""
    limits = {"image": image_limit, "video": 0}
    mm_config = SimpleNamespace(get_limit_per_prompt=lambda m: limits[m])
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mm_encoder=enabled),
        model_config=SimpleNamespace(
            enforce_eager=False, get_multimodal_config=lambda: mm_config
        ),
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
    monkeypatch.setattr(mm, "logger", Mock())
    result = mm.maybe_create_mm_encoder_manager(config, device, model)
    eligible = enabled and supported and image_limit
    if eligible and not non_row_widths and not (capture_axes and dp_lockstep):
        assert result is constructor.return_value
        constructor.assert_called_once_with(config, device, model)
    else:
        assert result is None
        constructor.assert_not_called()
    if not enabled:
        supports.assert_not_called()
    if eligible and capture_axes and not non_row_widths and dp_lockstep:
        mm.logger.warning.assert_called_once()
        message, reason = mm.logger.warning.call_args.args
        assert "image and video requests fail" in message
        assert "capture axes" in reason
    else:
        mm.logger.warning.assert_not_called()
    if eligible and non_row_widths:
        mm.logger.info.assert_called_once()
        assert "tokens per row" in mm.logger.info.call_args.args[1]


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


def test_row_handles_stay_at_warmed_sizes_whatever_the_cache_holds(
    coordinated_manager,
):
    """However many items stay cached, each in-budget item is a row handle into
    an output of the smallest warmed size that holds it (its batch output, else
    a copy, also of an eager fallback's output), so no step merges through a
    layout-shaped program; post-processing is restored."""
    manager = coordinated_manager
    manager.row_handles, manager.output_rows = True, {4: 4, 8: 8}
    postprocess = manager.model.postprocess_encoder_output
    batch = torch.arange(16.0).reshape(8, 2)
    # Budget outputs, the last an eager fallback's unpadded 5 rows.
    manager._run_budget_graph = Mock(side_effect=[batch[:4], *[batch] * 2, batch[:5]])
    # Image, multi-image, video, then several together (one item above the
    # largest budget); each in-budget item's (output size, first batch row).
    for tokens, want in [
        ([3], [(4, 0)]),
        ([3, 2], [(4, 0), (4, 3)]),
        ([7], [(8, 0)]),
        ([3, 9, 2], [(4, 0), (4, 3)]),
    ]:
        items = manager._execute_local({"tokens": tokens})
        handles = [item for item in items if len(item) <= 8]
        for item, (size, start) in zip(handles, want, strict=True):
            assert item.source.shape[0] == size
            rows = batch[start : start + len(item)]
            assert torch.equal(item.tensor(manager.upload), rows)
    assert torch.equal(items[1], torch.full((9, 2), 9.0))  # The model's tensor.
    assert "postprocess_encoder_output" not in vars(manager.model)
    assert manager.model.postprocess_encoder_output is postprocess


@pytest.mark.parametrize(
    ("output_rows", "count", "size"),
    [
        ({4: 4, 8: 8}, 3, 4),  # the smallest warmed output that holds it
        ({4: 4, 8: 8}, 1, 1),  # under half the smallest (a lowered min_pixels)
        ({4: 4, 16: 16}, 5, 5),  # between custom budgets more than double apart
    ],
)
def test_row_handles_hold_at_most_twice_their_rows(
    coordinated_manager, output_rows, count, size
):
    """The output a cached row handle keeps in HBM is at most twice its rows,
    the bound `hbm_reserve_bytes` reserves for: an item without a warmed size
    that close is copied at its own size."""
    manager = coordinated_manager
    manager.output_rows = output_rows
    batch = torch.arange(16.0).reshape(8, 2)
    rows = torch.arange(2, 2 + count).numpy()
    item = manager.own_rows(mm_encoder_rows.EncoderRows(batch, rows))
    assert item.source.shape[0] == size
    assert torch.equal(item.tensor(manager.upload), batch[2 : 2 + count])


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
    axis key, and gathers each image's tokens from the pooled rows. It
    declares video too, as Gemma 4 does: `max_frames` decides whether video
    is enabled."""

    modalities = ("image", "video")

    def __init__(self, capture_axes):
        self.capture_axes = capture_axes
        self.captures = []
        self.encoder_eager_forward = Mock()

    def get_encoder_cudagraph_config(self):
        def pad_pixels(dst, src):
            dst.zero_()
            dst[: src.shape[0], : src.shape[1]].copy_(src)

        return EncoderCudaGraphConfig(
            modalities=list(self.modalities),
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
    capture_axes=((2, 4),),
    budgets=(2, 4, 8, 16),
    max_items=2,
    max_frames=0,
    tp=1,
    model_cls=_RowWidthEncoder,
):
    model = model_cls(capture_axes)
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


class _BudgetInputsRowWidthEncoder(_RowWidthEncoder):
    """A `_RowWidthEncoder` with the budget-inputs hook, which records the
    pixel shape of each template it gets."""

    def __init__(self, capture_axes):
        super().__init__(capture_axes)
        self.template_shapes = []

    def prepare_encoder_budget_inputs(self, mm_kwargs, template, upload):
        self.template_shapes.append(tuple(template["pixel_values"].shape))
        if mm_kwargs is None:
            return {}
        return self.prepare_encoder_cudagraph_replay_buffers(
            mm_kwargs, 0, 0, "default"
        ).values


def test_capture_axes_budget_inputs_get_the_template_of_the_batch_key(
    compile_counter,
):
    """The budget-inputs hook gets the template of the batch's key at warm-up
    and while serving, so budget 4 of 2-token rows (2 rows) and of 4-token
    rows (1 row) keep apart, as do their output rows."""
    manager = _make_axis_manager(model_cls=_BudgetInputsRowWidthEncoder)
    assert manager.budget_inputs is manager.model
    manager.precompile_vision_encoder()
    assert manager.model.template_shapes == [(1, 4), (2, 4), (1, 8), (2, 8)]
    assert manager.output_rows == {
        (2, (2,)): 2,
        (4, (2,)): 4,
        (4, (4,)): 4,
        (8, (4,)): 8,
    }
    wide, narrow, other = torch.arange(8.0), torch.arange(4.0) + 10, torch.arange(4.0)
    for images, shape in (([narrow, other], (2, 4)), ([wide], (1, 8))):
        outputs = manager.execute({"pixel_values": images})
        for image, output in zip(images, outputs, strict=True):
            torch.testing.assert_close(output, _encode(image))
        assert manager.model.template_shapes[-1] == shape
    assert compile_counter.frame_count == 4
    assert manager.budget_templates == {"default": {}}


class _FrameEncoder(_RowWidthEncoder):
    """Videos as Gemma 4 encodes them: each video's frames are rows of its
    width, so a batch's rows are its frames, which neither items nor tokens
    bound to encoder_cudagraph_max_frames_per_batch."""

    def get_encoder_cudagraph_item_specs(self, mm_kwargs):
        return [
            EncoderItemSpec(input_size=v.numel(), output_tokens=v.numel() // _POOL)
            for v in mm_kwargs["pixel_values"]
        ]

    def select_encoder_cudagraph_items(self, mm_kwargs, indices):
        videos = [mm_kwargs["pixel_values"][i] for i in indices]
        row_tokens = max((v.shape[1] for v in videos), default=0) // _POOL
        return {
            "pixel_values": videos,
            ENCODER_CUDAGRAPH_AXIS_KEYS_KWARG: (row_tokens,),
        }

    def prepare_encoder_cudagraph_replay_buffers(
        self, mm_kwargs, max_batch_size, max_frames, path
    ):
        frames = torch.cat(list(mm_kwargs["pixel_values"]))
        return EncoderCudaGraphReplayBuffers(
            values={
                "pixel_values": frames,
                "gather_indices": torch.arange(frames.numel() // _POOL),
            }
        )


def test_capture_axes_template_holds_more_frames_than_max_frames_per_batch(
    compile_counter, monkeypatch
):
    """Two 4-frame videos of 2-token frames fill budget 16 with 8 frame rows,
    though at most 2 frames a batch are configured: the template holds every
    frame row a batch within the budget can bring, and warm-up compiled its
    graph."""
    manager = _make_axis_manager(max_frames=2, model_cls=_FrameEncoder)
    assert manager.max_frames_per_batch == 2
    monkeypatch.setattr(mm, "logger", Mock())
    manager.precompile_vision_encoder()
    warmed = compile_counter.frame_count
    videos = [torch.arange(16.0).reshape(4, 4), torch.arange(16.0).reshape(4, 4) + 1]
    outputs = manager.execute({"pixel_values": videos})
    for video, output in zip(videos, outputs, strict=True):
        torch.testing.assert_close(output, _encode(video))
    template = manager.axis_templates["default", (2,)][16]
    assert tuple(template["pixel_values"].shape) == (8, 4)
    assert compile_counter.frame_count == warmed
    mm.logger.warning.assert_not_called()
    manager.model.encoder_eager_forward.assert_not_called()


def test_capture_axes_template_holds_video_frames_when_row_width_below_min_budget(
    compile_counter, monkeypatch
):
    """A row-width key below the smallest configured budget (e.g. Gemma 4's
    70 with budgets starting at 128) still sizes video templates to fit up to
    budget // key frames, so multi-video batches do not overflow."""
    manager = _make_axis_manager(
        capture_axes=((70,),),
        budgets=(128, 2048),
        max_items=8,
        max_frames=8,
        model_cls=_FrameEncoder,
    )
    monkeypatch.setattr(mm, "logger", Mock())
    manager.precompile_vision_encoder()
    warmed = compile_counter.frame_count
    videos = [
        torch.arange(8 * 140, dtype=torch.float32).reshape(8, 140),
        torch.arange(8 * 140, dtype=torch.float32).reshape(8, 140) + 1,
    ]
    outputs = manager.execute({"pixel_values": videos})
    for video, output in zip(videos, outputs, strict=True):
        torch.testing.assert_close(output, _encode(video))
    template = manager.axis_templates["default", (70,)][2048]
    assert tuple(template["pixel_values"].shape) == (29, 140)
    assert compile_counter.frame_count == warmed
    mm.logger.warning.assert_not_called()
    manager.model.encoder_eager_forward.assert_not_called()


class _ImageRowWidthEncoder(_RowWidthEncoder):
    """The image-only `_RowWidthEncoder`."""

    modalities = ("image",)


def test_capture_axes_warm_up_plan_without_video_keeps_the_row_cap(compile_mock):
    """A model without video has a positive max_frames_per_batch too (vLLM
    allows 999 items of a modality the limits leave out), but its batches
    have at most max_batch_size rows, so its plan keeps that cap."""
    manager = _make_axis_manager(max_frames=4, model_cls=_ImageRowWidthEncoder)
    assert manager.max_frames_per_batch == 4
    assert manager._axis_warmup_plan() == [
        ("default", 2, (2,)),
        ("default", 4, (2,)),
        ("default", 4, (4,)),
        ("default", 8, (4,)),
    ]


@pytest.mark.parametrize(
    ("model_cls", "max_frames", "rows"),
    [
        (_RowWidthEncoder, 0, 3),  # video disabled
        (_ImageRowWidthEncoder, 2, 3),  # no video modality, positive frames
        (_RowWidthEncoder, 2, 4),  # video: every frame row budget 16 fits
    ],
    ids=["video_disabled", "image_only_model", "video"],
)
def test_capture_axes_image_templates_keep_max_batch_size_rows(
    compile_counter, model_cls, max_frames, rows
):
    """Without video, an image batch has at most max_batch_size rows, so its
    template keeps that many though the budget fits more: three 4-token
    images fill budget 16 in 3 rows of 4. With video, the template holds
    every frame row the budget fits."""
    manager = _make_axis_manager(
        budgets=(4, 8, 16), max_items=3, max_frames=max_frames, model_cls=model_cls
    )
    images = [torch.arange(8.0), torch.arange(8.0) + 1, torch.arange(8.0) + 2]
    outputs = manager.execute({"pixel_values": images})
    for image, output in zip(images, outputs, strict=True):
        torch.testing.assert_close(output, _encode(image))
    template = manager.axis_templates["default", (4,)][16]
    assert tuple(template["pixel_values"].shape) == (rows, 8)


def test_capture_axes_template_frames_only_for_row_keys(compile_mock, monkeypatch):
    """With video, any positive non-bool single integer key (including one
    below the smallest budget, so user budgets never shrink a video template)
    gets max_frames_per_batch set to the rows its budget fits; other keys
    (MiniCPM-V's patch grids, bool keys, non-positive ints) keep
    max_frames_per_batch."""
    manager = _make_axis_manager(max_frames=2)
    frames = []

    def capture(budget, max_batch_size, max_frames, *args, **kwargs):
        frames.append(max_frames)
        return EncoderCudaGraphCaptureInputs(values={})

    monkeypatch.setattr(
        manager.model, "prepare_encoder_cudagraph_capture_inputs", capture
    )
    manager._budget_template(16, "default", (2,))
    manager._budget_template(16, "default", (1,))
    manager._budget_template(16, "default", ((1, 2),))
    manager._budget_template(16, "default", (True,))
    manager._budget_template(16, "default", (0,))
    assert frames == [8, 16, 2, 2, 2]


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
    assert mm.logger.warning.call_args.args[1:] == (
        16,
        "default",
        (8,),
        "warm-up skipped it",
    )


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
        # With video, frames are bounded only by the budget: a row-width key
        # warms every budget one row fits.
        (((2, 4),), (2, 4, 8, 16), 2, 4, {(2,): [2, 4, 8, 16], (4,): [4, 8, 16]}),
        # Gemma 4 with video and 4096-token budgets: 18 of 21.
        (
            ((70, 140, 280),),
            (70, 140, 280, 560, 1120, 2240, 4096),
            8,
            8,
            {
                (70,): [70, 140, 280, 560, 1120, 2240, 4096],
                (140,): [140, 280, 560, 1120, 2240, 4096],
                (280,): [280, 560, 1120, 2240, 4096],
            },
        ),
        # User budgets starting above a row width still prune unreachable graphs.
        (((70,),), (128, 256, 512, 2048), 2, 0, {(70,): [128, 256]}),
        # Other keys passed directly (patch grids, several axes, bool, <= 0):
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
            ((-1, 0),),
            (64, 128, 256),
            8,
            0,
            {(-1,): [64, 128, 256], (0,): [64, 128, 256]},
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
    later serving call does not think it was warmed up: it retries the graph,
    with a warning that its warm-up failed."""
    manager = _make_axis_manager()
    manager._compiled_budget_forward.side_effect = RuntimeError("boom")
    monkeypatch.setattr(mm, "logger", Mock())
    manager._capture_budget_graph(4, path="default", axis_keys=(2,))
    assert 4 not in manager.axis_templates.get(("default", (2,)), {})
    assert manager.budget_templates == {"default": {}}
    mm.logger.warning.assert_called_once()
    assert mm.logger.warning.call_args.args[1:4] == (4, "default", (2,))
    assert manager._failed_axis_warmups == {("default", 4, (2,))}

    manager._compiled_budget_forward.side_effect = None
    out = manager._run_budget_graph(
        {"pixel_values": [torch.ones(4)]}, 4, axis_keys=(2,)
    )
    assert out is manager._compiled_budget_forward.return_value
    assert mm.logger.warning.call_count == 2
    assert mm.logger.warning.call_args.args[1:] == (
        4,
        "default",
        (2,),
        "its warm-up failed, retrying",
    )
    assert 4 in manager.axis_templates["default", (2,)]
    assert manager._failed_axis_warmups == set()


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
    assert manager._failed_axis_warmups == {("default", 4, (2,))}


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
    # Serving reuses the kept template without a rebuild, so nothing to name.
    assert manager._failed_axis_warmups == set()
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
