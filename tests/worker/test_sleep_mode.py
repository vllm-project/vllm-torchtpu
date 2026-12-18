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
"""Unit tests for TPU sleep-mode recording and storage release helpers."""

from __future__ import annotations

import weakref
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_torchtpu import utils
from vllm_torchtpu.layers.adapter import fused_moe_ep
from vllm_torchtpu.worker.sleep_mode import (
    record_sleep_state,
    release_sleep_state,
)
from vllm_torchtpu.worker.tpu_worker import TPUWorker


class _ToyModel(nn.Module):
    def __init__(self, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.proj = nn.Linear(4, 3, bias=False, device=device)
        self.norm = nn.Parameter(torch.arange(3, dtype=torch.float32, device=device))
        self.register_buffer(
            "cos_sin", torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)
        )


def test_offload_and_release_weights_buffers_and_kv() -> None:
    model = _ToyModel()
    draft = _ToyModel()
    expected = {
        id(model.proj.weight): model.proj.weight.detach().clone(),
        id(model.norm): model.norm.detach().clone(),
        id(model.cos_sin): model.cos_sin.detach().clone(),
        id(draft.proj.weight): draft.proj.weight.detach().clone(),
        id(draft.norm): draft.norm.detach().clone(),
        id(draft.cos_sin): draft.cos_sin.detach().clone(),
    }
    kv = torch.ones((2, 4), dtype=torch.bfloat16)

    state = record_sleep_state(model, draft, [kv], device_type="cpu")
    assert len(state.weights) == 6
    assert len(state.kv_caches) == 1
    assert state.kv_caches[0].shape == (2, 4)

    release_sleep_state(state)

    for rec in state.weights:
        assert len(rec.views) == 1
        tensor = rec.views[0].tensor
        assert tensor.numel() == 0
        assert tensor.dtype == expected[id(tensor)].dtype
        assert tensor.device.type == "cpu"
        assert rec.host_backup is not None
        assert rec.host_backup.device.type == "cpu"
        assert torch.equal(rec.host_backup, expected[id(tensor)])
    assert kv.numel() == 0
    assert kv.dtype == torch.bfloat16


def test_discardable_drops_only_matched_params_and_keeps_buffers() -> None:
    model = _ToyModel()
    expected_norm = model.norm.detach().clone()
    expected_buf = model.cos_sin.detach().clone()
    discardable = {model.proj.weight.untyped_storage().data_ptr()}

    state = record_sleep_state(
        model, None, [], discardable=discardable, device_type="cpu"
    )
    total_bytes, backup_bytes = state.weight_bytes()
    assert total_bytes == (12 + 3 + 6) * 4
    assert backup_bytes == (3 + 6) * 4

    release_sleep_state(state)

    by_id = {id(rec.views[0].tensor): rec for rec in state.weights}
    assert by_id[id(model.proj.weight)].host_backup is None
    assert model.proj.weight.numel() == 0
    assert by_id[id(model.norm)].host_backup is not None
    assert torch.equal(by_id[id(model.norm)].host_backup, expected_norm)
    assert by_id[id(model.cos_sin)].host_backup is not None
    assert torch.equal(by_id[id(model.cos_sin)].host_backup, expected_buf)


def test_release_preserves_inference_flag_in_both_directions() -> None:
    model = nn.Module()
    normal_param = nn.Parameter(torch.ones(4), requires_grad=False)
    with torch.inference_mode():
        inference_param = nn.Parameter(torch.ones(4), requires_grad=False)
    model.register_parameter("normal", normal_param)
    model.register_parameter("infer", inference_param)

    state = record_sleep_state(model, None, [], device_type="cpu")
    # Call release inside inference_mode(True): normal_param must stay False.
    with torch.inference_mode():
        release_sleep_state(state)
    assert not normal_param.is_inference()
    assert inference_param.is_inference()
    assert normal_param.numel() == 0
    assert inference_param.numel() == 0

    # Inverse: release outside inference_mode: inference_param must stay True.
    with torch.inference_mode():
        inference_param2 = nn.Parameter(torch.ones(4), requires_grad=False)
    model2 = nn.Module()
    model2.register_parameter("infer2", inference_param2)
    state2 = record_sleep_state(model2, None, [], device_type="cpu")
    release_sleep_state(state2)
    assert inference_param2.is_inference()
    assert inference_param2.numel() == 0


def test_non_contiguous_backup_survives_release() -> None:
    base = torch.arange(12.0).reshape(3, 4)
    view = base[:, ::2]
    assert not view.is_contiguous()
    expected = view.clone()

    model = nn.Module()
    model.register_parameter("w", nn.Parameter(view, requires_grad=False))
    state = record_sleep_state(model, None, [], device_type="cpu")
    release_sleep_state(state)

    assert model.w.numel() == 0
    assert state.weights[0].host_backup is not None
    assert torch.equal(state.weights[0].host_backup, expected)


def test_shared_storage_wrappers_group_into_one_weight_record() -> None:
    shared_buf = torch.arange(12.0).reshape(3, 4)
    expected = shared_buf.clone()
    target = nn.Module()
    draft = nn.Module()
    target.register_parameter("lm_head", nn.Parameter(shared_buf, requires_grad=False))
    draft.register_parameter("head0", nn.Parameter(shared_buf, requires_grad=False))
    draft.register_parameter("head1", nn.Parameter(shared_buf, requires_grad=False))

    state = record_sleep_state(target, draft, [], device_type="cpu")
    assert len(state.weights) == 1
    rec = state.weights[0]
    assert [id(v.tensor) for v in rec.views] == [
        id(target.lm_head),
        id(draft.head0),
        id(draft.head1),
    ]
    assert [v.shape for v in rec.views] == [(3, 4), (3, 4), (3, 4)]
    assert rec.host_backup is not None
    assert torch.equal(rec.host_backup, expected)

    release_sleep_state(state)
    assert target.lm_head.numel() == 0
    assert draft.head0.numel() == 0
    assert draft.head1.numel() == 0

    # Two wrappers over the same non-contiguous view also group into one record.
    strided_view = torch.arange(12.0).reshape(3, 4)[:, ::2]
    assert not strided_view.is_contiguous()
    strided_mod = nn.Module()
    strided_mod.register_parameter(
        "v0", nn.Parameter(strided_view, requires_grad=False)
    )
    strided_mod.register_parameter(
        "v1", nn.Parameter(strided_view, requires_grad=False)
    )
    strided_state = record_sleep_state(strided_mod, None, [], device_type="cpu")
    assert len(strided_state.weights) == 1
    assert [id(v.tensor) for v in strided_state.weights[0].views] == [
        id(strided_mod.v0),
        id(strided_mod.v1),
    ]


def test_fused_moe_ep_scale_buffers_group_with_buffer_lead() -> None:
    # Build the exact 3-D base buffer + 4-D parameter alias via the real layer helper.
    layer = nn.Module()
    w13_ref = torch.arange(24.0).reshape(2, 3, 1, 4)
    w2_ref = torch.arange(16.0).reshape(2, 2, 1, 4)
    layer.register_parameter(
        "w13_weight_scale", nn.Parameter(w13_ref.clone(), requires_grad=False)
    )
    layer.register_parameter(
        "w2_weight_scale", nn.Parameter(w2_ref.clone(), requires_grad=False)
    )
    fused_moe_ep.register_fused_scale_buffers(layer)
    _assert_shared_storage(layer._tpu_fused_w13_scale, layer.w13_weight_scale)
    _assert_shared_storage(layer._tpu_fused_w2_scale, layer.w2_weight_scale)

    discardable = {
        layer.w13_weight_scale.untyped_storage().data_ptr(),
        layer.w2_weight_scale.untyped_storage().data_ptr(),
    }
    state = record_sleep_state(
        layer, None, [], discardable=discardable, device_type="cpu"
    )
    assert len(state.weights) == 2
    assert state.weight_bytes() == ((24 + 16) * 4, (24 + 16) * 4)

    by_lead = {id(rec.views[0].tensor): rec for rec in state.weights}
    for param_name, buf_name, ref in (
        ("w13_weight_scale", "_tpu_fused_w13_scale", w13_ref),
        ("w2_weight_scale", "_tpu_fused_w2_scale", w2_ref),
    ):
        param = getattr(layer, param_name)
        buf = getattr(layer, buf_name)
        rec = by_lead[id(buf)]
        # Buffer is views[0] so wake-up restores the 3-D base buffer layout.
        assert [id(v.tensor) for v in rec.views] == [id(buf), id(param)]
        assert [v.shape for v in rec.views] == [
            tuple(ref.squeeze(2).shape),
            tuple(ref.shape),
        ]
        assert rec.shape == tuple(ref.squeeze(2).shape)
        assert rec.host_backup is not None
        assert torch.equal(rec.host_backup, ref.squeeze(2))

    release_sleep_state(state)
    assert layer._tpu_fused_w13_scale.numel() == 0
    assert layer.w13_weight_scale.numel() == 0
    assert layer._tpu_fused_w2_scale.numel() == 0
    assert layer.w2_weight_scale.numel() == 0


def test_multi_region_or_strided_storage_views_raise_not_implemented() -> None:
    base = torch.arange(8.0)
    slices_model = nn.Module()
    slices_model.register_parameter(
        "first", nn.Parameter(base[:4], requires_grad=False)
    )
    slices_model.register_parameter(
        "second", nn.Parameter(base[4:], requires_grad=False)
    )
    with pytest.raises(NotImplementedError, match=r"offset=0.*offset=4"):
        record_sleep_state(slices_model, None, [], device_type="cpu")

    mat = torch.arange(6.0).reshape(2, 3)
    transpose_model = nn.Module()
    transpose_model.register_parameter("orig", nn.Parameter(mat, requires_grad=False))
    transpose_model.register_parameter(
        "transposed", nn.Parameter(mat.t(), requires_grad=False)
    )
    with pytest.raises(NotImplementedError, match=r"shape=\(2, 3\).*shape=\(3, 2\)"):
        record_sleep_state(transpose_model, None, [], device_type="cpu")

    raw_i32 = torch.arange(4, dtype=torch.int32)
    dtype_model = nn.Module()
    dtype_model.register_parameter("as_i32", nn.Parameter(raw_i32, requires_grad=False))
    dtype_model.register_parameter(
        "as_f32", nn.Parameter(raw_i32.view(torch.float32), requires_grad=False)
    )
    with pytest.raises(NotImplementedError, match=r"torch\.int32.*torch\.float32"):
        record_sleep_state(dtype_model, None, [], device_type="cpu")


def test_buffer_aliasing_discardable_param_is_not_discarded() -> None:
    buf = torch.arange(4.0)
    expected = buf.clone()
    model = nn.Module()
    model.register_parameter("w", nn.Parameter(buf, requires_grad=False))
    model.register_buffer("alias_buf", buf)
    discardable = {buf.untyped_storage().data_ptr()}

    state = record_sleep_state(
        model, None, [], discardable=discardable, device_type="cpu"
    )
    assert len(state.weights) == 1
    assert state.weights[0].host_backup is not None
    assert torch.equal(state.weights[0].host_backup, expected)


def test_skips_empty_meta_and_other_device_tensors() -> None:
    model = nn.Module()
    model.register_parameter("empty_p", nn.Parameter(torch.empty(0)))
    model.register_parameter("meta_p", nn.Parameter(torch.empty(4, device="meta")))
    model.register_buffer("empty_b", torch.empty(0))
    model.register_buffer("meta_b", torch.empty(4, device="meta"))
    cpu_param = nn.Parameter(torch.arange(4.0), requires_grad=False)
    model.register_parameter("host_table", cpu_param)
    expected_host = cpu_param.detach().clone()

    # Empty and meta tensors are skipped even on device_type="cpu".
    cpu_state = record_sleep_state(model, None, [], device_type="cpu")
    assert [id(v.tensor) for rec in cpu_state.weights for v in rec.views] == [
        id(cpu_param)
    ]

    # Host-resident CPU parameters (e.g. Engram tables) are untouched on TPU.
    tpu_state = record_sleep_state(
        model,
        None,
        [],
        discardable={cpu_param.untyped_storage().data_ptr()},
        device_type="tpu",
    )
    assert tpu_state.weights == []
    release_sleep_state(tpu_state)
    assert torch.equal(cpu_param, expected_host)


def test_kv_bundle_and_views_all_released() -> None:
    bundle = torch.zeros((4, 2, 8), dtype=torch.float32)
    view0 = bundle[:, 0]
    view1 = bundle[:, 1]
    standalone = torch.zeros((4, 8), dtype=torch.bfloat16)

    # Track the backing storage so we prove swapping bundle + all views drops
    # the last reference to the original allocation.
    storage_alive = True

    def _mark_freed() -> None:
        nonlocal storage_alive
        storage_alive = False

    weakref.finalize(bundle.untyped_storage(), _mark_freed)

    state = record_sleep_state(
        nn.Module(), None, [bundle, view0, view1, standalone], device_type="cpu"
    )
    assert [id(r.tensor) for r in state.kv_caches] == [
        id(bundle),
        id(view0),
        id(view1),
        id(standalone),
    ]
    assert [r.shape for r in state.kv_caches] == [
        (4, 2, 8),
        (4, 8),
        (4, 8),
        (4, 8),
    ]

    release_sleep_state(state)
    assert bundle.numel() == 0
    assert view0.numel() == 0
    assert view1.numel() == 0
    assert standalone.numel() == 0
    assert not storage_alive


def _assert_materialized(*tensors: torch.Tensor) -> None:
    """Assert each tensor is materialized without binding views in the caller."""
    for tensor in tensors:
        assert torch.tpu.get_device_layout_if_materialized(tensor) is not None


def _assert_shared_storage(
    first: torch.Tensor, second: torch.Tensor, *rest: torch.Tensor
) -> None:
    """Assert tensors share one backing storage without pinning it in the caller."""
    storages = [tensor.untyped_storage() for tensor in (first, second, *rest)]
    first_cdata = storages[0]._cdata
    first_ptr = storages[0].data_ptr()
    assert first_cdata != 0
    assert first_ptr != 0
    assert all(storage._cdata == first_cdata for storage in storages[1:])
    assert all(storage.data_ptr() == first_ptr for storage in storages[1:])


@pytest.mark.tpu_test
@pytest.mark.parametrize("level", [1, 2])
def test_tpu_worker_sleep_end_to_end(
    level: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise TPUWorker.sleep() under DEFER_AND_FUSE across weights and KV."""
    monkeypatch.setattr(torch.tpu, "eager_mode", torch.tpu.EagerMode.DEFER_AND_FUSE)
    device = torch.device("tpu")
    target = nn.Module()
    draft = nn.Module()

    # Reference weights on CPU, uploaded to TPU.
    discard_ref = torch.ones((4096, 4096), dtype=torch.bfloat16)
    keep_ref = torch.ones((2048, 2048), dtype=torch.bfloat16)
    target.register_parameter(
        "discard_w",
        nn.Parameter(discard_ref.to(device), requires_grad=False),
    )
    target.register_parameter(
        "keep_w",
        nn.Parameter(keep_ref.to(device), requires_grad=False),
    )

    # MTP shared head: 3 distinct Parameter wrappers over one 8 MiB buffer.
    shared_ref = torch.full((2048, 2048), 5.0, dtype=torch.bfloat16)
    shared = shared_ref.to(device)
    target.register_parameter("shared_head", nn.Parameter(shared, requires_grad=False))
    draft.register_parameter("mtp0", nn.Parameter(shared, requires_grad=False))
    draft.register_parameter("mtp1", nn.Parameter(shared, requires_grad=False))
    del shared

    # Real fused_moe_ep 3-D buffer + 4-D parameter alias layout.
    moe = nn.Module()
    w13_ref = torch.ones((16, 16, 1, 256), dtype=torch.float32)
    w2_ref = torch.full((16, 8, 1, 256), 2.0, dtype=torch.float32)
    moe.register_parameter(
        "w13_weight_scale", nn.Parameter(w13_ref.to(device), requires_grad=False)
    )
    moe.register_parameter(
        "w2_weight_scale", nn.Parameter(w2_ref.to(device), requires_grad=False)
    )
    fused_moe_ep.register_fused_scale_buffers(moe)
    target.moe = moe

    # FP8 and FP4 weights to verify D2H copy and zero-element swap on quantized dtypes.
    fp8_ref = torch.full((2048, 2048), 1.5, dtype=torch.float8_e4m3fn)
    target.register_parameter(
        "fp8_w", nn.Parameter(fp8_ref.to(device), requires_grad=False)
    )
    fp4_ref = torch.full((2048, 2048), 0x37, dtype=torch.uint8).view(
        torch.float4_e2m1fn_x2
    )
    target.register_parameter(
        "fp4_w", nn.Parameter(fp4_ref.to(device), requires_grad=False)
    )

    # Two independent equal-valued buffers created by the same device op (like
    # attention's _k_scale / _v_scale = 1.0) must stay two distinct records.
    target.register_buffer(
        "eq_scale_a", torch.ones(1, dtype=torch.float32, device=device)
    )
    target.register_buffer(
        "eq_scale_b", torch.ones(1, dtype=torch.float32, device=device)
    )

    # Host-resident CPU parameter (e.g. Engram table) must remain untouched.
    target.register_parameter(
        "host_table",
        nn.Parameter(torch.arange(4.0, device="cpu"), requires_grad=False),
    )

    # 48 MiB KV bundle + views alongside ~56 MiB of TPU weights = ~104 MiB total.
    bundle = torch.zeros((384, 2, 256, 128), dtype=torch.bfloat16, device=device)
    kv_tensors = [bundle, bundle[:, 0], bundle[:, 1]]
    utils.synchronize_tensors(
        [
            t.data
            for m in (target, draft)
            for t in (*m.parameters(), *m.buffers())
            if t.device.type == "tpu"
        ]
        + [bundle],
        wait=True,
    )
    utils.synchronize_device()

    _assert_materialized(
        target.discard_w.data,
        target.keep_w.data,
        target.shared_head.data,
        target.fp8_w.data,
        target.fp4_w.data,
        moe._tpu_fused_w13_scale,
        moe._tpu_fused_w2_scale,
        bundle,
    )

    # Verify alias fixtures share one backing storage before sleep without
    # binding UntypedStorage locals across worker.sleep().
    _assert_shared_storage(target.shared_head, draft.mtp0, draft.mtp1)
    _assert_shared_storage(moe._tpu_fused_w13_scale, moe.w13_weight_scale)
    _assert_shared_storage(moe._tpu_fused_w2_scale, moe.w2_weight_scale)

    # Add two freshly created TPU weights under DEFER_AND_FUSE right after the
    # setup barrier (one preserved, one discarded at level 2). sleep() makes no
    # per-tensor sync call; backups read each preserved weight with .to("cpu").
    target.register_parameter(
        "deferred_keep_w",
        nn.Parameter(
            torch.full((1024, 1024), 7.0, dtype=torch.bfloat16, device=device),
            requires_grad=False,
        ),
    )
    target.register_parameter(
        "deferred_discard_w",
        nn.Parameter(
            torch.full((1024, 1024), 9.0, dtype=torch.bfloat16, device=device),
            requires_grad=False,
        ),
    )

    expected_bytes = (
        target.discard_w.numel() * target.discard_w.element_size()
        + target.keep_w.numel() * target.keep_w.element_size()
        + target.shared_head.numel() * target.shared_head.element_size()
        + target.fp8_w.numel() * target.fp8_w.element_size()
        + target.fp4_w.numel() * target.fp4_w.element_size()
        + moe._tpu_fused_w13_scale.numel() * moe._tpu_fused_w13_scale.element_size()
        + moe._tpu_fused_w2_scale.numel() * moe._tpu_fused_w2_scale.element_size()
        + bundle.numel() * bundle.element_size()
    )

    worker = TPUWorker.__new__(TPUWorker)
    worker._sleep_state = None
    worker.model_config = SimpleNamespace(
        enable_sleep_mode=True,
        sleep_preserve_parameter_names=[
            "keep_w",
            "draft.*",
            "fp8_w",
            "fp4_w",
            "deferred_keep_w",
        ],
        enable_nccl_comm_suspend=False,
    )
    worker.model_runner = SimpleNamespace(
        device=device,
        get_model=lambda: target,
        get_draft_model=lambda: draft,
        get_kv_cache_tensors=lambda: list(kv_tensors),
    )

    free_before = torch.accelerator.get_memory_info()[0]
    assert (
        torch.tpu.get_device_layout_if_materialized(target.deferred_keep_w.data) is None
    )
    assert (
        torch.tpu.get_device_layout_if_materialized(target.deferred_discard_w.data)
        is None
    )
    worker.sleep(level=level)
    free_after = torch.accelerator.get_memory_info()[0]

    assert worker._sleep_state is not None
    by_id = {
        id(v.tensor): rec for rec in worker._sleep_state.weights for v in rec.views
    }

    # Verify alias grouping: MTP 3-way group, fused_moe_ep pairs, and distinct
    # records for independent equal-valued buffers.
    shared_rec = by_id[id(target.shared_head)]
    assert [id(v.tensor) for v in shared_rec.views] == [
        id(target.shared_head),
        id(draft.mtp0),
        id(draft.mtp1),
    ]
    w13_rec = by_id[id(moe._tpu_fused_w13_scale)]
    w2_rec = by_id[id(moe._tpu_fused_w2_scale)]
    assert [id(v.tensor) for v in w13_rec.views] == [
        id(moe._tpu_fused_w13_scale),
        id(moe.w13_weight_scale),
    ]
    assert [id(v.tensor) for v in w2_rec.views] == [
        id(moe._tpu_fused_w2_scale),
        id(moe.w2_weight_scale),
    ]
    assert w13_rec.shape == tuple(w13_ref.squeeze(2).shape)
    assert w2_rec.shape == tuple(w2_ref.squeeze(2).shape)
    eq_a_rec = by_id[id(target.eq_scale_a)]
    eq_b_rec = by_id[id(target.eq_scale_b)]
    assert eq_a_rec is not eq_b_rec
    assert len(eq_a_rec.views) == 1
    assert len(eq_b_rec.views) == 1

    # All tracked TPU tensors are zeroed; CPU host table stays untouched.
    assert target.discard_w.numel() == 0
    assert target.keep_w.numel() == 0
    assert target.shared_head.numel() == 0
    assert draft.mtp0.numel() == 0
    assert draft.mtp1.numel() == 0
    assert target.fp8_w.numel() == 0
    assert target.fp4_w.numel() == 0
    assert target.eq_scale_a.numel() == 0
    assert target.eq_scale_b.numel() == 0
    assert target.deferred_keep_w.numel() == 0
    assert target.deferred_discard_w.numel() == 0
    assert moe._tpu_fused_w13_scale.numel() == 0
    assert moe.w13_weight_scale.numel() == 0
    assert moe._tpu_fused_w2_scale.numel() == 0
    assert moe.w2_weight_scale.numel() == 0
    assert target.host_table.numel() == 4
    assert all(t.numel() == 0 for t in kv_tensors)

    # Read host backups AFTER release to prove independence from device memory.
    discard_rec = by_id[id(target.discard_w)]
    deferred_discard_rec = by_id[id(target.deferred_discard_w)]
    if level == 2:
        assert discard_rec.host_backup is None
        assert deferred_discard_rec.host_backup is None
    else:
        assert discard_rec.host_backup is not None
        assert torch.equal(discard_rec.host_backup, discard_ref)
        assert deferred_discard_rec.host_backup is not None
        assert torch.equal(
            deferred_discard_rec.host_backup,
            torch.full((1024, 1024), 9.0, dtype=torch.bfloat16),
        )

    keep_backup = by_id[id(target.keep_w)].host_backup
    fp8_backup = by_id[id(target.fp8_w)].host_backup
    fp4_backup = by_id[id(target.fp4_w)].host_backup
    deferred_keep_backup = by_id[id(target.deferred_keep_w)].host_backup
    assert keep_backup is not None and torch.equal(keep_backup, keep_ref)
    assert shared_rec.host_backup is not None
    assert torch.equal(shared_rec.host_backup, shared_ref)
    assert w13_rec.host_backup is not None
    assert torch.equal(w13_rec.host_backup, w13_ref.squeeze(2))
    assert w2_rec.host_backup is not None
    assert torch.equal(w2_rec.host_backup, w2_ref.squeeze(2))
    assert fp8_backup is not None
    assert torch.equal(fp8_backup.view(torch.uint8), fp8_ref.view(torch.uint8))
    assert fp4_backup is not None
    assert torch.equal(fp4_backup.view(torch.uint8), fp4_ref.view(torch.uint8))
    assert eq_a_rec.host_backup is not None
    assert torch.equal(eq_a_rec.host_backup, torch.ones(1, dtype=torch.float32))
    assert eq_b_rec.host_backup is not None
    assert torch.equal(eq_b_rec.host_backup, torch.ones(1, dtype=torch.float32))
    assert deferred_keep_backup is not None
    assert torch.equal(
        deferred_keep_backup, torch.full((1024, 1024), 7.0, dtype=torch.bfloat16)
    )
    assert free_after - free_before >= (expected_bytes * 3) // 4
