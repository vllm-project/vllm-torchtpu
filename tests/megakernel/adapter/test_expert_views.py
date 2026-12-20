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
"""Unit tests for `megakernel.adapter.expert_views`."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.megakernel.adapter.expert_views import (
    get_routed_experts,
    pack_expert_views_layer,
)
from vllm_torchtpu.megakernel.core.errors import MegakernelLayoutError
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.core.geometry import ModelGeometry


def _geometry(*, inter: int = 256, moe_tp: bool = True) -> ModelGeometry:
    return ModelGeometry(
        L=1,
        att_every=1,
        H=256,
        NH=2,
        NKV=2,
        HD=128,
        ROT=32,
        KH=2,
        VH=2,
        KD=128,
        VD=128,
        E=4,
        TOPK=2,
        I=inter,
        IS=256,
        moe_tp=moe_tp,
    )


def _make_experts(
    *,
    ew: int = 4,
    h: int = 256,
    ir: int = 128,
    use_inv_scales: bool = True,
    scale_ndim: int = 3,
    scale_dtype: torch.dtype = torch.bfloat16,
) -> SimpleNamespace:
    def weight(k: int, n: int) -> torch.Tensor:
        return torch.nn.Parameter(
            torch.zeros(ew, k, n, dtype=torch.float8_e4m3fn), requires_grad=False
        )

    def scale(n: int) -> torch.Tensor:
        shape = (ew, *((1,) * (scale_ndim - 2)), n)
        return (
            torch.arange(1, ew * n + 1, dtype=torch.float32)
            .reshape(shape)
            .to(scale_dtype)
        )

    ns = SimpleNamespace(w13_weight=weight(h, 2 * ir), w2_weight=weight(ir, h))
    suffix = "scale_inv" if use_inv_scales else "scale"
    setattr(ns, f"w13_weight_{suffix}", scale(2 * ir))
    setattr(ns, f"w2_weight_{suffix}", -scale(h))
    return ns


def test_get_routed_experts_rejects_partial_or_shadowed_weights():
    experts = _make_experts()
    experts.experts = SimpleNamespace()
    with pytest.raises(MegakernelLayoutError, match="cannot locate routed experts"):
        get_routed_experts(experts)
    with pytest.raises(MegakernelLayoutError, match="cannot locate routed experts"):
        get_routed_experts(SimpleNamespace(w13_weight=experts.w13_weight))


@pytest.mark.parametrize("stack_e", [False, True], ids=["unstacked_3d", "stacked_4d"])
@pytest.mark.parametrize(
    "use_inv_scales", [True, False], ids=["scale_inv", "scale_fallback"]
)
@pytest.mark.parametrize(
    ("scale_ndim", "scale_dtype"),
    [(3, torch.bfloat16), (4, torch.float32)],
    ids=["3d_bf16", "4d_fp32"],
)
def test_pack_expert_views_layer_zero_copy_and_scales(
    stack_e: bool,
    use_inv_scales: bool,
    scale_ndim: int,
    scale_dtype: torch.dtype,
):
    """Verify zero-copy storage pointers and `[EW, 1, 2*IR+H]` scale packing."""
    ew, h, ir = 4, 256, 128
    # Use distinct tile sizes with t13 != t2 and t2 > 1 so swapping tk_e13/tk_e2 fails.
    tk_e13, tk_e2 = 128, 32
    experts = _make_experts(
        use_inv_scales=use_inv_scales,
        scale_ndim=scale_ndim,
        scale_dtype=scale_dtype,
    )
    mlp = SimpleNamespace(experts=SimpleNamespace(routed_experts=experts))
    g = _geometry()
    ex = ExecSpec(B=4, T=1, R=2, stack_e=stack_e)

    e13, e2, es_mk = pack_expert_views_layer(mlp, g, ex, tk_e13=tk_e13, tk_e2=tk_e2)

    assert e13.data_ptr() == experts.w13_weight.data_ptr()
    assert e2.data_ptr() == experts.w2_weight.data_ptr()
    assert e13.storage_offset() == 0
    assert e2.storage_offset() == 0
    if not stack_e:
        assert e13 is experts.w13_weight
        assert e2 is experts.w2_weight
        assert tuple(e13.shape) == (ew, h, 2 * ir)
        assert tuple(e2.shape) == (ew, ir, h)
    else:
        assert tuple(e13.shape) == (ew, h // tk_e13, tk_e13, 2 * ir)
        assert tuple(e2.shape) == (ew, ir // tk_e2, tk_e2, h)

    assert es_mk.dtype == torch.float32
    assert es_mk.is_contiguous()
    assert not es_mk._is_view()
    assert tuple(es_mk.shape) == (ew, 1, 2 * ir + h)
    suffix = "scale_inv" if use_inv_scales else "scale"
    s13_src = getattr(experts, f"w13_weight_{suffix}")
    s2_src = getattr(experts, f"w2_weight_{suffix}")
    assert torch.equal(es_mk[:, 0, : 2 * ir], s13_src.reshape(ew, -1).float())
    assert torch.equal(es_mk[:, 0, 2 * ir :], s2_src.reshape(ew, -1).float())


@pytest.mark.parametrize("name", ["w13_weight", "w2_weight"])
def test_rejects_unflipped_contiguous_weights(name):
    experts = _make_experts(ir=64)
    setattr(experts, name, getattr(experts, name).transpose(1, 2).contiguous())
    with pytest.raises(MegakernelLayoutError, match=name):
        pack_expert_views_layer(
            experts, _geometry(inter=128), ExecSpec(B=4, T=1, R=2), 128, 64
        )


def test_rejects_wrong_expert_count():
    with pytest.raises(MegakernelLayoutError, match=r"expected \(4,"):
        pack_expert_views_layer(
            _make_experts(ew=6), _geometry(), ExecSpec(B=4, T=1, R=2), 128, 32
        )


@pytest.mark.parametrize("bad", [0, -16, 100])
def test_rejects_invalid_stacked_tiles(bad):
    ex = ExecSpec(B=4, T=1, R=2, stack_e=True)
    with pytest.raises(MegakernelLayoutError, match="tk_e13"):
        pack_expert_views_layer(_make_experts(), _geometry(), ex, bad, 32)
    with pytest.raises(MegakernelLayoutError, match="tk_e2"):
        pack_expert_views_layer(_make_experts(), _geometry(), ex, 128, bad)


@pytest.mark.parametrize(
    "attr,shape",
    [
        ("w13_weight_scale_inv", None),
        ("w13_weight_scale_inv", (4, 2, 1, 256)),
        ("w2_weight_scale_inv", (256, 4)),
        ("w13_weight_scale_inv", (4, 256, 1)),
        ("w2_weight_scale_inv", (4, 2, 128)),
    ],
)
def test_rejects_missing_or_non_channel_scales(attr, shape):
    experts = _make_experts()
    setattr(experts, attr, None if shape is None else torch.ones(shape))
    with pytest.raises(
        MegakernelLayoutError,
        match="missing.*scale" if shape is None else "per-channel",
    ):
        pack_expert_views_layer(experts, _geometry(), ExecSpec(B=4, T=1, R=2), 128, 32)


@pytest.mark.parametrize("name", ["w13_weight", "w2_weight"])
@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e5m2, torch.bfloat16])
def test_rejects_unsupported_expert_dtype(name, dtype):
    experts = _make_experts()
    setattr(experts, name, getattr(experts, name).to(dtype))
    with pytest.raises(MegakernelLayoutError, match="dtype|fp8"):
        pack_expert_views_layer(experts, _geometry(), ExecSpec(B=4, T=1, R=2), 128, 32)


@pytest.mark.parametrize("name", ["w13_weight", "w2_weight"])
@pytest.mark.parametrize("offset", [True, False])
def test_rejects_sliced_expert_storage(name, offset):
    experts = _make_experts()
    w = getattr(experts, name)
    ew, k, n = w.shape
    if offset:
        view = w.new_empty((ew + 1, k, n))[1:]
    else:
        view = w.new_empty((ew, n, k)).transpose(1, 2)
    setattr(experts, name, torch.nn.Parameter(view, requires_grad=False))
    with pytest.raises(MegakernelLayoutError, match="offset|contiguous"):
        pack_expert_views_layer(experts, _geometry(), ExecSpec(B=4, T=1, R=2), 128, 32)


def test_ep_uses_local_expert_count_and_full_intermediate_width():
    experts = _make_experts(ew=2, ir=256)
    e13, e2, es = pack_expert_views_layer(
        experts,
        _geometry(moe_tp=False),
        ExecSpec(B=4, T=1, R=2, stack_e=False),
        128,
        32,
    )
    assert e13 is experts.w13_weight and e2 is experts.w2_weight
    assert es.shape == (2, 1, 768)
