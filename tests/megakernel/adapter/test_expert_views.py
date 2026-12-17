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


class _FakeGeom:
    def __init__(self, *, h: int = 256, ew: int = 4, ir: int = 128) -> None:
        self.H = h
        self._ew = ew
        self._ir = ir

    def EW(self, r: int) -> int:
        del r
        return self._ew

    def IR(self, r: int) -> int:
        del r
        return self._ir


def _make_experts(
    *,
    ew: int = 4,
    h: int = 256,
    ir: int = 128,
    use_inv_scales: bool = True,
    contiguous: bool = True,
) -> SimpleNamespace:
    w13 = torch.arange(ew * h * (2 * ir), dtype=torch.float32).reshape(ew, h, 2 * ir)
    w2 = torch.arange(ew * ir * h, dtype=torch.float32).reshape(ew, ir, h)
    if not contiguous:
        w13 = w13.transpose(1, 2)
    s13 = torch.full((ew, 1, 2 * ir), 0.25, dtype=torch.bfloat16)
    s2 = torch.full((ew, 1, h), 0.5, dtype=torch.bfloat16)
    ns = SimpleNamespace(w13_weight=w13, w2_weight=w2)
    if use_inv_scales:
        ns.w13_weight_scale_inv = s13
        ns.w2_weight_scale_inv = s2
    else:
        ns.w13_weight_scale = s13
        ns.w2_weight_scale = s2
    return ns


def test_get_routed_experts_resolves_nested_direct_and_rejects_missing():
    """Find nested `.experts`, `.routed_experts`, direct modules, or raise."""
    experts = _make_experts()
    wrapped = SimpleNamespace(experts=experts)
    wrapped_routed = SimpleNamespace(experts=SimpleNamespace(routed_experts=experts))
    assert get_routed_experts(wrapped) is experts
    assert get_routed_experts(wrapped_routed) is experts
    assert get_routed_experts(experts) is experts

    with pytest.raises(MegakernelLayoutError, match="cannot locate routed experts"):
        get_routed_experts(SimpleNamespace(experts=SimpleNamespace()))


@pytest.mark.parametrize("stack_e", [False, True], ids=["unstacked_3d", "stacked_4d"])
@pytest.mark.parametrize(
    "use_inv_scales", [True, False], ids=["scale_inv", "scale_fallback"]
)
def test_pack_expert_views_layer_zero_copy_and_scales(
    stack_e: bool, use_inv_scales: bool
):
    """Verify zero-copy storage pointers and `[EW, 1, 2*IR+H]` scale packing."""
    ew, h, ir = 4, 256, 128
    tk_e13, tk_e2 = 128, 128
    experts = _make_experts(ew=ew, h=h, ir=ir, use_inv_scales=use_inv_scales)
    mlp = SimpleNamespace(experts=experts)
    g = _FakeGeom(h=h, ew=ew, ir=ir)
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
    assert tuple(es_mk.shape) == (ew, 1, 2 * ir + h)
    assert torch.all(es_mk[:, 0, : 2 * ir] == 0.25)
    assert torch.all(es_mk[:, 0, 2 * ir :] == 0.5)


def test_pack_expert_views_layer_rejects_bad_ew_or_non_contiguous():
    """Layout mismatches on `EW` or contiguity raise `MegakernelLayoutError`."""
    ex = ExecSpec(B=4, T=1, R=2, stack_e=False)
    g = _FakeGeom(h=256, ew=4, ir=128)

    wrong_ew = SimpleNamespace(experts=_make_experts(ew=6))
    with pytest.raises(MegakernelLayoutError, match="EW=4"):
        pack_expert_views_layer(wrong_ew, g, ex, tk_e13=128, tk_e2=128)

    non_contig = SimpleNamespace(experts=_make_experts(ew=4, contiguous=False))
    with pytest.raises(MegakernelLayoutError, match="must be contiguous"):
        pack_expert_views_layer(non_contig, g, ex, tk_e13=128, tk_e2=128)
