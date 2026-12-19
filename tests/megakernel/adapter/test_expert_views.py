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
    scale_ndim: int = 3,
    scale_dtype: torch.dtype = torch.bfloat16,
) -> SimpleNamespace:
    w13 = torch.arange(ew * h * (2 * ir), dtype=torch.float32).reshape(ew, h, 2 * ir)
    w2 = torch.arange(ew * ir * h, dtype=torch.float32).reshape(ew, ir, h)
    if not contiguous:
        w13 = w13.transpose(1, 2)
    s13_shape = (ew, *((1,) * (scale_ndim - 2)), 2 * ir)
    s2_shape = (ew, *((1,) * (scale_ndim - 2)), h)
    s13 = (
        torch.arange(1, ew * 2 * ir + 1, dtype=torch.float32)
        .reshape(s13_shape)
        .to(scale_dtype)
    )
    s2 = (
        (-torch.arange(1, ew * h + 1, dtype=torch.float32))
        .reshape(s2_shape)
        .to(scale_dtype)
    )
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

    # Must not fall through to `mlp` when `.experts` is present without weights.
    bad_nested = SimpleNamespace(
        experts=SimpleNamespace(),
        w13_weight=experts.w13_weight,
        w2_weight=experts.w2_weight,
    )
    with pytest.raises(MegakernelLayoutError, match="cannot locate routed experts"):
        get_routed_experts(bad_nested)

    # Missing `w2_weight` must also raise `MegakernelLayoutError`.
    partial = SimpleNamespace(w13_weight=experts.w13_weight)
    with pytest.raises(MegakernelLayoutError, match="cannot locate routed experts"):
        get_routed_experts(partial)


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
        ew=ew,
        h=h,
        ir=ir,
        use_inv_scales=use_inv_scales,
        scale_ndim=scale_ndim,
        scale_dtype=scale_dtype,
    )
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
    s13_src = (
        experts.w13_weight_scale_inv if use_inv_scales else experts.w13_weight_scale
    )
    s2_src = experts.w2_weight_scale_inv if use_inv_scales else experts.w2_weight_scale
    expected = (
        torch.cat([s13_src.reshape(ew, -1), s2_src.reshape(ew, -1)], dim=-1)
        .unsqueeze(1)
        .float()
    )
    assert torch.equal(es_mk, expected)


def test_pack_expert_views_layer_rejects_bad_shapes_contiguity_and_tiles():
    """Shape, contiguity, and tile-divisibility errors raise `MegakernelLayoutError`."""
    ex = ExecSpec(B=4, T=1, R=2, stack_e=False)
    g = _FakeGeom(h=256, ew=4, ir=128)

    wrong_ew = SimpleNamespace(experts=_make_experts(ew=6))
    with pytest.raises(MegakernelLayoutError, match="EW=4"):
        pack_expert_views_layer(wrong_ew, g, ex, tk_e13=128, tk_e2=128)

    # Unflipped contiguous weights `(EW, 2*IR, H)` / `(EW, H, IR)` have the same numel
    # as flipped weights and must be rejected (use H != 2*IR so shapes differ).
    g_rect = _FakeGeom(h=256, ew=4, ir=64)
    unflipped_w13 = _make_experts(ew=4, h=256, ir=64)
    unflipped_w13.w13_weight = unflipped_w13.w13_weight.transpose(1, 2).contiguous()
    with pytest.raises(MegakernelLayoutError, match="w13_weight.shape"):
        pack_expert_views_layer(
            SimpleNamespace(experts=unflipped_w13), g_rect, ex, tk_e13=128, tk_e2=64
        )

    unflipped_w2 = _make_experts(ew=4, h=256, ir=128)
    unflipped_w2.w2_weight = unflipped_w2.w2_weight.transpose(1, 2).contiguous()
    with pytest.raises(MegakernelLayoutError, match="w2_weight.shape"):
        pack_expert_views_layer(
            SimpleNamespace(experts=unflipped_w2), g, ex, tk_e13=128, tk_e2=128
        )

    non_contig = SimpleNamespace(experts=_make_experts(ew=4, contiguous=False))
    with pytest.raises(MegakernelLayoutError, match="must be contiguous"):
        pack_expert_views_layer(non_contig, g, ex, tk_e13=128, tk_e2=128)

    ex_stacked = ExecSpec(B=4, T=1, R=2, stack_e=True)
    valid = SimpleNamespace(experts=_make_experts(ew=4, h=256, ir=128))
    for bad_tk in (0, -16, 100):
        with pytest.raises(MegakernelLayoutError, match="tk_e13"):
            pack_expert_views_layer(valid, g, ex_stacked, tk_e13=bad_tk, tk_e2=128)
        with pytest.raises(MegakernelLayoutError, match="tk_e2"):
            pack_expert_views_layer(valid, g, ex_stacked, tk_e13=128, tk_e2=bad_tk)


def test_pack_expert_views_layer_rejects_missing_or_non_per_channel_scales():
    """Unquantized (missing scales) and block-quantized/transposed scales raise."""
    ex = ExecSpec(B=4, T=1, R=2, stack_e=False)
    g = _FakeGeom(h=256, ew=4, ir=128)

    unquantized = SimpleNamespace(
        w13_weight=torch.zeros((4, 256, 256), dtype=torch.bfloat16),
        w2_weight=torch.zeros((4, 128, 256), dtype=torch.bfloat16),
    )
    with pytest.raises(MegakernelLayoutError, match="missing per-channel scale"):
        pack_expert_views_layer(
            SimpleNamespace(experts=unquantized), g, ex, tk_e13=128, tk_e2=128
        )

    block_quant = _make_experts(ew=4, h=256, ir=128)
    block_quant.w13_weight_scale_inv = torch.ones((4, 2, 1, 256), dtype=torch.bfloat16)
    with pytest.raises(MegakernelLayoutError, match="not per-channel"):
        pack_expert_views_layer(
            SimpleNamespace(experts=block_quant), g, ex, tk_e13=128, tk_e2=128
        )

    transposed_scale = _make_experts(ew=4, h=256, ir=128)
    transposed_scale.w2_weight_scale_inv = torch.ones((256, 4), dtype=torch.bfloat16)
    with pytest.raises(MegakernelLayoutError, match="not per-channel"):
        pack_expert_views_layer(
            SimpleNamespace(experts=transposed_scale), g, ex, tk_e13=128, tk_e2=128
        )

    # Same leading EW and total numel, but trailing dim != out_dim (e.g. pre-processed
    # [EW, out_dim, 1] or split-channel [EW, 2, out_dim // 2]) must be rejected.
    for attr, bad_shape in (
        ("w13_weight_scale_inv", (4, 256, 1)),
        ("w2_weight_scale_inv", (4, 2, 128)),
    ):
        bad_trailing = _make_experts(ew=4, h=256, ir=128)
        setattr(bad_trailing, attr, torch.ones(bad_shape, dtype=torch.float32))
        with pytest.raises(MegakernelLayoutError, match="not per-channel"):
            pack_expert_views_layer(
                SimpleNamespace(experts=bad_trailing), g, ex, tk_e13=128, tk_e2=128
            )
