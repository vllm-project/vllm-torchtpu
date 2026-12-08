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


def test_fp4mk_codes_rne_ties_and_requant_reference():
    """Verify RNE rounding at every e2m1 tie point and nibble-packed requant."""
    from vllm_torchtpu.megakernel.adapter.expert_views import (
        fp4mk_codes,
        fp4mk_requant,
    )

    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32
    )
    # Exact tie midpoints: round to even LSB (0->0, 1->2, 2->2, 3->4, 4->4, 5->6, 6->6).
    ties = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)
    expected_tie_codes = torch.tensor([0, 2, 2, 4, 4, 6, 6], dtype=torch.uint8)
    assert torch.equal(fp4mk_codes(ties), expected_tie_codes)
    assert torch.equal(fp4mk_codes(-ties), expected_tie_codes + 8)
    # Just below and just above each tie point.
    eps = 1e-4
    below_expected = torch.tensor([0, 1, 2, 3, 4, 5, 6], dtype=torch.uint8)
    above_expected = torch.tensor([1, 2, 3, 4, 5, 6, 7], dtype=torch.uint8)
    assert torch.equal(fp4mk_codes(ties - eps), below_expected)
    assert torch.equal(fp4mk_codes(ties + eps), above_expected)

    # Independent dequantize-and-compare reference for fp4mk_requant.
    gen = torch.Generator().manual_seed(0)
    w8 = (torch.randn((2, 8, 16), generator=gen) * 2.0).to(torch.float8_e4m3fn)
    s8 = torch.rand((2, 1, 16), generator=gen) + 0.1
    q, s = fp4mk_requant(w8, s8, chunk=1)
    assert q.dtype == torch.uint8 and tuple(q.shape) == (2, 8, 8)
    assert s.dtype == torch.float32 and tuple(s.shape) == (2, 16)
    lo = q & 0xF
    hi = (q >> 4) & 0xF
    codes = torch.stack([lo, hi], dim=-1).reshape(2, 8, 16)
    sign = torch.where((codes & 8) != 0, -1.0, 1.0)
    deq = sign * e2m1_lut[(codes & 7).long()] * s[:, None, :]
    ref = w8.float() * s8.reshape(2, 1, 16)
    # Max e2m1 quant error per channel is <= 1.0 * scale (half of the 4..6 gap).
    assert torch.all((deq - ref).abs() <= s[:, None, :] + 1e-5)


@pytest.mark.parametrize("stack_e", [False, True], ids=["unstacked_3d", "stacked_4d"])
def test_pack_expert_views_layer_fp4_decode_experts_and_jax_bridge(
    monkeypatch: pytest.MonkeyPatch, stack_e: bool
):
    """Verify FP4 decode requant, view shapes, and `jax_bridge` float4 conversion."""
    import jax.numpy as jnp

    from vllm_torchtpu.megakernel.adapter.jax_bridge import (
        _out_structs,
        torch_cpu_to_jax,
    )

    f4x2 = getattr(torch, "float4_e2m1fn_x2", None)
    if f4x2 is None:
        pytest.skip("torch.float4_e2m1fn_x2 unavailable")

    monkeypatch.setenv("VLLM_TPU_FP4_DECODE_EXPERTS", "1")
    ew, h, ir = 2, 256, 128
    tk_e13, tk_e2 = 128, 128
    gen = torch.Generator().manual_seed(7)
    w13 = (torch.randn((ew, h, 2 * ir), generator=gen)).to(torch.float8_e4m3fn)
    w2 = (torch.randn((ew, ir, h), generator=gen)).to(torch.float8_e4m3fn)
    s13 = torch.full((ew, 1, 2 * ir), 0.25, dtype=torch.bfloat16)
    s2 = torch.full((ew, 1, h), 0.5, dtype=torch.bfloat16)
    experts = SimpleNamespace(
        w13_weight=torch.nn.Parameter(w13, requires_grad=False),
        w2_weight=torch.nn.Parameter(w2, requires_grad=False),
        w13_weight_scale_inv=torch.nn.Parameter(s13, requires_grad=False),
        w2_weight_scale_inv=torch.nn.Parameter(s2, requires_grad=False),
    )
    mlp = SimpleNamespace(experts=experts)
    g = _FakeGeom(h=h, ew=ew, ir=ir)
    ex = ExecSpec(B=4, T=1, R=2, stack_e=stack_e)

    e13, e2, es_mk = pack_expert_views_layer(mlp, g, ex, tk_e13=tk_e13, tk_e2=tk_e2)
    assert e13.dtype == f4x2 and e2.dtype == f4x2
    assert experts.w13_weight_scale_inv.dtype == torch.float32
    assert experts.w2_weight_scale_inv.dtype == torch.float32
    assert es_mk.dtype == torch.float32 and tuple(es_mk.shape) == (ew, 1, 2 * ir + h)
    if stack_e:
        assert tuple(e13.shape) == (ew, h // tk_e13, tk_e13, (2 * ir) // 2)
        assert tuple(e2.shape) == (ew, ir // tk_e2, tk_e2, h // 2)
    else:
        assert tuple(e13.shape) == (ew, h, (2 * ir) // 2)
        assert tuple(e2.shape) == (ew, ir, h // 2)

    # Idempotent second call keeps the same requantized storage.
    e13_2, e2_2, _ = pack_expert_views_layer(mlp, g, ex, tk_e13=tk_e13, tk_e2=tk_e2)
    assert e13_2.data_ptr() == e13.data_ptr() and e2_2.data_ptr() == e2.data_ptr()

    # jax_bridge: float4_e2m1fn_x2 -> float4_e2m1fn unpack & _out_structs 2x last dim.
    # Nibbles: 1->0.5, 2->1.0, 3->1.5, 10->-1.0.
    raw = torch.tensor([[0x21, 0xA3]], dtype=torch.uint8)
    t_f4 = raw.view(f4x2)
    j_f4 = torch_cpu_to_jax(t_f4)
    assert j_f4.dtype == jnp.float4_e2m1fn and j_f4.shape == (1, 4)
    assert jnp.allclose(j_f4.astype(jnp.float32), jnp.array([[0.5, 1.0, 1.5, -1.0]]))

    structs = _out_structs(lambda x: (x.astype(jnp.float32),), [t_f4], n_out=1)
    assert structs[0].shape == (1, 4) and structs[0].dtype == jnp.float32
