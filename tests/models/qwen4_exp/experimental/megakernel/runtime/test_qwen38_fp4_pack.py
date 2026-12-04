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
"""QWEN4_EXP_FP4_DENSE packing of the Qwen3.8 megakernel dense weights.

The runtime packers turn every `WeightDecl.packed4` static weight of a plan into
per-output-channel e2m1 codes (`fp4pc.quant_kn`) with its scales in the module's
scale small field; the operand handed to the kernel is a native float4 tensor. The
test packer (`wholestep.inputs`) and the runtime packer must quantize identically.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vllm_torchtpu.megakernel.core.spec import WeightDecl
from vllm_torchtpu.models.qwen4_exp.experimental import fp4pc
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models.qwen38 import (
    fp4_decl,
    fp4_dense_kinds,
    fp4_scale_field,
)


def test_scale_fields():
    H = 2560
    assert fp4_scale_field("lin_in", H) == ("in_s", 0)
    assert fp4_scale_field("lin_out", H) == ("out_s", 0)
    assert fp4_scale_field("sh13", H) == ("sh13_s", 0)
    assert fp4_scale_field("qkvg", H) == ("qkvg_s", 0)
    assert fp4_scale_field("idx_w", H) == ("idx_w_s", 0)
    assert fp4_scale_field("o_proj", H) == ("o_proj_s", 0)
    assert fp4_scale_field("qsa_full_hdn", H) == ("qsa_full_hdn_s", 0)
    assert fp4_scale_field("moe_hup3", H) == ("moe_hup_s", 3 * H)
    assert fp4_scale_field("moe_hup_p1", H) == ("moe_hup_s", 2 * H)
    with pytest.raises(KeyError):
        fp4_scale_field("router", H)


def test_fp4_decl():
    d = fp4_decl(WeightDecl("lin_out", K=768, N=2560, dtype=torch.bfloat16))
    assert d.packed4 and d.K == 96 and d.N == 2560
    assert np.dtype(d.dtype) == np.dtype(np.uint32)
    with pytest.raises(ValueError):
        fp4_decl(WeightDecl("x", K=100, N=128, dtype=torch.bfloat16))


def _plan(decls: list[WeightDecl], smalls: dict[str, int]) -> NS:
    return NS(
        weight_decls={d.name: d for d in decls},
        smalls_layout={k: (0, w) for k, w in smalls.items()},
    )


def test_pack_dense_codes_and_scales_are_quant_kn():
    """Codes and scales of every packed weight equal `quant_kn` of the BF16 operand,
    layer by layer; scales land at the field offset of their stream; HC up-projections
    the plan pairs are paired first; unpaired singles are dropped."""
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_weights import (  # noqa: E501
        fp4_pack_dense,
    )

    torch.manual_seed(0)
    H, L, NHC = 256, 3, 4
    bf = torch.bfloat16
    decls = [
        fp4_decl(WeightDecl("lin_in", K=H, N=384, dtype=bf)),
        fp4_decl(WeightDecl("moe_hdn", K=NHC * H, N=128, dtype=bf)),
        fp4_decl(WeightDecl("moe_hup_p0", K=128, N=2 * H, dtype=bf)),
        fp4_decl(WeightDecl("moe_hup_p1", K=128, N=2 * H, dtype=bf)),
        WeightDecl("router", K=H, N=128, dtype=bf),
    ]
    p = _plan(decls, {"in_s": 384, "moe_hdn_s": 128, "moe_hup_s": NHC * H})
    assert fp4_dense_kinds(p) == ["lin_in", "moe_hdn", "moe_hup_p0", "moe_hup_p1"]
    w = {
        "lin_in": torch.randn(2, H, 384).to(bf),  # two GDN layers (kernel rows 1, 2)
        "moe_hdn": torch.randn(L, NHC * H, 128).to(bf),
        "router": torch.randn(L, H, 128).to(bf),
    }
    for b in range(NHC):
        w[f"moe_hup{b}"] = torch.randn(L, 128, H).to(bf)
    src = {k: v.clone() for k, v in w.items()}
    got: dict[tuple[str, int], torch.Tensor] = {}

    def set_scale(field, j, off, vals):
        row = got.setdefault((field, j), torch.zeros(p.smalls_layout[field][1]))
        row[off : off + vals.numel()] = vals

    def layer_js(name):
        return [1, 2] if name == "lin_in" else list(range(L))

    fp4_pack_dense(p, w, layer_js, set_scale, H)
    assert torch.equal(w["router"], src["router"])  # not packed4: untouched
    assert not any(f"moe_hup{b}" in w for b in range(NHC))
    for i, j in enumerate([1, 2]):
        q, s = fp4pc.quant_kn(src["lin_in"][i], native=False)
        assert torch.equal(w["lin_in"][i], q)
        assert torch.equal(got[("in_s", j)], s)
    for j in range(L):
        q, s = fp4pc.quant_kn(src["moe_hdn"][j], native=False)
        assert torch.equal(w["moe_hdn"][j], q)
        assert torch.equal(got[("moe_hdn_s", j)], s)
        ups = torch.cat([src[f"moe_hup{b}"][j] for b in range(NHC)], dim=-1)
        q, s = fp4pc.quant_kn(ups, native=False)
        assert torch.equal(got[("moe_hup_s", j)], s)
        packed = torch.cat([w["moe_hup_p0"][j], w["moe_hup_p1"][j]], dim=-1)
        assert torch.equal(packed, q)
    # Dequantized, the codes are the BF16 weight to FP4 precision.
    deq = fp4pc.dequant_kn(w["lin_in"][0], got[("in_s", 1)])
    err = (deq - src["lin_in"][0].float()).norm() / src["lin_in"][0].float().norm()
    assert 0.0 < float(err) < 0.2, float(err)


def test_pack_dense_reproduces_fp4_checkpoint_codes():
    """BF16 weights holding FP4-checkpoint values (`dequant_nk` of codes with a +-6
    in every row) re-quantize to exactly those codes, scales within BF16 rounding."""
    torch.manual_seed(1)
    N, K = 64, 256
    codes = torch.randint(0, 16, (N, K), dtype=torch.uint8)
    codes[:, 0] = 7  # +6 in every row, as tools/fp4ckpt guarantees
    s = torch.rand(N) * 0.01 + 1e-4
    q_nk = codes[:, 0::2] | (codes[:, 1::2] << 4)
    w_nk = fp4pc.dequant_nk(q_nk, s)  # the loaded BF16 parameter [N, K]
    q, s2 = fp4pc.quant_kn(w_nk.t(), native=False)  # the packer's K-major operand
    assert torch.equal(fp4pc.unpack(q), codes.t())
    torch.testing.assert_close(s2, s, rtol=2**-8, atol=0)


def test_fp4_operand_is_native_float4():
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_weights import (  # noqa: E501
        fp4_operand,
    )

    if fp4pc.F4X2 is None:
        pytest.skip("torch without float4_e2m1fn_x2")
    codes = torch.randint(0, 256, (2, 96, 64), dtype=torch.uint8)  # [L, K, N // 2]
    op = fp4_operand(codes, 128, (2, 128, 64))
    assert op.dtype == fp4pc.F4X2 and tuple(op.shape) == (2, 128, 64)
    u = op.view(torch.uint8)
    assert torch.equal(u[:, :96], codes) and not u[:, 96:].any()


def test_test_packer_matches_runtime_quantizer():
    """`wholestep.inputs.fp4_columns` (jax, the test packer) == `fp4pc.quant_kn`."""
    import jax.numpy as jnp

    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
        inputs as wi,
    )

    import jax

    torch.manual_seed(2)
    w = torch.randn(256, 384).to(torch.bfloat16)
    q, s = fp4pc.quant_kn(w, native=False)
    # Same backend as torch (CPU): a TPU f32 divide may move a value that sits exactly
    # on a rounding boundary, which random data has and FP4-grid data does not.
    try:
        cpu = jax.devices("cpu")[0]
    except RuntimeError:  # a TPU-only process (JAX_PLATFORMS=tpu)
        pytest.skip("no CPU backend; run with JAX_PLATFORMS=cpu")
    with jax.default_device(cpu):
        c_j, s_j = wi.fp4_columns(jnp.asarray(w.float().numpy()).astype(jnp.bfloat16))
        car = np.asarray(wi.fp4_carrier(c_j))
    assert np.array_equal(np.asarray(c_j, np.uint8), fp4pc.unpack(q).numpy())
    np.testing.assert_array_equal(np.asarray(s_j, np.float32), s.numpy())
    # The carrier packing: nibble j of row r is element [8r + j, n].
    c = np.asarray(c_j, np.uint32)
    assert car.shape == (32, 384)
    for j in range(8):
        assert np.array_equal((car >> (4 * j)) & 15, c[j::8])
