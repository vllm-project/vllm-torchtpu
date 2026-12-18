# SPDX-License-Identifier: Apache-2.0
"""mega_moe qkvn_form (mkb.ep_layer.ep_moe(qkvn_form=)): the EP block's next-layer qkv in the served c48 / c56 decode
forms = the EP block without qkvn followed by the served next-layer input, bit for bit: r = bf16(moe + residual),
GemmaRMSNorm in f32 (ir_ops fused_add_rms_norm / quant.add_norm_deferred), then qkv_proj by FP8_SPLIT_BF16
(split_bf16, T <= FP8_SPLIT_MAX_ROWS) or e4m3_dot.widen_norm_matmul (widen). c48 EP geometry (no redundant
experts, row chunks, KA scope o+a+y), the reduced c32 sizes of test_mkb_c32_ep_numerics; CPU Pallas interpret on 8
host devices."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from tests.models.minimax_m3 import test_mkb_c32_ep_numerics as base  # noqa: E402
from tests.models.minimax_m3 import test_mkb_ka_scope as kas  # noqa: E402,F401  (fixture)
from tests.models.minimax_m3.test_mkb_ka_scope import _small  # noqa: E402,F401
from vllm_torchtpu.kernels.experimental.mkb import ep_layer  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import fp8_split  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import e4m3_dot  # noqa: E402

N, H, F = base.N, base.H, base.F
F32, BF16 = jnp.float32, jnp.bfloat16
E4M3 = jnp.float8_e4m3fn
NQ = 512
EPS = 1e-6


def _nx(seed=7):
    rng = np.random.default_rng(seed)
    return (jnp.asarray(1.0 + 0.1 * rng.standard_normal(H), F32),
            jnp.asarray(rng.standard_normal((N, H, NQ)) * 64).astype(E4M3),
            jnp.asarray(2.0 ** rng.integers(-12, -9, (N, NQ)), F32))


def _run(o, t, valid, form, rc):
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    order, rep = base.ORDER, base.REP
    nx = _nx()
    g = slice(0, base.LOCAL)

    def f(*a):
        d = {nm: (x if nm in rep else x[0]) for nm, x in zip(order, a)}
        kw = dict(n=N, rank_axis="x", num_experts=base.E, local=base.LOCAL, groups=base.LOCAL, refine=0,
                  skip_padded=True, valid=valid, chunk=F, interpret=True, overlap="a,b2,d", scope=kas.SC,
                  row_chunk=rc, ar="rh_bf16@4", ar_tab=kas._tab("rh_bf16@4"), ka_scope="o+a+y")
        args = (d["xa"], d["res"], d["norm_w"], d["gate_w"], d["bias"], d["sh_w1"], d["sh_s1"], d["sh_w2"],
                d["sh_s2"], d["w13"][g][None], d["s13"][g][None], d["w2"][g][None], d["s2"][g][None], None,
                jnp.zeros((), jnp.int32))
        nw2, wq, sq = a[-3], a[-2][0], a[-1][0]
        mo, r = ep_layer.ep_moe(*args, **kw)
        q2, r2 = ep_layer.ep_moe(*args, **kw, qkv_next=(nw2, wq, sq), qkvn_form=form)
        # the served next-layer input on the plain block's outputs
        rr = (mo.astype(F32) + r.astype(F32)).astype(BF16)
        rf = rr.astype(F32)
        x = (rf * jax.lax.rsqrt(jnp.mean(rf * rf, axis=-1, keepdims=True) + EPS) * nw2).astype(BF16)
        if form == "ka":
            q = q2
        elif form == "split_bf16":
            q = fp8_split.split_e4m3_matmul(x, wq, sq, bf16=True)
        else:
            q = pl.pallas_call(e4m3_dot._widen_kernel, out_shape=jax.ShapeDtypeStruct((t, NQ), BF16),
                               interpret=True)(x, wq, sq.astype(BF16))
        return q2[None], r2[None], q[None], rr[None]

    specs = tuple(P() if nm in rep else P("x") for nm in order) + (P(), P("x"), P("x"))
    out = jax.jit(jax.shard_map(f, mesh=mesh, in_specs=specs, out_specs=(P("x"),) * 4, check_vma=False))(
        *[o[nm] for nm in order], *_nx())
    return [np.asarray(x) for x in out]


@pytest.mark.parametrize("t,valid,form,rc", [(96, 93, "split_bf16", 96), (192, 187, "widen", 96), (192, 187, "widen", None), (192, 192, "widen", 96), (192, 187, "ka", 96),
                                             (128, 128, "widen", None)])
def test_qkvn_served_form_bitwise(t, valid, form, rc):
    o = kas._ops(t, seed=t + 1)
    q2, r2, q, rr = _run(o, t, valid, form, rc)
    assert np.isfinite(q.astype(np.float32)).all()
    rd = r2.view(np.uint16) != rr.view(np.uint16)
    assert not rd.any(), (int(rd.sum()), sorted(set(np.nonzero(rd)[1].tolist()))[:20],
                          float(np.abs(r2.astype(np.float32) - rr.astype(np.float32)).max()))
    assert np.array_equal(q2.view(np.uint16), q.view(np.uint16)), int((q2 != q).sum())


def test_serving_qkvn_form(monkeypatch):
    monkeypatch.setenv("TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS", "96")
    monkeypatch.setenv("TPU_MINIMAX_M3_FP8_SPLIT_BF16", "1")
    monkeypatch.setenv("TPU_MINIMAX_M3_FP8_WIDEN_LINEARS", "qkv_proj@97-512;o_proj@97-512")
    assert ep_layer.serving_qkvn_form(96) == "split_bf16"
    assert all(ep_layer.serving_qkvn_form(t) == "widen" for t in (128, 192, 256, 288))
