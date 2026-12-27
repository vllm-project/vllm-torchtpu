# SPDX-License-Identifier: Apache-2.0
"""MKB_EP_OVERLAP knob c on the EP MoE stage with qkvn (mkb.ep_layer.ep_moe): the routed stream's output in two
column passes, the sibling core's half first, whose share of the second all-reduce's d2d stage goes out under the
second pass, keeps the next residual and qkv bitwise (hier full and RH i8q1 forms). Pallas TPU interpret over 8 CPU devices
(XLA_FLAGS=--xla_force_host_platform_device_count=8)."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import ep_layer as epl  # noqa: E402

from tests.kernels.experimental import test_mkb_ep_layer as tl  # noqa: E402

H = tl.H


@pytest.fixture(autouse=True)
def _small(monkeypatch):
    monkeypatch.setattr(mk, "SHARED_CN", 512)
    mk._build.cache_clear()
    yield
    mk._build.cache_clear()


def _qkvn(t, ar, overlap, mutate_hook=None):
    nq = 384
    tab = tl._hier_tab() if ar.startswith("hier_") else tl._rh_tab()
    rng = np.random.default_rng(t)
    common, ep, _, _ = tl._weights(rng)
    nw2 = jnp.asarray(1 + 0.1 * rng.standard_normal(H), jnp.float32)
    wq = jnp.asarray(rng.standard_normal((tl.N, H, nq)) * 64).astype(jnp.float8_e4m3fn)
    sq = jnp.asarray(2.0 ** rng.integers(-12, -9, (tl.N, nq)), jnp.bfloat16)
    moves = tl._moves()
    xa = jnp.asarray(rng.standard_normal((tl.N, t, H)) * 0.3, jnp.bfloat16)
    res = jnp.broadcast_to(jnp.asarray(rng.standard_normal((1, t, H)), jnp.bfloat16), (tl.N, t, H))
    mesh = Mesh(np.array(jax.devices()[:tl.N]), ("x",))
    rep = ("norm_w", "gate_w", "bias")
    cn = list(common)

    def body(xa, res, w13, s13, w2, s2, wq, sq, nw2, *cw):
        c = {k: (v if k in rep else v[0]) for k, v in zip(cn, cw)}
        args = (xa[0], res[0], c["norm_w"], c["gate_w"], c["bias"], c["sh_w1"], c["sh_s1"], c["sh_w2"], c["sh_s2"],
                w13[0], s13[0], w2[0], s2[0], moves, jnp.int32(1))
        q, rn = epl.ep_moe(*args, qkv_next=(nw2, wq[0], sq[0]), n=tl.N, rank_axis="x", num_experts=tl.E,
                           local=tl.LOCAL, groups=tl.G, chunk=256, interpret=True, ar=ar, ar_tab=tab, overlap=overlap)
        return q[None], rn[None]

    cspecs = [P() if k in rep else P("x") for k in cn]
    return [np.asarray(a.astype(jnp.float32)) for a in jax.jit(jax.shard_map(
        body, mesh=mesh, in_specs=(P("x"),) * 8 + (P(),) + tuple(cspecs), out_specs=(P("x"),) * 2,
        check_vma=False))(xa, res, ep["w13"], ep["s13"], ep["w2"], ep["s2"], wq, sq, nw2, *common.values())]


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("t,ar", [(16, "hier_full"), (32, "hier_full"), (64, "rh_i8q1@2")])
def test_ep_moe_qkvn_col_passes_bitwise(monkeypatch, t, ar, late):
    monkeypatch.setenv("MKB_QKVN_LATE", "1" if late else "0")
    q0, r0 = _qkvn(t, ar, "a,d,e,h")
    q1, r1 = _qkvn(t, ar, "a,c,d,e,h")
    assert np.abs(q0).sum() > 0
    assert np.array_equal(r1.view(np.uint32), r0.view(np.uint32))
    assert np.array_equal(q1.view(np.uint32), q0.view(np.uint32))
