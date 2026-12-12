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
"""Kernel A's qkvn epilogue (the next layer's residual add + Gemma RMSNorm + qkv projection, overlapped with the
second all-reduce's all-gather) in Pallas TPU interpret mode over 8 CPU devices.

Against the served composition (default Kernel A call, then the bf16 add, the f32 Gemma RMSNorm and the
split-e4m3 qkv_proj): the next residual is bitwise; the qkv is held to a float64 oracle at least as tightly as the
served split-e4m3 path is. A dropped norm weight (mutation) must fail the same check.

Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import os
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier_ar  # noqa: E402
from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh_ar  # noqa: E402
from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk  # noqa: E402
from vllm_torchtpu.models.minimax_m3.fp8_split import split_e4m3_matmul  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from test_mega_moe_kernel import H, N, _Dev, _weights  # noqa: E402

F32, BF16 = jnp.float32, jnp.bfloat16
NAMES = ("norm_w", "gate_w", "bias", "sh_w1", "sh_s1", "sh_w2", "sh_s2", "tw", "ts")
REP = ("norm_w", "gate_w", "bias", "nw2")
NQ = 384
EPS2 = 1e-6


@pytest.fixture(autouse=True)
def interpret(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    monkeypatch.setattr(mk, "SHARED_CK", 256)
    monkeypatch.setattr(mk, "SHARED_CN", 512)
    monkeypatch.setattr(mk, "QKV_CN", 128)  # three column blocks per chunk
    mk._build.cache_clear()
    yield
    mk._build.cache_clear()


def _next(seed=7):
    rng = np.random.default_rng(seed)
    return dict(nw2=jnp.asarray(1 + 0.1 * rng.standard_normal(H), F32),
                wq=jnp.asarray(rng.standard_normal((N, H, NQ)) * 64).astype(jnp.float8_e4m3fn),
                sq=jnp.asarray(2.0 ** rng.integers(-12, -9, (N, NQ)), BF16))


def _run(t, wts, nxt, seed=1, both=None, **kw):
    """Per rank: (default out, default residual, qkvn qkv, qkvn residual) as f32 numpy [N, t, ...]. both: extra
    mega_moe kwargs of both calls (e.g. hier); kw: of the qkvn call only."""
    both = both or {}
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    rng = np.random.default_rng(seed)
    xa = jnp.asarray(rng.standard_normal((N, t, H)) * 0.3, BF16)
    res = jnp.broadcast_to(jnp.asarray(rng.standard_normal((1, t, H)), BF16), (N, t, H))
    ranks = jnp.arange(N, dtype=jnp.int32).reshape(N, 1)
    names = NAMES + ("nw2", "wq", "sq")

    def body(xa, res, rank, *w):
        w = [w[i] if nm in REP else w[i][0] for i, nm in enumerate(names)]
        base, (nw2, wq, sq) = w[:len(NAMES)], w[len(NAMES):]
        out, rn = mk.mega_moe(xa[0], res[0], *base, rank, n=N, interpret=True, wdma=True, **both)
        qkv, rnext = mk.mega_moe(xa[0], res[0], *base, rank, n=N, interpret=True, wdma=True,
                                 qkv_next=(nw2, wq, sq, EPS2), **both, **kw)
        return out[None], rn[None], qkv[None], rnext[None]

    specs = [P("x")] * 3 + [P() if nm in REP else P("x") for nm in names]
    f = jax.shard_map(body, mesh=mesh, in_specs=tuple(specs), out_specs=(P("x"),) * 4, check_vma=False)
    outs = jax.jit(f)(xa, res, ranks, *[wts[nm] for nm in NAMES], *[nxt[nm] for nm in ("nw2", "wq", "sq")])
    return [np.asarray(a.astype(F32)) for a in outs]


def _served(out, rn, nxt):
    """The served chain per rank: bf16 add, f32 Gemma RMSNorm (weight already + 1), split-e4m3 qkv_proj; and the
    float64 oracle of the same qkv."""
    served, oracle, rnext = [], [], []
    for r in range(N):
        x = jnp.asarray(out[r], BF16) + jnp.asarray(rn[r], BF16)
        rnext.append(np.asarray(x.astype(F32)))
        xf = x.astype(F32)
        xn = (xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS2) * nxt["nw2"]).astype(BF16)
        served.append(np.asarray(split_e4m3_matmul(xn, nxt["wq"][r], nxt["sq"][r]).astype(F32)))
        x64 = np.asarray(xf, np.float64)
        n64 = x64 / np.sqrt((x64 * x64).mean(-1, keepdims=True) + EPS2) * np.asarray(nxt["nw2"], np.float64)
        w64 = np.asarray(nxt["wq"][r].astype(F32), np.float64) * np.asarray(nxt["sq"][r].astype(F32), np.float64)
        oracle.append(n64 @ w64)
    return np.stack(served), np.stack(oracle), np.stack(rnext)


def _rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


@pytest.mark.parametrize("t", [8, 5, 16, 24, 32])
def test_qkvn_matches_served_chain(t):
    wts, nxt = _weights(), _next()
    out, rn, qkv, rnext = _run(t, wts, nxt)
    served, oracle, want_rnext = _served(out, rn, nxt)
    assert np.array_equal(rnext, want_rnext), "next residual must be the served bf16 add, bitwise"
    e_got, e_srv = _rel(qkv, oracle), _rel(served, oracle)
    print({"t": t, "qkvn_vs_oracle": e_got, "served_vs_oracle": e_srv, "qkvn_vs_served": _rel(qkv, served)})
    assert e_got <= max(1.5 * e_srv, 2e-3), (e_got, e_srv)
    assert _rel(qkv, served) < 1e-2


def _hier_spec(mode, lo=8):
    devs = [_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in range(N)]
    tab = rh_ar.layout_table(devs) if mk.rh_form(mode) is not None else hier_ar.layout_table(devs)
    return (tab, mode, lo, 64)


@pytest.mark.parametrize("t,mode", [(8, "full"), (16, "full"), (24, "full"), (32, "full"), (16, "ag"), (8, "rh"),
                                    (32, "rh"), (32, "rh_bf16@4"), (64, "rh_i8@2"), (64, "rh_i8rs@1")])
def test_qkvn_hier_matches_served_chain(t, mode):
    """qkvn over the two-level second all-reduce (hier): the default call with the same hier spec is the served
    composition's MoE output; the epilogue consumes the 8 chunks in the hier landing order (rh forms: the RH
    protocol's landing order, int8 modes included)."""
    wts, nxt = _weights(), _next()
    out, rn, qkv, rnext = _run(t, wts, nxt, both=dict(hier=_hier_spec(mode)))
    served, oracle, want_rnext = _served(out, rn, nxt)
    assert np.array_equal(rnext, want_rnext), "next residual must be the served bf16 add, bitwise"
    e_got, e_srv = _rel(qkv, oracle), _rel(served, oracle)
    print({"t": t, "mode": mode, "qkvn_vs_oracle": e_got, "served_vs_oracle": e_srv,
           "qkvn_vs_served": _rel(qkv, served)})
    assert e_got <= max(1.5 * e_srv, 2e-3), (e_got, e_srv)
    assert _rel(qkv, served) < 1e-2


def test_qkvn_hier_dropped_norm_weight_is_caught():
    wts, nxt = _weights(), _next()
    out, rn, qkv, _ = _run(16, wts, nxt, both=dict(hier=_hier_spec("full")), mutate="qkvn_norm_w")
    served, oracle, _ = _served(out, rn, nxt)
    assert _rel(qkv, oracle) > 1.5 * _rel(served, oracle) and _rel(qkv, served) >= 1e-2


def test_qkvn_dropped_norm_weight_is_caught():
    """Positive control: the same comparison fails when the kernel skips the next layer's norm weight."""
    wts, nxt = _weights(), _next()
    out, rn, qkv, _ = _run(8, wts, nxt, mutate="qkvn_norm_w")
    served, oracle, _ = _served(out, rn, nxt)
    assert _rel(qkv, oracle) > 1.5 * _rel(served, oracle) and _rel(qkv, served) >= 1e-2


def test_qkvn_refuses_one_shot_second_all_reduce():
    with pytest.raises(AssertionError, match="qkvn"):
        mk._build(N, 8, H, 16, 4, 256, 1, 1, 512, 3, 1e-6, 2.0, True, "bf16", False, False, None, "swigluoai",
                  jnp.dtype(F32), jnp.dtype(jnp.float4_e2m1fn), jnp.dtype(jnp.float8_e4m3fn), True,
                  ar_shot=2, nq=NQ)


def test_qkvn_rh_dropped_norm_weight_is_caught():
    wts, nxt = _weights(), _next()
    out, rn, qkv, _ = _run(16, wts, nxt, both=dict(hier=_hier_spec("rh_bf16@2")), mutate="qkvn_norm_w")
    served, oracle, _ = _served(out, rn, nxt)
    assert _rel(qkv, oracle) > 1.5 * _rel(served, oracle) and _rel(qkv, served) >= 1e-2
