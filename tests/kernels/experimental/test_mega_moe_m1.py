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
"""Kernel A call-overhead options in Pallas TPU interpret mode over 8 CPU devices: rank_axis (rank from the device
id, no scalar-prefetch operand) and the x2 timing probe (two MoE tails in one call) are bitwise against the
default call; faults the comparison must catch (a zeroed shared expert, a mutated second layer).

Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import functools
import os
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from test_mega_moe_kernel import H, N, _weights  # noqa: E402

F32, BF16 = jnp.float32, jnp.bfloat16
NAMES = ("norm_w", "gate_w", "bias", "sh_w1", "sh_s1", "sh_w2", "sh_s2", "tw", "ts")
REP = ("norm_w", "gate_w", "bias")


@pytest.fixture(autouse=True)
def interpret(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    monkeypatch.setattr(mk, "SHARED_CK", 256)
    monkeypatch.setattr(mk, "SHARED_CN", 512)
    mk._build.cache_clear()
    yield
    mk._build.cache_clear()


def _inputs(t, seed):
    rng = np.random.default_rng(seed)
    xa = jnp.asarray(rng.standard_normal((N, t, H)) * 0.3, BF16)
    res = jnp.asarray(rng.standard_normal((1, t, H)), BF16)
    return xa, jnp.broadcast_to(res, (N, t, H))


def _per_rank(fn, t, wts_list, inputs):
    """fn(xas, ress, ws, rank) per rank under shard_map over ("x",); returns (out, residual) as f32 numpy."""
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    ranks = jnp.arange(N, dtype=jnp.int32).reshape(N, 1)
    nl = len(wts_list)

    def body(ranks, *flat):
        xas, ress = flat[:nl], flat[nl:2 * nl]
        ws = []
        for i in range(nl):
            w = flat[2 * nl + i * len(NAMES):2 * nl + (i + 1) * len(NAMES)]
            ws.append([w[j] if NAMES[j] in REP else w[j][0] for j in range(len(NAMES))])
        out, rn = fn([x[0] for x in xas], [r[0] for r in ress], ws, ranks[0])
        return out[None], rn[None]

    specs = [P("x")] * (1 + 2 * nl) + [P() if nm in REP else P("x") for _ in range(nl) for nm in NAMES]
    f = jax.shard_map(body, mesh=mesh, in_specs=tuple(specs), out_specs=(P("x"), P("x")), check_vma=False)
    args = [ranks, *[x for x, _ in inputs], *[r for _, r in inputs],
            *[w[nm] for w in wts_list for nm in NAMES]]
    return [np.asarray(a.astype(F32)) for a in jax.jit(f)(*args)]


def _one(xa, res, w, rank, **kw):
    return mk.mega_moe(xa, res, *w, rank, n=N, interpret=True, **kw)


@pytest.mark.parametrize("t", [8, 5])
def test_rank_axis_bitwise(t):
    wts = _weights(0)
    inp = [_inputs(t, 1)]
    base = _per_rank(lambda x, r, w, rk: _one(x[0], r[0], w[0], rk), t, [wts], inp)
    got = _per_rank(lambda x, r, w, rk: _one(x[0], r[0], w[0], rk, rank_axis="x", copts=("sdb", "dsc")),
                    t, [wts], inp)
    for a, b in zip(got, base):
        np.testing.assert_array_equal(a, b)
    # Fault: the same rank_axis call with the shared expert zeroed -> the comparison turns red. (A wrong rank
    # operand cannot be the fault: the all-reduce's semaphore protocol deadlocks on a non-identity rank map.)
    bad = _per_rank(lambda x, r, w, rk: _one(x[0], r[0], w[0], rk, rank_axis="x", mutate="shared_off"),
                    t, [wts], inp)
    assert not np.array_equal(bad[0], base[0])


def _two_calls(x, r, w, rk, **kw):
    out1, _ = _one(x[0], r[0], w[0], rk, **kw)
    d = out1 * jnp.asarray(1e-30, BF16)  # the x2 kernel's glue, rounded to bf16 as there
    return _one(x[1] + d, r[1] + d, w[1], rk, **kw)


@pytest.mark.parametrize("t", [8, 5])
def test_x2_bitwise_vs_two_calls(t):
    w1, w2 = _weights(0), _weights(3)
    inp = [_inputs(t, 1), _inputs(t, 2)]
    want = _per_rank(_two_calls, t, [w1, w2], inp)

    def x2(x, r, w, rk, **kw):
        return _one(x[0], r[0], w[0], rk, second=(x[1], r[1], *w[1], None), **kw)

    got = _per_rank(x2, t, [w1, w2], inp)
    for a, b in zip(got, want):
        np.testing.assert_array_equal(a, b)
    got_ax = _per_rank(functools.partial(x2, rank_axis="x"), t, [w1, w2], inp)
    for a, b in zip(got_ax, want):
        np.testing.assert_array_equal(a, b)
    # Fault: every expert takes the next slot's routing weight in both layers -> the x2 output moves.
    bad = _per_rank(functools.partial(x2, mutate="gcol_stale"), t, [w1, w2], inp)
    assert not np.array_equal(bad[0], want[0])
