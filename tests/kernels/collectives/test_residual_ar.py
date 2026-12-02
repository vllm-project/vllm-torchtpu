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
"""kernels/collectives/residual_ar.py (TPU_MINIMAX_M3_FUSED_RESIDUAL_AR and
its _QKV / _FOLD variants): the fused calls in interpret mode over 8 CPU
devices against the unfused reference math, and a deviceless tpu7x 2x2x1
compile at the MiniMax-M3 TP8 decode shapes."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import residual_ar as k  # noqa: E402

N = 8
EPS = 1e-6
H = 2048  # hidden: 8 lane-aligned column chunks of the exchange view


@pytest.fixture
def tpu7x(monkeypatch):
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )


def _mesh():
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    return Mesh(np.array(jax.devices()[:N]), ("x",))


def _run(body, *args):
    """body(*per-device args) under shard_map; every arg is rank-major."""
    mesh = _mesh()
    f = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("x"),) * len(args),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    return f(*args)


def _bf16(rng, *shape, scale=1.0):
    return jnp.asarray(rng.standard_normal(shape) * scale, jnp.bfloat16)


def _tile(v):
    """The same tensor on every rank, rank-major."""
    return jnp.concatenate([v] * N, axis=0)


def _ranks():
    return jnp.arange(N, dtype=jnp.int32).reshape(N, 1)


def _close(got, want, tol):
    got = np.asarray(jnp.asarray(got, jnp.float32))
    want = np.asarray(jnp.asarray(want, jnp.float32))
    scale = float(np.abs(want).max()) or 1.0
    assert np.isfinite(got).all()
    assert float(np.abs(got - want).max()) <= tol * scale


@pytest.mark.parametrize("m", [8, 24])
def test_ar_add_norm(tpu7x, m):
    rng = np.random.default_rng(m)
    x = _bf16(rng, N * m, H)  # per-rank partials
    res = _bf16(rng, m, H)
    nw = _bf16(rng, 1, H, scale=0.1)
    assert k.supported(m, H, N, 64)

    def body(x, res, nw, rank):
        normed, r = k.ar_add_norm(
            x, res, nw[0], rank, N, EPS, interpret=pltpu.InterpretParams()
        )
        want_n, want_r = k.reference_add_norm(lax.psum(x, "x"), res, nw[0], EPS)
        return jnp.stack([normed, r, want_n, want_r])[None]

    out = _run(body, x, _tile(res), _tile(nw), _ranks())[0]
    _close(out[1], out[3], 2**-7)
    _close(out[0], out[2], 2**-6)


@pytest.mark.parametrize("fold", [False, True])
def test_ar_add_norm_matmul(tpu7x, fold):
    m, nout = 16, 256
    rng = np.random.default_rng(3)
    x = _bf16(rng, N * m, H)
    res = _bf16(rng, m, H)
    nw = _bf16(rng, 1, H, scale=0.1)
    w = jnp.asarray(rng.standard_normal((H, nout)) * 0.5, jnp.float8_e4m3fn)
    s = jnp.asarray(2.0 ** rng.integers(-6, -3, (1, nout)), jnp.bfloat16)
    shape = (H, nout)
    assert (k.fold_supported if fold else k.qkv_supported)(m, H, N, 64, shape)

    def body(x, res, nw, w, s, rank):
        y, r = k.ar_add_norm_matmul(
            x,
            res,
            nw[0],
            w[:H],
            s[0],
            rank,
            N,
            EPS,
            fold=fold,
            interpret=pltpu.InterpretParams(),
        )
        normed, want_r = k.reference_add_norm(lax.psum(x, "x"), res, nw[0], EPS)
        want_y = k.reference_matmul(normed, w[:H], s[0])
        return y[None], r[None], want_y[None], want_r[None]

    f = jax.jit(
        jax.shard_map(
            body,
            mesh=_mesh(),
            in_specs=(P("x"),) * 6,
            out_specs=(P("x"),) * 4,
            check_vma=False,
        )
    )
    y, r, want_y, want_r = f(x, _tile(res), _tile(nw), _tile(w), _tile(s), _ranks())
    _close(r, want_r, 2**-7)
    _close(y, want_y, 2**-5 if fold else 2**-6)


def test_matmul_ar_norm(tpu7x):
    m, kk = 16, 256  # o_proj [K / TP, hidden] per rank
    rng = np.random.default_rng(5)
    a = _bf16(rng, N * m, kk)
    w = jnp.asarray(rng.standard_normal((N * kk, H)) * 0.5, jnp.float8_e4m3fn)
    s = jnp.asarray(2.0 ** rng.integers(-6, -3, (1, H)), jnp.bfloat16)
    res = _bf16(rng, m, H)
    nw = _bf16(rng, 1, H, scale=0.1)
    assert k.oproj_supported(m, H, N, 64, (kk, H))

    def body(a, w, s, res, nw, rank):
        o, r = k.matmul_ar_norm(
            a, w, s[0], res, nw[0], rank, N, EPS, interpret=pltpu.InterpretParams()
        )
        p = lax.psum(k.reference_matmul(a, w, s[0]), "x")
        want_o, want_r = k.reference_add_norm(p, res, nw[0], EPS)
        return o[None], r[None], want_o[None], want_r[None]

    f = jax.jit(
        jax.shard_map(
            body,
            mesh=_mesh(),
            in_specs=(P("x"),) * 6,
            out_specs=(P("x"),) * 4,
            check_vma=False,
        )
    )
    o, r, want_o, want_r = f(a, w, _tile(s), _tile(res), _tile(nw), _ranks())
    _close(r, want_r, 2**-6)
    _close(o, want_o, 2**-6)


def _tpu7x_mesh():
    from jax.experimental import topologies

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    return Mesh(np.array(topo.devices), ("x",))


# MiniMax-M3 at TP8: hidden 6144, qkv_proj [6144, 1536] per rank (with the
# index heads), o_proj [1024, 6144] per rank.
HS, QKV_N, OPROJ_K = 6144, 1536, 1024


@pytest.mark.parametrize("m", [8, 48])
@pytest.mark.parametrize("variant", ["norm", "qkv", "fold", "oproj"])
def test_compiles_for_tpu7x(tpu7x, m, variant):
    mesh = _tpu7x_mesh()
    sh = NamedSharding(mesh, P("x"))

    def spec(shape, dtype):
        return jax.ShapeDtypeStruct((N * shape[0], *shape[1:]), dtype, sharding=sh)

    rank = spec((1, 1), jnp.int32)
    res, nw = spec((m, HS), jnp.bfloat16), spec((1, HS), jnp.bfloat16)
    if variant == "oproj":
        assert k.oproj_supported(m, HS, N, 64, (OPROJ_K, HS))
        args = (
            spec((m, OPROJ_K), jnp.bfloat16),
            spec((OPROJ_K, HS), jnp.float8_e4m3fn),
            spec((1, HS), jnp.bfloat16),
            res,
            nw,
            rank,
        )

        def body(a, w, s, res, nw, rank):
            return k.matmul_ar_norm(a, w, s[0], res, nw[0], rank[0], N, EPS)
    elif variant == "norm":
        args = (spec((m, HS), jnp.bfloat16), res, nw, rank)

        def body(x, res, nw, rank):
            return k.ar_add_norm(x, res, nw[0], rank[0], N, EPS)
    else:
        fold = variant == "fold"
        shape = (HS, QKV_N)
        assert (k.fold_supported if fold else k.qkv_supported)(m, HS, N, 64, shape)
        args = (
            spec((m, HS), jnp.bfloat16),
            res,
            nw,
            spec(shape, jnp.float8_e4m3fn),
            spec((1, QKV_N), jnp.bfloat16),
            rank,
        )

        def body(x, res, nw, w, s, rank):
            return k.ar_add_norm_matmul(
                x, res, nw[0], w, s[0], rank[0], N, EPS, fold=fold
            )

    f = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("x"),) * len(args),
            out_specs=(P("x"), P("x")),
            check_vma=False,
        )
    )
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        f.lower(*args).compile()
