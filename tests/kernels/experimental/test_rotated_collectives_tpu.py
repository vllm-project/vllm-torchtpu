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
"""rotated_collectives on the 8 TPU cores of a 2x2x1 slice (a pipeline stage's
2x2 plane of chips), compiled, against XLA's collectives, at the shapes the
consumers run: the prefill split's [T, 6144] bf16 reduce-scatter and all-gather
(T 512, 2048, 4096), its fp8 + bf16 latent all-gather, the fused o_proj
reduce-scatter, and the DCP log-sum-exp merge reduce-scatter. The mesh lists
the cores out of order.

Gathers are checked bit for bit against ``lax.all_gather``; reduce-scatters of
integer-valued blocks (exact in bf16 at every partial sum) bit for bit against
the exact sum, and of normal blocks within bf16 rounding of the float32 sum.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.experimental import lse_reduce_scatter as lrs
from vllm_torchtpu.kernels.experimental import rotated_collectives as rc

pytestmark = pytest.mark.multichip

N = 8
AXIS = "d"
HIDDEN = 6144
F8 = jnp.float8_e4m3fn


@pytest.fixture(scope="module")
def plane():
    """(mesh over the 8 cores out of order, its places)."""
    devices = jax.devices()
    if devices[0].platform != "tpu" or len(devices) != N:
        pytest.skip("requires the 8 TPU cores of a 2x2x1 slice")
    order = np.random.default_rng(0).permutation(N)
    mesh = Mesh(np.asarray(devices)[order], (AXIS,))
    places = [(tuple(d.coords), d.core_on_chip) for d in mesh.devices]
    assert rc.Layout(places).cores == N
    return mesh, places


def _run(mesh, body, *args):
    spec = P(AXIS)
    put = [
        jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec))
        for a in (np.arange(N, dtype=np.int32), *args)
    ]
    fn = jax.jit(
        jax.shard_map(
            lambda r, *xs: jax.tree.map(
                lambda y: y[None], body(r, *(x[0] for x in xs))
            ),
            mesh=mesh,
            in_specs=(spec,) * len(put),
            out_specs=spec,
            check_vma=False,
        )
    )
    return jax.tree.map(np.asarray, fn(*put))


def _bits(a):
    return np.asarray(a).view(np.uint8)


@pytest.mark.parametrize("tokens", [512, 2048, 4096])
def test_reduce_scatter(plane, tokens):
    mesh, places = plane
    table = jnp.asarray(rc.peer_table(places, "reduce_scatter"))
    rng = np.random.default_rng(tokens)

    def body(r, x):
        return (
            rc.reduce_scatter(x, r, table, axis=AXIS),
            lax.psum_scatter(x.astype(jnp.float32), AXIS, tiled=True),
            lax.psum_scatter(x, AXIS, tiled=True),
        )

    ints = rng.integers(-8, 9, (N, tokens, HIDDEN)).astype(jnp.bfloat16)
    got, exact, _ = _run(mesh, body, ints)
    assert np.array_equal(_bits(got), _bits(exact.astype(jnp.bfloat16)))

    x = rng.standard_normal((N, tokens, HIDDEN)).astype(jnp.bfloat16)
    got, exact, xla = _run(mesh, body, x)
    err = np.abs(got.astype(np.float32) - exact).max()
    xla_err = np.abs(xla.astype(np.float32) - exact).max()
    print(f"RS T={tokens}: max |rotated - f32| {err:.4g}, XLA bf16 {xla_err:.4g}")
    # 8 terms of |x| < ~5: every partial rounds at most half an ulp of 2^5.
    assert err <= 3 * 2.0**-3


@pytest.mark.parametrize("tokens", [512, 2048, 4096])
def test_all_gather(plane, tokens):
    mesh, places = plane
    table = jnp.asarray(rc.peer_table(places, "all_gather"))
    x = np.random.default_rng(tokens).standard_normal((N, tokens // N, HIDDEN))

    def body(r, x):
        return (
            rc.all_gather(x, r, table, axis=AXIS),
            lax.all_gather(x, AXIS, tiled=True),
        )

    got, want = _run(mesh, body, x.astype(jnp.bfloat16))
    assert np.array_equal(_bits(got), _bits(want))


@pytest.mark.parametrize("tokens, chunks", [(512, 1), (4096, 2)])
def test_all_gather_many_chunks(plane, tokens, chunks):
    """The prefill split's latent all-gather: fp8 q latent and a bf16 block."""
    mesh, places = plane
    table = jnp.asarray(rc.peer_table(places, "all_gather"))
    rng = np.random.default_rng(1)
    rows = tokens // N
    chunk = rows // chunks
    q = rng.standard_normal((N, rows, 1536)).astype(F8)
    rest = rng.standard_normal((N, rows, 640)).astype(jnp.bfloat16)

    def body(r, q, rest):
        got = rc.all_gather_many_chunks((q, rest), r, table, axis=AXIS, chunk=chunk)
        want = tuple(
            jnp.concatenate(
                [
                    lax.all_gather(a[c : c + chunk], AXIS, tiled=True)
                    for c in range(0, rows, chunk)
                ]
            )
            for a in (q, rest)
        )
        return got, want

    (gq, gr), (wq, wr) = _run(mesh, body, q, rest)
    assert np.array_equal(_bits(gq), _bits(wq))
    assert np.array_equal(_bits(gr), _bits(wr))


@pytest.mark.parametrize("tokens, k", [(2048, 1024), (4096, 1024)])
def test_matmul_reduce_scatter(plane, tokens, k):
    """The fused o_proj: the projection, then the reduce-scatter, bit for bit."""
    mesh, places = plane
    if not rc.matmul_reduce_scatter_supports(tokens, k, HIDDEN, F8, cores=N):
        pytest.skip(f"[{tokens}, {k}] x [{k}, {HIDDEN}] is not in VMEM")
    table = jnp.asarray(rc.peer_table(places, "reduce_scatter"))
    rng = np.random.default_rng(2)
    w_q = np.broadcast_to(rng.integers(-3, 4, (k, HIDDEN)).astype(F8), (N, k, HIDDEN))
    w_s = np.broadcast_to(2.0 ** rng.integers(-4, 1, HIDDEN), (N, HIDDEN))

    def body(r, x_q, x_s, w_q, w_s):
        fused = rc.matmul_reduce_scatter(x_q, x_s, w_q, w_s, r, table, axis=AXIS)
        y = jnp.dot(
            x_q.astype(jnp.float32),
            w_q.astype(jnp.float32),
            precision=lax.Precision.HIGHEST,
        )
        partial = (y * x_s * w_s).astype(jnp.bfloat16)
        return fused, rc.reduce_scatter(partial, r, table, axis=AXIS)

    fused, separate = _run(
        mesh,
        body,
        rng.integers(-3, 4, (N, tokens, k)).astype(F8),
        (2.0 ** rng.integers(-8, -4, (N, tokens, 1))).astype(np.float32),
        w_q,
        w_s.astype(np.float32),
    )
    assert np.array_equal(_bits(fused), _bits(separate))


def test_lse_merge_reduce_scatter(plane):
    """The DCP merge at a served bucket: 1,024 tokens of 64 heads, latent 512,
    V 256, fp8 W_UV with a scale; within 6 bf16 ulps of the largest live term
    of the float64 softmax merge of the bf16 projections."""
    mesh, places = plane
    t, H, C, V = 1024, 64, 512, 256
    assert lrs.chunks_supports(t, H, C, V, 1, cores=N)
    table = jnp.asarray(rc.peer_table(places, "reduce_scatter"))
    rng = np.random.default_rng(3)
    o = rng.standard_normal((N, t, H, C)).astype(jnp.bfloat16)
    w = (rng.standard_normal((H, C, V)) * 0.05).astype(F8)
    scale = (rng.random((H, V)) + 0.5).astype(np.float32)
    lse = (rng.standard_normal((N, t, H)) * 3 + 20).astype(np.float32)
    lse[rng.random((N, t, H)) < 0.15] = -np.inf

    def body(r, o, lse, w, scale):
        span = t // 4
        parts = tuple(o[c * span : (c + 1) * span] for c in range(4))
        merged = lrs.lse_matmul_reduce_scatter_chunks(
            parts, w, scale, lse, r, table, axis=AXIS
        )
        proj = (
            jnp.einsum(
                "thc,hcv->htv",
                o.astype(jnp.float32),
                w.astype(jnp.float32),
                precision=lax.Precision.HIGHEST,
            )
            * scale[:, None, :]
        ).astype(jnp.bfloat16)
        return merged, proj

    got, proj = _run(
        mesh,
        body,
        o,
        lse,
        np.broadcast_to(w, (N, H, C, V)),
        np.broadcast_to(scale, (N, H, V)),
    )
    proj = proj.astype(np.float64)
    lse = np.transpose(lse, (0, 2, 1)).astype(np.float64)
    top = lse.max(0)
    e = np.exp(lse - np.where(np.isfinite(top), top, 0.0))
    total = e.sum(0)
    weights = np.where(total > 0, e / np.where(total > 0, total, 1.0), 0.0)
    terms = np.where(weights[..., None] > 0, proj, 0.0)
    want = (terms * weights[..., None]).sum(0)
    hb = H // N
    worst = 0.0
    for core in range(N):
        heads = slice(core * hb, (core + 1) * hb)
        err = np.abs(got[core].astype(np.float64) - want[heads]) / (
            np.abs(terms[:, heads]).max(0) + 1e-30
        )
        worst = max(worst, float(np.nanmax(err)))
    print(f"LSE merge RS: worst error {worst / 2.0**-8:.2f} bf16 ulps")
    assert worst <= 6 * 2.0**-8


@pytest.mark.parametrize("kind", ["scatter", "gather"])
def test_prefill_split_ops_run_rotated_on_the_plane(plane, monkeypatch, kind):
    """TPU_PREFILL_SEQ_PARALLEL inside a pipeline stage: prefill_token_split's
    rotated reduce-scatter and all-gather (rotated_fn, what TokenSplit builds
    from the stage mesh's places) over the 8 cores, against token_fn's XLA
    ones, bit for bit (integer partials), with the rotated kernel called."""
    from vllm_torchtpu.layers.adapter import prefill_token_split as pts

    mesh, places = plane
    calls = []
    for name in ("reduce_scatter_chunks", "all_gather_chunks"):
        real = getattr(rc, name)

        def counted(*args, _real=real, _name=name, **kwargs):
            calls.append(_name)
            return _real(*args, **kwargs)

        monkeypatch.setattr(rc, name, counted)
    tokens = 2048
    rows = tokens if kind == "scatter" else tokens // N
    x = np.random.default_rng(4).integers(-16, 17, (N * rows, HIDDEN))
    x = jnp.asarray(x, jnp.bfloat16)
    rank = jnp.arange(N, dtype=jnp.int32).reshape(N, 1)
    rotated, _, _ = pts.rotated_fn(mesh, kind, places)
    xla, _, _ = pts.token_fn(mesh, kind)

    got = np.asarray(jax.jit(rotated)(x, rank))
    want = np.asarray(jax.jit(xla)(x))
    assert np.array_equal(_bits(got), _bits(want))
    want_call = "reduce_scatter_chunks" if kind == "scatter" else "all_gather_chunks"
    assert want_call in calls, calls
    print(f"SP_ROT8_PLANE {kind} T={tokens}: rotated kernel calls {calls}")
