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
"""The GQA DCP attention's remote-DMA collectives (`dcp_merge`) in interpret
mode over 8 CPU devices on the ``(lane, dcp)`` mesh (2 lanes x DCP 4):
`dcp_gather_heads` bit for bit `lax.all_gather`; `dcp_exchange_merge` against a
float64 oracle and against the XLA path it replaces (LSE all-gather, f32
weighting, reduce-scatter, bf16 round, `merge_attn_results`), on rows where a
rank owns no cached tokens (NaN partial, -inf LSE), padded rows (every LSE
-inf) and large LSEs."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import dcp_merge  # noqa: E402

LANES, DCP = 2, 4
H, D = 2, 256
BF16 = jnp.bfloat16


@pytest.fixture
def mesh():
    if len(jax.devices()) < LANES * DCP:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    return Mesh(
        np.array(jax.devices()[: LANES * DCP]).reshape(LANES, DCP), ("lane", "dcp")
    )


def _inputs(t, seed):
    """Per-device [lanes, dcp, ...] inputs, bf16 as the RPA passes return them:
    cache partial [T, DCP * H, D] and LSEs, new-token partial and LSEs."""
    rng = np.random.default_rng(seed)
    ctx_out = rng.standard_normal((LANES, DCP, t, DCP * H, D)).astype(np.float32)
    ctx_lse = rng.uniform(-4, 12, (LANES, DCP, t, DCP * H)).astype(np.float32)
    new_out = rng.standard_normal((LANES, DCP, t, H, D)).astype(np.float32)
    new_lse = rng.uniform(-4, 4, (LANES, DCP, t, H)).astype(np.float32)
    # Row 1: rank 1 owns none of the cached tokens (the kernel leaves a NaN
    # partial and a -inf LSE). Row 2: padding, nothing anywhere.
    ctx_out[:, 1, 1] = np.nan
    ctx_lse[:, 1, 1] = -np.inf
    ctx_lse[:, :, 2] = -np.inf
    new_lse[:, :, 2] = -np.inf
    # Row 3: large LSEs (long contexts with peaked scores).
    ctx_lse[:, :, 3] += 70.0
    new_lse[:, :, 3] += 75.0
    return [jnp.asarray(x).astype(BF16) for x in (ctx_out, ctx_lse, new_out, new_lse)]


def _run(mesh, xs, fn):
    spec = P("lane", "dcp")
    ranks = jnp.broadcast_to(jnp.arange(DCP, dtype=jnp.int32), (LANES, DCP))

    def body(rank, *xs):
        return fn(rank[0, 0], *[x[0, 0] for x in xs])[None, None]

    f = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=(spec,) * (1 + len(xs)),
        out_specs=spec,
        check_vma=False,
    )
    return np.asarray(jax.jit(f)(ranks, *xs).astype(jnp.float32))


def _pallas_merge(mesh, xs):
    """dcp_exchange_merge with each device's static rank, as the jax_op
    builds it per process: one program per rank, dispatched by rank."""

    def fn(rank, *xs):
        branches = [
            lambda *a, r=r: dcp_merge.dcp_exchange_merge(
                *a, rank=r, axis="dcp", interpret=True
            )
            for r in range(DCP)
        ]
        return jax.lax.switch(rank, branches, *xs)

    return _run(mesh, xs, fn)


def _xla_merge(mesh, xs):
    """The path the exchange replaces (cp_lse_ag_out_rs + merge_attn_results)."""

    def fn(rank, ctx_out, ctx_lse, new_out, new_lse):
        lse = ctx_lse.astype(jnp.float32)
        lses = jax.lax.all_gather(lse, "dcp", axis=0)
        merged_lse = jax.nn.logsumexp(lses, axis=0)
        weight = jnp.exp(lse - merged_lse)[..., None]
        weighted = ctx_out.astype(jnp.float32) * weight
        weighted = jnp.where(weight > 0, weighted, 0.0)
        ctx = jax.lax.psum_scatter(weighted, "dcp", scatter_dimension=1, tiled=True)
        ctx = ctx.astype(BF16)
        ctx_l = jax.lax.dynamic_slice_in_dim(merged_lse, rank * H, H, axis=1)
        nl = new_lse.astype(jnp.float32)
        m = jnp.maximum(ctx_l, nl)
        m_safe = jnp.where(jnp.isfinite(m), m, 0.0)
        ea, eb = jnp.exp(ctx_l - m_safe), jnp.exp(nl - m_safe)
        norm = ea + eb
        norm = jnp.where(norm > 0, norm, 1.0)
        a = jnp.nan_to_num(ctx.astype(jnp.float32), nan=0.0, posinf=0.0, neginf=0.0)
        b = jnp.nan_to_num(new_out.astype(jnp.float32), nan=0.0, posinf=0.0, neginf=0.0)
        out = (ea[..., None] * a + eb[..., None] * b) / norm[..., None]
        return out.astype(BF16)

    return _run(mesh, xs, fn)


def _oracle(xs):
    """float64 merge of the bf16 inputs: [lanes, dcp, T, H, D]."""
    ctx_out, ctx_lse, new_out, new_lse = (np.asarray(x, np.float64) for x in xs)
    lanes, ranks, t = ctx_out.shape[:3]
    out = np.zeros((lanes, ranks, t, H, D))
    for lane in range(lanes):
        for d in range(ranks):
            heads = slice(d * H, (d + 1) * H)
            parts = [ctx_out[lane, r, :, heads] for r in range(ranks)]
            lses = [ctx_lse[lane, r, :, heads] for r in range(ranks)]
            parts.append(new_out[lane, d])
            lses.append(new_lse[lane, d])
            lses = np.stack(lses)  # [R + 1, T, H]
            m = np.max(lses, axis=0)
            m = np.where(np.isfinite(m), m, 0.0)
            w = np.exp(lses - m)  # exp(-inf) = 0
            norm = w.sum(0)
            norm = np.where(norm > 0, norm, 1.0)
            acc = sum(
                np.where(w[i][..., None] > 0, w[i][..., None] * np.nan_to_num(p), 0.0)
                for i, p in enumerate(parts)
            )
            out[lane, d] = acc / norm[..., None]
    return out


def _ulps(got, want):
    """Error in units of bf16's spacing at each expected value, with an f32
    cancellation floor: the merge sums partials of the row's magnitude, so an
    entry near zero carries f32 rounding of that size (2**-20 of the row)."""
    spacing = np.exp2(np.floor(np.log2(np.maximum(np.abs(want), 2.0**-100))) - 7)
    floor = 2.0**-20 * np.abs(want).max(-1, keepdims=True)
    return np.maximum(np.abs(got - want) - floor, 0.0) / spacing


def _row_err(got, want):
    """Max |got - want| per (token, head) row over that row's max |want|."""
    scale = np.maximum(np.abs(want).max(-1), 2.0**-100)
    return np.abs(got - want).max(-1) / scale


@pytest.mark.parametrize("t", [64, 128])
def test_exchange_merge_matches_oracle_and_xla_path(mesh, t):
    xs = _inputs(t, t)
    got = _pallas_merge(mesh, xs)
    old = _xla_merge(mesh, xs)
    want = _oracle(xs)
    assert np.all(np.isfinite(got))
    np.testing.assert_array_equal(got[:, :, 2], 0.0)  # padded row
    # One rounding to bf16: every element within half a spacing (plus f32 slack).
    assert _ulps(got, want).max() <= 0.51
    # The XLA path rounds the cache merge to bf16 before the new-token merge,
    # so it is no closer to the oracle than this one, and within a few bf16
    # spacings of each row's largest value.
    assert _row_err(old, want).max() >= _row_err(got, want).max()
    assert _row_err(old, want).max() <= 2.0**-6


@pytest.mark.parametrize("t,n_valid", [(64, 4), (64, 36), (64, 0), (128, 68)])
def test_exchange_merge_valid_rows(mesh, t, n_valid):
    """With the step's token count, the valid rows match the oracle and the
    padding rows are zero: partial buckets of the 64- and 128-token buckets
    and no valid row."""
    xs = _inputs(t, n_valid + t)
    nv = jnp.full((LANES, DCP, 1), n_valid, jnp.int32)

    def fn(rank, *xs):
        *xs, nv = xs
        branches = [
            lambda *a, r=r: dcp_merge.dcp_exchange_merge(
                *a[:4], rank=r, axis="dcp", n_valid=a[4], interpret=True
            )
            for r in range(DCP)
        ]
        return jax.lax.switch(rank, branches, *xs, nv)

    got = _run(mesh, [*xs, nv], fn)
    want = _oracle(xs)
    assert np.all(np.isfinite(got))
    if n_valid:
        assert _ulps(got[:, :, :n_valid], want[:, :, :n_valid]).max() <= 0.51
    np.testing.assert_array_equal(got[:, :, n_valid:], 0.0)


def test_exchange_merge_rejects_unaligned_rows(mesh):
    """The merge's lane layout needs a multiple of 128 rows."""
    with pytest.raises(ValueError, match="multiple of 128"):
        _pallas_merge(mesh, _inputs(8, 2))


def test_exchange_merge_catches_head_order(mesh):
    """Positive control: partials whose head axis is read rank-minor (heads
    [h0 of every rank, h1 of every rank]) instead of rank-major fail the
    oracle."""
    xs = _inputs(64, 1)
    ctx_out = xs[0]
    shape = ctx_out.shape
    swapped = ctx_out.reshape(*shape[:3], H, DCP, D).swapaxes(3, 4).reshape(shape)
    got = _pallas_merge(mesh, [swapped, *xs[1:]])
    assert _row_err(got, _oracle(xs)).max() > 0.1


def test_gather_heads_matches_xla(mesh):
    t = 64
    rng = np.random.default_rng(7)
    q = jnp.asarray(rng.standard_normal((LANES, DCP, t, H, D)), BF16)

    def pallas(rank, q):
        branches = [
            lambda q, r=r: dcp_merge.dcp_gather_heads(q, r, "dcp", interpret=True)
            for r in range(DCP)
        ]
        return jax.lax.switch(rank, branches, q)

    got = _run(mesh, [q], pallas)
    want = _run(
        mesh, [q], lambda rank, q: jax.lax.all_gather(q, "dcp", axis=1, tiled=True)
    )
    assert np.array_equal(got, want)


@pytest.mark.parametrize("n_valid", [3, 40])
def test_gather_heads_valid_rows(mesh, n_valid):
    """With the step's token count, the valid rows equal XLA's gather."""
    t = 64
    rng = np.random.default_rng(n_valid)
    q = jnp.asarray(rng.standard_normal((LANES, DCP, t, H, D)), BF16)
    nv = jnp.full((LANES, DCP, 1), n_valid, jnp.int32)

    def pallas(rank, q, nv):
        branches = [
            lambda q, nv, r=r: dcp_merge.dcp_gather_heads(
                q, r, "dcp", n_valid=nv, interpret=True
            )
            for r in range(DCP)
        ]
        return jax.lax.switch(rank, branches, q, nv)

    got = _run(mesh, [q, nv], pallas)
    want = _run(
        mesh, [q], lambda rank, q: jax.lax.all_gather(q, "dcp", axis=1, tiled=True)
    )
    assert np.array_equal(got[:, :, :n_valid], want[:, :, :n_valid])


def test_sharded_forms_run_as_jax_op_bodies():
    """The global-form functions the jax_ops wrap, called positionally with
    their annotated signature, on a mesh whose DCP axis has one rank (a
    static rank per process, as the ops build it): shapes and the identity
    merge of one rank."""
    import inspect

    if len(jax.devices()) < 8:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    mesh = Mesh(np.array(jax.devices()[:8]).reshape(8, 1), ("lane", "dcp"))
    gather = dcp_merge.sharded_gather_heads(mesh, 0, "dcp", interpret=True)
    merge = dcp_merge.sharded_exchange_merge(mesh, 0, "dcp", interpret=True)
    for fn in (gather, merge):
        sig = inspect.signature(fn)
        assert all(p.annotation is jax.Array for p in sig.parameters.values())
        assert sig.return_annotation is jax.Array
    t = 64
    rng = np.random.default_rng(3)
    q = jnp.asarray(rng.standard_normal((t, H, D)), BF16)
    nv = jnp.array([40], jnp.int32)
    got = jax.jit(gather)(q, nv)
    assert got.shape == (t, H, D)
    assert np.array_equal(np.asarray(got)[:40], np.asarray(q)[:40])
    ctx_out = jnp.asarray(rng.standard_normal((t, H, D)), BF16)
    ctx_lse = jnp.zeros((t, H), BF16)
    new_out = jnp.asarray(rng.standard_normal((t, H, D)), BF16)
    new_lse = jnp.full((t, H), -jnp.inf, BF16)
    out = np.asarray(jax.jit(merge)(ctx_out, ctx_lse, new_out, new_lse, nv))
    assert out.shape == (t, H, D)
    np.testing.assert_array_equal(out[:40], np.asarray(ctx_out)[:40])
    np.testing.assert_array_equal(out[40:], 0.0)
