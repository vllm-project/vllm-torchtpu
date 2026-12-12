# SPDX-License-Identifier: Apache-2.0
"""MKB head stage (mkb/head_stage.py) vs the served decode head composition per rank (head_stage.served_head:
ir_ops fused_add_rms_norm in jnp -> index_select -> the served kernels/fp8_lm_head Pallas kernel -> vocab
all-gather -> truncation). Pallas TPU interpret over 8 CPU devices; bitwise, plus negative controls.
Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb import head_stage as HS  # noqa: E402

N, H, VS, BV = 8, 256, 400, 128
F32, BF16, E4M3 = jnp.float32, jnp.bfloat16, jnp.float8_e4m3fn


@pytest.fixture(autouse=True)
def _need_devices(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    from vllm_torchtpu.kernels import fp8_lm_head
    # The served kernel's vocab tile at the test's size (served: BLOCK_V = HeadGeom.bv = 1792): XLA:CPU's dot
    # accumulates differently per output width, so the twin compares tile for tile as on TPU.
    monkeypatch.setattr(fp8_lm_head, "BLOCK_V", BV)


def _inputs(t, r, seed):
    rng = np.random.default_rng(seed)
    g = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    hid = jnp.broadcast_to(jnp.asarray(g(1, t, H) * 2.0, BF16), (N, t, H))  # replicated after the last AR
    res = jnp.broadcast_to(jnp.asarray(g(1, t, H) * 4.0, BF16), (N, t, H))
    nw = jnp.asarray(1 + 0.1 * g(1, H), F32)
    wf = g(N, VS, H)
    scale = np.maximum(np.abs(wf).max(axis=2, keepdims=True), 1e-30) / 448.0
    w = jnp.asarray(wf / scale).astype(E4M3)
    ws = jnp.asarray(scale.reshape(N, 1, VS), F32)
    idx = jnp.asarray(rng.permutation(t)[:r], jnp.int32)
    return hid, res, nw, w, ws, idx


def _run(t, r, seed=0, perturb=None, **kw):
    hid, res, nw, w, ws, idx = _inputs(t, r, seed)
    org = N * VS - 37
    parts = HS.head_parts(t, r, h=H, vs=VS, bv=BV, tp=N, org_vocab=org, **kw)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    idx_mk = jnp.roll(idx, 1) if perturb == "idx" else idx
    nw_mk = nw * 1.01 if perturb == "nw" else nw

    def mkb(hid, res, w, ws):
        rank = jax.lax.axis_index("x").reshape(1).astype(jnp.int32)
        return HS.head_standalone(parts, rank, idx_mk, hid[0], res[0], nw_mk, w[0], ws[0], interpret=True)[None]

    def ref(hid, res, w, ws):
        return HS.served_head(idx, hid[0], res[0], nw, w[0], ws[0], org_vocab=org, interpret=True)[None]

    def run(body):
        f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P("x"),) * 4, out_specs=P("x"), check_vma=False))
        return np.asarray(jax.lax.bitcast_convert_type(f(hid, res, w, ws), jnp.uint16))
    got, want = run(mkb), run(ref)
    assert got.shape == (N, r, org)
    # every rank holds the same all-gathered logits
    assert all((got[i] == got[0]).all() for i in range(N))
    return got, want


@pytest.mark.parametrize("t,r", [(8, 8), (16, 16), (24, 24), (32, 32), (16, 5)])
@pytest.mark.parametrize("loop", [False, True])  # True: the default (TPU-bitwise) form
def test_head_same_bits(t, r, loop):
    got, want = _run(t, r, loop=loop)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("kw", [dict(nbuf=3), dict(norm="mul"), dict(pre=0, nbuf=1), dict(last_buf=False),
                                dict(last_buf=False, nbuf=1), dict(dot="ref"), dict(dot="body"), dict(ag="tile"),
                                dict(ag="tile", dot="body"), dict(norm="tree"), dict(norm="acc4"),
                                dict(loop=True), dict(loop=True, ag="end"), dict(loop=True, nbuf=3)])
def test_head_variants_same_bits(kw):
    got, want = _run(16, 16, seed=1, **kw)
    np.testing.assert_array_equal(got, want)


def test_head_logits_prenormed_same_bits():
    t = 16
    hid, res, nw, w, ws, idx = _inputs(t, t, 3)
    org = N * VS - 37
    parts = HS.head_parts(t, t, h=H, vs=VS, bv=BV, tp=N, org_vocab=org, norm="none")
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))

    def mkb(hid, res, w, ws):
        rank = jax.lax.axis_index("x").reshape(1).astype(jnp.int32)
        normed = HS.served_norm(hid[0], res[0], nw, 1e-6)
        return HS.head_logits(parts, rank, idx, normed, w[0], ws[0], interpret=True)[None]

    def ref(hid, res, w, ws):
        return HS.served_head(idx, hid[0], res[0], nw, w[0], ws[0], org_vocab=org, interpret=True)[None]

    def run(body):
        f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P("x"),) * 4, out_specs=P("x"), check_vma=False))
        return np.asarray(jax.lax.bitcast_convert_type(f(hid, res, w, ws), jnp.uint16))
    np.testing.assert_array_equal(run(mkb), run(ref))


@pytest.mark.parametrize("perturb", ["idx", "nw"])
def test_head_negative_control(perturb):
    got, want = _run(16, 16, perturb=perturb)
    assert (got != want).mean() > 0.1


@pytest.mark.parametrize("vs", [384, 128])
def test_head_whole_tiles_same_bits(vs, monkeypatch):
    """Vocab shard a whole number of tiles (no partial edge tile; vs == bv: one tile)."""
    import sys
    monkeypatch.setattr(sys.modules[__name__], "VS", vs)
    assert _inputs(8, 8, 0)[3].shape[1] == vs
    got, want = _run(16, 16, seed=2)
    np.testing.assert_array_equal(got, want)
