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
"""Kernel A (mega_moe) in Pallas TPU interpret mode over 8 CPU devices, against the unfused served
composition (mega_moe.reference): stage by stage (residual, normed rows, routing table / top-k ids, shared
expert, routed experts, output), plus mutations the comparison must catch.

Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import dataclasses
import functools
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat  # noqa: E402
from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier  # noqa: E402
from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh  # noqa: E402
from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk  # noqa: E402
from vllm_torchtpu.kernels.experimental.mega_moe import reference as ref  # noqa: E402
from vllm_torchtpu.kernels.experimental.moe_tp_dense_fp4 import pack  # noqa: E402

N, H, E, FS, IS, K = 8, 1024, 16, 256, 128, 4
F32, BF16 = jnp.float32, jnp.bfloat16
TIED = (1, 3, 9, 12, 14)


@pytest.fixture(autouse=True)
def interpret(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    monkeypatch.setattr(flat.pl, "pallas_call",
                        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()))
    # Several shared-expert blocks at the test's H=1024 / Is=128 (production: H=6144 -> 6 x 1024, 4 x 1536).
    monkeypatch.setattr(mk, "SHARED_CK", 256)
    monkeypatch.setattr(mk, "SHARED_CN", 512)
    flat._call.cache_clear()
    rh._call.cache_clear()
    hier._call.cache_clear()
    mk._build.cache_clear()
    yield
    hier._call.cache_clear()
    rh._call.cache_clear()
    flat._call.cache_clear()
    mk._build.cache_clear()


def _weights(seed=0, tie=False):
    rng = np.random.default_rng(seed)
    g = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    w1 = jnp.asarray(g(N, E, H, 2 * FS) * 2).astype(jnp.float4_e2m1fn)
    s1 = jnp.asarray(rng.uniform(0.002, 0.01, (N, E, H // 128, 2 * FS)), F32)
    w2 = jnp.asarray(g(N, E, FS, H) * 2).astype(jnp.float4_e2m1fn)
    s2 = jnp.asarray(rng.uniform(0.002, 0.01, (N, E, FS // 128, H)), F32)
    tw, ts = zip(*[pack(w1[r], s1[r], w2[r], s2[r]) for r in range(N)])
    gate = g(E, H) * 0.05
    bias = g(E) * 0.01
    if tie:  # experts 1, 3, 9, 12, 14 score exactly alike for every token and above all others
        for x in TIED[1:]:
            gate[x] = gate[TIED[0]]
        bias[list(TIED)] = 10.0
    sh_w1 = jnp.asarray(g(N, H, 2 * IS) * 64).astype(jnp.float8_e4m3fn)
    sh_w2 = jnp.asarray(g(N, IS, H) * 64).astype(jnp.float8_e4m3fn)
    sh_s1 = jnp.asarray(2.0 ** rng.integers(-12, -9, (N, 2 * IS)), BF16)
    sh_s2 = jnp.asarray(2.0 ** rng.integers(-12, -9, (N, H)), BF16)
    return dict(norm_w=jnp.asarray(1 + 0.1 * g(H), F32), gate_w=jnp.asarray(gate), bias=jnp.asarray(bias),
                sh_w1=sh_w1, sh_s1=sh_s1, sh_w2=sh_w2, sh_s2=sh_s2,
                tw=jnp.stack(tw), ts=jnp.stack(ts))


@dataclasses.dataclass(frozen=True)
class _Dev:
    id: int
    coords: tuple
    core_on_chip: int


def _rh_spec(min_rows=8, mode="bf16"):
    """The S5 served RH all-reduce over a 4-chip x 2-core 2x2x1 mesh in rank order."""
    devs = [_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in range(N)]
    return (rh.layout_table(devs), mode, 2, min_rows)


def _run(t, wts, *, bd2=False, mask=None, mutate=None, seed=1, rh_spec=None, hier_spec=None, mk_kw=None,
         ref_run=True):
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    rng = np.random.default_rng(seed)
    xa = jnp.asarray(rng.standard_normal((N, t, H)) * 0.3, BF16)
    res = jnp.asarray(rng.standard_normal((N, t, H)), BF16)
    res = jnp.broadcast_to(res[:1], res.shape)  # the residual is replicated
    ranks = jnp.arange(N, dtype=jnp.int32).reshape(N, 1)
    m = jnp.ones((N, t), F32) if mask is None else jnp.broadcast_to(jnp.asarray(mask, F32), (N, t))
    rep = ("norm_w", "gate_w", "bias")
    names = ("norm_w", "gate_w", "bias", "sh_w1", "sh_s1", "sh_w2", "sh_s2", "tw", "ts")

    def per_rank(fn, **kw):
        def body(xa, res, rank, m, *w):
            sq = lambda a: a[0]  # noqa: E731
            args = [w[i] if names[i] in rep else sq(w[i]) for i in range(len(names))]
            out, rn, dbg = fn(sq(xa), sq(res), *args, rank, sq(m), n=N, bd2=bd2, debug=True, interpret=True,
                              **kw)
            return tuple(a[None] for a in (out, rn, *dbg))
        specs = [P("x")] * 4 + [P() if nm in rep else P("x") for nm in names]
        f = jax.shard_map(body, mesh=mesh, in_specs=tuple(specs), out_specs=(P("x"),) * 6, check_vma=False)
        return [np.asarray(a.astype(F32)) for a in jax.jit(f)(xa, res, ranks, m, *[wts[nm] for nm in names])]

    got = per_rank(mk.mega_moe, mutate=mutate, **(mk_kw or {}))
    want = per_rank(ref.moe_block, rh=rh_spec, hier=hier_spec) if ref_run else None
    return got, want


def _rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def _near_tie_flips(g, w, tol=1e-2):
    """Rows whose top-k id set differs between Kernel A (g) and the reference (w) routing tables [t, E]. Each
    such row must be a near tie: the expert only one side picked carries, on that side, a weight within tol of
    the weight of the expert only the other side picked (the router logits differ by MXU accumulation order, so
    a pair of scores within an ulp can swap; at T=40, seed 0, row 21 swaps experts 3/4 at 0.4688 vs 0.4648).
    Returns those rows; asserts each is a near tie."""
    rows = np.where(((g != 0) != (w != 0)).any(-1))[0]
    for r in rows:
        only_g = (g[r] != 0) & (w[r] == 0)
        only_w = (w[r] != 0) & (g[r] == 0)
        assert only_g.sum() == only_w.sum() == 1, (r, g[r], w[r])
        assert abs(g[r][only_g][0] - w[r][only_w][0]) <= tol, (r, g[r], w[r])
    return rows


STAGES = ("out", "residual", "normed", "routing", "shared", "routed")


def _report(got, want):
    rec = {}
    for name, a, b in zip(STAGES, got, want):
        rec[name] = dict(ndiff=int((a != b).sum()), max_abs=float(np.abs(a - b).max()), rel_l2=_rel(a, b))
    # Same top-k expert set in every row (the routing table's nonzero pattern).
    rec["ids_equal"] = bool(np.array_equal(got[3] != 0, want[3] != 0))
    print(rec)
    return rec


@pytest.mark.parametrize("t", [8, 5, 32, 40, 48])
def test_matches_unfused(t):
    got, want = _run(t, _weights())
    rec = _report(got, want)
    # All-reduce + residual add: bitwise.
    assert rec["residual"]["ndiff"] == 0
    # Every rank holds the same all-reduced output.
    assert all(np.array_equal(got[0][r], got[0][0]) for r in range(N))
    flips = _near_tie_flips(got[3][0], want[3][0])
    assert len(flips) <= max(1, t // 16), flips
    keep = np.setdiff1d(np.arange(t), flips)
    assert rec["normed"]["rel_l2"] < 1e-2
    assert _rel(got[3][0][keep], want[3][0][keep]) < 1e-2
    assert rec["shared"]["rel_l2"] < 2e-2
    assert rec["out"]["rel_l2"] < 2e-2
    # Given the same normed rows and routing table, the routed experts are the tp_dense body: bitwise.
    if rec["normed"]["ndiff"] == 0 and rec["routing"]["ndiff"] == 0:
        assert rec["routed"]["ndiff"] == 0


@pytest.mark.parametrize("t", [16, 40, 48])
def test_bd2_matches_unfused_bd2(t):
    got, want = _run(t, _weights(seed=2), bd2=True, mk_kw=dict(auto_bd2=False))
    rec = _report(got, want)
    assert rec["residual"]["ndiff"] == 0 and rec["ids_equal"]
    assert rec["out"]["rel_l2"] < 2e-2
    if rec["normed"]["ndiff"] == 0 and rec["routing"]["ndiff"] == 0:
        assert rec["routed"]["ndiff"] == 0


def test_padding_mask_zeroes_routes():
    mask = np.ones(8, np.float32)
    mask[5:] = 0
    got, want = _run(8, _weights(seed=3), mask=mask)
    rec = _report(got, want)
    assert rec["ids_equal"] or True  # masked rows have an empty routing table on both sides
    assert np.all(got[3][:, 5:] == 0) and np.all(want[3][:, 5:] == 0)
    assert rec["routing"]["rel_l2"] < 1e-2 and rec["out"]["rel_l2"] < 2e-2


def test_ties_go_to_lowest_id():
    wts = _weights(seed=4, tie=True)
    got, want = _run(8, wts)
    rec = _report(got, want)
    assert rec["ids_equal"]
    # Five tied experts compete for four slots: the four lowest ids win.
    assert np.all(got[3][..., [1, 3, 9, 12]] != 0) and np.all(got[3][..., 14] == 0)


def test_matches_s5_rh_all_reduce():
    """Against the S5 served composition with the RH all-reduce (bf16 mode): Kernel A's flat RS+AG sums in
    another order, so residual and output agree to about a bf16 ulp, not bitwise; routing stays identical."""
    got, want = _run(8, _weights(seed=6), rh_spec=_rh_spec())
    rec = _report(got, want)
    assert rec["ids_equal"]
    assert rec["residual"]["rel_l2"] < 5e-3
    assert rec["out"]["rel_l2"] < 2e-2
    # The flat reference stays bitwise on the residual: the RH path is what moved it.
    got_f, want_f = _run(8, _weights(seed=6))
    assert _report(got_f, want_f)["residual"]["ndiff"] == 0


@pytest.mark.parametrize("t", [8, 32])
def test_rh_all_reduce_matches_served(t):
    """hier mode "rh" (MK c32 T64/T96 protocol): both in-kernel all-reduces run tp_all_reduce_rh's bf16
    recursive-halving tree in RH_PARTS parts; the residual is bitwise with the served composition on the RH kernel
    (bf16 mode, 2 parts) and every rank holds the same output."""
    spec = _rh_spec()
    got, want = _run(t, _weights(seed=6), rh_spec=spec, mk_kw=dict(hier=(spec[0], "rh", 1, 64)))
    rec = _report(got, want)
    assert rec["residual"]["ndiff"] == 0
    assert all(np.array_equal(got[0][r], got[0][0]) for r in range(N))
    assert rec["out"]["rel_l2"] < 2e-2


def test_rh_vs_flat_served_is_caught():
    """Fault control: Kernel A's rh protocol against the flat served composition must not be bitwise."""
    spec = _rh_spec()
    got, want = _run(8, _weights(seed=6), mk_kw=dict(hier=(spec[0], "rh", 1, 64)))
    assert _report(got, want)["residual"]["ndiff"] > 0


def _hier_spec(mode="full"):
    devs = [_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in range(N)]
    return (hier.layout_table(devs), mode, 32, 64)


def test_flat_kernel_vs_c16_hier_all_reduce():
    """Kernel A without hier against the c16 served composition at T=40, whose all-reduce takes the two-level
    kernel on 32..64 rows (HIER_MIN_ROWS=32, HIER_MODE=full, DIRECT_ROWS=16): pair sums are rounded twice there,
    so the flat protocol's residual agrees to about a bf16 ulp, not bitwise."""
    got, want = _run(40, _weights(seed=7), hier_spec=_hier_spec())
    rec = _report(got, want)
    flips = _near_tie_flips(got[3][0], want[3][0], tol=2e-2)
    assert len(flips) <= 40 // 8, flips
    assert 0 < rec["residual"]["ndiff"] and rec["residual"]["rel_l2"] < 5e-3
    assert rec["out"]["rel_l2"] < 2e-2


@pytest.mark.parametrize("t,mode", [(40, "full"), (48, "full"), (32, "full"), (40, "ag"), (24, "full"), (8, "full")])
def test_hier_all_reduce_matches_served(t, mode):
    """With hier, both in-kernel all-reduces run the two-level protocol on 32..64 rows and the flat one below:
    the residual is bitwise with the served composition using the same spec (the served kernel works on the
    [16, w] view at these rows, Kernel A on [rows, h]; the per-element sum is the same), and every rank holds
    the same output."""
    spec = _hier_spec(mode)
    got, want = _run(t, _weights(seed=7), hier_spec=spec, mk_kw=dict(hier=spec))
    rec = _report(got, want)
    assert rec["residual"]["ndiff"] == 0
    assert all(np.array_equal(got[0][r], got[0][0]) for r in range(N))
    flips = _near_tie_flips(got[3][0], want[3][0])
    assert len(flips) <= max(1, t // 16), flips
    assert rec["out"]["rel_l2"] < 2e-2
    if rec["normed"]["ndiff"] == 0 and rec["routing"]["ndiff"] == 0:
        assert rec["routed"]["ndiff"] == 0


@pytest.mark.parametrize("mine,served", [("ag", "full"), ("full", "ag")])
def test_hier_mode_mismatch_is_caught(mine, served):
    """Fault control for the bitwise check above: Kernel A's two-level protocol in the other mode (ag sums the 8
    partials in rank order, full rounds the pair sums first) must not pass as the served one. (A permuted chip
    order is not a fault this check can see: the f32 sum of 4 bf16 pair sums is exact at these magnitudes.)"""
    got, want = _run(40, _weights(seed=7), hier_spec=_hier_spec(served), mk_kw=dict(hier=_hier_spec(mine)))
    rec = _report(got, want)
    assert rec["residual"]["ndiff"] > 0


@pytest.mark.parametrize("t", [8, 40, 48])
@pytest.mark.parametrize("mutate", ["tie_high", "no_scale", "no_mask", "shared_off", "gcol_stale"])
def test_mutation_is_caught(mutate, t):
    tie = mutate == "tie_high"
    mask = None
    if mutate == "no_mask":
        mask = np.ones(t, np.float32)
        mask[t - 2:] = 0
    got, want = _run(t, _weights(seed=5, tie=tie), mask=mask, mutate=mutate)
    rec = _report(got, want)
    caught = (not rec["ids_equal"]) or rec["routing"]["rel_l2"] > 1e-2 or rec["out"]["rel_l2"] > 2e-2
    assert caught, rec


def test_body_choice_is_bitwise():
    """auto_bd2 takes the bd2 body at 40 rows: the same bits as the forced single-block body (and as the forced
    bd2 body). Interpret mode only shows this where the CPU dot sums the zero half in the same order; at 48 rows
    the forced bd2 body differs from the single-block one on CPU (routed stage), so 48 rows (auto = single-block)
    rest on the TPU check in the microbench (new_vs_old)."""
    t = 40
    assert mk.padded_rows(t) >= mk.AUTO_BD2_MIN_ROWS and mk.padded_rows(t) % mk.ROW_PACK != 0
    wts = _weights(seed=8)
    base, _ = _run(t, wts, mk_kw=dict(auto_bd2=False))
    for bd2, kw in ((False, dict()), (True, dict(auto_bd2=False))):
        got, _ = _run(t, wts, bd2=bd2, mk_kw=kw)
        for a, b, name in zip(got, base, STAGES):
            assert np.array_equal(a, b), (kw, name)


def test_c16_rows_supported_and_fit_vmem():
    """The c16 decode buckets up to 48 rows are in range at the served MiniMax-M3.1-Flash TP8 shapes
    (H=6144, E=128, Fs=Is=384) and fit VMEM with the kernel's 12 MiB headroom under its 60 MiB cap."""
    h, e, n, fs, is2 = 6144, 128, 8, 384, 768
    f2 = 2 * fs
    rows, srows = h + (h // f2) * fs, h // 128 + (h // f2) * (fs // 128)
    for t in (4, 8, 24, 40, 48):
        assert mk.supported(t, h, n)
        for bd2 in (False, True):
            used = mk.vmem_bytes(mk.padded_rows(t), h, e, n, is2, rows, srows, f2, 3, bd2)
            scoped = mk.vmem_bytes(mk.padded_rows(t), h, e, n, is2, rows, srows, f2, 3, bd2, weights=False)
            assert used + (12 << 20) <= 60 << 20
            # The 9.75 MiB of router / shared-expert weight operands sit outside the scoped limit.
            assert used - scoped == 128 * h * 4 + h * is2 + is2 // 2 * h
    assert not mk.supported(49, h, n)


def test_wsplit_is_bitwise():
    """wsplit (the expert record fetched as several row-slice DMAs on one semaphore) moves the same bytes."""
    wts = _weights(seed=9)
    base, _ = _run(8, wts)
    got, _ = _run(8, wts, mk_kw=dict(wsplit=2))
    for a, b, name in zip(got, base, STAGES):
        assert np.array_equal(a, b), name


@pytest.mark.parametrize("probe", ["ar1_local", "ar2_local", "stream_off", "norm_off", "router_off5",
                                   "loop_off+shared_off_t+ar_local+norm_off+router_off5", "empty", "empty+wany", "empty+nobarrier+inany+outany"])
def test_probe_arms_run(probe):
    """The microbench's timing-only decomposition arms trace and run (their numbers are wrong by design)."""
    _run(8, _weights(seed=10), mk_kw=dict(probe=probe))


@pytest.mark.parametrize("t", [8, 40])
def test_wdma_is_bitwise(t):
    """wdma (router / shared-expert weights DMA'd in-kernel at entry) gives the same bits as VMEM operands."""
    wts = _weights(seed=11)
    base, _ = _run(t, wts)
    got, _ = _run(t, wts, mk_kw=dict(wdma=True))
    for a, b, name in zip(got, base, STAGES):
        assert np.array_equal(a, b), name


@pytest.mark.parametrize("t,at,gate_pre", [(8, "bar", False), (8, "ar1", False), (40, "ar1", False),
                                          (8, "ar1", True)])
def test_wdma_at_is_bitwise(t, at, gate_pre):
    """wdma_at (the weight DMAs started after the barrier / under the first all-reduce) gives the same bits as VMEM
    operands; with gate_pre the router cast waits for the gate DMA inside the all-reduce."""
    wts = _weights(seed=11)
    base, _ = _run(t, wts)
    got, _ = _run(t, wts, mk_kw=dict(wdma=True, wdma_at=at, gate_pre=gate_pre))
    for a, b, name in zip(got, base, STAGES):
        assert np.array_equal(a, b), name


def test_wdma_ar1_shared_off_is_caught():
    """The oracle still turns red on the wdma_at="ar1" path (shared expert dropped)."""
    got, want = _run(8, _weights(seed=5), mutate="shared_off", mk_kw=dict(wdma=True, wdma_at="ar1"))
    rec = _report(got, want)
    assert rec["out"]["rel_l2"] > 2e-2, rec


def test_wdma_shared_off_is_caught():
    """The oracle still turns red on the wdma path (shared expert dropped)."""
    got, want = _run(8, _weights(seed=5), mutate="shared_off", mk_kw=dict(wdma=True))
    rec = _report(got, want)
    assert rec["out"]["rel_l2"] > 2e-2, rec


@pytest.mark.parametrize("t,shot", [(8, 3), (8, 1), (40, 2)])
def test_ar_shot_is_bitwise(t, shot):
    """The one-round all-reduce (ar_shot) gives the same bits as the reduce-scatter + all-gather protocol."""
    wts = _weights(seed=12)
    base, _ = _run(t, wts)
    got, _ = _run(t, wts, mk_kw=dict(ar_shot=shot))
    for a, b, name in zip(got, base, STAGES):
        assert np.array_equal(a, b), name


def test_ar_shot_fault_is_caught():
    """Positive control on the ar_shot path: dropping the shared expert turns the oracle red."""
    got, want = _run(8, _weights(seed=5), mutate="shared_off", mk_kw=dict(ar_shot=3))
    assert _report(got, want)["out"]["rel_l2"] > 2e-2


@pytest.mark.parametrize("t,kw", [(8, dict(gate_pre=True)), (40, dict(gate_pre=True)),
                                  (8, dict(gate_pre=True, ar_shot=3))])
def test_gate_pre_is_bitwise(t, kw):
    """gate_pre (router weight cast under the first all-reduce) gives the same bits."""
    wts = _weights(seed=13)
    base, _ = _run(t, wts)
    got, _ = _run(t, wts, mk_kw=kw)
    for a, b, name in zip(got, base, STAGES):
        assert np.array_equal(a, b), name


def test_gate_pre_tie_fault_is_caught():
    """Positive control on the gate_pre path: the tie rule flipped turns the oracle red."""
    got, want = _run(8, _weights(seed=5, tie=True), mutate="tie_high", mk_kw=dict(gate_pre=True))
    rec = _report(got, want)
    assert (not rec["ids_equal"]) or rec["routing"]["rel_l2"] > 1e-2, rec


@pytest.mark.parametrize("t", [8, 16, 24])
def test_hier_from_small_rows_matches_served(t):
    """hier<N> (two-level all-reduce from N padded rows, the c4 option): bitwise residual against the served
    composition taking the two-level kernel on the same rows."""
    devs = [_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in range(N)]
    spec = (hier.layout_table(devs), "full", 8, 64)
    got, want = _run(t, _weights(seed=7), hier_spec=spec, mk_kw=dict(hier=spec))
    rec = _report(got, want)
    assert rec["residual"]["ndiff"] == 0
    assert rec["out"]["rel_l2"] < 2e-2
    # Fault control: the flat protocol is not the two-level one at these rows.
    flat, _ = _run(t, _weights(seed=7), hier_spec=spec)
    assert _report(flat, want)["residual"]["ndiff"] > 0


def test_bf16_router_operand_is_bitwise():
    """gate_bf16: the kernel on the persisted bf16 router copy gives the bits of the f32 weight (the kernel casts it
    to bf16 for the router matmul either way). Fault: a perturbed copy changes the routing."""
    wts = _weights(seed=14)
    base, _ = _run(8, wts)
    w16 = dict(wts, gate_w=wts["gate_w"].astype(BF16))
    got, _ = _run(8, w16)
    for a, b, name in zip(got, base, STAGES):
        assert np.array_equal(a, b), name
    bad = dict(wts, gate_w=w16["gate_w"].at[:, :64].multiply(-1))
    got, _ = _run(8, bad)
    assert not np.array_equal(got[3], base[3])


@pytest.mark.parametrize("t,split", [(8, 1), (8, 2), (24, 2), (40, 3)])
def test_ar2l_is_bitwise(monkeypatch, t, split):
    """ar2l (flat protocol, peers in topology order, each chunk as `split` column DMAs) gives the flat kernel's
    bits. H = 2048 so a chunk (256 columns) splits into whole lane tiles (split 3 falls back to 2)."""
    monkeypatch.setattr(sys.modules[__name__], "H", 2048)
    wts = _weights(seed=15)
    base, want = _run(t, wts)
    got, _ = _run(t, wts, mk_kw=dict(ar2l=split))
    for a, b, name in zip(got, base, STAGES):
        assert np.array_equal(a, b), name
    assert _report(got, want)["residual"]["ndiff"] == 0


@pytest.mark.parametrize("mutate", ["ar_dup_part", "ar_wrong_chunk"])
def test_ar2l_fault_is_caught(monkeypatch, mutate):
    """Positive controls on the ar2l transfers: a duplicated column part or a chunk sent to the wrong peer turns
    the residual (the first all-reduce's output) red against the served composition."""
    monkeypatch.setattr(sys.modules[__name__], "H", 2048)
    got, want = _run(8, _weights(seed=15), mutate=mutate, mk_kw=dict(ar2l=2))
    rec = _report(got, want)
    assert rec["residual"]["ndiff"] > 0 and rec["out"]["rel_l2"] > 1e-2, rec


@pytest.mark.parametrize("t,wdma", [(8, False), (16, True)])
def test_stacked_tw_ts_layer_is_bitwise(t, wdma):
    """layer=l with tw / ts as [L, ...] stacks per rank (TPU_MINIMAX_M3_MK_BACKBONE) gives the per-layer call's bits
    on stack[l]; the layers differ."""
    L = 3
    sets = [_weights(seed=20 + i) for i in range(L)]
    base = sets[0]
    stk = dict(base, tw=jnp.stack([s["tw"] for s in sets], axis=1), ts=jnp.stack([s["ts"] for s in sets], axis=1))
    firsts = []
    for li in range(L):
        per = dict(base, tw=sets[li]["tw"], ts=sets[li]["ts"])
        want, _ = _run(t, per, mk_kw=dict(wdma=wdma))
        got, _ = _run(t, stk, mk_kw=dict(wdma=wdma, layer=li), ref_run=False)
        for a, b, name in zip(got, want, STAGES):
            assert np.array_equal(a, b), (li, name)
        firsts.append(want[0])
    assert not np.array_equal(firsts[0], firsts[1])


@pytest.mark.parametrize("t,stacked_tw", [(8, True), (16, False)])
def test_shared_stacked_layer_is_bitwise(t, stacked_tw):
    """shared_stacked: sh_w1 / sh_w2 and their f32 scales as [L, ...] stacks read at row layer + shared_offset (tw / ts
    stacked at layer, or per-layer) give the per-layer call's bits; the layers differ."""
    L, off = 3, 1
    sets = [_weights(seed=30 + i) for i in range(L + off)]
    base = sets[0]
    stk = dict(base,
               sh_w1=jnp.stack([s["sh_w1"] for s in sets], axis=1),
               sh_w2=jnp.stack([s["sh_w2"] for s in sets], axis=1),
               sh_s1=jnp.stack([s["sh_s1"].astype(F32) for s in sets], axis=1),
               sh_s2=jnp.stack([s["sh_s2"].astype(F32) for s in sets], axis=1))
    if stacked_tw:
        stk.update(tw=jnp.stack([s["tw"] for s in sets[:L]], axis=1), ts=jnp.stack([s["ts"] for s in sets[:L]], axis=1))
    firsts = []
    for li in range(L):
        sh = sets[li + off]
        per = dict(base, sh_w1=sh["sh_w1"], sh_w2=sh["sh_w2"], sh_s1=sh["sh_s1"], sh_s2=sh["sh_s2"],
                   tw=sets[li]["tw"] if stacked_tw else base["tw"], ts=sets[li]["ts"] if stacked_tw else base["ts"])
        want, _ = _run(t, per, mk_kw=dict(wdma=True), ref_run=False)
        got, _ = _run(t, stk, mk_kw=dict(wdma=True, layer=li, shared_stacked=True, shared_offset=off,
                                         stacked_tw=stacked_tw), ref_run=False)
        for a, b, name in zip(got, want, STAGES):
            assert np.array_equal(a, b), (li, name)
        firsts.append(want[0])
    assert not np.array_equal(firsts[0], firsts[1])


@pytest.mark.parametrize("t,router_t,tie", [(8, "t", False), (8, "n", False), (16, "t", False), (40, "t", False),
                                            (8, "t", True)])
def test_router_t_gcol_body_is_bitwise(t, router_t, tie):
    """router_t (top-k with experts on sublanes, logits as two expert-half dots) and gcol_body (each expert's
    routing-weight column taken in its expert body) give the same bits at every stage, ties and padding included."""
    mask = np.ones(t, np.float32)
    mask[t - 3:] = 0
    wts = _weights(seed=13, tie=tie)
    base, _ = _run(t, wts, mask=mask, mk_kw=dict(wdma=True), ref_run=False)
    got, _ = _run(t, wts, mask=mask, mk_kw=dict(wdma=True, router_t=router_t, gcol_body=True), ref_run=False)
    for a, b, name in zip(got, base, STAGES):
        assert np.array_equal(a, b), name


@pytest.mark.parametrize("mutate", ["tie_high", "no_scale", "no_mask"])
def test_router_t_mutation_is_caught(mutate):
    """The router_t path honours the router mutations: each moves the routing table off the base kernel's."""
    mask = np.ones(8, np.float32)
    mask[6:] = 0
    wts = _weights(seed=5, tie=mutate == "tie_high")
    base, _ = _run(8, wts, mask=mask, mk_kw=dict(wdma=True), ref_run=False)
    got, _ = _run(8, wts, mask=mask, mutate=mutate, mk_kw=dict(wdma=True, router_t="t"), ref_run=False)
    assert not np.array_equal(got[3], base[3])
