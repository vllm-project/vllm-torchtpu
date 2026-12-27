# SPDX-License-Identifier: Apache-2.0
"""MKB WS5 EP routed experts in one kernel == the served composition (replica moves, route prep, one-hot
gather, gmm_decode_stream + row mask, combine), bitwise, Pallas interpret."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import moe_replica_assign as rxa
from vllm_torchtpu.kernels.experimental.mkb import ep_routed as epr

try:  # bf16-pair expert scales (MOE_REQUANTIZE_SCALE_DTYPE) are not in the c16 lean lineage
    from vllm_torchtpu.kernels.megablox import scale_pairs as _sp  # noqa: F401
    _HAS_PAIRS = True
except ImportError:
    _HAS_PAIRS = False
_NEEDS_PAIRS = pytest.mark.skipif(not _HAS_PAIRS, reason="no megablox.scale_pairs in this tree")

EP, LOCAL, RED = 8, 2, 1
E = EP * LOCAL
G = LOCAL + RED


def _case(t, rank, seed, skew=False, c32=False, chunk=256):
    rng = np.random.default_rng(seed)
    k, f = 512, 256  # the stream needs H == 2F (as MiniMax-M3: 6144 = 2 x 3072)
    g = epr.EpGeom(t=t, topk=4, h=k, f=f, num_experts=E, ep=EP, local=LOCAL, groups=G, num_moves=EP * RED,
                   chunk=chunk, slots=3, scale_pairs=c32, refine=int(c32), skip_padded=c32)
    # redundant slot of rank r holds a logical expert of rank (r + 3) % 8
    rep_l = [((r + 3) % EP) * LOCAL + (r % LOCAL) for r in range(EP)]
    rep_p = [r * G + LOCAL for r in range(EP)]
    moves = jnp.asarray(rxa.moves_table(rep_l, rep_p, EP, RED), jnp.int32)
    p = np.ones(E) / E
    if skew:  # hot experts on one rank so moves fire
        p[0:LOCAL * 2] *= 8
        p /= p.sum()
    ids = np.stack([rng.choice(E, 4, replace=False, p=p) for _ in range(t)]).astype(np.int32)
    ids[1, 3] = -1  # a dropped route
    w = jnp.asarray(rng.uniform(0.05, 0.5, (t, 4)), jnp.bfloat16)
    h = jnp.asarray(rng.standard_normal((t, k)), jnp.bfloat16)
    ks = jax.random.split(jax.random.key(seed), 4)
    w1 = (jax.random.normal(ks[0], (G, k, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    w2 = (jax.random.normal(ks[1], (G, f, k)) * 2).astype(jnp.float4_e2m1fn)
    s1 = jax.random.uniform(ks[2], (G, k // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    s2 = jax.random.uniform(ks[3], (G, f // 128, 1, k), jnp.float32, 0.01, 0.03)
    if c32:  # bf16-pair scales; the last 3 rows padded (router weight 0, as Kernel A's row mask gives)
        from vllm_torchtpu.kernels.megablox import scale_pairs
        s1, s2 = scale_pairs.pack(s1), scale_pairs.pack(s2)
        w = w.at[t - 3:].set(0)
    return g, (jnp.asarray(ids), w, h, moves, jnp.int32(rank * G), w1, s1, w2, s2)


@pytest.mark.parametrize("t,rank,skew", [(16, 3, False), (16, 0, True), (8, 5, True), (32, 1, False)])
def test_ep_routed_matches_served(t, rank, skew):
    g, args = _case(t, rank, seed=t + rank, skew=skew)
    ref = np.asarray(epr.served_reference(*args, g=g, interpret=True))
    got = np.asarray(epr.routed_call(*args, g=g, interpret=True))
    assert np.array_equal(got.view(np.uint16), ref.view(np.uint16))
    assert np.abs(ref.astype(np.float32)).sum() > 0  # this rank computed something


@pytest.mark.parametrize("t,rank,skew", [(32, 3, True), (48, 0, True), (16, 6, False)])
def test_ep_routed_c32_matches_served(t, rank, skew):
    """c32 deltas: bf16-pair expert scales, moves refine 1, skip padded (weight-0 routes take no slot)."""
    g, args = _case(t, rank, seed=100 + t + rank, skew=skew, c32=True)
    ref = np.asarray(epr.served_reference(*args, g=g, interpret=True))
    got = np.asarray(epr.routed_call(*args, g=g, interpret=True))
    assert np.array_equal(got.view(np.uint16), ref.view(np.uint16))
    assert np.abs(ref.astype(np.float32)).sum() > 0
    assert not np.any(ref[t - 3:].astype(np.float32))  # padded rows: routed output 0


@pytest.mark.parametrize("ovl", ["a", "d", "a,d", "d,h", "a,d,h"])
@pytest.mark.parametrize("t,rank,skew,c32", [(16, 0, True, False), (32, 3, True, True)])
def test_ep_routed_overlap_knobs_bitwise(ovl, t, rank, skew, c32):
    """MKB_EP_OVERLAP schedules (weight DMAs ahead of the gather, no row-mask pass) keep the served bits."""
    g, args = _case(t, rank, seed=200 + t + rank, skew=skew, c32=c32)
    ref = np.asarray(epr.served_reference(*args, g=g, interpret=True))
    got = np.asarray(epr.routed_call(*args, g=g, interpret=True, ovl=ovl))
    assert np.array_equal(got.view(np.uint16), ref.view(np.uint16))
    assert np.abs(ref.astype(np.float32)).sum() > 0


@pytest.mark.parametrize("ovl", ["a", "d", "a,d", "a,d,h", "a,d,e,h"])
def test_ep_routed_overlap_no_local_route(ovl):
    """A rank no route lands on: the stream skips its prologue (knob a's gather / zeroing); routed output 0."""
    g, args = _case(16, 2, seed=7, chunk=128 if "e" in ovl else 256)  # e: one gate_up chunk per ring slot
    ids = np.asarray(args[0]).copy()
    ids[(ids // LOCAL) == 2] = 0  # nothing on rank 2's native experts
    ids[ids == ((2 + 3) % EP) * LOCAL + (2 % LOCAL)] = 0  # nor on its replica
    args = (jnp.asarray(ids),) + args[1:]
    ref = np.asarray(epr.served_reference(*args, g=g, interpret=True))
    got = np.asarray(epr.routed_call(*args, g=g, interpret=True, ovl=ovl))
    assert np.array_equal(got.view(np.uint16), ref.view(np.uint16))
    assert not np.any(ref.astype(np.float32))


def _first_native_np(args, g, rank):
    """first_native's (known, group) from the routes, in NumPy."""
    ids = np.asarray(args[0]).copy()
    if g.skip_padded:
        ids[np.asarray(args[1].astype(jnp.float32)) == 0] = -1
    copied = set(np.asarray(args[3])[0::2].tolist())
    for j in range(LOCAL):
        if (ids == rank * LOCAL + j).any():
            return rank * LOCAL + j not in copied, j
    return False, LOCAL


def _drop_native(args, rank, j):
    """Routes to rank's native expert j re-pointed at another rank's expert (no route on it)."""
    ids = np.asarray(args[0]).copy()
    ids[ids == rank * LOCAL + j] = ((rank + 1) % EP) * LOCAL
    return (jnp.asarray(ids),) + args[1:]


# (t, rank, skew, c32, seed, native dropped, expected first_native): the first entry known with group 0 and group 1,
# unknown because the lowest hit native has a copy (the moves may take it), unknown with no native route
_EARLY = [(16, 0, True, False, 300, None, (True, 0)), (48, 2, True, True, 300, None, (True, 0)),
          (32, 3, True, True, 300, 0, (True, 1)), (32, 3, True, True, 301, None, (False, 0)),
          (8, 4, True, False, 301, None, (False, 1)), (16, 5, False, False, 302, "all", (False, LOCAL))]


@pytest.mark.parametrize("ovl", ["e", "a,d,e", "a,d,e,h"])
@pytest.mark.parametrize("t,rank,skew,c32,seed,drop,want", _EARLY)
def test_ep_routed_early_chunks_bitwise(ovl, t, rank, skew, c32, seed, drop, want):
    """Knob e (one weight chunk per ring slot started before the moves when the routes fix the first entry) keeps
    the bits. Chunks of 128 rows: the early chunks are all gate_up chunks, as served (6144 rows / 1536)."""
    g, args = _case(t, rank, seed=seed, skew=skew, c32=c32, chunk=128)
    for j in (range(LOCAL) if drop == "all" else () if drop is None else (drop,)):
        args = _drop_native(args, rank, j)
    assert _first_native_np(args, g, rank) == want
    ref = np.asarray(epr.served_reference(*args, g=g, interpret=True))
    got = np.asarray(epr.routed_call(*args, g=g, interpret=True, ovl=ovl))
    assert np.array_equal(got.view(np.uint16), ref.view(np.uint16))


def test_overlap_knobs_parse():
    assert epr.overlap_knobs("a+b2,d") == {"a", "b2", "d"}
    assert epr.overlap_knobs("a+d+e+h") == {"a", "d", "e", "h"}
    assert epr.overlap_knobs("") == frozenset()
    with pytest.raises(AssertionError):
        epr.overlap_knobs("b,b2")
    with pytest.raises(AssertionError):
        epr.overlap_knobs("b2,h")
    with pytest.raises(AssertionError):
        epr.overlap_knobs("x")


def test_overlap_knobs_per_bucket():
    """MKB_EP_OVERLAP per bucket ("<T>=<knobs>;*=<knobs>")."""
    spec = "8=a+d;*=a+b2+d"
    assert epr.overlap_knobs(spec, 8) == frozenset({"a", "d"})
    assert epr.overlap_knobs(spec, 16) == frozenset({"a", "b2", "d"})
    assert epr.overlap_knobs("16=a", 8) == frozenset()
    assert epr.overlap_knobs("a,b2,d", 24) == frozenset({"a", "b2", "d"})


@pytest.mark.parametrize("ovl,chunk", [("c,d", 256), ("a,c,d", 256), ("a,c,d,h", 256), ("a,c,d,e,h", 128),
                                       ("r", 256), ("a,d,r", 256), ("a,d,e,h,r", 128)])
@pytest.mark.parametrize("t,rank,skew,c32", [(16, 0, True, False), (32, 3, True, True), (8, 5, False, True)])
def test_ep_routed_col_passes_bitwise(ovl, chunk, t, rank, skew, c32):
    """Knob c (down projections in output-column passes, the combine per pass) and knob r (gate_up reads the gathered
    rows in place) keep the served bits."""
    if c32 and not _HAS_PAIRS:
        pytest.skip("no megablox.scale_pairs")
    g, args = _case(t, rank, seed=300 + t + rank, skew=skew, c32=c32, chunk=chunk)
    ref = np.asarray(epr.served_reference(*args, g=g, interpret=True))
    got = np.asarray(epr.routed_call(*args, g=g, interpret=True, ovl=ovl))
    assert np.array_equal(got.view(np.uint16), ref.view(np.uint16))
    assert np.abs(ref.astype(np.float32)).sum() > 0


def test_ep_routed_col_passes_no_local_route():
    """Knob c on a rank with no local route: the passes' combines still run (zeros)."""
    g, args = _case(16, 2, seed=7, chunk=128)
    ids = jnp.zeros_like(args[0]).at[:, :].set(0)  # every route on rank 0's experts
    args = (ids,) + args[1:]
    ref = np.asarray(epr.served_reference(*args, g=g, interpret=True))
    got = np.asarray(epr.routed_call(*args, g=g, interpret=True, ovl="a,c,d,e,h"))
    assert np.array_equal(got.view(np.uint16), ref.view(np.uint16))
