# SPDX-License-Identifier: Apache-2.0
"""MKB WS5 EP routed experts in one kernel == the served composition (replica moves, route prep, one-hot
gather, gmm_decode_stream + row mask, combine), bitwise, Pallas interpret."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import moe_replica_assign as rxa
from vllm_torchtpu.kernels.experimental.mkb import ep_routed as epr

EP, LOCAL, RED = 8, 2, 1
E = EP * LOCAL
G = LOCAL + RED


def _case(t, rank, seed, skew=False, c32=False):
    rng = np.random.default_rng(seed)
    k, f = 512, 256  # the stream needs H == 2F (as MiniMax-M3: 6144 = 2 x 3072)
    g = epr.EpGeom(t=t, topk=4, h=k, f=f, num_experts=E, ep=EP, local=LOCAL, groups=G, num_moves=EP * RED,
                   chunk=256, slots=3, scale_pairs=c32, refine=int(c32), skip_padded=c32)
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
