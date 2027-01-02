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
"""8-device parity for the fused MoE decode kernel (routed + shared expert +
in-kernel all-reduce, or its all-to-all + local sum DP mode), with the experts
TP-sliced (every rank holds all E) or EP-sharded (rank r holds global experts
[r*E, (r+1)*E)), whole or streamed in intermediate blocks; the shared expert is
always a TP slice, gated (Qwen3.5) or ungated with a routed scale (GLM-5.2)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    fused_moe_decode,
    fused_moe_decode_routed,
    plan_weight_ring,
    replica_holder_block,
    replica_source_block,
    vmem_bytes,
)
from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    fused_moe_decode_kernel as kernel_module,
)
from vllm_torchtpu.layers.adapter import fused_moe_decode as adapter

pytestmark = pytest.mark.multichip

N, H, INTER, INTER_S, E, TOPK = 8, 1024, 256, 128, 64, 10
F8 = jnp.float8_e4m3fn
GLM_SCALE = 2.5  # GLM-5.2's routed_scaling_factor
CLAMP = 10.0  # GLM-5.3's swiglu_limit, the GMM path's clamped SwiGLU limit


def _weights(mesh, rank, h, e):
    """Each rank's FP8 routed experts [e, ...] and shared expert slice, at
    hidden size h."""

    def gen(r):
        ks = jax.random.split(jax.random.fold_in(jax.random.key(3), r[0, 0]), 4)

        def q(w, axis):
            s = jnp.max(jnp.abs(w), axis=axis, keepdims=True) / 448.0
            return (w / s).astype(F8), s

        w1, w1_scale = q(jax.random.normal(ks[0], (e, h, 2 * INTER)) * 0.02, 1)
        w2, w2_scale = q(jax.random.normal(ks[1], (e, INTER, h)) * 0.02, 1)
        shared_w1, shared_w1_scale = q(
            jax.random.normal(ks[2], (h, 2 * INTER_S)) * 0.02, 0
        )
        shared_w2, shared_w2_scale = q(jax.random.normal(ks[3], (INTER_S, h)) * 0.02, 0)
        return (
            w1,
            w2,
            w1_scale[:, :, None, :],
            w2_scale[:, :, None, :],
            shared_w1,
            shared_w1_scale,
            shared_w2,
            shared_w2_scale,
        )

    return jax.jit(
        jax.shard_map(
            gen, mesh=mesh, in_specs=P("d"), out_specs=P("d"), check_vma=False
        )
    )(rank)


@pytest.fixture(scope="module")
def setup():
    if jax.default_backend() != "tpu" or jax.device_count() < N:
        pytest.skip("requires 8 TPU devices")
    mesh = Mesh(np.asarray(jax.devices()[:N]), ("d",))
    sh = NamedSharding(mesh, P("d"))
    rank = jax.device_put(np.arange(N, dtype=np.int32).reshape(N, 1), sh)
    weights = _weights(mesh, rank, H, E)
    shared_gate_weight = jax.device_put(
        jnp.asarray(np.random.default_rng(1).normal(size=(H, 1)) * 0.02, jnp.bfloat16),
        NamedSharding(mesh, P()),
    )
    return mesh, sh, rank, weights, shared_gate_weight


def _ffn(x, w1, w1_scale, w2, w2_scale, swiglu_limit=None):
    i = w2.shape[0]
    gu = jnp.dot(x, w1.astype(jnp.float32) * w1_scale)
    gate, up = gu[:, :i], gu[:, i:]
    if swiglu_limit is not None:
        gate = jnp.minimum(gate, swiglu_limit)
        up = jnp.clip(up, -swiglu_limit, swiglu_limit)
    return jnp.dot(jax.nn.silu(gate) * up, w2.astype(jnp.float32) * w2_scale)


def _routed(
    x, w1, w2, w1_scale, w2_scale, tw, ti, *, skip_expert=None, swiglu_limit=None
):
    out = jnp.zeros((x.shape[0], H), jnp.float32)
    for e in range(E):
        coeff = jnp.sum(
            jnp.where(ti == e, tw.astype(jnp.float32), 0.0), 1, keepdims=True
        )
        if e != skip_expert:
            out = out + coeff * _ffn(
                x, w1[e], w1_scale[e, 0], w2[e], w2_scale[e, 0], swiglu_limit
            )
    return out


def _reference(
    rank,
    x,
    w1,
    w2,
    w1_scale,
    w2_scale,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    shared_gate_weight,
    tw,
    ti,
    skip_expert=None,
    ep=False,
    glm=False,
    scale_shared=False,
    swiglu_limit=None,
):
    """The decomposed layer in f32: routed experts + gated shared expert + psum.
    glm: GLM-5.2 as vLLM's MoERunner computes it, routed x GLM_SCALE + ungated
    shared expert; scale_shared=True scales the shared expert too (wrong).
    swiglu_limit: every expert's SwiGLU clamped at it (GLM-5.3)."""
    if ep:
        ti = ti - rank.reshape(()) * E
    xf = x.astype(jnp.float32)
    shared = _ffn(
        xf, shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, swiglu_limit
    )
    if not glm:
        shared = (
            jax.nn.sigmoid(
                jnp.dot(x, shared_gate_weight, preferred_element_type=jnp.float32)
            )
            * shared
        )
    routed = _routed(
        xf,
        w1,
        w2,
        w1_scale,
        w2_scale,
        tw,
        ti,
        skip_expert=skip_expert,
        swiglu_limit=swiglu_limit,
    )
    if glm:
        routed = GLM_SCALE * routed
        shared = GLM_SCALE * shared if scale_shared else shared
    return jax.lax.psum(routed + shared, "d").astype(x.dtype)


def _fused(
    rank,
    x,
    w1,
    w2,
    w1_scale,
    w2_scale,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    shared_gate_weight,
    tw,
    ti,
    ep=False,
    glm=False,
    i_block=None,
    swiglu_limit=None,
    replica_weights=None,
):
    return fused_moe_decode(
        rank.reshape(-1),
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        None if glm else shared_gate_weight,
        tw,
        ti,
        n_ranks=N,
        expert_start=rank.reshape(()) * E if ep else None,
        routed_scale=GLM_SCALE if glm else 1.0,
        i_block=i_block,
        swiglu_limit=swiglu_limit,
        replica_weights=replica_weights,
    )


def _fallback(
    rank,
    x,
    w1,
    w2,
    w1_scale,
    w2_scale,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    shared_gate_weight,
    tw,
    ti,
    ep=False,
    glm=False,
    swiglu_limit=None,
):
    """The adapter's per-rank body with every token count above its cap: the GMM
    MoE + shared expert + psum path that replaces the kernel above it."""
    return adapter._layer(
        jnp.concatenate([rank, rank * E], axis=1),  # [[mesh index, first expert]]
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        shared_gate_weight,
        tw,
        ti,
        n_ranks=N,
        topk=TOPK,
        expert_parallel=ep,
        max_tokens=1,
        shared_gated=not glm,
        routed_scale=GLM_SCALE if glm else 1.0,
        swiglu_limit=swiglu_limit,
    )


def _inputs(setup, m, ep, padded, seed, x_scale=1.0, hot=False):
    """(run, ids): random routing for m tokens, replicated on every rank;
    run(fn) gives each rank's output, [N, m, H]. hot=True routes every token
    to experts 0 .. TOPK - 1 (in random order)."""
    mesh, sh, rank, weights, shared_gate_weight = setup
    rng = np.random.default_rng(seed)
    x = (rng.normal(size=(m, H)) * x_scale).astype(np.float32)
    n_global = N * E if ep else E
    ids = np.stack(
        [rng.choice(TOPK if hot else n_global, TOPK, replace=False) for _ in range(m)]
    ).astype(np.int32)
    tw = rng.dirichlet(np.ones(TOPK), size=m).astype(np.float32)
    if padded:
        tw[m - 3 :] = 0
    args = (
        rank,
        jax.device_put(jnp.tile(jnp.asarray(x, jnp.bfloat16), (N, 1)), sh),
        *weights,
        shared_gate_weight,
        jax.device_put(jnp.tile(jnp.asarray(tw, jnp.bfloat16), (N, 1)), sh),
        jax.device_put(jnp.tile(jnp.asarray(ids), (N, 1)), sh),
    )
    specs = (P("d"),) * 10 + (P(), P("d"), P("d"))

    def run(fn):
        out = jax.jit(
            jax.shard_map(
                fn, mesh=mesh, in_specs=specs, out_specs=P("d"), check_vma=False
            )
        )(*args)
        return np.asarray(out.astype(jnp.float32)).reshape(N, m, H)

    return run, ids


# "blocked" forces blocked mode (the one GLM-5.2's EP experts take) with ib
# 128: two blocks per expert.
_PATHS = {
    "kernel": _fused,
    "blocked": functools.partial(_fused, i_block=128),
    "gmm_fallback": _fallback,
}


def _max_rel(a, ref):
    return (
        np.linalg.norm(a - ref, axis=1) / np.maximum(np.linalg.norm(ref, axis=1), 1e-30)
    ).max()


@pytest.mark.parametrize("m", [8, 32])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("path", ["kernel", "blocked", "gmm_fallback"])
def test_matches_decomposed_layer(setup, m, padded, ep, path):
    if path != "kernel" and padded:
        pytest.skip("one padded case per mode")
    if path == "gmm_fallback" and m != 32:
        pytest.skip("one fallback case per mode")
    run, ids = _inputs(setup, m, ep, padded, seed=m)
    fn = _PATHS[path]
    got = run(functools.partial(fn, ep=ep))
    ref = run(functools.partial(_reference, ep=ep))
    assert all(np.array_equal(got[0], got[r]) for r in range(N)), "ranks disagree"
    assert np.isfinite(got).all()
    # FP8 activations and a BF16 all-reduce against f32 math: a few percent per row.
    assert _max_rel(got[0], ref[0]) < 0.08
    # Positive control: a reference missing one routed expert must fail the bound.
    # In EP mode the local id of expert ids[0, 0] is only that on its owner rank.
    broken = run(functools.partial(_reference, skip_expert=int(ids[0, 0]) % E, ep=ep))
    assert _max_rel(got[0], broken[0]) > 0.08


@pytest.mark.parametrize("path", ["kernel", "blocked", "gmm_fallback"])
def test_glm_ungated_shared_expert_routed_scale(setup, path):
    """GLM-5.2 under EP: no shared-expert gate and routed_scaling_factor 2.5 on
    the routed experts only, against the kernel-off composition. Must-fail
    control: the scale applied to the shared expert too."""
    run, _ = _inputs(setup, 32, ep=True, padded=True, seed=200)
    fn = _PATHS[path]
    got = run(functools.partial(fn, ep=True, glm=True))
    ref = run(functools.partial(_reference, ep=True, glm=True))
    assert np.isfinite(got).all()
    assert _max_rel(got[0], ref[0]) < 0.08
    wrong = run(functools.partial(_reference, ep=True, glm=True, scale_shared=True))
    assert _max_rel(got[0], wrong[0]) > 0.08


@pytest.mark.parametrize("path", ["kernel", "blocked", "gmm_fallback"])
def test_glm53_clamped_swiglu(setup, path):
    """GLM-5.3 under EP: GLM-5.2's convention with every expert's SwiGLU clamped
    at CLAMP, the shared expert's too. The hidden states are scaled so that the
    gate and up projections (std ~25) exceed the clamp. Must-fail control: the
    unclamped reference."""
    run, _ = _inputs(setup, 32, ep=True, padded=True, seed=300, x_scale=40.0)
    fn = _PATHS[path]
    got = run(functools.partial(fn, ep=True, glm=True, swiglu_limit=CLAMP))
    ref = run(functools.partial(_reference, ep=True, glm=True, swiglu_limit=CLAMP))
    assert np.isfinite(got).all()
    assert _max_rel(got[0], ref[0]) < 0.08
    wrong = run(functools.partial(_reference, ep=True, glm=True))
    assert _max_rel(got[0], wrong[0]) > 0.08


def test_vmem_bound_matches_build_limits():
    """The arming gate's estimate against the Qwen3.5-397B-A17B-FP8 sweep at 8
    ranks: TP (512 experts, i 128) builds at 512 tokens and not 1024; EP (64
    experts, i 1024) builds at 256 and not 512, both with whole experts at any
    token count. GLM-5.2 EP16 (16 experts of i 2048) streams blocks and fits the
    default cap of 256."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires a TPU")
    from jax.experimental.pallas import tpu as pltpu

    have = pltpu.get_tpu_info().vmem_capacity_bytes
    assert vmem_bytes(512, 4096, 128, 128, 512, 8, jnp.float8_e4m3fn) <= have
    assert vmem_bytes(1024, 4096, 128, 128, 512, 8, jnp.float8_e4m3fn) > have
    assert vmem_bytes(256, 4096, 1024, 128, 64, 8, jnp.float8_e4m3fn) <= have
    assert vmem_bytes(512, 4096, 1024, 128, 64, 8, jnp.float8_e4m3fn) > have
    for m in (16, 256, 4096):
        assert plan_weight_ring(m, 4096, 128, 128, 512, 8, F8)[0] is None
        assert plan_weight_ring(m, 4096, 1024, 128, 64, 8, F8)[0] is None
    assert plan_weight_ring(16, 6144, 2048, 128, 16, 16, F8) == (256, 6)
    assert vmem_bytes(256, 6144, 2048, 128, 16, 16, F8) <= have
    # Compact mode only where its buffers leave the dense ring as it is:
    # GLM-5.3-Flash EP8 (36 experts + 18 replica slots of i 2048) from 128
    # tokens; not Qwen3.5 EP, nor GLM-5.2 EP16, at 256.
    for m in (64, 128, 256):
        assert plan_weight_ring(m, 4096, 2048, 256, 54, 8, F8) == (256, 6)
        assert vmem_bytes(m, 4096, 2048, 256, 54, 8, F8) <= have
    assert kernel_module.compact_rows(64, 4096, 2048, 256, 54, 8, F8) is None
    assert kernel_module.compact_rows(256, 4096, 2048, 256, 54, 8, F8) == 32
    assert kernel_module.compact_rows(256, 4096, 1024, 128, 64, 8, F8) is None
    assert kernel_module.compact_rows(256, 6144, 2048, 128, 16, 16, F8) is None


@pytest.mark.parametrize("m", [8, 32, 128])
@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("i_block", [None, 128])
def test_scatter_rows_is_own_slice_of_all_reduce(setup, m, ep, i_block):
    """scatter_rows=True (DP attention: all-to-all + local sum, no all-gather)
    returns on rank r exactly rows [r*m/N, (r+1)*m/N) of the all-reduce mode's
    output. The BF16 wire (m/N % 16 == 0) is bit-identical; the FP32 wire used
    for small row counts differs only by the all-reduce's BF16 rounding, and so
    does the chip-paired all-reduce (from _PAIRED_AR_MIN_TOKENS rows), which
    rounds its pair sums. i_block: the same in blocked mode."""
    if i_block and m != 128:
        pytest.skip("one blocked case per mode")
    mesh, sh, rank, weights, shared_gate_weight = setup
    rng = np.random.default_rng(100 + m)
    x = rng.normal(size=(m, H)).astype(np.float32)
    n_global = N * E if ep else E
    ids = np.stack(
        [rng.choice(n_global, TOPK, replace=False) for _ in range(m)]
    ).astype(np.int32)
    tw = rng.dirichlet(np.ones(TOPK), size=m).astype(np.float32)
    args = (
        rank,
        jax.device_put(jnp.tile(jnp.asarray(x, jnp.bfloat16), (N, 1)), sh),
        *weights,
        shared_gate_weight,
        jax.device_put(jnp.tile(jnp.asarray(tw, jnp.bfloat16), (N, 1)), sh),
        jax.device_put(jnp.tile(jnp.asarray(ids), (N, 1)), sh),
    )
    specs = (P("d"),) * 10 + (P(), P("d"), P("d"))

    def call(rank, x, *rest, scatter_rows):
        return fused_moe_decode(
            rank.reshape(-1),
            x,
            *rest,
            n_ranks=N,
            expert_start=rank.reshape(()) * E if ep else None,
            scatter_rows=scatter_rows,
            i_block=i_block,
        )

    def run(scatter_rows):
        out = jax.jit(
            jax.shard_map(
                functools.partial(call, scatter_rows=scatter_rows),
                mesh=mesh,
                in_specs=specs,
                out_specs=P("d"),
                check_vma=False,
            )
        )(*args)
        return np.asarray(out.astype(jnp.float32))

    full = run(False).reshape(N, m, H)[0]
    own = run(True)
    assert own.shape == (m, H)
    assert np.isfinite(own).all()
    if (m // N) % 16 == 0 and m < kernel_module._PAIRED_AR_MIN_TOKENS:
        np.testing.assert_array_equal(own, full)
    else:
        rel = np.linalg.norm(own - full, axis=1) / np.maximum(
            np.linalg.norm(full, axis=1), 1e-30
        )
        assert rel.max() < 1e-2
    # Positive control: a one-row shift of the slices must not match.
    assert not np.allclose(np.roll(own, 1, axis=0), full, rtol=1e-2, atol=1e-3)


REPLICAS = 9  # replica slots per rank, as GLM-5.3-Flash is served (< E)


def _replicated(rank, x, w1, w2, w1_scale, w2_scale, *rest, zero=False, **kwargs):
    """_fused under EP with REPLICAS replica slots per rank, each holding local
    expert j of block replica_source_block(this rank, j, N), gathered from its
    owner. zero=True leaves the slots empty (the must-fail control)."""
    j = jnp.arange(REPLICAS)
    source = replica_source_block(rank.reshape(()), j, N)
    replicas = tuple(
        jnp.zeros_like(w[:REPLICAS])
        if zero
        else jax.lax.all_gather(w[:REPLICAS], "d")[source, j]
        for w in (w1, w2, w1_scale, w2_scale)
    )
    return _fused(
        rank,
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        *rest,
        ep=True,
        replica_weights=replicas,
        **kwargs,
    )


@pytest.mark.parametrize("m", [8, 32])
@pytest.mark.parametrize("blocked", [False, True])
@pytest.mark.parametrize("glm", [False, True])
def test_replicated_experts(setup, m, blocked, glm):
    """With replica slots each touched replicated expert runs on exactly one of
    its two holders, so the output still matches the decomposed layer. Must-fail
    control: empty replica slots drop the experts the assignment moved there
    (at 32 tokens; at 8 few experts move and one row can stay under the bound)."""
    run, _ = _inputs(setup, m, ep=True, padded=True, seed=400 + m)
    kwargs = {"glm": glm, "i_block": 128 if blocked else None}
    got = run(functools.partial(_replicated, **kwargs))
    ref = run(functools.partial(_reference, ep=True, glm=glm))
    assert all(np.array_equal(got[0], got[r]) for r in range(N)), "ranks disagree"
    assert np.isfinite(got).all()
    assert _max_rel(got[0], ref[0]) < 0.08
    if m == 32:
        empty = run(functools.partial(_replicated, zero=True, **kwargs))
        assert _max_rel(empty[0], ref[0]) > 0.08


def test_replica_placement():
    """Each block's first R experts have one other holder; every rank's R
    replica slots name distinct (block, expert) pairs it does not own, and
    holder and source are inverses."""
    for n in (2, 8, 16):
        held = set()
        for holder in range(n):
            for j in range(REPLICAS):
                block = replica_source_block(holder, j, n)
                assert block != holder
                assert replica_holder_block(block, j, n) == holder
                held.add((block, j))
        assert held == {(b, j) for b in range(n) for j in range(REPLICAS)}


def test_replica_blocks_balance():
    """Block-granular replica balance: every touched replicated expert's
    blocks each run on exactly one of its holders (the holder takes the last
    ones), untouched ones stay home, a capped expert keeps its first blocks
    home, and on a hot block the busiest rank streams fewer blocks than the
    whole-expert balance's busiest (3 touched experts at block 0, two of
    them replicated to block 1: 6 blocks vs 2 whole experts of 4)."""
    rng = np.random.default_rng(5)
    nblk = 4
    for n, r in ((2, 2), (8, REPLICAS), (8, 18)):
        for _ in range(20):
            touched_np = rng.random((n, r)) < 0.4
            own = touched_np.sum(1) + rng.integers(0, 4, n)
            caps_np = np.where(rng.random((n, r)) < 0.3, 1, nblk)
            touched = [[jnp.asarray(t) for t in row] for row in touched_np]
            loads = [jnp.int32(v) for v in own]
            caps = [[jnp.int32(c) for c in row] for row in caps_np]
            moved = kernel_module._balance_replica_blocks(
                touched, loads, caps, n=n, r=r, nblk=nblk
            )
            got = np.asarray([[int(v) for v in row] for row in moved])
            assert ((got >= 0) & (got <= caps_np)).all()
            assert (got[~touched_np] == 0).all()
            per_rank = nblk * own
            for b in range(n):
                for j in range(r):
                    per_rank[b] -= got[b, j]
                    per_rank[replica_holder_block(b, j, n)] += got[b, j]
            assert per_rank.sum() == nblk * own.sum() and (per_rank >= 0).all()
    touched = [[jnp.asarray(True)] * 2, [jnp.asarray(False)] * 2]
    loads = [jnp.int32(3), jnp.int32(0)]
    caps = [[jnp.int32(nblk)] * 2] * 2
    moved = kernel_module._balance_replica_blocks(
        touched, loads, caps, n=2, r=2, nblk=nblk
    )
    flags = kernel_module._balance_replicas(touched, loads, n=2, r=2)
    block_loads = [3 * nblk - int(moved[0][0]) - int(moved[0][1])]
    block_loads.append(int(moved[0][0]) + int(moved[0][1]))
    whole_loads = [3 - int(flags[0][0]) - int(flags[0][1])]
    whole_loads.append(int(flags[0][0]) + int(flags[0][1]))
    assert max(block_loads) == 6 and nblk * max(whole_loads) == 8


def _xla_routes(scores, bias, renormalize=True):
    """moe_routing.select_experts' noaux top-k in XLA: the routes the GMM path
    hands the kernel (bf16 weights, global ids)."""
    _, ids = jax.lax.top_k(scores + bias[None, :], TOPK)
    w = jnp.take_along_axis(scores, ids, axis=-1)
    if renormalize:
        w = w / jnp.maximum(w.sum(-1, keepdims=True), 1e-20)
    return w.astype(jnp.bfloat16), ids.astype(jnp.int32)


# 20 rows: padded to 32, the padding rows route nowhere; 128: every lane of the
# in-kernel top-k and the two-hop all-reduce; 144 and 256: two top-k passes.
@pytest.mark.parametrize("m", [8, 20, 32, 128, 144, 256])
@pytest.mark.parametrize("blocked", [False, True])
@pytest.mark.parametrize("replicas", [0, REPLICAS])
def test_routed_matches_xla_routing(setup, m, blocked, replicas):
    """The in-kernel router picks the experts XLA's top-k picks (ties to the
    lowest id) and weighs them as select_experts does, so the call matches
    fused_moe_decode fed XLA's routes, up to a renormalization's last bits.
    Must-fail control: dropping the correction bias changes the picks."""
    mesh, sh, rank, weights, _ = setup
    rng = np.random.default_rng(700 + m)
    logits = rng.normal(size=(m, N * E)).astype(np.float32)
    logits[:, :E] += 1.0  # a hot block, so replicas move
    scores = jax.nn.sigmoid(jnp.asarray(logits))
    bias = jnp.asarray(rng.normal(size=(N * E,)).astype(np.float32) * 0.1)
    x = jnp.asarray(rng.normal(size=(m, H)), jnp.bfloat16)
    tw, ti = _xla_routes(scores, bias)
    i_block = 128 if blocked else None

    def replica_slots(r, w1, w2, w1s, w2s):
        if not replicas:
            return None
        j = jnp.arange(replicas)
        source = replica_source_block(r.reshape(()), j, N)
        return tuple(
            jax.lax.all_gather(w[:replicas], "d")[source, j] for w in (w1, w2, w1s, w2s)
        )

    def routed(r, x, scores, bias, *ws, drop_bias=False):
        return fused_moe_decode_routed(
            r.reshape(-1),
            x,
            *ws,
            scores,
            None if drop_bias else bias,
            topk=TOPK,
            renormalize=True,
            n_ranks=N,
            expert_start=r.reshape(()) * E,
            routed_scale=GLM_SCALE,
            i_block=i_block,
            swiglu_limit=CLAMP,
            replica_weights=replica_slots(r, *ws[:4]),
        )

    def unfolded(r, x, tw, ti, *ws):
        return fused_moe_decode(
            r.reshape(-1),
            x,
            *ws,
            None,
            tw,
            ti,
            n_ranks=N,
            expert_start=r.reshape(()) * E,
            routed_scale=GLM_SCALE,
            i_block=i_block,
            swiglu_limit=CLAMP,
            replica_weights=replica_slots(r, *ws[:4]),
        )

    def run(fn, a, b, c):
        out = jax.jit(
            jax.shard_map(
                fn,
                mesh=mesh,
                in_specs=(P("d"), P(), P(), P()) + (P("d"),) * 8,
                out_specs=P("d"),
                check_vma=False,
            )
        )(rank, a, b, c, *weights)
        return np.asarray(out.astype(jnp.float32)).reshape(N, m, H)

    got = run(routed, x, scores, bias)
    ref = run(unfolded, x, tw, ti)
    assert all(np.array_equal(got[0], got[r]) for r in range(N)), "ranks disagree"
    assert np.isfinite(got).all()
    assert _max_rel(got[0], ref[0]) < 1e-2
    unbiased = run(functools.partial(routed, drop_bias=True), x, scores, bias)
    assert _max_rel(unbiased[0], ref[0]) > 0.08


@pytest.mark.parametrize("m", [128, 256])
@pytest.mark.parametrize("hot", [False, True])
@pytest.mark.parametrize("mode", ["blocked", "replicas", "whole", "routed"])
def test_compact_rows_match_dense_bitwise(setup, monkeypatch, m, hot, mode):
    """From _COMPACT_MIN_TOKENS rows on, each expert runs on its routed rows
    only; every accumulator row receives the same additions in the same order
    as in the dense loop, so the output is bit-identical to it. GLM-5.3's
    layer (EP, clamp, routed scale) streamed in blocks ("blocked", with replica
    slots "replicas"), as whole experts ("whole"), and routed in the kernel
    with replica slots ("routed"). hot=True routes every
    token to the same TOPK experts, so each takes every row, in several tiles.
    The output also matches the decomposed layer, and a reference missing one
    routed expert does not (must-fail control)."""
    i_block = None if mode == "whole" else 128
    slots = E + (REPLICAS if mode in ("replicas", "routed") else 0)
    run, ids = _inputs(setup, m, ep=True, padded=True, seed=800 + m, hot=hot)
    if mode == "routed":
        fn = functools.partial(_routed_from_routes, ids=ids, i_block=i_block)
    else:
        fn = _replicated if mode == "replicas" else functools.partial(_fused, ep=True)
        fn = functools.partial(fn, glm=True, i_block=i_block, swiglu_limit=CLAMP)
    plan = (m, H, INTER, INTER_S, slots, N, F8, i_block)
    assert kernel_module.compact_rows(*plan) is not None
    got = run(fn)
    monkeypatch.setattr(kernel_module, "_COMPACT_MIN_TOKENS", 1 << 30)
    assert kernel_module.compact_rows(*plan) is None
    dense = run(fn)
    assert np.isfinite(got).all()
    np.testing.assert_array_equal(got, dense)
    if mode == "routed":
        return  # its routes come from scores, not from ids: compared above
    ref = run(functools.partial(_reference, ep=True, glm=True, swiglu_limit=CLAMP))
    assert _max_rel(got[0], ref[0]) < 0.08
    broken = run(
        functools.partial(
            _reference,
            skip_expert=int(ids[0, 0]) % E,
            ep=True,
            glm=True,
            swiglu_limit=CLAMP,
        )
    )
    assert _max_rel(got[0], broken[0]) > 0.08


@pytest.mark.parametrize("m", [128, 256])
@pytest.mark.parametrize("ep", [False, True])
def test_chip_paired_all_reduce_matches_two_hops(setup, monkeypatch, m, ep):
    """From _PAIRED_AR_MIN_TOKENS rows on, the TP all-reduce sums chip pairs
    first: every rank returns the same output, within one bf16 rounding of the
    pair sums of the two hops' output (a bit-identical result would mean the
    paired path never ran); it matches the decomposed layer, and a reference
    missing one routed expert does not (must-fail control)."""
    run, ids = _inputs(setup, m, ep=ep, padded=True, seed=900 + m)
    fn = functools.partial(_fused, ep=ep)
    paired = run(fn)
    monkeypatch.setattr(kernel_module, "_PAIRED_AR_MIN_TOKENS", 1 << 30)
    two_hops = run(fn)
    assert all(np.array_equal(paired[0], paired[r]) for r in range(N)), "ranks disagree"
    assert np.isfinite(paired).all()
    assert not np.array_equal(paired, two_hops)
    assert _max_rel(paired[0], two_hops[0]) < 1e-2
    ref = run(functools.partial(_reference, ep=ep))
    assert _max_rel(paired[0], ref[0]) < 0.08
    broken = run(functools.partial(_reference, skip_expert=int(ids[0, 0]) % E, ep=ep))
    assert _max_rel(paired[0], broken[0]) > 0.08


def _routed_from_routes(rank, x, w1, w2, w1_scale, w2_scale, *rest, ids, i_block):
    """fused_moe_decode_routed with replica slots, its scores making every
    token pick `ids` (score 1 on the picked experts, else a small one)."""
    *shared, _gate, _tw, _ti = rest
    j = jnp.arange(REPLICAS)
    source = replica_source_block(rank.reshape(()), j, N)
    replicas = tuple(
        jax.lax.all_gather(w[:REPLICAS], "d")[source, j]
        for w in (w1, w2, w1_scale, w2_scale)
    )
    m = x.shape[0]
    picked = (
        jnp.zeros((m, N * E), jnp.float32)
        .at[jnp.arange(m)[:, None], jnp.asarray(ids)]
        .set(1.0)
    )
    scores = jax.nn.sigmoid(picked * 4.0 - 2.0 + 0.01 * jnp.arange(N * E) / (N * E))
    return fused_moe_decode_routed(
        rank.reshape(-1),
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        *shared,
        scores,
        None,
        topk=TOPK,
        renormalize=True,
        n_ranks=N,
        expert_start=rank.reshape(()) * E,
        routed_scale=GLM_SCALE,
        i_block=i_block,
        swiglu_limit=CLAMP,
        replica_weights=replicas,
    )


@pytest.fixture(scope="module")
def wide_weights(setup):
    """Routed + shared expert weights at GLM-5.3-Flash's hidden size."""
    mesh, _, rank, _, _ = setup
    return _weights(mesh, rank, 4096, 16)


# Live rows of a 16-row step: each one-hop bucket, rows between buckets, and
# 9 and 16, which take the two hops.
@pytest.mark.parametrize("live", [1, 2, 3, 4, 5, 8, 9, 16])
@pytest.mark.parametrize("wide", [False, True])
def test_one_hop_all_reduce_matches_two_hops(
    setup, wide_weights, monkeypatch, live, wide
):
    """A 16-row step whose routed rows are few sends only those rows'
    partials, in one hop, and each rank sums the n partials in rank order as
    the two hops sum a chunk: the rows it sends match the two-hop call
    bitwise, and the rows past them come out 0 where the two hops return the
    shared expert's output (the check that one hop ran). At h = 4096 a single
    live row is its own bucket; at h = 1024 it rounds up to two."""
    mesh, _, rank, weights, _ = setup
    weights = wide_weights if wide else weights
    e, h = weights[0].shape[0] // N, weights[0].shape[1]  # global [N e, h, ...]
    m = kernel_module._ONE_HOP_M
    rng = np.random.default_rng(900 + live)
    scores = jax.nn.sigmoid(jnp.asarray(rng.normal(size=(m, N * e)), jnp.float32))
    scores = jnp.where(jnp.arange(m)[:, None] < live, scores, 0.0)
    x = jnp.asarray(rng.normal(size=(m, h)), jnp.bfloat16)

    def routed(r, x, scores, *ws):
        j = jnp.arange(REPLICAS)
        source = replica_source_block(r.reshape(()), j, N)
        replicas = tuple(
            jax.lax.all_gather(w[:REPLICAS], "d")[source, j] for w in ws[:4]
        )
        return fused_moe_decode_routed(
            r.reshape(-1),
            x,
            *ws,
            scores,
            None,
            topk=TOPK,
            renormalize=True,
            n_ranks=N,
            expert_start=r.reshape(()) * e,
            routed_scale=GLM_SCALE,
            i_block=128,
            swiglu_limit=CLAMP,
            replica_weights=replicas,
        )

    def run():
        out = jax.jit(
            jax.shard_map(
                routed,
                mesh=mesh,
                in_specs=(P("d"), P(), P()) + (P("d"),) * 8,
                out_specs=P("d"),
                check_vma=False,
            )
        )(rank, x, scores, *weights)
        return np.asarray(out.astype(jnp.float32)).reshape(N, m, h)

    got = run()
    monkeypatch.setattr(kernel_module, "_ONE_HOP_M", 0)
    two_hops = run()
    assert np.isfinite(got).all() and np.isfinite(two_hops).all()
    assert all(np.array_equal(got[0], got[r]) for r in range(N)), "ranks disagree"
    sent = [
        lb
        for lb in kernel_module._ONE_HOP_ROWS
        if lb >= live and (h * lb // m) % 128 == 0
    ]
    rows = sent[0] if sent else m
    np.testing.assert_array_equal(got[:, :rows], two_hops[:, :rows])
    if rows < m:
        assert (got[:, rows:] == 0).all()
        assert (two_hops[:, rows:] != 0).any()


# "fixed": tokens route to unreplicated experts too, so each rank streams one
# before its replica balance; "replicated": only to replicated experts (local
# j < REPLICAS), so each rank streams the first blocks of a replicated one,
# which the balance then keeps home.
@pytest.mark.parametrize("m", [8, 32])
@pytest.mark.parametrize("routes", ["fixed", "replicated"])
def test_dense_reorder_matches_slot_order(setup, monkeypatch, m, routes):
    """Up to _DENSE_REORDER_MAX_TOKENS rows the routed kernel streams a lead
    expert first and balances replicas by blocks; the output matches
    the same call with both off (whole experts in slot order) up to the
    accumulation order, and ranks agree."""
    rng = np.random.default_rng(1000 + m)
    if routes == "fixed":
        pool = np.arange(N * E)
    else:
        pool = np.asarray([b * E + j for b in range(N) for j in range(REPLICAS)])
    ids = np.stack([rng.choice(pool, TOPK, replace=False) for _ in range(m)])
    run, _ = _inputs(setup, m, ep=True, padded=False, seed=1100 + m)
    fn = functools.partial(_routed_from_routes, ids=ids, i_block=128)
    got = run(fn)
    monkeypatch.setattr(kernel_module, "_DENSE_REORDER_MAX_TOKENS", 0)
    slot_order = run(fn)
    assert np.isfinite(got).all()
    assert all(np.array_equal(got[0], got[r]) for r in range(N)), "ranks disagree"
    assert _max_rel(got[0], slot_order[0]) < 1e-2
