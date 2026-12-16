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
"""1-device (n_ranks=1) and 8-device parity for the fused MoE decode kernel
(routed + shared expert + in-kernel all-reduce or local-only epilogue, or its
all-to-all + local sum DP mode), with the experts TP-sliced (every rank holds
all E) or EP-sharded (rank r holds global experts [r*E, (r+1)*E)), whole or
streamed in intermediate blocks; the shared expert is always a TP slice, gated
(Qwen3.5) or ungated with a routed scale (GLM-5.2)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    fused_moe_decode,
    fused_moe_decode_from_logits,
    plan_weight_ring,
    vmem_bytes,
)
from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    fused_moe_decode_kernel as kernel_module,
)
from vllm_torchtpu.kernels.router_topk import router_topk
from vllm_torchtpu.layers.adapter import fused_moe_decode as adapter

N, H, INTER, INTER_S, E, TOPK = 8, 1024, 256, 128, 64, 10
F8 = jnp.float8_e4m3fn
GLM_SCALE = 2.5  # GLM-5.2's routed_scaling_factor


def _make_setup(n_ranks: int):
    if jax.default_backend() != "tpu" or jax.device_count() < n_ranks:
        pytest.skip(f"requires {n_ranks} TPU device(s)")
    mesh = Mesh(np.asarray(jax.devices()[:n_ranks]), ("d",))
    sh = NamedSharding(mesh, P("d"))
    rank = jax.device_put(np.arange(n_ranks, dtype=np.int32).reshape(n_ranks, 1), sh)

    def gen(r):
        ks = jax.random.split(jax.random.fold_in(jax.random.key(3), r[0, 0]), 4)

        def q(w, axis):
            s = jnp.max(jnp.abs(w), axis=axis, keepdims=True) / 448.0
            return (w / s).astype(F8), s

        w1, w1_scale = q(jax.random.normal(ks[0], (E, H, 2 * INTER)) * 0.02, 1)
        w2, w2_scale = q(jax.random.normal(ks[1], (E, INTER, H)) * 0.02, 1)
        shared_w1, shared_w1_scale = q(
            jax.random.normal(ks[2], (H, 2 * INTER_S)) * 0.02, 0
        )
        shared_w2, shared_w2_scale = q(jax.random.normal(ks[3], (INTER_S, H)) * 0.02, 0)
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

    weights = jax.jit(
        jax.shard_map(
            gen, mesh=mesh, in_specs=P("d"), out_specs=P("d"), check_vma=False
        )
    )(rank)
    shared_gate_weight = jax.device_put(
        jnp.asarray(np.random.default_rng(1).normal(size=(H, 1)) * 0.02, jnp.bfloat16),
        NamedSharding(mesh, P()),
    )
    return mesh, sh, rank, weights, shared_gate_weight


@pytest.fixture(scope="module")
def setup():
    return _make_setup(N)


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(1, marks=pytest.mark.tpu_test),
        pytest.param(N, marks=pytest.mark.multichip),
    ],
)
def setup_n(request):
    return request.param, _make_setup(request.param)


def _ffn(x, w1, w1_scale, w2, w2_scale):
    i = w2.shape[0]
    gu = jnp.dot(x, w1.astype(jnp.float32) * w1_scale)
    return jnp.dot(
        jax.nn.silu(gu[:, :i]) * gu[:, i:], w2.astype(jnp.float32) * w2_scale
    )


def _routed(x, w1, w2, w1_scale, w2_scale, tw, ti, *, skip_expert=None):
    out = jnp.zeros((x.shape[0], H), jnp.float32)
    for e in range(E):
        coeff = jnp.sum(
            jnp.where(ti == e, tw.astype(jnp.float32), 0.0), 1, keepdims=True
        )
        if e != skip_expert:
            out = out + coeff * _ffn(x, w1[e], w1_scale[e, 0], w2[e], w2_scale[e, 0])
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
):
    """The decomposed layer in f32: routed experts + gated shared expert + psum.
    glm: GLM-5.2 as vLLM's MoERunner computes it, routed x GLM_SCALE + ungated
    shared expert; scale_shared=True scales the shared expert too (wrong)."""
    if ep:
        ti = ti - rank.reshape(()) * E
    xf = x.astype(jnp.float32)
    shared = _ffn(xf, shared_w1, shared_w1_scale, shared_w2, shared_w2_scale)
    if not glm:
        shared = (
            jax.nn.sigmoid(
                jnp.dot(x, shared_gate_weight, preferred_element_type=jnp.float32)
            )
            * shared
        )
    routed = _routed(xf, w1, w2, w1_scale, w2_scale, tw, ti, skip_expert=skip_expert)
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
    n_ranks=N,
    fold=False,
):
    if fold:  # [mesh index, first expert], as the adapter's rank buffer holds
        rank = jnp.concatenate([rank, rank * E], axis=1)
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
        n_ranks=n_ranks,
        expert_start=("rank" if fold else rank.reshape(()) * E) if ep else None,
        routed_scale=GLM_SCALE if glm else 1.0,
        i_block=i_block,
        fold=fold,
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
    n_ranks=N,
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
        n_ranks=n_ranks,
        topk=TOPK,
        expert_parallel=ep,
        max_tokens=1,
        shared_gated=not glm,
        routed_scale=GLM_SCALE if glm else 1.0,
    )


def _inputs(setup, m, ep, padded, seed, *, n_ranks=N):
    """(run, ids): random routing for m tokens, replicated on every rank;
    run(fn) gives each rank's output, [n_ranks, m, H]."""
    mesh, sh, rank, weights, shared_gate_weight = setup
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(m, H)).astype(np.float32)
    n_global = n_ranks * E if ep else E
    ids = np.stack(
        [rng.choice(n_global, TOPK, replace=False) for _ in range(m)]
    ).astype(np.int32)
    tw = rng.dirichlet(np.ones(TOPK), size=m).astype(np.float32)
    if padded:
        tw[m - 3 :] = 0
    args = (
        rank,
        jax.device_put(jnp.tile(jnp.asarray(x, jnp.bfloat16), (n_ranks, 1)), sh),
        *weights,
        shared_gate_weight,
        jax.device_put(jnp.tile(jnp.asarray(tw, jnp.bfloat16), (n_ranks, 1)), sh),
        jax.device_put(jnp.tile(jnp.asarray(ids), (n_ranks, 1)), sh),
    )
    specs = (P("d"),) * 10 + (P(), P("d"), P("d"))

    def run(fn):
        out = jax.jit(
            jax.shard_map(
                fn, mesh=mesh, in_specs=specs, out_specs=P("d"), check_vma=False
            )
        )(*args)
        return np.asarray(out.astype(jnp.float32)).reshape(n_ranks, m, H)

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
def test_matches_decomposed_layer(setup_n, m, padded, ep, path):
    n_ranks, setup = setup_n
    if path != "kernel" and padded:
        pytest.skip("one padded case per mode")
    if path == "gmm_fallback" and m != 32:
        pytest.skip("one fallback case per mode")
    if n_ranks == 1 and ep:
        pytest.skip("EP requires multiple ranks")
    run, ids = _inputs(setup, m, ep, padded, seed=m, n_ranks=n_ranks)
    fn = _PATHS[path]
    got = run(functools.partial(fn, ep=ep, n_ranks=n_ranks))
    ref = run(functools.partial(_reference, ep=ep))
    assert all(np.array_equal(got[0], got[r]) for r in range(n_ranks)), "ranks disagree"
    assert np.isfinite(got).all()
    # FP8 activations and a BF16 all-reduce against f32 math: a few percent per row.
    assert _max_rel(got[0], ref[0]) < 0.08
    # Positive control: a reference missing one routed expert must fail the bound.
    # In EP mode the local id of expert ids[0, 0] is only that on its owner rank.
    broken = run(functools.partial(_reference, skip_expert=int(ids[0, 0]) % E, ep=ep))
    assert _max_rel(got[0], broken[0]) > 0.08


@pytest.mark.parametrize("m", [8, 32])
@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("glm", [False, True])
@pytest.mark.parametrize("i_block", [None, 128])
def test_fold_is_bitwise_the_unfolded_call(setup_n, m, ep, glm, i_block):
    """fold=True builds the route-weight table, active mask and shared gate in
    the kernel. Ungated, every output bit matches the XLA-built inputs' call;
    gated, the in-kernel gate dot may differ from XLA's in its last bit."""
    n_ranks, setup = setup_n
    if n_ranks == 1 and ep:
        pytest.skip("EP requires multiple ranks")
    run, _ = _inputs(setup, m, ep, padded=True, seed=300 + m, n_ranks=n_ranks)
    path = functools.partial(_fused, ep=ep, glm=glm, i_block=i_block, n_ranks=n_ranks)
    unfolded = run(path)
    folded = run(functools.partial(path, fold=True))
    if glm:
        assert np.array_equal(folded, unfolded)
    else:
        assert _max_rel(folded[0], unfolded[0]) < 1e-2


def _xla_router(logits, dtype):
    """moe_routing.select_experts with the rowmax top-k: softmax, top-TOPK
    (ties to the lowest id), renormalized, rounded to `dtype`; a NaN row (a
    padded token) gets weight 0."""
    scores = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
    tw, ti = router_topk(scores, TOPK)
    tw = tw / jnp.maximum(tw.sum(-1, keepdims=True), 1e-20)
    tw = jnp.where(jnp.isnan(logits[:, :1]), 0.0, tw)
    return tw.astype(dtype), ti


@pytest.mark.parametrize("m", [8, 32, 128, 256])
@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("ties", [False, True])
def test_router_in_kernel_matches_xla_router(setup_n, m, ep, ties):
    """fused_moe_decode_from_logits routes in the kernel: the same experts as
    the XLA router, route weights equal up to the last bit of the softmax, so
    the output matches the folded call fed the XLA router's routes. Padded
    rows (NaN logits) route nowhere. Must-fail control: a reference with the
    lowest-ranked route of every row dropped. ties: integer logits, so many
    experts tie and the lowest id must win, as in the XLA router."""
    n_ranks, setup = setup_n
    if n_ranks == 1 and ep:
        pytest.skip("EP requires multiple ranks")
    if ties and m != 32:
        pytest.skip("one tie case per mode")
    mesh, sh, rank, weights, shared_gate_weight = setup
    rng = np.random.default_rng(500 + m)
    n_global = n_ranks * E if ep else E
    x = rng.normal(size=(m, H)).astype(np.float32)
    logits = (rng.normal(size=(m, n_global)) * 2).astype(np.float32)
    if ties:
        logits = np.round(logits)
    logits[m - 3 :] = np.nan
    args = (
        rank,
        jax.device_put(jnp.tile(jnp.asarray(x, jnp.bfloat16), (n_ranks, 1)), sh),
        *weights,
        shared_gate_weight,
        jax.device_put(jnp.tile(jnp.asarray(logits, jnp.bfloat16), (n_ranks, 1)), sh),
    )
    specs = (P("d"),) * 10 + (P(), P("d"))

    def run(fn):
        out = jax.jit(
            jax.shard_map(
                fn, mesh=mesh, in_specs=specs, out_specs=P("d"), check_vma=False
            )
        )(*args)
        return np.asarray(out.astype(jnp.float32)).reshape(n_ranks, m, H)

    def in_kernel(rank, x, *rest):
        *w, gate, lg = rest
        rank = jnp.concatenate([rank, rank * E], axis=1).reshape(-1)
        return fused_moe_decode_from_logits(
            rank,
            x,
            *w,
            gate,
            lg,
            topk=TOPK,
            renormalize=True,
            n_ranks=n_ranks,
            expert_start="rank" if ep else None,
        )

    def xla_routed(rank, x, *rest, drop_last=False):
        *w, gate, lg = rest
        tw, ti = _xla_router(lg, x.dtype)
        if drop_last:
            tw = tw.at[:, -1].set(0)
        return _fused(rank, x, *w, gate, tw, ti, ep=ep, n_ranks=n_ranks, fold=True)

    got = run(in_kernel)
    ref = run(xla_routed)
    assert np.isfinite(got).all()
    assert all(np.array_equal(got[0], got[r]) for r in range(n_ranks)), "ranks disagree"
    assert _max_rel(got[0], ref[0]) < 1e-2
    broken = run(functools.partial(xla_routed, drop_last=True))
    assert _max_rel(got[0, : m - 3], broken[0, : m - 3]) > 1e-2


@pytest.mark.multichip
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


@pytest.mark.tpu_test
def test_vmem_bound_matches_build_limits():
    """The arming gate's estimate against the Qwen3.5-397B-A17B-FP8 sweep at 8
    ranks: TP (512 experts, i 128) builds at 512 tokens and not 1024; EP (64
    experts, i 1024) builds at 256 and not 512, both with whole experts at any
    token count. GLM-5.2 EP16 (16 experts of i 2048) streams blocks and fits the
    default cap of 256. At n_ranks=1, collective scratch buffers are omitted."""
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
    # Whole-expert ring depth by bytes held (_RING_AHEAD_BYTES): 3 MiB experts
    # (Qwen3.5-35B-A3B at EP4) take 4 slots, 1.5 MiB TP slices 6, 12 MiB 3.
    assert plan_weight_ring(16, 2048, 512, 128, 64, 4, F8) == (None, 4)
    assert plan_weight_ring(16, 4096, 128, 128, 512, 8, F8) == (None, 6)
    assert plan_weight_ring(16, 4096, 1024, 128, 64, 8, F8) == (None, 3)
    # TP=1 Qwen3.5-35B-A3B shape fits default cap and omits collective scratch
    # (acc_bf16 [m, h] + recv [n, m, h/n] + red [m, h/n] in bf16).
    vmem_1 = vmem_bytes(256, 2048, 512, 512, 256, 1, F8)
    vmem_8 = vmem_bytes(256, 2048, 512, 512, 256, 8, F8)
    assert vmem_1 <= have
    assert vmem_8 - vmem_1 == 256 * (2 * 2048 + 2048 // 8) * 2


@pytest.mark.tpu_test
def test_scoped_vmem_limit_covers_declared_and_leaves_the_rest():
    """The call's compiler limit covers what it declares plus the reserve, and
    at Qwen3.5-35B-A3B EP4 decode sizes leaves VMEM to the program around it."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires a TPU")
    from jax.experimental.pallas import tpu as pltpu

    have = pltpu.get_tpu_info().vmem_capacity_bytes
    for m in (16, 64, 128):
        ib, nb = plan_weight_ring(m, 2048, 512, 128, 64, 4, F8)
        w = 512 if ib is None else ib
        limit = kernel_module._vmem_limit_bytes(m, 2048, w, nb, 128, 64, 4, 1, False)
        declared = vmem_bytes(m, 2048, 512, 128, 64, 4, F8)
        assert declared + kernel_module._VMEM_RESERVE <= limit < have
        if m == 16:
            assert limit < have // 2


@pytest.mark.parametrize("m", [8, 32, 128])
@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("i_block", [None, 128])
def test_scatter_rows_is_own_slice_of_all_reduce(setup_n, m, ep, i_block):
    """scatter_rows=True (DP attention: all-to-all + local sum, no all-gather)
    returns on rank r exactly rows [r*m/n, (r+1)*m/n) of the all-reduce mode's
    output. The BF16 wire (m/n % 16 == 0) is bit-identical; the FP32 wire used
    for small row counts differs only by the all-reduce's BF16 rounding.
    i_block: the same in blocked mode."""
    n_ranks, setup = setup_n
    if i_block and m != 128:
        pytest.skip("one blocked case per mode")
    if n_ranks == 1 and ep:
        pytest.skip("EP requires multiple ranks")
    mesh, sh, rank, weights, shared_gate_weight = setup
    rng = np.random.default_rng(100 + m)
    x = rng.normal(size=(m, H)).astype(np.float32)
    n_global = n_ranks * E if ep else E
    ids = np.stack(
        [rng.choice(n_global, TOPK, replace=False) for _ in range(m)]
    ).astype(np.int32)
    tw = rng.dirichlet(np.ones(TOPK), size=m).astype(np.float32)
    args = (
        rank,
        jax.device_put(jnp.tile(jnp.asarray(x, jnp.bfloat16), (n_ranks, 1)), sh),
        *weights,
        shared_gate_weight,
        jax.device_put(jnp.tile(jnp.asarray(tw, jnp.bfloat16), (n_ranks, 1)), sh),
        jax.device_put(jnp.tile(jnp.asarray(ids), (n_ranks, 1)), sh),
    )
    specs = (P("d"),) * 10 + (P(), P("d"), P("d"))

    def call(rank, x, *rest, scatter_rows):
        return fused_moe_decode(
            rank.reshape(-1),
            x,
            *rest,
            n_ranks=n_ranks,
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

    full = run(False).reshape(n_ranks, m, H)[0]
    own = run(True)
    assert own.shape == (m, H)
    assert np.isfinite(own).all()
    if (m // n_ranks) % 16 == 0:
        np.testing.assert_array_equal(own, full)
    else:
        rel = np.linalg.norm(own - full, axis=1) / np.maximum(
            np.linalg.norm(full, axis=1), 1e-30
        )
        assert rel.max() < 1e-2
    # Positive control: a one-row shift of the slices must not match.
    assert not np.allclose(np.roll(own, 1, axis=0), full, rtol=1e-2, atol=1e-3)


@pytest.mark.multichip
@pytest.mark.parametrize("m", [8, 32])
@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("fold", [False, True])
def test_one_shot_all_reduce_is_bitwise_the_two_hop(setup, m, ep, fold, monkeypatch):
    """Up to _ONE_SHOT_MAX_ROWS rows the all-reduce is one hop, summing every
    column in the order the two-hop form sums its chunk: every bit matches."""
    assert m <= kernel_module._ONE_SHOT_MAX_ROWS
    run, _ = _inputs(setup, m, ep, padded=True, seed=500 + m)
    path = functools.partial(_fused, ep=ep, fold=fold)
    one_shot = run(path)
    monkeypatch.setattr(kernel_module, "_ONE_SHOT_MAX_ROWS", 0)
    two_hop = run(path)
    assert np.isfinite(one_shot).all()
    assert all(np.array_equal(one_shot[0], one_shot[r]) for r in range(N))
    np.testing.assert_array_equal(one_shot, two_hop)


@pytest.mark.multichip
@pytest.mark.parametrize("m,live", [(16, 3), (16, 4), (16, 7), (16, 12), (32, 5)])
@pytest.mark.parametrize("ep", [False, True])
def test_one_shot_sends_only_live_rows(setup, m, live, ep, monkeypatch):
    """With the router in the kernel, the one-hop all-reduce sends only the
    rows up to the last row with finite logits, in buckets of a quarter or half
    of the padded rows: those rows match the full send bitwise, and the padded
    rows past the bucket come out 0."""
    mesh, sh, rank, weights, shared_gate_weight = setup
    rng = np.random.default_rng(700 + m + live)
    n_global = N * E if ep else E
    x = rng.normal(size=(m, H)).astype(np.float32)
    logits = (rng.normal(size=(m, n_global)) * 2).astype(np.float32)
    logits[live:] = np.nan
    args = (
        rank,
        jax.device_put(jnp.tile(jnp.asarray(x, jnp.bfloat16), (N, 1)), sh),
        *weights,
        shared_gate_weight,
        jax.device_put(jnp.tile(jnp.asarray(logits, jnp.bfloat16), (N, 1)), sh),
    )

    def in_kernel(rank, x, *rest):
        *w, gate, lg = rest
        rank = jnp.concatenate([rank, rank * E], axis=1).reshape(-1)
        return fused_moe_decode_from_logits(
            rank,
            x,
            *w,
            gate,
            lg,
            topk=TOPK,
            renormalize=True,
            n_ranks=N,
            expert_start="rank" if ep else None,
        )

    def run():
        out = jax.jit(
            jax.shard_map(
                in_kernel,
                mesh=mesh,
                in_specs=(P("d"),) * 10 + (P(), P("d")),
                out_specs=P("d"),
                check_vma=False,
            )
        )(*args)
        return np.asarray(out.astype(jnp.float32)).reshape(N, m, H)

    sent = next((b for b in kernel_module._live_row_buckets(m, H) if live <= b), m)
    assert sent < m or live > m // 2
    live_rows = run()
    monkeypatch.setattr(kernel_module, "_ONE_SHOT_ROW_FRACTIONS", ())
    full = run()
    assert np.isfinite(live_rows).all()
    assert all(np.array_equal(live_rows[0], live_rows[r]) for r in range(N))
    np.testing.assert_array_equal(live_rows[:, :sent], full[:, :sent])
    assert not live_rows[:, sent:].any()


@pytest.mark.multichip
@pytest.mark.parametrize("m,live", [(16, 4), (32, 29), (128, 100)])
def test_transposed_topk_is_bitwise_the_lane_topk(setup, m, live, monkeypatch):
    """With BF16 logits the in-kernel top-k runs with tokens on lanes and the
    route weights are written after the ring is primed (EP here: n = N * E is
    a multiple of 128): the output is the lane-wise top-k's to the bit."""
    mesh, sh, rank, weights, shared_gate_weight = setup
    rng = np.random.default_rng(900 + m)
    x = rng.normal(size=(m, H)).astype(np.float32)
    logits = np.round(rng.normal(size=(m, N * E)) * 2).astype(np.float32)  # ties
    logits[live:] = np.nan
    args = (
        rank,
        jax.device_put(jnp.tile(jnp.asarray(x, jnp.bfloat16), (N, 1)), sh),
        *weights,
        shared_gate_weight,
        jax.device_put(jnp.tile(jnp.asarray(logits, jnp.bfloat16), (N, 1)), sh),
    )

    def in_kernel(rank, x, *rest):
        *w, gate, lg = rest
        rank = jnp.concatenate([rank, rank * E], axis=1).reshape(-1)
        return fused_moe_decode_from_logits(
            rank,
            x,
            *w,
            gate,
            lg,
            topk=TOPK,
            renormalize=True,
            n_ranks=N,
            expert_start="rank",
        )

    def run():
        out = jax.jit(
            jax.shard_map(
                in_kernel,
                mesh=mesh,
                in_specs=(P("d"),) * 10 + (P(), P("d")),
                out_specs=P("d"),
                check_vma=False,
            )
        )(*args)
        return np.asarray(out.astype(jnp.float32)).reshape(N, m, H)

    transposed = run()
    monkeypatch.setattr(kernel_module, "_TRANSPOSED_TOPK_MAX_ROWS", 0)
    lane = run()
    assert np.isfinite(transposed[:, :live]).all()
    np.testing.assert_array_equal(transposed[:, :live], lane[:, :live])
