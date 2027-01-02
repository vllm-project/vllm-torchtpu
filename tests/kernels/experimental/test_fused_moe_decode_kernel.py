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
(Qwen3.5) or ungated with a routed scale (GLM-5.2), FP8 or bf16."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    fused_moe_decode,
    plan_weight_ring,
    vmem_bytes,
)
from vllm_torchtpu.layers.adapter import fused_moe_decode as adapter
from vllm_torchtpu.layers.core.fused_moe_gmm import GmmFp8MoeSchedule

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


# The bf16 shared expert's weights lie on the FP8 grid times this power of two,
# so the same weights also exist exactly as FP8 with a per-channel scale: the
# must-fail control runs them through the quantized shared path, where only
# the activations are rounded differently.
_SHARED_STEP = 2.0**-12


def _bf16_shared_weights(setup, *, as_fp8=False):
    """Each rank's shared-expert slice (shared_w1 [H, 2 i_s], scale, shared_w2
    [i_s, H], scale). bf16 weights with all-ones stand-ins for the scales (the
    f32 reference is then the same function), or with as_fp8 the identical
    values as FP8 with a _SHARED_STEP scale."""
    mesh, _, rank, _, _ = setup

    def gen(r):
        ks = jax.random.split(jax.random.fold_in(jax.random.key(5), r[0, 0]), 2)
        w1 = (jax.random.normal(ks[0], (H, 2 * INTER_S)) * 64).astype(F8)
        w2 = (jax.random.normal(ks[1], (INTER_S, H)) * 64).astype(F8)
        if as_fp8:
            return (
                w1,
                jnp.full((1, 2 * INTER_S), _SHARED_STEP, jnp.float32),
                w2,
                jnp.full((1, H), _SHARED_STEP, jnp.float32),
            )
        return (
            (w1.astype(jnp.float32) * _SHARED_STEP).astype(jnp.bfloat16),
            jnp.ones((1, 2 * INTER_S), jnp.float32),
            (w2.astype(jnp.float32) * _SHARED_STEP).astype(jnp.bfloat16),
            jnp.ones((1, H), jnp.float32),
        )

    return jax.jit(
        jax.shard_map(
            gen, mesh=mesh, in_specs=P("d"), out_specs=P("d"), check_vma=False
        )
    )(rank)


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
        n_ranks=n_ranks,
        expert_start=rank.reshape(()) * E if ep else None,
        routed_scale=GLM_SCALE if glm else 1.0,
        i_block=i_block,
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
    MoE + shared expert + psum path that replaces the kernel above it, run with
    the default grouped matmul schedule."""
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
        gmm_schedule=GmmFp8MoeSchedule(),
        shared_gated=not glm,
        routed_scale=GLM_SCALE if glm else 1.0,
    )


def _inputs(setup, m, ep, padded, seed, *, n_ranks=N, shared=None, routed=True):
    """(run, ids): random routing for m tokens, replicated on every rank;
    run(fn) gives each rank's output, [n_ranks, m, H]. shared: replaces the
    FP8 shared expert (`_bf16_shared_weights`). routed=False zeroes every
    route weight, so only the shared expert contributes."""
    mesh, sh, rank, weights, shared_gate_weight = setup
    if shared is not None:
        weights = (*weights[:4], *shared)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(m, H)).astype(np.float32)
    n_global = n_ranks * E if ep else E
    ids = np.stack(
        [rng.choice(n_global, TOPK, replace=False) for _ in range(m)]
    ).astype(np.int32)
    tw = rng.dirichlet(np.ones(TOPK), size=m).astype(np.float32)
    if padded:
        tw[m - 3 :] = 0
    if not routed:
        tw[:] = 0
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


def _bf16_shared(fn, *args, **kwargs):
    """fn with a bf16 shared expert: the stand-in scales (operands 7 and 9)
    become None, as the adapter passes them."""
    args = list(args)
    args[7] = args[9] = None
    return fn(*args, **kwargs)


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
    # TP=1 Qwen3.5-35B-A3B shape fits default cap and omits collective scratch
    # (acc_bf16 [m, h] + recv [n, m, h/n] + red [m, h/n] in bf16).
    vmem_1 = vmem_bytes(256, 2048, 512, 512, 256, 1, F8)
    vmem_8 = vmem_bytes(256, 2048, 512, 512, 256, 8, F8)
    assert vmem_1 <= have
    assert vmem_8 - vmem_1 == 256 * (2 * 2048 + 2048 // 8) * 2


@pytest.mark.parametrize("glm", [False, True])
@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("path", ["kernel", "blocked", "gmm_fallback"])
def test_bf16_shared_expert_matches_decomposed_layer(setup_n, path, ep, glm):
    """A bf16 shared expert (no scales) beside FP8 routed experts, gated
    (Qwen3.5) or ungated with a routed scale (GLM-5.2), TP or EP, on 1 or 8
    ranks, against the f32 composition. Must-fail controls: one routed expert
    missing, and the shared expert missing."""
    n_ranks, setup = setup_n
    if n_ranks == 1 and ep:
        pytest.skip("EP requires multiple ranks")
    run, ids = _inputs(
        setup,
        32,
        ep,
        padded=True,
        seed=300,
        n_ranks=n_ranks,
        shared=_bf16_shared_weights(setup),
    )
    got = run(
        functools.partial(_bf16_shared, _PATHS[path], ep=ep, glm=glm, n_ranks=n_ranks)
    )
    ref = run(functools.partial(_reference, ep=ep, glm=glm))
    assert all(np.array_equal(got[0], got[r]) for r in range(n_ranks)), "ranks disagree"
    assert np.isfinite(got).all()
    assert _max_rel(got[0], ref[0]) < 0.08
    skip = int(ids[0, 0]) % E
    broken = run(functools.partial(_reference, skip_expert=skip, ep=ep, glm=glm))
    assert _max_rel(got[0], broken[0]) > 0.08

    def no_shared(rank, x, w1, w2, w1s, w2s, sw1, sw1s, sw2, sw2s, *rest, **kw):
        return _reference(
            rank, x, w1, w2, w1s, w2s, sw1, sw1s, sw2 * 0, sw2s, *rest, **kw
        )

    unshared = run(functools.partial(no_shared, ep=ep, glm=glm))
    assert _max_rel(got[0], unshared[0]) > 0.08


# Max per-row relative error of the bf16 shared expert alone against f32.
_BF16_SHARED_BOUND = 0.02


@pytest.mark.parametrize("glm", [False, True])
@pytest.mark.parametrize("path", ["kernel", "blocked", "gmm_fallback"])
def test_bf16_shared_expert_alone_is_unquantized(setup_n, path, glm):
    """With every route weight zero only the bf16 shared expert contributes:
    it must match the f32 reference to bf16 rounding. Must-fail control: the
    same weights as FP8 through the quantized shared path, where the FP8
    activations alone miss the bound."""
    n_ranks, setup = setup_n

    def run_with(shared):
        return _inputs(
            setup,
            32,
            False,
            False,
            seed=400,
            n_ranks=n_ranks,
            shared=shared,
            routed=False,
        )[0]

    run = run_with(_bf16_shared_weights(setup))
    got = run(functools.partial(_bf16_shared, _PATHS[path], glm=glm, n_ranks=n_ranks))
    ref = run(functools.partial(_reference, glm=glm))
    assert np.isfinite(got).all() and np.abs(ref).max() > 0
    err = _max_rel(got[0], ref[0])
    fp8 = run_with(_bf16_shared_weights(setup, as_fp8=True))(
        functools.partial(_PATHS[path], glm=glm, n_ranks=n_ranks)
    )
    fp8_err = _max_rel(fp8[0], ref[0])
    print(f"bf16 shared max rel err {err:.5f}; FP8 shared {fp8_err:.5f}")
    assert err < _BF16_SHARED_BOUND, (err, fp8_err)
    assert fp8_err > _BF16_SHARED_BOUND, (err, fp8_err)


def _shared_expert_rounded(x, shared_w1, shared_w2, gate_weight, skip=None):
    """The bf16 shared expert with explicit rounding points, in XLA: bf16
    gate_up, bf16 SiLU(gate) * up, bf16 down output, then the FP32 gate.
    skip names one rounding point to leave out ("gate_up", "mid", "down"), or
    "gate_first" applies the gate to the intermediate before the down
    projection."""
    f32, bf16 = jnp.float32, jnp.bfloat16

    def rnd(v, point):
        return v if skip == point else v.astype(bf16).astype(f32)

    i_s = shared_w2.shape[0]
    coeff = jax.nn.sigmoid(
        jnp.dot(x, gate_weight.astype(x.dtype), preferred_element_type=f32)
    )
    gate_up = rnd(jnp.dot(x, shared_w1, preferred_element_type=f32), "gate_up")
    mid = jax.nn.silu(gate_up[:, :i_s]) * gate_up[:, i_s:]
    if skip == "gate_first":
        mid = mid * coeff
    mid = rnd(mid, "mid")
    # FP32 at full precision, so an unrounded intermediate stays unrounded.
    down = jnp.dot(mid, shared_w2.astype(f32), precision=jax.lax.Precision.HIGHEST)
    down = rnd(down, "down")
    out = down if skip == "gate_first" else down * coeff
    return out.astype(bf16)


# One output column per rounding point, gated by sigmoid(1.1015625) ~ 0.7506.
# Column 0 copies an intermediate column whose gate_up is 1 + 2^-9 (bf16
# rounds it to 1). Column 1 is the difference of two intermediates whose bf16
# values are 2^-7 apart and whose FP32 values are not. Column 2 adds 2^-10 x
# one intermediate to another, which leaves sub-bf16 bits in the down output.
_ROUNDING_CASES = {
    # rounding variant: the output columns where it differs from the stock one
    "gate_up": [0],
    "mid": [1, 2],
    "down": [2],
    "gate_first": [1],
}


@pytest.mark.tpu_test
def test_bf16_shared_expert_rounds_like_stock():
    """The bf16 shared expert rounds where vLLM's linears and SiluAndMul round
    (gate_up, SiLU(gate) * up, the down output) and gates in FP32 last, as the
    stock path above the token cap does. Exact inputs make each rounding point
    change a bf16 output of the XLA reference (_ROUNDING_CASES); random
    weights cannot, since every variant differs from FP32 math by bf16 noise
    alone. The kernel must match the stock variant exactly. Checked on v7x:
    a kernel that skips the gate_up rounding fails on column 0, one that
    skips the down rounding on column 2, and one that gates before the down
    projection on column 1. Skipping the cast of SiLU(gate) * up to bf16 does
    not change the kernel's result, because the MXU takes that operand in
    bf16 either way, so that point is not pinned. 1 rank, whole experts, no
    routed experts (zero route weights)."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires a TPU")
    f32, bf16 = jnp.float32, jnp.bfloat16
    m, h, i, i_s, e = 16, 512, 128, 128, 4
    x = jnp.zeros((m, h), bf16).at[:, :2].set(1)
    shared_w1 = (
        jnp.zeros((h, 2 * i_s), bf16)
        .at[0, 0]
        .set(1)
        .at[1, 0]
        .set(2**-9)
        .at[0, 1]
        .set(1)
        .at[0, 2]
        .set(1.0078125)
        .at[0, i_s : i_s + 3]
        .set(1)
    )
    shared_w2 = (
        jnp.zeros((i_s, h), bf16)
        .at[0, 0]
        .set(1)
        .at[2, 1]
        .set(1)
        .at[1, 1]
        .set(-1)
        .at[1, 2]
        .set(1)
        .at[2, 2]
        .set(10 * 2**-12)
    )
    gate_weight = jnp.zeros((h, 1), bf16).at[0, 0].set(1.1015625)
    expected = np.asarray(
        _shared_expert_rounded(x, shared_w1, shared_w2, gate_weight).astype(f32)
    )
    assert expected[:, :3].all() and not expected[:, 3:].any()
    for skip, cols in _ROUNDING_CASES.items():
        variant = np.asarray(
            _shared_expert_rounded(x, shared_w1, shared_w2, gate_weight, skip).astype(
                f32
            )
        )
        differs = [
            c for c in range(3) if not np.array_equal(variant[:, c], expected[:, c])
        ]
        assert differs == cols, (skip, differs)
    out = jax.jit(functools.partial(fused_moe_decode, n_ranks=1))(
        jnp.zeros((1,), jnp.int32),
        x,
        jnp.zeros((e, h, 2 * i), F8),
        jnp.zeros((e, i, h), F8),
        jnp.ones((e, 1, 1, 2 * i), f32),
        jnp.ones((e, 1, 1, h), f32),
        shared_w1,
        None,
        shared_w2,
        None,
        gate_weight,
        jnp.zeros((m, 2), bf16),
        jnp.zeros((m, 2), jnp.int32),
    )
    np.testing.assert_array_equal(np.asarray(out.astype(f32)), expected)


def test_vmem_bf16_shared_expert_bytes(monkeypatch):
    """shared_dtype, on v7x's VMEM whatever chip runs the test: a bf16 shared
    expert takes 2 bytes per weight and no scales, and passing the routed
    dtype changes nothing. In blocked mode the bigger shared copy leaves room
    for fewer ring units (GLM-5.2 EP16 with a 512-wide shared slice at 256
    tokens: 3 instead of 5)."""
    from jax.experimental.pallas import tpu as pltpu

    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    have = info.vmem_capacity_bytes
    bf16 = jnp.bfloat16
    for args in ((256, 4096, 128, 128, 512, 8), (256, 4096, 1024, 128, 64, 8)):
        fp8 = vmem_bytes(*args, F8)
        assert vmem_bytes(*args, F8, shared_dtype=F8) == fp8
        h, i_s = args[1], args[3]
        grown = 3 * h * i_s * 2 - (3 * h * i_s + (2 * i_s + h) * 4)
        assert vmem_bytes(*args, F8, shared_dtype=bf16) == fp8 + grown
        assert vmem_bytes(*args, F8, shared_dtype=bf16) <= have
    glm = (6144, 2048, 512, 16, 16)
    assert plan_weight_ring(256, *glm, F8) == (256, 5)
    assert plan_weight_ring(256, *glm, F8, shared_dtype=F8) == (256, 5)
    assert plan_weight_ring(256, *glm, F8, shared_dtype=bf16) == (256, 3)
    assert vmem_bytes(256, *glm, F8, shared_dtype=bf16) <= have


@pytest.mark.multichip
def test_qwen35_397b_ep_bf16_shared_builds_at_256_tokens():
    """The arming gate's bf16 shared-expert estimate against a real build:
    Qwen3.5-397B at EP8 (64 local experts of i 1024, h 4096, shared slice
    i_s 128 in bf16) compiles at the default cap of 256 tokens on v7x, whole
    experts. vmem_bytes declares 56,172,544 B of v7x's 67,108,864 here
    (54,617,088 B with an FP8 shared expert), both asserted below; compiler
    temporaries are not counted, so only a build shows it fits. Recorded on
    v7x 2x2x1: builds."""
    if jax.default_backend() != "tpu" or jax.device_count() < N:
        pytest.skip(f"requires {N} TPU devices")
    from jax.experimental.pallas import tpu as pltpu

    if pltpu.get_tpu_info().chip_version != pltpu.ChipVersion.TPU_7X:
        pytest.skip("sized for v7x VMEM")
    m, h, i, i_s, e, topk = 256, 4096, 1024, 128, 64, 10
    plan = plan_weight_ring(m, h, i, i_s, e, N, F8, shared_dtype=jnp.bfloat16)
    assert plan[0] is None  # whole experts
    bf16 = jnp.bfloat16
    assert vmem_bytes(m, h, i, i_s, e, N, F8, shared_dtype=bf16) == 56_172_544
    assert vmem_bytes(m, h, i, i_s, e, N, F8) == 54_617_088
    mesh = Mesh(np.asarray(jax.devices()[:N]), ("d",))
    sh, rep = NamedSharding(mesh, P("d")), NamedSharding(mesh, P())

    def sds(shape, dtype, sharding=sh):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=sharding)

    args = (
        sds((N, 1), jnp.int32),
        sds((N * m, h), jnp.bfloat16),
        sds((N * e, h, 2 * i), F8),
        sds((N * e, i, h), F8),
        sds((N * e, 1, 1, 2 * i), jnp.float32),
        sds((N * e, 1, 1, h), jnp.float32),
        sds((N * h, 2 * i_s), jnp.bfloat16),
        sds((N * i_s, h), jnp.bfloat16),
        sds((h, 1), jnp.bfloat16, rep),
        sds((N * m, topk), jnp.bfloat16),
        sds((N * m, topk), jnp.int32),
    )

    def call(rank, x, w1, w2, w1s, w2s, sw1, sw2, gate, tw, ti):
        return fused_moe_decode(
            rank.reshape(-1),
            x,
            w1,
            w2,
            w1s,
            w2s,
            sw1,
            None,
            sw2,
            None,
            gate,
            tw,
            ti,
            n_ranks=N,
            expert_start=rank.reshape(()) * e,
        )

    specs = (P("d"),) * 8 + (P(), P("d"), P("d"))
    fn = jax.jit(
        jax.shard_map(
            call, mesh=mesh, in_specs=specs, out_specs=P("d"), check_vma=False
        )
    )
    fn.lower(*args).compile()


def _validation_args(shared_scales, shared_dtype, hidden_dtype):
    """Small operands for fused_moe_decode's argument checks, which run before
    any kernel is built."""
    h, i, i_s, e = 512, 128, 128, 4
    shared_w1 = jnp.zeros((h, 2 * i_s), shared_dtype)
    shared_w2 = jnp.zeros((i_s, h), shared_dtype)
    s1 = jnp.ones((1, 2 * i_s), jnp.float32) if shared_scales[0] else None
    s2 = jnp.ones((1, h), jnp.float32) if shared_scales[1] else None
    return (
        jnp.zeros((1,), jnp.int32),
        jnp.zeros((16, h), hidden_dtype),
        jnp.zeros((e, h, 2 * i), F8),
        jnp.zeros((e, i, h), F8),
        jnp.ones((e, 1, 1, 2 * i), jnp.float32),
        jnp.ones((e, 1, 1, h), jnp.float32),
        shared_w1,
        s1,
        shared_w2,
        s2,
        None,
        jnp.zeros((16, 2), jnp.float32),
        jnp.zeros((16, 2), jnp.int32),
    )


@pytest.mark.parametrize(
    ("shared_scales", "shared_dtype", "hidden_dtype", "match"),
    [
        ((True, False), F8, jnp.bfloat16, "both or neither"),
        ((False, True), F8, jnp.bfloat16, "both or neither"),
        ((False, False), F8, jnp.bfloat16, "must be bf16"),
        ((False, False), jnp.float32, jnp.bfloat16, "must be bf16"),
        ((False, False), jnp.bfloat16, jnp.float32, "must be bf16"),
    ],
)
def test_shared_expert_argument_checks(
    shared_scales, shared_dtype, hidden_dtype, match
):
    """CPU: only one shared scale, or a shared expert without scales whose
    weights or hidden states are not bf16, are refused before any kernel is
    built."""
    with pytest.raises(ValueError, match=match):
        fused_moe_decode(
            *_validation_args(shared_scales, shared_dtype, hidden_dtype), n_ranks=1
        )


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
