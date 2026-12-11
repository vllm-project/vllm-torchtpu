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
"""TP-dense decode MoE with the routing prologue inside the kernel
(TPU_MOE_TP_DENSE_FUSED_PROLOGUE) gives the same bits as the XLA prologue
followed by the packed kernel. On TPU the comparison is bitwise. In Pallas
interpret mode on CPU each kernel is one CPU XLA program, and CPU XLA's
elementwise codegen (fusion-dependent f32 transcendental approximations in the
activation) can flip a bf16 rounding between the two programs, so on CPU
small differences (within a bf16 ulp of the output scale) in under 1% of
the outputs are accepted; a routing error (a dropped route) fails it by
far, as the negative control shows."""

import os

# Interpret mode compiles each kernel as one CPU XLA program; with excess
# precision allowed, CPU XLA may skip a bf16 rounding (h before the w2 matmul)
# depending on the surrounding ops, so the two prologues' programs could differ
# by a bf16 ulp on CPU only. TPU checks run without this flag.
if "--xla_allow_excess_precision" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (
        os.environ.get("XLA_FLAGS", "") + " --xla_allow_excess_precision=false"
    ).strip()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from vllm_torchtpu.kernels.experimental.moe_tp_dense_fp4 import kernel  # noqa: E402

E, K, FS, TOPK = 128, 512, 256, 4
N = K


@pytest.fixture(scope="module")
def weights():
    rng = np.random.default_rng(7)
    vals = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
    rows = K + (N // (2 * FS)) * FS
    w = jnp.asarray(vals[rng.integers(0, 15, (E, rows, 2 * FS))]).astype(jnp.float4_e2m1fn)
    srows = K // 128 + (N // (2 * FS)) * (FS // 128)
    s = jnp.asarray(rng.uniform(.005, .02, (E, srows, 2 * FS)).astype(np.float32))
    return w, s


def _routing(t, seed, *, hot=None):
    rng = np.random.default_rng(seed)
    pool = np.arange(E) if hot is None else rng.choice(E, hot, replace=False)
    ids = np.stack([rng.choice(pool, TOPK, replace=False) for _ in range(t)]).astype(np.int32)
    tw = rng.uniform(.05, .5, (t, TOPK)).astype(np.float32)
    tw /= tw.sum(1, keepdims=True)
    return ids, tw


def _on_tpu():
    # Called from tests only: a backend must not initialize during collection.
    return jax.default_backend() == "tpu"


def _run(weights, x, tw, ids, fused, bd2, act):
    w, s = weights
    return kernel.routed_experts(x, jnp.asarray(tw), jnp.asarray(ids), w, s, fs=FS, act=act, bd2=bd2,
                                 fused_prologue=fused, interpret=not _on_tpu())


def _assert_same(out, ref):
    if _on_tpu():
        np.testing.assert_array_equal(np.asarray(out, np.float32), np.asarray(ref, np.float32))
        return
    a = np.asarray(out, np.float32)
    b = np.asarray(ref, np.float32)
    diff = np.abs(a - b)
    # One bf16 rounding flip in an activation spreads over that token's row
    # through the w2 matmul: bounded by a bf16 ulp of the output scale.
    bound = 2.0**-7 * np.abs(b).max()
    assert diff.max() <= bound, f"max |diff| {diff.max()} > {bound}"
    assert (diff != 0).mean() < 0.01, f"{(diff != 0).mean():.2%} of outputs differ"


@pytest.mark.parametrize("t", [4, 5, 8, 16, 24, 32])
@pytest.mark.parametrize("bd2", [False, True])
def test_fused_prologue_bitwise(weights, t, bd2):
    ids, tw = _routing(t, 100 + t, hot=24 if t <= 8 else None)
    x = jnp.asarray(np.random.default_rng(t).normal(size=(t, K)), jnp.bfloat16)
    ref = _run(weights, x, tw, ids, False, bd2, "swigluoai")
    out = _run(weights, x, tw, ids, True, bd2, "swigluoai")
    assert out.shape == ref.shape == (t, N)
    assert bool(jnp.any(ref != 0))
    _assert_same(out, ref)


def test_fused_prologue_edge_routes(weights):
    """Zero, NaN and inf weights and out-of-range ids drop the route in both prologues."""
    t = 8
    ids, tw = _routing(t, 3)
    tw[1, 2] = 0.0
    tw[2, 0] = np.nan
    tw[3, 1] = np.inf
    tw[4, 3] = -np.inf
    tw[7, :] = 0.0  # a padded token
    ids[5, 0] = E + 3
    ids[6, 1] = -1
    x = jnp.asarray(np.random.default_rng(11).normal(size=(t, K)), jnp.bfloat16)
    ref = _run(weights, x, tw, ids, False, True, "silu")
    out = _run(weights, x, tw, ids, True, True, "silu")
    _assert_same(out, ref)
    assert not bool(jnp.any(jnp.isnan(out.astype(jnp.float32))))
    np.testing.assert_array_equal(np.asarray(out[7], np.float32), 0.0)


def test_fused_prologue_detects_a_dropped_route(weights):
    """Negative control: a route missing from one side's routing fails the comparison."""
    t = 8
    ids, tw = _routing(t, 5)
    x = jnp.asarray(np.random.default_rng(13).normal(size=(t, K)), jnp.bfloat16)
    ref = _run(weights, x, tw, ids, False, False, "swigluoai")
    tw2 = tw.copy()
    tw2[0, 0] = 0.0
    out = _run(weights, x, tw2, ids, True, False, "swigluoai")
    with pytest.raises(AssertionError):
        _assert_same(out, ref)


@pytest.mark.parametrize("fused", [False, True])
def test_stacked_layer_matches_per_layer(weights, fused):
    """layer=l on [L, ...] stacks of the packed records (TPU_MINIMAX_M3_MK_BACKBONE) gives the per-layer call's
    bits on stack[l], for a static and a traced layer; the layers really differ."""
    w0, s0 = weights
    rng = np.random.default_rng(3)
    L = 3
    perm = [rng.permutation(E) for _ in range(L)]
    W = jnp.stack([w0[p] for p in perm])
    S = jnp.stack([s0[p] for p in perm])
    t = 16
    ids, tw = _routing(t, 5)
    x = jnp.asarray(rng.normal(size=(t, K)), jnp.bfloat16)
    kw = dict(fs=FS, act="swigluoai", bd2=False, fused_prologue=fused, interpret=not _on_tpu())
    f = kernel.routed_experts
    traced = jax.jit(lambda l: f(x, jnp.asarray(tw), jnp.asarray(ids), W, S, layer=l, **kw))
    outs = []
    for li in range(L):
        ref = np.asarray(f(x, jnp.asarray(tw), jnp.asarray(ids), W[li], S[li], **kw))
        for got in (f(x, jnp.asarray(tw), jnp.asarray(ids), W, S, layer=li, **kw), traced(jnp.int32(li))):
            got = np.asarray(got)
            assert np.array_equal(got.view(np.uint16), ref.view(np.uint16))
        outs.append(ref)
    assert not np.array_equal(outs[0], outs[1])


def test_stacked_layer_rejects_non_f32_scales(weights):
    w0, s0 = weights
    W, S = jnp.stack([w0, w0]), jnp.stack([s0, s0]).astype(jnp.bfloat16)
    ids, tw = _routing(8, 1)
    with pytest.raises(ValueError, match="float32"):
        kernel.routed_experts(jnp.zeros((8, K), jnp.bfloat16), jnp.asarray(tw), jnp.asarray(ids), W, S, fs=FS,
                              interpret=True, layer=0)
