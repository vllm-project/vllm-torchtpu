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
"""CPU (Pallas interpret) tests: bf16 fp4 block scales packed two per int32
word (TPU_MOE_FP4_SCALE_BF16). The streamed decode kernel fed packed scales
equals, bitwise, the same kernel fed the bf16-rounded scales in f32."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.megablox import fp4_scale_pack as P
from vllm_torchtpu.kernels.megablox import gmm_decode_stream as S


def test_pack_layout_and_roundtrip():
    s = jax.random.uniform(jax.random.key(0), (3, 4, 1, 512), jnp.float32, 1e-3, 2.0)
    p = P.pack(s)
    assert p.shape == (3, 4, 1, 256) and p.dtype == jnp.int32
    r = P.round_bf16(s)
    np.testing.assert_array_equal(np.asarray(P.unpack(p)), np.asarray(r))
    # word i of block b: low = column b*256+i, high = column b*256+128+i
    u = np.asarray(p).view(np.uint32)
    bits = np.asarray(r).view(np.uint32) >> 16
    assert u[0, 0, 0, 5] & 0xFFFF == bits[0, 0, 0, 5]
    assert u[0, 0, 0, 5] >> 16 == bits[0, 0, 0, 133]
    assert u[1, 2, 0, 128 + 7] & 0xFFFF == bits[1, 2, 0, 256 + 7]
    assert u[1, 2, 0, 128 + 7] >> 16 == bits[1, 2, 0, 384 + 7]
    # zero and the packed form of already-rounded scales are exact
    np.testing.assert_array_equal(np.asarray(P.pack(r)), np.asarray(p))
    z = jnp.zeros((1, 1, 1, 256), jnp.float32)
    np.testing.assert_array_equal(np.asarray(P.unpack(P.pack(z))), 0)
    assert P.maybe_unpack(s) is s
    assert P.logical_n(p) == 512 and P.logical_n(s) == 512


def test_eligible_packed(monkeypatch):
    class _Info:
        @staticmethod
        def is_matmul_supported(*_):
            return True

    monkeypatch.setattr(S.pltpu, "get_tpu_info", lambda: _Info)
    fp4 = jnp.float4_e2m1fn
    lhs = jax.ShapeDtypeStruct((32, 512), jnp.bfloat16)
    w1 = jax.ShapeDtypeStruct((4, 512, 1024), fp4)
    w2 = jax.ShapeDtypeStruct((4, 512, 1024), fp4)
    p1 = jax.ShapeDtypeStruct((4, 4, 1, 512), jnp.int32)
    p2 = jax.ShapeDtypeStruct((4, 4, 1, 512), jnp.int32)
    f2 = jax.ShapeDtypeStruct((4, 4, 1, 1024), jnp.float32)
    bad = jax.ShapeDtypeStruct((4, 4, 1, 1024), jnp.int32)
    assert S.eligible(lhs, w1, w2, p1, p2, "silu", 256, 512) is None
    assert S.eligible(lhs, w1, w2, p1, f2, "silu", 256, 512) == "scale dtypes"
    assert S.eligible(lhs, w1, w2, bad, p2, "silu", 256, 512) == "scale block"


def _wts(k, f, g, seed):
    keys = jax.random.split(jax.random.key(seed), 4)
    w1 = (jax.random.normal(keys[0], (g, k, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    # the streamed kernel needs w2's N == w1's N == 2F
    w2 = (jax.random.normal(keys[1], (g, f, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    s1 = jax.random.uniform(keys[2], (g, k // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    s2 = jax.random.uniform(keys[3], (g, f // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    return w1, w2, s1, s2


@pytest.mark.parametrize(
    "group_sizes,chunk,slots,m,max_group",
    [
        ([3, 0, 5, 9, 0, 1], 256, 3, 64, 32),  # fp8 feed, unaligned starts
        ([17, 0, 0, 0, 0, 30], 256, 4, 64, 32),  # groups past one slab
        ([5, 140, 0, 2, 60, 40], 256, 3, 640, 160),  # bf16-dequantized tiles
    ],
)
def test_stream_packed_bitwise(group_sizes, chunk, slots, m, max_group):
    k, f, g = 512, 512, 6
    w1, w2, s1, s2 = _wts(k, f, g, 0)
    lhs = jax.random.uniform(jax.random.key(4), (m, k), jnp.float32, -1, 1).astype(
        jnp.bfloat16
    )
    gs = jnp.asarray(group_sizes, jnp.int32)
    run = lambda a, b: np.asarray(S.gmm_decode_stream_mlp(
        lhs, w1, w2, gs, a, b, jnp.zeros((1,), jnp.int32),
        fuse_act="swigluoai", out_dtype=jnp.bfloat16, chunk_rows=chunk,
        slots=slots, max_group_size=max_group, interpret=True,
    ).astype(jnp.float32))
    valid = int(sum(group_sizes))
    ref = run(P.round_bf16(s1), P.round_bf16(s2))[:valid]
    out = run(P.pack(s1), P.pack(s2))[:valid]
    np.testing.assert_array_equal(out, ref)
    assert np.isfinite(ref).all() and np.abs(ref).max() > 0


def test_fold_packed_bitwise():
    k, f, g, num_tokens, topk = 1024, 512, 6, 128, 4
    w1, w2, s1, s2 = _wts(k, f, g, 1)
    rng = np.random.default_rng(7)
    ids = np.where(
        rng.random((num_tokens, topk)) < 0.2,
        np.stack([rng.permutation(g)[:topk] for _ in range(num_tokens)]),
        -1,
    ).astype(np.int32)
    keys = np.where(ids >= 0, ids, g).reshape(-1)
    order = np.argsort(keys, kind="stable")
    revert = np.empty_like(order)
    revert[order] = np.arange(order.size)
    gs = np.bincount(keys, minlength=g + 1)[:g].astype(np.int32)
    w = np.where(ids >= 0, rng.uniform(0.05, 0.5, ids.shape), 0).astype(jnp.bfloat16)
    hidden = jax.random.uniform(
        jax.random.key(3), (num_tokens, k), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)
    run = lambda a, b: np.asarray(S.gmm_decode_stream_fold(
        hidden, jnp.asarray(revert.astype(np.int32)), jnp.asarray(w),
        jnp.asarray([int(gs.sum())], jnp.int32), w1, w2, jnp.asarray(gs), a, b,
        jnp.zeros((1,), jnp.int32), fuse_act="swigluoai", chunk_rows=256,
        slots=3, rcap=512, interpret=True,
    ).astype(jnp.float32))
    ref = run(P.round_bf16(s1), P.round_bf16(s2))
    out = run(P.pack(s1), P.pack(s2))
    np.testing.assert_array_equal(out, ref)
    assert np.abs(ref).max() > 0


def test_requant_bf16_scale():
    """The bf16-scale requant dequantizes close to the f32-scale requant (an
    element only moves across an fp4 rounding boundary) and its scales are
    exactly bf16 (pack is lossless)."""
    from vllm_torchtpu.layers.core.fused_moe_gmm import requant_unpack_kmajor

    keys = jax.random.split(jax.random.key(5), 2)
    n, kk = 256, 512
    w = jax.random.randint(keys[0], (2, n, kk // 2), 0, 256, jnp.int32).astype(jnp.uint8)
    sc = jax.random.uniform(keys[1], (2, n, kk // 16), jnp.float32, 1e-3, 1e-2)
    q0, s0 = requant_unpack_kmajor(w, sc, 128)
    q1, s1 = requant_unpack_kmajor(w, sc, 128, bf16_scale=True)
    assert s1.shape == s0.shape == (2, kk // 128, 1, n)
    np.testing.assert_array_equal(np.asarray(P.round_bf16(s1)), np.asarray(s1))
    np.testing.assert_array_equal(np.asarray(P.unpack(P.pack(s1))), np.asarray(s1))
    d0 = q0.astype(jnp.float32) * jnp.repeat(s0[:, :, 0], 128, 1)
    d1 = q1.astype(jnp.float32) * jnp.repeat(s1[:, :, 0], 128, 1)
    rms = lambda a: float(jnp.sqrt(jnp.mean(jnp.square(a))))
    rel = rms(d1 - d0) / rms(d0)
    assert rel < 0.05, rel
    flipped = float(jnp.mean((q1.astype(jnp.float32) != q0.astype(jnp.float32))))
    assert flipped < 0.05, flipped


def test_gmm_v2_unpacks(monkeypatch):
    """gmm_v2 (tiled kernels) gets packed scales as f32 bf16-rounded values."""
    from vllm_torchtpu.kernels.megablox import gmm_v2 as G

    seen = []

    def spy(lhs, rhs, rhs_scale, *a, **kw):
        seen.append((rhs_scale.dtype, rhs_scale.shape))
        raise RuntimeError("stop")

    monkeypatch.setattr(G, "make_gmm_configs", spy)
    monkeypatch.setattr(G, "_get_lhs_sublane_size", lambda *_: 16)  # no TPU info on CPU
    lhs = jnp.zeros((16, 512), jnp.bfloat16)
    rhs = jnp.zeros((2, 512, 512), jnp.float4_e2m1fn)
    s = jax.random.uniform(jax.random.key(2), (2, 4, 1, 512), jnp.float32, 0.01, 1)
    with pytest.raises(RuntimeError, match="stop"):
        G.gmm_v2(
            lhs, rhs, jnp.array([8, 8], jnp.int32), rhs_scale=P.pack(s),
            vmem_limit_bytes=32 << 20,
        )
    assert seen == [(jnp.float32, (2, 4, 1, 512))]
