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
"""Packed bf16 MoE block scales (TPU_MOE_BF16_SCALES), CPU / Pallas interpret:
every kernel that reads them gives bit-identical results to the f32 scales of
the same (bf16-rounded) values, and the requantization keeps its accuracy."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental import moe_dense_expert_fp4 as dense
from vllm_torchtpu.kernels.megablox import gmm_decode_stream as S
from vllm_torchtpu.kernels.megablox import packed_scales as P
from vllm_torchtpu.layers.core.fused_moe_gmm import requant_unpack_kmajor

FP4 = jnp.float4_e2m1fn
_INFO = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


@pytest.fixture(autouse=True)
def _tpu7x(monkeypatch):
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: _INFO)


def _bf16_exact(s):
    return s.astype(jnp.bfloat16).astype(jnp.float32)


def test_pack_roundtrip():
    s = jax.random.uniform(jax.random.key(0), (3, 4, 1, 512), jnp.float32, 1e-3, 3)
    s = _bf16_exact(s)
    p = P.pack(s)
    assert p.dtype == jnp.int32 and p.shape == (3, 4, 1, 256)
    np.testing.assert_array_equal(np.asarray(P.unpack(p)), np.asarray(s))
    np.testing.assert_array_equal(
        np.asarray(P.widen(p, True)), np.asarray(s[..., 256:])
    )
    assert P.is_packed(p) and not P.is_packed(s) and not P.is_packed(None)


def _stream_weights(g, k, f, seed=0):
    keys = jax.random.split(jax.random.key(seed), 4)
    w1 = (jax.random.normal(keys[0], (g, k, 2 * f)) * 2).astype(FP4)
    w2 = (jax.random.normal(keys[1], (g, f, 2 * f)) * 2).astype(FP4)
    s1 = jax.random.uniform(keys[2], (g, k // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    s2 = jax.random.uniform(keys[3], (g, f // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    return w1, w2, _bf16_exact(s1), _bf16_exact(s2)


@pytest.mark.parametrize(
    "group_sizes,chunk,slots,m,max_group",
    [
        ([3, 0, 5, 9, 0, 1], 256, 3, 64, 32),  # fp8 feed
        ([5, 140, 0, 2, 60, 40], 256, 3, 640, 160),  # bf16-dequantized tiles too
    ],
)
def test_stream_packed_bitwise(group_sizes, chunk, slots, m, max_group):
    k, f, g = 512, 512, 6
    w1, w2, s1, s2 = _stream_weights(g, k, f)
    lhs = jax.random.uniform(jax.random.key(4), (m, k), jnp.float32, -1, 1)
    lhs = lhs.astype(jnp.bfloat16)
    gs = jnp.asarray(group_sizes, jnp.int32)
    p1, p2 = P.pack(s1), P.pack(s2)
    lhs_s = jax.ShapeDtypeStruct(lhs.shape, lhs.dtype)
    assert S.eligible(lhs_s, w1, w2, p1, p2, "swigluoai", chunk, 2048) is None
    assert S.eligible(lhs_s, w1, w2, p1, s2, "swigluoai", chunk, 2048) == "scale dtypes"

    def run(a, b):
        return np.asarray(
            S.gmm_decode_stream_mlp(
                lhs,
                w1,
                w2,
                gs,
                a,
                b,
                jnp.zeros((1,), jnp.int32),
                fuse_act="swigluoai",
                out_dtype=jnp.bfloat16,
                chunk_rows=chunk,
                slots=slots,
                max_group_size=max_group,
                interpret=True,
            ).astype(jnp.float32)
        )

    np.testing.assert_array_equal(run(p1, p2), run(s1, s2))


def test_fold_packed_bitwise():
    k, f, g, num_tokens, topk = 1024, 512, 6, 128, 4
    w1 = (jax.random.normal(jax.random.key(1), (g, k, 2 * f)) * 2).astype(FP4)
    w2 = (jax.random.normal(jax.random.key(2), (g, f, k)) * 2).astype(FP4)
    s1 = _bf16_exact(
        jax.random.uniform(
            jax.random.key(3), (g, k // 128, 1, 2 * f), jnp.float32, 0.01, 0.03
        )
    )
    s2 = _bf16_exact(
        jax.random.uniform(
            jax.random.key(4), (g, f // 128, 1, k), jnp.float32, 0.01, 0.03
        )
    )
    rng = np.random.default_rng(7)
    ids = np.stack([rng.permutation(g + 10)[:topk] for _ in range(num_tokens)]) - 10
    keys = np.where(ids >= 0, ids, g).reshape(-1)
    order = np.argsort(keys, kind="stable")
    revert = np.empty_like(order)
    revert[order] = np.arange(order.size)
    gs = np.bincount(keys, minlength=g + 1)[:g].astype(np.int32)
    w = np.where(ids >= 0, rng.uniform(0.05, 0.5, ids.shape), 0).astype(jnp.bfloat16)
    hidden = jax.random.uniform(jax.random.key(5), (num_tokens, k), jnp.float32, -1, 1)
    hidden = hidden.astype(jnp.bfloat16)

    def run(a, b):
        return np.asarray(
            S.gmm_decode_stream_fold(
                hidden,
                jnp.asarray(revert, jnp.int32),
                jnp.asarray(w),
                jnp.asarray([int(gs.sum())], jnp.int32),
                w1,
                w2,
                jnp.asarray(gs),
                a,
                b,
                jnp.zeros((1,), jnp.int32),
                fuse_act="swigluoai",
                chunk_rows=256,
                slots=3,
                rcap=512,
                interpret=True,
            ).astype(jnp.float32)
        )

    np.testing.assert_array_equal(run(P.pack(s1), P.pack(s2)), run(s1, s2))


def test_dense_fp4_packed_bitwise():
    dense.dense_expert_moe_fp4.clear_cache()
    e, h, i, m, topk = 8, 256, 512, 16, 4
    rng = np.random.default_rng(0)
    w1 = jnp.asarray(rng.integers(-6, 7, size=(e, h, 2 * i)) / 2, jnp.float32).astype(
        FP4
    )
    w2 = jnp.asarray(rng.integers(-6, 7, size=(e, i, h)) / 2, jnp.float32).astype(FP4)
    s1 = _bf16_exact(
        jnp.asarray(rng.uniform(0.01, 0.02, (e, h // 128, 1, 2 * i)), jnp.float32)
    )
    s2 = _bf16_exact(
        jnp.asarray(rng.uniform(0.01, 0.02, (e, i // 128, 1, h)), jnp.float32)
    )
    ids = np.stack([rng.permutation(e + 2)[:topk] for _ in range(m)]) - 2
    ids = jnp.asarray(np.where(ids < 0, -1, ids), jnp.int32)
    tw = jnp.asarray(rng.uniform(0.05, 1.0, (m, topk)), jnp.bfloat16)
    x = jnp.asarray(rng.normal(size=(m, h)), jnp.bfloat16)
    p1, p2 = P.pack(s1), P.pack(s2)
    assert dense.can_use_dense_expert_fp4(x, w1, w2, p1, p2, activation="swigluoai")
    assert not dense.can_use_dense_expert_fp4(
        x, w1, w2, p1, p2, activation="swigluoai", sparse_rows=True
    )

    def run(a, b):
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()):
            out = dense.dense_expert_moe_fp4(x, w1, w2, a, b, tw, ids)
        return np.asarray(out.astype(jnp.float32))

    np.testing.assert_array_equal(run(p1, p2), run(s1, s2))
    dense.dense_expert_moe_fp4.clear_cache()


def test_requant_bf16_scales():
    """The packed requant's dequantized weights are as close to the checkpoint
    weights as the f32 requant's (codes computed against the rounded scale)."""
    rng = np.random.default_rng(3)
    e, n, k = 2, 256, 512
    codes = rng.integers(0, 256, size=(e, n, k // 2), dtype=np.uint8)
    scale16 = rng.uniform(1e-3, 4e-3, (e, n, k // 16)).astype(np.float32)
    w = jnp.asarray(codes)
    s = jnp.asarray(scale16)
    q32, s32 = requant_unpack_kmajor(w, s, 128)
    q16, p16 = requant_unpack_kmajor(w, s, 128, bf16_scales=True)
    assert s32.shape == (e, k // 128, 1, n) and p16.shape == (e, k // 128, 1, n // 2)
    sb = P.unpack(p16)
    np.testing.assert_array_equal(np.asarray(_bf16_exact(s32)), np.asarray(sb))
    fp4 = jax.lax.bitcast_convert_type(w, FP4).reshape(e, n, k).astype(jnp.float32)
    orig = np.asarray(fp4 * jnp.repeat(s, 16, axis=-1)).transpose(0, 2, 1)

    def deq(q, sc):
        return np.asarray(q.astype(jnp.float32) * jnp.repeat(sc[:, :, 0], 128, 1))

    err32 = np.abs(deq(q32, s32) - orig).mean()
    err16 = np.abs(deq(q16, sb) - orig).mean()
    assert err16 <= err32 * 1.02, (err16, err32)
