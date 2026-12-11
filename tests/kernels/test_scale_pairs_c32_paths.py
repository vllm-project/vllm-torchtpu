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
"""bf16-pair expert block scales (MOE_REQUANTIZE_SCALE_DTYPE=bfloat16) on the
c32 decode paths: the row mask, the zeroed tail and the ragged fold give the
f32 kernel's output bit for bit when the f32 scales hold bf16 values, and the
served c32 shapes compile for tpu7x with packed scales."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.megablox import gmm_decode_stream as S
from vllm_torchtpu.kernels.megablox import scale_pairs

K, F, G, CHUNK = 1024, 512, 6, 256


def _bf16_valued(x):
    return x.astype(jnp.bfloat16).astype(jnp.float32)


def _mlp_weights(n2):
    keys = jax.random.split(jax.random.key(7), 4)
    w1 = (jax.random.normal(keys[0], (G, K, 2 * F)) * 2).astype(jnp.float4_e2m1fn)
    w2 = (jax.random.normal(keys[1], (G, F, n2)) * 2).astype(jnp.float4_e2m1fn)
    s1 = _bf16_valued(
        jax.random.uniform(keys[2], (G, K // 128, 1, 2 * F), jnp.float32, 0.01, 0.03)
    )
    s2 = _bf16_valued(
        jax.random.uniform(keys[3], (G, F // 128, 1, n2), jnp.float32, 0.01, 0.03)
    )
    return w1, w2, s1, s2


@pytest.mark.parametrize(
    "group_sizes,m", [([3, 0, 5, 9, 0, 1], 64), ([0] * 6, 64), ([1, 0, 0, 0, 0, 0], 160)]
)
@pytest.mark.parametrize("zero_tail,row_mask", [(True, False), (False, True)])
def test_stream_pairs_row_mask_zero_tail(group_sizes, m, zero_tail, row_mask):
    """Packed scales with TPU_MOE_DECODE_STREAM_ROW_MASK / ZERO_TAIL: the rows
    and the mask equal the f32 run bit for bit."""
    w1, w2, s1, s2 = _mlp_weights(2 * F)
    lhs = jax.random.uniform(jax.random.key(5), (m, K), jnp.float32, -1, 1).astype(
        jnp.bfloat16
    )
    gs = jnp.asarray(group_sizes, jnp.int32)

    def run(a, b):
        out = S.gmm_decode_stream_mlp(
            lhs, w1, w2, gs, a, b, jnp.zeros((1,), jnp.int32),
            fuse_act="swigluoai", out_dtype=jnp.bfloat16, chunk_rows=CHUNK,
            slots=3, max_group_size=32, interpret=True,
            zero_tail=zero_tail, row_mask=row_mask,
        )
        if row_mask:
            out, mask = out
            return np.asarray(out.astype(jnp.float32)), np.asarray(mask)
        return np.asarray(out.astype(jnp.float32)), None

    got, gmask = run(scale_pairs.pack(s1), scale_pairs.pack(s2))
    ref, rmask = run(s1, s2)
    valid = int(sum(group_sizes))
    slab = -(-valid // 16) * 16
    np.testing.assert_array_equal(got[:slab], ref[:slab])
    if zero_tail:
        assert np.all(got[valid:] == 0)
    if row_mask:
        np.testing.assert_array_equal(gmask, rmask)


def _routing(num_tokens, topk, seed, share):
    rng = np.random.default_rng(seed)
    ids = np.full((num_tokens, topk), -1, np.int32)
    for t in range(num_tokens):
        loc = rng.permutation(G)[:topk]
        for k in range(topk):
            if rng.random() < share:
                ids[t, k] = loc[k]
    keys = np.where(ids >= 0, ids, G).reshape(-1)
    order = np.argsort(keys, kind="stable")
    revert = np.empty_like(order)
    revert[order] = np.arange(order.size)
    gs = np.bincount(keys, minlength=G + 1)[:G].astype(np.int32)
    w = rng.uniform(0.05, 0.5, (num_tokens, topk)).astype(np.float32)
    w = np.where(ids >= 0, w, 0).astype(jnp.bfloat16)
    return revert.astype(np.int32), gs, int(gs.sum()), w


@pytest.mark.parametrize(
    "num_tokens,share,rcap", [(96, 0.3, 384), (192, 0.2, 256), (128, 0.3, 512)]
)
@pytest.mark.parametrize("overlap", ["", "comb+hid+mask"])
def test_fold_pairs_match_f32(num_tokens, share, rcap, overlap):
    """The folded kernel (c32: FOLD_COMBINE 768, FOLD_RAGGED 192) with packed
    scales equals its f32 run bit for bit, ragged buckets included."""
    topk = 4
    w1, w2, s1, s2 = _mlp_weights(K)
    revert, gs, valid, w = _routing(num_tokens, topk, num_tokens, share)
    assert valid <= rcap
    hidden = jax.random.uniform(
        jax.random.key(9), (num_tokens, K), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)

    def run(a, b):
        out = S.gmm_decode_stream_fold(
            hidden, jnp.asarray(revert), jnp.asarray(w),
            jnp.asarray([valid], jnp.int32), w1, w2, jnp.asarray(gs), a, b,
            jnp.zeros((1,), jnp.int32), fuse_act="swigluoai", chunk_rows=CHUNK,
            slots=3, rcap=rcap, interpret=True, overlap=overlap,
        )
        return np.asarray(out.astype(jnp.float32))

    ref = run(s1, s2)
    assert np.isfinite(ref).all()
    np.testing.assert_array_equal(run(scale_pairs.pack(s1), scale_pairs.pack(s2)), ref)


def test_fold_pairs_detects_wrong_scales():
    """Positive control: packed scales of different values change the fold's
    output, so the bitwise checks above can fail."""
    topk, num_tokens = 4, 96
    w1, w2, s1, s2 = _mlp_weights(K)
    revert, gs, valid, w = _routing(num_tokens, topk, 3, 0.3)
    hidden = jax.random.uniform(
        jax.random.key(9), (num_tokens, K), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)

    def run(a, b):
        return np.asarray(S.gmm_decode_stream_fold(
            hidden, jnp.asarray(revert), jnp.asarray(w),
            jnp.asarray([valid], jnp.int32), w1, w2, jnp.asarray(gs), a, b,
            jnp.zeros((1,), jnp.int32), fuse_act="swigluoai", chunk_rows=CHUNK,
            slots=3, rcap=384, interpret=True,
        ).astype(jnp.float32))

    bad = _bf16_valued(s1 * 1.5)
    assert not np.array_equal(
        run(scale_pairs.pack(bad), scale_pairs.pack(s2)), run(s1, s2)
    )


def test_stream_eligible_with_pairs_at_c32_shapes():
    """The served c32 decode MoE shapes (18 slots rx2, 19 rx3; K 6144, F 3072, stream
    1536) stay eligible for the stream kernel with packed scales."""
    fp4, k, f = jnp.float4_e2m1fn, 6144, 3072
    for t, g in ((32, 18), (48, 18), (96, 18), (128, 18), (192, 18), (32, 19), (96, 19)):
        lhs = jax.ShapeDtypeStruct((4 * t, k), jnp.bfloat16)
        w1 = jax.ShapeDtypeStruct((g, k, 2 * f), fp4)
        w2 = jax.ShapeDtypeStruct((g, f, k), fp4)
        p1 = jax.ShapeDtypeStruct((g, k // 128, 1, f), jnp.int32)
        p2 = jax.ShapeDtypeStruct((g, f // 128, 1, k // 2), jnp.int32)
        assert scale_pairs.is_packed(p1) and scale_pairs.is_packed(p2)
        assert S.eligible(lhs, w1, w2, p1, p2, "swigluoai", 1536, 2048) is None, t


# Decode token buckets up to TPU_GMM_V2_DECODE_STREAM=1536:3@4096 (size_m = 4 T).
_DECODE_T_4096 = (
    8, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 448,
    480, 512, 640, 768, 896, 1024,
)


def test_stream_vmem_counts_row_mask_and_widen():
    """vmem_bytes() counts the [size_m, 1] int32 row-mask VMEM output (2 MiB at
    size_m 4096, in (8, 128) tiles) and the packed scales' f32 / bf16 widen
    slab, which the 2 MiB margin did not cover at @4096 (CompileTimeScopedVmemOom)."""
    k, f, n = 6144, 3072, 6144
    base = S.vmem_bytes(k, f, n, 1536, 3, 128, 2, 128, n // 2)
    rm = S.vmem_bytes(k, f, n, 1536, 3, 128, 2, 128, n // 2, size_m=4096, row_mask=True)
    assert rm - base == 4096 * 128 * 4 == 2 << 20
    assert S.vmem_bytes(k, f, n, 1536, 3, 128, 2, 128, n // 2, size_m=4096) == base
    f32 = S.vmem_bytes(k, f, n, 1536, 3, 128, 2, 128, n)
    no_widen = f32 - 3 * 16 * (n // 2) * 4
    assert base - no_widen == 16 * 256 * 6


@pytest.mark.parametrize(
    "m,row_mask,g",
    [(96, True, 18), (384, True, 18), (512, True, 18), (192, False, 18),
     (128, True, 19), (384, True, 19)]
    + [(4 * t, True, 18) for t in _DECODE_T_4096 if 4 * t > 512]
    + [(4096, False, 18), (4096, True, 19), (2048, True, 19)],
)
def test_stream_pairs_compile_for_tpu7x(monkeypatch, m, row_mask, g):
    """Deviceless tpu7x 2x2x1 compile at the c32 decode shapes with packed
    scales (18 local slots = rx2, 19 = rx3; K 6144, F 3072, stream 1536:3)."""
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    monkeypatch.setattr(
        pltpu, "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    mesh = Mesh(np.array(topo.devices), ("x",))
    sh = NamedSharding(mesh, P("x"))
    n_dev, k, f = 8, 6144, 3072
    fp4 = jnp.float4_e2m1fn

    def spec(shape, dtype):
        return jax.ShapeDtypeStruct((n_dev * shape[0], *shape[1:]), dtype, sharding=sh)

    args = (
        spec((m, k), jnp.bfloat16),
        spec((g, k, 2 * f), fp4),
        spec((g, f, k), fp4),
        spec((g,), jnp.int32),
        spec((g, k // 128, 1, f), jnp.int32),
        spec((g, f // 128, 1, k // 2), jnp.int32),
    )

    def body(lhs, w1, w2, gs, s1, s2):
        return S.gmm_decode_stream_mlp(
            lhs, w1, w2, gs, s1, s2, jnp.zeros((1,), jnp.int32),
            fuse_act="swigluoai", out_dtype=jnp.bfloat16, chunk_rows=1536, slots=3,
            max_group_size=m // 4, row_mask=row_mask,
        )

    fn = jax.jit(jax.shard_map(
        body, mesh=mesh, in_specs=(P("x"),) * 6,
        out_specs=(P("x"), P("x")) if row_mask else P("x"), check_vma=False,
    ))
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        fn.lower(*args).compile()
