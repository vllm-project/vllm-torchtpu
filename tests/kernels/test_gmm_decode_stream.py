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
"""CPU (Pallas interpret) tests for the streamed decode MoE MLP kernel."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.megablox import gmm_decode_stream as S
from vllm_torchtpu.kernels.megablox import scale_pairs
from vllm_torchtpu.kernels.megablox.gmm_v2 import gate_up_act


def test_parse_spec():
    assert S.parse_spec("") is None
    assert S.parse_spec("0") is None
    assert S.parse_spec("on") == (768, 4, 512)
    assert S.parse_spec("1536:3") == (1536, 3, 512)
    assert S.parse_spec("768:4@256") == (768, 4, 256)
    assert S.parse_spec("1536:3@8192") == (1536, 3, 8192)
    with pytest.raises(ValueError):
        S.parse_spec("768:4@32768")
    with pytest.raises(ValueError):
        S.parse_spec("700:4")
    with pytest.raises(ValueError):
        S.parse_spec("768:1")


def test_plan():
    assert S.plan(32, 8) == ((16, 32), None)
    assert S.plan(192, 48) == ((16, 32, 64), None)
    assert S.plan(512, 128) == ((16, 32, 64, 128), None)
    assert S.plan(1024, 256) == ((16, 32, 48, 128), 128)
    assert S.plan(256, 64) == ((16, 32, 64, 80), None)
    assert S.plan(256, 64, 64) == ((16, 32, 64), None)
    assert S.plan(256, 64, 32) == ((16, 32), None)
    assert S.plan(192, 48, 64) == S.plan(192, 48)
    assert S.plan(1024, 256, 64) == S.plan(1024, 256)  # bf16-tile plans keep gmm_v2's tiles


@pytest.mark.parametrize("group_sizes,m,max_group,max_bucket", [
    ([3, 0, 61, 9, 0, 1], 80, 64, 64),  # a 61-row group starting mid-slab: one entry at 80, two at 64
    ([40, 0, 20, 0, 0, 3], 64, 64, 32),  # groups split into several 32-row entries
    ([3, 0, 5, 9, 0, 1], 32, 64, 16),  # every group within one 16-row bucket
])
def test_stream_max_bucket_bitwise(group_sizes, m, max_group, max_bucket):
    """A smaller largest bucket only splits groups into more entries: the same bits as the default plan."""
    k, f, g = 512, 512, 6
    keys = jax.random.split(jax.random.key(1), 5)
    w1 = (jax.random.normal(keys[0], (g, k, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    w2 = (jax.random.normal(keys[1], (g, f, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    s1 = jax.random.uniform(keys[2], (g, k // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    s2 = jax.random.uniform(keys[3], (g, f // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    lhs = jax.random.uniform(keys[4], (m, k), jnp.float32, -1, 1).astype(jnp.bfloat16)
    gs = jnp.asarray(group_sizes, jnp.int32)
    run = lambda cap: S.gmm_decode_stream_mlp(  # noqa: E731
        lhs, w1, w2, gs, s1, s2, jnp.zeros((1,), jnp.int32), fuse_act="swigluoai", out_dtype=jnp.bfloat16,
        chunk_rows=256, slots=3, max_group_size=max_group, max_bucket=cap, row_mask=True, interpret=True)
    (out_d, mask_d), (out_c, mask_c) = run(None), run(max_bucket)
    valid = sum(group_sizes)
    np.testing.assert_array_equal(np.asarray(mask_d), np.asarray(mask_c))
    np.testing.assert_array_equal(np.asarray(out_d[:valid]).view(np.uint16), np.asarray(out_c[:valid]).view(np.uint16))


def test_eligible_rejects():
    fp4 = jnp.float4_e2m1fn
    lhs = jax.ShapeDtypeStruct((32, 512), jnp.bfloat16)
    w1 = jax.ShapeDtypeStruct((4, 512, 1024), fp4)
    w2 = jax.ShapeDtypeStruct((4, 512, 1024), fp4)
    s1 = jax.ShapeDtypeStruct((4, 4, 1, 1024), jnp.float32)
    s2 = jax.ShapeDtypeStruct((4, 4, 1, 1024), jnp.float32)
    assert S.eligible(lhs, w1, w2, s1, s2, None, 256, 512) == "no fused activation"
    assert S.eligible(lhs, w1, w2, None, s2, "silu", 256, 512) == "no scales"
    assert S.eligible(lhs, w1, w2, s1, s2, "silu", 256, 16) == "size_m"
    assert S.eligible(lhs, w1, w2, s1, s2, "silu", 384, 512) == "chunk rows"
    bad = jax.ShapeDtypeStruct((4, 512, 1024), jnp.bfloat16)
    assert S.eligible(lhs, bad, w2, s1, s2, "silu", 256, 512) == "rhs not fp4"


def _reference(lhs, w1, s1, w2, s2, gs, act):
    lhs = np.asarray(lhs.astype(jnp.float32))
    w1f = np.asarray(w1.astype(jnp.float32)) * np.repeat(np.asarray(s1)[:, :, 0], 128, 1)
    w2f = np.asarray(w2.astype(jnp.float32)) * np.repeat(np.asarray(s2)[:, :, 0], 128, 1)
    f = w2.shape[1]
    out = np.zeros((lhs.shape[0], w2.shape[2]), np.float32)
    off = 0
    for g, n in enumerate(np.asarray(gs)):
        if n:
            a = lhs[off : off + n] @ w1f[g]
            h = gate_up_act(jnp.asarray(a[:, :f]), jnp.asarray(a[:, f:]), act)
            h = np.asarray(h.astype(jnp.bfloat16).astype(jnp.float32))
            out[off : off + n] = h @ w2f[g]
        off += n
    return out, off


@pytest.mark.parametrize(
    "group_sizes,chunk,slots,m,max_group",
    [
        ([3, 0, 5, 9, 0, 1], 256, 3, 64, 32),  # unaligned group starts, 3 slots
        ([0, 0, 20, 0, 4, 0], 128, 2, 64, 32),  # leading empty groups, 2 slots
        ([0, 0, 0, 0, 0, 0], 256, 3, 64, 32),  # no work
        ([17, 0, 0, 0, 0, 30], 256, 4, 64, 32),  # groups past one 16-row slab
        ([1, 1, 1, 1, 1, 1], 256, 3, 64, 32),  # many entries in one slab
        ([5, 140, 0, 2, 60, 40], 256, 3, 640, 160),  # > 512 rows: split, bf16 tiles
        ([30, 0, 100, 0, 0, 3], 128, 2, 512, 128),  # <= 512 rows, group split at 128
        ([200, 0, 130, 7, 0, 300], 256, 3, 2560, 640),  # past FP8_DECODE_MAX_M
    ],
)
def test_stream_matches_dequantized_reference(group_sizes, chunk, slots, m, max_group):
    k, f, g = 512, 512, 6
    keys = jax.random.split(jax.random.key(0), 5)
    w1 = (jax.random.normal(keys[0], (g, k, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    w2 = (jax.random.normal(keys[1], (g, f, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    s1 = jax.random.uniform(keys[2], (g, k // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    s2 = jax.random.uniform(keys[3], (g, f // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    lhs = jax.random.uniform(keys[4], (m, k), jnp.float32, -1, 1).astype(jnp.bfloat16)
    gs = jnp.asarray(group_sizes, jnp.int32)
    out = S.gmm_decode_stream_mlp(
        lhs, w1, w2, gs, s1, s2, jnp.zeros((1,), jnp.int32),
        fuse_act="swigluoai", out_dtype=jnp.bfloat16, chunk_rows=chunk,
        slots=slots, max_group_size=max_group, interpret=True,
    )
    ref, valid = _reference(lhs, w1, s1, w2, s2, gs, "swigluoai")
    out = np.asarray(out.astype(jnp.float32))
    if valid:
        scale = np.abs(ref[:valid]).max()
        assert np.abs(out[:valid] - ref[:valid]).max() <= 1e-2 * scale
    # Rows of the last 16-row slab past the groups are zero, as gmm_v2 masks them.
    assert np.all(out[valid : -(-valid // 16) * 16] == 0)


@pytest.mark.parametrize("group_sizes,chunk,m,max_group", [
    ([3, 0, 5, 9, 0, 1], 256, 64, 32),  # fp8 feed
    ([5, 140, 0, 2, 60, 40], 256, 640, 160),  # bf16-dequantized tiles too
])
def test_stream_256_row_quant_block(group_sizes, chunk, m, max_group):
    """Scales of 256-row blocks: one 256-deep product per block. Equals the
    128-block kernel fed the same scales twice up to the f32 sum order."""
    k, f, g = 512, 512, 6
    keys = jax.random.split(jax.random.key(1), 5)
    w1 = (jax.random.normal(keys[0], (g, k, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    w2 = (jax.random.normal(keys[1], (g, f, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    s1 = jax.random.uniform(keys[2], (g, k // 256, 1, 2 * f), jnp.float32, 0.01, 0.03)
    s2 = jax.random.uniform(keys[3], (g, f // 256, 1, 2 * f), jnp.float32, 0.01, 0.03)
    lhs = jax.random.uniform(keys[4], (m, k), jnp.float32, -1, 1).astype(jnp.bfloat16)
    gs = jnp.asarray(group_sizes, jnp.int32)
    run = lambda a, b: np.asarray(S.gmm_decode_stream_mlp(
        lhs, w1, w2, gs, a, b, jnp.zeros((1,), jnp.int32),
        fuse_act="swigluoai", out_dtype=jnp.bfloat16, chunk_rows=chunk,
        slots=3, max_group_size=max_group, interpret=True,
    ).astype(jnp.float32))
    out = run(s1, s2)
    rep = run(jnp.repeat(s1, 2, 1), jnp.repeat(s2, 2, 1))
    ref, valid = _reference(lhs, w1, jnp.repeat(s1, 2, 1), w2, jnp.repeat(s2, 2, 1), gs, "swigluoai")
    scale = np.abs(ref[:valid]).max()
    assert np.abs(out[:valid] - ref[:valid]).max() <= 1e-2 * scale
    assert np.abs(out[:valid] - rep[:valid]).max() <= 1e-2 * scale


@pytest.mark.parametrize(
    "group_sizes,m",
    [
        ([3, 0, 5, 9, 0, 1], 64),  # tail from a mid slab
        ([0, 0, 0, 0, 0, 0], 64),  # no work: every row is tail
        ([16, 0, 0, 0, 0, 16], 64),  # prefix ends on a slab edge
        ([1, 0, 0, 0, 0, 0], 160),  # c16 T40 shape class: most rows tail
    ],
)
def test_stream_zero_tail(group_sizes, m):
    """TPU_MOE_DECODE_STREAM_ZERO_TAIL: rows past the prefix are zero and the
    prefix is unchanged. Interpret mode fills unwritten output with NaN, so
    without zero_tail the tail past the last slab is not zero (the fault the
    combine's row mask exists for)."""
    k, f, g = 512, 512, 6
    keys = jax.random.split(jax.random.key(2), 5)
    w1 = (jax.random.normal(keys[0], (g, k, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    w2 = (jax.random.normal(keys[1], (g, f, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    s1 = jax.random.uniform(keys[2], (g, k // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    s2 = jax.random.uniform(keys[3], (g, f // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    lhs = jax.random.uniform(keys[4], (m, k), jnp.float32, -1, 1).astype(jnp.bfloat16)
    gs = jnp.asarray(group_sizes, jnp.int32)
    run = lambda zt: np.asarray(S.gmm_decode_stream_mlp(
        lhs, w1, w2, gs, s1, s2, jnp.zeros((1,), jnp.int32),
        fuse_act="swigluoai", out_dtype=jnp.bfloat16, chunk_rows=256,
        slots=3, max_group_size=32, interpret=True, zero_tail=zt,
    ).astype(jnp.float32))
    valid = int(sum(group_sizes))
    slab = -(-valid // 16) * 16
    out = run(True)
    base = run(False)
    assert np.array_equal(out[:slab], base[:slab])
    assert np.all(out[valid:] == 0)
    if slab < m:
        assert not np.all(base[slab:] == 0)


@pytest.mark.parametrize("m", [96, 160])
@pytest.mark.parametrize("zero_tail,row_mask", [(False, False), (True, False), (False, True)])
def test_stream_compiles_for_tpu7x(monkeypatch, m, zero_tail, row_mask):
    """Deviceless tpu7x 2x2x1 compile at the c16 decode shapes (18 local
    groups, K 6144, F 3072, stream 1536:3)."""
    from jax.experimental import pallas as pl  # noqa: F401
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
    n_dev, g, k, f = 8, 18, 6144, 3072
    fp4 = jnp.float4_e2m1fn

    def spec(shape, dtype):
        return jax.ShapeDtypeStruct((n_dev * shape[0], *shape[1:]), dtype, sharding=sh)

    args = (
        spec((m, k), jnp.bfloat16),
        spec((g, k, 2 * f), fp4),
        spec((g, f, 2 * f), fp4),
        spec((g,), jnp.int32),
        spec((g, k // 128, 1, 2 * f), jnp.float32),
        spec((g, f // 128, 1, 2 * f), jnp.float32),
    )

    def body(lhs, w1, w2, gs, s1, s2):
        return S.gmm_decode_stream_mlp(
            lhs, w1, w2, gs, s1, s2, jnp.zeros((1,), jnp.int32),
            fuse_act="silu", out_dtype=jnp.bfloat16, chunk_rows=1536, slots=3,
            max_group_size=m // 4, zero_tail=zero_tail, row_mask=row_mask,
        )

    fn = jax.jit(jax.shard_map(
        body, mesh=mesh, in_specs=(P("x"),) * 6,
        out_specs=(P("x"), P("x")) if row_mask else P("x"), check_vma=False,
    ))
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        fn.lower(*args).compile()


@pytest.mark.parametrize("group_sizes,m", [([3, 0, 5, 9, 0, 1], 64), ([0] * 6, 64), ([1, 0, 0, 0, 0, 0], 160)])
def test_stream_row_mask(group_sizes, m):
    """TPU_MOE_DECODE_STREAM_ROW_MASK: the second output is 1 exactly on the
    prefix's rows, and the rows output is unchanged."""
    k, f, g = 512, 512, 6
    keys = jax.random.split(jax.random.key(3), 5)
    w1 = (jax.random.normal(keys[0], (g, k, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    w2 = (jax.random.normal(keys[1], (g, f, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    s1 = jax.random.uniform(keys[2], (g, k // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    s2 = jax.random.uniform(keys[3], (g, f // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    lhs = jax.random.uniform(keys[4], (m, k), jnp.float32, -1, 1).astype(jnp.bfloat16)
    gs = jnp.asarray(group_sizes, jnp.int32)
    run = lambda rm: S.gmm_decode_stream_mlp(
        lhs, w1, w2, gs, s1, s2, jnp.zeros((1,), jnp.int32),
        fuse_act="swigluoai", out_dtype=jnp.bfloat16, chunk_rows=256,
        slots=3, max_group_size=32, interpret=True, row_mask=rm,
    )
    out, mask = run(True)
    base = run(False)
    valid = int(sum(group_sizes))
    want = (np.arange(m) < valid).astype(np.int32)[:, None]
    assert mask.shape == (m, 1) and np.array_equal(np.asarray(mask), want)
    slab = -(-valid // 16) * 16
    a = np.asarray(out.astype(jnp.float32))[:slab]
    b = np.asarray(base.astype(jnp.float32))[:slab]
    assert np.array_equal(a, b)


@pytest.mark.parametrize("zero_tail,row_mask", [(False, False), (True, True)])
def test_stream_stacked_layer_matches_per_layer(zero_tail, row_mask):
    """layer=l on [L, ...] stacks == the per-layer call on stack[l], bitwise,
    for a static and a traced layer index."""
    k, f, g, L, m = 512, 512, 6, 3, 64
    keys = jax.random.split(jax.random.key(7), 5)
    w1 = (jax.random.normal(keys[0], (L, g, k, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    w2 = (jax.random.normal(keys[1], (L, g, f, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    s1 = jax.random.uniform(keys[2], (L, g, k // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    s2 = jax.random.uniform(keys[3], (L, g, f // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    lhs = jax.random.uniform(keys[4], (m, k), jnp.float32, -1, 1).astype(jnp.bfloat16)
    gs = jnp.asarray([3, 0, 5, 9, 0, 1], jnp.int32)
    go = jnp.zeros((1,), jnp.int32)
    kw = dict(fuse_act="swigluoai", out_dtype=jnp.bfloat16, chunk_rows=256, slots=3,
              max_group_size=32, interpret=True, zero_tail=zero_tail, row_mask=row_mask)

    def leaves(o):
        return [np.asarray(x) for x in (o if isinstance(o, tuple) else (o,))]

    traced = jax.jit(lambda l: S.gmm_decode_stream_mlp(lhs, w1, w2, gs, s1, s2, go, layer=l, **kw))
    for l in range(L):
        ref = leaves(S.gmm_decode_stream_mlp(lhs, w1[l], w2[l], gs, s1[l], s2[l], go, **kw))
        for got in (S.gmm_decode_stream_mlp(lhs, w1, w2, gs, s1, s2, go, layer=l, **kw),
                    traced(jnp.int32(l))):
            for a, b in zip(leaves(got), ref):
                assert a.dtype == b.dtype and np.array_equal(a.view(np.uint8), b.view(np.uint8))
    # different layers really differ (the index is used)
    a = leaves(S.gmm_decode_stream_mlp(lhs, w1, w2, gs, s1, s2, go, layer=0, **kw))[0]
    b = leaves(S.gmm_decode_stream_mlp(lhs, w1, w2, gs, s1, s2, go, layer=1, **kw))[0]
    assert not np.array_equal(a, b)


def test_stream_stacked_rejects_non_f32_scales():
    k, f, g, L = 512, 512, 6, 2
    w = jnp.zeros((L, g, k, 2 * f), jnp.float4_e2m1fn)
    s = jnp.ones((L, g, k // 128, 1, 2 * f), jnp.bfloat16)
    with pytest.raises(ValueError, match="float32"):
        S.gmm_decode_stream_mlp(
            jnp.zeros((32, k), jnp.bfloat16), w, w, jnp.zeros((g,), jnp.int32), s, s,
            jnp.zeros((1,), jnp.int32), fuse_act="swigluoai", out_dtype=jnp.bfloat16,
            chunk_rows=256, slots=3, interpret=True, layer=0)


@pytest.mark.parametrize("group_sizes,chunk,m,max_group", [
    ([3, 0, 5, 9, 0, 1], 256, 64, 32),  # fp8 feed
    ([5, 140, 0, 2, 60, 40], 256, 640, 160),  # bf16-dequantized tiles too
])
def test_stream_bf16_scale_pairs_match_f32(group_sizes, chunk, m, max_group):
    """Scales stored as bf16 pairs give the f32 kernel's output bit for bit
    when the f32 scales are bf16 values."""
    k, f, g = 512, 512, 6
    keys = jax.random.split(jax.random.key(2), 5)
    w1 = (jax.random.normal(keys[0], (g, k, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    w2 = (jax.random.normal(keys[1], (g, f, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    s1 = jax.random.uniform(keys[2], (g, k // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    s2 = jax.random.uniform(keys[3], (g, f // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    s1 = s1.astype(jnp.bfloat16).astype(jnp.float32)
    s2 = s2.astype(jnp.bfloat16).astype(jnp.float32)
    lhs = jax.random.uniform(keys[4], (m, k), jnp.float32, -1, 1).astype(jnp.bfloat16)
    gs = jnp.asarray(group_sizes, jnp.int32)
    p1, p2 = scale_pairs.pack(s1), scale_pairs.pack(s2)
    assert S.eligible(lhs, w1, w2, p1, s2, "swigluoai", chunk, 2048) == "scale format"

    def run(a, b):
        out = S.gmm_decode_stream_mlp(
            lhs, w1, w2, gs, a, b, jnp.zeros((1,), jnp.int32),
            fuse_act="swigluoai", out_dtype=jnp.bfloat16, chunk_rows=chunk,
            slots=3, max_group_size=max_group, interpret=True,
        )
        return np.asarray(out.astype(jnp.float32))

    valid = sum(group_sizes)
    np.testing.assert_array_equal(run(p1, p2)[:valid], run(s1, s2)[:valid])


def test_stream_stacked_pairs_match_per_layer():
    """bf16-pair (int32) scale stacks: layer=l == the per-layer call on stack[l], bitwise (unpacked in-kernel)."""
    from vllm_torchtpu.kernels.megablox import scale_pairs
    k, f, g, L, m = 512, 512, 6, 3, 64
    keys = jax.random.split(jax.random.key(9), 5)
    w1 = (jax.random.normal(keys[0], (L, g, k, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    w2 = (jax.random.normal(keys[1], (L, g, f, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    s1f = jax.random.uniform(keys[2], (L, g, k // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    s2f = jax.random.uniform(keys[3], (L, g, f // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    s1 = jnp.stack([scale_pairs.pack(s1f[l].astype(jnp.bfloat16)) for l in range(L)])
    s2 = jnp.stack([scale_pairs.pack(s2f[l].astype(jnp.bfloat16)) for l in range(L)])
    lhs = jax.random.uniform(keys[4], (m, k), jnp.float32, -1, 1).astype(jnp.bfloat16)
    gs = jnp.asarray([3, 0, 5, 9, 0, 1], jnp.int32)
    go = jnp.zeros((1,), jnp.int32)
    kw = dict(fuse_act="swigluoai", out_dtype=jnp.bfloat16, chunk_rows=256, slots=3, max_group_size=32,
              interpret=True)
    for l in range(L):
        ref = S.gmm_decode_stream_mlp(lhs, w1[l], w2[l], gs, s1[l], s2[l], go, **kw)
        got = S.gmm_decode_stream_mlp(lhs, w1, w2, gs, s1, s2, go, layer=l, **kw)
        assert np.array_equal(np.asarray(got).view(np.uint8), np.asarray(ref).view(np.uint8))


def test_stream_stacked_rejects_mixed_scale_formats():
    k, f, g, L = 512, 512, 6, 2
    w = jnp.zeros((L, g, k, 2 * f), jnp.float4_e2m1fn)
    s32 = jnp.ones((L, g, k // 128, 1, 2 * f), jnp.float32)
    si = jnp.ones((L, g, k // 128, 1, f), jnp.int32)
    with pytest.raises(ValueError, match="float32"):
        S.gmm_decode_stream_mlp(
            jnp.zeros((32, k), jnp.bfloat16), w, w, jnp.zeros((g,), jnp.int32), s32, si,
            jnp.zeros((1,), jnp.int32), fuse_act="swigluoai", out_dtype=jnp.bfloat16,
            chunk_rows=256, slots=3, interpret=True, layer=0)
