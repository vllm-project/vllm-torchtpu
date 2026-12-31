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
"""gmm_v2_mlp_scatter: the fused expert kernel whose output rows go to their
owners as they are computed, against gmm_v2_mlp's rows."""

import re
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.layers.core.fused_moe_gmm import quantize_to_native_fp4_kmajor
from vllm_torchtpu.models.qwen3_5.experimental.kernels.gmm_v2 import (
    FP8_ROW_SUBLANES,
    RUN_SLOTS,
    gmm_v2_mlp,
    gmm_v2_mlp_scatter,
    scatter_rows_supported,
)

HIDDEN = 2048
INTER = 512
DP_AXIS, TP_AXIS = "dp", "tp"


def _require_eight_tpu_devices():
    devices = jax.devices()
    if devices[0].platform != "tpu" or len(devices) < 8:
        pytest.skip("needs 8 TPU devices")
    return devices[:8]


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("stage_slots", [2, 3])
@pytest.mark.parametrize("rows_per_expert", [3, 40, 70])
def test_mlp_scatter_rows_match_gmm_v2_mlp(rows_per_expert, stage_slots):
    """Every routed row lands bitwise at its destination row, local rows
    included; each member's buffer holds what the others sent it. With 2
    and 3 row stage slots."""
    devices = _require_eight_tpu_devices()
    n = 8
    mesh = Mesh(np.asarray(devices).reshape(n, 1), (DP_AXIS, TP_AXIS))
    groups = 8
    size_m = groups * rows_per_expert + 5  # 5 rows past the routed rows
    k1, k2, kx = jax.random.split(jax.random.key(rows_per_expert), 3)
    w1 = jax.random.normal(k1, (groups, HIDDEN, 2 * INTER)) / 8
    w2 = jax.random.normal(k2, (groups, INTER, HIDDEN)) / 8
    w1, s1 = quantize_to_native_fp4_kmajor(w1, 256, pack=False)
    w2, s2 = quantize_to_native_fp4_kmajor(w2, 256, pack=False)
    lhs = (jax.random.normal(kx, (n, size_m, HIDDEN)) / 4).astype(jnp.bfloat16)
    sizes = np.full((groups,), rows_per_expert, np.int32)
    sizes[3] = 0  # an expert without rows
    sizes[4] = 2 * rows_per_expert
    routed = int(sizes.sum())
    rng = np.random.default_rng(rows_per_expert)
    # Member m sends its routed row j to member dest[m, j] at row slot[m, j];
    # each member's receive rows are a permutation of what it gets.
    dest = rng.integers(0, n, size=(n, size_m)).astype(np.int32)
    dest[:, routed:] = 0
    slot = np.zeros((n, size_m), np.int32)
    expected = np.zeros((n,), np.int32)
    num_recv = n * size_m
    for d in range(n):
        senders = [(m, j) for m in range(n) for j in range(routed) if dest[m, j] == d]
        perm = rng.permutation(num_recv)[: len(senders)]
        for (m, j), r in zip(senders, perm):
            slot[m, j] = r
        expected[d] = sum(1 for m, _ in senders if m != d)

    def body(lhs, dest, slot, me, expected):
        recv = gmm_v2_mlp_scatter(
            lhs[0, 0],
            w1,
            w2,
            jnp.asarray(sizes),
            s1,
            s2,
            jnp.zeros((1,), jnp.int32),
            dest[0, 0],
            slot[0, 0],
            me[0, 0],
            expected[0, 0],
            num_recv_rows=num_recv,
            axis=DP_AXIS,
            num_members=n,
            collective_id=0,
            fuse_act="silu",
            maybe_quantize_lhs=False,
            stage_slots=stage_slots,
        )
        ref = gmm_v2_mlp(
            lhs[0, 0],
            w1,
            w2,
            jnp.asarray(sizes),
            s1,
            s2,
            fuse_act="silu",
            maybe_quantize_lhs=False,
        )
        return recv.reshape(num_recv, HIDDEN)[None, None], ref[None, None]

    spec = P(DP_AXIS, TP_AXIS)

    def per_member(a):
        return jnp.asarray(a).reshape(n, 1, *a.shape[1:])

    recv, ref = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(spec,) * 5,
            out_specs=(spec, spec),
            check_vma=False,
        )
    )(
        lhs.reshape(n, 1, size_m, HIDDEN),
        per_member(dest),
        per_member(slot),
        per_member(np.arange(n, dtype=np.int32)[:, None]),
        per_member(expected[:, None]),
    )
    recv = np.asarray(recv).view(np.uint16)[:, 0]
    ref = np.asarray(ref).view(np.uint16)[:, 0]
    for m in range(n):
        for j in range(routed):
            np.testing.assert_array_equal(recv[dest[m, j], slot[m, j]], ref[m, j])


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
def test_mlp_scatter_sends_its_groups_rows_past_a_group_offset():
    """Members whose group offsets skip lhs groups with rows send only their
    own groups' rows, bitwise gmm_v2_mlp's at that offset. A member with no
    rows in its groups returns only once the rows the others send it have
    landed."""
    devices = _require_eight_tpu_devices()
    n = 8
    mesh = Mesh(np.asarray(devices).reshape(n, 1), (DP_AXIS, TP_AXIS))
    groups, lhs_groups = 4, 10
    rng = np.random.default_rng(1)
    # Member m's groups are lhs groups offset[m] .. offset[m] + groups - 1.
    # Every lhs group has rows, before, inside and past them, except the idle
    # member's own groups.
    offset = (2 + np.arange(n) % 3).astype(np.int32)
    sizes = rng.integers(1, 41, size=(n, lhs_groups)).astype(np.int32)
    idle = 5
    sizes[idle, offset[idle] : offset[idle] + groups] = 0
    start = np.array([sizes[m, : offset[m]].sum() for m in range(n)])
    stop = np.array([sizes[m, : offset[m] + groups].sum() for m in range(n)])
    size_m = int(sizes.sum(axis=1).max())
    k1, k2, kx = jax.random.split(jax.random.key(1), 3)
    w1 = jax.random.normal(k1, (groups, HIDDEN, 2 * INTER)) / 8
    w2 = jax.random.normal(k2, (groups, INTER, HIDDEN)) / 8
    w1, s1 = quantize_to_native_fp4_kmajor(w1, 256, pack=False)
    w2, s2 = quantize_to_native_fp4_kmajor(w2, 256, pack=False)
    lhs = (jax.random.normal(kx, (n, size_m, HIDDEN)) / 4).astype(jnp.bfloat16)
    # Member m sends its row j in [start[m], stop[m]) to member dest[m, j] at
    # row slot[m, j]; every other member sends the idle member its last row.
    dest = rng.integers(0, n, size=(n, size_m)).astype(np.int32)
    for m in range(n):
        if m != idle:
            dest[m, stop[m] - 1] = idle
    slot = np.zeros((n, size_m), np.int32)
    expected = np.zeros((n,), np.int32)
    num_recv = n * size_m
    for d in range(n):
        senders = [
            (m, j)
            for m in range(n)
            for j in range(start[m], stop[m])
            if dest[m, j] == d
        ]
        perm = rng.permutation(num_recv)[: len(senders)]
        for (m, j), r in zip(senders, perm):
            slot[m, j] = r
        expected[d] = sum(1 for m, _ in senders if m != d)

    def body(lhs, sizes, offset, dest, slot, me, expected):
        recv = gmm_v2_mlp_scatter(
            lhs[0, 0],
            w1,
            w2,
            sizes[0, 0],
            s1,
            s2,
            offset[0, 0],
            dest[0, 0],
            slot[0, 0],
            me[0, 0],
            expected[0, 0],
            num_recv_rows=num_recv,
            axis=DP_AXIS,
            num_members=n,
            collective_id=0,
            fuse_act="silu",
            maybe_quantize_lhs=False,
        )
        # Read on the device right after the kernel, so a row that lands
        # after the kernel returns can read stale.
        recv = recv.reshape(num_recv, HIDDEN).astype(jnp.float32)
        ref = gmm_v2_mlp(
            lhs[0, 0],
            w1,
            w2,
            sizes[0, 0],
            s1,
            s2,
            offset[0, 0],
            fuse_act="silu",
            maybe_quantize_lhs=False,
        )
        return recv[None, None], ref[None, None]

    spec = P(DP_AXIS, TP_AXIS)

    def per_member(a):
        return jnp.asarray(a).reshape(n, 1, *a.shape[1:])

    recv, ref = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(spec,) * 7,
            out_specs=(spec, spec),
            check_vma=False,
        )
    )(
        lhs.reshape(n, 1, size_m, HIDDEN),
        per_member(sizes),
        per_member(offset[:, None]),
        per_member(dest),
        per_member(slot),
        per_member(np.arange(n, dtype=np.int32)[:, None]),
        per_member(expected[:, None]),
    )
    recv = np.asarray(recv)[:, 0].astype(jnp.bfloat16).view(np.uint16)
    ref = np.asarray(ref).view(np.uint16)[:, 0]
    for m in range(n):
        for j in range(start[m], stop[m]):
            np.testing.assert_array_equal(recv[dest[m, j], slot[m, j]], ref[m, j])


def _fp8_block_weights(w, block=256):
    """w [g, k, n] as fp8 e4m3 with one f32 scale per `block` rows of each
    column: (weights, scales [g, k / block, 1, n])."""
    g, k, n = w.shape
    blocks = w.reshape(g, k // block, block, n)
    scale = jnp.max(jnp.abs(blocks), axis=2, keepdims=True) / 448.0
    scale = jnp.where(scale > 0, scale, 1.0)
    q = (blocks / scale).astype(jnp.float8_e4m3fn).reshape(g, k, n)
    return q, scale.astype(jnp.float32)


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
def test_mlp_scatter_fp8_experts_at_the_decode_shape():
    """fp8 experts at the decode shape (H 8192, I 2048, block-256 scales),
    which gmm_v2 splits into n tiles in v7's VMEM, with the served 4 row
    stage slots: every routed row lands bitwise gmm_v2_mlp's at its
    destination, with an expert without rows, odd row counts and an expert
    spanning two 64-row tiles."""
    devices = _require_eight_tpu_devices()
    n, groups, hidden, inter = 8, 4, 8192, 2048
    mesh = Mesh(np.asarray(devices).reshape(n, 1), (DP_AXIS, TP_AXIS))
    sizes = np.asarray([5, 0, 17, 70], np.int32)
    routed = int(sizes.sum())
    size_m = -(-routed // 16) * 16
    k1, k2, kx = jax.random.split(jax.random.key(17), 3)
    w1, s1 = _fp8_block_weights(jax.random.normal(k1, (groups, hidden, 2 * inter)))
    w2, s2 = _fp8_block_weights(jax.random.normal(k2, (groups, inter, hidden)))
    lhs = (jax.random.normal(kx, (n, size_m, hidden)) / 4).astype(jnp.bfloat16)
    rng = np.random.default_rng(17)
    dest = rng.integers(0, n, size=(n, size_m)).astype(np.int32)
    dest[:, routed:] = 0
    slot = np.zeros((n, size_m), np.int32)
    expected = np.zeros((n,), np.int32)
    num_recv = n * size_m
    for d in range(n):
        senders = [(m, j) for m in range(n) for j in range(routed) if dest[m, j] == d]
        perm = rng.permutation(num_recv)[: len(senders)]
        for (m, j), r in zip(senders, perm):
            slot[m, j] = r
        expected[d] = sum(1 for m, _ in senders if m != d)

    def body(lhs, dest, slot, me, expected):
        recv = gmm_v2_mlp_scatter(
            lhs[0, 0],
            w1,
            w2,
            jnp.asarray(sizes),
            s1,
            s2,
            jnp.zeros((1,), jnp.int32),
            dest[0, 0],
            slot[0, 0],
            me[0, 0],
            expected[0, 0],
            num_recv_rows=num_recv,
            axis=DP_AXIS,
            num_members=n,
            collective_id=0,
            fuse_act="silu",
            maybe_quantize_lhs=False,
            stage_slots=4,
        )
        ref = gmm_v2_mlp(
            lhs[0, 0],
            w1,
            w2,
            jnp.asarray(sizes),
            s1,
            s2,
            fuse_act="silu",
            maybe_quantize_lhs=False,
        )
        return recv.reshape(num_recv, hidden)[None, None], ref[None, None]

    spec = P(DP_AXIS, TP_AXIS)

    def per_member(a):
        return jnp.asarray(a).reshape(n, 1, *a.shape[1:])

    recv, ref = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(spec,) * 5,
            out_specs=(spec, spec),
            check_vma=False,
        )
    )(
        lhs.reshape(n, 1, size_m, hidden),
        per_member(dest),
        per_member(slot),
        per_member(np.arange(n, dtype=np.int32)[:, None]),
        per_member(expected[:, None]),
    )
    assert np.abs(np.asarray(ref[:, 0, :routed], np.float32)).max() > 0
    recv = np.asarray(recv).view(np.uint16)[:, 0]
    ref = np.asarray(ref).view(np.uint16)[:, 0]
    for m in range(n):
        for j in range(routed):
            np.testing.assert_array_equal(recv[dest[m, j], slot[m, j]], ref[m, j])


@pytest.mark.parametrize(
    "dtype, size_n, supported",
    [
        (jnp.bfloat16, 2048, True),
        (jnp.bfloat16, 6144, True),
        (jnp.float32, 2048, False),
        (jnp.float16, 2048, False),
        (jnp.float8_e4m3fn, 2048, False),
        (jnp.bfloat16, 3072, False),
        (jnp.bfloat16, 1024, False),
    ],
)
def test_scatter_rows_are_whole_bf16_tiles(dtype, size_n, supported):
    """A receive row is one [16, size_n / 16] block of whole bf16 tiles."""
    assert scatter_rows_supported(dtype, size_n) is supported


def _validation_tpu_info(monkeypatch, fp8_ops_per_second=0):
    monkeypatch.setattr(
        "vllm_torchtpu.models.qwen3_5.experimental.kernels.gmm_v2.pltpu.get_tpu_info",
        lambda: SimpleNamespace(
            mxu_column_size=256,
            num_lanes=128,
            vmem_capacity_bytes=64 * 1024 * 1024,
            smem_capacity_bytes=1024 * 1024,
            fp8_ops_per_second=fp8_ops_per_second,
            int8_ops_per_second=0,
            get_sublane_tiling=lambda dtype: 8
            * (32 // jax.dtypes.itemsize_bits(dtype)),
        ),
    )


@pytest.mark.parametrize(
    "change, reason",
    [
        # gmm_v2_mlp takes 1024-wide rows; a receive row needs a multiple of
        # 2048 elements.
        ({}, "bf16 rows of a multiple of 2048 elements; got bfloat16 rows of 1024"),
        ({"w1_scale": None}, "w1_scale is None"),
        ({"fuse_act": None}, "no fused activation"),
        ({"num_parts": 3}, "intermediate size 512 splits unevenly in 3"),
    ],
)
def test_mlp_scatter_raises_with_the_reason(monkeypatch, change, reason):
    _validation_tpu_info(monkeypatch)
    with pytest.raises(ValueError, match=reason):
        gmm_v2_mlp_scatter(**(_scatter_args() | change))


def test_mlp_scatter_refuses_stage_slots_past_vmem(monkeypatch):
    """The kernel counts every row stage slot it allocates (a tile of 2048-wide
    bf16 rows each): what it holds grows by one tile per slot, and at a VMEM
    limit that fits 3 slots it refuses 4 before anything compiles."""
    _validation_tpu_info(monkeypatch)
    args = _scatter_args(size_n=2048)

    def held(slots, limit=1):
        with pytest.raises(ValueError, match="bytes in VMEM") as err:
            gmm_v2_mlp_scatter(**args, stage_slots=slots, vmem_limit_bytes=limit)
        return int(re.search(r"holds (\d+) bytes", str(err.value)).group(1))

    two, three, four = held(2), held(3), held(4)
    tile = three - two
    assert tile > 0 and tile % (16 * 2048 * 2) == 0
    assert four - three == tile
    assert held(4, limit=three) == four


@pytest.mark.parametrize("quantize", [None, True])
def test_mlp_scatter_keeps_activations_unquantized_by_default(monkeypatch, quantize):
    """On a chip with fp8 ops, the default leaves the activations unquantized,
    as gmm_v2_mlp's does, so a call with the defaults passes the kernel's
    admission (and stops at the 1024-wide rows); asking for quantized
    activations is refused."""
    _validation_tpu_info(monkeypatch, fp8_ops_per_second=1)
    args = _scatter_args()
    if quantize is None:
        reason = "bf16 rows of a multiple of 2048 elements"
    else:
        args["maybe_quantize_lhs"] = True
        reason = "gate/up activations quantize to float8_e4m3fn"
    with pytest.raises(ValueError, match=reason):
        gmm_v2_mlp_scatter(**args)


def _scatter_args(size_n=1024, size_k=1024):
    """Zero operands of a gmm_v2_mlp_scatter call over 8 members, its defaults
    otherwise: 128 rows of ``size_k`` into 8 fp4 experts in blocks of 256
    (intermediate 512)."""
    groups, inter = 8, 512
    fp4 = jnp.float4_e2m1fn
    return dict(
        lhs=jnp.zeros((128, size_k), jnp.bfloat16),
        w1=jnp.zeros((groups, size_k, 2 * inter), fp4),
        w2=jnp.zeros((groups, inter, size_n), fp4),
        group_sizes=jnp.zeros((groups,), jnp.int32),
        w1_scale=jnp.zeros((groups, size_k // 256, 1, 2 * inter), jnp.float32),
        w2_scale=jnp.zeros((groups, inter // 256, 1, size_n), jnp.float32),
        group_offset=jnp.zeros((1,), jnp.int32),
        dest_member=jnp.zeros((128,), jnp.int32),
        dest_row=jnp.zeros((128,), jnp.int32),
        me=jnp.zeros((1,), jnp.int32),
        expected=jnp.zeros((1,), jnp.int32),
        num_recv_rows=128,
        axis=DP_AXIS,
        num_members=8,
        collective_id=0,
        fuse_act="silu",
    )


def _owner_tail_args():
    """`_scatter_args` of 2048-wide rows with the owner tail over DP 2 x TP 4:
    top-10, 4 owned tokens per rank, the shared partials sent at entry."""
    topk, blk, dp, tp = 10, 4, 2, 4
    return _scatter_args(size_n=2048) | dict(
        extra=(
            jnp.zeros((tp * blk, 16, 2048 // 16), jnp.bfloat16),
            jnp.zeros((tp * blk,), jnp.int32),
            jnp.zeros((tp * blk,), jnp.int32),
            jnp.zeros((2,), jnp.int32),
        ),
        tail=(
            jnp.zeros((topk, blk), jnp.int32),
            jnp.zeros((topk, blk), jnp.int32),
            jnp.zeros((topk, blk), jnp.int32),
            jnp.zeros((topk, blk), jnp.float32),
            jnp.ones((1,), jnp.int32),
        ),
        num_recv_rows=topk * blk,
        num_extra_recv_rows=tp * blk,
        axis=(DP_AXIS, TP_AXIS),
        num_members=(dp, tp),
    )


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"axis": DP_AXIS, "num_members": 8}, r"\(DP, TP\) axis pair, got axis='dp'"),
        ({"num_recv_rows": 64}, r"num_recv_rows = K \* blk = 40, got 64"),
        ({"num_extra_recv_rows": 8}, r"num_extra_recv_rows = tp \* blk = 16, got 8"),
    ],
)
def test_mlp_scatter_owner_tail_raises_with_the_reason(monkeypatch, change, reason):
    """The owner tail's receive layout: K route rows and TP shared rows per
    owned token, over a (DP, TP) pair of axes."""
    _validation_tpu_info(monkeypatch)
    with pytest.raises(ValueError, match=reason):
        gmm_v2_mlp_scatter(**(_owner_tail_args() | change))


def _zeros(shape, dtype=jnp.int32):
    return jnp.zeros(shape, dtype)


def _wave_args(**change):
    """`_scatter_args` of 128 rows of 4096 into 2048-wide outputs, the rows
    landing as fp8 row words (``wave_lhs``, lhs None) for 8 lhs groups;
    ``change`` replaces arguments, or wave_lhs entries by name (recv,
    row_scale, wave_sems, sentinels, runs)."""
    wave = dict(
        recv=_zeros((128, FP8_ROW_SUBLANES, 128), jnp.uint32),
        row_scale=_zeros((128,), jnp.float32),
        wave_sems=_zeros((9,)),
        sentinels=_zeros((1,)),
        runs=_zeros((3 * RUN_SLOTS**2,)),
    )
    args = _scatter_args(size_n=2048, size_k=4096) | dict(lhs=None)
    for name, value in change.items():
        if name in wave:
            wave[name] = value
        else:
            args[name] = value
    return args | dict(wave_lhs=tuple(wave.values()))


LANDING_ROWS = "does not support these landing rows"
FP8_COMBINE = "sends fp8 rows only to an owner tail"
# The kernel's refusals of its options before it builds anything: the
# arguments and the reason. Each landing-row case misses one requirement of
# the rows: no lhs beside them, uint32 words of 8 sublanes holding whole fp8
# tiles (4096 elements), rows a multiple of 16 within the receive rows, a
# semaphore per lhs group plus one, one sentinel count, the run table of
# RUN_SLOTS x RUN_SLOTS (senders, groups) runs, at most RUN_SLOTS groups.
_REFUSALS = {
    "one_stage_slot": (
        lambda: _scatter_args() | dict(stage_slots=1),
        "needs 2 or more stage slots, got 1",
    ),
    "wave_with_lhs": (
        lambda: _wave_args(lhs=_zeros((128, 4096), jnp.bfloat16)),
        LANDING_ROWS,
    ),
    "wave_int32_words": (
        lambda: _wave_args(recv=_zeros((128, FP8_ROW_SUBLANES, 128))),
        LANDING_ROWS,
    ),
    "wave_16_word_sublanes": (
        lambda: _wave_args(recv=_zeros((128, 16, 64), jnp.uint32)),
        LANDING_ROWS,
    ),
    "wave_2048_wide_rows": (
        lambda: _wave_args(recv=_zeros((128, FP8_ROW_SUBLANES, 64), jnp.uint32)),
        LANDING_ROWS,
    ),
    "wave_120_rows": (
        lambda: _wave_args(row_scale=_zeros((120,), jnp.float32)),
        LANDING_ROWS,
    ),
    "wave_short_receive": (
        lambda: _wave_args(recv=_zeros((112, FP8_ROW_SUBLANES, 128), jnp.uint32)),
        LANDING_ROWS,
    ),
    "wave_semaphore_per_group": (
        lambda: _wave_args(wave_sems=_zeros((8,))),
        LANDING_ROWS,
    ),
    "wave_two_sentinels": (lambda: _wave_args(sentinels=_zeros((2,))), LANDING_ROWS),
    "wave_2d_runs": (
        lambda: _wave_args(runs=_zeros((3 * RUN_SLOTS**2, 1))),
        LANDING_ROWS,
    ),
    "wave_short_runs": (
        lambda: _wave_args(runs=_zeros((3 * RUN_SLOTS**2 - 1,))),
        LANDING_ROWS,
    ),
    "wave_groups_past_run_slots": (
        lambda: _wave_args(
            group_sizes=_zeros((RUN_SLOTS + 1,)),
            wave_sems=_zeros((RUN_SLOTS + 2,)),
        ),
        LANDING_ROWS,
    ),
    # 16-row tiles: the landing rows are multiplied in 32-row fp8 tiles.
    "wave_16_row_tiles": (
        lambda: _wave_args(tile_rows=16),
        "16-row blocks and 32-row fp8 tiles, got tile_m 16",
    ),
    # 4096-wide rows: whole fp8 tiles, refused for the missing tail alone.
    "fp8_combine_without_tail": (
        lambda: _scatter_args(size_n=4096) | dict(fp8_combine=True),
        FP8_COMBINE,
    ),
    # fp8 combine rows are whole 4096-element tiles.
    "fp8_combine_2048_wide_rows": (
        lambda: _owner_tail_args() | dict(fp8_combine=True),
        "sends fp8 rows of a multiple of 4096 elements; got rows of 2048",
    ),
}


@pytest.mark.parametrize("case", sorted(_REFUSALS))
def test_mlp_scatter_refuses_each_unsupported_option(monkeypatch, case):
    """Fewer than 2 row stage slots, landing rows the kernel does not take
    (or a row tile they cannot fill) and fp8 combine rows without an owner
    tail or of a width that is not whole fp8 tiles raise with the reason."""
    _validation_tpu_info(monkeypatch)
    args, reason = _REFUSALS[case]
    with pytest.raises(ValueError, match=reason):
        gmm_v2_mlp_scatter(**args())
