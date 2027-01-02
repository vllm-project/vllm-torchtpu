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
"""The scattering expert kernel on rows that land while it runs
(`gmm_v2_mlp_scatter(wave_lhs=...)`): within bf16 rounding of the kernel on
`gather_rows`' rows. The wave kernel multiplies the exact fp8 values and
scales each row's f32 sums, where `gather_rows` rounds ``fp8 * scale`` to
bf16 before the matmul.

A SparseCore kernel (`sc_land_rows`) copies each route's fp8 row words to the
receive buffer, one 8 KB row per DMA, expert after expert, each signalling
its expert's (wave's) DMA semaphore in the TensorCore's memory, and exits
with its copies in flight, as the SC dispatch does; a second SC kernel
(`sc_drain`) waits on the send semaphore for them. A route's row lands at
its route-order row, given to the expert kernel as one sender's runs, or in
its sender's region, as the SC dispatch lands it.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.layers.core.fused_moe_gmm import quantize_to_native_fp4_kmajor
from vllm_torchtpu.models.qwen3_5.experimental.kernels.gmm_v2 import (
    RUN_SLOTS,
    gmm_v2_mlp_scatter,
)
from vllm_torchtpu.models.qwen3_5.experimental.kernels.row_copy import gather_rows
from vllm_torchtpu.models.qwen3_5.experimental.kernels.sc_dispatch import after_drain
from vllm_torchtpu.models.qwen3_5.experimental.ops.ragged_a2a_core import (
    DP_AXIS,
    TP_AXIS,
)

N_DEV = 8
HIDDEN = 4096
INTER = 512
TOKENS = 48
# Rows per local expert (rolled per member): 0 rows, more than one 64-row
# tile, and tiles in each of the 16 / 32 / 64-row buckets.
SIZES = (10, 0, 30, 70, 50, 3, 16, 17)
# A member without local routes: its expert kernel runs no tile.
EMPTY_MEMBER = 5
# Past the routed rows (196) and their 16-row block; the whole-group rows of
# the DP 16 x TP 4 decode at 128 tokens (16 members x 128 tokens x top-10).
NUM_ROWS = 224
WHOLE_GROUP_ROWS = 20480
BUCKETS = (16, 32)
# Largest relative error of an output row against the gathered-rows kernel.
ROW_TOL = 1e-2
# A token whose fp8 rows are NaNs (without the owner tail).
POISONED = 1
# The flag the remote copies need, which users pass; the other compiler
# settings as serving leaves them.
FLAGS = dict(xla_mosaic_unsafe_allow_multicore_remote_dma=True)


def require_tpu_sc():
    devices = jax.devices()
    if devices[0].platform != "tpu" or len(devices) < N_DEV:
        pytest.skip(f"needs {N_DEV} TPU devices")
    if pltpu.get_tpu_info().sparse_core is None:
        pytest.skip("needs SparseCore")
    return devices[:N_DEV]


def _chunk(limit):
    b = 1
    while b * 2 <= min(64, limit):
        b *= 2
    return b


def _wait_count(n, wait_rows, big):
    """Waits n (dynamic) rows with static power-of-two waits wait_rows(b)."""

    @pl.loop(0, n // big)
    def _(i):
        wait_rows(big)

    b = big // 2
    while b:

        @pl.when((n & b) != 0)
        def _(b=b):
            wait_rows(b)

        b //= 2


def sc_land_rows(rows, counts, tc_mesh, axes, dst=None, num_land_rows=0):
    """SC kernel: copies `rows` [P, 8, H / 32] row by row to the same rows of
    a new buffer [P + 16, ...] on this device, lhs group after lhs group
    (``counts[:-1]``), row `j` of group `e` signalling TC DMA semaphore `e`,
    then ``counts[-1]`` sentinel rows from row P on the last semaphore, as
    the SC dispatch does; exits with the copies in flight. With ``dst`` [P]
    int32, row `j` lands at row ``dst[j]`` of a buffer [num_land_rows + 16,
    ...] instead, the sentinel rows from row num_land_rows. Returns (buffer,
    semaphores, send semaphore)."""
    sc_mesh = plsc.ScalarSubcoreMesh(axis_name="core", num_cores=1)
    groups = counts.shape[0] - 1
    num_rows = rows.shape[0]
    landed = dst is not None
    if not landed:
        num_land_rows = num_rows

    def body(rows_hbm, counts_hbm, *refs):
        if landed:
            dst_hbm, buf, sems, send_sems, counts_s, dma_sem, dst_s = refs
            pltpu.async_copy(dst_hbm, dst_s, dma_sem).wait()
        else:
            buf, sems, send_sems, counts_s, dma_sem = refs
        pltpu.async_copy(counts_hbm, counts_s, dma_sem).wait()
        me = {a: lax.axis_index(a) for a in axes}

        def copy(src, dst, sem):
            pltpu.async_remote_copy(
                rows_hbm.at[src],
                buf.at[dst],
                send_sems.at[0],
                sems.at[sem],
                device_id={**me, "tc": 0},
            )

        def wave(e, start):
            @pl.loop(0, counts_s[e])
            def _(r):
                copy(start + r, dst_s[start + r] if landed else start + r, e)

            return start + counts_s[e]

        lax.fori_loop(0, groups, wave, jnp.int32(0))

        @pl.loop(0, counts_s[groups])
        def _(r):
            copy(0, num_land_rows + r, groups)

    buf, sems, send_sem = pl.kernel(
        body,
        out_type=(
            pltpu.HBM((num_land_rows + 16,) + rows.shape[1:], rows.dtype),
            pltpu.SemaphoreType.DMA((groups + 1,)) @ tc_mesh,
            pltpu.SemaphoreType.DMA((1,)) @ sc_mesh,
        ),
        mesh=sc_mesh,
        scratch_types=[
            pltpu.SMEM(counts.shape, jnp.int32),
            pltpu.SemaphoreType.DMA(()),
        ]
        + ([pltpu.SMEM(dst.shape, jnp.int32)] if landed else []),
        name="sc_land_rows",
    )(rows, counts, *([dst] if landed else []))
    return buf, sems, send_sem


def sc_drain(send_sem, rows, counts):
    """SC kernel: waits `send_sem` for the rows `sc_land_rows` sent. Returns
    the count it waited for, for `after_drain`: XLA drops a drain whose
    result nobody reads, and the program then ends with the send semaphore
    still counting, which a later program on the device trips over (it
    halts or hangs)."""
    sc_mesh = plsc.ScalarSubcoreMesh(axis_name="core", num_cores=1)
    sem_ref = jax.new_ref(send_sem, memory_space=pltpu.SEMAPHORE @ sc_mesh)
    total = jnp.sum(counts, dtype=jnp.int32)[None]

    def body(sem_r, rows_hbm, total_hbm, out_hbm, total_s, dma_sem):
        pltpu.async_copy(total_hbm, total_s, dma_sem).wait()

        def wait_sent(b):
            part = rows_hbm.at[pl.ds(0, b)]
            pltpu.make_async_remote_copy(
                part, part, sem_r.at[0], sem_r.at[0], device_id={DP_AXIS: 0, TP_AXIS: 0}
            ).wait_send()

        _wait_count(total_s[0], wait_sent, _chunk(rows.shape[0]))
        pltpu.async_copy(total_s, out_hbm, dma_sem).wait()

    return pl.kernel(
        body,
        out_type=jax.ShapeDtypeStruct((1,), jnp.int32),
        mesh=sc_mesh,
        scratch_types=[pltpu.SMEM((1,), jnp.int32), pltpu.SemaphoreType.DMA(())],
        name="sc_land_drain",
    )(sem_ref, rows, total)


def fp8_words(rng, num, hidden):
    """Random fp8 row words: every finite e4m3 value (zeros and subnormals
    too), as the dispatch quantizes them."""
    b = rng.integers(0, 256, size=(num, 8, hidden // 32, 4), dtype=np.uint8)
    # 0x7F / 0xFF, e4m3fn's NaNs, as zeros.
    b[(b & 0x7F) == 0x7F] = 0
    return b.view(np.uint32)[..., 0]


def row_errors(got, base):
    """Relative error of each row with a nonzero reference (the others must
    be zeros) and of the whole array: (rows' mean, rows' max, whole)."""
    got = got.astype(np.float32).reshape(-1, got.shape[-1])
    base = base.astype(np.float32).reshape(-1, base.shape[-1])
    assert np.isfinite(got).all()
    norm = np.linalg.norm(base, axis=1)
    keep = norm > 0
    assert np.abs(base).max() > 0
    np.testing.assert_array_equal(got[~keep], 0)
    rows = np.linalg.norm(got - base, axis=1)[keep] / norm[keep]
    whole = np.linalg.norm(got - base) / np.linalg.norm(base)
    return rows.mean(), rows.max(), whole


def fp8_block_weights(w, block=256):
    """w [g, k, n] as fp8 e4m3 with one f32 scale per `block` rows of each
    column: (weights, scales [g, k / block, 1, n])."""
    g, k, n = w.shape
    blocks = w.reshape(g, k // block, block, n)
    scale = jnp.max(jnp.abs(blocks), axis=2, keepdims=True) / 448.0
    scale = jnp.where(scale > 0, scale, 1.0)
    q = (blocks / scale).astype(jnp.float8_e4m3fn).reshape(g, k, n)
    return q, scale.astype(jnp.float32)


def expert_weights(key, groups, hidden, inter, weight_dtype=jnp.float4_e2m1fn):
    k1, k2 = jax.random.split(key)
    w1 = jax.random.normal(k1, (groups, hidden, 2 * inter)) / 8
    w2 = jax.random.normal(k2, (groups, inter, hidden)) / 8
    if weight_dtype == jnp.float8_e4m3fn:
        w1, s1 = fp8_block_weights(w1)
        w2, s2 = fp8_block_weights(w2)
        return w1, w2, s1, s2
    w1, s1 = quantize_to_native_fp4_kmajor(w1, 256, pack=False)
    w2, s2 = quantize_to_native_fp4_kmajor(w2, 256, pack=False)
    return w1, w2, s1, s2


def _plan(layout, rng, num_rows):
    """Per member: group sizes (none at EMPTY_MEMBER), route tokens,
    destinations, receive rows and (with the owner tail) its [K, blk] tail
    arrays, over ``num_rows`` lhs rows; and each member's routes."""
    n = N_DEV
    sizes = np.stack([np.roll(SIZES, m) for m in range(n)]).astype(np.int32)
    sizes[EMPTY_MEMBER] = 0
    routes = sizes.sum(axis=1)
    routed = int(routes.max())
    token = np.zeros((n, num_rows), np.int32)
    token[:, :routed] = rng.integers(0, TOKENS, size=(n, routed))
    members = 1 if layout == "single" else n
    dest = np.zeros((n, num_rows), np.int32)
    if members > 1:
        dest[:, :routed] = rng.integers(0, n, size=(n, routed))
    topk, blk = 10, 32
    num_recv = topk * blk if layout == "tail" else n * num_rows
    slot = np.zeros((n, num_rows), np.int32)
    expected = np.zeros((n, 1), np.int32)
    tail = None
    if layout == "tail":
        tp_rank = np.full((n, topk, blk), 4, np.int32)
        dp_pos = np.zeros((n, topk, blk), np.int32)
        sent = np.zeros((n, topk, blk), np.int32)
        weight = np.zeros((n, topk, blk), np.float32)
    for d in range(n):
        if members == 1:
            senders = [(d, j) for j in range(routes[d])]
        else:
            senders = [
                (m, j) for m in range(n) for j in range(routes[m]) if dest[m, j] == d
            ]
        perm = rng.permutation(num_recv)[: len(senders)]
        for (m, j), r in zip(senders, perm):
            slot[m, j] = r
            if layout == "tail":
                tp_rank[d].flat[r] = m % 4
                dp_pos[d].flat[r] = m // 4
                sent[d].flat[r] = 1
                weight[d].flat[r] = rng.random()
        expected[d] = sum(1 for m, _ in senders if m != d)
    if layout == "tail":
        tail = (tp_rank, dp_pos, sent, weight, np.ones((n, 1), np.int32))
    return sizes, token, dest, slot, expected, num_recv, tail, routes


def _landed_runs(sizes, rng, num_rows, senders):
    """Per member, rows landed in sender regions as the SC dispatch lands
    them: each lhs group's rows split among ``senders`` senders at random,
    sender s's rows at its region's rows in group order. Returns each
    route-order row's landing row [n, num_rows], the run table [n, 3 *
    RUN_SLOTS**2] (`gmm_v2_mlp_scatter`'s ``runs``) and the regions' rows."""
    n, groups = sizes.shape
    block = RUN_SLOTS * RUN_SLOTS
    length = np.zeros((n, senders, groups), np.int32)
    for m in range(n):
        for e in range(groups):
            cuts = np.sort(rng.integers(0, sizes[m, e] + 1, senders - 1))
            length[m, :, e] = np.diff(np.r_[0, cuts, sizes[m, e]])
    region = -(-int(length.sum(axis=2).max()) // 16) * 16
    dst = np.zeros((n, num_rows), np.int32)
    runs = np.zeros((n, 3 * block), np.int32)
    for m in range(n):
        j = 0
        for e in range(groups):
            for s in range(senders):
                count = length[m, s, e]
                land = s * region + length[m, s, :e].sum()
                i = s * RUN_SLOTS + e
                runs[m, [i, block + i, 2 * block + i]] = j, count, land
                dst[m, j : j + count] = land + np.arange(count)
                j += count
    return dst, runs, senders * region


def _route_order_runs(sizes):
    """Per member, the run table [n, 3 * RUN_SLOTS**2] of rows landed in
    route order (row j at recv[j]): one sender's runs, sender 0 sending each
    lhs group's rows from their route-order rows on."""
    n, groups = sizes.shape
    block = RUN_SLOTS * RUN_SLOTS
    start = np.cumsum(sizes, axis=1) - sizes
    runs = np.zeros((n, 3 * block), np.int32)
    runs[:, :groups] = start
    runs[:, block : block + groups] = sizes
    runs[:, 2 * block : 2 * block + groups] = start
    return runs


FP4, FP8 = jnp.float4_e2m1fn, jnp.float8_e4m3fn


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize(
    "layout, num_rows, regions, hidden, weight_dtype",
    [
        ("single", NUM_ROWS, 0, HIDDEN, FP4),
        # Two blocks of fp8 row words per row, as at the decode shapes.
        ("single", NUM_ROWS, 0, 2 * HIDDEN, FP4),
        ("members", NUM_ROWS, 0, HIDDEN, FP4),
        ("tail", NUM_ROWS, 0, HIDDEN, FP4),
        ("tail", WHOLE_GROUP_ROWS, 0, HIDDEN, FP4),
        ("members", NUM_ROWS, 8, HIDDEN, FP4),
        ("tail", NUM_ROWS, 8, HIDDEN, FP4),
        ("members", NUM_ROWS, RUN_SLOTS, HIDDEN, FP4),
        ("members", NUM_ROWS, 8, HIDDEN, FP8),
        ("tail", NUM_ROWS, 0, HIDDEN, FP8),
    ],
)
def test_wave_lhs_matches_gathered_rows(
    layout, num_rows, regions, hidden, weight_dtype
):
    """Every output row close to the gathered-rows kernel's, over three back
    to back calls (a wave semaphore left unbalanced corrupts or hangs the
    next one): one member, eight members, and (2 DP x 4 TP) members with the
    owner tail, also over whole-group sized row tables (their SMEM copies).
    One member has no local routes: its kernel runs no tile but still waits
    for its row scales' copy, and receives the other members' rows.
    Without the tail, one token's rows are NaNs, which must not reach other
    rows (the kernel masks rows of other tiles after its matmuls). The rows
    land in route order, given to the kernel as one sender's runs. With
    ``regions`` senders (8, or one per run table slot: RUN_SLOTS), the same
    rows also land in their sender regions and the kernel gathers each tile
    from its runs: bitwise the route-order rows' results. With fp4 experts,
    and with fp8 experts (block-256 scales)."""
    devices = require_tpu_sc()
    n = N_DEV
    if layout == "tail":
        mesh = Mesh(np.asarray(devices).reshape(2, 4), (DP_AXIS, TP_AXIS))
        axis, num_members = (DP_AXIS, TP_AXIS), (2, 4)
    else:
        mesh = Mesh(np.asarray(devices).reshape(n, 1), (DP_AXIS, TP_AXIS))
        axis, num_members = (TP_AXIS, 1) if layout == "single" else (DP_AXIS, n)
    rng = np.random.default_rng(["single", "members", "tail"].index(layout))
    sizes, token, dest, slot, expected, num_recv, tail, routes = _plan(
        layout, rng, num_rows
    )
    groups = len(SIZES)
    w1, w2, s1, s2 = expert_weights(
        jax.random.key(5), groups, hidden, INTER, weight_dtype
    )
    words = np.stack([fp8_words(rng, TOKENS, hidden) for _ in range(n)])
    if tail is None:
        # One token's rows all NaNs: only its routes' rows may differ. Its rows
        # stay in the kernel's row buffer as the next tiles' stale rows.
        words[:, POISONED] = 0x7F7F7F7F
    scale = rng.random((n, TOKENS)).astype(np.float32) * 2.0 ** rng.integers(
        -20, 4, size=(n, TOKENS)
    )
    scale[:, 0] = 0.0
    landed = _landed_runs(sizes, rng, num_rows, regions) if regions else None
    tc_mesh = pltpu.create_tensorcore_mesh("tc", num_cores=1)
    calls = 3

    def body(words, scale, sizes, token, dest, slot, me, expected, *rest):
        words, scale, sizes, token, dest, slot, me, expected = (
            a.reshape(a.shape[2:])
            for a in (words, scale, sizes, token, dest, slot, me, expected)
        )
        rest = [a.reshape(a.shape[2:]) for a in rest]
        in_order = rest[0]
        dst, run_table = rest[1:3] if regions else (None, None)
        tail = tuple(rest[3:] if regions else rest[1:]) or None
        kwargs = dict(
            num_recv_rows=num_recv,
            axis=axis,
            num_members=num_members,
            fuse_act="silu",
            buckets=BUCKETS,
            maybe_quantize_lhs=False,
        )

        def call(i, lhs, wave_lhs):
            return gmm_v2_mlp_scatter(
                lhs,
                w1,
                w2,
                sizes,
                s1,
                s2,
                jnp.zeros((1,), jnp.int32),
                dest,
                slot,
                me,
                expected,
                None,
                tail,
                wave_lhs,
                collective_id=i % 2,
                **kwargs,
            )

        def step(_, i):
            # Each call scales the rows differently.
            scale_i = scale * (1.0 + i.astype(jnp.float32) / 4)
            x = gather_rows(
                words, token, sizes, jnp.full((1,), TOKENS, jnp.int32), scale_i
            )
            base = call(0, x, None)
            rows = words[token]
            # 0..2 sentinel rows, varying by member and call.
            sentinels = lax.rem(me + i, 3).astype(jnp.int32)
            counts = jnp.concatenate([sizes, sentinels])
            recv, sems, send_sem = sc_land_rows(
                rows, counts, tc_mesh, (DP_AXIS, TP_AXIS)
            )
            drained = sc_drain(send_sem, rows, counts)
            got = call(1, None, (recv, scale_i[token], sems, sentinels, in_order))
            got = after_drain(got, drained)
            if not regions:
                return None, (base, got, got)
            # Landed once the route-order rows' kernel is done.
            rows = lax.optimization_barrier((rows, got))[0]
            recv, sems, send_sem = sc_land_rows(
                rows, counts, tc_mesh, (DP_AXIS, TP_AXIS), dst, landed[2]
            )
            drained = sc_drain(send_sem, rows, counts)
            got_runs = call(0, None, (recv, scale_i[token], sems, sentinels, run_table))
            got_runs = after_drain(got_runs, drained)
            return None, (base, got, got_runs)

        _, (base, got, got_runs) = lax.scan(step, None, jnp.arange(calls))
        return base[None, None], got[None, None], got_runs[None, None]

    spec = P(DP_AXIS, TP_AXIS)
    tp = mesh.shape[TP_AXIS]

    def per_member(a):
        a = np.asarray(a)
        return jnp.asarray(a.reshape(n // tp, tp, *a.shape[1:]))

    args = [
        words,
        scale,
        sizes,
        token,
        dest,
        slot,
        np.arange(n, dtype=np.int32)[:, None] * (layout != "single"),
        expected,
        _route_order_runs(sizes),
    ]
    if regions:
        args += list(landed[:2])
    if tail is not None:
        args += list(tail)
    base, got, got_runs = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(spec,) * len(args),
            out_specs=(spec, spec, spec),
            check_vma=False,
        ),
        compiler_options=FLAGS,
    )(*map(per_member, args))
    base = np.asarray(base).reshape(n, calls, -1, hidden)
    got = np.asarray(got).reshape(n, calls, -1, hidden)
    got_runs = np.asarray(got_runs).reshape(n, calls, -1, hidden)
    if tail is None:
        # The routed rows' receive rows only: the others are stale.
        idx = [
            (m if layout == "single" else dest[m, j], slot[m, j])
            for m in range(n)
            for j in range(routes[m])
            if token[m, j] != POISONED
        ]
        assert len(idx) < routes.sum()
        rows = tuple(np.asarray(i) for i in zip(*idx))
        base = base[rows[0], :, rows[1]]
        got = got[rows[0], :, rows[1]]
        got_runs = got_runs[rows[0], :, rows[1]]
    if regions:
        np.testing.assert_array_equal(got_runs.view(np.uint16), got.view(np.uint16))
    mean, worst, whole = row_errors(got, base)
    print(
        f"RESULT wave lhs {layout} {num_rows}: row rel err mean {mean:.2e} "
        f"max {worst:.2e} whole {whole:.2e}"
    )
    # bf16 rounding of the gathered rows (2**-9 relative per element), averaged
    # down by the matmuls. A misplaced or stale row is off by ~100%.
    assert worst < ROW_TOL, worst


# The DP 16 x TP 4 decode's expert kernel per member (16 DP x 4 TP members): 128
# tokens per DP member (32 owned per TP rank), top-10 routes over 12 local
# experts, H 8192 and I 2048 in fp4, whole-group row tables, the shared
# expert's partials and fp8 combine rows.
DECODE_HIDDEN = 8192
DECODE_INTER = 2048
DECODE_EXPERTS = 12
DECODE_TOPK = 10
DECODE_OWNED = 32


def decode_kernel_program(
    stage_slots, vmem_limit_bytes=None, weight_dtype=jnp.float4_e2m1fn
):
    """The 2 DP x 4 TP program of one expert kernel call at the decode shape
    on landing rows, and its abstract operands (nothing is allocated)."""
    devices = require_tpu_sc()
    mesh = Mesh(np.asarray(devices).reshape(2, 4), (DP_AXIS, TP_AXIS))
    tp, blk, topk = 4, DECODE_OWNED, DECODE_TOPK
    groups, hidden, inter = DECODE_EXPERTS, DECODE_HIDDEN, DECODE_INTER
    tc_mesh = pltpu.create_tensorcore_mesh("tc", num_cores=1)
    f32, i32 = jnp.float32, jnp.int32
    shapes = [
        ((WHOLE_GROUP_ROWS, 8, hidden // 32), jnp.uint32),  # rows
        ((groups + 1,), i32),  # counts
        ((WHOLE_GROUP_ROWS,), f32),  # row_scale
        ((3 * RUN_SLOTS**2,), i32),  # runs
        ((WHOLE_GROUP_ROWS,), i32),  # dest
        ((WHOLE_GROUP_ROWS,), i32),  # dest_row
        ((1,), i32),  # me
        ((1,), i32),  # expected
        ((groups, hidden, 2 * inter), weight_dtype),  # w1
        ((groups, inter, hidden), weight_dtype),  # w2
        ((groups, hidden // 256, 1, 2 * inter), f32),  # s1
        ((groups, inter // 256, 1, hidden), f32),  # s2
        ((tp * blk, 16, hidden // 16), jnp.bfloat16),  # shared partials
        ((tp * blk,), i32),  # their members
        ((tp * blk,), i32),  # their rows
        ((2,), i32),  # their counts
        ((topk, blk), i32),  # tp_rank
        ((topk, blk), i32),  # dp_pos
        ((topk, blk), i32),  # sent
        ((topk, blk), f32),  # weight
        ((1,), i32),  # fits
    ]

    def body(rows, counts, row_scale, runs, dest, dest_row, me, expected, *rest):
        rows, counts, row_scale, runs, dest, dest_row, me, expected = (
            a.reshape(a.shape[2:])
            for a in (rows, counts, row_scale, runs, dest, dest_row, me, expected)
        )
        rest = [a.reshape(a.shape[2:]) for a in rest]
        w1, w2, s1, s2 = rest[:4]
        extra, tail = tuple(rest[4:8]), tuple(rest[8:])
        recv, sems, send_sem = sc_land_rows(rows, counts, tc_mesh, (DP_AXIS, TP_AXIS))
        drained = sc_drain(send_sem, rows, counts)
        out = gmm_v2_mlp_scatter(
            None,
            w1,
            w2,
            counts[:groups],
            s1,
            s2,
            jnp.zeros((1,), i32),
            dest,
            dest_row,
            me,
            expected,
            extra,
            tail,
            (recv, row_scale, sems, counts[groups:], runs),
            num_recv_rows=topk * blk,
            num_extra_recv_rows=tp * blk,
            axis=(DP_AXIS, TP_AXIS),
            num_members=(2, 4),
            collective_id=0,
            fuse_act="silu",
            buckets=(32,),
            maybe_quantize_lhs=False,
            fp8_combine=True,
            stage_slots=stage_slots,
            vmem_limit_bytes=vmem_limit_bytes,
        )
        return after_drain(out, drained)[None, None]

    spec = P(DP_AXIS, TP_AXIS)
    sharding = NamedSharding(mesh, spec)
    args = [jax.ShapeDtypeStruct((2, 4, *s), d, sharding=sharding) for s, d in shapes]
    prog = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(spec,) * len(args),
            out_specs=spec,
            check_vma=False,
        ),
        compiler_options=FLAGS,
    )
    return prog, args


@pytest.mark.multichip
@pytest.mark.parametrize("weight_dtype", [jnp.float4_e2m1fn, jnp.float8_e4m3fn])
@pytest.mark.parametrize("stage_slots", [2, 3, 4])
def test_wave_lhs_compiles_at_the_decode_shape(stage_slots, weight_dtype):
    """The expert kernel with the owner tail, the shared partials and fp8
    combine rows fits VMEM at the DP 16 x TP 4 decode's per-member shape, with 2,
    3 and 4 row stage slots, with fp4 experts and with fp8 experts, whose
    48 MiB of weights per expert leave the least room (compiled only)."""
    prog, args = decode_kernel_program(stage_slots, weight_dtype=weight_dtype)
    lowered = prog.lower(*args)
    assert f"-s{stage_slots}-c0" in lowered.as_text()
    lowered.compile()
