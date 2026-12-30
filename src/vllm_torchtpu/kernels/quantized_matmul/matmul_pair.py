# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-channel FP8 matmul split over the two TensorCores of a chip.

In a decode step both cores of a chip call ``fp8_matmul_pair`` on their own
rows with the same weight: each quantizes its rows, the two swap them, and
each multiplies both cores' rows by half of the weight's columns and sends
the mate its rows of them, so each core streams half of the weight. The
result is ``xla_quantized_matmul``'s, bit for bit, at the (k, n, rows) points
of MATMUL_PAIR_SHAPES.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives.util import chip_mate
from vllm_torchtpu.kernels.quantized_matmul.row_quantized import FP8_MAX, row_scale
from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import get_tpu_version

# Rows per core: a multiple of one BF16 (16, 128) tile; core h's rows sit at
# row h * rows of the stacked scratch.
_ROW_TILE = 16
# Barrier semaphore id; distinct from the MoE kernels' (0-2), the paired
# output projection's (3), Q-B projection's (4) and shared expert's (5).
PAIR_COLLECTIVE_ID = 6
# Weights stream on their own DMA priority, each window as PAIR_K_SPLIT row
# chunks, so the row and output copies the mate waits on never queue behind
# them.
PAIR_WEIGHT_PRIORITY = 1
PAIR_K_SPLIT = 4
PAIR_DEPTH = 3  # weight windows in flight

# (k, n) -> (columns per weight window, rows per core checked bitwise against
# xla_quantized_matmul on v7). The window width sets the dot's tiling, so a
# width not checked at a row count may round differently there.
MATMUL_PAIR_SHAPES = {
    # Engram wkv. Windows 256, 512 and 1280 are bitwise at 16 and 32 rows,
    # 640 is not; at 64 rows no window is (XLA's dot rounds differently).
    (6144, 25600): (512, (16, 32)),
}


def is_pair_supported(x: jax.Array, w: jax.Array, s: jax.Array) -> bool:
    """Whether ``fp8_matmul_pair`` takes these per-core inputs."""
    if x.ndim != 2 or w.ndim != 2 or s.ndim != 1:
        return False
    width, rows = MATMUL_PAIR_SHAPES.get(tuple(w.shape), (None, ()))
    return (
        width is not None
        and x.shape[0] in rows
        and x.shape[1] == w.shape[0]
        and s.shape == (w.shape[1],)
        and x.dtype == jnp.bfloat16
        and w.dtype == jnp.float8_e4m3fn
        and s.dtype == jnp.float32
        and get_tpu_version() == 7
    )


def _pair_kernel(
    rank,  # SMEM [1] i32: this core's mesh index
    x,  # [T, k] bf16, either memory: this core's rows
    w,  # HBM [k, n] fp8
    s,  # HBM [n] f32
    out,  # HBM [T, n] bf16: this core's rows
    # VMEM scratch; rows are both cores' slots of T, half h's at h * T.
    xb,  # [T, k] bf16
    q_own,  # [T, k] fp8: this core's quantized rows
    xs_own,  # [T, 1] f32: their row scales
    q,  # [2T, k] fp8
    xs,  # [2T, 1] f32
    wb,  # [depth, k, width] fp8: weight windows in flight
    sb,  # [n / 2] f32: this half's column scales
    ob,  # [windows, 2T, width] bf16
    xsem,  # DMA
    ssem,  # DMA
    wsem,  # DMA [depth]
    rsem,  # DMA [2]: local row copies
    osem,  # DMA: copies to this core's output, all of one size
    send,  # DMA: every copy to the mate
    row_recv,  # DMA [2]: the mate's rows
    out_recv,  # DMA: the mate's copies into this core's output
    *,
    chip_pairs,
    split,
    priority,
):
    tokens, k = xb.shape
    half_n = sb.shape[0]
    depth, width = wb.shape[0], wb.shape[2]
    windows = half_n // width
    mate, half = chip_mate(rank[0], chip_pairs)
    peer = dict(device_id=(mate,), device_id_type=pl.DeviceIdType.MESH)
    mine = pl.ds(pl.multiple_of(half * tokens, _ROW_TILE), tokens)
    theirs = pl.ds(pl.multiple_of((1 - half) * tokens, _ROW_TILE), tokens)
    col0 = pl.multiple_of(half * half_n, width)

    def stream(i):
        rows, slot = k // split, i % depth
        return tuple(
            pltpu.make_async_copy(
                w.at[pl.ds(c * rows, rows), pl.ds(col0 + i * width, width)],
                wb.at[slot, pl.ds(c * rows, rows)],
                wsem.at[slot],
            )
            for c in range(split)
        )

    def out_cols(i):
        return out.at[:, pl.ds(col0 + i * width, width)]

    def out_copy(i):
        """Window i's rows of this core, to its output."""
        return pltpu.make_async_copy(ob.at[i, mine], out_cols(i), osem)

    def out_send(i):
        """Window i's rows of the mate, to the mate's output."""
        return pltpu.make_async_remote_copy(
            ob.at[i, theirs], out_cols(i), send, out_recv, **peer
        )

    rows = tuple(zip((q_own, xs_own), (q, xs)))
    row_copies = tuple(
        pltpu.make_async_copy(src, dst.at[mine], rsem.at[r])
        for r, (src, dst) in enumerate(rows)
    )
    row_sends = tuple(
        pltpu.make_async_remote_copy(src, dst.at[mine], send, row_recv.at[r], **peer)
        for r, (src, dst) in enumerate(rows)
    )
    x_copy = pltpu.make_async_copy(x, xb, xsem)
    s_copy = pltpu.make_async_copy(s.at[pl.ds(col0, half_n)], sb, ssem)
    barrier = pltpu.get_barrier_semaphore()
    with jax.named_scope("matmul_pair_input_issue"):
        # The mate must be inside this call before anything lands in its
        # scratch or output; signal first, wait once the rows are quantized.
        pl.semaphore_signal(barrier, 1, **peer)
        x_copy.start()
        for i in range(min(depth, windows)):
            for c in stream(i):
                c.start(priority=priority)
        s_copy.start()
    with jax.named_scope("matmul_pair_quant_x"):
        x_copy.wait()
        # quantize_tensor's arithmetic, one row tile at a time.
        for r in range(0, tokens, _ROW_TILE):
            a = xb[pl.ds(r, _ROW_TILE), :].astype(jnp.float32)
            scale = row_scale(jnp.max(jnp.abs(a), axis=1, keepdims=True))
            q_own[pl.ds(r, _ROW_TILE), :] = jnp.clip(
                a / scale, -FP8_MAX, FP8_MAX
            ).astype(q_own.dtype)
            xs_own[pl.ds(r, _ROW_TILE), :] = scale
    with jax.named_scope("matmul_pair_rows"):
        for c in row_copies:
            c.start()
        pl.semaphore_wait(barrier, 1)
        for c in row_sends:
            c.start()
        for c in row_copies:
            c.wait()
        for c in row_sends:
            c.wait_recv()  # the mate's rows, same size, same semaphore
        s_copy.wait()
    with jax.named_scope("matmul_pair_dots"):
        for i in range(windows):
            for c in stream(i):
                c.wait()
            z = jax.lax.dot_general(
                q[...],
                wb[i % depth],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            if i + depth < windows:
                for c in stream(i + depth):
                    c.start(priority=priority)
            # xla_quantized_matmul's epilogue: row scale, then column scale.
            z = (z * xs[...]) * sb[pl.ds(i * width, width)][None, :]
            ob[i] = z.astype(out.dtype)
            out_copy(i).start()
            out_send(i).start()
    with jax.named_scope("matmul_pair_drain"):
        for i in range(windows):
            out_copy(i).wait()
        for c in row_sends:
            c.wait_send()
        for i in range(windows):
            out_send(i).wait_send()
        for _ in range(windows):
            out_send(0).wait_recv()  # the mate's copies, all of one size


def fp8_matmul_pair(
    x: jax.Array,
    w: jax.Array,
    s: jax.Array,
    mesh_rank: jax.Array,
    *,
    chip_pairs: tuple[tuple[int, int], ...],
    width: int | None = None,
) -> jax.Array:
    """``xla_quantized_matmul(x, w, s)``, bit for bit, with w's columns split
    between this core and its chip-mate, which runs the same call on its own
    rows. Call inside ``shard_map`` over the mesh axis ``mesh_rank`` (one
    i32) indexes; ``chip_pairs[r]`` is (mesh index r's chip-mate, r's half),
    and the two cores of a pair hold the same weight. ``width`` overrides
    MATMUL_PAIR_SHAPES' window width (for measurement only: it sets the dots'
    tiling)."""
    if not is_pair_supported(x, w, s):
        raise ValueError("Paired FP8 matmul requires qualified decode inputs")
    tokens, k = x.shape
    n = w.shape[1]
    if width is None:
        width = MATMUL_PAIR_SHAPES[(k, n)][0]
    half_n = n // 2
    if half_n % width or width % 128 or k % (PAIR_K_SPLIT * 32):
        raise ValueError(f"{width=} does not tile {k=} / {n=}")
    windows = half_n // width
    depth = min(PAIR_DEPTH, windows)
    rows = 2 * tokens
    w, s = (pltpu.with_memory_space_constraint(a, pltpu.HBM) for a in (w, s))
    vmem = (
        tokens * k * (2 + 1)  # xb, q_own
        + rows * k  # q
        + depth * k * width  # wb
        + 4 * half_n  # sb
        + windows * rows * width * 2  # ob
        + 2 * rows * width * 4  # the dot's f32 result and its epilogue
    )
    dma = pltpu.SemaphoreType.DMA
    return pl.pallas_call(
        functools.partial(
            _pair_kernel,
            chip_pairs=chip_pairs,
            split=PAIR_K_SPLIT,
            priority=PAIR_WEIGHT_PRIORITY,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)]
            + [pl.BlockSpec(memory_space=pltpu.HBM)] * 2,
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=(
                pltpu.VMEM((tokens, k), x.dtype),  # xb
                pltpu.VMEM((tokens, k), w.dtype),  # q_own
                pltpu.VMEM((tokens, 1), jnp.float32),  # xs_own
                pltpu.VMEM((rows, k), w.dtype),  # q
                pltpu.VMEM((rows, 1), jnp.float32),  # xs
                pltpu.VMEM((depth, k, width), w.dtype),  # wb
                pltpu.VMEM((half_n,), jnp.float32),  # sb
                pltpu.VMEM((windows, rows, width), x.dtype),  # ob
                dma,  # xsem
                dma,  # ssem
                dma((depth,)),  # wsem
                dma((2,)),  # rsem
                dma,  # osem
                dma,  # send
                dma((2,)),  # row_recv
                dma,  # out_recv
            ),
        ),
        out_shape=pltpu.HBM((tokens, n), x.dtype),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem + 8 * 1024 * 1024,
            collective_id=PAIR_COLLECTIVE_ID,
            # Every semaphore wait is matched.
            disable_semaphore_checks=True,
        ),
        # Both cores' rows by half of the columns, and half of the weight.
        cost_estimate=pl.CostEstimate(
            flops=rows * k * n,
            transcendentals=0,
            bytes_accessed=(
                w.size * w.dtype.itemsize // 2
                + tokens * k * x.dtype.itemsize
                + tokens * n * x.dtype.itemsize
                + 2 * n
            ),
        ),
        name="fp8_matmul_pair",
    )(jnp.asarray(mesh_rank, jnp.int32).reshape(1), x, w, s)
