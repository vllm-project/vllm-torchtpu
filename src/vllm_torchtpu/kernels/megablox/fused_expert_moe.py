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
"""Routed experts at decode sizes, one loop step per touched expert.

Computes both grouped matmuls of the routed MoE (gate/up with the fused SiLU,
then down) for rows already sorted by expert, as gmm_v2 does in two calls.
Each step serves one expert with rows: its w13 and w2 blocks arrive through a
ring of VMEM slots that the loop keeps several experts ahead, so the weight
stream does not wait on DMA latency. The sorted rows sit in VMEM for the
whole call, loaded once in chunks; the output rows collect in VMEM and leave
in chunks as soon as every expert that writes them is done. Neither the rows
between the matmuls nor any per-expert block goes to HBM.

The arithmetic follows gmm_v2: each row is quantized to FP8 in 512-column
blocks with a bf16 scale, the gate/up products are scaled per block and per
output channel, the activation output is rounded to bf16, and the down
matmul runs in bf16 on the FP8 weights with the per-channel scale after it.
The block partial products accumulate in float32 (gmm_v2 sums them in bf16).
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Row windows start on the bf16 sublane tile.
_ROW_TILE = 16
# Rows per DMA chunk of the sorted rows and of the output.
_CHUNK_ROWS = 256
# Columns of one activation quantization block, as gmm_v2's lhs block.
_QUANT_BLOCK = 512
# Output columns of one down-projection pass.
_DOWN_COLS = 1024
# Experts whose weights are in flight or resident at once.
_DEFAULT_RING = 6
# Share of VMEM the call may declare; the rest stays for Mosaic's own scratch.
_VMEM_SHARE = 0.85


def _padded_rows(num_rows: int) -> int:
    """VMEM rows of the sorted rows and the output.

    A step's last 32-row block can start one tile before the window's end, so
    one spare tile past the rounded row count keeps its reads in bounds.
    """
    return pl.cdiv(num_rows, _ROW_TILE) * _ROW_TILE + _ROW_TILE


def vmem_bytes(num_rows: int, hidden: int, inter: int, ring: int = _DEFAULT_RING):
    """VMEM the call declares for `num_rows` sorted rows."""
    rows = _padded_rows(num_rows)
    # x and y in bf16, plus the pipelined gate/up result padded to 128 lanes.
    resident = 2 * rows * hidden * 2 + rows * max(inter, 128) * 2
    slot = hidden * 2 * inter + inter * hidden + 8 * 128 * 4 + 8 * hidden * 4
    return resident + ring * slot


def fits(num_rows: int, hidden: int, inter: int, ring: int = _DEFAULT_RING) -> bool:
    """Whether the call's VMEM fits the chip."""
    capacity = pltpu.get_tpu_info().vmem_capacity_bytes
    return vmem_bytes(num_rows, hidden, inter, ring) <= _VMEM_SHARE * capacity


def supports(x, w13, s13, w2, s2, activation: str) -> bool:
    """Whether the kernel covers these operands.

    FP8 E4M3 weights with per-channel float32 scales and no biases, gate and
    up packed in one 128-lane tile (an intermediate of 64 columns a rank),
    bf16 rows, a hidden size of whole 512-column quantization blocks.
    """
    if activation != "silu" or s13 is None or s2 is None:
        return False
    if x.dtype != jnp.bfloat16 or x.ndim != 2:
        return False
    if w13.dtype != jnp.float8_e4m3fn or w2.dtype != jnp.float8_e4m3fn:
        return False
    experts, hidden, two_inter = w13.shape
    inter = two_inter // 2
    if two_inter != pltpu.get_tpu_info().num_lanes:
        return False
    if w2.shape != (experts, inter, hidden) or x.shape[1] != hidden:
        return False
    if hidden % _QUANT_BLOCK or hidden % _DOWN_COLS:
        return False
    return s13.size == experts * two_inter and s2.size == experts * hidden


def _quantize_block(block):
    """gmm_v2's lhs quantization of one [rows, 512] block, in the input dtype."""
    dtype_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    scale = jnp.max(jnp.abs(block), axis=1, keepdims=True) / dtype_max
    scale_inv = jnp.where(scale == 0, 0, 1 / scale)
    return (block * scale_inv).astype(jnp.float8_e4m3fn), scale


def _kernel(
    # Scalar prefetch
    sizes_ref,  # int32[E] rows per expert
    # In
    x_hbm,  # [M, H] bf16, rows sorted by expert
    w13_hbm,  # [E, H, 2I] fp8
    s13_hbm,  # [E, 1, 2I] f32
    w2_hbm,  # [E, I, H] fp8
    s2_hbm,  # [E, 1, H] f32
    # Out
    y_hbm,  # [M, H] bf16
    # Scratch
    x_vmem,  # [Mp, H] bf16
    y_vmem,  # [Mp, H] bf16
    h_vmem,  # [Mp, I] bf16, used when pipelined
    w13_ring,  # [D, H, 2I] fp8
    s13_ring,  # [D, 1, 2I] f32
    w2_ring,  # [D, I, H] fp8
    s2_ring,  # [D, 1, H] f32
    ids_ref,  # SMEM int32[E] touched experts in order
    starts_ref,  # SMEM int32[E + 1] their first rows, then the total
    w_sem,  # DMA [D, 4]
    x_sem,  # DMA [num_chunks]
    y_sem,  # DMA [num_chunks]
    *,
    num_experts: int,
    num_rows: int,
    hidden: int,
    inter: int,
    ring: int,
    pipeline: bool,
):
    num_chunks = pl.cdiv(num_rows, _CHUNK_ROWS)
    # Experts whose weights are in flight ahead of the one being computed. A
    # pipelined step still reads the previous expert's w2 slot.
    ahead = ring - 2 if pipeline else ring - 1

    def chunk_copy(c, src, dst, sem):
        """Copy of chunk c (static) between the HBM and VMEM row arrays."""
        start = c * _CHUNK_ROWS
        size = min(_CHUNK_ROWS, num_rows - start)
        return pltpu.make_async_copy(
            src.at[pl.ds(start, size)], dst.at[pl.ds(start, size)], sem.at[c]
        )

    def x_copy(c):
        return chunk_copy(c, x_hbm, x_vmem, x_sem)

    def y_copy(c):
        return chunk_copy(c, y_vmem, y_hbm, y_sem)

    # Touched experts and their row offsets, in expert order (scalar work).
    def compact(e, carry):
        count, offset = carry
        size = sizes_ref[e]

        @pl.when(size > 0)
        def _():
            ids_ref[count] = e
            starts_ref[count] = offset

        return count + (size > 0).astype(jnp.int32), offset + size

    count, total = lax.fori_loop(
        0, num_experts, compact, (jnp.int32(0), jnp.int32(0)), unroll=8
    )
    starts_ref[count] = total

    def weight_copies(step):
        e, slot = ids_ref[step], step % ring
        return (
            pltpu.make_async_copy(w13_hbm.at[e], w13_ring.at[slot], w_sem.at[slot, 0]),
            pltpu.make_async_copy(s13_hbm.at[e], s13_ring.at[slot], w_sem.at[slot, 1]),
            pltpu.make_async_copy(w2_hbm.at[e], w2_ring.at[slot], w_sem.at[slot, 2]),
            pltpu.make_async_copy(s2_hbm.at[e], s2_ring.at[slot], w_sem.at[slot, 3]),
        )

    for initial in range(ahead):

        @pl.when(initial < count)
        def _(initial=initial):
            for copy in weight_copies(jnp.int32(initial)):
                copy.start()

    def window(step):
        start, end = starts_ref[step], starts_ref[step + 1]
        w0 = (start // _ROW_TILE) * _ROW_TILE
        return start, end, w0, pl.cdiv(end - w0, _ROW_TILE)

    def read_end(step):
        """One past the last row of x that expert `step` reads."""
        _, _, w0, tiles = window(step)
        # A 32-row block may run one tile past the window.
        return jnp.minimum(w0 + 2 * _ROW_TILE * pl.cdiv(tiles, 2), num_rows)

    # x chunks the steps read. The last expert reads the highest rows; chunks
    # past it hold only skipped padded tokens and are never copied, so every
    # started chunk copy is awaited by some step.
    x_chunks = jnp.where(
        count > 0,
        pl.cdiv(read_end(jnp.maximum(count - 1, 0)), _CHUNK_ROWS),
        0,
    )

    @pl.when(count > 0)
    def _():
        x_copy(0).start()

    def gate_up(r0, rows, slot):
        """SiLU(gate) * up of `rows` rows from r0, rounded to bf16."""
        xb = x_vmem[pl.ds(r0, rows), :]
        acc = jnp.zeros((rows, 2 * inter), jnp.float32)
        for k in range(0, hidden, _QUANT_BLOCK):
            q, scale = _quantize_block(xb[:, k : k + _QUANT_BLOCK])
            part = jnp.dot(
                q,
                w13_ring[slot, k : k + _QUANT_BLOCK, :],
                preferred_element_type=jnp.float32,
            )
            acc += part * scale.astype(jnp.float32)
        acc *= s13_ring[slot]
        return (jax.nn.silu(acc[:, :inter]) * acc[:, inter:]).astype(jnp.bfloat16)

    def rows_of(r0, rows, start, end):
        row = r0 + lax.broadcasted_iota(jnp.int32, (rows, 1), 0)
        return jnp.logical_and(row >= start, row < end)

    def down(h, r0, rows, start, end, slot):
        """h @ w2 of `rows` rows from r0 into y; keeps rows outside [start, end)."""
        mine = rows_of(r0, rows, start, end)
        for n in range(0, hidden, _DOWN_COLS):
            w2 = w2_ring[slot, :, n : n + _DOWN_COLS].astype(jnp.bfloat16)
            y = jnp.dot(h, w2, preferred_element_type=jnp.float32)
            y = (y * s2_ring[slot, :, n : n + _DOWN_COLS]).astype(jnp.bfloat16)
            old = y_vmem[pl.ds(r0, rows), n : n + _DOWN_COLS]
            y_vmem[pl.ds(r0, rows), n : n + _DOWN_COLS] = jnp.where(mine, y, old)

    def rows_block(r0, rows, start, end, slot):
        """Both matmuls for `rows` rows from r0; keeps rows outside [start, end)."""
        r0 = pl.multiple_of(r0, _ROW_TILE)
        down(gate_up(r0, rows, slot), r0, rows, start, end, slot)

    def gate_up_block(r0, rows, start, end, slot):
        """gate_up into h_vmem for the rows in [start, end)."""
        r0 = pl.multiple_of(r0, _ROW_TILE)
        h = gate_up(r0, rows, slot)
        old = h_vmem[pl.ds(r0, rows), :]
        h_vmem[pl.ds(r0, rows), :] = jnp.where(rows_of(r0, rows, start, end), h, old)

    def down_block(r0, rows, start, end, slot):
        r0 = pl.multiple_of(r0, _ROW_TILE)
        down(h_vmem[pl.ds(r0, rows), :], r0, rows, start, end, slot)

    def over_window(fn, step, when):
        """fn on expert `step`'s window: one 16-row block, else 32-row blocks."""
        start, end, w0, tiles = window(step)
        slot = step % ring

        @pl.when(jnp.logical_and(when, tiles == 1))
        def _():
            fn(w0, _ROW_TILE, start, end, slot)

        @pl.when(jnp.logical_and(when, tiles > 1))
        def _():
            def block(b, _):
                fn(w0 + b * 2 * _ROW_TILE, 2 * _ROW_TILE, start, end, slot)

            lax.fori_loop(0, pl.cdiv(tiles, 2), block, None)

    def wait_rows(step, x_waited):
        """Waits for the x chunks expert `step` reads, issuing one chunk ahead.

        Chunks [0, x_waited) are awaited and chunk x_waited is in flight when
        it is below x_chunks. Read ends grow with the step, so the last step
        awaits every chunk below x_chunks.
        """
        need = (read_end(step) - 1) // _CHUNK_ROWS

        @pl.when(need >= x_waited)
        def _():
            for c in range(num_chunks):

                @pl.when(jnp.logical_and(c >= x_waited, c <= need))
                def _(c=c):
                    x_copy(c).wait()

                if c + 1 < num_chunks:

                    @pl.when(
                        jnp.logical_and(
                            jnp.logical_and(c >= x_waited, c <= need),
                            c + 1 < x_chunks,
                        )
                    )
                    def _(c=c):
                        x_copy(c + 1).start()

        return jnp.maximum(x_waited, need + 1)

    def next_weights(step):
        for copy in weight_copies(step):
            copy.wait()

        @pl.when(step + ahead < count)
        def _():
            for copy in weight_copies(step + ahead):
                copy.start()

    def send_rows(step, y_issued, when=True):
        """Starts the y chunks that are final once expert `step` wrote its rows."""
        # Rows below the next expert's first tile are final.
        end = starts_ref[step + 1]
        done = ((end // _ROW_TILE) * _ROW_TILE) // _CHUNK_ROWS
        if num_rows % _CHUNK_ROWS:
            done = jnp.minimum(done, num_chunks - 1)
        done = jnp.where(when, done, y_issued)

        @pl.when(done > y_issued)
        def _():
            for c in range(num_chunks):

                @pl.when(jnp.logical_and(c >= y_issued, c < done))
                def _(c=c):
                    y_copy(c).start()

        return jnp.maximum(y_issued, done)

    def expert_step(step, carry):
        x_waited, y_issued = carry
        x_waited = wait_rows(step, x_waited)
        next_weights(step)
        over_window(rows_block, step, True)
        return x_waited, send_rows(step, y_issued)

    def pipelined_step(step, carry):
        """Expert step's gate/up and expert step - 1's down matmul, one block."""
        x_waited, y_issued = carry
        prev = jnp.maximum(step - 1, 0)
        has_up, has_down = step < count, step > 0
        up = jnp.minimum(step, count - 1)
        # At the last step `up` is the expert already waited for: no-op.
        x_waited = wait_rows(up, x_waited)

        @pl.when(has_up)
        def _():
            next_weights(step)

        start, end, w0, tiles = window(up)
        start_p, end_p, w0_p, tiles_p = window(prev)
        single = jnp.logical_and(tiles == 1, tiles_p == 1)
        both = jnp.logical_and(jnp.logical_and(has_up, has_down), single)

        @pl.when(both)
        def _():
            r0 = pl.multiple_of(w0, _ROW_TILE)
            r0_p = pl.multiple_of(w0_p, _ROW_TILE)
            # The previous expert's down matmul goes first: its result pops and
            # stores then overlap this expert's gate/up weight pushes. Its h is
            # read before this expert's rows of a tile they may share are
            # written; the masks keep both.
            down(
                h_vmem[pl.ds(r0_p, _ROW_TILE), :],
                r0_p,
                _ROW_TILE,
                start_p,
                end_p,
                prev % ring,
            )
            h = gate_up(r0, _ROW_TILE, up % ring)
            old = h_vmem[pl.ds(r0, _ROW_TILE), :]
            h_vmem[pl.ds(r0, _ROW_TILE), :] = jnp.where(
                rows_of(r0, _ROW_TILE, start, end), h, old
            )

        rest = jnp.logical_not(both)
        over_window(down_block, prev, jnp.logical_and(rest, has_down))
        over_window(gate_up_block, up, jnp.logical_and(rest, has_up))
        return x_waited, send_rows(prev, y_issued, has_down)

    if pipeline:
        steps, body = jnp.where(count > 0, count + 1, 0), pipelined_step
    else:
        steps, body = count, expert_step
    _, y_issued = lax.fori_loop(0, steps, body, (jnp.int32(0), jnp.int32(0)))

    # Rows no expert computes (skipped padded tokens sort last) read as zero.
    tail = (total // _ROW_TILE) * _ROW_TILE

    def zero_tile(t, _):
        r0 = pl.multiple_of(tail + t * _ROW_TILE, _ROW_TILE)
        row = r0 + lax.broadcasted_iota(jnp.int32, (_ROW_TILE, 1), 0)
        for n in range(0, hidden, _DOWN_COLS):
            old = y_vmem[pl.ds(r0, _ROW_TILE), n : n + _DOWN_COLS]
            y_vmem[pl.ds(r0, _ROW_TILE), n : n + _DOWN_COLS] = jnp.where(
                row >= total, jnp.zeros_like(old), old
            )

    lax.fori_loop(0, pl.cdiv(num_rows - tail, _ROW_TILE), zero_tile, None)

    for c in range(num_chunks):

        @pl.when(c >= y_issued)
        def _(c=c):
            y_copy(c).start()

    for c in range(num_chunks):
        y_copy(c).wait()


@functools.partial(jax.jit, static_argnames=("ring", "pipeline"))
def fused_expert_moe(
    x: jax.Array,  # [M, H] bf16, rows sorted by expert
    w13: jax.Array,  # [E, H, 2I] fp8, gate | up in one lane tile
    s13: jax.Array,  # [E, 1, 1, 2I] or [E, 1, 2I] f32
    w2: jax.Array,  # [E, I, H] fp8
    s2: jax.Array,  # [E, 1, 1, H] or [E, 1, H] f32
    group_sizes: jax.Array,  # int32[E]
    *,
    ring: int = _DEFAULT_RING,
    pipeline: bool = False,
) -> jax.Array:
    """silu(x @ w13[e]) @ w2[e] for the rows of each expert e, as gmm_v2 twice.

    Rows past sum(group_sizes) come back as zeros. Callers check `supports`
    and `fits` first. `pipeline` overlaps each expert's gate/up matmul with
    the previous expert's down matmul in one loop step.
    """
    if ring < (3 if pipeline else 2):
        raise ValueError(f"ring={ring}: at least 3 slots pipelined, 2 otherwise")
    num_rows, hidden = x.shape
    experts, _, two_inter = w13.shape
    inter = two_inter // 2
    s13 = s13.reshape(experts, 1, two_inter).astype(jnp.float32)
    s2 = s2.reshape(experts, 1, hidden).astype(jnp.float32)
    rows = _padded_rows(num_rows)
    num_chunks = pl.cdiv(num_rows, _CHUNK_ROWS)
    capacity = pltpu.get_tpu_info().vmem_capacity_bytes
    weight_bytes = experts * (hidden * two_inter + inter * hidden)
    return pl.pallas_call(
        functools.partial(
            _kernel,
            num_experts=experts,
            num_rows=num_rows,
            hidden=hidden,
            inter=inter,
            ring=ring,
            pipeline=pipeline,
        ),
        out_shape=jax.ShapeDtypeStruct((num_rows, hidden), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 5,
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((rows, hidden), x.dtype),
                pltpu.VMEM((rows, hidden), x.dtype),
                pltpu.VMEM((rows if pipeline else _ROW_TILE, inter), x.dtype),
                pltpu.VMEM((ring, hidden, two_inter), w13.dtype),
                pltpu.VMEM((ring, 1, two_inter), jnp.float32),
                pltpu.VMEM((ring, inter, hidden), w2.dtype),
                pltpu.VMEM((ring, 1, hidden), jnp.float32),
                pltpu.SMEM((experts,), jnp.int32),
                pltpu.SMEM((experts + 1,), jnp.int32),
                pltpu.SemaphoreType.DMA((ring, 4)),
                pltpu.SemaphoreType.DMA((num_chunks,)),
                pltpu.SemaphoreType.DMA((num_chunks,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=int(capacity * 0.9),
        ),
        cost_estimate=pl.CostEstimate(
            flops=2 * num_rows * hidden * 3 * inter,
            bytes_accessed=weight_bytes + 2 * num_rows * hidden * x.dtype.itemsize,
            transcendentals=num_rows * inter,
        ),
        name=(
            f"fused_expert_moe-e_{experts}-m_{num_rows}-h_{hidden}-i_{inter}-r_{ring}"
            + ("-pp" if pipeline else "")
        ),
    )(group_sizes, x, w13, s13, w2, s2)
