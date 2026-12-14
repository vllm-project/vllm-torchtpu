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


# Rows per block of the folded kernel's token gather.
_GATHER_ROWS = 128
# Rows per chunk of the folded kernel's combine contraction.
_COMBINE_ROWS = 256
# Output columns per pass of the folded kernel's combine.
_COMBINE_COLS = 1024
# Tokens per block of the folded kernel's token quantization.
_QUANT_TOKENS = 64
# Weight slots when two experts share a loop step: the two being computed,
# the two whose down matmul runs, and four in flight.
_PAIR_RING = 8


def folded_vmem_bytes(
    num_tokens: int,
    num_rows: int,
    hidden: int,
    inter: int,
    num_experts: int,
    ring: int = _DEFAULT_RING,
):
    """VMEM the folded call declares for `num_tokens` tokens and their rows."""
    rows = _padded_rows(num_rows)
    blocks = hidden // _QUANT_BLOCK
    chunks = pl.cdiv(num_rows, _COMBINE_ROWS)
    resident = (
        # Gathered rows and expert outputs in bf16, the gathered row scales
        # (one 128-lane plane a block) and the pipelined gate/up result.
        2 * rows * hidden * 2
        + blocks * rows * 128 * 2
        + rows * max(inter, 128) * 2
        # Row token ids one a sublane; token ids and weights by chunk.
        + rows * 128 * 4
        + 2 * pl.cdiv(chunks, 8) * 8 * _COMBINE_ROWS * 4
        # Tokens in and quantized, their scale planes, the f32 sum and the
        # bf16 output.
        + 2 * num_tokens * hidden * 2
        + blocks * num_tokens * 128 * 2
        + num_tokens * hidden * (4 + 2)
        # Gate/up scales of every expert.
        + num_experts * max(2 * inter, 128) * 4
    )
    slot = hidden * 2 * inter + inter * hidden + 8 * hidden * 4
    return resident + ring * slot


def folded_fits(
    num_tokens: int,
    num_rows: int,
    hidden: int,
    inter: int,
    num_experts: int,
    ring: int = _DEFAULT_RING,
) -> bool:
    """Whether the folded call's VMEM fits the chip."""
    capacity = pltpu.get_tpu_info().vmem_capacity_bytes
    need = folded_vmem_bytes(num_tokens, num_rows, hidden, inter, num_experts, ring)
    return need <= _VMEM_SHARE * capacity


def _folded_kernel(
    # Scalar prefetch
    sizes_ref,  # int32[E] rows per expert
    # In
    tokens_ref,  # [T, H] bf16 token rows (VMEM)
    row_tok_ref,  # int32[R, 1] token of each sorted row, -1 past M (VMEM)
    chunk_tok_ref,  # int32[C, 256] the same by combine chunk (VMEM)
    chunk_w_ref,  # f32[C, 256] routing weight of each sorted row, 0 past M (VMEM)
    w13_hbm,  # [E, H, 2I] fp8
    s13_hbm,  # [E, 2I] f32
    w2_hbm,  # [E, I, H] fp8
    s2_hbm,  # [E, 1, H] f32
    # Out
    out_ref,  # [T, H] bf16 (VMEM)
    # Scratch
    xq_ref,  # [T, H] bf16, tokens quantized (FP8 values)
    xst_ref,  # [B, T, 128] bf16, their block scales
    x_vmem,  # [R, H] bf16, quantized rows in sorted order
    xs_vmem,  # [B, R, 128] bf16, their block scales
    y_vmem,  # [R, H] bf16, expert outputs in sorted order
    h_vmem,  # [R, I] bf16, used when pipelined
    acc_ref,  # [T, H] f32, routing-weighted sum
    s13_vmem,  # [E, 2I] f32
    w13_ring,  # [D, H, 2I] fp8
    w2_ring,  # [D, I, H] fp8
    s2_ring,  # [D, 1, H] f32
    ids_ref,  # SMEM int32[E] touched experts in order
    starts_ref,  # SMEM int32[E + 1] their first rows, then the total
    w_sem,  # DMA [D, 3]
    s13_sem,  # DMA [1]
    *,
    num_experts: int,
    num_tokens: int,
    num_rows: int,
    hidden: int,
    inter: int,
    ring: int,
    pipeline: bool,
    pairs: bool,
):
    padded = x_vmem.shape[0]
    # Experts whose weights are in flight ahead of the ones being computed.
    # A pipelined step still reads the previous expert's w2 slot; a step of
    # pairs reads the previous pair's.
    ahead = ring - 4 if pairs else ring - 2 if pipeline else ring - 1

    s13_copy = pltpu.make_async_copy(s13_hbm, s13_vmem, s13_sem.at[0])
    s13_copy.start()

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
            pltpu.make_async_copy(w2_hbm.at[e], w2_ring.at[slot], w_sem.at[slot, 1]),
            pltpu.make_async_copy(s2_hbm.at[e], s2_ring.at[slot], w_sem.at[slot, 2]),
        )

    for initial in range(ahead):

        @pl.when(initial < count)
        def _(initial=initial):
            for copy in weight_copies(jnp.int32(initial)):
                copy.start()

    # Each token quantized once, as gmm_v2 quantizes each of its rows;
    # non-finite values are zeroed first, as the matmul combine does.
    finite_max = float(jnp.finfo(jnp.bfloat16).max)
    quant_tokens = min(num_tokens, _QUANT_TOKENS)

    def quantize_tokens(i, _):
        t0 = pl.multiple_of(i * quant_tokens, quant_tokens)
        for k in range(0, hidden, _QUANT_BLOCK):
            block = tokens_ref[pl.ds(t0, quant_tokens), k : k + _QUANT_BLOCK]
            block = jnp.where(jnp.abs(block) <= finite_max, block, 0)
            q, scale = _quantize_block(block)
            xq_ref[pl.ds(t0, quant_tokens), k : k + _QUANT_BLOCK] = q.astype(
                jnp.bfloat16
            )
            xst_ref[k // _QUANT_BLOCK, pl.ds(t0, quant_tokens), :] = jnp.broadcast_to(
                scale, (quant_tokens, 128)
            )

    lax.fori_loop(0, num_tokens // quant_tokens, quantize_tokens, None)

    # Sorted rows gathered by token with a one-hot matmul: one nonzero bf16
    # product per output, so the rows and scales are copied exactly. Rows past
    # M carry token -1 and come out zero.
    def gather(r0, rows):
        tok = row_tok_ref[pl.ds(r0, rows), :]
        onehot = (tok == lax.broadcasted_iota(jnp.int32, (rows, num_tokens), 1)).astype(
            jnp.bfloat16
        )
        for k in range(0, hidden, _QUANT_BLOCK):
            xk = jnp.dot(
                onehot,
                xq_ref[:, k : k + _QUANT_BLOCK],
                preferred_element_type=jnp.float32,
            )
            x_vmem[pl.ds(r0, rows), k : k + _QUANT_BLOCK] = xk.astype(jnp.bfloat16)
            sk = jnp.dot(
                onehot, xst_ref[k // _QUANT_BLOCK], preferred_element_type=jnp.float32
            )
            xs_vmem[k // _QUANT_BLOCK, pl.ds(r0, rows), :] = sk.astype(jnp.bfloat16)

    full_blocks, tail_rows = divmod(padded, _GATHER_ROWS)

    def gather_block(i, _):
        gather(pl.multiple_of(i * _GATHER_ROWS, _GATHER_ROWS), _GATHER_ROWS)

    lax.fori_loop(0, full_blocks, gather_block, None)
    if tail_rows:
        gather(full_blocks * _GATHER_ROWS, tail_rows)

    s13_copy.wait()

    def window(step):
        start, end = starts_ref[step], starts_ref[step + 1]
        w0 = (start // _ROW_TILE) * _ROW_TILE
        return start, end, w0, pl.cdiv(end - w0, _ROW_TILE)

    def gate_up(r0, rows, step):
        """SiLU(gate) * up of `rows` rows from r0 for expert `step`, in bf16."""
        slot = step % ring
        acc = jnp.zeros((rows, 2 * inter), jnp.float32)
        for k in range(0, hidden, _QUANT_BLOCK):
            q = x_vmem[pl.ds(r0, rows), k : k + _QUANT_BLOCK].astype(jnp.float8_e4m3fn)
            part = jnp.dot(
                q,
                w13_ring[slot, k : k + _QUANT_BLOCK, :],
                preferred_element_type=jnp.float32,
            )
            scale = xs_vmem[k // _QUANT_BLOCK, pl.ds(r0, rows), :]
            acc += part * scale.astype(jnp.float32)
        acc *= s13_vmem[pl.ds(ids_ref[step], 1), :]
        return (jax.nn.silu(acc[:, :inter]) * acc[:, inter:]).astype(jnp.bfloat16)

    def rows_of(r0, rows, start, end):
        row = r0 + lax.broadcasted_iota(jnp.int32, (rows, 1), 0)
        return jnp.logical_and(row >= start, row < end)

    def down(h, r0, rows, start, end, step):
        """h @ w2 of `rows` rows from r0 into y; keeps rows outside [start, end)."""
        slot = step % ring
        mine = rows_of(r0, rows, start, end)
        for n in range(0, hidden, _DOWN_COLS):
            # bf16 rows against the FP8 weights as they are: the MXU takes the
            # mixed pair, and each product equals the bf16 one gmm_v2 forms.
            w2 = w2_ring[slot, :, n : n + _DOWN_COLS]
            y = jnp.dot(h, w2, preferred_element_type=jnp.float32)
            y = (y * s2_ring[slot, :, n : n + _DOWN_COLS]).astype(jnp.bfloat16)
            old = y_vmem[pl.ds(r0, rows), n : n + _DOWN_COLS]
            y_vmem[pl.ds(r0, rows), n : n + _DOWN_COLS] = jnp.where(mine, y, old)

    def rows_block(r0, rows, start, end, step):
        r0 = pl.multiple_of(r0, _ROW_TILE)
        down(gate_up(r0, rows, step), r0, rows, start, end, step)

    def gate_up_block(r0, rows, start, end, step):
        r0 = pl.multiple_of(r0, _ROW_TILE)
        h = gate_up(r0, rows, step)
        old = h_vmem[pl.ds(r0, rows), :]
        h_vmem[pl.ds(r0, rows), :] = jnp.where(rows_of(r0, rows, start, end), h, old)

    def down_block(r0, rows, start, end, step):
        r0 = pl.multiple_of(r0, _ROW_TILE)
        down(h_vmem[pl.ds(r0, rows), :], r0, rows, start, end, step)

    def over_window(fn, step, when):
        """fn on expert `step`'s window: one 16-row block, else 32-row blocks."""
        start, end, w0, tiles = window(step)

        @pl.when(jnp.logical_and(when, tiles == 1))
        def _():
            fn(w0, _ROW_TILE, start, end, step)

        @pl.when(jnp.logical_and(when, tiles > 1))
        def _():
            def block(b, _):
                fn(w0 + b * 2 * _ROW_TILE, 2 * _ROW_TILE, start, end, step)

            lax.fori_loop(0, pl.cdiv(tiles, 2), block, None)

    def next_weights(step):
        for copy in weight_copies(step):
            copy.wait()

        @pl.when(step + ahead < count)
        def _():
            for copy in weight_copies(step + ahead):
                copy.start()

    def expert_step(step, _):
        next_weights(step)
        over_window(rows_block, step, True)

    def pipelined_step(step, _):
        """Expert step's gate/up and expert step - 1's down matmul, one block."""
        prev = jnp.maximum(step - 1, 0)
        has_up, has_down = step < count, step > 0
        up = jnp.minimum(step, count - 1)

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
            # The previous expert's h is read before this expert's rows of a
            # tile they may share are written; the masks keep both.
            # The down matmul goes first, as in the unfolded kernel: issued
            # the other way the block schedules 24 bundles longer.
            down(
                h_vmem[pl.ds(r0_p, _ROW_TILE), :],
                r0_p,
                _ROW_TILE,
                start_p,
                end_p,
                prev,
            )
            h = gate_up(r0, _ROW_TILE, up)
            old = h_vmem[pl.ds(r0, _ROW_TILE), :]
            h_vmem[pl.ds(r0, _ROW_TILE), :] = jnp.where(
                rows_of(r0, _ROW_TILE, start, end), h, old
            )

        rest = jnp.logical_not(both)
        over_window(down_block, prev, jnp.logical_and(rest, has_down))
        over_window(gate_up_block, up, jnp.logical_and(rest, has_up))

    def pair_step(p, _):
        """Gate/up of experts 2p and 2p + 1, down of 2p - 2 and 2p - 1.

        The four matmul groups are independent, so with every window one
        tile they share one block and the result pops of one group overlap
        the weight pushes of the next.
        """
        a, b = 2 * p, 2 * p + 1
        pa, pb = 2 * p - 2, 2 * p - 1
        has = [jnp.logical_and(e >= 0, e < count) for e in (a, b, pa, pb)]
        steps = [jnp.clip(e, 0, jnp.maximum(count - 1, 0)) for e in (a, b, pa, pb)]
        for e, ok in ((a, has[0]), (b, has[1])):

            @pl.when(ok)
            def _(e=e):
                next_weights(e)

        wins = [window(e) for e in steps]
        single = functools.reduce(
            jnp.logical_and,
            [jnp.logical_and(ok, w[3] == 1) for ok, w in zip(has, wins)],
        )

        @pl.when(single)
        def _():
            r0 = [pl.multiple_of(w[2], _ROW_TILE) for w in wins]
            # Both previous experts' h are read before this pair's rows of a
            # tile they may share are written, and same-tile writes keep each
            # other's rows through the masks.
            hp = [h_vmem[pl.ds(r0[i], _ROW_TILE), :] for i in (2, 3)]
            for i, h in zip((2, 3), hp):
                down(h, r0[i], _ROW_TILE, wins[i][0], wins[i][1], steps[i])
            hs = [gate_up(r0[i], _ROW_TILE, steps[i]) for i in (0, 1)]
            for i, h in zip((0, 1), hs):
                old = h_vmem[pl.ds(r0[i], _ROW_TILE), :]
                h_vmem[pl.ds(r0[i], _ROW_TILE), :] = jnp.where(
                    rows_of(r0[i], _ROW_TILE, wins[i][0], wins[i][1]), h, old
                )

        rest = jnp.logical_not(single)
        for i in (2, 3):
            over_window(down_block, steps[i], jnp.logical_and(rest, has[i]))
        for i in (0, 1):
            over_window(gate_up_block, steps[i], jnp.logical_and(rest, has[i]))

    if pairs:
        steps, body = jnp.where(count > 0, (count + 1) // 2 + 1, 0), pair_step
    elif pipeline:
        steps, body = jnp.where(count > 0, count + 1, 0), pipelined_step
    else:
        steps, body = count, expert_step
    lax.fori_loop(0, steps, body, None)

    # Rows no expert computes (skipped padded tokens sort last) read as zero,
    # so the combine's zero weights there meet finite values.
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

    # out[t] = sum_m weight[m] * y[m] over the rows m of token t: one bf16
    # contraction per chunk of rows, summed in f32.
    def combine(c, rows, first, last):
        r0 = c * _COMBINE_ROWS
        if not isinstance(c, int):
            r0 = pl.multiple_of(r0, _COMBINE_ROWS)
        tok = chunk_tok_ref[pl.ds(c, 1), pl.ds(0, rows)]
        wts = chunk_w_ref[pl.ds(c, 1), pl.ds(0, rows)]
        token = lax.broadcasted_iota(jnp.int32, (num_tokens, rows), 0)
        weights = jnp.where(token == tok, wts, 0).astype(jnp.bfloat16)
        for n in range(0, hidden, _COMBINE_COLS):
            part = jnp.dot(
                weights,
                y_vmem[pl.ds(r0, rows), n : n + _COMBINE_COLS],
                preferred_element_type=jnp.float32,
            )
            if not first:
                part += acc_ref[:, n : n + _COMBINE_COLS]
            if last:
                out_ref[:, n : n + _COMBINE_COLS] = part.astype(out_ref.dtype)
            else:
                acc_ref[:, n : n + _COMBINE_COLS] = part

    chunks = pl.cdiv(num_rows, _COMBINE_ROWS)
    last_rows = num_rows - (chunks - 1) * _COMBINE_ROWS
    if chunks == 1:
        combine(0, last_rows, True, True)
    else:
        combine(0, _COMBINE_ROWS, True, False)

        def combine_chunk(c, _):
            combine(c, _COMBINE_ROWS, False, False)

        lax.fori_loop(1, chunks - 1, combine_chunk, None)
        combine(chunks - 1, last_rows, False, True)


def folded_applies(tokens, w13, w2, weights, *, pairs: bool = False) -> bool:
    """Whether fused_expert_moe_folded covers these tokens (shapes, VMEM)."""
    num_tokens, hidden = tokens.shape
    if num_tokens % _ROW_TILE or weights.dtype != jnp.bfloat16:
        return False
    if num_tokens > _QUANT_TOKENS and num_tokens % _QUANT_TOKENS:
        return False
    num_rows = weights.size
    experts, inter = w2.shape[0], w2.shape[1]
    ring = _PAIR_RING if pairs else _DEFAULT_RING
    return folded_fits(num_tokens, num_rows, hidden, inter, experts, ring)


@functools.partial(jax.jit, static_argnames=("ring", "pipeline", "pairs"))
def fused_expert_moe_folded(
    tokens: jax.Array,  # [T, H] bf16
    token_sorted: jax.Array,  # int32[M] token of each row sorted by expert
    weights_sorted: jax.Array,  # [M] bf16 its routing weight, 0 for skipped rows
    w13: jax.Array,  # [E, H, 2I] fp8, gate | up in one lane tile
    s13: jax.Array,  # [E, 1, 1, 2I] or [E, 1, 2I] f32
    w2: jax.Array,  # [E, I, H] fp8
    s2: jax.Array,  # [E, 1, 1, H] or [E, 1, H] f32
    group_sizes: jax.Array,  # int32[E]
    *,
    ring: int | None = None,
    pipeline: bool = False,
    pairs: bool = False,
) -> jax.Array:
    """Routed experts and their routing-weighted sum per token, [T, H] bf16.

    The rows of fused_expert_moe come from the tokens by `token_sorted`
    inside the call, and the output is the matmul combine's
    sum_m weights_sorted[m] * y[m] over each token's rows, so neither the
    sorted rows nor the per-row outputs go to HBM. Rows past
    sum(group_sizes) (skipped padded tokens) contribute nothing. `pairs`
    runs two experts' gate/up and the previous two experts' down matmuls in
    one loop step. Callers check `supports` and `folded_applies` first.
    """
    if ring is None:
        ring = _PAIR_RING if pairs else _DEFAULT_RING
    if ring < (5 if pairs else 3 if pipeline else 2):
        raise ValueError(f"ring={ring}: at least 5 slots in pairs, 3 pipelined, 2 else")
    num_tokens, hidden = tokens.shape
    num_rows = token_sorted.shape[0]
    experts, _, two_inter = w13.shape
    inter = two_inter // 2
    blocks = hidden // _QUANT_BLOCK
    rows = _padded_rows(num_rows)
    chunks = pl.cdiv(num_rows, _COMBINE_ROWS)
    token_sorted = token_sorted.astype(jnp.int32)
    row_tok = jnp.pad(token_sorted, (0, rows - num_rows), constant_values=-1)
    chunk_pad = chunks * _COMBINE_ROWS - num_rows
    chunk_tok = jnp.pad(token_sorted, (0, chunk_pad), constant_values=-1)
    chunk_w = jnp.pad(weights_sorted.astype(jnp.float32), (0, chunk_pad))
    s13 = s13.reshape(experts, two_inter).astype(jnp.float32)
    s2 = s2.reshape(experts, 1, hidden).astype(jnp.float32)
    capacity = pltpu.get_tpu_info().vmem_capacity_bytes
    weight_bytes = experts * (hidden * two_inter + inter * hidden)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        functools.partial(
            _folded_kernel,
            num_experts=experts,
            num_tokens=num_tokens,
            num_rows=num_rows,
            hidden=hidden,
            inter=inter,
            ring=ring,
            pipeline=pipeline or pairs,
            pairs=pairs,
        ),
        out_shape=jax.ShapeDtypeStruct((num_tokens, hidden), tokens.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem, vmem, vmem, vmem, hbm, hbm, hbm, hbm],
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM((num_tokens, hidden), jnp.bfloat16),
                pltpu.VMEM((blocks, num_tokens, 128), jnp.bfloat16),
                pltpu.VMEM((rows, hidden), jnp.bfloat16),
                pltpu.VMEM((blocks, rows, 128), jnp.bfloat16),
                pltpu.VMEM((rows, hidden), jnp.bfloat16),
                pltpu.VMEM(
                    (rows if pipeline or pairs else _ROW_TILE, inter), jnp.bfloat16
                ),
                pltpu.VMEM((num_tokens, hidden), jnp.float32),
                pltpu.VMEM((experts, two_inter), jnp.float32),
                pltpu.VMEM((ring, hidden, two_inter), w13.dtype),
                pltpu.VMEM((ring, inter, hidden), w2.dtype),
                pltpu.VMEM((ring, 1, hidden), jnp.float32),
                pltpu.SMEM((experts,), jnp.int32),
                pltpu.SMEM((experts + 1,), jnp.int32),
                pltpu.SemaphoreType.DMA((ring, 3)),
                pltpu.SemaphoreType.DMA((1,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=int(capacity * 0.9),
        ),
        cost_estimate=pl.CostEstimate(
            flops=2 * num_rows * hidden * (3 * inter + 2 * num_tokens),
            bytes_accessed=weight_bytes + 4 * num_tokens * hidden,
            transcendentals=num_rows * inter,
        ),
        name=(
            f"fused_expert_moe_folded-e_{experts}-t_{num_tokens}-m_{num_rows}"
            f"-h_{hidden}-i_{inter}-r_{ring}"
            + ("-pairs" if pairs else "-pp" if pipeline else "")
        ),
    )(
        group_sizes,
        tokens,
        row_tok.reshape(rows, 1),
        chunk_tok.reshape(chunks, _COMBINE_ROWS),
        chunk_w.reshape(chunks, _COMBINE_ROWS),
        w13,
        s13,
        w2,
        s2,
    )
