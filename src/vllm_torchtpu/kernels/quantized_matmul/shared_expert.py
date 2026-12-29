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

"""Per-channel FP8 SwiGLU MLP (gate/up, clamped SiLU-and-mul, down) as one kernel.

Computes what the XLA path computes op for op: ``xla_quantized_matmul`` for
both projections (full-row FP32 activation quantization, f32 accumulation,
row scale then column scale, bf16 output) and ``SiluAndMulWithClamp`` as torch
lowers it (bf16 clamps, f32 ``1 / (1 + exp(-x))`` rounded to bf16, bf16
products). Both weights stream through VMEM in column windows; the
intermediate never leaves VMEM.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives.util import chip_mate
from vllm_torchtpu.kernels.quantized_matmul.row_quantized import (
    FP8_MAX as _FP8_MAX,
)
from vllm_torchtpu.kernels.quantized_matmul.row_quantized import (
    row_quantized_matmul,
)
from vllm_torchtpu.kernels.quantized_matmul.row_quantized import (
    row_scale as _row_scale,
)
from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import (
    SHARED_EXPERT_TUNING,
    get_tpu_version,
)


def is_supported(
    x: jax.Array,
    w13: jax.Array,
    s13: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
) -> bool:
    """Whether concrete lowering inputs match a measured specialization."""
    if x.ndim != 2 or w13.ndim != 2 or w2.ndim != 2:
        return False
    t, k = x.shape
    inter = w2.shape[0]
    return (
        w13.shape == (k, 2 * inter)
        and w2.shape[1] == k
        and s13.shape == (2 * inter,)
        and s2.shape == (k,)
        and x.dtype == jnp.bfloat16
        and w13.dtype == jnp.float8_e4m3fn
        and w2.dtype == jnp.float8_e4m3fn
        and s13.dtype == jnp.float32
        and s2.dtype == jnp.float32
        and (get_tpu_version(), t, k, inter) in SHARED_EXPERT_TUNING
    )


def _quantize_rows(x, q, scale, *, rows):
    def block(start, size):
        a = x[pl.ds(start, size), :].astype(jnp.float32)
        s = _row_scale(jnp.max(jnp.abs(a), axis=1, keepdims=True))
        q[pl.ds(start, size), :] = jnp.clip(a / s, -_FP8_MAX, _FP8_MAX).astype(q.dtype)
        scale[pl.ds(start, size), :] = s

    @pl.loop(0, x.shape[0] // rows, unroll=False)
    def body(i):
        block(i * rows, rows)

    if x.shape[0] % rows:
        block(x.shape[0] // rows * rows, x.shape[0] % rows)


def silu_and_mul_with_clamp(gate, up, limit):
    """vLLM's SiluAndMulWithClamp (alpha 1, beta 0) in torch's lowered op order."""
    gate = jnp.minimum(gate, jnp.asarray(limit, gate.dtype))
    up = jnp.clip(up, jnp.asarray(-limit, up.dtype), jnp.asarray(limit, up.dtype))
    sig = 1.0 / (jnp.exp(-gate.astype(jnp.float32)) + 1.0)
    return (gate * sig.astype(gate.dtype)) * up


def _kernel(
    x,
    w13,
    s13,
    w2,
    s2,
    out,
    xb,
    q,
    xs,
    h,
    hmax,
    hq,
    hs,
    gb,
    ub,
    s13b,
    w2b,
    s2b,
    ob,
    zb,
    zd,
    xsem,
    ssem,
    gsem,
    usem,
    w2sem,
    osem,
    *,
    width,
    down_width,
    depth,
    split,
    quant_rows,
    limit,
):
    inter = w2.shape[0]
    n_up = inter // width
    n_down = w2.shape[1] // down_width
    n_stream = n_up + n_down

    # One weight stream, gate/up windows then down windows, `depth` deep; each
    # window moves as `split` row-chunk DMAs so more descriptors are in flight.
    def chunks(src, dst, sem):
        rows = src.shape[0] // split
        return tuple(
            pltpu.make_async_copy(
                src.at[pl.ds(c * rows, rows)], dst.at[pl.ds(c * rows, rows)], sem
            )
            for c in range(split)
        )

    def stream(i):
        if i < n_up:
            slot = i % depth
            return chunks(
                w13.at[:, pl.ds(i * width, width)], gb.at[slot], gsem.at[slot]
            ) + chunks(
                w13.at[:, pl.ds(inter + i * width, width)], ub.at[slot], usem.at[slot]
            )
        j = i - n_up
        slot = j % depth
        return chunks(
            w2.at[:, pl.ds(j * down_width, down_width)], w2b.at[slot], w2sem.at[slot]
        )

    def start(i):
        if i < n_stream:
            for c in stream(i):
                c.start()

    def wait(i):
        for c in stream(i):
            c.wait()

    def output(j):
        return pltpu.make_async_copy(
            ob.at[j % 2], out.at[:, pl.ds(j * down_width, down_width)], osem.at[j % 2]
        )

    scales = (
        pltpu.make_async_copy(s13, s13b, ssem.at[0]),
        pltpu.make_async_copy(s2, s2b, ssem.at[1]),
    )
    with jax.named_scope("se_input_issue"):
        pltpu.make_async_copy(x, xb, xsem).start()
        for i in range(depth):
            start(i)
        for c in scales:
            c.start()
    with jax.named_scope("se_input_wait"):
        pltpu.make_async_copy(x, xb, xsem).wait()
    with jax.named_scope("se_quant_x"):
        _quantize_rows(xb, q, xs, rows=quant_rows)
    for c in scales:
        c.wait()

    def dot(a, b):
        return jax.lax.dot_general(
            a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

    # Software-pipelined: window i + 1's matmuls are issued before window i's
    # epilogue, in one basic block, so the scheduler overlaps MXU and VPU work.
    # The raw f32 products park in VMEM between the two (exact).
    def gate_up_dots(i):
        wait(i)
        zb[i % 2, 0] = dot(q[...], gb[i % depth])
        zb[i % 2, 1] = dot(q[...], ub[i % depth])
        start(i + depth)

    def gate_up_epilogue(i):
        zs = [
            ((zb[i % 2, c] * xs[...]) * s13b[pl.ds(col, width)][None, :]).astype(
                x.dtype
            )
            for c, col in enumerate((i * width, inter + i * width))
        ]
        a = silu_and_mul_with_clamp(zs[0], zs[1], limit)
        h[:, pl.ds(i * width, width)] = a
        m = jnp.max(jnp.abs(a.astype(jnp.float32)), axis=1, keepdims=True)
        hmax[...] = m if i == 0 else jnp.maximum(hmax[...], m)

    def down_dot(j):
        wait(n_up + j)
        zd[j % 2] = dot(hq[...], w2b[j % depth])
        start(n_up + j + depth)

    def down_epilogue(j):
        if j >= 2:
            output(j - 2).wait()
        z = (zd[j % 2] * hs[...]) * s2b[pl.ds(j * down_width, down_width)][None, :]
        ob[j % 2] = z.astype(out.dtype)
        output(j).start()

    with jax.named_scope("se_gate_up"):
        gate_up_dots(0)
        for i in range(n_up):
            if i + 1 < n_up:
                gate_up_dots(i + 1)
            gate_up_epilogue(i)

    with jax.named_scope("se_quant_h"):
        s = _row_scale(hmax[...])
        hs[...] = s
        hq[...] = jnp.clip(h[...].astype(jnp.float32) / s, -_FP8_MAX, _FP8_MAX).astype(
            hq.dtype
        )

    with jax.named_scope("se_down"):
        down_dot(0)
        for j in range(n_down):
            if j + 1 < n_down:
                down_dot(j + 1)
            down_epilogue(j)

    with jax.named_scope("se_drain"):
        for j in range(max(n_down - 2, 0), n_down):
            output(j).wait()


def fused_shared_expert(
    x: jax.Array,
    w13: jax.Array,
    s13: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    *,
    limit: float,
    tuning: tuple[int, int, int, int, int, int] | None = None,
) -> jax.Array:
    """``down(silu_and_mul_with_clamp(gate_up(x)))`` for per-channel FP8 weights.

    `w13` is the merged gate/up weight `[k, 2 * inter]` (gate columns first),
    `w2` the down weight `[inter, k]`, both (k, n) with per-output-channel f32
    scales. `tuning` = (width, down_width, depth, split, quant_rows,
    vmem_bytes) overrides the table (for measurement only).
    """
    if not is_supported(x, w13, s13, w2, s2):
        raise ValueError("Fused shared expert requires qualified v7 decode inputs")
    t, k = x.shape
    inter = w2.shape[0]
    if tuning is None:
        tuning = SHARED_EXPERT_TUNING[(get_tpu_version(), t, k, inter)]
    width, down_width, depth, split, quant_rows, vmem_budget = tuning
    if inter % width or k % down_width or inter % split or k % split:
        raise ValueError(f"{tuning=} does not tile {inter=} / {k=}")
    # The activations are read with one DMA into VMEM, which works from
    # either memory, so they are taken wherever XLA left them: forcing them
    # to HBM cost a 2.9 MB copy before every call at DP16 C768 (~2.1 us).
    w13, s13, w2, s2 = (
        pltpu.with_memory_space_constraint(a, pltpu.HBM) for a in (w13, s13, w2, s2)
    )
    return pl.pallas_call(
        functools.partial(
            _kernel,
            width=width,
            down_width=down_width,
            depth=depth,
            split=split,
            quant_rows=quant_rows,
            limit=limit,
        ),
        out_shape=jax.ShapeDtypeStruct((t, k), x.dtype),
        in_specs=(pl.BlockSpec(memory_space=pl.ANY),)
        + (pl.BlockSpec(memory_space=pltpu.HBM),) * 4,
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=(
            pltpu.VMEM((t, k), x.dtype),  # xb
            pltpu.VMEM((t, k), w13.dtype),  # q
            pltpu.VMEM((t, 1), jnp.float32),  # xs
            pltpu.VMEM((t, inter), x.dtype),  # h
            pltpu.VMEM((t, 1), jnp.float32),  # hmax
            pltpu.VMEM((t, inter), w2.dtype),  # hq
            pltpu.VMEM((t, 1), jnp.float32),  # hs
            pltpu.VMEM((depth, k, width), w13.dtype),  # gb
            pltpu.VMEM((depth, k, width), w13.dtype),  # ub
            pltpu.VMEM((2 * inter,), jnp.float32),  # s13b
            pltpu.VMEM((depth, inter, down_width), w2.dtype),  # w2b
            pltpu.VMEM((k,), jnp.float32),  # s2b
            pltpu.VMEM((2, t, down_width), x.dtype),  # ob
            pltpu.VMEM((2, 2, t, width), jnp.float32),  # zb
            pltpu.VMEM((2, t, down_width), jnp.float32),  # zd
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((depth,)),
            pltpu.SemaphoreType.DMA((depth,)),
            pltpu.SemaphoreType.DMA((depth,)),
            pltpu.SemaphoreType.DMA((2,)),
        ),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem_budget),
        # Without a cost the scheduler treats the call as free and placed it
        # after the routed expert kernel (DP16 C768, ledger ag5xm86g-53),
        # where nothing overlaps it, instead of under the SparseCore pre-push
        # the XLA gate/up matmul it replaces used to cover.
        cost_estimate=pl.CostEstimate(
            flops=2 * t * (k * 2 * inter + inter * k),
            transcendentals=t * inter,
            bytes_accessed=(
                w13.size * w13.dtype.itemsize
                + w2.size * w2.dtype.itemsize
                + 2 * t * k * x.dtype.itemsize
                + 4 * (s13.size + s2.size)
            ),
        ),
        name="fused_shared_expert_fp8",
    )(x, w13, s13, w2, s2)


# Chip-pair split: in a decode step the two TensorCores of a chip run
# fused_shared_expert_pair together, each on its own rows, and each streams
# about half of the weights.
PAIR_MAX_ROWS = 32
_PAIR_ROW_TILE = 16  # rows of one BF16 (16, 128) tile: a core's row slot
# Barrier semaphore id; distinct from the MoE kernels' (0-2), the paired
# output projection's (3) and the paired Q-B projection's (4).
PAIR_COLLECTIVE_ID = 5
# Weights stream on their own DMA priority, so the row, intermediate and
# output copies the mate waits on never queue behind them.
PAIR_WEIGHT_PRIORITY = 1
# Weight windows in flight. v7, 8 cores, chained calls, us per call at 16 |
# 32 rows: 2 windows 14.66 | 15.60, 3 11.83 | 12.75, 4 11.73 | 12.20; all
# 7 at entry was slower again (12.77 | 13.27, an earlier exchange order):
# deeper queues delay the exchange copies.
PAIR_DEPTH = 4


def is_pair_supported(
    x: jax.Array,
    w13: jax.Array,
    s13: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
) -> bool:
    """Whether ``fused_shared_expert_pair`` takes these per-core inputs: the
    decode row counts ``fused_shared_expert`` takes. (Other counts run XLA's
    unfused ops, whose bits the kernels do not reproduce.)"""
    return (
        is_supported(x, w13, s13, w2, s2)
        and x.shape[0] <= PAIR_MAX_ROWS
        and x.shape[0] % _PAIR_ROW_TILE == 0
    )


def pair_windows(n_up: int, n_down: int):
    """Each half's [first, last) gate/up windows and down windows. Half 0
    takes the larger share of the gate/up windows and half 1 of the down
    windows, so each core streams about half of the weights, in the
    single-core kernel's window shapes."""
    up, down = (n_up + 1) // 2, n_down // 2
    return ((0, up), (0, down)), ((up, n_up), (down, n_down))


def _pair_half(
    half,
    mate,
    x,  # [S, k] bf16, either memory: this core's rows
    w13,
    s13,
    w2,
    s2,
    out,  # HBM [S, k] bf16: this core's rows
    # VMEM scratch. Rows are both cores' slots of S (2S), half h's at h * S.
    xb,  # [S, k] bf16
    q_own,  # [S, k] fp8: this core's quantized rows
    xs_own,  # [S, 1] f32: their row scales
    q,  # [2S, k] fp8
    xs,  # [2S, 1] f32
    h,  # [inter / width, 2S, width] bf16: the intermediate, by gate/up window
    hmax,  # [2, 2S, 1] f32: each half's row max of |h|
    hq,  # [2S, inter] fp8
    hs,  # [2S, 1] f32
    gb,  # [slots, k, width] fp8: gate windows in flight
    ub,  # [slots, k, width] fp8: up windows in flight
    s13b,
    w2b,  # [slots, inter, down_width] fp8: down windows in flight
    s2b,
    ob,  # [down windows, 2S, down_width] bf16
    zb,
    zd,
    xsem,
    ssem,
    gsem,
    usem,
    w2sem,
    rsem,  # DMA [2]: local row copies
    osem,  # DMA [down windows]: output copies to this core's output
    send,  # DMA: every copy to the mate
    row_recv,  # DMA [2]: the mate's rows
    h_recv,  # DMA [2]: the mate's intermediate windows and row max
    out_recv,  # DMA: the mate's copies into this core's output
    *,
    windows,
    width,
    down_width,
    depth,
    split,
    priority,
    quant_rows,
    limit,
):
    """``_kernel``'s arithmetic for both cores' rows, on the gate/up and
    down windows of ``half`` (static: one body per half). ``depth`` windows
    are in flight; a window reuses the slot of the window ``depth`` before
    it of its kind, which has slots for min(depth, its windows)."""
    inter = w2.shape[0]
    span = xb.shape[0]
    (up_lo, up_hi), (down_lo, down_hi) = windows[half]
    (mate_up_lo, mate_up_hi), (mate_down_lo, mate_down_hi) = windows[1 - half]
    n_up, n_down = up_hi - up_lo, down_hi - down_lo
    n_stream = n_up + n_down
    mine, theirs = pl.ds(half * span, span), pl.ds((1 - half) * span, span)
    peer = dict(device_id=(mate,), device_id_type=pl.DeviceIdType.MESH)

    def chunks(src, dst, sem):
        rows = src.shape[0] // split
        return tuple(
            pltpu.make_async_copy(
                src.at[pl.ds(c * rows, rows)], dst.at[pl.ds(c * rows, rows)], sem
            )
            for c in range(split)
        )

    def stream(i):
        if i < n_up:
            col = (up_lo + i) * width
            slot = i % gb.shape[0]
            return chunks(
                w13.at[:, pl.ds(col, width)], gb.at[slot], gsem.at[slot]
            ) + chunks(w13.at[:, pl.ds(inter + col, width)], ub.at[slot], usem.at[slot])
        j = i - n_up
        slot = j % w2b.shape[0]
        return chunks(
            w2.at[:, pl.ds((down_lo + j) * down_width, down_width)],
            w2b.at[slot],
            w2sem.at[slot],
        )

    def start(i):
        if i < n_stream:
            for c in stream(i):
                c.start(priority=priority)

    def wait(i):
        for c in stream(i):
            c.wait()

    def out_cols(j):
        return out.at[:, pl.ds((down_lo + j) * down_width, down_width)]

    def out_copy(j):
        """Down window j's rows of this core, to its output."""
        return pltpu.make_async_copy(ob.at[j, mine], out_cols(j), osem.at[j])

    def out_send(j):
        """Down window j's rows of the mate, to the mate's output."""
        return pltpu.make_async_remote_copy(
            ob.at[j, theirs], out_cols(j), send, out_recv, **peer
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

    def h_send(w):
        """Gate/up window w's intermediate, to the mate (its waits too: every
        window is one size)."""
        return pltpu.make_async_remote_copy(
            h.at[w], h.at[w], send, h_recv.at[0], **peer
        )

    def max_send(owner):
        """Half ``owner``'s row max, to the mate (its wait too)."""
        return pltpu.make_async_remote_copy(
            hmax.at[owner], hmax.at[owner], send, h_recv.at[1], **peer
        )

    scales = (
        pltpu.make_async_copy(s13, s13b, ssem.at[0]),
        pltpu.make_async_copy(s2, s2b, ssem.at[1]),
    )
    x_copy = pltpu.make_async_copy(x, xb, xsem)
    barrier = pltpu.get_barrier_semaphore()
    with jax.named_scope("se_pair_input_issue"):
        # The mate must be inside this call before anything lands in its
        # scratch or output; signal first, wait once the rows are quantized.
        pl.semaphore_signal(barrier, 1, **peer)
        x_copy.start()
        for i in range(depth):
            start(i)
        for c in scales:
            c.start()
    with jax.named_scope("se_pair_quant_x"):
        x_copy.wait()
        _quantize_rows(xb, q_own, xs_own, rows=quant_rows)
    with jax.named_scope("se_pair_rows"):
        for c in row_copies:
            c.start()
        pl.semaphore_wait(barrier, 1)
        for c in row_sends:
            c.start()
        for c in row_copies:
            c.wait()
        for c in row_sends:
            c.wait_recv()  # the mate's rows, same size, same semaphore
        for c in scales:
            c.wait()

    def dot(a, b):
        return jax.lax.dot_general(
            a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

    def gate_up_dots(i):
        wait(i)
        zb[i % 2, 0] = dot(q[...], gb[i % gb.shape[0]])
        zb[i % 2, 1] = dot(q[...], ub[i % gb.shape[0]])
        start(i + depth)

    def gate_up_epilogue(i):
        col = (up_lo + i) * width
        zs = [
            ((zb[i % 2, c] * xs[...]) * s13b[pl.ds(first, width)][None, :]).astype(
                x.dtype
            )
            for c, first in enumerate((col, inter + col))
        ]
        a = silu_and_mul_with_clamp(zs[0], zs[1], limit)
        h[up_lo + i] = a
        # Sent as soon as it exists, so only the last window's copy is left
        # when the mate needs the whole intermediate.
        h_send(up_lo + i).start()
        m = jnp.max(jnp.abs(a.astype(jnp.float32)), axis=1, keepdims=True)
        hmax[half] = m if i == 0 else jnp.maximum(hmax[half], m)

    def down_dot(j):
        wait(n_up + j)
        zd[j % 2] = dot(hq[...], w2b[j % w2b.shape[0]])
        start(n_up + j + depth)

    def down_epilogue(j):
        col = (down_lo + j) * down_width
        z = (zd[j % 2] * hs[...]) * s2b[pl.ds(col, down_width)][None, :]
        ob[j] = z.astype(out.dtype)
        out_copy(j).start()
        out_send(j).start()

    with jax.named_scope("se_pair_gate_up"):
        gate_up_dots(0)
        for i in range(n_up):
            if i + 1 < n_up:
                gate_up_dots(i + 1)
            gate_up_epilogue(i)

    with jax.named_scope("se_pair_exchange"):
        max_send(half).start()
        for w in range(mate_up_lo, mate_up_hi):
            h_send(w).wait_recv()
        max_send(1 - half).wait_recv()

    with jax.named_scope("se_pair_quant_h"):
        # The row max of the whole intermediate, as the single-core kernel's.
        s = _row_scale(jnp.maximum(hmax[0], hmax[1]))
        hs[...] = s
        for w in range(h.shape[0]):
            hq[:, pl.ds(w * width, width)] = jnp.clip(
                h[w].astype(jnp.float32) / s, -_FP8_MAX, _FP8_MAX
            ).astype(hq.dtype)

    with jax.named_scope("se_pair_down"):
        down_dot(0)
        for j in range(n_down):
            if j + 1 < n_down:
                down_dot(j + 1)
            down_epilogue(j)

    with jax.named_scope("se_pair_drain"):
        for j in range(n_down):
            out_copy(j).wait()
            out_send(j).wait_send()
        for c in row_sends:
            c.wait_send()
        for w in range(up_lo, up_hi):
            h_send(w).wait_send()
        max_send(half).wait_send()
        for _ in range(mate_down_lo, mate_down_hi):
            out_send(0).wait_recv()  # the mate's copies, all of one size


def _pair_kernel(rank_ref, *refs, chip_pairs, **config):
    """``rank_ref``: SMEM [1] i32, this core's mesh index (by value). Each
    half's body is static, so its windows and copies are too."""
    mate, half = chip_mate(rank_ref[0], chip_pairs)
    for which in range(2):
        pl.when(half == which)(
            functools.partial(_pair_half, which, mate, *refs, **config)
        )


def fused_shared_expert_pair(
    x: jax.Array,
    w13: jax.Array,
    s13: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    mesh_rank: jax.Array,
    *,
    chip_pairs: tuple[tuple[int, int], ...],
    limit: float,
    tuning: tuple[int, int, int, int, int, int] | None = None,
) -> jax.Array:
    """``fused_shared_expert(x, ...)``, bit for bit, with the work split
    between this core and its chip-mate, which runs the same call on its own
    rows: each runs its half of the gate/up windows (``pair_windows``) for
    both cores' rows, they swap their intermediate columns, and each runs its
    half of the down windows and sends the mate its rows of them. Every dot
    has the single-core kernel's shape, with both cores' rows stacked. Call
    inside ``shard_map`` over the mesh axis ``mesh_rank`` (one i32) indexes;
    ``chip_pairs[r]`` is (mesh index r's chip-mate, r's half), and the two
    cores of a pair hold the same weights. ``tuning`` overrides
    ``fused_shared_expert``'s table entry with PAIR_DEPTH (for measurement
    only: the window widths set the dots' shapes)."""
    if not is_pair_supported(x, w13, s13, w2, s2):
        raise ValueError("Paired shared expert requires qualified decode inputs")
    tokens, k = x.shape
    inter = w2.shape[0]
    rows = 2 * tokens
    if tuning is None:
        entry = SHARED_EXPERT_TUNING[(get_tpu_version(), tokens, k, inter)]
        tuning = entry[:2] + (PAIR_DEPTH,) + entry[3:]
    width, down_width, depth, split, quant_rows, vmem_budget = tuning
    if inter % width or k % down_width or inter % split or k % split:
        raise ValueError(f"{tuning=} does not tile {inter=} / {k=}")
    windows = pair_windows(inter // width, k // down_width)
    up_windows, down_windows = (
        max(last - first for (first, last) in kind) for kind in zip(*windows)
    )
    up_slots, down_slots = min(depth, up_windows), min(depth, down_windows)
    w13, s13, w2, s2 = (
        pltpu.with_memory_space_constraint(a, pltpu.HBM) for a in (w13, s13, w2, s2)
    )
    dma = pltpu.SemaphoreType.DMA
    return pl.pallas_call(
        functools.partial(
            _pair_kernel,
            chip_pairs=chip_pairs,
            windows=windows,
            width=width,
            down_width=down_width,
            depth=depth,
            split=split,
            priority=PAIR_WEIGHT_PRIORITY,
            quant_rows=quant_rows,
            limit=limit,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)]
            + [pl.BlockSpec(memory_space=pltpu.HBM)] * 4,
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=(
                pltpu.VMEM((tokens, k), x.dtype),  # xb
                pltpu.VMEM((tokens, k), w13.dtype),  # q_own
                pltpu.VMEM((tokens, 1), jnp.float32),  # xs_own
                pltpu.VMEM((rows, k), w13.dtype),  # q
                pltpu.VMEM((rows, 1), jnp.float32),  # xs
                pltpu.VMEM((inter // width, rows, width), x.dtype),  # h
                pltpu.VMEM((2, rows, 1), jnp.float32),  # hmax
                pltpu.VMEM((rows, inter), w2.dtype),  # hq
                pltpu.VMEM((rows, 1), jnp.float32),  # hs
                pltpu.VMEM((up_slots, k, width), w13.dtype),  # gb
                pltpu.VMEM((up_slots, k, width), w13.dtype),  # ub
                pltpu.VMEM((2 * inter,), jnp.float32),  # s13b
                pltpu.VMEM((down_slots, inter, down_width), w2.dtype),  # w2b
                pltpu.VMEM((k,), jnp.float32),  # s2b
                pltpu.VMEM((down_windows, rows, down_width), x.dtype),  # ob
                pltpu.VMEM((2, 2, rows, width), jnp.float32),  # zb
                pltpu.VMEM((2, rows, down_width), jnp.float32),  # zd
                dma,  # xsem
                dma((2,)),  # ssem
                dma((up_slots,)),  # gsem
                dma((up_slots,)),  # usem
                dma((down_slots,)),  # w2sem
                dma((2,)),  # rsem
                dma((down_windows,)),  # osem
                dma,  # send
                dma((2,)),  # row_recv
                dma((2,)),  # h_recv
                dma,  # out_recv
            ),
        ),
        out_shape=pltpu.HBM((tokens, k), x.dtype),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_budget,
            collective_id=PAIR_COLLECTIVE_ID,
            # Every semaphore wait is matched.
            disable_semaphore_checks=True,
        ),
        # The single-core call's flops (half the windows for twice the
        # rows) and half of its weight bytes.
        cost_estimate=pl.CostEstimate(
            flops=rows * (k * 2 * inter + inter * k),
            transcendentals=rows * inter // 2,
            bytes_accessed=(
                (w13.size * w13.dtype.itemsize + w2.size * w2.dtype.itemsize) // 2
                + 2 * tokens * k * x.dtype.itemsize
                + 4 * (s13.size + s2.size)
            ),
        ),
        name="fused_shared_expert_fp8_pair",
    )(jnp.asarray(mesh_rank, jnp.int32).reshape(1), x, w13, s13, w2, s2)


def fp8_swiglu_mlp_pair(
    x: jax.Array,
    w13: jax.Array,
    s13: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    mesh_rank: jax.Array,
    *,
    chip_pairs: tuple[tuple[int, int], ...],
    limit: float,
) -> jax.Array:
    """``fp8_swiglu_mlp``, with decode-sized steps split with the chip-mate
    (``fused_shared_expert_pair``). Both cores of a pair must take the same
    branch: under DP+EP lockstep every rank runs the same token bucket."""
    if is_pair_supported(x, w13, s13, w2, s2):
        return fused_shared_expert_pair(
            x, w13, s13, w2, s2, mesh_rank, chip_pairs=chip_pairs, limit=limit
        )
    return fp8_swiglu_mlp(x, w13, s13, w2, s2, limit=limit)


def fp8_swiglu_mlp(
    x: jax.Array,
    w13: jax.Array,
    s13: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    *,
    limit: float,
) -> jax.Array:
    """``down(silu_and_mul_with_clamp(gate_up(x)))``; one kernel when qualified.

    The token count is concrete only during JAX lowering, so the shape
    dispatch lives here; other shapes run the same ops unfused.
    """
    if is_supported(x, w13, s13, w2, s2):
        return fused_shared_expert(x, w13, s13, w2, s2, limit=limit)
    # The SwiGLU stays XLA's: a Pallas one computes other bits (its exp and
    # reciprocal), though fusing it into the quantization pass was no faster.
    gate, up = jnp.split(row_quantized_matmul(x, w13, s13), 2, axis=-1)
    return row_quantized_matmul(silu_and_mul_with_clamp(gate, up, limit), w2, s2)
