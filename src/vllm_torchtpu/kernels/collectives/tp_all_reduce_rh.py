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
"""Bandwidth-lean all-reduce of a bf16 [rows, hidden] tensor over the 8
TensorCores of a tpu7x 2x2x1 (4 chips x 2 cores), for decode buckets above
the latency-bound range (TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS).

tp_all_reduce.py sends 7 column chunks from every core to every other core:
per chip and leg that is 2 cores x 6 chunks of B / 8 on ICI, and the chunks
for the diagonal chip take 2 hops, so each of the chip's 2 links carries
~B per leg. Above ~64 rows the flat kernel is ICI-bandwidth bound and slower
than XLA's all-reduce. This kernel runs a recursive-halving reduce-scatter
and a recursive-doubling all-gather over the three binary dimensions of the
slice (core on chip, chip x, chip y):

1. d2d: core c keeps column half c and sends the other half (4 chunks) to its
   sibling, which adds it to its own.
2. ICI, first dimension: of its 4 chunks the core keeps 2, sends 2 to the
   same-index core on the neighbouring chip along the first dimension.
3. ICI, second dimension: keeps 1 chunk (the one it owns), sends 1.
4-6. The owned chunk (summed over all 8 cores) goes back the same way:
   second-dimension neighbour, first-dimension neighbour (own + the one just
   received), sibling (all 4 of the half).

Core 0 takes chip x first and core 1 chip y first, so each chip's x and y
links carry the same bytes: B / 4 + B / 8 per link and direction in the
all-gather, and in the reduce-scatter the same in mode bf16 (twice that in
mode f32), against ~B per leg for the flat kernel. Every column chunk is reduced once,
by its owner, along a fixed tree, and copied unchanged to every core: all 8
cores get the same bits for any mesh order.

Modes (numerics):
  f32   partial sums travel in f32 (stages 2-3 move 2x the bytes), one
        rounding to bf16 at the end: the error of an exact sum rounded once
        (the flat kernel's precision; bits differ from it only by the f32
        add order, which is a tree here and rank order there).
  bf16  partial sums are rounded to bf16 after stages 1 and 2: a bf16 tree
        reduction, as XLA's all-reduce rounds.
  i8    (`_call_q`) stages 2-3 and the chip-to-chip all-gather send int8
        with one f32 absmax scale per (rows / 8, lane) (per (32 rows, lane)
        on the other multiples of 32 rows the caller admits, `qscale_rows`):
        ~0.56x the ICI bytes; qar_all_reduce's precision class (~0.6-0.8%
        rel L2 per call), not bitwise with the other modes.
  i8rs  int8 on stages 2-3 only; the total is rounded to bf16 and
        all-gathered in bf16 (between bf16 and i8 in bytes and error).
  e4m3 / e4m3rs  as i8 / i8rs with a float8_e4m3fn payload and one f32
        scale absmax / 448 per scale group: the same ICI bytes as the int8
        modes, a floating payload (3 mantissa bits, relative rounding at any
        magnitude). Partial sums stay f32; nothing is summed in fp8. Not an
        integer all-reduce. The epilogue kernels take them as the int8 modes
        do (y is the same bits as `all_reduce`'s in the same mode).

Each chunk can be split in `parts` column parts so a part moves to the next
stage while later parts are still in flight; chunks are sent in the order the
receiver consumes them (the ones it forwards first).

`all_reduce_add_norm` fuses the decoder's residual add + RMSNorm into the
epilogue: r = bf16(res + y), normed = bf16(r * rsqrt(mean(r^2) + eps) * w),
computed in VMEM after the all-gather.
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.compilation import cost_hint
from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat
from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier

BF16, F32 = jnp.bfloat16, jnp.float32
COLLECTIVE_ID = flat.COLLECTIVE_ID
_MESH = pl.DeviceIdType.MESH
_N = 8
_CHIPS = 4
_LANES = 128
MODES = ("f32", "bf16", "i8", "i8rs", "e4m3", "e4m3rs")
# The int8 payload modes.
Q_MODES = ("i8", "i8rs")
# The float8_e4m3fn payload modes.
F8_MODES = ("e4m3", "e4m3rs")
# Every mode with a scaled one-byte payload on the chip-to-chip legs (the
# epilogue kernels of `_call_q` take these).
PAYLOAD_MODES = Q_MODES + F8_MODES
FP8 = jnp.float8_e4m3fn
E4M3_MAX = 448.0


def _wire(mode: str) -> str:
    """`_call_q`'s payload of a payload mode."""
    return "e4m3" if mode in F8_MODES else "i8"


def _q_ag(mode: str) -> bool:
    """Whether a payload mode all-gathers the payload (i8 / e4m3) rather than
    bf16 (i8rs / e4m3rs)."""
    return mode in ("i8", "e4m3")
# Residual-add epilogues of the payload modes (`_call_q`).
EPILOGUES = ("stats", "norm")
# Column block of the projection prologue (`all_reduce_proj_add_norm`): the
# block of models/minimax_m3/kernels/e4m3_dot.py `widen_matmul`, so each output
# element is the same dot.
PROJ_COLS = 256
QSCALE_ROWS = 8  # int8 modes: scale rows per [rows, lanes] chunk part
QSCALE_GROUP_ROWS = 32  # rows per scale row when rows is not a multiple of 64
# Rows of the layout table (columns = mesh index).
SIB, P2, P3, OWN, P3OWN = 0, 1, 2, 3, 4
ORDER = 5  # 4 rows: this core's half, chunks in the order it consumes them
SIBORDER = ORDER + 4  # 4 rows: the sibling's half in the sibling's order
_TAB_ROWS = SIBORDER + 4


def _bits(core: int, pos: int, balanced: bool) -> tuple[int, int, int, int]:
    """(first-dimension mask, second-dimension mask, b1, b2) of chip position
    pos (bit 1 = x, bit 0 = y in sorted (x, y) order) for core index core."""
    d2 = 2 if (core == 0 or not balanced) else 1
    d3 = 3 - d2
    return d2, d3, int(bool(pos & d2)), int(bool(pos & d3))


def _order(core: int, b1: int, b2: int) -> list[int]:
    base = core * 4
    return [base + (1 - b1) * 2 + (1 - b2), base + (1 - b1) * 2 + b2,
            base + b1 * 2 + (1 - b2), base + b1 * 2 + b2]


def layout_table(devices, balanced: bool = True) -> np.ndarray:
    """int32 [_TAB_ROWS, 8] over the mesh order (devices with `.coords` and
    `.core_on_chip`): sibling, stage-2 and stage-3 partners, owned chunk, the
    stage-3 partner's owned chunk, and the consumption orders."""
    h = hier.layout_table(devices)  # validates 4 chips x 2 cores
    tab = np.zeros((_TAB_ROWS, _N), np.int32)
    for i in range(_N):
        core, pos = int(h[hier.CORE, i]), int(h[hier.POS, i])
        d2, d3, b1, b2 = _bits(core, pos, balanced)
        tab[SIB, i] = h[hier.SIB, i]
        tab[P2, i] = h[hier.AT + (pos ^ d2), i]
        tab[P3, i] = h[hier.AT + (pos ^ d3), i]
        tab[OWN, i] = core * 4 + b1 * 2 + b2
        tab[P3OWN, i] = core * 4 + b1 * 2 + (1 - b2)
        tab[ORDER:ORDER + 4, i] = _order(core, b1, b2)
        # `_call_q`'s early landing parks the sums of these two (stash_sums).
        assert tab[ORDER + 2, i] == tab[P3OWN, i] and tab[ORDER + 3, i] == tab[OWN, i]
        _, _, sb1, sb2 = _bits(1 - core, pos, balanced)
        tab[SIBORDER:SIBORDER + 4, i] = _order(1 - core, sb1, sb2)
    return tab


class _CodeTable:
    """`layout_table` as code: ``[row, i]`` for a static row and a traced mesh
    index i is a select chain over the 8 columns, so a kernel reads it with no
    table operand (no copy of it before the call, no SMEM load at entry)."""

    def __init__(self, flat: tuple[int, ...]):
        self._tab = np.asarray(flat, np.int32).reshape(_TAB_ROWS, _N)

    def __getitem__(self, idx):
        row, i = idx
        col = self._tab[row]
        v = jnp.int32(col[_N - 1])
        for c in range(_N - 2, -1, -1):
            v = jnp.where(i == c, jnp.int32(col[c]), v)
        return v


def supported(rows: int, hidden: int) -> bool:
    """Whether bf16 [rows, hidden] splits in 8 lane-aligned column chunks of
    whole bf16 row tiles (the kernel runs on x's own layout)."""
    return rows % 8 == 0 and hidden % (_N * _LANES) == 0 and rows > 0


def parts_for(w: int, parts: int) -> int:
    """The most column parts <= parts that keep each part whole lane tiles."""
    return next(p for p in range(max(parts, 1), 0, -1) if w % (p * _LANES) == 0)


def vmem_bytes(m: int, h: int, mode: str, fused: bool, xchg: bool = False) -> int:
    w = h // _N
    a = 4 if mode == "f32" else 2
    total = 2 * m * h * 2  # x, y
    total += 4 * m * w * 2  # stage-1 receive slots
    total += 6 * m * w * a  # stage 2 (src, keep, in)
    total += (4 if xchg else 3) * m * w * a  # stage 3 (src, keep, in, in2)
    total += m * w * 2  # red
    if fused:
        total += 3 * m * h * 2 + h * 4  # res, normed, r, w
    return total


# Send points of `_rh_stages` (its ``after_sends`` hook runs after each).
RH_SEND_POINTS = 6
# `_rh_stages`' entry-barrier signal weights: each exceeds the sum of the
# lighter ones.
_SIB_SIGNAL, _P2_SIGNAL, _P3_SIGNAL = 4, 2, 1


def _add_norm(res_ref, y_ref, w_ref, r_out, n_out, *, m: int, rb: int, eps: float):
    """r = bf16(res + y) and normed = bf16(r * rsqrt(mean(r^2) + eps) * w)
    (all [m, h] refs), rb rows at a time, inside a kernel."""
    wv = w_ref[...]

    def block(b, carry):
        rows = pl.ds(pl.multiple_of(b * rb, rb), rb)
        r = (res_ref[rows, :].astype(F32) + y_ref[rows, :].astype(F32)).astype(BF16)
        r_out[rows, :] = r
        rf = r.astype(F32)
        inv = lax.rsqrt(jnp.mean(rf * rf, axis=-1, keepdims=True) + eps)
        n_out[rows, :] = (rf * inv * wv).astype(BF16)
        return carry

    lax.fori_loop(0, m // rb, block, 0)


def _rh_stages(rank_ref, tab_ref, x_ref, y_ref, s1_in, s2_src, s2_keep, s2_in,
               s3_src, s3_keep, s3_in, red, sems, *, w: int, parts: int, acc_t,
               after_sends=None, xchg=None):
    """Stages 1-6 of the all-reduce of x_ref into y_ref (both [m, 8 w]), inside a
    kernel; returns the started sends, which the kernel waits on before it ends.
    ``after_sends(i)``, when given, runs after the sends of each of its
    RH_SEND_POINTS send points (i = 0, 1, ...), before the waits that follow.
    ``xchg`` = (s3_in2 [m, w], send sems, recv sems): the third level exchanges
    both kept partials with p3, so each core sums both chunks (the same f32 adds,
    commuted) and the all-gather no longer sends to p3; same bytes per link,
    one dependent hop fewer."""
    hooked = []

    def sent(i):
        hooked.append(i)
        if after_sends is not None:
            after_sends(i)

    wp = w // parts
    (s1_send, s1_recv, s2_send, s2_recv, s3_send, s3_recv, ag_send,
     ag_recv) = sems
    me = rank_ref[0]
    sib = tab_ref[SIB, me]
    p2 = tab_ref[P2, me]
    p3 = tab_ref[P3, me]
    own = tab_ref[OWN, me]
    p3own = tab_ref[P3OWN, me]

    # Every core writes only to its 3 partners (a symmetric relation), each
    # first at its own stage: the sibling's entry signal weighs 4, p2's 2 and
    # p3's 1, so waiting for 4, then 2, then 1 waits for exactly that partner
    # (the others' signals cannot add up to the weight), and stage 1 runs
    # over d2d while p2's and p3's signals are still crossing ICI.
    barrier = pltpu.get_barrier_semaphore()
    for d, inc in ((sib, _SIB_SIGNAL), (p2, _P2_SIGNAL), (p3, _P3_SIGNAL)):
        pl.semaphore_signal(barrier, inc=inc, device_id=(d,), device_id_type=_MESH)
    pl.semaphore_wait(barrier, _SIB_SIGNAL)

    def col(ref, k, p):  # chunk k, column part p of an [m, h] ref
        return ref.at[:, pl.ds(pl.multiple_of(k * w + p * wp, wp), wp)]

    def part(ref, p):  # column part p of an [m, w] ref
        return ref.at[:, pl.ds(p * wp, wp)]

    def remote(src, dst, ssem, rsem, dev):
        c = pltpu.make_async_remote_copy(src, dst, ssem, rsem, device_id=(dev,),
                                         device_id_type=_MESH)
        c.start()
        return c

    def wait(ref, sem):
        pltpu.make_async_copy(ref, ref, sem).wait_recv()

    sends = []
    # 1. d2d reduce-scatter: the sibling's 4 chunks in its order.
    for i in range(4):
        k = tab_ref[SIBORDER + i, me]
        for p in range(parts):
            sends.append(remote(col(x_ref, k, p), part(s1_in.at[lax.rem(k, 4)], p),
                                s1_send.at[i, p], s1_recv.at[lax.rem(k, 4), p], sib))
    sent(0)
    pl.semaphore_wait(barrier, _P2_SIGNAL)
    # Stage-1 sums in this core's order: the first 2 go to p2, the other 2
    # stay (the one p3 owns, then the owned one).
    for i in range(4):
        k = tab_ref[ORDER + i, me]
        j = lax.rem(k, 4)
        for p in range(parts):
            wait(part(s1_in.at[j], p), s1_recv.at[j, p])
            v = (x_ref[:, pl.ds(pl.multiple_of(k * w + p * wp, wp), wp)].astype(F32)
                 + s1_in[j, :, pl.ds(p * wp, wp)].astype(F32)).astype(acc_t)
            if i < 2:
                part(s2_src.at[i], p)[...] = v
                sends.append(remote(part(s2_src.at[i], p),
                                    part(s2_in.at[lax.rem(k, 2)], p),
                                    s2_send.at[i, p], s2_recv.at[lax.rem(k, 2), p], p2))
            else:
                part(s2_keep.at[lax.rem(k, 2)], p)[...] = v
    sent(1)
    pl.semaphore_wait(barrier, _P3_SIGNAL)
    # 2. Second level: add p2's partials of the 2 kept chunks; p3's goes on.
    for idx, k in enumerate((p3own, own)):
        s = lax.rem(k, 2)
        for p in range(parts):
            wait(part(s2_in.at[s], p), s2_recv.at[s, p])
            v = (s2_keep[s, :, pl.ds(p * wp, wp)].astype(F32)
                 + s2_in[s, :, pl.ds(p * wp, wp)].astype(F32)).astype(acc_t)
            if idx == 0:
                part(s3_src, p)[...] = v
                sends.append(remote(part(s3_src, p), part(s3_in, p), s3_send.at[p],
                                    s3_recv.at[p], p3))
            else:
                part(s3_keep, p)[...] = v
                if xchg is not None:
                    s3_in2, x_send, x_recv = xchg
                    sends.append(remote(part(s3_keep, p), part(s3_in2, p), x_send.at[p],
                                        x_recv.at[p], p3))
    sent(2)
    if xchg is not None:
        # 3. Both chunks' totals; the all-gather goes to p2 and the sibling.
        for p in range(parts):
            wait(part(s3_in, p), s3_recv.at[p])
            v = (s3_keep[:, pl.ds(p * wp, wp)].astype(F32)
                 + s3_in[:, pl.ds(p * wp, wp)].astype(F32)).astype(BF16)
            part(red, p)[...] = v
            col(y_ref, own, p)[...] = v
            for a, dev in ((1, p2), (2, sib)):
                sends.append(remote(part(red, p), col(y_ref, own, p), ag_send.at[a, p],
                                    ag_recv.at[own, p], dev))
        sent(3)
        for p in range(parts):
            wait(part(s3_in2, p), x_recv.at[p])
            got = col(y_ref, p3own, p)
            got[...] = (s3_src[:, pl.ds(p * wp, wp)].astype(F32)
                        + s3_in2[:, pl.ds(p * wp, wp)].astype(F32)).astype(BF16)
            sends.append(remote(got, got, ag_send.at[3, p], ag_recv.at[p3own, p], p2))
            sends.append(remote(got, got, ag_send.at[4, p], ag_recv.at[p3own, p], sib))
        sent(4)
        return _rh_tail(sends, sent, hooked, tab_ref, me, y_ref, ag_send, ag_recv, sib,
                        col, wait, remote, parts)
    # 3. Third level: the owned chunk's total, rounded once; the
    # all-gather starts per part.
    for p in range(parts):
        wait(part(s3_in, p), s3_recv.at[p])
        v = (s3_keep[:, pl.ds(p * wp, wp)].astype(F32)
             + s3_in[:, pl.ds(p * wp, wp)].astype(F32)).astype(BF16)
        part(red, p)[...] = v
        col(y_ref, own, p)[...] = v
        for a, dev in enumerate((p3, p2, sib)):
            sends.append(remote(part(red, p), col(y_ref, own, p), ag_send.at[a, p],
                                ag_recv.at[own, p], dev))
    sent(3)
    # 4-6. Forward what arrives: p3's chunk to p2 and the sibling, p2's two
    # to the sibling.
    for p in range(parts):
        got = col(y_ref, p3own, p)
        wait(got, ag_recv.at[p3own, p])
        sends.append(remote(got, got, ag_send.at[3, p], ag_recv.at[p3own, p], p2))
        sends.append(remote(got, got, ag_send.at[4, p], ag_recv.at[p3own, p], sib))
    sent(4)
    return _rh_tail(sends, sent, hooked, tab_ref, me, y_ref, ag_send, ag_recv, sib, col,
                    wait, remote, parts)


def _rh_tail(sends, sent, hooked, tab_ref, me, y_ref, ag_send, ag_recv, sib, col, wait,
             remote, parts):
    """`_rh_stages`' last all-gather steps: p2's two chunks on to the sibling,
    then the sibling's half."""
    for i in range(2):  # p2's half-mates: its owned chunk and its p3's
        k = tab_ref[ORDER + i, me]
        for p in range(parts):
            got = col(y_ref, k, p)
            wait(got, ag_recv.at[k, p])
            sends.append(remote(got, got, ag_send.at[5 + i, p], ag_recv.at[k, p], sib))
    sent(5)
    assert hooked == list(range(RH_SEND_POINTS)), hooked
    for i in range(4):  # the sibling's half
        k = tab_ref[SIBORDER + i, me]
        for p in range(parts):
            got = col(y_ref, k, p)
            wait(got, ag_recv.at[k, p])
    return sends


@functools.cache
def _call(m: int, h: int, mode: str, parts: int, fused: bool, eps: float,
          estimate: bool = False, xchg: bool = False,
          table: tuple[int, ...] | None = None):
    """``xchg``: the third level exchanges both partials (`_rh_stages`).
    ``table``: the flattened `layout_table`, compiled into the kernel
    (`_CodeTable`), which then takes (rank, x) and runs without Mosaic's
    bounds and exit-semaphore checks (every DMA offset comes from the
    validated table, and every DMA is waited before the kernel ends); None:
    the table is an operand (rank, tab, x, ...)."""
    if mode not in ("f32", "bf16"):
        raise ValueError(f"tp_all_reduce_rh: _call mode {mode!r} not in f32, bf16")
    w = h // _N
    parts = parts_for(w, parts)
    acc_t = F32 if mode == "f32" else BF16
    rb = 16 if m % 16 == 0 else 8  # epilogue row block

    def kernel(rank_ref, *refs):
        if table is None:
            tab_ref, x_ref, *refs = refs
        else:
            tab_ref, (x_ref, *refs) = _CodeTable(table), refs
        if fused:
            (res_ref, w_ref, n_out, r_out, y_ref, s1_in, s2_src, s2_keep, s2_in,
             s3_src, s3_keep, s3_in, red, *sems) = refs
        else:
            (y_ref, s1_in, s2_src, s2_keep, s2_in, s3_src, s3_keep, s3_in, red,
             *sems) = refs
        x3 = None
        if xchg:
            *sems, s3_in2, x_send, x_recv = sems
            x3 = (s3_in2, x_send, x_recv)
        sends = _rh_stages(rank_ref, tab_ref, x_ref, y_ref, s1_in, s2_src, s2_keep,
                           s2_in, s3_src, s3_keep, s3_in, red, sems, w=w, parts=parts,
                           acc_t=acc_t, xchg=x3)
        if fused:
            _add_norm(res_ref, y_ref, w_ref, r_out, n_out, m=m, rb=rb, eps=eps)
        for c in sends:
            c.wait_send()

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    out_shape = jax.ShapeDtypeStruct((m, h), BF16)
    scratch = [
        pltpu.VMEM((4, m, w), BF16),  # s1_in
        pltpu.VMEM((2, m, w), acc_t),  # s2_src
        pltpu.VMEM((2, m, w), acc_t),  # s2_keep
        pltpu.VMEM((2, m, w), acc_t),  # s2_in
        pltpu.VMEM((m, w), acc_t),  # s3_src
        pltpu.VMEM((m, w), acc_t),  # s3_keep
        pltpu.VMEM((m, w), acc_t),  # s3_in
        pltpu.VMEM((m, w), BF16),  # red
        pltpu.SemaphoreType.DMA((4, parts)),
        pltpu.SemaphoreType.DMA((4, parts)),
        pltpu.SemaphoreType.DMA((2, parts)),
        pltpu.SemaphoreType.DMA((2, parts)),
        pltpu.SemaphoreType.DMA((parts,)),
        pltpu.SemaphoreType.DMA((parts,)),
        pltpu.SemaphoreType.DMA((7, parts)),
        pltpu.SemaphoreType.DMA((_N, parts)),
    ]
    scratch += _xchg_scratch(m, w, parts, acc_t, xchg)
    if fused:
        in_specs = [vmem, vmem, vmem]
        out_specs = (vmem, vmem)
        out_shapes = (out_shape, out_shape)
        scratch = [pltpu.VMEM((m, h), BF16)] + scratch
    else:
        in_specs = [vmem]
        out_specs = vmem
        out_shapes = out_shape
    est = flat.cost_estimate(m * h * jnp.dtype(BF16).itemsize)
    return pl.pallas_call(
        kernel,
        out_shape=out_shapes,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2 if table is None else 1,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=vmem_bytes(m, h, mode, fused, xchg) + (4 << 20),
            disable_bounds_checks=table is not None,
            disable_semaphore_checks=table is not None,
        ),
        cost_estimate=cost_hint.estimate("rh_ar", m, est) if estimate else None,
        name=(f"tp_all_reduce_rh_{mode}{'_norm' if fused else ''}{'_x' if xchg else ''}"
              f"-m_{m}-h_{h}-p_{parts}"),
    )


def _xchg_scratch(m: int, w: int, parts: int, acc_t, xchg: bool) -> list:
    """The third-level exchange's receive buffer and semaphores (`_rh_stages`
    ``xchg``), appended to a kernel's scratch after the all-reduce's."""
    if not xchg:
        return []
    return [pltpu.VMEM((m, w), acc_t),  # s3_in2
            pltpu.SemaphoreType.DMA((parts,)), pltpu.SemaphoreType.DMA((parts,))]


# Ranks the RH kernels run over (4 chips x 2 cores).
RANKS = _N


def ag_vmem_bytes(m: int, w: int) -> int:
    """`all_gather`'s VMEM: its [m, w] chunk and the [m, 8 w] result."""
    return m * w * 2 + _N * m * w * 2


@functools.cache
def _call_ag(m: int, w: int, parts: int):
    h = _N * w
    parts = parts_for(w, parts)
    wp = w // parts

    def kernel(rank_ref, tab_ref, x_ref, y_ref, ag_send, ag_recv):
        me = rank_ref[0]
        sib = tab_ref[SIB, me]
        p2 = tab_ref[P2, me]
        p3 = tab_ref[P3, me]
        own = tab_ref[OWN, me]
        p3own = tab_ref[P3OWN, me]
        barrier = pltpu.get_barrier_semaphore()
        for d in (sib, p2, p3):
            pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
        pl.semaphore_wait(barrier, 3)

        def col(ref, k, p):  # chunk k, column part p of an [m, h] ref
            return ref.at[:, pl.ds(pl.multiple_of(k * w + p * wp, wp), wp)]

        def remote(src, dst, ssem, rsem, dev):
            c = pltpu.make_async_remote_copy(src, dst, ssem, rsem, device_id=(dev,),
                                             device_id_type=_MESH)
            c.start()
            return c

        def wait(ref, sem):
            pltpu.make_async_copy(ref, ref, sem).wait_recv()

        # `_rh_stages`' all-gather: the owned chunk to the 3 partners, then
        # what arrives forwarded the same way.
        sends = []
        for p in range(parts):
            src = x_ref.at[:, pl.ds(p * wp, wp)]
            col(y_ref, own, p)[...] = src[...]
            for a, dev in enumerate((p3, p2, sib)):
                sends.append(remote(src, col(y_ref, own, p), ag_send.at[a, p],
                                    ag_recv.at[own, p], dev))
        for p in range(parts):
            got = col(y_ref, p3own, p)
            wait(got, ag_recv.at[p3own, p])
            sends.append(remote(got, got, ag_send.at[3, p], ag_recv.at[p3own, p], p2))
            sends.append(remote(got, got, ag_send.at[4, p], ag_recv.at[p3own, p], sib))
        for i in range(2):  # p2's half-mates: its owned chunk and its p3's
            k = tab_ref[ORDER + i, me]
            for p in range(parts):
                got = col(y_ref, k, p)
                wait(got, ag_recv.at[k, p])
                sends.append(remote(got, got, ag_send.at[5 + i, p], ag_recv.at[k, p], sib))
        for i in range(4):  # the sibling's half
            k = tab_ref[SIBORDER + i, me]
            for p in range(parts):
                wait(col(y_ref, k, p), ag_recv.at[k, p])
        for c in sends:
            c.wait_send()

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m, h), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[vmem],
            out_specs=vmem,
            scratch_shapes=[pltpu.SemaphoreType.DMA((7, parts)),
                            pltpu.SemaphoreType.DMA((_N, parts))],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID, vmem_limit_bytes=ag_vmem_bytes(m, w) + (4 << 20)),
        name=f"tp_all_gather_rh-m_{m}-w_{w}-p_{parts}",
    )


# `all_reduce_add_norm_mlp`: the dense MLP's weights stream in tiles, its
# gate_up in K tiles of MLP_KT rows ([MLP_KT, 2 I], contiguous) and its down
# projection in N tiles of MLP_NT columns ([I, MLP_NT]); the first ones are in
# flight while the all-reduce runs.
MLP_KT = 512
MLP_NT = 512
# Its VMEM limit (a tpu7x TensorCore has 64 MiB).
MLP_VMEM_BYTES = 48 << 20
# Down tiles in flight it keeps room for (one-TensorCore probe kw/armlp, 128
# rows, after a 22.7 us spin: 2 tiles 33.0 us, 4 tiles 28.5, 6 tiles 28.7).
MLP_DN_SLOTS = 5


def mlp_vmem_bytes(m: int, h: int, i2: int, slots_gu: int, slots_dn: int,
                   mode: str = "bf16", xchg: bool = False) -> int:
    """`all_reduce_add_norm_mlp`'s VMEM: operands, stage buffers, the gate_up
    accumulator, the activation and the weight tiles in flight (deviceless
    tpu7x compiles at 16..320 rows fit 4 MiB above it)."""
    w, i = h // _N, i2 // 2
    total = 6 * m * h * 2  # x, res, all-reduce, r, y, normed
    total += 8 * h * 4  # norm weight (8 sublanes)
    a = 4 if mode == "f32" else 2
    total += 5 * m * w * 2 + (10 if xchg else 9) * m * w * a  # stage buffers
    total += m * i2 * 4 + m * i * 2  # f32 accumulator, activation
    total += slots_gu * MLP_KT * i2 * 2 + slots_dn * i * MLP_NT * 2
    return total


def mlp_slots(m: int, h: int, i2: int, mode: str = "bf16",
              xchg: bool = False) -> tuple[int, int] | None:
    """(gate_up tiles, down tiles) in flight for [m, h] rows within
    MLP_VMEM_BYTES (4 MiB headroom); None when one gate_up and two down tiles
    do not fit or the shape does not tile."""
    if not supported(m, h) or m % 8 or h % MLP_KT or h % MLP_NT or i2 % 256:
        return None
    room = MLP_VMEM_BYTES - (4 << 20) - mlp_vmem_bytes(m, h, i2, 0, 0, mode, xchg)
    gu_tile, dn_tile = MLP_KT * i2 * 2, (i2 // 2) * MLP_NT * 2
    # gate_up first (consumption order), keeping MLP_DN_SLOTS down tiles in
    # flight where two gate_up tiles fit beside them (with two down tiles the
    # down phase waits on each), else two.
    dn = min(MLP_DN_SLOTS, max(room - 2 * gu_tile, 0) // dn_tile)
    dn = max(dn, 2)
    g = min(h // MLP_KT, (room - dn * dn_tile) // gu_tile)
    d = min(h // MLP_NT, (room - g * gu_tile) // dn_tile) if g > 0 else 0
    return (g, d) if g > 0 and d > 1 else None


# Weight tiles started at kernel entry (before the all-reduce's barrier), then
# after each of its RH_SEND_POINTS send points.
MLP_ENTRY_TILES = 2


def _start_plan(tiles: int) -> list[int]:
    """How many of the first ``tiles`` weight tiles start at entry, then after
    each of the all-reduce's send points (`_rh_stages` ``after_sends``)."""
    entry = min(MLP_ENTRY_TILES, tiles)
    rest, n = tiles - entry, RH_SEND_POINTS
    return [entry] + [rest // n + (1 if i < rest % n else 0) for i in range(n)]


@functools.cache
def _call_mlp(m: int, h: int, i2: int, mode: str, parts: int, eps: float, slots_gu: int,
              slots_dn: int, act: tuple[float, float, float], estimate: bool = False,
              xchg: bool = False, table: tuple[int, ...] | None = None):
    """``xchg`` and ``table`` as in `_call`: the all-reduce's third-level
    exchange, and the compiled-in layout table (no table operand, no bounds or
    exit-semaphore checks) when given."""
    w, i = h // _N, i2 // 2
    acc_t = F32 if mode == "f32" else BF16
    parts = parts_for(w, parts)
    rb = 16 if m % 16 == 0 else 8
    n_gu, n_dn = h // MLP_KT, h // MLP_NT
    limit, alpha, beta = act

    def kernel(rank_ref, *refs):
        if table is None:
            tab_ref, *refs = refs
        else:
            tab_ref = _CodeTable(table)
        (x_ref, res_ref, w_ref, wgu_hbm, wdn_hbm, y_out, r_out, ar_ref, normed, acc,
         act_ref, gu_ring, dn_ring, gu_sem, dn_sem, s1_in, s2_src, s2_keep, s2_in,
         s3_src, s3_keep, s3_in, red, *sems) = refs
        x3 = None
        if xchg:
            *sems, s3_in2, x_send, x_recv = sems
            x3 = (s3_in2, x_send, x_recv)

        def gu_copy(k):
            s = k % slots_gu
            return pltpu.make_async_copy(wgu_hbm.at[pl.ds(k * MLP_KT, MLP_KT), :],
                                         gu_ring.at[s], gu_sem.at[s])

        def dn_copy(n):
            s = n % slots_dn
            return pltpu.make_async_copy(wdn_hbm.at[:, pl.ds(n * MLP_NT, MLP_NT)],
                                         dn_ring.at[s], dn_sem.at[s])

        # The first weight tiles stream in while the all-reduce runs on ICI,
        # started a few at a time behind its sends (`_start_plan`), so no
        # send waits behind a burst of weight copies.
        first = [gu_copy(k) for k in range(slots_gu)] + [
            dn_copy(n) for n in range(slots_dn)]
        plan = _start_plan(len(first))
        for c in first[:plan[0]]:
            c.start()

        def after_sends(i):
            for c in first[sum(plan[:i + 1]):sum(plan[:i + 2])]:
                c.start()

        # ar_ref is read by sends still in flight during the epilogue.
        sends = _rh_stages(rank_ref, tab_ref, x_ref, ar_ref, s1_in, s2_src, s2_keep,
                           s2_in, s3_src, s3_keep, s3_in, red, sems, w=w, parts=parts,
                           acc_t=acc_t, after_sends=after_sends, xchg=x3)
        _add_norm(res_ref, ar_ref, w_ref, r_out, normed, m=m, rb=rb, eps=eps)
        # gate_up, K tile by K tile; a slot refills after its last read.
        for k in range(n_gu):
            gu_copy(k).wait()
            prod = jnp.dot(normed[:, pl.ds(k * MLP_KT, MLP_KT)], gu_ring[k % slots_gu],
                           preferred_element_type=F32)
            if k == 0:
                acc[...] = prod
            else:
                acc[...] += prod
            if k + slots_gu < n_gu:
                gu_copy(k + slots_gu).start()

        # SwiGLU-OAI on the gate_up rounded to bf16 (as unfused), in f32 math
        # rounded once (unfused rounds op by op: within the self-test's tolerance).
        def act_block(b, carry):
            rows = pl.ds(pl.multiple_of(b * rb, rb), rb)
            gu = acc[rows, :].astype(BF16).astype(F32)
            g = jnp.minimum(gu[:, :i], limit)
            u = jnp.clip(gu[:, i:], -limit, limit)
            act_ref[rows, :] = (g * jax.nn.sigmoid(alpha * g) * (u + beta)).astype(BF16)
            return carry

        lax.fori_loop(0, m // rb, act_block, 0)
        # down, N tile by N tile: each writes its columns of y.
        for n in range(n_dn):
            dn_copy(n).wait()
            y_out[:, pl.ds(n * MLP_NT, MLP_NT)] = jnp.dot(
                act_ref[...], dn_ring[n % slots_dn], preferred_element_type=F32
            ).astype(BF16)
            if n + slots_dn < n_dn:
                dn_copy(n + slots_dn).start()
        for c in sends:
            c.wait_send()

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    out_shape = jax.ShapeDtypeStruct((m, h), BF16)
    scratch = [
        pltpu.VMEM((m, h), BF16),  # all-reduce
        pltpu.VMEM((m, h), BF16),  # normed
        pltpu.VMEM((m, i2), F32),  # gate_up accumulator
        pltpu.VMEM((m, i), BF16),  # activation
        pltpu.VMEM((slots_gu, MLP_KT, i2), BF16),
        pltpu.VMEM((slots_dn, i, MLP_NT), BF16),
        pltpu.SemaphoreType.DMA((slots_gu,)),
        pltpu.SemaphoreType.DMA((slots_dn,)),
        pltpu.VMEM((4, m, w), BF16),  # s1_in
        pltpu.VMEM((2, m, w), acc_t),  # s2_src
        pltpu.VMEM((2, m, w), acc_t),  # s2_keep
        pltpu.VMEM((2, m, w), acc_t),  # s2_in
        pltpu.VMEM((m, w), acc_t),  # s3_src
        pltpu.VMEM((m, w), acc_t),  # s3_keep
        pltpu.VMEM((m, w), acc_t),  # s3_in
        pltpu.VMEM((m, w), BF16),  # red
        pltpu.SemaphoreType.DMA((4, parts)),
        pltpu.SemaphoreType.DMA((4, parts)),
        pltpu.SemaphoreType.DMA((2, parts)),
        pltpu.SemaphoreType.DMA((2, parts)),
        pltpu.SemaphoreType.DMA((parts,)),
        pltpu.SemaphoreType.DMA((parts,)),
        pltpu.SemaphoreType.DMA((7, parts)),
        pltpu.SemaphoreType.DMA((_N, parts)),
    ] + _xchg_scratch(m, w, parts, acc_t, xchg)
    # Stated duration: the all-reduce's, plus the weight bytes left to stream
    # after it at ~2.5 TB/s (XLA times a custom call by its flops).
    left = (n_gu - slots_gu) * MLP_KT * i2 * 2 + (n_dn - slots_dn) * i * MLP_NT * 2
    us = flat.EST_FIXED_US + flat.EST_US_PER_MIB * m * h * 2 / (1 << 20) + left / 2.5e6
    cost = pl.CostEstimate(flops=int(us * flat.PEAK_FLOPS_PER_US), transcendentals=0,
                           bytes_accessed=4 * m * h * 2 + h * i2 * 2 + i * h * 2)
    return pl.pallas_call(
        kernel,
        out_shape=(out_shape, out_shape),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2 if table is None else 1,
            in_specs=[vmem, vmem, vmem, hbm, hbm],
            out_specs=(vmem, vmem),
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=(
                mlp_vmem_bytes(m, h, i2, slots_gu, slots_dn, mode, xchg) + (4 << 20)),
            disable_bounds_checks=table is not None,
            disable_semaphore_checks=table is not None,
        ),
        cost_estimate=cost if estimate else None,
        name=f"tp_all_reduce_rh_{mode}_mlp{'_x' if xchg else ''}-m_{m}-h_{h}-i_{i2}"
             f"-p_{parts}-g_{slots_gu}-d_{slots_dn}",
    )


# `all_reduce_add_norm_linear`: one bias-free linear's whole [h, n] weight is
# held in VMEM, its DMAs in row chunks of LIN_KT rows ([LIN_KT, n],
# contiguous) issued while the all-reduce runs; within LIN_VMEM_BYTES.
LIN_KT = 1024
LIN_VMEM_BYTES = 48 << 20


def linear_vmem_bytes(m: int, h: int, n: int, mode: str = "bf16",
                      xchg: bool = False) -> int:
    """`all_reduce_add_norm_linear`'s VMEM: operands, stage buffers, the
    weight and the output."""
    w = h // _N
    total = 5 * m * h * 2  # x, res, all-reduce, r, normed
    total += 8 * h * 4  # norm weight (8 sublanes)
    a = 4 if mode == "f32" else 2
    total += 5 * m * w * 2 + (10 if xchg else 9) * m * w * a  # stage buffers
    total += h * n * 2 + m * n * 2  # weight, output
    return total


def linear_fits(m: int, h: int, n: int, mode: str = "bf16", xchg: bool = False) -> bool:
    """Whether the kernel takes [m, h] rows and an [h, n] weight: the shapes
    tile and its VMEM fits LIN_VMEM_BYTES with 4 MiB headroom."""
    return (supported(m, h) and h % LIN_KT == 0 and n % _LANES == 0
            and linear_vmem_bytes(m, h, n, mode, xchg) + (4 << 20) <= LIN_VMEM_BYTES)


@functools.cache
def _call_linear(m: int, h: int, n: int, mode: str, parts: int, eps: float,
                 estimate: bool = False, xchg: bool = False,
                 table: tuple[int, ...] | None = None):
    """``xchg`` and ``table`` as in `_call_mlp`."""
    w = h // _N
    acc_t = F32 if mode == "f32" else BF16
    parts = parts_for(w, parts)
    rb = 16 if m % 16 == 0 else 8
    n_k = h // LIN_KT

    def kernel(rank_ref, *refs):
        if table is None:
            tab_ref, *refs = refs
        else:
            tab_ref = _CodeTable(table)
        (x_ref, res_ref, w_ref, wl_hbm, o_out, r_out, ar_ref, normed, wl, wl_sem, s1_in,
         s2_src, s2_keep, s2_in, s3_src, s3_keep, s3_in, red, *sems) = refs
        x3 = None
        if xchg:
            *sems, s3_in2, x_send, x_recv = sems
            x3 = (s3_in2, x_send, x_recv)
        chunks = [
            pltpu.make_async_copy(wl_hbm.at[pl.ds(k * LIN_KT, LIN_KT), :],
                                  wl.at[pl.ds(k * LIN_KT, LIN_KT), :], wl_sem.at[k])
            for k in range(n_k)]
        # As in `_call_mlp`: the chunks start a few at a time behind the
        # all-reduce's sends.
        plan = _start_plan(n_k)
        for c in chunks[:plan[0]]:
            c.start()

        def after_sends(i):
            for c in chunks[sum(plan[:i + 1]):sum(plan[:i + 2])]:
                c.start()

        sends = _rh_stages(rank_ref, tab_ref, x_ref, ar_ref, s1_in, s2_src, s2_keep,
                           s2_in, s3_src, s3_keep, s3_in, red, sems, w=w, parts=parts,
                           acc_t=acc_t, after_sends=after_sends, xchg=x3)
        _add_norm(res_ref, ar_ref, w_ref, r_out, normed, m=m, rb=rb, eps=eps)
        for c in chunks:
            c.wait()
        # One dot over the full K (f32, one bf16 rounding).
        o_out[...] = jnp.dot(normed[...], wl[...],
                             preferred_element_type=F32).astype(BF16)
        for c in sends:
            c.wait_send()

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    scratch = [
        pltpu.VMEM((m, h), BF16),  # all-reduce
        pltpu.VMEM((m, h), BF16),  # normed
        pltpu.VMEM((h, n), BF16),  # weight
        pltpu.SemaphoreType.DMA((n_k,)),
        pltpu.VMEM((4, m, w), BF16),  # s1_in
        pltpu.VMEM((2, m, w), acc_t),  # s2_src
        pltpu.VMEM((2, m, w), acc_t),  # s2_keep
        pltpu.VMEM((2, m, w), acc_t),  # s2_in
        pltpu.VMEM((m, w), acc_t),  # s3_src
        pltpu.VMEM((m, w), acc_t),  # s3_keep
        pltpu.VMEM((m, w), acc_t),  # s3_in
        pltpu.VMEM((m, w), BF16),  # red
        pltpu.SemaphoreType.DMA((4, parts)),
        pltpu.SemaphoreType.DMA((4, parts)),
        pltpu.SemaphoreType.DMA((2, parts)),
        pltpu.SemaphoreType.DMA((2, parts)),
        pltpu.SemaphoreType.DMA((parts,)),
        pltpu.SemaphoreType.DMA((parts,)),
        pltpu.SemaphoreType.DMA((7, parts)),
        pltpu.SemaphoreType.DMA((_N, parts)),
    ] + _xchg_scratch(m, w, parts, acc_t, xchg)
    # Stated duration: the all-reduce's (the weight streams during it).
    us = flat.EST_FIXED_US + flat.EST_US_PER_MIB * m * h * 2 / (1 << 20)
    cost = pl.CostEstimate(flops=int(us * flat.PEAK_FLOPS_PER_US), transcendentals=0,
                           bytes_accessed=4 * m * h * 2 + h * n * 2 + m * n * 2)
    return pl.pallas_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct((m, n), BF16),
                   jax.ShapeDtypeStruct((m, h), BF16)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2 if table is None else 1,
            in_specs=[vmem, vmem, vmem, hbm],
            out_specs=(vmem, vmem),
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=linear_vmem_bytes(m, h, n, mode, xchg) + (4 << 20),
            disable_bounds_checks=table is not None,
            disable_semaphore_checks=table is not None,
        ),
        cost_estimate=cost if estimate else None,
        name=f"tp_all_reduce_rh_{mode}_linear{'_x' if xchg else ''}-m_{m}-h_{h}-n_{n}"
             f"-p_{parts}",
    )


def qscale_rows(rows: int) -> int:
    """Scale rows of an int8 [rows, lanes] chunk part: QSCALE_ROWS on multiples
    of 64 rows, else one per QSCALE_GROUP_ROWS rows (each group of rows is whole
    f32 tiles; the scale buffer itself may have a partial tile, e.g. 9 rows)."""
    return QSCALE_ROWS if rows % (QSCALE_ROWS * 8) == 0 else rows // QSCALE_GROUP_ROWS


def q_supported(rows: int, group_min_rows: int | None = None) -> bool:
    """Whether the int8 modes take rows: multiples of 64, and with
    group_min_rows also the multiples of QSCALE_GROUP_ROWS from that many rows."""
    if rows <= 0:
        return False
    if rows % (QSCALE_ROWS * 8) == 0:
        return True
    return (group_min_rows is not None and rows >= group_min_rows
            and rows % QSCALE_GROUP_ROWS == 0)


def quantize(v: jax.Array, wire: str = "i8") -> tuple[jax.Array, jax.Array]:
    """f32 [m, n] -> int8 [m, n], f32 scales [qscale_rows(m), n]: one absmax
    scale per (m / qscale_rows(m) rows, lane), q = floor(v * 127 / absmax + 1/2).
    The int8 modes' payload rounding (also the host reference). wire "e4m3"
    (the fp8 modes): float8_e4m3fn q = e4m3(v * 448 / absmax) (round to
    nearest even), scale absmax / 448."""
    m, n = v.shape
    s = qscale_rows(m)
    v3 = v.reshape(s, m // s, n)
    amax = jnp.max(jnp.abs(v3), axis=1)
    if wire == "e4m3":
        scale = amax * F32(1.0 / E4M3_MAX)
        inv = jnp.where(amax > 0, F32(E4M3_MAX) / jnp.where(amax > 0, amax, 1.0), 0.0)
        q = jnp.clip(v3 * inv[:, None, :], -E4M3_MAX, E4M3_MAX)
        return q.reshape(m, n).astype(FP8), scale
    scale = amax * F32(1.0 / 127.0)
    inv = jnp.where(amax > 0, F32(127.0) / jnp.where(amax > 0, amax, 1.0), 0.0)
    q = jnp.clip(jnp.floor(v3 * inv[:, None, :] + 0.5), -127.0, 127.0)
    return q.reshape(m, n).astype(jnp.int32).astype(jnp.int8), scale


def dequantize(q: jax.Array, s: jax.Array) -> jax.Array:
    """int8 or float8_e4m3fn [m, n], f32 [qscale_rows(m), n] -> f32 [m, n]."""
    m, n = q.shape
    g = s.shape[0]
    qf = q.astype(F32) if q.dtype == FP8 else q.astype(jnp.int32).astype(F32)
    qf = qf.reshape(g, m // g, n)
    return (qf * s[:, None, :]).reshape(m, n)


def q_vmem_bytes(m: int, h: int, q_ag: bool, epi: str | None = None,
                 k_in: int = 0, q_cols: int = 0, parts: int | None = None,
                 xchg: bool = False) -> int:
    """``parts``: `_call_q`'s column parts (None: the most a chunk takes)."""
    w = h // _N
    total = 2 * m * h * 2  # x, y
    if q_cols:  # norm weight, e4m3 weight, scales, f32 sum, output, one block's temps
        total += 8 * h * 4 + h * q_cols + 16 * q_cols * 2 + m * q_cols * (4 + 2)
        total += m * w * 2 + 2 * (w * PROJ_COLS * 2 + m * PROJ_COLS * 4)
    if k_in:  # heads, e4m3 weight, column scales, one block's widened weight + dot
        total += m * k_in * 2 + k_in * h + 16 * h * 2
        total += 2 * (k_in * PROJ_COLS * 2 + m * PROJ_COLS * 4)
    qb = m * w + -(-qscale_rows(m) // 8) * 8 * w * 4  # int8/fp8 chunk + scale tiles
    total += 4 * qb + 2 * m * w * 4  # s2 src/in, s2 keep (f32)
    total += 2 * qb + (0 if xchg else m * w * 4)  # s3 src/in [, s3 keep]
    if xchg:
        total += (3 * qb) if q_ag else (2 * qb + m * w * 2)  # red2, s3_src2, s3_in2
    ag_q_mult = 3 if xchg else 5  # red (+ 2 or 4 all-gather slots)
    total += (ag_q_mult * qb) if q_ag else m * w * 2
    if epi is not None:  # r (res lands in it from HBM), row sums, inverse RMS
        total += m * h * 2 + 2 * m * _LANES * 4
        if epi == "norm":
            total += m * h * 2 + 8 * h * 4  # normed, norm weight
        if q_ag and not q_cols:  # `_call_q`'s parked row sums
            total += 2 * (parts or w // _LANES) * m * _LANES * 4
    return total


# Mosaic's own scratch on top of a `_call_q`'s declared scratch: at most 1.1
# MiB on tpu7x (e4m3 wire, deviceless compiles of the decode shapes at
# 128-480 rows, every epilogue: the smallest vmem_limit_bytes that compiles,
# in 1-MiB steps).
_Q_SCOPED_MARGIN = 2 << 20


def q_scoped_bytes(scratch, m: int, h: int, k_in: int = 0, q_cols: int = 0) -> int:
    """An epilogue `_call_q`'s vmem_limit_bytes: its VMEM ``scratch`` shapes,
    one projection block's temporaries, and the prologue's e4m3 weight with
    ``k_in`` (XLA leaves it in HBM under VMEM pressure, 448 rows, and stages
    it in the call's scoped VMEM). The activations and outputs XLA places in
    VMEM itself (`q_vmem_bytes` counts them) are outside the limit: a limit
    above 32 MiB costs time per call (`kernels/tight_vmem.py`)."""
    w = h // _N
    total = sum(math.prod(s.shape) * jnp.dtype(s.dtype).itemsize
                for s in scratch if s.memory_space == pltpu.VMEM)
    if k_in:
        total += k_in * h + 2 * (k_in * PROJ_COLS * 2 + m * PROJ_COLS * 4)
    if q_cols:
        total += m * w * 2 + 2 * (w * PROJ_COLS * 2 + m * PROJ_COLS * 4)
    return total + _Q_SCOPED_MARGIN


def _q_estimate(m: int, h: int, k_in: int, q_cols: int = 0) -> pl.CostEstimate:
    """`tp_all_reduce.cost_estimate` of the all-reduce, plus the projection
    prologue's matmul flops (the part of it the sends do not hide is unknown
    here; stating it keeps XLA from treating the call as shorter than the
    unfused pair)."""
    est = flat.cost_estimate(m * h * jnp.dtype(BF16).itemsize)
    if q_cols:
        return pl.CostEstimate(flops=est.flops + 2 * m * h * q_cols, transcendentals=0,
                               bytes_accessed=est.bytes_accessed + h * q_cols)
    if not k_in:
        return est
    return pl.CostEstimate(flops=est.flops + 2 * m * k_in * h, transcendentals=0,
                           bytes_accessed=est.bytes_accessed + m * k_in * 2 + k_in * h)


def _q_scratch(m: int, h: int, parts: int, q_ag: bool, epi: str | None, k_in: int,
               q_cols: int, wire: str, xchg: bool = False) -> list:
    """`_call_q`'s scratch shapes, in its kernel's ref order (``parts``: its
    column parts after `parts_for`)."""
    w = h // _N
    S = qscale_rows(m)
    I8 = FP8 if wire == "e4m3" else jnp.int8  # the payload dtype
    ag_slots = 2 if xchg else 4
    scratch = [
        pltpu.VMEM((2, m, w), I8), pltpu.VMEM((2, S, w), F32),  # s2_src
        pltpu.VMEM((2, m, w), F32),  # s2_keep
        pltpu.VMEM((2, m, w), I8), pltpu.VMEM((2, S, w), F32),  # s2_in
        pltpu.VMEM((m, w), I8), pltpu.VMEM((S, w), F32),  # s3_src
    ]
    if not xchg:
        scratch.append(pltpu.VMEM((m, w), F32))  # s3_keep (unused when xchg=True)
    scratch += [
        pltpu.VMEM((m, w), I8), pltpu.VMEM((S, w), F32),  # s3_in
    ]
    if xchg:
        if q_ag:
            scratch += [
                pltpu.VMEM((m, w), I8), pltpu.VMEM((S, w), F32),  # red
                pltpu.VMEM((m, w), I8), pltpu.VMEM((S, w), F32),  # red2
                pltpu.VMEM((m, w), I8), pltpu.VMEM((S, w), F32),  # s3_src2
                pltpu.VMEM((m, w), I8), pltpu.VMEM((S, w), F32),  # s3_in2
                pltpu.VMEM((ag_slots, m, w), I8),
                pltpu.VMEM((ag_slots, S, w), F32),  # ag slots
            ]
        else:
            scratch += [
                pltpu.VMEM((m, w), BF16),  # red
                pltpu.VMEM((m, w), BF16),  # red2
                pltpu.VMEM((m, w), I8), pltpu.VMEM((S, w), F32),  # s3_src2
                pltpu.VMEM((m, w), I8), pltpu.VMEM((S, w), F32),  # s3_in2
            ]
        scratch += [
            pltpu.SemaphoreType.DMA((4, parts)),  # s1_send
            pltpu.SemaphoreType.DMA((4, parts)),  # s1_recv
            pltpu.SemaphoreType.DMA((2, 2, parts)),  # s2_send
            pltpu.SemaphoreType.DMA((2, 2, parts)),  # s2_recv
            pltpu.SemaphoreType.DMA((2, parts)),  # s3_send
            pltpu.SemaphoreType.DMA((2, parts)),  # s3_recv
            pltpu.SemaphoreType.DMA((2, parts)),  # x_send
            pltpu.SemaphoreType.DMA((2, parts)),  # x_recv
            pltpu.SemaphoreType.DMA((10, parts)),  # ag_send
            pltpu.SemaphoreType.DMA((_N, parts)),  # ag_recv (bf16 into y)
            pltpu.SemaphoreType.DMA((ag_slots, 2, parts)),  # agq_recv
        ]
    else:
        if q_ag:
            scratch += [
                pltpu.VMEM((m, w), I8), pltpu.VMEM((S, w), F32),  # red
                pltpu.VMEM((ag_slots, m, w), I8),
                pltpu.VMEM((ag_slots, S, w), F32),  # ag slots
            ]
        else:
            scratch += [pltpu.VMEM((m, w), BF16)]  # red
        scratch += [
            pltpu.SemaphoreType.DMA((4, parts)),  # s1_send
            pltpu.SemaphoreType.DMA((4, parts)),  # s1_recv
            pltpu.SemaphoreType.DMA((2, 2, parts)),  # s2_send
            pltpu.SemaphoreType.DMA((2, 2, parts)),  # s2_recv
            pltpu.SemaphoreType.DMA((2, parts)),  # s3_send
            pltpu.SemaphoreType.DMA((2, parts)),  # s3_recv
            pltpu.SemaphoreType.DMA((10, parts)),  # ag_send
            pltpu.SemaphoreType.DMA((_N, parts)),  # ag_recv (bf16 into y)
            pltpu.SemaphoreType.DMA((ag_slots, 2, parts)),  # agq_recv
        ]
    if epi is not None:  # y, acc
        scratch = [pltpu.VMEM((m, h), BF16), pltpu.VMEM((m, _LANES), F32)] + scratch
    if k_in:
        scratch = [pltpu.VMEM((m, h), BF16)] + scratch  # xp
    if q_cols:  # qacc, wq, its DMA after y, acc
        scratch = scratch[:2] + [
            pltpu.VMEM((m, q_cols), F32),
            pltpu.VMEM((h, q_cols), jnp.float8_e4m3fn),
            pltpu.SemaphoreType.DMA(()),
        ] + scratch[2:]
    if epi is not None:  # res chunk DMAs (into r's VMEM buffer)
        scratch += [pltpu.SemaphoreType.DMA((_N,))]
    if epi == "norm":  # r's VMEM buffer, its write-back DMAs
        scratch += [pltpu.VMEM((m, h), BF16), pltpu.SemaphoreType.DMA((_N, parts))]
    if q_ag and epi is not None and not q_cols:  # stash_sums: the row sums of the
        scratch += [pltpu.VMEM((2, parts, m, _LANES), F32)]  # 2 chunks that land early
    return scratch


def q_limit_bytes(m: int, h: int, parts: int, q_ag: bool, epi: str | None = None,
                  k_in: int = 0, q_cols: int = 0, wire: str = "e4m3",
                  xchg: bool = False) -> int:
    """`_call_q`'s vmem_limit_bytes for these arguments (`q_scoped_bytes`)."""
    if epi is None:
        return q_vmem_bytes(m, h, q_ag, parts=parts, xchg=xchg) + (4 << 20)
    parts = parts_for(h // _N, parts)
    return q_scoped_bytes(
        _q_scratch(m, h, parts, q_ag, epi, k_in, q_cols, wire, xchg=xchg),
        m, h, k_in, q_cols,
    )


# `q_vmem_total_bytes` that compiles: the stats epilogue with the TP8 qkv
# projection (2688 columns) compiles at 480 rows (53.2 MiB) and runs out of
# VMEM at 512 (55.3 MiB) (tpu7x deviceless compiles).
Q_VMEM_TOTAL_BYTES = 54 << 20


def q_vmem_total_bytes(m: int, h: int, parts: int, q_ag: bool, epi: str | None = None,
                       k_in: int = 0, q_cols: int = 0, wire: str = "e4m3",
                       xchg: bool = False) -> int:
    """`q_limit_bytes` plus what XLA places in VMEM beside the call: the
    input outside the limit (x, or the heads with ``k_in``) and the outputs
    (y, r or normed [m, h], the projection's [m, q_cols])."""
    inputs = m * k_in * 2 if k_in else m * h * 2
    return (q_limit_bytes(m, h, parts, q_ag, epi, k_in, q_cols, wire, xchg=xchg)
            + inputs + m * h * 2 + m * q_cols * 2)


@functools.cache
def _call_q(m: int, h: int, parts: int, q_ag: bool, epi: str | None = None,
            eps: float = 0.0, estimate: bool = False, k_in: int = 0, q_cols: int = 0,
            wire: str = "i8", table: tuple[int, ...] = (), xchg: bool = False,
            qkv_overlap: bool = False):
    """Modes i8 (q_ag) and i8rs: the same tree and DMA pattern as `_call`,
    with the two chip-to-chip reduce-scatter stages (and with q_ag the
    chip-to-chip all-gather) carrying int8 + f32 scales per (m / qscale_rows(m)
    rows, lane) (`quantize`) instead of bf16: 0.56x the ICI bytes at 256 rows. The d2d
    stages stay bf16. Partial sums are f32 between legs; each sent partial
    is quantized once by its sender, the receiver dequantizes and adds. With
    q_ag the owner quantizes the chunk total once and every core (the owner
    too) dequantizes those bytes, so all 8 cores get the same bits; i8rs
    rounds the total to bf16 and all-gathers it as mode bf16 does.

    ``epi`` adds the decoder's residual add (`EPILOGUES`): each column chunk
    of the reduced y, once final on this core, gives r = bf16(res + y) and
    its rows' f32 sums of squares, so the add runs under the all-gather of
    the chunks still in flight; "stats" returns (r, inverse RMS [m, 1]),
    "norm" (normed, r) with normed = bf16(f32(r) * inv * w). res stays in
    HBM (`_res_hbm`) and is DMAd chunk by chunk into r's buffer under the
    reduce-scatter, so the kernel neither copies it in before its body nor
    holds a VMEM window for it.

    ``k_in`` (with "norm" or "stats"): x is [m, k_in] bf16 rows whose projection
    bf16(x @ bf16(wo)) * so (e4m3 wo [k_in, h], bf16 column scales so) is
    the partial sum, computed here, all of it, before the entry barrier's
    wait (under its round trip), the sibling's chunks first.

    ``q_cols`` (with "stats"): the epilogue also projects the normalized rows,
    returning (bf16(f32 rows' projection * inv) * sq, r) for g [h] (f32 norm
    weight), e4m3 wq [h, q_cols] and bf16 column scales sq: each column chunk
    of bf16(r * g), once final, is contracted with its rows of wq into an f32
    accumulator (this core's half while the sibling's is in flight), and the
    rows' inverse RMS scales the sum at the end. The normalize-then-round of
    a separate norm is replaced by round-then-scale (one bf16 rounding of the
    same row, before instead of after the inverse RMS): not bitwise with it.

    ``wire`` "e4m3" (modes e4m3 / e4m3rs): the same with a float8_e4m3fn
    payload (`quantize(..., "e4m3")`) in place of int8, epilogues included:
    y is computed by the same code either way, so an epilogue's r is the
    bits of the unfused e4m3 all-reduce followed by the add.

    ``table``: the flattened `layout_table`, compiled in as `_call`'s is
    (the kernel takes rank and no table operand)."""
    if wire not in ("i8", "e4m3"):
        raise ValueError(f"tp_all_reduce_rh: wire {wire!r} not in i8, e4m3")
    if xchg and wire != "e4m3":
        raise ValueError("tp_all_reduce_rh: payload xchg requires wire='e4m3'")
    if k_in and epi not in EPILOGUES:
        raise ValueError("tp_all_reduce_rh: the projection prologue needs an epilogue")
    if q_cols and epi != "stats":
        raise ValueError("tp_all_reduce_rh: the projection epilogue needs epi='stats'")
    if k_in and q_cols:
        raise ValueError("tp_all_reduce_rh: one projection per call (k_in or q_cols)")
    if qkv_overlap and not (q_ag and q_cols):
        raise ValueError(
            "tp_all_reduce_rh: qkv_overlap requires q_ag and q_cols"
        )
    w = h // _N
    parts = parts_for(w, parts)
    wp = w // parts
    rb = 64 if m % 64 == 0 else (32 if m % 32 == 0 else 16)  # epilogue row block
    # Epilogues without the projection keep acc's summation order (ORDER,
    # then SIBORDER) while this core's half lands early (`land`).
    stash_sums = q_ag and epi is not None and not q_cols
    nb = 32 if m % 32 == 0 else 16  # norm pass row block (full rows)
    ag_slots = 2 if xchg else 4

    def kernel(rank_ref, x_ref, *refs):
        tab_ref = _CodeTable(table)
        res_ref = w_ref = n_out = r_out = inv_out = acc = res_sem = stash = None
        r_v = r_sem = None
        if stash_sums:
            *refs, stash = refs
        if epi == "norm":
            *refs, r_v, r_sem = refs
        if epi is not None:
            *refs, res_sem = refs
        if k_in and epi == "norm":
            (wo_ref, so_ref, res_ref, w_ref, n_out, r_out, xp_ref, y_ref, acc,
             *refs) = refs
        elif k_in:
            (wo_ref, so_ref, res_ref, r_out, inv_out, xp_ref, y_ref, acc,
             *refs) = refs
        elif q_cols:
            (res_ref, g_ref, wq_hbm, sq_ref, r_out, q_out, y_ref, acc, qacc, wq_ref,
             wq_sem, *refs) = refs
        elif epi == "stats":
            res_ref, r_out, inv_out, y_ref, acc, *refs = refs
        elif epi == "norm":
            res_ref, w_ref, n_out, r_out, y_ref, acc, *refs = refs
        else:
            y_ref, *refs = refs
        s3_keep = None
        if xchg:
            (s2_src_q, s2_src_s, s2_keep, s2_in_q, s2_in_s, s3_src_q, s3_src_s,
             s3_in_q, s3_in_s, *rest) = refs
            if q_ag:
                (red_q, red_s, red2_q, red2_s, s3_src2_q, s3_src2_s, s3_in2_q,
                 s3_in2_s, agq, ags, *sems) = rest
            else:
                (red, red2, s3_src2_q, s3_src2_s, s3_in2_q, s3_in2_s, *sems) = rest
            (s1_send, s1_recv, s2_send, s2_recv, s3_send, s3_recv, x_send, x_recv,
             ag_send, ag_recv, agq_recv) = sems
        else:
            (s2_src_q, s2_src_s, s2_keep, s2_in_q, s2_in_s, s3_src_q, s3_src_s,
             s3_keep, s3_in_q, s3_in_s, *rest) = refs
            if q_ag:
                red_q, red_s, agq, ags, *sems = rest
            else:
                red, *sems = rest
            (s1_send, s1_recv, s2_send, s2_recv, s3_send, s3_recv, ag_send, ag_recv,
             agq_recv) = sems
        me = rank_ref[0]
        sib = tab_ref[SIB, me]
        p2 = tab_ref[P2, me]
        p3 = tab_ref[P3, me]
        own = tab_ref[OWN, me]
        p3own = tab_ref[P3OWN, me]

        if q_cols:
            # The projection's weight streams in from HBM under the
            # reduce-scatter (ICI-bound), as XLA's prefetch for a separate
            # projection call would.
            wq_copy = pltpu.make_async_copy(wq_hbm, wq_ref, wq_sem)
            wq_copy.start()
        # Weighted entry barrier as in `_rh_stages`: each partner is waited for
        # right before the first write to it, so stage 1 runs over d2d while
        # p2's and p3's signals are still crossing ICI.
        barrier = pltpu.get_barrier_semaphore()
        for d, inc in ((sib, _SIB_SIGNAL), (p2, _P2_SIGNAL), (p3, _P3_SIGNAL)):
            pl.semaphore_signal(barrier, inc=inc, device_id=(d,), device_id_type=_MESH)
        if not k_in:
            pl.semaphore_wait(barrier, _SIB_SIGNAL)

        def col(ref, k, p):
            return ref.at[:, pl.ds(pl.multiple_of(k * w + p * wp, wp), wp)]

        def part(ref, p):
            return ref.at[:, pl.ds(p * wp, wp)]

        def remote(src, dst, ssem, rsem, dev):
            c = pltpu.make_async_remote_copy(src, dst, ssem, rsem, device_id=(dev,),
                                             device_id_type=_MESH)
            c.start()
            return c

        def wait(ref, sem):
            pltpu.make_async_copy(ref, ref, sem).wait_recv()

        def project(k):
            """Column chunk k of the partial sum, into xp_ref (`widen_matmul`'s
            block math: the dot rounds to bf16 before the column scale)."""
            for b in range(w // PROJ_COLS):
                c = pl.ds(pl.multiple_of(k * w + b * PROJ_COLS, PROJ_COLS), PROJ_COLS)
                wb = wo_ref[:, c].astype(BF16)
                yb = jnp.dot(x_ref[...], wb, preferred_element_type=F32)
                xp_ref[:, c] = yb.astype(BF16) * so_ref[:, c]

        def put_q(v, qref, sref, p):
            q, s = quantize(v, wire)
            part(qref, p)[...] = q
            part(sref, p)[...] = s
            return q, s

        def get_q(qref, sref, p):
            return dequantize(part(qref, p)[...], part(sref, p)[...])

        def sym_deq_add(ql, sl, qp, sp, p):
            """Order quantized `(q, s)` pairs by rank (`min(me, p3)` first)
            before `dequantize` so both `me` and `p3` pass identical operand
            positions into any FMA contraction (0-bit rank divergence)."""
            first_l = me < p3
            ql_p, sl_p = part(ql, p)[...], part(sl, p)[...]
            qp_p, sp_p = part(qp, p)[...], part(sp, p)[...]
            qa = jnp.where(first_l, ql_p, qp_p)
            sa = jnp.where(first_l, sl_p, sp_p)
            qb = jnp.where(first_l, qp_p, ql_p)
            sb = jnp.where(first_l, sp_p, sl_p)
            return dequantize(qa, sa) + dequantize(qb, sb)

        # r's VMEM buffer: norm's r is res's HBM buffer (aliased), written
        # back per column part once final; stats' r is its VMEM output.
        r_buf = r_v if epi == "norm" else r_out

        def res_copy(k):
            """Chunk k of res (HBM) into r_buf, where `fin` adds y in place."""
            c = pl.ds(pl.multiple_of(k * w, w), w)
            return pltpu.make_async_copy(res_ref.at[:, c], r_buf.at[:, c],
                                         res_sem.at[k])

        def r_copy(k, p):
            c = pl.ds(pl.multiple_of(k * w + p * wp, wp), wp)
            return pltpu.make_async_copy(r_v.at[:, c], r_out.at[:, c], r_sem.at[k, p])

        def fin(k, p, sums=None):
            """r and the row sums of squares of column part p of chunk k, added
            to acc, or with ``sums`` written there (acc adds them later)."""
            c = pl.ds(pl.multiple_of(k * w + p * wp, wp), wp)
            if p == 0:
                res_copy(k).wait()

            def block(b, carry):
                rows = pl.ds(pl.multiple_of(b * rb, rb), rb)
                r = (
                    r_buf[rows, c].astype(F32) + y_ref[rows, c].astype(F32)
                ).astype(BF16)
                r_buf[rows, c] = r
                sq = jnp.square(r.astype(F32))
                s = sq[:, :_LANES]
                for t in range(1, wp // _LANES):
                    s = s + sq[:, t * _LANES:(t + 1) * _LANES]
                if sums is None:
                    acc[rows, :] = acc[rows, :] + s
                else:
                    sums[rows, :] = s
                return carry

            lax.fori_loop(0, m // rb, block, 0)
            if epi == "norm":
                r_copy(k, p).start()

        def project_chunk(k):
            """qacc += bf16(r * g)[:, chunk k] @ bf16(wq[chunk k rows]), in
            PROJ_COLS output blocks (with a trailing 128-lane block when
            q_cols is not a multiple of PROJ_COLS, e.g. 2688 with
            dcp_group_kv_proj; chunks in the order they are final here,
            as the row sums of squares are)."""
            c = pl.ds(pl.multiple_of(k * w, w), w)
            xg = (r_out[:, c].astype(F32) * g_ref[:, c]).astype(BF16)
            for c0 in range(0, q_cols, PROJ_COLS):
                width = min(PROJ_COLS, q_cols - c0)
                cols = pl.ds(c0, width)
                wb = wq_ref[c, cols].astype(BF16)
                qacc[:, cols] += jnp.dot(xg, wb, preferred_element_type=F32)

        land_early = q_ag and epi is not None

        def land(k, slot=None, previous=None, *, last=False):
            """With land_early: chunk k of this core's half is final here, so
            its add (and projection) run before the next chunk's wait. With
            stash_sums, `slot` parks the row sums of a chunk that lands ahead
            of its turn in acc's ORDER-order summation (`add_stash`). With
            `qkv_overlap`, lag each local projection by one chunk so the next
            all-gather remote DMA starts before the MXU dot."""
            if qkv_overlap and previous is not None:
                project_chunk(previous)
            for p in range(parts):
                fin(k, p, None if slot is None else stash.at[slot, p])
            if q_cols and (not qkv_overlap or last):
                project_chunk(k)

        def land_sib(k):
            """Chunk k of the sibling's half (bf16): its wait, add and projection."""
            for p in range(parts):
                wait(col(y_ref, k, p), ag_recv.at[k, p])
                if epi is not None:
                    fin(k, p)
            if q_cols:
                project_chunk(k)

        def add_stash():
            """acc += the parked sums of ORDER[2] (p3own), then ORDER[3] (own):
            the f32 summation order of the add after the whole half lands."""
            def block(b, carry):
                rows = pl.ds(pl.multiple_of(b * rb, rb), rb)
                a = acc[rows, :]
                for slot in range(2):
                    for p in range(parts):
                        a = a + stash[slot, p, rows, :]
                acc[rows, :] = a
                return carry

            lax.fori_loop(0, m // rb, block, 0)

        def inv_rows(rows):
            ms = jnp.sum(acc[rows, :], axis=-1, keepdims=True) / F32(h)
            return lax.rsqrt(ms + F32(eps))

        xs_ref = xp_ref if k_in else x_ref  # this core's partial sum
        if k_in:
            # The whole projection runs under the entry barrier's round trip
            # (the sibling's chunks first, the order they leave in).
            for i in range(4):
                project(tab_ref[SIBORDER + i, me])
            for i in range(4):
                project(tab_ref[ORDER + i, me])
            pl.semaphore_wait(barrier, _SIB_SIGNAL)
        sends = []
        # Stage 1 lands in the sibling's y, in the columns of the chunk: they
        # take the chunk's final value only after the reduce-scatter.
        for i in range(4):
            k = tab_ref[SIBORDER + i, me]
            for p in range(parts):
                sends.append(remote(col(xs_ref, k, p), col(y_ref, k, p),
                                    s1_send.at[i, p], s1_recv.at[lax.rem(k, 4), p], sib))
        if epi is not None:
            # This core's half, then the sibling's, behind the stage-1 sends.
            for order in (ORDER, SIBORDER):
                for i in range(4):
                    res_copy(tab_ref[order + i, me]).start()
            acc[...] = jnp.zeros(acc.shape, F32)
        if q_cols:
            qacc[...] = jnp.zeros(qacc.shape, F32)
        for i in range(4):
            k = tab_ref[ORDER + i, me]
            j = lax.rem(k, 4)
            for p in range(parts):
                wait(col(y_ref, k, p), s1_recv.at[j, p])
                c = pl.ds(pl.multiple_of(k * w + p * wp, wp), wp)
                v = xs_ref[:, c].astype(F32) + y_ref[:, c].astype(F32)
                if i < 2:
                    put_q(v, s2_src_q.at[i], s2_src_s.at[i], p)
                    if i == 0 and p == 0:
                        pl.semaphore_wait(barrier, _P2_SIGNAL)
                    s = lax.rem(k, 2)
                    sends.append(remote(part(s2_src_q.at[i], p), part(s2_in_q.at[s], p),
                                        s2_send.at[i, 0, p], s2_recv.at[s, 0, p], p2))
                    sends.append(remote(part(s2_src_s.at[i], p), part(s2_in_s.at[s], p),
                                        s2_send.at[i, 1, p], s2_recv.at[s, 1, p], p2))
                else:
                    part(s2_keep.at[lax.rem(k, 2)], p)[...] = v
        for idx, k in enumerate((p3own, own)):
            s = lax.rem(k, 2)
            for p in range(parts):
                wait(part(s2_in_q.at[s], p), s2_recv.at[s, 0, p])
                wait(part(s2_in_s.at[s], p), s2_recv.at[s, 1, p])
                v = (s2_keep[s, :, pl.ds(p * wp, wp)]
                     + get_q(s2_in_q.at[s], s2_in_s.at[s], p))
                if idx == 0:
                    put_q(v, s3_src_q, s3_src_s, p)
                    if p == 0:
                        pl.semaphore_wait(barrier, _P3_SIGNAL)
                    sends.append(remote(part(s3_src_q, p), part(s3_in_q, p),
                                        s3_send.at[0, p], s3_recv.at[0, p], p3))
                    sends.append(remote(part(s3_src_s, p), part(s3_in_s, p),
                                        s3_send.at[1, p], s3_recv.at[1, p], p3))
                elif xchg:
                    put_q(v, s3_src2_q, s3_src2_s, p)
                    sends.append(remote(part(s3_src2_q, p), part(s3_in2_q, p),
                                        x_send.at[0, p], x_recv.at[0, p], p3))
                    sends.append(remote(part(s3_src2_s, p), part(s3_in2_s, p),
                                        x_send.at[1, p], x_recv.at[1, p], p3))
                else:
                    part(s3_keep, p)[...] = v
        for p in range(parts):
            wait(part(s3_in_q, p), s3_recv.at[0, p])
            wait(part(s3_in_s, p), s3_recv.at[1, p])
            if xchg:
                v = sym_deq_add(s3_src2_q, s3_src2_s, s3_in_q, s3_in_s, p)
            else:
                v = s3_keep[:, pl.ds(p * wp, wp)] + get_q(s3_in_q, s3_in_s, p)
            if q_ag:
                q_red, s_red = put_q(v, red_q, red_s, p)
                col(y_ref, own, p)[...] = dequantize(q_red, s_red).astype(BF16)
                slot = lax.rem(own, ag_slots)
                ag_devs = ((1, p2),) if xchg else ((0, p3), (1, p2))
                for a, dev in ag_devs:
                    sends.append(remote(part(red_q, p), part(agq.at[slot], p),
                                        ag_send.at[2 * a, p], agq_recv.at[slot, 0, p], dev))
                    sends.append(remote(part(red_s, p), part(ags.at[slot], p),
                                        ag_send.at[2 * a + 1, p], agq_recv.at[slot, 1, p], dev))
                sends.append(remote(col(y_ref, own, p), col(y_ref, own, p), ag_send.at[4, p],
                                    ag_recv.at[own, p], sib))
            else:
                part(red, p)[...] = v.astype(BF16)
                col(y_ref, own, p)[...] = v.astype(BF16)
                ag_devs = ((1, p2), (2, sib)) if xchg else ((0, p3), (1, p2), (2, sib))
                for a, dev in ag_devs:
                    sends.append(remote(part(red, p), col(y_ref, own, p), ag_send.at[a, p],
                                        ag_recv.at[own, p], dev))
        if land_early:
            if q_cols and not qkv_overlap:
                wq_copy.wait()
            land(own, 1 if stash_sums else None)
        if q_ag:
            if q_cols and qkv_overlap:
                # Sibling's own chunk crosses D2D only: land and project it
                # while p3's chunk is still crossing ICI.
                wq_copy.wait()
                land_sib(tab_ref[SIBORDER + 3, me])
            # p3's chunk (payload): with xchg, sum locally (rank-symmetric f32
            # add matching p3) and send straight to p2 and sib without waiting
            # for p3's all-gather hop.
            slot = lax.rem(p3own, ag_slots)
            for p in range(parts):
                got = col(y_ref, p3own, p)
                if xchg:
                    wait(part(s3_in2_q, p), x_recv.at[0, p])
                    wait(part(s3_in2_s, p), x_recv.at[1, p])
                    v2 = sym_deq_add(s3_src_q, s3_src_s, s3_in2_q, s3_in2_s, p)
                    q_red2, s_red2 = put_q(v2, red2_q, red2_s, p)
                    got[...] = dequantize(q_red2, s_red2).astype(BF16)
                    sends.append(remote(part(red2_q, p), part(agq.at[slot], p),
                                        ag_send.at[5, p], agq_recv.at[slot, 0, p], p2))
                    sends.append(remote(part(red2_s, p), part(ags.at[slot], p),
                                        ag_send.at[6, p], agq_recv.at[slot, 1, p], p2))
                    sends.append(remote(got, got, ag_send.at[7, p],
                                        ag_recv.at[p3own, p], sib))
                else:
                    wait(part(agq.at[slot], p), agq_recv.at[slot, 0, p])
                    wait(part(ags.at[slot], p), agq_recv.at[slot, 1, p])
                    got[...] = get_q(agq.at[slot], ags.at[slot], p).astype(BF16)
                    sends.append(remote(part(agq.at[slot], p), part(agq.at[slot], p),
                                        ag_send.at[5, p], agq_recv.at[slot, 0, p], p2))
                    sends.append(remote(part(ags.at[slot], p), part(ags.at[slot], p),
                                        ag_send.at[6, p], agq_recv.at[slot, 1, p], p2))
                    sends.append(remote(got, got, ag_send.at[7, p],
                                        ag_recv.at[p3own, p], sib))
            if land_early:
                land(p3own, 0 if stash_sums else None, own)
            if q_cols and not qkv_overlap:
                # Sibling's own chunk, sent before its p3own.
                land_sib(tab_ref[SIBORDER + 3, me])
            previous = p3own
            for i in range(2):  # p2's owned chunk and its p3's (int8/fp8)
                k = tab_ref[ORDER + i, me]
                slot = lax.rem(k, ag_slots)
                for p in range(parts):
                    wait(part(agq.at[slot], p), agq_recv.at[slot, 0, p])
                    wait(part(ags.at[slot], p), agq_recv.at[slot, 1, p])
                    got = col(y_ref, k, p)
                    got[...] = get_q(agq.at[slot], ags.at[slot], p).astype(BF16)
                    sends.append(remote(got, got, ag_send.at[8 + i, p], ag_recv.at[k, p], sib))
                if land_early:
                    land(k, None, previous, last=(i == 1))
                    previous = k
            if stash_sums:
                add_stash()
        else:
            for p in range(parts):
                got = col(y_ref, p3own, p)
                if xchg:
                    wait(part(s3_in2_q, p), x_recv.at[0, p])
                    wait(part(s3_in2_s, p), x_recv.at[1, p])
                    v2 = sym_deq_add(
                        s3_src_q, s3_src_s, s3_in2_q, s3_in2_s, p
                    ).astype(BF16)
                    part(red2, p)[...] = v2
                    got[...] = v2
                    sends.append(remote(part(red2, p), got, ag_send.at[3, p],
                                        ag_recv.at[p3own, p], p2))
                    sends.append(remote(part(red2, p), got, ag_send.at[4, p],
                                        ag_recv.at[p3own, p], sib))
                else:
                    wait(got, ag_recv.at[p3own, p])
                    sends.append(remote(got, got, ag_send.at[3, p],
                                        ag_recv.at[p3own, p], p2))
                    sends.append(remote(got, got, ag_send.at[4, p],
                                        ag_recv.at[p3own, p], sib))
            for i in range(2):
                k = tab_ref[ORDER + i, me]
                for p in range(parts):
                    got = col(y_ref, k, p)
                    wait(got, ag_recv.at[k, p])
                    sends.append(remote(got, got, ag_send.at[5 + i, p], ag_recv.at[k, p], sib))
        if epi is not None and not land_early:
            # This core's half is final; its add runs while the sibling's
            # half is still in flight.
            if q_cols:
                wq_copy.wait()
            for i in range(4):
                k = tab_ref[ORDER + i, me]
                for p in range(parts):
                    fin(k, p)
                if q_cols:
                    project_chunk(k)
        # The sibling's half (bf16), with the projection in the order the
        # sibling sends it (its own chunk, its p3own, then its p2's two), so
        # each chunk's projection runs while the next is in flight; the
        # other epilogues keep acc's SIBORDER summation order.
        for i in (2, 0, 1) if q_cols and q_ag else (3, 2, 0, 1) if q_cols else range(4):
            land_sib(tab_ref[SIBORDER + i, me])
        if q_cols:
            for b in range(m // rb):
                rows = pl.ds(b * rb, rb)
                inv = inv_rows(rows)
                for c0 in range(0, q_cols, PROJ_COLS):
                    width = min(PROJ_COLS, q_cols - c0)
                    cols = pl.ds(c0, width)
                    q_out[rows, cols] = ((qacc[rows, cols] * inv).astype(BF16)
                                         * sq_ref[:, cols])
        elif epi == "stats":
            for b in range(m // rb):
                rows = pl.ds(b * rb, rb)
                inv_out[rows, :] = inv_rows(rows)
        elif epi == "norm":
            def norm_block(b, carry):
                rows = pl.ds(pl.multiple_of(b * nb, nb), nb)
                inv = inv_rows(rows)
                # One column chunk at a time: the whole row in f32 spills.
                for k in range(_N):
                    c = pl.ds(k * w, w)
                    rf = r_v[rows, c].astype(F32)
                    n_out[rows, c] = (rf * inv * w_ref[0:1, c]).astype(BF16)
                return carry

            lax.fori_loop(0, m // nb, norm_block, 0)
            for k in range(_N):
                for p in range(parts):
                    r_copy(k, p).wait()
        for c in sends:
            c.wait_send()

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    scratch = _q_scratch(m, h, parts, q_ag, epi, k_in, q_cols, wire, xchg=xchg)
    out = jax.ShapeDtypeStruct((m, h), BF16)
    if epi == "stats":
        in_specs, out_specs = [vmem, hbm], (vmem, vmem)
        out_shapes = (out, jax.ShapeDtypeStruct((m, 1), F32))
    elif epi == "norm":  # r takes res's HBM buffer (aliases below)
        in_specs = [vmem, hbm, vmem]
        out_specs = (vmem, pl.BlockSpec(memory_space=pl.ANY))
        out_shapes = (out, out)
    else:
        in_specs, out_specs, out_shapes = [vmem], vmem, out
    if k_in:
        in_specs = in_specs[:1] + [vmem, vmem] + in_specs[1:]  # x, wo, so, ...
    if q_cols:  # x, res (HBM), g, wq (HBM), sq -> r, q
        in_specs = [vmem, hbm, vmem, pl.BlockSpec(memory_space=pl.ANY), vmem]
        out_shapes = (out, jax.ShapeDtypeStruct((m, q_cols), BF16))
    # norm: r overwrites res in place (operands: rank, x / heads, [wo, so], res, w).
    aliases = {(4 if k_in else 2): 1} if epi == "norm" else {}
    return pl.pallas_call(
        kernel,
        out_shape=out_shapes,
        input_output_aliases=aliases,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=(
                q_scoped_bytes(scratch, m, h, k_in, q_cols) if epi is not None
                else q_vmem_bytes(m, h, q_ag, parts=parts, xchg=xchg) + (4 << 20)),
            # As `_call` with its table compiled in: every DMA offset comes
            # from the validated table and every DMA is waited.
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        cost_estimate=(
            _q_estimate(m, h, k_in, q_cols) if estimate else None
        ),
        name=(f"tp_all_reduce_rh_{wire}{'' if q_ag else 'rs'}"
              f"{'_proj' if k_in or q_cols else ''}"
              f"{'_ol' if qkv_overlap else ''}"
              f"{'_' + epi if epi else ''}{'_x' if xchg else ''}"
              f"-m_{m}-h_{h}-p_{parts}"),
    )


# The fastest transport and column parts of the bf16 / f32 all-reduce by
# hidden size and row range: (lo, hi, xchg, parts). Measured standalone on the
# 8 cores of a tpu7x 2x2x1 with the served LIBTPU flags, bf16[rows, 6144], us
# per call (default transport, 2 parts -> this plan): 96 rows 19.4-20.2 ->
# 18.2-19.0, 128 23.5-23.9 -> 21.2-21.6, 160 26.8-27.1 -> 23.1, 192 29.0-30.2
# -> 25.8-26.9, 224 32.6-33.5 -> 29.8-30.3, 256 35.6-36.6 -> 32.5-33.0,
# 512 61.7-62.3 -> 59.8-60.3. Rows outside every range keep the default
# transport and the caller's parts; every transport gives the same bits.
# Tuned on that slice and flag set, in mode bf16 (mode f32 inherits it
# unmeasured).
PLANS: dict[int, tuple[tuple[int, int, bool, int], ...]] = {
    6144: ((96, 223, True, 3), (224, 512, True, 2)),
}


def planned(rows: int, plan) -> tuple[bool, int] | None:
    """(xchg, parts) of the first plan entry whose row range holds rows."""
    return next(((x, p) for lo, hi, x, p in plan if lo <= rows <= hi), None)


def _flat(tab: np.ndarray) -> tuple[int, ...]:
    """`layout_table` as `_call_q`'s compile-time table (`_CodeTable`)."""
    return tuple(int(v) for v in np.asarray(tab).ravel())


def _res_hbm(res: jax.Array) -> jax.Array:
    """The residual of `_call_q`'s epilogues, kept in HBM: the kernel DMAs it
    in under the reduce-scatter (a VMEM operand an HBM-placed residual would
    be copied in before the kernel's body)."""
    return pltpu.with_memory_space_constraint(res.astype(BF16), pltpu.HBM)


def _wq_hbm(wq: jax.Array) -> jax.Array:
    """The stats epilogue's projection weight, kept in HBM: the kernel copies
    it into its scratch under the reduce-scatter (`_call_q`'s q_cols). Left
    to XLA, a call whose scoped VMEM leaves room gets the weight prefetched
    into VMEM first, and that copy's wait is exposed before the call."""
    return pltpu.with_memory_space_constraint(wq, pltpu.HBM)


def all_reduce(x: jax.Array, rank: jax.Array, tab: np.ndarray, mode: str = "f32",
               parts: int = 1, estimate: bool = False,
               q_group_min_rows: int | None = None, xchg: bool = False) -> jax.Array:
    """Sum of bf16 x [rows, hidden] over the 8 cores; call under shard_map
    over the 1-D mesh whose order `tab` (layout_table) describes. rank (int32,
    one element) is this device's mesh index. Needs supported(rows, hidden).
    The payload modes (i8 / i8rs / e4m3 / e4m3rs) need
    q_supported(rows, q_group_min_rows) too; other rows run mode bf16.
    estimate: give the call `tp_all_reduce.cost_estimate` (scheduling
    metadata only; the payload modes too). xchg: the bf16 / f32 call and the
    float8_e4m3fn payload modes (e4m3 / e4m3rs) exchange both partials at the
    third level (`_rh_stages` / `sym_deq_add`); the int8 payload modes ignore
    it."""
    if mode not in MODES:
        raise ValueError(f"tp_all_reduce_rh mode {mode!r} not in {MODES}")
    rows, hidden = x.shape
    if not supported(rows, hidden):
        raise ValueError(f"tp_all_reduce_rh: unsupported shape {x.shape}")
    r = rank.reshape(1).astype(jnp.int32)
    if mode in PAYLOAD_MODES:
        if q_supported(rows, q_group_min_rows):
            return _call_q(
                rows, hidden, parts, _q_ag(mode), estimate=estimate,
                wire=_wire(mode), table=_flat(tab),
                xchg=(xchg and mode in F8_MODES),
            )(r, x)
        mode = "bf16"
    return _call(
        rows, hidden, mode, parts, False, 0.0, estimate, xchg, _flat(tab)
    )(r, x)


def all_reduce_add_norm(x: jax.Array, res: jax.Array, w: jax.Array, rank: jax.Array,
                        tab: np.ndarray, eps: float, mode: str = "f32",
                        parts: int = 1, q_group_min_rows: int | None = None,
                        estimate: bool = False,
                        xchg: bool = False) -> tuple[jax.Array, jax.Array]:
    """(normed, r): r = bf16(res + all_reduce(x)), normed = RMSNorm(r) * w
    (f32 math, rounded to bf16), in one Pallas call. The payload modes run
    `_call_q`'s "norm" epilogue where q_supported (else mode bf16, as
    `all_reduce` does), whose call states its duration with ``estimate``.
    xchg: third-level bidirectional exchange (`_rh_stages` for bf16/f32 and
    `sym_deq_add` for e4m3/e4m3rs; int8 modes ignore it)."""
    if mode not in MODES:
        raise ValueError(f"tp_all_reduce_rh add_norm mode {mode!r} not in {MODES}")
    rows, hidden = x.shape
    if not supported(rows, hidden):
        raise ValueError(f"tp_all_reduce_rh: unsupported shape {x.shape}")
    if mode in PAYLOAD_MODES:
        if q_supported(rows, q_group_min_rows):
            return _call_q(
                rows, hidden, parts, _q_ag(mode), "norm", float(eps), estimate,
                wire=_wire(mode), table=_flat(tab),
                xchg=(xchg and mode in F8_MODES),
            )(
                rank.reshape(1).astype(jnp.int32), x, _res_hbm(res),
                w.reshape(1, hidden).astype(F32))
        mode = "bf16"
    return _call(
        rows, hidden, mode, parts, True, float(eps), estimate, xchg, _flat(tab)
    )(
        rank.reshape(1).astype(jnp.int32), x, res.astype(BF16),
        w.reshape(1, hidden).astype(F32))


def proj_supported(rows: int, hidden: int, k_in: int, mode: str,
                   q_group_min_rows: int | None = None) -> bool:
    """Whether `all_reduce_proj_add_norm` takes [rows, k_in] rows into
    [rows, hidden]: a payload mode on rows it takes, whole projection blocks
    per column chunk."""
    return (mode in PAYLOAD_MODES and supported(rows, hidden)
            and q_supported(rows, q_group_min_rows)
            and (hidden // _N) % PROJ_COLS == 0 and k_in % _LANES == 0)


def all_reduce_proj_add_norm(a: jax.Array, wo: jax.Array, so: jax.Array, res: jax.Array,
                             w: jax.Array, rank: jax.Array, tab: np.ndarray, eps: float,
                             mode: str = "i8", parts: int = 1,
                             q_group_min_rows: int | None = None,
                             estimate: bool = False,
                             xchg: bool = False) -> tuple[jax.Array, jax.Array]:
    """`all_reduce_add_norm` of x = bf16(a @ bf16(wo)) * so (a [rows, k_in]
    bf16, wo e4m3 [k_in, hidden], so [hidden] power-of-two column scales:
    `widen_matmul`'s product, bit for bit), with the projection in the same
    Pallas call, under the entry barrier's round trip.
    Needs proj_supported."""
    rows, k_in = a.shape
    hidden = wo.shape[1]
    if not proj_supported(rows, hidden, k_in, mode, q_group_min_rows):
        raise ValueError(f"tp_all_reduce_rh proj_add_norm: mode {mode!r}, "
                         f"rows {rows}, k_in {k_in}, hidden {hidden}")
    call = _call_q(rows, hidden, parts, _q_ag(mode), "norm", float(eps), estimate,
                   k_in, wire=_wire(mode), table=_flat(tab),
                   xchg=(xchg and mode in F8_MODES))
    return call(
        rank.reshape(1).astype(jnp.int32), a.astype(BF16), wo,
        so.reshape(1, hidden).astype(BF16), _res_hbm(res),
        w.reshape(1, hidden).astype(F32))


def all_reduce_proj_add_stats(a: jax.Array, wo: jax.Array, so: jax.Array, res: jax.Array,
                              rank: jax.Array, tab: np.ndarray, eps: float,
                              mode: str = "e4m3", parts: int = 1,
                              q_group_min_rows: int | None = None,
                              estimate: bool = False,
                              xchg: bool = False) -> tuple[jax.Array, jax.Array]:
    """`all_reduce_add_stats` of x = bf16(a @ bf16(wo)) * so (the projection
    of `all_reduce_proj_add_norm`, in the same Pallas call under the entry
    barrier's round trip): (r, inv_rms [rows]). Needs proj_supported."""
    rows, k_in = a.shape
    hidden = wo.shape[1]
    if not proj_supported(rows, hidden, k_in, mode, q_group_min_rows):
        raise ValueError(f"tp_all_reduce_rh proj_add_stats: mode {mode!r}, "
                         f"rows {rows}, k_in {k_in}, hidden {hidden}")
    call = _call_q(rows, hidden, parts, _q_ag(mode), "stats", float(eps), estimate,
                   k_in, wire=_wire(mode), table=_flat(tab),
                   xchg=(xchg and mode in F8_MODES))
    r, inv = call(rank.reshape(1).astype(jnp.int32), a.astype(BF16), wo,
                  so.reshape(1, hidden).astype(BF16), _res_hbm(res))
    return r, inv.reshape(rows)


def stats_proj_supported(rows: int, hidden: int, n_out: int, mode: str,
                         q_group_min_rows: int | None = None) -> bool:
    """Whether `all_reduce_add_norm_proj` takes [rows, hidden] into an
    n_out-column projection: the stats epilogue's rows, whole lane blocks."""
    return (mode in PAYLOAD_MODES and supported(rows, hidden)
            and q_supported(rows, q_group_min_rows)
            and n_out > 0 and n_out % _LANES == 0)


def all_reduce_add_norm_proj(x: jax.Array, res: jax.Array, g: jax.Array,
                             wq: jax.Array, sq: jax.Array, rank: jax.Array,
                             tab: np.ndarray, eps: float,
                             mode: str = "i8", parts: int = 1,
                             q_group_min_rows: int | None = None,
                             estimate: bool = False, xchg: bool = False,
                             qkv_overlap: bool = False) -> tuple[jax.Array, jax.Array]:
    """(q, r): r = bf16(res + all_reduce(x)) and the projection of its
    RMS-normalized rows (norm weight g [hidden], f32): q =
    bf16((bf16(f32(r) * g) @ bf16(wq)) * inv_rms) * sq for an e4m3 wq [hidden,
    n] with bf16 column scales sq [n], in one Pallas call (`_call_q`'s q_cols:
    rounds bf16(r * g) before the inverse RMS where a separate norm rounds
    after it). Needs stats_proj_supported."""
    rows, hidden = x.shape
    n_out = wq.shape[1]
    if not stats_proj_supported(rows, hidden, n_out, mode, q_group_min_rows):
        raise ValueError(f"tp_all_reduce_rh add_norm_proj: mode {mode!r}, "
                         f"rows {rows}, hidden {hidden}, n {n_out}")
    call = _call_q(rows, hidden, parts, _q_ag(mode), "stats", float(eps), estimate,
                   q_cols=n_out, wire=_wire(mode), table=_flat(tab),
                   xchg=(xchg and mode in F8_MODES), qkv_overlap=qkv_overlap)
    r, q = call(rank.reshape(1).astype(jnp.int32), x,
                _res_hbm(res), g.reshape(1, hidden).astype(F32), _wq_hbm(wq),
                sq.reshape(1, n_out).astype(BF16))
    return q, r


def all_reduce_add_stats(x: jax.Array, res: jax.Array, rank: jax.Array, tab: np.ndarray,
                         eps: float, mode: str = "i8", parts: int = 1,
                         q_group_min_rows: int | None = None,
                         estimate: bool = False,
                         xchg: bool = False) -> tuple[jax.Array, jax.Array]:
    """(r, inv_rms): r = bf16(res + all_reduce(x)) and its rows' inverse RMS
    rsqrt(mean(f32(r)^2) + eps) [rows] (f32), in one Pallas call: what a
    consumer that normalizes in its own kernel takes. The payload modes on
    q_supported rows only."""
    rows, hidden = x.shape
    if mode not in PAYLOAD_MODES or not supported(rows, hidden) or not q_supported(
            rows, q_group_min_rows):
        raise ValueError(f"tp_all_reduce_rh add_stats: mode {mode!r}, shape {x.shape}")
    r, inv = _call_q(rows, hidden, parts, _q_ag(mode), "stats", float(eps), estimate,
                     wire=_wire(mode), table=_flat(tab),
                     xchg=(xchg and mode in F8_MODES))(
        rank.reshape(1).astype(jnp.int32), x, _res_hbm(res))
    return r, inv.reshape(rows)


def all_reduce_add_norm_mlp(x: jax.Array, res: jax.Array, w: jax.Array,
                            w_gu: jax.Array, w_dn: jax.Array, rank: jax.Array,
                            tab: np.ndarray, eps: float, act: tuple[float, float, float],
                            mode: str = "bf16", parts: int = 1, estimate: bool = False,
                            xchg: bool = False) -> tuple[jax.Array, jax.Array]:
    """(y, r) in one Pallas call: r = bf16(res + all_reduce(x)) (mode f32 or bf16),
    normed = RMSNorm(r) * w as in `all_reduce_add_norm`, and y = the dense
    SwiGLU-OAI MLP of normed with this rank's weights, a TP partial: w_gu
    [h, 2 I] (gate columns, then up), w_dn [I, h], act = (limit, alpha,
    beta): g = min(gu[:, :I], limit), u = clip(gu[:, I:], -limit, limit), y =
    (g * sigmoid(alpha g) * (u + beta)) @ w_dn, gu and the activation rounded
    to bf16. The weights stay in HBM and stream in tiles, the first while the
    all-reduce runs. Needs mlp_slots(rows, hidden, 2 I, mode, xchg). xchg: the
    all-reduce's third-level exchange (`_rh_stages`; the same bits)."""
    rows, hidden = x.shape
    i2 = w_gu.shape[1]
    slots = mlp_slots(rows, hidden, i2, mode, xchg)
    if (mode not in ("f32", "bf16") or slots is None or w_gu.shape[0] != hidden
            or w_dn.shape != (i2 // 2, hidden)):
        raise ValueError(f"tp_all_reduce_rh add_norm_mlp: unsupported shapes {x.shape}, "
                         f"{w_gu.shape}, {w_dn.shape}")
    table = _flat(tab)
    return _call_mlp(rows, hidden, i2, mode, parts, float(eps), *slots,
                     tuple(float(a) for a in act), estimate, xchg, table)(
        rank.reshape(1).astype(jnp.int32), x, res.astype(BF16),
        w.reshape(1, hidden).astype(F32), w_gu, w_dn)


def all_reduce_add_norm_linear(x: jax.Array, res: jax.Array, w: jax.Array,
                               w_lin: jax.Array, rank: jax.Array, tab: np.ndarray,
                               eps: float, mode: str = "bf16", parts: int = 1,
                               estimate: bool = False, xchg: bool = False
                               ) -> tuple[jax.Array, jax.Array]:
    """(out, r) in one Pallas call: r = bf16(res + all_reduce(x)) (mode f32 or
    bf16), normed = RMSNorm(r) * w as in `all_reduce_add_norm`, and out =
    bf16(normed @ w_lin) (f32 over the full K) for this rank's [h, n] weight,
    which stays in HBM and streams into VMEM while the all-reduce runs. Needs
    linear_fits(rows, hidden, n, mode, xchg). xchg as in `all_reduce_add_norm_mlp`."""
    rows, hidden = x.shape
    n = w_lin.shape[1]
    if (mode not in ("f32", "bf16") or w_lin.shape[0] != hidden
            or not linear_fits(rows, hidden, n, mode, xchg)):
        raise ValueError(f"tp_all_reduce_rh add_norm_linear: unsupported shapes "
                         f"{x.shape}, {w_lin.shape}")
    table = _flat(tab)
    call = _call_linear(rows, hidden, n, mode, parts, float(eps), estimate, xchg, table)
    return call(
        rank.reshape(1).astype(jnp.int32), x, res.astype(BF16),
        w.reshape(1, hidden).astype(F32),
        # The kernel DMAs its weight tiles itself; unpinned, XLA copied the
        # whole weight into VMEM right before the call.
        pltpu.with_memory_space_constraint(w_lin, pltpu.HBM))


def all_gather(x: jax.Array, rank: jax.Array, tab: np.ndarray, parts: int = 1
               ) -> jax.Array:
    """bf16 [rows, 8 w] with chunk tab[OWN, r] (columns [k w, (k + 1) w)) from
    mesh index r's x [rows, w]: the all-gather half of the all-reduce, in its
    owned-chunk order (a caller computes the chunk it owns). Call under
    shard_map over the mesh `tab` describes; needs supported(rows, 8 w)."""
    rows, w = x.shape
    if x.dtype != BF16 or not supported(rows, _N * w):
        raise ValueError(f"tp_all_reduce_rh all_gather: unsupported {x.dtype} {x.shape}")
    return _call_ag(rows, w, parts)(rank.reshape(1).astype(jnp.int32), jnp.asarray(tab), x)
