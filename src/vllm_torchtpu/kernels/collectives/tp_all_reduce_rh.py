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
        with one f32 absmax scale per (rows / 8, lane): ~0.56x the ICI
        bytes; qar_all_reduce's precision class (~0.6-0.8% rel L2 per call),
        not bitwise with the other modes.
  i8rs  int8 on stages 2-3 only; the total is rounded to bf16 and
        all-gathered in bf16 (between bf16 and i8 in bytes and error).
  e2m1  as i8, with fp4 e2m1 codes (grid 0, .5, 1, 1.5, 2, 3, 4, 6 and a
        sign; round to nearest) and one bf16 scale (absmax / 6, rounded up)
        per (F4_GROUP_ROWS rows, lane); two codes a byte (row r and row r +
        m / 2): 0.75 bytes an element against i8's ~1.06 at 512 rows, at
        ~10% rel L2 a call (i8: ~0.8%). Decode buckets only
        (TPU_TP_PALLAS_ALL_REDUCE_RH_F4_MIN_ROWS); never the draft.
  i4    as e2m1 with int4 codes [-7, 7] (scale absmax / 7): the same bytes
        and about the same error, with a cheaper encode / decode.

Each chunk can be split in `parts` column parts so a part moves to the next
stage while later parts are still in flight; chunks are sent in the order the
receiver consumes them (the ones it forwards first).

TPU_TP_PALLAS_ALL_REDUCE_RH_ONEHOP runs the same tree in 4 dependent hops
(`_call1` / `_call1_q`): d2d reduce-scatter, one ICI round in which each core
sends each same-index peer (the diagonal chip directly) the stage-1 sum of
the peer's chunk, one ICI all-gather round, d2d all-gather. Same bits.

`all_reduce_add_norm` fuses the decoder's residual add + RMSNorm into the
epilogue: r = bf16(res + y), normed = bf16(r * rsqrt(mean(r^2) + eps) * w),
computed in VMEM after the all-gather.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat
from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier

BF16, F32 = jnp.bfloat16, jnp.float32
# envs.TPU_TP_PALLAS_ALL_REDUCE_RH_SCOPES (profiling only): each stage of the kernels in its own named scope (Mosaic trace
# regions; needs libtpu --xla_enable_custom_call_region_trace=true). Off: no scopes, the kernels are unchanged.


class _Sc:
    """Consecutive named scopes when the env is on, else no-ops."""

    def __init__(self):
        from vllm_torchtpu import envs

        self.on, self.cur = bool(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_SCOPES), None

    def enter(self, name):
        self.close()
        if self.on:
            self.cur = jax.named_scope(name)
            self.cur.__enter__()

    def close(self):
        if self.cur is not None:
            self.cur.__exit__(None, None, None)
            self.cur = None
COLLECTIVE_ID = flat.COLLECTIVE_ID
_MESH = pl.DeviceIdType.MESH
_N = 8
_CHIPS = 4
_LANES = 128
MODES = ("f32", "bf16", "i8", "i8rs", "i8q1", "e2m1", "i4")
Q_MODES = ("i8", "i8rs", "i8q1", "e2m1", "i4")
F4_MODES = ("e2m1", "i4")
QSCALE_ROWS = 8  # int8 modes: scale rows per [rows, lanes] chunk part
F4_GROUP_ROWS = 8  # e2m1: rows a bf16 scale covers (per lane)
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
        _, _, sb1, sb2 = _bits(1 - core, pos, balanced)
        tab[SIBORDER:SIBORDER + 4, i] = _order(1 - core, sb1, sb2)
    return tab


def supported(rows: int, hidden: int) -> bool:
    """Whether bf16 [rows, hidden] splits in 8 lane-aligned column chunks of
    whole bf16 row tiles (the kernel runs on x's own layout)."""
    return rows % 8 == 0 and hidden % (_N * _LANES) == 0 and rows > 0


def parts_for(w: int, parts: int) -> int:
    """The most column parts <= parts that keep each part whole lane tiles."""
    return next(p for p in range(max(parts, 1), 0, -1) if w % (p * _LANES) == 0)


def vmem_bytes(m: int, h: int, mode: str, fused: bool) -> int:
    w = h // _N
    a = 4 if mode == "f32" else 2
    total = 2 * m * h * 2  # x, y
    total += 4 * m * w * 2  # stage-1 receive slots
    total += 6 * m * w * a + 3 * m * w * a  # stage 2 (src, keep, in) and 3
    total += m * w * 2  # red
    if fused:
        total += 3 * m * h * 2 + h * 4  # res, normed, r, w
    return total


def _add_norm_epilogue(res_ref, w_ref, y_ref, n_out, r_out, m: int, rb: int,
                       eps: float):
    """The fused residual add + RMSNorm over y (VMEM), rb rows at a time."""
    wv = w_ref[...]

    def norm_block(b, carry):
        rows = pl.ds(pl.multiple_of(b * rb, rb), rb)
        r = (res_ref[rows, :].astype(F32) + y_ref[rows, :].astype(F32)).astype(BF16)
        r_out[rows, :] = r
        rf = r.astype(F32)
        inv = lax.rsqrt(jnp.mean(rf * rf, axis=-1, keepdims=True) + eps)
        n_out[rows, :] = (rf * inv * wv).astype(BF16)
        return carry

    lax.fori_loop(0, m // rb, norm_block, 0)


# Entry-barrier signal weights of `_call` / `_call_q`: each exceeds the sum of
# the lighter ones, so a wait for one passes only once that partner signalled.
# A partner's next-call signal cannot arrive early: every core's output needs
# this core's owned chunk, sent only after all three waits (a kernel without
# that full all-gather could not reuse these staged waits).
_SIB_SIGNAL, _P2_SIGNAL, _P3_SIGNAL = 4, 2, 1


def _signal_partners(barrier, sib, p2, p3):
    """Signal the 3 partners, then wait for the sibling only: the caller waits
    for p2 (p3) right before its first send to it, so stage 1 runs over d2d
    while the ICI partners' signals are still in flight."""
    for d, inc in ((sib, _SIB_SIGNAL), (p2, _P2_SIGNAL), (p3, _P3_SIGNAL)):
        pl.semaphore_signal(barrier, inc=inc, device_id=(d,), device_id_type=_MESH)
    pl.semaphore_wait(barrier, _SIB_SIGNAL)


@functools.cache
def _call(m: int, h: int, mode: str, parts: int, fused: bool, eps: float):
    w = h // _N
    parts = parts_for(w, parts)
    wp = w // parts
    acc_t = F32 if mode == "f32" else BF16
    rb = 16 if m % 16 == 0 else 8  # epilogue row block

    def kernel(rank_ref, tab_ref, x_ref, *refs):
        if fused:
            (res_ref, w_ref, n_out, r_out, y_ref, s1_in, s2_src, s2_keep, s2_in,
             s3_src, s3_keep, s3_in, red, *sems) = refs
        else:
            (y_ref, s1_in, s2_src, s2_keep, s2_in, s3_src, s3_keep, s3_in, red,
             *sems) = refs
        (s1_send, s1_recv, s2_send, s2_recv, s3_send, s3_recv, ag_send,
         ag_recv) = sems
        me = rank_ref[0]
        sib = tab_ref[SIB, me]
        p2 = tab_ref[P2, me]
        p3 = tab_ref[P3, me]
        own = tab_ref[OWN, me]
        p3own = tab_ref[P3OWN, me]

        # Every core writes only to its 3 partners (a symmetric relation).
        sc = _Sc()
        sc.enter("rh_barrier")
        barrier = pltpu.get_barrier_semaphore()
        _signal_partners(barrier, sib, p2, p3)
        sc.enter("rh_s1")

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
                    if i == 0 and p == 0:
                        pl.semaphore_wait(barrier, _P2_SIGNAL)
                    sends.append(remote(part(s2_src.at[i], p),
                                        part(s2_in.at[lax.rem(k, 2)], p),
                                        s2_send.at[i, p], s2_recv.at[lax.rem(k, 2), p], p2))
                else:
                    part(s2_keep.at[lax.rem(k, 2)], p)[...] = v
        sc.enter("rh_s2")
        # 2. Second level: add p2's partials of the 2 kept chunks; p3's goes on.
        for idx, k in enumerate((p3own, own)):
            s = lax.rem(k, 2)
            for p in range(parts):
                wait(part(s2_in.at[s], p), s2_recv.at[s, p])
                v = (s2_keep[s, :, pl.ds(p * wp, wp)].astype(F32)
                     + s2_in[s, :, pl.ds(p * wp, wp)].astype(F32)).astype(acc_t)
                if idx == 0:
                    part(s3_src, p)[...] = v
                    if p == 0:
                        pl.semaphore_wait(barrier, _P3_SIGNAL)
                    sends.append(remote(part(s3_src, p), part(s3_in, p), s3_send.at[p],
                                        s3_recv.at[p], p3))
                else:
                    part(s3_keep, p)[...] = v
        sc.enter("rh_s3")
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
        sc.enter("rh_ag")
        # 4-6. Forward what arrives: p3's chunk to p2 and the sibling, p2's two
        # to the sibling.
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
        sc.enter("rh_ag_sib")
        for i in range(4):  # the sibling's half
            k = tab_ref[SIBORDER + i, me]
            for p in range(parts):
                got = col(y_ref, k, p)
                wait(got, ag_recv.at[k, p])
        sc.enter("rh_epi")
        if fused:
            _add_norm_epilogue(res_ref, w_ref, y_ref, n_out, r_out, m, rb, eps)
        sc.enter("rh_drain")
        for c in sends:
            c.wait_send()
        sc.close()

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
    if fused:
        in_specs = [vmem, vmem, vmem]
        out_specs = (vmem, vmem)
        out_shapes = (out_shape, out_shape)
        scratch = [pltpu.VMEM((m, h), BF16)] + scratch
    else:
        in_specs = [vmem]
        out_specs = vmem
        out_shapes = out_shape
    return pl.pallas_call(
        kernel,
        out_shape=out_shapes,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=vmem_bytes(m, h, mode, fused) + (4 << 20),
        ),
        name=f"tp_all_reduce_rh_{mode}{'_norm' if fused else ''}-m_{m}-h_{h}-p_{parts}",
    )


def q_supported(rows: int, mode: str | None = None) -> bool:
    """Whether the int8 modes tile rows: QSCALE_ROWS scale rows of
    rows / QSCALE_ROWS rows each, whole f32 row tiles. Mode i8q1 with
    TPU_TP_PALLAS_ALL_REDUCE_RH_Q1_GROUP_ROWS = G > 0: G (a multiple of 8)
    divides rows."""
    g = q1_group_rows() if mode == "i8q1" else 0
    if g > 0:
        return rows > 0 and g % 8 == 0 and rows % g == 0
    return rows > 0 and rows % (QSCALE_ROWS * 8) == 0


def q1_group_rows() -> int:
    """envs.TPU_TP_PALLAS_ALL_REDUCE_RH_Q1_GROUP_ROWS (read at trace time)."""
    from vllm_torchtpu import envs

    return max(int(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_Q1_GROUP_ROWS), 0)


def quantize(v: jax.Array, groups: int = QSCALE_ROWS) -> tuple[jax.Array, jax.Array]:
    """f32 [m, n] -> int8 [m, n], f32 scales [groups, n]: one absmax scale
    per (m / groups rows, lane), q = floor(v * 127 / absmax + 1/2). The int8
    modes' payload rounding (also the host reference)."""
    m, n = v.shape
    v3 = v.reshape(groups, m // groups, n)
    amax = jnp.max(jnp.abs(v3), axis=1)
    scale = amax * F32(1.0 / 127.0)
    inv = jnp.where(amax > 0, F32(127.0) / jnp.where(amax > 0, amax, 1.0), 0.0)
    q = jnp.clip(jnp.floor(v3 * inv[:, None, :] + 0.5), -127.0, 127.0)
    return q.reshape(m, n).astype(jnp.int32).astype(jnp.int8), scale


def dequantize(q: jax.Array, s: jax.Array) -> jax.Array:
    """int8 [m, n], f32 [groups, n] -> f32 [m, n]."""
    m, n = q.shape
    g = s.shape[0]
    qf = q.astype(jnp.int32).astype(F32).reshape(g, m // g, n)
    return (qf * s[:, None, :]).reshape(m, n)


def f4_supported(rows: int) -> bool:
    """Whether mode e2m1 tiles rows: packed rows (m / 2) of whole int8 row
    tiles and bf16 scale rows (m / F4_GROUP_ROWS) of whole bf16 row tiles."""
    return rows > 0 and rows % 64 == 0 and (rows // F4_GROUP_ROWS) % 16 == 0


def _e2m1_codes(v: jax.Array) -> jax.Array:
    """|v| (f32, scaled to [0, 6]) -> e2m1 magnitude index 0..7 (int32),
    round to nearest (ties up)."""
    idx = jnp.zeros(v.shape, jnp.int32)
    for t in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
        idx = idx + (v >= t).astype(jnp.int32)
    return idx


def _e2m1_values(idx: jax.Array) -> jax.Array:
    """e2m1 magnitude index 0..7 -> 0, .5, 1, 1.5, 2, 3, 4, 6 (f32)."""
    f = idx.astype(F32)
    return jnp.where(idx < 4, f * 0.5, jnp.where(idx < 7, f - 2.0, 6.0))


def quantize_f4(v: jax.Array) -> tuple[jax.Array, jax.Array]:
    """f32 [m, n] -> packed int8 [m / 2, n] (row r's code in the low nibble,
    row r + m / 2's in the high one; a code is sign << 3 | magnitude index)
    and bf16 scales [m / F4_GROUP_ROWS, n]: absmax / 6 per (F4_GROUP_ROWS
    rows, lane), rounded up to bf16 so no element passes 6. The e2m1 mode's
    payload rounding (also the host reference)."""
    m, n = v.shape
    g = F4_GROUP_ROWS
    v3 = v.reshape(m // g, g, n)
    amax = jnp.max(jnp.abs(v3), axis=1)
    # x (1 + 2^-7), then round to nearest bf16: never below absmax / 6.
    scale = (amax * F32((1.0 / 6.0) * (1.0 + 2.0**-7))).astype(BF16)
    sf = scale.astype(F32)
    inv = jnp.where(sf > 0, 1.0 / jnp.where(sf > 0, sf, 1.0), 0.0)
    a = v3 * inv[:, None, :]
    code = _e2m1_codes(jnp.abs(a)) | jnp.where(a < 0, 8, 0)
    code = code.reshape(m, n)
    b = code[: m // 2] | (code[m // 2 :] << 4)  # 0..255
    b = jnp.where(b >= 128, b - 256, b)
    return b.astype(jnp.int8), scale


def quantize_i4(v: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`quantize_f4`'s layout with int4 codes: q = clip(floor(v / s + 1/2),
    -7, 7), s = absmax / 7 per (F4_GROUP_ROWS rows, lane) rounded up to bf16;
    a code is q's low nibble (two's complement)."""
    m, n = v.shape
    g = F4_GROUP_ROWS
    v3 = v.reshape(m // g, g, n)
    amax = jnp.max(jnp.abs(v3), axis=1)
    scale = (amax * F32((1.0 / 7.0) * (1.0 + 2.0**-7))).astype(BF16)
    sf = scale.astype(F32)
    inv = jnp.where(sf > 0, 1.0 / jnp.where(sf > 0, sf, 1.0), 0.0)
    q = jnp.clip(jnp.floor(v3 * inv[:, None, :] + 0.5), -7.0, 7.0).astype(jnp.int32)
    code = (q & 15).reshape(m, n)
    b = code[: m // 2] | (code[m // 2 :] << 4)  # 0..255
    b = jnp.where(b >= 128, b - 256, b)
    return b.astype(jnp.int8), scale


def dequantize_i4(q: jax.Array, s: jax.Array) -> jax.Array:
    """packed int8 [m / 2, n], bf16 [m / F4_GROUP_ROWS, n] -> f32 [m, n]."""
    half, n = q.shape
    m = 2 * half
    b = q.astype(jnp.int32) & 255
    code = jnp.concatenate([b & 15, b >> 4], axis=0)
    val = code.astype(F32) - jnp.where(code >= 8, 16.0, 0.0)
    g = F4_GROUP_ROWS
    return (val.reshape(m // g, g, n) * s.astype(F32)[:, None, :]).reshape(m, n)


def dequantize_f4(q: jax.Array, s: jax.Array) -> jax.Array:
    """packed int8 [m / 2, n], bf16 [m / F4_GROUP_ROWS, n] -> f32 [m, n]."""
    half, n = q.shape
    m = 2 * half
    b = q.astype(jnp.int32) & 255
    code = jnp.concatenate([b & 15, b >> 4], axis=0)  # [m, n]
    mag = _e2m1_values(code & 7)
    val = jnp.where((code & 8) != 0, -mag, mag)
    g = F4_GROUP_ROWS
    return (val.reshape(m // g, g, n) * s.astype(F32)[:, None, :]).reshape(m, n)


def f4_vmem_bytes(m: int, h: int) -> int:
    w = h // _N
    total = 2 * m * h * 2  # x, y
    total += 4 * m * w * 2  # stage-1 receive slots
    qb = m * w // 2 + (m // F4_GROUP_ROWS) * w * 2  # one packed chunk + scales
    total += 4 * qb + 2 * m * w * 4  # s2 src/in, s2 keep (f32)
    total += 2 * qb + m * w * 4  # s3 src/in, s3 keep
    total += 5 * qb  # red + 4 all-gather slots
    return total


def q_vmem_bytes(m: int, h: int, q_ag: bool) -> int:
    w = h // _N
    total = 2 * m * h * 2  # x, y
    total += 4 * m * w * 2  # stage-1 receive slots
    qb = m * w + QSCALE_ROWS * w * 4  # one int8 chunk + its scales
    total += 4 * qb + 2 * m * w * 4  # s2 src/in, s2 keep (f32)
    total += 2 * qb + m * w * 4  # s3 src/in, s3 keep
    total += (5 * qb) if q_ag else m * w * 2  # red (+ 4 all-gather slots)
    return total


@functools.cache
def _call_q(m: int, h: int, parts: int, q_ag: bool, f4: str = ""):
    """Modes i8 (q_ag) and i8rs: the same tree and DMA pattern as `_call`,
    with the two chip-to-chip reduce-scatter stages (and with q_ag the
    chip-to-chip all-gather) carrying int8 + per-(m/8 rows, lane) f32 scales
    (`quantize`) instead of bf16: 0.56x the ICI bytes at 256 rows. The d2d
    stages stay bf16. Partial sums are f32 between legs; each sent partial
    is quantized once by its sender, the receiver dequantizes and adds. With
    q_ag the owner quantizes the chunk total once and every core (the owner
    too) dequantizes those bytes, so all 8 cores get the same bits; i8rs
    rounds the total to bf16 and all-gathers it as mode bf16 does."""
    w = h // _N
    parts = parts_for(w, parts)
    wp = w // parts
    S = m // F4_GROUP_ROWS if f4 else QSCALE_ROWS
    QR = m // 2 if f4 else m  # payload rows
    enc, dec = {"": (quantize, dequantize), "e2m1": (quantize_f4, dequantize_f4),
                "i4": (quantize_i4, dequantize_i4)}[f4]
    if f4 and not q_ag:
        raise ValueError("e2m1 runs with the quantized all-gather")

    def kernel(rank_ref, tab_ref, x_ref, y_ref, s1_in, s2_src_q, s2_src_s, s2_keep,
               s2_in_q, s2_in_s, s3_src_q, s3_src_s, s3_keep, s3_in_q, s3_in_s, *rest):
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

        sc = _Sc()
        sc.enter("rh_barrier")
        barrier = pltpu.get_barrier_semaphore()
        _signal_partners(barrier, sib, p2, p3)
        sc.enter("rh_s1")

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

        def put_q(v, qref, sref, p):
            q, s = enc(v)
            part(qref, p)[...] = q
            part(sref, p)[...] = s

        def get_q(qref, sref, p):
            return dec(part(qref, p)[...], part(sref, p)[...])

        sends = []
        for i in range(4):
            k = tab_ref[SIBORDER + i, me]
            for p in range(parts):
                sends.append(remote(col(x_ref, k, p), part(s1_in.at[lax.rem(k, 4)], p),
                                    s1_send.at[i, p], s1_recv.at[lax.rem(k, 4), p], sib))
        for i in range(4):
            k = tab_ref[ORDER + i, me]
            j = lax.rem(k, 4)
            for p in range(parts):
                wait(part(s1_in.at[j], p), s1_recv.at[j, p])
                v = (x_ref[:, pl.ds(pl.multiple_of(k * w + p * wp, wp), wp)].astype(F32)
                     + s1_in[j, :, pl.ds(p * wp, wp)].astype(F32))
                if i < 2:
                    put_q(v, s2_src_q.at[i], s2_src_s.at[i], p)
                    s = lax.rem(k, 2)
                    if i == 0 and p == 0:
                        pl.semaphore_wait(barrier, _P2_SIGNAL)
                    sends.append(remote(part(s2_src_q.at[i], p), part(s2_in_q.at[s], p),
                                        s2_send.at[i, 0, p], s2_recv.at[s, 0, p], p2))
                    sends.append(remote(part(s2_src_s.at[i], p), part(s2_in_s.at[s], p),
                                        s2_send.at[i, 1, p], s2_recv.at[s, 1, p], p2))
                else:
                    part(s2_keep.at[lax.rem(k, 2)], p)[...] = v
        sc.enter("rh_s2")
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
                else:
                    part(s3_keep, p)[...] = v
        sc.enter("rh_s3")
        for p in range(parts):
            wait(part(s3_in_q, p), s3_recv.at[0, p])
            wait(part(s3_in_s, p), s3_recv.at[1, p])
            v = s3_keep[:, pl.ds(p * wp, wp)] + get_q(s3_in_q, s3_in_s, p)
            if q_ag:
                put_q(v, red_q, red_s, p)
                col(y_ref, own, p)[...] = get_q(red_q, red_s, p).astype(BF16)
                slot = lax.rem(own, 4)
                for a, dev in enumerate((p3, p2)):
                    sends.append(remote(part(red_q, p), part(agq.at[slot], p),
                                        ag_send.at[2 * a, p], agq_recv.at[slot, 0, p], dev))
                    sends.append(remote(part(red_s, p), part(ags.at[slot], p),
                                        ag_send.at[2 * a + 1, p], agq_recv.at[slot, 1, p], dev))
                sends.append(remote(col(y_ref, own, p), col(y_ref, own, p), ag_send.at[4, p],
                                    ag_recv.at[own, p], sib))
            else:
                part(red, p)[...] = v.astype(BF16)
                col(y_ref, own, p)[...] = v.astype(BF16)
                for a, dev in enumerate((p3, p2, sib)):
                    sends.append(remote(part(red, p), col(y_ref, own, p), ag_send.at[a, p],
                                        ag_recv.at[own, p], dev))
        sc.enter("rh_ag")
        if q_ag:
            # p3's chunk (int8): into y, on to p2 (int8) and the sibling (bf16).
            slot = lax.rem(p3own, 4)
            for p in range(parts):
                wait(part(agq.at[slot], p), agq_recv.at[slot, 0, p])
                wait(part(ags.at[slot], p), agq_recv.at[slot, 1, p])
                got = col(y_ref, p3own, p)
                got[...] = get_q(agq.at[slot], ags.at[slot], p).astype(BF16)
                sends.append(remote(part(agq.at[slot], p), part(agq.at[slot], p),
                                    ag_send.at[5, p], agq_recv.at[slot, 0, p], p2))
                sends.append(remote(part(ags.at[slot], p), part(ags.at[slot], p),
                                    ag_send.at[6, p], agq_recv.at[slot, 1, p], p2))
                sends.append(remote(got, got, ag_send.at[7, p], ag_recv.at[p3own, p], sib))
            for i in range(2):  # p2's owned chunk and its p3's (int8)
                k = tab_ref[ORDER + i, me]
                slot = lax.rem(k, 4)
                for p in range(parts):
                    wait(part(agq.at[slot], p), agq_recv.at[slot, 0, p])
                    wait(part(ags.at[slot], p), agq_recv.at[slot, 1, p])
                    got = col(y_ref, k, p)
                    got[...] = get_q(agq.at[slot], ags.at[slot], p).astype(BF16)
                    sends.append(remote(got, got, ag_send.at[8 + i, p], ag_recv.at[k, p], sib))
        else:
            for p in range(parts):
                got = col(y_ref, p3own, p)
                wait(got, ag_recv.at[p3own, p])
                sends.append(remote(got, got, ag_send.at[3, p], ag_recv.at[p3own, p], p2))
                sends.append(remote(got, got, ag_send.at[4, p], ag_recv.at[p3own, p], sib))
            for i in range(2):
                k = tab_ref[ORDER + i, me]
                for p in range(parts):
                    got = col(y_ref, k, p)
                    wait(got, ag_recv.at[k, p])
                    sends.append(remote(got, got, ag_send.at[5 + i, p], ag_recv.at[k, p], sib))
        sc.enter("rh_ag_sib")
        for i in range(4):  # the sibling's half (bf16)
            k = tab_ref[SIBORDER + i, me]
            for p in range(parts):
                wait(col(y_ref, k, p), ag_recv.at[k, p])
        sc.enter("rh_drain")
        for c in sends:
            c.wait_send()
        sc.close()

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    I8 = jnp.int8
    SD = BF16 if f4 else F32  # scale dtype
    scratch = [
        pltpu.VMEM((4, m, w), BF16),  # s1_in
        pltpu.VMEM((2, QR, w), I8), pltpu.VMEM((2, S, w), SD),  # s2_src
        pltpu.VMEM((2, m, w), F32),  # s2_keep
        pltpu.VMEM((2, QR, w), I8), pltpu.VMEM((2, S, w), SD),  # s2_in
        pltpu.VMEM((QR, w), I8), pltpu.VMEM((S, w), SD),  # s3_src
        pltpu.VMEM((m, w), F32),  # s3_keep
        pltpu.VMEM((QR, w), I8), pltpu.VMEM((S, w), SD),  # s3_in
    ]
    if q_ag:
        scratch += [pltpu.VMEM((QR, w), I8), pltpu.VMEM((S, w), SD),  # red
                    pltpu.VMEM((4, QR, w), I8), pltpu.VMEM((4, S, w), SD)]  # ag slots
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
        pltpu.SemaphoreType.DMA((4, 2, parts)),  # agq_recv (int8 slots)
    ]
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m, h), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[vmem],
            out_specs=vmem,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=(f4_vmem_bytes(m, h) if f4 else q_vmem_bytes(m, h, q_ag))
            + (4 << 20),
        ),
        name=f"tp_all_reduce_rh_{f4 or ('i8' if q_ag else 'i8rs')}-m_{m}-h_{h}-p_{parts}",
    )


# ---- 1hop transport (envs.TPU_TP_PALLAS_ALL_REDUCE_RH_ONEHOP) ------------------------
# The same reduction tree as `_call` / `_call_q`, in 4 dependent hops instead of 6: d2d
# reduce-scatter, one ICI round, one ICI all-gather round, d2d all-gather. With O an
# owner, P2 / P3 its stage-2 / stage-3 partners and D the diagonal chip's same-index
# core (P3's P2), the tree of O's chunk is
#   keep = pair_O (+) pair_P2
#   part = pair_P3 (+) pair_D  (formed on P3 by the default kernel)
#   total = keep (+) part
# After stage 1 every core X sends, in one round, to each same-index peer Y the stage-1
# pair sum of Y's chunk: to P2(X) and D(X) as the old stage 2 sends it (acc_t, or int8 +
# scales in the int8 modes), to P3(X) unrounded (acc_t, f32 in the int8 modes), so the
# owner forms P3's partial itself, with P3's roundings, and the bits do not change. The
# owner then sends its total to its 3 peers (the diagonal one directly) and its sibling;
# every core forwards the 3 chunks it got to its sibling. X's consumption order ORDER is
# [own_D, own_P2, own_P3, own].
DIAG = _TAB_ROWS  # onehop_table row: the diagonal chip's core with this core index
# Peers in role order (D, P2, P3): X writes into slot r of its role-r peer (the relation
# is symmetric, so X is that peer's role-r peer too).
_ROLES = 3


def onehop_table(tab):
    """layout_table plus the DIAG row (P3's P2), for the 1hop kernels."""
    if isinstance(tab, np.ndarray):
        return np.concatenate([tab, tab[P2, tab[P3]][None]]).astype(np.int32)
    t = jnp.asarray(tab, jnp.int32)
    return jnp.concatenate([t, t[P2][t[P3]][None]])


def _onehop() -> bool:
    from vllm_torchtpu import envs

    return bool(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_ONEHOP)


def vmem_bytes_1hop(m: int, h: int, mode: str, fused: bool) -> int:
    w = h // _N
    a = 4 if mode == "f32" else 2
    total = 2 * m * h * 2  # x, y
    total += 4 * m * w * 2  # stage-1 receive slots
    total += 7 * m * w * a  # src (3), keep, in (3)
    total += m * w * 2  # red
    if fused:
        total += 3 * m * h * 2 + h * 4  # res, normed, r, w
    return total


def q_vmem_bytes_1hop(m: int, h: int, q_ag: bool) -> int:
    w = h // _N
    total = 2 * m * h * 2  # x, y
    total += 4 * m * w * 2  # stage-1 receive slots
    qb = m * w + QSCALE_ROWS * w * 4  # one int8 chunk + its scales
    total += 2 * (2 * qb + m * w * 4)  # src / in: D and P2 int8, P3 f32
    total += m * w * 4  # keep
    total += (4 * qb) if q_ag else m * w * 2  # red (+ 3 all-gather slots)
    return total


class _Rt:
    """The 1hop kernels' per-core context: partners, chunk addressing, DMA helpers."""

    def __init__(self, rank_ref, tab_ref, w, wp):
        me = rank_ref[0]
        self.me, self.tab, self.w, self.wp = me, tab_ref, w, wp
        self.sib = tab_ref[SIB, me]
        self.peers = (tab_ref[DIAG, me], tab_ref[P2, me], tab_ref[P3, me])  # role order
        self.own = tab_ref[OWN, me]
        self.sends = []

    def barrier(self):
        # Every core writes only to its sibling and its 3 same-index peers (a symmetric
        # relation).
        barrier = pltpu.get_barrier_semaphore()
        for d in (self.sib, *self.peers):
            pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
        pl.semaphore_wait(barrier, 4)

    def col(self, ref, k, p):  # chunk k, column part p of an [m, h] ref
        return ref.at[
            :, pl.ds(pl.multiple_of(k * self.w + p * self.wp, self.wp), self.wp)
        ]

    def part(self, ref, p):  # column part p of an [m, w] ref
        return ref.at[:, pl.ds(p * self.wp, self.wp)]

    def remote(self, src, dst, ssem, rsem, dev):
        c = pltpu.make_async_remote_copy(
            src, dst, ssem, rsem, device_id=(dev,), device_id_type=_MESH
        )
        c.start()
        self.sends.append(c)

    @staticmethod
    def wait(ref, sem):
        pltpu.make_async_copy(ref, ref, sem).wait_recv()

    def order(self, i):
        return self.tab[ORDER + i, self.me]

    def stage1_send(self, x_ref, s1_in, s1_send, s1_recv, parts):
        # d2d reduce-scatter: the sibling's 4 chunks in its order.
        for i in range(4):
            k = self.tab[SIBORDER + i, self.me]
            for p in range(parts):
                self.remote(
                    self.col(x_ref, k, p),
                    self.part(s1_in.at[lax.rem(k, 4)], p),
                    s1_send.at[i, p],
                    s1_recv.at[lax.rem(k, 4), p],
                    self.sib,
                )

    def pair(self, x_ref, s1_in, s1_recv, i, p):
        """f32 stage-1 sum of ORDER chunk i, column part p (waits for the sibling's
        part)."""
        k = self.order(i)
        j = lax.rem(k, 4)
        self.wait(self.part(s1_in.at[j], p), s1_recv.at[j, p])
        return x_ref[
            :, pl.ds(pl.multiple_of(k * self.w + p * self.wp, self.wp), self.wp)
        ].astype(F32) + s1_in[j, :, pl.ds(p * self.wp, self.wp)].astype(F32)

    def wait_sib_half(self, y_ref, ag_recv, parts):
        for i in range(4):  # the sibling's half (bf16)
            k = self.tab[SIBORDER + i, self.me]
            for p in range(parts):
                self.wait(self.col(y_ref, k, p), ag_recv.at[k, p])

    def drain(self):
        for c in self.sends:
            c.wait_send()


@functools.cache
def _call1(m: int, h: int, mode: str, parts: int, fused: bool, eps: float):
    """`_call` (modes f32 / bf16, optional fused add + norm) in the 1hop transport:
    the same bits."""
    w = h // _N
    parts = parts_for(w, parts)
    wp = w // parts
    acc_t = F32 if mode == "f32" else BF16
    rb = 16 if m % 16 == 0 else 8  # epilogue row block

    def kernel(rank_ref, tab_ref, x_ref, *refs):
        if fused:
            res_ref, w_ref, n_out, r_out, y_ref, s1_in, src, keep, rin, red, *sems = (
                refs
            )
        else:
            y_ref, s1_in, src, keep, rin, red, *sems = refs
        s1_send, s1_recv, rs_send, rs_recv, ag_send, ag_recv = sems
        rt = _Rt(rank_ref, tab_ref, w, wp)
        part, col, wait = rt.part, rt.col, rt.wait
        own = rt.own

        sc = _Sc()
        sc.enter("rh1_barrier")
        rt.barrier()
        sc.enter("rh1_s1")
        rt.stage1_send(x_ref, s1_in, s1_send, s1_recv, parts)
        # Stage-1 sums in this core's order: the first 3 go to the peer that owns them
        # (role i), the last stays.
        for i in range(4):
            for p in range(parts):
                v = rt.pair(x_ref, s1_in, s1_recv, i, p).astype(acc_t)
                if i < _ROLES:
                    part(src.at[i], p)[...] = v
                    rt.remote(
                        part(src.at[i], p),
                        part(rin.at[i], p),
                        rs_send.at[i, p],
                        rs_recv.at[i, p],
                        rt.peers[i],
                    )
                else:
                    part(keep, p)[...] = v
        sc.enter("rh1_rs")
        # The tree: keep (+) P2's pair, P3's pair (+) D's pair (P3's stage 2), their sum
        # rounded once.
        for p in range(parts):
            cols = pl.ds(p * wp, wp)
            wait(part(rin.at[1], p), rs_recv.at[1, p])
            kv = (keep[:, cols].astype(F32) + rin[1, :, cols].astype(F32)).astype(acc_t)
            wait(part(rin.at[2], p), rs_recv.at[2, p])
            wait(part(rin.at[0], p), rs_recv.at[0, p])
            pv = (rin[2, :, cols].astype(F32) + rin[0, :, cols].astype(F32)).astype(
                acc_t
            )
            v = (kv.astype(F32) + pv.astype(F32)).astype(BF16)
            part(red, p)[...] = v
            col(y_ref, own, p)[...] = v
            for a, dev in enumerate((*rt.peers, rt.sib)):
                rt.remote(
                    part(red, p),
                    col(y_ref, own, p),
                    ag_send.at[a, p],
                    ag_recv.at[own, p],
                    dev,
                )
        sc.enter("rh1_ag")
        # The 3 peers' chunks: on to the sibling.
        for i in range(_ROLES):
            k = rt.order(i)
            for p in range(parts):
                got = col(y_ref, k, p)
                wait(got, ag_recv.at[k, p])
                rt.remote(got, got, ag_send.at[4 + i, p], ag_recv.at[k, p], rt.sib)
        sc.enter("rh1_ag_sib")
        rt.wait_sib_half(y_ref, ag_recv, parts)
        sc.enter("rh1_epi")
        if fused:
            _add_norm_epilogue(res_ref, w_ref, y_ref, n_out, r_out, m, rb, eps)
        sc.enter("rh1_drain")
        rt.drain()
        sc.close()

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    out_shape = jax.ShapeDtypeStruct((m, h), BF16)
    scratch = [
        pltpu.VMEM((4, m, w), BF16),  # s1_in
        pltpu.VMEM((_ROLES, m, w), acc_t),  # src (role order D, P2, P3)
        pltpu.VMEM((m, w), acc_t),  # keep
        pltpu.VMEM((_ROLES, m, w), acc_t),  # rin (from D, P2, P3)
        pltpu.VMEM((m, w), BF16),  # red
        pltpu.SemaphoreType.DMA((4, parts)),  # s1_send
        pltpu.SemaphoreType.DMA((4, parts)),  # s1_recv
        pltpu.SemaphoreType.DMA((_ROLES, parts)),  # rs_send
        pltpu.SemaphoreType.DMA((_ROLES, parts)),  # rs_recv
        pltpu.SemaphoreType.DMA(
            (7, parts)
        ),  # ag_send: own to D, P2, P3, sib; 3 forwards
        pltpu.SemaphoreType.DMA((_N, parts)),  # ag_recv
    ]
    if fused:
        in_specs = [vmem, vmem, vmem]
        out_specs = (vmem, vmem)
        out_shapes = (out_shape, out_shape)
        scratch = [pltpu.VMEM((m, h), BF16)] + scratch
    else:
        in_specs = [vmem]
        out_specs = vmem
        out_shapes = out_shape
    return pl.pallas_call(
        kernel,
        out_shape=out_shapes,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=vmem_bytes_1hop(m, h, mode, fused) + (4 << 20),
        ),
        name=(
            f"tp_all_reduce_rh1_{mode}{'_norm' if fused else ''}"
            f"-m_{m}-h_{h}-p_{parts}"
        ),
    )


@functools.cache
def _call1_q(m: int, h: int, parts: int, q_ag: bool):
    """`_call_q` (modes i8 / i8rs) in the 1hop transport: the same bits. The pair
    sum for P3 goes in f32 (P3 would keep it unrounded); the owner adds D's
    dequantized pair to it and rounds that partial through quantize / dequantize
    as P3's send would."""
    w = h // _N
    parts = parts_for(w, parts)
    wp = w // parts
    S = QSCALE_ROWS

    def kernel(
        rank_ref,
        tab_ref,
        x_ref,
        y_ref,
        s1_in,
        src_q,
        src_s,
        src_f,
        keep,
        in_q,
        in_s,
        in_f,
        *rest,
    ):
        if q_ag:
            red_q, red_s, agq, ags, *sems = rest
        else:
            red, *sems = rest
        s1_send, s1_recv, rs_send, rs_recv, ag_send, ag_recv, agq_recv = sems
        rt = _Rt(rank_ref, tab_ref, w, wp)
        part, col, wait = rt.part, rt.col, rt.wait
        own = rt.own

        def put_q(v, qref, sref, p):
            q, s = quantize(v)
            part(qref, p)[...] = q
            part(sref, p)[...] = s

        def get_q(qref, sref, p):
            return dequantize(part(qref, p)[...], part(sref, p)[...])

        sc = _Sc()
        sc.enter("rh1_barrier")
        rt.barrier()
        sc.enter("rh1_s1")
        rt.stage1_send(x_ref, s1_in, s1_send, s1_recv, parts)
        # rs semaphores: 2r (int8), 2r + 1 (scales) for roles D, P2; 4 the f32 pair to
        # P3.
        for i in range(4):
            for p in range(parts):
                v = rt.pair(x_ref, s1_in, s1_recv, i, p)
                if i < 2:
                    put_q(v, src_q.at[i], src_s.at[i], p)
                    rt.remote(
                        part(src_q.at[i], p),
                        part(in_q.at[i], p),
                        rs_send.at[2 * i, p],
                        rs_recv.at[2 * i, p],
                        rt.peers[i],
                    )
                    rt.remote(
                        part(src_s.at[i], p),
                        part(in_s.at[i], p),
                        rs_send.at[2 * i + 1, p],
                        rs_recv.at[2 * i + 1, p],
                        rt.peers[i],
                    )
                elif i == 2:
                    part(src_f, p)[...] = v
                    rt.remote(
                        part(src_f, p),
                        part(in_f, p),
                        rs_send.at[4, p],
                        rs_recv.at[4, p],
                        rt.peers[2],
                    )
                else:
                    part(keep, p)[...] = v
        sc.enter("rh1_rs")
        for p in range(parts):
            cols = pl.ds(p * wp, wp)
            wait(part(in_q.at[1], p), rs_recv.at[2, p])
            wait(part(in_s.at[1], p), rs_recv.at[3, p])
            kv = keep[:, cols] + get_q(in_q.at[1], in_s.at[1], p)
            wait(part(in_f, p), rs_recv.at[4, p])
            wait(part(in_q.at[0], p), rs_recv.at[0, p])
            wait(part(in_s.at[0], p), rs_recv.at[1, p])
            pv = in_f[:, cols] + get_q(in_q.at[0], in_s.at[0], p)
            v = kv + dequantize(*quantize(pv))
            if q_ag:
                put_q(v, red_q, red_s, p)
                col(y_ref, own, p)[...] = get_q(red_q, red_s, p).astype(BF16)
                for a, dev in enumerate(rt.peers):
                    rt.remote(
                        part(red_q, p),
                        part(agq.at[a], p),
                        ag_send.at[2 * a, p],
                        agq_recv.at[a, 0, p],
                        dev,
                    )
                    rt.remote(
                        part(red_s, p),
                        part(ags.at[a], p),
                        ag_send.at[2 * a + 1, p],
                        agq_recv.at[a, 1, p],
                        dev,
                    )
                rt.remote(
                    col(y_ref, own, p),
                    col(y_ref, own, p),
                    ag_send.at[6, p],
                    ag_recv.at[own, p],
                    rt.sib,
                )
            else:
                part(red, p)[...] = v.astype(BF16)
                col(y_ref, own, p)[...] = v.astype(BF16)
                for a, dev in enumerate((*rt.peers, rt.sib)):
                    rt.remote(
                        part(red, p),
                        col(y_ref, own, p),
                        ag_send.at[a, p],
                        ag_recv.at[own, p],
                        dev,
                    )
        sc.enter("rh1_ag")
        for i in range(_ROLES):
            k = rt.order(i)
            for p in range(parts):
                got = col(y_ref, k, p)
                if q_ag:  # int8 into y (the owner's bits), bf16 on to the sibling
                    wait(part(agq.at[i], p), agq_recv.at[i, 0, p])
                    wait(part(ags.at[i], p), agq_recv.at[i, 1, p])
                    got[...] = get_q(agq.at[i], ags.at[i], p).astype(BF16)
                    rt.remote(got, got, ag_send.at[7 + i, p], ag_recv.at[k, p], rt.sib)
                else:
                    wait(got, ag_recv.at[k, p])
                    rt.remote(got, got, ag_send.at[4 + i, p], ag_recv.at[k, p], rt.sib)
        sc.enter("rh1_ag_sib")
        rt.wait_sib_half(y_ref, ag_recv, parts)
        sc.enter("rh1_drain")
        rt.drain()
        sc.close()

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    I8 = jnp.int8
    scratch = [
        pltpu.VMEM((4, m, w), BF16),  # s1_in
        pltpu.VMEM((2, m, w), I8),
        pltpu.VMEM((2, S, w), F32),  # src_q / src_s (D, P2)
        pltpu.VMEM((m, w), F32),  # src_f (P3)
        pltpu.VMEM((m, w), F32),  # keep
        pltpu.VMEM((2, m, w), I8),
        pltpu.VMEM((2, S, w), F32),  # in_q / in_s (from D, P2)
        pltpu.VMEM((m, w), F32),  # in_f (from P3)
    ]
    if q_ag:
        scratch += [
            pltpu.VMEM((m, w), I8),
            pltpu.VMEM((S, w), F32),  # red
            pltpu.VMEM((_ROLES, m, w), I8),
            pltpu.VMEM((_ROLES, S, w), F32),
        ]  # ag slots by role
    else:
        scratch += [pltpu.VMEM((m, w), BF16)]  # red
    scratch += [
        pltpu.SemaphoreType.DMA((4, parts)),  # s1_send
        pltpu.SemaphoreType.DMA((4, parts)),  # s1_recv
        pltpu.SemaphoreType.DMA((5, parts)),  # rs_send
        pltpu.SemaphoreType.DMA((5, parts)),  # rs_recv
        pltpu.SemaphoreType.DMA((10 if q_ag else 7, parts)),  # ag_send
        pltpu.SemaphoreType.DMA((_N, parts)),  # ag_recv (bf16 into y)
        pltpu.SemaphoreType.DMA((_ROLES, 2, parts)),  # agq_recv (int8 slots)
    ]
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m, h), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[vmem],
            out_specs=vmem,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=q_vmem_bytes_1hop(m, h, q_ag) + (4 << 20),
        ),
        name=f"tp_all_reduce_rh1_{'i8' if q_ag else 'i8rs'}-m_{m}-h_{h}-p_{parts}",
    )


# ---- mode i8q1: the 1hop transport with every reduce-scatter payload int8 ------------
# Each core sends quantize(pair) of each peer's chunk to that peer (D, P2, P3) in one
# ICI round; the owner sums f32(pair_own) + dq(P2) + dq(P3) + dq(D) in that order,
# quantizes the total once and all-gathers it as mode i8 does (every core dequantizes
# the same bytes). Each chunk is reduced once, by its owner: all 8 cores get the same
# bits. Not bitwise with mode i8 (one int8 rounding per sent pair, in place of the
# tree's). Scales: one per (rows / QSCALE_ROWS rows, lane), or with
# TPU_TP_PALLAS_ALL_REDUCE_RH_Q1_GROUP_ROWS = G > 0 one per (G rows, lane); the scale
# buffers are padded to whole 8-row tiles (the padding rows travel, never read).


def _q1_groups(m: int, g: int) -> tuple[int, int]:
    """(scale rows, scale rows padded to a sublane tile) of an [m, w] chunk."""
    s = m // g if g > 0 else QSCALE_ROWS
    return s, -(-s // 8) * 8


def q1_vmem_bytes(m: int, h: int, g: int = 0) -> int:
    w = h // _N
    _, sp = _q1_groups(m, g)
    total = 2 * m * h * 2  # x, y
    total += 4 * m * w * 2  # stage-1 receive slots
    qb = m * w + sp * w * 4  # one int8 chunk + its scales
    total += 3 * qb * 2  # src / in (D, P2, P3)
    total += m * w * 4  # keep
    total += 4 * qb  # red + 3 all-gather slots
    return total


@functools.cache
def _call1_q1(m: int, h: int, parts: int, g: int):
    """Mode i8q1 (1hop transport, int8 reduce-scatter round, int8 all-gather)."""
    w = h // _N
    parts = parts_for(w, parts)
    wp = w // parts
    S, Sp = _q1_groups(m, g)

    def kernel(rank_ref, tab_ref, x_ref, y_ref, s1_in, src_q, src_s, keep, in_q, in_s,
               red_q, red_s, agq, ags, *sems):
        s1_send, s1_recv, rs_send, rs_recv, ag_send, ag_recv, agq_recv = sems
        rt = _Rt(rank_ref, tab_ref, w, wp)
        part, col, wait = rt.part, rt.col, rt.wait
        own = rt.own

        def sc_part(sref, p):  # the S live scale rows of column part p
            return sref.at[pl.ds(0, S), pl.ds(p * wp, wp)]

        def put_q(v, qref, sref, p):
            q, s = quantize(v, S)
            part(qref, p)[...] = q
            sc_part(sref, p)[...] = s

        def get_q(qref, sref, p):
            return dequantize(part(qref, p)[...], sc_part(sref, p)[...])

        def send_q(qsrc, ssrc, qdst, sdst, ssem, rsem, p, dev):
            # int8 part and its (padded) scale tile
            rt.remote(part(qsrc, p), part(qdst, p), ssem.at[0, p], rsem.at[0, p], dev)
            rt.remote(part(ssrc, p), part(sdst, p), ssem.at[1, p], rsem.at[1, p], dev)

        def wait_q(qref, sref, rsem, p):
            wait(part(qref, p), rsem.at[0, p])
            wait(part(sref, p), rsem.at[1, p])

        sc = _Sc()
        sc.enter("rh1_barrier")
        rt.barrier()
        sc.enter("rh1_s1")
        rt.stage1_send(x_ref, s1_in, s1_send, s1_recv, parts)
        for i in range(4):
            for p in range(parts):
                v = rt.pair(x_ref, s1_in, s1_recv, i, p)
                if i < _ROLES:
                    put_q(v, src_q.at[i], src_s.at[i], p)
                    send_q(src_q.at[i], src_s.at[i], in_q.at[i], in_s.at[i],
                           rs_send.at[i], rs_recv.at[i], p, rt.peers[i])
                else:
                    part(keep, p)[...] = v
        sc.enter("rh1_rs")
        for p in range(parts):
            cols = pl.ds(p * wp, wp)
            v = keep[:, cols]
            for r in (1, 2, 0):  # P2, P3, D
                wait_q(in_q.at[r], in_s.at[r], rs_recv.at[r], p)
                v = v + get_q(in_q.at[r], in_s.at[r], p)
            put_q(v, red_q, red_s, p)
            col(y_ref, own, p)[...] = get_q(red_q, red_s, p).astype(BF16)
            for a, dev in enumerate(rt.peers):
                send_q(red_q, red_s, agq.at[a], ags.at[a], ag_send.at[a],
                       agq_recv.at[a], p, dev)
            rt.remote(col(y_ref, own, p), col(y_ref, own, p), ag_send.at[3, 0, p],
                      ag_recv.at[own, p], rt.sib)
        sc.enter("rh1_ag")
        for i in range(_ROLES):
            k = rt.order(i)
            for p in range(parts):
                got = col(y_ref, k, p)
                wait_q(agq.at[i], ags.at[i], agq_recv.at[i], p)
                got[...] = get_q(agq.at[i], ags.at[i], p).astype(BF16)
                rt.remote(got, got, ag_send.at[4 + i, 0, p], ag_recv.at[k, p], rt.sib)
        sc.enter("rh1_ag_sib")
        rt.wait_sib_half(y_ref, ag_recv, parts)
        sc.enter("rh1_drain")
        rt.drain()
        sc.close()

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    I8 = jnp.int8
    scratch = [
        pltpu.VMEM((4, m, w), BF16),  # s1_in
        pltpu.VMEM((_ROLES, m, w), I8), pltpu.VMEM((_ROLES, Sp, w), F32),  # src
        pltpu.VMEM((m, w), F32),  # keep
        pltpu.VMEM((_ROLES, m, w), I8), pltpu.VMEM((_ROLES, Sp, w), F32),  # in
        pltpu.VMEM((m, w), I8), pltpu.VMEM((Sp, w), F32),  # red
        pltpu.VMEM((_ROLES, m, w), I8), pltpu.VMEM((_ROLES, Sp, w), F32),  # ag slots
        pltpu.SemaphoreType.DMA((4, parts)),  # s1_send
        pltpu.SemaphoreType.DMA((4, parts)),  # s1_recv
        pltpu.SemaphoreType.DMA((_ROLES, 2, parts)),  # rs_send
        pltpu.SemaphoreType.DMA((_ROLES, 2, parts)),  # rs_recv
        # ag_send: [a, 0/1] int8 / scales to role a; [3, 0] bf16 to sib; [4 + i, 0]
        # the forwards
        pltpu.SemaphoreType.DMA((7, 2, parts)),
        pltpu.SemaphoreType.DMA((_N, parts)),  # ag_recv (bf16 into y)
        pltpu.SemaphoreType.DMA((_ROLES, 2, parts)),  # agq_recv
    ]
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m, h), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[vmem],
            out_specs=vmem,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=q1_vmem_bytes(m, h, g) + (4 << 20),
        ),
        name=f"tp_all_reduce_rh1_i8q1-m_{m}-h_{h}-p_{parts}-g_{g}",
    )


def mode_vmem_bytes(m: int, h: int, mode: str) -> int:
    """The default all_reduce kernel's VMEM need for mode on [m, h] (routing caps)."""
    if mode == "i8q1":
        return q1_vmem_bytes(m, h, q1_group_rows())
    if mode in Q_MODES:
        return q_vmem_bytes(m, h, mode == "i8")
    return vmem_bytes(m, h, mode, False)


def all_reduce(x: jax.Array, rank: jax.Array, tab: np.ndarray, mode: str = "f32",
               parts: int = 1) -> jax.Array:
    """Sum of bf16 x [rows, hidden] over the 8 cores; call under shard_map
    over the 1-D mesh whose order `tab` (layout_table) describes. rank (int32,
    one element) is this device's mesh index. Needs supported(rows, hidden).
    Modes i8 / i8rs / i8q1 need q_supported(rows, mode) too; other rows run
    mode bf16. Mode i8q1 always runs the 1hop transport. Mode e2m1 needs
    f4_supported(rows) (default transport, never 1hop); other rows run mode
    i8 (or bf16)."""
    if mode not in MODES:
        raise ValueError(f"tp_all_reduce_rh mode {mode!r} not in {MODES}")
    rows, hidden = x.shape
    if not supported(rows, hidden):
        raise ValueError(f"tp_all_reduce_rh: unsupported shape {x.shape}")
    if mode == "i8q1":
        if q_supported(rows, mode):  # always the 1hop transport
            tab1 = jnp.asarray(onehop_table(tab))
            args = (rank.reshape(1).astype(jnp.int32), tab1, x)
            return _call1_q1(rows, hidden, parts, q1_group_rows())(*args)
        mode = "bf16"
    if mode in F4_MODES:
        if f4_supported(rows):  # the default transport's table and kernel
            args = (rank.reshape(1).astype(jnp.int32), jnp.asarray(tab), x)
            return _call_q(rows, hidden, parts, True, mode)(*args)
        mode = "i8"
    onehop = _onehop()
    tab = onehop_table(tab) if onehop else tab
    args = (rank.reshape(1).astype(jnp.int32), jnp.asarray(tab), x)
    if mode in Q_MODES:
        if q_supported(rows):
            call_q = _call1_q if onehop else _call_q
            return call_q(rows, hidden, parts, mode == "i8")(*args)
        mode = "bf16"
    return (_call1 if onehop else _call)(rows, hidden, mode, parts, False, 0.0)(*args)


def all_reduce_add_norm(x: jax.Array, res: jax.Array, w: jax.Array, rank: jax.Array,
                        tab: np.ndarray, eps: float, mode: str = "f32",
                        parts: int = 1) -> tuple[jax.Array, jax.Array]:
    """(normed, r): r = bf16(res + all_reduce(x)), normed = RMSNorm(r) * w
    (f32 math, rounded to bf16), in one Pallas call."""
    if mode not in ("f32", "bf16"):
        raise ValueError(f"tp_all_reduce_rh add_norm mode {mode!r} not in (f32, bf16)")
    rows, hidden = x.shape
    if not supported(rows, hidden):
        raise ValueError(f"tp_all_reduce_rh: unsupported shape {x.shape}")
    onehop = _onehop()
    tab = onehop_table(tab) if onehop else tab
    return (_call1 if onehop else _call)(rows, hidden, mode, parts, True, float(eps))(
        rank.reshape(1).astype(jnp.int32), jnp.asarray(tab), x, res.astype(BF16),
        w.reshape(1, hidden).astype(F32))
