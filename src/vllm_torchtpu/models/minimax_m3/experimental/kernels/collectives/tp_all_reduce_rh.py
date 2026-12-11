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

Each chunk can be split in `parts` column parts so a part moves to the next
stage while later parts are still in flight; chunks are sent in the order the
receiver consumes them (the ones it forwards first).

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

from vllm_torchtpu.models.minimax_m3.experimental.kernels.collectives import (
    tp_all_reduce as flat,
)
from vllm_torchtpu.models.minimax_m3.experimental.kernels.collectives import (
    tp_all_reduce_hier as hier,
)

BF16, F32 = jnp.bfloat16, jnp.float32
COLLECTIVE_ID = flat.COLLECTIVE_ID
_MESH = pl.DeviceIdType.MESH
_N = 8
_CHIPS = 4
_LANES = 128
MODES = ("f32", "bf16")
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
    return [
        base + (1 - b1) * 2 + (1 - b2),
        base + (1 - b1) * 2 + b2,
        base + b1 * 2 + (1 - b2),
        base + b1 * 2 + b2,
    ]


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
        tab[ORDER : ORDER + 4, i] = _order(core, b1, b2)
        _, _, sb1, sb2 = _bits(1 - core, pos, balanced)
        tab[SIBORDER : SIBORDER + 4, i] = _order(1 - core, sb1, sb2)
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


@functools.cache
def _call(m: int, h: int, mode: str, parts: int, fused: bool, eps: float):
    w = h // _N
    parts = parts_for(w, parts)
    wp = w // parts
    acc_t = F32 if mode == "f32" else BF16
    rb = 16 if m % 16 == 0 else 8  # epilogue row block

    def kernel(rank_ref, tab_ref, x_ref, *refs):
        if fused:
            (
                res_ref,
                w_ref,
                n_out,
                r_out,
                y_ref,
                s1_in,
                s2_src,
                s2_keep,
                s2_in,
                s3_src,
                s3_keep,
                s3_in,
                red,
                *sems,
            ) = refs
        else:
            (
                y_ref,
                s1_in,
                s2_src,
                s2_keep,
                s2_in,
                s3_src,
                s3_keep,
                s3_in,
                red,
                *sems,
            ) = refs
        (s1_send, s1_recv, s2_send, s2_recv, s3_send, s3_recv, ag_send, ag_recv) = sems
        me = rank_ref[0]
        sib = tab_ref[SIB, me]
        p2 = tab_ref[P2, me]
        p3 = tab_ref[P3, me]
        own = tab_ref[OWN, me]
        p3own = tab_ref[P3OWN, me]

        # Every core writes only to its 3 partners (a symmetric relation).
        barrier = pltpu.get_barrier_semaphore()
        for d in (sib, p2, p3):
            pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
        pl.semaphore_wait(barrier, 3)

        def col(ref, k, p):  # chunk k, column part p of an [m, h] ref
            return ref.at[:, pl.ds(pl.multiple_of(k * w + p * wp, wp), wp)]

        def part(ref, p):  # column part p of an [m, w] ref
            return ref.at[:, pl.ds(p * wp, wp)]

        def remote(src, dst, ssem, rsem, dev):
            c = pltpu.make_async_remote_copy(
                src, dst, ssem, rsem, device_id=(dev,), device_id_type=_MESH
            )
            c.start()
            return c

        def wait(ref, sem):
            pltpu.make_async_copy(ref, ref, sem).wait_recv()

        sends = []
        # 1. d2d reduce-scatter: the sibling's 4 chunks in its order.
        for i in range(4):
            k = tab_ref[SIBORDER + i, me]
            for p in range(parts):
                sends.append(
                    remote(
                        col(x_ref, k, p),
                        part(s1_in.at[lax.rem(k, 4)], p),
                        s1_send.at[i, p],
                        s1_recv.at[lax.rem(k, 4), p],
                        sib,
                    )
                )
        # Stage-1 sums in this core's order: the first 2 go to p2, the other 2
        # stay (the one p3 owns, then the owned one).
        for i in range(4):
            k = tab_ref[ORDER + i, me]
            j = lax.rem(k, 4)
            for p in range(parts):
                wait(part(s1_in.at[j], p), s1_recv.at[j, p])
                v = (
                    x_ref[:, pl.ds(pl.multiple_of(k * w + p * wp, wp), wp)].astype(F32)
                    + s1_in[j, :, pl.ds(p * wp, wp)].astype(F32)
                ).astype(acc_t)
                if i < 2:
                    part(s2_src.at[i], p)[...] = v
                    sends.append(
                        remote(
                            part(s2_src.at[i], p),
                            part(s2_in.at[lax.rem(k, 2)], p),
                            s2_send.at[i, p],
                            s2_recv.at[lax.rem(k, 2), p],
                            p2,
                        )
                    )
                else:
                    part(s2_keep.at[lax.rem(k, 2)], p)[...] = v
        # 2. Second level: add p2's partials of the 2 kept chunks; p3's goes on.
        for idx, k in enumerate((p3own, own)):
            s = lax.rem(k, 2)
            for p in range(parts):
                wait(part(s2_in.at[s], p), s2_recv.at[s, p])
                v = (
                    s2_keep[s, :, pl.ds(p * wp, wp)].astype(F32)
                    + s2_in[s, :, pl.ds(p * wp, wp)].astype(F32)
                ).astype(acc_t)
                if idx == 0:
                    part(s3_src, p)[...] = v
                    sends.append(
                        remote(
                            part(s3_src, p),
                            part(s3_in, p),
                            s3_send.at[p],
                            s3_recv.at[p],
                            p3,
                        )
                    )
                else:
                    part(s3_keep, p)[...] = v
        # 3. Third level: the owned chunk's total, rounded once; the
        # all-gather starts per part.
        for p in range(parts):
            wait(part(s3_in, p), s3_recv.at[p])
            v = (
                s3_keep[:, pl.ds(p * wp, wp)].astype(F32)
                + s3_in[:, pl.ds(p * wp, wp)].astype(F32)
            ).astype(BF16)
            part(red, p)[...] = v
            col(y_ref, own, p)[...] = v
            for a, dev in enumerate((p3, p2, sib)):
                sends.append(
                    remote(
                        part(red, p),
                        col(y_ref, own, p),
                        ag_send.at[a, p],
                        ag_recv.at[own, p],
                        dev,
                    )
                )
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
                sends.append(
                    remote(got, got, ag_send.at[5 + i, p], ag_recv.at[k, p], sib)
                )
        for i in range(4):  # the sibling's half
            k = tab_ref[SIBORDER + i, me]
            for p in range(parts):
                got = col(y_ref, k, p)
                wait(got, ag_recv.at[k, p])
        if fused:
            # pyrefly: ignore[unbound-name]
            wv = w_ref[...]

            def norm_block(b, carry):
                rows = pl.ds(pl.multiple_of(b * rb, rb), rb)
                r = (res_ref[rows, :].astype(F32) + y_ref[rows, :].astype(F32)).astype(
                    BF16
                )
                r_out[rows, :] = r
                rf = r.astype(F32)
                inv = lax.rsqrt(jnp.mean(rf * rf, axis=-1, keepdims=True) + eps)
                n_out[rows, :] = (rf * inv * wv).astype(BF16)
                return carry

            lax.fori_loop(0, m // rb, norm_block, 0)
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


def all_reduce(
    x: jax.Array, rank: jax.Array, tab: np.ndarray, mode: str = "f32", parts: int = 1
) -> jax.Array:
    """Sum of bf16 x [rows, hidden] over the 8 cores; call under shard_map
    over the 1-D mesh whose order `tab` (layout_table) describes. rank (int32,
    one element) is this device's mesh index. Needs supported(rows, hidden)."""
    if mode not in MODES:
        raise ValueError(f"tp_all_reduce_rh mode {mode!r} not in {MODES}")
    rows, hidden = x.shape
    if not supported(rows, hidden):
        raise ValueError(f"tp_all_reduce_rh: unsupported shape {x.shape}")
    return _call(rows, hidden, mode, parts, False, 0.0)(
        rank.reshape(1).astype(jnp.int32), jnp.asarray(tab), x
    )


def all_reduce_add_norm(
    x: jax.Array,
    res: jax.Array,
    w: jax.Array,
    rank: jax.Array,
    tab: np.ndarray,
    eps: float,
    mode: str = "f32",
    parts: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """(normed, r): r = bf16(res + all_reduce(x)), normed = RMSNorm(r) * w
    (f32 math, rounded to bf16), in one Pallas call."""
    if mode not in MODES:
        raise ValueError(f"tp_all_reduce_rh mode {mode!r} not in {MODES}")
    rows, hidden = x.shape
    if not supported(rows, hidden):
        raise ValueError(f"tp_all_reduce_rh: unsupported shape {x.shape}")
    return _call(rows, hidden, mode, parts, True, float(eps))(
        rank.reshape(1).astype(jnp.int32),
        jnp.asarray(tab),
        x,
        res.astype(BF16),
        w.reshape(1, hidden).astype(F32),
    )
