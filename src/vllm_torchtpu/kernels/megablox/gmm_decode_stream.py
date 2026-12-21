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
"""Streamed decode MoE expert MLP: gate_up + act + down in one weight stream.

Decode-sized grouped matmuls read each hit expert's weights once and are
bound by that read. gmm_v2_mlp runs a pipeline whose grid step is one whole
expert block (9.4-19 MB), so every call exposes one block: the first block's
DMA before any compute and the last block's compute after the last DMA. At
decode that is ~11 us per MoE layer per core, as much as one expert.

This kernel streams every hit expert's gate_up rows and then its down rows as
one sequence of equal k-slices ("chunks", chunk_rows x N fp4 + its block
scales) through a ring of VMEM slots, slots - 1 chunks ahead. Only one chunk's
DMA is exposed at the start and one chunk's compute at the end, and the down
weights of an expert stream in under its gate_up compute.

Numerics equal gmm_v2's fp8 rhs feed (decode tiles, at most
FP8_RHS_MAX_BUCKET_M... per tile there; here any bucket, rows are independent):
per output column, the f32 sum over 128-deep quant blocks runs in the same
order with the same block products (bf16 lhs x fp8(fp4) rhs, f32 result times
the f32 block scale), carried in VMEM between chunks; the activation and the
bf16 roundings of h and out are the same. Rows outside the group are masked
the same way. Scales stored as bf16 pairs (scale_pairs) stream at half the
bytes and are widened to the same f32 values in VMEM.
"""

import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import tight_vmem
from vllm_torchtpu.kernels.megablox import gmm_v2 as _gmm
from vllm_torchtpu.kernels.megablox import scale_pairs

_QB = 128  # quant block rows (NVFP4 requantized to block 128)
_NCOL = 256  # output columns per matmul (MXU width)
_SUB = 16  # bf16 sublane tiling of lhs / out rows
_ACT_COLS = 512  # columns per activation / output-merge step
_VMEM_MARGIN = 2 << 20  # Mosaic internal scratch over vmem_bytes()


def plan(size_m: int, max_group_size: int | None) -> tuple[tuple[int, ...], int | None]:
    """(row buckets of one entry, first bucket fed bf16-dequantized or None).

    An entry is a group's rows, split as gmm_v2 splits groups into tiles of
    at most buckets[-1] rows counted from the 16-row slab start. Up to
    FP8_SMALL_DECODE_MAX_M rows gmm_v2 feeds every tile fp8 (rows are
    independent, so any bucket gives its results). Above it, gmm_v2's tiles
    are 128 rows with buckets 16/32/48 on the fp8 feed and 128 dequantized to
    bf16 before the matmul; the same split and feeds are used here.
    """
    max_rows = min(max_group_size or size_m, size_m)
    if size_m <= _gmm.FP8_SMALL_DECODE_MAX_M:
        cap = min(_gmm.align_to(max_rows + _SUB - 1, _SUB), 128)
        return (*[b for b in (16, 32, 64) if b < cap], cap), None
    return tuple(_gmm.FP8_DECODE_BUCKETS), _gmm.FP8_DECODE_TILE_M


def parse_spec(raw: str) -> tuple[int, int, int] | None:
    """'<chunk_rows>:<slots>[@<max size_m>]' -> (chunk_rows, slots, max_m).

    'on' / '1' mean 768:4@512. Empty / '0' = off.
    """
    raw = (raw or "").strip()
    if raw in ("", "0", "off", "false", "False"):
        return None
    if raw in ("1", "on", "true", "True"):
        raw = "768:4@512"
    spec, _, max_m = raw.partition("@")
    parts = [int(x) for x in spec.split(":") if x.strip()]
    chunk = parts[0] if parts else 768
    slots = parts[1] if len(parts) > 1 else 4
    if chunk % _QB or slots < 2:
        raise ValueError(f"TPU_GMM_V2_DECODE_STREAM={raw!r}: chunk % 128, slots >= 2")
    max_m = int(max_m) if max_m else 512
    if max_m > _gmm.FP8_DECODE_MAX_M:
        raise ValueError(f"TPU_GMM_V2_DECODE_STREAM={raw!r}: max size_m <= 2048")
    return chunk, slots, max_m


def eligible(
    lhs, rhs1, rhs2, rhs1_scale, rhs2_scale, fuse_act, chunk_rows, max_m
) -> str | None:
    """None if the streamed kernel serves this call, else why not."""
    fp4 = jnp.float4_e2m1fn
    if fuse_act is None:
        return "no fused activation"
    if rhs1.dtype != fp4 or rhs2.dtype != fp4:
        return "rhs not fp4"
    if rhs1_scale is None or rhs2_scale is None:
        return "no scales"
    if scale_pairs.is_packed(rhs1_scale) != scale_pairs.is_packed(rhs2_scale):
        return "scale format"
    if lhs.dtype != jnp.bfloat16:
        return "lhs not bf16"
    size_m, k1 = lhs.shape
    g, k1w, n1 = rhs1.shape
    g2, f, n2 = rhs2.shape
    if size_m > max_m or size_m % _SUB:
        return "size_m"
    sub = k1 // k1w if k1w else 0  # k-slices per gate_up row (`merge_gate_up`)
    if sub not in (1, 2) or k1w * sub != k1 or g2 != g or n1 != sub * 2 * f or n2 != n1:
        return "shapes"
    if k1w % chunk_rows or f % chunk_rows:
        return "chunk rows"
    if (
        rhs1_scale.shape[:3] != (g, k1w // _QB, 1)
        or rhs2_scale.shape[:3] != (g, f // _QB, 1)
        or (scale_pairs.columns(rhs1_scale), scale_pairs.columns(rhs2_scale))
        != (n1, n2)
    ):
        return "scale block"
    if scale_pairs.is_packed(rhs1_scale) and (n1 // 2) % _NCOL:
        return "scale columns"  # each 256-column slab must sit in one half
    if n1 % _NCOL or f % _ACT_COLS:
        return "lanes"
    if not pltpu.get_tpu_info().is_matmul_supported(
        jnp.bfloat16, jnp.float8_e4m3fn
    ):
        return "no bf16 x fp8 matmul"
    return None


def _kernel(*refs, rcap: int = 0, overlap: str = "", stage_all: bool = False, **kw):
    """Plain: lhs rows in, routed out rows out. With rcap > 0 (fold): hidden
    states in, combined token rows out (see gmm_decode_stream_fold)."""
    if not rcap:
        _stream(*refs, fold=None, **kw)
        return
    if stage_all:
        # The accumulators are scoped (_fold_stages_all): a_ref, after the 3
        # scalar-prefetch, 7 input, 1 output refs and x_ref, is not passed.
        refs = (*refs[:12], None, *refs[12:])
    (gs_ref, go_ref, vc_ref, hid_hbm, rev_ref, wt_ref, w1_hbm, s1_hbm, w2_hbm,
     s2_hbm, out_hbm, x_ref, a_ref, buf_ref, comb_ref, ost_ref, w_ref, s_ref,
     ent_ref, cnt_ref, wsem, xsem, osem) = refs
    _stream(
        gs_ref, go_ref, None, w1_hbm, s1_hbm, w2_hbm, s2_hbm, out_hbm, x_ref,
        a_ref, None, None, w_ref, s_ref, ent_ref, cnt_ref, wsem, xsem, osem,
        fold=_Fold(
            vc_ref, hid_hbm, rev_ref, wt_ref, buf_ref, comb_ref, ost_ref, rcap,
            overlap, stage_all,
        ),
        **kw,
    )


class _Fold(NamedTuple):
    vc_ref: object  # SMEM int32[1]: valid routed rows (the expert-sorted prefix)
    hid_hbm: object  # HBM [T, K1] bf16 hidden states
    rev_ref: object  # VMEM int32[topk, Tp]: routed row of each (token, k), -1 past T
    wt_ref: object  # VMEM [topk, Tp] out dtype: routing weights, 0 if not local
    buf_ref: object  # VMEM [K1 / chunk, rcap + MCAP, chunk]: one window's lhs rows, then out rows
    comb_ref: object  # VMEM [Tp, rcap] out dtype: combine matrix
    ost_ref: object  # VMEM [1 or 2, T, ACT] out dtype: output column stage (see _fold_combine)
    rcap: int
    # "+"-joined items of TPU_MOE_DECODE_STREAM_FOLD_OVERLAP (see _fold_prep)
    overlap: str = ""
    # Every token's hidden row staged at once for the gather (_fold_stages_all)
    stage_all: bool = False


def _stream(
    # Scalar prefetch
    gs_ref,  # int32[size_lhs_group]
    go_ref,  # int32[1]
    # In (HBM)
    lhs_hbm,  # [Mp, K1] bf16 (None with fold)
    w1_hbm,  # [G, K1, N] fp4
    s1_hbm,  # [G, K1 / 128, 1, N] f32, or [G, K1 / 128, 1, N / 2] bf16 pairs
    w2_hbm,  # [G, F, N] fp4
    s2_hbm,  # [G, F / 128, 1, N] as s1
    # Out (HBM)
    out_hbm,  # [Mp, N] out dtype ([T, N] with fold)
    # Scratch
    x_ref,  # VMEM [3, K1 / chunk, MCAP, chunk] bf16: lhs rows of 2 entries, h ([1, ...]: h, fold)
    a_ref,  # VMEM [2, MCAP, N] f32: gate_up acc, down acc (None: scoped, fold)
    o_ref,  # VMEM [2, MCAP + 16, N] out dtype: output rows of 2 entries (None, fold)
    cs_ref,  # VMEM [16, N] out dtype: the open 16-row output slab (None, fold)
    w_ref,  # VMEM [slots, chunk, N] fp4
    s_ref,  # VMEM [slots, chunk / 128, N or N / 2] as s1
    ent_ref,  # SMEM [3, max entries] int32: group, first row, rows
    cnt_ref,  # SMEM [3] int32: entries, out DMA rows of entry slot 0 / 1
    wsem,  # DMA [slots, 2]
    xsem,  # DMA [2]
    osem,  # DMA [2]
    *,
    num_groups: int,
    chunk: int,
    slots: int,
    buckets: tuple[int, ...],
    bf16_from: int | None,
    fuse_act: str,
    w_load: str = "tile",
    fold: "_Fold | None" = None,
    sub: int = 1,
):
    # sub > 1: rhs1 holds `sub` k-slices of each gate_up chunk side by side
    # (`merge_gate_up`), so a gate_up chunk is as wide as a down chunk and
    # every ring DMA is one [chunk, N] block.
    k1 = w1_hbm.shape[1] * sub
    n = w1_hbm.shape[2]
    n1 = n // sub  # gate_up columns (2F)
    f = w2_hbm.shape[1]
    mcap = buckets[-1]
    c1 = k1 // chunk // sub
    ce = c1 + f // chunk
    packed = scale_pairs.is_packed(s1_hbm)
    qb = w1_hbm.shape[1] // s1_hbm.shape[1]  # quant block rows (the scales say which)
    kbc = chunk // qb
    act_cols = math.gcd(chunk, _ACT_COLS)
    h_slot = 2 if fold is None else 0

    # Entries in row order: each hit group split as gmm_v2's fill_metadata
    # splits it into tiles of at most mcap rows from the slab start. With
    # fold, only rows [w_lo, w_lo + rcap) of one routed-row window, numbered
    # from w_lo (their row in the routed buffer).
    group_offset = go_ref[0]
    cnt_ref[1] = 0
    cnt_ref[2] = 0

    def scan_entries(w_lo=0, w_hi=None) -> jax.Array:
        cnt_ref[0] = 0

        def scan(lg, m_off):
            g = lg - group_offset
            size = gs_ref[lg]
            s_lo, s_hi = m_off, m_off + size
            if w_hi is not None:
                s_lo, s_hi = jnp.maximum(s_lo, w_lo), jnp.minimum(s_hi, w_hi)

            @pl.when(jnp.logical_and(s_hi > s_lo, g >= 0))
            def _():
                first = jnp.minimum(mcap - s_lo % _SUB, s_hi - s_lo)
                pieces = 1 + pl.cdiv(s_hi - s_lo - first, mcap)

                def piece(p, cur):
                    rows = jnp.minimum(mcap - cur % _SUB, s_hi - cur)
                    k = cnt_ref[0]
                    ent_ref[0, k] = g
                    ent_ref[1, k] = cur - w_lo
                    ent_ref[2, k] = rows
                    cnt_ref[0] = k + 1
                    return cur + rows

                lax.fori_loop(0, pieces, piece, s_lo)

            return m_off + size

        lax.fori_loop(0, group_offset + num_groups, scan, jnp.int32(0))
        return cnt_ref[0]

    def ent(j):
        m_off = ent_ref[1, j]
        rows = ent_ref[2, j]
        a = pl.multiple_of(m_off - m_off % _SUB, _SUB)
        return ent_ref[0, j], m_off, rows, a

    def x_copies(j):
        # Entry j's lhs rows from the slab start, one k-slice per copy, so
        # compute indexes k-slices on a leading dim.
        _, m_off, rows, a = ent(j)
        lr = pl.multiple_of(pl.cdiv(m_off - a + rows, _SUB) * _SUB, _SUB)
        slot = j % 2
        return [
            pltpu.make_async_copy(
                lhs_hbm.at[pl.ds(a, lr), pl.ds(i * chunk, chunk)],
                x_ref.at[slot, i, pl.ds(0, lr)],
                xsem.at[slot],
            )
            for i in range(k1 // chunk)
        ]

    def chunk_copies(t, w1_side: bool):
        """The weight and scale copies of chunk t from rhs1 or rhs2."""
        return slot_copies(t % slots, t % ce, w1_side, ent_ref[0, t // ce])

    def slot_copies(slot, c, w1_side: bool, e):
        """The copies of group e's chunk c (of its ce) into ring slot `slot`."""
        if w1_side:
            w_hbm, s_hbm, r = w1_hbm, s1_hbm, jnp.where(c < c1, c, 0)
        else:
            w_hbm, s_hbm, r = w2_hbm, s2_hbm, jnp.where(c < c1, 0, c - c1)
        return (
            pltpu.make_async_copy(
                w_hbm.at[e, pl.ds(pl.multiple_of(r * chunk, chunk), chunk)],
                w_ref.at[slot],
                wsem.at[slot, 0],
            ),
            pltpu.make_async_copy(
                s_hbm.at[e, pl.ds(r * kbc, kbc), 0], s_ref.at[slot], wsem.at[slot, 1]
            ),
        )

    def start_chunk(t):
        is_w1 = t % ce < c1

        @pl.when(is_w1)
        def _():
            for cp in chunk_copies(t, True):
                cp.start()

        @pl.when(jnp.logical_not(is_w1))
        def _():
            for cp in chunk_copies(t, False):
                cp.start()

    def wait_chunk(t):
        # Same byte counts from either side.
        for cp in chunk_copies(t, True):
            cp.wait()

    def out_copy(slot, a, size):
        return pltpu.make_async_copy(
            o_ref.at[slot, pl.ds(0, size)], out_hbm.at[pl.ds(a, size)], osem.at[slot]
        )

    def wait_out(slot):
        size = pl.multiple_of(cnt_ref[1 + slot], _SUB)

        @pl.when(size > 0)
        def _():
            out_copy(slot, 0, size).wait()
            cnt_ref[1 + slot] = 0

    acc_ref = a_ref  # the stream's accumulators (run_stream may scope them)

    def compute(t, mb):
        slot = t % slots
        j = t // ce
        c = t % ce
        _, m_off, rows, a = ent(j)
        is_w2 = c >= c1
        cc = jnp.where(is_w2, c - c1, c)
        xs = jnp.where(is_w2, h_slot, j % 2)
        ai = is_w2.astype(jnp.int32)
        bf16 = bf16_from is not None and mb >= bf16_from
        # Fold, fp8 feed: the tile starts at the entry's first row, so an
        # entry takes the bucket of its own rows, not of its 16-row slab span.
        # Rows are read and written through an aligned window one slab longer,
        # rotated by the entry's offset in its first slab.
        shifted = fold is not None and not bf16
        off = m_off - a
        win = mb + _SUB

        @pl.when(cc == 0)
        def _():
            acc_ref[ai, 0:mb, :] = jnp.zeros((mb, n), jnp.float32)

        def lhs(ks):
            """The chunk's lhs rows: h's k-slice cc (down) or the rows' k-slice
            ks (gate_up)."""
            if fold is None:
                return x_ref[xs, jnp.where(is_w2, cc, ks), 0:mb, :]
            # gate_up reads the entry's rows in place in the routed buffer
            if shifted:
                rows_in = fold.buf_ref[ks, pl.ds(a, win), :].astype(jnp.float32)
                rows_in = pltpu.roll(rows_in, (win - off) % win, 0)[:mb]
                rows_in = rows_in.astype(fold.buf_ref.dtype)
            else:
                rows_in = fold.buf_ref[ks, pl.ds(a, mb), :]
            return jnp.where(is_w2, x_ref[h_slot, cc, 0:mb, :], rows_in)

        xsub = [lhs(cc * sub + i) for i in range(sub)]
        w_slot = w_ref.at[slot]
        s_slot = s_ref.at[slot]
        w_all = w_slot[...] if w_load == "full" else None

        def scales(c0, blocks):
            """f32 scales of the chunk's quant blocks `blocks`, columns c0 to c0+255."""
            if not packed:
                return s_slot[blocks, pl.ds(c0, _NCOL)]
            high = c0 >= n // 2
            words = s_slot[blocks, pl.ds(c0 - n // 2 if high else c0, _NCOL)]
            return scale_pairs.unpack_half(words, high)

        for c0 in range(0, n, _NCOL):
            # A merged gate_up row block's k-slice i adds into its own
            # columns [i * N1, (i + 1) * N1): partial sums, added at the
            # activation.
            x = xsub[c0 // n1]
            acc = acc_ref[ai, 0:mb, c0 : c0 + _NCOL]
            if bf16:
                # gmm_v2's dequantize-before-matmul: bf16(w) * bf16(scale)
                # in bf16, one matmul over the slice (f32 sums per slice).
                w = w_slot[:, pl.ds(c0, _NCOL)].astype(x.dtype)
                sc = scales(c0, slice(None)).astype(x.dtype)
                w = (w.reshape(kbc, qb, _NCOL) * sc[:, None, :]).reshape(chunk, _NCOL)
                acc = acc + jnp.matmul(x, w, preferred_element_type=jnp.float32)
            else:
                for kb in range(kbc):
                    if w_all is None:
                        w = w_slot[pl.ds(kb * qb, qb), pl.ds(c0, _NCOL)]
                    else:
                        w = w_all[kb * qb : (kb + 1) * qb, c0 : c0 + _NCOL]
                    blk = jnp.matmul(
                        x[:, kb * qb : (kb + 1) * qb],
                        w.astype(jnp.float8_e4m3fn),
                        preferred_element_type=jnp.float32,
                    )
                    # [1, 256] row, broadcast over the rows (same products).
                    acc = acc + blk * scales(c0, slice(kb, kb + 1))
            acc_ref[ai, 0:mb, c0 : c0 + _NCOL] = acc

        @pl.when(c == c1 - 1)
        def _():
            # h = act(gate, up), rounded to the lhs dtype (gmm_v2's h).
            def acc_cols(c0):
                acc = acc_ref[0, 0:mb, c0 : c0 + act_cols]
                for i in range(1, sub):
                    lo = i * n1 + c0
                    acc = acc + acc_ref[0, 0:mb, lo : lo + act_cols]
                return acc

            for c0 in range(0, f, act_cols):
                gate = acc_cols(c0)
                up = acc_cols(f + c0)
                lo = c0 % chunk
                x_ref[h_slot, c0 // chunk, 0:mb, lo : lo + act_cols] = (
                    _gmm.gate_up_act(gate, up, fuse_act).astype(x_ref.dtype)
                )

        @pl.when(c == ce - 1 if fold is not None else False)
        def _():
            # The entry's out rows replace its lhs rows in the routed buffer;
            # the slab's other rows (other entries') are kept.
            span = win if shifted else mb
            i = lax.broadcasted_iota(jnp.int32, (span, act_cols), 0)
            mine = jnp.logical_and(i >= off, i < off + rows)
            for c0 in range(0, n, act_cols):
                xi, lo = divmod(c0, chunk)
                idx = (xi, pl.ds(a, span), pl.ds(lo, act_cols))
                y = acc_ref[1, 0:mb, c0 : c0 + act_cols]
                if shifted:
                    y = jnp.concatenate([y, jnp.zeros((_SUB, act_cols), y.dtype)])
                    y = pltpu.roll(y, off, 0)
                y = y.astype(fold.buf_ref.dtype)
                fold.buf_ref[idx] = jnp.where(mine, y, fold.buf_ref[idx])

        @pl.when(c == ce - 1 if fold is None else False)
        def _():
            os = j % 2
            wait_out(os)  # entry j - 2's rows have left this slot
            i = lax.broadcasted_iota(jnp.int32, (mb, _ACT_COLS), 0)
            lo = m_off - a
            hi = lo + rows
            for c0 in range(0, n, _ACT_COLS):
                y = acc_ref[1, 0:mb, c0 : c0 + _ACT_COLS].astype(o_ref.dtype)
                y = jnp.where(i < hi, y, jnp.zeros_like(y))
                # Rows before the entry in its first slab: earlier entries'.
                carry = cs_ref[:, c0 : c0 + _ACT_COLS]
                o_ref[os, 0:_SUB, c0 : c0 + _ACT_COLS] = jnp.where(
                    i[:_SUB] < lo, carry, y[:_SUB]
                )
                if mb > _SUB:
                    o_ref[os, _SUB:mb, c0 : c0 + _ACT_COLS] = y[_SUB:]
            # Write the slabs no later entry touches; keep the open one.
            end = m_off + rows
            is_last = j == num_ent - 1
            final = jnp.where(is_last, pl.cdiv(end, _SUB), end // _SUB) * _SUB
            size = pl.multiple_of(final - a, _SUB)

            @pl.when(size > 0)
            def _():
                out_copy(os, a, size).start()
                cnt_ref[1 + os] = size

            cs_ref[...] = o_ref[os, pl.ds(size, _SUB), :]

    branches = [functools.partial(lambda t, mb: compute(t, mb), mb=mb) for mb in buckets]

    def body(t, carry, num_ent, num_chunks):
        nxt = t + slots - 1

        @pl.when(nxt < num_chunks)
        def _():
            start_chunk(nxt)

        j = t // ce

        @pl.when(t % ce == 0 if fold is None else False)
        def _():
            for cp in x_copies(j):
                cp.wait()

            @pl.when(j + 1 < num_ent)
            def _():
                for cp in x_copies(j + 1):
                    cp.start()

        wait_chunk(t)
        _, m_off, rows, a = ent(j)
        need = m_off - a + rows
        bidx = sum((need > b).astype(jnp.int32) for b in buckets[:-1])
        if fold is not None:
            # fp8-fed tiles start at the entry's first row (see compute); the
            # bf16-fed bucket keeps the slab-start tiling (its feed and split).
            rbidx = sum((rows > b).astype(jnp.int32) for b in buckets[:-1])
            fp8_max = max(
                (b for b in buckets if bf16_from is None or b < bf16_from), default=0
            )
            fp8 = need <= fp8_max
            bidx = jnp.where(fp8, rbidx, bidx)
        if len(buckets) == 1:
            branches[0](t)
        else:
            lax.switch(bidx, branches, t)
        return carry

    def run_stream(num_ent, prologue=None, lead=None):
        """``lead``: (live, group, copies) of a chunk 0 already in flight
        (fold), used when that group is this stream's first entry. With
        ``fold.stage_all`` the prologue takes the hidden-row stage, which
        shares VMEM with the accumulators: it is dead before the first
        compute."""
        num_chunks = num_ent * ce
        loop = functools.partial(
            lax.fori_loop,
            0,
            num_chunks,
            functools.partial(body, num_ent=num_ent, num_chunks=num_chunks),
            0,
        )
        if fold is None or not fold.stage_all:
            start_ring(num_chunks, lead)
            if prologue is not None:
                prologue()
            loop()
            return

        def staged(stage):
            for cp in _fold_stage_copies(fold, stage, xsem.at[0]):
                cp.start()
            start_ring(num_chunks, lead)
            prologue(stage)

        def scoped_loop(acc):
            nonlocal acc_ref
            acc_ref = acc
            loop()

        stage = pltpu.VMEM(_fold_stage_shape(fold, mcap, k1), x_ref.dtype)
        pl.run_scoped(staged, stage)
        pl.run_scoped(scoped_loop, pltpu.VMEM((2, mcap, n), jnp.float32))

    def start_ring(num_chunks, lead):
        """The ring's first chunks (taking up an early chunk 0, ``lead``)."""
        if lead is not None:
            live, group, copies = lead
            hit = jnp.logical_and(live, ent_ref[0, 0] == group)

            # A miss needs a group offset whose groups fill window 0's first rows.
            @pl.when(jnp.logical_and(live, jnp.logical_not(hit)))
            def _():
                for cp in copies():
                    cp.wait()

            @pl.when(jnp.logical_not(hit))
            def _():
                start_chunk(0)

        for i in range(0 if lead is None else 1, slots - 1):

            @pl.when(i < num_chunks)
            def _():
                start_chunk(i)

    if fold is None:
        num_ent = scan_entries()

        @pl.when(num_ent > 0)
        def _():
            for cp in x_copies(0):
                cp.start()
            run_stream(num_ent)
            wait_out(0)
            wait_out(1)

        return

    windowed = fold.rcap < fold.rev_ref.shape[0] * fold.ost_ref.shape[1]

    # The first hit group's first gate_up chunk goes out before the scalar
    # entry scan: it is window 0's chunk 0, whose DMA the stream would
    # otherwise start only after the scan and wait for in full.
    def first_hit(g, best):
        return jnp.where(
            jnp.logical_and(best == num_groups, gs_ref[group_offset + g] > 0), g, best
        )

    # Straight-line scalar code for the decode-sized expert counts.
    lead_group = lax.fori_loop(
        0, num_groups, first_hit, jnp.int32(num_groups), unroll=num_groups <= 32
    )
    lead_on = lead_group < num_groups

    def lead_copies():
        return slot_copies(0, 0, True, jnp.minimum(lead_group, num_groups - 1))

    @pl.when(lead_on)
    def _():
        for cp in lead_copies():
            cp.start()

    def drain_lead():
        for cp in lead_copies():
            cp.wait()

    def fold_window(w):
        """Routed rows [w * rcap, (w + 1) * rcap): gather, stream, combine
        (added to the earlier windows' output from window 1 on). ``w`` is 0
        when one window holds every routed row, else traced: one copy of the
        body serves every window."""
        w_lo = pl.multiple_of(w * fold.rcap, _SLOT_BLOCK) if windowed else 0
        later = w > 0 if windowed else False
        num_ent = scan_entries(w_lo, w_lo + fold.rcap) if windowed else scan_entries()
        first = jnp.logical_not(later) if windowed else True
        # (stage_all: run_stream issues every hidden row ahead of the ring)
        ahead = first if "hid" in fold.overlap and not fold.stage_all else False
        lead_live = jnp.logical_and(first, lead_on)

        @pl.when(num_ent > 0)
        def _():
            def first_hidden():
                # The first hidden-state block goes out ahead of the weights.
                tb = min(mcap, fold.ost_ref.shape[1])
                stage = x_ref.at[h_slot]
                for cp in _fold_hidden_copies(fold, stage, xsem.at[0], chunk, 0, tb):
                    cp.start()

            _when(ahead, first_hidden)

            def prologue(stage=None):
                _fold_prep(fold, gathered=True, w_lo=w_lo)
                if fold.stage_all:
                    _fold_gather_staged(fold, stage, xsem.at[0], chunk, w_lo)
                else:
                    _fold_gather(fold, x_ref.at[h_slot], xsem.at[0], chunk, w_lo, ahead)

            run_stream(num_ent, prologue, (lead_live, lead_group, lead_copies))

        @pl.when(num_ent == 0)
        def _():
            _when(lead_live, drain_lead)
            _fold_prep(fold, gathered=False, w_lo=w_lo)

        cols = math.gcd(chunk, _ACT_COLS)
        _when(
            jnp.logical_not(later) if windowed else True,
            lambda: _fold_combine(fold, out_hbm, osem, chunk, cols, w_lo),
        )
        _when(later, lambda: _fold_combine_add(fold, out_hbm, osem, chunk, cols, w_lo))

    if not windowed:
        fold_window(0)
        return
    # More valid rows than the routed buffer holds run in further windows of
    # rcap rows, each streaming its experts' weights again.
    num_win = jnp.maximum(pl.cdiv(fold.vc_ref[0], fold.rcap), 1)
    lax.fori_loop(0, num_win, lambda w, carry: (fold_window(w), carry)[1], 0)


def _when(cond, f) -> None:
    """f() under cond, a Python bool (decided at trace time) or a traced one."""
    if isinstance(cond, bool):
        if cond:
            f()
    else:
        pl.when(cond)(f)


_SLOT_BLOCK = 128  # routed rows per one-hot gather / combine block


def _fold_hidden_copies(fold: _Fold, stage, sem, chunk: int, t0: int, tb: int):
    """Hidden rows [t0, t0 + tb) into `stage`'s first tb rows, one k-slice per copy."""
    return [
        pltpu.make_async_copy(
            fold.hid_hbm.at[pl.ds(t0, tb), pl.ds(i * chunk, chunk)],
            stage.at[i, pl.ds(0, tb)],
            sem,
        )
        for i in range(stage.shape[0])
    ]


def _fold_caps(rcap: int) -> list[int]:
    caps, cap = [], _SLOT_BLOCK
    while cap < rcap:
        caps.append(cap)
        cap *= 2
    caps.append(rcap)
    return caps


def _fold_in_place(num_tokens: int, buf_rows: int) -> bool:
    """Whether the combine writes its output rows into the routed buffer."""
    return num_tokens <= buf_rows


def _fold_valid(fold: _Fold, w_lo) -> jax.Array:
    """Valid routed rows in the window starting at routed row w_lo."""
    return jnp.clip(fold.vc_ref[0] - w_lo, 0, fold.rcap)


def _fold_comb_build(fold: _Fold, cap: int, w_lo=0) -> None:
    """comb[:, :cap] = the bounded combine's one-hot matrix (weights) of
    routed rows w_lo + [0, cap); its rows past T stay zero (their rev entries
    are -1)."""
    topk, num_tokens = fold.rev_ref.shape
    for s0 in range(0, cap, _SLOT_BLOCK):
        slots_ = lax.broadcasted_iota(jnp.int32, (_SLOT_BLOCK, num_tokens), 0) + (
            s0 + w_lo
        )
        comb_t = jnp.zeros((_SLOT_BLOCK, num_tokens), jnp.float32)
        for k in range(topk):
            comb_t += jnp.where(
                fold.rev_ref[k : k + 1, :] == slots_,
                fold.wt_ref[k : k + 1, :].astype(jnp.float32),
                0.0,
            )
        fold.comb_ref[:, s0 : s0 + _SLOT_BLOCK] = comb_t.T.astype(fold.comb_ref.dtype)


def _fold_prep(fold: _Fold, gathered: bool, w_lo=0) -> None:
    """Epilogue work moved under the first weight chunks' DMA
    (TPU_MOE_DECODE_STREAM_FOLD_OVERLAP items; same values):
    "comb": build the combine matrix for all rcap columns now (the
    epilogue reads its first cap columns, the same entries).
    "mask": zero the routed-buffer blocks the gather does not write below the
    combine's slot cap, so the epilogue reads them without masking rows past
    the valid prefix (the gather already writes zeros there up to the next
    128-row block, and entries keep rows that are not theirs)."""
    if "comb" in fold.overlap:
        _fold_comb_build(fold, fold.rcap, w_lo)
    if "mask" in fold.overlap:
        buf = fold.buf_ref
        valid = _fold_valid(fold, w_lo)
        caps = _fold_caps(fold.rcap)
        cap = caps[0]
        for c_lo, c_hi in zip(caps[:-1], caps[1:]):
            cap = jnp.where(valid > c_lo, c_hi, cap)
        if gathered:
            lo = pl.cdiv(valid, _SLOT_BLOCK) * _SLOT_BLOCK
        else:
            lo = jnp.int32(0)
        for s0 in range(0, fold.rcap, _SLOT_BLOCK):

            @pl.when(jnp.logical_and(s0 >= lo, s0 < cap))
            def _():
                buf[:, s0 : s0 + _SLOT_BLOCK, :] = jnp.zeros(
                    (buf.shape[0], _SLOT_BLOCK, buf.shape[2]), buf.dtype
                )


def _fold_gather(
    fold: _Fold, stage, sem, chunk: int, w_lo=0, first_ahead=False
) -> None:
    """Routed buffer rows [0, valid) <- the hidden rows of routed rows
    w_lo + [0, valid), as the bounded one-hot permute builds them (exact: one
    product per element), with non-finite values zeroed. The hidden states
    pass through `stage` ([K1 / chunk, MCAP, chunk], h's slot, free until the
    first gate_up ends) MCAP tokens at a time (the last block may be shorter;
    the first one's copies already started when ``first_ahead``); the weight
    chunks already in flight overlap it."""
    buf = fold.buf_ref
    topk = fold.rev_ref.shape[0]
    num_tokens = fold.ost_ref.shape[1]
    c1, mcap, _ = stage.shape
    valid = _fold_valid(fold, w_lo)
    for t0 in range(0, num_tokens, mcap):
        tb_rows = min(mcap, num_tokens - t0)
        copies = _fold_hidden_copies(fold, stage, sem, chunk, t0, tb_rows)

        def start(copies=copies):
            for cp in copies:
                cp.start()

        if t0:
            start()
        else:
            _when(
                not first_ahead if isinstance(first_ahead, bool)
                else jnp.logical_not(first_ahead),
                start,
            )
        for cp in copies:
            cp.wait()
        for i in range(c1):
            # 0 * NaN == NaN would reach every row; x * 0 is 0 for finite x.
            v = stage[i, 0:tb_rows, :]
            stage[i, 0:tb_rows, :] = jnp.where(v * 0 == 0, v, jnp.zeros_like(v))
        rev = fold.rev_ref[:, t0 : t0 + tb_rows]

        def block(b, carry, t0=t0, rev=rev, tb_rows=tb_rows):
            s0 = pl.multiple_of(b * _SLOT_BLOCK, _SLOT_BLOCK)
            slots_ = lax.broadcasted_iota(jnp.int32, (_SLOT_BLOCK, tb_rows), 0) + (
                s0 + w_lo
            )
            onehot = jnp.zeros((_SLOT_BLOCK, tb_rows), jnp.float32)
            for k in range(topk):
                onehot += (rev[k : k + 1, :] == slots_).astype(jnp.float32)
            hit = jnp.max(onehot, axis=1, keepdims=True) > 0
            onehot = onehot.astype(stage.dtype)
            for i in range(c1):
                idx = (i, pl.ds(s0, _SLOT_BLOCK), slice(None))
                g = jnp.dot(
                    onehot, stage[i, 0:tb_rows, :], preferred_element_type=jnp.float32
                )
                g = g.astype(buf.dtype)
                buf[idx] = g if t0 == 0 else jnp.where(hit, g, buf[idx])
            return carry

        lax.fori_loop(0, pl.cdiv(valid, _SLOT_BLOCK), block, 0)


def _fold_stages_all(num_tokens: int, mcap: int, k1: int, n: int) -> bool:
    """Whether the gather stages every token's hidden row at once
    (_fold_gather_staged): for more than two MCAP-token blocks, the blocked
    gather's serial copies, one-hot passes and merges outlast the first
    weight chunks' DMA; the [T, K1] bf16 stage fits in the accumulators'
    [2, MCAP, N] f32 (shared through run_scoped) while T <= 4 MCAP."""
    return 2 * mcap < num_tokens <= 4 * mcap and k1 == n


def _fold_stage_shape(fold: _Fold, mcap: int, k1: int) -> tuple[int, int, int]:
    """[blocks, 2 MCAP, K1]: token t at [t // (2 MCAP), t % (2 MCAP)]."""
    return (pl.cdiv(fold.ost_ref.shape[1], 2 * mcap), 2 * mcap, k1)


def _fold_stage_copies(fold: _Fold, stage, sem):
    """Every hidden row into ``stage``, one copy per stage block."""
    num_tokens = fold.ost_ref.shape[1]
    rows = stage.shape[1]
    return [
        pltpu.make_async_copy(
            fold.hid_hbm.at[pl.ds(j * rows, min(rows, num_tokens - j * rows))],
            stage.at[j, pl.ds(0, min(rows, num_tokens - j * rows))],
            sem,
        )
        for j in range(stage.shape[0])
    ]


def _fold_gather_staged(fold: _Fold, stage, sem, chunk: int, w_lo=0) -> None:
    """_fold_gather with every hidden row already in flight into ``stage``
    (_fold_stage_copies): one one-hot pass per routed-row block over all
    tokens, its stage blocks' products summed. Each routed row is still its
    one exact product plus exact zeros."""
    buf = fold.buf_ref
    topk = fold.rev_ref.shape[0]
    num_tokens = fold.ost_ref.shape[1]
    nblk, rows, _ = stage.shape
    sizes = [min(rows, num_tokens - j * rows) for j in range(nblk)]
    valid = _fold_valid(fold, w_lo)
    for cp in _fold_stage_copies(fold, stage, sem):
        cp.wait()
    for j, size in enumerate(sizes):

        def clean(r, carry, j=j):
            r0 = pl.multiple_of(r * _SUB, _SUB)
            v = stage[j, pl.ds(r0, _SUB), :]
            # 0 * NaN == NaN would reach every row; x * 0 is 0 for finite x.
            stage[j, pl.ds(r0, _SUB), :] = jnp.where(v * 0 == 0, v, jnp.zeros_like(v))
            return carry

        lax.fori_loop(0, size // _SUB, clean, 0)

    def block(b, carry):
        s0 = pl.multiple_of(b * _SLOT_BLOCK, _SLOT_BLOCK)
        onehots = []
        for j, size in enumerate(sizes):
            rev = fold.rev_ref[:, j * rows : j * rows + size]
            slots_ = lax.broadcasted_iota(jnp.int32, (_SLOT_BLOCK, size), 0) + (
                s0 + w_lo
            )
            onehot = jnp.zeros((_SLOT_BLOCK, size), jnp.float32)
            for k in range(topk):
                onehot += (rev[k : k + 1, :] == slots_).astype(jnp.float32)
            onehots.append(onehot.astype(stage.dtype))
        for i in range(buf.shape[0]):
            g = None
            for j, size in enumerate(sizes):
                part = jnp.dot(
                    onehots[j],
                    stage[j, 0:size, i * chunk : (i + 1) * chunk],
                    preferred_element_type=jnp.float32,
                )
                g = part if g is None else g + part
            buf[i, pl.ds(s0, _SLOT_BLOCK), :] = g.astype(buf.dtype)
        return carry

    lax.fori_loop(0, pl.cdiv(valid, _SLOT_BLOCK), block, 0)


def _fold_combine(fold: _Fold, out_hbm, osem, chunk: int, cols: int, w_lo=0) -> None:
    """out[t] = sum_k w[t, k] * routed[rev[t, k]] over the valid prefix, as
    bounded_onehot_combine computes it (same one-hot matrix, same contraction
    length, f32 accumulation), from the routed rows in VMEM.

    When the buffer holds T rows, each column block's output rows replace the
    routed rows it read (the first T rows of its columns, which no other
    block reads), and each k-slice leaves in one copy once its blocks are
    done: a few copies all in flight. Otherwise each block goes out through
    the double-buffered output stage."""
    buf, comb, ost = fold.buf_ref, fold.comb_ref, fold.ost_ref
    num_tokens, n = out_hbm.shape
    valid = _fold_valid(fold, w_lo)
    caps = _fold_caps(fold.rcap)
    in_place = _fold_in_place(num_tokens, buf.shape[1])

    def out_copy(ci):
        if in_place:
            return pltpu.make_async_copy(
                buf.at[ci, pl.ds(0, num_tokens)],
                out_hbm.at[:, pl.ds(ci * chunk, chunk)],
                osem.at[0],
            )
        return pltpu.make_async_copy(
            ost.at[ci % 2], out_hbm.at[:, pl.ds(ci * cols, cols)], osem.at[ci % 2]
        )

    def branch(cap):
        if "comb" not in fold.overlap:
            _fold_comb_build(fold, cap, w_lo)
        row = lax.broadcasted_iota(jnp.int32, (cap, cols), 0)

        def block(xi, lo):
            rows = buf[xi, 0:cap, lo : lo + cols]
            if "mask" not in fold.overlap:
                # Rows past the valid prefix were never written.
                rows = jnp.where(row < valid, rows, jnp.zeros_like(rows))
            return jnp.dot(
                comb[0:num_tokens, :cap], rows, preferred_element_type=jnp.float32
            ).astype(buf.dtype)

        if in_place:
            # A loop over k-slices, not unrolled: each slice is a few large
            # matmuls, and the unrolled copies per slot cap were a quarter of
            # the kernel's code (reloaded at every call in a decode layer).
            def k_slice(xi, carry):
                for lo in range(0, chunk, cols):
                    buf[xi, 0:num_tokens, lo : lo + cols] = block(xi, lo)
                out_copy(xi).start()
                return carry

            lax.fori_loop(0, buf.shape[0], k_slice, 0)

            def drain(xi, carry):
                out_copy(xi).wait()
                return carry

            lax.fori_loop(0, buf.shape[0], drain, 0)
            return
        steps = n // cols
        for ci in range(steps):
            if ci >= 2:
                out_copy(ci - 2).wait()
            ost[ci % 2] = block(*divmod(ci * cols, chunk))
            out_copy(ci).start()
        for ci in range(max(0, steps - 2), steps):
            out_copy(ci).wait()

    idx = sum((valid > c).astype(jnp.int32) for c in caps[:-1])
    if len(caps) == 1:
        branch(caps[0])
    else:
        lax.switch(idx, [functools.partial(branch, c) for c in caps])


def _fold_combine_add(fold: _Fold, out_hbm, osem, chunk: int, cols: int, w_lo) -> None:
    """A later window's combine over all rcap slots (rows past its valid ones
    masked), added to the bf16 output the earlier windows wrote; one column
    block at a time, in a loop (overflow steps only: kept small)."""
    buf, comb, ost = fold.buf_ref, fold.comb_ref, fold.ost_ref
    num_tokens, _ = out_hbm.shape
    rcap = fold.rcap
    valid = _fold_valid(fold, w_lo)
    if "comb" not in fold.overlap:
        _fold_comb_build(fold, rcap, w_lo)
    row = lax.broadcasted_iota(jnp.int32, (rcap, cols), 0)

    def k_slice(xi, carry):
        for lo in range(0, chunk, cols):
            col = pl.multiple_of(xi * chunk + lo, cols)
            blk = out_hbm.at[:, pl.ds(col, cols)]
            prev = pltpu.make_async_copy(blk, ost.at[0], osem.at[0])
            prev.start()
            rows = buf[xi, 0:rcap, lo : lo + cols]
            rows = jnp.where(row < valid, rows, jnp.zeros_like(rows))
            y = jnp.dot(comb[0:num_tokens, :], rows, preferred_element_type=jnp.float32)
            prev.wait()
            ost[0] = (y + ost[0].astype(jnp.float32)).astype(ost.dtype)
            done = pltpu.make_async_copy(ost.at[0], blk, osem.at[0])
            done.start()
            done.wait()
        return carry

    lax.fori_loop(0, buf.shape[0], k_slice, 0)


def vmem_bytes(
    k1, f, n, chunk, slots, mcap, out_itemsize=2, qb=_QB, scale_cols=None
) -> int:
    x = 3 * mcap * k1 * 2
    acc = 2 * mcap * n * 4
    o = (2 * (mcap + _SUB) + _SUB) * n * out_itemsize
    w = slots * chunk * n  # fp4 takes a byte per element in VMEM
    s = slots * _gmm.align_to(chunk // qb, 8) * (scale_cols or n) * 4
    return x + acc + o + w + s


def gmm_decode_stream_mlp(
    lhs: jax.Array,  # [Mp, K1] bf16, Mp % 16 == 0
    rhs1: jax.Array,  # [G, K1, 2F] fp4
    rhs2: jax.Array,  # [G, F, N] fp4
    group_sizes: jax.Array,  # int32[size_lhs_group]
    rhs1_scale: jax.Array,  # [G, K1/128, 1, 2F] f32, or bf16 pairs (scale_pairs)
    rhs2_scale: jax.Array,  # [G, F/128, 1, N] as rhs1_scale
    group_offset: jax.Array,  # int32[1]
    *,
    fuse_act: str,
    out_dtype,
    chunk_rows: int,
    slots: int,
    max_group_size: int | None = None,
    interpret: bool = False,
    w_load: str = "tile",
) -> jax.Array:
    size_m, k1 = lhs.shape
    g, k1w, n = rhs1.shape
    sub = k1 // k1w
    f = rhs2.shape[1]
    buckets, bf16_from = plan(size_m, max_group_size)
    mcap = buckets[-1]
    max_ent = g + pl.cdiv(size_m, _SUB)
    out_dtype = jnp.dtype(out_dtype or lhs.dtype)
    rhs1_scale, rhs2_scale = _stream_scale(rhs1_scale), _stream_scale(rhs2_scale)
    qb = k1w // rhs1_scale.shape[1]
    s_cols = rhs1_scale.shape[-1]
    need = vmem_bytes(k1, f, n, chunk_rows, slots, mcap, out_dtype.itemsize, qb, s_cols)
    capacity = 64 << 20 if interpret else pltpu.get_tpu_info().vmem_capacity_bytes
    vmem_limit = min(
        int(capacity * 0.9),
        _gmm.align_to(need + _VMEM_MARGIN, 1 << 20),
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    kernel = functools.partial(
        _kernel,
        num_groups=g,
        chunk=chunk_rows,
        slots=slots,
        buckets=buckets,
        bf16_from=bf16_from,
        fuse_act=fuse_act,
        w_load=w_load,
        sub=sub,
    )
    w_bytes = g * (k1w * n + f * n) // 2 + g * (k1w + f) // qb * s_cols * 4
    call = pl.pallas_call if interpret else tight_vmem.pallas_call
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return call(
        kernel,
        **extra,
        out_shape=jax.ShapeDtypeStruct((size_m, n), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[hbm, hbm, hbm, hbm, hbm],
            out_specs=hbm,
            scratch_shapes=[
                pltpu.VMEM((3, k1 // chunk_rows, mcap, chunk_rows), lhs.dtype),
                pltpu.VMEM((2, mcap, n), jnp.float32),
                pltpu.VMEM((2, mcap + _SUB, n), out_dtype),
                pltpu.VMEM((_SUB, n), out_dtype),
                pltpu.VMEM((slots, chunk_rows, n), rhs1.dtype),
                pltpu.VMEM((slots, chunk_rows // qb, s_cols), rhs1_scale.dtype),
                pltpu.SMEM((3, max_ent), jnp.int32),
                pltpu.SMEM((3,), jnp.int32),
                pltpu.SemaphoreType.DMA((slots, 2)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit,
            disable_bounds_checks=True,
        ),
        name=f"gmm_decode_stream-g_{g}-m_{size_m}-k_{k1}-f_{f}-c_{chunk_rows}x{slots}-{w_load}"
        f"-b_{'_'.join(map(str, buckets))}",
        cost_estimate=pl.CostEstimate(
            flops=2 * size_m * (k1 * n + f * n),
            bytes_accessed=w_bytes + size_m * (k1 + n) * 2,
            transcendentals=0,
        ),
    )(
        group_sizes,
        group_offset,
        lhs,
        rhs1,
        rhs1_scale,
        rhs2,
        rhs2_scale,
    )


def _stream_scale(scale: jax.Array) -> jax.Array:
    """f32, or bf16 pairs as stored (the kernel widens them in VMEM)."""
    return scale if scale_pairs.is_packed(scale) else scale.astype(jnp.float32)


def fold_vmem_bytes(
    num_tokens, k1, f, n, chunk, slots, mcap, rcap, qb=_QB, scale_cols=None
) -> int:
    """VMEM of the folded kernel: h only in x, the routed-row buffer and the
    combine matrix instead of the output rows, a [T, ACT] output stage (two
    when the combine cannot write in place)."""
    x = mcap * k1 * 2
    acc = 2 * mcap * n * 4  # also holds _fold_gather_staged's stage
    buf = (rcap + mcap) * k1 * 2
    comb = _gmm.align_to(num_tokens, 128) * _gmm.align_to(rcap, 128) * 2
    ost_slots = 1 if _fold_in_place(num_tokens, rcap + mcap) else 2
    ost = ost_slots * num_tokens * math.gcd(chunk, _ACT_COLS) * 2
    w = slots * chunk * n
    s = slots * _gmm.align_to(chunk // qb, 8) * (scale_cols or n) * 4
    return x + acc + buf + comb + ost + w + s


def fold_rcap(
    num_tokens, topk, k1, f, n, chunk, slots, max_rcap=0, pad_rows=False, sub=1
) -> int | None:
    """Routed rows the folded kernel keeps in VMEM: all T * topk if they fit,
    else the largest power-of-two multiple of 128 that does (one of the
    bounded combine's slot caps, so its contraction length is kept); a step
    with more valid rows runs in further windows. With ``sub`` 2 (half-expert
    units) the rows counted are the picks, T * topk / 2. None if 128 rows do not fit
    or the shapes do not suit the fold (T in whole 16-row tiles, T * topk in
    whole 128-row blocks, or with ``pad_rows`` rounded up to them: rows past
    T * topk are never valid)."""
    # Units (sub 2): a rank takes about as many unit routes as whole experts
    # take routes, so the cap is sized on the picks; a step past it runs in
    # further windows (rcap < T * topk compiles them).
    size_m = num_tokens * topk // sub
    buckets, _ = plan(size_m, num_tokens)  # as gmm_decode_stream_fold
    mcap = buckets[-1]
    if num_tokens % _SUB or n != k1 or (size_m % _SLOT_BLOCK and not pad_rows):
        return None
    size_m = _gmm.align_to(size_m, _SLOT_BLOCK)
    try:
        capacity = pltpu.get_tpu_info().vmem_capacity_bytes
    except ValueError:  # not a TPU (CPU tests)
        capacity = 64 << 20
    budget = int(capacity * 0.9) - _VMEM_MARGIN
    caps, cap = [], _SLOT_BLOCK
    while cap < size_m:
        caps.append(cap)
        cap *= 2
    caps.append(size_m)
    fits = [
        c
        for c in caps
        if (not max_rcap or c <= max_rcap)
        and fold_vmem_bytes(num_tokens, k1, f, n, chunk, slots, mcap, c) <= budget
    ]
    return fits[-1] if fits else None


def gmm_decode_stream_fold(
    hidden: jax.Array,  # [T, K1] bf16
    argsort_revert_indices: jax.Array,  # int32[T * topk] or [topk, T | Tp]: rows
    weights: jax.Array,  # [T, topk] bf16, zero for routes not computed here
    valid_count: jax.Array,  # int32[1]: routed rows in the expert-sorted prefix
    rhs1: jax.Array,  # [G, K1, 2F] fp4
    rhs2: jax.Array,  # [G, F, K1] fp4
    group_sizes: jax.Array,  # int32[G]
    rhs1_scale: jax.Array,  # [G, K1/128, 1, 2F] f32, or bf16 pairs (scale_pairs)
    rhs2_scale: jax.Array,  # [G, F/128, 1, K1] as rhs1_scale
    group_offset: jax.Array,  # int32[1]
    *,
    fuse_act: str,
    chunk_rows: int,
    slots: int,
    rcap: int,
    interpret: bool = False,
    w_load: str = "tile",
    overlap: str = "",
) -> jax.Array:
    """bounded_onehot_combine(gmm_decode_stream_mlp(bounded_onehot_permute(
    hidden)), weights) as one kernel, for any valid_count.

    The routed rows never leave VMEM: the prologue gathers each valid routed
    row's hidden row (the one-hot matmul of the permute, exact) into a VMEM
    buffer under the first weight chunks' DMA; gate_up reads an entry's rows
    there in place, and the entry's out rows (rounded to bf16 as before)
    replace them; the epilogue runs the combine's one-hot matmul over that
    buffer and writes [T, K1] once. Same values as the three calls: the
    permute and the stream rows are the same, and the combine is the same
    matrix product over the same slot cap (only signed zeros of the gathered
    rows may differ).

    The buffer holds rcap routed rows. A step with more valid rows runs the
    rest in further windows of rcap rows inside the kernel, each streaming
    its experts' weights again and adding its combine to the bf16 output, so
    callers need no fallback path; those steps alone round the output once
    per window (and may split an expert's rows at a window edge).
    """
    num_tokens, k1 = hidden.shape
    topk = weights.shape[1]
    size_m = num_tokens * topk
    g, k1w, n = rhs1.shape
    sub = k1 // k1w
    f = rhs2.shape[1]
    # Units (sub 2) route each pick twice: tile their rows as the picks'.
    buckets, bf16_from = plan(size_m // sub, num_tokens)
    mcap = buckets[-1]
    assert num_tokens % _SUB == 0 and rcap % _SLOT_BLOCK == 0
    assert slots >= 2  # the early first chunk is taken up in the ring prologue
    assert rcap <= _gmm.align_to(size_m, _SLOT_BLOCK)
    # The combine matrix is built [Tp, rcap] from rev / weights on Tp lanes
    # (whole lane tiles for its transpose); tokens past T match no row.
    tp = _gmm.align_to(num_tokens, 128)
    max_ent = g + pl.cdiv(size_m, _SUB)
    dtype = hidden.dtype
    cols = math.gcd(chunk_rows, _ACT_COLS)
    rhs1_scale, rhs2_scale = _stream_scale(rhs1_scale), _stream_scale(rhs2_scale)
    qb = k1w // rhs1_scale.shape[1]
    s_cols = rhs1_scale.shape[-1]
    need = fold_vmem_bytes(
        num_tokens, k1, f, n, chunk_rows, slots, mcap, rcap, qb, s_cols
    )
    capacity = 64 << 20 if interpret else pltpu.get_tpu_info().vmem_capacity_bytes
    vmem_limit = min(int(capacity * 0.9), _gmm.align_to(need + _VMEM_MARGIN, 1 << 20))
    ost_slots = 1 if _fold_in_place(num_tokens, rcap + mcap) else 2
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    stage_all = _fold_stages_all(num_tokens, mcap, k1, n)
    kernel = functools.partial(
        _kernel,
        rcap=rcap,
        overlap=overlap,
        stage_all=stage_all,
        num_groups=g,
        chunk=chunk_rows,
        slots=slots,
        buckets=buckets,
        bf16_from=bf16_from,
        fuse_act=fuse_act,
        w_load=w_load,
        sub=sub,
    )
    w_bytes = g * (k1w * n + f * n) // 2 + g * (k1w + f) // qb * s_cols * 4
    call = pl.pallas_call if interpret else tight_vmem.pallas_call
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    if argsort_revert_indices.ndim == 2:
        assert argsort_revert_indices.shape in ((topk, num_tokens), (topk, tp))
        revert_t = argsort_revert_indices
    else:
        revert_t = argsort_revert_indices.reshape(num_tokens, topk).T
    weights_t = weights.T.astype(dtype)
    if tp != num_tokens:
        if revert_t.shape[1] != tp:
            revert_t = jnp.pad(
                revert_t, ((0, 0), (0, tp - num_tokens)), constant_values=-1
            )
        weights_t = jnp.pad(weights_t, ((0, 0), (0, tp - num_tokens)))
    return call(
        kernel,
        **extra,
        out_shape=jax.ShapeDtypeStruct((num_tokens, n), dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=[hbm, vmem, vmem, hbm, hbm, hbm, hbm],
            out_specs=hbm,
            scratch_shapes=[
                pltpu.VMEM((1, k1 // chunk_rows, mcap, chunk_rows), dtype),
                *([] if stage_all else [pltpu.VMEM((2, mcap, n), jnp.float32)]),
                pltpu.VMEM((k1 // chunk_rows, rcap + mcap, chunk_rows), dtype),
                pltpu.VMEM((tp, rcap), dtype),
                pltpu.VMEM((ost_slots, num_tokens, cols), dtype),
                pltpu.VMEM((slots, chunk_rows, n), rhs1.dtype),
                pltpu.VMEM((slots, chunk_rows // qb, s_cols), rhs1_scale.dtype),
                pltpu.SMEM((3, max_ent), jnp.int32),
                pltpu.SMEM((3,), jnp.int32),
                pltpu.SemaphoreType.DMA((slots, 2)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit,
            disable_bounds_checks=True,
        ),
        name=f"gmm_decode_stream_fold-g_{g}-t_{num_tokens}-k_{k1}-f_{f}"
        f"-c_{chunk_rows}x{slots}-r_{rcap}-b_{'_'.join(map(str, buckets))}"
        f"{'-o_' + overlap.replace('+', '_') if overlap else ''}",
        cost_estimate=pl.CostEstimate(
            flops=2 * size_m * (k1 * n + f * n),
            bytes_accessed=w_bytes + num_tokens * (k1 + n) * 2,
            transcendentals=0,
        ),
    )(
        group_sizes,
        group_offset,
        valid_count.astype(jnp.int32),
        hidden,
        revert_t,
        weights_t,
        rhs1,
        rhs1_scale,
        rhs2,
        rhs2_scale,
    )


def gate_up_sub(rhs1, rhs2) -> int:
    """K-slices per row of rhs1: 1, or 2 for a `merge_gate_up` layout (the
    down projection's output width is the contraction depth K1)."""
    return rhs2.shape[2] // rhs1.shape[1]


def merge_gate_up(w: jax.Array, chunk: int) -> jax.Array:
    """rhs1 ``[G, K1, 2F]`` (or its ``[G, K1 / 128, 1, 2F]`` scales) with
    2F == K1 / 2, laid out for the streamed kernels as ``[G, K1 / 2, K1]``:
    k-slices 2c and 2c + 1 of ``chunk`` rows side by side in row block c, so
    a gate_up chunk is one ``[chunk, K1]`` block, as a down chunk is.
    ``chunk`` counts the array's own rows (``chunk / 128`` for scales)."""
    g, rows = w.shape[0], w.shape[1]
    mid, cols = w.shape[2:-1], w.shape[-1]
    w = w.reshape(g, rows // (2 * chunk), 2, chunk, *mid, cols)
    w = jnp.moveaxis(w, 2, -2)
    return w.reshape(g, rows // 2, *mid, 2 * cols)
