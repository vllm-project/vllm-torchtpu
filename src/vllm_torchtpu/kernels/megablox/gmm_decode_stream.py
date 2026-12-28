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

import contextlib
import functools
import math
import os
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import tight_vmem
from vllm_torchtpu.kernels.megablox import gmm_v2 as _gmm
from vllm_torchtpu.kernels.megablox import scale_pairs

# MKB_KA_SCOPES=1: named scopes inside the stream (scan / fold gather / chunk loop / drain / fold combine) for
# profiles with --xla_enable_custom_call_region_trace; off = no scopes (same program).
_SCOPES = os.environ.get("MKB_KA_SCOPES", "") == "1"


def _scope(name):
    return jax.named_scope(name) if _SCOPES else contextlib.nullcontext()


_QB = 128  # quant block rows (NVFP4 requantized to block 128)
_NCOL = 256  # output columns per matmul (MXU width)
_SUB = 16  # bf16 sublane tiling of lhs / out rows
_ACT_COLS = 512  # columns per activation / output-merge step
_VMEM_MARGIN = 2 << 20  # Mosaic internal scratch over vmem_bytes()
# Largest '@<max size_m>' of TPU_GMM_V2_DECODE_STREAM. Up to
# gmm_v2.FP8_DECODE_MAX_M the stream gives gmm_v2's decode-tile values. Past
# it (short prefill chunks, e.g. 1024 tokens x top-4 = 4096 routed rows) gmm_v2
# runs its prefill tiles (fp8 x fp8 with TPU_GMM_FP8_W8A8) and the stream,
# with bf16 lhs rows, gives other (unquantized-lhs) values. VMEM does not grow
# with size_m (one entry of at most 128 rows at a time; the entry table is
# SMEM), but a group of more than 128 rows re-streams its expert per entry,
# so the stream pays only while the local groups stay small.
STREAM_MAX_M = 16384


def plan(
    size_m: int, max_group_size: int | None, max_bucket: int | None = None
) -> tuple[tuple[int, ...], int | None]:
    """(row buckets of one entry, first bucket fed bf16-dequantized or None).

    An entry is a group's rows, split as gmm_v2 splits groups into tiles of
    at most buckets[-1] rows counted from the 16-row slab start. Up to
    FP8_SMALL_DECODE_MAX_M rows gmm_v2 feeds every tile fp8 (rows are
    independent, so any bucket gives its results). Above it, gmm_v2's tiles
    are 128 rows with buckets 16/32/48 on the fp8 feed and 128 dequantized to
    bf16 before the matmul; the same split and feeds are used here.
    max_bucket (fp8 feed only) caps the largest bucket: fewer compiled bucket
    bodies, and a group past it is split into more entries (same values, its
    expert streamed once per entry).
    """
    max_rows = min(max_group_size or size_m, size_m)
    if size_m <= _gmm.FP8_SMALL_DECODE_MAX_M:
        cap = min(_gmm.align_to(max_rows + _SUB - 1, _SUB), 128, max_bucket or 128)
        assert cap % _SUB == 0, f"max_bucket {max_bucket}: a multiple of {_SUB}"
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
    if max_m > STREAM_MAX_M:
        raise ValueError(
            f"TPU_GMM_V2_DECODE_STREAM={raw!r}: max size_m <= {STREAM_MAX_M}"
        )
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
    if k1w != k1 or g2 != g or n1 != 2 * f or n2 != n1:
        return "shapes"
    if k1 % chunk_rows or f % chunk_rows:
        return "chunk rows"
    if (
        rhs1_scale.shape[:3] != (g, k1 // _QB, 1)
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


def weight_chunk_copies(w_hbm, s_hbm, w_ref, s_ref, wsem, e, r, slot, chunk, kbc):
    """The stream's DMAs of k-slice r (chunk rows) of group e's weights and
    block scales into ring slot `slot`."""
    return (
        pltpu.make_async_copy(
            w_hbm.at[e, pl.ds(pl.multiple_of(r * chunk, chunk), chunk)],
            w_ref.at[slot],
            wsem.at[slot, 0],
        ),
        pltpu.make_async_copy(
            s_hbm.at[e, pl.ds(r * kbc, kbc), 0],
            # a col_passes stream's scale slots are [f / chunk, kbc, cols] (gmm_decode_stream_mlp); a k-slice fills one
            s_ref.at[slot] if len(s_ref.shape) == 3 else s_ref.at[slot, 0],
            wsem.at[slot, 1],
        ),
    )


# The weight ring (weight slots, scale slots, their DMA semaphores): their
# indices in gmm_decode_stream_mlp's parts= scratch.
RING_AT = (4, 5, 8)


def ring_refs(scratch):
    """The stream's weight ring among its parts= scratch (refs or shapes)."""
    return tuple(scratch[i] for i in RING_AT)


def _kernel(
    *refs,
    rcap: int = 0,
    overlap: str = "",
    combine_cols: int = 0,
    compact: int = 0,
    **kw,
):
    """Plain: lhs rows in, routed out rows out. With rcap > 0 (fold): hidden
    states in, combined token rows out (see gmm_decode_stream_fold)."""
    if not rcap:
        refs = list(refs)
        # row_mask: the second output (after out_hbm, refs[7]) is the row mask.
        mask_ref = refs.pop(8) if kw.pop("row_mask", False) else None
        if kw.get("col_passes", 1) > 1 and kw.pop("widen_scales", False):
            kw["sw_ref"] = refs.pop()
        _stream(*refs, fold=None, mask_ref=mask_ref, **kw)
        return
    (gs_ref, go_ref, vc_ref, hid_hbm, rev_ref, wt_ref, w1_hbm, s1_hbm, w2_hbm,
     s2_hbm, out_hbm, x_ref, a_ref, buf_ref, comb_ref, ost_ref, w_ref, s_ref,
     ent_ref, cnt_ref, wsem, xsem, osem) = refs
    _stream(
        gs_ref, go_ref, None, w1_hbm, s1_hbm, w2_hbm, s2_hbm, out_hbm, x_ref,
        a_ref, None, None, w_ref, s_ref, ent_ref, cnt_ref, wsem, xsem, osem,
        fold=_Fold(
            vc_ref, hid_hbm, rev_ref, wt_ref, buf_ref, comb_ref, ost_ref, rcap, overlap,
            combine_cols, compact,
        ),
        **kw,
    )


class _Fold(NamedTuple):
    vc_ref: object  # SMEM int32[1]: valid routed rows (the expert-sorted prefix)
    hid_hbm: object  # HBM [T, K1] bf16 hidden states
    rev_ref: object  # VMEM int32[topk, T lanes]: routed row of each (token, k), -1 on pad lanes
    wt_ref: object  # VMEM [topk, T lanes] out dtype: routing weights, 0 if not local
    buf_ref: object  # VMEM [K1 / chunk, rcap + MCAP, chunk]: lhs rows, then out rows
    comb_ref: object  # VMEM [T, rcap] out dtype: combine matrix
    ost_ref: object  # VMEM [2, T, ACT] out dtype: output column stage
    rcap: int
    # "+"-joined items of TPU_MOE_DECODE_STREAM_FOLD_OVERLAP (see _fold_prep)
    overlap: str = ""
    # Output columns per combine step (TPU_MOE_DECODE_STREAM_FOLD_COMBINE_COLS;
    # 0: gcd(chunk, _ACT_COLS)). Each output element is the same contraction
    # over the same slots whatever the column split: same bits.
    combine_cols: int = 0
    # Cold loops run rolled (TPU_MOE_DECODE_STREAM_FOLD_COMPACT, `_col_steps`):
    # 0 none; 1 the per-entry activation and write-back and the combine
    # matrix; 2 also the mask zeroing, the hidden-state sanitize and the
    # combine's column steps.
    compact: int = 0


def first_chunk_copies(w1_hbm, s1_hbm, w_ref, s_ref, wsem, i, chunk, group=0):
    """The weight + scale copies of chunk i (gate_up rows [i * chunk, (i + 1) * chunk)) of local group `group` into
    ring slot i: _stream's chunk_copies(i) when entry 0 is that group (a parent prefetch, _stream spec)."""
    kbc = chunk // (w1_hbm.shape[1] // s1_hbm.shape[1])
    return (pltpu.make_async_copy(w1_hbm.at[group, pl.ds(i * chunk, chunk)], w_ref.at[i], wsem.at[i, 0]),
            pltpu.make_async_copy(s1_hbm.at[group, pl.ds(i * kbc, kbc), 0], s_ref.at[i], wsem.at[i, 1]))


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
    a_ref,  # VMEM [2, MCAP, N] f32: gate_up acc, down acc
    o_ref,  # VMEM [2, MCAP + 16, N] out dtype: output rows of 2 entries (None, fold)
    cs_ref,  # VMEM [16, N] out dtype: the open 16-row output slab (None, fold)
    w_ref,  # VMEM [slots, chunk, N] fp4
    s_ref,  # VMEM [slots, chunk / 128, N or N / 2] as s1
    ent_ref,  # SMEM [3, max entries] int32: group, first row, rows
    cnt_ref,  # SMEM [3] int32: entries, out DMA rows of entry slot 0 / 1
    wsem,  # DMA [slots, 2]
    xsem,  # DMA [2]
    osem,  # DMA [2]
    zslab=None,  # VMEM [16, N] out dtype: zeros for the out rows past the prefix (zero_tail)
    zsem=None,  # DMA [1] (zero_tail)
    *,
    mask_ref=None,  # VMEM [Mp, 1] int32 out: 1 on the prefix's rows (row_mask)
    num_groups: int,
    chunk: int,
    slots: int,
    buckets: tuple[int, ...],
    bf16_from: int | None,
    fuse_act: str,
    w_load: str = "tile",
    fold: "_Fold | None" = None,
    pre=None,
    under=(),
    acc_share: bool = False,
    spec: int = 0,
    spec_group: int = 0,
    issued=None,
    col_passes: int = 1,
    on_pass=None,
    pass_block=None,
    x_in_place: bool = False,
    sw_ref=None,
):
    """acc_share (plain stream, parent kernels only): one f32 accumulator [1, MCAP, N] for gate_up and down (the
    gate_up sums are dead once act has read them, before the entry's first down chunk zeroes it; the next entry's
    gate_up zeroes it after the out rows left it): the same bits, MCAP * N * 4 bytes less VMEM.
    spec / spec_group (plain stream, parent kernels): the parent already started the weight / scale copies of the
    first `spec` chunks (gate_up rows) of local group spec_group into ring slots 0..spec-1 (first_chunk_copies, the
    same descriptors / semaphores as start_chunk). When entry 0 is that group the stream does not issue them again
    (a prefetch: the same bytes land in the same slots, so the same bits); otherwise it waits for them and issues its
    own; with no chunk at all it only waits. spec <= slots - 1.
    pre / under / issued: parent hooks (mkb ep_routed overlap knobs; default none = the served body). pre() runs once the
    first slots - 1 weight-chunk DMAs are in flight and before entry 0's lhs copy starts (so it may still write the
    lhs rows); it is skipped when no chunk streams. under[i]() runs in step i, after that step's weight DMA issue
    and before its waits (all slots chunks in flight), or after the stream when it has at most i steps.
    issued (a traced bool): when true, the parent has already started the
    first `slots` weight chunks, one per ring slot (entry 0's first gate_up
    k-slices, weight_chunk_copies(w1, s1, ..., e=entry 0's group, r=i,
    slot=i)), so neither the prologue nor step 0 does; entry 0 must exist and
    be that group (the parent knows it from the routes alone).

    col_passes > 1 (parent kernels, lhs / out VMEM refs): every entry's
    gate_up streams first (its h replaces its own lhs rows, columns [0, F)),
    then the down chunks in col_passes passes over N / col_passes output
    columns each (per pass: each entry's k-slices of those columns, in order).
    Each output element sums the same block products in the same order, so
    the values are the plain stream's. x_in_place (parent kernels, lhs a VMEM
    ref with buckets[-1] spare rows): gate_up reads the entry's lhs rows in
    place (no row DMAs; same values). pass_block(p) (static p -> traced int,
    default p) is the column block pass p covers. on_pass(p) runs once pass p's output
    columns are final in out (p < col_passes - 1; the parent's own epilogue
    follows the last), also when no chunk streams. The lhs ref (VMEM) needs
    buckets[-1] rows past its last entry's slab: the matmuls read a bucket's
    rows from the slab start in place."""
    k1 = w1_hbm.shape[1]
    n = w1_hbm.shape[2]
    f = w2_hbm.shape[1]
    mcap = buckets[-1]
    c1 = k1 // chunk
    ce = c1 + f // chunk
    packed = scale_pairs.is_packed(s1_hbm)
    qb = k1 // s1_hbm.shape[1]  # quant block rows (the scales say which)
    kbc = chunk // qb
    act_cols = math.gcd(chunk, _ACT_COLS)
    h_slot = 2 if fold is None and not x_in_place else 0  # x_in_place: x_ref holds h only
    assert not acc_share or fold is None, "acc_share: plain stream only"
    assert not spec or (fold is None and spec <= slots - 1 and spec <= k1 // chunk), (spec, slots, fold is None)
    a_out = 0 if acc_share else 1  # the down accumulator
    compact = fold is not None and fold.compact >= 1
    assert issued is None or (fold is None and slots <= c1), (
        "issued: plain stream, first chunks all gate_up"
    )
    if col_passes > 1:
        assert fold is None and zslab is None and w_load == "tile" and bf16_from is None, (
            "col_passes: plain stream, fp8 feed, no zero_tail"
        )
        _stream_cols(
            gs_ref, go_ref, lhs_hbm, w1_hbm, s1_hbm, w2_hbm, s2_hbm, out_hbm, x_ref, a_ref, o_ref,
            cs_ref, w_ref, s_ref, ent_ref, cnt_ref, wsem, xsem, osem, mask_ref=mask_ref,
            num_groups=num_groups, chunk=chunk, slots=slots, buckets=buckets, fuse_act=fuse_act,
            pre=pre, under=under, issued=issued, col_passes=col_passes, on_pass=on_pass,
            pass_block=pass_block, sw_ref=sw_ref,
        )
        return

    # Entries in row order: each hit group split as gmm_v2's fill_metadata
    # splits it into tiles of at most mcap rows from the slab start.
    group_offset = go_ref[0]
    cnt_ref[0] = 0
    cnt_ref[1] = 0
    cnt_ref[2] = 0

    def scan(lg, m_off):
        g = lg - group_offset
        size = gs_ref[lg]

        @pl.when(jnp.logical_and(size > 0, g >= 0))
        def _():
            lo = m_off % _SUB
            first = jnp.minimum(mcap - lo, size)
            pieces = 1 + pl.cdiv(size - first, mcap)

            def piece(p, cur):
                rows = jnp.minimum(mcap - cur % _SUB, m_off + size - cur)
                k = cnt_ref[0]
                ent_ref[0, k] = g
                ent_ref[1, k] = cur
                ent_ref[2, k] = rows
                cnt_ref[0] = k + 1
                return cur + rows

            lax.fori_loop(0, pieces, piece, m_off)

        return m_off + size

    with _scope("mk_s26d1_scan"):
        total = lax.fori_loop(0, group_offset + num_groups, scan, jnp.int32(0))
    num_ent = cnt_ref[0]
    num_chunks = num_ent * ce

    # zero_tail: the entries write out rows [0, ceil16(total)) (the last slab's
    # rows past the groups as zeros); the 16-row slabs above it get zeros from
    # a VMEM slab, copied under the weight stream and waited for at the end.
    if mask_ref is not None:
        rows_iota = lax.broadcasted_iota(jnp.int32, mask_ref.shape, 0)
        mask_ref[...] = (rows_iota < total).astype(jnp.int32)
    tail_slabs = 0 if zslab is None else out_hbm.shape[0] // _SUB
    tail_from = pl.cdiv(total, _SUB) * _SUB

    def tail_copy(b):
        return pltpu.make_async_copy(
            zslab, out_hbm.at[pl.ds(b * _SUB, _SUB)], zsem.at[0]
        )

    if tail_slabs:
        zslab[...] = jnp.zeros(zslab.shape, zslab.dtype)
        for b in range(tail_slabs):

            @pl.when(b * _SUB >= tail_from)
            def _():
                tail_copy(b).start()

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
            for i in range(c1)
        ]

    def chunk_copies(t, w1_side: bool):
        """The weight and scale copies of chunk t from rhs1 or rhs2."""
        c = t % ce
        e = ent_ref[0, t // ce]
        if w1_side:
            w_hbm, s_hbm, r = w1_hbm, s1_hbm, jnp.where(c < c1, c, 0)
        else:
            w_hbm, s_hbm, r = w2_hbm, s2_hbm, jnp.where(c < c1, 0, c - c1)
        return weight_chunk_copies(
            w_hbm, s_hbm, w_ref, s_ref, wsem, e, r, t % slots, chunk, kbc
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

    def compute(t, mb):
        slot = t % slots
        j = t // ce
        c = t % ce
        _, m_off, rows, a = ent(j)
        is_w2 = c >= c1
        cc = jnp.where(is_w2, c - c1, c)
        xs = jnp.where(is_w2, h_slot, j % 2)
        ai = 0 if acc_share else is_w2.astype(jnp.int32)
        bf16 = bf16_from is not None and mb >= bf16_from

        @pl.when(cc == 0)
        def _():
            a_ref[ai, 0:mb, :] = jnp.zeros((mb, n), jnp.float32)

        if x_in_place:  # gate_up reads the entry's lhs rows in place (a bucket from its slab start)
            x = jnp.where(
                is_w2, x_ref[h_slot, cc, 0:mb, :],
                lhs_hbm[pl.ds(a, mb), pl.ds(pl.multiple_of(cc * chunk, chunk), chunk)],
            )
        elif fold is None:
            x = x_ref[xs, cc, 0:mb, :]
        else:  # gate_up reads the entry's rows in place in the routed buffer
            x = jnp.where(
                is_w2, x_ref[h_slot, cc, 0:mb, :], fold.buf_ref[cc, pl.ds(a, mb), :]
            )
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
            acc = a_ref[ai, 0:mb, c0 : c0 + _NCOL]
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
            a_ref[ai, 0:mb, c0 : c0 + _NCOL] = acc

        @pl.when(c == c1 - 1)
        def _():
            # h = act(gate, up), rounded to the lhs dtype (gmm_v2's h).
            def act(c0):
                gate = a_ref[0, 0:mb, pl.ds(c0, act_cols)]
                up = a_ref[0, 0:mb, pl.ds(_aligned(f + c0, act_cols), act_cols)]
                xi = c0 // chunk
                lo = _aligned(c0 - xi * chunk, act_cols)
                x_ref[h_slot, xi, 0:mb, pl.ds(lo, act_cols)] = (
                    _gmm.gate_up_act(gate, up, fuse_act).astype(x_ref.dtype)
                )

            _col_steps(f // act_cols, act_cols, act, compact)

        @pl.when(c == ce - 1 if fold is not None else False)
        def _():
            # The entry's out rows replace its lhs rows in the routed buffer;
            # the slab's other rows (other entries') are kept.
            i = lax.broadcasted_iota(jnp.int32, (mb, act_cols), 0)
            mine = jnp.logical_and(i >= m_off - a, i < m_off - a + rows)

            def put(c0):
                xi = c0 // chunk
                lo = _aligned(c0 - xi * chunk, act_cols)
                idx = (xi, pl.ds(a, mb), pl.ds(lo, act_cols))
                y = a_ref[1, 0:mb, pl.ds(c0, act_cols)].astype(fold.buf_ref.dtype)
                fold.buf_ref[idx] = jnp.where(mine, y, fold.buf_ref[idx])

            _col_steps(n // act_cols, act_cols, put, compact)

        @pl.when(c == ce - 1 if fold is None else False)
        def _():
            os = j % 2
            wait_out(os)  # entry j - 2's rows have left this slot
            i = lax.broadcasted_iota(jnp.int32, (mb, _ACT_COLS), 0)
            lo = m_off - a
            hi = lo + rows
            for c0 in range(0, n, _ACT_COLS):
                y = a_ref[a_out, 0:mb, c0 : c0 + _ACT_COLS].astype(o_ref.dtype)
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

    @pl.when(num_chunks > 0)
    def _():
        for cp in x_copies(0) if fold is None and pre is None and not x_in_place else ():
            cp.start()
        if fold is not None and "hid" in fold.overlap:
            # The first hidden-state block goes out ahead of the weights.
            for cp in _fold_hidden_copies(fold, x_ref.at[h_slot], xsem.at[0], chunk, 0):
                cp.start()
        hit = ent_ref[0, 0] == spec_group if spec else None
        for i in range(slots - 1):
            todo = i < num_chunks
            if issued is not None:
                todo = jnp.logical_and(todo, jnp.logical_not(issued))

            @pl.when(todo)
            def _():
                if i < spec:  # started by the parent for group spec_group: keep on a hit, else drain + restart
                    @pl.when(jnp.logical_not(hit))
                    def _():
                        for cp in first_chunk_copies(w1_hbm, s1_hbm, w_ref, s_ref, wsem, i, chunk, spec_group):
                            cp.wait()
                        start_chunk(i)
                else:
                    start_chunk(i)

        if pre is not None:
            assert fold is None, "pre: plain stream only"
            pre()
            for cp in x_copies(0) if not x_in_place else ():
                cp.start()

        if fold is not None:
            with _scope("mk_s26d2_fgather"):
                _fold_prep(fold, gathered=True)
                _fold_gather(fold, x_ref.at[h_slot], xsem.at[0], chunk)

        def body(t, carry):
            nxt = t + slots - 1
            todo = nxt < num_chunks
            if issued is not None:  # chunk slots - 1 too (step 0's)
                later = jnp.logical_or(t > 0, jnp.logical_not(issued))
                todo = jnp.logical_and(todo, later)

            @pl.when(todo)
            def _():
                start_chunk(nxt)

            for i, fn in enumerate(under):
                pl.when(t == i)(fn)

            j = t // ce

            @pl.when(t % ce == 0 if fold is None and not x_in_place else False)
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
            if len(buckets) == 1:
                branches[0](t)
            else:
                lax.switch(bidx, branches, t)
            return carry

        with _scope("mk_s26d3_loop"):
            lax.fori_loop(0, num_chunks, body, 0)
        if fold is None:
            with _scope("mk_s26d4_drain"):
                wait_out(0)
                wait_out(1)

    for i, fn in enumerate(under):
        pl.when(num_chunks <= i)(fn)

    if spec:  # no chunk streams: the parent's speculative copies still land, wait for them

        @pl.when(num_chunks == 0)
        def _():
            for i in range(spec):
                for cp in first_chunk_copies(w1_hbm, s1_hbm, w_ref, s_ref, wsem, i, chunk, spec_group):
                    cp.wait()

    for b in range(tail_slabs):

        @pl.when(b * _SUB >= tail_from)
        def _():
            tail_copy(b).wait()

    if fold is not None:

        @pl.when(num_chunks == 0)
        def _():
            _fold_prep(fold, gathered=False)

        with _scope("mk_s26d5_fcomb"):
            _fold_combine(fold, out_hbm, osem, chunk, fold_combine_cols(chunk, fold.combine_cols))


def _stream_cols(
    gs_ref, go_ref, lhs_ref, w1_hbm, s1_hbm, w2_hbm, s2_hbm, out_ref, x_ref, a_ref, o_ref,
    cs_ref, w_ref, s_ref, ent_ref, cnt_ref, wsem, xsem, osem, *, mask_ref, num_groups,
    chunk, slots, buckets, fuse_act, pre, under, issued, col_passes, on_pass, pass_block, sw_ref=None,
):
    """_stream with col_passes > 1 (see there): chunk t < nA = entries * c1 is
    gate_up k-slice t % c1 of entry t // c1; then one chunk per (pass p,
    entry j): for each down k-slice r, w2 rows [r * chunk, +chunk) x the
    pass's npc columns in ring slot columns [r * npc, +npc) and its scale rows
    in scale slot block r (s_ref [slots, f / chunk, kbc, cols]). The matmuls
    read the entry's lhs / h rows in place (lhs_ref is VMEM here, with
    buckets[-1] rows past its last entry's slab): no row copies. sw_ref (VMEM f32 [f / chunk, kbc, npc], packed
    scales): a down chunk's scale words of its pass's half, widened once per chunk in whole vregs (the half is the
    pass's column block, traced: unpacking one quant-block row per matmul would unpack both halves and select)."""
    k1 = w1_hbm.shape[1]
    n = w1_hbm.shape[2]
    f = w2_hbm.shape[1]
    mcap = buckets[-1]
    c1 = k1 // chunk
    cb = f // chunk
    npc = n // col_passes
    packed = scale_pairs.is_packed(s1_hbm)
    qb = k1 // s1_hbm.shape[1]
    kbc = chunk // qb
    act_cols = math.gcd(chunk, _ACT_COLS)
    out_cols = math.gcd(npc, _ACT_COLS)
    assert n % (col_passes * _NCOL) == 0 and (not packed or (n // 2) % npc == 0), (n, col_passes)
    assert cb * npc <= n and tuple(s_ref.shape[1:3]) == (cb, kbc), ("col_passes: a pass's k-slices fill one slot",
                                                                    s_ref.shape)
    assert o_ref.shape[-1] == npc and cs_ref.shape[-1] == npc, ("col_passes: out slabs of one pass", o_ref.shape)

    group_offset = go_ref[0]
    cnt_ref[0] = 0
    cnt_ref[1] = 0
    cnt_ref[2] = 0

    def scan(lg, m_off):
        g = lg - group_offset
        size = gs_ref[lg]

        @pl.when(jnp.logical_and(size > 0, g >= 0))
        def _():
            lo = m_off % _SUB
            first = jnp.minimum(mcap - lo, size)
            pieces = 1 + pl.cdiv(size - first, mcap)

            def piece(p, cur):
                rows = jnp.minimum(mcap - cur % _SUB, m_off + size - cur)
                k = cnt_ref[0]
                ent_ref[0, k] = g
                ent_ref[1, k] = cur
                ent_ref[2, k] = rows
                cnt_ref[0] = k + 1
                return cur + rows

            lax.fori_loop(0, pieces, piece, m_off)

        return m_off + size

    total = lax.fori_loop(0, group_offset + num_groups, scan, jnp.int32(0))
    num_ent = cnt_ref[0]
    n_a = num_ent * c1
    per_pass = num_ent
    num_chunks = n_a + col_passes * per_pass
    if mask_ref is not None:
        rows_iota = lax.broadcasted_iota(jnp.int32, mask_ref.shape, 0)
        mask_ref[...] = (rows_iota < total).astype(jnp.int32)

    def ent(j):
        m_off = ent_ref[1, j]
        rows = ent_ref[2, j]
        a = pl.multiple_of(m_off - m_off % _SUB, _SUB)
        return ent_ref[0, j], m_off, rows, a

    def block_of(p):
        """The column block of (traced) pass p."""
        if pass_block is None:
            return p
        b = pass_block(0)
        for q in range(1, col_passes):
            b = jnp.where(p == q, pass_block(q), b)
        return b

    def split_b(tb):
        """(pass, entry) of phase-B chunk tb."""
        p = jnp.int32(0)
        for q in range(1, col_passes):
            p = p + (tb >= q * per_pass).astype(jnp.int32)
        return p, tb - p * per_pass

    def copies_a(t):
        e = ent_ref[0, jnp.minimum(t, jnp.maximum(n_a - 1, 0)) // c1]
        return weight_chunk_copies(w1_hbm, s1_hbm, w_ref, s_ref, wsem, e, t % c1, t % slots, chunk, kbc)

    def copies_b(t):
        p, j = split_b(jnp.maximum(t - n_a, 0))
        e = ent_ref[0, j]
        slot = t % slots
        cols = pl.ds(pl.multiple_of(block_of(p) * npc, npc), npc)
        out = []
        for r in range(cb):
            out.append(pltpu.make_async_copy(
                w2_hbm.at[e, pl.ds(r * chunk, chunk), cols], w_ref.at[slot, :, pl.ds(r * npc, npc)],
                wsem.at[slot, 0]))
            # packed pairs: whole word rows (both halves; the pass reads its half); f32: the pass's columns
            s_src = s2_hbm.at[e, pl.ds(r * kbc, kbc), 0] if packed else s2_hbm.at[e, pl.ds(r * kbc, kbc), 0, cols]
            s_dst = s_ref.at[slot, r] if packed else s_ref.at[slot, r, :, pl.ds(0, npc)]
            out.append(pltpu.make_async_copy(s_src, s_dst, wsem.at[slot, 1]))
        return out

    def start_chunk(t):
        is_a = t < n_a

        @pl.when(is_a)
        def _():
            for cp in copies_a(t):
                cp.start()

        @pl.when(jnp.logical_not(is_a))
        def _():
            for cp in copies_b(t):
                cp.start()

    def wait_chunk(t):
        is_a = t < n_a

        @pl.when(is_a)
        def _():
            for cp in copies_a(t):
                cp.wait()

        @pl.when(jnp.logical_not(is_a))
        def _():
            for cp in copies_b(t):
                cp.wait()

    def out_copy(slot, a, size, p):
        cols = pl.ds(pl.multiple_of(block_of(p) * npc, npc), npc)
        return pltpu.make_async_copy(o_ref.at[slot, pl.ds(0, size)], out_ref.at[pl.ds(a, size), cols], osem.at[slot])

    def wait_out(slot):
        size = pl.multiple_of(cnt_ref[1 + slot], _SUB)

        @pl.when(size > 0)
        def _():
            out_copy(slot, 0, size, 0).wait()
            cnt_ref[1 + slot] = 0

    def scales(s_slot, c0, kb, high=None):
        """f32 scales of quant block kb, columns c0 .. c0 + 255 of the slot's scale rows (a traced high: the pass's
        half of the bf16 pairs)."""
        if not packed:
            return s_slot[pl.ds(kb, 1), pl.ds(c0, _NCOL)]
        if high is None:
            hi = c0 >= n // 2
            return scale_pairs.unpack_half(s_slot[pl.ds(kb, 1), pl.ds(c0 - n // 2 if hi else c0, _NCOL)], hi)
        words = s_slot[pl.ds(kb, 1), pl.ds(c0, _NCOL)]
        return jnp.where(high, scale_pairs.unpack_half(words, True), scale_pairs.unpack_half(words, False))

    def compute_a(t, mb):
        slot = t % slots
        j = t // c1
        c = t % c1
        _, m_off, rows, a = ent(j)

        @pl.when(c == 0)
        def _():
            a_ref[0, 0:mb, :] = jnp.zeros((mb, n), jnp.float32)

        x = lhs_ref[pl.ds(a, mb), pl.ds(c * chunk, chunk)]
        w_slot = w_ref.at[slot]
        s_slot = s_ref.at[slot, 0]
        for c0 in range(0, n, _NCOL):
            acc = a_ref[0, 0:mb, c0 : c0 + _NCOL]
            for kb in range(kbc):
                w = w_slot[pl.ds(kb * qb, qb), pl.ds(c0, _NCOL)]
                blk = jnp.matmul(
                    x[:, kb * qb : (kb + 1) * qb], w.astype(jnp.float8_e4m3fn),
                    preferred_element_type=jnp.float32,
                )
                acc = acc + blk * scales(s_slot, c0, kb)
            a_ref[0, 0:mb, c0 : c0 + _NCOL] = acc

        @pl.when(c == c1 - 1)
        def _():
            # h = act(gate, up) in the lhs dtype, into the entry's own lhs rows (its lhs is dead; other rows kept)
            # (16-row slabs: one past the lhs rows is skipped, it holds no row of the entry)
            i = lax.broadcasted_iota(jnp.int32, (_SUB, act_cols), 0)
            for c0 in range(0, f, act_cols):
                gate = a_ref[0, 0:mb, c0 : c0 + act_cols]
                up = a_ref[0, 0:mb, f + c0 : f + c0 + act_cols]
                hv = _gmm.gate_up_act(gate, up, fuse_act).astype(lhs_ref.dtype)
                for sb in range(0, mb, _SUB):

                    @pl.when(a + sb < lhs_ref.shape[0])
                    def _(sb=sb, hv=hv, c0=c0):
                        mine = jnp.logical_and(i + sb >= m_off - a, i + sb < m_off - a + rows)
                        idx = (pl.ds(pl.multiple_of(a + sb, _SUB), _SUB), pl.ds(c0, act_cols))
                        lhs_ref[idx] = jnp.where(mine, hv[sb : sb + _SUB], lhs_ref[idx])

    def widen_b(t):
        """Down chunk t's scale words of its pass's half as f32 into sw_ref, whole vregs at a time (once per chunk,
        ahead of the bucket branches)."""
        p, _ = split_b(t - n_a)
        high = block_of(p) * npc >= n // 2
        for r in range(cb):
            words = s_ref[t % slots, r, :, pl.ds(0, npc)]
            sw_ref[r] = jnp.where(high, scale_pairs.unpack_half(words, True), scale_pairs.unpack_half(words, False))

    def compute_b(t, mb):
        slot = t % slots
        p, j = split_b(t - n_a)
        u = p * num_ent + j  # out slot sequence
        _, m_off, rows, a = ent(j)
        c_base = pl.multiple_of(block_of(p) * npc, npc)
        # packed scales: a pass is one half of the pairs (asserted), its words are columns [0, npc) of the slot rows
        high = c_base >= n // 2
        w_slot = w_ref.at[slot]
        s_slot = s_ref.at[slot]
        a_ref[1, 0:mb, 0:npc] = jnp.zeros((mb, npc), jnp.float32)
        for r in range(cb):  # per k-slice as the plain stream's chunks: load, 128-row quant blocks in order, store
            x = lhs_ref[pl.ds(a, mb), pl.ds(r * chunk, chunk)]  # h k-slice r
            for c0 in range(0, npc, _NCOL):
                acc = a_ref[1, 0:mb, c0 : c0 + _NCOL]
                for kb in range(kbc):
                    w = w_slot[pl.ds(kb * qb, qb), pl.ds(r * npc + c0, _NCOL)]
                    blk = jnp.matmul(
                        x[:, kb * qb : (kb + 1) * qb], w.astype(jnp.float8_e4m3fn),
                        preferred_element_type=jnp.float32,
                    )
                    if sw_ref is not None:
                        sc = sw_ref[r, pl.ds(kb, 1), pl.ds(c0, _NCOL)]
                    elif packed:
                        words = s_slot[r, pl.ds(kb, 1), pl.ds(c0, _NCOL)]
                        sc = jnp.where(high, scale_pairs.unpack_half(words, True),
                                       scale_pairs.unpack_half(words, False))
                    else:
                        sc = s_slot[r, pl.ds(kb, 1), pl.ds(c0, _NCOL)]
                    acc = acc + blk * sc
                a_ref[1, 0:mb, c0 : c0 + _NCOL] = acc

        os = u % 2
        wait_out(os)  # the out rows of two chunks back have left this slot
        i = lax.broadcasted_iota(jnp.int32, (mb, out_cols), 0)
        lo = m_off - a
        hi = lo + rows
        for c0 in range(0, npc, out_cols):  # o_ref / cs_ref hold the pass's npc columns
            col = slice(c0, c0 + out_cols)
            y = a_ref[1, 0:mb, col].astype(o_ref.dtype)
            y = jnp.where(i < hi, y, jnp.zeros_like(y))
            carry = cs_ref[:, col]
            o_ref[os, 0:_SUB, col] = jnp.where(i[:_SUB] < lo, carry, y[:_SUB])
            if mb > _SUB:
                o_ref[os, _SUB:mb, col] = y[_SUB:]
        end = m_off + rows
        is_last = j == num_ent - 1
        final = jnp.where(is_last, pl.cdiv(end, _SUB), end // _SUB) * _SUB
        size = pl.multiple_of(final - a, _SUB)

        @pl.when(size > 0)
        def _():
            out_copy(os, a, size, p).start()
            cnt_ref[1 + os] = size

        cs_ref[...] = o_ref[os, pl.ds(size, _SUB), :]

    branches_a = [functools.partial(compute_a, mb=mb) for mb in buckets]
    branches_b = [functools.partial(compute_b, mb=mb) for mb in buckets]

    def pass_done(q):
        wait_out(0)
        wait_out(1)
        on_pass(q)

    @pl.when(num_chunks > 0)
    def _():
        for i in range(slots - 1):
            todo = i < num_chunks
            if issued is not None:
                todo = jnp.logical_and(todo, jnp.logical_not(issued))
            pl.when(todo)(functools.partial(start_chunk, i))
        if pre is not None:
            pre()

        def body(t, carry):
            nxt = t + slots - 1
            todo = nxt < num_chunks
            if issued is not None:
                todo = jnp.logical_and(todo, jnp.logical_or(t > 0, jnp.logical_not(issued)))
            pl.when(todo)(functools.partial(start_chunk, nxt))
            for i, fn in enumerate(under):
                pl.when(t == i)(fn)
            is_a = t < n_a
            tb = t - n_a
            wait_chunk(t)
            j = jnp.where(is_a, t // c1, split_b(jnp.maximum(tb, 0))[1])
            _, m_off, rows, a = ent(j)
            need = m_off - a + rows
            bidx = sum((need > b).astype(jnp.int32) for b in buckets[:-1])

            @pl.when(is_a)
            def _():
                if len(buckets) == 1:
                    branches_a[0](t)
                else:
                    lax.switch(bidx, branches_a, t)

            @pl.when(jnp.logical_not(is_a))
            def _():
                if sw_ref is not None:
                    widen_b(t)
                if len(buckets) == 1:
                    branches_b[0](t)
                else:
                    lax.switch(bidx, branches_b, t)

            if on_pass is not None:
                for q in range(col_passes - 1):
                    pl.when(t == n_a + (q + 1) * per_pass - 1)(functools.partial(pass_done, q))
            return carry

        lax.fori_loop(0, num_chunks, body, 0)
        wait_out(0)
        wait_out(1)

    for i, fn in enumerate(under):
        pl.when(num_chunks <= i)(fn)
    if on_pass is not None:
        for q in range(col_passes - 1):
            pl.when(num_chunks == 0)(functools.partial(on_pass, q))


_SLOT_BLOCK = 128  # routed rows per one-hot gather / combine block


def _col_steps(steps: int, cols: int, f, rolled: bool) -> None:
    """f(c0) for c0 = 0, cols, ..., (steps - 1) * cols: straight-line, or
    `rolled` in a loop (one copy of f's code: for once-per-entry or
    once-per-call work, where code size costs more than the loop)."""
    if not rolled:
        for k in range(steps):
            f(k * cols)
        return

    def step(k, carry):
        f(pl.multiple_of(k * cols, cols))
        return carry

    lax.fori_loop(0, steps, step, 0)


def _aligned(x, m):
    """x, a multiple of m (a Python int stays static)."""
    return x if isinstance(x, int) else pl.multiple_of(x, m)


def _when(cond, f) -> None:
    """f() under cond: a Python bool (decided at trace time) or a traced one."""
    if isinstance(cond, bool):
        if cond:
            f()
    else:
        pl.when(cond)(f)


def _fold_tile_rows(fold: _Fold, stage, t0: int) -> int:
    """Hidden rows of the gather tile at t0: TB (the stage's rows), or fewer
    for the last tile of a bucket that is not a multiple of TB
    (TPU_MOE_DECODE_STREAM_FOLD_RAGGED)."""
    return min(stage.shape[1], fold.hid_hbm.shape[0] - t0)


def _fold_hidden_copies(fold: _Fold, stage, sem, chunk: int, t0: int):
    """Hidden rows [t0, t0 + TB) into `stage`, one k-slice per copy."""
    c1, tb_rows, _ = stage.shape
    rows = _fold_tile_rows(fold, stage, t0)
    return [
        pltpu.make_async_copy(
            fold.hid_hbm.at[pl.ds(t0, rows), pl.ds(i * chunk, chunk)],
            stage.at[i] if rows == tb_rows else stage.at[i, pl.ds(0, rows)],
            sem,
        )
        for i in range(c1)
    ]


def _fold_caps(rcap: int) -> list[int]:
    caps, cap = [], _SLOT_BLOCK
    while cap < rcap:
        caps.append(cap)
        cap *= 2
    caps.append(rcap)
    return caps


def _fold_comb_build(fold: _Fold, cap: int) -> None:
    """comb[:, :cap] = the bounded combine's one-hot matrix (weights).

    rev / wt may carry more token lanes than T (padded to whole lanes with
    row -1, matching no slot): the transpose then runs on whole lanes and
    only the first T rows are kept."""
    topk, lanes = fold.rev_ref.shape
    num_tokens = fold.comb_ref.shape[0]

    def block(s0):
        slots_ = lax.broadcasted_iota(jnp.int32, (_SLOT_BLOCK, lanes), 0) + s0
        comb_t = jnp.zeros((_SLOT_BLOCK, lanes), jnp.float32)
        for k in range(topk):
            comb_t += jnp.where(
                fold.rev_ref[k : k + 1, :] == slots_,
                fold.wt_ref[k : k + 1, :].astype(jnp.float32),
                0.0,
            )
        comb = comb_t.T
        if lanes != num_tokens:
            comb = comb[:num_tokens]
        fold.comb_ref[:, pl.ds(s0, _SLOT_BLOCK)] = comb.astype(fold.comb_ref.dtype)

    _col_steps(cap // _SLOT_BLOCK, _SLOT_BLOCK, block, fold.compact >= 1)


def _fold_prep(fold: _Fold, gathered: bool) -> None:
    """Epilogue work moved under the first weight chunks' DMA
    (TPU_MOE_DECODE_STREAM_FOLD_OVERLAP items; same values):
    "comb": build the combine matrix for all rcap columns now (the
    epilogue reads its first cap columns, the same entries).
    "mask": zero the routed-buffer blocks the gather does not write below the
    combine's slot cap, so the epilogue reads them without masking rows past
    the valid prefix (the gather already writes zeros there up to the next
    128-row block, and entries keep rows that are not theirs)."""
    if "comb" in fold.overlap:
        _fold_comb_build(fold, fold.rcap)
    if "mask" in fold.overlap:
        buf = fold.buf_ref
        valid = fold.vc_ref[0]
        caps = _fold_caps(fold.rcap)
        cap = caps[0]
        for c_lo, c_hi in zip(caps[:-1], caps[1:]):
            cap = jnp.where(valid > c_lo, c_hi, cap)
        if gathered:
            lo = pl.cdiv(jnp.clip(valid, 0, fold.rcap), _SLOT_BLOCK) * _SLOT_BLOCK
        else:
            lo = jnp.int32(0)

        def zero(s0):
            @pl.when(jnp.logical_and(s0 >= lo, s0 < cap))
            def _():
                buf[:, pl.ds(s0, _SLOT_BLOCK), :] = jnp.zeros(
                    (buf.shape[0], _SLOT_BLOCK, buf.shape[2]), buf.dtype
                )

        _col_steps(fold.rcap // _SLOT_BLOCK, _SLOT_BLOCK, zero, fold.compact >= 2)


def _fold_gather(fold: _Fold, stage, sem, chunk: int) -> None:
    """Routed buffer rows [0, valid) <- their tokens' hidden rows, as the
    bounded one-hot permute builds them (exact: one product per element),
    with non-finite values zeroed. The hidden states pass through `stage`
    ([K1 / chunk, TB, chunk], h's slot, free until the first gate_up ends)
    TB tokens at a time; the weight chunks already in flight overlap it."""
    buf = fold.buf_ref
    topk = fold.rev_ref.shape[0]
    num_tokens = fold.hid_hbm.shape[0]
    c1, tb_rows, _ = stage.shape
    valid = jnp.clip(fold.vc_ref[0], 0, fold.rcap)
    for t0 in range(0, num_tokens, tb_rows):
        # The last tile of a ragged bucket (T % TB != 0) has fewer rows.
        tb = _fold_tile_rows(fold, stage, t0)
        rows_of = (lambda i: stage[i]) if tb == tb_rows else (lambda i: stage[i, :tb])
        copies = _fold_hidden_copies(fold, stage, sem, chunk, t0)
        if t0 or "hid" not in fold.overlap:
            for cp in copies:
                cp.start()
        for cp in copies:
            cp.wait()

        def sanitize(i, rows_of=rows_of, tb=tb):
            # 0 * NaN == NaN would reach every row; x * 0 is 0 for finite x.
            v = rows_of(i)
            v = jnp.where(v * 0 == 0, v, jnp.zeros_like(v))
            if tb == tb_rows:
                stage[i] = v
            else:
                stage[i, :tb] = v

        _col_steps(c1, 1, sanitize, fold.compact >= 2)
        rev = fold.rev_ref[:, t0 : t0 + tb]

        def block(b, carry, t0=t0, rev=rev, tb=tb, rows_of=rows_of):
            s0 = pl.multiple_of(b * _SLOT_BLOCK, _SLOT_BLOCK)
            slots_ = lax.broadcasted_iota(jnp.int32, (_SLOT_BLOCK, tb), 0) + s0
            onehot = jnp.zeros((_SLOT_BLOCK, tb), jnp.float32)
            for k in range(topk):
                onehot += (rev[k : k + 1, :] == slots_).astype(jnp.float32)
            hit = jnp.max(onehot, axis=1, keepdims=True) > 0
            onehot = onehot.astype(stage.dtype)
            for i in range(c1):
                idx = (i, pl.ds(s0, _SLOT_BLOCK), slice(None))
                g = jnp.dot(onehot, rows_of(i), preferred_element_type=jnp.float32)
                g = g.astype(buf.dtype)
                buf[idx] = g if t0 == 0 else jnp.where(hit, g, buf[idx])
            return carry

        lax.fori_loop(0, pl.cdiv(valid, _SLOT_BLOCK), block, 0)


def _fold_combine(fold: _Fold, out_hbm, osem, chunk: int, cols: int) -> None:
    """out[t] = sum_k w[t, k] * routed[rev[t, k]] over the valid prefix, as
    bounded_onehot_combine computes it (same one-hot matrix, same contraction
    length, f32 accumulation), from the routed rows in VMEM."""
    buf, comb, ost = fold.buf_ref, fold.comb_ref, fold.ost_ref
    topk, num_tokens = fold.rev_ref.shape
    n = out_hbm.shape[1]
    valid = fold.vc_ref[0]
    caps = _fold_caps(fold.rcap)

    def out_copy(ci):
        return pltpu.make_async_copy(
            ost.at[ci % 2],
            out_hbm.at[:, pl.ds(_aligned(ci * cols, cols), cols)],
            osem.at[ci % 2],
        )

    def branch(cap):
        if "comb" not in fold.overlap:
            _fold_comb_build(fold, cap)
        row = lax.broadcasted_iota(jnp.int32, (cap, cols), 0)
        steps = n // cols

        def column(c0):
            ci = c0 // cols
            xi = c0 // chunk
            lo = _aligned(c0 - xi * chunk, cols)
            rows = buf[xi, 0:cap, pl.ds(lo, cols)]
            if "mask" not in fold.overlap:
                # Rows past the valid prefix were never written.
                rows = jnp.where(row < valid, rows, jnp.zeros_like(rows))
            _when(ci >= 2, lambda: out_copy(ci - 2).wait())
            ost[ci % 2] = jnp.dot(
                comb[:, :cap], rows, preferred_element_type=jnp.float32
            ).astype(ost.dtype)
            out_copy(ci).start()

        _col_steps(steps, cols, column, fold.compact >= 2)
        for ci in range(max(0, steps - 2), steps):
            out_copy(ci).wait()

    idx = sum((valid > c).astype(jnp.int32) for c in caps[:-1])
    if len(caps) == 1:
        branch(caps[0])
    else:
        lax.switch(idx, [functools.partial(branch, c) for c in caps])


def vmem_bytes(
    k1, f, n, chunk, slots, mcap, out_itemsize=2, qb=_QB, scale_cols=None,
    size_m=0, row_mask=False, acc_share=False,
) -> int:
    x = 3 * mcap * k1 * 2
    acc = (1 if acc_share else 2) * mcap * n * 4
    o = (2 * (mcap + _SUB) + _SUB) * n * out_itemsize
    w = slots * chunk * n  # fp4 takes a byte per element in VMEM
    s_rows = _gmm.align_to(chunk // qb, 8)
    s = slots * s_rows * (scale_cols or n) * 4
    if scale_cols is not None and scale_cols < n:
        # bf16 pairs: one 256-column slab is widened to f32 per matmul; the
        # bf16-fed buckets also hold its bf16 copy.
        s += s_rows * _NCOL * (4 + 2)
    # The row mask is a VMEM output, [size_m, 1] int32 in (8, 128) tiles:
    # 2 MiB at size_m 4096, which _VMEM_MARGIN does not cover.
    m = _gmm.align_to(size_m, 8) * 128 * 4 if row_mask else 0
    return x + acc + o + w + s + m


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
    max_bucket: int | None = None,
    interpret: bool = False,
    w_load: str = "tile",
    zero_tail: bool = False,
    row_mask: bool = False,
    layer: jax.Array | int | None = None,
    parts: bool = False,
    acc_share: bool = False,
    col_passes: int = 1,
    x_in_place: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """With layer (see gmm_v2.gmm_v2), rhs1/rhs2 and their (float32) scales are
    stacked over layers and the kernel DMAs layer `layer` in place. With zero_tail, every out row past the expert-sorted prefix
    (sum(group_sizes) rows) is zero, so a consumer need not mask them
    (TPU_MOE_DECODE_STREAM_ZERO_TAIL); else rows past the prefix's last
    16-row slab are left unwritten. With row_mask, also returns int32
    [Mp, 1], 1 on the prefix's rows (a VMEM output the consumer masks with,
    in place of an XLA iota < sum(group_sizes); TPU_MOE_DECODE_STREAM_ROW_MASK)."""
    stacked = layer is not None
    if stacked:
        _gmm.stacked_ops.check_scale_dtype(rhs1_scale, rhs2_scale)  # f32 or bf16 pairs (unpacked in-kernel)
    size_m, k1 = lhs.shape
    g, _, n = rhs1.shape[-3:]
    f = rhs2.shape[-2]
    buckets, bf16_from = plan(size_m, max_group_size, max_bucket)
    mcap = buckets[-1]
    max_ent = g + pl.cdiv(size_m, _SUB)
    out_dtype = jnp.dtype(out_dtype or lhs.dtype)
    rhs1_scale, rhs2_scale = _stream_scale(rhs1_scale), _stream_scale(rhs2_scale)
    qb = k1 // rhs1_scale.shape[-3]
    s_cols = rhs1_scale.shape[-1]
    need = vmem_bytes(
        k1, f, n, chunk_rows, slots, mcap, out_dtype.itemsize, qb, s_cols,
        size_m=size_m, row_mask=row_mask, acc_share=acc_share,
    )
    # col_passes (parts only): a down chunk holds every k-slice of its pass: scale slots [f / chunk, kbc, cols]
    s_shape = (slots, chunk_rows // qb, s_cols) if col_passes == 1 else (slots, f // chunk_rows, chunk_rows // qb, s_cols)
    # col_passes with bf16 pairs: the pass's half of a down chunk's scales widened to f32 (sw_ref, _stream_cols)
    widen = col_passes > 1 and scale_pairs.is_packed(rhs1_scale)
    if col_passes > 1:
        need += slots * (f // chunk_rows - 1) * _gmm.align_to(chunk_rows // qb, 8) * s_cols * 4
        need += widen * (f // chunk_rows) * _gmm.align_to(chunk_rows // qb, 8) * (n // col_passes) * 4
        need -= 3 * mcap * k1 * 2  # no row slots: the lhs / h rows are read in place (_stream_cols)
    elif x_in_place:
        need -= 2 * mcap * k1 * 2  # the lhs rows are read in place: x_ref holds h only
        need -= (2 * (mcap + _SUB) + _SUB) * (n - n // col_passes) * out_dtype.itemsize  # one pass's out columns
    if zero_tail:
        need += _SUB * n * out_dtype.itemsize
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
        row_mask=row_mask,
        **({"acc_share": True} if acc_share else {}),
        **({"widen_scales": True} if widen else {}),
    )
    assert not acc_share or parts, "acc_share: parent kernels (parts=True) only"
    scratch = [
        # col_passes: the matmuls read the lhs rows in place, no row slots (a stand-in keeps the scratch order)
        pltpu.VMEM((1 if x_in_place else 3, k1 // chunk_rows, mcap, chunk_rows) if col_passes == 1
                   else (1, 1, _SUB, _NCOL), lhs.dtype),
        pltpu.VMEM((1 if acc_share else 2, mcap, n), jnp.float32),
        pltpu.VMEM((2, mcap + _SUB, n // col_passes), out_dtype),
        pltpu.VMEM((_SUB, n // col_passes), out_dtype),
        pltpu.VMEM((slots, chunk_rows, n), rhs1.dtype),
        pltpu.VMEM(s_shape, rhs1_scale.dtype),
        pltpu.SMEM((3, max_ent), jnp.int32),
        pltpu.SMEM((3,), jnp.int32),
        pltpu.SemaphoreType.DMA((slots, 2)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        *(
            [pltpu.VMEM((_SUB, n), out_dtype), pltpu.SemaphoreType.DMA((1,))]
            if zero_tail
            else []
        ),
        *([pltpu.VMEM((f // chunk_rows, chunk_rows // qb, n // col_passes), jnp.float32)] if widen else []),
    ]
    assert parts or (col_passes == 1 and not x_in_place), "col_passes / x_in_place: parent kernels (parts=) only"
    if parts:
        # For a parent kernel (kernels/experimental/mkb): kern(gs, go, lhs, w1, s1, w2, s2, out[, mask], *scratch);
        # lhs / out may be VMEM refs (the body moves them by DMA), the weights per-layer refs (stack.at[l]).
        if stacked:
            raise ValueError("parts= hands the body to a parent that indexes the stacks itself")
        return dict(kern=kernel, scratch=tuple(scratch), vmem_bytes=need)
    prefetch = (group_sizes, group_offset)
    if stacked:
        # inputs after the prefetch: lhs, w1, s1, w2, s2
        kernel = _gmm.layer_kernel(kernel, 2, (1, 2, 3, 4))
        prefetch += (_gmm._layer_index(layer),)
    w_bytes = g * (k1 * n + f * n) // 2 + g * (k1 + f) // qb * s_cols * 4
    call = pl.pallas_call if interpret else tight_vmem.pallas_call
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return call(
        kernel,
        **extra,
        out_shape=(
            (
                jax.ShapeDtypeStruct((size_m, n), out_dtype),
                jax.ShapeDtypeStruct((size_m, 1), jnp.int32),
            )
            if row_mask
            else jax.ShapeDtypeStruct((size_m, n), out_dtype)
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(prefetch),
            in_specs=[hbm, hbm, hbm, hbm, hbm],
            out_specs=(
                (hbm, pl.BlockSpec(memory_space=pltpu.VMEM)) if row_mask else hbm
            ),
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit,
            disable_bounds_checks=True,
        ),
        name=f"gmm_decode_stream-g_{g}-m_{size_m}-k_{k1}-f_{f}-c_{chunk_rows}x{slots}-{w_load}"
        f"-b_{'_'.join(map(str, buckets))}{'-zt' if zero_tail else ''}"
        f"{'-rm' if row_mask else ''}",
        cost_estimate=pl.CostEstimate(
            flops=2 * size_m * (k1 * n + f * n),
            bytes_accessed=w_bytes + size_m * (k1 + n) * 2,
            transcendentals=0,
        ),
    )(
        *prefetch,
        lhs,
        rhs1,
        rhs1_scale,
        rhs2,
        rhs2_scale,
    )


def _stream_scale(scale: jax.Array) -> jax.Array:
    """f32, or bf16 pairs as stored (the kernel widens them in VMEM). A
    ShapeDtypeStruct (``parts=True`` builders, mkb ep_routed.stream_parts)
    stays abstract."""
    if scale_pairs.is_packed(scale):
        return scale
    if isinstance(scale, jax.ShapeDtypeStruct):
        return jax.ShapeDtypeStruct(scale.shape, jnp.float32)
    return scale.astype(jnp.float32)


# TPU_MOE_DECODE_STREAM_FOLD_COMBINE_COLS=1: per-bucket columns (`_fold_cols_auto`).
FOLD_COMBINE_COLS_AUTO = 1
# VMEM the auto combine column step may take: its double-buffered bf16 output
# stage (2 x [T, cols]) and the f32 [T, cols] matmul result.
_FOLD_STEP_BYTES = 13 << 18
# Buckets past this keep the narrow steps in auto mode: their VMEM is tight
# (T = 384 with a 1024-row cap did not fit next to XLA's buffers).
_FOLD_WIDE_MAX_TOKENS = 256


def _fold_step_bytes(num_tokens: int, cols: int) -> int:
    return 2 * num_tokens * cols * 2 + num_tokens * cols * 4


def _fold_cols_auto(num_tokens: int, chunk: int) -> int:
    """Auto columns per step of the folded combine: the widest of a whole
    weight chunk (the routed buffer's column block) or half of one whose step
    fits _FOLD_STEP_BYTES, else gcd(chunk, _ACT_COLS); buckets past
    _FOLD_WIDE_MAX_TOKENS keep the narrow step. The combine runs after the
    last weight chunk with nothing to hide it, and each step costs a fixed
    ~0.35 us on top of its matmul (tpu7x, T = 32-256: 12 steps of 512 columns
    4.7-6.3 us, 4 steps of 1536 columns 1.9-3.6 us). Same bits."""
    narrow = math.gcd(chunk, _ACT_COLS)
    if num_tokens > _FOLD_WIDE_MAX_TOKENS:
        return narrow
    for cols in (chunk, chunk // 2):
        if cols > narrow and cols % 128 == 0 and (
            _fold_step_bytes(num_tokens, cols) <= _FOLD_STEP_BYTES
        ):
            return cols
    return narrow


def _resolve_combine_cols(num_tokens: int, chunk: int, combine_cols: int) -> tuple[int, int]:
    """(columns per combine step, extra f32 VMEM bytes of the wider step's
    matmul result): auto mode (FOLD_COMBINE_COLS_AUTO) counts the f32 result
    past the narrow step (the narrow one fits in _VMEM_MARGIN); explicit
    values keep their accounting."""
    if combine_cols == FOLD_COMBINE_COLS_AUTO:
        cols = _fold_cols_auto(num_tokens, chunk)
        return cols, num_tokens * (cols - math.gcd(chunk, _ACT_COLS)) * 4
    return fold_combine_cols(chunk, combine_cols), 0


def fold_combine_cols(chunk: int, combine_cols: int = 0) -> int:
    """Output columns per combine step: ``combine_cols`` when it divides the
    chunk (a step reads one chunk slab of the routed buffer) and is a whole
    number of lanes, else gcd(chunk, _ACT_COLS)."""
    if combine_cols and chunk % combine_cols == 0 and combine_cols % 128 == 0:
        return combine_cols
    return math.gcd(chunk, _ACT_COLS)


def fold_vmem_bytes(
    num_tokens, k1, f, n, chunk, slots, mcap, rcap, qb=_QB, scale_cols=None,
    combine_cols=0, wide_bytes=0,
) -> int:
    """VMEM of the folded kernel: h only in x, the routed-row buffer and the
    combine matrix instead of the output rows, a 2 x [T, ACT] output stage."""
    x = mcap * k1 * 2
    acc = 2 * mcap * n * 4
    buf = (rcap + mcap) * k1 * 2
    comb = _gmm.align_to(num_tokens, 16) * _gmm.align_to(rcap, 128) * 2
    ost = 2 * num_tokens * fold_combine_cols(chunk, combine_cols) * 2
    w = slots * chunk * n
    s = slots * _gmm.align_to(chunk // qb, 8) * (scale_cols or n) * 4
    return x + acc + buf + comb + ost + w + s + wide_bytes


def fold_rcap(
    num_tokens, topk, k1, f, n, chunk, slots, max_rcap=0, ragged=False,
    combine_cols=0, pad_caps=False,
) -> int | None:
    """Routed rows the folded kernel keeps in VMEM: all T * topk if they fit,
    else the largest power-of-two multiple of 128 that does (one of the
    bounded combine's slot caps, so its contraction length is kept); a step
    with more valid rows takes the unfolded path. None if 128 rows do not fit
    or the shapes do not suit the fold.

    The hidden-state gather stages TB = mcap token rows at a time, so T must
    be a multiple of mcap, unless `ragged` (TPU_MOE_DECODE_STREAM_FOLD_RAGGED):
    then any T in whole 16-row tiles (e.g. 192 = 128 + 64), the last gather
    tile shorter. Same values either way."""
    size_m = num_tokens * topk
    buckets, _ = plan(size_m, num_tokens)
    mcap = buckets[-1]
    tile = _SUB if ragged else mcap
    if pad_caps:
        # TPU_MOE_DECODE_STREAM_FOLD_PAD_CAP: T * topk not a whole number of
        # 128-slot blocks (e.g. T=48: 192 routes) keeps a cap of the next
        # whole block (256); the slots past T * topk are never valid rows.
        size_m = _gmm.align_to(size_m, _SLOT_BLOCK)
    if num_tokens % tile or size_m % _SLOT_BLOCK or n != k1:
        return None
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
    cols, wide = _resolve_combine_cols(num_tokens, chunk, combine_cols)
    fits = [
        c
        for c in caps
        if (not max_rcap or c <= max_rcap)
        and fold_vmem_bytes(
            num_tokens, k1, f, n, chunk, slots, mcap, c,
            combine_cols=cols, wide_bytes=wide,
        )
        <= budget
    ]
    return fits[-1] if fits else None


def gmm_decode_stream_fold(
    hidden: jax.Array,  # [T, K1] bf16
    argsort_revert_indices: jax.Array,  # int32[T * topk] or [topk, T]: row of (t, k)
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
    combine_cols: int = 0,
    layer: jax.Array | int | None = None,
    compact: int = 0,
) -> jax.Array:
    """bounded_onehot_combine(gmm_decode_stream_mlp(bounded_onehot_permute(
    hidden)), weights) as one kernel, for valid_count <= rcap.

    The routed rows never leave VMEM: the prologue gathers each valid routed
    row's hidden row (the one-hot matmul of the permute, exact) into a VMEM
    buffer under the first weight chunks' DMA; gate_up reads an entry's rows
    there in place, and the entry's out rows (rounded to bf16 as before)
    replace them; the epilogue runs the combine's one-hot matmul over that
    buffer and writes [T, K1] once. Same values as the three calls: the
    permute and the stream rows are the same, and the combine is the same
    matrix product over the same slot cap (only signed zeros of the gathered
    rows may differ).

    `layer` (kernels/stacked.py): rhs1 / rhs1_scale / rhs2 / rhs2_scale are
    [L, ...] layer stacks read at row `layer` in place (the layer is the 4th
    scalar-prefetch operand); same body, same values as the layer's own arrays.
    """
    num_tokens, k1 = hidden.shape
    topk = weights.shape[1]
    size_m = num_tokens * topk
    g, _, n = rhs1.shape[-3:]
    f = rhs2.shape[-2]
    buckets, bf16_from = plan(size_m, num_tokens)
    mcap = buckets[-1]
    assert (
        num_tokens % _SUB == 0
        and rcap % _SLOT_BLOCK == 0
        and rcap <= _gmm.align_to(size_m, _SLOT_BLOCK)
    )
    max_ent = g + pl.cdiv(size_m, _SUB)
    dtype = hidden.dtype
    cols, wide = _resolve_combine_cols(num_tokens, chunk_rows, combine_cols)
    rhs1_scale, rhs2_scale = _stream_scale(rhs1_scale), _stream_scale(rhs2_scale)
    qb = k1 // rhs1_scale.shape[-3]
    s_cols = rhs1_scale.shape[-1]
    need = fold_vmem_bytes(
        num_tokens, k1, f, n, chunk_rows, slots, mcap, rcap, qb, s_cols, cols, wide
    )
    capacity = 64 << 20 if interpret else pltpu.get_tpu_info().vmem_capacity_bytes
    vmem_limit = min(int(capacity * 0.9), _gmm.align_to(need + _VMEM_MARGIN, 1 << 20))
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    kernel = functools.partial(
        _kernel,
        rcap=rcap,
        overlap=overlap,
        combine_cols=cols,
        compact=compact,
        num_groups=g,
        chunk=chunk_rows,
        slots=slots,
        buckets=buckets,
        bf16_from=bf16_from,
        fuse_act=fuse_act,
        w_load=w_load,
    )
    prefetch = (group_sizes, group_offset, valid_count.astype(jnp.int32))
    if layer is not None:
        # inputs after the prefetch: hidden, revert_t, weights_t, w1, s1, w2, s2
        kernel = _gmm.layer_kernel(kernel, 3, (3, 4, 5, 6))
        prefetch += (_gmm._layer_index(layer),)
    w_bytes = g * (k1 * n + f * n) // 2 + g * (k1 + f) // qb * s_cols * 4
    call = pl.pallas_call if interpret else tight_vmem.pallas_call
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    # Token lanes of the routing tables: whole lanes. A ragged bucket's
    # (T % 128 != 0) pad lanes get row -1 (no slot) and weight 0.
    lanes = _gmm.align_to(num_tokens, 128)
    if argsort_revert_indices.ndim == 2:
        assert argsort_revert_indices.shape[0] == topk
        assert argsort_revert_indices.shape[1] in (num_tokens, lanes)
        revert_t = argsort_revert_indices
    else:
        revert_t = argsort_revert_indices.reshape(num_tokens, topk).T
    weights_t = weights.T.astype(dtype)
    if revert_t.shape[1] != lanes:
        revert_t = jnp.pad(
            revert_t, ((0, 0), (0, lanes - revert_t.shape[1])), constant_values=-1
        )
    if lanes != num_tokens:
        weights_t = jnp.pad(weights_t, ((0, 0), (0, lanes - num_tokens)))
    return call(
        kernel,
        **extra,
        out_shape=jax.ShapeDtypeStruct((num_tokens, n), dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(prefetch),
            in_specs=[hbm, vmem, vmem, hbm, hbm, hbm, hbm],
            out_specs=hbm,
            scratch_shapes=[
                pltpu.VMEM((1, k1 // chunk_rows, mcap, chunk_rows), dtype),
                pltpu.VMEM((2, mcap, n), jnp.float32),
                pltpu.VMEM((k1 // chunk_rows, rcap + mcap, chunk_rows), dtype),
                pltpu.VMEM((num_tokens, rcap), dtype),
                pltpu.VMEM((2, num_tokens, cols), dtype),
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
        f"{'-o_' + overlap.replace('+', '_') if overlap else ''}"
        f"{'-cc_' + str(cols) if cols != math.gcd(chunk_rows, _ACT_COLS) else ''}"
        f"{'-stk' if layer is not None else ''}"
        f"{f'-compact{compact}' if compact else ''}",
        cost_estimate=pl.CostEstimate(
            flops=2 * size_m * (k1 * n + f * n),
            bytes_accessed=w_bytes + num_tokens * (k1 + n) * 2,
            transcendentals=0,
        ),
    )(
        *prefetch,
        hidden,
        revert_t,
        weights_t,
        rhs1,
        rhs1_scale,
        rhs2,
        rhs2_scale,
    )
