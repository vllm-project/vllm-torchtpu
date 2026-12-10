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
"""D2 union-dense QSA prefill with the union gather fused into the kernel (P-ATTN).

Served only through ``union_walk_prefill`` behind VLLM_TPU_QSA_PREFILL_UNION_WALK
(default off). The D2 prototype (``qsa_union_prefill``) writes
each query group's union of selected 4-token groups to a contiguous HBM copy
and runs the served block-sparse kernel on it. This kernel reads the same
union straight from the paged pool. Per KV tile it issues one 4-token DMA per
union group into the VMEM tile buffer, double-buffered as the served kernel
does with page segments. So the union copy is never written to HBM or read
back. The group's union list (physical token of each group) moves to SMEM at
the start of the block, as the fused MoE kernel stages its token-gather
windows.

Structure: DeepSeek-V4's union-dense CSA kernel (contiguous union tiles, one
row mask over union ranks per query). The gather runs on the TensorCore's DMA
engines, not on SparseCore.

Numerics: every tile of a group's union holds a group some row selected, so
every tile is active, in rank order. The per-tile math is the served
kernel's paired-page f32 path. The output is therefore bitwise equal to the
prototype's (``tests/kernels/test_qwen4_exp_union_dense.py``).
"""

import contextlib
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from . import (
    block_sparse_gqa_prefill as bsp,
)
from . import qsa_glueb as glueb
from . import qsa_union_prefill as up
from .batched_rpa import utils
from .prefill_tiles import (
    PAIRED_PAGE_VMEM_MIB,
    get_sparse_prefill_tiles,
)
from .rounding import bf16

# HBM int32 rows are tiled in 128-element units: a block's union list starts
# on a tile so its HBM-to-SMEM copy is aligned.
_LIST_ALIGN = 128
_ISSUE_UNROLL = 8


def _cdiv(a, b):
    return (a + b - 1) // b


def _kernel(
    tiles_ref,
    query_ref,
    bitset_ref,
    lengths_ref,
    phys_hbm_ref,
    cache_ref,
    output_ref,
    phys_ref,
    list_sem,
    kv0_ref,
    kv1_ref,
    sem0_ref,
    sem1_ref,
    max_ref,
    mass_ref,
    accumulator_ref,
    *,
    ratio: int,
    kv_tile: int,
    head_dim: int,
    sm_scale: float,
    packing: int,
    kv_heads: int,
    q_heads_per_kv: int,
    query_block: int,
    k_scale: float,
    v_scale: float,
    list_width: int,
    single_wait: bool,
    window: int = 0,
    coalesce: int = 0,
    lean: bool = False,
    piece_width: int = 0,
    first_width: int = 0,
):
    # window (i1b hedge): at most two windows of ``window`` group copies in
    # flight per tile buffer; issuing window k waits for one window's bytes.
    # coalesce (i1b): copies of 1..coalesce physically contiguous union groups,
    # from a per-block piece list: rows [0, piece_width) hold each piece's
    # source pool row, then ``first_width`` rows of per-tile first-piece
    # indices, then each piece's (destination group | size class << 16).
    # lean: no finite/written guard on keys (as the served LEAN option; a key
    # only reaches a visible score through the mask select).
    block = pl.program_id(0)
    count = tiles_ref[block]
    groups_per_tile = kv_tile // ratio

    # This block's union list (physical token of each 4-token group) to SMEM.
    stage = pltpu.make_async_copy(
        phys_hbm_ref.at[
            pl.ds(pl.multiple_of(block * list_width, _LIST_ALIGN), list_width)
        ],
        phys_ref,
        list_sem,
    )
    stage.start()

    # From here to the online softmax: the served kernel's paired-page f32 path
    # (block_sparse_gqa_prefill._kernel), with one query subtile of
    # ``query_block`` rows and the union tile in place of the page tile.
    q = (
        query_ref[...]
        .astype(jnp.float32)
        .reshape(query_block, kv_heads, q_heads_per_kv, head_dim)
        .transpose(1, 2, 0, 3)
    )
    score_scale = sm_scale * k_scale
    q = q * score_scale
    positions = lengths_ref[:, 0] - 1
    row = jnp.arange(kv_tile, dtype=jnp.int32)
    max_ref[...] = jnp.full(max_ref.shape, -jnp.inf, jnp.float32)
    mass_ref[...] = jnp.zeros(mass_ref.shape, jnp.float32)
    accumulator_ref[...] = jnp.zeros(accumulator_ref.shape, jnp.float32)
    stage.wait()

    def wait_rows(rows, kv_ref, sem_ref):
        # DMA semaphores count bytes; the source address of a wait descriptor
        # does not matter.
        pltpu.make_async_copy(
            cache_ref.at[pl.ds(0, rows)], kv_ref.at[pl.ds(0, rows)], sem_ref
        ).wait()

    nwin = groups_per_tile // window if window else 0

    def start_tile(tile, kv_ref, sem_ref):
        base = tile * groups_per_tile
        if coalesce:
            first = piece_width + tile
            meta_base = piece_width + first_width

            def issue_piece(piece, carry):
                source = phys_ref[piece]
                meta = phys_ref[meta_base + piece]
                destination = (meta & 0xFFFF) * ratio
                size_class = meta >> 16
                for k in range(coalesce.bit_length()):
                    rows = (1 << k) * ratio

                    @pl.when(size_class == k)
                    def _(rows=rows):
                        pltpu.make_async_copy(
                            cache_ref.at[pl.ds(source, rows)],
                            kv_ref.at[pl.ds(destination, rows)],
                            sem_ref,
                        ).start()

                return carry

            lax.fori_loop(phys_ref[first], phys_ref[first + 1], issue_piece, None)
            return

        def issue(step, carry):
            # Eight group DMAs per step, as the fused MoE kernel issues its
            # token-row gathers.
            for offset in range(_ISSUE_UNROLL):
                index = step * _ISSUE_UNROLL + offset
                pltpu.make_async_copy(
                    cache_ref.at[pl.ds(phys_ref[base + index], ratio)],
                    kv_ref.at[pl.ds(index * ratio, ratio)],
                    sem_ref,
                ).start()
            return carry

        if not window:
            lax.fori_loop(0, groups_per_tile // _ISSUE_UNROLL, issue, None)
            return
        steps = window // _ISSUE_UNROLL
        for w in range(nwin):
            if w >= 2:
                wait_rows(window * ratio, kv_ref, sem_ref)
            lax.fori_loop(w * steps, (w + 1) * steps, issue, None)

    def wait_tile(kv_ref, sem_ref):
        # One whole-tile wait covers every copy whatever their landing order
        # (as in the fused MoE kernel); a windowed tile has already consumed
        # all but its last two windows.
        if window:
            wait_rows(min(nwin, 2) * window * ratio, kv_ref, sem_ref)
            return
        if single_wait or coalesce:
            pltpu.make_async_copy(
                cache_ref.at[pl.ds(0, kv_tile)], kv_ref, sem_ref
            ).wait()
            return
        for index in range(groups_per_tile):
            pltpu.make_async_copy(
                cache_ref.at[pl.ds(0, ratio)],
                kv_ref.at[pl.ds(index * ratio, ratio)],
                sem_ref,
            ).wait()

    def split_kv(kv_ref):
        cache_words = kv_ref.bitcast(jnp.uint32).reshape(-1, head_dim)
        pairs = []
        head_axes = kv_ref.shape[1]
        for head_axis in range(head_axes):
            words = utils.strided_load(
                cache_words, head_axis, kv_tile * head_axes, head_axes
            )
            pairs.extend(
                utils.convert_to_target_bitwidth(
                    words, target_bitwidth=32 // packing, kv_dtype=kv_ref.dtype
                )
            )
        return pairs

    def compute_tile(tile, kv_ref):
        logical = tile * kv_tile
        tile_words = kv_tile // (ratio * 32)
        word_base = tile_words * tile
        word = bitset_ref[0, word_base, :query_block][:, None]
        for index in range(1, tile_words):
            word = jnp.where(
                row[None, :] < index * ratio * 32,
                word,
                bitset_ref[0, word_base + index, :query_block][:, None],
            )
        visible = ((word >> ((row // ratio) % 32)[None, :]) & 1) != 0
        visible &= logical + row[None, :] <= positions[:, None]
        written = logical + lax.broadcasted_iota(
            jnp.int32, (kv_tile, head_dim), 0
        ) < jnp.max(lengths_ref[:, 0])
        key_values = []
        for key, value in split_kv(kv_ref)[:kv_heads]:
            key = key.astype(jnp.float32)
            value = value.astype(jnp.float32)
            if not lean:
                key = jnp.where(jnp.isfinite(key) & written, key, 0)
            value = jnp.where(jnp.isfinite(value) & written, value, 0)
            key_values.append((key, value))
        rows = query_block * q_heads_per_kv
        row_visible = jnp.broadcast_to(
            visible[None, :, :], (q_heads_per_kv, query_block, kv_tile)
        ).reshape(rows, kv_tile)
        for head, (key, value) in enumerate(key_values):
            m = max_ref[0, head, :]
            mass = mass_ref[0, head, :]
            acc = accumulator_ref[0, head, :, :]
            query = q[head].reshape(rows, head_dim)
            score = lax.dot(
                query,
                key,
                dimension_numbers=(([1], [1]), ([], [])),
                preferred_element_type=jnp.float32,
            )
            score = jnp.where(row_visible, score, -jnp.inf)
            next_m = jnp.maximum(m, jnp.max(score, axis=1))
            finite_m = jnp.where(jnp.isneginf(next_m), 0.0, next_m)
            prob = jnp.exp(score - finite_m[:, None])
            alpha = jnp.where(jnp.isneginf(next_m), 1.0, jnp.exp(m - next_m))
            weighted = lax.dot(
                prob,
                value,
                dimension_numbers=(([1], [0]), ([], [])),
                preferred_element_type=jnp.float32,
            )
            max_ref[0, head, :] = next_m
            mass_ref[0, head, :] = mass * alpha + jnp.sum(prob, axis=1)
            accumulator_ref[0, head, :, :] = acc * alpha[:, None] + weighted

    @pl.when(count > 0)
    def prefetch_first():
        start_tile(0, kv0_ref, sem0_ref)

    @pl.when(count > 1)
    def prefetch_second():
        start_tile(1, kv1_ref, sem1_ref)

    def pair_step(pair, _):
        tile = pair * 2
        wait_tile(kv0_ref, sem0_ref)
        compute_tile(tile, kv0_ref)

        @pl.when(tile + 2 < count)
        def prefetch_next_even():
            start_tile(tile + 2, kv0_ref, sem0_ref)

        wait_tile(kv1_ref, sem1_ref)
        compute_tile(tile + 1, kv1_ref)

        @pl.when(tile + 3 < count)
        def prefetch_next_odd():
            start_tile(tile + 3, kv1_ref, sem1_ref)

        return None

    lax.fori_loop(0, count // 2, pair_step, None)

    @pl.when(count % 2 != 0)
    def consume_odd():
        wait_tile(kv0_ref, sem0_ref)
        compute_tile(count - 1, kv0_ref)

    heads = []
    for head in range(kv_heads):
        mass = mass_ref[0, head, :]
        acc = accumulator_ref[0, head, :, :]
        heads.append(
            (acc * (v_scale / jnp.where(mass == 0, 1, mass))[:, None])
            .reshape(q_heads_per_kv, query_block, head_dim)
            .transpose(1, 0, 2)
        )
    output_ref[...] = jnp.concatenate(heads, axis=1).astype(output_ref.dtype)


def union_physical_tokens(union, page_table_row, *, page_size, ratio, width):
    """int32[groups, width]: pool row of each union group's first token.

    Padding (rank >= the union size, never visible) repeats the group's first
    union entry, so every DMA address is valid.
    """
    first = jnp.maximum(union[:, :1], 0)
    groups = jnp.where(union >= 0, union, first)
    tokens = groups * ratio
    physical = page_table_row[tokens // page_size] * page_size + tokens % page_size
    pad = width - physical.shape[1]
    if pad:
        physical = jnp.concatenate(
            [physical, jnp.broadcast_to(physical[:, :1], (physical.shape[0], pad))],
            axis=1,
        )
    return physical.astype(jnp.int32)


def coalesce_pieces(physical, usize, *, groups_per_tile, cap_tiles, max_piece, ratio):
    """Piece list for coalesced copies: (sources, first-piece per tile, metas).

    A run is a stretch of union ranks whose pool rows are consecutive groups,
    inside one tile and below the union size (padding ranks are single
    pieces). Each run splits into ``max_piece``-group pieces plus the binary
    pieces of its remainder, largest first. Pieces cover every rank of every
    tile exactly once, so a tile's copies add up to the whole tile.
    Returns int32 [groups, width] sources (pool row of each piece, rank
    order), [groups, cap_tiles + 1] first-piece index per tile, and [groups,
    width] metas (destination group in the tile | log2(size) << 16).
    """
    ngroups, width = physical.shape
    span = cap_tiles * groups_per_tile
    phys = physical[:, :span]
    rank = jnp.arange(span, dtype=jnp.int32)[None, :]
    live = rank < usize[:, None]
    previous = jnp.concatenate(
        [jnp.full((ngroups, 1), -(2**30), jnp.int32), phys[:, :-1]], axis=1
    )
    joined = live & (rank % groups_per_tile != 0) & (phys == previous + ratio)
    start = ~joined
    run_start = lax.cummax(jnp.where(start, rank, 0), axis=1)
    ends_here = ~jnp.concatenate([joined[:, 1:], jnp.zeros((ngroups, 1), bool)], axis=1)
    run_end = lax.cummin(jnp.where(ends_here, rank, span), axis=1, reverse=True)
    length = run_end - run_start + 1
    offset = rank - run_start
    full = (length // max_piece) * max_piece
    rem = length - full
    in_full = offset < full
    tail_off = offset - full
    lowbit = tail_off & -tail_off
    is_piece = jnp.where(
        in_full,
        offset % max_piece == 0,
        (tail_off == 0) | (tail_off == (rem & ~(lowbit - 1))),
    )
    size = jnp.where(
        in_full, max_piece, 1 << (31 - lax.clz(jnp.maximum(rem - tail_off, 1)))
    )
    size_class = 31 - lax.clz(size)
    slot = jnp.cumsum(is_piece, axis=1, dtype=jnp.int32) - 1
    slot = jnp.where(is_piece, slot, width + rank)
    rows = jnp.arange(ngroups, dtype=jnp.int32)[:, None]
    meta = (rank % groups_per_tile) | (size_class << 16)
    sources = (
        jnp.zeros((ngroups, width + span), jnp.int32)
        .at[rows, slot]
        .set(phys, unique_indices=True)[:, :width]
    )
    metas = (
        jnp.zeros((ngroups, width + span), jnp.int32)
        .at[rows, slot]
        .set(meta, unique_indices=True)[:, :width]
    )
    per_tile = jnp.sum(
        is_piece.reshape(ngroups, cap_tiles, groups_per_tile), axis=2, dtype=jnp.int32
    )
    first = jnp.concatenate(
        [
            jnp.zeros((ngroups, 1), jnp.int32),
            jnp.cumsum(per_tile, axis=1, dtype=jnp.int32),
        ],
        axis=1,
    )
    return sources, first, metas


@functools.partial(
    jax.jit,
    static_argnames=(
        "group",
        "union_cap",
        "kv_tile",
        "ratio",
        "k_scale",
        "v_scale",
        "shift",
        "single_wait",
        "window",
        "coalesce",
        "lean",
        "packed_bitset",
        "plan",
    ),
)
def union_dense_attention(
    query,
    gate,
    blocks,
    lengths,
    pool,
    page_table_row,
    *,
    group: int,
    union_cap: int,
    kv_tile: int,
    ratio: int = 4,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    shift: int = 0,
    single_wait: bool = True,
    window: int = 0,
    coalesce: int = 0,
    lean: bool = False,
    packed_bitset: bool = False,
    plan: str = "sort",
):
    """D2 with the gather fused into the kernel, for one request's prefill rows.

    Same contract as ``qsa_union_prefill.union_attention``: returns (output
    [T, heads, D] bf16 gated as served, usize). ``union_cap`` is a multiple of
    32 and at least every group's union size; ``T % group == 0``.
    ``single_wait`` (default) waits each tile's DMAs with one whole-tile
    descriptor; False waits one descriptor per group (same bytes).
    ``window``: at most two windows of this many group copies in flight per
    tile buffer. ``coalesce``: one copy per run of up to this many physically
    contiguous union groups (a power of two). ``lean``: no guard on keys.
    ``packed_bitset``: build the row masks for 128 rows per bitset-kernel
    block (128 // group query groups side by side) instead of one group per
    block; the same bits, 128 // group times fewer kernel steps.
    ``plan``: "sort" (``qsa_union_prefill.union_plan``), "nosort_rk" (the
    sort-free plan ranking with its Pallas compare pass) or "nosort"
    (``qsa_union_plan.union_plan_nosort``: the same arrays from bitsets and
    prefix counts; group ids must lie below the page table's reach and be
    distinct within a row, as the indexer's top-k gives).
    All of these move the same bytes into the same tile rows, so the output
    is unchanged (``lean`` too while visible keys are finite).
    """
    tokens, query_heads, head_dim = query.shape
    pages, page_size, head_axis, packing, cache_dim = pool.shape
    kv_heads = 2 if query_heads == 24 else 1
    if kv_tile not in bsp.PAIRED_KV_TILES or ratio != 4 or page_size % ratio:
        raise ValueError(
            "union-dense needs paired KV tiles (256-2048) and 4-token groups"
        )
    if tokens % group or group % 8 or group > 256:
        raise ValueError(
            "query groups must be 8-aligned, at most 256 rows, and split T"
        )
    if (
        head_dim != 256
        or cache_dim != head_dim
        or pool.dtype != jnp.float8_e4m3fn
        or packing != 4
        or query_heads % kv_heads
    ):
        raise ValueError("union-dense needs BF16 D256 queries and an FP8 D256 pool")
    if window and (coalesce or window % _ISSUE_UNROLL or (kv_tile // ratio) % window):
        raise ValueError(
            "a copy window is a multiple of 8 groups that splits the tile, without "
            "coalescing"
        )
    if coalesce and (
        coalesce & (coalesce - 1) or not 2 <= coalesce <= kv_tile // ratio
    ):
        raise ValueError(
            "coalesced copies take a power-of-two maximum of 2 or more groups"
        )
    if plan in ("nosort", "nosort_rk"):
        from .qsa_union_plan import (
            union_plan_nosort,
        )

        union, vblocks, vlengths, usize = union_plan_nosort(
            blocks,
            lengths,
            group=group,
            union_cap=union_cap,
            groups_cap=page_table_row.shape[0] * page_size // ratio,
            ratio=ratio,
            shift=shift,
            rank_kernel=plan == "nosort_rk",
        )
    elif plan == "sort":
        union, vblocks, vlengths, usize = up.union_plan(
            blocks, lengths, group=group, union_cap=union_cap, ratio=ratio, shift=shift
        )
    else:
        raise ValueError(f"unknown union plan {plan!r}")
    groups_per_tile = kv_tile // ratio
    cap_tiles = _cdiv(union_cap * ratio, kv_tile)
    list_width = _cdiv(cap_tiles * groups_per_tile, _LIST_ALIGN) * _LIST_ALIGN
    physical = union_physical_tokens(
        union, page_table_row, page_size=page_size, ratio=ratio, width=list_width
    )
    piece_width = first_width = 0
    if coalesce:
        sources, first, metas = coalesce_pieces(
            physical,
            usize,
            groups_per_tile=groups_per_tile,
            cap_tiles=cap_tiles,
            max_piece=coalesce,
            ratio=ratio,
        )
        piece_width = list_width
        first_width = _cdiv(cap_tiles + 1, _LIST_ALIGN) * _LIST_ALIGN
        first = jnp.pad(first, ((0, 0), (0, first_width - first.shape[1])))
        physical = jnp.concatenate([sources, first, metas], axis=1)
        list_width = physical.shape[1]
    # Every union tile holds a selected group, so all of them are active.
    tiles = jnp.minimum(_cdiv(usize * ratio, kv_tile), cap_tiles).astype(jnp.int32)
    words_per_tile = kv_tile // (ratio * 32)
    words = _cdiv(cap_tiles * words_per_tile, 128) * 128
    width = _cdiv(group, 128) * 128
    if packed_bitset and group < 128 and 128 % group == 0 and tokens % 128 == 0:
        # Lane j of a 128-row block is row j, whatever its query group: the
        # per-row bits do not depend on the block. Regroup the lanes after.
        packed = bsp._selection_bitset(
            vblocks,
            vlengths,
            ratio=ratio,
            groups=union_cap,
            words=words,
            query_block=128,
            width=128,
        )
        segments = 128 // group
        bits = (
            packed.reshape(tokens // 128, words, segments, group)
            .transpose(0, 2, 1, 3)
            .reshape(tokens // group, words, group)
        )
        bits = jnp.pad(bits, ((0, 0), (0, 0), (0, width - group)))
    else:
        bits = bsp._selection_bitset(
            vblocks,
            vlengths,
            ratio=ratio,
            groups=union_cap,
            words=words,
            query_block=group,
            width=width,
        )
    nblocks = tokens // group
    q_heads_per_kv = query_heads // kv_heads
    state_shape = (1, kv_heads, group * q_heads_per_kv)
    output = pl.pallas_call(
        functools.partial(
            _kernel,
            ratio=ratio,
            kv_tile=kv_tile,
            head_dim=head_dim,
            sm_scale=head_dim**-0.5,
            packing=packing,
            kv_heads=kv_heads,
            q_heads_per_kv=q_heads_per_kv,
            query_block=group,
            k_scale=k_scale,
            v_scale=v_scale,
            list_width=list_width,
            single_wait=single_wait,
            window=window,
            coalesce=coalesce,
            lean=lean,
            piece_width=piece_width,
            first_width=first_width,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(nblocks,),
            in_specs=[
                pl.BlockSpec((group, query_heads, head_dim), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec((1, words, width), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec((group, 1), lambda b, *_: (b, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(
                (group, query_heads, head_dim), lambda b, *_: (b, 0, 0)
            ),
            scratch_shapes=[
                pltpu.SMEM((list_width,), jnp.int32),
                pltpu.SemaphoreType.DMA,
                pltpu.VMEM((kv_tile, head_axis, packing, head_dim), pool.dtype),
                pltpu.VMEM((kv_tile, head_axis, packing, head_dim), pool.dtype),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.VMEM(state_shape, jnp.float32),
                pltpu.VMEM(state_shape, jnp.float32),
                pltpu.VMEM((*state_shape, head_dim), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=PAIRED_PAGE_VMEM_MIB.get(
                group, max(PAIRED_PAGE_VMEM_MIB.values())
            )
            * 1024**2,
            disable_bounds_checks=True,
        ),
        out_shape=jax.ShapeDtypeStruct(query.shape, jnp.bfloat16),
        name=f"qsa_union_dense_g{group}_kv{kv_tile}"
        + (f"_w{window}" if window else "")
        + (f"_co{coalesce}" if coalesce else "")
        + ("_lean" if lean else "")
        + {"sort": "", "nosort": "_np", "nosort_rk": "_rk"}.get(plan, ""),
    )(
        tiles,
        query.astype(jnp.bfloat16),
        bits,
        vlengths[:, None],
        physical.reshape(-1),
        pool.reshape(pages * page_size, head_axis, packing, head_dim),
    )
    output = bf16(
        bf16(output).astype(jnp.float32)
        * bf16(jax.nn.sigmoid(gate.astype(jnp.float32))).astype(jnp.float32)
    )
    return jnp.where((lengths > 0)[:, None, None], output, 0), usize


# ---------------------------------------------------------------------------
# i1c: the union walked inside the kernel. No union list, ranks or virtual
# bitset are built in XLA (i1b: XLA gathers/scatters cost ~10-15 ns per element
# and the union-list step was the plan's main term). The kernel stages the
# group's union words in SMEM and, per tile, takes the next ``kv_tile / ratio``
# set bits with the scalar core: each is a union group (in rank order, so the
# tile holds the same rows as the prototype's), whose 4-token DMA address comes
# from the page table and whose row-mask line is read from the rows' real
# selection bitset. Same tiles, masks and per-tile math as the prototype, so
# the output is bitwise equal to it.

# De Bruijn table: lowest set bit of a 32-bit word without a count-zeros op.
_DEBRUIJN = np.asarray(
    [
        0,
        1,
        28,
        2,
        29,
        14,
        24,
        3,
        30,
        22,
        20,
        15,
        25,
        17,
        4,
        8,
        31,
        27,
        13,
        23,
        21,
        19,
        16,
        7,
        26,
        12,
        18,
        6,
        11,
        5,
        10,
        9,
    ],
    np.int32,
)


# q38 PSTEP-WALKRING R4XB (union_walk_kernel(walk_ring=R), R in {3, 4}; gathered walk
# only; default 0 = off): the gathered
# walk's tiles stream through an R-slot ring of VMEM tile buffers (KV + lines, one DMA
# semaphore per slot) that continues
# across grid blocks. The grid is ("arbitrary",): one core walks the blocks in order, so
# the ring's SMEM state carries from
# block g to block g + 1. Tiles take ring positions in walk order (block by block, tile
# by tile); position k lives in slot
# k mod R, so a slot holds at most one tile in flight and a tile's own semaphore counts
# its KV and line bytes. At most R
# tiles are in flight: a block's prologue (before the query prep) issues its first
# min(count, R) tiles minus those the
# previous block already issued; after each tile's compute the freed position is
# refilled with the next unissued tile of
# this block (t + R) or, once this block is fully issued, of the next block (its tile t
# + R - count when count >= R), never
# beyond the next block's own count and never past the last block, so no DMA is
# outstanding at exit. Same tiles, same
# order, same per-tile compute on the same bytes (the gathered inputs are read-only):
# bitwise the double-buffered walk.
# The two functions below are the whole schedule; ``_walk_kernel`` passes Pallas
# primitives (pl.when, lax.fori_loop, the
# DMA issue / wait, compute_tile), and the CPU proof's DMA-protocol checker passes host
# stand-ins to the same code.
# ``state`` (SMEM int32[4], carried across grid steps): [0] ring slot of this block's
# tile 0, [1] how many of this block's
# tiles (a prefix) the previous block already issued, [2] this block's tiles issued, [3]
# the next block's tiles issued.
def _ring_slot(position, slots):
    """The ring slot of ``position``: position mod slots (a mask for 4 slots)."""
    return position & 3 if slots == 4 else position % slots


def walk_ring_prologue(
    state, *, block, count, slots, issue, when, minimum, maximum, **_
):
    """R4XB block prologue: issue this block's tiles [state[1], min(count, slots)),
    tile t into slot state[0] + t."""

    @when(block == 0)
    def _():
        state[0] = 0
        state[1] = 0

    slot0, ahead = state[0], state[1]
    for tile in range(slots):

        @when((tile >= ahead) & (tile < count))
        def _(tile=tile):
            issue(block, tile, _ring_slot(slot0 + tile, slots))

    state[2] = maximum(ahead, minimum(count, slots))
    state[3] = 0


def walk_ring_loop(
    state,
    *,
    block,
    nblocks,
    count,
    next_count,
    slots,
    issue,
    wait,
    compute,
    when,
    loop,
    **_,
):
    """R4XB tile loop: per tile wait its slot, compute it, then refill the ring with
    the next unissued tile (this block's,
    then the next block's, at most ``next_count`` of them); at exit record the next
    block's first slot and how many of its
    tiles are in flight."""
    slot0 = state[0]

    def step(tile, slot):
        wait(slot)
        compute(tile, slot)
        own, ahead = state[2], state[3]

        @when(own < count)
        def _():
            issue(block, own, _ring_slot(slot0 + own, slots))
            state[2] = own + 1

        @when((own >= count) & (block + 1 < nblocks) & (ahead < next_count))
        def _():
            issue(block + 1, ahead, _ring_slot(slot0 + count + ahead, slots))
            state[3] = ahead + 1

        return _ring_slot(slot + 1, slots)

    loop(0, count, step, slot0)
    state[0] = _ring_slot(slot0 + count, slots)
    state[1] = state[3]


def _walk_kernel(
    tiles_ref,
    usize_ref,
    table_ref,
    debruijn_ref,
    physw_ref,
    query_ref,
    bits_ref,
    lengths_ref,
    ubits_hbm_ref,
    cache_ref,
    output_ref,
    ubits_ref,
    list_sem,
    state_ref,
    nz_ref,
    line0_ref,
    line1_ref,
    kv0_ref,
    kv1_ref,
    sem0_ref,
    sem1_ref,
    max_ref,
    mass_ref,
    accumulator_ref,
    *,
    ratio: int,
    kv_tile: int,
    head_dim: int,
    sm_scale: float,
    packing: int,
    kv_heads: int,
    q_heads_per_kv: int,
    query_block: int,
    k_scale: float,
    v_scale: float,
    words: int,
    words_padded: int,
    page_size: int,
    lean: bool,
    scan_list: bool = False,
    line_matmul: bool = False,
    fast_walk: bool = False,
    physw_hbm_ref=None,
    physw_sem=None,
    scopes: int = 0,
    walk_runs: int = 0,
    qk16: bool = False,
    gathered_refs=None,
    gathered_cap_tiles: int = 0,
    listed_refs=None,
    listed_lines_ref=None,
    runs_refs=None,
    run_sizes=(),
    stage_ubits: bool = True,
    mask_view: bool = False,
    vguard_lean: bool = False,
    walk_pipe: bool = False,
    pipe_refs=None,
    dot16: bool = False,
    vguard_none: bool = False,
    bf16_softmax: bool = False,
    fos: int = 0,
    lean_tile: bool = False,
    row_strips: int = 0,
    remat_max: bool = False,
    lse_ref=None,
    flat_out: bool = False,
    walk_ring: int = 0,
    ring_refs=None,
    subgroups: int = 0,
    cw_refs=None,
    token_packed: bool = False,
):
    # walk_ring (q38 PSTEP-WALKRING R4XB, gathered walk only; default 0 = off): the
    # R-slot cross-block tile ring (see
    # ``walk_ring_prologue``); ring_refs = (KV ring [R, kv_tile, ...], line ring [R,
    # rows, width], DMA semaphores [R],
    # SMEM ring state int32[4]). The double buffers kv0 / kv1 / line0 / line1 are then
    # not allocated (their arguments
    # alias the rings and are never read).
    # q38 PSTEP-QSA bitwise register-pressure variants (gathered walk only; default off;
    # the served math and op order per row):
    # row_strips = n: each KV head's [rows, keys] score block runs as n row strips
    # (whole q-heads, the full key range per
    # strip), so each row sees the same select / max / exp / sum / P.V on the same
    # operands; only the live block shrinks.
    # remat_max: the tile max comes from a first QK pass in BF16 operands (on TPU
    # Mosaic's FP32 dot is one BF16 pass, M T83m:
    # the same scores), and the served FP32 QK is recomputed for the exponent pass, so
    # the score block need not stay live
    # across the max. Both are TPU bitwise questions (the reduction trees are the
    # compiler's).
    # lse_ref (WALK-FOS fos=2 guard / harness): per row and query head, max + log(mass)
    # (-inf for a row with no mass).
    # q38 PSTEP-QSA WALK-FOS (gathered walk only; default off; NOT bitwise, an
    # accuracy-gated numerics change).
    # Port of MM KERN-MM P17 R-B and HUNT-ATTN L-A / L-B (q38mm
    # block_sparse_gqa_prefill.py, credited) to the union walk
    # tile. bf16_softmax (R-B): BF16 queries and keys on the MXU (qk16 operands), the
    # masked scores rounded to BF16, the
    # row max / subtraction / exp in packed BF16, BF16 probabilities into the P.V dot
    # with BF16 values; the online state
    # (max, mass, accumulator) stays FP32. fos (needs bf16_softmax): 1 = lag-1 offset
    # (exp against the carried max,
    # rescale after P.V); 2 = static offset 0 (no row max, no rescale; the caller must
    # re-run the exact walk when a row
    # overflows or loses all its mass). lean_tile (needs bf16_softmax; L-B): the FP8
    # keys and values go to the MXU as
    # weights without the FP32 decode; the packed words of unwritten ranks are zeroed
    # first (PSTEP-FOSNAN: the served
    # `written` select's products; without it T66a's chunk-end tail slots of the
    # torch.empty FP8 pool gave NaN logits).
    # vguard_none (q38 UNION-BUILD, gathered walk only): no value guard at all (QA-1's
    # vguard_lean keeps the `written` select).
    # Every live union rank's token is below the group's longest length (the union holds
    # only groups some row of the group
    # sees), so `written` is true on every rank whose probability can be non-zero; the
    # ranks it can turn off are padding
    # ranks past the union, whose probabilities are exactly 0 and whose gathered rows
    # are finite pool rows (word 0 of the
    # group's page row). So on a pool whose read rows are finite (QA-1's precondition)
    # the PV dot sees the same products:
    # bitwise. A non-finite value in a row the walk reads would reach the PV dot, as
    # under vguard_lean.
    # dot16 (q38 UNION-BUILD, gathered walk only; union_walk_kernel(dot16=True)): both
    # MXU dots take BF16 operands, as qk16 for
    # QK (queries cast once per block, keys decoded straight to BF16) and for PV the
    # values decoded straight to BF16 and the
    # probabilities cast to BF16 at the dot. Mosaic's FP32 x FP32 dot here is one BF16
    # pass with round-to-nearest operands
    # (M, T83m precision probe: QK f32 == bf16 and PV f32 == bf16(P) x bf16(V),
    # bitwise), so the products and the f32
    # accumulation are the served ones: bitwise by that measurement (re-checked on TPU
    # per arm). FP8 E4M3 values are exact
    # in BF16, the value guard selects the same values; the softmax mass keeps the FP32
    # probabilities, as served.
    # walk_pipe (q38 UNION-BUILD, gathered walk only;
    # union_walk_kernel(walk_pipe=True)): the tile loop software-pipelined.
    # Each tile's work is split in two stages with the served math unchanged: stage A =
    # mask, decode, value guard and the
    # masked QK scores (compute_tile up to the score select), stage B = the online
    # softmax, PV and the state update (the
    # rest of compute_tile). One loop step runs stage A of tile t + 1 and stage B of
    # tile t in one basic block, so the
    # MXU / VPU work of the two tiles can overlap; stage A's scores and values wait in
    # VMEM (``pipe_refs`` = scores and
    # values of slot 0 and slot 1). The state still sees tile 0, 1, ... in order and
    # every op is the served op on the
    # same operands: bitwise the served walk (a TPU measurement, as every schedule-only
    # change). DMA depth unchanged
    #   (tile j in buffer j % 2, refilled with tile j + 2 after its stage A).
    # mask_view / vguard_lean (q38 QA-1, gathered walk only;
    # union_walk_kernel(mask_view=..., vguard_lean=...)):
    # mask_view: the tile's select on a [q_heads_per_kv, rows, keys] view of the scores,
    # with no materialized
    # [q_heads_per_kv * rows, keys] mask. The same select of the same scores: bitwise.
    # vguard_lean: the value guard keeps only `written` (no isfinite). Bitwise on a
    # finite pool: every gathered row
    # is a written pool row (union ranks; padding ranks gather word 0 of the group's
    # page row), so isfinite is
    #     always true there. A non-finite pool value would reach the PV dot unguarded.
    # stage_ubits=False (union_walk_kernel(lean_gathered=True)): the gathered walk never
    # reads the union words
    # (``start_tile_gathered`` takes its masks from the gathered lines), so the
    # per-group HBM -> SMEM copy is skipped.
    # runs_refs (step 4, with listed_lines_ref): (counts in HBM, entries in HBM,
    #   their SMEM copies, DMA semaphore); per tile, the union's pool-contiguous
    #   runs cut into pieces of ``run_sizes`` groups (largest first), one list per
    #   size: entry = (pool group << 9) | tile slot. Each size's pieces are one
    #   loop of static-size copies, so no branch per copy (i1j: branchy size
    #   dispatch lost to the per-group walk). The pieces fill each tile exactly.
    # listed_lines_ref (with listed_refs): the tiles' mask lines precomputed in
    #   HBM (``union_gather_reference``'s lines layout); each tile's lines are
    #   one contiguous copy and the per-group line work goes (step 4 probe).
    # listed_refs (SparseCore list only): (ids in HBM, their SMEM copy, DMA
    #   semaphore); each query group's union group ids in rank order (-1 for
    #   padding), ``union_gather_list_reference``'s ``ids``. The kernel issues
    #   the walk's per-group copies and lines from the list: no bit scan, no
    #   word advance, no branching. Same tiles, lines and compute: bitwise the walk.
    # gathered_refs (SparseCore union gather, step 1): (gathered KV, gathered
    #   lines) in HBM, the union already compacted in rank order per query
    #   group (``union_gather_reference``). Each tile is two contiguous copies;
    #   no walk, no per-group work. Same tiles, lines and compute: bitwise the
    #   walk.
    # qk16 (opt-in): QK as one BF16 MXU pass with FP32 accumulation instead of
    #   the FP32 dot (a multi-pass FP32 matmul in Mosaic). Exact, not a
    #   precision cut: the queries arrive as BF16, the score scale is a power
    #   of two (checked by ``union_walk_kernel``), so the pre-scaled queries
    #   are still BF16 values; FP8 E4M3 keys are BF16 values. Both dots get the
    #   same operand values. PV is unchanged.
    # walk_runs (fast walk only; 0 = off): one DMA per run of consecutive set
    #   bits of the current word instead of one per union group (see
    #   ``start_tile_runs``). Same tile rows, lines and order.
    # Lowering fallbacks (i1d, if i1c's Mosaic lowering fails), same output:
    # scan_list: no scalar while loop; a branch-free fori_loop lists the
    #   group's non-zero words at block start, and the walk steps through it.
    # line_matmul: one mask line per union group (integer-indexed row store)
    #   instead of four-row stores at dynamic offsets; the tile's [rows, keys]
    #   mask is the lines times a 0/1 group-to-key expansion matrix (exact).
    # physw_hbm_ref (per-group page rows, ``_walk_kernel_per_group``): each
    #   group's per-word pool bases sit in HBM and are staged into the SMEM
    #   ``physw_ref`` at block start, as the union words are.
    block = pl.program_id(0)
    count = tiles_ref[block]
    usize = usize_ref[block]
    groups_per_tile = kv_tile // ratio
    width = bits_ref.shape[2]

    if walk_ring:
        # R4XB: the ring prologue issues this block's first tiles before the query prep
        # and the state init.
        ring_kv, ring_lines, ring_sems, ring_state = ring_refs
        ring_rows = ring_lines.shape[1]
        ring_ops = dict(
            slots=walk_ring,
            when=pl.when,
            loop=lax.fori_loop,
            minimum=jnp.minimum,
            maximum=jnp.maximum,
        )

        def ring_issue(at_block, tile, slot):
            gathered_kv, gathered_lines = gathered_refs
            at = at_block * gathered_cap_tiles + tile
            with jax.named_scope("walk_issue") if scopes else contextlib.nullcontext():
                pltpu.make_async_copy(
                    gathered_kv.at[pl.ds(at * kv_tile, kv_tile)],
                    ring_kv.at[slot],
                    ring_sems.at[slot],
                ).start()
                pltpu.make_async_copy(
                    gathered_lines.at[pl.ds(at * ring_rows, ring_rows)],
                    ring_lines.at[slot],
                    ring_sems.at[slot],
                ).start()

        walk_ring_prologue(
            ring_state, block=block, count=count, issue=ring_issue, **ring_ops
        )

    if stage_ubits:
        stage = pltpu.make_async_copy(
            ubits_hbm_ref.at[
                pl.ds(pl.multiple_of(block * words_padded, _LIST_ALIGN), words_padded)
            ],
            ubits_ref,
            list_sem,
        )
        stage.start()
    if physw_hbm_ref is not None:
        physw_stage = pltpu.make_async_copy(
            physw_hbm_ref.at[
                pl.ds(pl.multiple_of(block * words_padded, _LIST_ALIGN), words_padded)
            ],
            physw_ref,
            physw_sem,
        )
        physw_stage.start()
    q = (
        query_ref[...]
        .astype(jnp.float32)
        .reshape(query_block, kv_heads, q_heads_per_kv, head_dim)
        .transpose(1, 2, 0, 3)
    )
    score_scale = sm_scale * k_scale
    q = q * score_scale
    if qk16 or dot16 or bf16_softmax:
        q = q.astype(jnp.bfloat16)  # lossless: BF16 values times a power of two
    positions = lengths_ref[:, 0] - 1
    row = jnp.arange(kv_tile, dtype=jnp.int32)
    if subgroups:
        nsub = query_block // subgroups
        sub_rows = q_heads_per_kv * subgroups
        qs_ref, vis_ref = cw_refs
        for head in range(kv_heads):
            for s in range(nsub):
                qs_ref[head, s] = q[head][
                    :, s * subgroups : (s + 1) * subgroups, :
                ].reshape(sub_rows, head_dim)
        coded = lengths_ref[:, 0]
        shift = ratio.bit_length() - 1
        tail_rank = lax.shift_right_logical(coded, shift)
        tail_len = coded & (ratio - 1)
        row_ids = lax.broadcasted_iota(jnp.int32, coded.shape, 0)
        last_row = jnp.max(jnp.where(coded > 0, row_ids, -1))
        last_coded = jnp.max(jnp.where(row_ids == last_row, coded, 0))
        last_rank = lax.shift_right_logical(last_coded, shift)
        last_len = last_coded & (ratio - 1)
    max_ref[...] = (
        jnp.zeros(max_ref.shape, jnp.float32)
        if fos == 2  # WALK-FOS V2: the offset is a constant 0
        else jnp.full(max_ref.shape, -jnp.inf, jnp.float32)
    )
    mass_ref[...] = jnp.zeros(mass_ref.shape, jnp.float32)
    accumulator_ref[...] = jnp.zeros(accumulator_ref.shape, jnp.float32)
    # Walk state: current word, its bits not yet taken, groups issued so far.
    state_ref[0] = -1
    state_ref[1] = 0
    state_ref[2] = 0
    state_ref[3] = 0
    if stage_ubits:
        stage.wait()
    if physw_hbm_ref is not None:
        physw_stage.wait()
    if listed_refs is not None:
        ids_hbm_ref, ids_ref, ids_sem = listed_refs
        ids_width = ids_ref.shape[0]
        ids_stage = pltpu.make_async_copy(
            ids_hbm_ref.at[
                pl.ds(pl.multiple_of(block * ids_width, _LIST_ALIGN), ids_width)
            ],
            ids_ref,
            ids_sem,
        )
        ids_stage.start()
        ids_stage.wait()
    if runs_refs is not None:
        counts_hbm_ref, entries_hbm_ref, counts_ref, entries_ref, runs_sem = runs_refs
        counts_width, entries_width = counts_ref.shape[0], entries_ref.shape[0]
        counts_stage = pltpu.make_async_copy(
            counts_hbm_ref.at[
                pl.ds(pl.multiple_of(block * counts_width, _LIST_ALIGN), counts_width)
            ],
            counts_ref,
            runs_sem,
        )
        counts_stage.start()
        counts_stage.wait()
        entries_stage = pltpu.make_async_copy(
            entries_hbm_ref.at[
                pl.ds(pl.multiple_of(block * entries_width, _LIST_ALIGN), entries_width)
            ],
            entries_ref,
            runs_sem,
        )
        entries_stage.start()
        entries_stage.wait()
    if scan_list:

        def list_word(word, found):
            nz_ref[found] = word
            return found + (ubits_ref[word] != 0).astype(jnp.int32)

        lax.fori_loop(0, words, list_word, jnp.int32(0))

    def next_set_bit_listed():
        word, bits, step = state_ref[0], state_ref[1], state_ref[3]
        need = bits == 0
        word = jnp.where(need, nz_ref[jnp.minimum(step, words - 1)], word)
        word = jnp.maximum(word, 0)
        bits = jnp.where(need, ubits_ref[word], bits)
        low = bits & (-bits)
        bit = debruijn_ref[lax.shift_right_logical(low * 0x077CB531, 27)]
        state_ref[0] = word
        state_ref[1] = bits & (bits - 1)
        state_ref[3] = step + need.astype(jnp.int32)
        return word, bit

    def next_set_bit():
        if scan_list:
            return next_set_bit_listed()

        def more(carry):
            word, bits = carry
            return jnp.logical_and(bits == 0, word < words - 1)

        def advance(carry):
            word = carry[0] + 1
            return word, ubits_ref[word]

        word, bits = lax.while_loop(more, advance, (state_ref[0], state_ref[1]))
        low = bits & (-bits)
        bit = debruijn_ref[lax.shift_right_logical(low * 0x077CB531, 27)]
        state_ref[0] = word
        state_ref[1] = bits & (bits - 1)
        return jnp.maximum(word, 0), bit

    def start_tile_fast(kv_ref, line_ref, sem_ref):
        # i1e: the walk state rides in loop carries (no SMEM round trip per
        # group), and a word's pool row comes from the per-word base table
        # (a word is 32 groups = 128 tokens, inside one page), so a group's
        # address is one add instead of a division and a table load.
        def more(carry):
            word, bits = carry
            return jnp.logical_and(bits == 0, word < words - 1)

        def advance(carry):
            word = carry[0] + 1
            return word, ubits_ref[word]

        def issue(step, carry):
            word, bits, rank = carry
            for offset in range(_ISSUE_UNROLL):
                index = step * _ISSUE_UNROLL + offset
                live = rank < usize
                word, bits = lax.while_loop(more, advance, (word, bits))
                low = bits & (-bits)
                bit = debruijn_ref[lax.shift_right_logical(low * 0x077CB531, 27)]
                bits = bits & (bits - 1)
                at = jnp.maximum(word, 0)
                physical = jnp.where(live, physw_ref[at] + bit * ratio, physw_ref[0])
                pltpu.make_async_copy(
                    cache_ref.at[pl.ds(physical, ratio)],
                    kv_ref.at[pl.ds(index * ratio, ratio)],
                    sem_ref,
                ).start()
                if line_matmul:
                    line = lax.shift_right_logical(bits_ref[0, at, :], bit) & 1
                    line_ref[index, :] = jnp.where(live, line, 0)
                else:
                    line = (
                        lax.shift_right_logical(bits_ref[0, pl.ds(at, 1), :], bit) & 1
                    )
                    line = jnp.where(live, line, 0)
                    line_ref[pl.ds(index * ratio, ratio), :] = jnp.broadcast_to(
                        line, (ratio, width)
                    )
                rank = rank + 1
            return word, bits, rank

        word, bits, rank = lax.fori_loop(
            0,
            groups_per_tile // _ISSUE_UNROLL,
            issue,
            (state_ref[0], state_ref[1], state_ref[2]),
        )
        state_ref[0] = word
        state_ref[1] = bits
        state_ref[2] = rank

    def start_tile_runs(kv_ref, line_ref, sem_ref):
        # walk_runs: the fast walk with one DMA per run of consecutive set bits
        # of the current word. A run of union groups bit..bit+n-1 of one word
        # is 4n consecutive pool rows (a word sits inside one page) and n
        # consecutive union ranks, so one copy fills n consecutive tile slots.
        # Each piece takes the largest power of two at most min(run length,
        # walk_runs, slots left in the tile, bits left in the word); padding
        # ranks (past usize) take the largest power of two at most min(slots
        # left, walk_runs), copied from the first rows of word 0 (valid rows)
        # with zero lines. Pieces fill the tile exactly, in rank order, so the
        # whole-tile byte-count wait still matches. The size is dispatched to
        # static copy shapes with pl.when, as ``_kernel``'s coalesced pieces.
        # The run never passes usize: usize is the union's popcount, so every
        # set bit is a live rank.
        sizes = [1 << k for k in range(walk_runs.bit_length())]  # 1, 2, ..., walk_runs

        def more(carry):
            word, bits = carry
            return jnp.logical_and(bits == 0, word < words - 1)

        def advance(carry):
            word = carry[0] + 1
            return word, ubits_ref[word]

        def unfilled(carry):
            return carry[3] < groups_per_tile

        def piece(carry):
            word, bits, rank, index = carry
            live = rank < usize
            word, bits = lax.while_loop(more, advance, (word, bits))
            low = bits & (-bits)
            bit = debruijn_ref[lax.shift_right_logical(low * 0x077CB531, 27)]
            at = jnp.maximum(word, 0)
            # The word's bits from ``bit`` up; the logical shift clears the bits
            # past the word's end, so a run never crosses into the next word.
            ahead = lax.shift_right_logical(bits, bit)
            left = groups_per_tile - index
            size = jnp.int32(1)
            for s in sizes[1:]:
                run = (ahead & ((1 << s) - 1)) == (1 << s) - 1
                fits = jnp.logical_and(
                    s <= left, jnp.logical_or(jnp.logical_not(live), run)
                )
                size = jnp.where(fits, s, size)
            physical = jnp.where(live, physw_ref[at] + bit * ratio, physw_ref[0])
            destination = index * ratio
            for s in sizes:

                @pl.when(size == s)
                def _(s=s):
                    pltpu.make_async_copy(
                        cache_ref.at[pl.ds(physical, s * ratio)],
                        kv_ref.at[pl.ds(destination, s * ratio)],
                        sem_ref,
                    ).start()
                    # Group j of the piece is bit + j of the word: its line,
                    # as the per-group walk writes it.
                    lines = s if line_matmul else s * ratio
                    shift = bit + lax.broadcasted_iota(
                        jnp.int32, (lines, width), 0
                    ) // (1 if line_matmul else ratio)
                    line = (
                        lax.shift_right_logical(
                            jnp.broadcast_to(
                                bits_ref[0, pl.ds(at, 1), :], (lines, width)
                            ),
                            shift,
                        )
                        & 1
                    )
                    line_ref[pl.ds(index if line_matmul else destination, lines), :] = (
                        jnp.where(live, line, 0)
                    )

            # Clear the piece's bits (bit .. bit + size - 1; wraps cleanly at bit 31).
            taken = lax.shift_left(low, size) - low
            bits = jnp.where(live, bits & ~taken, bits)
            return word, bits, rank + size, index + size

        word, bits, rank, _ = lax.while_loop(
            unfilled, piece, (state_ref[0], state_ref[1], state_ref[2], jnp.int32(0))
        )
        state_ref[0] = word
        state_ref[1] = bits
        state_ref[2] = rank

    def start_tile_listed(kv_ref, line_ref, sem_ref):
        ids_ref = listed_refs[1]
        first = state_ref[2] * groups_per_tile
        if listed_lines_ref is not None:
            rows = line_ref.shape[0]
            at_tile = block * gathered_cap_tiles + state_ref[2]
            pltpu.make_async_copy(
                listed_lines_ref.at[pl.ds(at_tile * rows, rows)], line_ref, sem_ref
            ).start()

        def issue(step, carry):
            for offset in range(_ISSUE_UNROLL):
                index = step * _ISSUE_UNROLL + offset
                group_id = ids_ref[first + index]
                live = group_id >= 0
                safe = jnp.maximum(group_id, 0)
                at = lax.shift_right_logical(safe, 5)
                bit = safe & 31
                physical = jnp.where(live, physw_ref[at] + bit * ratio, physw_ref[0])
                pltpu.make_async_copy(
                    cache_ref.at[pl.ds(physical, ratio)],
                    kv_ref.at[pl.ds(index * ratio, ratio)],
                    sem_ref,
                ).start()
                if listed_lines_ref is not None:
                    continue  # the tile's lines arrive as one copy
                if line_matmul:
                    line = lax.shift_right_logical(bits_ref[0, at, :], bit) & 1
                    line_ref[index, :] = jnp.where(live, line, 0)
                else:
                    line = (
                        lax.shift_right_logical(bits_ref[0, pl.ds(at, 1), :], bit) & 1
                    )
                    line = jnp.where(live, line, 0)
                    line_ref[pl.ds(index * ratio, ratio), :] = jnp.broadcast_to(
                        line, (ratio, width)
                    )
            return carry

        lax.fori_loop(0, groups_per_tile // _ISSUE_UNROLL, issue, None)
        state_ref[2] = state_ref[2] + 1

    def start_tile_run_tables(kv_ref, line_ref, sem_ref):
        counts_ref, entries_ref = runs_refs[2], runs_refs[3]
        tile = state_ref[2]
        rows = line_ref.shape[0]
        at_tile = block * gathered_cap_tiles + tile
        pltpu.make_async_copy(
            listed_lines_ref.at[pl.ds(at_tile * rows, rows)], line_ref, sem_ref
        ).start()
        first = tile * groups_per_tile
        offset = jnp.int32(0)
        for c, size in enumerate(
            run_sizes
        ):  # one static copy size per loop: no branch per copy
            count = counts_ref[tile * len(run_sizes) + c]

            def piece(i, carry, size=size, start=offset):
                entry = entries_ref[first + start + i]
                source = lax.shift_right_logical(entry, 9) * ratio
                slot = (entry & 511) * ratio
                pltpu.make_async_copy(
                    cache_ref.at[pl.ds(source, size * ratio)],
                    kv_ref.at[pl.ds(slot, size * ratio)],
                    sem_ref,
                ).start()
                return carry

            lax.fori_loop(0, count, piece, None)
            offset = offset + count
        state_ref[2] = tile + 1

    def start_tile_gathered(kv_ref, line_ref, sem_ref):
        gathered_kv, gathered_lines = gathered_refs
        tile = state_ref[2]
        at = block * gathered_cap_tiles + tile
        rows = line_ref.shape[0]
        pltpu.make_async_copy(
            gathered_kv.at[pl.ds(at * kv_tile, kv_tile)], kv_ref, sem_ref
        ).start()
        pltpu.make_async_copy(
            gathered_lines.at[pl.ds(at * rows, rows)], line_ref, sem_ref
        ).start()
        state_ref[2] = tile + 1

    def start_tile(kv_ref, line_ref, sem_ref):
        if gathered_refs is not None:
            with sc("walk_issue"):
                return start_tile_gathered(kv_ref, line_ref, sem_ref)
        if runs_refs is not None:
            with sc("walk_issue"):
                return start_tile_run_tables(kv_ref, line_ref, sem_ref)
        if listed_refs is not None:
            with sc("walk_issue"):
                return start_tile_listed(kv_ref, line_ref, sem_ref)
        if fast_walk:
            with sc("walk_issue"):
                if walk_runs:
                    return start_tile_runs(kv_ref, line_ref, sem_ref)
                return start_tile_fast(kv_ref, line_ref, sem_ref)

        def issue(step, carry):
            for offset in range(_ISSUE_UNROLL):
                index = step * _ISSUE_UNROLL + offset
                rank = state_ref[2]
                live = rank < usize
                word, bit = next_set_bit()
                # Ranks past the union (the last tile's padding) copy group 0,
                # a valid address that every mask hides.
                group_id = jnp.where(live, word * 32 + bit, 0)
                token = group_id * ratio
                physical = table_ref[token // page_size] * page_size + token % page_size
                pltpu.make_async_copy(
                    cache_ref.at[pl.ds(physical, ratio)],
                    kv_ref.at[pl.ds(index * ratio, ratio)],
                    sem_ref,
                ).start()
                if line_matmul:
                    line = lax.shift_right_logical(bits_ref[0, word, :], bit) & 1
                    line_ref[index, :] = jnp.where(live, line, 0)
                else:
                    line = (
                        lax.shift_right_logical(bits_ref[0, pl.ds(word, 1), :], bit) & 1
                    )
                    line = jnp.where(live, line, 0)
                    line_ref[pl.ds(index * ratio, ratio), :] = jnp.broadcast_to(
                        line, (ratio, width)
                    )
                state_ref[2] = rank + 1
            return carry

        lax.fori_loop(0, groups_per_tile // _ISSUE_UNROLL, issue, None)

    def sc(name):
        # in-kernel phase markers (P-ATTN profile arm): Mosaic trace scopes, visible on
        # the "XLA TraceMe" line only
        # with LIBTPU_INIT_ARGS=--xla_enable_custom_call_region_trace=true. Off (0) =
        # the same program.
        return jax.named_scope(name) if scopes else contextlib.nullcontext()

    def wait_tile(kv_ref, sem_ref, line_ref=None):
        with sc("dma_wait"):
            pltpu.make_async_copy(
                cache_ref.at[pl.ds(0, kv_tile)], kv_ref, sem_ref
            ).wait()
            lines_hbm = (
                gathered_refs[1] if gathered_refs is not None else listed_lines_ref
            )
            if lines_hbm is not None:
                rows = line_ref.shape[0]
                pltpu.make_async_copy(
                    lines_hbm.at[pl.ds(0, rows)], line_ref, sem_ref
                ).wait()

    def split_kv(kv_ref, keep=None):
        if token_packed:
            packed = kv_ref.bitcast(jnp.uint32).reshape(-1, head_dim)
            vectors = [
                pltpu.bitcast(utils.strided_load(packed, a, kv_tile, 4), kv_ref.dtype)
                for a in range(4)
            ]
            return [(vectors[0], vectors[1]), (vectors[2], vectors[3])]
        cache_words = kv_ref.bitcast(jnp.uint32).reshape(-1, head_dim)
        pairs = []
        head_axes = kv_ref.shape[1]
        for head_axis in range(head_axes):
            words_ = utils.strided_load(
                cache_words, head_axis, kv_tile * head_axes, head_axes
            )
            if keep is not None:
                # WALK-FOS lean tile (PSTEP-FOSNAN fix): the packed K / V words of
                # unwritten ranks are zeroed before the
                # FP8 words reach the MXU (see compute_tile).
                words_ = jnp.where(keep, words_, jnp.zeros_like(words_))
            pairs.extend(
                utils.convert_to_target_bitwidth(
                    words_, target_bitwidth=32 // packing, kv_dtype=kv_ref.dtype
                )
            )
        return pairs

    def compute_tile_sg(tile, kv_ref, line_ref):
        logical = tile * kv_tile
        with sc("mask"):
            lines = line_ref[...].T[:query_block, :].astype(jnp.float32)
            expand = (
                lax.broadcasted_iota(jnp.int32, (groups_per_tile, kv_tile), 1) // ratio
                == lax.broadcasted_iota(jnp.int32, (groups_per_tile, kv_tile), 0)
            ).astype(jnp.float32)
            visible = lax.dot(lines, expand, preferred_element_type=jnp.float32) != 0
            key = logical + row
            key_rank = lax.shift_right_logical(key, shift)
            key_slot = key & (ratio - 1)
            visible &= (key_rank[None, :] != tail_rank[:, None]) | (
                key_slot[None, :] < tail_len[:, None]
            )
            slot = logical + lax.broadcasted_iota(jnp.int32, (kv_tile, head_dim), 0)
            slot_rank = lax.shift_right_logical(slot, shift)
            written = (slot_rank < usize) & (
                (slot_rank != last_rank) | ((slot & (ratio - 1)) < last_len)
            )
            vis_ref[...] = visible.astype(jnp.bfloat16).reshape(
                nsub, subgroups, kv_tile
            )
        key_values = list(
            split_kv(kv_ref, keep=None if token_packed else written)[:kv_heads]
        )
        ninf16 = jnp.asarray(-jnp.inf, jnp.bfloat16)
        code = table_ref[block * gathered_cap_tiles + tile]
        touched = code & 15
        for n in range(1, nsub + 1):

            @pl.when(touched == n)
            def _path(n=n):
                subs = (
                    list(range(nsub))
                    if n == nsub
                    else [
                        lax.shift_right_logical(code, 4 * (j + 1)) & 15
                        for j in range(n)
                    ]
                )
                vis = (
                    vis_ref[...] if n == nsub else jnp.stack([vis_ref[s] for s in subs])
                )
                vis = vis.reshape(n, 1, subgroups, kv_tile) != 0
                for head, (k, v) in enumerate(key_values):
                    rows_q = (
                        qs_ref[head].reshape(n * sub_rows, head_dim)
                        if n == nsub
                        else jnp.concatenate([qs_ref[head, s] for s in subs], axis=0)
                    )
                    with sc("qk"):
                        score = lax.dot(
                            rows_q,
                            k,
                            dimension_numbers=(([1], [1]), ([], [])),
                            preferred_element_type=jnp.float32,
                        )
                    s16 = score.reshape(n, q_heads_per_kv, subgroups, kv_tile).astype(
                        jnp.bfloat16
                    )
                    p16 = jnp.exp(
                        jnp.where(vis, s16, ninf16).reshape(n * sub_rows, kv_tile)
                    )
                    for j, s in enumerate(subs):
                        mass_ref[s, head, :] = mass_ref[s, head, :] + jnp.sum(
                            p16[j * sub_rows : (j + 1) * sub_rows].astype(jnp.float32),
                            axis=1,
                        )
                    with sc("pv"):
                        weighted = lax.dot(
                            p16,
                            v,
                            dimension_numbers=(([1], [0]), ([], [])),
                            preferred_element_type=jnp.float32,
                        )
                    for j, s in enumerate(subs):
                        accumulator_ref[s, head, :, :] = (
                            accumulator_ref[s, head, :, :]
                            + weighted[j * sub_rows : (j + 1) * sub_rows]
                        )

    def compute_tile(tile, kv_ref, line_ref):
        if subgroups:
            return compute_tile_sg(tile, kv_ref, line_ref)
        logical = tile * kv_tile
        mask_scope = sc("mask")
        mask_scope.__enter__()
        if line_matmul:
            # line_ref: [groups, width rows]. Expand groups to their 4 keys exactly.
            lines = line_ref[...].T[:query_block, :].astype(jnp.float32)
            expand = (
                lax.broadcasted_iota(jnp.int32, (groups_per_tile, kv_tile), 1) // ratio
                == lax.broadcasted_iota(jnp.int32, (groups_per_tile, kv_tile), 0)
            ).astype(jnp.float32)
            visible = lax.dot(lines, expand, preferred_element_type=jnp.float32) != 0
        else:
            # line_ref: [kv_tile keys, width rows]; the rows' mask over the tile's keys.
            visible = line_ref[...].T[:query_block, :] != 0
        visible &= logical + row[None, :] <= positions[:, None]
        written = logical + lax.broadcasted_iota(
            jnp.int32, (kv_tile, head_dim), 0
        ) < jnp.max(lengths_ref[:, 0])
        mask_scope.__exit__(None, None, None)
        decode_scope = sc("decode")
        decode_scope.__enter__()
        key_values = []
        # WALK-FOS lean tile (PSTEP-FOSNAN fix of T66a bench's NaN logits): the served
        # walk zeroes the values of
        # unwritten ranks (`written`, the vguard_lean select). Without it, a chunk whose
        # last length is not a multiple of
        # the ratio (T66a's probe: 3,199 rows ending at 35,199) reads its tail group's
        # never-written slots, which hold
        # whatever the FP8 pool's bytes are (the pool is torch.empty,
        # kv_cache_materializer.py); an E4M3 NaN code there
        # gives 0 x NaN = NaN in the P.V dot for every row of the query group while the
        # mass stays finite, so the fos=2
        # lse guard cannot see it. lean_tile therefore zeroes the packed words of
        # unwritten ranks (K and V; the keys there
        # are never visible), the same products as the served select on any pool.
        lean_keep = (
            written if (bf16_softmax and lean_tile and not token_packed) else None
        )
        for key, value in split_kv(kv_ref, keep=lean_keep)[:kv_heads]:
            if bf16_softmax:
                # WALK-FOS: lean_tile feeds the FP8 words to the MXU without the decode
                # (unwritten ranks zeroed above);
                # otherwise BF16 keys (qk16's exact operands) and BF16 values under the
                # served value guard.
                if not lean_tile:
                    key = key.astype(jnp.bfloat16)
                    value = value.astype(jnp.bfloat16)
                    if not lean:
                        key = jnp.where(
                            jnp.isfinite(key.astype(jnp.float32)) & written, key, 0
                        )
                    if vguard_lean or vguard_none:
                        value = value if vguard_none else jnp.where(written, value, 0)
                    else:
                        value = jnp.where(
                            jnp.isfinite(value.astype(jnp.float32)) & written, value, 0
                        )
                key_values.append((key, value))
                continue
            key = key.astype(
                jnp.bfloat16 if qk16 or dot16 else jnp.float32
            )  # FP8 E4M3 is exact in BF16
            value = value.astype(jnp.bfloat16 if dot16 else jnp.float32)
            if not lean:
                key = jnp.where(jnp.isfinite(key) & written, key, 0)
            if vguard_none:
                pass
            elif vguard_lean:
                value = jnp.where(written, value, 0)
            else:
                value = jnp.where(jnp.isfinite(value) & written, value, 0)
            key_values.append((key, value))
        decode_scope.__exit__(None, None, None)
        rows = query_block * q_heads_per_kv
        if not mask_view:
            with sc("mask_bcast"):
                row_visible = jnp.broadcast_to(
                    visible[None, :, :], (q_heads_per_kv, query_block, kv_tile)
                ).reshape(rows, kv_tile)
        for head, (key, value) in enumerate(key_values):
            m = max_ref[0, head, :]
            mass = mass_ref[0, head, :]
            acc = accumulator_ref[0, head, :, :]
            query = q[head].reshape(rows, head_dim)
            if row_strips and not bf16_softmax:
                # Bitwise variant: n row strips of whole q-heads, each over the full key
                # range (served per-row ops).
                strip = rows // row_strips
                for st in range(0, rows, strip):
                    sl = slice(st, st + strip)
                    score = lax.dot(
                        query[sl],
                        key,
                        dimension_numbers=(([1], [1]), ([], [])),
                        preferred_element_type=jnp.float32,
                    )
                    if mask_view:
                        score = jnp.where(
                            visible[None, :, :],
                            score.reshape(strip // query_block, query_block, kv_tile),
                            -jnp.inf,
                        ).reshape(strip, kv_tile)
                    else:
                        score = jnp.where(row_visible[sl], score, -jnp.inf)
                    ms = m[sl]
                    next_m = jnp.maximum(ms, jnp.max(score, axis=1))
                    finite_m = jnp.where(jnp.isneginf(next_m), 0.0, next_m)
                    prob = jnp.exp(score - finite_m[:, None])
                    alpha = jnp.where(jnp.isneginf(next_m), 1.0, jnp.exp(ms - next_m))
                    weighted = lax.dot(
                        prob,
                        value,
                        dimension_numbers=(([1], [0]), ([], [])),
                        preferred_element_type=jnp.float32,
                    )
                    max_ref[0, head, sl] = next_m
                    mass_ref[0, head, sl] = mass[sl] * alpha + jnp.sum(prob, axis=1)
                    accumulator_ref[0, head, sl, :] = (
                        acc[sl] * alpha[:, None] + weighted
                    )
                continue
            if remat_max and not bf16_softmax:
                # Bitwise variant (TPU): the max pass on BF16-operand scores, the served
                # FP32 QK recomputed after it.
                s_max = lax.dot(
                    query.astype(jnp.bfloat16),
                    key.astype(jnp.bfloat16),
                    dimension_numbers=(([1], [1]), ([], [])),
                    preferred_element_type=jnp.float32,
                )
                if mask_view:
                    s_max = jnp.where(
                        visible[None, :, :],
                        s_max.reshape(q_heads_per_kv, query_block, kv_tile),
                        -jnp.inf,
                    ).reshape(rows, kv_tile)
                else:
                    s_max = jnp.where(row_visible, s_max, -jnp.inf)
                pre_m = jnp.maximum(m, jnp.max(s_max, axis=1))
            with sc("qk"):
                score = lax.dot(
                    query,
                    key,
                    dimension_numbers=(([1], [1]), ([], [])),
                    preferred_element_type=jnp.float32,
                )
            if bf16_softmax:
                # WALK-FOS (port of MM's R-B / L-A, credited): masked scores in BF16;
                # online state in FP32.
                ninf16 = jnp.asarray(-jnp.inf, jnp.bfloat16)
                if mask_view:
                    s16 = jnp.where(
                        visible[None, :, :],
                        score.reshape(q_heads_per_kv, query_block, kv_tile).astype(
                            jnp.bfloat16
                        ),
                        ninf16,
                    ).reshape(rows, kv_tile)
                else:
                    s16 = jnp.where(row_visible, score.astype(jnp.bfloat16), ninf16)
                if fos == 2:
                    p16 = jnp.exp(
                        s16
                        # static offset 0: no row max (the caller guards overflow / lost
                        # mass)
                    )
                elif fos == 1:
                    off = jnp.where(
                        jnp.isneginf(m), 0.0, m
                    )  # lag-1: the carried max only
                    p16 = jnp.exp(s16 - off.astype(jnp.bfloat16)[:, None])
                else:
                    next_m = jnp.maximum(m, jnp.max(s16, axis=1).astype(jnp.float32))
                    finite_m = jnp.where(jnp.isneginf(next_m), 0.0, next_m)
                    p16 = jnp.exp(s16 - finite_m.astype(jnp.bfloat16)[:, None])
                    alpha = jnp.where(jnp.isneginf(next_m), 1.0, jnp.exp(m - next_m))
                weighted = lax.dot(
                    p16,
                    value,
                    dimension_numbers=(([1], [0]), ([], [])),
                    preferred_element_type=jnp.float32,
                )
                row_sum = jnp.sum(p16.astype(jnp.float32), axis=1)
                if fos == 2:
                    mass_ref[0, head, :] = mass + row_sum
                    accumulator_ref[0, head, :, :] = acc + weighted
                elif fos == 1:
                    next_m = jnp.maximum(m, jnp.max(s16, axis=1).astype(jnp.float32))
                    alpha = jnp.where(jnp.isneginf(next_m), 1.0, jnp.exp(off - next_m))
                    max_ref[0, head, :] = next_m
                    mass_ref[0, head, :] = (mass + row_sum) * alpha
                    accumulator_ref[0, head, :, :] = (acc + weighted) * alpha[:, None]
                else:
                    max_ref[0, head, :] = next_m
                    mass_ref[0, head, :] = mass * alpha + row_sum
                    accumulator_ref[0, head, :, :] = acc * alpha[:, None] + weighted
                continue
            with sc("softmax"):
                if mask_view:
                    score = jnp.where(
                        visible[None, :, :],
                        score.reshape(q_heads_per_kv, query_block, kv_tile),
                        -jnp.inf,
                    ).reshape(rows, kv_tile)
                else:
                    score = jnp.where(row_visible, score, -jnp.inf)
                next_m = (
                    pre_m
                    if (remat_max and not bf16_softmax)
                    else jnp.maximum(m, jnp.max(score, axis=1))
                )
                finite_m = jnp.where(jnp.isneginf(next_m), 0.0, next_m)
                prob = jnp.exp(score - finite_m[:, None])
                alpha = jnp.where(jnp.isneginf(next_m), 1.0, jnp.exp(m - next_m))
            with sc("pv"):
                weighted = lax.dot(
                    prob.astype(jnp.bfloat16) if dot16 else prob,
                    value,
                    dimension_numbers=(([1], [0]), ([], [])),
                    preferred_element_type=jnp.float32,
                )
                max_ref[0, head, :] = next_m
                mass_ref[0, head, :] = mass * alpha + jnp.sum(prob, axis=1)
                accumulator_ref[0, head, :, :] = acc * alpha[:, None] + weighted

    def stage_a_prep(tile, kv_ref, line_ref):
        # walk_pipe: compute_tile's mask and decode (same ops, same order).
        logical = tile * kv_tile
        if line_matmul:
            lines = line_ref[...].T[:query_block, :].astype(jnp.float32)
            expand = (
                lax.broadcasted_iota(jnp.int32, (groups_per_tile, kv_tile), 1) // ratio
                == lax.broadcasted_iota(jnp.int32, (groups_per_tile, kv_tile), 0)
            ).astype(jnp.float32)
            visible = lax.dot(lines, expand, preferred_element_type=jnp.float32) != 0
        else:
            visible = line_ref[...].T[:query_block, :] != 0
        visible &= logical + row[None, :] <= positions[:, None]
        written = logical + lax.broadcasted_iota(
            jnp.int32, (kv_tile, head_dim), 0
        ) < jnp.max(lengths_ref[:, 0])
        key_values = []
        for key, value in split_kv(kv_ref)[:kv_heads]:
            key = key.astype(jnp.bfloat16 if qk16 or dot16 else jnp.float32)
            value = value.astype(jnp.bfloat16 if dot16 else jnp.float32)
            if not lean:
                key = jnp.where(jnp.isfinite(key) & written, key, 0)
            if vguard_none:
                pass
            elif vguard_lean:
                value = jnp.where(written, value, 0)
            else:
                value = jnp.where(jnp.isfinite(value) & written, value, 0)
            key_values.append((key, value))
        rows = query_block * q_heads_per_kv
        row_visible = None
        if not mask_view:
            row_visible = jnp.broadcast_to(
                visible[None, :, :], (q_heads_per_kv, query_block, kv_tile)
            ).reshape(rows, kv_tile)
        return key_values, visible, row_visible

    def stage_a_head(prep, head):
        # walk_pipe: one KV head's masked QK scores (compute_tile's ops); returns
        # (score, value).
        key_values, visible, row_visible = prep
        key, value = key_values[head]
        rows = query_block * q_heads_per_kv
        query = q[head].reshape(rows, head_dim)
        score = lax.dot(
            query,
            key,
            dimension_numbers=(([1], [1]), ([], [])),
            preferred_element_type=jnp.float32,
        )
        if mask_view:
            score = jnp.where(
                visible[None, :, :],
                score.reshape(q_heads_per_kv, query_block, kv_tile),
                -jnp.inf,
            ).reshape(rows, kv_tile)
        else:
            score = jnp.where(row_visible, score, -jnp.inf)
        return score, value

    def stage_a(tile, kv_ref, line_ref):
        # walk_pipe: compute_tile up to the masked scores (same ops, same order);
        # returns [(score, value)] per KV head.
        prep = stage_a_prep(tile, kv_ref, line_ref)
        return [stage_a_head(prep, head) for head in range(kv_heads)]

    def stage_b(staged):
        for head, (score, value) in enumerate(staged):
            stage_b_head(head, score, value)

    def stage_b_head(head, score, value):
        # walk_pipe: the rest of compute_tile for one KV head (online softmax, PV,
        # state), same ops.
        m = max_ref[0, head, :]
        mass = mass_ref[0, head, :]
        acc = accumulator_ref[0, head, :, :]
        next_m = jnp.maximum(m, jnp.max(score, axis=1))
        finite_m = jnp.where(jnp.isneginf(next_m), 0.0, next_m)
        prob = jnp.exp(score - finite_m[:, None])
        alpha = jnp.where(jnp.isneginf(next_m), 1.0, jnp.exp(m - next_m))
        weighted = lax.dot(
            prob.astype(jnp.bfloat16) if dot16 else prob,
            value,
            dimension_numbers=(([1], [0]), ([], [])),
            preferred_element_type=jnp.float32,
        )
        max_ref[0, head, :] = next_m
        mass_ref[0, head, :] = mass * alpha + jnp.sum(prob, axis=1)
        accumulator_ref[0, head, :, :] = acc * alpha[:, None] + weighted

    if walk_pipe:
        s_slots, v_slots = (pipe_refs[0], pipe_refs[1]), (pipe_refs[2], pipe_refs[3])

        def put(slot, staged):
            for head, (score, value) in enumerate(staged):
                s_slots[slot][head] = score
                v_slots[slot][head] = value

        def take(slot):
            return [
                (s_slots[slot][head], v_slots[slot][head]) for head in range(kv_heads)
            ]

        @pl.when(count > 0)
        def pipe_start_first():
            start_tile(kv0_ref, line0_ref, sem0_ref)

        @pl.when(count > 1)
        def pipe_start_second():
            start_tile(kv1_ref, line1_ref, sem1_ref)

        @pl.when(count > 0)
        def pipe_stage_a_first():
            wait_tile(kv0_ref, sem0_ref, line0_ref)
            put(0, stage_a(0, kv0_ref, line0_ref))

        @pl.when(count > 2)
        def pipe_start_third():
            start_tile(kv0_ref, line0_ref, sem0_ref)

        def half(t, kv_ref, line_ref, sem_ref, a_slot, b_slot):
            # stage A of tile t + 1 (in kv_ref) and stage B of tile t (slot b_slot) in
            # one block; then refill kv_ref with
            # tile t + 3 (tiles start in order: start_tile_gathered counts them).
            # walk_pipe == 2: the two stages are
            # interleaved per KV head in program order (decode of t + 1, then per head:
            # QK of t + 1, softmax / PV of t).
            wait_tile(kv_ref, sem_ref, line_ref)
            if walk_pipe == 2:
                prep = stage_a_prep(t + 1, kv_ref, line_ref)
                for head in range(kv_heads):
                    score_next, value_next = stage_a_head(prep, head)
                    stage_b_head(head, s_slots[b_slot][head], v_slots[b_slot][head])
                    s_slots[a_slot][head] = score_next
                    v_slots[a_slot][head] = value_next
            else:
                staged = stage_a(t + 1, kv_ref, line_ref)
                stage_b(take(b_slot))
                put(a_slot, staged)

            @pl.when(t + 3 < count)
            def pipe_refill():
                start_tile(kv_ref, line_ref, sem_ref)

        def pipe_pair(pair, _):
            t = pair * 2
            half(t, kv1_ref, line1_ref, sem1_ref, 1, 0)
            half(t + 1, kv0_ref, line0_ref, sem0_ref, 0, 1)
            return None

        halves = jnp.maximum(count - 1, 0)
        lax.fori_loop(0, halves // 2, pipe_pair, None)

        @pl.when((count >= 2) & (halves % 2 == 1))
        def pipe_last_half():
            half(halves - 1, kv1_ref, line1_ref, sem1_ref, 1, 0)

        @pl.when((count > 0) & ((count - 1) % 2 == 0))
        def pipe_last_even():
            stage_b(take(0))

        @pl.when((count > 0) & ((count - 1) % 2 == 1))
        def pipe_last_odd():
            stage_b(take(1))

    if walk_ring:
        nblocks = pl.num_programs(0)
        walk_ring_loop(
            ring_state,
            block=block,
            nblocks=nblocks,
            count=count,
            next_count=tiles_ref[jnp.minimum(block + 1, nblocks - 1)],
            issue=ring_issue,
            wait=lambda slot: wait_tile(
                ring_kv.at[slot], ring_sems.at[slot], ring_lines.at[slot]
            ),
            compute=lambda tile, slot: compute_tile(
                tile, ring_kv.at[slot], ring_lines.at[slot]
            ),
            **ring_ops,
        )
    elif not walk_pipe:

        @pl.when(count > 0)
        def prefetch_first():
            start_tile(kv0_ref, line0_ref, sem0_ref)

        @pl.when(count > 1)
        def prefetch_second():
            start_tile(kv1_ref, line1_ref, sem1_ref)

        def pair_step(pair, _):
            tile = pair * 2
            wait_tile(kv0_ref, sem0_ref, line0_ref)
            compute_tile(tile, kv0_ref, line0_ref)

            @pl.when(tile + 2 < count)
            def prefetch_next_even():
                start_tile(kv0_ref, line0_ref, sem0_ref)

            wait_tile(kv1_ref, sem1_ref, line1_ref)
            compute_tile(tile + 1, kv1_ref, line1_ref)

            @pl.when(tile + 3 < count)
            def prefetch_next_odd():
                start_tile(kv1_ref, line1_ref, sem1_ref)

            return None

        lax.fori_loop(0, count // 2, pair_step, None)

        @pl.when(count % 2 != 0)
        def consume_odd():
            wait_tile(kv0_ref, sem0_ref, line0_ref)
            compute_tile(count - 1, kv0_ref, line0_ref)

    if subgroups:
        heads = [[] for _ in range(kv_heads)]
        for s in range(nsub):
            for head in range(kv_heads):
                mass = mass_ref[s, head, :]
                scale = (v_scale / jnp.where(mass == 0, 1, mass))[:, None]
                val = accumulator_ref[s, head, :, :] * scale
                if flat_out:
                    val = val.astype(output_ref.dtype)
                    for i in range(q_heads_per_kv):
                        h = head * q_heads_per_kv + i
                        output_ref[
                            s * subgroups : (s + 1) * subgroups,
                            h * head_dim : (h + 1) * head_dim,
                        ] = val[i * subgroups : (i + 1) * subgroups, :]
                else:
                    heads[head].append(
                        val.reshape(q_heads_per_kv, subgroups, head_dim).transpose(
                            1, 0, 2
                        )
                    )
                if lse_ref is not None:
                    lse_ref[s, head, :] = jnp.where(
                        mass == 0,
                        -jnp.inf,
                        max_ref[s, head, :] + jnp.log(jnp.where(mass == 0, 1.0, mass)),
                    )
        if not flat_out:
            output_ref[...] = jnp.concatenate(
                [jnp.concatenate(h, axis=0) for h in heads], axis=1
            ).astype(output_ref.dtype)
        return
    if flat_out:
        # q38 PSTEP-QCHAIN E4: the [rows, query heads * D] block o_proj reads; query
        # head h = head * q_heads_per_kv + i is
        # state rows [i * query_block, (i + 1) * query_block) of its KV head (the same
        # values as the 3-D store below).
        for head in range(kv_heads):
            mass = mass_ref[0, head, :]
            acc = accumulator_ref[0, head, :, :]
            val = (acc * (v_scale / jnp.where(mass == 0, 1, mass))[:, None]).astype(
                output_ref.dtype
            )
            for i in range(q_heads_per_kv):
                h = head * q_heads_per_kv + i
                output_ref[:, h * head_dim : (h + 1) * head_dim] = val[
                    i * query_block : (i + 1) * query_block, :
                ]
    else:
        heads = []
        for head in range(kv_heads):
            mass = mass_ref[0, head, :]
            acc = accumulator_ref[0, head, :, :]
            heads.append(
                (acc * (v_scale / jnp.where(mass == 0, 1, mass))[:, None])
                .reshape(q_heads_per_kv, query_block, head_dim)
                .transpose(1, 0, 2)
            )
        output_ref[...] = jnp.concatenate(heads, axis=1).astype(output_ref.dtype)
    if lse_ref is not None:
        # [1, kv_heads, q_heads_per_kv * query_block] in the state's own layout (row =
        # q-head * query_block + row): Mosaic
        # cannot reshape a 1-D state row to [q_heads_per_kv, query_block] (CEN2 bench:
        # 'unsupported shape cast');
        # the wrapper moves it to [rows, query heads] (lse_rows).
        for head in range(kv_heads):
            mass = mass_ref[0, head, :]
            lse_ref[0, head, :] = jnp.where(
                mass == 0,
                -jnp.inf,
                max_ref[0, head, :] + jnp.log(jnp.where(mass == 0, 1.0, mass)),
            )


def _walk_kernel_per_group(
    tiles_ref,
    usize_ref,
    debruijn_ref,
    query_ref,
    bits_ref,
    lengths_ref,
    ubits_hbm_ref,
    physw_hbm_ref,
    cache_ref,
    output_ref,
    ubits_ref,
    list_sem,
    physw_ref,
    physw_sem,
    *scratch,
    **options,
):
    """``_walk_kernel`` (fast walk) with one page row per query group.

    A packed step holds several requests, so the per-word pool bases differ
    between query groups: they come from HBM, one ``words_padded`` row per
    group, staged into SMEM at block start instead of one scalar-prefetched
    table for the whole grid.
    """
    _walk_kernel(
        tiles_ref,
        usize_ref,
        None,
        debruijn_ref,
        physw_ref,
        query_ref,
        bits_ref,
        lengths_ref,
        ubits_hbm_ref,
        cache_ref,
        output_ref,
        ubits_ref,
        list_sem,
        *scratch,
        physw_hbm_ref=physw_hbm_ref,
        physw_sem=physw_sem,
        **options,
    )


def _walk_kernel_gathered(
    tiles_ref,
    usize_ref,
    table_ref,
    debruijn_ref,
    physw_ref,
    query_ref,
    bits_ref,
    lengths_ref,
    ubits_hbm_ref,
    cache_ref,
    gathered_kv_ref,
    gathered_lines_ref,
    output_ref,
    *scratch,
    **options,
):
    """``_walk_kernel`` reading pre-gathered union tiles
    (``union_walk_kernel(gathered=...)``)."""
    if options.pop(
        "emit_lse", False
    ):  # WALK-FOS: the second output (per-row, per-head lse) precedes the scratch refs
        options = dict(options, lse_ref=scratch[0])
        scratch = scratch[1:]
    if options.get("subgroups"):
        scratch, options = scratch[:-2], dict(options, cw_refs=scratch[-2:])
    if options.get(
        "walk_pipe"
    ):  # the last 4 scratch buffers: pipelined scores / values, slots 0 and 1
        scratch, options = scratch[:-4], dict(options, pipe_refs=scratch[-4:])
    if options.get(
        "walk_ring"
        # R4XB: line ring, KV ring, ring semaphores, ring state in place of the double
        # buffers
    ):
        line_ring, kv_ring, ring_sems, ring_state = scratch[4:8]
        scratch = (
            *scratch[:4],
            line_ring,
            line_ring,
            kv_ring,
            kv_ring,
            ring_sems,
            ring_sems,
            *scratch[8:],
        )
        options = dict(options, ring_refs=(kv_ring, line_ring, ring_sems, ring_state))
    _walk_kernel(
        tiles_ref,
        usize_ref,
        table_ref,
        debruijn_ref,
        physw_ref,
        query_ref,
        bits_ref,
        lengths_ref,
        ubits_hbm_ref,
        cache_ref,
        output_ref,
        *scratch,
        gathered_refs=(gathered_kv_ref, gathered_lines_ref),
        **options,
    )


def _walk_kernel_listed(
    tiles_ref,
    usize_ref,
    table_ref,
    debruijn_ref,
    physw_ref,
    query_ref,
    bits_ref,
    lengths_ref,
    ubits_hbm_ref,
    cache_ref,
    ids_hbm_ref,
    output_ref,
    *scratch,
    **options,
):
    """``_walk_kernel`` issuing from a precomputed union id list
    (``union_walk_kernel(listed=...)``)."""
    *scratch, ids_ref, ids_sem = scratch
    _walk_kernel(
        tiles_ref,
        usize_ref,
        table_ref,
        debruijn_ref,
        physw_ref,
        query_ref,
        bits_ref,
        lengths_ref,
        ubits_hbm_ref,
        cache_ref,
        output_ref,
        *scratch,
        listed_refs=(ids_hbm_ref, ids_ref, ids_sem),
        **options,
    )


def _walk_kernel_listed_lines(
    tiles_ref,
    usize_ref,
    table_ref,
    debruijn_ref,
    physw_ref,
    query_ref,
    bits_ref,
    lengths_ref,
    ubits_hbm_ref,
    cache_ref,
    ids_hbm_ref,
    lines_hbm_ref,
    output_ref,
    *scratch,
    **options,
):
    """``_walk_kernel_listed`` with each tile's mask lines read as one copy
    (``listed_lines``)."""
    *scratch, ids_ref, ids_sem = scratch
    _walk_kernel(
        tiles_ref,
        usize_ref,
        table_ref,
        debruijn_ref,
        physw_ref,
        query_ref,
        bits_ref,
        lengths_ref,
        ubits_hbm_ref,
        cache_ref,
        output_ref,
        *scratch,
        listed_refs=(ids_hbm_ref, ids_ref, ids_sem),
        listed_lines_ref=lines_hbm_ref,
        **options,
    )


def _walk_kernel_run_tables(
    tiles_ref,
    usize_ref,
    table_ref,
    debruijn_ref,
    physw_ref,
    query_ref,
    bits_ref,
    lengths_ref,
    ubits_hbm_ref,
    cache_ref,
    counts_hbm_ref,
    entries_hbm_ref,
    lines_hbm_ref,
    output_ref,
    *scratch,
    **options,
):
    """``_walk_kernel`` issuing each tile from run tables
    (``union_walk_kernel(run_tables=...)``)."""
    *scratch, counts_ref, entries_ref, runs_sem = scratch
    _walk_kernel(
        tiles_ref,
        usize_ref,
        table_ref,
        debruijn_ref,
        physw_ref,
        query_ref,
        bits_ref,
        lengths_ref,
        ubits_hbm_ref,
        cache_ref,
        output_ref,
        *scratch,
        runs_refs=(counts_hbm_ref, entries_hbm_ref, counts_ref, entries_ref, runs_sem),
        listed_lines_ref=lines_hbm_ref,
        **options,
    )


def _walk_kernel_per_group_listed(
    tiles_ref,
    usize_ref,
    debruijn_ref,
    query_ref,
    bits_ref,
    lengths_ref,
    ubits_hbm_ref,
    physw_hbm_ref,
    cache_ref,
    ids_hbm_ref,
    output_ref,
    ubits_ref,
    list_sem,
    physw_ref,
    physw_sem,
    *scratch,
    **options,
):
    """``_walk_kernel_per_group`` issuing from a precomputed union id list."""
    *scratch, ids_ref, ids_sem = scratch
    _walk_kernel(
        tiles_ref,
        usize_ref,
        None,
        debruijn_ref,
        physw_ref,
        query_ref,
        bits_ref,
        lengths_ref,
        ubits_hbm_ref,
        cache_ref,
        output_ref,
        ubits_ref,
        list_sem,
        *scratch,
        physw_hbm_ref=physw_hbm_ref,
        physw_sem=physw_sem,
        listed_refs=(ids_hbm_ref, ids_ref, ids_sem),
        **options,
    )


def union_gather_list_reference(
    ubits, usize, page_rows, *, ratio, page_size, union_cap, kv_tile
):
    """XLA reference of the SparseCore list step (tests and microbench staging; slow
    XLA ops).

    Per query group, its union's groups in rank order (ascending group id, as
    the walk visits them), padded to whole KV tiles: ``rows`` int32[ngroups,
    cap_ranks], each rank's first pool token row; ``ids`` int32[ngroups,
    cap_ranks], its group id or -1. Padding ranks take word 0's first row, as
    the walk's padding copies do. ``page_rows``: one page row for every group,
    or one per query group.
    """
    ngroups, words = ubits.shape
    groups_per_tile = kv_tile // ratio
    cap_ranks = _cdiv(union_cap * ratio, kv_tile) * groups_per_tile
    physw = _word_bases(
        page_rows, words=words, page_size=page_size, word_tokens=32 * ratio
    )
    return _list_from_bases(ubits, usize, physw, ratio=ratio, cap_ranks=cap_ranks)


def _list_from_bases(ubits, usize, physw, *, ratio, cap_ranks):
    """``union_gather_list_reference`` on given per-word pool bases ``physw``
    ([words] or [ngroups, words])."""
    ngroups, words = ubits.shape
    physw = jnp.broadcast_to(physw, (ngroups, words))
    unsigned = lax.bitcast_convert_type(ubits.astype(jnp.int32), jnp.uint32)
    set_bits = (
        lax.shift_right_logical(
            unsigned[..., None], jnp.arange(32, dtype=jnp.uint32)[None, None, :]
        )
        & 1
    )
    ids = jax.vmap(lambda f: jnp.nonzero(f, size=cap_ranks, fill_value=-1)[0])(
        set_bits.reshape(ngroups, words * 32)
    ).astype(jnp.int32)
    live = (ids >= 0) & (
        jnp.arange(cap_ranks, dtype=jnp.int32)[None, :] < usize[:, None]
    )
    safe = jnp.where(live, ids, 0)
    rows = jnp.where(
        live,
        jnp.take_along_axis(physw, safe // 32, axis=1) + (safe % 32) * ratio,
        physw[:, :1],
    )
    return rows.astype(jnp.int32), jnp.where(live, ids, -1)


def union_gather_reference(pool, bits, rows, ids, *, ratio, line_matmul):
    """XLA reference of the SparseCore gather step: ``(gathered KV, gathered lines)``.

    Gathered KV: each rank's ``ratio`` pool tokens, flat [ngroups * cap_ranks *
    ratio, head_axis, packing, dim]. Lines: each rank's per-row selection bits
    from the plan's bitset (0 for padding), one line per rank (``line_matmul``)
    or per token, flat [rows, width] int32: the walk's mask lines.
    """
    pages, page_size, head_axis, packing, dim = pool.shape
    flat = pool.reshape(pages * page_size, head_axis, packing, dim)
    tokens = (rows[..., None] + jnp.arange(ratio, dtype=jnp.int32)).reshape(-1)
    gathered_kv = flat[tokens]
    return gathered_kv, union_lines_reference(
        bits, ids, ratio=ratio, line_matmul=line_matmul
    )


def union_lines_reference(bits, ids, *, ratio, line_matmul):
    """XLA reference of the SparseCore lines-only step: each rank's mask line, flat
    [rows, width] int32.

    Bits ``(bits[g, id // 32, lane] >> id % 32) & 1`` of the plan's per-row bitset,
    0 for padding (id -1), one line
    per rank (``line_matmul``) or per token: the walk's lines, and
    ``union_gather_reference``'s.
    """
    live = ids >= 0
    safe = jnp.where(live, ids, 0)
    word_rows = jnp.take_along_axis(bits, (safe // 32)[..., None], axis=1)
    lines = jnp.where(
        live[..., None],
        lax.shift_right_logical(word_rows, (safe % 32)[..., None]) & 1,
        0,
    )
    if not line_matmul:
        lines = jnp.repeat(lines, ratio, axis=1)
    return lines.reshape(-1, bits.shape[-1]).astype(jnp.int32)


def union_run_tables_xla(rows, ids, *, ratio, kv_tile, max_run=8):
    """Traceable (XLA) run tables, bit for bit ``union_run_tables_reference``; the
    SparseCore builder's spec.

    Per tile, vector-wide: a rank joins the previous one when both are live and
    pool-contiguous (or both padding);
    run starts and run ends come from cumulative max / min scans; each rank's offset
    ``o`` in its run of length
    ``L`` places the pieces: size ``max_run`` at ``o % max_run == 0`` below
    ``max_run * (L // max_run)``, then the
    remainder ``rem = L % max_run`` in descending powers of two, the piece of size
    ``s`` (a bit of ``rem``) at offset
    ``rem & ~(2s - 1)`` past the full pieces. Each size's piece starts are compacted
    in rank order behind the larger
    sizes' (a cumulative count per size), entry = (pool group << 9) | slot.
    """
    if max_run & (max_run - 1) or not 1 <= max_run <= 32:
        raise ValueError("max_run must be a power of two from 1 to 32")
    ngroups, cap_ranks = rows.shape
    gpt = kv_tile // ratio
    if cap_ranks % gpt or gpt > 512:
        raise ValueError("the list must hold whole tiles of at most 512 groups")
    tiles = cap_ranks // gpt
    sizes = [1 << k for k in reversed(range(max_run.bit_length()))]
    rows_t = rows.astype(jnp.int32).reshape(ngroups, tiles, gpt)
    live = (ids >= 0).reshape(ngroups, tiles, gpt)
    j = jnp.arange(gpt, dtype=jnp.int32)
    contiguous = rows_t[..., 1:] == rows_t[..., :-1] + ratio
    join = jnp.concatenate(
        [
            jnp.zeros_like(live[..., :1]),
            (live[..., 1:] == live[..., :-1]) & (~live[..., 1:] | contiguous),
        ],
        axis=-1,
    )
    start = ~join
    run_start = lax.cummax(jnp.where(start, j, -1), axis=2)
    after = jnp.concatenate(
        [jnp.where(start[..., 1:], j[1:], gpt), jnp.full_like(rows_t[..., :1], gpt)],
        axis=-1,
    )
    run_end = lax.cummin(after, axis=2, reverse=True)
    length = run_end - run_start
    offset = j - run_start
    full = (length // max_run) * max_run
    rem, past = length - full, offset - full
    piece = [(offset < full) & (offset % max_run == 0)]
    for size in sizes[1:]:
        piece.append(((rem & size) != 0) & (past == (rem & ~((size << 1) - 1))))
    entry = (lax.shift_right_logical(rows_t, int(np.log2(ratio))) << 9) | j
    counts = jnp.stack([jnp.sum(p, axis=-1, dtype=jnp.int32) for p in piece], axis=-1)
    before = jnp.cumsum(counts, axis=-1) - counts
    slot = jnp.full(rows_t.shape, gpt, jnp.int32)
    for c, p in enumerate(piece):
        slot = jnp.where(
            p,
            before[..., c : c + 1] + jnp.cumsum(p, axis=-1, dtype=jnp.int32) - 1,
            slot,
        )
    flat_slot = (
        jnp.arange(ngroups * tiles, dtype=jnp.int32)[:, None] * (gpt + 1)
        + slot.reshape(ngroups * tiles, gpt)
    ).reshape(-1)
    entries = (
        jnp.zeros((ngroups * tiles * (gpt + 1),), jnp.int32)
        .at[flat_slot]
        .set(entry.reshape(-1))
    )
    entries = entries.reshape(ngroups * tiles, gpt + 1)[:, :gpt].reshape(
        ngroups, cap_ranks
    )
    return counts, entries


def union_run_tables_reference(rows, ids, *, ratio, kv_tile, max_run=8):
    """Host (numpy) reference of the SparseCore run-table step: ``(counts,
    entries)`` for ``run_tables=``.

    ``rows``/``ids``: ``union_gather_list_reference``'s. Per query group and KV
    tile: maximal runs of consecutive
    ranks whose pool rows are consecutive (union groups that are one contiguous
    stretch of the pool), cut into
    power-of-two pieces of at most ``max_run`` groups, largest first. Padding ranks
    (id -1) form their own runs,
    each piece sourced from word 0's first rows (the rows the walk's padding copies
    read; their lines are 0).
    ``counts`` int32[ngroups, cap_tiles, log2(max_run) + 1]: pieces per size, sizes
    descending. ``entries``
    int32[ngroups, cap_tiles * groups_per_tile]: per tile, each size's pieces in
    rank order, sizes descending,
    entry = (pool group << 9) | first tile slot.
    """
    rows, ids = np.asarray(rows), np.asarray(ids)
    if max_run & (max_run - 1) or not 1 <= max_run <= 32:
        raise ValueError("max_run must be a power of two from 1 to 32")
    ngroups, cap_ranks = rows.shape
    gpt = kv_tile // ratio
    if cap_ranks % gpt or gpt > 512:
        raise ValueError("the list must hold whole tiles of at most 512 groups")
    if int(rows.max(initial=0)) // ratio >= 1 << 22:
        raise ValueError("pool group index past 22 bits")
    sizes = [1 << k for k in reversed(range(max_run.bit_length()))]
    tiles = cap_ranks // gpt
    counts = np.zeros((ngroups, tiles, len(sizes)), np.int32)
    entries = np.zeros((ngroups, cap_ranks), np.int32)
    for g in range(ngroups):
        for t in range(tiles):
            r0 = t * gpt
            rr, ii = rows[g, r0 : r0 + gpt], ids[g, r0 : r0 + gpt]
            pieces = {s: [] for s in sizes}
            j = 0
            while j < gpt:
                live = bool(ii[j] >= 0)
                n = 1
                while (
                    j + n < gpt
                    and bool(ii[j + n] >= 0) == live
                    and (not live or rr[j + n] == rr[j] + n * ratio)
                ):
                    n += 1
                k = 0
                for s in sizes:
                    while n - k >= s:
                        src = int(rr[j]) + (k * ratio if live else 0)
                        pieces[s].append(((src // ratio) << 9) | (j + k))
                        k += s
                j += n
            at = 0
            for c, s in enumerate(sizes):
                counts[g, t, c] = len(pieces[s])
                entries[g, r0 + at : r0 + at + len(pieces[s])] = pieces[s]
                at += len(pieces[s])
    return counts, entries


def _word_bases(page_rows, *, words, page_size, word_tokens):
    """int32[..., words]: pool row of each 32-group word's first token, per page row."""
    word_start = jnp.arange(words, dtype=jnp.int32) * word_tokens
    pages_per_row = page_rows.shape[-1]
    return (
        page_rows.astype(jnp.int32)[
            ..., jnp.minimum(word_start // page_size, pages_per_row - 1)
        ]
        * page_size
        + word_start % page_size
    )


def union_walk_kernel(
    query,
    bits,
    ubits,
    usize,
    vlengths,
    pool,
    page_table_row,
    *,
    group,
    union_cap,
    kv_tile,
    ratio=4,
    k_scale=1.0,
    v_scale=1.0,
    lean=False,
    scan_list=False,
    line_matmul=False,
    fast_walk=False,
    scopes=0,
    walk_runs=0,
    qk16=False,
    gathered=None,
    listed=None,
    listed_lines=None,
    run_tables=None,
    group_offset=0,
    lean_gathered=False,
    mask_view=False,
    vguard_lean=False,
    walk_pipe=False,
    dot16=False,
    vguard_none=False,
    bf16_softmax=False,
    fos=0,
    lean_tile=False,
    row_strips=0,
    remat_max=False,
    emit_lse=False,
    inplace_out=None,
    flat_out=False,
    walk_ring=0,
    subgroups=0,
    subgroup_touch=None,
    token_packed=False,
):
    """The walking kernel alone, on a precomputed ``union_bits_plan`` (ungated bf16
    output).

    ``inplace_out`` (q38 PSTEP-QCHAIN E4; the in-place lean gathered walk only):
    ``(total_groups, out, lse)``. The call
    writes its groups' rows ``[group_offset, group_offset + ngroups)`` of a
    ``total_groups``-group output (and lse), in
    place into ``out`` / ``lse`` when they are given (aliased: the rows of other
    calls are kept) or into a fresh buffer
    whose other rows stay unwritten; the per-row values are the kernel's own, so the
    chunk outputs need no
    concatenation. ``flat_out`` (E4, with ``inplace_out``): the output is ``[rows,
    query heads * D]`` (o_proj's layout).

    ``walk_ring`` (q38 PSTEP-WALKRING R4XB; 0 = off, 3 or 4 slots; gathered walk
    without walk_pipe): the tile ring
    continued across grid blocks (see ``walk_ring_prologue``); same tiles, order and
    compute: bitwise the double-buffered
    walk. The kernel name gains ``_ring<R>``.

    ``bf16_softmax`` / ``fos`` / ``lean_tile`` (q38 PSTEP-QSA WALK-FOS; gathered
    walk only; default off; NOT bitwise): the
    port of MM's R-B / L-A / L-B softmax and tile restructure (see
    ``_walk_kernel``). The kernel name gains ``_rb`` /
    ``_fos1`` / ``_fos2`` / ``_lt``.

    ``walk_pipe`` (q38 UNION-BUILD; gathered walk only; see ``_walk_kernel``): the
    software-pipelined tile loop (stage A of
    tile t + 1 beside stage B of tile t), the served per-tile math unchanged; 16 MiB
    more VMEM scratch at G64 / KV1024.
    The kernel name gains ``_pipe``.

    ``mask_view`` / ``vguard_lean`` (q38 QA-1; gathered walk only; see
    ``_walk_kernel``): bitwise on a finite pool.
    The kernel name gains ``_mv`` / ``_vg``.

    ``lean_gathered`` (an in-place gathered walk only, ``bits=None``): ``ubits`` and
    ``page_table_row`` may be None.
    The gathered walk reads neither (C: ``start_tile_gathered`` takes its masks from
    the gathered lines; the union words
    and the per-word pool bases feed only the walk-issue paths), so no union-word
    slab is padded or staged per group
    and no per-word pool bases are built; the group count comes from ``usize``.
    Bitwise the in-place gathered walk.

    ``group_offset`` (static; gathered only): ``query`` and ``vlengths`` are a
    larger plan's whole rows, and this call
    walks its groups ``[group_offset, group_offset + ngroups)`` (``ngroups`` =
    ``ubits.shape[0]``): the blocks are
    read in place instead of from sliced copies. ``bits`` may be None with
    ``gathered``: the gathered walk takes its
    masks from the gathered lines and never reads the bitset (C:
    ``start_tile_gathered``), so no per-group bitset
    block is staged. With either, the output holds this call's rows only.

    ``gathered`` (SparseCore union gather, step 1): ``(gathered KV, gathered
    lines)`` from ``union_gather_reference`` (or the SparseCore kernels, same
    layout). The kernel then reads each tile as two contiguous copies instead of
    walking the union; ``page_table_row`` only fed the gather. Bitwise the walk.
    ``listed`` (SparseCore list only): int32[ngroups, cap_ranks] union group ids
    in rank order, -1 padding (``union_gather_list_reference``'s ``ids``, or
    ``union_sc_list``). The kernel issues the walk's per-group copies and lines
    from the list (no bit scan, no word advance), with no extra HBM traffic.
    Bitwise the walk.

    ``page_table_row``: int32[pages_per_seq], one request's page row for every
    query group; or int32[T // group, pages_per_seq], each query group's own
    page row (a packed multi-request step whose requests start on group
    boundaries; needs ``fast_walk``).
    ``walk_runs`` (needs ``fast_walk``; 0 = off): one DMA per run of up to
    this many consecutive union groups of one bitset word (a power of two,
    2-16) instead of one per group; the same tiles and lines.
    ``qk16`` (needs ``fast_walk``): QK as one BF16 MXU pass (see ``_walk_kernel``);
    only for a power-of-two score scale ``head_dim ** -0.5 * k_scale``, where the
    pre-scaled BF16 queries stay BF16 values (magnitudes below 2**-126 after
    scaling excepted, where FP32 itself turns subnormal).
    """
    if qk16 and (
        not fast_walk or math.frexp(query.shape[-1] ** -0.5 * k_scale)[0] != 0.5
    ):
        raise ValueError(
            "qk16 needs the fast walk and a power-of-two score scale (exactness)"
        )
    if walk_runs and (
        not fast_walk or walk_runs & (walk_runs - 1) or not 2 <= walk_runs <= 16
    ):
        raise ValueError(
            "walk_runs needs the fast walk and a power of two from 2 to 16"
        )
    if gathered is not None and (walk_runs or scan_list or not fast_walk):
        raise ValueError(
            "gathered tiles replace the fast walk (no walk_runs, no scan_list)"
        )
    if listed is not None and (
        walk_runs or scan_list or not fast_walk or gathered is not None
    ):
        raise ValueError(
            "a listed walk replaces the fast walk's bit scan (no walk_runs, scan_list "
            "or gathered)"
        )
    if run_tables is not None and page_table_row.ndim == 2:
        page_table_row = page_table_row[
            0
        ]  # unused by the kernel: the run tables carry absolute pool rows
    if listed_lines is not None and (
        (listed is None and run_tables is None) or page_table_row.ndim == 2
    ):
        raise ValueError(
            "listed_lines needs a listed walk or run tables on one page row"
        )
    if run_tables is not None and (
        listed_lines is None
        or listed is not None
        or gathered is not None
        or walk_runs
        or scan_list
        or not fast_walk
    ):
        raise ValueError(
            "run tables need listed_lines and replace the listed walk, the gather and "
            "walk_runs"
        )
    if lean_gathered and (gathered is None or bits is not None):
        raise ValueError(
            "lean_gathered needs the in-place gathered walk (gathered tiles, bits=None)"
        )
    if (mask_view or vguard_lean) and gathered is None:
        raise ValueError(
            "mask_view / vguard_lean (QA-1) apply to the gathered walk only"
        )
    if walk_pipe and gathered is None:
        raise ValueError(
            "walk_pipe (the pipelined tile loop) applies to the gathered walk only"
        )
    if vguard_none and gathered is None:
        raise ValueError("vguard_none applies to the gathered walk only")
    if dot16 and (
        gathered is None or math.frexp(query.shape[-1] ** -0.5 * k_scale)[0] != 0.5
    ):
        raise ValueError(
            "dot16 applies to the gathered walk with a power-of-two score scale "
            "(exactness)"
        )
    if bf16_softmax and (
        gathered is None
        or walk_pipe
        or math.frexp(query.shape[-1] ** -0.5 * k_scale)[0] != 0.5
    ):
        raise ValueError(
            "bf16_softmax (WALK-FOS) needs the gathered walk, no walk_pipe and a "
            "power-of-two score scale"
        )
    if fos not in (0, 1, 2) or ((fos or lean_tile) and not bf16_softmax):
        raise ValueError("fos must be 0, 1 or 2, and fos / lean_tile need bf16_softmax")
    if (row_strips or remat_max or emit_lse) and (gathered is None or walk_pipe):
        raise ValueError(
            "row_strips / remat_max / emit_lse need the gathered walk without walk_pipe"
        )
    if row_strips and (
        row_strips < 0
        or (query.shape[1] // (2 if query.shape[1] == 24 else 1)) % row_strips
        or bf16_softmax
        or remat_max
    ):
        raise ValueError(
            "row_strips must divide the query heads per KV head (whole q-heads per "
            "strip), "
            "without bf16_softmax or remat_max"
        )
    if remat_max and bf16_softmax:
        raise ValueError("remat_max applies to the served (FP32) softmax only")
    if walk_pipe not in (False, True, 0, 1, 2):
        raise ValueError(
            "walk_pipe: 0 (off), 1 (stage A beside stage B) or 2 (interleaved per KV "
            "head)"
        )
    walk_pipe = int(walk_pipe)
    if walk_ring not in (0, 3, 4) or (walk_ring and (gathered is None or walk_pipe)):
        raise ValueError(
            "walk_ring (R4XB) must be 0, 3 or 4, and 3 / 4 need the gathered walk "
            "without walk_pipe"
        )
    if (group_offset or bits is None) and gathered is None:
        raise ValueError("group_offset and bits=None need the gathered walk")
    if subgroups and (
        not lean_gathered
        or not bf16_softmax
        or fos != 2
        or not lean_tile
        or not line_matmul
        or walk_pipe
        or row_strips
        or remat_max
        or group % subgroups
        or group // subgroups not in (2, 4)
        or subgroups % 16
        or subgroup_touch is None
        or tuple(subgroup_touch.shape)
        != (usize.shape[0], _cdiv(union_cap * ratio, kv_tile))
    ):
        raise ValueError(
            "subgroups (PREFQSA2 class walk) needs the in-place lean gathered walk "
            "with bf16_softmax, fos=2, lean_tile and line_matmul (no walk_pipe / "
            "row_strips / remat_max), S a multiple of 16 splitting the group into 2 "
            "or 4, and touch codes [ngroups, cap_tiles]"
        )
    if token_packed and (gathered is None or walk_pipe):
        raise ValueError(
            "token_packed (PREFQSA2) needs the gathered walk without walk_pipe"
        )
    in_place = bool(group_offset) or bits is None
    tokens, query_heads, head_dim = query.shape
    pages, page_size, head_axis, packing, cache_dim = pool.shape
    kv_heads = 2 if query_heads == 24 else 1
    # never read by the gathered walk (see the docstring): no union words, no page row
    if lean_gathered:
        ngroups, words = usize.shape[0], _LIST_ALIGN
        page_table_row = jnp.zeros((1,), jnp.int32)
    else:
        ngroups, words = ubits.shape
    if in_place and (
        (group_offset + ngroups) * group > tokens or vlengths.shape[0] != tokens
    ):
        raise ValueError(
            "group_offset: query and vlengths must hold the walked groups' rows"
        )
    if bits is None:
        bits = jnp.zeros(
            (1, 8, 128), jnp.int32
        )  # never read by the gathered walk (see the docstring)
    words_padded = _cdiv(words, _LIST_ALIGN) * _LIST_ALIGN
    cap_tiles = _cdiv(union_cap * ratio, kv_tile)
    tiles = jnp.minimum(_cdiv(usize * ratio, kv_tile), cap_tiles).astype(jnp.int32)
    q_heads_per_kv = query_heads // kv_heads
    state_shape = (1, kv_heads, group * q_heads_per_kv)
    lse_split = group // subgroups if subgroups else 1
    lse_width = group * q_heads_per_kv // lse_split
    if subgroups:
        state_shape = (lse_split, kv_heads, lse_width)
    width = bits.shape[2]
    if in_place and bits.shape[0] != 1:
        raise ValueError("an in-place gathered walk takes bits=None")
    bits_block, bits_index = (
        ((1, bits.shape[1], width), lambda b, *_: (0, 0, 0))
        if in_place
        else ((1, words, width), lambda b, *_: (b, 0, 0))
    )
    word_tokens = 32 * ratio
    if fast_walk and page_size % word_tokens:
        raise ValueError("the fast walk needs pages that hold whole 32-group words")
    if gathered is not None and page_table_row.ndim == 2:
        page_table_row = page_table_row[
            0
        ]  # unused by the kernel: the gather already resolved pages
    if page_table_row.ndim == 2:
        if not fast_walk or scan_list or page_table_row.shape[0] != ngroups:
            raise ValueError(
                "per-group page rows need the fast walk and one row per query group"
            )
        return _union_walk_kernel_per_group(
            query,
            bits,
            ubits,
            tiles,
            usize,
            vlengths,
            pool,
            page_table_row,
            group=group,
            kv_tile=kv_tile,
            ratio=ratio,
            k_scale=k_scale,
            v_scale=v_scale,
            lean=lean,
            line_matmul=line_matmul,
            words_padded=words_padded,
            walk_runs=walk_runs,
            qk16=qk16,
            listed=listed,
            cap_tiles=cap_tiles,
        )
    if subgroups:
        page_table_row = subgroup_touch.astype(jnp.int32).reshape(-1)
    # Pool row of each word's first token (a word never straddles a page here).
    if lean_gathered:
        physw = jnp.zeros((8,), jnp.int32)  # never read by the gathered walk
    else:
        word_start = jnp.arange(words, dtype=jnp.int32) * word_tokens
        physw = (
            page_table_row.astype(jnp.int32)[
                jnp.minimum(word_start // page_size, page_table_row.shape[0] - 1)
            ]
            * page_size
            + word_start % page_size
        )
    ids_extra, ids_scratch, ids_args = _listed_operands(
        listed, ngroups, cap_tiles * (kv_tile // ratio)
    )
    run_sizes = ()
    if run_tables is not None:
        counts, entries = run_tables
        run_sizes = tuple(1 << k for k in reversed(range(counts.shape[-1])))
        groups_tile = kv_tile // ratio
        if tuple(counts.shape) != (ngroups, cap_tiles, len(run_sizes)) or tuple(
            entries.shape
        ) != (ngroups, cap_tiles * groups_tile):
            raise ValueError(
                f"run tables {counts.shape}/{entries.shape} do not match "
                f"{ngroups} groups x {cap_tiles} tiles (union_run_tables_reference)"
            )
        counts_w = _cdiv(cap_tiles * len(run_sizes), _LIST_ALIGN) * _LIST_ALIGN
        entries_w = _cdiv(cap_tiles * groups_tile, _LIST_ALIGN) * _LIST_ALIGN
        counts_flat = jnp.pad(
            jnp.asarray(counts).reshape(ngroups, -1).astype(jnp.int32),
            ((0, 0), (0, counts_w - cap_tiles * len(run_sizes))),
        ).reshape(-1)
        entries_flat = jnp.pad(
            jnp.asarray(entries).astype(jnp.int32),
            ((0, 0), (0, entries_w - entries.shape[1])),
        ).reshape(-1)
        ids_extra = [pl.BlockSpec(memory_space=pltpu.HBM)] * 2
        ids_scratch = [
            pltpu.SMEM((counts_w,), jnp.int32),
            pltpu.SMEM((entries_w,), jnp.int32),
            pltpu.SemaphoreType.DMA,
        ]
        ids_args = [counts_flat, entries_flat]
    alias_args, alias_specs, aliases, out_groups = (), [], {}, None
    if flat_out and inplace_out is None:
        raise ValueError("flat_out (q38 PSTEP-QCHAIN E4) needs inplace_out")
    if inplace_out is not None:
        if (
            not (lean_gathered and in_place)
            or listed_lines is not None
            or run_tables is not None
            or ids_args
        ):
            raise ValueError(
                "inplace_out (q38 PSTEP-QCHAIN E4) needs the in-place lean gathered "
                "walk"
            )
        out_groups, out_buf, lse_buf = inplace_out
        if (
            (group_offset + ngroups) > out_groups
            or (lse_buf is not None and not emit_lse)
            or (out_buf is not None and out_buf.ndim != (2 if flat_out else 3))
        ):
            raise ValueError(
                "inplace_out: the call's groups must lie inside the output, and an lse "
                "buffer needs emit_lse"
            )
        base_operands = 5 + 5 + (2 if gathered is not None else 0)
        for k, buf in enumerate(b for b in (out_buf, lse_buf) if b is not None):
            aliases[base_operands + k] = k  # out_buf -> output 0, lse_buf -> output 1
        alias_args = tuple(b for b in (out_buf, lse_buf) if b is not None)
        alias_specs = [pl.BlockSpec(memory_space=pltpu.HBM)] * len(
            alias_args
        )  # aliased, never read: left in HBM
    return pl.pallas_call(
        (
            lambda f, n: f
            if not n
            else functools.wraps(f)(
                lambda *refs: f(*refs[:base_operands], *refs[base_operands + n :])
            )
        )(
            functools.partial(
                _walk_kernel,
                ratio=ratio,
                kv_tile=kv_tile,
                head_dim=head_dim,
                sm_scale=head_dim**-0.5,
                packing=packing,
                kv_heads=kv_heads,
                q_heads_per_kv=q_heads_per_kv,
                query_block=group,
                k_scale=k_scale,
                v_scale=v_scale,
                words=words,
                words_padded=words_padded,
                page_size=page_size,
                lean=lean,
                scan_list=scan_list,
                line_matmul=line_matmul,
                fast_walk=fast_walk,
                scopes=scopes,
                walk_runs=walk_runs,
                qk16=qk16,
            )
            if gathered is None and listed is None and run_tables is None
            else functools.partial(
                _walk_kernel_run_tables,
                ratio=ratio,
                kv_tile=kv_tile,
                head_dim=head_dim,
                sm_scale=head_dim**-0.5,
                packing=packing,
                kv_heads=kv_heads,
                q_heads_per_kv=q_heads_per_kv,
                query_block=group,
                k_scale=k_scale,
                v_scale=v_scale,
                words=words,
                words_padded=words_padded,
                page_size=page_size,
                lean=lean,
                line_matmul=line_matmul,
                fast_walk=True,
                scopes=scopes,
                qk16=qk16,
                gathered_cap_tiles=cap_tiles,
                run_sizes=run_sizes,
            )
            if run_tables is not None
            else functools.partial(
                _walk_kernel_listed
                if listed_lines is None
                else _walk_kernel_listed_lines,
                ratio=ratio,
                kv_tile=kv_tile,
                head_dim=head_dim,
                sm_scale=head_dim**-0.5,
                packing=packing,
                kv_heads=kv_heads,
                q_heads_per_kv=q_heads_per_kv,
                query_block=group,
                k_scale=k_scale,
                v_scale=v_scale,
                words=words,
                words_padded=words_padded,
                page_size=page_size,
                lean=lean,
                line_matmul=line_matmul,
                fast_walk=True,
                scopes=scopes,
                qk16=qk16,
                **(
                    {"gathered_cap_tiles": cap_tiles}
                    if listed_lines is not None
                    else {}
                ),
            )
            if gathered is None
            else functools.partial(
                _walk_kernel_gathered,
                ratio=ratio,
                kv_tile=kv_tile,
                head_dim=head_dim,
                sm_scale=head_dim**-0.5,
                packing=packing,
                kv_heads=kv_heads,
                q_heads_per_kv=q_heads_per_kv,
                query_block=group,
                k_scale=k_scale,
                v_scale=v_scale,
                words=words,
                words_padded=words_padded,
                page_size=page_size,
                lean=lean,
                line_matmul=line_matmul,
                fast_walk=True,
                scopes=scopes,
                qk16=qk16,
                gathered_cap_tiles=cap_tiles,
                **({"stage_ubits": False} if lean_gathered else {}),
                **({"mask_view": True} if mask_view else {}),
                **({"vguard_lean": True} if vguard_lean else {}),
                **({"walk_pipe": walk_pipe} if walk_pipe else {}),
                **({"dot16": True} if dot16 else {}),
                **({"vguard_none": True} if vguard_none else {}),
                **({"bf16_softmax": True} if bf16_softmax else {}),
                **({"fos": int(fos)} if fos else {}),
                **({"lean_tile": True} if lean_tile else {}),
                **({"row_strips": int(row_strips)} if row_strips else {}),
                **({"remat_max": True} if remat_max else {}),
                **({"emit_lse": True} if emit_lse else {}),
                **({"flat_out": True} if flat_out else {}),
                **({"walk_ring": int(walk_ring)} if walk_ring else {}),
                **({"subgroups": int(subgroups)} if subgroups else {}),
                **({"token_packed": True} if token_packed else {}),
            ),
            len(alias_args),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(ngroups,),
            in_specs=[
                pl.BlockSpec(
                    (group, query_heads, head_dim),
                    (lambda b, *_: (b + group_offset, 0, 0))
                    if group_offset
                    else (lambda b, *_: (b, 0, 0)),
                ),
                pl.BlockSpec(bits_block, bits_index),
                pl.BlockSpec(
                    (group, 1),
                    (lambda b, *_: (b + group_offset, 0))
                    if group_offset
                    else (lambda b, *_: (b, 0)),
                ),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ]
            + (
                [pl.BlockSpec(memory_space=pltpu.HBM)] * 2
                if gathered is not None
                else []
            )
            + ids_extra
            + (
                [pl.BlockSpec(memory_space=pltpu.HBM)]
                if listed_lines is not None
                else []
            )
            + alias_specs,
            out_specs=(
                (
                    pl.BlockSpec(
                        (group, query_heads, head_dim), lambda b, *_: (b, 0, 0)
                    ),
                    pl.BlockSpec(
                        (lse_split, kv_heads, lse_width), lambda b, *_: (b, 0, 0)
                    ),
                )
                if emit_lse
                else pl.BlockSpec(
                    (group, query_heads, head_dim), lambda b, *_: (b, 0, 0)
                )
            )
            if out_groups is None
            else (
                (
                    _e4_out_spec(group, query_heads, head_dim, group_offset, flat_out),
                    pl.BlockSpec(
                        (lse_split, kv_heads, lse_width),
                        lambda b, *_: (b + group_offset, 0, 0),
                    ),
                )
                if emit_lse
                else _e4_out_spec(group, query_heads, head_dim, group_offset, flat_out)
            ),
            scratch_shapes=[
                pltpu.SMEM((words_padded,), jnp.int32),
                pltpu.SemaphoreType.DMA,
                pltpu.SMEM((4,), jnp.int32),
                pltpu.SMEM((words_padded if scan_list else 8,), jnp.int32),
                *(
                    [
                        pltpu.VMEM(
                            (kv_tile // ratio if line_matmul else kv_tile, width),
                            jnp.int32,
                        ),
                        pltpu.VMEM(
                            (kv_tile // ratio if line_matmul else kv_tile, width),
                            jnp.int32,
                        ),
                        pltpu.VMEM((kv_tile, head_axis, packing, head_dim), pool.dtype),
                        pltpu.VMEM((kv_tile, head_axis, packing, head_dim), pool.dtype),
                        pltpu.SemaphoreType.DMA,
                        pltpu.SemaphoreType.DMA,
                    ]
                    if not walk_ring
                    # R4XB: line ring, KV ring, one DMA semaphore per slot, SMEM ring
                    # state
                    else [
                        pltpu.VMEM(
                            (
                                walk_ring,
                                kv_tile // ratio if line_matmul else kv_tile,
                                width,
                            ),
                            jnp.int32,
                        ),
                        pltpu.VMEM(
                            (walk_ring, kv_tile, head_axis, packing, head_dim),
                            pool.dtype,
                        ),
                        pltpu.SemaphoreType.DMA((walk_ring,)),
                        pltpu.SMEM((4,), jnp.int32),
                    ]
                ),
                pltpu.VMEM(state_shape, jnp.float32),
                pltpu.VMEM(state_shape, jnp.float32),
                pltpu.VMEM((*state_shape, head_dim), jnp.float32),
            ]
            + ids_scratch
            + (
                [
                    pltpu.VMEM(
                        (kv_heads, group * q_heads_per_kv, kv_tile), jnp.float32
                    ),
                    pltpu.VMEM(
                        (kv_heads, group * q_heads_per_kv, kv_tile), jnp.float32
                    ),
                    pltpu.VMEM(
                        (kv_heads, kv_tile, head_dim),
                        jnp.bfloat16 if dot16 else jnp.float32,
                    ),
                    pltpu.VMEM(
                        (kv_heads, kv_tile, head_dim),
                        jnp.bfloat16 if dot16 else jnp.float32,
                    ),
                ]
                if walk_pipe
                else []
            )
            + (
                [
                    pltpu.VMEM(
                        (
                            kv_heads,
                            group // subgroups,
                            q_heads_per_kv * subgroups,
                            head_dim,
                        ),
                        jnp.bfloat16,
                    ),
                    pltpu.VMEM((group // subgroups, subgroups, kv_tile), jnp.bfloat16),
                ]
                if subgroups
                else []
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=PAIRED_PAGE_VMEM_MIB.get(
                group, max(PAIRED_PAGE_VMEM_MIB.values())
            )
            * 1024**2,
            disable_bounds_checks=True,
        ),
        out_shape=(
            (
                jax.ShapeDtypeStruct(
                    (ngroups * group, query_heads, head_dim)
                    if in_place
                    else query.shape,
                    jnp.bfloat16,
                ),
                jax.ShapeDtypeStruct(
                    (
                        (ngroups if in_place else query.shape[0] // group) * lse_split,
                        kv_heads,
                        lse_width,
                    ),
                    jnp.float32,
                ),
            )
            if emit_lse
            else jax.ShapeDtypeStruct(
                (ngroups * group, query_heads, head_dim) if in_place else query.shape,
                jnp.bfloat16,
            )
        )
        if out_groups is None
        else (
            (
                jax.ShapeDtypeStruct(
                    _e4_out_dims(out_groups * group, query_heads, head_dim, flat_out),
                    jnp.bfloat16,
                ),
                jax.ShapeDtypeStruct(
                    (out_groups * lse_split, kv_heads, lse_width), jnp.float32
                ),
            )
            if emit_lse
            else jax.ShapeDtypeStruct(
                _e4_out_dims(out_groups * group, query_heads, head_dim, flat_out),
                jnp.bfloat16,
            )
        ),
        **({"input_output_aliases": aliases} if aliases else {}),
        name=f"qsa_union_walk_g{group}_kv{kv_tile}"
        + ("_lean" if lean else "")
        + ("_list" if scan_list else "")
        + ("_mm" if line_matmul else "")
        + ("_fast" if fast_walk else "")
        + ("_sc" if scopes else "")
        + (f"_runs{walk_runs}" if walk_runs else "")
        + ("_gathered" if gathered is not None else "")
        + ("_listed" if listed is not None else "")
        + ("_lines" if listed_lines is not None else "")
        + ("_runs" if run_tables is not None else "")
        + ("_glean" if lean_gathered else "")
        + ("_mv" if mask_view else "")
        + ("_vg" if vguard_lean else "")
        + ("_pipe" if walk_pipe == 1 else "_pipe2" if walk_pipe == 2 else "")
        + ("_d16" if dot16 else "")
        + ("_vn" if vguard_none else "")
        + ("_rb" if bf16_softmax else "")
        + (f"_fos{int(fos)}" if fos else "")
        + ("_lt" if lean_tile else "")
        + (f"_rs{int(row_strips)}" if row_strips else "")
        + ("_rm" if remat_max else "")
        + ("_lse" if emit_lse else "")
        + (f"_ring{int(walk_ring)}" if walk_ring else "")
        + (f"_cw{int(subgroups)}" if subgroups else "")
        + ("_tp" if token_packed else ""),
    )(
        tiles,
        usize.astype(jnp.int32),
        page_table_row.astype(jnp.int32),
        jnp.asarray(_DEBRUIJN),
        physw,
        query.astype(jnp.bfloat16),
        bits,
        vlengths[:, None],
        jnp.zeros((words_padded,), jnp.int32)
        if lean_gathered
        else jnp.pad(ubits, ((0, 0), (0, words_padded - words))).reshape(-1),
        pool.reshape(pages * page_size, head_axis, packing, head_dim),
        *(() if gathered is None else gathered),
        *ids_args,
        *(() if listed_lines is None else (listed_lines,)),
        *alias_args,
    )


def _e4_out_dims(rows, query_heads, head_dim, flat):
    """q38 PSTEP-QCHAIN E4: the walk output's dims (2-D [rows, heads * D] = o_proj's
    layout, or the served 3-D)."""
    return (rows, query_heads * head_dim) if flat else (rows, query_heads, head_dim)


def _e4_out_spec(group, query_heads, head_dim, group_offset, flat):
    """QCHAIN E4: the in-place output block of grid step b (the call's group
    b + group_offset)."""
    if flat:
        return pl.BlockSpec(
            (group, query_heads * head_dim), lambda b, *_: (b + group_offset, 0)
        )
    return pl.BlockSpec(
        (group, query_heads, head_dim), lambda b, *_: (b + group_offset, 0, 0)
    )


def _union_walk_kernel_per_group(
    query,
    bits,
    ubits,
    tiles,
    usize,
    vlengths,
    pool,
    page_rows,
    *,
    group,
    kv_tile,
    ratio,
    k_scale,
    v_scale,
    lean,
    line_matmul,
    words_padded,
    walk_runs=0,
    qk16=False,
    listed=None,
    cap_tiles=0,
):
    """``union_walk_kernel``'s fast walk with ``page_rows[g]`` as query group g's
    page row."""
    tokens, query_heads, head_dim = query.shape
    pages, page_size, head_axis, packing, cache_dim = pool.shape
    kv_heads = 2 if query_heads == 24 else 1
    ngroups, words = ubits.shape
    q_heads_per_kv = query_heads // kv_heads
    state_shape = (1, kv_heads, group * q_heads_per_kv)
    width = bits.shape[2]
    # [ngroups, words_padded] in HBM; block g stages row g (a word never
    # straddles a page: pages hold whole 32-group words).
    physw = _word_bases(
        page_rows, words=words, page_size=page_size, word_tokens=32 * ratio
    )
    physw = jnp.pad(physw, ((0, 0), (0, words_padded - words))).reshape(-1)
    ids_extra, ids_scratch, ids_args = _listed_operands(
        listed, ngroups, cap_tiles * (kv_tile // ratio)
    )
    return pl.pallas_call(
        functools.partial(
            _walk_kernel_per_group if listed is None else _walk_kernel_per_group_listed,
            ratio=ratio,
            kv_tile=kv_tile,
            head_dim=head_dim,
            sm_scale=head_dim**-0.5,
            packing=packing,
            kv_heads=kv_heads,
            q_heads_per_kv=q_heads_per_kv,
            query_block=group,
            k_scale=k_scale,
            v_scale=v_scale,
            words=words,
            words_padded=words_padded,
            page_size=page_size,
            lean=lean,
            line_matmul=line_matmul,
            fast_walk=True,
            walk_runs=walk_runs,
            qk16=qk16,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(ngroups,),
            in_specs=[
                pl.BlockSpec((group, query_heads, head_dim), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec((1, words, width), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec((group, 1), lambda b, *_: (b, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ]
            + ids_extra,
            out_specs=pl.BlockSpec(
                (group, query_heads, head_dim), lambda b, *_: (b, 0, 0)
            ),
            scratch_shapes=[
                pltpu.SMEM((words_padded,), jnp.int32),
                pltpu.SemaphoreType.DMA,
                pltpu.SMEM((words_padded,), jnp.int32),
                pltpu.SemaphoreType.DMA,
                pltpu.SMEM((4,), jnp.int32),
                pltpu.SMEM((8,), jnp.int32),
                pltpu.VMEM(
                    (kv_tile // ratio if line_matmul else kv_tile, width), jnp.int32
                ),
                pltpu.VMEM(
                    (kv_tile // ratio if line_matmul else kv_tile, width), jnp.int32
                ),
                pltpu.VMEM((kv_tile, head_axis, packing, head_dim), pool.dtype),
                pltpu.VMEM((kv_tile, head_axis, packing, head_dim), pool.dtype),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.VMEM(state_shape, jnp.float32),
                pltpu.VMEM(state_shape, jnp.float32),
                pltpu.VMEM((*state_shape, head_dim), jnp.float32),
            ]
            + ids_scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=PAIRED_PAGE_VMEM_MIB.get(
                group, max(PAIRED_PAGE_VMEM_MIB.values())
            )
            * 1024**2,
            disable_bounds_checks=True,
        ),
        out_shape=jax.ShapeDtypeStruct(query.shape, jnp.bfloat16),
        name=f"qsa_union_walk_g{group}_kv{kv_tile}"
        + ("_lean" if lean else "")
        + ("_mm" if line_matmul else "")
        + "_fast_pg"
        + (f"_runs{walk_runs}" if walk_runs else "")
        + ("_listed" if listed is not None else ""),
    )(
        tiles,
        usize.astype(jnp.int32),
        jnp.asarray(_DEBRUIJN),
        query.astype(jnp.bfloat16),
        bits,
        vlengths[:, None],
        jnp.pad(ubits, ((0, 0), (0, words_padded - words))).reshape(-1),
        physw,
        pool.reshape(pages * page_size, head_axis, packing, head_dim),
        *ids_args,
    )


_NO_TAIL = 1 << 28


def subgroup_classes(nsub):
    """The class order: non-empty sub-group sets of ``nsub`` sub-groups as bit
    masks, in reflected Gray order."""
    return [i ^ (i >> 1) for i in range(1, 1 << nsub)]


def _touch_codes(nsub):
    """int32[16]: per touched-set mask, the tile's touch code (count in bits
    0-3, then the ascending sub-group indices in 4-bit fields)."""
    codes = np.zeros(16, np.int32)
    for mask in range(1, 1 << nsub):
        subs = [s for s in range(nsub) if mask >> s & 1]
        codes[mask] = len(subs) | sum(s << (4 * (j + 1)) for j, s in enumerate(subs))
    return codes


def subgroup_plan(
    bits, lengths, *, group, subgroups, ratio, union_cap, groups_cap, kv_tile
):
    """PREFQSA2 class walk: ``(ubits_cls, coded, touch)`` for the walk in
    ``group // subgroups`` sub-groups of rows."""
    ngroups, words, _ = bits.shape
    nsub = group // subgroups
    if group % subgroups or nsub not in (2, 4):
        raise ValueError("the class walk splits a query group into 2 or 4 sub-groups")
    sub = lax.reduce(
        lax.bitcast_convert_type(bits[:, :, :group], jnp.uint32).reshape(
            ngroups, words, nsub, subgroups
        ),
        np.uint32(0),
        lax.bitwise_or,
        (3,),
    )
    order = subgroup_classes(nsub)
    classes = []
    for mask in order:
        word = None
        for s in range(nsub):
            term = sub[..., s] if mask >> s & 1 else ~sub[..., s]
            word = term if word is None else word & term
        classes.append(word)
    stacked = jnp.stack(classes, axis=1)  # [ngroups, classes, words]
    nclasses = len(order)
    counts = lax.population_count(stacked).astype(jnp.int32)
    sizes = jnp.sum(counts, axis=2)  # [ngroups, classes]
    offsets = jnp.cumsum(sizes, axis=1) - sizes
    tri = (
        lax.broadcasted_iota(jnp.int32, (words, words), 0)
        < lax.broadcasted_iota(jnp.int32, (words, words), 1)
    ).astype(jnp.bfloat16)
    before = (
        lax.dot(
            counts.reshape(-1, words).astype(jnp.bfloat16),
            tri,
            preferred_element_type=jnp.float32,
        )
        .astype(jnp.int32)
        .reshape(-1)
    )
    tokens = lengths.shape[0]
    live = lengths > 0
    tail, tail_len = lengths // ratio, lengths % ratio
    owner = jnp.arange(tokens, dtype=jnp.int32) // group
    inside = jnp.clip(tail, 0, groups_cap - 1)
    flat = owner * words + inside // 32
    bit = (inside % 32).astype(jnp.uint32)
    below = (jnp.uint32(1) << bit) - jnp.uint32(1)
    at = jnp.take(sub.reshape(ngroups * words, nsub), flat, axis=0, mode="clip")
    mask = jnp.sum(
        (lax.shift_right_logical(at, bit[:, None]) & jnp.uint32(1)).astype(jnp.int32)
        << jnp.arange(nsub, dtype=jnp.int32)[None, :],
        axis=1,
    )
    index_of = np.full(16, -1, np.int32)
    index_of[np.asarray(order)] = np.arange(nclasses, dtype=np.int32)
    cls = jnp.take(jnp.asarray(index_of), mask)
    pick = owner * nclasses + jnp.maximum(cls, 0)
    cflat = pick * words + inside // 32
    word = jnp.take(stacked.reshape(-1), cflat, mode="clip")
    rank = jnp.where(
        cls >= 0,
        jnp.take(offsets.reshape(-1), pick, mode="clip")
        + jnp.take(before, cflat, mode="clip")
        + lax.population_count(word & below).astype(jnp.int32),
        -1,
    )
    partial = live & (tail_len > 0) & (tail < groups_cap) & (rank >= 0)
    coded = jnp.where(
        partial,
        jnp.minimum(rank, union_cap) * ratio + tail_len,
        jnp.where(live, _NO_TAIL * ratio, 0),
    )
    gpt = kv_tile // ratio
    lo = jnp.arange(_cdiv(union_cap * ratio, kv_tile), dtype=jnp.int32) * gpt
    meets = (
        (offsets[:, None, :] < lo[None, :, None] + gpt)
        & (offsets[:, None, :] + sizes[:, None, :] > lo[None, :, None])
        & (sizes[:, None, :] > 0)
    )
    masks = lax.reduce(
        jnp.where(meets, jnp.asarray(order, jnp.int32)[None, None, :], 0),
        np.int32(0),
        lax.bitwise_or,
        (2,),
    )
    touch = jnp.take(jnp.asarray(_touch_codes(nsub)), masks)
    ubits_cls = lax.bitcast_convert_type(
        stacked.reshape(ngroups, nclasses * words), jnp.int32
    )
    return ubits_cls, coded.astype(jnp.int32), touch.astype(jnp.int32)


def subgroup_list(
    ubits_cls,
    usize,
    page_rows,
    *,
    listed,
    ratio,
    page_size,
    union_cap,
    kv_tile,
    classes,
):
    """PREFQSA2 class walk: the list step over the ``classes`` class bitsets,
    returning each query group's union groups in class order."""
    words = ubits_cls.shape[1] // classes
    physw = _word_bases(
        page_rows, words=words, page_size=page_size, word_tokens=32 * ratio
    )
    physw = jnp.concatenate([physw] * classes, axis=-1)
    cap_ranks = _cdiv(union_cap * ratio, kv_tile) * (kv_tile // ratio)
    if listed == "sparsecore":
        from .qsa_union_sc_gather import union_sc_list

        rows, ids = union_sc_list(
            ubits_cls, usize, physw, cap_ranks=cap_ranks, ratio=ratio
        )
    else:
        rows, ids = _list_from_bases(
            ubits_cls, usize, physw, ratio=ratio, cap_ranks=cap_ranks
        )
    return rows, jnp.where(ids >= 0, ids % (32 * words), -1)


def _listed_operands(listed, ngroups, cap_ranks):
    """(extra in_specs, extra scratch, extra args) for
    ``union_walk_kernel(listed=...)``: the id list in HBM,
    each query group's row padded with -1 to a whole number of SMEM list blocks,
    plus its SMEM copy."""
    if listed is None:
        return [], [], []
    if tuple(listed.shape) != (ngroups, cap_ranks):
        raise ValueError(
            f"listed ids {listed.shape} != {(ngroups, cap_ranks)} "
            "(union_gather_list_reference)"
        )
    width = _cdiv(cap_ranks, _LIST_ALIGN) * _LIST_ALIGN
    ids = jnp.pad(
        listed.astype(jnp.int32), ((0, 0), (0, width - cap_ranks)), constant_values=-1
    ).reshape(-1)
    return (
        [pl.BlockSpec(memory_space=pltpu.HBM)],
        [pltpu.SMEM((width,), jnp.int32), pltpu.SemaphoreType.DMA],
        [ids],
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "group",
        "union_cap",
        "kv_tile",
        "ratio",
        "k_scale",
        "v_scale",
        "lean",
        "scan_list",
        "line_matmul",
        "fast_walk",
        "walk_runs",
        "qk16",
    ),
)
def union_walk_attention(
    query,
    gate,
    blocks,
    lengths,
    pool,
    page_table_row,
    *,
    group,
    union_cap,
    kv_tile,
    ratio=4,
    k_scale=1.0,
    v_scale=1.0,
    lean=False,
    scan_list=False,
    line_matmul=False,
    fast_walk=False,
    walk_runs=0,
    qk16=False,
):
    """D2 with the union walked inside the kernel; same contract as
    ``union_dense_attention``.

    ``group`` divides 128; the selection ids follow ``union_plan_nosort``'s
    contract (below the page table's reach, distinct within a row).
    ``walk_runs``: see ``union_walk_kernel`` (needs ``fast_walk``).
    """
    from .qsa_union_plan import (
        union_bits_plan,
    )

    tokens, query_heads, head_dim = query.shape
    pages, page_size, head_axis, packing, cache_dim = pool.shape
    if kv_tile not in bsp.PAIRED_KV_TILES or ratio != 4 or page_size % ratio:
        raise ValueError(
            "the union walk needs paired KV tiles (256-2048) and 4-token groups"
        )
    if tokens % group or 128 % group or group < 8:
        raise ValueError("query groups must divide 128 and split T")
    if (
        head_dim != 256
        or cache_dim != head_dim
        or pool.dtype != jnp.float8_e4m3fn
        or packing != 4
    ):
        raise ValueError("the union walk needs BF16 D256 queries and an FP8 D256 pool")
    bits, ubits, usize, vlengths = union_bits_plan(
        blocks,
        lengths,
        group=group,
        union_cap=union_cap,
        groups_cap=page_table_row.shape[0] * page_size // ratio,
        ratio=ratio,
    )
    output = union_walk_kernel(
        query,
        bits,
        ubits,
        usize,
        vlengths,
        pool,
        page_table_row,
        group=group,
        union_cap=union_cap,
        kv_tile=kv_tile,
        ratio=ratio,
        k_scale=k_scale,
        v_scale=v_scale,
        lean=lean,
        scan_list=scan_list,
        line_matmul=line_matmul,
        fast_walk=fast_walk,
        walk_runs=walk_runs,
        qk16=qk16,
    )
    output = bf16(
        bf16(output).astype(jnp.float32)
        * bf16(jax.nn.sigmoid(gate.astype(jnp.float32))).astype(jnp.float32)
    )
    return jnp.where((lengths > 0)[:, None, None], output, 0), usize


# ---------------------------------------------------------------------------
# Served-path integration (VLLM_TPU_QSA_PREFILL_UNION_WALK, default off): the
# fast union walk on a packed prefill step, with the served block-sparse
# kernel as the fallback.


def _served_prefill(
    query,
    gate,
    blocks,
    lengths,
    table,
    cache,
    starts,
    *,
    kv_heads,
    ratio,
    k_scale,
    v_scale,
):
    """The call ``qsa_rpa._prefill_attention`` makes without DCP, KV head offset or
    LSE."""
    query_block, kv_tile, query_tile = get_sparse_prefill_tiles(
        query, cache, kv_heads=kv_heads, ratio=ratio, with_query_tile=True
    )
    return bsp.block_sparse_gqa_attention(
        query,
        gate,
        blocks,
        lengths,
        table,
        cache,
        starts,
        kv_heads=kv_heads,
        ratio=ratio,
        query_block=query_block,
        kv_tile=kv_tile,
        k_scale=k_scale,
        v_scale=v_scale,
        **({"query_tile": query_tile} if query_tile else {}),
    )


def union_walk_prefill(
    query,
    gate,
    blocks,
    lengths,
    table,
    cache,
    starts,
    *,
    kv_heads,
    ratio,
    k_scale=1.0,
    v_scale=1.0,
    group=128,
    kv_tile=1024,
    union_cap,
    min_context,
    lean,
    walk_runs=0,
    union_alpha=0.0,
    share_bits=False,
    qk16=False,
    listed=None,
    run_tables=False,
    max_run=8,
    lazy_share=False,
    gathered=None,
    gather_chunks=4,
    gather_growth=1.0,
    compact_reqs=0,
    compact_copy_method="vmem",
    sc_bitset=False,
    in_place=False,
    sc_bits_plan=False,
    gathered_lean=False,
    mask_view=False,
    vguard_lean=False,
    align_gather=False,
    walk_pipe=False,
    dot16=False,
    vguard_none=False,
    bf16_softmax=False,
    fos=0,
    lean_tile=False,
    row_strips=0,
    remat_max=False,
    walk_ring=0,
    subgroups=0,
    token_packed=False,
):
    """D2 union-walk attention for a packed prefill step; ``(gated bf16 output,
    cache)``.

    q38 PSTEP-WALKRING R4XB (default 0 = off): ``walk_ring`` (3 or 4) reaches the
    gathered walk kernel only, the fos=2
    guard's exact re-run included (the cross-block tile ring; bitwise; see
    ``walk_ring_prologue``); one engagement line
    per trace.

    q38 PSTEP-QSA WALK-FOS (default off; NOT bitwise): ``bf16_softmax`` / ``fos`` /
    ``lean_tile`` reach the gathered walk
    kernel only (see ``_walk_kernel``). PROTOTYPE: fos=2 has no overflow fallback
    here yet (census / numerics smoke only).

    q38 UNION-BUILD (default off): ``vguard_none`` (no value guard; bitwise on
    finite read rows, QA-1's precondition; see
    ``_walk_kernel``) and ``dot16`` reach the gathered walk kernel only (BF16
    operands for both dots; bitwise per
    the T83m precision probe: Mosaic's f32 dot is one BF16 pass; see
    ``_walk_kernel``). ``walk_pipe`` reaches the gathered
    walk kernel only (the software-pipelined tile loop,
    the served per-tile math unchanged; see ``_walk_kernel``); one engagement line
    per trace.

    q38 QA-1 (all default off): ``mask_view`` / ``vguard_lean`` reach the gathered
    walk kernel only (bitwise on a
    finite pool; see ``_walk_kernel``). ``align_gather`` (PA-0) builds the
    group-aligned layout by an inverse row
    gather instead of a fill + scatter (the same rows and fills: bit-identical).

    Same contract as ``block_sparse_gqa_attention`` without ``return_lse``.
    ``table`` holds one page row per query row and ``starts`` the request
    boundaries. As in its ``run_with_padding``, each request starts on a
    ``group``-row boundary of an aligned layout (padding rows have length 0),
    so no query group spans two requests and each group walks its own
    request's page row; outputs return to the original row order.

    Falls back (``lax.cond``) to the served kernel call of
    ``qsa_rpa._prefill_attention`` when the step's longest row is shorter
    than ``min_context`` (the plan is then skipped) or when any group's union
    exceeds ``union_cap`` groups (counted from the plan; the walk kernel is
    then skipped). The cache passes through untouched and is never returned
    from a conditional.

    ``walk_runs`` (0 = off): ``union_walk_kernel``'s run coalescing, one DMA
    per run of up to this many consecutive union groups; same output.

    ``union_alpha`` (0 = off): also fall back when any group's union exceeds
    this fraction of the group's visible groups (its longest row's length /
    ratio, rounded up): near-dense unions do almost the served kernel's work
    plus the walk's per-group cost, so the served kernel is faster there.

    ``run_tables`` (with ``listed``): step 4, each tile issued from run tables
    (pool-contiguous runs as per-size
    piece lists, pieces of at most ``max_run`` groups) with precomputed lines, built
    by the XLA builders
    (``listed="reference"``) or the SparseCore kernels (``"sparsecore"``). Bitwise
    the walk.

    ``listed`` (None, "reference" or "sparsecore"): the listed walk
    (``union_walk_kernel(listed=...)``) on the union id list built by the XLA
    reference or the SparseCore list kernel (``union_sc_list``; TPU only).
    Bitwise the walk.

    ``share_bits`` (any group dividing the served query block): align requests to
    the served kernel's query
    block instead of ``group``, so the walk's aligned layout is exactly the
    served call's, and let a cap/alpha fallback run the served prefill kernel
    on that layout with the plan's selection bitset (regrouped to the served
    blocks) instead of building it again. The fallback output is bitwise the
    served call's; the walk's per-request output is unchanged. Precondition:
    no row selects its own partial tail group (the indexer selects complete
    groups; none in the Job B dumps). For such a row the plan drops the
    duplicate tail entry while the served bitset adds that bit twice.
    A step whose served tiles are not paired 128/256-row tiles the group
    divides (e.g. Q256/KV128) runs as with share_bits off, with a one-time
    warning per (rows, group, tiles).

    ``lazy_share`` (with ``share_bits``): the walk aligns requests to ``group``, not
    the served query block, so a
    step whose requests are already group-aligned keeps the identity layout (i1s, M:
    share_bits' 256-row alignment
    cost 0.83-1.20 ms on 128-aligned steps). Only a cap/alpha fallback builds the
    served-aligned layout, with the
    plan's bitset moved to it and regrouped (``_lazy_served``); the served call
    still skips its own bitset build.
    The fallback output is bitwise the served call's; the walk is bitwise the
    unshared walk.

    ``gathered`` (None, "reference" or "sparsecore"; with ``listed``): the walk-free
    kernel on gathered union
    tiles, in ``gather_chunks`` chunks of whole query groups. Each chunk's tiles are
    gathered (the SparseCore
    gather with the dead-tile skip, or the XLA reference gather) from the list the
    listed walk would use, then
    attended; a chunk's gather does not depend on the previous chunk's attention, so
    the SparseCore gather overlaps
    TensorCore attention (i1s, M: 74% of the gather hidden). i1t (M): 0.755-0.803x
    the int-2 stack on 8 packed
    steps, bitwise. Bitwise the walk.

    ``sc_bitset``: the plan's per-row bitset built on the SparseCore
    (``union_bits_plan(bitset="sparsecore")``,
    the same bits; TPU only) instead of the TensorCore. The rest of the plan is
    unchanged.

    ``in_place`` (with ``gathered="sparsecore"``): each gather/walk chunk reads the
    plan's bits, queries and lengths in
    place instead of from sliced copies (``_gathered_chunks``); bitwise the sliced form.

    ``gathered_lean`` (with ``in_place``; ignored without it): the in-place gathered
    walk takes no union words and no
    page rows, which it never reads, so the per-chunk union-word slices, their
    padding, the per-word pool bases and the
    per-group union-word staging are gone
    (``union_walk_kernel(lean_gathered=True)``); bitwise the in-place walk.

    ``sc_bits_plan`` (with ``sc_bitset``; ignored without it): the SparseCore bitset
    kernel writes the plan layout itself
    (``union_bits_plan(bitset="sparsecore_plan")``), so no TensorCore regroup; the
    group's lanes are the same bits and
    lanes >= group are unwritten (every reader takes ``[:group]`` /
    ``[:query_block]``); bitwise the walk.

    ``qk16``: ``union_walk_kernel``'s single-pass BF16 QK (exact operands;
    power-of-two score scales only). Bitwise identity with the FP32 dot
    depends on the MXU's accumulation order and is a TPU measurement.
    """
    from .qsa_union_plan import (
        union_bits_plan,
    )

    tokens, query_heads, head_dim = query.shape
    pages, page_size, head_axis, packing, cache_dim = cache.shape
    if kv_heads != 2 or query_heads != 24 or head_dim != 256 or cache_dim != head_dim:
        raise ValueError(
            "the union walk prefill needs 24 query heads, 2 KV heads and D256"
        )
    if cache.dtype != jnp.float8_e4m3fn or packing != 4 or page_size % 128:
        raise ValueError(
            "the union walk prefill needs an FP8 pool of 128-aligned pages"
        )
    if kv_tile not in bsp.PAIRED_KV_TILES or ratio != 4:
        raise ValueError(
            "the union walk needs paired KV tiles (256-2048) and 4-token groups"
        )
    if 128 % group or group < 8:
        raise ValueError("query groups must divide 128")
    if listed not in (None, "reference", "sparsecore"):
        raise ValueError(
            "listed: None, 'reference' (XLA list) or 'sparsecore' (union_sc_list)"
        )
    if run_tables and listed is None:
        raise ValueError(
            "run_tables needs listed='reference' or 'sparsecore' (the builders' source)"
        )
    if gathered not in (None, "reference", "sparsecore"):
        raise ValueError(
            "gathered: None, 'reference' (XLA gather) or 'sparsecore' (union_sc_gather)"
        )
    if int(compact_reqs) < 0 or (compact_reqs and not gathered):
        raise ValueError("compact_reqs (the per-step compact pool) needs gathered=")
    if gathered and (
        listed is None
        or run_tables
        or int(gather_chunks) < 1
        or not float(gather_growth) >= 1.0
    ):
        raise ValueError(
            "gathered needs listed='reference' or 'sparsecore' (the list), no "
            "run_tables, chunks >= 1, "
            "growth >= 1"
        )
    groups_cap = table.shape[1] * page_size // ratio
    served_options = dict(
        kv_heads=kv_heads, ratio=ratio, k_scale=k_scale, v_scale=v_scale
    )
    # Trace-time record for the host-side D2 engagement count
    # (VLLM_TPU_QSA_PREFILL_UNION_COUNT): the walk is
    # compiled into programs for steps of this many rows, with this minimum context.
    # Host state, no graph change.
    _WALK_TRACED[int(tokens)] = int(min_context)
    if share_bits:
        served_qb, served_kt, served_qt = get_sparse_prefill_tiles(
            query, cache, kv_heads=kv_heads, ratio=ratio, with_query_tile=True
        )
        if (
            served_qb % 128
            or served_qb > 256
            or served_qb % group
            or served_kt not in bsp.PAIRED_KV_TILES
        ):
            # The shared fallback needs paired served tiles with a 128/256-row query
            # block that the group divides.
            # A bucket without them (e.g. 3,200 rows on 3,200-row pages without
            # VLLM_TPU_QSA_PREFILL_Q128_FALLBACK:
            # served Q256/KV128, unpaired) walks unshared: group-aligned rows, and a
            # cap/alpha fallback takes the
            # outer served call. Same outputs as share_bits off; never an engine-init
            # failure.
            key = (int(tokens), int(group), int(served_qb), int(served_kt))
            if key not in _SHARE_BITS_SKIPPED:
                _SHARE_BITS_SKIPPED.add(key)
                _share_bits_skip_log(
                    "QSA union walk: share_bits skipped for %d-row steps (group %d): "
                    "served tiles Q%d/KV%d are not "
                    "paired 128/256-row tiles the group divides; the walk runs unshared"
                    " and falls back to the "
                    "served call",
                    *key,
                )
            share_bits = False
    lazy = bool(share_bits and lazy_share)
    align = served_qb if share_bits and not lazy else group
    _WALK_ALIGN[int(tokens)] = (
        int(align),
        lazy,
    )  # trace-time record (tests): the walk layout's alignment

    # The aligned layouts of block_sparse_gqa_attention, with align-row blocks.
    real = starts[1:] - starts[:-1]
    padded = (real + align - 1) // align * align
    offsets = jnp.concatenate((jnp.zeros((1,), jnp.int32), jnp.cumsum(padded)))
    worst_tokens = (
        (tokens + (align - 1) * (len(starts) - 1) + align - 1) // align * align
    )
    bucket_tokens = (tokens + align - 1) // align * align
    sizes = sorted(
        {
            min(bucket_tokens + extra * align, worst_tokens)
            for extra in (0, bsp.SPARE_QUERY_BLOCKS, worst_tokens)
        }
    )

    qa1 = {
        **({"mask_view": True} if mask_view else {}),
        **({"vguard_lean": True} if vguard_lean else {}),
        **({"walk_pipe": int(walk_pipe)} if walk_pipe else {}),
        **({"dot16": True} if dot16 else {}),
        **({"vguard_none": True} if vguard_none else {}),
        **({"bf16_softmax": True} if bf16_softmax else {}),
        **({"fos": int(fos)} if fos else {}),
        **({"lean_tile": True} if lean_tile else {}),
        **({"row_strips": int(row_strips)} if row_strips else {}),
        **({"remat_max": True} if remat_max else {}),
    }
    if (bf16_softmax or fos or lean_tile or row_strips or remat_max) and not gathered:
        raise ValueError(
            "bf16_softmax / fos / lean_tile (WALK-FOS) and row_strips / remat_max need "
            "the gathered walk"
        )
    if vguard_none and not gathered:
        raise ValueError("vguard_none needs the gathered walk")
    if subgroups and (
        not gathered
        or not listed
        or not in_place
        or not gathered_lean
        or not bf16_softmax
        or int(fos) != 2
        or not lean_tile
        or walk_pipe
        or row_strips
        or remat_max
        or group % int(subgroups)
        or group // int(subgroups) not in (2, 4)
        or int(subgroups) % 16
    ):
        raise ValueError(
            "subgroups (PREFQSA2 class walk) must split the group into 2 or 4 "
            "sub-groups of a multiple of 16 rows and needs the gathered listed "
            "in-place lean walk with bf16_softmax, fos=2 and lean_tile"
        )
    if token_packed and (not compact_reqs or not gathered or walk_pipe):
        raise ValueError(
            "token_packed (PREFQSA2) needs compact_reqs and the gathered walk "
            "without walk_pipe"
        )
    if token_packed:
        _engagement_log(
            "q38 PREFQSA2 token-packed compact pool traced for %d-row steps "
            "(group %d, KV tile %d)",
            int(tokens),
            int(group),
            int(kv_tile),
        )
    if subgroups:
        _engagement_log(
            "q38 PREFQSA2 class walk: %d sub-groups of %d rows traced for %d-row "
            "steps (group %d, KV tile %d)",
            int(group) // int(subgroups),
            int(subgroups),
            int(tokens),
            int(group),
            int(kv_tile),
        )
    # q38 PSTEP-QCHAIN E4: a [rows, heads * D] gate (qsa_qchain.e4_gate_2d) asks for
    # o_proj's 2-D output layout.
    flat = gate.ndim == 2
    flat_kw = {}
    if flat:
        from . import qsa_qchain

        if (
            not qsa_qchain.engaged(4)
            or gate.shape != (len(query), query.shape[1] * query.shape[2])
            or len(query) % 8
        ):
            raise ValueError("a 2-D gate is the q38 PSTEP-QCHAIN E4 form only")
        if gathered and in_place and gathered_lean:
            flat_kw = {"flat_out": True}

    hd = query.shape[1] * query.shape[2]

    def _fl(f):
        return lambda: _e4_v8(f(), hd)

    levers = {
        "mask_view": mask_view,
        "vguard_lean": vguard_lean,
        "align_gather": align_gather,
        "qk16": qk16,
        "dot16": dot16,
        "vguard_none": vguard_none,
        "walk_pipe": int(walk_pipe),
    }
    if (
        bf16_softmax or fos or lean_tile or row_strips or remat_max
    ):  # q38 PSTEP-QSA keys join the line only when set
        levers.update(
            bf16_softmax=bf16_softmax,
            fos=int(fos),
            lean_tile=lean_tile,
            row_strips=int(row_strips),
            remat_max=remat_max,
        )
    if any(levers.values()):
        # q38 UNION-BUILD engagement marker: one line per trace on every rank
        # (logger.info, not info_once).
        int_keys = ("walk_pipe", "fos", "row_strips")
        summary = " ".join(
            f"{k}={int(v) if k in int_keys else int(bool(v))}"
            for k, v in levers.items()
        )
        _engagement_log(
            "QSA union walk levers traced for %d-row steps (group %d, KV tile %d, "
            "gathered %s): %s",
            int(tokens),
            int(group),
            int(kv_tile),
            gathered,
            summary,
        )
    if dot16:
        if not gathered:
            raise ValueError(
                "dot16 needs the gathered walk (gathered='reference' or 'sparsecore')"
            )
        _engagement_log(
            "QSA union walk: BF16-operand dots (dot16) traced for %d-row steps",
            int(tokens),
        )
    if walk_pipe:
        if not gathered:
            raise ValueError(
                "walk_pipe needs the gathered walk (gathered='reference' or "
                "'sparsecore')"
            )
        _engagement_log(
            "QSA union walk: pipelined tile loop (walk_pipe %d) traced for %d-row "
            "steps (group %d, KV tile %d)",
            int(walk_pipe),
            int(tokens),
            int(group),
            int(kv_tile),
        )
    if walk_ring:
        if walk_ring not in (3, 4) or not gathered or walk_pipe:
            raise ValueError(
                "walk_ring (R4XB) must be 3 or 4 and needs the gathered walk without "
                "walk_pipe"
            )
        qa1["walk_ring"] = int(walk_ring)
        # q38 PSTEP-WALKRING engagement marker: one line per trace on every rank
        # (logger.info, not info_once).
        _engagement_log(
            "q38 PSTEP-WALKRING: R4XB walk ring %d traced for %d-row steps (group %d, "
            "KV tile %d, gathered %s)",
            int(walk_ring),
            int(tokens),
            int(group),
            int(kv_tile),
            gathered,
        )

    def walk(max_tokens):
        """(ungated bf16 output in the original row order, whether every union fits)."""
        if max_tokens is None:
            # Every request already starts on a group boundary.
            layout = query, blocks, lengths, table
            back = None
        else:
            req = jnp.searchsorted(starts[1:], jnp.arange(tokens), side="right")
            req = jnp.minimum(req, len(real) - 1)
            positions = jnp.arange(tokens) - starts[req]
            valid = jnp.arange(tokens) < starts[-1]
            slots = jnp.where(valid, offsets[req] + positions, max_tokens)

            if align_gather:
                source, hit = align_gather_source(starts, offsets, max_tokens)

                def align(array, fill):
                    return align_rows_gather(array, fill, source, hit)
            else:

                def align(array, fill):
                    shape = (max_tokens, *array.shape[1:])
                    return (
                        jnp.full(shape, fill, array.dtype)
                        .at[slots]
                        .set(array, mode="drop")
                    )

            layout = (
                align(query, 0),
                align(blocks, -1),
                align(lengths, 0),
                align(table, 0),
            )
            back = jnp.minimum(slots, max_tokens - 1)
        aligned_query, aligned_blocks, aligned_lengths, aligned_table = layout
        compact_pre = None
        from . import (
            qsa_qchain,  # q38 PSTEP-QCHAIN (lazy: no line shift above)
        )

        if compact_reqs and qsa_qchain.engaged(2):
            # q38 PSTEP-QCHAIN E2: the compact pool plan and copy read only the layout's
            # lengths / page rows and the
            # pool, not the selection: traced here, outside the plan-dependent
            # conditionals, they need not wait for
            # the bits plan. The same ops on the same values.
            compact_pre = compact_plan(
                aligned_lengths,
                aligned_table,
                starts if max_tokens is None else offsets,
                group=group,
                reqs=int(compact_reqs),
                tokens_per_entry=page_size,
            )
            compact_pre = (
                *compact_pre,
                compact_copy(
                    cache,
                    compact_pre[0],
                    compact_pre[1],
                    method=compact_copy_method,
                    valid=(
                        compact_valid(
                            aligned_lengths,
                            starts if max_tokens is None else offsets,
                            compact_pre[0],
                            reqs=int(compact_reqs),
                            width=aligned_table.shape[1],
                            tokens_per_entry=page_size,
                        )
                        if token_packed
                        else None
                    ),
                ),
            )
            qsa_qchain.log_engaged(
                2,
                tokens,
                f"compact plan + copy outside the plan conditionals "
                f"(reqs {int(compact_reqs)}, "
                f"layout {'direct' if max_tokens is None else int(max_tokens)})",
            )
        bits, ubits, usize, vlengths = union_bits_plan(
            aligned_blocks,
            aligned_lengths,
            group=group,
            union_cap=union_cap,
            groups_cap=groups_cap,
            ratio=ratio,
            bitset=("sparsecore_plan" if sc_bits_plan else "sparsecore")
            if sc_bitset
            else "tensorcore",
        )
        fits = jnp.max(usize) <= union_cap
        if union_alpha:
            visible = jnp.max(
                ((aligned_lengths + ratio - 1) // ratio).reshape(-1, group), axis=1
            )
            fits &= jnp.all(
                usize.astype(jnp.float32) <= union_alpha * visible.astype(jnp.float32)
            )
        # A group's rows belong to one request: its first row's page row.
        page_rows = aligned_table.reshape(-1, group, aligned_table.shape[1])[:, 0]
        if subgroups:
            ubits_cls, coded, sg_touch = subgroup_plan(
                bits,
                aligned_lengths,
                group=group,
                subgroups=int(subgroups),
                ratio=ratio,
                union_cap=union_cap,
                groups_cap=groups_cap,
                kv_tile=kv_tile,
            )

        def chunk_lists(rows_of_groups, id_order):
            """The gathered walk's list and lengths; under the class walk,
            returns the class-order list and coded lengths with ``id_order``
            kept for the fos=2 guard's re-run."""
            if not subgroups:
                rows_, ids_ = id_order()
                return rows_, ids_, vlengths, {}
            rows_, ids_ = subgroup_list(
                ubits_cls,
                usize,
                rows_of_groups,
                listed=listed,
                ratio=ratio,
                page_size=page_size,
                union_cap=union_cap,
                kv_tile=kv_tile,
                classes=len(subgroup_classes(group // int(subgroups))),
            )
            return (
                rows_,
                ids_,
                coded,
                {
                    "subgroups": int(subgroups),
                    "subgroup_touch": sg_touch,
                    "relist": id_order,
                    "served_vlengths": vlengths,
                },
            )

        def kernel():
            if compact_reqs:
                return compact_or_listed()
            if gathered and subgroups:
                rows, ids, walk_lengths, sg = chunk_lists(
                    page_rows, lambda: listing(page_rows)
                )
                return _gathered_chunks(
                    aligned_query,
                    bits,
                    ubits,
                    usize,
                    walk_lengths,
                    cache,
                    page_rows,
                    rows,
                    ids,
                    gathered=gathered,
                    chunks=int(gather_chunks),
                    growth=float(gather_growth),
                    group=group,
                    union_cap=union_cap,
                    kv_tile=kv_tile,
                    ratio=ratio,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    lean=lean,
                    qk16=qk16,
                    in_place=in_place,
                    **({"lean_gathered": True} if gathered_lean and in_place else {}),
                    **qa1,
                    **flat_kw,
                    **sg,
                )
            ids = None
            if listed == "reference":
                rows, ids = union_gather_list_reference(
                    ubits,
                    usize,
                    page_rows,
                    ratio=ratio,
                    page_size=page_size,
                    union_cap=union_cap,
                    kv_tile=kv_tile,
                )
            elif listed == "sparsecore":
                from .qsa_union_sc_gather import (
                    union_sc_list_pages,
                )

                rows, ids = union_sc_list_pages(
                    ubits,
                    usize,
                    page_rows,
                    ratio=ratio,
                    page_size=page_size,
                    union_cap=union_cap,
                    kv_tile=kv_tile,
                )
            if gathered:
                return _gathered_chunks(
                    aligned_query,
                    bits,
                    ubits,
                    usize,
                    vlengths,
                    cache,
                    page_rows,
                    rows,
                    ids,
                    gathered=gathered,
                    chunks=int(gather_chunks),
                    growth=float(gather_growth),
                    group=group,
                    union_cap=union_cap,
                    kv_tile=kv_tile,
                    ratio=ratio,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    lean=lean,
                    qk16=qk16,
                    in_place=in_place,
                    **({"lean_gathered": True} if gathered_lean and in_place else {}),
                    **qa1,
                    **flat_kw,
                )
            if run_tables:
                # Step 4: run tables + precomputed lines (XLA builders, or the
                # SparseCore kernels).
                if listed == "reference":
                    tables = union_run_tables_xla(
                        rows, ids, ratio=ratio, kv_tile=kv_tile, max_run=max_run
                    )
                    lines = union_lines_reference(
                        bits, ids, ratio=ratio, line_matmul=True
                    )
                else:
                    from .qsa_union_sc_gather import (
                        union_sc_lines,
                        union_sc_run_tables,
                    )

                    tables = union_sc_run_tables(
                        rows, ids, ratio=ratio, kv_tile=kv_tile, max_run=max_run
                    )
                    # one line per rank (the kernel expands lines to keys by a matmul):
                    # a quarter of the
                    # per-token lines' bytes for the SparseCore to write; tiles past the
                    # union's live tiles
                    # (which the kernel never reads) are skipped
                    lines = union_sc_lines(
                        bits,
                        ids,
                        ratio=ratio,
                        line_matmul=True,
                        usize=usize,
                        kv_tile=kv_tile,
                    )
                return union_walk_kernel(
                    aligned_query,
                    bits,
                    ubits,
                    usize,
                    vlengths,
                    cache,
                    page_rows,
                    group=group,
                    union_cap=union_cap,
                    kv_tile=kv_tile,
                    ratio=ratio,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    lean=lean,
                    fast_walk=True,
                    qk16=qk16,
                    run_tables=tables,
                    listed_lines=lines,
                    line_matmul=True,
                )
            return union_walk_kernel(
                aligned_query,
                bits,
                ubits,
                usize,
                vlengths,
                cache,
                page_rows,
                group=group,
                union_cap=union_cap,
                kv_tile=kv_tile,
                ratio=ratio,
                k_scale=k_scale,
                v_scale=v_scale,
                lean=lean,
                fast_walk=True,
                walk_runs=walk_runs,
                qk16=qk16,
                listed=ids,
            )

        def listing(rows_of_groups):
            if listed == "reference":
                return union_gather_list_reference(
                    ubits,
                    usize,
                    rows_of_groups,
                    ratio=ratio,
                    page_size=page_size,
                    union_cap=union_cap,
                    kv_tile=kv_tile,
                )
            from .qsa_union_sc_gather import (
                union_sc_list_pages,
            )

            return union_sc_list_pages(
                ubits,
                usize,
                rows_of_groups,
                ratio=ratio,
                page_size=page_size,
                union_cap=union_cap,
                kv_tile=kv_tile,
            )

        def compact_or_listed():
            # The SparseCore takes at most 16 GiB per tensor: gather from a per-step
            # compact pool of the step's first
            # compact_reqs requests' pages (whole-page copies); a step with more
            # requests takes the listed walk on
            # the full pool, which is the gathered walk bit for bit.
            if compact_pre is None:
                pairs, count, compact_rows, fits_c = compact_plan(
                    aligned_lengths,
                    aligned_table,
                    starts if max_tokens is None else offsets,
                    group=group,
                    reqs=int(compact_reqs),
                    tokens_per_entry=page_size,
                )
            else:
                pairs, count, compact_rows, fits_c, _ = compact_pre

            def compact_branch():
                _COMPACT_RAN.append(int(tokens))  # trace-time record (tests)
                if compact_pre is None:
                    pool_c = compact_copy(
                        cache,
                        pairs,
                        count,
                        method=compact_copy_method,
                        valid=(
                            compact_valid(
                                aligned_lengths,
                                starts if max_tokens is None else offsets,
                                pairs,
                                reqs=int(compact_reqs),
                                width=aligned_table.shape[1],
                                tokens_per_entry=page_size,
                            )
                            if token_packed
                            else None
                        ),
                    )
                else:
                    pool_c = compact_pre[4]
                rows, ids, walk_lengths, sg = chunk_lists(
                    compact_rows, lambda: listing(compact_rows)
                )
                return _gathered_chunks(
                    aligned_query,
                    bits,
                    ubits,
                    usize,
                    walk_lengths,
                    cache,
                    page_rows,
                    rows,
                    ids,
                    gathered=gathered,
                    chunks=int(gather_chunks),
                    growth=float(gather_growth),
                    group=group,
                    union_cap=union_cap,
                    kv_tile=kv_tile,
                    ratio=ratio,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    lean=lean,
                    qk16=qk16,
                    gather_pool=pool_c,
                    in_place=in_place,
                    **({"lean_gathered": True} if gathered_lean and in_place else {}),
                    **qa1,
                    **flat_kw,
                    **sg,
                    **({"token_packed": True} if token_packed else {}),
                )

            def listed_branch():
                _, ids = listing(page_rows)
                return union_walk_kernel(
                    aligned_query,
                    bits,
                    ubits,
                    usize,
                    vlengths,
                    cache,
                    page_rows,
                    group=group,
                    union_cap=union_cap,
                    kv_tile=kv_tile,
                    ratio=ratio,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    lean=lean,
                    fast_walk=True,
                    qk16=qk16,
                    listed=ids,
                )

            return lax.cond(
                fits_c,
                compact_branch,
                listed_branch if not flat_kw else _fl(listed_branch),
            )

        if lazy:

            def served_lazy():
                return _lazy_served(
                    query,
                    blocks,
                    lengths,
                    table,
                    starts,
                    offsets,
                    real,
                    bits,
                    aligned_query.shape[0],
                    cache,
                    group=group,
                    ratio=ratio,
                    kv_heads=kv_heads,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    served_qb=served_qb,
                    served_kt=served_kt,
                    served_qt=served_qt,
                    groups_cap=groups_cap,
                    identity=back is None,
                )

            raw = (
                lax.cond(fits, kernel, served_lazy)
                if not flat
                else lax.cond(fits, _fl(kernel), _fl(served_lazy))
            )
            return (raw if back is None else _rows(raw, back)), jnp.ones((), bool)
        if share_bits:

            def served_aligned():
                # The served call on this very layout (block_sparse_gqa_attention's
                # aligned or padded branch),
                # with the plan's bitset regrouped from 128-row lanes to the served
                # query blocks.
                shared = _served_block_bits(
                    bits,
                    groups_cap=groups_cap,
                    ratio=ratio,
                    served_kt=served_kt,
                    served_qb=served_qb,
                    group=group,
                )
                return bsp.block_sparse_gqa_prefill(
                    aligned_query,
                    aligned_blocks,
                    aligned_lengths,
                    aligned_table,
                    cache,
                    ratio=ratio,
                    kv_heads=kv_heads,
                    query_block=served_qb,
                    kv_tile=served_kt,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    bf16_io=True,
                    **({"query_tile": served_qt} if served_qt else {}),
                    block_bits=shared,
                )

            raw = (
                lax.cond(fits, kernel, served_aligned)
                if not flat
                else lax.cond(fits, _fl(kernel), _fl(served_aligned))
            )
            # Either branch produced this step's ungated output: no outer fallback
            # needed.
            return (raw if back is None else _rows(raw, back)), jnp.ones((), bool)
        raw = (
            lax.cond(fits, kernel, lambda: jnp.zeros(aligned_query.shape, jnp.bfloat16))
            if not flat
            else lax.cond(
                fits,
                _fl(kernel),
                _fl(lambda: jnp.zeros(aligned_query.shape, jnp.bfloat16)),
            )
        )
        return (raw if back is None else _rows(raw, back)), fits

    def _rows(raw, back):
        if not flat:
            return raw[back]
        return _e4_v8(
            raw.reshape(-1, hd)[back], hd
        )  # q38 PSTEP-QCHAIN E4: the row move on [rows, heads * D]

    def skip():
        if flat:
            return jnp.zeros((len(query) // 8, 8, hd), jnp.bfloat16), jnp.zeros(
                (), bool
            )
        return jnp.zeros(query.shape, jnp.bfloat16), jnp.zeros((), bool)

    branches = [functools.partial(walk, n) for n in sizes]
    route = jnp.sum(offsets[-1] > jnp.asarray(sizes[:-1], jnp.int32))
    if tokens % align == 0:
        branches.insert(0, functools.partial(walk, None))
        route = jnp.where(jnp.all(real % align == 0), 0, route + 1)
    branches.append(skip)
    route = jnp.where(jnp.max(lengths) >= min_context, route, len(branches) - 1)
    raw, fits = lax.switch(route, branches)

    def walked():
        return bf16(
            bf16(raw).astype(jnp.float32)
            * bf16(jax.nn.sigmoid(gate.astype(jnp.float32))).astype(jnp.float32)
        )

    def served():
        output, _ = _served_prefill(
            query, gate, blocks, lengths, table, cache, starts, **served_options
        )
        return output

    if flat:
        # q38 PSTEP-QCHAIN E4: walked() on the walk output and the gate in the [rows /
        # 8, 8, heads * D] view of o_proj's
        # 2-D layout; the served call's output and gate are reshaped inside its branch
        # only.
        gate8 = _e4_v8(gate, hd)
        live8 = (lengths > 0).reshape(-1, 8, 1)
        fold = glueb.epi_fold()
        if fold:
            # q38 PSTEP-QGLUE (E4 + G3 composed): GLUEB G3's inner lengths > 0 mask in
            # the flat view, before walked8()'s
            # final RNE (bf16 of 0 is 0: the same bits) and inside served_flat(); no
            # outer select.
            glueb.engaged(
                "G3",
                "union walk output mask folded into walked / served, E4 flat view (%d "
                "rows)",
                int(tokens),
            )

        def walked8():
            x = bf16(raw).astype(jnp.float32) * bf16(
                jax.nn.sigmoid(gate8.astype(jnp.float32))
            ).astype(jnp.float32)
            return bf16(glueb.fold_mask(live8, x) if fold else x)

        def served_flat():
            output, _ = _served_prefill(
                query,
                gate.reshape(query.shape),
                blocks,
                lengths,
                table,
                cache,
                starts,
                **served_options,
            )
            output = _e4_v8(output, hd)
            return glueb.fold_mask(live8, output) if fold else output

        output = lax.cond(fits, walked8, served_flat)
        if fold:
            return output, cache
        return jnp.where(live8, output, 0), cache
    if glueb.epi_fold():
        # q38 PSTEP-GLUEB G3 (VLLM_TPU_QSA_PREFILL_EPI_FOLD, default off): the lengths >
        # 0 mask inside each branch, before
        # walked()'s final RNE (bf16 of 0 is 0, so the same bits), where it fuses into
        # the gate RNE; no outer select.
        glueb.engaged(
            "G3",
            "union walk output mask folded into walked / served (%d rows)",
            int(tokens),
        )
        live = (lengths > 0)[:, None, None]

        def walked_folded():
            return bf16(
                glueb.fold_mask(
                    live,
                    bf16(raw).astype(jnp.float32)
                    * bf16(jax.nn.sigmoid(gate.astype(jnp.float32))).astype(
                        jnp.float32
                    ),
                )
            )

        def served_folded():
            return glueb.fold_mask(live, served())

        return lax.cond(fits, walked_folded, served_folded), cache
    output = lax.cond(fits, walked, served)
    return jnp.where((lengths > 0)[:, None, None], output, 0), cache


# ---------------------------------------------------------------------------
# D2 engagement count (VLLM_TPU_QSA_PREFILL_UNION_COUNT, debug, log-only, outside the
# compile key).
# The union walk runs on a step when (a) union_walk_prefill was traced into the program
# for the step's row count
# (the static dispatch conditions held at trace time) and (b) the step's longest row
# reaches min_context, both known
# on the host, and (c) every query group's union fits union_cap, known only on the
# device. (c) is not observed here,
# so the count is "D2 eligible steps": an upper bound on walk steps, exact when no union
# can exceed the cap (e.g.
# short-context steps such as GSM8K's, whose unions are far below 12,288 groups).
# q38 PSTEP-QSA WALK-FOS: rows of each traced fos=2 guard (tests)
_FOS_GUARD_TRACED = []
# step rows -> min_context, recorded when union_walk_prefill is traced
_WALK_TRACED = {}
_ENGAGEMENT = {"steps": 0, "eligible": 0}


def compact_plan(
    aligned_lengths, aligned_table, bounds, *, group, reqs, tokens_per_entry
):
    """The per-step compact pool for the SparseCore gather (FR4: the SparseCore
    takes at most 16 GiB per tensor, and
    a 60 GiB staging pool makes each pool tensor 32.2 GB).

    Request r < ``reqs`` owns compact pages [r * P, r * P + P) (P = the page-table
    width); its first ``need_r`` pages
    (enough for its longest row) are copied from its page row. Returns ``(pairs,
    count, compact_rows, fits)``:
    ``pairs`` int32[reqs * P, 2] (source page, compact page), the ``count`` live
    copies first; ``compact_rows``
    int32[ngroups, P], each query group's page row in the compact pool (dead groups:
    request 0's); ``fits``: every
    live group belongs to a request below ``reqs`` (else the caller takes the listed
    walk on the full pool).
    ``bounds`` int32[R + 1]: request starts in the layout's rows.
    """
    rows, width = aligned_table.shape
    row_req = jnp.searchsorted(bounds[1:], jnp.arange(rows), side="right").astype(
        jnp.int32
    )
    group_req = row_req.reshape(-1, group)[:, 0]
    group_live = jnp.any((aligned_lengths > 0).reshape(-1, group), axis=1)
    fits = jnp.all(~group_live | (group_req < reqs))
    capped = jnp.where(row_req < reqs, row_req, reqs)
    longest = jax.ops.segment_max(
        aligned_lengths.astype(jnp.int32), capped, num_segments=reqs + 1
    )[:reqs]
    need = jnp.where(
        longest > 0,
        (jnp.maximum(longest, 0) + tokens_per_entry - 1) // tokens_per_entry,
        0,
    )
    first = jnp.clip(
        jnp.pad(bounds, (0, max(0, reqs + 1 - bounds.shape[0])), mode="edge")[:reqs],
        0,
        rows - 1,
    )
    src = aligned_table[first].astype(jnp.int32)  # [reqs, P]: each request's page row
    live = (jnp.arange(width)[None, :] < need[:, None]).reshape(-1)
    dst = jnp.arange(reqs * width, dtype=jnp.int32)
    order = jnp.argsort(~live, stable=True)
    pairs = jnp.stack([src.reshape(-1)[order], dst[order]], axis=1)
    compact_rows = (
        jnp.where(group_live & (group_req < reqs), group_req, 0)[:, None] * width
        + jnp.arange(width, dtype=jnp.int32)[None, :]
    )
    return pairs, jnp.sum(live).astype(jnp.int32), compact_rows, fits


def _compact_copy_kernel(pairs_ref, count_ref, pool_hbm, out_hbm, sem, *, inflight):
    count = count_ref[0]

    def copy(i):
        return pltpu.make_async_copy(
            pool_hbm.at[pairs_ref[i, 0]], out_hbm.at[pairs_ref[i, 1]], sem
        )

    def start(i, carry):
        copy(i).start()

        @pl.when(i >= inflight)
        def _():
            copy(i - inflight).wait()  # a same-size copy: the wait only counts bytes

        return carry

    lax.fori_loop(0, count, start, None)

    def drain(i, carry):
        copy(i).wait()
        return carry

    lax.fori_loop(jnp.maximum(count - inflight, 0), count, drain, None)


COMPACT_COPY_METHODS = ("dma", "vmem", "pipe")


def _compact_copy_vmem_kernel(
    pairs_ref, count_ref, pool_hbm, out_hbm, buf, load_sem, store_sem
):
    """Whole pages staged through two VMEM buffers by DMA only (no vector loads: FP8
    bytes stay exact): load page
    i + 1 while page i is stored."""
    count = count_ref[0]

    def load(i, slot):
        return pltpu.make_async_copy(
            pool_hbm.at[pairs_ref[i, 0]], buf.at[slot], load_sem.at[slot]
        )

    def store(i, slot):
        return pltpu.make_async_copy(
            buf.at[slot], out_hbm.at[pairs_ref[i, 1]], store_sem.at[slot]
        )

    @pl.when(count > 0)
    def _():
        load(0, 0).start()

    def step(i, carry):
        slot = i % 2

        @pl.when(i + 1 < count)
        def _():
            @pl.when(i >= 1)
            def _():
                store(
                    i - 1, 1 - slot
                ).wait()  # the other buffer is free once its store has landed

            load(i + 1, 1 - slot).start()

        load(i, slot).wait()
        store(i, slot).start()
        return carry

    lax.fori_loop(0, count, step, None)

    @pl.when(count >= 2)
    def _():
        store(count - 2, count % 2).wait()

    @pl.when(count >= 1)
    def _():
        store(count - 1, (count - 1) % 2).wait()


def _compact_copy_pipe_kernel(pairs_ref, count_ref, page_ref, out_ref):
    out_ref.bitcast(jnp.uint32)[...] = page_ref.bitcast(jnp.uint32)[
        ...
    ]  # 32-bit words: no FP8 value semantics


_PACK_ROWS = 128
_PACK_ORDER = (0, 1, 2, 3)


def _compact_copy_packed_kernel(
    pairs_ref,
    count_ref,
    valid_ref,
    pool_hbm,
    out_hbm,
    inbuf,
    outbuf,
    load_sem,
    store_sem,
    *,
    page_size,
    dim,
):
    """Whole pages staged through VMEM: load page i + 1 and store page i - 1
    while page i is token-packed."""
    count = count_ref[0]
    lanes = 128
    folds = dim // lanes

    def load(i, slot):
        return pltpu.make_async_copy(
            pool_hbm.at[pairs_ref[i, 0]], inbuf.at[slot], load_sem.at[slot]
        )

    def store(i, slot):
        return pltpu.make_async_copy(
            outbuf.at[slot], out_hbm.at[pairs_ref[i, 1]], store_sem.at[slot]
        )

    def transform(i, slot):
        src = inbuf.at[slot].bitcast(jnp.uint32).reshape(page_size, dim)
        dst = outbuf.at[slot].bitcast(jnp.uint32).reshape(page_size * folds, lanes)
        valid = valid_ref[i]
        groups = _PACK_ROWS // 4

        def chunk(c, carry):
            base = c * _PACK_ROWS
            g = lax.broadcasted_iota(jnp.int32, (groups, dim), 0)
            x = [
                jnp.where(
                    base + 4 * g + j < valid,
                    utils.strided_load(src, base + j, _PACK_ROWS, 4),
                    0,
                )
                for j in range(4)
            ]
            for a in range(4):
                y = None
                for j in range(4):
                    byte = lax.shift_right_logical(
                        x[_PACK_ORDER[j]], jnp.uint32(8 * a)
                    ) & jnp.uint32(255)
                    byte = lax.shift_left(byte, jnp.uint32(8 * j))
                    y = byte if y is None else y | byte
                for f in range(folds):
                    dst[pl.ds((base + a) * folds + f, groups, 4 * folds)] = y[
                        :, f * lanes : (f + 1) * lanes
                    ]
            return carry

        lax.fori_loop(0, page_size // _PACK_ROWS, chunk, None)

    @pl.when(count > 0)
    def _():
        load(0, 0).start()

    def step(i, carry):
        slot = i % 2

        @pl.when(i + 1 < count)
        def _():
            load(i + 1, 1 - slot).start()

        load(i, slot).wait()

        @pl.when(i >= 2)
        def _():
            store(i - 2, slot).wait()

        transform(i, slot)
        store(i, slot).start()
        return carry

    lax.fori_loop(0, count, step, None)

    @pl.when(count >= 2)
    def _():
        store(count - 2, count % 2).wait()

    @pl.when(count >= 1)
    def _():
        store(count - 1, (count - 1) % 2).wait()


def compact_copy_packed_xla(pool, pairs, count, valid):
    """The token-packed compact pool by XLA ops: ``_compact_copy_packed_kernel``'s
    bytes (reference used off TPU where interpret mode cannot store through a
    32-bit bitcast view of an FP8 buffer)."""
    _, page_size, head_axis, packing, dim = pool.shape
    slots = pairs.shape[0]
    tok = jnp.arange(page_size, dtype=jnp.int32)[None, :, None, None, None]
    live = (jnp.arange(slots) < count)[:, None, None, None, None] & (
        tok < valid.astype(jnp.int32)[:, None, None, None, None]
    )
    raw = jnp.where(
        live, lax.bitcast_convert_type(pool[pairs[:, 0]], jnp.uint8), jnp.uint8(0)
    )
    raw = raw.reshape(slots, page_size // 4, 4, packing, dim)[:, :, list(_PACK_ORDER)]
    packed = raw.transpose(0, 1, 3, 2, 4).reshape(
        slots, page_size, head_axis, packing, dim
    )
    return (
        jnp.zeros((slots, page_size, head_axis, packing, dim), pool.dtype)
        .at[pairs[:, 1]]
        .set(lax.bitcast_convert_type(packed, pool.dtype), unique_indices=True)
    )


def compact_valid(aligned_lengths, bounds, pairs, *, reqs, width, tokens_per_entry):
    """int32[pairs]: per compact copy, the tokens of its page below its
    request's longest row (0..tokens_per_entry)."""
    rows = aligned_lengths.shape[0]
    row_req = jnp.searchsorted(bounds[1:], jnp.arange(rows), side="right").astype(
        jnp.int32
    )
    capped = jnp.where(row_req < reqs, row_req, reqs)
    longest = jax.ops.segment_max(
        aligned_lengths.astype(jnp.int32), capped, num_segments=reqs + 1
    )[:reqs]
    dst = pairs[:, 1].astype(jnp.int32)
    req = jnp.minimum(dst // width, reqs - 1)
    return jnp.clip(
        jnp.maximum(longest[req], 0) - (dst % width) * tokens_per_entry,
        0,
        tokens_per_entry,
    ).astype(jnp.int32)


def compact_copy(pool, pairs, count, *, inflight=8, method="vmem", valid=None):
    """The compact pool: ``pool[pairs[i, 0]]`` copied to page ``pairs[i, 1]`` for
    the first ``count`` pairs; other
    pages are left unwritten (the list never points at them). Every method moves
    bytes exactly (no FP8 conversion):

    ``dma``: whole-page HBM-to-HBM DMAs, ``inflight`` at a time (i2b bench: about
    0.095 ms per 3.28 MB page);
    ``vmem``: whole pages staged through two VMEM buffers, DMA only, a dynamic loop
    over the live pages;
    ``pipe``: a Pallas pipeline over all slots (one page per step, copied as 32-bit
    words); slots past ``count``
    repeat the last live page's indices, so the pipeline fetches and writes nothing
    new for them.
    """
    if method not in COMPACT_COPY_METHODS:
        raise ValueError(
            f"compact copy method {method!r} is not one of {COMPACT_COPY_METHODS}"
        )
    pages, page_size, head_axis, packing, dim = pool.shape
    slots = pairs.shape[0]
    out_shape = jax.ShapeDtypeStruct(
        (slots, page_size, head_axis, packing, dim), pool.dtype
    )
    page_bytes = page_size * head_axis * packing * dim * jnp.dtype(pool.dtype).itemsize
    operands = (pairs.astype(jnp.int32), count.reshape(1).astype(jnp.int32), pool)
    if valid is not None:
        if (
            head_axis != 1
            or packing != 4
            or jnp.dtype(pool.dtype).itemsize != 1
            or page_size % _PACK_ROWS
            or dim % 128
        ):
            raise ValueError(
                "the token-packed copy needs an FP8 pool of [pages, rows, 1, 4, D] "
                "with whole 128-row steps"
            )
        if jax.default_backend() != "tpu":
            return compact_copy_packed_xla(pool, pairs, count, valid)
        return pl.pallas_call(
            functools.partial(
                _compact_copy_packed_kernel, page_size=page_size, dim=dim
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=3,
                grid=(1,),
                in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
                out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
                scratch_shapes=[
                    pltpu.VMEM((2, page_size, head_axis, packing, dim), pool.dtype),
                    pltpu.VMEM((2, page_size, head_axis, packing, dim), pool.dtype),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
            ),
            out_shape=out_shape,
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=int(4 * page_bytes + (16 << 20))
            ),
            name="qsa_union_compact_pool_packed",
        )(operands[0], operands[1], valid.astype(jnp.int32), pool)
    if method == "dma":
        return pl.pallas_call(
            functools.partial(_compact_copy_kernel, inflight=int(inflight)),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(1,),
                in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
                out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
                scratch_shapes=[pltpu.SemaphoreType.DMA],
            ),
            out_shape=out_shape,
            name="qsa_union_compact_pool",
        )(*operands)
    if method == "vmem":
        return pl.pallas_call(
            _compact_copy_vmem_kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(1,),
                in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
                out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
                scratch_shapes=[
                    pltpu.VMEM((2, page_size, head_axis, packing, dim), pool.dtype),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
            ),
            out_shape=out_shape,
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=int(2 * page_bytes + (16 << 20))
            ),
            name="qsa_union_compact_pool_vmem",
        )(*operands)

    def live(i, pairs_ref, count_ref):
        return jnp.minimum(i, jnp.maximum(count_ref[0] - 1, 0))

    block = (1, page_size, head_axis, packing, dim)
    return pl.pallas_call(
        _compact_copy_pipe_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(slots,),
            in_specs=[
                pl.BlockSpec(
                    block, lambda i, pr, cr: (pr[live(i, pr, cr), 0], 0, 0, 0, 0)
                )
            ],
            out_specs=pl.BlockSpec(
                block, lambda i, pr, cr: (pr[live(i, pr, cr), 1], 0, 0, 0, 0)
            ),
        ),
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=int(4 * page_bytes + (16 << 20))
        ),
        name="qsa_union_compact_pool_pipe",
    )(*operands)


def gather_chunk_bounds(ngroups, chunks, growth=1.0):
    """[(g0, g1)]: the gathered walk's chunks of whole query groups, in order,
    covering [0, ngroups) once.

    ``growth`` 1 (default): ``ceil(ngroups / chunks)`` groups per chunk (the last
    ones may be shorter or absent).
    ``growth`` > 1: ``min(chunks, ngroups)`` chunks, chunk k about ``growth**k``
    times chunk 0 (at least 1 group each),
    so the first gather, which the TensorCore waits for, is small, and each later
    gather hides under the walk of
    the chunk before it while ``growth`` stays below the walk-to-gather time ratio
    per group (i1x xprof at TP1:
    1.085 ms walk against about 0.6 ms gather per K = 8 chunk, so about 1.8).
    """
    if growth == 1.0:
        per = -(-ngroups // chunks)
        return [
            (k * per, min(ngroups, (k + 1) * per))
            for k in range(chunks)
            if k * per < ngroups
        ]
    n = min(chunks, ngroups)
    weights = [growth**k for k in range(n)]
    total = sum(weights)
    cuts, acc = [0], 0.0
    for k in range(n - 1):
        acc += weights[k]
        cuts.append(
            min(
                max(int(round(ngroups * acc / total)), cuts[-1] + 1),
                ngroups - (n - 1 - k),
            )
        )
    cuts.append(ngroups)
    return list(zip(cuts[:-1], cuts[1:]))


def lse_rows(lse, group, subgroups=0):
    """The walk kernel's lse output [groups, kv_heads, q_heads_per_kv * group] as
    [groups * group, query heads] (the output's
    head order: kv head * q_heads_per_kv + q head). With ``subgroups`` = S, the
    input shape is [groups * group // S, kv_heads, q_heads_per_kv * S]."""
    if subgroups:
        nsub = group // subgroups
        rows, kv_heads, width = lse.shape
        qh = width // subgroups
        lse = (
            lse.reshape(rows // nsub, nsub, kv_heads, qh, subgroups)
            .transpose(0, 2, 3, 1, 4)
            .reshape(rows // nsub, kv_heads, qh * group)
        )
    ngroups, kv_heads, width = lse.shape
    qh = width // group
    return (
        lse.reshape(ngroups, kv_heads, qh, group)
        .transpose(0, 3, 1, 2)
        .reshape(ngroups * group, kv_heads * qh)
    )


def _gathered_chunks(
    query,
    bits,
    ubits,
    usize,
    vlengths,
    cache,
    page_rows,
    rows,
    ids,
    *,
    gathered,
    chunks,
    group,
    union_cap,
    kv_tile,
    ratio,
    k_scale,
    v_scale,
    lean,
    qk16,
    growth=1.0,
    gather_pool=None,
    in_place=False,
    lean_gathered=False,
    mask_view=False,
    vguard_lean=False,
    walk_pipe=False,
    dot16=False,
    vguard_none=False,
    bf16_softmax=False,
    fos=0,
    lean_tile=False,
    row_strips=0,
    remat_max=False,
    flat_out=False,
    walk_ring=0,
    subgroups=0,
    subgroup_touch=None,
    relist=None,
    served_vlengths=None,
    token_packed=False,
):
    """``union_walk_prefill(gathered=...)``: per chunk of whole query groups, gather
    the chunk's union tiles from
    the list (``rows``/``ids``), then run the walk-free kernel on them; outputs
    concatenated in group order.
    ``flat_out`` (q38 PSTEP-QCHAIN E4): the output is [rows, heads * D]."""
    ngroups = ubits.shape[0]
    rows_sg, ids_sg, vlengths_sg = rows, ids, vlengths
    source = (
        cache if gather_pool is None else gather_pool
    )  # the gather's pool (``rows`` index it); the kernel reads tiles
    # in_place (VLLM_TPU_QSA_PREFILL_UNION_IN_PLACE): the walk reads the plan's queries
    # and lengths in place (a static
    # chunk offset) instead of from per-chunk sliced copies and stages no unused bitset
    # block; the SparseCore gather
    # reads the plan's bits in place too (the XLA reference gather keeps its slice).
    # Bitwise the sliced form.
    in_place = bool(in_place)
    # lean_gathered (VLLM_TPU_QSA_PREFILL_UNION_GATHERED_LEAN, with in_place): the
    # in-place gathered walk takes no union
    # words and no page rows, which it never reads
    # (union_walk_kernel(lean_gathered=True)). Bitwise the in-place walk.
    if lean_gathered and not in_place:
        raise ValueError("lean_gathered needs in_place")
    qa1 = {
        **({"mask_view": True} if mask_view else {}),
        **({"vguard_lean": True} if vguard_lean else {}),
        **({"walk_pipe": int(walk_pipe)} if walk_pipe else {}),
        **({"dot16": True} if dot16 else {}),
        **({"vguard_none": True} if vguard_none else {}),
        **({"bf16_softmax": True} if bf16_softmax else {}),
        **({"fos": int(fos)} if fos else {}),
        **({"lean_tile": True} if lean_tile else {}),
        **({"row_strips": int(row_strips)} if row_strips else {}),
        **({"remat_max": True} if remat_max else {}),
    }
    # R4XB: every walk call of the chunk loop, the fos=2 guard's exact re-run included
    # (``served`` keeps it)
    if walk_ring:
        qa1["walk_ring"] = int(walk_ring)
    if token_packed:
        qa1["token_packed"] = True
    from . import (
        qsa_qchain,  # q38 PSTEP-QCHAIN (lazy: no line shift above)
    )

    walk_out = in_place and lean_gathered and qsa_qchain.engaged(4)
    if flat_out and not walk_out:
        raise ValueError(
            "flat_out (q38 PSTEP-QCHAIN E4) needs the in-place lean gathered walk with "
            "E4 engaged"
        )

    if (
        subgroups and not (walk_out or (in_place and lean_gathered))
    ) or bool(subgroups) != (relist is not None):
        raise ValueError(
            "subgroups (PREFQSA2 class walk) needs the in-place lean gathered walk "
            "and the id-order relist"
        )

    def run(qa, sg=False):
        """The chunk loop with walk options ``qa``: (outputs, per-row lse or None)."""
        emit = bool(qa.get("emit_lse"))
        outs, lses = [], []
        if subgroups and not sg:
            rows, ids = relist()
            vlengths_ = served_vlengths
        else:
            rows, ids = rows_sg, ids_sg
            vlengths_ = vlengths_sg

        def sgk(sl):
            return (
                {"subgroups": int(subgroups), "subgroup_touch": subgroup_touch[sl]}
                if sg
                else {}
            )

        split = int(subgroups) if sg else 0
        if walk_out:
            # q38 PSTEP-QCHAIN E4: every chunk writes its rows in place into one output
            # (and lse) buffer; no concatenate.
            buf_o = buf_l = None
            for g0, g1 in gather_chunk_bounds(ngroups, chunks, growth):
                sl = slice(g0, g1)
                if gathered == "sparsecore":
                    from .qsa_union_sc_gather import (
                        union_sc_gather,
                    )

                    tiles = union_sc_gather(
                        source,
                        bits,
                        rows[sl],
                        ids[sl],
                        ratio=ratio,
                        line_matmul=True,
                        usize=usize[sl],
                        kv_tile=kv_tile,
                        bits_group_offset=g0,
                    )
                else:
                    tiles = union_gather_reference(
                        source,
                        bits[sl],
                        rows[sl],
                        ids[sl],
                        ratio=ratio,
                        line_matmul=True,
                    )
                res = union_walk_kernel(
                    query,
                    None,
                    None,
                    usize[sl],
                    vlengths_,
                    cache,
                    None,
                    group=group,
                    union_cap=union_cap,
                    kv_tile=kv_tile,
                    ratio=ratio,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    lean=lean,
                    fast_walk=True,
                    qk16=qk16,
                    line_matmul=True,
                    gathered=tiles,
                    group_offset=g0,
                    lean_gathered=True,
                    inplace_out=(ngroups, buf_o, buf_l),
                    **({"flat_out": True} if flat_out else {}),
                    **qa,
                    **sgk(sl),
                )
                buf_o, buf_l = res if emit else (res, None)
            qsa_qchain.log_engaged(
                4,
                ngroups * group,
                f"walk chunks written in place ({int(ngroups)} groups, "
                f"lse {int(emit)}, flat {int(bool(flat_out))})",
            )
            return buf_o, (lse_rows(buf_l, group, split) if emit else None)
        for g0, g1 in gather_chunk_bounds(ngroups, chunks, growth):
            sl, rs = slice(g0, g1), slice(g0 * group, g1 * group)
            if gathered == "sparsecore":
                from .qsa_union_sc_gather import (
                    union_sc_gather,
                )

                tiles = union_sc_gather(
                    source,
                    bits if in_place else bits[sl],
                    rows[sl],
                    ids[sl],
                    ratio=ratio,
                    line_matmul=True,
                    usize=usize[sl],
                    kv_tile=kv_tile,
                    **({"bits_group_offset": g0} if in_place else {}),
                )
            else:
                tiles = union_gather_reference(
                    source, bits[sl], rows[sl], ids[sl], ratio=ratio, line_matmul=True
                )
            if in_place and lean_gathered:
                res = union_walk_kernel(
                    query,
                    None,
                    None,
                    usize[sl],
                    vlengths_,
                    cache,
                    None,
                    group=group,
                    union_cap=union_cap,
                    kv_tile=kv_tile,
                    ratio=ratio,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    lean=lean,
                    fast_walk=True,
                    qk16=qk16,
                    line_matmul=True,
                    gathered=tiles,
                    group_offset=g0,
                    lean_gathered=True,
                    **qa,
                    **sgk(sl),
                )
                outs.append(res[0] if emit else res)
                lses.append(res[1] if emit else None)
                continue
            if in_place:
                res = union_walk_kernel(
                    query,
                    None,
                    ubits[sl],
                    usize[sl],
                    vlengths_,
                    cache,
                    page_rows[sl],
                    group=group,
                    union_cap=union_cap,
                    kv_tile=kv_tile,
                    ratio=ratio,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    lean=lean,
                    fast_walk=True,
                    qk16=qk16,
                    line_matmul=True,
                    gathered=tiles,
                    group_offset=g0,
                    **qa,
                )
                outs.append(res[0] if emit else res)
                lses.append(res[1] if emit else None)
                continue
            res = union_walk_kernel(
                query[rs],
                bits[sl],
                ubits[sl],
                usize[sl],
                vlengths_[rs],
                cache,
                page_rows[sl],
                group=group,
                union_cap=union_cap,
                kv_tile=kv_tile,
                ratio=ratio,
                k_scale=k_scale,
                v_scale=v_scale,
                lean=lean,
                fast_walk=True,
                qk16=qk16,
                line_matmul=True,
                gathered=tiles,
                **qa,
            )
            outs.append(res[0] if emit else res)
            lses.append(res[1] if emit else None)
        return jnp.concatenate(outs, axis=0), (
            lse_rows(jnp.concatenate(lses, axis=0), group, split) if emit else None
        )

    if qa1.get("fos") == 2:
        # WALK-FOS V2 guard (port of MM HUNT-ATTN L-A V2's, credited): a static offset
        # of 0 is exact while every live row's
        # logits stay inside the exp range. A live row whose lse is non-finite or
        # outside (-80, 80) (overflow, near-overflow
        # of the f32 mass or accumulator, or lost mass) re-runs the whole call on the
        # served walk, so V2 never returns a
        # non-finite or empty row. ``vlengths`` holds the plan's rows in group order
        # (the outputs' rows).
        out, lse = run(dict(qa1, emit_lse=True), sg=bool(subgroups))
        live = (vlengths if in_place else vlengths[: out.shape[0]])[: out.shape[0]] > 0
        bad = jnp.any(live[:, None] & ~((lse > -80.0) & (lse < 80.0)))
        served = {
            k: v
            for k, v in qa1.items()
            if k not in ("bf16_softmax", "fos", "lean_tile")
        }
        _FOS_GUARD_TRACED.append(int(out.shape[0]))  # trace-time record (tests)
        if flat_out:
            # q38 PSTEP-QCHAIN E4: [rows / 8, 8, heads * D], the walk's own (8,
            # 128)-tiled bytes (a bitcast), so XLA keeps
            # the post-walk conditionals and merges on that tiling instead of retiling a
            # 2-D array to (16, 128).
            return _e4_v8(lax.cond(bad, lambda: run(served)[0], lambda: out))
        return lax.cond(bad, lambda: run(served)[0], lambda: out)
    if flat_out:
        return _e4_v8(run(qa1)[0])
    return run(qa1)[0]


def _e4_v8(x, width=None):
    """q38 PSTEP-QCHAIN E4: a [rows, width] or [rows, heads, D] array as the [rows /
    8, 8, width] view (a view already in
    that form passes through). ``width`` defaults to a 2-D array's last dim."""
    if width is None:
        if x.ndim != 2:
            raise ValueError("_e4_v8 needs the width of a 3-D array")
        width = x.shape[1]
    if x.ndim == 3 and tuple(x.shape[1:]) == (8, width):
        return x
    return x.reshape(x.shape[0] // 8, 8, width)


def align_gather_source(starts, offsets, max_tokens):
    """PA-0 (q38 QA-1, ``union_walk_prefill(align_gather=True)``): the inverse of
    the walk layout's row scatter.

    The scatter puts row ``t`` of request ``r`` (``starts[r] <= t < starts[r + 1]``)
    at aligned slot
    ``offsets[r] + t - starts[r]`` and drops rows past ``starts[-1]``; every other
    slot keeps the fill. Here each
    aligned slot ``s < max_tokens`` finds its request ``r`` (the first with
    ``offsets[r + 1] > s``; empty requests
    are skipped) and position ``p = s - offsets[r]``; it holds row ``starts[r] + p``
    when ``r`` is a request and
    ``p < starts[r + 1] - starts[r]``, else the fill. Returns ``(source
    int32[max_tokens], hit bool[max_tokens])``.
    """
    real = starts[1:] - starts[:-1]
    slot = jnp.arange(max_tokens, dtype=jnp.int32)
    slot_req = jnp.searchsorted(offsets[1:], slot, side="right")
    slot_req_c = jnp.minimum(slot_req, real.shape[0] - 1)
    slot_pos = slot - offsets[slot_req_c]
    hit = (slot_req < real.shape[0]) & (slot_pos < real[slot_req_c])
    return jnp.where(hit, starts[slot_req_c] + slot_pos, 0).astype(jnp.int32), hit


def align_rows_gather(array, fill, source, hit):
    """``array``'s rows at ``source`` where ``hit``, else ``fill``: the scatter's
    aligned array, bit for bit."""
    taken = jnp.take(array, source, axis=0, mode="clip")  # every source is in bounds
    return jnp.where(
        hit.reshape((-1,) + (1,) * (array.ndim - 1)),
        taken,
        jnp.asarray(fill, array.dtype),
    )


# step rows -> (walk layout alignment, lazy_share), recorded at trace time (tests)
_WALK_ALIGN = {}
_COMPACT_RAN = []  # step rows of each compact-pool branch traced (tests)


def _served_words(*, groups_cap, ratio, served_kt):
    """The served kernel's bitset word count."""
    kv_tiles = -(-groups_cap * ratio // served_kt)
    return -(-(kv_tiles * (served_kt // (ratio * 32))) // 128) * 128


def _compact_bits(bits, *, words_s, group):
    """The plan's bitset cut to the served word count and the group's own lanes:
    [groups, words_s, group]."""
    shared = bits[:, : min(words_s, bits.shape[1]), :group]
    if words_s > shared.shape[1]:
        shared = jnp.pad(shared, ((0, 0), (0, words_s - shared.shape[1]), (0, 0)))
    return shared


def _served_block_bits(bits, *, groups_cap, ratio, served_kt, served_qb, group):
    """The plan's bitset ([groups, words, 128], a group's rows on lanes 0..group-1)
    as the served kernel's
    ``block_bits``: its word count, with served_qb // group consecutive groups side
    by side per served block."""
    words_s = _served_words(groups_cap=groups_cap, ratio=ratio, served_kt=served_kt)
    shared = bits[:, : min(words_s, bits.shape[1])]
    if words_s > shared.shape[1]:
        shared = jnp.pad(shared, ((0, 0), (0, words_s - shared.shape[1]), (0, 0)))
    per = served_qb // group
    return (
        shared[:, :, :group]
        .reshape(-1, per, words_s, group)
        .transpose(0, 2, 1, 3)
        .reshape(-1, words_s, served_qb)
    )


def _lazy_served(
    query,
    blocks,
    lengths,
    table,
    starts,
    offsets,
    real,
    bits,
    layout_rows,
    cache,
    *,
    group,
    ratio,
    kv_heads,
    k_scale,
    v_scale,
    served_qb,
    served_kt,
    served_qt,
    groups_cap,
    identity=False,
):
    """``union_walk_prefill(lazy_share=True)``'s fallback: the served call on a
    served-aligned layout built here,
    with the walk plan's bitset (one block per group of the group-aligned layout)
    moved to that layout's groups
    and regrouped to served blocks; returns the ungated output in the group-aligned
    layout's row order.

    Both layouts start each request on a group boundary with its rows in order, so a
    group's rows sit on the same
    lanes in both; the served layout's extra padding groups get no bits (padding
    rows select nothing).

    ``identity`` (the walk ran on the original rows): when every request is also
    served-aligned, the original rows
    are the served layout, so the served call runs on them directly with the plan's
    bitset regrouped, as share_bits
    does (i1u, M: building the padded layout there cost +1.28 ms on an aligned step).
    """
    tokens = query.shape[0]
    nreq = starts.shape[0] - 1
    s_padded = (real + served_qb - 1) // served_qb * served_qb
    s_off = jnp.concatenate(
        (jnp.zeros((1,), jnp.int32), jnp.cumsum(s_padded).astype(jnp.int32))
    )
    s_bucket = (tokens + served_qb - 1) // served_qb * served_qb
    s_worst = (tokens + (served_qb - 1) * nreq + served_qb - 1) // served_qb * served_qb
    s_spare = min(s_bucket + bsp.SPARE_QUERY_BLOCKS * served_qb, s_worst)
    ngroups_g = layout_rows // group
    row0 = jnp.arange(ngroups_g, dtype=jnp.int32) * group
    g_req = jnp.minimum(jnp.searchsorted(offsets[1:], row0, side="right"), nreq - 1)
    g_local = (row0 - offsets[g_req]) // group
    g_live = row0 < offsets[-1]
    t = jnp.arange(layout_rows, dtype=jnp.int32)
    t_req = jnp.minimum(jnp.searchsorted(offsets[1:], t, side="right"), nreq - 1)
    t_pos = t - offsets[t_req]
    t_live = (t < offsets[-1]) & (t_pos < real[t_req])
    o = jnp.arange(tokens)
    o_req = jnp.minimum(jnp.searchsorted(starts[1:], o, side="right"), nreq - 1)
    o_live = o < starts[-1]

    def run(size):
        slots = jnp.where(o_live, s_off[o_req] + o - starts[o_req], size)

        def place(array, fill):
            return (
                jnp.full((size, *array.shape[1:]), fill, array.dtype)
                .at[slots]
                .set(array, mode="drop")
            )

        # Each plan group straight into its served block's lane slot, only its own lanes
        # and the served words
        # (i1v, M: the zero-filled 128-lane scatter plus the regroup cost +0.31-0.68 ms
        # on misaligned fallbacks).
        per = served_qb // group
        target = jnp.where(g_live, s_off[g_req] // group + g_local, size // group)
        words_s = _served_words(groups_cap=groups_cap, ratio=ratio, served_kt=served_kt)
        served_bits = (
            jnp.zeros((size // served_qb, words_s, per, group), bits.dtype)
            .at[target // per, :, target % per, :]
            .set(_compact_bits(bits, words_s=words_s, group=group), mode="drop")
        )
        out = bsp.block_sparse_gqa_prefill(
            place(query, 0),
            place(blocks, -1),
            place(lengths, 0),
            place(table, 0),
            cache,
            ratio=ratio,
            kv_heads=kv_heads,
            query_block=served_qb,
            kv_tile=served_kt,
            k_scale=k_scale,
            v_scale=v_scale,
            bf16_io=True,
            **({"query_tile": served_qt} if served_qt else {}),
            block_bits=served_bits.reshape(size // served_qb, words_s, served_qb),
        )
        back = jnp.where(t_live, s_off[t_req] + t_pos, 0)
        return jnp.where(t_live[:, None, None], out[back], 0).astype(jnp.bfloat16)

    def padded():
        if s_spare == s_worst:
            return run(s_worst)
        return lax.cond(
            s_off[-1] <= s_spare, lambda: run(s_spare), lambda: run(s_worst)
        )

    if not (identity and layout_rows == tokens and tokens % served_qb == 0):
        return padded()

    def direct():
        out = bsp.block_sparse_gqa_prefill(
            query,
            blocks,
            lengths,
            table,
            cache,
            ratio=ratio,
            kv_heads=kv_heads,
            query_block=served_qb,
            kv_tile=served_kt,
            k_scale=k_scale,
            v_scale=v_scale,
            bf16_io=True,
            **({"query_tile": served_qt} if served_qt else {}),
            block_bits=_served_block_bits(
                bits,
                groups_cap=groups_cap,
                ratio=ratio,
                served_kt=served_kt,
                served_qb=served_qb,
                group=group,
            ),
        )
        return out.astype(jnp.bfloat16)

    return lax.cond(jnp.all(real % served_qb == 0), direct, padded)


# (step rows, group, served query block, served KV tile): share_bits skipped, warned
# once
_SHARE_BITS_SKIPPED = set()


def _share_bits_skip_log(message, *args):
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).warning(message, *args)


def _engagement_log(message, *args):
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).info(message, *args)


def count_union_walk_step(tokens: int, longest: int, every: int) -> bool:
    """Count one prefill step on the host; log every ``every`` steps. Returns
    whether the step is D2 eligible."""
    _ENGAGEMENT["steps"] += 1
    min_context = _WALK_TRACED.get(int(tokens))
    eligible = min_context is not None and int(longest) >= min_context
    if eligible:
        _ENGAGEMENT["eligible"] += 1
    if every and _ENGAGEMENT["steps"] % every == 0:
        _engagement_log(
            "QSA union walk (D2) eligible steps: %d of %d prefill steps on this stage "
            "process "
            "(eligible = walk compiled for the step's row count and longest row >= min "
            "context; the device-side "
            "union-cap fallback is not observed; walk calls = eligible steps x QSA FA "
            "layers on the stage)",
            _ENGAGEMENT["eligible"],
            _ENGAGEMENT["steps"],
        )
    return eligible
