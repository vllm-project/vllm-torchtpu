# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Google LLC
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CSA2 attention with ragged query tiles and a four-buffer carry-PV pipeline."""

import functools
import math
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v41.cost_estimates import latency_cost_estimate

# The decode-step call's measured time and the row counts it covers.
_DECODE_CALL_US = 4.4
_DECODE_MAX_TOKENS = 64
# Up to this many query rows a call runs every tile through the one-tile loop
# instead of compiling the four-tile steady body as well: such calls rarely
# have the 9+ tiles a four-tile group needs, and its code (four more copies
# of the tile body) is half the kernel's instructions.
_ONE_TILE_LOOP_MAX_TOKENS = 32
# ``stage``: concurrent row-chunk copies (one large descriptor moves ~2 TB/s,
# a few in flight ~3 TB/s), each yielding to the attention's own copies.
STAGE_CHUNKS = 8
STAGE_PRIORITY = 1
# A decode call's scratch is ~14 MiB (bq 6). At the default scoped VMEM a
# 16 MiB staged head no longer fits beside the call: XLA evicts it to HBM and
# copies it back (deviceless tpu7x compile, 16 rows).
STAGE_VMEM_LIMIT_BYTES = 24 * 1024**2


class _UniformTiles:
    # Metadata-only view used after the uniform-boundary guard has passed.
    def __init__(self, bq):
        self.bq = bq


def _fill_query_tiles(starts, tiles, total_tokens, bq):
    """Tile the request rows; padding rows from starts[B] onward get no tile."""
    batch = starts.shape[0] - 1
    padding = _padding_start(starts, total_tokens)

    def request_body(carry):
        request, first, begin = carry
        following = starts[request + 1]
        end = jnp.minimum(following, padding)
        count = pl.cdiv(jnp.maximum(end - begin, 0), bq)

        def tile_body(local, unused):
            offset = begin + local * bq
            tile = (first + local) * 3
            tiles[tile] = request
            tiles[tile + 1] = offset
            tiles[tile + 2] = jnp.minimum(bq, end - offset)
            return None

        lax.fori_loop(0, count, tile_body, None)
        return request + 1, first + count, following

    # Boundaries never decrease, so the requests after the first one that
    # starts at the padding are empty: a decode bucket's unused slots cost
    # no loop iterations.
    _, count, _ = lax.while_loop(
        lambda carry: (carry[0] < batch) & (carry[2] < padding),
        request_body,
        (jnp.int32(0), jnp.int32(0), starts[0]),
    )
    return count


def _padding_start(starts, total_tokens):
    # Rows past the bucket are never tiled or zeroed, whatever starts[B] holds.
    return jnp.clip(starts[starts.shape[0] - 1], 0, total_tokens)


def build_query_tiles(
    starts: jax.Array, total_tokens: int, bq: int
) -> tuple[jax.Array, jax.Array]:
    capacity = min(total_tokens, pl.cdiv(total_tokens, bq) + starts.shape[0] - 1)
    tiles = jax.new_ref(jnp.zeros(capacity * 3, jnp.int32))
    count = _fill_query_tiles(starts, tiles, total_tokens, bq)
    return tiles[...].reshape(capacity, 3), count


def _tile_field(tiles, tile, column):
    if isinstance(tiles, _UniformTiles):
        return (tile, tile * tiles.bq, tiles.bq)[column]
    if len(tiles.shape) == 1:
        return tiles[tile * 3 + column]
    return tiles[tile, column]


def swa_window(tile, tiles, positions, pages, bounds, *, page_size, non_causal):
    request, start, count = (
        _tile_field(tiles, tile, 0),
        _tile_field(tiles, tile, 1),
        _tile_field(tiles, tile, 2),
    )
    active = request < pages.shape[0]
    request = jnp.minimum(request, pages.shape[0] - 1)
    position = positions[start]
    left = bounds[request, 0] if non_causal else jnp.maximum(0, position - 127)
    right = bounds[request, 1] if non_causal else position + count
    anchor = left // page_size * page_size
    left = jnp.maximum(left, pages[request, 1])
    return position, left, jnp.where(active, right, left), anchor


class _PageCopy:
    """Copy one SWA page from the bank that holds it into a shared target."""

    def __init__(self, sources, target, sem, owner):
        self.sources, self.target, self.sem, self.owner = sources, target, sem, owner

    def _copy(self, source):
        return pltpu.make_async_copy(source, self.target, self.sem)

    def start(self):
        if len(self.sources) == 1:
            self._copy(self.sources[0]).start()
            return
        for owner, source in enumerate(self.sources):
            pl.when(self.owner == owner)(self._copy(source).start)

    def wait(self):
        # Each bank's copy moves the same bytes into the same target.
        self._copy(self.sources[0]).wait()


def _swa_window_compact(
    tile, tiles, positions, pages, bounds, *, page_size, non_causal
):
    request, start, count = (
        _tile_field(tiles, tile, 0),
        _tile_field(tiles, tile, 1),
        _tile_field(tiles, tile, 2),
    )
    active = True if isinstance(tiles, _UniformTiles) else request < pages.shape[1]
    request = (
        request
        if isinstance(tiles, _UniformTiles)
        else jnp.minimum(request, pages.shape[1] - 1)
    )
    position = positions[start]
    left = bounds[request * 2] if non_causal else jnp.maximum(0, position - 127)
    right = bounds[request * 2 + 1] if non_causal else position + count
    anchor = left // page_size * page_size
    left = jnp.maximum(left, pages[1, request])
    return position, left, jnp.where(active, right, left), anchor


def _csa2_kernel_impl(
    # Scalars (SMEM copies, see _load_scalars)
    plan_ref,  # [B+1], request boundaries
    positions_ref,
    lengths_ref,
    pages_ref,
    bounds_ref,
    # Inputs
    q_hbm,  # [T', H, 512], BF16; this call's T queries start at query_offset
    kv_hbm,  # [T, 512, 128], INT32, or None for SWA-only attention
    scales_hbm,
    swa_hbm,
    sink_ref,
    rope_hbm,
    # Aliased owners (owners == "aliased"), outputs, then scratch
    *refs,
    scale: float,
    non_causal: bool,
    query_offset: int,
    owners: str,
    uniform_tiles: bool,
    accumulators,
) -> None:
    """Persistent attention with one steady tile body and rotating buffers.

    Output rows land at query_offset onward. With ``owners`` "new" or
    "aliased", the main KV rows are also copied to the matching rows of the
    [T', 512, 128] output, which "aliased" updates in place. Padding rows
    (from starts[B] on) are zeroed in the attention output and unspecified in
    the KV output.
    """
    if owners == "aliased":
        _, _, out_hbm, kv_out_hbm, *scratch = refs
    elif owners == "new":
        out_hbm, kv_out_hbm, *scratch = refs
    else:
        out_hbm, *scratch = refs
        kv_out_hbm = None
    (
        q_buf,  # [4, bq, H, 512], BF16
        kv_buf,
        input_sems,
        scales_buf,
        rope_buf,
        rope_saved,
        swa_buf,
        outputs,
        decoded,
        swa_work,
        swa_scores,
        main_p,
        swa_p,
        inverses,
        pv_raw,
        swa_sems,
        output_sems,
        kv_sem,
        tile_scratch,
        zeros,  # [bq, H, 512], BF16; None with fixed tiles
        padding_sem,
    ) = scratch
    tokens, heads = positions_ref.shape[0], q_hbm.shape[1]
    bq = q_buf.shape[1]
    batch = pages_ref.shape[1]
    rows_per_token = 2 if swa_hbm[0].dtype == jnp.int32 else 1
    cache_page_size = swa_hbm[0].shape[1] // rows_per_token
    page_size = swa_buf.shape[-2] // rows_per_token
    num_pages = 256 // page_size
    tile_capacity = tile_scratch.shape[0] // 3
    fixed_tiles = uniform_tiles or (batch == 1 and tokens % bq == 0)
    resident_metadata = rope_buf is None
    has_main = kv_hbm is not None
    tiles_ref = tile_scratch
    if uniform_tiles:
        count = tokens // bq
        tiles_ref = _UniformTiles(bq)
    elif fixed_tiles:
        count = tokens // bq

        def tile_body(tile, unused):
            offset = tile * bq
            tiles_ref[tile * 3] = (offset >= plan_ref[1]).astype(jnp.int32)
            tiles_ref[tile * 3 + 1] = offset
            tiles_ref[tile * 3 + 2] = jnp.clip(plan_ref[1] - offset, 0, bq)
            return None

        lax.fori_loop(0, count, tile_body, None)
    else:
        count = _fill_query_tiles(plan_ref, tiles_ref, tokens, bq)
    mxu_heads = pl.cdiv(heads, 16) * 16

    # Rows from starts[B] are output padding: zero them with DMAs instead of
    # running them through query tiles.
    padding = tokens if fixed_tiles else _padding_start(plan_ref, tokens)
    if not fixed_tiles:
        # A call without request rows still runs one tile, of padding rows
        # (request B, masked to zero), so the tile pipeline below stays
        # unconditional.
        empty = count == 0

        @pl.when(empty)
        def _():
            tiles_ref[0] = batch
            tiles_ref[1] = 0
            tiles_ref[2] = min(bq, tokens)

        padding = jnp.where(empty, min(bq, tokens), padding)
        count = jnp.maximum(count, 1)
    padding_tiles = pl.cdiv(tokens - padding, bq)

    def padding_copy(index):
        start = padding + index * bq
        size = jnp.minimum(bq, tokens - start)
        return pltpu.make_async_copy(
            zeros.at[pl.ds(0, size)],
            out_hbm.at[pl.ds(query_offset + start, size)],
            padding_sem.at[0],
        )

    def start_padding():
        if fixed_tiles:
            return

        @pl.when(padding_tiles > 0)
        def _():
            zeros[...] = jnp.zeros(zeros.shape, zeros.dtype)

        lax.fori_loop(0, padding_tiles, lambda i, _: padding_copy(i).start(), None)

    def wait_padding():
        if fixed_tiles:
            return
        lax.fori_loop(0, padding_tiles, lambda i, _: padding_copy(i).wait(), None)

    def safe_tile(tile):
        if isinstance(tile, int):
            limit = count if isinstance(count, int) else tile_capacity
            return min(max(tile, 0), limit - 1)
        return tile

    def rows(tile, offset=0):
        tile = safe_tile(tile)
        if uniform_tiles:
            return pl.ds(offset + tile * bq, bq)
        start = jnp.minimum(_tile_field(tiles_ref, tile, 1), tokens - bq)
        return pl.ds(offset + start, bq)

    def input_copies(tile, bank):
        # _load_scalars starts tile 0's first two of these by hand.
        sources = ((q_hbm, q_buf, query_offset),)
        if has_main:
            sources += ((kv_hbm, kv_buf, 0),)
        if not resident_metadata:
            if has_main:
                sources += ((scales_hbm, scales_buf, 0),)
            sources += ((rope_hbm, rope_buf, 0),)
        return tuple(
            pltpu.make_async_copy(
                source.at[rows(tile, offset)], target.at[bank], input_sems.at[bank, i]
            )
            for i, (source, target, offset) in enumerate(sources)
        )

    # Without a KV owner to write, tile 0's main KV is waited only before its
    # unpack, so its SWA work runs while the KV lands. Later tiles wait for
    # all inputs up front: a wait inside a steady tile body stops the
    # scheduler from overlapping the work around it.
    defer_kv = has_main and kv_out_hbm is None

    def early_copies(tile, bank):
        copies = input_copies(tile, bank)
        return copies[:1] + copies[2:] if defer_kv else copies

    def kv_copy(tile, bank):
        # Clamped tiles may rewrite rows of a neighbour with identical values.
        assert kv_out_hbm is not None
        return pltpu.make_async_copy(
            kv_buf.at[bank], kv_out_hbm.at[rows(tile, query_offset)], kv_sem.at[bank]
        )

    def swa_copies(tile, bank):
        tile = safe_tile(tile)
        request, left, right, anchor = 0, 0, 256, 0
        request = (
            tile
            if uniform_tiles
            else jnp.minimum(_tile_field(tiles_ref, tile, 0), batch - 1)
        )
        _, left, right, anchor = _swa_window_compact(
            tile,
            tiles_ref,
            positions_ref,
            pages_ref,
            bounds_ref,
            page_size=page_size,
            non_causal=non_causal,
        )
        copies = []
        for block in range(num_pages):
            position = anchor + block * page_size
            column = (position - pages_ref[0, request]) // cache_page_size
            physical = pages_ref[
                jnp.clip(column, 0, pages_ref.shape[0] - 3) + 2, request
            ]
            # prepare() zeroes rows outside the window, so each copy only
            # needs an in-bounds address in the bank that holds the page.
            offset = position % cache_page_size
            if rows_per_token == 2:
                offset = pl.multiple_of(offset, page_size) * 2
            sources = []
            for owner, source in enumerate(swa_hbm):
                first = swa_hbm[0].shape[0] if owner else 0
                page = jnp.clip(physical - first, 0, source.shape[0] - 1)
                sources.append(
                    source.at[pl.ds(page, 1), pl.ds(offset, page_size * rows_per_token)]
                )
            owner = (physical >= swa_hbm[0].shape[0]).astype(jnp.int32)
            copies.append(
                _PageCopy(
                    sources, swa_buf.at[bank, block], swa_sems.at[bank, block], owner
                )
            )
        return copies

    def start(tile, bank):
        for copy in (*input_copies(tile, bank), *swa_copies(tile, bank)):
            copy.start()

    def output_copy(tile, bank):
        tile = safe_tile(tile)
        if fixed_tiles:
            source_rows = pl.ds(0, bq)
            target_rows = pl.ds(query_offset + tile * bq, bq)
        else:
            start = _tile_field(tiles_ref, tile, 1)
            size = _tile_field(tiles_ref, tile, 2)
            offset = start - jnp.minimum(start, tokens - bq)
            source_rows = pl.ds(offset, size)
            target_rows = pl.ds(query_offset + start, size)
        return pltpu.make_async_copy(
            outputs.at[bank, source_rows],
            out_hbm.at[target_rows],
            output_sems.at[bank],
        )

    def prepare(tile, bank, work_bank):
        tile = safe_tile(tile)
        values = swa_buf[bank]
        if values.dtype == jnp.int32:
            values = pltpu.bitcast(values.reshape(128, 512), jnp.bfloat16)
        values = values.reshape(256, 512)
        active = True if uniform_tiles else _tile_field(tiles_ref, tile, 0) < batch
        _, left, right, anchor = _swa_window_compact(
            tile,
            tiles_ref,
            positions_ref,
            pages_ref,
            bounds_ref,
            page_size=page_size,
            non_causal=non_causal,
        )
        positions = anchor + 2 * jnp.arange(128)
        low = active & (positions >= left) & (positions < right)
        high = active & (positions + 1 >= left) & (positions + 1 < right)
        mask = jnp.where(low, 0xFFFF, 0) | jnp.where(high, ~0xFFFF, 0)
        values = pltpu.bitcast(
            pltpu.bitcast(values, jnp.int32) & mask[:, None], jnp.bfloat16
        )
        swa_work[work_bank] = values

    def finish(tile, bank):
        """Drain pending PV, apply inverse RoPE, and mask padded rows."""
        tile = safe_tile(tile)
        target = outputs.at[bank]
        rotations = (
            rope_hbm.at[rows(tile)] if resident_metadata else rope_saved.at[bank]
        )
        start = _tile_field(tiles_ref, tile, 1)
        row_offset = 0 if uniform_tiles else start - jnp.minimum(start, tokens - bq)
        # Drain every PV result to VMEM before any of its vector work.
        for i in range(bq):
            pv_raw[i] = jnp.concatenate(
                [
                    pltpu.matmul_pop(accumulators[mxu][bq + i])[:heads]
                    for mxu in range(2)
                ],
                axis=1,
            )
        for i in range(bq):
            output = pv_raw[i]
            # PV accumulated unnormalized weights. SWA-only inverses are
            # already replicated across lanes (see swa_pv_sum).
            if has_main:
                output = output * inverses[bank, i]
            else:
                output = output * jnp.concatenate((inverses[bank, i],) * 4, axis=1)
            tail = output[:, 384:]
            partner = jnp.take_along_axis(
                tail,
                jnp.broadcast_to((jnp.arange(128) ^ 1)[None, :], tail.shape),
                axis=1,
                mode="promise_in_bounds",
            )
            rotated = (
                tail * rotations[i, 0][None, :] + partner * rotations[i, 1][None, :]
            )
            valid = (
                True
                if uniform_tiles
                else (
                    (_tile_field(tiles_ref, tile, 0) < batch)
                    & (i >= row_offset)
                    & (i < row_offset + _tile_field(tiles_ref, tile, 2))
                )
            )
            target[i, :, :384] = jnp.where(valid, output[:, :384], 0).astype(
                jnp.bfloat16
            )
            target[i, :, 384:] = jnp.where(valid, rotated, 0).astype(jnp.bfloat16)

    def compute(tile, bank, sb, *, steady=False):
        """Finish the preceding tile while leaving this tile's PV live."""
        first_tile = isinstance(tile, int) and tile == 0
        if not resident_metadata:
            rope_saved[bank] = rope_buf[sb]
        q_ref = q_buf.at[sb]
        main_cache_ref = kv_buf.at[sb] if has_main else None
        main_scale_ref = (
            None
            if not has_main
            else scales_hbm.at[rows(tile)]
            if resident_metadata
            else scales_buf.at[sb]
        )
        main_kv_ref = decoded
        swa_ref = swa_work.at[bank]
        swa_score_ref = swa_scores
        main_p_ref = main_p
        swa_p_ref = swa_p
        swa_page_ref = pages_ref
        main_lengths_ref = lengths_ref
        log2_e = math.log2(math.e)
        current_tile = safe_tile(tile)
        t0 = _tile_field(tiles_ref, current_tile, 1)
        position_start, left, right, anchor = _swa_window_compact(
            current_tile,
            tiles_ref,
            positions_ref,
            swa_page_ref,
            bounds_ref,
            page_size=page_size,
            non_causal=non_causal,
        )
        read_start = (
            t0 if uniform_tiles else jnp.minimum(t0, positions_ref.shape[0] - bq)
        )
        row_offset = t0 - read_start
        position_start -= row_offset
        t0 = read_start
        key_positions = anchor + jnp.arange(256)

        def prepare_next():
            if steady:
                prepare(tile + 1, (sb + 1) & 3, 1 - bank)
            else:

                @pl.when(tile + 1 < count)
                def _():
                    if first_tile:
                        # Later tiles wait for their successor's pages in step().
                        for copy in swa_copies(1, 1):
                            copy.wait()
                    prepare(tile + 1, (sb + 1) & 3, 1 - bank)

        def preload_next(mxu):
            def push():
                pltpu.matmul_push_rhs(
                    (swa_work[1 - bank])[:, pl.ds(mxu * 256, 256)],
                    1,
                    mxu,
                    transpose=True,
                )

            if steady:
                push()
            else:

                @pl.when(tile + 1 < count)
                def _():
                    push()

        def swa_qk_compute(first, size):
            for mxu in range(2):
                ks = pl.ds(mxu * 256, 256)
                if first_tile:
                    pltpu.matmul_push_rhs(swa_ref[:, ks], 0, mxu, transpose=True)
                for r in range(size):
                    lhs = jnp.pad(
                        q_ref[first + r, :, ks], ((0, mxu_heads - heads), (0, 0))
                    )
                    pltpu.matmul_acc_lhs(
                        accumulators[mxu][r],
                        lhs,
                        load_staged_rhs=(0 if first_tile else 1) if r == 0 else None,
                    )

        def swa_qk_pop(first, size):
            for r in range(size):
                halves = [
                    pltpu.matmul_pop(accumulators[mxu][r])[:heads] for mxu in range(2)
                ]
                if non_causal:
                    start, end = left, right
                else:
                    position = position_start + first + r
                    start = jnp.maximum(left, position - 127)
                    end = jnp.minimum(right, position + 1)
                valid = (key_positions >= start) & (key_positions < end)
                swa_score_ref[first + r] = jnp.where(
                    valid[None, :], (halves[0] + halves[1]) * (scale * log2_e), -jnp.inf
                )

        def main_unpack(indices):
            # Split each 64-row read into 32-row FP8 tiles shared by QK and PV.
            unpack_rows = 64
            for i in indices:
                for row in range(0, 512, unpack_rows):
                    rows = pl.ds(row, unpack_rows)
                    words = cast(jax.Ref, main_cache_ref)[i, rows, :]
                    for subrow in range(0, unpack_rows, 32):
                        subwords = words[pl.ds(subrow, 32)]
                        # Byte g of each word is column group g. Truncate to the
                        # 16-bit halves once; a 32-bit shift of a packed half
                        # moves byte 1 of each element into its low byte.
                        halves = (
                            subwords.astype(jnp.uint16),
                            lax.shift_right_logical(subwords, 16).astype(jnp.uint16),
                        )
                        for group in range(4):
                            half = halves[group // 2]
                            if group % 2:
                                pairs = pltpu.bitcast(half, jnp.uint32)
                                pairs = lax.shift_right_logical(pairs, jnp.uint32(8))
                                half = pltpu.bitcast(pairs, jnp.uint16)
                            bits = half.astype(jnp.uint8)
                            values = lax.bitcast_convert_type(bits, jnp.float8_e4m3fn)
                            subrows = pl.ds(row + subrow, 32)
                            main_kv_ref[i, subrows, pl.ds(group * 128, 128)] = values

        def main_qk_compute(indices):
            tiles = [(r, i, block) for r, i in enumerate(indices) for block in range(2)]

            def push(tile_index):
                r, i, block = tiles[tile_index]
                ks = pl.ds(block * 256, 256)
                for mxu in range(2):
                    ns = pl.ds(mxu * 256, 256)
                    pltpu.matmul_push_rhs(
                        main_kv_ref[i, ns, ks], tile_index % 2, mxu, transpose=True
                    )

            # Alternate two RHS staging slots across tile and token boundaries.
            push(0)
            for tile_index, (r, i, block) in enumerate(tiles):
                if tile_index + 1 < len(tiles):
                    push(tile_index + 1)
                ks = pl.ds(block * 256, 256)
                for mxu in range(2):
                    lhs = jnp.pad(q_ref[i, :, ks], ((0, mxu_heads - heads), (0, 0)))
                    pltpu.matmul_acc_lhs(
                        accumulators[mxu][r],
                        lhs,
                        load_staged_rhs=tile_index % 2,
                    )

        def softmax(indices, qk_values):
            for r, i in enumerate(indices):
                # Scale each key column after QK, using FP32 KV scales.
                kv_scales = cast(jax.Ref, main_scale_ref)[i]
                factor = kv_scales * (scale * log2_e)
                main_count = main_lengths_ref[
                    jnp.minimum(t0 + i, main_lengths_ref.shape[0] - 1)
                ]
                main_logits = jnp.where(
                    jnp.arange(512)[None, :] < main_count,
                    qk_values[r] * factor,
                    -jnp.inf,
                )
                sink = sink_ref[...] * log2_e
                swa_logits = swa_score_ref[i]
                logits = jnp.concatenate((main_logits, swa_logits), axis=1)
                maximum = jnp.maximum(sink, jnp.max(logits, axis=1, keepdims=True))
                exponentials = jnp.exp2(logits - maximum)
                sink_exponential = jnp.exp2(sink - maximum)
                denominator = sink_exponential + jnp.sum(
                    exponentials, axis=1, keepdims=True
                )
                # Normalize after PV: no weight stays live until the sum ends.
                inverses[bank, i] = 1.0 / denominator
                # Fold KV scales into main PV weights and round once to BF16.
                kv_scales = cast(jax.Ref, main_scale_ref)[i]
                main_p_ref[i] = (exponentials[:, :512] * kv_scales).astype(jnp.bfloat16)
                swa_p_ref[i] = exponentials[:, 512:].astype(jnp.bfloat16)

        def fused_pv(indices):
            tiles = [(r, i, block) for r, i in enumerate(indices) for block in range(2)]

            def push(tile_index):
                r, i, block = tiles[tile_index]
                ks = pl.ds(block * 256, 256)
                for mxu in range(2):
                    ns = pl.ds(mxu * 256, 256)
                    pltpu.matmul_push_rhs(
                        main_kv_ref[i, ks, ns], tile_index % 2, mxu, transpose=False
                    )

            # Alternate two RHS staging slots across tile and token boundaries.
            push(0)
            for tile_index, (r, i, block) in enumerate(tiles):
                if tile_index + 1 < len(tiles):
                    push(tile_index + 1)
                ks = pl.ds(block * 256, 256)
                for mxu in range(2):
                    lhs = jnp.pad(
                        main_p_ref[i, :, ks], ((0, mxu_heads - heads), (0, 0))
                    )
                    pltpu.matmul_acc_lhs(
                        accumulators[mxu][bq + r],
                        lhs,
                        load_staged_rhs=tile_index % 2,
                    )
            swa_pv(indices)

        def swa_pv(indices):
            for mxu in range(2):
                pltpu.matmul_push_rhs(swa_ref[:, pl.ds(mxu * 256, 256)], 0, mxu)
                for r, i in enumerate(indices):
                    lhs = jnp.pad(swa_p_ref[i], ((0, mxu_heads - heads), (0, 0)))
                    pltpu.matmul_acc_lhs(
                        accumulators[mxu][bq + r],
                        lhs,
                        load_staged_rhs=0 if r == 0 else None,
                    )
                    if r == bq - 1:
                        preload_next(mxu)

        def swa_pv_sum(indices):
            # SWA-only PV with unnormalized weights. Before its PV, mxu1 sums
            # each row's weights against ones into the row's QK accumulator,
            # free once the scores are popped: the denominator arrives
            # replicated across lanes, with no cross-lane sum or broadcast.
            pltpu.matmul_push_rhs(swa_ref[:, pl.ds(0, 256)], 0, 0)
            pltpu.matmul_push_rhs(jnp.ones((256, 256), jnp.bfloat16), 0, 1)
            for r, i in enumerate(indices):
                lhs = jnp.pad(swa_p_ref[i], ((0, mxu_heads - heads), (0, 0)))
                pltpu.matmul_acc_lhs(
                    accumulators[0][bq + r], lhs, load_staged_rhs=0 if r == 0 else None
                )
                pltpu.matmul_acc_lhs(
                    accumulators[1][r], lhs, load_staged_rhs=0 if r == 0 else None
                )
                if r == 0:
                    pltpu.matmul_push_rhs(swa_ref[:, pl.ds(256, 256)], 0, 1)
            preload_next(0)
            for r, i in enumerate(indices):
                lhs = jnp.pad(swa_p_ref[i], ((0, mxu_heads - heads), (0, 0)))
                pltpu.matmul_acc_lhs(
                    accumulators[1][bq + r], lhs, load_staged_rhs=0 if r == 0 else None
                )
            preload_next(1)
            for r, i in enumerate(indices):
                total = pltpu.matmul_pop(accumulators[1][r])[:heads, :128]
                # inverses holds the sink term until the sum arrives.
                inverses[bank, i] = 1.0 / (inverses[bank, i] + total)

        indices = tuple(range(bq))
        if not has_main:
            # SWA-only layers: the window is the whole key set.
            swa_qk_compute(0, bq)
            prepare_next()
            if not first_tile:
                finish(tile - 1, 1 - bank)
            swa_qk_pop(0, bq)
            sink = jnp.broadcast_to(sink_ref[...] * log2_e, (heads, 128))
            for r in indices:
                swa_logits = swa_score_ref[r]
                # One lane broadcast of the maximum serves both halves and
                # the sink term.
                maximum = jnp.maximum(
                    sink,
                    jnp.broadcast_to(
                        jnp.max(swa_logits, axis=1, keepdims=True), (heads, 128)
                    ),
                )
                exponentials = jnp.exp2(
                    swa_logits - jnp.concatenate((maximum, maximum), axis=1)
                )
                inverses[bank, r] = jnp.exp2(sink - maximum)
                swa_p_ref[r] = exponentials.astype(jnp.bfloat16)
            swa_pv_sum(indices)
            if not first_tile:
                output_copy(tile - 1, 1 - bank).start()
            return
        if not first_tile:
            finish(tile - 1, 1 - bank)
        swa_qk_compute(0, bq)
        prepare_next()
        if defer_kv and first_tile:
            input_copies(tile, sb)[1].wait()
        main_unpack(indices)
        swa_qk_pop(0, bq)
        main_qk_compute(indices)
        for r, i in enumerate(indices):
            logits = jnp.concatenate(
                [pltpu.matmul_pop(accumulators[mxu][r])[:heads] for mxu in range(2)],
                axis=1,
            )
            softmax((i,), (logits,))
        fused_pv(indices)
        if not first_tile:
            output_copy(tile - 1, 1 - bank).start()

    # Queue copies in the order they are waited for: tile 0's query and KV
    # (already in flight), its SWA pages and streamed metadata, then tile 1's
    # SWA pages (compute(0) prepares them) ahead of tile 1's query and KV. A
    # decode call has one or two tiles.
    first = input_copies(0, 0)
    started = 2 if has_main else 1
    tile_start = rows(0).start
    if not isinstance(tile_start, int):
        # _load_scalars started tile 0's query and KV at row 0.
        @pl.when(tile_start != 0)
        def _():
            for copy in first[:started]:
                copy.wait()
                copy.start()

    for copy in (*swa_copies(0, 0), *first[started:]):
        copy.start()

    @pl.when(count > 1)
    def _():
        for copy in (*swa_copies(1, 1), *input_copies(1, 1)):
            copy.start()

    for i in range(2, 4):

        @pl.when(i < count)
        def _(*, i=i):
            start(i, i)

    start_padding()

    for copy in (*early_copies(0, 0), *swa_copies(0, 0)):
        copy.wait()
    prepare(0, 0, 0)

    if kv_out_hbm is not None:
        kv_copy(0, 0).start()
    compute(0, 0, 0)
    if kv_out_hbm is not None:
        kv_copy(0, 0).wait()

    @pl.when(count > 4)
    def _():
        start(4, 0)

    def step(tile, *, steady, last=False, bank=None, input_bank=None):
        sb = tile & 3 if input_bank is None else input_bank
        bank = tile & 1 if bank is None else bank
        for copy in input_copies(tile, sb):
            copy.wait()

        if kv_out_hbm is not None:
            kv_copy(tile, sb).start()

        def wait_next():
            for copy in swa_copies(tile + 1, (sb + 1) & 3):
                copy.wait()

        if steady:
            wait_next()
        else:
            pl.when(tile + 1 < count)(wait_next)

        @pl.when(tile >= 3)
        def _():
            output_copy(tile - 3, 1 - bank).wait()

        refill = ()
        if steady:
            # Index the refill DMAs while the vector units are busy; each DMA
            # start orders the scalar work after it.
            refill = (*input_copies(tile + 4, sb), *swa_copies(tile + 4, sb))
        compute(tile, bank, sb, steady=not last)
        if kv_out_hbm is not None:
            # The next input DMA reuses this KV buffer.
            kv_copy(tile, sb).wait()

        if steady:
            for copy in refill:
                copy.start()
        else:
            pl.when(tile + 4 < count)(lambda: start(tile + 4, sb))

    # Four-tile groups give each input and output buffer a static bank.
    end = max(count - 4, 1) if isinstance(count, int) else jnp.maximum(count - 4, 1)

    def quartet(k, unused):
        for j in range(4):
            step(1 + 4 * k + j, steady=True, bank=(1 + j) & 1, input_bank=(1 + j) & 3)

    if uniform_tiles or tokens > _ONE_TILE_LOOP_MAX_TOKENS:
        quartets = (end - 1) // 4
        lax.fori_loop(0, quartets, quartet, None)
        end = 1 + 4 * quartets
    else:
        end = 1
    if uniform_tiles:
        for tile in range(end, count - 1):
            step(tile, steady=False)
    else:
        lax.fori_loop(
            end,
            jnp.maximum(count - 1, end),
            lambda tile, _: step(tile, steady=False),
            None,
            unroll=False,
        )

    # Every staged RHS must be consumed before the kernel returns.
    @pl.when(count > 1)
    def _():
        step(count - 1, steady=False, last=True)

    @pl.when(count >= 3)
    def _():
        output_copy(count - 3, (count - 1) % 2).wait()

    finish(count - 1, (count - 1) % 2)
    output_copy(count - 1, (count - 1) % 2).start()

    @pl.when(count >= 2)
    def _():
        output_copy(count - 2, (count - 2) % 2).wait()

    output_copy(count - 1, (count - 1) % 2).wait()

    wait_padding()


def _scratch_start(owners):
    # Scratch follows the aliased owners and the outputs.
    return 4 if owners == "aliased" else 2 if owners == "new" else 1


def _load_scalars(scalars_hbm, refs, q_hbm, kv_hbm, *, query_offset, owners):
    """Copy the scalar operands to SMEM and return (other refs, SMEM refs).

    Tile 0's query and KV rows are started for rows [0, bq) first, so the
    largest copies overlap the scalar copy; the prologue restarts them in the
    rare call whose tile 0 starts elsewhere.
    """
    *refs, sems = refs
    smem, refs = refs[-len(scalars_hbm) :], refs[: -len(scalars_hbm)]
    copies = [
        pltpu.make_async_copy(source, target, sems.at[i])
        for i, (source, target) in enumerate(zip(scalars_hbm, smem))
    ]
    for copy in copies:
        copy.start()
    first = _scratch_start(owners)
    q_buf, kv_buf, input_sems = refs[first : first + 3]
    bq = q_buf.shape[1]
    pltpu.make_async_copy(
        q_hbm.at[pl.ds(query_offset, bq)], q_buf.at[0], input_sems.at[0, 0]
    ).start()
    if kv_hbm is not None:
        pltpu.make_async_copy(
            kv_hbm.at[pl.ds(0, bq)], kv_buf.at[0], input_sems.at[0, 1]
        ).start()
    for copy in copies:
        copy.wait()
    return refs, smem


def _csa2_kernel(
    plan_ref,
    positions_ref,
    lengths_ref,
    pages_ref,
    bounds_ref,
    q_hbm,
    kv_hbm,
    scales_hbm,
    swa_hbm,
    sink_ref,
    rope_hbm,
    *refs,
    scale: float,
    non_causal: bool,
    query_offset: int,
    owners: str,
    stage_copies=(),
) -> None:
    """Use the uniform tile pipeline only after checking every request boundary."""
    refs, scalars = _load_scalars(
        (plan_ref, positions_ref, lengths_ref, pages_ref, bounds_ref),
        refs,
        q_hbm,
        kv_hbm,
        query_offset=query_offset,
        owners=owners,
    )
    # Behind tile 0's first copies; at STAGE_PRIORITY they yield to every
    # later copy of the attention itself.
    for copy in stage_copies:
        copy.start(priority=STAGE_PRIORITY)
    plan_ref, positions_ref, lengths_ref, pages_ref, bounds_ref = scalars
    q_buf = refs[_scratch_start(owners)]
    bq, heads = q_buf.shape[1], q_hbm.shape[1]
    batch, tokens = pages_ref.shape[1], positions_ref.shape[0]
    mxu_heads = pl.cdiv(heads, 16) * 16
    accumulators = tuple(
        tuple(
            jax.empty_ref(
                jax.ShapeDtypeStruct((mxu_heads, 256), jnp.float32),
                memory_space=pltpu.ACC(mxu),
            )
            for _ in range(2 * bq)
        )
        for mxu in range(2)
    )

    def run(uniform):
        _csa2_kernel_impl(
            plan_ref,
            positions_ref,
            lengths_ref,
            pages_ref,
            bounds_ref,
            q_hbm,
            kv_hbm,
            scales_hbm,
            swa_hbm,
            sink_ref,
            rope_hbm,
            *refs,
            scale=scale,
            non_causal=non_causal,
            query_offset=query_offset,
            owners=owners,
            uniform_tiles=uniform,
            accumulators=accumulators,
        )

    if tokens != batch * bq:
        run(False)
    else:

        def check_boundary(request, uniform):
            return uniform & (plan_ref[request] == request * bq)

        uniform = jnp.bool_(True)
        for request in range(batch + 1):
            uniform = check_boundary(request, uniform)
        lax.cond(uniform, lambda: run(True), lambda: run(False))
    for copy in stage_copies:
        copy.wait()


def _csa2_staging_kernel(offset_ref, *refs, stage_chunks: int, **params) -> None:
    """``_csa2_kernel`` that also copies ``stage`` columns [offset, offset +
    width) into a VMEM output while it attends (``csa2(stage=...)``)."""
    # Five scalars and six inputs, the source, the two outputs, then scratch.
    scalars_inputs, (source, out_hbm, staged), scratch = (
        refs[:11],
        refs[11:14],
        refs[14:],
    )
    *scratch, sems = scratch
    offset = pl.multiple_of(offset_ref[0], 128)
    rows = staged.shape[0] // stage_chunks
    copies = tuple(
        pltpu.make_async_copy(
            source.at[pl.ds(c * rows, rows), pl.ds(offset, staged.shape[1])],
            staged.at[pl.ds(c * rows, rows)],
            sems.at[c],
        )
        for c in range(stage_chunks)
    )
    _csa2_kernel(*scalars_inputs, out_hbm, *scratch, stage_copies=copies, **params)


@functools.partial(
    jax.jit,
    static_argnames=(
        "scale",
        "compress_ratio",
        "bq",
        "query_offset",
        "new_owners",
        "stream_metadata",
        "stage_width",
        "vmem_output",
    ),
)
def csa2(
    q: jax.Array,
    main_kv: jax.Array | None,
    main_kv_scale: jax.Array | None,
    swa_kv: jax.Array | tuple[jax.Array, jax.Array],
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope_cache: jax.Array,
    *,
    swa_metadata: jax.Array,
    main_lengths: jax.Array | None = None,
    swa_bounds: jax.Array | None = None,
    scale: float = 512**-0.5,
    compress_ratio: int = 2,
    bq: int = 8,
    query_offset: int = 0,
    out: jax.Array | None = None,
    kv_out: jax.Array | None = None,
    new_owners: bool = False,
    stream_metadata: bool = False,
    stage: jax.Array | None = None,
    stage_offset: jax.Array | None = None,
    stage_width: int = 0,
    vmem_output: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Ragged CSA2 attention with FP32 scales and independent SWA visibility.

    Main KV is query-local packed FP8 [T,512,128], scales are FP32 [T,512].
    SWA accepts BF16 [pages,tokens,512] or shared INT32 [pages,word_rows,128]
    owners. Four 128-word rows hold a pair of tokens; each word packs the same
    feature from adjacent token rows in its low/high halves. Physical page
    geometry stays identical to the main word pool. starts [B+1] describes requests
    and never decreases; repeated boundaries and output padding are supported.
    Explicit swa_bounds selects visibility independently of model layer stage.

    The T queries are rows [query_offset, query_offset + T) of q [T',H,512].
    With ``out`` [T',H,512] and ``kv_out`` [T',512,128] (both or neither),
    attention and main KV are written in place to those rows of the two
    owners and ``(out, kv_out)`` is returned, so a chunked caller needs no
    output update or gathered-KV concatenation. ``new_owners`` instead
    returns two newly allocated owners of those shapes; only this call's rows
    are written. Padding rows (from starts[B] on) get zero attention and
    unspecified KV.

    ``main_kv=None`` (with ``main_kv_scale=None``) is SWA-only attention, the
    layers whose compress ratio is 0: the window is the whole key set and the
    kernel moves and computes no main KV.

    ``stream_metadata`` copies the main scales and RoPE rows per tile beside
    the tile's KV instead of staging them whole in VMEM before the call: for
    scales a SparseCore gather has just written, XLA can only start that
    staging copy once the gather is done, so it is exposed.

    ``stage`` (an HBM array [R, C]) with ``stage_offset`` (one i32, a
    multiple of 128) also returns ``(output, staged)``: columns
    [offset, offset + ``stage_width``) of ``stage`` copied into a VMEM array
    while the call attends, the next kernel's VMEM input (the output
    projection's weight head). A decode call leaves HBM mostly idle, and an
    XLA copy of the same bytes beside it runs at a single descriptor's rate.

    ``vmem_output`` places the attention output in VMEM, for a consumer that
    reads it there (the paired output projection at decode sizes): no output
    round trip through HBM.
    """
    has_main = main_kv is not None
    if has_main != (main_kv_scale is not None):
        raise ValueError("CSA2 main KV and its scales are given together")
    non_causal = swa_bounds is not None
    destinations = out is not None
    if destinations != (kv_out is not None):
        raise ValueError("CSA2 out and kv_out must be given together")
    if destinations and new_owners:
        raise ValueError("CSA2 new_owners excludes out and kv_out")
    if not has_main and (destinations or new_owners):
        raise ValueError("SWA-only CSA2 has no main KV owner to return")
    owners = "aliased" if destinations else "new" if new_owners else "none"
    staging = stage is not None
    if staging and (
        owners != "none"
        or stage_offset is None
        or stage_offset.size != 1
        or stage.ndim != 2
        or stage.shape[0] % STAGE_CHUNKS
        or stage_width % 128
        or not 0 < stage_width <= stage.shape[1]
    ):
        raise ValueError(
            "CSA2 stage is a 2-D array with rows divisible by STAGE_CHUNKS, "
            "a 128-multiple width and a one-word offset, without owners"
        )
    if q.ndim != 3 or q.shape[2] != 512:
        raise ValueError("CSA2 q must be [T,H,512]")
    tokens, heads = positions.shape[0], q.shape[1]
    if type(query_offset) is not int or not (0 <= query_offset <= q.shape[0] - tokens):
        raise ValueError("CSA2 query rows must lie within q")
    if owners == "none" and q.shape[0] != tokens:
        raise ValueError("CSA2 query offsets require out and kv_out or new owners")
    if destinations and (
        out.shape != q.shape
        or out.dtype != q.dtype
        or kv_out.shape != (q.shape[0], 512, 128)
        or kv_out.dtype != jnp.int32
    ):
        raise ValueError("CSA2 out must match q and kv_out must be INT32 [T',512,128]")
    if heads < 8 or heads > 128 or heads % 8:
        raise ValueError("CSA2 requires H divisible by 8, in [8,128]")
    if type(bq) is not int or not 1 <= bq <= 16:
        raise ValueError("CSA2 bq must be a static integer in [1,16]")
    if type(compress_ratio) is not int or compress_ratio < 1:
        raise ValueError("compress_ratio must be a positive static integer")
    if starts.ndim != 1 or starts.shape[0] < 2:
        raise ValueError("starts must be INT32 [B+1], B >= 1")
    batch = starts.shape[0] - 1
    if (
        swa_metadata.ndim != 2
        or swa_metadata.shape[0] != batch
        or swa_metadata.shape[1] < 3
    ):
        raise ValueError("SWA metadata must be INT32 [B,2+C], C >= 1")
    banks = swa_kv if isinstance(swa_kv, tuple) else (swa_kv,)
    if len(banks) not in (1, 2):
        raise ValueError("SWA requires one native owner or two banks")
    for bank in banks:
        if (
            bank.ndim != 3
            or bank.shape[0] < 1
            or bank.shape[-1] != (128 if bank.dtype == jnp.int32 else 512)
            or bank.dtype not in (jnp.bfloat16, jnp.int32)
        ):
            raise ValueError(
                "SWA requires BF16 token pages or INT32 [pages,word_rows,128]"
            )
        if bank.shape[1:] != banks[0].shape[1:] or bank.dtype != banks[0].dtype:
            raise ValueError("SWA banks must have matching page shapes")
    rows_per_token = 2 if banks[0].dtype == jnp.int32 else 1
    cache_page_size = banks[0].shape[1] // rows_per_token
    if banks[0].shape[1] % rows_per_token or (
        cache_page_size not in (8, 16, 32, 64)
        and (cache_page_size < 128 or cache_page_size % 128)
    ):
        raise ValueError("SWA page size must be 8,16,32,64 or a multiple of 128")
    if not has_main:
        main_lengths = jnp.zeros((tokens,), jnp.int32)
    elif main_lengths is None:
        main_lengths = jnp.minimum((positions + 1) // compress_ratio, 512)
    main_specs = (
        (
            (main_kv, (tokens, 512, 128), jnp.int32),
            (main_kv_scale, (tokens, 512), jnp.float32),
        )
        if has_main
        else ()
    )
    specs = main_specs + (
        (q, (q.shape[0], heads, 512), jnp.bfloat16),
        (starts, (batch + 1,), jnp.int32),
        (positions, (tokens,), jnp.int32),
        (main_lengths, (tokens,), jnp.int32),
        (sink, (heads,), jnp.float32),
        (rope_cache, (tokens, 2, 128), jnp.float32),
        (swa_metadata, swa_metadata.shape, jnp.int32),
    )
    for value, shape, dtype in specs:
        if value.shape != shape or value.dtype != jnp.dtype(dtype):
            raise ValueError(
                f"CSA2 expects {shape} {dtype}, got {value.shape} {value.dtype}"
            )
    if swa_bounds is not None and (
        swa_bounds.shape != (batch, 2) or swa_bounds.dtype != jnp.int32
    ):
        raise ValueError("SWA bounds must be INT32 [B,2]")
    if vmem_output and owners != "none":
        raise ValueError("CSA2 vmem_output excludes owners")
    if not tokens and staging:
        raise ValueError("CSA2 stage needs query rows")
    if not tokens:
        if new_owners:
            return jnp.zeros_like(q), jnp.zeros((q.shape[0], 512, 128), jnp.int32)
        return (out, kv_out) if destinations else jnp.zeros_like(q)
    bq = min(bq, tokens, 128 // (pl.cdiv(heads, 16) * 4))
    fixed_tiles = batch == 1 and tokens % bq == 0
    tile_capacity = (
        tokens // bq if fixed_tiles else min(tokens, pl.cdiv(tokens, bq) + batch)
    )
    bounds = swa_bounds if non_causal else jnp.zeros((batch, 2), jnp.int32)
    scalars = (
        starts,
        positions,
        main_lengths,
        swa_metadata.T,
        bounds.reshape(-1),
    )
    # Reserve three quarters of VMEM for four Q/KV buffers, decoded KV,
    # probabilities and compiler temporaries. Large batches stream metadata,
    # and so do callers that ask for it (`stream_metadata`).
    metadata_bytes = rope_cache.nbytes + (main_kv_scale.nbytes if has_main else 0)
    resident_metadata = (
        not stream_metadata
        and metadata_bytes <= pltpu.get_tpu_info().vmem_capacity_bytes // 4
    )
    page_size = min(cache_page_size, 64)
    num_pages = 256 // page_size

    metadata_space = pltpu.VMEM if resident_metadata else pltpu.HBM
    spaces = (
        pltpu.HBM,
        pltpu.HBM if has_main else None,
        metadata_space if has_main else None,
        tuple(pltpu.HBM for _ in banks),
        pltpu.VMEM,
        metadata_space,
    )
    inputs = (
        q,
        main_kv,
        main_kv_scale[:, None, :] if main_kv_scale is not None else None,
        banks,
        sink[:, None],
        rope_cache,
    )
    # Pin the attention output to HBM by default. As a plain ShapeDtypeStruct
    # XLA may place it in VMEM, and an output projection that takes its input
    # in HBM then waits on a blocking copy of the whole [T, heads, 512] result.
    # ``vmem_output`` pins it to VMEM for the paired projection's VMEM x.
    out_space = pltpu.VMEM if vmem_output else pltpu.HBM
    out_shape = out_space(shape=q.shape, dtype=q.dtype)
    out_specs = pl.BlockSpec(memory_space=out_space)
    aliases = {}
    if owners != "none":
        out_shape = (
            out_shape,
            jax.ShapeDtypeStruct((q.shape[0], 512, 128), jnp.int32),
        )
        out_specs = (out_specs, out_specs)
    if destinations:
        spaces += (pltpu.HBM, pltpu.HBM)
        inputs += (out, kv_out)
        # Operand indices count the five scalar operands.
        first = len(scalars) + len(jax.tree.leaves(inputs)) - 2
        aliases = {first: 0, first + 1: 1}
    stage_scratch = ()
    if staging:
        spaces += (pltpu.HBM,)
        inputs += (stage,)
        # VMEM-placed by type, whoever consumes it; outside the scoped VMEM.
        out_shape = (out_shape, pltpu.VMEM((stage.shape[0], stage_width), stage.dtype))
        out_specs = (out_specs, pl.BlockSpec(memory_space=pltpu.VMEM))
        stage_scratch = (pltpu.SemaphoreType.DMA((STAGE_CHUNKS,)),)
    # BlockSpec alone does not prevent an upstream whole-owner memory-space copy.
    inputs = jax.tree.map(pltpu.with_memory_space_constraint, inputs, spaces)
    params = dict(
        scale=scale, non_causal=non_causal, query_offset=query_offset, owners=owners
    )
    kernel = (
        functools.partial(_csa2_staging_kernel, stage_chunks=STAGE_CHUNKS, **params)
        if staging
        else functools.partial(_csa2_kernel, **params)
    )
    # The offset is passed by value (a program input: no copy before the body).
    offset_args = (jnp.asarray(stage_offset, jnp.int32).reshape(1),) if staging else ()

    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        input_output_aliases=aliases,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(offset_args),
            grid=(),
            # The kernel copies the scalars to SMEM itself, beside tile 0's
            # first copies, instead of before it starts (scalar prefetch).
            # The HBM spec does not place them; unlike the inputs they get no
            # memory-space constraint, so XLA keeps these small arrays in
            # VMEM, which copies to SMEM faster than HBM.
            in_specs=(pl.BlockSpec(memory_space=pltpu.HBM),) * len(scalars)
            + jax.tree.map(lambda space: pl.BlockSpec(memory_space=space), spaces),
            out_specs=out_specs,
            scratch_shapes=(
                pltpu.VMEM((4, bq, heads, 512), jnp.bfloat16),
                pltpu.VMEM((4, bq, 512, 128), jnp.int32) if has_main else None,
                pltpu.SemaphoreType.DMA((4, 2 if resident_metadata else 4)),
                None
                if resident_metadata or not has_main
                else pltpu.VMEM((4, bq, 1, 512), jnp.float32),
                None if resident_metadata else pltpu.VMEM((4, bq, 2, 128), jnp.float32),
                None if resident_metadata else pltpu.VMEM((2, bq, 2, 128), jnp.float32),
                pltpu.VMEM(
                    (
                        4,
                        num_pages,
                        1,
                        page_size * rows_per_token,
                        banks[0].shape[-1],
                    ),
                    banks[0].dtype,
                ),
                pltpu.VMEM((2, bq, heads, 512), jnp.bfloat16),
                pltpu.VMEM((bq, 512, 512), jnp.float8_e4m3fn) if has_main else None,
                pltpu.VMEM((2, 256, 512), jnp.bfloat16),
                pltpu.VMEM((bq, heads, 256), jnp.float32),
                pltpu.VMEM((bq, heads, 512), jnp.bfloat16) if has_main else None,
                pltpu.VMEM((bq, heads, 256), jnp.bfloat16),
                pltpu.VMEM((2, bq, heads, 1 if has_main else 128), jnp.float32),
                pltpu.VMEM((bq, heads, 512), jnp.float32),
                pltpu.SemaphoreType.DMA((4, num_pages)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((4,)),
                pltpu.SMEM((tile_capacity * 3,), jnp.int32),
                None if fixed_tiles else pltpu.VMEM((bq, heads, 512), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((1,)),
                *(pltpu.SMEM(scalar.shape, jnp.int32) for scalar in scalars),
                pltpu.SemaphoreType.DMA((len(scalars),)),
                *stage_scratch,
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
            # Beside a staged head XLA must keep in VMEM across the call, ask
            # for what the call needs, not the default scoped VMEM.
            **(dict(vmem_limit_bytes=STAGE_VMEM_LIMIT_BYTES) if staging else {}),
        ),
        # A decode step's call (<= 64 query rows a rank) runs ~4.4 us with
        # little HBM traffic (v7, DSv4.1, 16 rows); see cost_estimates.
        cost_estimate=(
            latency_cost_estimate(_DECODE_CALL_US)
            if tokens <= _DECODE_MAX_TOKENS
            else None
        ),
        name="csa2",
    )(
        *offset_args,
        *scalars,
        *inputs,
    )
