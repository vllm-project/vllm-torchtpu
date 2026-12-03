# SPDX-License-Identifier: Apache-2.0
"""Compact embedding lookup and request-owned dilated convolution."""

import bisect
import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs


def compact_rows(table, ids, *, head_dim: int):
    """Gather rows from 128-element storage segments without row padding.

    The segment width is a TPU vector layout choice. The number of rows per
    complete storage group follows from the configured head dimension. Form
    segment indices by groups to avoid overflowing int32 in ``id*head_dim``.
    """
    segment_width = table.shape[-1]
    alignment = math.gcd(head_dim, segment_width)
    rows_per_group = segment_width // alignment
    segments_per_group = head_dim // alignment
    ids = ids.astype(jnp.int32)
    in_group = ids % rows_per_group
    element_offset = in_group * head_dim
    segment = (
        ids // rows_per_group
    ) * segments_per_group + element_offset // segment_width
    segment_count = math.ceil((head_dim + segment_width - alignment) / segment_width)
    parts = table[segment[..., None] + jnp.arange(segment_count)].reshape(
        ids.shape + (segment_count * segment_width,)
    )
    offset = element_offset % segment_width
    rows = parts[..., :head_dim]
    for start in range(alignment, segment_width, alignment):
        rows = jnp.where(
            (offset == start)[..., None], parts[..., start : start + head_dim], rows
        )
    return rows


def _bf16(x):
    # Keep source BF16 rounding boundaries even when XLA can fuse neighbors.
    return jax.lax.optimization_barrier(x.astype(jnp.bfloat16))


def owned_head_span(head_rows, local_rows: int) -> int:
    """Most heads one shard of ``local_rows`` consecutive table rows can own
    ids of, wherever the shard starts. ``head_rows[h]`` is head h's row range
    ``(first, end)``; the ranges must be ascending and disjoint."""
    firsts = [first for first, _ in head_rows]
    ends = [end for _, end in head_rows]
    if any(f >= e for f, e in head_rows) or any(
        e > f for e, f in zip(ends, firsts[1:])
    ):
        raise ValueError(f"head row ranges must ascend without overlap: {head_rows}")
    span = 1
    for head, end in enumerate(ends):
        # Of the shards whose first owned head is `head`, the one starting on
        # its last row reaches furthest.
        span = max(span, bisect.bisect_left(firsts, end - 1 + local_rows) - head)
    return span


def head_window(head_rows, local_rows: int):
    """``(column ends, span)`` of ``resident_lookup_raw``'s head window, or None
    when every shard may own ids of every column."""
    if head_rows is None:
        return None
    span = owned_head_span(head_rows, local_rows)
    if span >= len(head_rows):
        return None
    return tuple(end for _, end in head_rows), span


def resident_lookup_raw(
    table,
    ids,
    vocab_start,
    *,
    local_rows: int,
    head_dim: int,
    chunk_tokens: int = 8,
    owned_pct: int = 0,
    head_rows=None,
    first_head=None,
):
    """Owner-masked integer bits [T,heads*head_dim]: INT8/FP8 or INT16/BF16.

    Gather ``chunk_tokens`` tokens at a time (a multiple of 8; steps shorter
    than a chunk use one chunk of their own size): unbounded full-table
    gathers failed in the original FP8 lowering probes. Pad/crop only the
    queries, keeping the persistent table unchanged.

    ``vocab_start`` (an int or an int32 array of one element) is this shard's
    first row. As an array it is an operand rather than a constant, so every
    TP rank compiles the same program and can replay another rank's.

    ``owned_pct`` (VLLM_TPU_PLE_OWNED_GATHER_PCT, 0 = off): gather only the ids
    this shard owns. A chunk's owned ids are compacted to the front of a buffer
    of ``owned_pct`` percent of its ids (rounded up to 8), gathered, and
    scattered back; a chunk owning more than that takes the full masked gather.
    The vocab split gives each of the TP shards about 1/TP of the ids, and the
    SparseCore gather costs per index, so the masked gather spends most of its
    time fetching row 0 for ids another shard owns. Bit-identical either way.

    ``head_rows`` (see ``owned_head_span``): column h of ``ids`` holds only
    rows of head h's range, or -1, as the n-gram hash produces them. A shard
    then owns ids of at most ``owned_head_span`` consecutive columns, starting
    at the first head that ends past ``vocab_start``: only those columns are
    gathered (masked), and the rest of the row stays zero. A chunk then takes
    as many more tokens as keep one gather's index count within an unwindowed
    chunk's. It takes precedence over ``owned_pct`` when that span is narrower
    than the row. Bit-identical to the masked gather. ``first_head``: that first
    column (int32 scalar) where the caller already has it (``ngram_ids_kernel``).
    """
    token_count, heads = ids.shape
    embedding_dim = heads * head_dim
    carrier = jnp.int16 if table.dtype == jnp.int16 else jnp.int8
    if token_count == 0:
        return jnp.zeros((0, embedding_dim), carrier)
    assert chunk_tokens % 8 == 0, chunk_tokens
    window = head_window(head_rows, local_rows)
    span = heads if window is None else window[1]
    if span < heads:
        chunk_tokens = max(chunk_tokens, chunk_tokens * heads // span // 8 * 8)
    chunk = min(chunk_tokens, -(-token_count // 8) * 8)
    padded = jnp.pad(
        ids.astype(jnp.int32), ((0, (-token_count) % chunk), (0, 0)), constant_values=-1
    )
    start = jnp.asarray(vocab_start, jnp.int32).reshape(())

    def gather(chunk):
        owned = (chunk >= start) & (chunk < start + local_rows)
        local = jnp.where(owned, chunk - start, 0)
        bits = compact_rows(table, local, head_dim=head_dim)
        bits = jnp.where(owned[..., None], bits, jnp.zeros((), table.dtype))
        return jax.lax.bitcast_convert_type(bits, carrier)

    def gather_owned(chunk):
        flat = chunk.reshape(-1)
        rows = flat.shape[0]
        want = -(-rows * owned_pct // 100)
        cap = min(rows, -(-want // 8) * 8)
        owned = (flat >= start) & (flat < start + local_rows)
        pos = jnp.cumsum(owned.astype(jnp.int32)) - 1
        count = pos[-1] + 1
        slot = jnp.where(owned, pos, cap)
        comp_ids = jnp.zeros((cap,), jnp.int32).at[slot].set(flat - start, mode="drop")
        comp_src = (
            jnp.full((cap,), rows, jnp.int32)
            .at[slot]
            .set(jnp.arange(rows, dtype=jnp.int32), mode="drop")
        )

        def owned_only():
            bits = compact_rows(table, comp_ids, head_dim=head_dim)
            out = jnp.zeros((rows, head_dim), table.dtype)
            return out.at[comp_src].set(bits, mode="drop")

        def masked():
            local = jnp.where(owned, flat - start, 0)
            bits = compact_rows(table, local, head_dim=head_dim)
            return jnp.where(owned[:, None], bits, jnp.zeros((), table.dtype))

        bits = jax.lax.cond(count <= cap, owned_only, masked)
        bits = bits.reshape(chunk.shape + (head_dim,))
        return jax.lax.bitcast_convert_type(bits, carrier)

    body = gather_owned if owned_pct else gather
    if span < heads:
        assert len(head_rows) == heads, (len(head_rows), heads)
        first = first_head
        if first is None:
            ends = jnp.asarray(window[0], jnp.int32)
            first = jnp.minimum(jnp.sum(ends <= start, dtype=jnp.int32), heads - span)

        def body(chunk):
            window = jax.lax.dynamic_slice_in_dim(chunk, first, span, axis=1)
            bits = jnp.zeros(chunk.shape + (head_dim,), carrier)
            return jax.lax.dynamic_update_slice_in_dim(bits, gather(window), first, 1)

    result = jax.lax.map(body, padded.reshape(-1, chunk, heads))
    return result.reshape(-1, embedding_dim)[:token_count]


_LIMB = 16  # bits per limb of the 64-bit hash values (four int32 limbs)
_NIBBLE = 4  # bits the remainder absorbs per step


def _limbs(value: int) -> list[int]:
    return [(value >> (_LIMB * k)) & ((1 << _LIMB) - 1) for k in range(4)]


def _product(token, multiplier: int):
    """``token * multiplier mod 2**64`` as four 16-bit limbs, for int32
    ``token`` in [0, 2**31): every partial product is a wrapping int32 product
    of a 16-bit token half and a 16-bit multiplier limb, split into halves."""
    halves = (token & 0xFFFF, jax.lax.shift_right_logical(token, _LIMB))
    sums = [jnp.zeros_like(token) for _ in range(4)]
    for i, half in enumerate(halves):
        for k, limb in enumerate(_limbs(multiplier)):
            if not limb or i + k > 3:
                continue
            part = half * jnp.int32(limb)
            sums[i + k] = sums[i + k] + (part & 0xFFFF)
            if i + k < 3:
                sums[i + k + 1] = sums[i + k + 1] + jax.lax.shift_right_logical(
                    part, _LIMB
                )
    limbs, carry = [], jnp.zeros_like(token)
    for total in sums:
        total = total + carry
        limbs.append(total & 0xFFFF)
        carry = jax.lax.shift_right_logical(total, _LIMB)
    return limbs


def _remainder(limbs, divisors):
    """``value % divisors`` for the 64-bit value in four 16-bit ``limbs``:
    Horner over 4-bit groups from the top, each step a few conditional
    subtractions of ``divisor * 2**k`` (``rest * 16 + 15 < 2**31`` for divisors
    below 2**26). Exact integer arithmetic throughout."""
    rest = jnp.zeros_like(limbs[0])
    for limb in reversed(limbs):
        for shift in range(_LIMB - _NIBBLE, -1, -_NIBBLE):
            rest = rest * (1 << _NIBBLE) + (
                jax.lax.shift_right_logical(limb, shift) & ((1 << _NIBBLE) - 1)
            )
            for k in range(_NIBBLE - 1, -1, -1):
                scaled = divisors * (1 << k)
                rest = jnp.where(rest >= scaled, rest - scaled, rest)
    return rest


def _window_first(vocab_start, window):
    """``resident_lookup_raw``'s first head-window column, from scalar code."""
    ends, span = window
    owned_from = sum((vocab_start >= end).astype(jnp.int32) for end in ends)
    return jnp.minimum(owned_from, len(ends) - span)


def _hash_ngram_ids(
    ids_r,
    starts_r,
    context_at,
    requests: int,
    tokens_ref,
    *,
    multipliers,
    vocab_sizes,
    offsets,
    eos_token_id: int,
    heads_per_ngram: int,
):
    """``ngram_ids_kernel``'s int32 [T, heads] value inside a kernel: the SMEM
    token ids and starts, ``context_at(request, column)`` an SMEM read and
    ``tokens_ref`` a VMEM int32 [context_len + 1, T, heads] scratch."""
    context_len = len(multipliers) - 1
    _, token_count, heads = tokens_ref.shape
    req = jnp.int32(0)
    for t in range(token_count):
        req = jax.lax.while_loop(
            lambda r, t=t: (r < requests - 1) & (starts_r[r + 1] <= t),
            lambda r: r + 1,
            req,
        )
        pos = t - starts_r[req]
        values = [ids_r[t]]
        crossed = False
        for shift in range(1, context_len + 1):
            column = jnp.clip(context_len - shift + pos, 0, context_len - 1)
            token = context_at(req, column)
            if t >= shift:
                token = jnp.where(pos >= shift, ids_r[t - shift], token)
            token = jnp.where(crossed, eos_token_id, token)
            crossed = crossed | (token == eos_token_id)
            values.append(token)
        for shift, token in enumerate(values):
            tokens_ref[shift, pl.ds(t, 1), :] = jnp.full((1, heads), token)
    lane = jax.lax.broadcasted_iota(jnp.int32, (token_count, heads), 1)
    row = jax.lax.broadcasted_iota(jnp.int32, (token_count, heads), 0)

    def per_lane(values):
        out = jnp.full((token_count, heads), values[0], jnp.int32)
        for head, value in enumerate(values[1:], 1):
            out = jnp.where(lane == head, value, out)
        return out

    mixed = _product(tokens_ref[0], multipliers[0])
    hashed = mixed
    for shift in range(1, context_len + 1):
        term = _product(tokens_ref[shift], multipliers[shift])
        mixed = [a ^ b for a, b in zip(mixed, term, strict=True)]
        # Heads of n-gram block `shift - 1` hash its value.
        block = lane >= (shift - 1) * heads_per_ngram
        hashed = [jnp.where(block, m, h) for m, h in zip(mixed, hashed, strict=True)]
    ids = _remainder(hashed, per_lane(vocab_sizes)) + per_lane(offsets)
    return jnp.where(row < starts_r[requests], ids, -1)


def ngram_ids_kernel(
    input_ids,
    starts,
    context,
    *,
    multipliers,
    vocab_sizes,
    offsets,
    eos_token_id: int,
    heads_per_ngram: int,
    vocab_start=None,
    window=None,
):
    """``ngram_ids`` of every token, -1 from token ``starts[-1]`` on, in one
    Pallas call: int32 [tokens, heads]. With ``window`` (``head_window``) and the
    shard's ``vocab_start`` (int32 [1]), also the head window's first column
    (int32 [1]) as ``resident_lookup_raw`` derives it.

    ``input_ids`` int32 [T], ``starts`` int32 [R + 1] (the step's
    ``query_start_loc``), ``context`` int32 [R, ngram_size - 1] as
    ``ngram_ids`` takes them; the request and chunk position of each token are
    ``token_requests``'s (the last request whose start is at most the token).
    Each token's predecessors are picked in scalar code; the 64-bit hashes are
    exact limb arithmetic and the head remainders exact conditional
    subtractions on the vector unit. Tokens must lie in [0, 2**31) with
    ``token * multiplier < 2**63`` (``layer_multipliers``), as for
    ``ngram_ids``.
    """
    (token_count,) = input_ids.shape
    requests, context_len = context.shape
    heads = len(vocab_sizes)
    assert (
        len(multipliers) == context_len + 1 and heads == context_len * heads_per_ngram
    )
    assert max(vocab_sizes) < 1 << (31 - _NIBBLE - 1), vocab_sizes
    assert (window is None) == (vocab_start is None)
    if token_count == 0:
        assert window is None
        return jnp.zeros((0, heads), jnp.int32)

    hash_ids = functools.partial(
        _hash_ngram_ids,
        multipliers=multipliers,
        vocab_sizes=vocab_sizes,
        offsets=offsets,
        eos_token_id=eos_token_id,
        heads_per_ngram=heads_per_ngram,
    )

    def kernel(ids_r, starts_r, context_r, *refs):
        if window is None:
            out_ref, tokens_ref = refs
        else:
            start_r, out_ref, first_ref, tokens_ref = refs
            first_ref[0] = _window_first(start_r[0], window)
        out_ref[...] = hash_ids(
            ids_r, starts_r, lambda r, c: context_r[r, c], requests, tokens_ref
        )

    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    operands = [input_ids, starts, context]
    out_specs, out_shape = vmem, jax.ShapeDtypeStruct((token_count, heads), jnp.int32)
    if window is not None:
        operands.append(jnp.asarray(vocab_start).reshape(1))
        out_specs = (vmem, smem)
        out_shape = (out_shape, jax.ShapeDtypeStruct((1,), jnp.int32))
    return pl.pallas_call(
        kernel,
        in_specs=[smem] * len(operands),
        out_specs=out_specs,
        out_shape=out_shape,
        scratch_shapes=[pltpu.VMEM((context_len + 1, token_count, heads), jnp.int32)],
        name="ple_ngram_ids",
    )(*[x.astype(jnp.int32) for x in operands])


# ``head_embed_rows``'s ``bounds``, BOUND_COUNT int32 SMEM scalars: the PLE shard's
# first row, then ``get_masked_input_and_mask``'s arguments after the ids.
BOUND_COUNT = 6
(
    BOUND_PLE_START,
    BOUND_ORG_START,
    BOUND_ORG_END,
    BOUND_ORG_PADDING,
    BOUND_ADDED_START,
    BOUND_ADDED_END,
) = range(BOUND_COUNT)
_PLE_GROUP = 8  # table rows one DMA fetches: whole (4-row) packed groups


def head_embed_rows_supports(table_rows: int, head_dim: int, segment: int = 128):
    """Whether ``head_embed_rows`` takes a UINT8 PLE table of this geometry: each
    row's bytes span at most two segments, fetched in whole packed groups."""
    alignment = math.gcd(head_dim, segment)
    return (
        head_dim + segment - alignment <= 2 * segment
        and table_rows >= _PLE_GROUP
        and table_rows % 4 == 0
    )


def head_embed_rows(
    table,
    embedding,
    input_ids,
    starts,
    context,
    bounds,
    *,
    multipliers,
    vocab_sizes,
    offsets,
    eos_token_id: int,
    heads_per_ngram: int,
    local_rows: int,
    head_dim: int,
    window,
):
    """The token embedding's masked vocab-parallel rows and this shard's raw PLE
    rows of the step's n-gram ids, in one Pallas call: (BF16 [T, H], INT8
    [T, heads * head_dim]).

    The same values as the masked embedding lookup (``get_masked_input_and_mask``,
    a row gather, zero where masked) and as ``resident_lookup_raw`` of
    ``ngram_ids_kernel``'s ids with ``window`` (``head_window``): every element is
    a copy of one table element or zero. ``table`` is the UINT8 [rows, 128] PLE
    table, ``embedding`` the shard's BF16 [V, H] rows, ``context`` int32
    [ngram_size - 1, R] (the step's ``ngram_context`` transposed, the layout it
    arrives in) and ``bounds`` BOUND_COUNT int32 scalars or [1] arrays
    (``BOUND_*``). The scalars are copied to SMEM, the embedding rows (whole
    packed row pairs) are fetched while the ids hash, then one DMA per windowed
    id fetches the 8-row group holding its two segments.
    """
    (token_count,) = input_ids.shape
    context_len, requests = context.shape
    heads = len(vocab_sizes)
    ends, span = window
    table_rows, segment = table.shape
    vocab, hidden = embedding.shape
    alignment = math.gcd(head_dim, segment)
    rows_per_group = segment // alignment
    segments_per_group = head_dim // alignment
    assert table.dtype == jnp.uint8 and embedding.dtype == jnp.bfloat16
    assert len(multipliers) == context_len + 1 and len(ends) == heads
    assert head_embed_rows_supports(table_rows, head_dim, segment), table.shape
    assert vocab % 2 == 0 and token_count > 0, (vocab, token_count)
    hash_ids = functools.partial(
        _hash_ngram_ids,
        multipliers=multipliers,
        vocab_sizes=vocab_sizes,
        offsets=offsets,
        eos_token_id=eos_token_id,
        heads_per_ngram=heads_per_ngram,
    )
    slots = token_count * span
    window_lanes = pl.cdiv(segment - alignment + span * head_dim, segment) * segment

    assert len(bounds) == BOUND_COUNT, len(bounds)
    # The ids, starts and context stay in HBM and are DMA'd to SMEM here, all at
    # once, and the bounds are SMEM operands: XLA would otherwise stage each small
    # operand in VMEM (or concatenate them) ahead of the call.
    operands = [
        pltpu.with_memory_space_constraint(x.astype(jnp.int32), pltpu.HBM)
        for x in (input_ids, starts, context)
    ] + [table, embedding] + [b.reshape(1).astype(jnp.int32) for b in bounds]

    def kernel(*refs):
        ids_h, starts_h, context_h, table_h, embedding_h = refs[:5]
        bounds_s = refs[5 : len(operands)]
        (
            part_ref,
            raw_ref,
            ids_r,
            starts_r,
            context_r,
            place_v,
            place_r,
            tokens_ref,
            rows_v,
            groups_v,
            words_v,
            window_v,
            wide_ref,
            sems,
        ) = refs[len(operands) :]
        copies = [
            pltpu.make_async_copy(src, dst, sems.at[0])
            for src, dst in (
                (ids_h, ids_r),
                (starts_h, starts_r),
                (context_h, context_r),
            )
        ]
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()
        bounds_r = [b[0] for b in bounds_s]
        # get_masked_input_and_mask, then the gather's index clamp.
        org_start, org_end = bounds_r[BOUND_ORG_START], bounds_r[BOUND_ORG_END]
        added_start = bounds_r[BOUND_ADDED_START]
        added_end = bounds_r[BOUND_ADDED_END]
        added_offset = added_start - (org_end - org_start) - bounds_r[BOUND_ORG_PADDING]
        kept = []
        fetches = []
        for t in range(token_count):
            token = ids_r[t]
            in_org = (token >= org_start) & (token < org_end)
            in_added = (token >= added_start) & (token < added_end)
            offset = jnp.where(in_org, org_start, 0) + jnp.where(
                in_added, added_offset, 0
            )
            row = jnp.clip(
                jnp.where(in_org | in_added, token - offset, 0), 0, vocab - 1
            )
            kept.append((in_org | in_added, row % 2))
            first_row = pl.multiple_of(row - row % 2, 2)
            fetch = pltpu.make_async_copy(
                embedding_h.at[pl.ds(first_row, 2)],
                rows_v.at[pl.ds(2 * t, 2)],
                sems.at[1],
            )
            fetch.start()
            fetches.append(fetch)
        hashed = hash_ids(
            ids_r,
            starts_r,
            lambda r, c: context_r[c, r],
            requests,
            tokens_ref,
        )
        # compact_rows' addressing for every id at once: the 8-row group holding its
        # two segments, the first segment's row in it (-2: not owned) and its lane.
        start = bounds_r[BOUND_PLE_START]
        owned = (hashed >= start) & (hashed < start + local_rows)
        local = jnp.where(owned, hashed - start, 0)
        element = (local % rows_per_group) * head_dim
        seg = (local // rows_per_group) * segments_per_group + element // segment
        base = jnp.minimum(seg - seg % 4, table_rows - _PLE_GROUP)
        place_v[0] = base
        place_v[1] = jnp.where(owned, seg - base, -2)
        place_v[2] = element % segment
        to_smem = pltpu.make_async_copy(place_v, place_r, sems.at[0])
        to_smem.start()
        to_smem.wait()
        first = _window_first(start, window)
        for t in range(token_count):
            for c in range(span):
                fetch = pltpu.make_async_copy(
                    table_h.at[
                        pl.ds(pl.multiple_of(place_r[0, t, first + c], 4), _PLE_GROUP)
                    ],
                    groups_v.at[t * span + c],
                    sems.at[2],
                )
                fetch.start()
                fetches.append(fetch)
        for fetch in fetches:
            fetch.wait()
        for t in range(token_count):
            keep, odd = kept[t]
            pair = rows_v[pl.ds(2 * t, 2), :]
            chosen = jnp.where(odd == 1, pair[1:2], pair[0:1])
            part_ref[pl.ds(t, 1), :] = jnp.where(keep, chosen, jnp.zeros_like(chosen))
        words_v[...] = groups_v[...].astype(jnp.int32)
        # The window's columns, in lanes from the 128-lane block holding its first
        # byte: each id's two segment rows rotated once onto its column's lanes.
        block = first * head_dim // segment
        lane = jax.lax.broadcasted_iota(jnp.int32, (1, window_lanes), 1)
        for t in range(token_count):
            row = jnp.zeros((1, window_lanes), jnp.int32)
            for c in range(span):
                rel, shift = place_r[1, t, first + c], place_r[2, t, first + c]
                at = (first + c) * head_dim - block * segment
                split = jnp.where(rel >= 0, at + segment - shift, at)
                end = jnp.where(rel >= 0, at + head_dim, at)
                two = words_v[t * span + c, pl.ds(jnp.maximum(rel, 0), 2), :]
                turn = (at - shift) % segment
                lo = jnp.tile(
                    pltpu.roll(two[0:1], turn, 1), (1, window_lanes // segment)
                )
                hi = jnp.tile(
                    pltpu.roll(two[1:2], turn, 1), (1, window_lanes // segment)
                )
                row = jnp.where((lane >= at) & (lane < split), lo, row)
                row = jnp.where((lane >= split) & (lane < end), hi, row)
            window_v[pl.ds(t, 1), :] = row
        wide_ref[...] = jnp.zeros(wide_ref.shape, jnp.int32)
        for start_block in range(heads * head_dim // segment):
            width = min(window_lanes, heads * head_dim - start_block * segment)

            @pl.when(block == start_block)
            def _(start_block=start_block, width=width):
                wide_ref[:, pl.ds(start_block * segment, width)] = window_v[:, :width]

        raw_ref[...] = wide_ref[...].astype(jnp.int8)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    return pl.pallas_call(
        kernel,
        in_specs=[hbm] * 5 + [smem] * BOUND_COUNT,
        out_specs=(vmem, vmem),
        out_shape=(
            jax.ShapeDtypeStruct((token_count, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((token_count, heads * head_dim), jnp.int8),
        ),
        scratch_shapes=[
            pltpu.SMEM((token_count,), jnp.int32),
            pltpu.SMEM((requests + 1,), jnp.int32),
            pltpu.SMEM(context.shape, jnp.int32),
            pltpu.VMEM((3, token_count, heads), jnp.int32),
            pltpu.SMEM((3, token_count, heads), jnp.int32),
            pltpu.VMEM((context_len + 1, token_count, heads), jnp.int32),
            pltpu.VMEM((2 * token_count, hidden), jnp.bfloat16),
            pltpu.VMEM((slots, _PLE_GROUP, segment), jnp.uint8),
            pltpu.VMEM((slots, _PLE_GROUP, segment), jnp.int32),
            pltpu.VMEM((token_count, window_lanes), jnp.int32),
            pltpu.VMEM((token_count, heads * head_dim), jnp.int32),
            pltpu.SemaphoreType.DMA((3,)),
        ],
        name="ple_head_embed_rows",
    )(*operands)


def decode_embeddings(raw_embeddings, scale):
    if raw_embeddings.dtype == jnp.int16:
        return jax.lax.bitcast_convert_type(raw_embeddings, jnp.bfloat16)
    values = jax.lax.bitcast_convert_type(raw_embeddings, jnp.float8_e4m3fn)
    # FP8 E4M3 values are exactly representable in BF16, so the widening
    # needs no rounding barrier of its own (bit-identical).
    return _bf16(values.astype(jnp.bfloat16) * scale.astype(jnp.bfloat16))


def resident_lookup(
    table, ids, scale, *, vocab_start: int, local_rows: int, head_dim: int
):
    """Local numerical entry sharing exactly the production raw lookup."""
    return decode_embeddings(
        resident_lookup_raw(
            table,
            ids,
            vocab_start,
            local_rows=local_rows,
            head_dim=head_dim,
        ),
        scale,
    )


# Per-token reads of per-request tables are one-hot selects up to this many
# [tokens, requests] pairs (decode and verify steps) and gathers above it.
SELECT_MAX_PAIRS = 4096
# The torch-side reads (models/vllm/qwen4_exp/ple.py) are traced once for all the
# buckets of a program, so they choose by the table size only: selects up to this many
# requests.
SELECT_MAX_REQUESTS = 16


def request_rows(table, req, column=None):
    """``table[req]`` (``table[req, column]`` with ``column``) for in-range
    per-token indices ``req``.

    At decode sizes, compare-selects over the requests (and columns), which
    XLA fuses into their consumers, where a gather from a small table is an op
    of its own. Exactly one entry is picked either way, so values are equal.
    """
    requests = table.shape[0]
    if req.size * requests > SELECT_MAX_PAIRS:
        return table[req] if column is None else table[req, column]
    hit = req[:, None] == jnp.arange(requests, dtype=req.dtype)
    rows = _pick(hit.reshape(hit.shape + (1,) * (table.ndim - 1)), table[None])
    if column is None:
        return rows
    return _pick(column[:, None] == jnp.arange(rows.shape[1], dtype=column.dtype), rows)


def _pick(hit, values):
    """The one entry of ``values`` per row that ``hit`` marks along axis 1."""
    if values.dtype == jnp.bool_:
        return (hit & values).any(axis=1)
    return jnp.where(hit, values, 0).sum(axis=1, dtype=values.dtype)


def token_owners(query_start_loc, token_count: int, requests: int):
    """Each token's request (padding tokens map to the last one) and the
    first token of that request's chunk."""
    starts = query_start_loc.astype(jnp.int32)
    t = jnp.arange(token_count, dtype=jnp.int32)
    req = jnp.minimum(jnp.sum(t[:, None] >= starts[None, 1:], axis=1), requests - 1)
    return req, request_rows(starts[:-1], req)


def token_windows(x, history, rows, first, initial):
    """``[T, state_len, C]``: the history a chunk ending at each token carries,
    i.e. its inputs at chunk positions ``rel - state_len + 1 .. rel`` (token
    t's chunk starts at token ``first[t]``), reading positions before the
    chunk from history row ``rows[t]`` (zero where ``initial[t]`` is unset).
    """
    token_count, channels = x.shape
    state_len = history.shape[1]
    rel = jnp.arange(token_count, dtype=jnp.int32) - first
    positions = rel[:, None] + 1 - state_len + jnp.arange(state_len, dtype=jnp.int32)
    # A row gather from the flat [rows * state_len, C] history: indexing the
    # 3-D history by (row, position) made XLA relayout it and gather slowly
    # (token checkpoints, whole call at 16 tokens on v7x: 54 -> 27 us).
    past = history.reshape(-1, channels)[
        rows[:, None] * state_len + jnp.clip(positions + state_len, 0, state_len - 1)
    ]
    past = jnp.where(initial[:, None, None], past, 0)
    current = x[jnp.clip(first[:, None] + positions, 0, max(token_count - 1, 0))]
    return jnp.where((positions >= 0)[..., None], current, past.astype(x.dtype))


def token_taps(x, history, rows, first, initial, *, kernel: int, dilation: int):
    """``[kernel - 1, T, C]``: the input row each tap but the last of
    ``short_conv`` reads for each token (the last tap reads the token itself),
    tap-major so that every tap is a contiguous ``[T, C]`` slab. History rows
    and the initial-state mask are as in ``token_windows``."""
    token_count, channels = x.shape
    state_len = history.shape[1]
    distances = [state_len - tap * dilation for tap in range(kernel - 1)]
    assert min(distances) > 0 and distances[-1] == dilation, distances
    rel = jnp.arange(token_count, dtype=jnp.int32) - first
    positions = rel[None, :] - jnp.asarray(distances, jnp.int32)[:, None]
    index = rows[None, :] * state_len + jnp.clip(
        positions + state_len, 0, state_len - 1
    )
    # Whole 8-row tiles per tap, so splitting the gathered rows by tap is free.
    padded = -(-token_count // 8) * 8
    index = jnp.pad(index, ((0, 0), (0, padded - token_count)))
    past = history.reshape(-1, channels)[index.reshape(-1)]
    past = past.reshape(-1, padded, channels)[:, :token_count]
    past = jnp.where(initial[:, None], past, 0)
    # x[t - distance] as a static shift: it is the chunk input wherever the
    # position is in the chunk.
    current = jnp.stack([jnp.pad(x, ((d, 0), (0, 0)))[:token_count] for d in distances])
    return jnp.where((positions >= 0)[..., None], current, past.astype(x.dtype))


def windowed_conv(taps, x, weight, valid):
    """``short_conv``'s output from ``token_taps`` and the tokens ``x`` (the
    last tap): the same taps summed in the same order and dtypes, zero where
    ``valid`` is unset."""
    assert taps.shape[0] == weight.shape[-1] - 1, (taps.shape, weight.shape)
    accum = jnp.zeros(x.shape, jnp.float32)
    for tap in range(weight.shape[-1]):
        value = taps[tap] if tap < taps.shape[0] else x
        accum = accum + value.astype(jnp.float32) * weight[:, tap].astype(jnp.float32)
    return _conv_output(accum, valid)


def _conv_output(accum, valid):
    pre = _bf16(accum)
    output = _bf16(jax.nn.silu(pre.astype(jnp.float32)))
    return jnp.where(valid[:, None], output, 0)


def short_conv(
    x,
    weight,
    history,
    query_start_loc,
    state_indices,
    has_initial_states,
    *,
    dilation: int,
    request_owned_history: bool = False,
):
    """Configured dilated convolution with BF16 history [slots,state_len,C].

    Starts and slot indices are int32. The step metadata builder owns
    monotone starts in [0,T] and unique in-range slots; -1 denotes padded
    requests. Empty requests leave their slots untouched. Scratch is
    O(T*C + R*state_len*C), never R times the largest request length. History stores
    normalized gated values, not convolution results.

    Request-owned history uses identity slots for active requests. Its caller
    masks idle writes, so updated rows can be returned without a slot scatter.
    """
    token_count, channels = x.shape
    requests = state_indices.shape[0]
    if token_count == 0 or requests == 0:
        return jnp.zeros_like(x), history
    starts = query_start_loc.astype(jnp.int32)
    slots = state_indices.astype(jnp.int32)
    t = jnp.arange(token_count, dtype=jnp.int32)
    req = jnp.minimum(jnp.sum(t[:, None] >= starts[None, 1:], axis=1), requests - 1)
    first = request_rows(starts[:-1], req)
    relative = t - first
    valid = (t < starts[-1]) & (request_rows(slots, req) >= 0)
    safe_slots = jnp.clip(slots, 0, history.shape[0] - 1)
    state_len = history.shape[1]
    # VLLM_TPU_PLE_CONV_HISTORY_FAST: request-owned history starts at packed
    # position zero, so taps read history only for each request's first rows.
    fast_history = request_owned_history and envs.VLLM_TPU_PLE_CONV_HISTORY_FAST
    accum = jnp.zeros((token_count, channels), jnp.float32)
    for tap in range(weight.shape[-1]):
        distance = state_len - tap * dilation
        position = relative - distance
        # x[t - distance]: a static shift. Rows t < distance (zero here) have
        # position < 0 and take history or zero below.
        current = jnp.pad(x, ((distance, 0), (0, 0)))[:token_count]
        if fast_history and distance == 0:
            # Packed positions are nonnegative, so distance 0 reads no history.
            value = current
        elif (
            fast_history
            and state_len
            and distance > 0
            and requests * distance < token_count
        ):
            # History supplies only rows with relative < distance: gather
            # O(R*distance*C) elements instead of one history row per token.
            # Inactive scatter destinations are out of bounds and dropped.
            offsets = jnp.arange(distance, dtype=jnp.int32)
            past = history[safe_slots[:, None], state_len - distance + offsets]
            past = jnp.where(has_initial_states[:, None, None], past, 0)
            destinations = starts[:-1, None] + offsets
            lengths = starts[1:] - starts[:-1]
            active = (offsets < lengths[:, None]) & (slots[:, None] >= 0)
            destinations = jnp.where(active, destinations, token_count)
            value = jnp.where((position >= 0)[:, None], current, 0)
            value = value.at[destinations.reshape(-1)].set(
                past.reshape(-1, channels), mode="drop"
            )
        else:
            # A one-tap convolution has no historical state and only distance 0.
            past = (
                history[
                    request_rows(safe_slots, req),
                    jnp.clip(position + state_len, 0, state_len - 1),
                ]
                if state_len
                else jnp.zeros_like(x)
            )
            past = jnp.where(request_rows(has_initial_states, req)[:, None], past, 0)
            value = jnp.where((position >= 0)[:, None], current, past)
        accum = accum + value.astype(jnp.float32) * weight[:, tap].astype(jnp.float32)
    output = _conv_output(accum, valid)

    if state_len == 0:
        return output, history

    lengths = starts[1:] - starts[:-1]
    positions = lengths[:, None] - state_len + jnp.arange(state_len)[None, :]
    past = history[
        safe_slots[:, None], jnp.clip(positions + state_len, 0, state_len - 1)
    ]
    past = jnp.where(has_initial_states[:, None, None], past, 0)
    current = x[jnp.clip(starts[:-1, None] + positions, 0, token_count - 1)]
    updated = jnp.where((positions >= 0)[..., None], current, past)
    if request_owned_history:
        return output, updated
    # Scatter padding out of bounds with drop, so it cannot alias an active
    # slot (including when starts has repeated trailing entries).
    destinations = jnp.where((lengths > 0) & (slots >= 0), slots, history.shape[0])
    history = history.at[destinations].set(updated, mode="drop")
    return output, history
