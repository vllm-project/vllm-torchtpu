# SPDX-License-Identifier: Apache-2.0
"""Publish sliding-window attention into the shared INT32 word pool."""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels import rank_sort


def swa_word_pages(
    raw: jax.Array | tuple[jax.Array, jax.Array], page_size: int
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """View shared INT32 [rows,128] owners as 128-word SWA pages.

    The allocator's physical page stride/offset must map to whole 2*S-row
    pages. Banks split on page boundaries. This does not change ownership or
    allocate a second cache. Each token pair occupies four 128-word rows.
    """
    if type(page_size) is not int or (
        page_size not in (8, 16, 32, 64) and (page_size < 128 or page_size % 128)
    ):
        raise ValueError(
            "SWA page size must be 8,16,32,64 or a positive multiple of 128"
        )
    if isinstance(raw, tuple):
        return tuple(swa_word_pages(bank, page_size) for bank in raw)
    if (
        raw.ndim != 2
        or raw.shape[1] != 128
        or raw.dtype != jnp.int32
        or raw.shape[0] % (2 * page_size)
    ):
        raise ValueError("SWA owner must be INT32 [rows,128] with whole physical pages")
    return raw.reshape(-1, 2 * page_size, 128)


@functools.partial(
    jax.jit, donate_argnums=(0,), static_argnames=("page_size", "contiguous")
)
def write_swa_word_pool(
    raw: jax.Array | tuple[jax.Array, jax.Array],
    records: jax.Array,
    values: jax.Array,
    *,
    page_size: int,
    contiguous: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Publish SWA while preserving the shared flat word-row owner interface.

    ``contiguous`` declares records in token order of whole requests
    (`csa2.cache.prepare_swa_metadata`): distinct, with each record's pair
    partner, when present, in the adjacent token. They then pair without a
    sort (`_pack_contiguous`). Only rows of the null block (block 0, which
    holds no KV) may repeat: the sorting pack writes one of them, this one
    several.
    """
    swa_word_pages(raw, page_size)
    return _publish_swa_sc(raw, records, values, page_size, contiguous=contiguous)


def _publish_swa_sc(raw, records, values, page_size, planned=None, contiguous=False):
    """Publish each token pair once, preserving any unmodified BF16 half.

    ``values`` are BF16, or INT32 words holding each value's bits in the low
    half (`qa_rope`'s ``kv_words``), which the planned writer reads as is.
    ``planned`` (plan, group, shift) packs ``records`` from a
    `swa_publish_plan` of the unshifted records instead of sorting them again.
    ``contiguous``: see `write_swa_word_pool`.
    """
    if (
        values.ndim != 2
        or values.shape[1] != 512
        or values.dtype not in (jnp.bfloat16, jnp.int32)
    ):
        raise ValueError("SWA values must be BF16 [N,512] or their INT32 words")
    if records.shape != values.shape[:1] or records.dtype != jnp.int32:
        raise ValueError("SWA records must be INT32 [N]")
    if not records.size:
        return raw
    banks = raw if isinstance(raw, tuple) else (raw,)
    capacity = sum(bank.shape[0] for bank in banks) // 2
    if planned is None and records.size <= TC_PUBLISH_MAX_RECORDS:
        ids, words, masks = _pack_native(records, _bf16(values), capacity, page_size)
        return _publish_packed_tc(banks, ids, words, masks, raw)
    info = pltpu.get_tpu_info().sparse_core
    assert info is not None
    lanes, cores = info.num_lanes, info.num_cores * info.num_subcores
    from vllm_torchtpu.kernels.experimental import decode_preparation as prep

    if prep.admit(
        "swa_pack",
        None if page_size == 64 else f"SWA page size {page_size}, kernel 64",
        tokens=records.shape[0],
        buckets=prep.SWA_PACK_TOKENS,
    ):
        padded = -(-records.size // (lanes * cores)) * (lanes * cores)
        ids, words, masks = prep.swa_word_pool_pack(
            records, _bf16(values), capacity=capacity, padded=padded
        )
    elif planned is not None:
        return _publish_planned(banks, values, *planned, page_size, capacity, info, raw)
    elif contiguous:
        ids, words, masks = _pack_contiguous(
            records, _bf16(values), capacity, page_size, lanes * cores
        )
    else:
        rows = -(-4 * records.size // (lanes * cores)) * (lanes * cores)
        ids, words, masks = _pack_native(
            records, _bf16(values), capacity, page_size, slots=rows // 4
        )
        padding = rows - ids.size
        ids = jnp.pad(ids, (0, padding), constant_values=-1)
        words = jnp.pad(words, ((0, padding), (0, 0)))
        masks = jnp.pad(masks, ((0, padding), (0, 0)))
    return _publish_packed(banks, ids, words, masks, info, raw)


def _bf16(values):
    """BF16 values from `_publish_swa_sc`'s values or INT32 words."""
    if values.dtype == jnp.bfloat16:
        return values
    return jax.lax.bitcast_convert_type(values.astype(jnp.uint16), jnp.bfloat16)


def _pack_native(records, values, capacity, page_size, slots=None):
    """XLA sort/pair of SWA records into 128-word physical rows.

    ``slots`` (at least the record count) asks for that many records' rows,
    the tail as `_publish_swa_sc` pads it (id -1, zero words and masks); the
    rank path builds them in place, the sort path returns its rows unpadded.
    """
    valid = (records >= page_size) & (records < capacity)
    local = jnp.where(valid, records, capacity)
    if records.size <= rank_sort.RANK_SORT_MAX:
        slots = records.size if slots is None else slots
        hit = rank_sort.rank_hits(rank_sort.stable_rank(local), slots)
        real = jnp.arange(slots) < records.size
        # A padding slot holds `capacity`: no boundary, so its id is -1.
        ids = jnp.where(real, rank_sort.take_ranked(hit, local), capacity)
        words16 = jax.lax.bitcast_convert_type(values, jnp.uint16).astype(jnp.int32)
        bits = rank_sort.take_ranked(hit, words16).astype(jnp.uint32)
    else:
        real = None
        order = jnp.argsort(local, stable=True)
        ids = local[order]
        bits = jax.lax.bitcast_convert_type(values[order], jnp.uint16)
        bits = bits.astype(jnp.uint32)
    pairs, boundary, even, has_odd, words = _pair_rows(ids, bits, capacity)
    masks = _pair_masks(even, has_odd)
    if real is not None:
        masks = jnp.where(real, masks, 0)
    masks = jnp.broadcast_to(masks[:, None, None], (ids.size, 4, 128)).reshape(-1, 128)
    physical = pairs[:, None] * 4 + jnp.arange(4, dtype=jnp.int32)[None, :]
    physical = jnp.where(boundary[:, None], physical, -1).reshape(-1)
    return physical, words.reshape(-1, 128), masks


def _pack_contiguous(records, values, capacity, page_size, block):
    """`_pack_native` for records whose pair partners are adjacent tokens.

    Each physical pair is still written by exactly one row with the same word
    and mask, so the published pool is identical. Rows come out in token order
    instead of record order, padded to whole ``block``s of tokens and
    segment-major (row s * padded + t is segment s of token t), so each pair
    keeps one mask row (``masks[r % padded]``, see `_publish_packed`).
    """
    padded = -(-records.size // block) * block
    valid = (records >= page_size) & (records < capacity)
    ids = jnp.pad(
        jnp.where(valid, records, capacity),
        (0, padded - records.size),
        constant_values=capacity,
    )
    bits = jax.lax.bitcast_convert_type(values, jnp.uint16).astype(jnp.uint32)
    bits = jnp.pad(bits, ((0, padded - records.size), (0, 0)))
    pairs, boundary, even, has_odd, words = _pair_rows(ids, bits, capacity)
    words = words.reshape(padded, 4, 128).transpose(1, 0, 2).reshape(-1, 128)
    masks = jnp.broadcast_to(_pair_masks(even, has_odd)[:, None], (padded, 128))
    physical = jnp.arange(4, dtype=jnp.int32)[:, None] + pairs[None, :] * 4
    physical = jnp.where(boundary[None, :], physical, -1).reshape(-1)
    return physical, words, masks


def _pair_rows(ids, bits, capacity):
    """Pair each record with the next row's when that row holds its partner.

    Returns per row its pair, whether it writes the pair, whether it is the
    even half, whether the odd half is written, and the [N, 512] pair words.
    """
    next_ids = jnp.concatenate((ids[1:], jnp.array([capacity], jnp.int32)))
    pairs = ids // 2
    boundary = (ids < capacity) & jnp.concatenate(
        (jnp.ones(1, jnp.bool_), pairs[1:] != pairs[:-1])
    )
    even = ids % 2 == 0
    has_odd = (~even) | (next_ids // 2 == pairs)
    next_bits = jnp.concatenate((bits[1:], jnp.zeros((1, 512), jnp.uint32)))
    low = jnp.where(even[:, None], bits, jnp.uint32(0))
    high = jnp.where(even[:, None], next_bits, bits)
    high = jnp.where(has_odd[:, None], high, jnp.uint32(0))
    words = jax.lax.bitcast_convert_type(low | (high << 16), jnp.int32)
    return pairs, boundary, even, has_odd, words


def _pair_masks(even, has_odd):
    return jnp.where(even, jnp.int32(65535), jnp.int32(0)) | jnp.where(
        has_odd, jnp.int32(-65536), jnp.int32(0)
    )


# Larger SWA calls keep the native pack.
SWA_PLAN_MAX_TOKENS = 1024


class SwaPublishPlan(NamedTuple):
    """Record-only part of SWA publishes, for G record vectors at once (one
    per SWA block table); layers using one vector differ by a whole-page row
    shift (see `swa_publish_plan`)."""

    # [G * 3 * P], flat as the SparseCore writer reads it: per group, per
    # sorted slot, the first pool row its pair writes before the shift
    # (4 * pair, -1 for none), then the segment-0 rows of its low and high
    # values in `_value_rows` (masks drop the halves the pair does not
    # write). Value rows are -1 only in writer blocks without a record.
    rows: jax.Array
    masks: jax.Array  # [G * P, 128] per slot: the BF16 halves its pair writes


def swa_plan_slots(records: int) -> int:
    """Slots P of a plan: its 4P / L writer blocks (L lanes) split evenly
    over the SparseCore workers."""
    info = pltpu.get_tpu_info().sparse_core
    assert info is not None
    block = info.num_lanes * info.num_cores * info.num_subcores
    return -(-4 * records // block) * block // 4


def swa_publish_plan(records: jax.Array) -> SwaPublishPlan:
    """Sort and pair each row of ``records`` [G, N] once for every layer that
    publishes it.

    A row shift by whole pages keeps the sort order, the pairs and their
    parity, so only the bounds check and the row ids move per layer
    (`write_swa_word_pool_planned`). Every non-padding record is planned here;
    the per-layer check drops what `_pack_native` would drop for the shifted
    records. Both slots of a pair share a page, so they share that verdict.
    """
    if records.ndim != 2 or records.dtype != jnp.int32:
        raise ValueError("SWA records must be INT32 [G, N]")
    info = pltpu.get_tpu_info().sparse_core
    assert info is not None
    rows, masks = jax.vmap(functools.partial(_plan_records, lanes=info.num_lanes))(
        records
    )
    return SwaPublishPlan(rows.reshape(-1), masks.reshape(-1, 128))


def _plan_records(records, lanes):
    n = records.size
    slots = swa_plan_slots(n)
    padding = jnp.iinfo(jnp.int32).max
    key = jnp.where(records >= 0, records, padding)
    if n <= rank_sort.RANK_SORT_MAX:
        hit = rank_sort.rank_hits(rank_sort.stable_rank(key))
        order = rank_sort.take_ranked(hit, jnp.arange(n, dtype=jnp.int32))
        ids = rank_sort.take_ranked(hit, key)
    else:
        order = jnp.argsort(key, stable=True).astype(jnp.int32)
        ids = key[order]
    pairs = ids // 2
    first = (ids < padding) & jnp.concatenate(
        (jnp.ones(1, jnp.bool_), pairs[1:] != pairs[:-1])
    )[:n]
    next_ids = jnp.concatenate((ids[1:], jnp.array([padding], jnp.int32)))[:n]
    next_order = jnp.concatenate((order[1:], jnp.zeros(1, jnp.int32)))[:n]
    even = ids % 2 == 0
    has_odd = (~even) | (next_ids // 2 == pairs)
    pad = (0, slots - n)
    # Only a pair's first slot writes. Records sort first, so a writer block
    # holds one iff its first slot does; the others are skipped. In the rest
    # every lane gathers real value rows (ignored lanes in these gathers gave
    # intermittently wrong words on v7x): a slot's own token stands in for a
    # half its mask drops.
    spare = jnp.arange(slots - n, dtype=jnp.int32) % n
    sorted_ids = jnp.pad(ids, pad, constant_values=padding)
    written = jnp.repeat(sorted_ids[::lanes] < padding, lanes)

    def value_rows(token):
        return jnp.where(written, _value_row(jnp.concatenate((token, spare)), 0), -1)

    masks = jnp.where(even, jnp.int32(65535), 0) | jnp.where(
        has_odd, jnp.int32(-65536), 0
    )
    return (
        jnp.concatenate(
            (
                jnp.pad(jnp.where(first, pairs * 4, -1), pad, constant_values=-1),
                value_rows(order),
                value_rows(jnp.where(even & has_odd, next_order, order)),
            )
        ),
        jnp.broadcast_to(jnp.pad(masks, pad)[:, None], (slots, 128)),
    )


def _value_row(token, segment):
    """Row of (token, 128-word segment) in `_value_rows`."""
    return ((token >> 3) * 4 + segment) * 8 + (token & 7)


def _value_rows(values):
    """Values as 32-bit words, [4T', 128] in [T, 512]'s own tiled order
    (8-token blocks, segment-major), so no relayout feeds the writer."""
    tokens = -(-values.shape[0] // 8) * 8
    bits = values
    if values.dtype == jnp.bfloat16:
        # Integer widening keeps every BF16 bit pattern (NaN payloads, denormals).
        bits = jax.lax.bitcast_convert_type(values, jnp.uint16).astype(jnp.int32)
    bits = jnp.pad(bits, ((0, tokens - values.shape[0]), (0, 0)))
    return bits.reshape(tokens // 8, 8, 4, 128).transpose(0, 2, 1, 3).reshape(-1, 128)


@functools.partial(
    jax.jit, donate_argnums=(0,), static_argnames=("group", "shift", "page_size")
)
def write_swa_word_pool_planned(
    raw: jax.Array | tuple[jax.Array, jax.Array],
    records: jax.Array,
    values: jax.Array,
    plan: SwaPublishPlan,
    *,
    group: int,
    shift: int,
    page_size: int,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """`write_swa_word_pool` of ``records``: row ``group`` of ``plan``'s
    records moved by ``shift`` rows (``where(r >= 0, r + shift, r)``).

    Where the fused TC pack is not admitted, the SparseCore writer packs the
    values itself; the plan supplies everything that depends on records.
    """
    swa_word_pages(raw, page_size)
    if records.size > SWA_PLAN_MAX_TOKENS:
        raise ValueError(f"SWA plans cover at most {SWA_PLAN_MAX_TOKENS} records")
    return _publish_swa_sc(raw, records, values, page_size, (plan, group, shift))


def _publish_planned(banks, values, plan, group, shift, page_size, capacity, info, raw):
    """Pack and read-modify-write planned, shifted SWA rows on SparseCore.

    Writer block (q, j) holds 128-word segment j of the pairs of slots
    [qL, qL + L) (L lanes); it gathers their low and high value segments by
    row, so the TensorCore only widens the values to one 32-bit word per BF16.
    """
    if shift % page_size:
        raise ValueError("SWA plans move by whole pages only")
    lanes, cores = info.num_lanes, info.num_cores * info.num_subcores
    slots = swa_plan_slots(values.shape[0])
    if plan.masks.shape[0] * 3 != plan.rows.size or plan.masks.shape[0] % slots:
        raise ValueError("SWA plan does not match the layer's token count")
    if not 0 <= group < plan.masks.shape[0] // slots:
        raise ValueError(f"SWA plan has no group {group}")
    if cores % 4:
        raise ValueError("SWA writer workers must split into whole segment sets")
    slot_blocks = slots // lanes  # per group
    bits = _value_rows(values)
    mesh = plsc.VectorSubcoreMesh(
        num_cores=info.num_cores,
        num_subcores=info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    owners = tuple(jax.new_ref(bank) for bank in banks)

    def kernel(
        rows_ref, masks_ref, bits_ref, out_refs, old_ref, word_ref, high_ref, sem
    ):
        core = jax.lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))
        segment = core % 4  # worker w writes blocks 4q + w % 4

        def gather(source, indices, target, semaphore):
            copy = pltpu.make_async_copy(
                source.at[plsc.Indices(indices, ignored_value=-1)], target, semaphore
            )
            copy.start()
            return copy

        def store(pool_ref, low_ref, hi_ref, mask_ref):
            lows = low_ref[...]

            @pl.when(lows[0] >= 0)
            def _():
                rows = 8 * segment  # `_value_row` steps 8 rows per segment
                low = gather(bits_ref, lows + rows, word_ref, sem.at[len(banks)])
                high = gather(
                    bits_ref, hi_ref[...] + rows, high_ref, sem.at[len(banks) + 1]
                )
                # Shift and page are even: the pair moves by shift // 2.
                moved = pool_ref[...] + segment + 2 * shift
                selected = jnp.where(
                    (pool_ref[...] >= 0)
                    & (moved >= 2 * page_size)
                    & (moved < 2 * capacity),
                    moved,
                    -1,
                )
                mask = mask_ref[...]
                base = 0
                for bank in range(len(banks)):
                    valid = (selected >= base) & (
                        selected < base + banks[bank].shape[0]
                    )
                    indices = jnp.where(valid, selected - base, -1)
                    read = gather(out_refs[bank], indices, old_ref, sem.at[bank])
                    if bank == 0:
                        low.wait()
                        high.wait()
                        word_ref[...] = (word_ref[...] | (high_ref[...] << 16)) & mask
                    read.wait()
                    old_ref[...] = (old_ref[...] & ~mask) | word_ref[...]
                    write = pltpu.make_async_copy(
                        old_ref,
                        out_refs[bank].at[plsc.Indices(indices, ignored_value=-1)],
                        sem.at[bank],
                    )
                    write.start()
                    write.wait()
                    base += banks[bank].shape[0]

        def slot_block(field):
            first = (group * 3 + field) * slot_blocks
            return pl.BlockSpec((lanes,), lambda b: (first + (b * cores + core) // 4,))

        pltpu.emit_pipeline(
            store,
            grid=(4 * slot_blocks // cores,),
            in_specs=(
                slot_block(0),
                slot_block(1),
                slot_block(2),
                pl.BlockSpec(
                    (lanes, 128),
                    lambda b: (group * slot_blocks + (b * cores + core) // 4, 0),
                ),
            ),
        )(rows_ref, rows_ref, rows_ref, masks_ref)

    pl.kernel(
        kernel,
        mesh=mesh,
        out_type=(),
        scratch_types=(
            pltpu.VMEM((lanes, 128), jnp.int32),
            pltpu.VMEM((lanes, 128), jnp.int32),
            pltpu.VMEM((lanes, 128), jnp.int32),
            pltpu.SemaphoreType.DMA((len(banks) + 2,)),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        name="publish_swa_word_pool_planned",
    )(plan.rows, plan.masks, bits, owners)
    result = tuple(jax.freeze(owner) for owner in owners)
    return result if isinstance(raw, tuple) else result[0]


# Up to this many records an unplanned publish read-modify-writes its rows
# from the TensorCore. A program that runs a SparseCore kernel pays a fixed
# SparseCore start and drain (~8 + ~7 us measured on tpu7x per program); the
# DSpark draft-KV program's only SparseCore work is this publish at decode.
# At 192 records its three publishes still take 42 us here against 54 us.
TC_PUBLISH_MAX_RECORDS = 192


def _publish_packed_tc(banks, ids, words, masks, raw, interpret=False):
    """`_publish_packed` on the TensorCore: each pair's four rows DMA in and
    out of VMEM as one block, merged as the SparseCore writer merges them."""
    num_rows = ids.size
    if masks.shape[0] != num_rows or num_rows % 4:
        raise ValueError("TensorCore SWA publish takes whole pairs of rows")
    starts = [0]
    for bank in banks:
        if bank.shape[0] % 4:
            raise ValueError("SWA word pool banks hold whole pairs of rows")
        starts.append(starts[-1] + bank.shape[0])

    def kernel(ids_ref, words_ref, masks_ref, *refs):
        owners = refs[len(banks) : 2 * len(banks)]
        rows, sem = refs[2 * len(banks) :]

        def start_all(to_rows):
            # `_pack_native` gives a pair's rows 4 * pair + [0, 4), or -1.
            def body(pair, started):
                row = ids_ref[4 * pair]
                for bank, owner in enumerate(owners):
                    local = row - starts[bank]
                    hit = (local >= 0) & (row < starts[bank + 1])

                    @pl.when(hit)
                    def _(owner=owner, local=local):
                        pool_rows = owner.at[pl.ds(local, 4)]
                        vmem_rows = rows.at[pl.ds(4 * pair, 4)]
                        src, dst = (
                            (pool_rows, vmem_rows)
                            if to_rows
                            else (vmem_rows, pool_rows)
                        )
                        pltpu.make_async_copy(src, dst, sem).start()

                    started += hit.astype(jnp.int32)
                return started

            return jax.lax.fori_loop(0, num_rows // 4, body, jnp.int32(0))

        def wait_all(count):
            # Every copy moves four 128-word rows: any such descriptor waits.
            @pl.loop(0, count)
            def _(_):
                block = pl.ds(0, 4)
                pltpu.make_async_copy(owners[0].at[block], rows.at[block], sem).wait()

        wait_all(start_all(to_rows=True))
        rows[...] = (rows[...] & ~masks_ref[...]) | words_ref[...]
        wait_all(start_all(to_rows=False))

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    owners = pl.pallas_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct(b.shape, b.dtype) for b in banks),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[vmem, vmem] + [hbm] * len(banks),
            out_specs=tuple(hbm for _ in banks),
            scratch_shapes=[
                pltpu.VMEM((num_rows, 128), jnp.int32),
                pltpu.SemaphoreType.DMA(()),
            ],
        ),
        input_output_aliases={3 + b: b for b in range(len(banks))},
        name="publish_swa_word_pool_tc",
        interpret=interpret,
    )(ids, words, masks, *banks)
    return owners if isinstance(raw, tuple) else owners[0]


def _publish_packed(banks, ids, words, masks, info, raw):
    """Read-modify-write packed SWA rows into the word pool on SparseCore.

    Row r's mask is ``masks[r % len(masks)]``: the fused pack shares one mask
    row across a pair's four segment-major rows; native masks are per row.
    """
    lanes, cores = info.num_lanes, info.num_cores * info.num_subcores
    if ids.size % masks.shape[0] or masks.shape[0] % lanes:
        raise ValueError("SWA masks must tile the row ids in whole lane blocks")
    mask_blocks = masks.shape[0] // lanes
    mesh = plsc.VectorSubcoreMesh(
        num_cores=info.num_cores,
        num_subcores=info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    owners = tuple(jax.new_ref(bank) for bank in banks)

    def kernel(ids_ref, values_ref, masks_ref, out_refs, old_ref, sem):
        core = jax.lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))

        def store(selected, word, mask):
            base = 0
            for bank in range(len(banks)):
                valid = (selected[...] >= base) & (
                    selected[...] < base + banks[bank].shape[0]
                )
                indices = plsc.Indices(
                    jnp.where(valid, selected[...] - base, -1), ignored_value=-1
                )
                read = pltpu.make_async_copy(
                    out_refs[bank].at[indices], old_ref, sem.at[bank]
                )
                read.start()
                read.wait()
                old_ref[...] = (old_ref[...] & ~mask[...]) | word[...]
                write = pltpu.make_async_copy(
                    old_ref, out_refs[bank].at[indices], sem.at[bank]
                )
                write.start()
                write.wait()
                base += banks[bank].shape[0]

        pltpu.emit_pipeline(
            store,
            grid=(ids.size // (lanes * cores),),
            in_specs=(
                pl.BlockSpec((lanes,), lambda b: (b * cores + core,)),
                pl.BlockSpec((lanes, 128), lambda b: (b * cores + core, 0)),
                pl.BlockSpec(
                    (lanes, 128), lambda b: ((b * cores + core) % mask_blocks, 0)
                ),
            ),
        )(ids_ref, values_ref, masks_ref)

    pl.kernel(
        kernel,
        mesh=mesh,
        out_type=(),
        scratch_types=(
            pltpu.VMEM((lanes, 128), jnp.int32),
            pltpu.SemaphoreType.DMA((len(banks),)),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        name="publish_swa_word_pool",
    )(ids, words, masks, owners)
    result = tuple(jax.freeze(owner) for owner in owners)
    return result if isinstance(raw, tuple) else result[0]
