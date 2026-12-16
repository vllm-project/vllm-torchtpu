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
"""Publish sliding-window attention into the shared INT32 word pool."""

import functools
from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc


def _swa_word_pages_one(raw: jax.Array, page_size: int) -> jax.Array:
    if (
        raw.ndim != 2
        or raw.shape[1] != 128
        or raw.dtype != jnp.int32
        or raw.shape[0] % (2 * page_size)
    ):
        raise ValueError("SWA owner must be INT32 [rows,128] with whole physical pages")
    return raw.reshape(-1, 2 * page_size, 128)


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
        return (
            _swa_word_pages_one(raw[0], page_size),
            _swa_word_pages_one(raw[1], page_size),
        )
    return _swa_word_pages_one(raw, page_size)


@functools.partial(
    jax.jit,
    donate_argnums=(0,),
    static_argnames=("page_size", "shift", "adjacent"),
)
def write_swa_word_pool(
    raw: jax.Array | tuple[jax.Array, jax.Array],
    records: jax.Array,
    values: jax.Array,
    *,
    page_size: int,
    shift: int = 0,
    adjacent: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Publish SWA while preserving the shared flat word-row owner interface.

    Each valid record lands at ``record + shift``, a whole number of pages.
    Layers that share records and differ only in their row offset pass the
    same ``records``, so XLA computes their sort and masks once.

    ``adjacent`` promises the records of csa2's contiguous requests
    (`prepare_swa_metadata`): no valid record repeats, and the two records of
    a pair, when both are present, are neighbouring tokens, even record
    first. Pairs then form from each token's neighbours, without a sort or a
    gather of the values.
    """
    swa_word_pages(raw, page_size)
    return _publish_swa_sc(raw, records, values, page_size, shift, adjacent)


# Masks for the two packed BF16 halves inside an INT32 SWA word.
_LOW_HALF_MASK = 0xFFFF
_HIGH_HALF_MASK = -0x10000


def _padded_quarter_block(tokens: int, lanes: int, cores: int) -> int:
    """Round token count to a quarter SparseCore block (4 segment rows/token)."""
    block = lanes * cores
    if block % 4:
        raise ValueError(f"SparseCore block {block} must be divisible by 4")
    quarter = block // 4
    return -(-tokens // quarter) * quarter


def _publish_swa_sc(
    raw: jax.Array | tuple[jax.Array, jax.Array],
    records: jax.Array,
    values: jax.Array,
    page_size: int,
    shift: int = 0,
    adjacent: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Publish each token pair once, preserving any unmodified BF16 half."""
    if values.ndim != 2 or values.shape[1] != 512 or values.dtype != jnp.bfloat16:
        raise ValueError("SWA values must be BF16 [N,512]")
    if records.shape != values.shape[:1] or records.dtype != jnp.int32:
        raise ValueError("SWA records must be INT32 [N]")
    if not records.size:
        return raw
    if shift < 0 or shift % page_size:
        raise ValueError(
            "SWA record shift must be a non-negative multiple of page_size"
        )
    banks = raw if isinstance(raw, tuple) else (raw,)
    capacity = sum(bank.shape[0] for bank in banks) // 2
    effective_capacity = max(0, capacity - shift)
    info = pltpu.get_tpu_info().sparse_core
    assert info is not None
    lanes, cores = info.num_lanes, info.num_cores * info.num_subcores
    from vllm_torchtpu.kernels.experimental.deepseek_v41 import (
        decode_preparation as prep,
    )

    problem = prep.first_problem(
        (page_size == 64, f"SWA page size {page_size}, kernel 64"),
        ((version := prep.tpu_version_problem()) is None, version or ""),
    )
    if prep.admit(
        "swa_pack",
        problem,
        tokens=records.shape[0],
        buckets=prep.SWA_PACK_TOKENS,
    ):
        # The pack emits four segment-major rows per token, so tokens pad to a
        # quarter block: each pipeline step then covers all four segments of
        # a quarter of the tokens instead of one segment of all of them, and
        # a decode step's records (72 tokens) take one read-modify-write round
        # instead of four (v7: SparseCore publish 3.9 -> 1.9 us, with the
        # smaller pack 27.6 -> 23.2 us per layer).
        padded = _padded_quarter_block(records.size, lanes, cores)
        ids, words, masks = prep.swa_word_pool_pack(
            records, values, capacity=effective_capacity, padded=padded
        )
    elif adjacent:
        padded = _padded_quarter_block(records.size, lanes, cores)
        ids, words, masks = _pack_adjacent(
            records, values, effective_capacity, page_size, padded
        )
    else:
        ids, words, masks = _pack_native(records, values, effective_capacity, page_size)
        padding = -ids.size % (lanes * cores)
        ids = jnp.pad(ids, (0, padding), constant_values=-1)
        words = jnp.pad(words, ((0, padding), (0, 0)))
        masks = jnp.pad(masks, ((0, padding), (0, 0)))
    # A token pair spans four 128-word rows.
    return _publish_packed(banks, ids, words, masks, info, raw, offset=2 * shift)


def _pack_adjacent(records, values, capacity, page_size, padded):
    """Pair `adjacent` SWA records from their neighbours (see `write_swa_word_pool`).

    The same rows and masks as `_pack_native` for such records, laid out like
    the fused pack: row ``j * padded + t`` is 128-word segment j of token t's
    pair and token t's mask row serves all four, so the values are read once,
    in token order, and no mask or word row is copied per segment.
    """
    n = records.size
    valid = (records >= page_size) & (records < capacity)
    ids = jnp.where(valid, records, -1)
    none = jnp.full((1,), -1, jnp.int32)
    previous = jnp.concatenate((none, ids[:-1]))
    following = jnp.concatenate((ids[1:], none))
    even = valid & (ids % 2 == 0)
    has_odd = even & (following == ids + 1)
    # An odd record whose even partner precedes it is written by that partner.
    writer = even | (valid & (previous != ids - 1))
    bits = jax.lax.bitcast_convert_type(values, jnp.uint16).astype(jnp.uint32)
    next_bits = jnp.concatenate((bits[1:], jnp.zeros((1, 512), jnp.uint32)))
    low = jnp.where(even[:, None], bits, jnp.uint32(0))
    high = jnp.where(
        even[:, None], jnp.where(has_odd[:, None], next_bits, jnp.uint32(0)), bits
    )
    words = jax.lax.bitcast_convert_type(low | (high << 16), jnp.int32)
    words = jnp.pad(words, ((0, padded - n), (0, 0)))
    words = jnp.concatenate([words[:, 128 * j : 128 * (j + 1)] for j in range(4)])
    masks = jnp.where(even, jnp.int32(_LOW_HALF_MASK), jnp.int32(0)) | jnp.where(
        has_odd | ~even, jnp.int32(_HIGH_HALF_MASK), jnp.int32(0)
    )
    masks = jnp.broadcast_to(jnp.pad(masks, (0, padded - n))[:, None], (padded, 128))
    pairs = jnp.pad(
        jnp.where(writer, ids // 2, -1), (0, padded - n), constant_values=-1
    )
    physical = jnp.concatenate(
        [jnp.where(pairs >= 0, pairs * 4 + j, -1) for j in range(4)]
    )
    return physical, words, masks


def _pack_native(records, values, capacity, page_size):
    """XLA sort/pair of SWA records into 128-word physical rows (unpadded)."""
    valid = (records >= page_size) & (records < capacity)
    local = jnp.where(valid, records, capacity)
    order = jnp.argsort(local, stable=True)
    ids = local[order]
    next_ids = jnp.concatenate((ids[1:], jnp.array([capacity], jnp.int32)))
    pairs = ids // 2
    boundary = (ids < capacity) & jnp.concatenate(
        (jnp.ones(1, jnp.bool_), pairs[1:] != pairs[:-1])
    )
    even = ids % 2 == 0
    has_odd = (~even) | (next_ids // 2 == pairs)
    bits = jax.lax.bitcast_convert_type(values[order], jnp.uint16).astype(jnp.uint32)
    next_bits = jnp.concatenate((bits[1:], jnp.zeros((1, 512), jnp.uint32)))
    low = jnp.where(even[:, None], bits, jnp.uint32(0))
    high = jnp.where(even[:, None], next_bits, bits)
    high = jnp.where(has_odd[:, None], high, jnp.uint32(0))
    words = jax.lax.bitcast_convert_type(low | (high << 16), jnp.int32).reshape(-1, 128)
    masks = jnp.where(even, jnp.int32(_LOW_HALF_MASK), jnp.int32(0)) | jnp.where(
        has_odd, jnp.int32(_HIGH_HALF_MASK), jnp.int32(0)
    )
    masks = jnp.broadcast_to(masks[:, None, None], (records.size, 4, 128)).reshape(
        -1, 128
    )
    physical = pairs[:, None] * 4 + jnp.arange(4, dtype=jnp.int32)[None, :]
    physical = jnp.where(boundary[:, None], physical, -1).reshape(-1)
    return physical, words, masks


def _publish_packed(
    banks: tuple[jax.Array, ...],
    ids: jax.Array,
    words: jax.Array,
    masks: jax.Array,
    info: Any,
    raw: jax.Array | tuple[jax.Array, jax.Array],
    offset: int = 0,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Read-modify-write packed SWA rows into the word pool on SparseCore.

    Row r's mask is ``masks[r % len(masks)]``: the fused pack shares one mask
    row across a pair's four segment-major rows; native masks are per row.
    Each valid id lands ``offset`` rows further on (applied in the kernel, so
    a shifted layer needs no extra pass over the ids).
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
            rows = selected[...]
            if offset:
                rows = jnp.where(rows >= 0, rows + offset, rows)
            base = 0
            for bank in range(len(banks)):
                valid = (rows >= base) & (rows < base + banks[bank].shape[0])
                indices = plsc.Indices(
                    jnp.where(valid, rows - base, -1), ignored_value=-1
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

    cast(
        Callable[..., Any],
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
        ),
    )(ids, words, masks, owners)
    if isinstance(raw, tuple):
        return (jax.freeze(owners[0]), jax.freeze(owners[1]))
    return jax.freeze(owners[0])
