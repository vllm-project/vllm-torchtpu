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
"""Write a step's new K/V tokens into this DCP rank's pages of the KV cache,
without attending them.

The NEW_TOKENS_ONLY attention pass writes the new tokens as a side effect; a
DCP forward that computes the new-token attention elsewhere
(`kernels/collectives/dcp_merge.py`) writes them with this instead. Pages are
owned round-robin by DCP rank (interleave = page size), so a rank owns at most
one page of each sequence's new tokens when a sequence adds at most a page of
them. HEAD_ALONG_SUBLANE puts a token's K/V on its own rows, so they are
copied straight in. SEQ_ALONG_LANE puts tokens along lanes and a DMA moves
whole 128-lane tiles, so each owned page is read, has its new lanes stitched
in (the lanes past them zeroed, as the attention pass's stitch does), and is
written back.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper

_LANES = 128


def page_size(kv_cache_shape, kv_layout: configs.KVLayout) -> int:
    """Tokens per page of a pool of this shape (`wrapper.get_kv_cache_shape`)."""
    if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        return kv_cache_shape[-1]
    return kv_cache_shape[1]


def supports(
    num_tokens: int, page: int, kv_layout: configs.KVLayout, cp_group_size: int
) -> bool:
    """Whether `write_new_kv_cp` takes a step of `num_tokens` (bucket) tokens:
    no sequence's new tokens can then span more than one page a rank owns
    (they cover at most two pages, owned by two ranks), and SEQ_ALONG_LANE
    pages are one 128-lane tile, which the stitch takes whole."""
    if kv_layout == configs.KVLayout.SEQ_ALONG_LANE and page != _LANES:
        return False
    return cp_group_size >= 2 and num_tokens <= min(page, _LANES)


def _page_writes(kv_lens, page_indices, cu_q_lens, *, cp_group_size, cp_rank, page):
    """Per sequence, its new tokens on the page this rank owns: int32 [4, S]
    rows (physical page, -1 for none; first token in it; token count; first
    new-token index). The same in every layer of a step, so XLA computes it
    once per step."""
    num_seqs = kv_lens.shape[0]
    pages_per_seq = page_indices.shape[0] // num_seqs
    q_start = cu_q_lens[:-1]
    q_len = cu_q_lens[1:] - q_start
    cached = kv_lens - q_len
    first, last = cached // page, (cached + q_len - 1) // page
    owns_first = first % cp_group_size == cp_rank
    owns_last = last % cp_group_size == cp_rank
    gpage = jnp.where(owns_first, first, last)
    start = jnp.maximum(cached, gpage * page)
    end = jnp.minimum(cached + q_len, (gpage + 1) * page)
    entry = jnp.arange(num_seqs) * pages_per_seq + gpage // cp_group_size
    phys = page_indices[jnp.clip(entry, 0, page_indices.shape[0] - 1)]
    owned = (q_len > 0) & (owns_first | owns_last)
    return jnp.stack(
        [
            jnp.where(owned, phys, -1),
            start - gpage * page,
            end - start,
            q_start + start - cached,
        ]
    ).astype(jnp.int32)


@functools.cache
def _call(cache_shape, cache_dtype, max_pages, new_kv_shape, seq_along_lane, interpret):
    def kernel(
        writes_ref,
        distribution_ref,
        new_kv_ref,
        cache_in_hbm,
        cache_hbm,
        slot_seq_ref,
        pages_vmem,
        new_vmem,
        read_sem,
        write_sem,
        new_sem,
    ):
        del cache_in_hbm  # aliased to cache_hbm
        phys, offset, count, src = (writes_ref.at[k] for k in range(4))
        num_seqs = distribution_ref[2]

        def loop(n, body):
            def step(i, carry):
                body(i)
                return carry

            jax.lax.fori_loop(0, n, step, 0)

        if not seq_along_lane:

            def row_copy(i):
                return pltpu.make_async_copy(
                    new_kv_ref.at[pl.ds(src[i], count[i])],
                    cache_hbm.at[phys[i], pl.ds(offset[i], count[i])],
                    write_sem,
                )

            def when_owned(fn):
                return lambda i: pl.when(phys[i] >= 0)(lambda: fn(i))

            loop(num_seqs, when_owned(lambda i: row_copy(i).start()))
            loop(num_seqs, when_owned(lambda i: row_copy(i).wait()))
            return

        def page_copy(slot, to_vmem):
            hbm, vmem = cache_hbm.at[phys[slot_seq_ref[slot]]], pages_vmem.at[slot]
            if to_vmem:
                return pltpu.make_async_copy(hbm, vmem, read_sem.at[slot])
            return pltpu.make_async_copy(vmem, hbm, write_sem)

        def read(i, slot):
            @pl.when(phys[i] >= 0)
            def _():
                slot_seq_ref[slot] = i
                page_copy(slot, True).start()

            return slot + (phys[i] >= 0).astype(jnp.int32)

        # The new tokens come in beside the page reads.
        new_copy = pltpu.make_async_copy(new_kv_ref, new_vmem, new_sem)
        new_copy.start()
        num_slots = jax.lax.fori_loop(0, num_seqs, read, 0)
        new_copy.wait()

        # Whole 32-bit words: a word packs a token's adjacent head-dim entries.
        new_u32 = pltpu.bitcast(new_vmem[...], jnp.uint32)
        lane = jax.lax.broadcasted_iota(jnp.int32, new_u32.shape, new_u32.ndim - 1)

        def stitch(slot):
            page_copy(slot, True).wait()
            i = slot_seq_ref[slot]
            rolled = pltpu.roll(
                new_u32, (offset[i] - src[i]) % _LANES, new_u32.ndim - 1
            )
            page_u32 = pltpu.bitcast(pages_vmem[slot], jnp.uint32)
            stitched = jnp.where(
                lane < offset[i],
                page_u32,
                jnp.where(lane < offset[i] + count[i], rolled, 0),
            )
            pages_vmem[slot] = pltpu.bitcast(stitched, pages_vmem.dtype)
            page_copy(slot, False).start()

        loop(num_slots, stitch)
        loop(num_slots, lambda slot: page_copy(slot, False).wait())

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    if seq_along_lane:
        pages_shape = (max_pages, *cache_shape[1:])
        new_shape = new_kv_shape
    else:
        # Row copies: neither the page nor the new-token scratch is used.
        pages_shape = new_shape = (8, 128)
    pages_bytes = cache_dtype.itemsize
    for d in pages_shape:
        pages_bytes *= d
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[any_spec, any_spec],
            out_specs=any_spec,
            scratch_shapes=[
                pltpu.SMEM((max_pages,), jnp.int32),
                pltpu.VMEM(pages_shape, cache_dtype),
                pltpu.VMEM(new_shape, cache_dtype),
                # A read's wait must see that page land: a DMA semaphore
                # counts bytes, not copies.
                pltpu.SemaphoreType.DMA((max_pages,)),
                pltpu.SemaphoreType.DMA(()),
                pltpu.SemaphoreType.DMA(()),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(cache_shape, cache_dtype),
        input_output_aliases={3: 0},
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=pages_bytes + (16 << 20)),
        interpret=pltpu.InterpretParams() if interpret else False,
        name=f"dcp_kv_write-p{max_pages}",
    )


def write_new_kv_cp(
    kv_cache: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    cp_group_size: int,
    cp_rank: int,
    kv_layout: configs.KVLayout,
    interpret: bool = False,
) -> jax.Array:
    """The KV cache with this step's new tokens written into the pages DCP rank
    `cp_rank` owns, as the NEW_TOKENS_ONLY pass of `wrapper.ragged_paged_attention`
    writes them.

    Args:
        kv_cache: the pool in `kv_layout` (`wrapper.get_kv_cache_shape`);
            donate it.
        keys / values: [T, num_kv_heads, head_dim] in kv_cache.dtype, T <= 128.
        kv_lens / page_indices / cu_q_lens / distribution: as for
            `wrapper.ragged_paged_attention`.
    """
    num_tokens = keys.shape[0]
    page = page_size(kv_cache.shape, kv_layout)
    if not supports(num_tokens, page, kv_layout, cp_group_size):
        raise ValueError(
            f"{num_tokens} new tokens, {page}-token {kv_layout} pages over "
            f"{cp_group_size} ranks: see `supports`"
        )
    seq_along_lane = kv_layout == configs.KVLayout.SEQ_ALONG_LANE
    _, new_kv = wrapper.prepare_inputs(
        keys[:, :1].astype(jnp.bfloat16),
        keys,
        values,
        jnp.bfloat16,
        kv_cache.dtype,
        kv_layout=kv_layout,
        page_size=page,
    )
    writes = _page_writes(
        kv_lens.astype(jnp.int32),
        page_indices.astype(jnp.int32),
        cu_q_lens.astype(jnp.int32),
        cp_group_size=cp_group_size,
        cp_rank=cp_rank,
        page=page,
    )
    # A rank owns at most one page per sequence, and each holds a new token.
    max_pages = min(num_tokens, kv_lens.shape[0])
    # Its small operands stay in HBM: XLA would otherwise stage them in VMEM
    # by copies it can only issue after the RPA passes, which take all of VMEM.
    hbm = functools.partial(pltpu.with_memory_space_constraint, memory_space=pltpu.HBM)
    return _call(
        tuple(kv_cache.shape),
        jnp.dtype(kv_cache.dtype),
        max_pages,
        tuple(new_kv.shape),
        seq_along_lane,
        interpret,
    )(hbm(writes), hbm(distribution.astype(jnp.int32)), hbm(new_kv), kv_cache)
