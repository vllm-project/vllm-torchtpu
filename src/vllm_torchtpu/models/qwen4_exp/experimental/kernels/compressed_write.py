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

# Provenance: copied from src/vllm_torchtpu/kernels/qwen4_exp/compressed_write.py
#   at 473dda4acce94f0d133b73352ede6c9f9819a7f2, a commit of the public
#   branch dongruizi/qwen38-flash-agentx (the served Qwen3.8-Flash stack; the
#   file is not on main). Owned by models/qwen4_exp from this copy on.
"""Run-based compressed-key pool writer for prefill-sized steps.

The pooled QSA writer (``pooled_qsa.write_compressed``, added by #3234)
writes one BF16 pair (an FP8 carrier row) per completed pair of compressed
groups. Its tiled kernel runs one 128-token tile per grid
step and waits each DMA; a tile takes the one-DMA path only when it is page
aligned and fully covered, otherwise it issues up to 128 serial per-row
writes. Mixed serving chunks rarely align, so an 8192-token chunk spends
~1.5 ms per layer there for ~1k pair rows.

This writer compacts the writers (one per touched pair), stages their carrier
rows in VMEM with one vector store, merges the few partial pairs (request
edges) with their old rows, and writes each run of consecutive pair rows with
power-of-two DMAs that are all in flight at once. ``pooled_qsa`` (#3234)
calls it for steps of at least 512 tokens when its
``VLLM_TPU_QSA_COMPRESSED_RUN_WRITE`` plan option is on.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .. import envs

# The scalar-prefetched half mask ``[cap, 2]`` lives in SMEM, where a 2-D int32
# array is padded to 128 words per row: 512 B per writer. Up to this capacity
# (8192-token steps: cap ~1.1K, ~0.56 MiB) it stays 2-D; above it (12288 /
# 16384-token steps under QWEN4_EXP_MAX_STEP_TOKENS) the two half bits are
# packed into one int32 per writer so the prefetch fits the 1 MiB SMEM.
MASK_2D_MAX_CAP = 1536


def _compact_indices(mask: jax.Array, size: int, fill_value: int) -> jax.Array:
    """Exact sort-free equivalent of
    ``jnp.nonzero(mask, size=size, fill_value=fill_value)[0]``.

    Replaces the O(n log n) bitonic sort inside XLA's ``nonzero`` lowering with
    a prefix-sum + ``unique_indices=True`` scatter (ascending active indices,
    padded with ``fill_value``).
    """
    n = mask.shape[0]
    lanes = jnp.arange(n, dtype=jnp.int32)
    mask_b = mask.astype(jnp.bool_)
    slots = jnp.cumsum(mask_b.astype(jnp.int32)) - 1
    keep = mask_b & (slots < size)
    dest = jnp.where(keep, slots, size + lanes)
    out = jnp.full((size + n,), fill_value, dtype=jnp.int32)
    return out.at[dest].set(lanes, unique_indices=True)[:size]


def _nonzero_indices(mask: jax.Array, size: int, fill_value: int) -> jax.Array:
    """Return ascending active indices padded with ``fill_value``.

    Opt-in sort-free path via ``VLLM_TPU_QSA_SORTFREE_COMPACT=1`` (default off).
    """
    if envs.VLLM_TPU_QSA_SORTFREE_COMPACT:
        return _compact_indices(mask, size, fill_value)
    (idx,) = jnp.nonzero(mask, size=size, fill_value=fill_value)
    return idx


def writer_capacity(tokens: int, requests: int, ratio: int) -> int:
    """Upper bound on the pairs one step writes.

    A pair covers ``2 * ratio`` tokens of one request, so a request of ``n``
    tokens touches at most ``n // (2 * ratio) + 2`` pairs.
    """
    cap = tokens // (2 * ratio) + 2 * requests + 8
    return -(-cap // 8) * 8


def write_runs(
    view, pair, write, mask, values, requests, ratio, *, lane_offset: int = 0
):
    """``view`` with the writers applied (the input buffer is aliased).

    Inputs, for ``tokens`` step tokens:

    - ``view``: the compressed-key pool as ``(pairs, packing, width)``; one
      row is one BF16 pair (two BF16 rows of ``width``), so ``packing *
      itemsize == 4`` (FP8 carrier: packing 4; BF16: packing 2).
    - ``pair``: ``(tokens,)`` int, the destination row of each token; every
      writer's ``pair`` is in ``[0, view.shape[0])``.
    - ``write``: ``(tokens,)`` bool, marks the one writer of each touched
      pair (at most one writer per pair).
    - ``mask``: ``(tokens, 2)`` bool, the BF16 halves the writer fills; a
      half it does not fill keeps its old value.
    - ``values``: ``(tokens, 2, width)`` BF16, the new halves.
    - ``requests``: requests in the step; ``ratio``: tokens per compressed
      group. Together with ``tokens`` they bound the writer count
      (``writer_capacity``).

    Non-writer tokens are ignored. Writers are applied in token order;
    consecutive destination rows form one run of DMAs.
    """
    tokens = len(pair)
    if view.ndim != 3:
        raise ValueError(f"view must be (pairs, packing, width), got {view.shape}")
    packing, width = view.shape[1:]
    if packing * jnp.dtype(view.dtype).itemsize != 4:
        raise ValueError(
            f"a view row must hold one BF16 pair (packing * itemsize == 4), "
            f"got packing {packing} of {view.dtype}"
        )
    lane_width = (
        128
        if (
            lane_offset != 0
            or (values.ndim == 3 and values.shape[-1] == 128 and width >= 128)
        )
        else width
    )
    if lane_offset < 0 or lane_offset % 128 or lane_offset + lane_width > width:
        raise ValueError(
            f"lane window [{lane_offset}, {lane_offset + lane_width}) must be "
            f"128-lane aligned within width {width}"
        )
    slice_lanes = lane_width < width or lane_offset != 0
    if tokens <= 0 or requests <= 0 or ratio <= 0:
        raise ValueError(
            f"tokens, requests and ratio must be positive, got {tokens}, "
            f"{requests}, {ratio}"
        )
    if values.shape != (tokens, 2, lane_width) or values.dtype != jnp.bfloat16:
        raise ValueError(
            f"values must be BF16 {(tokens, 2, lane_width)}, got {values.dtype} "
            f"{values.shape}"
        )
    if write.shape != (tokens,) or mask.shape != (tokens, 2):
        raise ValueError(
            f"write must be {(tokens,)} and mask {(tokens, 2)}, got "
            f"{write.shape} and {mask.shape}"
        )
    cap = writer_capacity(tokens, requests, ratio)
    idx = _nonzero_indices(write, cap, tokens)
    valid = idx < tokens
    safe = jnp.minimum(idx, tokens - 1)
    pairs = jnp.where(valid, pair[safe], 0).astype(jnp.int32)
    halves = jnp.where(valid[:, None], mask[safe], False)
    rows = values[safe]
    partial = valid & ~(halves[:, 0] & halves[:, 1])
    partial_list = _nonzero_indices(partial, cap, 0)
    previous = jnp.concatenate([jnp.full((1,), -2, jnp.int32), pairs[:-1]])
    prev_valid = jnp.concatenate([jnp.zeros((1,), bool), valid[:-1]])
    start = valid & ~(prev_valid & (pairs == previous + 1))
    run_off = _nonzero_indices(start, cap, 0)
    num_valid = jnp.sum(valid).astype(jnp.int32)
    num_runs = jnp.sum(start).astype(jnp.int32)
    run_end = jnp.where(
        jnp.arange(cap) + 1 < num_runs,
        jnp.concatenate([run_off[1:], jnp.zeros((1,), run_off.dtype)]),
        num_valid,
    )
    run_len = jnp.where(jnp.arange(cap) < num_runs, run_end - run_off, 0)
    run_pair = pairs[run_off]
    counts = jnp.stack([jnp.sum(partial).astype(jnp.int32), num_runs])
    packed = cap > MASK_2D_MAX_CAP
    if packed:
        # bit 0: first BF16 half, bit 1: second half.
        mask_arg = halves[:, 0].astype(jnp.int32) | (
            halves[:, 1].astype(jnp.int32) << 1
        )
    else:
        mask_arg = halves.astype(jnp.int32)
    sizes = tuple(1 << b for b in range(cap.bit_length() - 1, -1, -1))

    def kernel(
        pair_ref,
        mask_ref,
        partial_ref,
        off_ref,
        run_pair_ref,
        len_ref,
        count_ref,
        rows_ref,
        _old,
        out,
        staged,
        tmp,
        row_sem,
        size_sems,
        sent,
    ):
        staged_bf = (
            staged.bitcast(jnp.bfloat16) if view.dtype != jnp.bfloat16 else staged
        )
        staged_bf[...] = rows_ref[...]

        def _out_pair(p):
            if slice_lanes:
                return out.at[p, :, pl.ds(lane_offset, lane_width)]
            return out.at[p]

        def _out_slice(start, length):
            if slice_lanes:
                return out.at[pl.ds(start, length), :, pl.ds(lane_offset, lane_width)]
            return out.at[pl.ds(start, length)]

        # Partial pairs (request edges): merge the new half into the old row.
        def merge(k, carry):
            i = partial_ref[k]
            copy = pltpu.make_async_copy(_out_pair(pair_ref[i]), tmp, row_sem)
            copy.start()
            copy.wait()
            tmp_bf = tmp.bitcast(jnp.bfloat16) if view.dtype != jnp.bfloat16 else tmp
            half = jnp.broadcast_to(jnp.arange(2)[:, None], (2, lane_width))
            if packed:
                bits = mask_ref[i]
                keep = jnp.where(half == 0, bits & 1, (bits >> 1) & 1) != 0
            else:
                keep = jnp.where(half == 0, mask_ref[i, 0], mask_ref[i, 1]) != 0
            staged_bf[i] = jnp.where(keep, rows_ref[i], tmp_bf[...])
            return carry

        jax.lax.fori_loop(0, count_ref[0], merge, 0)

        # Runs of consecutive pair rows: power-of-two DMAs, all in flight.
        for s in range(len(sizes)):
            sent[s] = 0

        def issue(r, carry):
            off, dest, length = off_ref[r], run_pair_ref[r], len_ref[r]
            for s, size in enumerate(sizes):

                @pl.when((length & size) != 0)
                def _(s=s, size=size):
                    done = length & ~(2 * size - 1)
                    pltpu.make_async_copy(
                        staged.at[pl.ds(off + done, size)],
                        _out_slice(dest + done, size),
                        size_sems.at[s],
                    ).start()
                    sent[s] = sent[s] + 1

            return carry

        jax.lax.fori_loop(0, count_ref[1], issue, 0)
        for s, size in enumerate(sizes):

            def wait(k, carry, s=s, size=size):
                pltpu.make_async_copy(
                    staged.at[pl.ds(0, size)], _out_slice(0, size), size_sems.at[s]
                ).wait()
                return carry

            jax.lax.fori_loop(0, sent[s], wait, 0)

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=7,
            grid=(1,),
            in_specs=[
                pl.BlockSpec((cap, 2, lane_width), lambda i, *_: (0, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((cap, packing, lane_width), view.dtype),
                pltpu.VMEM((packing, lane_width), view.dtype),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((len(sizes),)),
                pltpu.SMEM((len(sizes),), jnp.int32),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(view.shape, view.dtype),
        input_output_aliases={8: 0},
        name="qwen4_exp_compressed_kv_run_write",
    )(
        pairs,
        mask_arg,
        partial_list.astype(jnp.int32),
        run_off.astype(jnp.int32),
        run_pair.astype(jnp.int32),
        run_len.astype(jnp.int32),
        counts,
        rows,
        view,
    )


def write_pairs(view, pair, write, mask, values, *, lane_offset: int = 0):
    """``view`` with the writers applied by one program, no compaction.

    Decode-sized steps (VLLM_TPU_QSA_COMPRESSED_WRITE=inflight): a rank owns
    a few of the step's rows, almost all partial pairs. The program reads the
    old carrier row of every partial writer with all DMAs in flight, merges
    the new halves in VMEM, then stores every writer's row with all DMAs in
    flight. ``write`` marks one writer per pair, so no two DMAs touch the same
    row and every read lands before the first store.
    """
    tokens = len(pair)
    packing, width = view.shape[1:]
    lane_width = values.shape[-1] if values.ndim == 3 else width
    if (
        lane_offset < 0
        or lane_offset % 128
        or lane_width <= 0
        or lane_width % 128
        or lane_offset + lane_width > width
        or values.shape != (tokens, 2, lane_width)
    ):
        raise ValueError(
            f"values {(tokens, 2, lane_width)} at lane_offset={lane_offset} "
            f"incompatible with width {width}"
        )
    slice_lanes = lane_width < width or lane_offset != 0

    def kernel(
        pair_ref,
        write_ref,
        mask_ref,
        values_ref,
        _old,
        out,
        staged,
        old,
        read_sem,
        write_sem,
    ):
        def _out_pair(p):
            if slice_lanes:
                return out.at[p, :, pl.ds(lane_offset, lane_width)]
            return out.at[p]

        def bf16(ref):
            return ref.bitcast(jnp.bfloat16) if view.dtype != jnp.bfloat16 else ref

        staged_bf, old_bf = bf16(staged), bf16(old)
        staged_bf[...] = values_ref[...]

        def partial(t):
            whole = (mask_ref[t, 0] != 0) & (mask_ref[t, 1] != 0)
            return (write_ref[t] != 0) & ~whole

        def start_read(t, reads):
            @pl.when(partial(t))
            def _():
                pltpu.make_async_copy(
                    _out_pair(pair_ref[t]), old.at[t], read_sem
                ).start()

            return reads + partial(t).astype(jnp.int32)

        reads = jax.lax.fori_loop(0, tokens, start_read, jnp.int32(0), unroll=8)

        def wait_read(_, carry):
            pltpu.make_async_copy(_out_pair(0), old.at[0], read_sem).wait()
            return carry

        jax.lax.fori_loop(0, reads, wait_read, 0)

        def merge_and_store(t, stores):
            @pl.when(partial(t))
            def _():
                half = jnp.broadcast_to(jnp.arange(2)[:, None], (2, lane_width))
                keep = jnp.where(half == 0, mask_ref[t, 0], mask_ref[t, 1]) != 0
                staged_bf[t] = jnp.where(keep, values_ref[t], old_bf[t])

            @pl.when(write_ref[t] != 0)
            def _():
                pltpu.make_async_copy(
                    staged.at[t], _out_pair(pair_ref[t]), write_sem
                ).start()

            return stores + (write_ref[t] != 0).astype(jnp.int32)

        stores = jax.lax.fori_loop(0, tokens, merge_and_store, jnp.int32(0), unroll=8)

        def wait_store(_, carry):
            pltpu.make_async_copy(staged.at[0], _out_pair(0), write_sem).wait()
            return carry

        jax.lax.fori_loop(0, stores, wait_store, 0)

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=[
                pl.BlockSpec((tokens, 2, lane_width), lambda i, *_: (0, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((tokens, packing, lane_width), view.dtype),
                pltpu.VMEM((tokens, packing, lane_width), view.dtype),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(view.shape, view.dtype),
        input_output_aliases={4: 0},
        name="qwen4_exp_compressed_kv_pair_write",
    )(
        pair.astype(jnp.int32),
        write.astype(jnp.int32),
        mask.astype(jnp.int32),
        values,
        view,
    )
