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
"""Fused Pallas TPU kernel for the Mamba-2 chunked SSD scan of a ragged batch.

One call runs the whole chunked SSD (intra-chunk output, chunk states,
inter-chunk recurrence, state-to-output, the ``D`` skip) for every sequence of
a ragged token batch. The token rows are cut into fixed chunks of
``chunk_size`` consecutive rows, without padding sequences to chunk multiples: a
chunk may hold the tail of one sequence, several whole short sequences (decode
rows) and the head of the next. Within a chunk each row only sees earlier rows
of its own sequence (a segment mask), every segment starts from its sequence's
incoming state (the carry from the previous chunk, the cached initial state,
or zero) and the segment that ends a sequence writes its final state.

The kernel reads the conv output rows ``x | B | C`` and ``dt`` token-major and
writes ``y`` token-major, so no pack/unpack or relayout runs around it. The
chunk states and the carry stay in VMEM; initial states are DMA'd from the
state cache through a ring of buffers in sequence order and final states are
DMA'd out through another ring.

Every MXU contraction pairs an operand exactly representable in bfloat16 (bf16
activations, 0/1 masks) with a float32 one split into bfloat16 parts
(``_dot``): three parts, exact products, for everything that reaches the
carried state; two parts (16 mantissa bits) for terms that only reach the
bf16 output ``y``. The state is carried transposed, ``(N, H * P)`` per group,
so the per-chunk contractions need no transposes.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Minimum rows per grid step: the transposed `dt` block needs a 128-lane minor
# dim. A grid step runs whole chunks.
_MIN_BLOCK_ROWS = 128
# Initial-state buffers read ahead, and final-state buffers being written.
_IN_RING = 4
_OUT_RING = 4

_NN = (((1,), (0,)), ((), ()))  # a @ b
_NT = (((1,), (1,)), ((), ()))  # a @ b.T


def _split(x: jax.Array, parts: int) -> list[jax.Array]:
    """``parts`` bfloat16 arrays summing to float32 ``x`` (exactly for 3)."""
    out = []
    r = x
    for k in range(parts):
        part = r.astype(jnp.bfloat16)
        out.append(part)
        if k + 1 < parts:
            r = r - part.astype(jnp.float32)
    return out


def _dot(a: jax.Array, b: jax.Array, dims, *, split: str, parts: int = 3) -> jax.Array:
    """``dot_general(a, b)`` in bf16 MXU passes, float32 accumulation.

    The operand named by ``split`` ("lhs" or "rhs") is float32 and is split
    into ``parts`` bfloat16 parts; the other must be exactly representable in
    bfloat16 (bf16 activations, 0/1 masks). Three parts keep every product
    exact; two keep 16 mantissa bits of the split operand.
    """
    f32_op, other = (a, b) if split == "lhs" else (b, a)
    other = other.astype(jnp.bfloat16)
    out = None
    for part in _split(f32_op.astype(jnp.float32), parts):
        lhs, rhs = (part, other) if split == "lhs" else (other, part)
        p = jax.lax.dot_general(lhs, rhs, dims, preferred_element_type=jnp.float32)
        out = p if out is None else out + p
    return out


def _ragged_ssd_kernel(
    # Scalar prefetch (SMEM, int32).
    seq_start_ref,  # [S + 1] clipped query start locations
    seq_dma_ref,  # [S] read-ahead rank of the initial state, -1: none
    seq_out_ref,  # [S] final-state row, -1: none
    chunk_lo_ref,  # [n_chunks] first sequence that may touch the chunk
    chunk_hi_ref,  # [n_chunks] one past the last one
    dma_slot_ref,  # [S + 1] cache slot per read-ahead rank; last: rank count
    # Inputs.
    xbc_ref,  # VMEM bf16[block_rows, H * P + 2 * G * N]: x | B | C
    dt_ref,  # VMEM f32[H, block_rows]: dt, transposed
    a_ref,  # VMEM f32[H, 1]: A
    d_ref,  # VMEM f32[1, H * P]: D, repeated over P
    expand_ref,  # VMEM bf16[H, H * P]: 1 where lane // P == head
    cache_ref,  # HBM f32[num_slots, H * P, N]
    # Outputs.
    y_ref,  # VMEM [block_rows, H * P]
    final_ref,  # HBM f32[k_cap, H * P, N]
    # Scratch.
    carry_ref,  # VMEM f32[G, N, H * P / G]: the state, transposed per group
    acc_ref,  # VMEM f32[chunk, H * P]: y before the D skip
    xdt_ref,  # VMEM bf16[chunk, H * P]: dt * x
    ecs_ref,  # VMEM f32[chunk, H * P]: exp(cs), per head
    in_buf,  # VMEM f32[_IN_RING, H * P, N]
    in_sem,  # DMA[_IN_RING]
    out_buf,  # VMEM f32[_OUT_RING, H * P, N]
    out_sem,  # DMA[_OUT_RING]
    count_ref,  # SMEM i32[1]: final states issued
    *,
    n_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    num_seqs: int,
    chunk: int,
):
    blk = pl.program_id(0)
    block_rows = xbc_ref.shape[0]
    hp = n_heads * head_dim
    gp = hp // n_groups  # lanes per group
    num_dma = dma_slot_ref[num_seqs]

    def in_copy(rank):
        r = rank % _IN_RING
        return pltpu.make_async_copy(
            cache_ref.at[dma_slot_ref[rank]], in_buf.at[r], in_sem.at[r]
        )

    def out_copy(o, row):
        return pltpu.make_async_copy(out_buf.at[o], final_ref.at[row], out_sem.at[o])

    def start_read(rank):
        @pl.when(rank < num_dma)
        def _():
            in_copy(rank).start()

    def wait_write(o):
        @pl.when(o < count_ref[0])
        def _():
            out_copy(o, 0).wait()

    @pl.when(blk == 0)
    def _():
        count_ref[0] = 0
        for r in range(_IN_RING):
            start_read(r)

    expand = expand_ref[...]  # bf16 0/1
    iota_r = jax.lax.broadcasted_iota(jnp.int32, (chunk, chunk), 0)
    iota_c = jax.lax.broadcasted_iota(jnp.int32, (chunk, chunk), 1)
    row_ids = jax.lax.broadcasted_iota(jnp.int32, (chunk, 1), 0)
    eye = (iota_r == iota_c).astype(jnp.bfloat16)
    eye_n = (
        jax.lax.broadcasted_iota(jnp.int32, (d_state, d_state), 0)
        == jax.lax.broadcasted_iota(jnp.int32, (d_state, d_state), 1)
    ).astype(jnp.bfloat16)
    lane_head = jax.lax.broadcasted_iota(jnp.int32, (1, 128), 1) // head_dim

    def expand_heads(v):  # f32[rows, H] -> f32[rows, H * P], exact
        return _dot(v, expand, _NN, split="lhs")

    def b_of(xbc, g):
        return xbc[:, hp + g * d_state : hp + (g + 1) * d_state]

    def c_of(xbc, g):
        return xbc[:, hp + (n_groups + g) * d_state : hp + (n_groups + g + 1) * d_state]

    def process_chunk(j):
        chunk_id = blk * (block_rows // chunk) + j
        base = chunk_id * chunk
        lo = chunk_lo_ref[chunk_id]
        hi = chunk_hi_ref[chunk_id]
        rows = pl.ds(j * chunk, chunk)

        def bounds(i):
            start = seq_start_ref[i]
            end = seq_start_ref[i + 1]
            b = jnp.clip(start - base, 0, chunk)
            e = jnp.clip(end - base, 0, chunk)
            return start, end, b, e

        # Each row's segment [seg_b, seg_e); rows past every segment see none.
        def seg_body(i, carry):
            seg_b, seg_e = carry
            _, _, b, e = bounds(i)
            in_seg = (row_ids >= b) & (e > b)
            return jnp.where(in_seg, b, seg_b), jnp.where(in_seg, e, seg_e)

        seg_b, seg_e = jax.lax.fori_loop(
            lo,
            hi,
            seg_body,
            (
                jnp.full((chunk, 1), chunk, jnp.int32),
                jnp.zeros((chunk, 1), jnp.int32),
            ),
        )
        mask = (iota_c <= iota_r) & (iota_c >= seg_b) & (iota_r < seg_e)
        maskf = mask.astype(jnp.bfloat16)

        # Rows past the last sequence hold whatever the runner padded with;
        # zero them so the masked contractions never multiply them in.
        live_rows = jnp.clip(seq_start_ref[num_seqs] - base, 0, chunk)
        xbc = jnp.where(row_ids < live_rows, xbc_ref[rows, :], 0)
        dt_t = jnp.where(
            jax.lax.broadcasted_iota(jnp.int32, (1, chunk), 1) < live_rows,
            dt_ref[:, rows],
            0.0,
        )  # [H, C]
        a_t = dt_t * a_ref[...]  # [H, C]
        # Segment-local inclusive cumsum of the log decay, both orientations.
        cs_t = _dot(a_t, maskf, _NT, split="lhs")  # [H, C]
        cs = _dot(eye, cs_t, _NT, split="rhs")  # [C, H], exact transpose
        dt_col = _dot(eye, dt_t, _NT, split="rhs")  # [C, H], exact transpose
        xdt_ref[...] = (xbc[:, :hp].astype(jnp.float32) * expand_heads(dt_col)).astype(
            jnp.bfloat16
        )
        ecs_ref[...] = jnp.exp(expand_heads(cs))

        # Intra-chunk output y[q] = sum_s (C_q . B_s) exp(cs_q - cs_s) x_s,
        # one 128-lane tile of heads at a time.
        cbs = [
            jax.lax.dot_general(
                c_of(xbc, g), b_of(xbc, g), _NT, preferred_element_type=jnp.float32
            )
            for g in range(n_groups)
        ]
        for t in range(hp // 128):
            x_tile = xdt_ref[:, t * 128 : (t + 1) * 128]
            y_tile = None
            for k in range(128 // head_dim):
                h = t * (128 // head_dim) + k
                decay = jnp.where(
                    mask, jnp.exp(cs[:, h : h + 1] - cs_t[h : h + 1, :]), 0.0
                )
                z = _dot(
                    cbs[h * n_groups // n_heads] * decay,
                    x_tile,
                    _NN,
                    split="lhs",
                    parts=2,
                )
                y_tile = z if y_tile is None else jnp.where(lane_head == k, z, y_tile)
            acc_ref[:, t * 128 : (t + 1) * 128] = y_tile

        def seg_step(i, _):
            start, end, b, e = bounds(i)

            @pl.when(e > b)
            def _():
                first = start >= base
                last_chunk = end <= base + chunk
                rank = seq_dma_ref[i]
                in_rows = (row_ids >= b) & (row_ids < e)

                @pl.when(first & (rank >= 0))
                def _():
                    in_copy(rank).wait()
                    s0 = in_buf[rank % _IN_RING]  # [H * P, N]
                    for g in range(n_groups):
                        carry_ref[g] = s0[g * gp : (g + 1) * gp].T

                    start_read(rank + _IN_RING)

                @pl.when(first & (rank < 0))
                def _():
                    carry_ref[...] = jnp.zeros_like(carry_ref)

                # The segment's decay to its last row, per row and head.
                last = e - 1
                cs_last = jnp.sum(
                    jnp.where(row_ids == last, cs, 0.0), axis=0, keepdims=True
                )  # [1, H]
                w = jnp.where(in_rows, jnp.exp(cs_last - cs), 0.0)  # [C, H]
                x_w = xdt_ref[...].astype(jnp.float32) * expand_heads(w)
                dec = jnp.exp(expand_heads(jnp.broadcast_to(cs_last, (8, n_heads))))[:1]
                ecs = ecs_ref[...]
                y_off = []
                s_new = []
                for g in range(n_groups):
                    lanes = slice(g * gp, (g + 1) * gp)
                    s_in = carry_ref[g]  # [N, gp]
                    # Off-diagonal output from the incoming state; y only.
                    y_off.append(_dot(c_of(xbc, g), s_in, _NN, split="rhs", parts=2))
                    b_t = jax.lax.dot_general(
                        eye_n, b_of(xbc, g), _NT, preferred_element_type=jnp.float32
                    )  # [N, C], exact
                    s_new.append(
                        _dot(b_t, x_w[:, lanes], _NN, split="rhs")
                        + s_in * dec[:, lanes]
                    )
                y_off = y_off[0] if n_groups == 1 else jnp.concatenate(y_off, axis=1)
                acc_ref[...] += jnp.where(in_rows, ecs * y_off, 0.0)

                @pl.when(jnp.logical_not(last_chunk))
                def _():
                    for g in range(n_groups):
                        carry_ref[g] = s_new[g]

                out_row = seq_out_ref[i]

                @pl.when(last_chunk & (out_row >= 0))
                def _():
                    n = count_ref[0]
                    o = n % _OUT_RING

                    @pl.when(n >= _OUT_RING)
                    def _():
                        out_copy(o, 0).wait()

                    for g in range(n_groups):
                        out_buf[o, g * gp : (g + 1) * gp] = s_new[g].T
                    out_copy(o, out_row).start()
                    count_ref[0] = n + 1

            return 0

        jax.lax.fori_loop(lo, hi, seg_step, 0)

        y_scan = acc_ref[...].astype(jnp.bfloat16).astype(jnp.float32)
        x_f32 = xbc[:, :hp].astype(jnp.float32)
        y_ref[rows, :] = (y_scan + x_f32 * d_ref[...]).astype(y_ref.dtype)

    for j in range(block_rows // chunk):
        process_chunk(j)

    @pl.when(blk == pl.num_programs(0) - 1)
    def _():
        for o in range(_OUT_RING):
            wait_write(o)


def ragged_ssd_supported(
    n_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    chunk_size: int,
    dtype: jax.typing.DTypeLike,
    state_dtype: jax.typing.DTypeLike,
) -> bool:
    """Whether ``ragged_ssd_pallas`` takes these per-device shapes and dtypes.

    The activations must be bfloat16 (the MXU passes rely on them being exact
    in bfloat16) and the state cache float32. Callers also check
    ``ragged_ssd_vmem_bytes`` against the core's VMEM.
    """
    hp = n_heads * head_dim
    return (
        jnp.dtype(dtype) == jnp.bfloat16
        and jnp.dtype(state_dtype) == jnp.float32
        and n_heads % n_groups == 0
        and (hp // n_groups) % 128 == 0
        and 128 % head_dim == 0
        and d_state % 128 == 0
        and chunk_size % 64 == 0
        and (_MIN_BLOCK_ROWS % chunk_size == 0 or chunk_size % _MIN_BLOCK_ROWS == 0)
    )


def ragged_ssd_vmem_bytes(
    n_heads: int, head_dim: int, n_groups: int, d_state: int, chunk_size: int
) -> int:
    """VMEM one ``ragged_ssd_pallas`` call holds: blocks, scratch, temporaries."""
    hp = n_heads * head_dim
    block_rows = max(chunk_size, _MIN_BLOCK_ROWS)
    state = hp * d_state * 4
    blocks = 2 * block_rows * (2 * (hp + 2 * n_groups * d_state) + 8 * 4 + 2 * hp)
    params = 2 * (8 * 128 + 8 * hp + 16 * hp) * 4
    scratch = (1 + _IN_RING + _OUT_RING) * state + chunk_size * hp * (4 + 2 + 4)
    # Live values: the incoming and new state with their bf16 parts, chunk-wide
    # float32 temporaries and the (chunk, chunk) masks and decays.
    temps = 4 * state + 8 * chunk_size * hp * 4 + 8 * chunk_size * chunk_size * 4
    return blocks + params + scratch + temps


# Mosaic's own scratch beside the kernel's buffers.
_VMEM_HEADROOM_BYTES = 4 * 1024 * 1024


def ragged_ssd_fits_vmem(vmem_bytes: int, vmem_capacity_bytes: int) -> bool:
    """Whether a call needing ``vmem_bytes`` fits a core with this VMEM."""
    return vmem_bytes + _VMEM_HEADROOM_BYTES <= vmem_capacity_bytes


def ragged_ssd_pallas(
    xbc: jax.Array,
    dt: jax.Array,
    A: jax.Array,
    D: jax.Array,
    state_cache: jax.Array,
    query_start_loc: jax.Array,
    num_valid_seqs: jax.Array,
    state_slots: jax.Array,
    read_initial_state: jax.Array,
    *,
    n_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    num_out_states: int,
    chunk_size: int = 64,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Chunked Mamba-2 SSD over a ragged batch, ``D`` skip included.

    For each sequence ``s`` with rows ``[q_s, q_{s+1})`` and incoming state
    ``h`` (its cached state when ``read_initial_state[s]``, else zero), runs
      h_t = exp(dt_t A) h_{t-1} + (dt_t x_t)^T B_t,   y_t = h_t C_t + D x_t
    per head, with ``dt_t x_t`` rounded to ``x.dtype`` as the scan input.

    Args:
      xbc: ``(T, H * P + 2 * G * N)`` bfloat16 conv output rows ``x | B | C``.
      dt: ``(T, H)`` float32 discretization step (after softplus).
      A: ``(H,)`` float32 (negative) state decay rate.
      D: ``(H,)`` skip weight.
      state_cache: ``(num_slots, H, P, N)`` float32 state cache (read only).
      query_start_loc: ``(S + 1,)`` row offsets, clipped to the valid
        sequences (``clip_query_start_loc``); rows past the last valid
        sequence belong to none.
      num_valid_seqs: scalar count of valid sequences.
      state_slots: ``(S,)`` cache slot per sequence (read when
        ``read_initial_state``).
      read_initial_state: ``(S,)`` bool, start from the cached state.
      num_out_states: rows of the returned final states; final state ``k``
        belongs to the ``k``-th non-empty valid sequence.
      chunk_size: rows per SSD chunk (``ragged_ssd_supported``).

    Returns:
      ``(y, final_states)``: ``y`` ``(T, H * P)`` in ``xbc.dtype`` and
      ``final_states`` ``(num_out_states, H, P, N)`` float32 (rows past the
      non-empty sequences are unwritten).
    """
    num_tokens = xbc.shape[0]
    hp = n_heads * head_dim
    num_seqs = query_start_loc.shape[0] - 1
    num_slots = state_cache.shape[0]
    if xbc.shape[1] != hp + 2 * n_groups * d_state:
        raise ValueError(f"Unexpected xbc shape {xbc.shape}.")
    if not ragged_ssd_supported(
        n_heads, head_dim, n_groups, d_state, chunk_size, xbc.dtype, state_cache.dtype
    ):
        raise ValueError(
            f"Unsupported: {n_heads} heads x {head_dim} in {n_groups} groups, "
            f"d_state {d_state}, chunk_size {chunk_size}, {xbc.dtype} activations, "
            f"{state_cache.dtype} states."
        )
    if state_cache.shape[1:] != (n_heads, head_dim, d_state):
        raise ValueError(f"Unexpected state_cache shape {state_cache.shape}.")

    block_rows = max(chunk_size, _MIN_BLOCK_ROWS)
    padded = pl.cdiv(num_tokens, block_rows) * block_rows
    n_chunks = padded // chunk_size
    pad = padded - num_tokens
    xbc_p = jnp.pad(xbc, ((0, pad), (0, 0)))
    dt_t = jnp.pad(dt.astype(jnp.float32), ((0, pad), (0, 0))).T

    starts = query_start_loc.astype(jnp.int32)
    lens = starts[1:] - starts[:-1]
    live = (jnp.arange(num_seqs, dtype=jnp.int32) < num_valid_seqs) & (lens > 0)
    needs_dma = live & read_initial_state
    dma_rank = jnp.cumsum(needs_dma.astype(jnp.int32)) - 1
    seq_dma = jnp.where(needs_dma, dma_rank, -1)
    num_dma = jnp.sum(needs_dma.astype(jnp.int32))
    dma_slot = (
        jnp.zeros((num_seqs + 1,), jnp.int32)
        .at[jnp.where(needs_dma, dma_rank, num_seqs + 1)]
        .set(jnp.clip(state_slots, 0, num_slots - 1).astype(jnp.int32), mode="drop")
        .at[num_seqs]
        .set(num_dma)
    )
    seq_out = jnp.where(live, jnp.cumsum(live.astype(jnp.int32)) - 1, -1).astype(
        jnp.int32
    )
    chunk_base = jnp.arange(n_chunks, dtype=jnp.int32) * chunk_size
    # Sequences [lo, hi) are the ones whose rows can meet the chunk.
    chunk_lo = jnp.sum(starts[None, 1:] <= chunk_base[:, None], axis=1).astype(
        jnp.int32
    )
    chunk_hi = jnp.sum(
        starts[None, :-1] < chunk_base[:, None] + chunk_size, axis=1
    ).astype(jnp.int32)

    expand = (
        jnp.arange(hp, dtype=jnp.int32)[None, :] // head_dim
        == jnp.arange(n_heads, dtype=jnp.int32)[:, None]
    ).astype(jnp.bfloat16)
    width = xbc.shape[1]
    kernel = functools.partial(
        _ragged_ssd_kernel,
        n_heads=n_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        d_state=d_state,
        num_seqs=num_seqs,
        chunk=chunk_size,
    )
    state_shape = (hp, d_state)
    y, final = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((padded, hp), xbc.dtype),
            jax.ShapeDtypeStruct((num_out_states, *state_shape), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6,
            grid=(padded // block_rows,),
            in_specs=[
                pl.BlockSpec((block_rows, width), lambda i, *_: (i, 0)),
                pl.BlockSpec((n_heads, block_rows), lambda i, *_: (0, i)),
                pl.BlockSpec((n_heads, 1), lambda i, *_: (0, 0)),
                pl.BlockSpec((1, hp), lambda i, *_: (0, 0)),
                pl.BlockSpec((n_heads, hp), lambda i, *_: (0, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=(
                pl.BlockSpec((block_rows, hp), lambda i, *_: (i, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
            ),
            scratch_shapes=[
                pltpu.VMEM((n_groups, d_state, hp // n_groups), jnp.float32),
                pltpu.VMEM((chunk_size, hp), jnp.float32),
                pltpu.VMEM((chunk_size, hp), jnp.bfloat16),
                pltpu.VMEM((chunk_size, hp), jnp.float32),
                pltpu.VMEM((_IN_RING, *state_shape), jnp.float32),
                pltpu.SemaphoreType.DMA((_IN_RING,)),
                pltpu.VMEM((_OUT_RING, *state_shape), jnp.float32),
                pltpu.SemaphoreType.DMA((_OUT_RING,)),
                pltpu.SMEM((1,), jnp.int32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=ragged_ssd_vmem_bytes(
                n_heads, head_dim, n_groups, d_state, chunk_size
            )
            + _VMEM_HEADROOM_BYTES,
        ),
        interpret=interpret,
        name="ssd_ragged_pallas",
    )(
        starts,
        seq_dma.astype(jnp.int32),
        seq_out,
        chunk_lo,
        chunk_hi,
        dma_slot,
        xbc_p,
        dt_t,
        A.astype(jnp.float32).reshape(n_heads, 1),
        jnp.repeat(D.astype(jnp.float32), head_dim)[None, :],
        expand,
        state_cache.reshape(num_slots, *state_shape),
    )
    return y[:num_tokens], final.reshape(num_out_states, n_heads, head_dim, d_state)
