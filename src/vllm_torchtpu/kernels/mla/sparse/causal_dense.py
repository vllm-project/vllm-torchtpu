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
"""Dense attention for NoPE sparse-MLA prefill rows.

The sparse kernel gathers each query row's `topk` selected cache rows and
attends them. A tile of consecutive prefill rows of one sequence selects keys
from the same few cache pages, so streaming those pages once per tile and
masking the scores reads far less than one gather per row while the context
is short. Same keys and softmax; the softmax is accumulated online across
pages.

Two masks: rows that selected every causal key (`kv_len` entries ending at
`kv_len - 1`) need only a causal bound; any other row reads its selection
from a bitmap the SparseCore builds from `topk_indices`
(`selection_bitmap`).

Reads the SparseCore NoPE cache layout (`u32[pages, page_size, 128]`, one
512-byte fp8 latent per token) and writes rows in place of the query buffer.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.sparse_core import core_map_helper

# Score rows (query rows x heads) of a tile: f32[1024, BLOCK_KEYS] per block.
_TILE_SCORE_ROWS = 1024
# Keys streamed per step: a page or a 1024-key slice of one.
BLOCK_KEYS = 1024
# Bit `k % 32` of word `k // 32` of a bitmap row marks key `k` selected: a
# 128-lane row of words covers `_LANE_ROW_KEYS` keys.
BITMAP_WORD_BITS = 32
_LANE_ROW_KEYS = 128 * BITMAP_WORD_BITS
# The bitmap kernel takes a row's top-k in groups of this many consecutive
# entries, one lane each; the entries of a group in its first entry's word set
# their bits in one scatter (a 4-token pool of the GLM-5.3 indexer is one).
BITMAP_GROUP = 4
# Tile row offsets into the bitmap (HBM rows tile by 8) stay aligned.
_ROW_ALIGN = 8
_MASK_VALUE = jnp.finfo(jnp.float32).min


def supports_page_size(page_size: int) -> bool:
    """Whether pages split into whole `BLOCK_KEYS`-key blocks."""
    return page_size % BLOCK_KEYS == 0


def query_tile(num_heads: int) -> int:
    """Query rows per tile: `_TILE_SCORE_ROWS` score rows, 8-row aligned."""
    return max(_ROW_ALIGN, _TILE_SCORE_ROWS // num_heads // _ROW_ALIGN * _ROW_ALIGN)


def _causal_dense_kernel(
    # Scalar prefetch.
    first_row_ref,  # i32[max_num_seqs]: first dense row of each sequence
    num_rows_ref,  # i32[max_num_seqs]: dense rows of each sequence (0: none)
    first_bound_ref,  # i32[max_num_seqs]: key bound of the first dense row
    page_indices_ref,  # i32[max_num_seqs * pages_per_seq]
    # Inputs.
    q_hbm_ref,  # [num_tokens, num_heads, head_dim], aliased with the output
    cache_hbm_ref,  # u32[total_pages * page_size, 128]
    *refs,  # (bitmap i32[>= num_tokens + tq, words],)? output, then scratch
    sm_scale: float,
    k_scale: float,
    tq: int,
    page_size: int,
    pages_per_seq: int,
    masked: bool,
    bitmap_row0: int,
):
    if masked:
        bitmap_hbm_ref, o_hbm_ref, *scratch = refs
        q_vmem, o_vmem, kv_vmem, sems, m_ref, l_ref, acc_ref, bits_vmem, keep_vmem = (
            scratch
        )
    else:
        o_hbm_ref, q_vmem, o_vmem, kv_vmem, sems, m_ref, l_ref, acc_ref = refs
    # q_vmem: [2, tq, num_heads, head_dim]; o_vmem: [tq, num_heads, head_dim];
    # kv_vmem: u32[2, BLOCK_KEYS, 128]; sems: DMA[4, 2] (q, kv, o, bitmap; q, kv
    # and bitmap double-buffered, o in slot 0);
    # m_ref, l_ref: f32[tq * num_heads, 128];
    # acc_ref: f32[tq * num_heads, head_dim]; bits_vmem: i32[2, tq, words];
    # keep_vmem: i32[2, tq, BLOCK_KEYS], the decoded bitmap of a block.
    # A tile's queries (and bitmap rows) load while the tile before it runs,
    # the first key block of the next tile loads during a tile's last block,
    # and a tile's output is stored while the next one runs.
    del q_hbm_ref  # aliased: read through o_hbm_ref, which holds the queries
    _, num_heads, head_dim = o_hbm_ref.shape
    nope_dim = kv_cache_utils.WORD_BYTES * kv_cache_utils.TILE_LANE_BYTES
    assert head_dim == nope_dim
    seq = pl.program_id(0)
    first = first_row_ref[seq]
    num_rows = num_rows_ref[seq]
    base_bound = first_bound_ref[seq]
    rows_per_tile = tq * num_heads
    # Tiles start 8-aligned at or before the sequence's first dense row; rows
    # of a tile outside [first, first + num_rows) are computed and dropped.
    aligned_first = first // _ROW_ALIGN * _ROW_ALIGN
    packing = 4 // jnp.dtype(o_hbm_ref.dtype).itemsize
    assert num_heads % packing == 0

    def kv_copy(block, slot):
        key0 = block * BLOCK_KEYS
        physical = page_indices_ref[seq * pages_per_seq + key0 // page_size]
        start = physical * page_size + key0 % page_size
        return pltpu.make_async_copy(
            cache_hbm_ref.at[pl.ds(start, BLOCK_KEYS)],
            kv_vmem.at[slot],
            sems.at[1, slot],
        )

    def tile_rows(t):
        """(first row of tile t, its rows [lo, hi) in the sequence's run)."""
        row0 = aligned_first + t * tq
        return row0, jnp.maximum(row0, first), jnp.minimum(row0 + tq, first + num_rows)

    def q_copy(t):
        row0, lo, hi = tile_rows(t)
        return pltpu.make_async_copy(
            o_hbm_ref.at[pl.ds(lo, hi - lo)],
            q_vmem.at[t % 2, pl.ds(lo - row0, hi - lo)],
            sems.at[0, t % 2],
        )

    def bits_copy(t):
        # The tile's whole bitmap rows, once per tile.
        row0 = aligned_first + t * tq - bitmap_row0
        return pltpu.make_async_copy(
            bitmap_hbm_ref.at[pl.ds(pl.multiple_of(row0, _ROW_ALIGN), tq)],
            bits_vmem.at[t % 2],
            sems.at[3, t % 2],
        )

    def tile_copies(t):
        return [q_copy(t), bits_copy(t)] if masked else [q_copy(t)]

    def o_copy(t):
        row0, lo, hi = tile_rows(t)
        return pltpu.make_async_copy(
            o_vmem.at[pl.ds(lo - row0, hi - lo)],
            o_hbm_ref.at[pl.ds(lo, hi - lo)],
            sems.at[2, 0],
        )

    def selected(bits_slot, block):
        """[tq, BLOCK_KEYS] bool: bitmap bits of the tile's rows over a block."""
        lane_row = block * BLOCK_KEYS // _LANE_ROW_KEYS
        words = bits_vmem[bits_slot, :, pl.ds(pl.multiple_of(lane_row * 128, 128), 128)]
        first_word = block * BLOCK_KEYS % _LANE_ROW_KEYS // BITMAP_WORD_BITS
        lane = lax.broadcasted_iota(jnp.int32, words.shape, 1)
        pieces = []
        for v in range(BLOCK_KEYS // 128):
            w = jnp.take_along_axis(
                words,
                first_word + v * (128 // BITMAP_WORD_BITS) + lane // BITMAP_WORD_BITS,
                axis=1,
            )
            pieces.append(lax.shift_right_logical(w, lane % BITMAP_WORD_BITS) & 1)
        return jnp.concatenate(pieces, axis=1) != 0

    def tile(t, kv_slot0):
        row0, lo, hi = tile_rows(t)
        # The key bound of this tile's last row bounds the blocks it reads
        # (and the bitmap's width: its rows select no key past it).
        last_bound = base_bound + hi - 1 - first
        if masked:
            width = bitmap_hbm_ref.shape[1] * BITMAP_WORD_BITS
            last_bound = jnp.minimum(last_bound, width)
        num_blocks = (last_bound + BLOCK_KEYS - 1) // BLOCK_KEYS
        m_ref[...] = jnp.full_like(m_ref, _MASK_VALUE)
        l_ref[...] = jnp.zeros_like(l_ref)
        acc_ref[...] = jnp.zeros_like(acc_ref)
        for copy in tile_copies(t):
            copy.wait()

        @pl.when(t + 1 < num_tiles)
        def _():
            for copy in tile_copies(t + 1):
                copy.start()

        # Head pairs packed in u32 words keep (rows, heads) one dense axis.
        q = pltpu.bitcast(
            q_vmem.bitcast(jnp.uint32).reshape(2, rows_per_tile // packing, head_dim)[
                t % 2
            ],
            q_vmem.dtype,
        )
        # Key bound of each row: rows advance one position each.
        row_bound = (
            base_bound
            + row0
            - first
            + lax.broadcasted_iota(jnp.int32, (tq, 1, BLOCK_KEYS), 0)
        )

        def block_step(p, carry):
            slot = (kv_slot0 + p) % 2

            @pl.when(p + 1 < num_blocks)
            def _():
                kv_copy(p + 1, 1 - slot).start()

            @pl.when((p + 1 == num_blocks) & (t + 1 < num_tiles))
            def _():
                kv_copy(0, 1 - slot).start()

            kv_copy(p, slot).wait()
            # Bytes past the sequence may decode to NaN, and 0 * NaN poisons PV.
            kv = kv_cache_utils.unpack_token_rows(
                kv_vmem[slot], last_bound - p * BLOCK_KEYS
            )

            s = jnp.einsum("nd,md->nm", q, kv, preferred_element_type=jnp.float32)
            s *= sm_scale
            if k_scale != 1.0:
                s *= k_scale
            if masked:  # a row's bitmap holds only keys below its bound
                keep = (keep_vmem[p % 2] != 0)[:, None, :]
                # The next block's bits decode here, off this block's matmul
                # chain (the bitmap's lane gathers otherwise lengthen it); the
                # last block decodes itself again rather than branch.
                following = jnp.minimum(p + 1, num_blocks - 1)
                keep_vmem[(p + 1) % 2] = selected(t % 2, following).astype(jnp.int32)
            else:
                key_pos = p * BLOCK_KEYS + lax.broadcasted_iota(
                    jnp.int32, (tq, 1, BLOCK_KEYS), 2
                )
                keep = key_pos < row_bound
            s = jnp.where(
                keep, s.reshape(tq, num_heads, BLOCK_KEYS), _MASK_VALUE
            ).reshape(s.shape)

            m_prev = m_ref[...]
            m_curr = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
            m_ref[...] = m_curr
            probs = jnp.exp(s - m_curr[:, :1])
            pv = jnp.einsum("nm,md->nd", probs, kv, preferred_element_type=jnp.float32)
            if k_scale != 1.0:
                pv *= k_scale
            alpha = jnp.exp(m_prev - m_curr)
            l_ref[...] = alpha * l_ref[...] + jnp.sum(probs, axis=1, keepdims=True)
            acc_ref[...] = alpha[:, :1] * acc_ref[...] + pv
            return carry

        if masked:
            keep_vmem[0] = selected(t % 2, 0).astype(jnp.int32)
        lax.fori_loop(0, num_blocks, block_step, 0)
        denom = l_ref[...][:, :1]
        if o_vmem.dtype == jnp.float32:
            out = lax.div(acc_ref[...], denom)
        else:
            out = acc_ref[...] * pl.reciprocal(denom, approx=True)

        @pl.when(t > 0)
        def _():
            o_copy(t - 1).wait()

        o_vmem.bitcast(jnp.uint32).reshape(rows_per_tile // packing, head_dim)[...] = (
            pltpu.bitcast(out.astype(o_vmem.dtype), jnp.uint32)
        )
        o_copy(t).start()
        return (kv_slot0 + num_blocks) % 2

    span = first + num_rows - aligned_first
    num_tiles = jnp.where(num_rows > 0, (span + tq - 1) // tq, 0)

    @pl.when(num_tiles > 0)
    def _():
        for copy in tile_copies(0):
            copy.start()
        kv_copy(0, 0).start()

    lax.fori_loop(0, num_tiles, tile, 0)

    @pl.when(num_tiles > 0)
    def _():
        o_copy(num_tiles - 1).wait()


@functools.partial(
    jax.jit,
    static_argnames=("sm_scale", "k_scale", "tq", "vmem_limit_bytes", "bitmap_row0"),
)
def causal_dense_nope_attention(
    out: jax.Array,  # [num_tokens, num_heads, 512]: queries of the dense rows
    cache_kv_nope: jax.Array,  # u32[total_pages, page_size, 128]
    first_row: jax.Array,  # i32[max_num_seqs]
    num_rows: jax.Array,  # i32[max_num_seqs]
    first_bound: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    bitmap: jax.Array | None = None,  # i32[rows, words] (`selection_bitmap`)
    *,
    bitmap_row0: int = 0,
    sm_scale: float,
    k_scale: float = 1.0,
    tq: int | None = None,
    vmem_limit_bytes: int = 100 * 1024 * 1024,
) -> jax.Array:
    """Attends rows `[first_row[s], first_row[s] + num_rows[s])` of each
    sequence `s` to keys `[0, bound)` of its pages, in place.

    Row `first_row[s] + i` has `bound = first_bound[s] + i` and attends every
    key below it, or, with `bitmap`, those of its bitmap row (which must lie
    below the bound). Rows outside those ranges keep their values in `out`,
    so the caller may fill them by other means before or after. `tq` query
    rows per tile default to `query_tile(num_heads)`.

    Bitmap row `i` is the selection of row `bitmap_row0 + i`; the tiles of
    every run must lie in them: each run within `[bitmap_row0,
    bitmap_row0 + bitmap rows - tq)`.
    """
    num_tokens, num_heads, head_dim = out.shape
    if tq is None:
        tq = query_tile(num_heads)
    total_pages, page_size, lanes = cache_kv_nope.shape
    if cache_kv_nope.dtype != jnp.uint32 or lanes != 128:
        raise ValueError("the NoPE cache must be u32[pages, page_size, 128]")
    if not supports_page_size(page_size):
        raise ValueError(f"page_size ({page_size}) must be a multiple of {BLOCK_KEYS}")
    max_num_seqs = first_row.shape[0]
    if page_indices.shape[0] % max_num_seqs:
        raise ValueError("page_indices must hold whole per-sequence rows")
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    masked = bitmap is not None
    width = 0 if bitmap is None else bitmap.shape[1] * BITMAP_WORD_BITS
    # The runs are dynamic: the caller sizes the bitmap to hold their tiles.
    if masked and (
        bitmap.shape[0] < tq or bitmap_row0 % _ROW_ALIGN or width % _LANE_ROW_KEYS
    ):
        raise ValueError(
            f"bitmap {bitmap.shape} from row {bitmap_row0} must have whole "
            f"{_LANE_ROW_KEYS}-key lane rows, start {_ROW_ALIGN}-row aligned and "
            f"hold a tile past its runs"
        )
    if tq % _ROW_ALIGN:
        raise ValueError(f"tq ({tq}) must be a multiple of {_ROW_ALIGN}")
    kernel = functools.partial(
        _causal_dense_kernel,
        sm_scale=sm_scale,
        k_scale=k_scale,
        tq=tq,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        masked=masked,
        bitmap_row0=bitmap_row0,
    )
    scores_rows = tq * num_heads
    scratch = [
        pltpu.VMEM((2, tq, num_heads, head_dim), out.dtype),
        pltpu.VMEM((tq, num_heads, head_dim), out.dtype),
        pltpu.VMEM((2, BLOCK_KEYS, 128), jnp.uint32),
        pltpu.SemaphoreType.DMA((4, 2)),
        pltpu.VMEM((scores_rows, 128), jnp.float32),
        pltpu.VMEM((scores_rows, 128), jnp.float32),
        pltpu.VMEM((scores_rows, head_dim), jnp.float32),
    ]
    if masked:
        scratch.append(pltpu.VMEM((2, tq, bitmap.shape[1]), jnp.int32))
        scratch.append(pltpu.VMEM((2, tq, BLOCK_KEYS), jnp.int32))
    operands = [out, cache_kv_nope.reshape(total_pages * page_size, 128)]
    if masked:
        operands.append(bitmap)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * len(operands),
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            grid=(max_num_seqs,),
            scratch_shapes=scratch,
        ),
        out_shape=jax.ShapeDtypeStruct(out.shape, out.dtype),
        input_output_aliases={4: 0},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        name="MLA-dense-nope" + ("-masked" if masked else ""),
    )(first_row, num_rows, first_bound, page_indices, *operands)


def run_tile_cut(
    first_row: jax.Array, run_end: jax.Array, row: int, tq: int
) -> jax.Array:
    """Per run `[first_row, run_end)`, its first tile boundary at or below
    `row`, clipped to the run: `causal_dense_nope_attention` tiles a run in
    `tq` rows from `first_row` rounded down to `_ROW_ALIGN`, so a run cut there
    keeps its tiles."""
    tile0 = first_row // _ROW_ALIGN * _ROW_ALIGN
    cut = tile0 + jnp.maximum(row - tile0, 0) // tq * tq
    return jnp.clip(cut, first_row, run_end)


def _selection_bitmap_kernel(
    topk_hbm_ref,  # i32[num_tokens, topk]
    out_hbm_ref,  # i32[padded_tokens, words]
    *,
    core_axis_name: str,
    subcore_axis_name: str,
    lanes: int,
    row_start: int,
    num_rows: int,
):
    """One bitmap row per pipeline step, rows striped across subcores: output
    row `i < num_rows` from top-k row `row_start + i`; the output rows past
    them are zero-filled (every count a multiple of the subcores)."""
    owner = lax.axis_index((core_axis_name, subcore_axis_name))
    num_owners = lax.psum(1, (core_axis_name, subcore_axis_name))
    topk = topk_hbm_ref.shape[1]
    words = out_hbm_ref.shape[1]

    def zero_row(out_ref):
        for c in range(words // lanes):
            out_ref[0, pl.ds(c * lanes, lanes)] = jnp.zeros((lanes,), jnp.int32)

    def body(idx_ref, out_ref):
        zero_row(out_ref)

        zero = jnp.zeros((lanes,), jnp.int32)
        group_start = lax.iota(jnp.int32, lanes) * BITMAP_GROUP

        def step(k, carry):
            # Lane l holds group l of this block: entries [g, g + BITMAP_GROUP).
            pos = k * BITMAP_GROUP * lanes + group_start
            idx = [
                plsc.load_gather(idx_ref, [zero, pos + j]) for j in range(BITMAP_GROUP)
            ]
            valid = [(i >= 0) & (i < words * BITMAP_WORD_BITS) for i in idx]
            word = [jnp.where(v, i // BITMAP_WORD_BITS, 0) for i, v in zip(idx, valid)]
            bit = [jnp.left_shift(jnp.int32(1), i % BITMAP_WORD_BITS) for i in idx]
            # Distinct keys set distinct bits, so the sums are ORs; lanes
            # hitting one word combine (addupdate_scatter adds atomically).
            first = [valid[0] & v & (w == word[0]) for v, w in zip(valid, word)]
            bits = zero
            for f, b in zip(first, bit):
                bits = bits + jnp.where(f, b, 0)
            plsc.addupdate_scatter(out_ref, [zero, word[0]], bits, mask=valid[0])
            # Entries in another word (rare for pooled top-k): one bit each.
            for j in range(1, BITMAP_GROUP):
                plsc.addupdate_scatter(
                    out_ref, [zero, word[j]], bit[j], mask=valid[j] & ~first[j]
                )
            return carry

        num_groups = topk // (BITMAP_GROUP * lanes)
        lax.fori_loop(0, num_groups, step, 0, unroll=2)
        # Entries past the last whole block of groups: one bit per lane.
        for start in range(num_groups * BITMAP_GROUP * lanes, topk, lanes):
            idx = idx_ref[0, pl.ds(start, lanes)]
            valid = (idx >= 0) & (idx < words * BITMAP_WORD_BITS)
            word = jnp.where(valid, idx // BITMAP_WORD_BITS, 0)
            bit = jnp.left_shift(jnp.int32(1), idx % BITMAP_WORD_BITS)
            plsc.addupdate_scatter(out_ref, [zero, word], bit, mask=valid)

    pltpu.emit_pipeline(
        body,
        grid=(num_rows // num_owners,),
        in_specs=pl.BlockSpec(
            (1, topk), lambda r: (row_start + r * num_owners + owner, 0)
        ),
        out_specs=pl.BlockSpec((1, words), lambda r: (r * num_owners + owner, 0)),
    )(topk_hbm_ref, out_hbm_ref)

    zero_rows = out_hbm_ref.shape[0] - num_rows
    if zero_rows:  # an empty grid does not lower
        pltpu.emit_pipeline(
            zero_row,
            grid=(zero_rows // num_owners,),
            in_specs=[],
            out_specs=pl.BlockSpec(
                (1, words), lambda r: (num_rows + r * num_owners + owner, 0)
            ),
        )(out_hbm_ref)


def bitmap_row_start(row: int) -> int:
    """`row` rounded down to a `selection_bitmap` `row_start`: a multiple of
    the SparseCore subcores, which stripe its rows."""
    sc_info = pltpu.get_tpu_info().sparse_core
    if sc_info is None:
        raise ValueError("selection_bitmap requires a TPU with a SparseCore")
    owners = sc_info.num_cores * sc_info.num_subcores
    return row // owners * owners


@functools.partial(jax.jit, static_argnames=("width", "num_rows", "row_start"))
def selection_bitmap(
    topk_indices: jax.Array, width: int, num_rows: int, row_start: int = 0
) -> jax.Array:
    """`i32[>= num_rows, width // BITMAP_WORD_BITS]`: bit `k % BITMAP_WORD_BITS`
    of word `k // BITMAP_WORD_BITS` of row `t` is set iff row `row_start + t`
    of `topk_indices` holds key `k` (rows past its end: 0).

    Built on the SparseCore. Entries outside `[0, width)` (the `-1` padding)
    are dropped; the entries of a row must be distinct. `row_start` is a
    multiple of the SparseCore subcores.
    """
    num_tokens, topk = topk_indices.shape
    sc_info = pltpu.get_tpu_info().sparse_core
    if sc_info is None:
        raise ValueError("selection_bitmap requires a TPU with a SparseCore")
    lanes = sc_info.num_lanes
    words = width // BITMAP_WORD_BITS
    if width % BITMAP_WORD_BITS or words % lanes or topk % lanes:
        raise ValueError(
            f"width ({width}) / {BITMAP_WORD_BITS} and topk ({topk}) must be "
            f"multiples of {lanes}"
        )
    num_owners = sc_info.num_cores * sc_info.num_subcores
    if row_start % num_owners or not 0 <= row_start < num_tokens:
        raise ValueError(
            f"row_start ({row_start}) must be a multiple of {num_owners} "
            f"below the {num_tokens} top-k rows"
        )
    rows_in = -(-min(num_rows, num_tokens - row_start) // num_owners) * num_owners
    padded = -(-max(num_rows, rows_in) // num_owners) * num_owners
    if num_tokens % num_owners:
        # The kernel stripes whole rows over the subcores.
        aligned = -(-num_tokens // num_owners) * num_owners
        topk_indices = jnp.pad(
            topk_indices, ((0, aligned - num_tokens), (0, 0)), constant_values=-1
        )
    mesh = plsc.VectorSubcoreMesh(
        num_cores=sc_info.num_cores,
        num_subcores=sc_info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    out = core_map_helper.kernel(
        functools.partial(
            _selection_bitmap_kernel,
            core_axis_name=mesh.core_axis_name,
            subcore_axis_name=mesh.subcore_axis_name,
            lanes=lanes,
            row_start=row_start,
            num_rows=rows_in,
        ),
        out_type=jax.ShapeDtypeStruct((padded, words), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True, disable_bounds_checks=True
        ),
        mesh=mesh,
        name="sc_selection_bitmap",
    )(topk_indices)
    return out


# Rows of a sequence below this attend sparsely: a dense tile pays per page.
DENSE_MIN_SEQ_ROWS = 128


def plan_dense_rows(
    topk_indices: jax.Array,  # i32[num_tokens, topk], -1 padded
    kv_lens: jax.Array,  # i32[num_tokens]: valid entries per row
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    token_end: jax.Array,  # i32[]: rows at or past it are padding
    *,
    chunk_size: int,
    row_align: int,
    max_keys: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Which rows of each `chunk_size`-row chunk to attend densely.

    A row of a sequence with at least `DENSE_MIN_SEQ_ROWS` rows qualifies
    when it selected every causal key (its `kv_len` valid entries end at key
    `kv_len - 1`; a top-k holds distinct keys) or, with `max_keys`, when every
    key it selected is below `max_keys` (its selection then comes from
    `selection_bitmap(topk_indices, max_keys)`). The rows of a chunk past its
    last non-qualifying real row, rounded up to `row_align` rows from the
    chunk start (the sparse attention writes whole `row_align`-row batches),
    are dense. Returns `(sparse_end, first_row, num_rows, first_bound)`: the
    first dense row of each chunk (its end if none) and, per sequence, the
    run of its dense rows with the key bound of the first, as
    `causal_dense_nope_attention` takes them. A sequence whose dense rows are
    not one run (or, without `max_keys`, not of consecutive positions) makes
    nothing dense.
    """
    num_tokens = topk_indices.shape[0]
    num_chunks = (num_tokens + chunk_size - 1) // chunk_size
    rows = jnp.arange(num_tokens, dtype=jnp.int32)
    real = rows < token_end
    q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
    # [tokens, seqs] membership: per-row and per-sequence values come from
    # masked reductions over it, where gathers by sequence and segment ops
    # lower to slow gathers, sorts and SparseCore scatters on TPU.
    member = (rows[:, None] >= cu_q_lens[None, :-1]) & (
        rows[:, None] < cu_q_lens[None, 1:]
    )
    row_max = jnp.max(topk_indices, axis=1)
    if max_keys:
        qualifies = (row_max >= 0) & (row_max < max_keys)
    else:
        qualifies = (kv_lens > 0) & (row_max == kv_lens - 1)
    long_seq = jnp.any(member & (q_lens >= DENSE_MIN_SEQ_ROWS)[None, :], axis=1)
    qualifies &= long_seq
    chunk_start = jnp.arange(num_chunks, dtype=jnp.int32) * chunk_size
    chunk_end = jnp.minimum(chunk_start + chunk_size, num_tokens)
    pad = num_chunks * chunk_size - num_tokens
    last_sparse = jnp.max(
        jnp.pad(
            jnp.where(qualifies | ~real, -1, rows), (0, pad), constant_values=-1
        ).reshape(num_chunks, chunk_size),
        axis=1,
    )
    sparse_rows = jnp.maximum(last_sparse + 1 - chunk_start, 0)
    sparse_end = jnp.minimum(
        chunk_start + (sparse_rows + row_align - 1) // row_align * row_align,
        chunk_end,
    )
    row_sparse_end = jnp.broadcast_to(
        sparse_end[:, None], (num_chunks, chunk_size)
    ).reshape(-1)[:num_tokens]
    dense = (rows >= row_sparse_end) & real
    dense_member = member & dense[:, None]

    def per_seq(op, values, fill):
        return op(jnp.where(dense_member, values[:, None], fill), axis=0)

    big = jnp.iinfo(jnp.int32).max
    num_rows = jnp.sum(dense_member, axis=0, dtype=jnp.int32)
    first_row = per_seq(jnp.min, rows, big)
    last_row = per_seq(jnp.max, rows, -1)
    if max_keys:
        # A bound at least one past every selected key, advancing one key per
        # row as consecutive rows advance one position; the bitmap masks.
        first_bound = per_seq(jnp.max, row_max - rows, -big) + 1
        consistent = jnp.all((num_rows == 0) | (last_row - first_row + 1 == num_rows))
    else:
        offset = kv_lens - rows
        first_bound = per_seq(jnp.min, offset, big)
        consistent = jnp.all(
            (num_rows == 0)
            | (
                (last_row - first_row + 1 == num_rows)
                & (first_bound == per_seq(jnp.max, offset, -big))
            )
        )
    sparse_end = jnp.where(consistent, sparse_end, chunk_end)
    num_rows = jnp.where(consistent, num_rows, 0)
    first_row = jnp.where(num_rows > 0, first_row, 0)
    first_bound = jnp.where(num_rows > 0, first_bound + first_row, 0)
    return sparse_end, first_row, num_rows, first_bound


def split_all_keys_rows(
    topk_indices: jax.Array,  # i32[num_tokens, topk], -1 padded
    kv_lens: jax.Array,  # i32[num_tokens]: valid entries per row
    first_row: jax.Array,  # i32[max_num_seqs]
    num_rows: jax.Array,  # i32[max_num_seqs]
    first_bound: jax.Array,  # i32[max_num_seqs]
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Splits each sequence's dense run of a masked `plan_dense_rows` plan
    into its leading rows that selected every key below their bound and the
    rest.

    Returns `(num_all_keys, first_row, num_rows, first_bound)`: the leading
    rows `[first_row[s], first_row[s] + num_all_keys[s])` attend every key
    below the run's bound, so `causal_dense_nope_attention` without a bitmap
    attends them; the plan of the remaining rows follows. Same keys per row
    as the bitmap gives them.
    """
    num_tokens = topk_indices.shape[0]
    rows = jnp.arange(num_tokens, dtype=jnp.int32)
    run_end = first_row + num_rows
    run = (rows[:, None] >= first_row[None, :]) & (rows[:, None] < run_end[None, :])
    # A row selected every key below its bound when its `kv_len` distinct
    # entries end at `kv_len - 1` and that bound is the run's.
    all_keys = (kv_lens > 0) & (jnp.max(topk_indices, axis=1) == kv_lens - 1)
    exact = (kv_lens - rows)[:, None] == (first_bound - first_row)[None, :]
    first_masked = jnp.min(
        jnp.where(run & ~(all_keys[:, None] & exact), rows[:, None], run_end[None, :]),
        axis=0,
    )
    num_all_keys = jnp.where(num_rows > 0, first_masked - first_row, 0)
    return (
        num_all_keys,
        first_row + num_all_keys,
        num_rows - num_all_keys,
        first_bound + num_all_keys,
    )


def sparse_rows_end(sparse_end: jax.Array, chunk_size: int) -> jax.Array:
    """One past the last row a sparse chunk of `plan_dense_rows` reads."""
    chunk_start = jnp.arange(sparse_end.shape[0], dtype=jnp.int32) * chunk_size
    return jnp.max(jnp.where(sparse_end > chunk_start, sparse_end, 0))
