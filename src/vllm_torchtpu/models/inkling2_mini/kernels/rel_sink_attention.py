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
"""Pallas paged attention with Inkling2's relative bias and per-token sink.

Same contract as ``ops.attention.rel_sink_paged_attention``. One kernel call
per layer:

1. writes this step's K/V rows into their pages, one DMA per touched page;
2. runs every decode request (one query row per head), then every q block of
   ``block_q`` tokens of the other requests. Each walks its KV in blocks of
   whole pages read straight from the cache (from the window's first page on
   local layers), prefetched ``kv_slots - 1`` blocks ahead across blocks and
   requests, with an online softmax seeded by the sink (``m = sink``,
   ``l = 1``);
3. adds the relative bias on the key blocks within ``rel_extent`` of the
   block's first query: one matmul of the block's ``rel_states`` against a
   window of the reversed, zero-padded ``rel_proj``, aligned to the block by a
   lane roll of that small window, then a strided roll that moves row ``c``
   by ``c`` (the relative shift of Transformer-XL), all in VMEM. Wide
   buckets' local prefill blocks attend in bands of 128 query rows, each over
   only its rows' windows (``_Geometry.band_prefill``); global ones likewise
   over the keys within ``rel_extent``, after far blocks without the bias
   (``_Geometry.global_bands``).

Pages hold their tokens' K/V packed token-major (``cache_view``): a 32-bit
word holds one lane of ``packing`` consecutive tokens' K (or V) of one KV
head, so a page of K or V is a native tile of the cache dtype that the
matmuls take with no unpacking, and no word holds padding. Copies land whole
words (groups of ``packing`` tokens); token-exact placements realign them
(``load_kv``) or roll the bias instead. This step's tokens enter their
groups' words in VMEM, read-modify-write where a group holds earlier tokens
(``compose``): a decode's from the slot its pages landed in, the others'
page by page (``write_pages``).

Relative states with sinks move as fp32 ``[T, 1, w]`` rows: a token is then a
leading (untiled) dim, so its DMAs may start and end at any token, and the
``(1, 128)`` tiles of a one-row minor dim pad nothing. Queries and the output
move the same way in decode-sized buckets; wider ones hold them in VMEM whole,
in the compute dtype (``_Geometry.resident``).
"""

from __future__ import annotations

import dataclasses
import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel import merge_kv
from vllm_torchtpu.kernels.ragged_paged_attention.v3.util import (
    align_to,
    cdiv,
    get_dtype_packing,
)

_NEG = float(jnp.finfo(jnp.float32).min)
# A masked key's bias: exact in bf16, finite, and far below any score. Masked
# scores keep q.k (no select), so K must be finite on every ring row a near
# block computes over, as V already must be (zero_ring).
_MASKED = -(2.0**100)
_LANES = 128
# VMEM a global layer's KV ring may take (plus a spare page per slot, where
# shifted decodes' unused pages land): a context that does not fit runs as
# several blocks.
_GLOBAL_RING_BYTES = 16 << 20
# VMEM the window decodes' page buffers (decode_sets groups) may take, plus a
# spare page per buffer.
_DECODE_BUFFER_BYTES = 16 << 20
_DECODE_SETS = 3
# Buckets from which prefill blocks attend head by head (run_phase).
_WIDE_TOKENS = 1024
# Query rows of a band (``_Geometry.band_prefill``): a lane tile, the
# granularity of the key columns a band skips.
_BAND = 128
# Rows of a q_res tile boundary (a multiple of every compute dtype's tile).
_Q_TILE = 16
# Output rows a resident call zeros at a time (at most a wide bucket's tokens).
_O_CHUNK = 512
# Limits of resident calls (rel_sink_paged_attention): the kernel's whole VMEM
# scratch (logical bytes of the scratch buffers, without proj_ref) and a KV
# head's stacked query rows per q block. Empirical, from deviceless tpu7x
# compiles: the TP16 8192-token layers (about 25 / 31 MB, 1152 / 1536 rows)
# compile; 6 query heads per rank at 4096 tokens (2304 rows, or 35 MB with 2
# KV heads) ran out of the 48 MiB scoped VMEM.
_RESIDENT_VMEM_BYTES = 33 << 20
_RESIDENT_ROWS = 1536
_VMEM_LIMIT_BYTES = 48 << 20
# Decode-sized calls (no wider than the batch) declare their scratch plus this,
# not _VMEM_LIMIT_BYTES: XLA keeps a call's declared VMEM clear of the weight
# prefetches that span it. Mosaic's own buffers and the VMEM operand took
# 0.3-0.9 MiB beyond the scratch in the TP16 decode buckets (deviceless tpu7x).
_DECODE_VMEM_MARGIN = 8 << 20
# Decodes' group writes in flight (write_decode): a slot is reused that many
# decodes later.
_WRITE_SLOTS = 16
# Tokens a write_pages pass stages and writes in wide buckets, in whole pages
# (one page elsewhere).
_WRITE_TOKENS = 1024
# Requests the prologue handles per loop trip, so their scalar chains overlap.
_PROLOGUE_UNROLL = 4
# Counter slots in SMEM: work-list lengths, the input / KV-consumed / output
# slots in use, rows pending per output slot, the KV prefetch cursor (item,
# block, slot) and the rows in flight per KV slot.
_N_DEC, _N_PRE, _IN_CNT, _KV_CNT, _OUT_CNT, _OUT_PEND = 0, 1, 2, 3, 4, 5
_LA_ITEM, _LA_BLOCK, _KV_FETCH, _KV_ROWS = 7, 8, 9, 10


def _bands(num_tokens: int, window: int | None, rel_extent: int) -> bool:
    """Whether a layer's prefill blocks may attend in bands
    (``_Geometry.band_prefill``): wide buckets' local layers whose window is a
    lane multiple within the bias extent."""
    return (
        window is not None
        and num_tokens >= _WIDE_TOKENS
        and window <= rel_extent
        and window % _LANES == 0
    )


@dataclasses.dataclass(frozen=True)
class _Geometry:
    num_tokens: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    rank: int  # d_rel
    rel_extent: int
    page_size: int
    pages_per_seq: int
    num_pages: int
    max_num_seqs: int
    kv_rows: int  # word rows of a token group: K and V of each KV head
    kv_packing: int  # tokens per group: one per sub-element of a 32-bit word
    page_stride: int  # cache_view pages per page of the block tables
    write_pages: int  # pages a write_pages pass writes
    window: int | None
    block_q: int
    block_kv_prefill: int
    block_kv_decode: int
    kv_slots: int
    decode_group: int
    decode_group_big: int  # the first, larger window decode groups
    decode_sets: int
    decode_width_step: int
    dma_pages: int
    sm_scale: float
    compute_dtype: jnp.dtype
    # K/V as the matmuls take them: an fp8 cache feeds the MXU fp8 weights
    # (half the pushes of bf16), the other operand staying in compute_dtype.
    kv_dtype: jnp.dtype
    bias_dtype: jnp.dtype
    # q and the output as [T, Hq * D] compute-dtype arrays held in VMEM whole
    # (wide buckets), not [T, 1, Hq * D] fp32 rows in HBM: XLA's relayouts of
    # q into rows and of the rows back cost more there than the kernel's
    # copies of the whole arrays.
    resident: bool

    @property
    def group(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    @staticmethod
    def bias_width(block_q: int, block_kv: int) -> int:
        """Lanes of a block's ``rel_proj`` window: the ``block_kv + block_q -
        1`` columns it reads plus up to 127 of alignment."""
        return align_to(block_kv + block_q + _LANES - 2, _LANES)

    def phases(self) -> tuple[tuple[int, int], ...]:
        """``(block_q, block_kv)`` of the decode and the prefill phase."""
        return ((1, self.block_kv_decode), (self.block_q, self.block_kv_prefill))

    def single_block(self, block_q: int, block_kv: int) -> bool:
        """Whether one KV block holds every key of any q block: a local
        layer's window from its first page to the last query, or a global
        layer's whole ``pages_per_seq`` (then no key is ever far)."""
        if self.window is None:
            return block_kv >= self.pages_per_seq * self.page_size
        return (
            self.window <= self.rel_extent
            and block_kv >= self.window + block_q + self.page_size - 2
        )

    def reads_past_copies(self, block_kv: int) -> bool:
        """Whether a ``run_phase`` block may compute over ring rows its page
        copies did not fill: copies come in runs of ``dma_pages`` over whole
        blocks."""
        run = min(self.dma_pages, block_kv // self.page_size) * self.page_size
        return run < block_kv

    @property
    def decode_groups(self) -> bool:
        """Whether decodes run ``decode_group`` at a time (``run_decode_groups``):
        local layers whose decode block holds the window. A global decode's
        larger block computes faster alone, over only its ``decode_widths``."""
        return self.window is not None and self.single_block(1, self.block_kv_decode)

    @property
    def mask_row(self) -> bool:
        """Whether ``rel_proj``'s padded table carries a mask row, which a near
        block's bias matmul picks up through a ones column: windows within
        the bias extent (every key a near block keeps is in the table)."""
        return self.window is not None and self.window <= self.rel_extent

    @property
    def band_prefill(self) -> bool:
        """Whether prefill blocks attend in bands of ``_BAND`` query rows,
        each over only the ``band_keys`` of its window (``attend_bands``),
        where ``_bands`` allows and one KV block holds a q block's keys. The
        block's keys land in the ring from row ``page_size`` on, starting at
        the window's first key, so a band's keys and its bias window are
        static."""
        return (
            _bands(self.num_tokens, self.window, self.rel_extent)
            and self.block_q % _BAND == 0
            and self.single_block(self.block_q, self.block_kv_prefill)
        )

    @property
    def global_bands(self) -> bool:
        """Whether a global layer's prefill blocks attend in bands
        (``attend_global_bands``): the keys within ``rel_extent`` of a q
        block's first query in one band block, those before it in far blocks
        of ``block_kv_prefill`` keys ending there."""
        return (
            self.window is None
            and self.num_tokens >= _WIDE_TOKENS
            and self.rel_extent % _LANES == 0
            and self.block_q % _BAND == 0
            and self.block_kv_prefill % self.page_size == 0
            # Far blocks land in the band blocks' ring rows.
            and self.far_pages <= self.band_pages
            and not self.single_block(self.block_q, self.block_kv_prefill)
        )

    @property
    def band_span(self) -> int:
        """Distances a band's first row keeps with its bias: the window, or a
        global layer's ``rel_extent``."""
        return self.rel_extent if self.window is None else self.window

    @property
    def band_keys(self) -> int:
        """Keys a band attends: its rows' windows, in whole lanes (a global
        band ``b`` attends ``b * _BAND`` more, before them)."""
        return align_to(self.band_span + _BAND - 1, _LANES)

    @property
    def band_pages(self) -> int:
        """Pages a band block copies: those of its keys from any first key."""
        return cdiv(
            self.band_span + self.block_q - 1 + self.page_size - 1, self.page_size
        )

    @property
    def far_pages(self) -> int:
        """Pages a global far block copies, from any first key."""
        return cdiv(self.block_kv_prefill + self.page_size - 1, self.page_size)

    @property
    def band_ring_rows(self) -> int:
        """Ring rows of a band block: a page before its first key (where
        that key's page starts), its pages, and a spare page past them where
        copies past a short block land."""
        return (self.band_pages + 2) * self.page_size

    @property
    def ring_decodes(self) -> bool:
        """Whether decodes run one at a time from the ring with their pages
        landed shifted (``run_ring_decodes``): global layers whose decode block
        holds a whole sequence."""
        return self.window is None and self.single_block(1, self.block_kv_decode)

    @property
    def decode_widths(self) -> tuple[int, ...]:
        """Static key counts a ring decode computes over: the smallest one
        holding its context runs, so a short context does not pay for the
        whole block."""
        return tuple(
            range(
                self.decode_width_step, self.block_kv_decode + 1, self.decode_width_step
            )
        )

    @property
    def ring_bias_keys(self) -> int:
        """Lanes of a ring decode's bias: the keys within rel_extent of any key
        of a group."""
        return align_to(self.rel_extent + self.kv_packing - 1, _LANES)

    @property
    def page_groups(self) -> int:
        """Token groups (words per lane) of a page."""
        return self.page_size // self.kv_packing

    @property
    def group_keys(self) -> int:
        """Keys a grouped decode computes over: its window from a group's
        first token (the decode's group lands last), in whole tiles of the
        cache dtype's rows."""
        return align_to(self.window + self.kv_packing - 1, 8 * self.kv_packing)

    @property
    def anchor(self) -> int:
        """Column of distance 0 in the padded reversed ``rel_proj`` (column
        ``y`` holds distance ``anchor - y``). A near block starts less than
        ``rel_extent + block_kv - 1`` keys before its first query, so its
        window starts at a column ``>= 0``. ``anchor + 1`` is a lane multiple,
        so the columns of distances ``n - 1 .. 0`` start on a lane for any
        lane multiple ``n``, as shifted decodes read them."""
        anchor = max(self.rel_extent + bkv + bq - 3 for bq, bkv in self.phases())
        return align_to(anchor + 1, _LANES) - 1

    @property
    def padded_proj_width(self) -> int:
        width = max(self.bias_width(bq, bkv) for bq, bkv in self.phases())
        return align_to(self.anchor + width, _LANES)


def _div(x: jax.Array, d: int) -> jax.Array:
    """``x // d`` for ``x >= 0``: a shift when ``d`` is a power of two (the
    scalar unit has no fast divide)."""
    if d & (d - 1) == 0:
        return lax.shift_right_logical(x, d.bit_length() - 1)
    return x // d


def _cdiv(x: jax.Array, d: int) -> jax.Array:
    return _div(x + d - 1, d)


def cache_view(kv_cache: jax.Array, num_kv_heads: int) -> jax.Array:
    """``[pages * stride, page_size / packing, 2 * Hkv, packing, D]``: the layout
    the kernel keeps a ``[pages, page_size, rows, packing, D]`` cache in (the
    attention backend's page shape), the same bytes. Element ``[p, g, 2h + c,
    j, d]`` is lane ``d`` of KV head ``h``'s K (``c = 0``) or V (``c = 1``) at
    token ``packing * g + j`` of the page. Page ``p`` of the block tables is
    page ``p * stride`` here: a backend page whose rows round ``2 * Hkv`` up to
    the packing holds ``stride`` of these, the kernel using the first."""
    num_pages, page_size, rows, packing, head_dim = kv_cache.shape
    native = page_size * 2 * num_kv_heads * head_dim
    stride, rest = divmod(page_size * rows * packing * head_dim, native)
    if rest or stride < 1 or page_size % packing:
        raise NotImplementedError(
            f"A {kv_cache.shape} cache page does not hold whole pages of "
            f"{num_kv_heads} KV heads' token-major K/V."
        )
    return kv_cache.reshape(
        num_pages * stride, page_size // packing, 2 * num_kv_heads, packing, head_dim
    )


def cache_tokens(view: jax.Array) -> jax.Array:
    """``[pages, page_size, 2 * Hkv, D]``: a ``cache_view`` by token, K and V of
    head ``h`` at rows ``2h, 2h + 1``."""
    num_pages, groups, rows, packing, head_dim = view.shape
    return jnp.swapaxes(view, 2, 3).reshape(num_pages, groups * packing, rows, head_dim)


def view_of_tokens(tokens: jax.Array, packing: int) -> jax.Array:
    """Inverse of ``cache_tokens``."""
    num_pages, page_size, rows, head_dim = tokens.shape
    return jnp.swapaxes(
        tokens.reshape(num_pages, page_size // packing, packing, rows, head_dim), 2, 3
    )


def packed_kv(k: jax.Array, v: jax.Array, kv_dtype: jnp.dtype) -> jax.Array:
    """``[T, kv_rows, 1, D]`` u32: this step's K/V as the words of their cache
    rows (``merge_kv`` packing: head h's K and V in sub-elements 2h and 2h + 1,
    zeros after). One elementwise fusion builds it, where ``merge_kv`` costs
    XLA relayout copies of k and v into the packed tiles."""
    num_tokens, num_kv_heads, head_dim = k.shape
    bits = 8 * jnp.dtype(kv_dtype).itemsize
    packing = 32 // bits
    uint = jnp.dtype(f"uint{bits}")
    rows = [jnp.zeros((num_tokens, head_dim), jnp.uint32)] * cdiv(
        2 * num_kv_heads, packing
    )
    for h in range(num_kv_heads):
        for j, x in ((2 * h, k), (2 * h + 1, v)):
            word = lax.bitcast_convert_type(x[:, h].astype(kv_dtype), uint)
            row, slot = divmod(j, packing)
            rows[row] = rows[row] | word.astype(jnp.uint32) << (bits * slot)
    return jnp.stack(rows, axis=1)[:, :, None, :]


def compose(old: jax.Array, new: jax.Array, slot: jax.Array, bits: int) -> jax.Array:
    """Words of a group whose tokens from sub-element ``slot`` on this step
    writes: ``old``'s earlier tokens, then ``new``'s (this step's tokens at
    their sub-elements, zeros after them). The slots past this step's tokens
    take ``new``'s zeros, not ``old``'s stale bytes: rows past a context hold
    finite values, as V must."""
    low = (jnp.uint32(1) << (slot * bits).astype(jnp.uint32)) - jnp.uint32(1)
    return (old & low) | (new & ~low)


def _padded_reversed_proj(reversed_proj: jax.Array, geo: _Geometry) -> jax.Array:
    """``[R + mask_row, W]``: column ``y`` is ``rel_proj[:, anchor - y]``, 0
    outside; ``reversed_proj`` is ``rel_proj[:, ::-1]``. With a window, row R
    is _MASKED at the distances ``anchor - y`` outside it (the future, its
    end and past) and 0 inside."""
    left = geo.anchor - geo.rel_extent + 1
    right = geo.padded_proj_width - left - geo.rel_extent
    padded = jnp.pad(reversed_proj, ((0, 0), (left, right))).astype(geo.bias_dtype)
    if not geo.mask_row:
        return padded
    dist = geo.anchor - jnp.arange(geo.padded_proj_width)
    mask = jnp.where((dist >= 0) & (dist < geo.window), 0.0, _MASKED)
    return jnp.concatenate([padded, mask[None].astype(geo.bias_dtype)], axis=0)


def _kernel(
    # Scalar prefetch.
    seq_lens_ref,  # [max_num_seqs]
    qsl_ref,  # [max_num_seqs + 1]
    block_tables_ref,  # [max_num_seqs * pages_per_seq]
    distribution_ref,  # [3]
    # Inputs.
    q_hbm,  # [T, 1, Hq * D] f32, or [T, Hq * D] compute dtype (resident)
    kv_new_hbm,  # packed_kv [T, new_rows, 1, D] u32 (interpret: merge_kv)
    aux_hbm,  # [T, 1, Hq * R + Hq] f32: rel_states, then sinks
    proj_ref,  # [R + mask_row, padded_proj_width] VMEM
    _cache_in,  # aliased with cache_hbm
    # Outputs.
    out_hbm,  # [T, 1, Hq * D] f32, or [T, Hq * D] compute dtype (resident)
    cache_hbm,  # cache_view [pages, page_groups, kv_rows, packing, D]
    # Scratch.
    kv_buf,  # [kv_slots, ring groups, kv_rows, packing, D]
    dec_buf,  # [decode_sets * decode_group_big, decode groups, kv_rows, packing, D]
    q_buf,  # [in_slots, max(block_q, decode_group_big), 1, Hq * D] f32
    aux_buf,  # [in_slots, max(block_q, decode_group_big), 1, Hq * R + Hq] f32
    out_buf,  # [2, max(block_q, decode_group_big), 1, Hq * D] f32
    kv_row_buf,  # [in_slots, decode_group_big, new_rows, packing, D]: kv_new_hbm rows
    m_ref,  # [Hkv, rows_max, 128] f32
    l_ref,  # [Hkv, rows_max, 128] f32
    acc_ref,  # [Hkv, rows_max, D] f32
    lists_ref,  # SMEM [3, n]: decode requests; prefill (request, q block)
    prefills_ref,  # SMEM [max_num_seqs]: prefill requests
    writes_ref,  # SMEM [max_num_seqs + 1]: requests write_pages writes
    counters_ref,  # SMEM [_KV_ROWS + kv_slots + 4]
    kv_sems,  # DMA [kv_slots]
    dec_sems,  # DMA [decode_sets * decode_group_big]
    in_sems,  # DMA [in_slots, 3]
    out_sems,  # DMA [2]
    head_buf,  # [max_num_seqs, kv_rows, packing, D]: groups write_pages extends
    head_sem,  # DMA
    stage_buf,  # [2, write_pages * page_size, new_rows, packing, D]: kv_new_hbm rows
    group_buf,  # [2, write_pages * page_groups, kv_rows, packing, D]: their groups
    stage_sems,  # DMA [2]
    group_sems,  # DMA [2]
    ring_windows,  # [packing, R, ring decodes' bias keys]: rel_proj windows by lag
    write_buf,  # [_WRITE_SLOTS, kv_rows, packing, D]: decodes' groups (write_decode)
    write_sems,  # DMA [_WRITE_SLOTS]
    q_res,  # [T + pad, Hq * D] compute dtype: q (resident; else a stub)
    q_rows_buf,  # [Hq, rows, D] f32: rows of q_res realigned (q_rows)
    o_res,  # [T + pad, Hq * D] compute dtype: the output (resident; else a stub)
    o_rows_buf,  # [Hq, rows, D] f32: rows of o_res realigned (put_rows)
    q_sem,  # DMA
    *,
    geo: _Geometry,
    interpret: bool,
):
    g = geo
    T, D, R = g.num_tokens, g.head_dim, g.rank
    ps, pps, group = g.page_size, g.pages_per_seq, g.group
    pk, kvr, pg = g.kv_packing, g.kv_rows, g.page_groups
    bits = 32 // pk
    # Words of a kv_new_hbm row (merge_kv packing: K/V row j in sub-element
    # j % packing of word j // packing).
    new_rows = cdiv(kvr, pk)
    # Counters past the KV slots': decodes' group writes issued (write_decode),
    # and the group writes in flight per write_pages slot.
    dec_writes = _KV_ROWS + g.kv_slots
    passes_cnt = dec_writes + 1  # write_pages passes so far
    grp_pend = passes_cnt + 1

    def packed_words(buf):
        """``[slots, groups * rows, D]`` u32 view: a group's word row of one K
        or V (a token's of kv_new_hbm) is one sublane there, but a whole tile
        in the cache dtype's view. None in the interpreter, which has no ref
        bitcast (``words_of``)."""
        if interpret:
            return None
        return buf.bitcast(jnp.uint32).reshape(
            buf.shape[0], buf.shape[1] * buf.shape[2], D
        )

    kv_words, dec_words, kv_row_words, stage_words, group_words = map(
        packed_words, (kv_buf, dec_buf, kv_row_buf, stage_buf, group_buf)
    )

    def as_new(ref):
        """``ref`` (the cache, or a buffer in its layout) viewed with the
        element type of kv_new_hbm, so this step's words copy straight in."""
        return ref if interpret else ref.bitcast(jnp.uint32)

    def to_words(x):
        """u32 ``[n * rows, D]`` of cache-dtype words ``[n, rows, packing, D]``
        (interpreter only)."""
        return lax.bitcast_convert_type(jnp.moveaxis(x, -2, -1), jnp.uint32).reshape(
            -1, D
        )

    def from_words(w):
        """Inverse of ``to_words`` (interpreter only)."""
        x = lax.bitcast_convert_type(w, cache_hbm.dtype)
        return jnp.moveaxis(x, -1, -2).reshape(-1, kvr, pk, D)

    def words_of(buf, words, slot):
        if interpret:
            return to_words(buf[slot])
        return words.at[slot]

    def get_group(buf, words, slot, gi):
        """u32 ``[kv_rows, D]``: group ``gi`` of ``buf[slot]``."""
        if interpret:
            return to_words(buf[slot, pl.ds(gi, 1)])
        return words[slot, pl.ds(gi * kvr, kvr)]

    def set_group(buf, words, slot, gi, w):
        if interpret:
            buf[slot, pl.ds(gi, 1)] = from_words(w)
        else:
            words[slot, pl.ds(gi * kvr, kvr)] = w

    def unpack_new(words, row):
        """K/V row ``row`` of kv_new_hbm words (``[..., new_rows, D]``, any
        leading dims as a list), in the low bits of a word."""
        w = words[row // pk]
        return (w >> ((row % pk) * bits)) & ((1 << bits) - 1)

    def new_words(slot, p, pos):
        """u32 ``[kv_rows, D]``: decode ``p`` of a group's kv_new_hbm row (in
        kv_row_buf ``slot``), each value at sub-element ``pos % packing``."""
        if interpret:
            w = to_words(kv_row_buf[slot, pl.ds(p, 1)])
        else:
            w = kv_row_words[slot, pl.ds(p * new_rows, new_rows)]
        words = [w[i : i + 1] for i in range(new_rows)]
        rows = [unpack_new(words, row) for row in range(kvr)]
        shift = (jnp.bitwise_and(pos, pk - 1) * bits).astype(jnp.uint32)
        return jnp.concatenate(rows, axis=0) << shift

    def kv_new_row(token):
        """kv_new_hbm's row of a token, ``[1, kv_rows, 1, D]``."""
        return kv_new_hbm.at[pl.ds(token, 1)]

    def wait_rows(sem, n):
        """Waits for ``n`` group copies of ``sem``, a page's groups at a time."""

        def wait(i, carry):
            groups = cache_hbm.at[0, pl.ds(0, jnp.minimum(n - i * pg, pg))]
            pltpu.make_async_copy(groups, groups, sem).wait()
            return carry

        lax.fori_loop(0, _cdiv(n, pg), wait, 0)

    heads = [range(kh * group, (kh + 1) * group) for kh in range(g.num_kv_heads)]

    num_seqs = jnp.clip(distribution_ref[2], 0, g.max_num_seqs)
    total = jnp.minimum(qsl_ref[num_seqs], T)

    def zero_ring(ring_rows):
        """Ring rows past a short DMA keep finite values (masked keys still
        meet V)."""
        groups = ring_rows // pk
        if interpret:
            kv_buf[: g.kv_slots, :groups] = jnp.zeros(
                (g.kv_slots, groups, *kv_buf.shape[2:]), kv_buf.dtype
            )
        else:
            rows = groups * kvr
            kv_words[: g.kv_slots, :rows] = jnp.zeros((g.kv_slots, rows, D), jnp.uint32)

    # The zeros the padded tokens are written from.
    if g.resident:
        q_copy = pltpu.make_async_copy(q_hbm, q_res.at[pl.ds(0, T)], q_sem)
        q_copy.start()
    if not g.resident:
        out_buf[0] = jnp.zeros(out_buf.shape[1:], out_buf.dtype)
    for i in range(counters_ref.shape[0]):
        counters_ref[i] = 0

    def next_slot(slot, num_slots):
        return jnp.where(slot + 1 == num_slots, 0, slot + 1)

    def view_page(page):
        """cache_view page of a block-table page."""
        return page if g.page_stride == 1 else page * g.page_stride

    def phys_page(seq, logical_page):
        """cache_view page of a sequence's logical page."""
        logical_page = jnp.clip(logical_page, 0, pps - 1)
        page = block_tables_ref[seq * pps + logical_page]
        return view_page(jnp.clip(page, 0, g.num_pages - 1))

    # --- Work lists -----------------------------------------------------------
    def list_request(r, carry):
        """Request ``r``'s list entries, branch free so that consecutive
        requests' scalar chains overlap."""
        n_dec, n_pre = carry
        in_batch = r < num_seqs
        r = jnp.minimum(r, g.max_num_seqs - 1)
        q_len = jnp.where(in_batch, jnp.maximum(qsl_ref[r + 1] - qsl_ref[r], 0), 0)
        lists_ref[0, n_dec] = r
        prefills_ref[n_pre] = r
        return (
            n_dec + (q_len == 1).astype(jnp.int32),
            n_pre + (q_len > 1).astype(jnp.int32),
        )

    def list_requests(i, carry):
        for u in range(_PROLOGUE_UNROLL):
            carry = list_request(i * _PROLOGUE_UNROLL + u, carry)
        return carry

    n_dec, n_prefills = lax.fori_loop(
        0, _cdiv(num_seqs, _PROLOGUE_UNROLL), list_requests, (jnp.int32(0),) * 2
    )
    counters_ref[_N_DEC] = n_dec

    # --- Attention phases (run after the K/V write below) ----------------------
    def first_key(pos0):
        if g.window is None:
            return jnp.int32(0)
        return _div(jnp.maximum(pos0 - g.window + 1, 0), ps) * ps

    def decode_item(i):
        """``(request, first token, tokens, first query position)``."""
        r = lists_ref[0, i]
        return r, qsl_ref[r], jnp.int32(1), seq_lens_ref[r] - 1

    def prefill_item(i):
        r, qb = lists_ref[1, i], lists_ref[2, i]
        q_start = qsl_ref[r]
        q_len = qsl_ref[r + 1] - q_start
        context = seq_lens_ref[r] - q_len
        n = jnp.minimum(g.block_q, q_len - qb * g.block_q)
        return r, q_start + qb * g.block_q, n, context + qb * g.block_q

    def q_rows(token, rows, first=0):
        """``[rows, Hq * D]`` fp32 q of tokens ``token ..`` from q_res, via
        q_rows_buf rows ``first ..``: q_res rows load from a tile boundary,
        fp32 rows from any row."""
        tile = pl.multiple_of(_div(token, _Q_TILE) * _Q_TILE, _Q_TILE)
        x = q_res[pl.ds(tile, rows + _Q_TILE), :]
        for h in range(g.num_q_heads):
            q_rows_buf[h, first : first + rows + _Q_TILE] = x[
                :, h * D : (h + 1) * D
            ].astype(jnp.float32)
        return jnp.concatenate(
            [
                q_rows_buf[h, pl.ds(first + token - tile, rows)]
                for h in range(g.num_q_heads)
            ],
            axis=1,
        )

    def put_rows(token, rows, n, outs, first=0):
        """Stores the first ``n`` of output rows ``outs`` (fp32 ``[rows, D]``
        per query head) at tokens ``token ..`` of o_res: the tiles holding
        them pass through o_rows_buf rows ``first ..`` in fp32, where the
        rows land at any offset, and back."""
        tile = pl.multiple_of(_div(token, _Q_TILE) * _Q_TILE, _Q_TILE)
        span = align_to(rows, _Q_TILE) + _Q_TILE
        x = o_res[pl.ds(tile, span), :]
        for h in range(g.num_q_heads):
            o_rows_buf[h, first : first + span] = x[:, h * D : (h + 1) * D].astype(
                jnp.float32
            )
        valid = lax.broadcasted_iota(jnp.int32, (rows, D), 0) < n
        for h, out in enumerate(outs):
            dst = o_rows_buf.at[h, pl.ds(first + token - tile, rows)]
            dst[...] = jnp.where(valid, out, dst[...])
        o_res[pl.ds(tile, span), :] = jnp.concatenate(
            [o_rows_buf[h, first : first + span] for h in range(g.num_q_heads)],
            axis=1,
        ).astype(o_res.dtype)

    def input_copies(token, n, slot, new_row=False):
        """q (unless resident) and aux rows; with ``new_row``, the token's
        K/V row too."""
        srcs = [] if g.resident else [(q_hbm.at[pl.ds(token, n)], q_buf)]
        srcs.append((aux_hbm.at[pl.ds(token, n)], aux_buf))
        if new_row:
            assert n == 1
            srcs.append((kv_new_row(token), as_new(kv_row_buf)))
        return [
            pltpu.make_async_copy(src, dst.at[slot, pl.ds(0, n)], in_sems.at[slot, j])
            for j, (src, dst) in enumerate(srcs)
        ]

    def wait_out(slot, pending):
        pltpu.make_async_copy(
            out_buf.at[slot, pl.ds(0, pending)],
            out_hbm.at[pl.ds(0, pending)],
            out_sems.at[slot],
        ).wait()

    def kv_pages(k0, key_end, block_kv):
        """Pages a block copies: its keys' pages rounded up to whole runs of
        ``dma_pages`` (the pages past the keys are masked)."""
        block_pages = block_kv // ps
        run = min(g.dma_pages, block_pages)
        runs = _cdiv(_cdiv(key_end - k0, ps), run)
        return jnp.minimum(block_pages, runs * run)

    def start_kv(seq, k0, key_end, slot, block_kv):
        """Copies the block's pages, a run of ``dma_pages`` per branch: the
        copies of a run issue with no branch between them."""
        block_pages = block_kv // ps
        run = min(g.dma_pages, block_pages)
        num = kv_pages(k0, key_end, block_kv)

        def copy_run(first):
            for i in range(first, min(first + run, block_pages)):
                pltpu.make_async_copy(
                    cache_hbm.at[phys_page(seq, _div(k0, ps) + i)],
                    kv_buf.at[slot, pl.ds(i * pg, pg)],
                    kv_sems.at[slot],
                ).start()

        for first in range(0, block_pages, run):
            pl.when(first < num)(functools.partial(copy_run, first))

    def start_band_kv(seq, first, slot, pages):
        """Copies ``pages`` pages of a band (or global far) block so that the
        first token of its first key's group lands on ring row ``page_size``,
        the key ``first % packing`` rows later (``load_kv``'s ``realign``
        moves it to row ``page_size``); copies past the block's pages land on
        the spare page. A block that starts before the sequence zeros the
        rows of the keys it lacks first (V meets their zero weights)."""
        lp0 = _div(jnp.maximum(first, 0), ps)
        base = first - jnp.bitwise_and(first, pk - 1)
        spare = (g.band_pages + 1) * ps
        # The rows a block lacking keys may read before its first real key.
        span = g.window or max(g.rel_extent, g.block_kv_prefill)

        @pl.when(first < 0)
        def _():
            if interpret:
                kv_buf[slot, pg : pg + span // pk] = jnp.zeros(
                    (span // pk, *kv_buf.shape[2:]), kv_buf.dtype
                )
            else:
                rows = pl.ds(pg * kvr, span // pk * kvr)
                kv_words[slot, rows] = jnp.zeros((span // pk * kvr, D), jnp.uint32)

        for i in range(pages):
            row = jnp.minimum(ps + (lp0 + i) * ps - base, spare)
            pltpu.make_async_copy(
                cache_hbm.at[phys_page(seq, lp0 + i)],
                kv_buf.at[slot, pl.ds(_div(row, pk), pg)],
                kv_sems.at[slot],
            ).start()

    def wait_kv(slot):
        groups = _div(counters_ref[_KV_ROWS + slot], pk)
        rows = kv_buf.at[slot, pl.ds(0, groups)]
        pltpu.make_async_copy(rows, rows, kv_sems.at[slot]).wait()

    def load_kv(
        slot,
        kv_head,
        block_kv,
        first_row=0,
        decode=False,
        first_valid=None,
        realign=None,
    ):
        """K, V ``[block_kv, D]`` of one KV head from rows ``first_row ..`` (a
        group's first) of ring slot ``slot``, or of decode slot ``slot`` with
        ``decode``: a strided read of the head's K (V) words, which are the
        cache dtype's packed rows as they are. With ``realign``, from row
        ``first_row + realign`` (``realign < packing``): each word takes the
        next word's first tokens. Groups before ``first_valid`` (a group's
        first row), which lie in the first ``decode_width_step``, read as
        zeros: V meets their zero weights, and they hold whatever the slot
        held before."""
        if decode:
            words = words_of(dec_buf, dec_words, slot)
        else:
            words = words_of(kv_buf, kv_words, slot)
        n = block_kv // pk

        def rows(r, ahead=0):
            start = (first_row // pk + ahead) * kvr + r
            if interpret:
                return words[start::kvr][:n]
            return words[pl.ds(start, n, stride=kvr)]

        out = []
        for r in (2 * kv_head, 2 * kv_head + 1):
            w = rows(r)
            if realign is not None:
                shift = (realign * bits).astype(jnp.uint32)
                # << (32 - shift) as two shifts: 0 for shift 0.
                nxt = (rows(r, 1) << (jnp.uint32(31) - shift)) << 1
                w = (w >> shift) | nxt
            if first_valid is not None:
                m = min(g.decode_width_step, block_kv) // pk
                token = lax.broadcasted_iota(jnp.int32, (m, D), 0) * pk
                head = jnp.where(token >= first_valid, w[:m], 0)
                w = jnp.concatenate([head, w[m:]], axis=0) if m < n else head
            out.append(pltpu.bitcast(w, cache_hbm.dtype).astype(g.kv_dtype))
        return out

    def zero_rows_before(slot, shift, first_row, block_kv):
        """Zeros decode slot rows ``[first_row, shift)`` (group firsts; ``shift
        <= block_kv``): rows before a decode's first page, which hold whatever
        the slot held before (V meets their zero weights)."""
        g0, n_groups = first_row // pk, (block_kv - first_row) // pk
        if interpret:
            token = first_row + pk * lax.broadcasted_iota(
                jnp.int32, (n_groups, *dec_buf.shape[2:]), 0
            )
            dec_buf[slot, g0 : g0 + n_groups] = jnp.where(
                token >= shift,
                dec_buf[slot, g0 : g0 + n_groups],
                jnp.zeros_like(token, dec_buf.dtype),
            )
            return
        words = dec_words.at[slot]
        n = n_groups * kvr
        token = first_row + pk * _div(lax.broadcasted_iota(jnp.int32, (n, D), 0), kvr)
        rows = pl.ds(g0 * kvr, n)
        words[rows] = jnp.where(token >= shift, words[rows], 0)

    def stacker(block_q):
        rows_real = group * block_q
        rows = align_to(rows_real, 8)

        def stack(parts):
            """Head-major rows, padded to a sublane multiple."""
            x = jnp.concatenate(parts, axis=0)
            if rows > rows_real:
                pad = jnp.zeros((rows - rows_real, x.shape[1]), x.dtype)
                x = jnp.concatenate([x, pad], axis=0)
            return x

        return rows, stack

    def rel_bias_window(pos0, k0, block_q, block_kv):
        """The lanes of the padded matrix a block's bias reads (``rel_bias``),
        rolled so that row ``c`` reads column ``j - c`` (mod its width)."""
        width = g.bias_width(block_q, block_kv)
        # Row c, key j sit pos0 - k0 + c - j apart: column
        # y0 + (j - c + block_q - 1) of the padded matrix.
        y0 = g.anchor - (pos0 - k0) - (block_q - 1)
        base = pl.multiple_of(_div(y0, _LANES) * _LANES, _LANES)
        shift = (width - (y0 - base) - (block_q - 1)) % width
        window = proj_ref[:, pl.ds(base, width)].astype(jnp.float32)
        return pltpu.roll(window, shift, 1).astype(g.bias_dtype)

    def rel_bias(rels, window, block_q, block_kv):
        """Bias ``[rows, block_kv]`` of query heads (``rels``: their
        ``[block_q, R]`` relative states) from their ``rel_bias_window``."""
        _, stack = stacker(block_q)
        precision = lax.Precision.HIGHEST if g.bias_dtype == jnp.float32 else None

        def times_window(lhs):
            if g.mask_row:
                ones = jnp.ones((lhs.shape[0], 1), lhs.dtype)
                lhs = jnp.concatenate([lhs, ones], axis=1)
            return jnp.dot(
                lhs, window, precision=precision, preferred_element_type=jnp.float32
            )

        if block_q == 1:
            return times_window(stack(rels))[:, :block_kv]
        return stack(
            [
                pltpu.roll(times_window(lhs), 0, 1, stride=1, stride_axis=0)[
                    :, :block_kv
                ]
                for lhs in rels
            ]
        )

    def attend_bands(kv_slot, pos0, q_all, aux_all, block_q, masked):
        """Output rows ``[block_q, D]`` per query head of a band block (keys
        in ``kv_slot`` as ``start_band_kv`` lands them): band ``b``'s rows
        attend ring rows ``page_size + b * _BAND ..`` only, the keys of their
        windows. A row's distance to the key on band column ``j`` is then
        ``window - 1 + row - j`` in every band, so one ``rel_proj`` window,
        read once, serves every band's bias. ``masked`` also masks keys
        before the sequence's first (``start_band_kv`` zeroed them)."""
        keys, bands = g.band_keys, block_q // _BAND
        brows, bstack = stacker(_BAND)
        sink_col = g.num_q_heads * R
        # Column x of the window (mod its width) holds distance window - 1 - x:
        # the strided roll moving row r by r puts each key's bias on its column.
        a = g.anchor - (g.window - 1)
        window = jnp.concatenate(
            [proj_ref[:, a : a + keys], proj_ref[:, a - _BAND : a]], axis=1
        )
        precision = lax.Precision.HIGHEST if g.bias_dtype == jnp.float32 else None
        first = pos0 - (g.window - 1)

        def bias_of(rel):
            if g.mask_row:
                rel = jnp.concatenate([rel, jnp.ones((_BAND, 1), rel.dtype)], axis=1)
            b = jnp.dot(
                rel, window, precision=precision, preferred_element_type=jnp.float32
            )
            return pltpu.roll(b, 0, 1, stride=1, stride_axis=0)[:, :keys]

        outs = [[None] * bands for _ in range(g.num_q_heads)]
        for kh, hs in enumerate(heads):
            # Every band's keys, unpacked once.
            k_all, v_all = load_kv(
                kv_slot,
                kh,
                (bands - 1) * _BAND + keys,
                first_row=ps,
                realign=jnp.bitwise_and(first, pk - 1),
            )
            scores = []
            for b in range(bands):
                rs = slice(b * _BAND, (b + 1) * _BAND)
                k = k_all[b * _BAND : b * _BAND + keys]
                v = v_all[b * _BAND : b * _BAND + keys]
                q = bstack([q_all[rs, h * D : (h + 1) * D] for h in hs])
                s = lax.dot_general(
                    q.astype(g.compute_dtype),
                    k,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                s = s * g.sm_scale
                s = s + bstack(
                    [
                        bias_of(aux_all[rs, h * R : (h + 1) * R].astype(g.bias_dtype))
                        for h in hs
                    ]
                )
                if masked:
                    col = b * _BAND + lax.broadcasted_iota(jnp.int32, (brows, keys), 1)
                    s = jnp.where(col >= -first, s, _NEG)
                sinks = bstack(
                    [aux_all[rs, sink_col + h : sink_col + h + 1] for h in hs]
                )
                scores.append((b, s, v, sinks))
            # The online-softmax update of run_phase from m = sink, l = 1,
            # acc = 0 (the same rounding).
            for b, s, v, sinks in scores:
                m_prev = jnp.broadcast_to(sinks, (brows, _LANES))
                m_cur = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
                p = jnp.exp(s - m_cur[:, :1])
                alpha = jnp.exp(m_prev - m_cur)
                denom = alpha * jnp.ones((brows, _LANES), jnp.float32) + jnp.sum(
                    p, axis=1, keepdims=True
                )
                pv = jnp.dot(
                    p.astype(g.compute_dtype), v, preferred_element_type=jnp.float32
                )
                acc = alpha[:, :1] * jnp.zeros((brows, D), jnp.float32) + pv
                out = acc / denom[:, :1]
                for j, h in enumerate(hs):
                    outs[h][b] = out[j * _BAND : (j + 1) * _BAND]
        return [jnp.concatenate(o, axis=0) for o in outs]

    def attend_global_bands(kv_slot, first, qs, rels, block_q, masked):
        """Online-softmax update (m_ref, l_ref, acc_ref) of a global q block
        with its band block (keys from ``first``, the block's first query's
        ``rel_extent - 1`` before it, landed by ``start_band_kv``): band
        ``b``'s rows attend the block's first ``band_keys + b * _BAND`` keys,
        the bias table's zeros past ``rel_extent``, a row's distance to the
        key on column ``j`` being ``rel_extent - 1 + b * _BAND + row - j``.
        ``qs`` / ``rels``: the q block's stacked queries and relative states
        per KV head. ``masked`` also masks keys before the sequence's first."""
        bands = block_q // _BAND
        brows, bstack = stacker(_BAND)
        precision = lax.Precision.HIGHEST if g.bias_dtype == jnp.float32 else None
        for kh in range(g.num_kv_heads):
            k_all, v_all = load_kv(
                kv_slot,
                kh,
                g.band_keys + (bands - 1) * _BAND,
                first_row=ps,
                realign=jnp.bitwise_and(first, pk - 1),
            )
            work = []
            for b in range(bands):
                keys = g.band_keys + b * _BAND
                # Column x of the window (mod its width) holds distance
                # rel_extent - 1 + b * _BAND - x.
                a = g.anchor - (g.rel_extent - 1) - b * _BAND
                window = jnp.concatenate(
                    [proj_ref[:, a : a + keys], proj_ref[:, a - _BAND : a]], axis=1
                )
                rows_b = [j * block_q + b * _BAND for j in range(group)]
                q = bstack([qs[kh][r : r + _BAND] for r in rows_b])
                s = lax.dot_general(
                    q,
                    k_all[:keys],
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                bias = bstack(
                    [
                        pltpu.roll(
                            jnp.dot(
                                rel[b * _BAND : (b + 1) * _BAND],
                                window,
                                precision=precision,
                                preferred_element_type=jnp.float32,
                            ),
                            0,
                            1,
                            stride=1,
                            stride_axis=0,
                        )[:, :keys]
                        for rel in rels[kh]
                    ]
                )
                s = s * g.sm_scale + bias
                col = lax.broadcasted_iota(jnp.int32, (brows, keys), 1)
                row = lax.broadcasted_iota(jnp.int32, (brows, keys), 0) % _BAND
                # Keys after the row's query (negative distances) are masked.
                ok = col - row <= g.rel_extent - 1 + b * _BAND
                if masked:
                    ok &= col >= -first
                work.append((rows_b, jnp.where(ok, s, _NEG), v_all[:keys]))
            for rows_b, s, v in work:
                rs = [slice(r, r + _BAND) for r in rows_b]
                m_prev = bstack([m_ref[kh, r] for r in rs])
                m_cur = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
                p = jnp.exp(s - m_cur[:, :1])
                alpha = jnp.exp(m_prev - m_cur)
                l_new = alpha * bstack([l_ref[kh, r] for r in rs]) + jnp.sum(
                    p, axis=1, keepdims=True
                )
                pv = jnp.dot(
                    p.astype(g.compute_dtype), v, preferred_element_type=jnp.float32
                )
                acc = alpha[:, :1] * bstack([acc_ref[kh, r] for r in rs]) + pv
                for j, r in enumerate(rs):
                    part = slice(j * _BAND, (j + 1) * _BAND)
                    m_ref[kh, r] = m_cur[part]
                    l_ref[kh, r] = l_new[part]
                    acc_ref[kh, r] = acc[part]

    def run_phase(num_items, item, block_q, block_kv):
        rows, stack = stacker(block_q)
        single_block = g.single_block(block_q, block_kv)
        band = block_q > 1 and g.band_prefill
        gbands = block_q > 1 and g.global_bands

        def item_kv(i):
            seq, _, n, pos0 = item(i)
            k_first = first_key(pos0)
            key_end = pos0 + n
            if single_block:
                return seq, pos0, k_first, key_end, 1, 0
            if gbands:
                # Far blocks: the keys before the band block's first.
                num_far = _cdiv(jnp.maximum(pos0 - (g.rel_extent - 1), 0), block_kv)
                return seq, pos0, k_first, key_end, num_far + 1, num_far
            num_blocks = _cdiv(key_end - k_first, block_kv)
            # Blocks whose every key is >= rel_extent before every query.
            num_far = _div(jnp.maximum(pos0 - g.rel_extent + 1 - k_first, 0), block_kv)
            return seq, pos0, k_first, key_end, num_blocks, num_far

        def fetch_ahead():
            """Starts the next KV block of the phase (by item, then block)
            into the slot the previous block was computed from."""
            la_item = counters_ref[_LA_ITEM]

            @pl.when(la_item < num_items)
            def _():
                la_block = counters_ref[_LA_BLOCK]
                seq, la_pos0, k_first, key_end, num_blocks, num_far = item_kv(la_item)
                k0 = k_first + la_block * block_kv
                slot = counters_ref[_KV_FETCH]
                if band:
                    first = la_pos0 - (g.window - 1)
                    start_band_kv(seq, first, slot, g.band_pages)
                    counters_ref[_KV_ROWS + slot] = g.band_pages * ps
                elif gbands:
                    # Far blocks of block_kv keys, ending at the band block's
                    # first key, then the band block.
                    is_band = la_block >= num_far
                    band_first = la_pos0 - (g.rel_extent - 1)
                    first = jnp.where(
                        is_band,
                        band_first,
                        band_first - (num_far - la_block) * block_kv,
                    )
                    pl.when(is_band)(
                        functools.partial(start_band_kv, seq, first, slot, g.band_pages)
                    )
                    pl.when(jnp.logical_not(is_band))(
                        functools.partial(start_band_kv, seq, first, slot, g.far_pages)
                    )
                    counters_ref[_KV_ROWS + slot] = (
                        jnp.where(is_band, g.band_pages, g.far_pages) * ps
                    )
                else:
                    start_kv(seq, k0, key_end, slot, block_kv)
                    counters_ref[_KV_ROWS + slot] = kv_pages(k0, key_end, block_kv) * ps
                counters_ref[_KV_FETCH] = next_slot(slot, g.kv_slots)
                next_item = la_block + 1 >= num_blocks
                counters_ref[_LA_ITEM] = la_item + next_item.astype(jnp.int32)
                counters_ref[_LA_BLOCK] = jnp.where(next_item, 0, la_block + 1)

        def write_out(token, n, outs):
            """The first ``n`` rows of a q block's outputs (``[block_q, D]`` per
            query head) to tokens ``token ..``."""
            if g.resident:
                put_rows(token, block_q, n, outs)
                return
            out_slot = counters_ref[_OUT_CNT]
            counters_ref[_OUT_CNT] = 1 - out_slot
            pending = counters_ref[_OUT_PEND + out_slot]
            pl.when(pending > 0)(functools.partial(wait_out, out_slot, pending))
            for h, out in enumerate(outs):
                out_buf[out_slot, :block_q, 0, h * D : (h + 1) * D] = out
            pltpu.make_async_copy(
                out_buf.at[out_slot, pl.ds(0, n)],
                out_hbm.at[pl.ds(token, n)],
                out_sems.at[out_slot],
            ).start()
            counters_ref[_OUT_PEND + out_slot] = n

        @pl.when(num_items > 0)
        def _():
            _, token, n, _ = item(0)
            for c in input_copies(token, n, counters_ref[_IN_CNT]):
                c.start()
            counters_ref[_LA_ITEM] = 0
            counters_ref[_LA_BLOCK] = 0
            for _ in range(g.kv_slots - 1):
                fetch_ahead()

            @pl.loop(0, num_items)
            def _(i):
                _, token, n, pos0 = item(i)
                in_slot = counters_ref[_IN_CNT]
                counters_ref[_IN_CNT] = 1 - in_slot
                for c in input_copies(token, n, in_slot):
                    c.wait()

                @pl.when(i + 1 < num_items)
                def _():
                    _, token1, n1, _ = item(i + 1)
                    for c in input_copies(token1, n1, 1 - in_slot):
                        c.start()

                if g.resident:
                    q_all = q_rows(token, block_q)
                else:
                    q_all = q_buf[in_slot, :block_q, 0, :]
                aux_all = aux_buf[in_slot, :block_q, 0, :]
                if band:
                    kv_slot = counters_ref[_KV_CNT]
                    counters_ref[_KV_CNT] = next_slot(kv_slot, g.kv_slots)
                    fetch_ahead()
                    wait_kv(kv_slot)

                    def emit(masked):
                        outs = attend_bands(
                            kv_slot, pos0, q_all, aux_all, block_q, masked
                        )
                        write_out(token, n, outs)

                    # Two programs, so the key mask stays off the common case.
                    first = pos0 - (g.window - 1)
                    pl.when(first >= 0)(functools.partial(emit, False))
                    pl.when(first < 0)(functools.partial(emit, True))
                    return
                sink_col = g.num_q_heads * R
                _, _, k_first, _, num_blocks, num_far = item_kv(i)
                qs, rels = [], []
                for kh, hs in enumerate(heads):
                    qs.append(
                        stack([q_all[:, h * D : (h + 1) * D] for h in hs]).astype(
                            g.compute_dtype
                        )
                    )
                    rels.append(
                        [
                            aux_all[:, h * R : (h + 1) * R].astype(g.bias_dtype)
                            for h in hs
                        ]
                    )
                    sinks = stack(
                        [aux_all[:, sink_col + h : sink_col + h + 1] for h in hs]
                    )
                    m_ref[kh, :rows] = jnp.broadcast_to(sinks, (rows, _LANES))
                    l_ref[kh, :rows] = jnp.ones((rows, _LANES), jnp.float32)
                    acc_ref[kh, :rows] = jnp.zeros((rows, D), jnp.float32)
                if not (g.mask_row and single_block):
                    row_pos = pos0 + stack(
                        [lax.broadcasted_iota(jnp.int32, (block_q, block_kv), 0)]
                        * group
                    )

                def kv_step(b, near):
                    kv_slot = counters_ref[_KV_CNT]
                    counters_ref[_KV_CNT] = next_slot(kv_slot, g.kv_slots)
                    k0 = k_first + b * block_kv
                    fetch_ahead()
                    wait_kv(kv_slot)
                    attend_keys(kv_slot, k0, block_kv, near)

                # Wide buckets' prefill blocks attend head by head: every
                # query head's scores first, then each head's softmax and PV,
                # so the MXU computes the next heads' scores while the VPU and
                # XLU work on one head's (one chain over all of a KV head's
                # query heads leaves every unit idle most of the block).
                # Decode-sized buckets keep one chain and their programs.
                by_head = (
                    block_q > 1 and block_q % 8 == 0 and g.num_tokens >= _WIDE_TOKENS
                )
                chain_heads = 1 if by_head else group

                def attend_keys(kv_slot, k0, width, near):
                    """Online-softmax update with the slot's first ``width``
                    keys, from ``k0``."""
                    window = rel_bias_window(pos0, k0, block_q, width) if near else None
                    if not (near and g.mask_row):  # else masked in the bias
                        key_pos = k0 + lax.broadcasted_iota(jnp.int32, (rows, width), 1)
                    for kh in range(g.num_kv_heads):
                        k, v = load_kv(kv_slot, kh, width)
                        scores = []
                        for h0 in range(0, group, chain_heads):
                            rs = (
                                slice(h0 * block_q, (h0 + 1) * block_q)
                                if by_head
                                else slice(0, rows)
                            )
                            s = lax.dot_general(
                                qs[kh][rs],
                                k,
                                (((1,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32,
                            )
                            s = s * g.sm_scale
                            if near:
                                heads_rels = rels[kh][h0 : h0 + chain_heads]
                                s = s + rel_bias(heads_rels, window, block_q, width)
                            if not (near and g.mask_row):
                                dist = row_pos[rs, :width] - key_pos[rs]
                                mask = (dist >= 0) if near else None
                                if g.window is not None:
                                    in_window = dist < g.window
                                    mask = (
                                        in_window if mask is None else mask & in_window
                                    )
                                if mask is not None:
                                    s = jnp.where(mask, s, _NEG)
                            scores.append((rs, s))
                        for rs, s in scores:
                            m_prev = m_ref[kh, rs]
                            m_cur = jnp.maximum(
                                m_prev, jnp.max(s, axis=1, keepdims=True)
                            )
                            p = jnp.exp(s - m_cur[:, :1])
                            alpha = jnp.exp(m_prev - m_cur)
                            l_ref[kh, rs] = alpha * l_ref[kh, rs] + jnp.sum(
                                p, axis=1, keepdims=True
                            )
                            m_ref[kh, rs] = m_cur
                            pv = jnp.dot(
                                p.astype(g.compute_dtype),
                                v,
                                preferred_element_type=jnp.float32,
                            )
                            acc_ref[kh, rs] = alpha[:, :1] * acc_ref[kh, rs] + pv

                def far_step(b, carry):
                    kv_step(b, near=False)
                    return carry

                def near_step(b, carry):
                    kv_step(b, near=True)
                    return carry

                if gbands:
                    band_first = pos0 - (g.rel_extent - 1)

                    def global_step(b, carry):
                        kv_slot = counters_ref[_KV_CNT]
                        counters_ref[_KV_CNT] = next_slot(kv_slot, g.kv_slots)
                        fetch_ahead()
                        wait_kv(kv_slot)
                        first = band_first - (num_far - b) * block_kv
                        pl.when(first >= 0)(
                            functools.partial(global_far, kv_slot, first, False)
                        )
                        pl.when(first < 0)(
                            functools.partial(global_far, kv_slot, first, True)
                        )
                        return carry

                    def global_far(kv_slot, first, masked):
                        """Online-softmax update with a far block (no bias, no
                        causal mask), landed from key ``first``."""
                        for kh in range(g.num_kv_heads):
                            k, v = load_kv(
                                kv_slot,
                                kh,
                                block_kv,
                                first_row=ps,
                                realign=jnp.bitwise_and(first, pk - 1),
                            )
                            scores = []
                            for h0 in range(group):
                                rs = slice(h0 * block_q, (h0 + 1) * block_q)
                                s = lax.dot_general(
                                    qs[kh][rs],
                                    k,
                                    (((1,), (1,)), ((), ())),
                                    preferred_element_type=jnp.float32,
                                )
                                s = s * g.sm_scale
                                if masked:
                                    col = lax.broadcasted_iota(
                                        jnp.int32, (block_q, block_kv), 1
                                    )
                                    s = jnp.where(col >= -first, s, _NEG)
                                scores.append((rs, s))
                            for rs, s in scores:
                                update(kh, rs, s, v)

                    def update(kh, rs, s, v):
                        m_prev = m_ref[kh, rs]
                        m_cur = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
                        p = jnp.exp(s - m_cur[:, :1])
                        alpha = jnp.exp(m_prev - m_cur)
                        l_ref[kh, rs] = alpha * l_ref[kh, rs] + jnp.sum(
                            p, axis=1, keepdims=True
                        )
                        m_ref[kh, rs] = m_cur
                        pv = jnp.dot(
                            p.astype(g.compute_dtype),
                            v,
                            preferred_element_type=jnp.float32,
                        )
                        acc_ref[kh, rs] = alpha[:, :1] * acc_ref[kh, rs] + pv

                    lax.fori_loop(0, num_far, global_step, 0)
                    kv_slot = counters_ref[_KV_CNT]
                    counters_ref[_KV_CNT] = next_slot(kv_slot, g.kv_slots)
                    fetch_ahead()
                    wait_kv(kv_slot)

                    def emit(masked):
                        attend_global_bands(
                            kv_slot, band_first, qs, rels, block_q, masked
                        )
                        outs = []
                        for kh, hs in enumerate(heads):
                            out = acc_ref[kh, :rows] / l_ref[kh, :rows, :1]
                            outs += [
                                out[j * block_q : (j + 1) * block_q]
                                for j in range(len(hs))
                            ]
                        write_out(token, n, outs)

                    # Two programs, so the key mask stays off the common case.
                    pl.when(band_first >= 0)(functools.partial(emit, False))
                    pl.when(band_first < 0)(functools.partial(emit, True))
                    return

                if single_block:
                    kv_step(0, near=True)
                else:
                    lax.fori_loop(0, num_far, far_step, 0)
                    lax.fori_loop(num_far, num_blocks, near_step, 0)

                outs = []
                for kh, hs in enumerate(heads):
                    out = acc_ref[kh, :rows] / l_ref[kh, :rows, :1]
                    outs += [
                        out[j * block_q : (j + 1) * block_q] for j in range(len(hs))
                    ]
                write_out(token, n, outs)

    def write_decode(seq, pos, words):
        """Writes a decode's group (``[kv_rows, D]`` u32) to its page from a
        write_buf slot, the one whose write ``_WRITE_SLOTS`` decodes ago
        finished long since (wait_decode_writes waits for the last ones)."""
        n = counters_ref[dec_writes]
        slot = jnp.bitwise_and(n, _WRITE_SLOTS - 1)
        copy = functools.partial(
            pltpu.make_async_copy,
            write_buf.at[pl.ds(slot, 1)],
            cache_hbm.at[
                phys_page(seq, _div(pos, ps)), pl.ds(_div(lax.rem(pos, ps), pk), 1)
            ],
            write_sems.at[slot],
        )

        @pl.when(n >= _WRITE_SLOTS)
        def _():
            pltpu.make_async_copy(
                write_buf.at[pl.ds(slot, 1)],
                write_buf.at[pl.ds(slot, 1)],
                write_sems.at[slot],
            ).wait()

        if interpret:
            write_buf[pl.ds(slot, 1)] = from_words(words)
        else:
            write_buf.bitcast(jnp.uint32)[slot, :, 0, :] = words
        copy().start()
        counters_ref[dec_writes] = n + 1

    def wait_decode_writes():
        def wait(slot):
            rows = write_buf.at[pl.ds(slot, 1)]
            pltpu.make_async_copy(rows, rows, write_sems.at[slot]).wait()

        n = counters_ref[dec_writes]
        for slot in range(_WRITE_SLOTS):
            pl.when(n > slot)(functools.partial(wait, slot))

    def run_decode_groups(num_items, block_kv, prime):
        """Single-block decodes, a group at a time with no branch between
        them, so their matmuls and softmaxes overlap; the page copies of the
        next ``decode_sets - 1`` groups are in flight meanwhile. The last
        group repeats its last item.

        A decode's pages land in its slot shifted so that its own key's
        group is the block's last: with the key ``a = pos % packing`` rows
        into it, row ``r`` holds distance ``block_kv - packing + a - r``, so
        the window lies in the slot's last ``group_keys`` rows and one matmul
        against a fixed ``rel_proj`` window, rolled by ``packing - 1 - a``
        lanes per decode, gives every decode's bias. The decode writes its
        group (``compose``) from the slot: the cache's earlier tokens of the
        group came with the page.

        With more than two large groups' worth of decodes, groups of
        ``decode_group_big`` come first while that many decodes remain, then
        groups of ``decode_group``: a larger group computes each decode
        faster, and the smaller ones keep the repeats of the last group few.
        With ``prime``, only issues the first ``decode_sets - 1`` groups'
        copies (before the K/V writes, which they need not wait for)."""
        small, big = g.decode_group, g.decode_group_big
        rows, stack = stacker(1)
        sink_col = g.num_q_heads * R
        keys = g.group_keys
        first_row = block_kv - keys

        def shift_of(pos0):
            """Row of the decode's first page: its key's group lands last."""
            return (
                block_kv - pk - (pos0 - first_key(pos0) - jnp.bitwise_and(pos0, pk - 1))
            )

        # Two large groups' fill and drain outweigh their gain below that.
        num_big = jnp.where(num_items > 2 * big, _div(num_items, big), 0)
        num_groups = num_big + _cdiv(num_items - num_big * big, small)

        def group_items(j, size):
            first = j * big if size == big else num_big * big + (j - num_big) * small
            return [jnp.minimum(first + p, num_items - 1) for p in range(size)]

        def sized(fn, j, gslot):
            """``fn(j, gslot, size)`` with group ``j``'s size."""
            if big == small:
                return fn(j, gslot, small)
            pl.when(j < num_big)(functools.partial(fn, j, gslot, big))
            pl.when(j >= num_big)(functools.partial(fn, j, gslot, small))

        def row_copies(j, gslot, size):
            copies = []
            for p, i in enumerate(group_items(j, size)):
                token = decode_item(i)[1]
                rows = [] if g.resident else [(q_hbm, q_buf)]
                rows += [(aux_hbm, aux_buf), (None, as_new(kv_row_buf))]
                for c, (src, dst) in enumerate(rows):
                    copies.append(
                        pltpu.make_async_copy(
                            kv_new_row(token)
                            if src is None
                            else src.at[pl.ds(token, 1)],
                            dst.at[gslot, pl.ds(p, 1)],
                            in_sems.at[gslot, c],
                        )
                    )
            return copies

        def start_group(j, gslot, size):
            for c in row_copies(j, gslot, size):
                c.start()
            # Every page of the block, unbranched. A page that starts past
            # the decode's key (short contexts) lands on the spare page past
            # the block, which nothing reads.
            num_pages = block_kv // ps
            # A decode's first page is at most pps - cdiv(window, ps): the
            # pages before that many past it are in the sequence's row of
            # the block table.
            in_row = min(cdiv(g.window, ps), pps)
            for p, i in enumerate(group_items(j, size)):
                seq, _, _, pos0 = decode_item(i)
                shift = shift_of(pos0)
                table = seq * pps + _div(first_key(pos0), ps)
                for page in range(num_pages):
                    # Only a page after the first can land past the block (a
                    # short context).
                    index = table + page
                    if page >= in_row:
                        index = jnp.minimum(index, (seq + 1) * pps - 1)
                    row = shift + page * ps
                    if page:
                        row = jnp.minimum(row, block_kv)
                    pltpu.make_async_copy(
                        cache_hbm.at[view_page(block_tables_ref[index])],
                        dec_buf.at[gslot * big + p, pl.ds(_div(row, pk), pg)],
                        dec_sems.at[gslot * big + p],
                    ).start()

        def write_group(gslot, p, slot, i):
            """This step's K/V into the decode's group (the slot's last), and
            the group to its page."""
            seq, _, _, pos0 = decode_item(i)
            last = block_kv // pk - 1
            words = compose(
                get_group(dec_buf, dec_words, slot, last),
                new_words(gslot, p, pos0),
                jnp.bitwise_and(pos0, pk - 1),
                bits,
            )
            set_group(dec_buf, dec_words, slot, last, words)
            write_decode(seq, pos0, words)

        def wait_group(j, gslot, size):
            for c in row_copies(j, gslot, size):
                c.wait()
            for p in range(size):
                rows = dec_buf.at[gslot * big + p, pl.ds(0, block_kv // pk)]
                pltpu.make_async_copy(rows, rows, dec_sems.at[gslot * big + p]).wait()

        def attend_group(items, gslot):
            """Output rows ``[rows, D]`` per item and KV head. Stage-major
            over the group's items (all biases, then all scores, softmaxes and
            PVs): the MXU then runs one item's matmul while another item's
            softmax is in flight, instead of waiting on each in turn."""
            work = []
            for p, i in enumerate(items):
                _, token, _, pos0 = decode_item(i)
                if g.resident:
                    q_row = q_rows(token, 1, first=p * 2 * _Q_TILE)
                else:
                    q_row = q_buf[gslot, pl.ds(p, 1), 0, :]
                aux_row = aux_buf[gslot, pl.ds(p, 1), 0, :]
                for kh, hs in enumerate(heads):
                    work.append(
                        dict(
                            p=p,
                            kh=kh,
                            shift=shift_of(pos0),
                            a=jnp.bitwise_and(pos0, pk - 1),
                            q=stack([q_row[:, h * D : (h + 1) * D] for h in hs]),
                            rels=[
                                aux_row[:, h * R : (h + 1) * R].astype(g.bias_dtype)
                                for h in hs
                            ],
                            # Lane-replicated from the start, so that the max
                            # and the denominator need no lane broadcast on
                            # the softmax's critical path.
                            sink=jnp.broadcast_to(
                                stack(
                                    [
                                        aux_row[:, sink_col + h : sink_col + h + 1]
                                        for h in hs
                                    ]
                                ),
                                (rows, _LANES),
                            ),
                        )
                    )
            # Column c of the window is distance keys - 1 - c: a decode whose
            # key is a rows into its group reads column c + packing - 1 - a.
            lanes = align_to(keys, _LANES)
            window = proj_ref[:R, pl.ds(g.anchor - (keys - 1), lanes)]
            precision = lax.Precision.HIGHEST if g.bias_dtype == jnp.float32 else None
            bias = jnp.dot(
                jnp.concatenate([stack(w["rels"]) for w in work], axis=0),
                window,
                precision=precision,
                preferred_element_type=jnp.float32,
            )
            for n, w in enumerate(work):
                lag = pk - 1 - w["a"]
                w["bias"] = pltpu.roll(
                    bias[n * rows : (n + 1) * rows], lax.rem(lanes - lag, lanes), 1
                )[:, :keys]
                k, w["v"] = load_kv(
                    gslot * big + w["p"], w["kh"], keys, first_row, decode=True
                )
                w["s"] = lax.dot_general(
                    w["q"].astype(g.compute_dtype),
                    k,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            row = first_row + lax.broadcasted_iota(jnp.int32, (rows, keys), 1)
            for w in work:
                # The window ends at the decode's key; rows before the shift
                # hold no key of this decode.
                last = block_kv - pk + w["a"]
                mask = (row <= last) & (
                    row >= jnp.maximum(w["shift"], last - g.window + 1)
                )
                s = jnp.where(mask, w["s"] * g.sm_scale + w["bias"], _NEG)
                m = jnp.maximum(w["sink"], jnp.max(s, axis=1, keepdims=True))
                w["prob"] = jnp.exp(s - m[:, :1])
                w["denom"] = jnp.exp(w["sink"] - m) + jnp.sum(
                    w["prob"], axis=1, keepdims=True
                )
            outs = [[None] * len(heads) for _ in items]
            for w in work:
                pv = jnp.dot(
                    w["prob"].astype(g.compute_dtype),
                    w["v"],
                    preferred_element_type=jnp.float32,
                )
                outs[w["p"]][w["kh"]] = pv / w["denom"][:, :1]
            return outs

        def run_group(j, gslot, size):
            oslot = j & 1
            items = group_items(j, size)
            wait_group(j, gslot, size)
            # A window's first page lands at most keys - window rows past
            # first_row; only a short context's lands later.
            near = first_row + keys - g.window
            for p, i in enumerate(items):
                shift = shift_of(decode_item(i)[3])
                pl.when((shift > first_row) & (shift <= near))(
                    functools.partial(
                        zero_rows_before, gslot * big + p, shift, first_row, near
                    )
                )
                pl.when(shift > near)(
                    functools.partial(
                        zero_rows_before, gslot * big + p, shift, first_row, block_kv
                    )
                )
            for p, i in enumerate(items):
                write_group(gslot, p, gslot * big + p, i)
            if g.resident:
                for p, outs in enumerate(attend_group(items, gslot)):
                    rows_p = [
                        o[jj : jj + 1]
                        for o, hs in zip(outs, heads)
                        for jj in range(len(hs))
                    ]
                    put_rows(
                        decode_item(items[p])[1], 1, 1, rows_p, first=p * 2 * _Q_TILE
                    )
                return
            pending = counters_ref[_OUT_PEND + oslot]
            pl.when(pending > 0)(functools.partial(wait_out, oslot, pending))
            for p, outs in enumerate(attend_group(items, gslot)):
                for kh, hs in enumerate(heads):
                    for jj, h in enumerate(hs):
                        out_buf[oslot, pl.ds(p, 1), 0, h * D : (h + 1) * D] = outs[kh][
                            jj : jj + 1
                        ]
            for p, i in enumerate(items):
                pltpu.make_async_copy(
                    out_buf.at[oslot, pl.ds(p, 1)],
                    out_hbm.at[pl.ds(decode_item(i)[1], 1)],
                    out_sems.at[oslot],
                ).start()
            counters_ref[_OUT_PEND + oslot] = size

        sets = g.decode_sets
        if prime:
            for k in range(sets - 1):
                pl.when(k < num_groups)(functools.partial(sized, start_group, k, k))
            return

        @pl.when(num_items > 0)
        def _():
            @pl.loop(0, num_groups)
            def _(j):
                # Group j + sets - 1 issues before group j is waited for, so
                # the copies of sets - 1 groups are in flight behind compute.
                ahead = j + sets - 1

                @pl.when(ahead < num_groups)
                def _():
                    sized(start_group, ahead, lax.rem(ahead, sets))

                sized(run_group, j, lax.rem(j, sets))

            # The prefill phase starts from clean output slots.
            for slot in range(0 if g.resident else 2):
                pending = counters_ref[_OUT_PEND + slot]
                pl.when(pending > 0)(functools.partial(wait_out, slot, pending))
                counters_ref[_OUT_PEND + slot] = 0

    def run_ring_decodes(num_items, block_kv, prime):
        """Global decodes whose block holds their whole sequence, one at a
        time: item ``i``'s q / aux / K|V rows and pages land in ring slot ``i %
        kv_slots``, issued ``kv_slots - 1`` items ahead, its pages shifted so
        that its key's group is the last of the smallest ``decode_width_step``
        multiple holding its context. With the key ``a = pos % packing`` rows
        into it, row ``r`` of width ``w`` holds distance ``w - packing + a -
        r``: the bias is a fixed ``rel_proj`` window on the last rows rolled by
        ``packing - 1 - a`` lanes, the new K/V a static group (``compose``,
        written to its page from the slot; no wait for the writes), and the
        softmax one pass from the sink. With ``prime``, only issues the first
        ``kv_slots - 1`` items' copies (before the K/V writes)."""
        slots, step = g.kv_slots, g.decode_width_step
        rows, stack = stacker(1)
        sink_col = g.num_q_heads * R
        run = min(g.dma_pages, block_kv // ps)
        bias_keys = g.ring_bias_keys

        def item_of(i):
            """``(request, token, key position, row of its first page)``."""
            r = lists_ref[0, i]
            pos0 = seq_lens_ref[r] - 1
            in_step = lax.rem(pos0, step)
            return (
                r,
                qsl_ref[r],
                pos0,
                step - pk - (in_step - jnp.bitwise_and(in_step, pk - 1)),
            )

        def start(i, slot):
            r, token, pos0, shift = item_of(i)
            for c in input_copies(token, 1, slot, new_row=True):
                c.start()
            # The pages holding the context: logical pages below pps (the
            # block holds the sequence), landing below its width plus a page.
            num = _cdiv(pos0 + 1, ps)
            counters_ref[_KV_ROWS + slot] = num * ps
            table = r * pps

            def copy(page):
                pltpu.make_async_copy(
                    cache_hbm.at[view_page(block_tables_ref[table + page])],
                    kv_buf.at[slot, pl.ds(_div(shift, pk) + page * pg, pg)],
                    kv_sems.at[slot],
                ).start()

            full_runs = _div(num, run)

            @pl.loop(0, full_runs)
            def _(k):
                for page in range(run):
                    copy(k * run + page)

            for page in range(run - 1):
                first = full_runs * run + page
                pl.when(first < num)(functools.partial(copy, first))

        def attend(slot, r, token, pos0, shift, width):
            """Output rows ``[rows, D]`` per KV head of the slot's decode over
            the slot's first ``width`` rows."""
            a = jnp.bitwise_and(pos0, pk - 1)
            last = width // pk - 1
            words = compose(
                get_group(kv_buf, kv_words, slot, last),
                new_words(slot, 0, pos0),
                a,
                bits,
            )
            set_group(kv_buf, kv_words, slot, last, words)
            write_decode(r, pos0, words)
            q_row = q_rows(token, 1) if g.resident else q_buf[slot, 0:1, 0, :]
            aux_row = aux_buf[slot, 0:1, 0, :]
            # Column c of window ``lag`` is distance bias_keys - 1 - c for the
            # key lag = packing - 1 - a rows before its group's end.
            nb = min(width, bias_keys)
            window = ring_windows[pk - 1 - a]
            precision = lax.Precision.HIGHEST if g.bias_dtype == jnp.float32 else None
            col = lax.broadcasted_iota(jnp.int32, (rows, width), 1)
            mask = (col >= shift) & (col <= width - pk + a)
            outs = []
            for kh, hs in enumerate(heads):
                q = stack([q_row[:, h * D : (h + 1) * D] for h in hs])
                rels = stack([aux_row[:, h * R : (h + 1) * R] for h in hs])
                sink = stack([aux_row[:, sink_col + h : sink_col + h + 1] for h in hs])
                k, v = load_kv(slot, kh, width, first_valid=shift)
                s = lax.dot_general(
                    q.astype(g.compute_dtype),
                    k,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                s = s * g.sm_scale
                bias = jnp.dot(
                    rels.astype(g.bias_dtype),
                    window,
                    precision=precision,
                    preferred_element_type=jnp.float32,
                )
                tail = s[:, width - nb :] + bias[:, bias_keys - nb :]
                s = (
                    jnp.concatenate([s[:, : width - nb], tail], 1)
                    if nb < width
                    else tail
                )
                s = jnp.where(mask, s, _NEG)
                # The online-softmax update of run_phase from m = sink, l = 1,
                # acc = 0, step for step (the same rounding).
                m_prev = jnp.broadcast_to(sink, (rows, _LANES))
                m_cur = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
                prob = jnp.exp(s - m_cur[:, :1])
                alpha = jnp.exp(m_prev - m_cur)
                denom = alpha * jnp.ones((rows, _LANES), jnp.float32) + jnp.sum(
                    prob, axis=1, keepdims=True
                )
                pv = jnp.dot(
                    prob.astype(g.compute_dtype), v, preferred_element_type=jnp.float32
                )
                acc = alpha[:, :1] * jnp.zeros((rows, D), jnp.float32) + pv
                outs.append(acc / denom[:, :1])
            return outs

        if prime:
            for i in range(slots - 1):
                pl.when(i < num_items)(functools.partial(start, i, i))
            return

        # The bias windows of a key lag = 0 .. packing - 1 rows before its
        # group's end: lag shifts the columns, whose dynamic lane roll per
        # decode sat on each decode's serial chain.
        for lag in range(pk):
            ring_windows[lag] = proj_ref[
                :R, pl.ds(g.anchor - (bias_keys - 1) + lag, bias_keys)
            ]

        @pl.when(num_items > 0)
        def _():
            @pl.loop(0, num_items)
            def _(i):
                ahead = i + slots - 1

                @pl.when(ahead < num_items)
                def _():
                    start(ahead, lax.rem(ahead, slots))

                slot = lax.rem(i, slots)
                r, token, pos0, shift = item_of(i)
                for c in input_copies(token, 1, slot, new_row=True):
                    c.wait()
                wait_kv(slot)
                oslot = i & 1
                if not g.resident:
                    pl.when(i >= 2)(functools.partial(wait_out, oslot, 1))

                def emit(width):
                    outs = attend(slot, r, token, pos0, shift, width)
                    if g.resident:
                        rows_i = [
                            o[j : j + 1]
                            for o, hs in zip(outs, heads)
                            for j in range(len(hs))
                        ]
                        put_rows(token, 1, 1, rows_i)
                        return
                    for hs, out in zip(heads, outs):
                        for j, h in enumerate(hs):
                            out_buf[oslot, 0:1, 0, h * D : (h + 1) * D] = out[j : j + 1]

                lo = 0
                for width in g.decode_widths:
                    pl.when((pos0 >= lo) & (pos0 < width))(
                        functools.partial(emit, width)
                    )
                    lo = width
                if not g.resident:
                    pltpu.make_async_copy(
                        out_buf.at[oslot, pl.ds(0, 1)],
                        out_hbm.at[pl.ds(token, 1)],
                        out_sems.at[oslot],
                    ).start()

            if not g.resident:
                for slot in range(2):
                    pl.when(num_items > slot)(functools.partial(wait_out, slot, 1))

    def phase(num_items, item, block_q, block_kv):
        # A band block reads only rows its copies fill (or start_band_kv zeroed).
        if g.reads_past_copies(block_kv) and not (block_q > 1 and g.band_prefill):
            pl.when(num_items > 0)(functools.partial(zero_ring, block_kv))
        run_phase(num_items, item, block_q, block_kv)

    # Window and ring decodes take this step's K/V row from kv_new_hbm
    # (run_group, run_ring_decodes): their page copies need not wait for the
    # writes.
    if g.decode_groups:
        run_decode_groups(n_dec, g.block_kv_decode, prime=True)
    elif g.ring_decodes:
        run_ring_decodes(n_dec, g.block_kv_decode, prime=True)

    # --- K/V writes --------------------------------------------------------------
    # Decodes whose loop writes their group from its slot (write_group, attend).
    loop_decodes = g.decode_groups or g.ring_decodes

    def request_writes(r):
        """``(request, q start, query length, context, whether write_pages
        writes its tokens)``."""
        in_batch = r < num_seqs
        r = jnp.minimum(r, g.max_num_seqs - 1)
        q_start = qsl_ref[r]
        q_len = jnp.where(in_batch, jnp.maximum(qsl_ref[r + 1] - q_start, 0), 0)
        writes = q_len > (1 if loop_decodes else 0)
        return r, q_start, q_len, seq_lens_ref[r] - q_len, writes

    def per_request(r, carry):
        """Lists request ``r`` for write_pages and starts the read of the group
        its tokens start inside, branch free so that consecutive requests'
        scalar chains overlap."""
        n_writes, n_heads = carry
        r, _, _, context, writes = request_writes(r)
        writes_ref[n_writes] = r
        head = writes & (jnp.bitwise_and(context, pk - 1) != 0)

        @pl.when(head)
        def _():
            lp = _div(context, ps)
            pltpu.make_async_copy(
                cache_hbm.at[phys_page(r, lp), pl.ds(_div(context - lp * ps, pk), 1)],
                head_buf.at[pl.ds(r, 1)],
                head_sem,
            ).start()

        return n_writes + writes.astype(jnp.int32), n_heads + head.astype(jnp.int32)

    def per_requests(i, carry):
        for u in range(_PROLOGUE_UNROLL):
            carry = per_request(i * _PROLOGUE_UNROLL + u, carry)
        return carry

    n_writes, n_heads = lax.fori_loop(
        0, _cdiv(num_seqs, _PROLOGUE_UNROLL), per_requests, (jnp.int32(0),) * 2
    )

    def per_prefill(i, n_pre):
        """A prefill's q blocks in the prefill list."""
        r = prefills_ref[i]
        q_len = qsl_ref[r + 1] - qsl_ref[r]

        def add_q_block(qb, n):
            lists_ref[1, n] = r
            lists_ref[2, n] = qb
            return n + 1

        return lax.fori_loop(0, _cdiv(q_len, g.block_q), add_q_block, n_pre)

    counters_ref[_N_PRE] = lax.fori_loop(0, n_prefills, per_prefill, jnp.int32(0))

    span = g.write_pages * ps

    def write_request(i):
        """``(request, q start, context, end, its first pass's first position,
        passes)`` of write request ``i``."""
        r = writes_ref[i]
        q_start = qsl_ref[r]
        context = seq_lens_ref[r] - (qsl_ref[r + 1] - q_start)
        end = seq_lens_ref[r]
        first = _div(context, ps) * ps
        return r, q_start, context, end, first, _cdiv(end - first, span)

    def stage(i, k, slot):
        """The copy of write request ``i``'s pass ``k``'s kv_new_hbm rows to
        stage slot ``slot``."""
        _, q_start, context, end, first, _ = write_request(i)
        pos0 = first + k * span
        lo = jnp.maximum(context, pos0)
        n = jnp.minimum(end, pos0 + span) - lo
        return pltpu.make_async_copy(
            kv_new_hbm.at[pl.ds(q_start + lo - context, n)],
            as_new(stage_buf).at[slot, pl.ds(lo - pos0, n)],
            stage_sems.at[slot],
        )

    # The first pass's rows land while the decodes run.
    pl.when(n_writes > 0)(lambda: stage(0, 0, 0).start())

    def write_pages():
        """The listed requests' tokens into their groups, ``write_pages`` pages
        a pass from the page their tokens start in: the pass's kv_new_hbm
        rows staged in VMEM (the next pass's in flight, across requests), each
        group's words one OR of its tokens' rows shifted to their
        sub-elements, the group a request's tokens start inside composed with
        its earlier tokens (head_buf), then each page's groups to the cache."""
        n_groups = span // pk
        wait_rows(head_sem, n_heads)

        def assemble(slot, lo, hi, masked):
            """u32 ``[n_groups, D]`` per word row of a group: the group words
            of the staged rows (with ``masked``, of those at pass positions
            ``lo .. hi - 1`` only; the others hold whatever was staged)."""
            token = pk * lax.broadcasted_iota(jnp.int32, (n_groups, D), 0)
            if interpret:
                staged = to_words(stage_buf[slot])
            out = [None] * kvr
            for j in range(pk):
                taps = []
                for i in range(new_rows):
                    start = j * new_rows + i
                    stride = pk * new_rows
                    if interpret:
                        taps.append(staged[start::stride][:n_groups])
                    else:
                        taps.append(
                            stage_words[slot, pl.ds(start, n_groups, stride=stride)]
                        )
                if masked:
                    keep = (token + j >= lo) & (token + j < hi)
                    taps = [jnp.where(keep, w, 0) for w in taps]
                for row in range(kvr):
                    # Sub-element row % packing of the tap to sub-element j.
                    src, dst = (row % pk) * bits, j * bits
                    w = taps[row // pk]
                    w = w << (dst - src) if dst >= src else w >> (src - dst)
                    if j < pk - 1 or src:
                        w = w & jnp.uint32(((1 << bits) - 1) << dst)
                    out[row] = w if out[row] is None else out[row] | w
            return out

        @pl.loop(0, n_writes)
        def _(i):
            r, _, context, end, first, num_passes = write_request(i)

            @pl.loop(0, num_passes)
            def _(k):
                n_pass = counters_ref[passes_cnt]
                counters_ref[passes_cnt] = n_pass + 1
                slot = jnp.bitwise_and(n_pass, 1)
                pos0 = first + k * span

                @pl.when(k + 1 < num_passes)
                def _():
                    stage(i, k + 1, 1 - slot).start()

                @pl.when((k + 1 == num_passes) & (i + 1 < n_writes))
                def _():
                    stage(i + 1, 0, 1 - slot).start()

                stage(i, k, slot).wait()
                lo = jnp.maximum(context, pos0) - pos0
                hi = jnp.minimum(end, pos0 + span) - pos0
                # Only a pass the tokens start or end inside holds stale rows.
                rows = lax.cond(
                    (lo > 0) | (hi < span),
                    lambda: assemble(slot, lo, hi, True),
                    lambda: assemble(slot, lo, hi, False),
                )
                pending = counters_ref[grp_pend + slot]
                pl.when(pending > 0)(
                    functools.partial(wait_rows, group_sems.at[slot], pending)
                )
                if interpret:
                    words = jnp.stack(rows, axis=1).reshape(-1, D)
                    group_buf[slot] = from_words(words)
                else:
                    for row, words in enumerate(rows):
                        group_words[slot, pl.ds(row, n_groups, stride=kvr)] = words

                @pl.when((k == 0) & (jnp.bitwise_and(context, pk - 1) != 0))
                def _():
                    gi = _div(lo, pk)
                    if interpret:
                        old = to_words(head_buf[pl.ds(r, 1)])
                    else:
                        old = head_buf.bitcast(jnp.uint32)[r, :, 0, :]
                    cur = get_group(group_buf, group_words, slot, gi)
                    words = compose(old, cur, jnp.bitwise_and(context, pk - 1), bits)
                    set_group(group_buf, group_words, slot, gi, words)

                def write_page(page, g0, n):
                    pltpu.make_async_copy(
                        group_buf.at[slot, pl.ds(g0, n)],
                        cache_hbm.at[
                            phys_page(r, _div(pos0, ps) + page),
                            pl.ds(g0 - page * pg, n),
                        ],
                        group_sems.at[slot],
                    ).start()

                written = jnp.int32(0)
                for page in range(g.write_pages):
                    page_lo = jnp.maximum(lo, page * ps)
                    page_hi = jnp.minimum(hi, (page + 1) * ps)
                    g0 = _div(page_lo, pk)
                    n = jnp.where(page_hi > page_lo, _cdiv(page_hi, pk) - g0, 0)
                    pl.when(n > 0)(functools.partial(write_page, page, g0, n))
                    written += n
                counters_ref[grp_pend + slot] = written

        for slot in range(2):
            pending = counters_ref[grp_pend + slot]
            pl.when(pending > 0)(
                functools.partial(wait_rows, group_sems.at[slot], pending)
            )

    # Padded tokens return zeros.
    num_pad = T - total
    chunk = out_buf.shape[1]

    def zero_res_chunk(i, first):
        """Zeros _O_CHUNK output rows from ``first``, ending at T (before the
        attention phases, which rewrite the real tokens among them)."""
        end = align_to(T, _Q_TILE)  # o_res has rows past T to round up to
        start = pl.multiple_of(
            jnp.minimum(first + i * _O_CHUNK, end - _O_CHUNK), _Q_TILE
        )
        o_res[pl.ds(start, _O_CHUNK), :] = jnp.zeros(
            (_O_CHUNK, o_res.shape[1]), o_res.dtype
        )
        return first

    def zero_chunk(i, carry):
        size = jnp.minimum(chunk, num_pad - i * chunk)
        pltpu.make_async_copy(
            out_buf.at[0, pl.ds(0, size)],
            out_hbm.at[pl.ds(total + i * chunk, size)],
            out_sems.at[0],
        ).start()
        return carry

    if g.resident:
        first = _div(total, _Q_TILE) * _Q_TILE
        lax.fori_loop(0, _cdiv(T - first, _O_CHUNK), zero_res_chunk, first)
    else:
        lax.fori_loop(0, cdiv(num_pad, chunk), zero_chunk, 0)

    def wait_writes():
        wait_decode_writes()
        write_pages()

    if not g.resident:

        @pl.when(num_pad > 0)
        def _():
            rows = out_hbm.at[pl.ds(0, num_pad)]
            pltpu.make_async_copy(rows, rows, out_sems.at[0]).wait()

    if g.resident:
        q_copy.wait()
    if g.decode_groups:
        run_decode_groups(n_dec, g.block_kv_decode, prime=False)
        wait_writes()
    elif g.ring_decodes:
        run_ring_decodes(n_dec, g.block_kv_decode, prime=False)
        wait_writes()
    else:  # multi-block decodes read this step's row from its page
        wait_writes()
        phase(counters_ref[_N_DEC], decode_item, 1, g.block_kv_decode)
    phase(counters_ref[_N_PRE], prefill_item, g.block_q, g.block_kv_prefill)

    if g.resident:
        out_copy = pltpu.make_async_copy(o_res.at[pl.ds(0, T)], out_hbm, q_sem)
        out_copy.start()
        out_copy.wait()
        return

    for slot in range(2):
        pending = counters_ref[_OUT_PEND + slot]
        pl.when(pending > 0)(functools.partial(wait_out, slot, pending))


def default_block_sizes(
    num_tokens: int,
    page_size: int,
    pages_per_seq: int,
    sliding_window: int | None,
    kv_token_bytes: int,
    rel_extent: int,
    group: int,
) -> tuple[int, int, int, int, int, int]:
    """``(block_q, block_kv_prefill, block_kv_decode, kv_slots, decode_group,
    decode_width_step)`` from a tpu7x sweep of the Inkling-2-Small TP16 shard.
    Each KV block has a fixed cost, so blocks are large: a local layer's block
    covers its whole window (a decode row's keys; a q block's), a
    global decode reads its context in one block and computes the smallest
    multiple of ``decode_width_step`` keys that holds it. Both prefetch two
    KV blocks ahead; local layers run decodes four at a time (eight at a time
    first in decode buckets: ``decode_group_big``), global ones one at a time
    (a larger block computes faster alone)."""
    if sliding_window is None:
        block_q, block_kv_prefill, kv_slots = 512, align_to(1024, page_size), 3
        decode_group = 1  # unused: global decodes run one at a time
        ring_keys = _GLOBAL_RING_BYTES // (kv_slots * kv_token_bytes)
        block_kv_decode = min(
            align_to(8192, page_size),
            pages_per_seq * page_size,
            max(page_size, ring_keys // page_size * page_size),
        )
        decode_width_step = align_to(1024, page_size)
    else:
        # 512-query blocks where prefill blocks attend in bands
        # (_Geometry.band_prefill), whose cost per block, not per band, a
        # larger block spreads over more bands, while q and the output stay
        # resident (rel_sink_paged_attention); 384 elsewhere.
        bands = (
            _bands(num_tokens, sliding_window, rel_extent)
            and group * 512 <= _RESIDENT_ROWS
        )
        block_q, kv_slots = (512 if bands else 384), 3
        block_kv_prefill = align_to(sliding_window + block_q - 2, page_size) + page_size
        block_kv_decode = align_to(sliding_window - 1, page_size) + page_size
        group_bytes = _DECODE_SETS * block_kv_decode * kv_token_bytes
        decode_group = max(1, min(4, _DECODE_BUFFER_BYTES // group_bytes))
        decode_width_step = block_kv_decode  # unused: local decodes run in groups
    block_q = min(block_q, align_to(num_tokens, 8))
    return (
        block_q,
        block_kv_prefill,
        block_kv_decode,
        kv_slots,
        decode_group,
        decode_width_step,
    )


def rel_sink_paged_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rel_states: jax.Array,
    rel_proj: jax.Array,
    sink: jax.Array | None,
    kv_cache: jax.Array,
    block_tables: jax.Array,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    *,
    sm_scale: float,
    sliding_window: int | None,
    block_q: int | None = None,
    block_kv_prefill: int | None = None,
    block_kv_decode: int | None = None,
    kv_slots: int | None = None,
    decode_group: int | None = None,
    decode_group_big: int | None = None,
    decode_sets: int = _DECODE_SETS,
    decode_width_step: int | None = None,
    dma_pages: int = 8,
    rel_proj_reversed: bool = False,
    interpret: bool | pltpu.InterpretParams = False,
) -> tuple[jax.Array, jax.Array]:
    """Returns ``(out [T, Hq, D] in q.dtype, updated kv_cache)``; arguments as
    ``ops.attention.rel_sink_paged_attention``. With ``rel_proj_reversed``,
    ``rel_proj`` holds its columns in reverse order (column ``j`` for distance
    ``rel_extent - 1 - j``), as the model stores it.

    bf16 ``rel_states`` (as the model passes them) run the bias matmul in one
    bf16 pass with an fp32 accumulator; fp32 ones at HIGHEST precision. With
    ``sink`` None, ``rel_states`` is the operand the kernel reads, fp32
    ``[T, 1, Hq * (R + 1)]`` rows ``rel | sink`` (the decode kernel's,
    ``kernels/q_rel_sink.py``), whose bias runs as for rel in ``rel_proj``'s
    dtype (the model's). The cache holds its tokens as ``cache_view`` lays
    them out.
    """
    num_tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    num_pages, page_size, _, kv_packing, padded_dim = kv_cache.shape
    kv_rows = 2 * num_kv_heads
    max_num_seqs = seq_lens.shape[0]
    rank, rel_extent = rel_proj.shape
    if num_q_heads % num_kv_heads or k.shape != v.shape:
        raise ValueError(f"Bad GQA shapes q={q.shape} k={k.shape} v={v.shape}.")
    if kv_cache.dtype not in (k.dtype, jnp.float8_e4m3fn) or k.dtype != v.dtype:
        raise NotImplementedError(
            f"K/V dtype {k.dtype} / {v.dtype} with a {kv_cache.dtype} KV cache."
        )
    if head_dim != padded_dim or head_dim % _LANES:
        raise NotImplementedError(f"head_dim {head_dim} is not a multiple of 128.")
    if (
        page_size % _LANES
        or kv_packing < 2
        or kv_packing != get_dtype_packing(kv_cache.dtype)
    ):
        raise NotImplementedError(
            f"Page size {page_size} (a multiple of 128 is needed) or packing "
            f"{kv_packing} of a {kv_cache.dtype} cache."
        )
    if sliding_window is not None and sliding_window < 1:
        raise ValueError(f"sliding_window must be positive, got {sliding_window}.")
    if sink is None and rel_states.shape != (num_tokens, 1, num_q_heads * (rank + 1)):
        raise ValueError(f"Bad rel | sink rows {rel_states.shape}.")
    pages_per_seq = block_tables.shape[0] // max_num_seqs
    view = cache_view(kv_cache, num_kv_heads)
    kv_token_bytes = kv_rows * padded_dim * kv_cache.dtype.itemsize
    defaults = default_block_sizes(
        num_tokens,
        page_size,
        pages_per_seq,
        sliding_window,
        kv_token_bytes,
        rel_extent,
        num_q_heads // num_kv_heads,
    )
    block_q = defaults[0] if block_q is None else block_q
    block_kv_prefill = defaults[1] if block_kv_prefill is None else block_kv_prefill
    block_kv_decode = defaults[2] if block_kv_decode is None else block_kv_decode
    kv_slots = defaults[3] if kv_slots is None else kv_slots
    decode_group = defaults[4] if decode_group is None else decode_group
    if decode_group_big is None and sliding_window is None:
        decode_group_big = decode_group  # unused: no decode groups
    if decode_group_big is None:
        # Twice the group where the window decodes' buffers have room, in
        # decode-sized buckets that can hold more than two such groups
        # (run_decode_groups); a wide bucket's decodes ran no faster so.
        fits = _DECODE_BUFFER_BYTES // (decode_sets * block_kv_decode * kv_token_bytes)
        big = 2 * decode_group
        decode_group_big = (
            big if big <= fits and 2 * big < num_tokens < _WIDE_TOKENS else decode_group
        )
    if decode_width_step is None:
        decode_width_step = defaults[5]
        if block_kv_decode % decode_width_step:
            decode_width_step = block_kv_decode
    for size in (block_kv_prefill, block_kv_decode):
        if size % page_size:
            raise ValueError(f"KV block {size} is not a whole number of pages.")
    if (
        kv_slots < 2
        or not 1 <= decode_group <= decode_group_big
        or decode_sets < 2
        or dma_pages < 1
    ):
        raise ValueError(
            f"Bad kv_slots {kv_slots}, decode_group {decode_group} / "
            f"{decode_group_big}, decode_sets "
            f"{decode_sets} or dma_pages {dma_pages}."
        )
    if decode_width_step % page_size or block_kv_decode % decode_width_step:
        raise ValueError(
            f"decode_width_step {decode_width_step} is not whole pages dividing the "
            f"decode block {block_kv_decode}."
        )

    geo = _Geometry(
        num_tokens=num_tokens,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rank=rank,
        rel_extent=rel_extent,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        num_pages=num_pages,
        max_num_seqs=max_num_seqs,
        kv_rows=kv_rows,
        kv_packing=kv_packing,
        page_stride=view.shape[0] // num_pages,
        write_pages=max(1, _WRITE_TOKENS // page_size)
        if num_tokens >= _WIDE_TOKENS
        else 1,
        window=sliding_window,
        block_q=block_q,
        block_kv_prefill=block_kv_prefill,
        block_kv_decode=block_kv_decode,
        kv_slots=kv_slots,
        decode_group=decode_group,
        decode_group_big=decode_group_big,
        decode_sets=decode_sets,
        decode_width_step=decode_width_step,
        dma_pages=dma_pages,
        sm_scale=sm_scale,
        compute_dtype=k.dtype,
        kv_dtype=jnp.float8_e4m3fn if kv_cache.dtype == jnp.float8_e4m3fn else k.dtype,
        # Rows without a sink hold the model's rel, cast to its dtype.
        bias_dtype=(
            jnp.bfloat16
            if (rel_proj.dtype if sink is None else rel_states.dtype) == jnp.bfloat16
            else jnp.float32
        ),
        resident=False,
    )
    f32 = jnp.float32
    new_shape = (cdiv(kv_rows, kv_packing), kv_packing, head_dim)

    def scratch_shapes(geo):
        rows_max = align_to(geo.group * block_q, 8)
        rows_buf = max(block_q, decode_group_big)
        # Resident calls read q from q_res and write the output to o_res.
        q_rows_slots = 1 if geo.resident else rows_buf
        # q_rows staging: a prefill block, or 2 tiles per decode of a group.
        q_rows_rows = max(block_q, 2 * _Q_TILE * decode_group_big) + _Q_TILE
        ring_rows, dec_slots, dec_rows, in_slots = block_kv_prefill, 1, page_size, 2
        if geo.band_prefill or geo.global_bands:
            ring_rows = geo.band_ring_rows
        if geo.decode_groups:
            # A page past the block: where short contexts' unused pages land.
            dec_slots = decode_sets * decode_group_big
            dec_rows = block_kv_decode + page_size
            in_slots = max(in_slots, decode_sets)
        else:
            # A page past the decode block: where ring decodes' last pages end.
            ring_rows = max(ring_rows, block_kv_decode + page_size)
            if geo.ring_decodes:
                in_slots = max(in_slots, kv_slots)
        group_shape = view.shape[2:]
        return [
            pltpu.VMEM((kv_slots, ring_rows // kv_packing, *group_shape), view.dtype),
            pltpu.VMEM((dec_slots, dec_rows // kv_packing, *group_shape), view.dtype),
            pltpu.VMEM((in_slots, q_rows_slots, 1, num_q_heads * head_dim), f32),
            pltpu.VMEM((in_slots, rows_buf, 1, num_q_heads * (rank + 1)), f32),
            pltpu.VMEM((2, q_rows_slots, 1, num_q_heads * head_dim), f32),
            pltpu.VMEM((in_slots, decode_group_big, *new_shape), view.dtype),
            pltpu.VMEM((num_kv_heads, rows_max, _LANES), f32),
            pltpu.VMEM((num_kv_heads, rows_max, _LANES), f32),
            pltpu.VMEM((num_kv_heads, rows_max, head_dim), f32),
            pltpu.SMEM((3, cdiv(num_tokens, block_q) + max_num_seqs), jnp.int32),
            pltpu.SMEM((max_num_seqs + 1,), jnp.int32),
            # The prologue's unrolled trips store one past the requests.
            pltpu.SMEM((max_num_seqs + 1,), jnp.int32),
            pltpu.SMEM((_KV_ROWS + kv_slots + 4,), jnp.int32),
            pltpu.SemaphoreType.DMA((kv_slots,)),
            pltpu.SemaphoreType.DMA((dec_slots,)),
            pltpu.SemaphoreType.DMA((in_slots, 3)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.VMEM((max_num_seqs, *group_shape), view.dtype),
            pltpu.SemaphoreType.DMA,
            pltpu.VMEM((2, geo.write_pages * page_size, *new_shape), view.dtype),
            pltpu.VMEM(
                (2, geo.write_pages * page_size // kv_packing, *group_shape), view.dtype
            ),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.VMEM(
                (kv_packing, rank, geo.ring_bias_keys if geo.ring_decodes else _LANES),
                geo.bias_dtype,
            ),
            pltpu.VMEM((_WRITE_SLOTS, *group_shape), view.dtype),
            pltpu.SemaphoreType.DMA((_WRITE_SLOTS,)),
            pltpu.VMEM(
                (num_tokens + block_q + 2 * _Q_TILE, num_q_heads * head_dim)
                if geo.resident
                else (_Q_TILE, _LANES),
                geo.compute_dtype,
            ),
            pltpu.VMEM(
                (num_q_heads, q_rows_rows, head_dim)
                if geo.resident
                else (1, 8, _LANES),
                f32,
            ),
            pltpu.VMEM(
                (num_tokens + block_q + 2 * _Q_TILE, num_q_heads * head_dim)
                if geo.resident
                else (_Q_TILE, _LANES),
                geo.compute_dtype,
            ),
            pltpu.VMEM(
                (num_q_heads, q_rows_rows + _Q_TILE, head_dim)
                if geo.resident
                else (1, 8, _LANES),
                f32,
            ),
            pltpu.SemaphoreType.DMA,
        ]

    def vmem_bytes(geo):
        return sum(
            math.prod(x.shape) * jnp.dtype(x.dtype).itemsize
            for x in scratch_shapes(geo)
            if not isinstance(x, pltpu.SemaphoreType) and x.memory_space == pltpu.VMEM
        )

    # q and the output resident in VMEM where the whole scratch stays within a
    # budget that left the compiler room in the tested geometries, and the
    # stacked score tiles are no taller than a TP16 global block's.
    resident = dataclasses.replace(geo, resident=True)
    if (
        num_tokens >= _WIDE_TOKENS
        # The compute-dtype output must round like the caller's cast of fp32.
        and q.dtype == k.dtype
        and geo.group * block_q <= _RESIDENT_ROWS
        and vmem_bytes(resident) <= _RESIDENT_VMEM_BYTES
    ):
        geo = resident
    vmem_limit = _VMEM_LIMIT_BYTES
    if num_tokens <= max_num_seqs:
        vmem_limit = min(vmem_limit, vmem_bytes(geo) + _DECODE_VMEM_MARGIN)
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=4,
        grid=(1,),
        in_specs=[hbm, hbm, hbm, pl.BlockSpec(memory_space=pltpu.VMEM), hbm],
        out_specs=[hbm, hbm],
        scratch_shapes=scratch_shapes(geo),
    )
    out, new_view = pl.pallas_call(
        functools.partial(_kernel, geo=geo, interpret=bool(interpret)),
        grid_spec=grid_spec,
        out_shape=[
            jax.ShapeDtypeStruct(
                (num_tokens, num_q_heads * head_dim), geo.compute_dtype
            )
            if geo.resident
            else jax.ShapeDtypeStruct((num_tokens, 1, num_q_heads * head_dim), f32),
            jax.ShapeDtypeStruct(view.shape, view.dtype),
        ],
        # Operand 8 (after the 4 scalar-prefetch ones) is the cache.
        input_output_aliases={8: 1},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit,
            # Logical page indices stay in their sequence's row of
            # block_tables (clipped, or bounded by the decode block), page
            # writes clip the page id (phys_page) and token ranges follow
            # query_start_loc; the checks cost ~12 scalar ops per page copy,
            # serial on the decode path. Window-decode copies past a short
            # context read the row's trailing block-table entries unclipped:
            # the runner zero-fills them or they hold once-valid page ids, and
            # those pages are only read, never written.
            disable_bounds_checks=True,
        ),
        interpret=interpret,
    )(
        seq_lens.astype(jnp.int32),
        query_start_loc.astype(jnp.int32),
        block_tables.astype(jnp.int32),
        request_distribution.astype(jnp.int32),
        q.reshape(num_tokens, -1).astype(geo.compute_dtype)
        if geo.resident
        else q.reshape(num_tokens, 1, -1).astype(f32),
        # The interpreter has no ref bitcast; same bytes.
        merge_kv(k.astype(kv_cache.dtype), v.astype(kv_cache.dtype))
        if interpret
        else packed_kv(k, v, kv_cache.dtype),
        rel_states
        if sink is None
        else jnp.concatenate(
            [rel_states.reshape(num_tokens, -1).astype(f32), sink.astype(f32)], axis=1
        )[:, None],
        _padded_reversed_proj(
            rel_proj if rel_proj_reversed else rel_proj[:, ::-1], geo
        ),
        view,
    )
    return out.reshape(q.shape).astype(q.dtype), new_view.reshape(kv_cache.shape)
