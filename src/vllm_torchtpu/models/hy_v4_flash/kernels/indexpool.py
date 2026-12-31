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
"""Hy4-Flash IndexPool on the TensorCore: pooled-key cache and group selection.

Semantics follow upstream vLLM's gated IndexPool. Two kernels run per DSA
layer and step:

1. `_pool_kernel` pools every group of 4 tokens that this step completes
   (gated softmax over the members, RMSNorm, RoPE, Hadamard, power-of-two FP8)
   into the paged pool cache. Members from earlier steps come from a per-page
   tail ring of 8 rows, row `x % 8` holding the key of position `x`, so no
   per-token key cache is kept. Each step leaves its last 8 positions in the
   rings: when a speculative window of up to 6 tokens is cut short, the next
   step starts inside it and still finds the members before its start.
2. `_select_kernel` scores every complete group before each token,
   `sum_h w_h * relu(q_h . k_g)`, keeps the best `budget` groups by a radix
   select on the scores (ties to the lower index, as `lax.top_k`), adds the
   token's own group, and packs the selection as one bit per group
   (`[T, 1, W]` int32, bit `b` of word `w` is group `32 * w + b`).

The pooling weights come as stacks of every DSA layer's copies, with the
layer's indices (`kernels/layer_stacks.py`).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.cost_estimate import estimate, nbytes
from vllm_torchtpu.kernels.layer_stacks import pick_row, row_block_bytes, row_spec
from vllm_torchtpu.kernels.pow2_div import floor_div as div
from vllm_torchtpu.kernels.pow2_div import floor_mod as mod
from vllm_torchtpu.models.hy_v4_flash.kernels import (
    indexpool_sc,
    scoped_vmem_limit,
    sparse_core_info,
)

DIM = 128
ROPE_START = 64
GROUP = 4
FP8_MAX = 448.0
TILE_GROUPS = 16  # pool rows per bf16 (16, 128) tile
TILE_TOKENS = TILE_GROUPS * GROUP
# Pool tiles that `update_pool` builds in one pass: their projections and
# quantization run as one matmul each, which on a v6e costs little more than a
# tile's.
TILES_PER_STEP = 8
TAIL_ROWS = 8  # f32 (8, 128) ring per page: row x % 8 holds position x
# The longest step after which the next one may start earlier than its end
# (a verify window of `1 + num_speculative_tokens` tokens). The next step
# reads back at most 3 positions before its start, and its start is at most
# 5 positions before this step's end, so the 8-row ring still holds them.
MAX_SHORTENED_STEP = 6
# With a 16-row ring: a start at most 13 positions before the end.
MAX_SHORTENED_STEP_16 = 14
DECODE_ROWS = 8
# An FP8 pool (int8 caches, `pool_groups`): a page's pooled keys as their
# e4m3 bytes, then one (32, 128) byte tile whose rows `g // 128` hold, in
# lane `g % 128`, the f32 exponent field of group `g`'s power-of-two scale
# minus 128. Each key is its e4m3 value times its scale, as the bf16 pool
# holds it, in 9/16 of the bytes. Its pool tiles are whole (32, 128) byte
# tiles, and its rings bf16 (the token keys are bf16).
SCALE_ROWS = 32
FP8_TILE_GROUPS = 32
FP8_TILES_PER_STEP = 4
_INT_MIN = np.int32(-(2**31))
_TWO_PI_HI = np.float32(6.28125)
_TWO_PI_LO = np.float32(2 * np.pi - 6.28125)
_INV_TWO_PI = np.float32(1 / (2 * np.pi))
_HIGHEST = lax.Precision.HIGHEST
# Per-request metadata rows (SMEM).
_Q_START, _P0, _KV, _TAIL_OLD, _TAIL_NEW, _TAIL_LOW = range(6)
# Per-tile metadata rows (SMEM); the last, its scale tile's (FP8 pools).
_T_REQ, _T_GROUP, _T_PAGE, _T_ROW, _T_FULL, _T_SCALE = range(6)


def ring_rows(verify_q_len: int | None) -> int:
    """Rows of each page's ring of f32 keys for verify windows of
    `verify_q_len` tokens (None: no speculative decoding): `TAIL_ROWS`, or
    16 for windows past `MAX_SHORTENED_STEP` tokens."""
    if verify_q_len is None or verify_q_len <= MAX_SHORTENED_STEP:
        return TAIL_ROWS
    if verify_q_len > MAX_SHORTENED_STEP_16:
        raise ValueError(
            f"IndexPool keeps keys for verify windows of up to "
            f"{MAX_SHORTENED_STEP_16} tokens, not {verify_q_len}"
        )
    return 2 * TAIL_ROWS


def window_rows(verify_q_len: int) -> int:
    """Rows a verify window of `verify_q_len` tokens takes in a selection
    block: 8, or 16 past 8 tokens."""
    return -(-verify_q_len // DECODE_ROWS) * DECODE_ROWS


def mask_words(num_groups: int) -> int:
    """Words per token for `num_groups` groups, padded to a lane multiple."""
    return -(-num_groups // (32 * 128)) * 128


def pool_groups(rows: int, itemsize: int) -> int:
    """Groups a pool page of `rows` rows of `itemsize`-byte entries holds:
    all its rows, or for an FP8 pool (1-byte entries) all but the scale
    tile's."""
    return rows - SCALE_ROWS if itemsize == 1 else rows


def pool_page_shape(groups: int, fp8: bool) -> tuple[int, int]:
    """A pool page's rows and lanes for `groups` groups."""
    return (groups + (SCALE_ROWS if fp8 else 0), DIM)


def _scale_bytes(scale: jax.Array) -> jax.Array:
    """int32 stored bytes of power-of-two f32 scales."""
    return ((pltpu.bitcast(scale, jnp.int32) >> 23) & 0xFF) - 128


def _byte_scales(stored: jax.Array) -> jax.Array:
    """f32 scales of int32 stored bytes (`_scale_bytes`)."""
    return pltpu.bitcast((stored + 128) << 23, jnp.float32)


def hadamard_signs() -> np.ndarray:
    """`[128, 128]` +-1 Hadamard rows, reordered to take the RoPE lanes in
    their interleaved order (lane `64 + 2i` is `r0[i]`, `65 + 2i` is
    `r1[i]`), so the kernel never de-interleaves."""
    index = np.arange(DIM)
    bits = np.bitwise_and(index[:, None], index[None, :])
    parity = np.vectorize(lambda v: bin(int(v)).count("1") & 1)(bits)
    signs = (1 - 2 * parity).astype(np.float32)
    source = index.copy()
    rope = index[ROPE_START:] - ROPE_START
    source[ROPE_START:] = np.where(
        rope % 2 == 0, ROPE_START + rope // 2, ROPE_START + 32 + rope // 2
    )
    return signs[source]


def rope_inv_freq(theta: float) -> np.ndarray:
    """`[1, 128]` inverse frequency of each lane's RoPE pair (0 below 64)."""
    lane = np.arange(DIM)
    pair = np.maximum(lane - ROPE_START, 0) // 2
    inv = np.float32(theta) ** (-(2 * pair).astype(np.float32) / np.float32(64))
    return np.where(lane >= ROPE_START, inv, 0).astype(np.float32)[None, :]


def _pow2_ceil(x: jax.Array) -> jax.Array:
    """`2 ** ceil(log2(x))` for positive normal f32, exactly."""
    bits = pltpu.bitcast(x, jnp.int32)
    exponent = (bits >> 23) + jnp.where((bits & 0x7FFFFF) != 0, 1, 0)
    return pltpu.bitcast(exponent << 23, jnp.float32)


def _rope_hadamard_quant(x, pos, inv_freq, signs):
    """RoPE lanes 64..127 (interleaved pairs), Hadamard, power-of-two FP8.

    Args:
        x: `[R, 128]` f32 holding bf16 values.
        pos: `[R, 1]` int32 RoPE positions.
        inv_freq: `[1, 128]` f32 (`rope_inv_freq`).
        signs: `[128, 128]` bf16 (`hadamard_signs`).

    Returns:
        The FP8 values as f32 `[R, 128]` and the scales `[R, 1]`.
    """
    lane = lax.broadcasted_iota(jnp.int32, x.shape, 1)
    odd = (lane & 1) == 1
    partner = jnp.where(odd, pltpu.roll(x, 1, 1), pltpu.roll(x, DIM - 1, 1))
    freq = pos.astype(jnp.float32) * inv_freq
    turns = jnp.round(freq * _INV_TWO_PI)
    angle = (freq - turns * _TWO_PI_HI) - turns * _TWO_PI_LO
    rotated = x * jnp.cos(angle) + jnp.where(odd, partner, -partner) * jnp.sin(angle)
    rotated = rotated.astype(jnp.bfloat16).astype(jnp.float32)
    v = jnp.where(lane < ROPE_START, x, rotated).astype(jnp.bfloat16)
    y = jnp.dot(v, signs, preferred_element_type=jnp.float32) * np.float32(DIM**-0.5)
    amax = jnp.max(jnp.abs(y), axis=1, keepdims=True)
    scale = _pow2_ceil(jnp.maximum(amax, 1e-4) / FP8_MAX)
    q = jnp.clip(y / scale, -FP8_MAX, FP8_MAX)
    return q.astype(jnp.float8_e4m3fn).astype(jnp.float32), scale


# --------------------------------------------------------------------------
# 1. Pool-cache update.
# --------------------------------------------------------------------------


def _pool_kernel(
    seq_lens_ref,  # [S]
    tables_ref,  # [S * pages_per_seq]
    cu_ref,  # [S + 1]
    num_seqs_ref,  # [1]
    idx_ref,  # [4]: the layer's value, gate, ape and norm entries
    keys_ref,  # [T, 128] bf16 (VMEM)
    value_w_ref,  # [128, 128] f32: the layer's value projection
    gate_w_ref,  # [128, 128] f32: the layer's gate projection
    ape_ref,  # [4, 128] f32: the layer's intra-group position bias
    norm_ref,  # rows of the [layers, 128] f32 stack of key norms
    inv_ref,  # [1, 128] f32
    signs_ref,  # [128, 128] bf16
    tail_in,  # aliased
    pool_in,  # aliased
    tail_hbm,  # [pages, ring, 128] f32, or bf16 with `fp8`
    pool_hbm,  # [pages, page_size // 4, 128] bf16, or with `fp8` int8 pages
    stage,  # [T + 2 * pad, 128] f32
    old_tails,  # [S, ring, 128], as the rings
    new_tails,  # [S, ring, 128], as the rings
    tiles,  # [max_tiles, tile_groups, 128], as the pool
    value_buf,  # [tiles_per_step * tile_tokens, 128] f32
    gate_buf,  # [tiles_per_step * tile_tokens, 128] f32
    req_meta,  # SMEM [6, S]
    tile_meta,  # SMEM [6, max_tiles]
    sems,  # DMA [4], or [6] with `fp8`
    *fp8_scratch,  # with `fp8`: scale tiles [max_pages, 32, 128] int8 and
    # SMEM [1, max_pages] their pages
    eps: float,
    fp8: bool = False,
):
    del tail_in, pool_in
    tile_groups = FP8_TILE_GROUPS if fp8 else TILE_GROUPS
    tile_tokens = tile_groups * GROUP
    tiles_per_step = FP8_TILES_PER_STEP if fp8 else TILES_PER_STEP
    pad = tile_tokens
    ring = tail_hbm.shape[1]
    num_slots = seq_lens_ref.shape[0]
    pages_per_seq = tables_ref.shape[0] // num_slots
    groups_per_page = pool_groups(pool_hbm.shape[1], pool_hbm.dtype.itemsize)
    page_size = groups_per_page * GROUP
    tokens = keys_ref.shape[0]
    num_seqs = num_seqs_ref[0]
    if fp8:
        scale_tiles, scale_pages = fp8_scratch

    def page_of(r, pos):
        index = jnp.minimum(div(pos, page_size), pages_per_seq - 1)
        return tables_ref[r * pages_per_seq + index]

    # 1. Metadata: requests, the pool tiles their completed groups touch and
    # (FP8) the pages of those tiles, each once: a request's tiles come in
    # order, and its pages are its own.
    def per_request(r, carry):
        q_start = cu_ref[r]
        q_len = cu_ref[r + 1] - q_start
        kv = seq_lens_ref[r]
        p0 = kv - q_len
        req_meta[_Q_START, r] = q_start
        req_meta[_P0, r] = p0
        req_meta[_KV, r] = jnp.where(q_len > 0, kv, p0)
        # The ring of p0's page, and the pages of the step's last `ring`
        # positions (`kv - 1` and the first of them in the step).
        req_meta[_TAIL_OLD, r] = page_of(r, p0)
        req_meta[_TAIL_NEW, r] = page_of(r, kv - 1)
        req_meta[_TAIL_LOW, r] = page_of(r, jnp.maximum(p0, kv - ring))
        g_lo = div(p0, GROUP)
        g_hi = jnp.where(q_len > 0, div(kv, GROUP), g_lo)
        k_lo = div(g_lo, tile_groups)
        k_hi = jnp.where(g_hi > g_lo, div(g_hi - 1, tile_groups) + 1, k_lo)

        def per_tile(k, carry):
            count, num_pages = carry
            first = k * tile_groups
            page = page_of(r, first * GROUP)
            tile_meta[_T_REQ, count] = r
            tile_meta[_T_GROUP, count] = first
            tile_meta[_T_PAGE, count] = page
            tile_meta[_T_ROW, count] = mod(first, groups_per_page)
            full = (first >= g_lo) & (first + tile_groups <= g_hi)
            tile_meta[_T_FULL, count] = full.astype(jnp.int32)
            if fp8:
                new_page = (k == k_lo) | (mod(first, groups_per_page) == 0)

                @pl.when(new_page)
                def _():
                    scale_pages[0, num_pages] = page

                num_pages = num_pages + new_page.astype(jnp.int32)
                tile_meta[_T_SCALE, count] = num_pages - 1
            return count + 1, num_pages

        return lax.fori_loop(k_lo, k_hi, per_tile, carry)

    num_tiles, num_scale_pages = lax.fori_loop(
        0, num_seqs, per_request, (jnp.int32(0), jnp.int32(0))
    )

    def each(n, body):
        def run(i, carry):
            body(i)
            return carry

        lax.fori_loop(0, n, run, None)

    def has_tail(r):
        """A request with tokens this step reads its old ring and writes it
        back."""
        return req_meta[_KV, r] > req_meta[_P0, r]

    def has_low_tail(r):
        """Its last `ring` positions span two pages: both take the new
        ring."""
        return has_tail(r) & (req_meta[_TAIL_LOW, r] != req_meta[_TAIL_NEW, r])

    def old_tail_copy(r):
        return pltpu.make_async_copy(
            tail_hbm.at[req_meta[_TAIL_OLD, r]], old_tails.at[r], sems.at[0]
        )

    def new_tail_copy(r, row=_TAIL_NEW):
        return pltpu.make_async_copy(
            new_tails.at[r], tail_hbm.at[req_meta[row, r]], sems.at[2]
        )

    def tile_slice(i):
        row = pl.multiple_of(tile_meta[_T_ROW, i], tile_groups)
        return pool_hbm.at[tile_meta[_T_PAGE, i], pl.ds(row, tile_groups)]

    def tile_read(i):
        return pltpu.make_async_copy(tile_slice(i), tiles.at[i], sems.at[1])

    def tile_write(i):
        return pltpu.make_async_copy(tiles.at[i], tile_slice(i), sems.at[3])

    def scale_copy(j, write=False):
        """FP8: scale tile `j`'s copy from its page, or back to it."""
        page = pool_hbm.at[scale_pages[0, j], pl.ds(groups_per_page, SCALE_ROWS)]
        if write:
            return pltpu.make_async_copy(scale_tiles.at[j], page, sems.at[5])
        return pltpu.make_async_copy(page, scale_tiles.at[j], sems.at[4])

    # 2. Reads: the old tails, the partly-covered pool tiles and (FP8) the
    # scale tiles of their pages.
    def start_tail(r):
        @pl.when(has_tail(r))
        def _():
            old_tail_copy(r).start()

    def start_tile(i):
        @pl.when(tile_meta[_T_FULL, i] == 0)
        def _():
            tile_read(i).start()

    each(num_seqs, start_tail)
    each(num_tiles, start_tile)
    if fp8:
        each(num_scale_pages, lambda j: scale_copy(j).start())

    zeros = jnp.zeros((pad, DIM), jnp.float32)
    stage[pl.ds(0, pad), :] = zeros
    stage[pl.ds(pad + tokens, pad), :] = zeros
    stage[pl.ds(pad, tokens), :] = keys_ref[...].astype(jnp.float32)

    def wait_tail(r):
        @pl.when(has_tail(r))
        def _():
            old_tail_copy(r).wait()

    def wait_tile(i):
        @pl.when(tile_meta[_T_FULL, i] == 0)
        def _():
            tile_read(i).wait()

    each(num_seqs, wait_tail)
    each(num_tiles, wait_tile)
    if fp8:
        each(num_scale_pages, lambda j: scale_copy(j).wait())

    # 3. Pool each tile's completed groups.
    rows = lax.broadcasted_iota(jnp.int32, (tile_tokens, DIM), 0)
    group_row = lax.broadcasted_iota(jnp.int32, (tile_groups, DIM), 0)
    # Row i of a tile takes member i % 4's position bias.
    ape_rows = jnp.zeros((tile_tokens, DIM), jnp.float32)
    for m in range(GROUP):
        ape_rows = jnp.where(mod(rows, GROUP) == m, ape_ref[m : m + 1, :], ape_rows)
    key_norm = pick_row(norm_ref[...], idx_ref[3])

    def tail_rows(r, n):
        """`[n, 128]` rows, row `i` holding member `i % 4` of p0's group
        (ring rows `4s .. 4s + 3` for the group's slot `s` of the ring)."""
        old = old_tails[r].astype(jnp.float32)
        slot = mod(div(req_meta[_P0, r], GROUP), ring // GROUP)
        row = mod(lax.broadcasted_iota(jnp.int32, (n, DIM), 0), GROUP)
        out = jnp.zeros((n, DIM), jnp.float32)
        for m in range(GROUP):
            member = old[m : m + 1]
            for g in range(1, ring // GROUP):
                at = GROUP * g + m
                member = jnp.where(slot == g, old[at : at + 1], member)
            out = jnp.where(row == m, member, out)
        return out

    ape_stack = jnp.concatenate([ape_rows] * tiles_per_step, axis=0)

    def members_of(i):
        """Tile `i`'s `[tile_tokens, 128]` member keys: this step's, or
        before p0 the old ring's."""
        r = tile_meta[_T_REQ, i]
        q_start, p0 = req_meta[_Q_START, r], req_meta[_P0, r]
        start = tile_meta[_T_GROUP, i] * GROUP
        window = stage[pl.ds(pad + q_start - p0 + start, tile_tokens), :]
        return jnp.where(start + rows < p0, tail_rows(r, tile_tokens), window)

    def build_tiles(step):
        """Tiles `tiles_per_step * step ..` in one pass: their rows go
        through the projections and the quantization together (each row's
        values as alone), and the tiles past the last are not written."""
        index = [
            jnp.minimum(tiles_per_step * step + u, num_tiles - 1)
            for u in range(tiles_per_step)
        ]
        members = jnp.concatenate([members_of(i) for i in index], axis=0)

        def project(w_ref):
            return lax.dot_general(
                members,
                w_ref[...],
                (((1,), (1,)), ((), ())),
                precision=_HIGHEST,
                preferred_element_type=jnp.float32,
            )

        value_buf[...] = project(value_w_ref)
        gate_buf[...] = project(gate_w_ref) + ape_stack
        parts = []
        for u in range(tiles_per_step):
            at = u * tile_tokens
            gates = [
                gate_buf[pl.ds(at + m, tile_groups, stride=GROUP), :] for m in range(4)
            ]
            values = [
                value_buf[pl.ds(at + m, tile_groups, stride=GROUP), :] for m in range(4)
            ]
            top = jnp.maximum(
                jnp.maximum(gates[0], gates[1]), jnp.maximum(gates[2], gates[3])
            )
            weights = [jnp.exp(g - top) for g in gates]
            total = weights[0] + weights[1] + weights[2] + weights[3]
            pooled = (weights[0] / total) * values[0]
            for m in range(1, GROUP):
                pooled = pooled + (weights[m] / total) * values[m]
            parts.append(pooled)
        pooled = jnp.concatenate(parts, axis=0)
        mean_sq = jnp.mean(pooled * pooled, axis=1, keepdims=True)
        pooled = pooled * lax.rsqrt(mean_sq + eps) * key_norm
        pooled = pooled.astype(jnp.bfloat16).astype(jnp.float32)
        firsts = [tile_meta[_T_GROUP, i] for i in index]
        position = jnp.concatenate([f + group_row[:, :1] for f in firsts], axis=0)
        q, scale = _rope_hadamard_quant(
            pooled, position * GROUP, inv_ref[...], signs_ref[...]
        )
        key = None if fp8 else (q * scale).astype(jnp.bfloat16)
        lane = lax.broadcasted_iota(jnp.int32, (tile_groups, DIM), 1)
        scale_row = lax.broadcasted_iota(jnp.int32, (SCALE_ROWS, DIM), 0)
        for u in range(tiles_per_step):
            i = tiles_per_step * step + u

            @pl.when(i < num_tiles)
            def _(i=i, u=u):
                r = tile_meta[_T_REQ, i]
                p0, kv = req_meta[_P0, r], req_meta[_KV, r]
                group = firsts[u] + group_row
                done = (group >= div(p0, GROUP)) & (group < div(kv, GROUP))
                lo, hi = u * tile_groups, (u + 1) * tile_groups
                if key is not None:
                    tiles[i] = jnp.where(done, key[lo:hi], tiles[i])
                    return
                # Bytes are kept as they are where no group completes: the
                # select runs on their int32 widening, not on e4m3 values.
                e4m3 = q[lo:hi].astype(jnp.float8_e4m3fn)
                new = lax.bitcast_convert_type(e4m3, jnp.int8).astype(jnp.int32)
                old = tiles[i].astype(jnp.int32)
                tiles[i] = jnp.where(done, new, old).astype(jnp.int8)
                # The completed groups' scale bytes, into lanes `g % 128` of
                # row `g // 128` of the page's scale tile.
                within = tile_meta[_T_ROW, i]
                at_lane = lane == mod(within, DIM) + group_row
                stored = _scale_bytes(scale[lo:hi])
                value = jnp.sum(jnp.where(at_lane, stored, 0), axis=0, keepdims=True)
                hit = jnp.sum(jnp.where(at_lane & done, 1, 0), axis=0, keepdims=True)
                j = tile_meta[_T_SCALE, i]
                tile = scale_tiles[j].astype(jnp.int32)
                put = (scale_row == div(within, DIM)) & (hit > 0)
                scale_tiles[j] = jnp.where(put, value, tile).astype(jnp.int8)

    each(div(num_tiles + tiles_per_step - 1, tiles_per_step), build_tiles)

    # 4. Each request's new ring: row `x % ring` holds position `x` of
    # `[kv - ring, kv)`, from this step's keys or, before p0, the old ring.
    # The same rows go to both pages those positions span: in each page, the
    # rows of positions in the other page are never read back.
    tail_row = lax.broadcasted_iota(jnp.int32, (ring, DIM), 0)

    def build_tail(r):
        @pl.when(has_tail(r))
        def _():
            q_start, p0, kv = req_meta[_Q_START, r], req_meta[_P0, r], req_meta[_KV, r]
            last = div(kv - 1, ring) * ring
            base = pad + q_start - p0 + last
            newer = last + tail_row < kv
            window = jnp.where(
                newer,
                stage[pl.ds(base, ring), :],
                stage[pl.ds(base - ring, ring), :],
            )
            position = jnp.where(newer, last, last - ring) + tail_row
            old = old_tails[r].astype(jnp.float32)
            # The token keys are bf16: a bf16 ring holds them as they are.
            new_tails[r] = jnp.where(position < p0, old, window).astype(new_tails.dtype)

    each(num_seqs, build_tail)

    # 5. Writes.
    def start_write_tail(r):
        @pl.when(has_tail(r))
        def _():
            new_tail_copy(r).start()

        @pl.when(has_low_tail(r))
        def _():
            new_tail_copy(r, _TAIL_LOW).start()

    def wait_write_tail(r):
        @pl.when(has_tail(r))
        def _():
            new_tail_copy(r).wait()

        @pl.when(has_low_tail(r))
        def _():
            new_tail_copy(r, _TAIL_LOW).wait()

    each(num_seqs, start_write_tail)
    each(num_tiles, lambda i: tile_write(i).start())
    if fp8:
        each(num_scale_pages, lambda j: scale_copy(j, write=True).start())
    each(num_seqs, wait_write_tail)
    each(num_tiles, lambda i: tile_write(i).wait())
    if fp8:
        each(num_scale_pages, lambda j: scale_copy(j, write=True).wait())


def update_pool(
    tail_cache: jax.Array,
    pool_cache: jax.Array,
    token_keys: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    key_value: jax.Array,
    key_gate: jax.Array,
    ape: jax.Array,
    key_norm: jax.Array,
    indices: jax.Array,
    *,
    theta: float,
    eps: float,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Pool the groups this step completes; returns (tail, pool) caches.

    Args:
        tail_cache: `[pages, ring, 128]` f32 rings (`ring_rows`): row `x %
            ring` of a page holds the key of position `x` among the last
            `ring` positions that a step wrote in that page. bf16 with an
            FP8 pool.
        pool_cache: `[pages, page_size // 4, 128]` bf16 pooled keys
            (dequantized FP8), or an FP8 pool: int8 `[pages, page_size // 4
            + SCALE_ROWS, 128]` (`SCALE_ROWS`).
        token_keys: `[T, 128]` bf16 normalized token keys.
        seq_lens, block_tables, query_start_loc, distribution: the MLA
            layers' attention metadata.
        key_value, key_gate: `[L, 128, 128]` f32 stacks of the layers' value
            and gate projections.
        ape: `[L, 4, 128]` f32 stack of the layers' intra-group position
            biases.
        key_norm: `[L, 128]` f32 stack of the layers' pooled-key RMSNorm
            weights.
        indices: `[4]` int32: this layer's entry in `key_value`, `key_gate`,
            `ape` and `key_norm`.
        theta: RoPE base.
        eps: RMSNorm epsilon.
    """
    tokens = token_keys.shape[0]
    num_slots = seq_lens.shape[0]
    fp8 = pool_cache.dtype == jnp.int8
    if fp8 != (tail_cache.dtype == jnp.bfloat16):
        raise ValueError("an FP8 pool takes bf16 rings, a bf16 pool f32 rings")
    groups_per_page = pool_groups(pool_cache.shape[1], pool_cache.dtype.itemsize)
    page_size = groups_per_page * GROUP
    tile_groups = FP8_TILE_GROUPS if fp8 else TILE_GROUPS
    tile_tokens = tile_groups * GROUP
    tiles_per_step = FP8_TILES_PER_STEP if fp8 else TILES_PER_STEP
    if page_size % tile_tokens:
        raise ValueError(f"page size {page_size} must be a multiple of {tile_tokens}")
    max_tiles = tokens // tile_tokens + 2 * num_slots
    max_pages = tokens // page_size + 2 * num_slots
    for stack, entry in ((key_value, (DIM, DIM)), (key_gate, (DIM, DIM))):
        assert stack.shape[1:] == entry, stack.shape
    assert ape.shape[1:] == (GROUP, DIM) and key_norm.shape[1] == DIM
    assert indices.shape == (4,) and indices.dtype == jnp.int32, indices
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)

    def entry(stack, slot):
        """The layer's `[a, b]` entry of an `[L, a, b]` stack."""
        return pl.BlockSpec(
            (None, *stack.shape[1:]), lambda i, *refs: (refs[4][slot], 0, 0)
        )

    meta = (seq_lens, block_tables, query_start_loc, distribution[2:3], indices)
    entries = [
        nbytes(w.astype(jnp.float32)) // w.shape[0] for w in (key_value, key_gate, ape)
    ]
    inv_freq = jnp.asarray(rope_inv_freq(theta))
    signs = jnp.asarray(hadamard_signs(), jnp.bfloat16)
    # A tile of 64 token rows per request and per 64 tokens of the step: the
    # value and gate projections of its rows and an exp per gate, then per
    # group the norm's rsqrt, a cos and a sin per lane and the Hadamard
    # matmul. Each tile of the pool is read and written back, each
    # request's tail rows too.
    requests = min(num_slots, tokens)
    tiles = tokens // tile_tokens + requests
    rows, groups = tiles * tile_tokens, tiles * tile_groups
    # FP8: and each page's scale tile.
    scale_bytes = 2 * requests * SCALE_ROWS * DIM if fp8 else 0
    cost = estimate(
        flops=4 * rows * DIM * DIM + 2 * groups * DIM * DIM,
        transcendentals=rows * DIM + groups * (2 * DIM + 1),
        bytes_accessed=nbytes(*meta, token_keys, inv_freq, signs)
        + sum(entries)
        + row_block_bytes(key_norm.astype(jnp.float32))
        + 2 * tiles * tile_groups * DIM * pool_cache.dtype.itemsize
        + 2 * requests * tail_cache.shape[1] * DIM * tail_cache.dtype.itemsize
        + scale_bytes,
    )
    fp8_scratch = (
        [
            pltpu.VMEM((max_pages, SCALE_ROWS, DIM), jnp.int8),
            pltpu.SMEM((1, max_pages), jnp.int32),
        ]
        if fp8
        else []
    )
    return pl.pallas_call(
        functools.partial(_pool_kernel, eps=eps, fp8=fp8),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(1,),
            in_specs=[
                vmem,
                entry(key_value, 0),
                entry(key_gate, 1),
                entry(ape, 2),
                row_spec(key_norm, lambda i, *refs: refs[4][3]),
                vmem,
                vmem,
                hbm,
                hbm,
            ],
            out_specs=[hbm, hbm],
            scratch_shapes=[
                pltpu.VMEM((tokens + 2 * tile_tokens, DIM), jnp.float32),
                pltpu.VMEM((num_slots, tail_cache.shape[1], DIM), tail_cache.dtype),
                pltpu.VMEM((num_slots, tail_cache.shape[1], DIM), tail_cache.dtype),
                pltpu.VMEM((max_tiles, tile_groups, DIM), pool_cache.dtype),
                pltpu.VMEM((tiles_per_step * tile_tokens, DIM), jnp.float32),
                pltpu.VMEM((tiles_per_step * tile_tokens, DIM), jnp.float32),
                pltpu.SMEM((6, num_slots), jnp.int32),
                pltpu.SMEM((6 if fp8 else 5, max_tiles), jnp.int32),
                pltpu.SemaphoreType.DMA((6 if fp8 else 4,)),
                *fp8_scratch,
            ],
        ),
        # The caches stay in HBM. In xprof traces on a v6e, XLA otherwise
        # copied the whole caches into VMEM around the call (they fit), and
        # back, for the few pages the kernel writes.
        out_shape=[
            pltpu.HBM(tail_cache.shape, tail_cache.dtype),
            pltpu.HBM(pool_cache.shape, pool_cache.dtype),
        ],
        input_output_aliases={12: 0, 13: 1},
        cost_estimate=cost,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=scoped_vmem_limit(interpret=interpret),
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="hy4_flash_indexpool_update",
    )(
        *meta,
        token_keys,
        key_value.astype(jnp.float32),
        key_gate.astype(jnp.float32),
        ape.astype(jnp.float32),
        key_norm.astype(jnp.float32),
        inv_freq,
        signs,
        tail_cache,
        pool_cache,
    )


# --------------------------------------------------------------------------
# 2. Scoring and selection.
# --------------------------------------------------------------------------


def _sortable(x: jax.Array) -> jax.Array:
    """int32 keys with the order of the f32 values."""
    bits = pltpu.bitcast(x, jnp.int32)
    return jnp.where(bits < 0, bits ^ jnp.int32(0x7FFFFFFF), bits)


def _to_keys(scores, upper, num_chunks):
    """Overwrite the f32 scores of `[R, G]` `scores` with their int32 sort
    keys (as f32 bits) over the first `num_chunks` 128-group chunks. Groups at
    or past a row's `upper` get the minimum key, which no finite score maps
    to."""
    lane = lax.broadcasted_iota(jnp.int32, (scores.shape[0], 128), 1)

    def body(c, carry):
        cols = pl.ds(pl.multiple_of(c * 128, 128), 128)
        key = jnp.where(c * 128 + lane < upper, _sortable(scores[:, cols]), _INT_MIN)
        scores[:, cols] = pltpu.bitcast(key, jnp.float32)
        return carry

    lax.fori_loop(0, num_chunks, body, None)


def _select_words(scores, upper, num_chunks, budget, width, select):
    """Pack each row's selection as group bits.

    Args:
        scores: `[R, G]` f32 VMEM ref; entries of groups `>= upper` are
            ignored. Overwritten with the rows' sort keys.
        upper: `[R, 1]` int32 visible group count (the token's own group).
        num_chunks: Dynamic number of 128-group chunks to scan.
        budget: Groups kept besides the own group.
        width: Output words per row.
        select: Scalar bool, whether some row sees more than `budget` groups.
            Without one, every visible group is kept and the selection passes
            are skipped.

    Returns:
        `[R, width]` int32.
    """
    rows = scores.shape[0]
    lane = lax.broadcasted_iota(jnp.int32, (rows, 128), 1)

    def cols(c):
        return pl.ds(pl.multiple_of(c * 128, 128), 128)

    def keys(c):
        return pltpu.bitcast(scores[:, cols(c)], jnp.int32)

    def count(pred):
        def body(c, acc):
            return acc + jnp.where(pred(keys(c), c * 128 + lane), 1, 0)

        acc = lax.fori_loop(0, num_chunks, body, jnp.zeros((rows, 128), jnp.int32))
        return jnp.sum(acc, axis=1, keepdims=True)

    def radix():
        # The sort keys, once for the passes below. The minimum key of the
        # groups a row cannot see lies below the thresholds below, so the
        # passes need no visibility mask. (Its rows have more than `budget`
        # visible keys above it, so the k-th largest is above it too.)
        _to_keys(scores, upper, num_chunks)

        # Radix select of the budget-th largest key (unsigned order, MSB
        # first). A row is done once exactly `budget` keys have its prefix or
        # more: they are its selection, whatever the lower bits. Rows within
        # the budget keep every visible group and are done from the start.
        # `done` is int32 0/1: on a v6e, a compile of a loop that carried a
        # boolean vector failed (observed).
        def bits_left(carry):
            b, _, done = carry
            return (b < 32) & (jnp.min(done) == 0)

        def bit_step(carry):
            b, found, done = carry
            candidate = found | (jnp.int32(1) << (31 - b))
            signed = candidate ^ _INT_MIN
            n = count(lambda key, g: key >= signed)
            found = jnp.where((n >= budget) & (done == 0), candidate, found)
            return b + 1, found, jnp.where(n == budget, 1, done)

        zeros = jnp.zeros((rows, 1), jnp.int32)
        _, found, done = lax.while_loop(
            bits_left,
            bit_step,
            (jnp.int32(0), zeros, jnp.where(upper <= budget, 1, 0)),
        )
        # A done row keeps the keys from its prefix up: `key > kth`, no ties.
        kth = (found ^ _INT_MIN) - done

        def ties():
            # Ties at the budget-th key: keep the lowest indices.
            room = budget - count(lambda key, g: key > kth)

            def index_step(b, found):
                candidate = found | (jnp.int32(1) << (15 - b))
                n = count(lambda key, g: (key == kth) & (g < candidate))
                return jnp.where(n < room, candidate, found)

            return lax.fori_loop(0, 16, index_step, zeros)

        cut = lax.cond(jnp.min(done) == 1, lambda: zeros, ties)
        return kth, jnp.where(done == 1, -1, cut)

    def keep_all():
        return jnp.zeros((rows, 1), jnp.int32), jnp.zeros((rows, 1), jnp.int32)

    kth, cut = lax.cond(select, radix, keep_all)
    over = upper > budget

    # A chunk's 128 groups make 4 words, so 32 chunks fill a tile of 128
    # words. A chunk's matmul spreads its bits over the 4 byte planes of its
    # tile: column `128 k + 4 i + j` takes byte `k` of word `j` of the tile's
    # chunk `i`. The work a chunk does stays the same however long the row.
    r_row = lax.broadcasted_iota(jnp.int32, (128, 4 * 128), 0)
    r_col = lax.broadcasted_iota(jnp.int32, (128, 4 * 128), 1)
    bit_value = (jnp.int32(1) << mod(r_row, 8)).astype(jnp.float32)
    first_target = 128 * div(mod(r_row, 32), 8) + div(r_row, 32)
    padded = -(-width // 128) * 128
    word_tile = div(lax.broadcasted_iota(jnp.int32, (rows, padded), 1), 128)

    def pack_tile(t, words):
        def pack(i, acc):
            c = t * 32 + i
            key = keys(c)
            group = c * 128 + lane
            visible = group < upper
            chosen = (key > kth) | ((key == kth) & (group <= cut))
            chosen = ((chosen | jnp.logical_not(over)) & visible) | (group == upper)
            spread = jnp.where(r_col == first_target + 4 * i, bit_value, 0.0)
            chosen = jnp.where(chosen, 1.0, 0.0).astype(jnp.bfloat16)
            return acc + jnp.dot(
                chosen, spread.astype(jnp.bfloat16), preferred_element_type=jnp.float32
            )

        chunks = jnp.minimum(32, num_chunks - t * 32)
        acc = lax.fori_loop(
            0, chunks, pack, jnp.zeros((rows, 4 * 128), jnp.float32)
        ).astype(jnp.int32)
        tile = acc[:, :128]
        for k in range(1, 4):
            tile = tile | (acc[:, k * 128 : (k + 1) * 128] << (8 * k))
        return jnp.where(word_tile == t, jnp.tile(tile, (1, padded // 128)), words)

    words = lax.fori_loop(
        0, div(num_chunks + 31, 32), pack_tile, jnp.zeros((rows, padded), jnp.int32)
    )
    return words[:, :width]


def _select_kernel(
    seq_lens_ref,  # [S]
    tables_ref,  # [S * pages_per_seq]
    cu_ref,  # [S + 1]
    segment_ref,  # [2]: first request, end request; with `part`, then the
    # SparseCores' rows (`indexpool_sc` meta)
    q_hbm,  # [T, H, 128] bf16
    head_weights_ref,  # [T, H] bf16 or f32 (VMEM)
    inv_ref,  # [1, 128]
    signs_ref,  # [128, 128] bf16
    pool_hbm,  # [pages, page_size // 4, 128] bf16, or an FP8 pool's int8 pages
    *refs,
    mode: str,
    rows: int,
    budget: int,
    weight_scale: float,
    verify_q: int,
    part: str = "all",
    aliased: bool = False,
    split: int | None = None,
    pages: int = 1,
):
    """Score and select a block of `rows` tokens.

    Decode (`mode="decode"`, one grid step): every decode request's token,
    one score row each; it makes the `[T, 1, W]` words, writing only those
    rows. Verify (`"verify"`, one grid step per `rows // win` requests):
    each request's window of `verify_q` tokens in its own `win` rows (8, or
    16 past 8 tokens) of a shared block, so one selection serves several
    requests. Prefill (one grid step per request): the request's tokens in
    blocks of `rows`, sharing the request's keys. With `aliased`, the call
    writes into the previous call's output (taken as the first of `refs`).

    Verify and prefill calls can leave blocks to the SparseCores
    (`indexpool_sc.select_words`), those whose first token is a row of their
    table (`_sparse_core_rows`): `part="sc_keys"` scores just those and
    writes their rows' sort keys `[T + pad, 1, Gk]` in place of the words;
    `part="tc_rest"` makes the words of the other blocks.

    A prefill call with `split` makes only the words of the tokens in two
    ranges, `segment_ref[split:split + 4]` (`lo, hi` each), in blocks of up
    to `rows` from where a request enters a range.
    """
    decode = mode == "decode"
    if aliased:
        refs = refs[1:]
    (
        words_hbm,  # [T, 1, W] int32, or with part="sc_keys" [T + rows, 1, Gk] f32
        q_buf,  # [rows, H, 128] bf16
        q8_buf,  # [rows * H, 128] bf16
        w_buf,  # [rows * H, 1] f32
        key_buf,  # [NBUF, pages * groups_per_page, 128], as the pool
        scores,  # [rows, G] f32
        out_buf,  # [rows, 1, W] int32
        items,  # SMEM [2, max_items]: score row, page index within the request
        sems,  # DMA [2 + NBUF]
        weights_ref,  # [T + pad, H] f32: the head weights, zeros past T
    ) = refs[:10]
    # An FP8 pool: [NBUF, pages * SCALE_ROWS, 128] int8, the pages' scale tiles.
    fp8 = pool_hbm.dtype == jnp.int8
    scale_buf = refs[10] if fp8 else None
    num_tokens = head_weights_ref.shape[0]

    # Blocks read up to `pad` rows past the last token. The prefill grid
    # runs in order, so its first step fills the scratch for the rest.
    @pl.when(pl.program_id(0) == 0)
    def _():
        weights_ref[pl.ds(0, num_tokens), :] = head_weights_ref[...].astype(jnp.float32)
        pad = weights_ref.shape[0] - num_tokens
        weights_ref[pl.ds(num_tokens, pad), :] = jnp.zeros(
            (pad, weights_ref.shape[1]), jnp.float32
        )

    num_slots = seq_lens_ref.shape[0]
    pages_per_seq = tables_ref.shape[0] // num_slots
    groups_per_page = pool_groups(pool_hbm.shape[1], pool_hbm.dtype.itemsize)
    heads = q_hbm.shape[1]
    num_bufs = key_buf.shape[0]
    gpp = groups_per_page
    first_req, end_req = segment_ref[0], segment_ref[1]
    sub = DECODE_ROWS * heads  # query rows per RoPE/quantization pass

    def prep(t0, n, positions, num_parts=None, part_token=None, load=None):
        """Quantize the queries of tokens `t0 .. t0 + n` into `q8_buf` and
        their head weights into `w_buf`; `positions(b)` gives the `[8, 1]`
        positions of tokens `8b .. 8b + 7` of the block. A verify block
        gives instead its `num_parts` 8-row parts, the first token of each
        (`part_token(b)`) and the `load()` of its queries into `q_buf`."""
        if load is None:
            cp = pltpu.make_async_copy(
                q_hbm.at[pl.ds(t0, n)], q_buf.at[pl.ds(0, n)], sems.at[0]
            )
            cp.start()
            cp.wait()
        else:
            load()
        if part_token is None:
            num_parts = div(n + DECODE_ROWS - 1, DECODE_ROWS)

            def part_token(b):
                return t0 + b * DECODE_ROWS

        row = lax.broadcasted_iota(jnp.int32, (sub, 1), 0)
        spread = (
            div(lax.broadcasted_iota(jnp.int32, (sub, DECODE_ROWS), 0), heads)
            == lax.broadcasted_iota(jnp.int32, (sub, DECODE_ROWS), 1)
        ).astype(jnp.float32)
        token = lax.broadcasted_iota(jnp.int32, (sub, DECODE_ROWS), 1)
        head = lax.broadcasted_iota(jnp.int32, (sub, heads), 1)

        def part(b, carry):
            first = pl.multiple_of(b * DECODE_ROWS, DECODE_ROWS)
            q = q_buf[pl.ds(first, DECODE_ROWS)].reshape(sub, DIM).astype(jnp.float32)
            pos8 = positions(b)  # [8, 1]
            pos = jnp.sum(
                jnp.where(div(row, heads) == token, pos8.reshape(1, DECODE_ROWS), 0),
                axis=1,
                keepdims=True,
            )
            q8, q_scale = _rope_hadamard_quant(q, pos, inv_ref[...], signs_ref[...])
            hw = weights_ref[pl.ds(part_token(b), DECODE_ROWS), :]
            hw = jnp.dot(
                spread, hw, precision=_HIGHEST, preferred_element_type=jnp.float32
            )
            hw = jnp.sum(
                jnp.where(head == mod(row, heads), hw, 0.0), axis=1, keepdims=True
            )
            at = pl.multiple_of(b * sub, sub)
            q8_buf[pl.ds(at, sub), :] = q8.astype(jnp.bfloat16)
            w_buf[pl.ds(at, sub), :] = hw * np.float32(weight_scale) * q_scale
            return carry

        lax.fori_loop(0, num_parts, part, None)

    def stream(req_of, num_items, score, per_item=1):
        """Run `score(k, slot)` over `num_items` items, `num_bufs` in flight;
        item `k` is pages `items[1, k]` to `items[1, k] + per_item - 1` of
        request `req_of(k)` (those past its last scored page read the last
        one again)."""

        def page_copies(page, slot, p):
            """Page `page` into item slot `slot` as its page `p`."""
            sem = sems.at[2 + slot]
            if not fp8:
                dst = (
                    key_buf.at[slot]
                    if per_item == 1
                    else key_buf.at[slot, pl.ds(p * gpp, gpp)]
                )
                return [pltpu.make_async_copy(pool_hbm.at[page], dst, sem)]
            assert scale_buf is not None
            return [
                pltpu.make_async_copy(
                    pool_hbm.at[page, pl.ds(0, gpp)],
                    key_buf.at[slot, pl.ds(p * gpp, gpp)],
                    sem,
                ),
                pltpu.make_async_copy(
                    pool_hbm.at[page, pl.ds(gpp, SCALE_ROWS)],
                    scale_buf.at[slot, pl.ds(p * SCALE_ROWS, SCALE_ROWS)],
                    sem,
                ),
            ]

        def copies(k, slot):
            if per_item == 1:
                page = tables_ref[req_of(k) * pages_per_seq + items[1, k]]
                return page_copies(page, slot, 0)
            req = req_of(k)
            last = div(div(seq_lens_ref[req] - 1, GROUP) + gpp - 1, gpp) - 1
            out = []
            for p in range(per_item):
                j = jnp.minimum(items[1, k] + p, jnp.maximum(last, 0))
                out += page_copies(tables_ref[req * pages_per_seq + j], slot, p)
            return out

        def start(k, carry):
            for cp in copies(k, k):
                cp.start()
            return carry

        lax.fori_loop(0, jnp.minimum(num_items, num_bufs), start, None)

        def body(k, carry):
            slot = mod(k, num_bufs)
            for cp in copies(k, slot):
                cp.wait()
            score(k, slot)

            @pl.when(k + num_bufs < num_items)
            def _():
                for cp in copies(k + num_bufs, slot):
                    cp.start()

            return carry

        lax.fori_loop(0, num_items, body, None)

    def finish(t0, n, upper, upper_max, write=None):
        words = _select_words(
            scores,
            upper,
            div(upper_max, 128) + 1,
            budget,
            out_buf.shape[2],
            upper_max > budget,
        )
        out_buf[...] = words.reshape(words.shape[0], 1, out_buf.shape[2])
        if write is not None:
            write()
            return
        cp = pltpu.make_async_copy(
            out_buf.at[pl.ds(0, n)], words_hbm.at[pl.ds(t0, n)], sems.at[1]
        )
        cp.start()
        cp.wait()

    def keys_t(slot):
        if not fp8:
            return key_buf[slot]
        e4m3 = lax.bitcast_convert_type(key_buf[slot], jnp.float8_e4m3fn)
        return e4m3.astype(jnp.bfloat16)

    def scaled(s, slot, num_pages=1):
        """FP8: `[r, num_pages * gpp]` group scores of the item in `slot`
        times each group's power-of-two scale. Every term of a group's score
        carries that factor: `sum_h w_h * relu(q_h . (s k))` with `s` a power
        of two is `s` times the sum over the e4m3 key `k`, bit for bit."""
        if not fp8:
            return s
        assert scale_buf is not None
        parts = []
        for p in range(num_pages):
            tile = scale_buf[slot, pl.ds(p * SCALE_ROWS, SCALE_ROWS)]
            stored = tile.astype(jnp.int32)
            parts += [stored[r : r + 1] for r in range(gpp // DIM)]
        return s * _byte_scales(jnp.concatenate(parts, axis=1))

    if decode:
        n = end_req - first_req

        @pl.when(n > 0)
        def _():
            t0 = cu_ref[first_req]
            token_row = lax.broadcasted_iota(jnp.int32, (DECODE_ROWS, 1), 0)

            def positions(b):
                pos = jnp.zeros((DECODE_ROWS, 1), jnp.int32)
                for r in range(DECODE_ROWS):
                    req = jnp.minimum(first_req + b * DECODE_ROWS + r, end_req - 1)
                    pos = jnp.where(token_row == r, seq_lens_ref[req] - 1, pos)
                return pos

            # Items: every page each decode token scores; and its upper.
            out_row = lax.broadcasted_iota(jnp.int32, (rows, 1), 0)

            def enumerate_pages(r, carry):
                count, upper, upper_max = carry
                u = div(seq_lens_ref[first_req + r] - 1, GROUP)
                num_pages = div(u + groups_per_page - 1, groups_per_page)

                def add(j, count):
                    items[0, count] = r
                    items[1, count] = j
                    return count + 1

                count = lax.fori_loop(0, num_pages, add, count)
                upper = jnp.where(out_row == r, u, upper)
                return count, upper, jnp.maximum(upper_max, u)

            count, upper, upper_max = lax.fori_loop(
                0,
                n,
                enumerate_pages,
                (jnp.int32(0), jnp.zeros((rows, 1), jnp.int32), jnp.int32(0)),
            )

            tile_row = lax.broadcasted_iota(
                jnp.int32, (DECODE_ROWS, groups_per_page), 0
            )

            def score(k, slot):
                r = items[0, k]
                at = pl.multiple_of(r * heads, heads)
                s = lax.dot_general(
                    q8_buf[pl.ds(at, heads), :],
                    keys_t(slot),
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                s = jnp.maximum(s, 0.0) * w_buf[pl.ds(at, heads), :]
                col = pl.multiple_of(items[1, k] * groups_per_page, groups_per_page)
                # Aligned 8-row read-modify-write of row `r`.
                base = pl.multiple_of(div(r, DECODE_ROWS) * DECODE_ROWS, DECODE_ROWS)
                window = (pl.ds(base, DECODE_ROWS), pl.ds(col, groups_per_page))
                scores[window] = jnp.where(
                    tile_row == mod(r, DECODE_ROWS),
                    scaled(jnp.sum(s, axis=0, keepdims=True), slot),
                    scores[window],
                )

            # Within the budget every visible group is kept: no scores.
            @pl.when(upper_max > budget)
            def _():
                prep(t0, n, positions)
                stream(lambda k: first_req + items[0, k], count, score)

            finish(t0, n, upper, upper_max)

    elif mode == "verify":
        win = window_rows(verify_q)
        parts = win // DECODE_ROWS  # 8-row parts of a window
        per_block = rows // win
        r0 = first_req + pl.program_id(0) * per_block
        n_req = jnp.minimum(per_block, end_req - r0)
        if part == "all":
            mine = n_req > 0
        else:
            # Blocks past the segment read a token in range, unused.
            token = jnp.minimum(cu_ref[jnp.minimum(r0, num_slots)], num_tokens - 1)
            to_sc = segment_ref[2 + indexpool_sc.META_HEAD + token] >= 0
            mine = (n_req > 0) & (to_sc if part == "sc_keys" else ~to_sc)

        @pl.when(mine)
        def _():
            token_row = lax.broadcasted_iota(jnp.int32, (DECODE_ROWS, 1), 0)
            out_row = lax.broadcasted_iota(jnp.int32, (rows, 1), 0)

            def first_token(i):
                return cu_ref[r0 + i]

            def first_pos(i):
                return seq_lens_ref[r0 + i] - verify_q

            def own_rows(i):
                """Request `i`'s window rows of the block."""
                return pl.ds(pl.multiple_of(i * win, DECODE_ROWS), verify_q)

            def q_copy(i):
                return pltpu.make_async_copy(
                    q_hbm.at[pl.ds(first_token(i), verify_q)],
                    q_buf.at[own_rows(i)],
                    sems.at[0],
                )

            def load():
                def start(i, carry):
                    q_copy(i).start()
                    return carry

                def wait(i, carry):
                    q_copy(i).wait()
                    return carry

                lax.fori_loop(0, n_req, start, None)
                lax.fori_loop(0, n_req, wait, None)

            # Items: every page of each request's last token; the rows' uppers.
            def enumerate_pages(i, carry):
                count, upper, upper_max = carry
                last = div(seq_lens_ref[r0 + i] - 1, GROUP)
                num_pages = div(last + groups_per_page - 1, groups_per_page)

                def add(j, count):
                    items[0, count] = i
                    items[1, count] = j if pages == 1 else j * pages
                    return count + 1

                num_items = (
                    num_pages if pages == 1 else div(num_pages + pages - 1, pages)
                )
                count = lax.fori_loop(0, num_items, add, count)
                j = out_row - i * win
                live = (j >= 0) & (j < verify_q)
                upper = jnp.where(live, div(first_pos(i) + j, GROUP), upper)
                return count, upper, jnp.maximum(upper_max, last)

            count, upper, upper_max = lax.fori_loop(
                0,
                n_req,
                enumerate_pages,
                (jnp.int32(0), jnp.zeros((rows, 1), jnp.int32), jnp.int32(0)),
            )
            win_sub = win * heads

            def score(k, slot):
                i = items[0, k]
                at = pl.multiple_of(i * win_sub, win_sub)
                s = lax.dot_general(
                    q8_buf[pl.ds(at, win_sub), :],
                    keys_t(slot),
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                s = jnp.maximum(s, 0.0) * w_buf[pl.ds(at, win_sub), :]
                width = pages * groups_per_page
                s = scaled(jnp.sum(s.reshape(win, heads, width), axis=1), slot, pages)
                col = pl.multiple_of(items[1, k] * groups_per_page, groups_per_page)
                row = pl.multiple_of(i * win, DECODE_ROWS)
                scores[pl.ds(row, win), pl.ds(col, width)] = s

            # Within the budget every visible group is kept: no scores.
            @pl.when(upper_max > budget)
            def _():
                if parts == 1:
                    num_parts, part_token = n_req, first_token

                    def part_pos(b):
                        return first_pos(b) + token_row

                else:
                    # Part `b`: rows `8 (b % parts)..` of request `b // parts`.
                    num_parts = n_req * parts

                    def part_token(b):
                        return first_token(div(b, parts)) + mod(b, parts) * DECODE_ROWS

                    def part_pos(b):
                        return (
                            first_pos(div(b, parts))
                            + mod(b, parts) * DECODE_ROWS
                            + token_row
                        )

                prep(
                    None,
                    None,
                    part_pos,
                    num_parts=num_parts,
                    part_token=part_token,
                    load=load,
                )
                stream(lambda k: r0 + items[0, k], count, score, pages)

            if part == "sc_keys":
                # Their keys, for the SparseCores' selection: `win` rows a
                # request, as VMEM rows go in 8s, one request after the
                # other, so that the rows past a window are rewritten by the
                # next request's.
                @pl.when(upper_max > budget)
                def _():
                    _to_keys(scores, upper, div(upper_max, 128) + 1)

                    def key_copy(i, carry):
                        cp = pltpu.make_async_copy(
                            scores.at[pl.ds(pl.multiple_of(i * win, 8), win)],
                            words_hbm.at[
                                pl.ds(first_token(i), win),
                                0,
                                pl.ds(0, scores.shape[1]),
                            ],
                            sems.at[1],
                        )
                        cp.start()
                        cp.wait()
                        return carry

                    lax.fori_loop(0, n_req, key_copy, None)

                return

            def out_copy(i):
                return pltpu.make_async_copy(
                    out_buf.at[own_rows(i)],
                    words_hbm.at[pl.ds(first_token(i), verify_q)],
                    sems.at[1],
                )

            def write():
                def start(i, carry):
                    out_copy(i).start()
                    return carry

                def wait(i, carry):
                    out_copy(i).wait()
                    return carry

                lax.fori_loop(0, n_req, start, None)
                lax.fori_loop(0, n_req, wait, None)

            finish(None, None, upper, upper_max, write=write)

    else:
        req = first_req + pl.program_id(0)

        @pl.when(req < end_req)
        def _():
            t_start = cu_ref[req]
            q_len = cu_ref[req + 1] - t_start
            p_first = seq_lens_ref[req] - q_len
            token_row = lax.broadcasted_iota(jnp.int32, (DECODE_ROWS, 1), 0)

            def block(t0, n):
                pos0 = p_first + (t0 - t_start)
                upper_max = div(pos0 + n - 1, GROUP)
                num_pages = div(upper_max + groups_per_page - 1, groups_per_page)
                if part == "all":
                    mine = True
                else:
                    to_sc = segment_ref[2 + indexpool_sc.META_HEAD + t0] >= 0
                    mine = to_sc if part == "sc_keys" else jnp.logical_not(to_sc)

                def score(k, slot):
                    s = lax.dot_general(
                        q8_buf[...],
                        keys_t(slot),
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    s = jnp.maximum(s, 0.0) * w_buf[...]
                    s = jnp.sum(s.reshape(rows, heads, groups_per_page), axis=1)
                    s = scaled(s, slot)
                    col = pl.multiple_of(k * groups_per_page, groups_per_page)
                    scores[:, pl.ds(col, groups_per_page)] = s

                # Within the budget every visible group is kept: no scores.
                @pl.when(mine & (upper_max > budget))
                def _():
                    prep(t0, n, lambda i: pos0 + i * DECODE_ROWS + token_row)

                    def add(j, carry):
                        items[1, j] = j
                        return carry

                    lax.fori_loop(0, num_pages, add, None)
                    stream(lambda k: req, num_pages, score)

                pos = pos0 + lax.broadcasted_iota(jnp.int32, (rows, 1), 0)

                @pl.when(mine)
                def _():
                    if part == "sc_keys":
                        # Their keys, for the SparseCores' selection: the
                        # whole block, as VMEM rows go in 8s. Rows past the
                        # request's end hold the next request's first tokens,
                        # which its own blocks write later.
                        _to_keys(scores, div(pos, GROUP), div(upper_max, 128) + 1)
                        cp = pltpu.make_async_copy(
                            scores,
                            words_hbm.at[pl.ds(t0, rows), 0, pl.ds(0, scores.shape[1])],
                            sems.at[1],
                        )
                        cp.start()
                        cp.wait()
                    else:
                        finish(t0, n, div(pos, GROUP), upper_max)

            def blocks(lo, hi):
                """Blocks of up to `rows` tokens from `lo` to `hi`."""

                def step(b, carry):
                    t0 = lo + b * rows
                    block(t0, jnp.minimum(rows, hi - t0))
                    return carry

                count = div(jnp.maximum(hi - lo, 0) + rows - 1, rows)
                lax.fori_loop(0, count, step, None)

            t_end = t_start + q_len
            if split is None:
                blocks(t_start, t_end)
            else:
                for r in range(2):
                    lo = jnp.maximum(t_start, segment_ref[split + 2 * r])
                    blocks(lo, jnp.minimum(t_end, segment_ref[split + 2 * r + 1]))


def _sparse_core_rows(
    seq_lens,
    query_start_loc,
    distribution,
    *,
    tokens: int,
    prefill_rows: int,
    verify_rows: int | None,
    budget: int,
    share: int,
    window_rows: int = DECODE_ROWS,
    prefill_share: int | None = None,
) -> jax.Array:
    """The SparseCores' rows (`indexpool_sc.select_words` meta): the tokens of
    the first `share / 16` of the verify blocks (`verify_rows // window_rows`
    requests each, with `verify_rows`), and of the prefill blocks (one
    request's `prefill_rows` tokens) that select and start in the first
    `share / 16` of the prefill tokens (`prefill_share / 16`, by default
    `share`)."""
    num_slots = seq_lens.shape[0]
    cu = query_start_loc
    t = jnp.arange(tokens, dtype=jnp.int32)[:, None]
    # Each token's request, as a `[T, S]` mask: on a v6e XLA made it one
    # fusion, where a search took a loop (observed).
    slot = jnp.arange(num_slots, dtype=jnp.int32)[None, :]
    starts, ends = cu[None, :num_slots], cu[None, 1:]
    in_req = (starts <= t) & (t < ends)
    first_prefill = distribution[0] if verify_rows is None else distribution[1]
    sc = (slot >= first_prefill) & (slot < distribution[2])
    if verify_rows is not None:
        per_block = verify_rows // window_rows
        num_blocks = (distribution[1] - distribution[0] + per_block - 1) // per_block
        block = (slot - distribution[0]) // per_block
        sc_verify = (slot >= distribution[0]) & (slot < distribution[1])
        sc |= sc_verify & (block < num_blocks * share // 16)
    else:
        sc_verify = jnp.zeros_like(slot, dtype=bool)

    def of_req(x, mask=in_req):
        return jnp.sum(jnp.where(mask, x, 0), axis=1, keepdims=True)

    start = of_req(starts)
    q_len = of_req(ends - starts)
    p_first = of_req(seq_lens[None, :]) - q_len
    i = t - start
    b = i // prefill_rows
    n = jnp.minimum(prefill_rows, q_len - b * prefill_rows)
    upper_max = (p_first + b * prefill_rows + n - 1) // GROUP
    t_first, t_end = cu[first_prefill], cu[distribution[2]]
    if prefill_share is None:
        prefill_share = share
    sc_end = t_first + (t_end - t_first) * prefill_share // 16
    prefill_mine = (start + b * prefill_rows < sc_end) & (upper_max > budget)
    is_verify = of_req(sc_verify.astype(jnp.int32)) > 0
    mine = (of_req(sc.astype(jnp.int32)) > 0) & (is_verify | prefill_mine)
    upper = jnp.where(mine, (p_first + i) // GROUP, -1)[:, 0]
    t = t[:, 0]
    end = jnp.max(jnp.where(upper >= 0, t + 1, 0))
    first = jnp.minimum(jnp.min(jnp.where(upper >= 0, t, tokens)), end)
    head = (
        jnp.zeros((indexpool_sc.META_HEAD,), jnp.int32)
        .at[:2]
        .set(jnp.stack([first, end]))
    )
    return jnp.concatenate([head, upper.astype(jnp.int32)])


def _windows_in_rows(cu: jax.Array, segment: jax.Array, lo, hi) -> jax.Array:
    """`[2]` int32 first and end request of `segment` (`first, end`) with a
    row in `[lo, hi)`: a run of requests, empty (`first, first`) if none."""
    reqs = jnp.arange(cu.shape[0] - 1, dtype=jnp.int32)
    overlap = (
        (reqs >= segment[0]) & (reqs < segment[1]) & (cu[1:] > lo) & (cu[:-1] < hi)
    )
    any_ = jnp.any(overlap)
    first = jnp.where(any_, jnp.argmax(overlap).astype(jnp.int32), segment[0])
    last = (reqs.shape[0] - 1 - jnp.argmax(overlap[::-1])).astype(jnp.int32)
    end = jnp.where(any_, last + 1, segment[0])
    return jnp.stack([first, end]).astype(jnp.int32)


def select_groups(
    query: jax.Array,
    head_weights: jax.Array,
    pool_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    *,
    theta: float,
    group_topk: int,
    prefill_rows: int | None = None,
    verify_q_len: int | None = None,
    verify_rows: int | None = None,
    verify_pages: int = 1,
    sparse_core_share: int = 0,
    sparse_core_single_buffer: bool = False,
    sparse_core_min_tokens: int = 256,
    num_bufs: int = 4,
    interpret: bool = False,
    row_ranges: jax.Array | None = None,
    split_verify: bool = False,
) -> jax.Array:
    """`[T, 1, W]` int32 group bits of each token's attended groups (rows
    past the scheduled tokens are left unwritten).

    Args:
        query: `[T, H, 128]` bf16 `query_projection(q_c)`.
        head_weights: `[T, H]` `head_weight_projection(hidden)`.
        pool_cache: `[pages, page_size // 4, 128]` bf16, or an FP8 pool
            (`update_pool`), this step's groups already pooled.
        seq_lens, block_tables, query_start_loc, distribution: the MLA
            layers' attention metadata.
        theta: RoPE base.
        group_topk: Upstream `compressed_indexer_group_topk`; the best
            `group_topk - 1` groups are kept plus the own group.
        prefill_rows: Tokens per prefill block, a multiple of 8. By default
            128, or 64 for very long contexts.
        verify_q_len: With speculative decoding, the tokens of a full verify
            window, at most 16: the requests from `distribution[0]` to
            `distribution[1]` are such windows, and `verify_rows // win` of
            them share a block (`win = window_rows(verify_q_len)` rows each)
            instead of taking one each. Without it they go with the
            prefills.
        verify_rows: Rows of a verify block, a multiple of `win`. By default
            `win` for each window the step's tokens can hold, at most 64: a
            block's selection costs nearly as much for its idle rows as for
            its windows' (one window at 32k context on a v6e: 64 rows 41 us,
            16 rows 33 us).
        verify_pages: Pages a verify block's stream fetches and scores at a
            time: fewer loop steps for the same scores. At most a divisor of
            the pages per request.
        sparse_core_share: Sixteenths of the prefill tokens whose blocks the
            SparseCores select, where the chip has them and the step has
            `sparse_core_min_tokens` tokens: a first call scores those blocks,
            and the SparseCores select them while the TensorCore makes the
            other words. In xprof traces on a v6e, they overlap only with
            `--xla_tpu_rerun_latency_hiding_scheduler_post_sc_assignment`.
        sparse_core_min_tokens: The fewest tokens of a step that splits.
        sparse_core_single_buffer: Past the contexts where a subcore holds
            two rows of keys, let it hold one (`indexpool_sc.select_words`)
            instead of leaving every block to the TensorCore.
        row_ranges: `[4]` int32 `lo, hi` of two token ranges: the prefill
            tokens outside them are left unwritten (another chip selects
            them), and the TensorCore selects the rest (the SparseCores take
            verify blocks only).
        split_verify: With `row_ranges`, select only the verify windows
            that have a row in them as well, on the TensorCore: one call for
            each range's windows. A window across two chips' ranges is
            selected on both.
    """
    tokens, heads, _ = query.shape
    num_slots = seq_lens.shape[0]
    pages_per_seq = block_tables.shape[0] // num_slots
    fp8 = pool_cache.dtype == jnp.int8
    groups_per_page = pool_groups(pool_cache.shape[1], pool_cache.dtype.itemsize)
    if groups_per_page % 128:
        raise ValueError(
            f"page size {groups_per_page * GROUP} must be a multiple of 512"
        )
    if heads % 16:
        raise ValueError(f"{heads} indexer heads; need a multiple of 16")
    num_groups = pages_per_seq * groups_per_page
    width = mask_words(num_groups)
    # Verify items of `item_pages` pages end within the scores' columns.
    item_pages = max(1, verify_pages)
    while pages_per_seq % item_pages:
        item_pages //= 2
    budget = min(group_topk - 1, num_groups)
    columns = -(-num_groups // 128) * 128 + 128
    if prefill_rows is None:
        # Prefill blocks of 128 tokens spread the selection passes' loop
        # overhead over twice the rows of 64: 357 instead of 447 us for 1024
        # tokens at 8k context on a v6e (256 gain nothing more). Very long
        # contexts keep 64 rows, so the f32 scores scratch stays within a
        # quarter of the kernel's VMEM.
        limit = scoped_vmem_limit(interpret=interpret)
        fits = limit is None or 128 * columns * 4 <= limit // 4
        prefill_rows = 128 if fits else 64
    # Rows past the last token are read by the last block of a request.
    decode_rows = -(-min(num_slots, tokens) // DECODE_ROWS) * DECODE_ROWS
    # The most verify windows a step can hold (a prefill request takes a
    # token or more).
    windows = num_slots
    if verify_q_len is not None:
        windows = min(num_slots, max(1, tokens // verify_q_len))
    if verify_q_len is not None and not 1 <= verify_q_len <= 2 * DECODE_ROWS:
        raise ValueError(f"verify windows of {verify_q_len} tokens exceed 16 rows")
    win = window_rows(verify_q_len or 1)
    if verify_rows is None:
        verify_rows = win * min(64 // win, windows)
    if prefill_rows % DECODE_ROWS or verify_rows % win:
        raise ValueError(
            f"block rows must be multiples of {DECODE_ROWS} (verify: {win})"
        )
    pad = max(prefill_rows, decode_rows)
    # The decode call makes the words in HBM, where the MLA kernel reads them.
    words = None
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    decode_end = distribution[0]
    common = (
        jnp.asarray(rope_inv_freq(theta)),
        jnp.asarray(hadamard_signs(), jnp.bfloat16),
        # In HBM, as in `update_pool`: the kernel reads the selected pages.
        pltpu.with_memory_space_constraint(pool_cache, pltpu.HBM),
    )

    def cost(queries: int, pool_reads: int) -> pl.CostEstimate:
        """Upper bounds: each query scores every group of a request's pages,
        and each of `pool_reads` queries or blocks of queries reads them;
        each query's heads are rotated (a cos and a sin per lane) and go
        through the Hadamard matmul."""
        per_query = heads * (2 * DIM * DIM + num_groups * (2 * DIM + 3))
        row_bytes = nbytes(query, head_weights) // tokens + width * 4  # and words
        page_bytes = nbytes(pool_cache) // pool_cache.shape[0]
        return estimate(
            flops=queries * per_query,
            transcendentals=queries * heads * 2 * DIM,
            bytes_accessed=pool_reads * pages_per_seq * page_bytes
            + queries * row_bytes
            + nbytes(seq_lens, block_tables, query_start_loc, *common[:2]),
        )

    decodes = min(num_slots, tokens)
    prefill_start = decode_end if verify_q_len is None else distribution[1]
    sc_info = (
        sparse_core_info("the TensorCore selects every IndexPool block")
        if sparse_core_share and tokens >= sparse_core_min_tokens and not interpret
        else None
    )
    if row_ranges is not None and (verify_q_len is None or split_verify):
        sc_info = None
    if sc_info is not None:
        lane_keys = 32 * sc_info.num_lanes
        buffers = 1 if sparse_core_single_buffer else 2
        if not indexpool_sc.fits(
            -(-columns // lane_keys) * lane_keys, width, tokens, sc_info, buffers
        ):
            # Past about 125k tokens of context two rows of keys per subcore
            # don't fit (one does up to about 240k): the TensorCore selects
            # every block.
            sc_info = None
    sc_table = None
    verify_segment = jnp.stack([decode_end, distribution[1]])
    prefill_segment = jnp.stack([prefill_start, distribution[2]])
    per_block = verify_rows // win
    verify = ("verify", verify_rows, pl.cdiv(windows, per_block), per_block)
    prefill = ("prefill", prefill_rows, min(num_slots, tokens), 1)
    # (mode, rows, grid, requests per block, segment, part)
    calls = []
    if sc_info is not None:
        sc_table = _sparse_core_rows(
            seq_lens,
            query_start_loc,
            distribution,
            tokens=tokens,
            prefill_rows=prefill_rows,
            verify_rows=None if verify_q_len is None else verify_rows,
            window_rows=win,
            budget=budget,
            share=sparse_core_share,
            prefill_share=None if row_ranges is None else 0,
        )
        verify_segment = jnp.concatenate([verify_segment, sc_table])
        prefill_segment = jnp.concatenate([prefill_segment, sc_table])
        # First, so that the SparseCores start early.
        if verify_q_len is not None:
            calls.append((*verify, verify_segment, "sc_keys"))
        if row_ranges is None:
            calls.append((*prefill, prefill_segment, "sc_keys"))
    split = None
    if row_ranges is not None:
        split = prefill_segment.shape[0]
        prefill_segment = jnp.concatenate(
            [prefill_segment, row_ranges.astype(jnp.int32)]
        )
    rest = "all" if sc_info is None else "tc_rest"
    calls.append(
        (
            "decode",
            decode_rows,
            1,
            num_slots,
            jnp.stack([jnp.int32(0), decode_end]),
            "all",
        )
    )
    if verify_q_len is not None and split_verify and row_ranges is not None:
        for lo, hi in ((row_ranges[0], row_ranges[1]), (row_ranges[2], row_ranges[3])):
            calls.append(
                (
                    *verify,
                    _windows_in_rows(query_start_loc, verify_segment, lo, hi),
                    rest,
                )
            )
    elif verify_q_len is not None:
        calls.append((*verify, verify_segment, rest))
    calls.append((*prefill, prefill_segment, rest))
    keys = sc_words = None
    last_keys = max((i for i, c in enumerate(calls) if c[5] == "sc_keys"), default=-1)
    for index, (mode, rows, grid, requests, segment, part) in enumerate(calls):
        decode = mode == "decode"
        previous = keys if part == "sc_keys" else words
        aliased = () if previous is None else (previous,)
        if part == "sc_keys":
            assert sc_info is not None
            # Rows of keys for whole vectors of the SparseCores' words, and
            # for the rows a block's last request writes past its end.
            gk = -(-columns // (32 * sc_info.num_lanes)) * (32 * sc_info.num_lanes)
            out_shape = pltpu.HBM((tokens + pad, 1, gk), jnp.float32)
        else:
            out_shape = pltpu.HBM((tokens, 1, width), jnp.int32)
        max_items = requests * pages_per_seq
        out = pl.pallas_call(
            functools.partial(
                _select_kernel,
                mode=mode,
                rows=rows,
                budget=budget,
                weight_scale=heads**-0.5 * DIM**-0.5,
                verify_q=verify_q_len or 0,
                part=part,
                aliased=bool(aliased),
                split=split if mode == "prefill" else None,
                pages=item_pages if mode == "verify" else 1,
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=4,
                grid=(grid,),
                in_specs=[hbm, vmem, vmem, vmem, hbm] + [hbm] * len(aliased),
                out_specs=hbm,
                scratch_shapes=[
                    pltpu.VMEM((rows, heads, DIM), jnp.bfloat16),
                    pltpu.VMEM((rows * heads, DIM), jnp.bfloat16),
                    pltpu.VMEM((rows * heads, 1), jnp.float32),
                    pltpu.VMEM(
                        (
                            num_bufs,
                            (item_pages if mode == "verify" else 1) * groups_per_page,
                            DIM,
                        ),
                        pool_cache.dtype,
                    ),
                    pltpu.VMEM((rows, columns), jnp.float32),
                    pltpu.VMEM((rows, 1, width), jnp.int32),
                    pltpu.SMEM((2, max_items), jnp.int32),
                    pltpu.SemaphoreType.DMA((2 + num_bufs,)),
                    pltpu.VMEM((tokens + pad, heads), jnp.float32),
                    *(
                        [
                            pltpu.VMEM(
                                (
                                    num_bufs,
                                    (item_pages if mode == "verify" else 1)
                                    * SCALE_ROWS,
                                    DIM,
                                ),
                                jnp.int8,
                            )
                        ]
                        if fp8
                        else []
                    ),
                ],
            ),
            out_shape=out_shape,
            input_output_aliases={9: 0} if aliased else {},
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=scoped_vmem_limit(interpret=interpret),
            ),
            interpret=pltpu.InterpretParams() if interpret else False,
            # A verify block reads each of its requests' pages once.
            cost_estimate=cost(decodes, decodes)
            if decode
            else cost(tokens - decodes, decodes)
            if mode == "verify"
            else cost(tokens - decodes, pl.cdiv(tokens - decodes, rows)),
            name=f"hy4_flash_indexpool_select_{mode}"
            + ("" if part == "all" else f"_{part}"),
        )(
            seq_lens,
            block_tables,
            query_start_loc,
            segment.astype(jnp.int32),
            query,
            head_weights,
            *common,
            *aliased,
        )
        if part != "sc_keys":
            words = out
            continue
        keys = out
        if index == last_keys:
            assert sc_info is not None and sc_table is not None
            sc_words = indexpool_sc.select_words(
                keys, sc_table, width=width, budget=budget, sc_info=sc_info
            )
    if sc_table is not None:
        assert sc_words is not None
        rows_sc = sc_table[indexpool_sc.META_HEAD :] >= 0
        words = jnp.where(rows_sc[:, None, None], sc_words, words)
    return words
