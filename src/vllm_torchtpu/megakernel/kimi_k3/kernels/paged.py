# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""The serving step of the Kimi K3 decode megakernel over vLLM's unified pools.

vLLM keeps each MLA layer's latent pages in its unified pools (``[blocks, 128,
2, 640]`` bf16, token ``t`` of a block at ``[t // 2, t % 2]``; FP8 packs 512
tokens), each DCP rank holding its share of every sequence's pages, and the
KDA state in per-request slots. Two pieces serve it:

* :func:`decode_paged` -- one decode step for ``batch_size`` rows: gathers the
  rows' KDA slots, runs the fused decoder with the pools as read-only
  operands (``decode_local``), scatters the KDA rows back and commits the new
  latent rows with :func:`commit_latent_rows` (and, for Kimi-K3.1, the rows'
  index keys into its block-major index cache with
  :func:`commit_index_keys`). The fused decoder communicates across devices,
  and XLA copies every operand such a kernel updates in place (a full copy of
  the pools per step), so the only in-place pool update is the separate,
  non-communicating commit.
* :func:`commit_latent_rows` -- writes each row's new latent on the rank that
  owns its position; :func:`commit_index_keys` does the same for Kimi-K3.1's
  index keys, in their own cache.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu

from vllm_torchtpu.megakernel.kimi_k3.config import active as _config
from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_cache, dsa_decode, mla_dcp
from vllm_torchtpu.megakernel.kimi_k3.kernels.decode_megakernel import (
    MLA_LAYERS,
    decode_local,
    kda_inplace_writes,
    layer_major_handoff,
)

# Sequences whose tiles are in flight at once in the sequence-pass cache commit.
SEQUENCE_PASS_SLOTS = 4
# Attention DP2 verifies (requests, rows per sequence) whose fused cache commit also stores the select's seeds
# (_commit_latent_rows_fused's ``seeds``), not XLA ops after it.
SEED_STORE_IN_COMMIT_SHAPES = ((2, 8), (4, 4), (8, 4), (16, 4), (24, 4), (32, 4))


def latent_rows_from_handoff(new_keys):
    """``[batch, M, 640]`` latent rows from a DCP decoder's handoff (packed in
    new-key rows 0..2, see ``decode_megakernel.mla``)."""
    return jnp.concatenate((new_keys[:, :, 0], new_keys[:, :, 1], new_keys[:, :, 2, :128]), axis=-1)


def _commit_latent_rows_fused(pools, rows, positions, blocks, owned, pool_map, index_keys=None, tile_passes=False,
                              tile_rows=False, sequence_rows=None, layer_runs=False, word_merges=False, seeds=None,
                              layer_major=False):
    """Alias all unified pools in one non-communicating cache commit.

    Overlap the layers' native-tile reads. Retire all writes before
    advancing to the next token so rows sharing a tile preserve each other.
    ``index_keys``: Kimi-K3.1's ``(index_cache, key_bytes, exponents)``
    (:func:`dsa_cache.commit_index_rows`), committed in the same row loop,
    each row's key tile and its page's scale tile updated and retired like
    the latent tiles; returns ``(pools, index_cache)`` then.
    ``tile_rows`` (with ``index_keys``): each latent tile's owned rows together, with
    their index keys, in one read and one write of each latent, key and scale tile.
    The rows still apply in batch order and tiles are disjoint, so the bytes are the
    row loop's.
    ``sequence_rows`` (with ``index_keys``): rows come in sequences of that
    many consecutive tokens (1: plain decode); see ``commit_sequences``.
    ``seeds`` (with ``index_keys``): also store the select's seeds where :func:`dsa_cache.store_select_seeds`
    does, after every row's commit.
    ``layer_runs`` (with ``sequence_rows``): a piece's key tiles and scale tiles move in one
    copy each over the layers (a block's layers lie together in the index cache).
    ``word_merges`` (with ``sequence_rows`` 4 and 8-bit pools): the sequence passes merge a sequence's
    latent, key and exponent bytes into their tiles as 32-bit words, from layer-major new rows (the same
    bytes). ``layer_major`` (with ``word_merges``): ``rows``, ``key_bytes`` and ``exponents`` come
    layer-major already.
    """
    if layer_major and not word_merges:
        raise ValueError("only the word merges read layer-major rows")
    layers, batch = rows.shape[:2] if layer_major else rows.shape[1::-1]
    packing, dtype = pools[0].shape[-2], pools[0].dtype
    page_tokens = pools[0].shape[-3] * packing
    tile_tokens = 8 * packing
    metadata = jnp.stack((positions[:batch], blocks, owned.astype(jnp.int32)))
    count = len(pools)
    scale_rows = dsa_cache.SCALE_ROWS
    index_cache = key_bytes = None
    rolled = tile_passes and index_keys is not None
    if index_keys is not None:
        index_cache, key_bytes, exponents = index_keys
        if index_cache.shape[2] - scale_rows != page_tokens or index_cache.shape[1] != layers:
            raise ValueError("the index cache's pages must match the latent pages")
        # Row 3 + m holds each row's MLA layer m exponent byte.
        metadata = jnp.concatenate((metadata, exponents.astype(jnp.int32) if layer_major
                                    else exponents[:batch].astype(jnp.int32).T))
    if tile_rows:
        if index_cache is None or tile_passes or tile_tokens != scale_rows:
            raise ValueError("tile_rows commits index keys whose tiles hold the latent tiles' tokens")
        size = index_cache.shape[0]
        if any(pools[i].shape[0] != size for i in pool_map):
            raise ValueError("tile_rows needs the pools' and the index cache's block counts equal")
        # Row 3 + layers marks each owned row that is the first of its tile.
        target = jnp.where(blocks < 0, blocks + size, blocks)
        tile = positions[:batch] // tile_tokens
        order = jnp.arange(batch)
        shared = ((target[:, None] == target[None, :]) & (tile[:, None] == tile[None, :])
                  & owned[None, :] & (order[None, :] < order[:, None]))
        lead = owned & ~jnp.any(shared, axis=1)
        metadata = jnp.concatenate((metadata, lead[None].astype(jnp.int32)))
    seeded = seeds is not None
    if seeded and index_keys is None:
        raise ValueError("seeds are stored in the index cache the commit takes")
    sequenced = sequence_rows is not None
    if layer_runs and not sequenced:
        raise ValueError("layer_runs copies the sequence passes' index tiles")
    if word_merges and not (sequence_rows == packing == 4 and scale_rows % 4 == 0 and page_tokens <= 4 * 128):
        raise ValueError("word_merges takes a sequence's four rows as one word of the 8-bit tiles")
    if sequenced:
        if index_keys is None or tile_passes or tile_rows or batch % sequence_rows:
            raise ValueError("sequence passes commit whole sequences with their index keys")
        # Row 3 + layers: whether every sequence holding an owned row has consecutive positions and
        # no two sequences' owned rows share a block, so sequences touch disjoint tiles.
        size = min(min(pool.shape[0] for pool in pools), index_cache.shape[0])
        sequence = jnp.arange(batch) // sequence_rows
        steps = positions[:batch].reshape(-1, sequence_rows)
        by_sequence = owned.reshape(-1, sequence_rows).any(axis=1)
        consecutive = jnp.all(~by_sequence[:, None] | (steps[:, 1:] == steps[:, :-1] + 1))
        valid = jnp.all(~owned | (blocks >= 0) & (blocks < size))
        clash = jnp.any(owned[:, None] & owned[None, :] & (sequence[:, None] != sequence[None, :])
                        & (blocks[:, None] == blocks[None, :]))
        fast = consecutive & valid & ~clash
        metadata = jnp.concatenate((metadata, jnp.broadcast_to(fast.astype(jnp.int32), (1, batch))))

    def kernel(meta, values, *refs):
        if sequenced:
            sequence_scratch, refs = refs[-4:], refs[:-4]
        if seeded:  # after the input index cache
            seeds_ref, refs = refs[count + 2], refs[: count + 2] + refs[count + 3:]
        if index_keys is not None:
            keys, refs = refs[0], refs[1:]
            outputs, cache = refs[count + 1:2 * count + 1], refs[2 * count + 1]
            key_tiles, scale_tiles, index_semaphores = refs[-5:-2]
        else:
            outputs = refs[count:2 * count]
        tiles, semaphores = refs[-2:]

        def put_byte(word, row, at, news, layer):
            """``word_merges``: ``word`` (a word row of an 8-bit tile) with token ``at``'s byte from new
            row ``row`` (byte ``row % 4`` of the word row ``row // 4`` of the layer-major ``news``)."""
            new = news.bitcast(jnp.uint32)[layer, pl.ds(row // 4, 1)]
            byte = (at % 4 * 8).astype(jnp.uint32)
            moved = jnp.left_shift(jnp.right_shift(new, (row % 4 * 8).astype(jnp.uint32)) & jnp.uint32(255), byte)
            return (word & ~jnp.left_shift(jnp.uint32(255), byte)) | moved

        def commit_index_row(row, position, block):
            size = cache.shape[0]
            target = jnp.where(block < 0, block + size, block)
            slot = position % page_tokens
            first = pl.multiple_of(slot // scale_rows * scale_rows, scale_rows)

            def key_copy(layer, reading):
                tile, rows_ = key_tiles.at[layer], cache.at[target, layer, pl.ds(first, scale_rows)]
                return tpu.make_async_copy(*((rows_, tile) if reading else (tile, rows_)),
                                           index_semaphores.at[0, layer])

            def scale_copy(layer, reading):
                tile, rows_ = scale_tiles.at[layer], cache.at[target, layer, pl.ds(page_tokens, scale_rows)]
                return tpu.make_async_copy(*((rows_, tile) if reading else (tile, rows_)),
                                           index_semaphores.at[1, layer])

            @pl.when((target >= 0) & (target < size))
            def commit():
                for layer in range(layers):
                    key_copy(layer, True).start()
                    scale_copy(layer, True).start()
                shape = (scale_rows, 128)
                tile_row = jax.lax.broadcasted_iota(jnp.int32, shape, 0)
                lane = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
                for layer in range(layers):
                    key_copy(layer, True).wait()
                    scale_copy(layer, True).wait()
                    if word_merges:
                        words, at = key_tiles.at[layer].bitcast(jnp.uint32), slot % scale_rows
                        words[pl.ds(at // 4, 1)] = put_byte(words[pl.ds(at // 4, 1)], row, at, keys, layer)
                    else:
                        key_tiles[layer] = jnp.where(tile_row == slot % scale_rows, keys[pl.ds(row, 1), layer, :],
                                                     key_tiles[layer].astype(jnp.int32)).astype(jnp.uint8)
                    scale_tiles[layer] = jnp.where((tile_row == slot // 128) & (lane == slot % 128),
                                                   meta[3 + layer, row],
                                                   scale_tiles[layer].astype(jnp.int32)).astype(jnp.uint8)
                    key_copy(layer, False).start()
                    scale_copy(layer, False).start()
                for layer in range(layers):
                    key_copy(layer, False).wait()
                    scale_copy(layer, False).wait()

        def store_seeds():
            """dsa_cache.store_select_seeds' bytes: seed byte k of layer m's lane r in row SCALE_ROWS - SEED_ROWS + k
            of the null block's scale tile of layer m."""
            def scale_copy(layer, reading):
                tile, rows_ = scale_tiles.at[layer], cache.at[0, layer, pl.ds(page_tokens, scale_rows)]
                return tpu.make_async_copy(*((rows_, tile) if reading else (tile, rows_)), index_semaphores.at[1, layer])

            for layer in range(layers):
                scale_copy(layer, True).start()
            tile_row = jax.lax.broadcasted_iota(jnp.int32, (scale_rows, 128), 0)
            for layer in range(layers):
                scale_copy(layer, True).wait()
                seed = seeds_ref[pl.ds(layer, 1), :]
                value = scale_tiles[layer].astype(jnp.int32)
                for k in range(dsa_cache.SEED_ROWS):
                    value = jnp.where(tile_row == scale_rows - dsa_cache.SEED_ROWS + k, (seed >> (8 * k)) & 255, value)
                scale_tiles[layer] = value.astype(jnp.uint8)
                scale_copy(layer, False).start()
            for layer in range(layers):
                scale_copy(layer, False).wait()

        def commit_tile_pass(anchor):
            """Every owned row in row ``anchor``'s tile, together: the same bytes as a row at a
            time (the rows' tokens differ), with one read and one write of each tile."""
            position, block = meta[0, anchor], meta[1, anchor]
            tile = position // tile_tokens
            taken = [(meta[2, r] != 0) & (meta[1, r] == block) & (meta[0, r] // tile_tokens == tile) for r in range(batch)]
            first = pl.multiple_of((position % page_tokens // tile_tokens) * 8, 8)
            token = (packing * jax.lax.broadcasted_iota(jnp.int32, (8, packing, 640), 0)
                     + jax.lax.broadcasted_iota(jnp.int32, (8, packing, 640), 1))
            for layer, index in enumerate(pool_map):
                size = outputs[index].shape[0]
                target = jnp.where(block < 0, block + size, block)

                @pl.when((target >= 0) & (target < size))
                def read(index=index, layer=layer, target=target):
                    tpu.make_async_copy(outputs[index].at[target, pl.ds(first, 8)],
                                        tiles.at[layer], semaphores.at[layer]).start()
            for layer, index in enumerate(pool_map):
                size = outputs[index].shape[0]
                target = jnp.where(block < 0, block + size, block)

                @pl.when((target >= 0) & (target < size))
                def update(index=index, layer=layer, target=target):
                    tpu.make_async_copy(outputs[index].at[target, pl.ds(first, 8)],
                                        tiles.at[layer], semaphores.at[layer]).wait()
                    tile_value = tiles[layer]
                    for r in range(batch):
                        tile_value = jnp.where((token == meta[0, r] % tile_tokens) & taken[r],
                                               values[r, layer][None, None, :], tile_value)
                    tiles[layer] = tile_value
                    tpu.make_async_copy(tiles.at[layer], outputs[index].at[target, pl.ds(first, 8)],
                                        semaphores.at[layer]).start()
            for layer, index in enumerate(pool_map):
                size = outputs[index].shape[0]
                target = jnp.where(block < 0, block + size, block)

                @pl.when((target >= 0) & (target < size))
                def retire(index=index, layer=layer, target=target):
                    tpu.make_async_copy(tiles.at[layer], outputs[index].at[target, pl.ds(first, 8)],
                                        semaphores.at[layer]).wait()

        def commit_index_pass(anchor):
            """Every owned row in row ``anchor``'s key tile and page, together."""
            position, block = meta[0, anchor], meta[1, anchor]
            size = cache.shape[0]
            target = jnp.where(block < 0, block + size, block)
            slot = position % page_tokens
            first = pl.multiple_of(slot // scale_rows * scale_rows, scale_rows)
            tile = position // scale_rows
            taken = [(meta[2, r] != 0) & (meta[1, r] == block) & (meta[0, r] // scale_rows == tile) for r in range(batch)]

            def key_copy(layer, reading):
                tile_ref, rows_ = key_tiles.at[layer], cache.at[target, layer, pl.ds(first, scale_rows)]
                return tpu.make_async_copy(*((rows_, tile_ref) if reading else (tile_ref, rows_)),
                                           index_semaphores.at[0, layer])

            def scale_copy(layer, reading):
                tile_ref, rows_ = scale_tiles.at[layer], cache.at[target, layer, pl.ds(page_tokens, scale_rows)]
                return tpu.make_async_copy(*((rows_, tile_ref) if reading else (tile_ref, rows_)),
                                           index_semaphores.at[1, layer])

            @pl.when((target >= 0) & (target < size))
            def commit():
                for layer in range(layers):
                    key_copy(layer, True).start()
                    scale_copy(layer, True).start()
                shape = (scale_rows, 128)
                tile_row = jax.lax.broadcasted_iota(jnp.int32, shape, 0)
                lane = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
                for layer in range(layers):
                    key_copy(layer, True).wait()
                    scale_copy(layer, True).wait()
                    key_value = key_tiles[layer].astype(jnp.int32)
                    scale_value = scale_tiles[layer].astype(jnp.int32)
                    for r in range(batch):
                        at = meta[0, r] % page_tokens
                        key_value = jnp.where((tile_row == at % scale_rows) & taken[r],
                                              keys[pl.ds(r, 1), layer, :], key_value)
                        scale_value = jnp.where((tile_row == at // 128) & (lane == at % 128) & taken[r],
                                                meta[3 + layer, r], scale_value)
                    key_tiles[layer] = key_value.astype(jnp.uint8)
                    scale_tiles[layer] = scale_value.astype(jnp.uint8)
                    key_copy(layer, False).start()
                    scale_copy(layer, False).start()
                for layer in range(layers):
                    key_copy(layer, False).wait()
                    scale_copy(layer, False).wait()

        def commit_index_pass_rolled(anchor):
            """``commit_index_pass`` with the layers in loops; ``keys`` is ``[layers, batch, 128]``."""
            position, block = meta[0, anchor], meta[1, anchor]
            size = cache.shape[0]
            target = jnp.where(block < 0, block + size, block)
            slot = position % page_tokens
            first = pl.multiple_of(slot // scale_rows * scale_rows, scale_rows)
            tile = position // scale_rows
            taken = [(meta[2, r] != 0) & (meta[1, r] == block) & (meta[0, r] // scale_rows == tile) for r in range(batch)]

            def key_copy(layer, reading):
                tile_ref, rows_ = key_tiles.at[layer], cache.at[target, layer, pl.ds(first, scale_rows)]
                return tpu.make_async_copy(*((rows_, tile_ref) if reading else (tile_ref, rows_)),
                                           index_semaphores.at[0, layer])

            def scale_copy(layer, reading):
                tile_ref, rows_ = scale_tiles.at[layer], cache.at[target, layer, pl.ds(page_tokens, scale_rows)]
                return tpu.make_async_copy(*((rows_, tile_ref) if reading else (tile_ref, rows_)),
                                           index_semaphores.at[1, layer])

            @pl.when((target >= 0) & (target < size))
            def commit():
                @pl.loop(0, layers)
                def read(layer):
                    key_copy(layer, True).start()
                    scale_copy(layer, True).start()

                shape = (scale_rows, 128)
                tile_row = jax.lax.broadcasted_iota(jnp.int32, shape, 0)
                lane = jax.lax.broadcasted_iota(jnp.int32, shape, 1)

                @pl.loop(0, layers)
                def update(layer):
                    key_copy(layer, True).wait()
                    scale_copy(layer, True).wait()
                    key_value = key_tiles[layer].astype(jnp.int32)
                    scale_value = scale_tiles[layer].astype(jnp.int32)
                    for r in range(batch):
                        at = meta[0, r] % page_tokens
                        key_value = jnp.where((tile_row == at % scale_rows) & taken[r],
                                              keys[layer, pl.ds(r, 1), :], key_value)
                        scale_value = jnp.where((tile_row == at // 128) & (lane == at % 128) & taken[r],
                                                meta[3 + layer, r], scale_value)
                    key_tiles[layer] = key_value.astype(jnp.uint8)
                    scale_tiles[layer] = scale_value.astype(jnp.uint8)
                    key_copy(layer, False).start()
                    scale_copy(layer, False).start()

                @pl.loop(0, layers)
                def retire(layer):
                    key_copy(layer, False).wait()
                    scale_copy(layer, False).wait()

        def commit_tile_rows(anchor):
            """Every owned row in row ``anchor``'s latent tile and its key tile (the same
            tokens), in batch order: each layer's latent, key and scale tile read and
            written once, all in flight together."""
            position, size = meta[0, anchor], cache.shape[0]
            target = jnp.where(meta[1, anchor] < 0, meta[1, anchor] + size, meta[1, anchor])
            tile = position // tile_tokens
            first = pl.multiple_of((position % page_tokens // tile_tokens) * 8, 8)
            key_first = pl.multiple_of(position % page_tokens // scale_rows * scale_rows, scale_rows)

            def copies(layer, index, reading):
                pairs = ((outputs[index].at[target, pl.ds(first, 8)], tiles.at[layer], semaphores.at[layer]),
                         (cache.at[target, layer, pl.ds(key_first, scale_rows)], key_tiles.at[layer],
                          index_semaphores.at[0, layer]),
                         (cache.at[target, layer, pl.ds(page_tokens, scale_rows)], scale_tiles.at[layer],
                          index_semaphores.at[1, layer]))
                return [tpu.make_async_copy(*((hbm, vmem) if reading else (vmem, hbm)), semaphore)
                        for hbm, vmem, semaphore in pairs]

            @pl.when((target >= 0) & (target < size))
            def commit():
                for layer, index in enumerate(pool_map):
                    for copy in copies(layer, index, True):
                        copy.start()
                for layer, index in enumerate(pool_map):
                    for copy in copies(layer, index, True):
                        copy.wait()
                token = (packing * jax.lax.broadcasted_iota(jnp.int32, (8, packing, 640), 0)
                         + jax.lax.broadcasted_iota(jnp.int32, (8, packing, 640), 1))
                tile_row = jax.lax.broadcasted_iota(jnp.int32, (scale_rows, 128), 0)
                lane = jax.lax.broadcasted_iota(jnp.int32, (scale_rows, 128), 1)

                @pl.loop(0, batch)
                def apply(row):
                    block = meta[1, row]
                    taken = ((meta[2, row] != 0) & (jnp.where(block < 0, block + size, block) == target)
                             & (meta[0, row] // tile_tokens == tile))

                    @pl.when(taken)
                    def update():
                        slot = meta[0, row] % page_tokens
                        for layer in range(layers):
                            tiles[layer] = jnp.where(token == meta[0, row] % tile_tokens,
                                                     values[row, layer][None, None, :], tiles[layer])
                            key_tiles[layer] = jnp.where(tile_row == slot % scale_rows,
                                                         keys[pl.ds(row, 1), layer, :],
                                                         key_tiles[layer].astype(jnp.int32)).astype(jnp.uint8)
                            scale_tiles[layer] = jnp.where((tile_row == slot // 128) & (lane == slot % 128),
                                                           meta[3 + layer, row],
                                                           scale_tiles[layer].astype(jnp.int32)).astype(jnp.uint8)

                for layer, index in enumerate(pool_map):
                    for copy in copies(layer, index, False):
                        copy.start()
                for layer, index in enumerate(pool_map):
                    for copy in copies(layer, index, False):
                        copy.wait()

        if tile_rows:
            @pl.loop(0, batch)
            def tile_pass(row):
                pl.when(meta[3 + layers, row] != 0)(lambda: commit_tile_rows(row))
            if seeded:
                store_seeds()
            return

        def commit_sequences():
            """Each sequence's rows in at most two pieces a kind (latent tile, key tile, scale tile),
            anchored at its first and last rows (one piece for one-row sequences), pipelined
            ``SEQUENCE_PASS_SLOTS`` sequences deep.
            Consecutive tokens lie in their first or last row's tile, and sequences touch disjoint
            tiles (metadata row 3 + layers), so this writes the row loop's bytes."""
            latent_buffers, key_buffers, scale_buffers, ring_semaphores = sequence_scratch
            sequences, slots = batch // sequence_rows, latent_buffers.shape[0]

            def pieces(s):
                """Per piece: (anchor row, (latent, key, scale) predicates)."""
                first, last = s * sequence_rows, s * sequence_rows + sequence_rows - 1
                owns_first, owns_last = meta[2, first] != 0, meta[2, last] != 0
                fresh = ~owns_first | (meta[1, last] != meta[1, first])

                def apart(width):
                    return meta[0, last] // width != meta[0, first] // width

                if sequence_rows == 1:
                    return ((first, (owns_first,) * 3),)
                return ((first, (owns_first,) * 3),
                        (last, (owns_last & (fresh | apart(tile_tokens)),
                                owns_last & (fresh | apart(scale_rows)),
                                owns_last & fresh)))

            def copies(s, reading):
                slot = s % slots
                # One semaphore for a slot's reads (writes): each copy waits for its own byte count.
                semaphore = ring_semaphores.at[slot, 0 if reading else 1]
                groups = []
                for piece, (anchor, active) in enumerate(pieces(s)):
                    position, block = meta[0, anchor], meta[1, anchor]
                    latent_first = pl.multiple_of(position % page_tokens // tile_tokens * 8, 8)
                    key_first = pl.multiple_of(position % page_tokens // scale_rows * scale_rows, scale_rows)
                    places = (
                        # The row loop's tile, retiled by the DMA to a token a row.
                        [(outputs[index].at[block, pl.ds(latent_first, 8)].reshape(tile_tokens, 640),
                          latent_buffers.at[slot, piece, layer]) for layer, index in enumerate(pool_map)],
                        [(cache.at[block, layer, pl.ds(key_first, scale_rows)], key_buffers.at[slot, piece, layer])
                         for layer in range(layers)],
                        [(cache.at[block, layer, pl.ds(page_tokens, scale_rows)], scale_buffers.at[slot, piece, layer])
                         for layer in range(layers)],
                    )
                    if layer_runs:
                        places = places[:1] + (
                            [(cache.at[block, :, pl.ds(key_first, scale_rows)], key_buffers.at[slot, piece])],
                            [(cache.at[block, :, pl.ds(page_tokens, scale_rows)], scale_buffers.at[slot, piece])],
                        )
                    for predicate, pairs in zip(active, places, strict=True):
                        groups.append((predicate, [tpu.make_async_copy(*((hbm, vmem) if reading else (vmem, hbm)),
                                                                       semaphore) for hbm, vmem in pairs]))
                return groups

            def each(s, reading, action):
                for predicate, group in copies(s, reading):
                    @pl.when(predicate)
                    def issue(group=group):
                        for copy in group:
                            action(copy)

            def start(s, reading):
                each(s, reading, lambda copy: copy.start())

            def wait(s, reading):
                each(s, reading, lambda copy: copy.wait())

            def merge(s):
                slot = s % slots
                token = jax.lax.broadcasted_iota(jnp.int32, (tile_tokens, 640), 0)
                tile_row = jax.lax.broadcasted_iota(jnp.int32, (scale_rows, 128), 0)
                lane = jax.lax.broadcasted_iota(jnp.int32, (scale_rows, 128), 1)
                rows_ = [s * sequence_rows + r for r in range(sequence_rows)]
                for piece, (anchor, (latent, key, scale)) in enumerate(pieces(s)):
                    position, block = meta[0, anchor], meta[1, anchor]

                    def taken(row, width=None, block=block, position=position):
                        same = (meta[2, row] != 0) & (meta[1, row] == block)
                        return same if width is None else same & (meta[0, row] // width == position // width)

                    @pl.when(latent)
                    def update_latent(piece=piece, taken=taken):
                        masks = [(token == meta[0, row] % tile_tokens) & taken(row, tile_tokens) for row in rows_]
                        for layer in range(layers):
                            tile = latent_buffers[slot, piece, layer]
                            for row, mask in zip(rows_, masks, strict=True):
                                tile = jnp.where(mask, values[row, layer][None, :], tile)
                            latent_buffers[slot, piece, layer] = tile

                    @pl.when(key)
                    def update_key(piece=piece, taken=taken):
                        masks = [(tile_row == meta[0, row] % scale_rows) & taken(row, scale_rows) for row in rows_]
                        for layer in range(layers):
                            value = key_buffers[slot, piece, layer]
                            for row, mask in zip(rows_, masks, strict=True):
                                value = jnp.where(mask, keys[pl.ds(row, 1), layer, :].astype(jnp.uint8), value)
                            key_buffers[slot, piece, layer] = value

                    @pl.when(scale)
                    def update_scale(piece=piece, taken=taken):
                        at = [meta[0, row] % page_tokens for row in rows_]
                        masks = [(tile_row == a // 128) & (lane == a % 128) & taken(row)
                                 for row, a in zip(rows_, at, strict=True)]
                        for layer in range(layers):
                            value = scale_buffers[slot, piece, layer]
                            for row, mask in zip(rows_, masks, strict=True):
                                value = jnp.where(mask, meta[3 + layer, row].astype(jnp.uint8), value)
                            scale_buffers[slot, piece, layer] = value

            def merge_words(s):
                """``word_merges``: ``merge``'s bytes as 32-bit words. A word holds four consecutive token
                rows of an 8-bit tile and a sequence's rows are one word row of the layer-major new rows,
                so they change the first row's latent and key word row by one shift and a byte mask, and
                the last row's by the opposite shift (one word row when they start on a multiple of
                four); a scale tile's exponent bytes lie in its first word row."""
                slot = s % slots
                rows_ = [s * sequence_rows + r for r in range(sequence_rows)]
                # Owned rows' positions are not negative: unsigned keeps the scalar arithmetic to shifts.
                at = [meta[0, row].astype(jnp.uint32) for row in rows_]
                skew = at[0] % 4 * 8
                shifts = (skew, jnp.where(skew == 0, 0, 32 - skew).astype(jnp.uint32))
                kinds = ((tile_tokens, latent_buffers, values.bitcast(jnp.uint32)),
                         (scale_rows, key_buffers, keys.bitcast(jnp.uint32)))
                for piece, (anchor, (latent, key, scale)) in enumerate(pieces(s)):
                    for active, (width, buffers, news) in zip((latent, key), kinds, strict=True):
                        @pl.when(active)
                        def update(piece=piece, anchor=anchor, width=width, buffers=buffers, news=news):
                            tile_of = meta[0, anchor].astype(jnp.uint32) // width
                            word = jax.lax.broadcasted_iota(jnp.uint32, (width // 4, news.shape[-1]), 0)
                            first = word == at[0] % width // 4
                            mask = jnp.zeros(word.shape, jnp.uint32)
                            for row, a in zip(rows_, at, strict=True):
                                taken = ((meta[2, row] != 0) & (meta[1, row] == meta[1, anchor])
                                         & (a // width == tile_of))
                                byte = jnp.where(taken, jnp.left_shift(jnp.uint32(255), a % 4 * 8), jnp.uint32(0))
                                mask = mask | jnp.where(word == a % width // 4, byte, jnp.uint32(0))
                            for layer in range(layers):
                                new = jnp.broadcast_to(news[layer, pl.ds(s, 1)], word.shape)
                                moved = jnp.where(first, jnp.left_shift(new, shifts[0]),
                                                  jnp.right_shift(new, shifts[1]))
                                tile = buffers.at[slot, piece, layer].bitcast(jnp.uint32)
                                tile[...] = (tile[...] & ~mask) | (moved & mask)

                    @pl.when(scale)
                    def update_scale(piece=piece, anchor=anchor):
                        word = jax.lax.broadcasted_iota(jnp.uint32, (scale_rows // 4, 128), 0)
                        lane = jax.lax.broadcasted_iota(jnp.uint32, word.shape, 1)
                        # Token slot t's exponent: byte t / 128 of lane t % 128 of word row 0.
                        places = [(lane == a % page_tokens % 128, a % page_tokens // 128 * 8) for a in at]
                        mask = jnp.zeros(word.shape, jnp.uint32)
                        for row, (hit, byte) in zip(rows_, places, strict=True):
                            taken = (meta[2, row] != 0) & (meta[1, row] == meta[1, anchor])
                            mask = mask | jnp.where(hit & (word == 0) & taken, jnp.left_shift(jnp.uint32(255), byte),
                                                    jnp.uint32(0))
                        for layer in range(layers):
                            value = jnp.zeros(word.shape, jnp.uint32)
                            for row, (hit, byte) in zip(rows_, places, strict=True):
                                value = value | jnp.where(
                                    hit, jnp.left_shift(meta[3 + layer, row].astype(jnp.uint32), byte), jnp.uint32(0))
                            tile = scale_buffers.at[slot, piece, layer].bitcast(jnp.uint32)
                            tile[...] = (tile[...] & ~mask) | (value & mask)

            for s in range(min(slots, sequences)):
                start(s, True)

            @pl.loop(0, sequences)
            def sequence_pass(s):
                wait(s, True)
                if word_merges:
                    merge_words(s)
                else:
                    merge(s)
                start(s, False)

                @pl.when(s > 0)
                def recycle():
                    wait(s - 1, False)
                    pl.when(s - 1 + slots < sequences)(lambda: start(s - 1 + slots, True))

            wait(sequences - 1, False)

        consecutive = jnp.bool_(True)
        if sequenced:
            consecutive = meta[3 + layers, 0] != 0
            pl.when(consecutive)(commit_sequences)
        if tile_passes:
            # Eight consecutive tokens: at most two tiles of latents and two pieces of the index cache.
            last = batch - 1
            for r in range(last):
                consecutive = consecutive & (meta[0, r + 1] == meta[0, r] + 1)

            if rolled:
                second = (meta[2, last] != 0) & ((meta[1, last] != meta[1, 0]) | (meta[2, 0] == 0)
                                                 | (meta[0, last] // tile_tokens != meta[0, 0] // tile_tokens))
                second_index = (meta[2, last] != 0) & ((meta[1, last] != meta[1, 0]) | (meta[2, 0] == 0)
                                                       | (meta[0, last] // scale_rows != meta[0, 0] // scale_rows))

                def anchor(p):
                    return jnp.where(consecutive, jnp.where(p == 0, 0, last), p)

                def chosen(p, later):
                    return jnp.where(consecutive, jnp.where(p == 0, meta[2, 0] != 0, later), meta[2, anchor(p)] != 0)

                trips = jnp.where(consecutive, 2, batch)

                @pl.loop(0, trips)
                def tile_anchor(p):
                    pl.when(chosen(p, second))(lambda: commit_tile_pass(anchor(p)))

                @pl.loop(0, trips)
                def index_anchor(p):
                    pl.when(chosen(p, second_index))(lambda: commit_index_pass_rolled(anchor(p)))
                if seeded:
                    store_seeds()
                return

            @pl.when(consecutive)
            def passes():
                second = (meta[2, last] != 0) & ((meta[1, last] != meta[1, 0]) | (meta[2, 0] == 0)
                                                 | (meta[0, last] // tile_tokens != meta[0, 0] // tile_tokens))
                pl.when(meta[2, 0] != 0)(lambda: commit_tile_pass(0))
                pl.when(second)(lambda: commit_tile_pass(last))
                if index_keys is not None:
                    pl.when(meta[2, 0] != 0)(lambda: commit_index_pass(0))
                    second_index = (meta[2, last] != 0) & ((meta[1, last] != meta[1, 0]) | (meta[2, 0] == 0)
                                                           | (meta[0, last] // scale_rows != meta[0, 0] // scale_rows))
                    pl.when(second_index)(lambda: commit_index_pass(last))

        @pl.loop(0, jnp.where(consecutive, 0, batch) if tile_passes or sequenced else batch)
        def commit_row(row):
            @pl.when(meta[2, row] != 0)
            def owned_row():
                position, block = meta[0, row], meta[1, row]
                first = pl.multiple_of((position % page_tokens // tile_tokens) * 8, 8)

                def normalized_block(index):
                    size = outputs[index].shape[0]
                    target = jnp.where(block < 0, block + size, block)
                    return target, (target >= 0) & (target < size)

                for layer, index in enumerate(pool_map):
                    target, valid = normalized_block(index)

                    @pl.when(valid)
                    def read(layer=layer, index=index, target=target):
                        tpu.make_async_copy(outputs[index].at[target, pl.ds(first, 8)],
                                            tiles.at[layer], semaphores.at[layer]).start()

                for layer, index in enumerate(pool_map):
                    target, valid = normalized_block(index)

                    @pl.when(valid)
                    def update(layer=layer, index=index, target=target):
                        copy = tpu.make_async_copy(outputs[index].at[target, pl.ds(first, 8)],
                                                   tiles.at[layer], semaphores.at[layer])
                        copy.wait()
                        token = (packing * jax.lax.broadcasted_iota(jnp.int32, (8, packing, 640), 0)
                                 + jax.lax.broadcasted_iota(jnp.int32, (8, packing, 640), 1))
                        if word_merges:
                            words, at = tiles.at[layer].bitcast(jnp.uint32), position % tile_tokens
                            words[at // 4] = put_byte(words[at // 4], row, at, values, layer)
                        else:
                            tiles[layer] = jnp.where(token == position % tile_tokens,
                                                    values[row, layer][None, None, :], tiles[layer])
                        tpu.make_async_copy(tiles.at[layer],
                                            outputs[index].at[target, pl.ds(first, 8)],
                                            semaphores.at[layer]).start()

                for layer, index in enumerate(pool_map):
                    target, valid = normalized_block(index)

                    @pl.when(valid)
                    def retire(layer=layer, index=index, target=target):
                        tpu.make_async_copy(tiles.at[layer],
                                            outputs[index].at[target, pl.ds(first, 8)],
                                            semaphores.at[layer]).wait()

                if index_keys is not None:
                    commit_index_row(row, position, block)

        if seeded:
            store_seeds()

    scratch = (tpu.VMEM((layers, 8, packing, 640), dtype), tpu.SemaphoreType.DMA((layers,)))
    if index_cache is None or key_bytes is None:
        return tuple(pl.pallas_call(
            kernel, out_shape=tuple(jax.ShapeDtypeStruct(p.shape, p.dtype) for p in pools),
            grid_spec=tpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=(pl.BlockSpec(memory_space=tpu.VMEM),)
                         + (pl.BlockSpec(memory_space=tpu.HBM),) * count,
                out_specs=(pl.BlockSpec(memory_space=tpu.HBM),) * count,
                scratch_shapes=scratch),
            input_output_aliases={2 + i: i for i in range(count)},
            name='kimi_commit_unified_pools')(metadata, rows.astype(dtype), *pools))
    index_scratch = (tpu.VMEM((layers, scale_rows, 128), jnp.uint8),
                     tpu.VMEM((layers, scale_rows, 128), jnp.uint8),
                     tpu.SemaphoreType.DMA((2, layers)))
    if sequenced:
        # Per ring slot and piece: every layer's latent tile, key tile and scale tile.
        slots = min(SEQUENCE_PASS_SLOTS, batch // sequence_rows)
        pieces = 1 if sequence_rows == 1 else 2
        scratch += (tpu.VMEM((slots, pieces, layers, tile_tokens, 640), dtype),
                    tpu.VMEM((slots, pieces, layers, scale_rows, 128), jnp.uint8),
                    tpu.VMEM((slots, pieces, layers, scale_rows, 128), jnp.uint8),
                    tpu.SemaphoreType.DMA((slots, 2)))
    outputs = pl.pallas_call(
        kernel, out_shape=tuple(jax.ShapeDtypeStruct(p.shape, p.dtype) for p in (*pools, index_cache)),
        grid_spec=tpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=(pl.BlockSpec(memory_space=tpu.VMEM),) * 2
                     + (pl.BlockSpec(memory_space=tpu.HBM),) * (count + 1)
                     + (pl.BlockSpec(memory_space=tpu.VMEM),) * seeded,
            out_specs=(pl.BlockSpec(memory_space=tpu.HBM),) * (count + 1),
            scratch_shapes=index_scratch + scratch),
        input_output_aliases={3 + i: i for i in range(count + 1)},
        name='kimi_commit_unified_pools_index')(
            metadata, rows.astype(dtype) if layer_major
            else rows.astype(dtype).transpose(1, 0, 2) if word_merges else rows.astype(dtype),
            key_bytes.astype(jnp.uint8) if layer_major
            else key_bytes[:batch].astype(jnp.uint8).transpose(1, 0, 2) if word_merges
            else key_bytes[:batch].astype(jnp.int32).transpose(1, 0, 2) if rolled else key_bytes[:batch].astype(jnp.int32),
            *pools, index_cache, *((seeds,) if seeded else ()))
    return tuple(outputs[:count]), outputs[count]


def commit_latent_rows(pools, rows, block_tables, positions, pool_map, *, group=mla_dcp.GROUP,
                       owner_table=None, global_pages=None, index_keys=None, tile_passes=False, tile_rows=False,
                       sequence_rows=None, live=None, layer_runs=False, word_merges=False, seeds=None, layer_major=False):
    """Write each row's new latent into vLLM's unified pools on the rank that
    owns its position (XLA level, inside ``shard_map`` over ``tp``): MLA layer
    ``m``'s row at position ``p`` lands in ``pools[pool_map[m]]`` at token
    ``p % page_tokens`` of block ``block_tables[b, e]``, ``e = p // page_tokens``
    (global tables) or ``p // (page_tokens group)`` (local tables).
    ``owner_table``: as the decoder's ``dcp_owner_table`` (default the mesh
    position). ``global_pages``: default ``mla_dcp.GLOBAL_PAGES``.
    ``index_keys``: also commit Kimi-K3.1's ``(index_cache, key_bytes,
    exponents)`` (:func:`dsa_cache.commit_index_rows`) and return ``(pools,
    index_cache)``. ``tile_rows``: the fused commit's tile form
    (:func:`_commit_latent_rows_fused`). ``sequence_rows``: commit the fused form's rows a sequence
    at a time (:func:`_commit_latent_rows_fused`), with ``layer_runs`` each piece's index tiles
    in one copy a kind and with ``word_merges`` its rows merged as words. ``live``: whether each row is
    a request's; padding rows (the null slot's) commit nothing. ``seeds`` (with ``index_keys``): then store
    the select's seeds (:func:`dsa_cache.store_select_seeds`) too. ``layer_major``: ``rows`` is
    ``[layers, batch, 640]`` and the index keys' bytes and exponents lead with layers too."""
    if global_pages is None:
        global_pages = mla_dcp.GLOBAL_PAGES
    member = mla_dcp.owner_index(owner_table) % group
    pools = list(pools)
    packing = pools[0].shape[-2]
    page_tokens = pools[0].shape[-3] * packing
    batch, layers = rows.shape[1::-1] if layer_major else rows.shape[:2]
    pages = positions[:batch] // page_tokens
    owned = pages % group == member
    if live is not None:
        owned &= live[:batch]
    # Local tables hold one entry per ``group`` global pages.
    blocks = block_tables[jnp.arange(batch), pages if global_pages else pages // group]
    # One fused commit for all MLA layers; the generic scatter below handles
    # other layouts and repeated pool maps (ordered by layer, not token).
    fused = (_config().fused_cache_commit
             and (batch in (1, 2, 4, 8, 16, 24, 32, 40, 48, 64)
                  or batch in (96, 128) and _config().attention_dp == 2)  # DP2 B48x4's and B256's group rows
             and (layers, rows.shape[-1]) == (len(pool_map), 640)
             and 0 < len(pool_map) <= MLA_LAYERS and len(set(pool_map)) == len(pool_map)
             and all(0 <= index < len(pools) for index in pool_map)
             and all(pool.shape[0] > 0 and pool.shape[1:] == (128, packing, 640)
                     and pool.dtype == pools[0].dtype for pool in pools))
    if layer_major and not (fused and word_merges):  # only the word merges read layer-major rows
        rows = rows.swapaxes(0, 1)
        if index_keys is not None:
            index_keys = (index_keys[0], index_keys[1].swapaxes(0, 1), index_keys[2].swapaxes(0, 1))
        layer_major = False
    if fused:
        return _commit_latent_rows_fused(pools, rows, positions, blocks, owned, pool_map, index_keys, tile_passes,
                                         tile_rows, sequence_rows, layer_runs, word_merges, seeds, layer_major)
    pairs = positions[:batch] % page_tokens // packing
    halves = positions[:batch] % packing
    # One scatter per pool for all rows; rows this rank does not own point
    # past the pool and are dropped.
    for layer, index in enumerate(pool_map):
        pool = pools[index]
        targets = jnp.where(owned, blocks, pool.shape[0])
        pools[index] = pool.at[targets, pairs, halves].set(rows[:, layer].astype(pool.dtype), mode="drop")
    if index_keys is not None:
        index_cache, key_bytes, exponents = index_keys
        index_cache = dsa_cache.commit_index_rows(index_cache, key_bytes, exponents, block_tables, positions,
                                                  member=member, group=group, global_pages=global_pages, live=live)
        if seeds is not None:
            index_cache = dsa_cache.store_select_seeds(index_cache, seeds)
        return tuple(pools), index_cache
    if seeds is not None:
        raise ValueError("seeds are stored in the index cache the commit takes")
    return tuple(pools)


def _commit_kda_states(conv_slots, recurrent_slots, conv, recurrent, slots, source_rows=None, pieces=1,
                       null_period=None):
    """Copy complete KDA rows back without XLA's per-row scatter loop.

    Row writes finish in input order, including repeated null-slot indices.
    With ``null_period``, rows whose target is a null slot (index %
    null_period == 0: padding rows) are skipped.
    The banks alias their outputs so untouched slots retain their bytes.
    With ``source_rows``, DMA only the selected verifier post-states directly
    from their HBM buffer; do not gather a second intermediate with XLA.
    """
    batch = slots.shape[0]
    selected = source_rows is not None
    prefetch = 2 if selected else 1
    layers = recurrent.shape[1]
    if pieces > 1 and selected and batch == 1 and layers % pieces == 0:
        span = layers // pieces

        def piece_body(indices, sources, old_conv, old_state, new_conv, new_state, out_conv, out_state,
                       conv_buffer, state_buffer, semaphores):
            source, target = sources[0], indices[0]
            conv_read = tpu.make_async_copy(new_conv.at[pl.ds(source, 1)], conv_buffer, semaphores.at[0])
            conv_read.start()

            def state_read(p):
                return tpu.make_async_copy(new_state.at[pl.ds(source, 1), pl.ds(p * span, span)],
                                           state_buffer.at[:, pl.ds(p * span, span)], semaphores.at[2 + p])

            def state_write(p):
                return tpu.make_async_copy(state_buffer.at[:, pl.ds(p * span, span)],
                                           out_state.at[pl.ds(target, 1), pl.ds(p * span, span)],
                                           semaphores.at[2 + pieces + p])

            for p in range(pieces):
                state_read(p).start()
            conv_read.wait()
            conv_write = tpu.make_async_copy(conv_buffer, out_conv.at[pl.ds(target, 1)], semaphores.at[1])
            conv_write.start()
            for p in range(pieces):
                state_read(p).wait()
                state_write(p).start()
            conv_write.wait()
            for p in range(pieces):
                state_write(p).wait()

        return pl.pallas_call(
            piece_body,
            name="kda_selected_state_commit",
            out_shape=(jax.ShapeDtypeStruct(conv_slots.shape, conv_slots.dtype),
                       jax.ShapeDtypeStruct(recurrent_slots.shape, recurrent_slots.dtype)),
            input_output_aliases={prefetch: 0, prefetch + 1: 1},
            grid_spec=tpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=prefetch,
                in_specs=[pl.BlockSpec(memory_space=tpu.HBM)] * 4,
                out_specs=[pl.BlockSpec(memory_space=tpu.HBM)] * 2,
                scratch_shapes=(
                    tpu.VMEM((1, *conv.shape[1:]), conv.dtype),
                    tpu.VMEM((1, *recurrent.shape[1:]), recurrent.dtype),
                    tpu.SemaphoreType.DMA((2 + 2 * pieces,)),
                ),
            ),
        )(slots, source_rows, conv_slots, recurrent_slots, tpu.with_memory_space_constraint(conv, tpu.HBM), recurrent)

    rows_per = conv.shape[0] // batch
    if (selected and _config().attention_dp == 2 and (batch, rows_per) in _config().kda_commit_pipelined_shapes
            and layers % KDA_COMMIT_PIECES == 0):
        return _commit_selected_rows_pipelined(conv_slots, recurrent_slots, conv, recurrent, slots, source_rows,
                                               null_period)

    def body(indices, *args):
        sources, args = (args[0], args[1:]) if selected else (None, args)
        (old_conv, old_state, new_conv, new_state, out_conv, out_state,
         conv_buffer, state_buffer, semaphores) = args
        def copy_row(i):
            source = sources[i] if sources is not None else i
            reads = (
                tpu.make_async_copy(new_conv.at[pl.ds(source, 1)], conv_buffer, semaphores.at[0]),
                tpu.make_async_copy(new_state.at[pl.ds(source, 1)], state_buffer, semaphores.at[1]),
            )
            for item in reads:
                item.start()
            for item in reads:
                item.wait()
            target = indices[i]
            writes = (
                tpu.make_async_copy(conv_buffer, out_conv.at[pl.ds(target, 1)], semaphores.at[0]),
                tpu.make_async_copy(state_buffer, out_state.at[pl.ds(target, 1)], semaphores.at[1]),
            )
            for item in writes:
                item.start()
            for item in writes:
                item.wait()

        @pl.loop(0, batch)
        def row(i):
            if null_period is None:
                copy_row(i)
            else:
                pl.when(indices[i] % null_period != 0)(lambda: copy_row(i))

    return pl.pallas_call(
        body,
        name="kda_selected_state_commit" if selected else "kda_state_commit",
        out_shape=(jax.ShapeDtypeStruct(conv_slots.shape, conv_slots.dtype),
                   jax.ShapeDtypeStruct(recurrent_slots.shape, recurrent_slots.dtype)),
        input_output_aliases={prefetch: 0, prefetch + 1: 1},
        grid_spec=tpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=prefetch,
            in_specs=[pl.BlockSpec(memory_space=tpu.HBM)] * 4,
            out_specs=[pl.BlockSpec(memory_space=tpu.HBM)] * 2,
            scratch_shapes=(
                tpu.VMEM((1, *conv.shape[1:]), conv.dtype),
                tpu.VMEM((1, *recurrent.shape[1:]), recurrent.dtype),
                tpu.SemaphoreType.DMA((2,)),
            ),
        ),
    )(slots, *((source_rows,) if selected else ()), conv_slots, recurrent_slots, conv, recurrent)


KDA_COMMIT_PIECES = 23  # layer pieces of a row's recurrent state in _commit_selected_rows_pipelined (69 layers)


def _commit_selected_rows_pipelined(conv_slots, recurrent_slots, conv, recurrent, slots, source_rows,
                                    null_period):
    """:func:`_commit_kda_states` of selected rows, the same bytes, as a pipeline over the rows: a row's
    recurrent state moves in ``KDA_COMMIT_PIECES`` layer pieces, each written back as soon as it is read, and
    the next row's read of a piece starts once this row's write of it is done, so one row's writes overlap the
    next row's reads instead of each row reading, then writing. A piece's writes stay in row order.
    ``conv_slots`` and ``conv`` None: the recurrent states alone, returned as a one-tuple."""
    batch, layers = slots.shape[0], recurrent.shape[1]
    pieces = KDA_COMMIT_PIECES
    span = layers // pieces
    with_conv = conv_slots is not None

    def body(indices, sources, old_conv, old_state, new_conv, new_state, out_conv, out_state, conv_buffer,
             state_buffer, semaphores, writing):
        def conv_copy(row, reading):
            if reading:
                return tpu.make_async_copy(new_conv.at[pl.ds(sources[row], 1)], conv_buffer, semaphores.at[0])
            return tpu.make_async_copy(conv_buffer, out_conv.at[pl.ds(indices[row], 1)], semaphores.at[1])

        def state_copy(row, p, reading):
            piece = pl.ds(p * span, span)
            if reading:
                return tpu.make_async_copy(new_state.at[pl.ds(sources[row], 1), piece], state_buffer.at[:, piece],
                                           semaphores.at[2 + p])
            return tpu.make_async_copy(state_buffer.at[:, piece], out_state.at[pl.ds(indices[row], 1), piece],
                                       semaphores.at[2 + pieces + p])

        writing[0] = -1  # the row whose writes are in flight

        def copy_row(row):
            previous = writing[0]

            def free(release):  # wait for the previous row's write of a buffer before reusing it
                pl.when(previous >= 0)(lambda: release(jnp.maximum(previous, 0)).wait())

            if with_conv:
                free(lambda r: conv_copy(r, False))
                conv_copy(row, True).start()
            for p in range(pieces):
                free(lambda r, p=p: state_copy(r, p, False))
                state_copy(row, p, True).start()
            if with_conv:
                conv_copy(row, True).wait()
                conv_copy(row, False).start()
            for p in range(pieces):
                state_copy(row, p, True).wait()
                state_copy(row, p, False).start()
            writing[0] = row

        @pl.loop(0, batch)
        def row(i):
            if null_period is None:
                copy_row(i)
            else:
                pl.when(indices[i] % null_period != 0)(lambda: copy_row(i))

        last = writing[0]

        @pl.when(last >= 0)
        def drain():
            if with_conv:
                conv_copy(last, False).wait()
            for p in range(pieces):
                state_copy(last, p, False).wait()

    def recurrent_body(indices, sources, old_state, new_state, out_state, state_buffer, semaphores, writing):
        body(indices, sources, None, old_state, None, new_state, None, out_state, None, state_buffer, semaphores,
             writing)

    banks = ((conv_slots, conv),) if with_conv else ()
    banks += ((recurrent_slots, recurrent),)
    return pl.pallas_call(
        body if with_conv else recurrent_body,
        name="kda_selected_state_commit",
        out_shape=tuple(jax.ShapeDtypeStruct(bank.shape, bank.dtype) for bank, _ in banks),
        input_output_aliases={2 + i: i for i in range(len(banks))},
        grid_spec=tpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[pl.BlockSpec(memory_space=tpu.HBM)] * (2 * len(banks)),
            out_specs=[pl.BlockSpec(memory_space=tpu.HBM)] * len(banks),
            scratch_shapes=(
                *(tpu.VMEM((1, *rows.shape[1:]), rows.dtype) for _, rows in banks),
                tpu.SemaphoreType.DMA((2 + 2 * pieces,)),
                tpu.SMEM((1,), jnp.int32),
            ),
        ),
    )(slots, source_rows, *(bank for bank, _ in banks), *(rows for _, rows in banks))


def commit_selected_recurrent_rows(recurrent_slots, recurrent, slots, source_rows, null_period):
    """The recurrent half of :func:`_commit_kda_states` with ``source_rows`` and ``null_period`` (the same
    bytes, :func:`_commit_selected_rows_pipelined`): ``recurrent_slots[slots[i]] = recurrent[source_rows[i]]``
    for the rows whose slot is not a null slot."""
    (recurrent_slots,) = _commit_selected_rows_pipelined(None, recurrent_slots, None, recurrent, slots,
                                                         source_rows, null_period)
    return recurrent_slots


def commit_selected_conv_rows(conv_slots, conv, slots, source_rows, null_period):
    """The convolution half of :func:`_commit_kda_states` with ``source_rows`` and ``null_period`` (the same
    bytes): ``conv_slots[slots[i]] = conv[source_rows[i]]`` for the rows whose slot is not a null slot, one row's
    read under the previous row's write (the recurrent half: ``dspark_dp2``'s ``commit_states``)."""
    return _commit_selected_bank_rows(conv_slots, conv, slots, source_rows, null_period, "kda_selected_conv_commit")


def _commit_selected_bank_rows(bank, new, slots, source_rows, null_period, name, vmem_limit_bytes=None):
    """``bank[slots[i]] = new[source_rows[i]]`` for the rows whose slot is not a null slot, one row's read
    under the previous row's write."""
    batch = slots.shape[0]

    def body(indices, sources, old_bank, new_rows, out_bank, buffers, semaphores):
        def live(row):
            return indices[row] % null_period != 0

        def read(row):
            return tpu.make_async_copy(new_rows.at[pl.ds(sources[row], 1)], buffers.at[row % 2],
                                       semaphores.at[0, row % 2])

        def write(row):
            return tpu.make_async_copy(buffers.at[row % 2], out_bank.at[pl.ds(indices[row], 1)],
                                       semaphores.at[1, row % 2])

        pl.when(live(0))(read(0).start)

        @pl.loop(0, batch)
        def row(i):
            @pl.when(i + 1 < batch)
            def next_read():  # into the buffer of row i - 1, once its write is done
                pl.when((i > 0) & live(jnp.maximum(i - 1, 0)))(lambda: write(jnp.maximum(i - 1, 0)).wait())
                pl.when(live(i + 1))(read(i + 1).start)

            @pl.when(live(i))
            def move():
                read(i).wait()
                write(i).start()

        for last in range(max(batch - 2, 0), batch):
            pl.when(live(last))(write(last).wait)

    return pl.pallas_call(
        body,
        name=name,
        out_shape=jax.ShapeDtypeStruct(bank.shape, bank.dtype),
        input_output_aliases={2: 0},
        grid_spec=tpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[pl.BlockSpec(memory_space=tpu.HBM)] * 2,
            out_specs=pl.BlockSpec(memory_space=tpu.HBM),
            scratch_shapes=(tpu.VMEM((2, 1, *new.shape[1:]), new.dtype), tpu.SemaphoreType.DMA((2, 2))),
        ),
        **({} if vmem_limit_bytes is None else
           {"compiler_params": tpu.CompilerParams(vmem_limit_bytes=vmem_limit_bytes)}),
    )(slots, source_rows, bank, tpu.with_memory_space_constraint(new, tpu.HBM))


def _group_state_index(slots, bank_entries, dp, owners):
    """Attention DP: this rank's group's rows of the batch and their KDA state indices.

    This rank's DP group attends its rows of each local row owner's rows
    (see decode_megakernel.stack); KDA state row k * G + p holds shard
    k of group row p, at bank entry ``s + k * n`` for the row's slot s
    of the group's n slots (G = batch / dp; pools.group_slots).
    """
    batch_size = slots.shape[0]
    per_pair = batch_size // dp // owners
    data_group = jax.lax.axis_index("tp") // (32 // dp)
    row = jnp.arange(batch_size // dp)
    group_rows = row // per_pair * (batch_size // owners) + data_group * per_pair + row % per_pair
    group_slots = bank_entries // dp
    local = slots[group_rows]
    local = jnp.where(local == 0, 0, local - data_group * (group_slots - 1))
    return group_rows, jnp.concatenate([local + k * group_slots for k in range(dp)])


def carry_kda_states(recurrent_slots, post_states, rows, slots, *, attention_dp, sequence_rows,
                     sequence_parallel_size=4, conv=None):
    """Resolve the previous attention DP verify's carried recurrent KDA commit before this verify's stack.

    ``post_states`` and ``rows`` are the previous verify's (``DecodeOps._finish_verify`` with
    ``defer_states``): its per-row recurrent post-states and int32 ``[targets | sources]``, post-state
    row ``sources[e]`` accepted for slot entry ``targets[e]`` (one per held shard of each group request;
    a null entry commits nothing). ``slots`` are this verify's rows' slots as ``decode_paged`` takes
    them. An entry whose request continues on the same group row is left where it is and read there
    (the stack's ``carried_sources``); every other one is committed to its slot first, so each slot
    reads the bytes the commit would have written. Returns the recurrent bank and the sources
    (``[batch]``, -1: read the slot). ``conv``: ``(conv_slots, conv_post_states)``, the
    convolution commit carried the same way (the same rows); returns ``(conv_slots,
    recurrent_slots, sources)`` then."""
    entries = rows.shape[0] // 2
    targets, sources = rows[:entries], rows[entries:]
    null_period = recurrent_slots.shape[0] // attention_dp
    _, state_index = _group_state_index(slots, recurrent_slots.shape[0], attention_dp, sequence_parallel_size)
    resumed = (targets == state_index[::sequence_rows]) & (targets % null_period != 0)
    moved = jnp.where(resumed, 0, targets)
    carried_sources = jnp.repeat(jnp.where(resumed, sources, -1), sequence_rows)
    if conv is not None:
        conv_slots, conv_post_states = conv
        conv_slots, recurrent_slots = _commit_selected_rows_pipelined(
            conv_slots, recurrent_slots, conv_post_states, post_states, moved, sources, null_period)
        return conv_slots, recurrent_slots, carried_sources
    recurrent_slots = commit_selected_recurrent_rows(recurrent_slots, post_states, moved, sources, null_period)
    return recurrent_slots, carried_sources


def decode_paged(weights, conv_slots, recurrent_slots, pool, tokens, positions, block_tables,
                 slots, *, batch_size, dcp_pool_map, dcp_owner_table=None, state_row=None,
                 defer_kda_commit=False, index_cache=None, post_state_rows=None, **decode_options):
    """One decode step on this rank (inside a ``tp`` shard_map).

    ``conv_slots [S, 69, 3, 3, 3, 128]`` / ``recurrent_slots [S, 69, 3, 128,
    128]`` hold every request's KDA state; row ``b`` uses slot ``slots[b]``
    (padding rows the null slot, pages the null page). ``pool`` is the tuple
    of vLLM's unified pools (MLA layer ``m`` in ``pool[dcp_pool_map[m]]``),
    read in place; ``block_tables`` are the DCP tables. Returns ``(logits
    [batch, V/32], conv_slots, recurrent_slots, pool)`` with the slots and new
    latent rows committed (callers donate them); ``aux_hidden_layers`` adds
    ``aux [L, batch, hidden]`` after the logits.

    Speculative verify: the rows are one sequence's anchor and drafts;
    ``state_row`` (traced) picks the row whose input KDA state the sequence
    continues from. Every row's post-state and latent are committed; rejected
    drafts lie past the next step's pool limit. ``defer_kda_commit``
    (verifiers): return per-row post-states (under attention DP this group's
    rows, shard-major); the caller commits accepted rows. With it,
    ``recurrent_post_states`` (a ``decode_options`` entry, see
    ``decode_megakernel.stack``) is the buffer the recurrent post-states are
    written into and returned as, and ``carried_sources`` (another, from
    :func:`carry_kda_states`) the rows that read their input recurrent states
    from it. ``post_state_rows`` (with it, attention DP2): the last verify's
    ``[targets | sources]`` (``DecodeOps._finish_verify``), whose post-states are
    still in that buffer: a request whose bank entry is its target there, at the
    same rows, continues from that source row instead of its slot.

    ``index_cache``: Kimi-K3.1's index-key cache ``[blocks, 24, tokens + 32,
    128]`` uint8 (``dsa_cache``); the rows' new index keys are committed into
    it with :func:`commit_index_keys` (a verify's every row, as its latents)
    and it is returned after ``pool``
    (callers donate it). It is also the stack's read-only operand (the scorer
    reads the cached keys), and with ``index_debug=True`` the indexer's check
    outputs follow it. Under attention DP and at Kimi-K3.1's DCP32 verifies of ``mla_dcp.SEEDED_SELECT_SHAPES`` the step's DSA select seeds
    (``KernelConfig.dsa_select_seeds``) are read from it and written back
    (``dsa_cache.select_seeds``).
    """
    if tokens.shape != (batch_size,) or positions.shape != (batch_size,) or slots.shape != (batch_size,):
        raise ValueError("tokens, positions and slots must have one entry per row")
    if decode_options.get("recurrent_post_states") is not None and not defer_kda_commit:
        raise ValueError("recurrent_post_states holds a verify's deferred post-states")
    dp = decode_options.get("attention_dp", 1)
    if index_cache is not None and (batch_size % dp or (
            batch_size // dp not in dsa_decode.BATCH_CLASSES
            and not (dp == 2 and batch_size // dp in dsa_decode.ATTENTION_DP2_ROWS))):
        raise NotImplementedError(f"K3.1 index keys: {dsa_decode.BATCH_CLASSES} rows a DP group")
    group_rows = None
    state_index = slots
    if dp > 1:
        group_rows, state_index = _group_state_index(slots, conv_slots.shape[0], dp,
                                                     decode_options.get("sequence_parallel_size", 4))
    # The stack reads the input KDA states from their slots itself where it
    # can (DP1 above four rows or a selected verify row; DP2 at B2..B128,
    # DP4 at B32..B128). DP indices already include each held head shard's
    # bank offset.
    in_place = ((state_row is not None or batch_size > 4) and dp == 1
                or dp == 2 and batch_size in (2, 4, 8, 16, 32, 48, 64, 80, 96, 128, 192, 256)
                or dp == 4 and batch_size in (32, 64, 96, 128))
    if post_state_rows is not None:
        decode_options["recurrent_post_sources"] = _post_state_sources(
            state_index, post_state_rows, conv_slots.shape[0] // dp, decode_options.get("sequence_rows", 1))
    if in_place:
        conv, recurrent = conv_slots, recurrent_slots
    else:
        conv, recurrent = conv_slots[state_index], recurrent_slots[state_index]
    pools = tuple(pool)
    seeds = None
    if index_cache is not None and _config().dsa_select_seeds and (
            dp == 2 or dp == 1 and mla_dcp.verify_shape(batch_size, decode_options.get("sequence_rows", 1))
            in mla_dcp.SEEDED_SELECT_SHAPES):
        seeds = dsa_cache.select_seeds(index_cache)
    result = decode_local(
        weights, (conv, recurrent, *pools), tokens, positions, batch_size=batch_size,
        block_tables=block_tables, dcp_pool_map=dcp_pool_map, dcp_owner_table=dcp_owner_table,
        state_row=state_row, state_slots=state_index if in_place else None,
        live_rows=slots != 0, index_cache=index_cache, select_seeds=seeds, **decode_options)
    # (logits, [aux,] states): the states are the four, then the check outputs and the seeds.
    logits, states = result[0], result[-1]
    aux = result[1] if decode_options.get("aux_hidden_layers") else None
    conv, recurrent, new_keys, new_values = states[:4]
    index_debug = states[4:len(states) - (seeds is not None)]
    # Attention DP returns shard-major rows; commit each to its shard-bank
    # index, preserving untouched slots, unless the stack already wrote them.
    inplace = kda_inplace_writes(batch_size=batch_size, attention_dp=dp,
                                 sequence_rows=decode_options.get("sequence_rows", 1),
                                 slot_reads=in_place, state_row=state_row)
    if inplace and defer_kda_commit:
        raise ValueError("in-place KDA writes cannot defer the commit")
    if inplace:
        pass  # the stack wrote every live row's post-states into its slot
    elif defer_kda_commit:
        # Keep the input banks alive until acceptance. Return the native
        # post-states without touching persistent slots or gathering rows.
        conv_slots, recurrent_slots = conv, recurrent
    elif batch_size > 16 and dp in (1, 2, 4):
        conv_slots, recurrent_slots = _commit_kda_states(
            conv_slots, recurrent_slots, conv, recurrent, state_index,
            null_period=conv_slots.shape[0] // dp if _config().kda_skip_null_commits else None)
    else:
        conv_slots = conv_slots.at[state_index].set(conv)
        recurrent_slots = recurrent_slots.at[state_index].set(recurrent)
    # Whether the stack handed the new rows out layer-major, the group's rows only.
    layer_major = layer_major_handoff(batch_size=batch_size, attention_dp=dp,
                                      sequence_rows=decode_options.get("sequence_rows", 1),
                                      index_keys=index_cache is not None,
                                      index_debug=decode_options.get("index_debug", False))
    latents = new_keys if layer_major else latent_rows_from_handoff(new_keys)
    # Padding rows (the null slot) commit nothing: no live row reads the null block they would write.
    live = slots != 0
    if group_rows is not None:
        # The handoff holds the group's rows first; only their owners commit.
        if not layer_major:
            latents = latents[: group_rows.shape[0]]
        block_tables, positions, live = block_tables[group_rows], positions[group_rows], live[group_rows]
    if index_cache is not None and _config().fused_index_commit:
        # The MLA layers hand their encoded index keys out in new-value rows 0 and 1.
        key_bytes, exponents = dsa_cache.index_key_bytes(new_values[:, :, 0], new_values[:, :, 1])
        if group_rows is not None and not layer_major:  # the group's rows, as the latents above
            key_bytes, exponents = key_bytes[: group_rows.shape[0]], exponents[: group_rows.shape[0]]
        sequence_rows = decode_options.get("sequence_rows", 1)
        by_sequence = dp == 2 and (batch_size // sequence_rows, sequence_rows) in _config().cache_commit_sequence_shapes
        tile_rows = (dp == 2 and (batch_size // sequence_rows, sequence_rows) in _config().commit_tile_rows_shapes
                     and not by_sequence)
        seeds_in_commit = seeds is not None and dp == 2 and (
            batch_size // sequence_rows, sequence_rows) in SEED_STORE_IN_COMMIT_SHAPES
        layer_runs = (by_sequence
                      and (batch_size // sequence_rows, sequence_rows) in _config().cache_commit_layer_run_shapes)
        word_merges = (by_sequence and pools[0].shape[-2] == 4  # 8-bit pools: an FP8 cache
                       and (batch_size // sequence_rows, sequence_rows) in _config().cache_commit_word_merge_shapes)
        pool, index_cache = commit_latent_rows(pools, latents, block_tables, positions, dcp_pool_map,
                                               owner_table=dcp_owner_table,
                                               index_keys=(index_cache, key_bytes, exponents),
                                               tile_passes=mla_dcp.one_sequence_of_eight(batch_size, decode_options.get("sequence_rows", 1)),
                                               tile_rows=tile_rows, sequence_rows=sequence_rows if by_sequence else None,
                                               live=live, layer_runs=layer_runs,
                                               word_merges=word_merges, seeds=states[-1] if seeds_in_commit else None,
                                               layer_major=layer_major)
        if seeds is not None and not seeds_in_commit:
            index_cache = dsa_cache.store_select_seeds(index_cache, states[-1])
        tail = (pool, index_cache, *index_debug)
    else:
        pool = commit_latent_rows(pools, latents, block_tables, positions,
                                  dcp_pool_map, owner_table=dcp_owner_table, live=live)
        tail = (pool,)
    if index_cache is not None and not _config().fused_index_commit:
        # The MLA layers hand their encoded index keys out in new-value rows 0 and 1.
        key_bytes, exponents = dsa_cache.index_key_bytes(new_values[:, :, 0], new_values[:, :, 1])
        if group_rows is not None:  # the group's rows, as the latents above
            key_bytes, exponents = key_bytes[: group_rows.shape[0]], exponents[: group_rows.shape[0]]
        index_cache = commit_index_keys(index_cache, key_bytes, exponents, block_tables, positions,
                                        owner_table=dcp_owner_table, live=live)
        if seeds is not None:
            index_cache = dsa_cache.store_select_seeds(index_cache, states[-1])
        tail += (index_cache, *index_debug)
    if aux is not None:
        return logits[0], aux, conv_slots, recurrent_slots, *tail
    return logits[0], conv_slots, recurrent_slots, *tail


def _post_state_sources(state_index, post_state_rows, group_slots, sequence_rows):
    """Each KDA state row's post-state row to read its input recurrent state from (-1: its slot): a
    sequence's first row whose bank entry is the same live entry the last verify's sequence in these
    rows committed from ``post_state_rows`` (``[targets | sources]``, one entry a sequence)."""
    sequences = post_state_rows.shape[0] // 2
    if state_index.shape[0] != sequences * sequence_rows:
        raise ValueError("post_state_rows: the last verify's [targets | sources] of this verify's shape")
    targets, sources = post_state_rows[:sequences], post_state_rows[sequences:]
    first = state_index[::sequence_rows]
    chained = (first % group_slots != 0) & (first == targets)
    rows = jnp.full(state_index.shape, -1, jnp.int32)
    return rows.at[::sequence_rows].set(jnp.where(chained, sources, -1).astype(jnp.int32))


def commit_index_keys(index_cache, key_bytes, exponents, block_tables, positions, *, owner_table=None, live=None):
    """Write each row's encoded index keys (``key_bytes [batch, 24, 128]``,
    ``exponents [batch, 24]`` uint8) into Kimi-K3.1's index-key cache on the
    rank that owns its position, at the token its latent row takes
    (:func:`commit_latent_rows`; inside ``shard_map`` over ``tp``)."""
    return dsa_cache.commit_index_rows(
        index_cache, key_bytes, exponents, block_tables, positions,
        member=mla_dcp.owner_index(owner_table) % mla_dcp.GROUP, group=mla_dcp.GROUP,
        global_pages=mla_dcp.GLOBAL_PAGES, live=live)
