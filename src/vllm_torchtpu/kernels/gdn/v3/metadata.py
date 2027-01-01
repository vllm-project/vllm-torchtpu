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

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels.gdn.v3 import config, memory_ref


def prefill_ckpt_offset_is_valid(
    offsets: jax.Array, query_lens: jax.Array
) -> jax.Array:
    """Returns whether offsets lies strictly within (0, query_lens)."""
    return jnp.logical_and(offsets > 0, offsets < query_lens)


def mask_prefill_ckpt_requests(
    offsets: jax.Array, indices: jax.Array, query_lens: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Normalizes invalid or unreserved prefill checkpoint entries to (0, -1)."""
    has_ckpt = jnp.logical_and(
        prefill_ckpt_offset_is_valid(offsets, query_lens), indices >= 0
    )
    return jnp.where(has_ckpt, offsets, 0), jnp.where(has_ckpt, indices, -1)


def _roll_to_front(x: jax.Array, start: jax.Array) -> jax.Array:
    """jnp.roll(x, -start, axis=0): x[(i + start) mod n] at i, as one select-reduce.

    jnp.roll's dynamic form (a doubled copy, then a dynamic slice) costs two
    ops per array; this one fuses with its neighbours.
    """
    n = x.shape[0]
    positions = jnp.arange(n)
    src = positions + jnp.remainder(start, n)
    src = jnp.where(src >= n, src - n, src)
    picks = (positions[None, :] == src[:, None]).reshape(n, n, *[1] * (x.ndim - 1))
    return jnp.sum(jnp.where(picks, x[None], 0), axis=1)


def _tile_owners(s_idx_to_start_p_id: jax.Array, max_tiles: int) -> jax.Array:
    """The last sequence whose tiles start at or before each tile."""
    tiles = jnp.arange(max_tiles)
    starts_by_tile = s_idx_to_start_p_id[None, :-1] <= tiles[:, None]
    return jnp.sum(starts_by_tile, axis=1, dtype=jnp.int32) - 1


def compute_batched_seq_metadata(
    cfg: config.GDNConfig,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    read_offsets: jax.Array,
    end_seq: jax.Array,
    ckpt_indices: jax.Array | None = None,
) -> memory_ref.MetadataRef:
    """Metadata for computing multiple sequences per tile.

    A sequence contributes exactly one tile holding all of its query tokens:
    a single decoded token, or a speculative verify window of up to
    `cfg.window_size` of them. The initial state is read from
    `state_indices[s] + read_offsets[s]` and one state checkpoint per window
    position is written back to `state_indices[s] + t`.
    """

    max_seqs = seq_lens.size
    all_seqs = jnp.arange(max_seqs)

    # NOTE: Only supports use case where query_lens[i] <= cfg.window_size where
    # i < end_seq. This must be guaranteed by the function caller.
    # TODO(kyuyeunk): Add error handling when above condition is not met.
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    is_valid_seqs = jnp.where(all_seqs < end_seq, True, False)
    has_initial_state = (seq_lens - query_lens) > 0
    all_valid_seqs = jnp.where(is_valid_seqs, all_seqs, 0)

    return memory_ref.MetadataRef.create(
        cfgs=cfg,
        num_tiles=pl.cdiv(end_seq, cfg.tile_size),
        p_id_to_s_idx=all_valid_seqs,
        p_id_to_r_base=query_start_loc[all_valid_seqs],
        p_id_to_r_size=jnp.where(is_valid_seqs, query_lens, 0),
        p_id_is_first_tile=is_valid_seqs,
        p_id_is_last_tile=is_valid_seqs,
        s_idx_has_initial_state=has_initial_state,
        s_idx_to_state_indices=state_indices,
        s_idx_to_read_offset=read_offsets,
        s_idx_to_ckpt_indices=ckpt_indices,
    )


def compute_per_seq_metadata(
    cfg: config.GDNConfig,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    read_offsets: jax.Array,
    start_seq: jax.Array,
    end_seq: jax.Array,
    ckpt_indices: jax.Array | None = None,
    prefill_ckpt_offsets: jax.Array | None = None,
    prefill_ckpt_indices: jax.Array | None = None,
) -> memory_ref.MetadataRef:
    """Metadata for computing single sequence per tile.

    `read_offsets` selects the checkpoint a resuming sequence's initial state
    is read from. It is 0 in the common cases (a fresh or chunked prefill
    resumes from the single state its previous chunk wrote), but a
    prefix-cache resume on the unified pool may land on a boundary state
    block whose committed state is a non-zero checkpoint from a verify step.
    The final state is always written to checkpoint 0.

    When prefill_ckpt_offsets and prefill_ckpt_indices are provided, sequences
    with a valid checkpoint split their tile grid at R = query_start + offset
    into [query_start, R) and [R, query_end), ensuring row R always lands on a
    tile boundary regardless of chunk_size.
    """
    max_seqs = seq_lens.size
    max_tokens = cfg.batch_size
    all_seqs = jnp.arange(max_seqs)
    # Each sequence adds at most two partial tiles (one per side of a prefill
    # checkpoint) to the bucket's whole tiles. The per-tile arrays below live
    # in SMEM, where each 32 KiB costs ~1.3 us of copy-in per call, so they
    # are sized to this bound rather than to the bucket. The bound ignores
    # whether checkpoints are given, so both layouts keep the same shapes.
    max_tiles = min(max_tokens, max_tokens // cfg.chunk_size + 2 * max_seqs)
    all_tiles = jnp.arange(max_tiles)

    # Shift to ensure first element is for start_seq.
    query_start_loc = _roll_to_front(query_start_loc, start_seq)
    seq_lens = _roll_to_front(seq_lens, start_seq)
    state_indices = _roll_to_front(state_indices, start_seq)
    read_offsets = _roll_to_front(read_offsets, start_seq)
    if ckpt_indices is not None:
        # Sequence-major axis only: the checkpoint axis must stay put or the
        # read offset would select another slot's block. A single checkpoint
        # rolls flat, as the state indices it is derived from (XLA CSEs it).
        if ckpt_indices.shape[1] == 1:
            ckpt_indices = _roll_to_front(ckpt_indices[:, 0], start_seq)[:, None]
        else:
            ckpt_indices = _roll_to_front(ckpt_indices, start_seq)
    has_prefill_ckpt_input = prefill_ckpt_offsets is not None
    assert has_prefill_ckpt_input == (prefill_ckpt_indices is not None)
    if prefill_ckpt_offsets is not None:
        assert prefill_ckpt_indices is not None
        prefill_ckpt_offsets = _roll_to_front(prefill_ckpt_offsets, start_seq)
        prefill_ckpt_indices = _roll_to_front(prefill_ckpt_indices, start_seq)

    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    # NOTE: query_lens is used for calculating num_tiles. Defensive programming
    # that masks out all the other values (seq_lens, state_indices) are not needed
    # since they will not be visited as long as num_tiles is correct.
    num_seqs = end_seq - start_seq
    query_lens = jnp.where(all_seqs < num_seqs, query_lens, 0)

    s_idx_to_prefill_ckpt_row = s_idx_to_prefill_ckpt_index = None
    ckpt_split_row = s_idx_to_num_pre_ckpt_tiles = None
    if prefill_ckpt_offsets is not None:
        assert prefill_ckpt_indices is not None
        # query_lens is 0 past num_seqs, so padded slots get no checkpoint.
        prefill_ckpt_offsets, s_idx_to_prefill_ckpt_index = mask_prefill_ckpt_requests(
            prefill_ckpt_offsets, prefill_ckpt_indices, query_lens
        )
        ckpt_split_row = query_start_loc[:-1] + prefill_ckpt_offsets
        s_idx_to_prefill_ckpt_row = jnp.where(
            prefill_ckpt_offsets > 0, ckpt_split_row, -1
        )

    # Calculate number of tiles needed for each sequence.
    if prefill_ckpt_offsets is not None:
        assert prefill_ckpt_indices is not None
        s_idx_to_num_pre_ckpt_tiles = pl.cdiv(prefill_ckpt_offsets, cfg.chunk_size)
        s_idx_to_num_tiles = s_idx_to_num_pre_ckpt_tiles + pl.cdiv(
            query_lens - prefill_ckpt_offsets, cfg.chunk_size
        )
    else:
        s_idx_to_num_tiles = pl.cdiv(query_lens, cfg.chunk_size)
    # Calculate starting p_id of each sequence: the exclusive cumulative sum,
    # as a masked sum (a cumulative sum lowers to a reduce-window and copies).
    s_idx_to_start_p_id = jnp.sum(
        jnp.where(
            all_seqs[None, :] < jnp.arange(max_seqs + 1)[:, None],
            s_idx_to_num_tiles[None, :],
            0,
        ),
        axis=1,
    )
    # Map tile index to seq index: the last sequence whose tiles start at or
    # before the tile. Consider following case:
    # s_idx_to_num_tiles = [1 2 3 0 1]
    # s_idx_to_start_p_id = [0 1 3 6 6 7]
    # p_id_to_s_idx = [0 1 1 2 2 2 4 4 ...]
    # For the non-negative tile counts above this equals jnp.repeat(all_seqs,
    # s_idx_to_num_tiles, total_repeat_length=max_tiles), the padding past
    # num_tiles included (the kernel never reads it). Compares over the
    # [tile, seq] grid, and selects by it for the per-tile reads below, fuse
    # into a few reductions; the repeat (a scatter) and one gather per read
    # each cost an op.
    p_id_to_s_idx = _tile_owners(s_idx_to_start_p_id, max_tiles)
    is_tile_seq = all_seqs[None, :] == p_id_to_s_idx[:, None]

    def per_tile(s_idx_values: jax.Array) -> jax.Array:
        """s_idx_values[p_id_to_s_idx], for `max_seqs` values."""
        return jnp.sum(jnp.where(is_tile_seq, s_idx_values[None, :], 0), axis=1)

    # Map program id (p_id) to tile id of a sequence.
    p_id_to_t_id = all_tiles - per_tile(s_idx_to_start_p_id[:-1])
    if ckpt_split_row is not None and s_idx_to_num_pre_ckpt_tiles is not None:
        num_pre_ckpt_tiles = per_tile(s_idx_to_num_pre_ckpt_tiles)
        is_pre_ckpt = p_id_to_t_id < num_pre_ckpt_tiles
        tile_split_row = per_tile(ckpt_split_row)
        segment_start = jnp.where(
            is_pre_ckpt, per_tile(query_start_loc[:-1]), tile_split_row
        )
        segment_end = jnp.where(
            is_pre_ckpt, tile_split_row, per_tile(query_start_loc[1:])
        )
        segment_t_id = jnp.where(
            is_pre_ckpt, p_id_to_t_id, p_id_to_t_id - num_pre_ckpt_tiles
        )
        p_id_to_r_base = segment_start + segment_t_id * cfg.chunk_size
        p_id_to_r_size = jnp.minimum(segment_end - p_id_to_r_base, cfg.tile_size)
    else:
        # Map tile index to starting row of its activation.
        p_id_to_r_base = per_tile(query_start_loc[:-1]) + p_id_to_t_id * cfg.chunk_size
        # Calculate number of rows to calculate / fetch for each tile.
        p_id_to_r_size = jnp.minimum(
            per_tile(query_start_loc[1:]) - p_id_to_r_base,
            cfg.tile_size,
        )

    # Calculate predicate used for state DMA. State is read if program id (p_id)
    # is the first tile of a sequence and the sequence had been computed before
    # (chunked prefill, decode, etc). State is written if the program id is the
    # last tile of a sequence.
    has_initial_state = (seq_lens - query_lens) > 0
    p_id_is_first_tile = p_id_to_t_id == 0
    p_id_is_last_tile = p_id_to_t_id == (per_tile(s_idx_to_num_tiles) - 1)

    # NOTE: Since query_lens[i] = 0 where i >= num_seqs, s_idx_to_num_tiles[i]
    # where i >= num_seqs will also be 0. Therefore, s_idx_to_num_tiles.sum()
    # will contain number of tiles for valid sequence.
    num_tiles = s_idx_to_num_tiles.sum()

    return memory_ref.MetadataRef.create(
        cfgs=cfg,
        num_tiles=num_tiles,
        p_id_to_s_idx=p_id_to_s_idx,
        p_id_to_r_base=p_id_to_r_base,
        p_id_to_r_size=p_id_to_r_size,
        p_id_is_first_tile=p_id_is_first_tile,
        p_id_is_last_tile=p_id_is_last_tile,
        s_idx_has_initial_state=has_initial_state,
        s_idx_to_state_indices=state_indices,
        s_idx_to_read_offset=read_offsets,
        s_idx_to_ckpt_indices=ckpt_indices,
        s_idx_to_prefill_ckpt_row=s_idx_to_prefill_ckpt_row,
        s_idx_to_prefill_ckpt_index=s_idx_to_prefill_ckpt_index,
    )
