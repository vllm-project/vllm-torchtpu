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
# Provenance: copied from src/vllm_torchtpu/kernels/gdn/v3/metadata.py at
# 5e8bbc8ff07b16beb8b08920ebe5a5a29a294d65.
#   Owned by models/qwen4_exp from this copy on.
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

import dataclasses

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from vllm_torchtpu.models.qwen4_exp.experimental import envs
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3 import (
    config,
    memory_ref,
)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class GdnSlotRows:
    """Per-sequence state indices and read offsets of every GDN layer of the
    step, [layers, num_seqs] each, and this layer's row (int32 [1]). Every
    layer passes the same stacks, so their glue (the read-offset gather, the
    PER_SEQ roll, the SMEM operand copies) is one computation a step."""

    state_indices: jax.Array
    read_offsets: jax.Array
    row: jax.Array

    def rows(self, stacked: jax.Array) -> memory_ref.SlotRows:
        return memory_ref.SlotRows(
            stacked.reshape(-1).astype(jnp.int32), self.row, stacked.shape[-1]
        )

    def rolled(self, shift) -> "GdnSlotRows":
        return GdnSlotRows(
            jnp.roll(self.state_indices, shift=shift, axis=1),
            jnp.roll(self.read_offsets, shift=shift, axis=1),
            self.row,
        )


def compute_batched_seq_metadata(
    cfg: config.GDNConfig,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    read_offsets: jax.Array,
    end_seq: jax.Array,
    ckpt_indices: jax.Array | None = None,
    slot_rows: GdnSlotRows | None = None,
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

    # q38 GDN-FIX F1: the kernel reads the per-slot arrays at
    # p_id * seq_tile_size + idx for every slot of every tile, so they are
    # padded to whole tiles (padding slots: invalid, 0 rows, sequence 0, so no
    # state read or write); unpadded, a seat count that is not a multiple of
    # the tile read past the arrays' end.
    t = cfg.seq_tile_size
    pad = (-is_valid_seqs.size) % t
    valid = jnp.pad(is_valid_seqs, (0, pad))
    return memory_ref.MetadataRef.create(
        cfgs=cfg,
        num_tiles=pl.cdiv(end_seq, cfg.tile_size),
        p_id_to_s_idx=jnp.pad(all_valid_seqs, (0, pad)),
        p_id_to_r_base=jnp.pad(query_start_loc[all_valid_seqs], (0, pad)),
        p_id_to_r_size=jnp.pad(jnp.where(is_valid_seqs, query_lens, 0), (0, pad)),
        p_id_is_first_tile=valid,
        p_id_is_last_tile=valid,
        s_idx_has_initial_state=has_initial_state,
        s_idx_to_state_indices=(
            state_indices
            if slot_rows is None
            else slot_rows.rows(slot_rows.state_indices)
        ),
        s_idx_to_read_offset=(
            read_offsets
            if slot_rows is None
            else slot_rows.rows(slot_rows.read_offsets)
        ),
        s_idx_to_ckpt_indices=ckpt_indices,
    )


def roll_per_seq_inputs(
    query_start_loc: jax.Array,
    seq_lens: jax.Array,
    state_indices: jax.Array,
    read_offsets: jax.Array,
    start_seq: jax.Array,
    ckpt_indices: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None]:
    """Shifts the per-sequence inputs so the first element is `start_seq`.

    The PER_SEQ metadata reads these rolled arrays. They depend only on the
    step's metadata, so a caller running many GDN layers per step may roll
    them once and pass them to `compute_per_seq_metadata(prerolled=True)`.
    """
    query_start_loc = jnp.roll(query_start_loc, shift=-start_seq)
    seq_lens = jnp.roll(seq_lens, shift=-start_seq)
    state_indices = jnp.roll(state_indices, shift=-start_seq)
    read_offsets = jnp.roll(read_offsets, shift=-start_seq)
    if ckpt_indices is not None:
        # Sequence-major axis only: the checkpoint axis must stay put or the
        # read offset would select another slot's block.
        ckpt_indices = jnp.roll(ckpt_indices, shift=-start_seq, axis=0)
    return query_start_loc, seq_lens, state_indices, read_offsets, ckpt_indices


def per_seq_tile_slots(cfg: config.GDNConfig, max_seqs: int, tile_sized: bool) -> int:
    """Length of the PER_SEQ per-tile metadata arrays.

    A sequence of `q` tokens takes `cdiv(q, chunk)` tiles, so a call takes at
    most `cdiv(batch, chunk) + max_seqs` of them. Two spare slots keep the
    pipeline's one-tile lookahead past the last tile on entries that the
    token-sized arrays hold there too (the `jnp.repeat` fill).
    """
    if not tile_sized:
        return cfg.batch_size
    return min(cfg.batch_size, pl.cdiv(cfg.batch_size, cfg.chunk_size) + max_seqs + 2)


def compute_per_seq_metadata(
    cfg: config.GDNConfig,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    read_offsets: jax.Array,
    start_seq: jax.Array,
    end_seq: jax.Array,
    ckpt_indices: jax.Array | None = None,
    prerolled: bool = False,
    prefill_ckpt: tuple[jax.Array, jax.Array] | None = None,
    tile_sized: bool = False,
    state_rows: jax.Array | None = None,
    slot_rows: GdnSlotRows | None = None,
) -> memory_ref.MetadataRef:
    """Metadata for computing single sequence per tile.

    `read_offsets` selects the checkpoint a resuming sequence's initial state
    is read from. It is 0 in the common cases (a fresh or chunked prefill
    resumes from the single state its previous chunk wrote), but a
    prefix-cache resume on the unified pool may land on a boundary state
    block whose committed state is a non-zero checkpoint from a verify step.
    The final state is always written to checkpoint 0.

    With `prerolled`, the per-sequence inputs already went through
    `roll_per_seq_inputs` with this `start_seq`.

    `prefill_ckpt` is `(offsets, blocks)`, both `[max_seqs]` and indexed like
    `seq_lens` (never prerolled): sequence `s` also writes the state after
    its first `offsets[s]` query tokens to source block `blocks[s]`, an
    internal prefill checkpoint (VLLM_TPU_MAMBA_TAIL_FOLD). The offset must be
    a multiple of `cfg.chunk_size`: the tile ending there is marked as a last
    tile with that block as its destination, and the next tile still resumes
    from the carry. Offset or block 0 means none.

    `state_rows` is `[max_seqs]`, indexed like `seq_lens` (never prerolled):
    sequence `s` writes its final state (checkpoint 0) after its first
    `state_rows[s]` query tokens instead of after its last one, when that is
    fewer than its query tokens. It must then be a multiple of
    `cfg.chunk_size`: the tile ending there is the sequence's last tile and
    the tiles after it compute outputs but write no state (0: no tile writes
    it). Micro-batched sequence-parallel halves use it so that a request
    crossing into the next half leaves the state at a tile boundary of its
    own tile grid (VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN).
    """
    max_seqs = seq_lens.size
    max_tokens = per_seq_tile_slots(cfg, max_seqs, tile_sized)
    all_seqs = jnp.arange(max_seqs)
    all_tokens = jnp.arange(max_tokens)

    if not prerolled:
        query_start_loc, seq_lens, state_indices, read_offsets, ckpt_indices = (
            roll_per_seq_inputs(
                query_start_loc,
                seq_lens,
                state_indices,
                read_offsets,
                start_seq,
                ckpt_indices,
            )
        )
        if slot_rows is not None:
            slot_rows = slot_rows.rolled(-start_seq)

    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    # NOTE: query_lens is used for calculating num_tiles. Defensive programming
    # that masks out all the other values (seq_lens, state_indices) are not needed
    # since they will not be visited as long as num_tiles is correct.
    num_seqs = end_seq - start_seq
    query_lens = jnp.where(all_seqs < num_seqs, query_lens, 0)

    # Calculate number of tiles needed for each sequence.
    s_idx_to_num_tiles = pl.cdiv(query_lens, cfg.chunk_size)
    # Calculate starting p_id of each sequence.
    s_idx_to_start_p_id = jnp.cumulative_sum(s_idx_to_num_tiles, include_initial=True)
    # Map tile index to seq index.
    # Consider following case:
    # all_seqs = [0 1 2 3 4]
    # s_idx_to_num_tiles = [1 2 3 0 1]
    # jnp.repeat will return following results:
    # p_id_to_s_idx = [0 1 1 2 2 2 4]
    # This means p_id_to_s_idx[i] will point to its corresponding seq index.

    # NOTE: To make jnp.repeat jit compilable, we add total_repeat_length. This
    # introduces padding to p_id_to_s_idx[i] where i >= num_tiles. Since the
    # kernel only checks value up-to p_id_to_s_idx[num_tiles-1], padded value
    # will not impact kernel execution.
    if envs.VLLM_TPU_GDN_META_NO_REPEAT:
        # Single static [max_seqs, max_tokens] prefix sum without jnp.repeat or
        # jax.lax.map while_loop (e.g. 14 * 6400 = 89,600 < 0.35 MiB on PP=8).
        p_id_to_s_idx = jnp.sum(
            s_idx_to_start_p_id[1:, None] <= all_tokens[None, :],
            axis=0,
            dtype=jnp.int32,
        )
        p_id_to_s_idx = jnp.minimum(p_id_to_s_idx, max_seqs - 1)
    elif envs.VLLM_TPU_GDN_SCATTER_FREE_META:
        # Scatter-free VPU prefix lookup: avoids SparseCore scatter_offload.
        starts_hi = s_idx_to_start_p_id[1:, None]
        if max_seqs * max_tokens <= 65536:
            p_id_to_s_idx = jnp.sum(
                starts_hi <= all_tokens[None, :], axis=0, dtype=jnp.int32
            )
        else:
            tile = max(1, min(max_tokens, 65536 // max(1, max_seqs)))
            pad = (-max_tokens) % tile
            padded_toks = (
                jnp.pad(all_tokens, (0, pad), constant_values=max_tokens)
                if pad
                else all_tokens
            )
            p_id_to_s_idx = jax.lax.map(
                lambda t: jnp.sum(starts_hi <= t[None, :], axis=0, dtype=jnp.int32),
                padded_toks.reshape(-1, tile),
            ).reshape(-1)[:max_tokens]
        p_id_to_s_idx = jnp.minimum(p_id_to_s_idx, max_seqs - 1)
    else:
        p_id_to_s_idx = jnp.repeat(
            all_seqs, s_idx_to_num_tiles, total_repeat_length=max_tokens
        )
    # Map program id (p_id) to tile id of a sequence.
    p_id_to_t_id = all_tokens - s_idx_to_start_p_id[p_id_to_s_idx]
    # Map tile index to starting row of its activation.
    p_id_to_r_base = query_start_loc[p_id_to_s_idx] + p_id_to_t_id * cfg.chunk_size
    # Calculate number of rows to calculate / fetch for each tile.
    p_id_to_r_size = jnp.minimum(
        query_start_loc[p_id_to_s_idx + 1] - p_id_to_r_base,
        cfg.tile_size,
    )

    # Calculate predicate used for state DMA. State is read if program id (p_id)
    # is the first tile of a sequence and the sequence had been computed before
    # (chunked prefill, decode, etc). State is written if the program id is the
    # last tile of a sequence.
    has_initial_state = (seq_lens - query_lens) > 0
    p_id_is_first_tile = p_id_to_t_id == 0
    p_id_is_last_tile = p_id_to_t_id == (s_idx_to_num_tiles[p_id_to_s_idx] - 1)
    if state_rows is not None:
        rows = jnp.roll(state_rows.astype(jnp.int32), shift=-start_seq)
        tile_rows = rows[p_id_to_s_idx]
        cut = tile_rows < query_lens[p_id_to_s_idx]
        p_id_is_last_tile = jnp.where(
            cut, (p_id_to_t_id + 1) * cfg.chunk_size == tile_rows, p_id_is_last_tile
        )
    p_id_to_state_override = None
    if prefill_ckpt is not None:
        ckpt_offsets, ckpt_blocks = (
            jnp.roll(x.astype(jnp.int32), shift=-start_seq) for x in prefill_ckpt
        )
        tile_offset = ckpt_offsets[p_id_to_s_idx]
        tile_block = ckpt_blocks[p_id_to_s_idx]
        is_ckpt_tile = (
            (tile_offset > 0)
            & (tile_block > 0)
            & ((p_id_to_t_id + 1) * cfg.chunk_size == tile_offset)
        )
        p_id_is_last_tile = p_id_is_last_tile | is_ckpt_tile
        p_id_to_state_override = jnp.where(is_ckpt_tile, tile_block, 0)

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
        s_idx_to_state_indices=(
            state_indices
            if slot_rows is None
            else slot_rows.rows(slot_rows.state_indices)
        ),
        s_idx_to_read_offset=(
            read_offsets
            if slot_rows is None
            else slot_rows.rows(slot_rows.read_offsets)
        ),
        s_idx_to_ckpt_indices=ckpt_indices,
        p_id_to_state_override=p_id_to_state_override,
    )
