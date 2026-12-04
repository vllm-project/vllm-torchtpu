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
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.gdn.v3 import config, memory_ref

# Bounds for the TPU SMEM tile-map builder (5 * max_tokens * 4B in SMEM).
_SMEM_META_MIN_TOKENS = 64
_SMEM_META_MAX_TOKENS = 16384
_SMEM_META_MAX_TOKENS_CAP = 32768
_SMEM_META_MAX_SEQS = 2048


def _smem_meta_max_tokens() -> int:
    """Return max token length fitting in TPU SMEM with scalar headroom."""
    try:
        smem_bytes = int(getattr(pltpu.get_tpu_info(), "smem_capacity_bytes", 0))
    except Exception:
        return _SMEM_META_MAX_TOKENS
    if smem_bytes <= 0:
        return _SMEM_META_MAX_TOKENS
    # Reserve 128 KiB for per-seq input SMEM tables and compiler scalar scratch.
    budget_tokens = max(_SMEM_META_MAX_TOKENS, (smem_bytes - 131072) // 20)
    return min(_SMEM_META_MAX_TOKENS_CAP, budget_tokens)


def _build_per_seq_tile_maps_smem(
    max_tokens: int,
    max_seqs: int,
    chunk_size: int,
    tile_size: int,
    query_start_loc: jax.Array,
    s_idx_to_num_tiles: jax.Array,
    num_seqs: jax.Array,
    num_tiles: jax.Array,
    all_tokens: jax.Array,
    ckpt_split_row: jax.Array | None,
    s_idx_to_num_pre_ckpt_tiles: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build per-tile metadata maps in one SMEM kernel to avoid XLA gather_fusions."""
    has_ckpt = ckpt_split_row is not None and s_idx_to_num_pre_ckpt_tiles is not None
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    out_shapes = [jax.ShapeDtypeStruct((max_tokens,), jnp.int32)] * 5
    num_seqs_1d = num_seqs.astype(jnp.int32).reshape((1,))

    if has_ckpt:
        assert ckpt_split_row is not None and s_idx_to_num_pre_ckpt_tiles is not None

        def _kernel_ckpt(
            qsl_ref,
            ckpt_row_ref,
            npre_ref,
            ntiles_ref,
            ns_ref,
            out_sidx_ref,
            out_rbase_ref,
            out_rsize_ref,
            out_first_ref,
            out_last_ref,
        ):
            ns = jnp.minimum(jnp.maximum(ns_ref[0], 0), max_seqs)

            def _seq_body(s, cur_p):
                nt = ntiles_ref[s]
                q0 = qsl_ref[s]
                q1 = qsl_ref[s + 1]
                npre = npre_ref[s]
                cr = ckpt_row_ref[s]

                def _tile_body(t, p):
                    @pl.when(p < max_tokens)
                    def _write():
                        is_pre = t < npre
                        seg_s = jnp.where(is_pre, q0, cr)
                        seg_e = jnp.where(is_pre, cr, q1)
                        seg_t = jnp.where(is_pre, t, t - npre)
                        rb = seg_s + seg_t * chunk_size
                        out_sidx_ref[p] = s
                        out_rbase_ref[p] = rb
                        out_rsize_ref[p] = jnp.minimum(seg_e - rb, tile_size)
                        out_first_ref[p] = jnp.where(t == 0, 1, 0)
                        out_last_ref[p] = jnp.where(t == nt - 1, 1, 0)

                    return p + 1

                return jax.lax.fori_loop(0, nt, _tile_body, cur_p)

            jax.lax.fori_loop(0, ns, _seq_body, jnp.int32(0))

        p_sidx, p_rbase, p_rsize, p_first, p_last = pl.pallas_call(
            _kernel_ckpt,
            out_shape=out_shapes,
            in_specs=[smem] * 5,
            out_specs=[smem] * 5,
            grid=(),
            name="build_per_seq_tile_maps_smem_ckpt",
            compiler_params=pltpu.CompilerParams(dimension_semantics=()),
        )(
            query_start_loc.astype(jnp.int32),
            ckpt_split_row.astype(jnp.int32),
            s_idx_to_num_pre_ckpt_tiles.astype(jnp.int32),
            s_idx_to_num_tiles.astype(jnp.int32),
            num_seqs_1d,
        )
    else:

        def _kernel_plain(
            qsl_ref,
            ntiles_ref,
            ns_ref,
            out_sidx_ref,
            out_rbase_ref,
            out_rsize_ref,
            out_first_ref,
            out_last_ref,
        ):
            ns = jnp.minimum(jnp.maximum(ns_ref[0], 0), max_seqs)

            def _seq_body(s, cur_p):
                nt = ntiles_ref[s]
                q0 = qsl_ref[s]
                q1 = qsl_ref[s + 1]

                def _tile_body(t, p):
                    @pl.when(p < max_tokens)
                    def _write():
                        rb = q0 + t * chunk_size
                        out_sidx_ref[p] = s
                        out_rbase_ref[p] = rb
                        out_rsize_ref[p] = jnp.minimum(q1 - rb, tile_size)
                        out_first_ref[p] = jnp.where(t == 0, 1, 0)
                        out_last_ref[p] = jnp.where(t == nt - 1, 1, 0)

                    return p + 1

                return jax.lax.fori_loop(0, nt, _tile_body, cur_p)

            jax.lax.fori_loop(0, ns, _seq_body, jnp.int32(0))

        p_sidx, p_rbase, p_rsize, p_first, p_last = pl.pallas_call(
            _kernel_plain,
            out_shape=out_shapes,
            in_specs=[smem] * 3,
            out_specs=[smem] * 5,
            grid=(),
            name="build_per_seq_tile_maps_smem",
            compiler_params=pltpu.CompilerParams(dimension_semantics=()),
        )(
            query_start_loc.astype(jnp.int32),
            s_idx_to_num_tiles.astype(jnp.int32),
            num_seqs_1d,
        )

    valid = all_tokens < num_tiles
    return (
        jnp.where(valid, p_sidx, 0),
        jnp.where(valid, p_rbase, 0),
        jnp.where(valid, p_rsize, 0),
        jnp.logical_and(valid, p_first != 0),
        jnp.logical_and(valid, p_last != 0),
    )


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

    # Pad per-tile SMEM tables up to a multiple of cfg.tile_size so partial
    # final tiles never index past max_seqs in SmemWrapper.
    pad_seqs = (-max_seqs) % cfg.tile_size
    p_id_to_s_idx = all_valid_seqs
    p_id_to_r_base = query_start_loc[all_valid_seqs]
    p_id_to_r_size = jnp.where(is_valid_seqs, query_lens, 0)
    p_id_is_first_tile = is_valid_seqs
    p_id_is_last_tile = is_valid_seqs
    if pad_seqs > 0:
        p_id_to_s_idx = jnp.pad(p_id_to_s_idx, (0, pad_seqs))
        p_id_to_r_base = jnp.pad(p_id_to_r_base, (0, pad_seqs))
        p_id_to_r_size = jnp.pad(p_id_to_r_size, (0, pad_seqs))
        p_id_is_first_tile = jnp.pad(p_id_is_first_tile, (0, pad_seqs))
        p_id_is_last_tile = jnp.pad(p_id_is_last_tile, (0, pad_seqs))

    return memory_ref.MetadataRef.create(
        cfgs=cfg,
        num_tiles=pl.cdiv(end_seq, cfg.tile_size),
        p_id_to_s_idx=p_id_to_s_idx,
        p_id_to_r_base=p_id_to_r_base,
        p_id_to_r_size=p_id_to_r_size,
        p_id_is_first_tile=p_id_is_first_tile,
        p_id_is_last_tile=p_id_is_last_tile,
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
    all_tokens = jnp.arange(max_tokens)

    # Shift to ensure first element is for start_seq.
    query_start_loc = jnp.roll(query_start_loc, shift=-start_seq)
    seq_lens = jnp.roll(seq_lens, shift=-start_seq)
    state_indices = jnp.roll(state_indices, shift=-start_seq)
    read_offsets = jnp.roll(read_offsets, shift=-start_seq)
    if ckpt_indices is not None:
        # Sequence-major axis only: the checkpoint axis must stay put or the
        # read offset would select another slot's block.
        ckpt_indices = jnp.roll(ckpt_indices, shift=-start_seq, axis=0)
    has_prefill_ckpt_input = prefill_ckpt_offsets is not None
    assert has_prefill_ckpt_input == (prefill_ckpt_indices is not None)
    if prefill_ckpt_offsets is not None:
        assert prefill_ckpt_indices is not None
        prefill_ckpt_offsets = jnp.roll(prefill_ckpt_offsets, shift=-start_seq)
        prefill_ckpt_indices = jnp.roll(prefill_ckpt_indices, shift=-start_seq)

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
    has_initial_state = (seq_lens - query_lens) > 0
    # NOTE: Since query_lens[i] = 0 where i >= num_seqs, s_idx_to_num_tiles[i]
    # where i >= num_seqs will also be 0. Therefore, s_idx_to_num_tiles.sum()
    # will contain number of tiles for valid sequence.
    num_tiles = s_idx_to_num_tiles.sum()

    use_smem_kernel = (
        jax.default_backend() == "tpu"
        and _SMEM_META_MIN_TOKENS <= max_tokens <= _smem_meta_max_tokens()
        and 1 <= max_seqs <= _SMEM_META_MAX_SEQS
        and cfg.chunk_size > 0
        and query_start_loc.dtype == jnp.int32
    )
    if use_smem_kernel:
        (
            p_id_to_s_idx,
            p_id_to_r_base,
            p_id_to_r_size,
            p_id_is_first_tile,
            p_id_is_last_tile,
        ) = _build_per_seq_tile_maps_smem(
            max_tokens=max_tokens,
            max_seqs=max_seqs,
            chunk_size=int(cfg.chunk_size),
            tile_size=int(cfg.tile_size),
            query_start_loc=query_start_loc,
            s_idx_to_num_tiles=s_idx_to_num_tiles,
            num_seqs=num_seqs,
            num_tiles=num_tiles,
            all_tokens=all_tokens,
            ckpt_split_row=ckpt_split_row,
            s_idx_to_num_pre_ckpt_tiles=s_idx_to_num_pre_ckpt_tiles,
        )
    else:
        # Calculate starting p_id of each sequence.
        s_idx_to_start_p_id = jnp.cumulative_sum(
            s_idx_to_num_tiles, include_initial=True
        )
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
        p_id_to_s_idx = jnp.repeat(
            all_seqs, s_idx_to_num_tiles, total_repeat_length=max_tokens
        )
        # Map program id (p_id) to tile id of a sequence.
        p_id_to_t_id = all_tokens - s_idx_to_start_p_id[p_id_to_s_idx]
        if ckpt_split_row is not None and s_idx_to_num_pre_ckpt_tiles is not None:
            num_pre_ckpt_tiles = s_idx_to_num_pre_ckpt_tiles[p_id_to_s_idx]
            is_pre_ckpt = p_id_to_t_id < num_pre_ckpt_tiles
            segment_start = jnp.where(
                is_pre_ckpt,
                query_start_loc[p_id_to_s_idx],
                ckpt_split_row[p_id_to_s_idx],
            )
            segment_end = jnp.where(
                is_pre_ckpt,
                ckpt_split_row[p_id_to_s_idx],
                query_start_loc[p_id_to_s_idx + 1],
            )
            segment_t_id = jnp.where(
                is_pre_ckpt, p_id_to_t_id, p_id_to_t_id - num_pre_ckpt_tiles
            )
            p_id_to_r_base = segment_start + segment_t_id * cfg.chunk_size
            p_id_to_r_size = jnp.minimum(segment_end - p_id_to_r_base, cfg.tile_size)
        else:
            # Map tile index to starting row of its activation.
            p_id_to_r_base = (
                query_start_loc[p_id_to_s_idx] + p_id_to_t_id * cfg.chunk_size
            )
            # Calculate number of rows to calculate / fetch for each tile.
            p_id_to_r_size = jnp.minimum(
                query_start_loc[p_id_to_s_idx + 1] - p_id_to_r_base,
                cfg.tile_size,
            )

        # Calculate predicate used for state DMA. State is read if program id (p_id)
        # is the first tile of a sequence and the sequence had been computed before
        # (chunked prefill, decode, etc). State is written if the program id is the
        # last tile of a sequence.
        p_id_is_first_tile = p_id_to_t_id == 0
        p_id_is_last_tile = p_id_to_t_id == (s_idx_to_num_tiles[p_id_to_s_idx] - 1)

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
