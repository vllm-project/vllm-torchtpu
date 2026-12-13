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
# Provenance: model-owned copy of
# src/vllm_torchtpu/kernels/deepseek_v4/streamindex_topk/streamindex_topk.py
#   (reference at 33ee547ba947, Qwen3.8 changes through
#   9f3e367d205c3ce2b5978037954317cefd16095d). Ported from main since: the
#   shared scheduling-group counter of #3307 (via config.py) and the static
#   `scheduling_group_slot` argument of #2059 (default None, the counter path
#   the Qwen3.8 callers take).
#   Owned by models/qwen4_exp from this copy on.
"""TPU-Friendly StreamIndex Top-K kernel."""

import dataclasses
import functools
import logging
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from ... import envs
from ...kernels.sparsecore_topk import (
    BITS_NEG_INF,
    sc_topk_padded_rows,
    sparsecore_topk,
    sparsecore_topk_dcp_merge,
)
from ...kernels.streamindex_topk import (
    bref_override,
    config,
    dcp_sc_compact,
    metadata,
)
from ...kernels.streamindex_topk import (
    components as indexing,
)
from ...kernels.streamindex_topk.topk_backend import (
    SparseCoreTopK,
    TopKBackend,
)

try:
    from vllm_torchtpu.logger import init_logger

    logger = init_logger(__name__)
except ImportError:
    logger = logging.getLogger(__name__)

MlaCase = config.MlaCase
KVLayout = config.KVLayout
DEFAULT_BUFFER_COUNT = config.DEFAULT_BUFFER_COUNT
DEFAULT_VMEM_LIMIT_BYTES = 100 * 1024 * 1024
DCP_AXIS_NAME = "dcp"
_DEFAULT_TOPK_BACKEND = SparseCoreTopK()

_PADDED_ROWS_LOGGED: set[tuple[int, int, int, int]] = set()


def _log_padded_rows(rows: int, padded: int, cols: int, k: int) -> None:
    """Trace-time engagement line for ``VLLM_TPU_QSA_INDEXER_PADDED_ROWS``."""
    key = (rows, padded, cols, k)
    if key in _PADDED_ROWS_LOGGED:
        return
    _PADDED_ROWS_LOGGED.add(key)
    logger.info(
        "StreamIndex padded score rows ENGAGED: %d score rows allocated as %d "
        "(%d positions, k %d) (VLLM_TPU_QSA_INDEXER_PADDED_ROWS)",
        rows,
        padded,
        cols,
        k,
    )


def log_padded_rows_bind(layer_prefix: str) -> str | None:
    """Bind-time engagement line for ``VLLM_TPU_QSA_INDEXER_PADDED_ROWS``."""
    if not envs.VLLM_TPU_QSA_INDEXER_PADDED_ROWS:
        return None
    logger.info(
        "StreamIndex padded score rows bound: decision=ARMED layer=%s "
        "(VLLM_TPU_QSA_INDEXER_PADDED_ROWS=1)",
        layer_prefix,
    )
    return "ARMED"


cp_local_to_global = metadata.cp_local_to_global
cp_local_length = metadata.cp_local_length
cp_owner_rank = metadata.cp_owner_rank
cp_global_to_local = metadata.cp_global_to_local
cp_rank_as_data = metadata.cp_rank_as_data


def cdiv(a, b):
    assert b != 0
    return (a + b - 1) // b


def align_to(x, a):
    return cdiv(x, a) * a


def get_dtype_bitwidth(dtype):
    return jax.dtypes.itemsize_bits(dtype)


def get_dtype_packing(dtype):
    bits = get_dtype_bitwidth(dtype)
    return 32 // bits


@dataclasses.dataclass(frozen=True)
class _BlockedPrefillConfig:
    """Multi-token (prefill / mixed) scoring layout and tiling configuration.

    The head reduction runs over blocks of `tok_blk` tokens and `lane_chunk` KV
    positions. Heads are dealt round-robin into one group per MXU (head `h` goes
    to group `h % G`), and the cached queries are ordered `(head_group,
    token_block, head, token)`: each chunk's `q @ k` is one matmul per head
    group, which the compiler spreads over the MXUs, and every MXU emits its rows
    in the exact order the per-head accumulation consumes them. The
    lane-broadcast indexer weights are cached once per q block instead of being
    rebuilt every step.
    """

    enabled: bool
    tok_blk: int
    num_tok_blks: int
    num_head_groups: int
    heads_per_group: int
    rows_per_group_tok_blk: int
    rows_per_group: int
    lane_chunk: int
    num_lane_chunks: int
    tiles_per_chunk: int
    strided_score_store: bool
    score_pitch: int
    bf16_reduce: bool
    wb_dtype: Any

    @classmethod
    def create(
        cls,
        *,
        bq_sz: int,
        bkv_sz: int,
        num_q_heads: int,
        q_dtype: Any,
        seq_batch_size: int,
        per_token_scores: bool = False,
    ) -> "_BlockedPrefillConfig":
        """Computes the blocked-prefill layout parameters for a kernel pass."""
        tok_blk = math.gcd(bq_sz, 32)
        num_tok_blks = bq_sz // tok_blk
        num_head_groups = math.gcd(num_q_heads, pltpu.get_tpu_info().num_mxus)
        heads_per_group = num_q_heads // num_head_groups

        lane_chunk = math.gcd(bkv_sz, 256)
        num_lane_chunks = bkv_sz // lane_chunk
        tiles_per_chunk = lane_chunk // 128

        q_sublane_tiling = 8 * get_dtype_packing(q_dtype)
        enabled = (
            seq_batch_size == 1
            and bq_sz > 1
            and tok_blk % q_sublane_tiling == 0
            and not per_token_scores
        )

        # Scores are written straight into the [bq, nsub, 128] block with strided
        # stores when every token owns whole (8, 128) tiles of it.
        num_sublanes_bkv = bkv_sz // 128
        strided_score_store = num_sublanes_bkv % 8 == 0
        # Rows between consecutive tokens of the VMEM score block. The sublanes of
        # one store must fall in distinct VMEM banks (row mod 32), so with a pitch
        # of nsub rows, a multiple of 16 for the usual block sizes, every strided
        # store splits into 2-row pieces (1-row at nsub = 32), and a bundle holding
        # two stores cannot also pop the MXU. A pitch of 8 mod 16 rows lets each
        # store cover 4 rows; the padding rows are never copied out.
        score_pitch = num_sublanes_bkv
        if enabled and strided_score_store and score_pitch % 16 == 0:
            score_pitch += 8

        # Reduced-precision head reduction (used for FP8 queries):
        # relu(q @ k) is rounded to bf16 and the weights are held in bf16, so each
        # weighted term is an exact bf16 x bf16 product accumulated in f32. The
        # compiler lowers that pattern to one multiply-accumulate per packed bf16
        # register, which halves the VPU work of the reduction; see
        # `reduce_token_block`. It needs whole packed (16, 128) tiles per token
        # block.
        bf16_reduce = (
            get_dtype_bitwidth(q_dtype) == 8
            or (
                q_dtype == jnp.bfloat16
                and envs.VLLM_TPU_QSA_PREFILL_INDEXER_BF16_REDUCE
            )
        ) and tok_blk % 16 == 0
        wb_dtype = jnp.bfloat16 if bf16_reduce else jnp.float32

        return cls(
            enabled=enabled,
            tok_blk=tok_blk,
            num_tok_blks=num_tok_blks,
            num_head_groups=num_head_groups,
            heads_per_group=heads_per_group,
            rows_per_group_tok_blk=heads_per_group * tok_blk,
            rows_per_group=heads_per_group * bq_sz,
            lane_chunk=lane_chunk,
            num_lane_chunks=num_lane_chunks,
            tiles_per_chunk=tiles_per_chunk,
            strided_score_store=strided_score_store,
            score_pitch=score_pitch,
            bf16_reduce=bf16_reduce,
            wb_dtype=wb_dtype,
        )

    def cache_row(self, h: int, tb: int) -> int:
        """First `q_hm_ref` row of head `h` in token block `tb`."""
        g, hg = h % self.num_head_groups, h // self.num_head_groups
        return (
            g * self.rows_per_group
            + tb * self.rows_per_group_tok_blk
            + hg * self.tok_blk
        )


_STEP_FLAGS_LOGGED = False


def _log_step_flags_once(dense_step, tail_skip, bq_sz, bkv_p):
    """Trace-time proof (once per process, outside Dynamo) that a scoring
    kernel took the dense step / tail skip (VLLM_TPU_QSA_INDEXER_DENSE_STEP,
    VLLM_TPU_QSA_INDEXER_TAIL_SKIP)."""
    global _STEP_FLAGS_LOGGED
    if not _STEP_FLAGS_LOGGED:
        _STEP_FLAGS_LOGGED = True
        from vllm_torchtpu.logger import init_logger

        init_logger(__name__).warning(
            "StreamIndex decode flags active: dense_step=%s tail_skip=%d "
            "(first traced kernel: bq %d, bkv_p %d)",
            bool(dense_step),
            tail_skip,
            bq_sz,
            bkv_p,
        )


def kernel(
    # Prefetch
    seq_lens_ref,  # [max_num_seqs]
    page_indices_ref,  # [max_num_seqs * pages_per_seq]
    cu_q_lens_ref,  # [max_num_seqs + 1]
    start_end_seq_idx_ref,  # [3] (start_seq, end_seq, chunk_token_start)
    metadata_ref,  # MetadataRef
    cp_rank_ref,  # [1]
    # Input
    q_hbm_ref,  # Shape: [max_num_tokens, num_q_heads, head_dim], Memory: HBM
    indexer_weights_hbm_ref,  # Shape: [max_num_tokens, num_q_heads], Memory: HBM
    cache_kv_hbm_ref,
    # HEAD_ALONG_SUBLANE:
    #   [total_num_pages, page_size_per_kv_packing, kv_packing, lkv_dim]
    # SEQ_ALONG_LANE: [total_num_pages, kv_sublane_groups, kv_packing, page_size]
    # HBM scores, [chunk_tokens, num_sublanes_total, 128]: (out,), or
    # (donated_in, out) after the first pass. Only the last is ever read.
    *score_refs,
    compression_ratio: int,
    static_q_len: int | None,
    bkv_p: int,
    bq_sz: int,
    seq_batch_size: int,
    buffer_count: int = 3,
    case: MlaCase = MlaCase.MIXED,
    kv_layout: KVLayout = KVLayout.HEAD_ALONG_SUBLANE,
    cp_size: int = 1,
    interleave_c: int = 1,
    chunk_idx: int = 0,
    components: indexing.StreamIndexComponents | None = None,
    score_rows: int | None = None,
):
    """Executes the n-buffered Pallas scoring pipeline for StreamIndex Top-K.

    ``score_rows``: when the output holds more rows than the chunk (the
    SparseCore top-k's padded row count), only its first ``score_rows`` rows
    are written.
    """
    scores_hbm_ref = score_refs[-1]
    chunk_rows = scores_hbm_ref.shape[0] if score_rows is None else score_rows
    buffer_cnt = buffer_count
    # One-token blocks already use the decode expression.
    per_token_scores = (
        components is not None and components.per_token_scores and bq_sz > 1
    )
    dense_step = per_token_scores and components.dense_step
    tail_skip = (
        components.tail_skip
        if components is not None
        and seq_batch_size == 1
        and kv_layout == KVLayout.HEAD_ALONG_SUBLANE
        else 0
    )
    seq_along_lane = kv_layout == KVLayout.SEQ_ALONG_LANE
    if dense_step or tail_skip:
        _log_step_flags_once(dense_step, tail_skip, bq_sz, bkv_p)

    _, num_q_heads, head_dim = q_hbm_ref.shape
    if dense_step and not (
        num_q_heads == 4
        and seq_batch_size == 1
        and not seq_along_lane
        and (bq_sz == 4 or bq_sz % 8 == 0)
    ):
        raise ValueError(
            "dense_step scores 4 index heads, one sequence a tile, a 4-row or "
            f"8k-row q block on HEAD_ALONG_SUBLANE keys; got {num_q_heads=}, "
            f"{seq_batch_size=}, {bq_sz=}, {kv_layout=}"
        )

    if seq_along_lane:
        # [total_num_pages, kv_sublane_groups, kv_packing, page_size] where the
        # leading `head_dim` sublane rows hold the FP8 key bytes and the next row
        # holds the per-token UE8M0 scale.
        (_, kv_sublane_groups, kv_packing, page_size) = cache_kv_hbm_ref.shape
        kv_head_dim_groups = head_dim // kv_packing
        page_size_per_kv_packing = page_size // kv_packing
    else:
        (
            _,
            page_size_per_kv_packing,
            kv_packing,
            _,
        ) = cache_kv_hbm_ref.shape
        page_size = page_size_per_kv_packing * (
            kv_packing if components is None else components.keys.packing
        )
        kv_sublane_groups = None
        kv_head_dim_groups = None

    max_num_seqs = seq_lens_ref.shape[0]
    num_page_indices = page_indices_ref.shape[0]

    key_lanes = 0 if components is None else components.key_lanes
    key_lane_offset = 0 if components is None else components.key_lane_offset
    if seq_along_lane and (key_lanes or key_lane_offset):
        raise ValueError("key_lanes needs the HEAD_ALONG_SUBLANE layout")
    if key_lanes >= cache_kv_hbm_ref.shape[-1] and not key_lane_offset:
        key_lanes = 0
    if key_lane_offset and not key_lanes:
        key_lanes = cache_kv_hbm_ref.shape[-1] - key_lane_offset

    table_expansion = (1, 1, 0) if components is None else components.table_expansion
    if seq_along_lane and table_expansion != (1, 1, 0):
        raise ValueError("an expanded page table needs the HEAD_ALONG_SUBLANE layout")
    if table_expansion != (1, 1, 0) and num_page_indices % max_num_seqs:
        raise ValueError("an expanded page table needs whole entries per sequence")
    pages_per_seq = num_page_indices // max_num_seqs * table_expansion[0]

    bkv_sz_per_kv_packing = bkv_p * page_size_per_kv_packing
    bkv_sz = bkv_p * page_size
    num_sublanes_bkv = bkv_sz // 128
    shift_comp = (compression_ratio - 1).bit_length()

    # The schedule holds every chunk's steps back to back, so this chunk starts
    # where the chunks before it end and runs `num_steps[chunk_idx]` steps.
    step_offset = sum(metadata_ref.num_steps[m] for m in range(chunk_idx))

    def seq_tile(p_id):
        """Sequence tile scheduled at pipeline step `p_id`."""
        return metadata_ref.batch_tile_idx[step_offset + p_id]

    def bq_block(p_id):
        """Query block scheduled at pipeline step `p_id`."""
        return metadata_ref.bq_idx[step_offset + p_id]

    def bkv_block(p_id):
        """KV block scheduled at pipeline step `p_id`."""
        return metadata_ref.bkv_idx[step_offset + p_id]

    prefill_cfg = _BlockedPrefillConfig.create(
        bq_sz=bq_sz,
        bkv_sz=bkv_sz,
        num_q_heads=num_q_heads,
        q_dtype=q_hbm_ref.dtype,
        seq_batch_size=seq_batch_size,
        per_token_scores=per_token_scores,
    )

    q_spec = pl.BlockSpec(
        (pl.BoundedSlice(seq_batch_size * bq_sz), num_q_heads, head_dim),
        lambda p_id: (seq_tile(p_id), bq_block(p_id), 0),
        pipeline_mode=pl.Buffered(buffer_count=buffer_cnt, use_lookahead=True),
    )
    weights_spec = pl.BlockSpec(
        (pl.BoundedSlice(seq_batch_size * bq_sz), num_q_heads),
        lambda p_id: (seq_tile(p_id), bq_block(p_id), 0),
        pipeline_mode=pl.Buffered(buffer_count=buffer_cnt, use_lookahead=True),
    )
    if seq_along_lane:
        kv_spec = pl.BlockSpec(
            (
                pl.BoundedSlice(seq_batch_size),
                kv_sublane_groups,
                kv_packing,
                bkv_sz,
            ),
            lambda p_id: (seq_tile(p_id), 0, 0, bkv_block(p_id)),
            pipeline_mode=pl.Buffered(buffer_count=buffer_cnt, use_lookahead=True),
        )
    else:
        kv_spec = pl.BlockSpec(
            (
                pl.BoundedSlice(seq_batch_size),
                bkv_sz_per_kv_packing,
                kv_packing,
                key_lanes or cache_kv_hbm_ref.shape[-1],
            ),
            lambda p_id: (seq_tile(p_id), 0, bkv_block(p_id), 0),
            pipeline_mode=pl.Buffered(buffer_count=buffer_cnt, use_lookahead=True),
        )
    out_spec = pl.BlockSpec(
        (pl.BoundedSlice(seq_batch_size * bq_sz), prefill_cfg.score_pitch, 128),
        lambda p_id: (seq_tile(p_id), bq_block(p_id), bkv_block(p_id), 0),
        pipeline_mode=pl.Buffered(buffer_count=2, use_lookahead=False),
    )

    q_alloc = bref_override.StreamIndexQBufferedRef.input(
        spec=q_spec,
        dtype_or_type=q_hbm_ref,
        buffer_count=buffer_cnt,
        use_lookahead=True,
        bq_sz=bq_sz,
        seq_batch_size=seq_batch_size,
        chunk_tokens=chunk_rows,
        chunk_idx=chunk_idx,
    )
    weights_alloc = bref_override.StreamIndexQBufferedRef.input(
        spec=weights_spec,
        dtype_or_type=indexer_weights_hbm_ref,
        buffer_count=buffer_cnt,
        use_lookahead=True,
        bq_sz=bq_sz,
        seq_batch_size=seq_batch_size,
        chunk_tokens=chunk_rows,
        chunk_idx=chunk_idx,
    )
    if seq_along_lane:
        kv_alloc = bref_override.StreamIndexKVSeqAlongLaneBufferedRef.input(
            spec=kv_spec,
            dtype_or_type=cache_kv_hbm_ref,
            buffer_count=buffer_cnt,
            use_lookahead=True,
            bkv_p=bkv_p,
            page_size=page_size,
            pages_per_seq=pages_per_seq,
            seq_batch_size=seq_batch_size,
            chunk_idx=chunk_idx,
        )
    else:
        # A coalesced copy moves whole table entries: groups of whole entries.
        expansion = table_expansion[0]
        unit = (
            expansion
            if components is not None
            and components.coalesce_entries
            and expansion > 1
            and bkv_p % expansion == 0
            else 1
        )
        tail_group = -(-tail_skip // unit) * unit
        kv_alloc = bref_override.StreamIndexKVBufferedRef.input(
            spec=kv_spec,
            dtype_or_type=cache_kv_hbm_ref,
            buffer_count=buffer_cnt,
            use_lookahead=True,
            bkv_p=bkv_p,
            page_size_per_kv_packing=page_size_per_kv_packing,
            kv_packing=kv_packing,
            pages_per_seq=pages_per_seq,
            seq_batch_size=seq_batch_size,
            chunk_idx=chunk_idx,
            table_expansion=table_expansion,
            coalesce_entries=components is not None and components.coalesce_entries,
            lean_addresses=dense_step,
            tail_skip=(
                (tail_group, page_size, bkv_sz, shift_comp, cp_size, interleave_c)
                if tail_skip
                else None
            ),
            lanes=key_lanes,
            lane_offset=key_lane_offset,
        )
    o_alloc = bref_override.StreamIndexOBufferedRef.output(
        spec=out_spec,
        dtype_or_type=scores_hbm_ref,
        buffer_count=2,
        use_lookahead=False,
        bq_sz=bq_sz,
        num_sublanes=num_sublanes_bkv,
        seq_batch_size=seq_batch_size,
        chunk_idx=chunk_idx,
    )

    # ------------------------------------------------------------------------
    # SEQ_ALONG_LANE block access.
    #
    # The VMEM block is u8[seq_batch, kv_sublane_groups, kv_packing, bkv_sz]:
    # packed group g holds key dims [4g, 4g + 4) of every token, one byte per
    # dim, and group `kv_head_dim_groups` holds the UE8M0 scale in byte 0.
    # Viewed as u32, row `g * nt + j` (nt = bkv_sz // 128) is group g of lane
    # tile j, so a sublane-strided load of rows `j, j + nt, ...` yields the
    # [head_dim // 4, 128] words of lane tile j. Bitcasting those words to FP8
    # gives [head_dim, 128] with key dim 4g + i taken from byte i -- exactly the
    # MXU-native packed layout -- so no relayout is needed on the key path.
    # ------------------------------------------------------------------------
    num_lane_tiles_bkv = bkv_sz // 128

    def seq_along_lane_block_rows(bkv_vmem):
        return bkv_vmem.bitcast(jnp.uint32).reshape(
            seq_batch_size, kv_sublane_groups * num_lane_tiles_bkv, 128
        )

    def seq_along_lane_key_tile(rows, batch_idx, lane_tile_idx):
        """[head_dim, 128] FP8 keys of lane tile `lane_tile_idx`."""
        words = rows[
            batch_idx,
            pl.ds(lane_tile_idx, kv_head_dim_groups, stride=num_lane_tiles_bkv),
            :,
        ]
        return pltpu.bitcast(words, jnp.float8_e4m3fn)

    def seq_along_lane_scale_tile(rows, batch_idx, lane_tile_idx):
        """[1, 128] f32 dequantization scales of lane tile `lane_tile_idx`."""
        row = kv_head_dim_groups * num_lane_tiles_bkv + lane_tile_idx
        words = rows[batch_idx, pl.ds(row, 1), :]
        # UE8M0 holds a bare biased exponent, which is where f32 keeps its own:
        # moving byte 0 into the f32 exponent field yields 2^(e - 127) exactly
        # for every code the quantizer writes. The codes it never writes, 0 and
        # 0xFF, decode to 0 and +inf instead of e8m0's 2^-127 and NaN; selecting
        # those out is ~4% of SAL decode at batch 32.
        return pltpu.bitcast((words & 0xFF) << 23, jnp.float32)

    def transpose_to_head_major(bq_rows, n_tok):
        """[n_tok*H, D] head-minor rows -> [H*n_tok, D] head-major rows."""
        return bq_rows.transpose(1, 0, 2).reshape(num_q_heads * n_tok, head_dim)

    # Tokens per head in the cached head-major q block of the per-step path.
    # Whole 8-row sublane groups keep each head's [tokens, bkv] slice of q @ k
    # vreg-aligned: at the 7-token verify window a head straddles two groups,
    # and realigning every slice costs more VPU work than the reduction itself.
    # The zero pad rows are scored and dropped.
    hm_tok = align_to(bq_sz, 8)

    def pad_tokens(bq_rows, n_tok):
        """[n_tok, H, D] -> [hm_tok, H, D], zero rows appended."""
        if n_tok == hm_tok:
            return bq_rows
        pad = jnp.zeros((hm_tok - n_tok, *bq_rows.shape[1:]), bq_rows.dtype)
        return jnp.concatenate([bq_rows, pad], axis=0)

    def reduce_heads(bq_rows, bkv, bq_weights, head_major=False):
        """relu(q @ k) weighted-summed over heads.

        Args:
          bq_rows: [n_tok * num_q_heads, head_dim] queries, head-minor.
          bkv: the packed key block for this step.
          bq_weights: [n_tok, num_q_heads] indexer weights.

        Returns:
          [n_tok, bkv_sz] f32 weighted sum over heads.
        """
        n_tok = bq_weights.shape[0]
        w = bq_weights.astype(jnp.float32)

        def qk(rows):
            if seq_along_lane:
                # bkv is [head_dim, bkv_sz]: the MXU-native contraction layout.
                return jnp.einsum(
                    "nd,dm->nm", rows, bkv, preferred_element_type=jnp.float32
                )
            # bkv is [bkv_sz, head_dim].
            return jnp.einsum(
                "nd,md->nm", rows, bkv, preferred_element_type=jnp.float32
            )

        if n_tok == 1:
            # Decode. With a single query token there is no token axis to trade
            # against the head axis, so the plain vectorized form is cheapest.
            st = qk(bq_rows).reshape(n_tok, num_q_heads, -1)
            st = jnp.maximum(st, 0.0) * w[:, :, None]
            return st.sum(axis=1)

        # Prefill. Transpose to head-major if needed.
        if head_major:
            # The cached block carries `hm_tok` tokens per head.
            rows_hm, rows_tok = bq_rows, hm_tok
            w = jnp.pad(w, ((0, rows_tok - n_tok), (0, 0)))
        else:
            rows_hm, rows_tok = transpose_to_head_major(bq_rows, n_tok), n_tok
        st = qk(rows_hm).reshape(num_q_heads, rows_tok, -1)
        acc = jnp.maximum(st[0], 0.0) * w[:, 0:1]
        # Loop over heads 1..H-1, accumulating the sum of relu(st[h] * w[:, h]).
        for h in range(1, num_q_heads):
            relu_st = jnp.maximum(st[h], 0.0)  # relu
            acc = acc + relu_st * w[:, h : h + 1]  # fused multiply-add.
        return acc[:n_tok]

    def score_tokens(bq, bkv, scale_val, bq_weights, bq_pos_compressed, k_span, kv_len):
        """Decode scores of each token of a multi-token block, one at a time.

        One q @ k matmul covers the whole block; each output row depends only on
        its own query row, so slicing a token's `num_q_heads` rows reproduces its
        one-token decode product. The head reduction, scaling and masking then
        repeat the `n_tok == 1` decode expression per token, and the rows are
        stacked along the untiled leading axis, as the batched decode pass does.

        Args:
          bq: [n_tok * num_q_heads, head_dim] queries, head-minor.
          bkv: the packed key block for this step.
          scale_val: [1, bkv_sz] per-position key scales.
          bq_weights: [n_tok, num_q_heads] indexer weights.
          bq_pos_compressed: [n_tok] compressed causal positions.
          k_span: [1, bkv_sz] global compressed positions of this KV block.
          kv_len: completed compressed positions of the sequence.

        Returns:
          [n_tok, num_sublanes_bkv, 128] f32 masked scores.
        """
        n_tok = bq_weights.shape[0]
        w = bq_weights.astype(jnp.float32)
        if seq_along_lane:
            st_all = jnp.einsum(
                "nd,dm->nm", bq, bkv, preferred_element_type=jnp.float32
            )
        else:
            st_all = jnp.einsum(
                "nd,md->nm", bq, bkv, preferred_element_type=jnp.float32
            )
        valid_mask = k_span < kv_len
        ret = []
        for t in range(n_tok):
            st = st_all[t * num_q_heads : (t + 1) * num_q_heads].reshape(
                1, num_q_heads, -1
            )
            st = jnp.maximum(st, 0.0) * w[t : t + 1, :, None]
            s_summed = st.sum(axis=1) * scale_val
            causal_mask = k_span <= bq_pos_compressed[t : t + 1][:, None]
            mask = jnp.logical_and(valid_mask, causal_mask)
            s_summed = jnp.where(mask, s_summed, -jnp.inf)
            ret.append(s_summed.reshape(-1, num_sublanes_bkv, 128))
        return jnp.concatenate(ret, axis=0)

    def compute_scores(
        bq_vec,
        bkv_vec,
        scale_val_vec,
        bq_weights_vec,
        batch_start_seq_idx=None,
        bkv_idx=None,
        bq_pos_compressed_vec=None,
        cp_rank=0,
        q_is_head_major=False,
    ):
        assert len(bq_vec) == seq_batch_size
        assert len(bkv_vec) == seq_batch_size
        assert len(scale_val_vec) == seq_batch_size
        assert len(bq_weights_vec) == seq_batch_size
        ret = []

        for batch_idx in range(seq_batch_size):
            bq = bq_vec[batch_idx].reshape(-1, head_dim)
            bkv = bkv_vec[batch_idx]
            scale_val = scale_val_vec[batch_idx]
            bq_weights = bq_weights_vec[batch_idx]

            if per_token_scores:
                assert (
                    bkv_idx is not None
                    and batch_start_seq_idx is not None
                    and bq_pos_compressed_vec is not None
                )
                k_local = bkv_idx * bkv_sz + lax.broadcasted_iota(
                    jnp.int32, (1, bkv_sz), 1
                )
                k_span = cp_local_to_global(k_local, cp_rank, cp_size, interleave_c)
                seq_len = seq_lens_ref[batch_start_seq_idx + batch_idx]
                ret.append(
                    score_tokens(
                        bq,
                        bkv,
                        scale_val,
                        bq_weights,
                        bq_pos_compressed_vec[batch_idx],
                        k_span,
                        seq_len >> shift_comp,
                    )
                )
                continue

            s_summed = reduce_heads(bq, bkv, bq_weights, head_major=q_is_head_major)
            # Positions a token cannot see are left unmasked, as in
            # `blocked_prefill_step`: the top-k reads each row only up to its
            # `row_lengths` entry, the causal and end-of-sequence limit.
            s_summed = s_summed * scale_val
            ret.append(s_summed.reshape(-1, num_sublanes_bkv, 128))
        return jnp.concatenate(ret, axis=0)

    def step_body(q_vmem, weights_vmem, bkv_vmem, scores_vmem, q_hm_ref=None):
        p_id = pl.program_id(0)
        bkv_idx = bkv_block(p_id)

        if q_hm_ref is not None:
            # The head-major reordering depends only on the q block, but the grid
            # iterates kv innermost (`bkv_idx = step % num_bkv`), so bq_idx is held
            # fixed for a whole run of steps. Reordering once per q block instead of
            # once per step avoids redoing identical work num_bkv times; `bkv_idx
            # == 0` marks exactly the first step of each new q block.
            @pl.when(bkv_idx == 0)
            def _():
                q_hm_ref[...] = transpose_to_head_major(
                    pad_tokens(q_vmem[...], bq_sz), hm_tok
                )

            bq_vec = [q_hm_ref[...]]
        else:
            q_data = q_vmem[...].reshape(seq_batch_size, -1, head_dim)
            bq_vec = [q_data[batch_idx] for batch_idx in range(seq_batch_size)]
        w_data = weights_vmem[...].reshape(seq_batch_size, -1, num_q_heads)
        bq_weights_vec = [w_data[batch_idx] for batch_idx in range(seq_batch_size)]

        batch_start_seq_idx = None
        bq_pos_compressed_vec = None
        cp_rank = 0
        if per_token_scores:
            batch_start_seq_idx = seq_tile(p_id)
            bq_idx = bq_block(p_id)
            cp_rank = cp_rank_ref[0]
            # Blocks are laid out from the chunk's first token, 0 when unchunked.
            chunk_start = start_end_seq_idx_ref[2]
            bq_pos_compressed_vec = []
            for batch_idx in range(seq_batch_size):
                s_l = seq_lens_ref[batch_start_seq_idx + batch_idx]
                q_s = cu_q_lens_ref[batch_start_seq_idx + batch_idx]
                q_e = cu_q_lens_ref[batch_start_seq_idx + batch_idx + 1]
                q_l = q_e - q_s
                # Offset of this block's first token within the sequence.
                block_start = bq_idx * bq_sz + jnp.maximum(0, chunk_start - q_s)
                q_pos = s_l - q_l + block_start + jnp.arange(bq_sz, dtype=jnp.int32)
                if components is not None:
                    q_pos = components.schedule.positions(q_pos)
                bq_pos_compressed_vec.append(q_pos >> shift_comp)

        bkvs = []
        bkv_scales = []
        for batch_idx in range(seq_batch_size):
            if components is not None:
                keys, scales = components.keys.read(
                    bkv_vmem.at[batch_idx], bkv_sz, head_dim
                )
                bkvs.append(keys)
                bkv_scales.append(scales)
            elif seq_along_lane:
                # Keys and scales come straight out of the packed block in their MXU
                # and lane layouts respectively; see `seq_along_lane_block_rows`.
                rows = seq_along_lane_block_rows(bkv_vmem)
                lane_tiles = range(num_lane_tiles_bkv)
                fp8_val = jnp.concatenate(
                    [
                        seq_along_lane_key_tile(rows, batch_idx, lane_tile_idx)
                        for lane_tile_idx in lane_tiles
                    ],
                    axis=1,
                )
                scale_val = jnp.concatenate(
                    [
                        seq_along_lane_scale_tile(rows, batch_idx, lane_tile_idx)
                        for lane_tile_idx in lane_tiles
                    ],
                    axis=1,
                )
                bkvs.append(fp8_val)
                bkv_scales.append(scale_val)
            else:
                bkv = bkv_vmem[batch_idx, :bkv_sz_per_kv_packing][...]
                flat_bkv = bkv.reshape(-1, bkv.shape[-1])
                fp8_val = pltpu.bitcast(flat_bkv[:, :head_dim], jnp.float8_e4m3fn)
                scale_val = pltpu.bitcast(
                    flat_bkv[:, head_dim : head_dim + 1].T, jnp.float8_e8m0fnu
                ).astype(jnp.float32)
                bkvs.append(fp8_val.reshape(bkv_sz, head_dim))
                bkv_scales.append(scale_val)

        scores = compute_scores(
            bq_vec,
            bkvs,
            bkv_scales,
            bq_weights_vec,
            batch_start_seq_idx=batch_start_seq_idx,
            bkv_idx=bkv_idx,
            bq_pos_compressed_vec=bq_pos_compressed_vec,
            cp_rank=cp_rank,
            q_is_head_major=q_hm_ref is not None,
        )
        scores_vmem[...] = pltpu.bitcast(scores, jnp.int32)

    # Rows of the head sums kept per lane tile: a 4-token block's sums are
    # repeated in both halves of one vreg.
    dense_sum_rows = 8 if bq_sz == 4 else bq_sz

    def dense_step_body(q_vmem, weights_vmem, bkv_vmem, scores_vmem, q_hm_ref, sum_ref):
        """`step_body` of a per-token block on whole vregs, same scores.

        Row h * bq + t of the cached head-major q block holds token t's head
        h, so head h's products for the block's tokens form one [bq, bkv]
        slab. The per-token decode expression sums the 4 heads as (h0 + h2) +
        (h1 + h3): its sublane reduction adds rows 4 apart, then 2, then 1,
        over the head rows padded with zeros. The slab sums pair the heads the
        same way, so every score keeps its operation order. The padding zeros
        also turn each -0.0 head term into +0.0 before any sum, which only
        changes a sum that comes out -0.0; such sums are set to +0.0 here.
        Token t's sums sit in row t of every 128-key lane tile; a
        sublane-strided load from `sum_ref` gathers them into its
        [num_sublanes_bkv, 128] score rows, where the masks run on dense
        vregs.

        Args:
          q_hm_ref: [num_q_heads * bq, head_dim] q block, head-major.
          sum_ref: [num_sublanes_bkv, dense_sum_rows, 128] f32 head sums.
        """
        p_id = pl.program_id(0)
        seq_idx = seq_tile(p_id)
        bq_idx = bq_block(p_id)
        bkv_idx = bkv_block(p_id)
        cp_rank = cp_rank_ref[0]

        # A q block's steps run back to back, kv innermost; bkv_idx == 0 is
        # the first step of each new block.
        @pl.when(bkv_idx == 0)
        def _():
            q_hm_ref[...] = transpose_to_head_major(q_vmem[...], bq_sz)

        w = weights_vmem[...].astype(jnp.float32)
        w_col = jnp.concatenate([w[:, h : h + 1] for h in range(num_q_heads)], axis=0)
        keys = components.keys.read_block(bkv_vmem, 0, bkv_sz, head_dim)
        st = jnp.einsum(
            "nd,md->nm", q_hm_ref[...], keys, preferred_element_type=jnp.float32
        )
        prod = jnp.maximum(st, 0.0) * w_col
        n = bq_sz
        if n % 8 == 0:
            sums = (prod[0:n] + prod[2 * n : 3 * n]) + (
                prod[n : 2 * n] + prod[3 * n : 4 * n]
            )
        else:
            # Rows 0-3 hold h0 + h2, rows 4-7 h1 + h3.
            pair = prod[0:8] + prod[8:16]
            sums = pair + pltpu.roll(pair, 4, 0)
        for j in range(num_sublanes_bkv):
            sum_ref[j] = sums[:, j * 128 : (j + 1) * 128]
        flat = sum_ref.reshape(num_sublanes_bkv * dense_sum_rows, 128)

        tile_shape = (num_sublanes_bkv, 128)
        k_local = bkv_idx * bkv_sz + (
            lax.broadcasted_iota(jnp.int32, tile_shape, 0) * 128
            + lax.broadcasted_iota(jnp.int32, tile_shape, 1)
        )
        k_span = cp_local_to_global(k_local, cp_rank, cp_size, interleave_c)
        s_l = seq_lens_ref[seq_idx]
        valid = k_span < (s_l >> shift_comp)
        q_s = cu_q_lens_ref[seq_idx]
        q_l = cu_q_lens_ref[seq_idx + 1] - q_s
        chunk_start = start_end_seq_idx_ref[2]
        block_start = bq_idx * bq_sz + jnp.maximum(0, chunk_start - q_s)
        for t in range(bq_sz):
            q_pos = components.schedule.positions(s_l - q_l + block_start + t)
            tok = flat[pl.ds(t, num_sublanes_bkv, stride=dense_sum_rows), :]
            tok = jnp.where(tok == 0.0, 0.0, tok)
            mask = jnp.logical_and(valid, k_span <= (q_pos >> shift_comp))
            scores_vmem[t] = pltpu.bitcast(jnp.where(mask, tok, -jnp.inf), jnp.int32)

    def blocked_prefill_step(
        q_vmem, weights_vmem, bkv_vmem, scores_vmem, q_hm_ref, wb_ref
    ):
        """Scores one (q block, kv block) step of the multi-token path.

        Args:
          q_vmem: [bq, H, D] query block.
          weights_vmem: [bq, H] indexer weights.
          bkv_vmem: the packed key block of this step.
          scores_vmem: [bq, score_pitch, 128] i32 output block, of which the
            first nsub rows of each token are copied out.
          q_hm_ref: [bq * H, D] cache of the q block in (head group, token block,
            head, token) row order.
          wb_ref: [num_tok_blks, H, tok_blk, 128] cache of the indexer weights,
            broadcast along lanes; bf16 for FP8 queries, f32 otherwise.
        """
        bkv_idx = bkv_block(pl.program_id(0))
        tok_blk = prefill_cfg.tok_blk
        num_tok_blks = prefill_cfg.num_tok_blks
        num_head_groups = prefill_cfg.num_head_groups
        heads_per_group = prefill_cfg.heads_per_group
        rows_per_group_tok_blk = prefill_cfg.rows_per_group_tok_blk
        rows_per_group = prefill_cfg.rows_per_group
        lane_chunk = prefill_cfg.lane_chunk
        num_lane_chunks = prefill_cfg.num_lane_chunks
        tiles_per_chunk = prefill_cfg.tiles_per_chunk
        score_pitch = prefill_cfg.score_pitch

        # The caches depend only on the q block, but the grid iterates kv
        # innermost (`bkv_idx = step % num_bkv`), so bq_idx is held fixed for a
        # whole run of steps. Rebuilding them once per q block instead of once per
        # step avoids redoing identical work num_bkv times; `bkv_idx == 0` marks
        # exactly the first step of each new q block.
        @pl.when(bkv_idx == 0)
        def _():
            w = weights_vmem[...].astype(jnp.float32)
            for tb in range(num_tok_blks):
                t0 = tb * tok_blk
                q_rows = transpose_to_head_major(q_vmem[pl.ds(t0, tok_blk)], tok_blk)
                for h in range(num_q_heads):
                    q_hm_ref[pl.ds(prefill_cfg.cache_row(h, tb), tok_blk)] = q_rows[
                        h * tok_blk : (h + 1) * tok_blk
                    ]
                    wb_ref[tb, h] = jnp.broadcast_to(
                        w[t0 : t0 + tok_blk, h : h + 1], (tok_blk, 128)
                    ).astype(wb_ref.dtype)

        # Positions a token cannot see are left unmasked. The SparseCore top-k
        # reads each score row only up to its `row_lengths` entry, which is
        # exactly the causal and end-of-sequence limit (`_effective_row_lengths`);
        # that same bound already keeps it off the KV blocks the schedule skips,
        # so masking here would only cost a pass over every diagonal block.

        if seq_along_lane:
            rows = seq_along_lane_block_rows(bkv_vmem)

            def load_chunk(c):
                tiles = range(c * tiles_per_chunk, (c + 1) * tiles_per_chunk)
                keys = jnp.concatenate(
                    [
                        seq_along_lane_key_tile(rows, 0, lane_tile_idx)
                        for lane_tile_idx in tiles
                    ],
                    1,
                )
                scales = jnp.concatenate(
                    [
                        seq_along_lane_scale_tile(rows, 0, lane_tile_idx)
                        for lane_tile_idx in tiles
                    ],
                    1,
                )
                return keys, scales

            def qk(q_rows, keys):
                # keys is [head_dim, lane_chunk]: the MXU-native contraction layout.
                return jnp.einsum(
                    "nd,dm->nm", q_rows, keys, preferred_element_type=jnp.float32
                )

        else:
            groups_per_chunk = lane_chunk // (
                kv_packing if components is None else components.keys.packing
            )

            def load_chunk(c):
                if components is not None:
                    return components.keys.read(
                        bkv_vmem.at[0, pl.ds(c * groups_per_chunk, groups_per_chunk)],
                        lane_chunk,
                        head_dim,
                    )
                blk = bkv_vmem[0, pl.ds(c * groups_per_chunk, groups_per_chunk)]
                flat = blk.reshape(lane_chunk, blk.shape[-1])
                keys = pltpu.bitcast(flat[:, :head_dim], jnp.float8_e4m3fn)
                scales = pltpu.bitcast(
                    flat[:, head_dim : head_dim + 1].T, jnp.float8_e8m0fnu
                ).astype(jnp.float32)
                return keys, scales

            def qk(q_rows, keys):
                # keys is [lane_chunk, head_dim].
                return jnp.einsum(
                    "nd,md->nm", q_rows, keys, preferred_element_type=jnp.float32
                )

        def reduce_token_block(sts, tb):
            """sum_h relu(st_h) * w_h over the rows of token block `tb`.

            Args:
              sts: per head group, the [rows_per_group, lane_chunk] q @ k block.
              tb: token block index.
            """
            acc = None
            for i in range(heads_per_group):
                # Consecutive heads come from different groups, and so from different
                # MXUs, so the accumulation drains every MXU at the rate it produces
                # results.
                for g, st in enumerate(sts):
                    r0 = tb * rows_per_group_tok_blk + i * tok_blk
                    st_h = st[r0 : r0 + tok_blk]
                    w_h = wb_ref[tb, i * num_head_groups + g]
                    if tiles_per_chunk > 1:
                        w_h = jnp.concatenate([w_h] * tiles_per_chunk, axis=1)
                    if prefill_cfg.bf16_reduce:
                        # Rounding before the relu is the same as rounding after
                        # it. The chain has to start from a product and add one
                        # unpacked bf16 x bf16 product per head for the compiler
                        # to fuse each packed pair of links into a single
                        # multiply-accumulate.
                        r = jnp.maximum(st_h.astype(jnp.bfloat16), 0)
                        term = r.astype(jnp.float32) * w_h.astype(jnp.float32)
                    else:
                        term = jnp.maximum(st_h, 0.0) * w_h
                    acc = term if acc is None else acc + term
            assert acc is not None
            return acc

        # Row `t * score_pitch + j` holds lane tile j of token t.
        scores_rows = (
            scores_vmem.reshape(bq_sz * score_pitch, 128)
            if prefill_cfg.strided_score_store
            else None
        )
        chunk_scores = []
        for c in range(num_lane_chunks):
            keys, scales = load_chunk(c)
            # Reload the cached rows for every chunk instead of keeping the whole q
            # block live in registers across chunks. Each head group is its own
            # matmul so that the groups can run on different MXUs.
            sts = [
                qk(q_hm_ref[pl.ds(g * rows_per_group, rows_per_group)], keys)
                for g in range(num_head_groups)
            ]
            tb_scores = []
            for tb in range(num_tok_blks):
                acc = reduce_token_block(sts, tb) * scales
                if scores_rows is None:
                    tb_scores.append(acc)
                    continue
                for jj in range(tiles_per_chunk):
                    lane_tile = c * tiles_per_chunk + jj
                    scores_rows[
                        pl.ds(
                            tb * tok_blk * score_pitch + lane_tile,
                            tok_blk,
                            stride=score_pitch,
                        )
                    ] = pltpu.bitcast(acc[:, jj * 128 : (jj + 1) * 128], jnp.int32)
            if scores_rows is None:
                chunk_scores.append(jnp.concatenate(tb_scores, axis=0))

        if scores_rows is None:
            s_summed = jnp.concatenate(chunk_scores, axis=1)
            scores_vmem[...] = pltpu.bitcast(
                s_summed.reshape(bq_sz, num_sublanes_bkv, 128), jnp.int32
            )

    def _run_all(q_hm_ref=None, wb_ref=None, sum_ref=None):
        if prefill_cfg.enabled:
            body = functools.partial(
                blocked_prefill_step, q_hm_ref=q_hm_ref, wb_ref=wb_ref
            )
        elif dense_step:
            body = functools.partial(
                dense_step_body, q_hm_ref=q_hm_ref, sum_ref=sum_ref
            )
        else:
            body = functools.partial(step_body, q_hm_ref=q_hm_ref)

        @pl.with_scoped(final_allocs=(q_alloc, weights_alloc, kv_alloc, o_alloc))
        def _run_pipeline(final_allocs):
            q_buf, weights_buf, kv_buf, o_buf = final_allocs
            pipeline_fn = pltpu.emit_pipeline(
                body,
                grid=(metadata_ref.num_steps[chunk_idx],),
                in_specs=(q_buf.spec, weights_buf.spec, kv_buf.spec),
                out_specs=o_buf.spec,
            )
            window_refs = (cu_q_lens_ref, metadata_ref, start_end_seq_idx_ref)
            pipeline_fn(
                (q_hbm_ref, *window_refs),
                (indexer_weights_hbm_ref, *window_refs),
                (cache_kv_hbm_ref, page_indices_ref, metadata_ref)
                + ((seq_lens_ref, cp_rank_ref) if tail_skip else ()),
                (scores_hbm_ref, *window_refs),
                allocations=(q_buf, weights_buf, kv_buf, o_buf),
            )

        _run_pipeline()

    # Only the multi-token path reorders q, and only a single sequence per tile
    # keeps the cached block unambiguous.
    if prefill_cfg.enabled:
        pl.run_scoped(
            _run_all,
            pltpu.VMEM((num_q_heads * bq_sz, head_dim), q_hbm_ref.dtype),
            pltpu.VMEM(
                (
                    prefill_cfg.num_tok_blks,
                    num_q_heads,
                    prefill_cfg.tok_blk,
                    128,
                ),
                prefill_cfg.wb_dtype,
            ),
        )
    elif dense_step:
        pl.run_scoped(
            _run_all,
            pltpu.VMEM((num_q_heads * bq_sz, head_dim), q_hbm_ref.dtype),
            sum_ref=pltpu.VMEM((num_sublanes_bkv, dense_sum_rows, 128), jnp.float32),
        )
    elif seq_batch_size == 1 and bq_sz > 1 and not per_token_scores:
        pl.run_scoped(
            _run_all,
            pltpu.VMEM((num_q_heads * hm_tok, head_dim), q_hbm_ref.dtype),
        )
    else:
        _run_all()

    ### ------- Kernel end ------- ###


def prepare_q_inputs(
    q: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim],
):
    _, actual_num_q_heads, actual_head_dim = q.shape
    q_packing = get_dtype_packing(q.dtype)
    num_q_heads = align_to(actual_num_q_heads, q_packing)
    head_dim = align_to(actual_head_dim, 128)
    q = jnp.pad(
        q,
        (
            (0, 0),
            (0, num_q_heads - actual_num_q_heads),
            (0, head_dim - actual_head_dim),
        ),
        constant_values=0,
    )
    return q


def prepare_index_weights(
    index_weights: jax.Array,  # [max_num_tokens, actual_num_q_heads],
    q_dtype,
):
    _, actual_num_q_heads = index_weights.shape
    index_weights = index_weights.astype(jnp.float32)
    num_q_heads = align_to(actual_num_q_heads, get_dtype_packing(q_dtype))
    index_weights = jnp.pad(
        index_weights,
        (
            (0, 0),
            (0, num_q_heads - actual_num_q_heads),
        ),
        constant_values=0,
    )
    return index_weights


def prepare_outputs(out):
    if out.ndim == 3:
        out = out.reshape(out.shape[0], -1)
    return out


# --------------------------------------------------------------------------
# KV cache layout helpers
# --------------------------------------------------------------------------
#
# The index cache stores, per compressed KV token, `head_dim` FP8 (e4m3) bytes
# followed by a single UE8M0 (e8m0) scale byte.
#
# HEAD_ALONG_SUBLANE puts the token on the sublane dimension, so the record
# must be padded out to a multiple of the 128-lane vector register width:
# `align_to(head_dim + 1, 128)`. For head_dim=128 that wastes 127 of every 256
# bytes of HBM traffic.
#
# SEQ_ALONG_LANE puts the token on the *lane* dimension, so the record only has
# to be padded out to a multiple of the sublane packing (4 for 8-bit data):
# `head_dim + kv_packing`. For head_dim=128 that is 132 bytes, a 1.94x
# reduction in HBM bytes per token.

# 8-bit KV data packs 4 values into every 32-bit sublane word.
KV_PACKING = 4

DEFAULT_INDEXER_KV_CACHE_MODE = "sal"
_INDEXER_KV_LAYOUT_FALLBACK_LOGGED: set[tuple[str, int | str]] = set()


def indexer_kv_layout(
    block_size: int,
    mode: str | None = None,
) -> KVLayout:
    """Returns the single-source `KVLayout` for an indexer K cache of `block_size`.

    `sal` requires `block_size` to be a positive multiple of 128 and is not
    supported by Raiden GLM Stage-3 admission (`build_glm_mla_pool_manifest` /
    `lower_glm_row_spans` require packed-row `HEAD_ALONG_SUBLANE` geometry).
    When `sal` is selected by default and Raiden GLM admission is enabled, or
    when `block_size < 128` or `block_size % 128 != 0`, this helper selects
    `KVLayout.HEAD_ALONG_SUBLANE` (logging a one-time warning) so cache
    allocation and op execution always agree on the layout. Explicitly
    requesting `sal` while Raiden GLM admission is enabled raises `ValueError`.
    """
    try:
        from vllm_torchtpu import envs  # experimental-env-read: PD admission

        raiden_glm_admission = (
            envs.use_raiden_glm_admission()  # experimental-env-read: PD admission
        )
    except ImportError:
        raiden_glm_admission = False

    if mode is None:
        raw_mode = DEFAULT_INDEXER_KV_CACHE_MODE
        explicit_mode = False
    else:
        raw_mode = mode
        explicit_mode = True
    resolved = raw_mode.strip().lower()
    if resolved not in ("xla", "has", "sal"):
        raise ValueError(
            f"Invalid indexer KV cache mode={raw_mode!r}; "
            "expected one of ('xla', 'has', 'sal')."
        )
    if resolved == "sal":
        if raiden_glm_admission:
            if explicit_mode:
                raise ValueError(
                    "Indexer KV cache mode 'sal' is incompatible with "
                    "Raiden GLM admission (TPU_USE_RAIDEN_KV_CACHE_MANAGER=1 and "
                    "TPU_RAIDEN_GLM_ADMISSION=1), which requires packed-row "
                    "HEAD_ALONG_SUBLANE layout for dsa.idx. Pass mode='has' (or "
                    "leave it unset to allow automatic fallback)."
                )
            key: tuple[str, int | str] = (resolved, "raiden_glm_admission")
            if key not in _INDEXER_KV_LAYOUT_FALLBACK_LOGGED:
                _INDEXER_KV_LAYOUT_FALLBACK_LOGGED.add(key)
                logger.warning(
                    "Default indexer KV cache mode 'sal' is incompatible "
                    "with Raiden GLM admission (which requires packed-row "
                    "HEAD_ALONG_SUBLANE layout for dsa.idx); falling back to "
                    "HEAD_ALONG_SUBLANE layout with 'has' writer.",
                )
            return KVLayout.HEAD_ALONG_SUBLANE
        if block_size < 128 or block_size % 128 != 0:
            key = (resolved, int(block_size))
            if key not in _INDEXER_KV_LAYOUT_FALLBACK_LOGGED:
                _INDEXER_KV_LAYOUT_FALLBACK_LOGGED.add(key)
                logger.warning(
                    "Indexer KV cache mode %r requires block_size to be a "
                    "positive multiple of 128 (got block_size=%d); falling back to "
                    "HEAD_ALONG_SUBLANE layout with 'has' writer.",
                    resolved,
                    block_size,
                )
            return KVLayout.HEAD_ALONG_SUBLANE
        return KVLayout.SEQ_ALONG_LANE
    return KVLayout.HEAD_ALONG_SUBLANE


def get_kv_cache_shape(
    total_num_pages: int,
    page_size: int,
    actual_head_dim: int,
    kv_layout: KVLayout | str = KVLayout.HEAD_ALONG_SUBLANE,
) -> tuple[int, ...]:
    """Returns the packed uint8 index KV cache shape for a given layout."""
    kv_layout = KVLayout.parse(kv_layout)
    if actual_head_dim % 64 != 0:
        unpacked = actual_head_dim - max(1, actual_head_dim // 128)
        if unpacked > 0 and unpacked % 64 == 0:
            actual_head_dim = unpacked
    head_dim = align_to(actual_head_dim, 128)
    if kv_layout == KVLayout.SEQ_ALONG_LANE:
        if page_size % 128 != 0:
            raise ValueError(
                "SEQ_ALONG_LANE requires page_size to be a multiple of the 128-lane"
                f" register width, got {page_size=}."
            )
        return (
            total_num_pages,
            head_dim // KV_PACKING + 1,
            KV_PACKING,
            page_size,
        )
    if page_size % KV_PACKING != 0:
        raise ValueError(
            "HEAD_ALONG_SUBLANE requires page_size to be a multiple of"
            f" {KV_PACKING}, got {page_size=}."
        )
    # `head_dim // 128` scale bytes are reserved to mirror the compressor's
    # record format, then the record is padded to the lane width.
    record_width = head_dim + head_dim // 128
    return (
        total_num_pages,
        page_size // KV_PACKING,
        KV_PACKING,
        align_to(record_width, 128),
    )


def convert_cache_to_seq_along_lane(
    cache_kv: jax.Array,  # uint8[pages, page_size // 4, 4, width]
    actual_head_dim: int,
) -> jax.Array:  # uint8[pages, head_dim // 4 + 1, 4, page_size]
    """Repacks a HEAD_ALONG_SUBLANE index cache into the SEQ_ALONG_LANE layout.

    This is a host-side (XLA) conversion intended for tests and for one-off
    migration of an existing cache; production callers should write the cache in
    the target layout directly.
    """
    total_num_pages, page_size_per_kv_packing, kv_packing, _ = cache_kv.shape
    page_size = page_size_per_kv_packing * kv_packing
    head_dim = align_to(actual_head_dim, 128)

    # [pages, page_size, width] -> keys and the single scale byte per token.
    flat = cache_kv.reshape(total_num_pages, page_size, -1)
    keys = flat[:, :, :head_dim]  # [pages, page_size, head_dim]
    scales = flat[:, :, head_dim : head_dim + 1]  # [pages, page_size, 1]
    # Pad the scale record out to a full packed sublane group.
    scales = jnp.pad(scales, ((0, 0), (0, 0), (0, KV_PACKING - 1)), constant_values=0)
    rows = jnp.concatenate([keys, scales], axis=-1)
    # [pages, page_size, head_dim + 4] -> [pages, head_dim + 4, page_size]
    rows = rows.swapaxes(1, 2)
    return rows.reshape(
        total_num_pages,
        (head_dim + KV_PACKING) // KV_PACKING,
        KV_PACKING,
        page_size,
    )


def _effective_row_lengths(
    seq_lens: jax.Array,  # i32[max_num_seqs]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    num_tokens: int,
    num_positions: int,
    compression_ratio: int,
    cp_rank: jax.Array | int = 0,
    cp_size: int = 1,
    interleave_c: int = 1,
    components: indexing.StreamIndexComponents | None = None,
) -> jax.Array:  # i32[num_tokens]
    """Visible compressed KV positions per token row of the score matrix.

    Under context parallelism the score matrix is rank-local, so the row length
    is the number of globally-visible positions that *this* rank owns.
    """
    max_num_seqs = seq_lens.shape[0]
    num_seqs = distribution[2]
    token_ids = jnp.arange(num_tokens, dtype=jnp.int32)
    seq_mask = token_ids[:, None] >= cu_q_lens[None, 1 : max_num_seqs + 1]
    seq_mask = jnp.where(jnp.arange(max_num_seqs)[None, :] < num_seqs, seq_mask, False)
    seq_ids = jnp.sum(seq_mask, axis=1)

    q_start = cu_q_lens[seq_ids]
    q_len = cu_q_lens[seq_ids + 1] - q_start
    seq_len = seq_lens[seq_ids]
    token_pos = seq_len - q_len + (token_ids - q_start)
    if components is not None:
        token_pos = components.schedule.positions(token_pos)
    kv_len = seq_len // compression_ratio
    visible = jnp.minimum(kv_len, token_pos // compression_ratio + 1)
    if components is not None:
        visible = components.schedule.visible_lengths(visible)
    visible = cp_local_length(visible, cp_rank, cp_size, interleave_c)
    valid = token_ids < cu_q_lens[num_seqs]
    return jnp.where(valid, jnp.minimum(visible, num_positions), 0)


@functools.partial(
    jax.jit,
    static_argnames=(
        "k",
        "compression_ratio",
        "num_kv_pages_per_block",
        "num_queries_per_block",
        "buffer_count",
        "vmem_limit_bytes",
        "decode_req_batch_size",
        "enable_early_exit",
        "kv_layout",
        "chunk_tokens",
        "cp_size",
        "interleave_size",
        "return_scores",
        "uniform_q_len",
        "components",
        "topk_backend",
        "decode_passes",
        "hoist_step_metadata",
        "tile_aligned_scores",
        "scheduling_group_slot",
        "score_scheduling_group_id",
        "topk_scheduling_group_id",
        "score_sublane_align",
        "early_exit_select",
        "scheduling_group_base",
        "return_step_metadata",
        "short_num_queries_per_block",
        "short_num_kv_pages_per_block",
        "short_components",
        "sc2_overlap",
    ),
)
def streamindex_topk(
    q: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim]
    indexer_weights: jax.Array,  # [max_num_tokens, actual_num_q_heads]
    # D = align_to(actual_head_dim, 128); W = align_to(D + D // 128, 128)
    # HEAD_ALONG_SUBLANE: uint8[pages, page_size // 4, 4, W]
    # SEQ_ALONG_LANE:     uint8[pages, D // 4 + 1, 4, page_size]
    cache_kv: jax.Array,
    seq_lens: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    k: int,
    compression_ratio: int,
    num_kv_pages_per_block: tuple[int, int, int] | int | None = None,
    num_queries_per_block: tuple[int, int, int] | int | None = None,
    buffer_count: tuple[int, int, int] | int | None = DEFAULT_BUFFER_COUNT,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    decode_req_batch_size: int = 4,
    enable_early_exit: bool = False,
    kv_layout: KVLayout | str = KVLayout.HEAD_ALONG_SUBLANE,
    chunk_tokens: int | None = None,
    cp_size: int = 1,
    cp_rank: jax.Array | int = 0,
    interleave_size: int = 1,
    return_scores: bool = False,
    uniform_q_len: int | None = None,
    components: indexing.StreamIndexComponents | None = None,
    topk_backend: TopKBackend = _DEFAULT_TOPK_BACKEND,
    decode_passes: bool = True,
    hoist_step_metadata: bool = False,
    tile_aligned_scores: bool = False,
    scheduling_group_slot: int | None = None,
    score_scheduling_group_id: int | None = None,
    topk_scheduling_group_id: int | None = None,
    carry: Any = None,
    score_sublane_align: int = 1,
    early_exit_select: bool = False,
    scheduling_group_base: int | None = None,
    step_metadata: Any = None,
    return_step_metadata: bool = False,
    short_seq_end: jax.Array | None = None,
    short_num_queries_per_block: int | None = None,
    short_num_kv_pages_per_block: int | None = None,
    short_components: indexing.StreamIndexComponents | None = None,
    sc2_overlap: bool | None = None,
) -> Any:
    """StreamIndex Top-K retrieval.

    ``tile_aligned_scores=True`` rounds each token's score rows up to a whole
    (8, 128) int32 tile. The HBM scores are then the row-major flat array the
    SparseCore top-k reads, so the hand-off can lower to a bitcast rather than
    a relayout copy (no HLO dump attached here; whether XLA picks matching
    layouts is not verified in this change); the padding is past every
    ``row_lengths`` and never read.

    ``hoist_step_metadata=True`` builds the step-level metadata (and the pass
    schedules of a single-chunk call) outside the early-exit ``lax.cond``, and
    each pass schedule without the empty-pass ``lax.cond``, so XLA can CSE
    them across the layers of a step.

    ``decode_passes=False`` emits only the mixed pass. The caller must then pass
    ``distribution = [0, 0, n]``, so the mixed pass covers every sequence; this
    drops two launches that are empty when no sequence is a 1-token decode.

    Args:
      q: concatenated all sequences' queries.
      indexer_weights: concatenated all sequences' indexer weights.
      cache_kv: the current kv cache, packed as uint8. Its shape depends on
        `kv_layout`. With `D = align_to(actual_head_dim, 128)`: *
        `HEAD_ALONG_SUBLANE`: `[total_num_pages, page_size // 4, 4, align_to(D + D
        // 128, 128)]`. Tokens sit on the sublane dimension; each token's lane
        record holds its `D` FP8 key bytes followed by `D // 128` UE8M0 scale
        bytes, padded out to a multiple of the 128-lane register width. For
        `D=128` that is 129 useful bytes stored in 256. * `SEQ_ALONG_LANE`:
        `[total_num_pages, D // 4 + 1, 4, page_size]`. Tokens sit on the lane
        dimension; sublane rows `[0, D)` hold the FP8 key bytes, row `D` holds the
        per-token UE8M0 scale, and rows `D+1 .. D+3` are padding that completes
        the final packed sublane group. For `D=128` that is 132 bytes per token.
      seq_lens: the length of each sequence in the kv cache (uncompressed).
      page_indices: flattened page indices look-up table by (seq_id, page_id).
      cu_q_lens: the cumulative sum of the effective query lengths. Similar to
        kv_lens, only the first num_seqs+1 values are valid.
      distribution: (i, j, k) represents that sequences[0:i] are decode-only,
        sequences[i:j] are chunked-prefill-only, and sequences[j:k] are mixed. The
        k is also the total number of sequences.
      k: Number of top-K elements to retrieve.
      compression_ratio: KV cache compression ratio.
      num_kv_pages_per_block: number of kv pages to be processed in one block in
        the pallas kernel. This is a tuple of (decode, prefill, mixed) cases.
      num_queries_per_block: number of queries to be processed in one block in the
        pallas kernel. This is a tuple of (decode, prefill, mixed) cases.
      buffer_count: buffer count for the pallas kernel. This is a tuple of
        (decode, prefill, mixed) cases or a single integer. Defaults to (4, 3, 3).
      vmem_limit_bytes: the vmem limit for the pallas kernel.
      enable_early_exit: whether to enable early exit using jax.lax.cond when k >=
        kv_len for all sequences in the batch. Defaults to False.
      decode_req_batch_size: maximum decode batch size per iteration.
      kv_layout: memory layout of `cache_kv`. `SEQ_ALONG_LANE` removes the lane
        padding that per-token quantization forces on `HEAD_ALONG_SUBLANE` and is
        therefore substantially faster whenever the kernel is HBM bound.
      chunk_tokens: size, in tokens, of each piece to cut the flat token axis
        into. Each piece scores into its own buffer and runs its own SparseCore
        top-k, and consecutive pieces share an XLA scheduling group so chunk i's
        top-k overlaps chunk i+1's scoring. None, or any size that does not divide
        `max_num_tokens`, runs a single unpipelined pass. Defaults to None: the
        size that wins depends on the workload and the KV layout, so the caller
        picks it.
      cp_size: number of context-parallel ranks the compressed KV cache is sharded
        over. 1 (default) means no sharding and the whole CP path compiles away.
        When > 1, `cache_kv` / `page_indices` describe only this rank's shard, and
        the returned top-k is *local* -- correct only after the cross-rank merge
        in `streamindex_topk_dcp`.
      cp_rank: this rank's index in the CP group. Traced, so one compiled program
        serves every rank.
      interleave_size: CP chunk-interleave width in uncompressed tokens. Must be a
        multiple of `compression_ratio`.
      return_scores: also return the score of each selected position, which is
        what makes a cross-rank merge possible. A local top-k over a sharded KV
        axis is not the global top-k, so the merge needs the scores the same way
        the DCP attention kernels need an LSE output.

      components: Optional static key reader and schedule. None retains the
        original packed-key reader and metadata traversal.
      topk_backend: Static selector for the score-bit buffers. The default keeps
        SparseCore selection and chunk overlap. A backend without overlap uses
        the same scoring chunks without cross-engine scheduling annotations.
      scheduling_group_slot: names this call site (e.g. the layer index) for
        the chunked pipeline's XLA scheduling group ids: slot `s` owns its own
        fixed block (`config.slot_scheduling_group_ids`), so calls with
        different slots never share a group even when the second call reuses
        the first one's trace from `jax.jit`'s cache. Every call that may land
        in the same compiled program must pass a distinct slot. None draws the
        ids from the per-program counter, which is only safe when each call
        traces anew. Only a pipelined call reads it.

    Returns:
      Top-K indices (rank-local when `cp_size > 1`, global compressed positions
      when `cp_size == 1`), or `(indices, scores)` if `return_scores`. Unfilled
      slots are `-1` with score `-inf`.
    """
    # Scale factors for the FP8 index cache format are packed directly inside
    # `cache_kv`, keeping HBM transactions fused.

    kv_layout = KVLayout.parse(kv_layout)
    pinned = (
        score_scheduling_group_id is not None
        or topk_scheduling_group_id is not None
        or carry is not None
    )
    if pinned and enable_early_exit:
        # The top-k would sit inside the lax.cond branch, where XLA cannot
        # schedule the caller's ops, and `carry` cannot leave the branch.
        raise ValueError(
            "score/topk scheduling groups and carry need enable_early_exit=False."
        )

    if cp_size < 1:
        raise ValueError(f"cp_size must be >= 1, got {cp_size}.")
    if cp_size > 1:
        if interleave_size % compression_ratio != 0:
            raise ValueError(
                f"interleave_size ({interleave_size}) must be a multiple of "
                f"compression_ratio ({compression_ratio}) for the CP chunk "
                "boundary to fall on a compressed-row boundary."
            )
        if enable_early_exit:
            raise NotImplementedError(
                "enable_early_exit is not supported with cp_size > 1."
            )
    if enable_early_exit and return_scores:
        raise NotImplementedError(
            "return_scores is not supported with enable_early_exit."
        )
    if early_exit_select and (
        enable_early_exit or return_scores or carry is not None or cp_size > 1
    ):
        raise ValueError(
            "early_exit_select replaces enable_early_exit's cond: it needs "
            "enable_early_exit=False, no return_scores, no carry and cp_size 1."
        )
    if scheduling_group_base is not None and (
        not early_exit_select or scheduling_group_base < 1
    ):
        raise ValueError(
            "scheduling_group_base needs early_exit_select and a positive base, "
            f"got {scheduling_group_base}."
        )
    interleave_c = interleave_size // compression_ratio if cp_size > 1 else 1

    if num_kv_pages_per_block is None or num_queries_per_block is None:
        raise ValueError(
            "num_kv_pages_per_block and num_queries_per_block must be specified."
        )
    if compression_ratio < 1 or (compression_ratio & (compression_ratio - 1)) != 0:
        raise ValueError("compression_ratio must be a power of 2.")

    if isinstance(num_kv_pages_per_block, int):
        num_kv_pages_per_blocks = [num_kv_pages_per_block for _ in range(3)]
    else:
        num_kv_pages_per_blocks = num_kv_pages_per_block

    if isinstance(num_queries_per_block, int):
        num_queries_per_blocks = [num_queries_per_block for _ in range(3)]
    else:
        num_queries_per_blocks = num_queries_per_block

    if buffer_count is None:
        buffer_counts = list(DEFAULT_BUFFER_COUNT)
    elif isinstance(buffer_count, int):
        buffer_counts = [buffer_count for _ in range(3)]
    else:
        buffer_counts = list(buffer_count)

    if len(buffer_counts) != 3:
        raise ValueError(
            f"buffer_count must be a 3-tuple or a single integer, got {buffer_count}"
        )

    if chunk_tokens is not None and chunk_tokens % decode_req_batch_size:
        raise ValueError(
            f"chunk_tokens ({chunk_tokens}) must be a multiple of"
            f" decode_req_batch_size ({decode_req_batch_size}), or a cut can"
            " fall inside a decode block and split it across two chunks."
        )

    max_num_seqs = seq_lens.shape[0]

    original_dtype = q.dtype
    actual_head_dim = q.shape[-1]

    prepared_indexer_weights = prepare_index_weights(indexer_weights, original_dtype)
    q = prepare_q_inputs(q)
    head_dim = q.shape[-1]
    if components is not None:
        components.keys.validate(cache_kv, head_dim, kv_layout)
        components.schedule.validate(compression_ratio)
    key_lanes = 0 if components is None else components.key_lanes
    key_lane_offset = 0 if components is None else components.key_lane_offset
    if key_lanes and (
        kv_layout != KVLayout.HEAD_ALONG_SUBLANE
        or key_lanes % 128
        or not head_dim <= key_lanes <= cache_kv.shape[-1]
    ):
        raise ValueError(
            "key_lanes must be a multiple of 128 between the query width"
            f" ({head_dim}) and the storage width ({cache_kv.shape[-1]}) on the"
            f" HEAD_ALONG_SUBLANE layout, got {key_lanes} on {kv_layout}"
        )
    if key_lane_offset and (
        kv_layout != KVLayout.HEAD_ALONG_SUBLANE
        or key_lane_offset < 0
        or key_lane_offset % 128
        or (key_lanes or head_dim) <= 0
        or key_lane_offset + (key_lanes or head_dim) > cache_kv.shape[-1]
    ):
        raise ValueError(
            "key_lane_offset must be a non-negative multiple of 128 fitting"
            f" inside the storage width ({cache_kv.shape[-1]}) on"
            f" HEAD_ALONG_SUBLANE, got offset={key_lane_offset},"
            f" key_lanes={key_lanes} on {kv_layout}"
        )

    if kv_layout == KVLayout.SEQ_ALONG_LANE:
        total_num_pages, kv_sublane_groups, kv_packing, page_size = cache_kv.shape
        expected_shape = get_kv_cache_shape(
            total_num_pages, page_size, actual_head_dim, kv_layout
        )
        if cache_kv.shape != expected_shape:
            raise ValueError(
                "SEQ_ALONG_LANE expects cache_kv of shape"
                f" {expected_shape}, got {cache_kv.shape}."
            )
        if kv_sublane_groups * kv_packing != head_dim + kv_packing:
            raise ValueError(
                f"Inconsistent SEQ_ALONG_LANE cache: {kv_sublane_groups=},"
                f" {kv_packing=} does not match {head_dim=}."
            )
    else:
        _, page_size_per_kv_packing, kv_packing, _ = cache_kv.shape
        page_size = page_size_per_kv_packing * (
            kv_packing if components is None else components.keys.packing
        )
    pages_per_seq = (
        page_indices.shape[0]
        // max_num_seqs
        * (1 if components is None else components.table_expansion[0])
    )

    for bkv_p in num_kv_pages_per_blocks:
        bkv_sz = page_size * bkv_p
        if bkv_sz % 128 != 0:
            raise ValueError(
                f"bkv_sz ({page_size} * {bkv_p} = {bkv_sz}) must be a multiple of 128."
            )

    effective_align = (
        max(score_sublane_align, 8) if tile_aligned_scores else score_sublane_align
    )
    num_sublanes_total = align_to(
        max(
            align_to(pages_per_seq, bkv_p) * page_size // 128
            for bkv_p in num_kv_pages_per_blocks
        ),
        effective_align,
    )

    def _block_sizes(num_queries_per_block, bkv_p, static_q_len):
        """Query and KV block sizes a pass runs with."""
        if static_q_len is not None:
            bq_sz = min(num_queries_per_block, static_q_len)
        else:
            bq_sz = num_queries_per_block
        bkv_sz = page_size * bkv_p
        return bq_sz, bkv_sz

    def run_scores_kernel(
        q,
        prepared_indexer_weights,
        cache_kv,
        scores_init,
        seq_lens,
        page_indices,
        cu_q_lens,
        start_seq_idx,
        end_seq_idx,
        static_q_len,
        num_kv_pages_per_block,
        num_queries_per_block,
        buffer_count,
        seq_batch_size,
        out_dtype,
        pass_meta,
        case=MlaCase.MIXED,
        chunk_token_start=None,
        chunk_tokens=None,
        scheduling_group_id=None,
        chunk_idx=0,
        out_rows=None,
        pass_components=None,
    ):
        max_num_tokens, num_q_heads, head_dim = q.shape
        # Only support batching for decode sequences.
        # TODO: support batching for decode sequences with speculative decoding
        # enabled, e.g. static_q_len = gamma + 1.
        if seq_batch_size > 1:
            assert static_q_len == 1

        chunked = chunk_token_start is not None
        if not chunked:
            chunk_tokens = max_num_tokens

        bkv_p = num_kv_pages_per_block
        bq_sz, bkv_sz = _block_sizes(num_queries_per_block, bkv_p, static_q_len)

        hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
        # Passes 2 and 3 donate the previous pass's HBM buffer so its rows survive
        # into this output. Only pass 1 has no donor, so Pallas allocates it there;
        # one buffer per chunk either way.
        aliased = scores_init is not None
        in_specs = [
            hbm_spec,  # q
            hbm_spec,  # prepared_indexer_weights
            hbm_spec,  # cache_kv
        ]
        if aliased:
            in_specs.append(hbm_spec)  # scores_init, aliased to out
        out_specs = hbm_spec

        scratch_shapes = []

        chunk_start = 0 if chunk_token_start is None else chunk_token_start
        scalar_prefetches = (
            seq_lens,
            page_indices,
            cu_q_lens,
            jnp.array([start_seq_idx, end_seq_idx, chunk_start], jnp.int32),
            pass_meta,
            jnp.asarray([cp_rank], jnp.int32),
        )

        num_scalar_prefetch = len(scalar_prefetches)
        num_flat_prefetches = len(jax.tree_util.tree_leaves(scalar_prefetches))
        # The aliased `scores_init` is the 4th operand after the flat prefetches.
        input_output_aliases = {num_flat_prefetches + 3: 0} if aliased else {}

        eff_components = components if pass_components is None else pass_components
        layout_tag = "" if kv_layout == KVLayout.HEAD_ALONG_SUBLANE else "-sal"
        if eff_components is not None and getattr(
            eff_components.keys, "strided", False
        ):
            layout_tag += "-sk"
        if key_lanes and key_lanes < cache_kv.shape[-1]:
            layout_tag += f"-l{key_lanes}"
        if key_lane_offset:
            layout_tag += f"-o{key_lane_offset}"
        if eff_components is not None:
            if (
                eff_components.dense_step
                and eff_components.per_token_scores
                and bq_sz > 1
            ):
                layout_tag += "-ds"
            if (
                eff_components.tail_skip
                and seq_batch_size == 1
                and kv_layout == KVLayout.HEAD_ALONG_SUBLANE
            ):
                layout_tag += f"-ts{eff_components.tail_skip}"
        short_tag = "-short" if pass_components is not None else ""
        scope_name = (
            f"StreamIdxTC-{case.symbol}-bq_{bq_sz}-bkvp_{bkv_p}{layout_tag}{short_tag}"
        )
        if chunked:
            # The chunk count is part of the kernel's identity, so a sweep over chunk
            # sizes shows up in the profile instead of silently reusing one shape.
            scope_name += f"-c{max_num_tokens // chunk_tokens}"
        pallas_kernel = jax.named_scope(scope_name)(
            pl.pallas_call(
                functools.partial(
                    kernel,
                    compression_ratio=compression_ratio,
                    static_q_len=static_q_len,
                    bq_sz=bq_sz,
                    bkv_p=bkv_p,
                    seq_batch_size=seq_batch_size,
                    buffer_count=buffer_count,
                    case=case,
                    kv_layout=kv_layout,
                    cp_size=cp_size,
                    interleave_c=interleave_c,
                    chunk_idx=chunk_idx,
                    components=eff_components,
                    **({"score_rows": chunk_tokens} if out_rows is not None else {}),
                ),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=num_scalar_prefetch,
                    in_specs=in_specs,
                    out_specs=out_specs,
                    grid=(1,),
                    scratch_shapes=scratch_shapes,
                ),
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("arbitrary",),
                    vmem_limit_bytes=vmem_limit_bytes,
                    disable_bounds_checks=True,
                ),
                out_shape=jax.ShapeDtypeStruct(
                    shape=(
                        chunk_tokens if out_rows is None else out_rows,
                        num_sublanes_total,
                        128,
                    ),
                    dtype=out_dtype,
                ),
                input_output_aliases=input_output_aliases,
                name=scope_name,
            )
        )
        scores = pallas_kernel(
            *scalar_prefetches,
            q,
            prepared_indexer_weights,
            cache_kv,
            *((scores_init,) if aliased else ()),
        )
        if scheduling_group_id is not None:
            scores = xla_metadata.set_xla_metadata(
                scores, _scheduling_group_id=scheduling_group_id
            )
        return scores

    def _pass_specs(decode_batch_end):
        """`run_scores_kernel` kwargs for the passes over the batch."""
        mixed_start = distribution[1] if short_seq_end is None else short_seq_end
        mixed = dict(
            num_kv_pages_per_block=num_kv_pages_per_blocks[2],
            num_queries_per_block=num_queries_per_blocks[2],
            buffer_count=buffer_counts[2],
            start_seq_idx=mixed_start,
            end_seq_idx=distribution[2],
            static_q_len=None,
            seq_batch_size=1,
            case=MlaCase.MIXED,
        )
        short_mixed = (
            ()
            if short_seq_end is None or short_num_queries_per_block is None
            else (
                dict(
                    num_kv_pages_per_block=(
                        num_kv_pages_per_blocks[2]
                        if short_num_kv_pages_per_block is None
                        else short_num_kv_pages_per_block
                    ),
                    num_queries_per_block=short_num_queries_per_block,
                    buffer_count=buffer_counts[2],
                    start_seq_idx=distribution[1],
                    end_seq_idx=short_seq_end,
                    static_q_len=short_num_queries_per_block,
                    seq_batch_size=1,
                    case=MlaCase.MIXED,
                    pass_components=short_components,
                ),
            )
        )
        if not decode_passes:
            return (*short_mixed, mixed)
        decode_cfg = dict(
            num_kv_pages_per_block=num_kv_pages_per_blocks[0],
            num_queries_per_block=num_queries_per_blocks[0],
            buffer_count=buffer_counts[0],
            static_q_len=1,
            case=MlaCase.DECODE,
        )
        batched_decode = (
            ()
            if max_num_seqs < decode_req_batch_size
            else (
                dict(
                    start_seq_idx=jnp.array(0),
                    end_seq_idx=decode_batch_end,
                    seq_batch_size=decode_req_batch_size,
                    **decode_cfg,
                ),
            )
        )
        uniform = (
            ()
            if uniform_q_len is None
            else (
                dict(
                    num_kv_pages_per_block=num_kv_pages_per_blocks[1],
                    num_queries_per_block=num_queries_per_blocks[1],
                    buffer_count=buffer_counts[1],
                    start_seq_idx=distribution[0],
                    end_seq_idx=distribution[1],
                    static_q_len=uniform_q_len,
                    seq_batch_size=1,
                    case=MlaCase.PREFILL,
                ),
            )
        )
        return (
            *batched_decode,
            # Handle num_decode_seqs % decode_req_batch_size != 0 case.
            dict(
                start_seq_idx=decode_batch_end,
                end_seq_idx=distribution[0 if uniform else 1],
                seq_batch_size=1,
                **decode_cfg,
            ),
            *uniform,
            *short_mixed,
            mixed,
        )

    def _pass_metadata(spec, chunk_starts, chunk_tokens):
        """One schedule per pass, holding every chunk's steps back to back."""
        bq_sz, bkv_sz = _block_sizes(
            spec["num_queries_per_block"],
            spec["num_kv_pages_per_block"],
            spec["static_q_len"],
        )
        return metadata.compute_metadata(
            seq_lens=seq_lens,
            cu_q_lens=cu_q_lens,
            start_seq_idx=spec["start_seq_idx"],
            end_seq_idx=spec["end_seq_idx"],
            bq_sz=bq_sz,
            bkv_sz=bkv_sz,
            pages_per_seq=pages_per_seq,
            compression_ratio=compression_ratio,
            static_q_len=spec["static_q_len"],
            seq_batch_size=spec["seq_batch_size"],
            page_size=page_size,
            max_num_tokens=q.shape[0],
            chunk_token_start=chunk_starts,
            chunk_tokens=chunk_tokens,
            cp_rank=cp_rank,
            cp_size=cp_size,
            interleave_c=interleave_c,
            select_empty_pass=hoist_step_metadata,
        )

    def _scores_for_chunk(
        passes,
        chunk_idx,
        chunk_token_start,
        chunk_tokens,
        out_dtype,
        scheduling_group_id,
        out_rows=None,
    ):
        """Scores for one window of the flat token axis, in a private buffer."""
        # `scores=None`: no -inf pre-fill. It would write all of HBM scores, and
        # XLA would common the identical per-chunk fills into one buffer then clone
        # it back out (~370us on 1GB of scores). `row_lengths` bounds the reads.
        scores = None
        for spec, pass_meta in passes:
            eff_comp = spec.get("pass_components") or components
            scores = run_scores_kernel(
                q,
                prepared_indexer_weights,
                cache_kv,
                scores,
                seq_lens,
                page_indices,
                cu_q_lens,
                pass_meta=(
                    pass_meta
                    if eff_comp is None
                    else eff_comp.schedule.chunk_metadata(pass_meta, chunk_idx)
                ),
                chunk_idx=chunk_idx if eff_comp is None else 0,
                chunk_token_start=chunk_token_start,
                chunk_tokens=chunk_tokens,
                out_dtype=out_dtype,
                scheduling_group_id=scheduling_group_id,
                **({"out_rows": out_rows} if out_rows is not None else {}),
                **spec,
            )
        assert scores is not None
        return scores

    # Raw f32 bits, not f32. The SparseCore top-k compares bits, and this is
    # the dtype it wants to read, so nothing has to reformat HBM scores.
    out_dtype = jnp.int32
    max_num_tokens = q.shape[0]

    def _step_metadata():
        # TODO: we shall sort the sequences by length, so that multiple decode
        # sequences in one batch have similar lengths to reduce waste of compute.
        # With the same batch size, the longest sequence will determine number of
        # blocks to run computation for.
        decode_batch_end = (
            jnp.array(0)
            if max_num_seqs < decode_req_batch_size
            else distribution[0] // decode_req_batch_size * decode_req_batch_size
        )
        eff_row_lengths = _effective_row_lengths(
            seq_lens=seq_lens,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            num_tokens=max_num_tokens,
            num_positions=max(num_sublanes_total * 128, k),
            compression_ratio=compression_ratio,
            cp_rank=cp_rank,
            cp_size=cp_size,
            interleave_c=interleave_c,
            components=components,
        )
        return decode_batch_end, eff_row_lengths

    num_chunks = config.num_chunks(max_num_tokens, chunk_tokens)
    chunk_len = max_num_tokens // num_chunks

    chunk_starts = (
        (None,) if num_chunks == 1 else tuple(m * chunk_len for m in range(num_chunks))
    )
    if pinned and num_chunks > 1:
        raise ValueError(
            "score/topk scheduling groups and carry cover single-chunk calls; "
            "chunk_tokens pairs the chunks itself."
        )
    # `carry` after its optimization barrier with the scores.
    carried = []

    def _passes(decode_batch_end):
        return tuple(
            (spec, _pass_metadata(spec, chunk_starts, chunk_len))
            for spec in _pass_specs(decode_batch_end)
        )

    # Step-level metadata reads only seq_lens / cu_q_lens / distribution, which
    # every layer of a step shares. A cond branch is opaque to CSE, so inside the
    # early-exit branch every QSA layer rebuilds it; outside, XLA keeps one.
    # Only single-chunk calls (decode / verify) hoist their pass schedules too:
    # chunked calls annotate scheduling groups (SC top-k of chunk g overlapping
    # scoring of g + 1), and schedules hoisted out of the branch leave
    # unannotated ops inside a group, which XLA rejects ("annotation groups with
    # gaps").
    step_meta = _step_metadata() if hoist_step_metadata else None
    hoisted = (
        _passes(step_meta[0]) if step_meta is not None and num_chunks == 1 else None
    )
    if step_metadata is not None or return_step_metadata:
        if (
            num_chunks != 1
            or pinned
            or (step_metadata is not None and return_step_metadata)
        ):
            raise ValueError(
                "step_metadata / return_step_metadata cover single-chunk calls "
                "without scheduling groups, one at a time"
            )
        if step_metadata is not None:
            plan_end, plan_lengths, plan_metas = step_metadata
            plan_specs = _pass_specs(plan_end)
            if len(plan_metas) != len(plan_specs):
                raise ValueError(
                    f"step_metadata holds {len(plan_metas)} pass schedules, "
                    f"the call runs {len(plan_specs)}"
                )
            step_meta = (plan_end, plan_lengths)
            hoisted = tuple(zip(plan_specs, plan_metas))
        else:
            plan_end, plan_lengths = (
                step_meta if step_meta is not None else _step_metadata()
            )
            plan_passes = hoisted if hoisted is not None else _passes(plan_end)
            return plan_end, plan_lengths, tuple(meta for _, meta in plan_passes)

    def _padded_score_rows(rows):
        """``(rows, padded)`` when ``VLLM_TPU_QSA_INDEXER_PADDED_ROWS`` is on,
        the backend is ``SparseCoreTopK``, and it would pad ``rows`` score rows
        to a whole wave; else None."""
        if not envs.VLLM_TPU_QSA_INDEXER_PADDED_ROWS:
            return None
        if not isinstance(topk_backend, SparseCoreTopK):
            return None
        cols = num_sublanes_total * 128
        if cols < k:
            return None
        padded = sc_topk_padded_rows(rows, cols, k, topk_backend.bounded_copy)
        if padded == rows:
            return None
        _log_padded_rows(rows, padded, cols, k)
        return rows, padded

    def _common_path(_):
        decode_batch_end, eff_row_lengths = (
            step_meta if step_meta is not None else _step_metadata()
        )
        passes = hoisted if hoisted is not None else _passes(decode_batch_end)
        # Ids count from 1, so the 0 is never a real group: a single chunk has no
        # pair to annotate and takes the `None` branch below both times.
        group_base = 0
        if num_chunks > 1 and topk_backend.overlaps_scoring:
            if scheduling_group_base is not None:
                if num_chunks - 1 > config.LAYER_SCHEDULING_GROUP_STRIDE:
                    raise ValueError(
                        f"{num_chunks} chunks need {num_chunks - 1} scheduling "
                        "groups, more than a layer's range of "
                        f"{config.LAYER_SCHEDULING_GROUP_STRIDE}."
                    )
                group_base = scheduling_group_base
            elif scheduling_group_slot is not None:
                group_base = config.slot_scheduling_group_ids(
                    scheduling_group_slot, num_chunks - 1
                )
            else:
                group_base = config.reserve_scheduling_group_ids(num_chunks - 1)

        use_sc2_overlap = (
            envs.TPU_STREAMIDX_SC2_OVERLAP
            if sc2_overlap is None
            else bool(sc2_overlap)
        )
        topk_idxs = []
        topk_scores_list = []
        for m in range(num_chunks):
            # Group g holds chunk g's SparseCore top-k and chunk g+1's TensorCore
            # scoring, so the scheduler emits `sc(g).start, tc(g+1), sc(g).done`.
            # Chunk 0's scoring and the last top-k have no partner.
            tc_group = (
                group_base + m - 1 if m > 0 and topk_backend.overlaps_scoring else None
            )
            sc_group = (
                group_base + m
                if m < num_chunks - 1 and topk_backend.overlaps_scoring
                else None
            )
            if num_chunks == 1:
                # The caller's pairing (both None unless it asked).
                tc_group = score_scheduling_group_id
                sc_group = topk_scheduling_group_id

            start = m * chunk_len
            live = _padded_score_rows(chunk_len) if num_chunks == 1 else None
            scores = _scores_for_chunk(
                passes,
                m,
                chunk_starts[m],
                chunk_len,
                out_dtype,
                tc_group,
                **({"out_rows": live[1]} if live is not None else {}),
            )
            if carry is not None:
                # Single chunk (checked above): these are the last scores, so
                # the returned carry is ordered after every scoring kernel. The
                # scores cross the barrier flat, the form the SparseCore reads
                # (a bitcast of the kernel's output): in the [rows, positions]
                # shape the barrier gives them a layout that costs two
                # SparseCore relayouts per top-k. The top-k takes the barrier's
                # scores output, so the barrier (and its ordering) stays live.
                flat, carry_out = jax.lax.optimization_barrier(
                    (scores.reshape(-1), carry)
                )
                scores = flat.reshape(scores.shape)
                carried.append(carry_out)
            if use_sc2_overlap and m >= 2:
                # Tie chunk m-2's stage-2 outputs ahead of chunk m's stage-1
                # top-k so SC stage 2 overlaps TC scoring instead of trailing
                # serially after the last chunk (bit-identical; flat scores
                # avoid SparseCore relayouts).
                if return_scores:
                    flat_s, topk_idxs[m - 2], topk_scores_list[m - 2] = (
                        jax.lax.optimization_barrier(
                            (
                                scores.reshape(-1),
                                topk_idxs[m - 2],
                                topk_scores_list[m - 2],
                            )
                        )
                    )
                else:
                    flat_s, topk_idxs[m - 2] = jax.lax.optimization_barrier(
                        (scores.reshape(-1), topk_idxs[m - 2])
                    )
                scores = flat_s.reshape(scores.shape)
            scores = scores.reshape(chunk_len if live is None else live[1], -1)
            if scores.shape[1] < k:
                scores = jnp.pad(
                    scores,
                    ((0, 0), (0, k - scores.shape[1])),
                    constant_values=BITS_NEG_INF,
                )

            selected = topk_backend.select(
                scores,
                k,
                row_lengths=eff_row_lengths[start : start + chunk_len],
                scheduling_group_id=sc_group,
                return_scores=return_scores,
                **({"live_rows": chunk_len} if live is not None else {}),
            )
            if return_scores:
                assert isinstance(selected, tuple)
                chunk_topk_idxs, chunk_topk_scores = selected
                topk_scores_list.append(chunk_topk_scores)
            else:
                assert isinstance(selected, jax.Array)
                chunk_topk_idxs = selected
            topk_idxs.append(chunk_topk_idxs)

        out = topk_idxs[0] if len(topk_idxs) == 1 else jnp.concatenate(topk_idxs)
        out = out[:max_num_tokens, :k]

        if cp_size == 1 and not return_scores:
            return out

        # Columns in `out` are rank-local compressed positions. Even when
        # `cp_size > 1`, `streamindex_topk` only returns rank-local indices (callers
        # like `streamindex_topk_dcp` resolve winners directly against their local
        # candidate list without converting to global coordinates).
        if not return_scores:
            return out

        scores_out = (
            topk_scores_list[0]
            if len(topk_scores_list) == 1
            else jnp.concatenate(topk_scores_list)
        )
        scores_out = scores_out[:max_num_tokens, :k]
        return out, scores_out

    def _fast_path(_):
        # Every visible position wins, so a row is just its first row-length
        # positions. Shares the scoring path's row lengths so the two agree.
        row_lengths = _effective_row_lengths(
            seq_lens=seq_lens,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            num_tokens=q.shape[0],
            num_positions=k,
            compression_ratio=compression_ratio,
            components=components,
        )
        s_idx = jnp.arange(k, dtype=jnp.int32)[None, :]
        return jnp.where(s_idx < row_lengths[:, None], s_idx, -1)

    if early_exit_select:
        return jnp.where(
            jnp.max(seq_lens) // compression_ratio <= k,
            _fast_path(None),
            _common_path(None),
        )
    if not enable_early_exit:
        result = _common_path(None)
        return result if carry is None else (result, carried[0])
    return jax.lax.cond(
        jnp.max(seq_lens) // compression_ratio <= k,
        _fast_path,
        _common_path,
        None,
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "mesh",
        "k",
        "compression_ratio",
        "dcp_size",
        "interleave_size",
        "num_kv_pages_per_block",
        "num_queries_per_block",
        "buffer_count",
        "vmem_limit_bytes",
        "decode_req_batch_size",
        "kv_layout",
        "chunk_tokens",
        "dcp_axis_name",
        "a2a_merge",
        "scheduling_group_slot",
    ),
)
def streamindex_topk_dcp(
    q: jax.Array,  # [padded_num_tokens, num_q_heads, head_dim], replicated
    indexer_weights: jax.Array,  # [padded_num_tokens, num_q_heads], replicated
    cache_kv: jax.Array,  # sharded on axis 0 over the DCP axis
    seq_lens: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[max_num_seqs * virtual_pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    mesh,
    k: int,
    compression_ratio: int,
    dcp_size: int,
    interleave_size: int,
    num_kv_pages_per_block: tuple[int, int, int] | int | None = None,
    num_queries_per_block: tuple[int, int, int] | int | None = None,
    buffer_count: tuple[int, int, int] | int | None = DEFAULT_BUFFER_COUNT,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    decode_req_batch_size: int = 4,
    kv_layout: KVLayout | str = KVLayout.HEAD_ALONG_SUBLANE,
    chunk_tokens: int | None = None,
    dcp_axis_name: str = DCP_AXIS_NAME,
    a2a_merge: bool = False,
    scheduling_group_slot: int | None = None,
) -> jax.Array:
    """Exact global top-k over a DCP-sharded KV cache, delivered rank-local.

    Architecture:
      1. Local Scoring: Every rank scores the replicated query tokens against its
         own local KV cache shard via `streamindex_topk`, producing candidate
         indices and scores of shape `[padded_num_tokens, k]`. Because DCP
         partitions the KV cache, a true global top-k winner is beaten by at most
         `k - 1` positions globally, and therefore by at most `k - 1` positions
         on its owner rank. Thus, every true global winner is guaranteed to
         survive into its owner's local candidate list.
      2. Candidate All-Gather: A single `all_gather` along the candidate axis
         (axis 1) exchanges only the candidate *scores*:
         `[T, k] -> [T, dcp_size * k]`. The local candidate indices stay home.
      3. Fused SparseCore Merge, Owner Filter & Prefix Compaction: Each rank runs
         `sparsecore_topk_dcp_merge` over the gathered `[T, dcp_size * k]` scores
         and its pre-gather `idxs[T, k]`. Inside a single SparseCore pass, the
         kernel finds the exact global top-k threshold across all `dcp_size * k`
         scores, scans only `[dcp_rank * k, (dcp_rank + 1) * k)` during emission,
         resolves surviving slots directly to `idxs`, and left-packs them into a
         `-1`-padded prefix of width `k`. The ranks' outputs form an exact
         partition of the global top-k.

    By gathering candidates along axis 1 upfront rather than partitioning tokens
    over an `all_to_all`, all communication is consolidated into a single upfront
    collective phase, avoiding the barrier latency of a multi-phase pipeline and
    preserving the token axis `T` unpartitioned.

    `a2a_merge` makes the opposite trade for steps 2-3: an `all_to_all` hands
    rank `j` every rank's candidate scores for token block `j`, it runs
    `sparsecore_topk` over only that `T / dcp_size` block, and an
    `all_gather(axis=0)` of the int32 slots restores the token axis. Each rank
    then receives `T * k` scores plus `T * k` slots instead of
    `T * dcp_size * k` scores, and merges `T / dcp_size` rows instead of `T`, at
    the cost of a second, dependent collective and of the fused merge: the
    owner filter and compaction run afterwards in
    `dcp_sc_compact.pack_owned_winners`, since a slot still names its source
    rank and that rank's own list, so the indices never travel on either path.

    Args:
      q: replicated query tokens, in natural request-major order
        `[padded_num_tokens, num_q_heads, head_dim]`.
      indexer_weights: replicated query weights `[padded_num_tokens,
        num_q_heads]`.
      cache_kv: this rank's shard of the compressed KV cache.
      seq_lens: the length of each sequence in the kv cache (uncompressed).
      page_indices: replicated *virtual* page ordinals, resolved against each
        rank's own shard by `local = virtual % num_local_pages`.
      cu_q_lens: the cumulative sum of the effective query lengths.
      distribution: (i, j, k) partition indices.
      mesh: mesh containing `dcp_axis_name`.
      k: Number of top-K elements to retrieve.
      compression_ratio: KV cache compression ratio.
      dcp_size: number of context-parallel ranks.
      interleave_size: chunk-interleave width in uncompressed tokens.
      num_kv_pages_per_block: number of kv pages per block in pallas kernel.
      num_queries_per_block: number of queries per block in pallas kernel.
      buffer_count: buffer count for pallas kernel.
      vmem_limit_bytes: vmem limit for pallas kernel.
      decode_req_batch_size: maximum decode batch size per iteration.
      kv_layout: physical layout of `cache_kv`, a `KVLayout` or its string value.
      chunk_tokens: forwarded to `streamindex_topk` for the per-rank local scoring
        pass; see there for the semantics. Chunking cuts the replicated
        query-token axis, which is orthogonal to the KV axis DCP shards, so the
        two compose.
      dcp_axis_name: name of the DCP mesh axis.
      a2a_merge: merge over the token axis with an `all_to_all` instead of over
        the candidate axis with an `all_gather`; see above. Same result.
      scheduling_group_slot: forwarded to `streamindex_topk`; see there.

    Returns:
      i32[padded_num_tokens, k] of this rank's own *local* cache indices for
      every token, packed into a prefix and `-1` padded, sharded over
      `dcp_axis_name` (global leading dim `dcp_size * padded_num_tokens`).
      Callers derive per-token counts from the `-1` padding; a row that is all
      `-1` means this rank owns none of that token's top-k, which the attention
      side must mask out of the LSE merge rather than attend over. Rows are
      `k` wide but hold `k / dcp_size` entries on average, so a caller that
      gathers the full width pays `dcp_size`x more than it needs to; the
      attention side should bound its gather by the per-row count.
    """
    if dcp_size <= 1:
        raise ValueError(
            f"streamindex_topk_dcp requires dcp_size > 1, got {dcp_size}; "
            "use streamindex_topk for the unsharded case."
        )
    if dcp_axis_name not in mesh.axis_names:
        raise ValueError(f"mesh {mesh.axis_names} has no {dcp_axis_name!r} axis.")
    if mesh.shape[dcp_axis_name] != dcp_size:
        raise ValueError(
            f"dcp_size={dcp_size} does not match mesh axis"
            f" {dcp_axis_name!r}={mesh.shape[dcp_axis_name]}."
        )
    if q.shape[0] % dcp_size != 0:
        raise ValueError(
            f"padded_num_tokens={q.shape[0]} must be divisible by dcp_size={dcp_size}."
        )

    def _local(
        q,
        indexer_weights,
        cache_kv,
        seq_lens,
        page_indices,
        cu_q_lens,
        distribution,
    ):
        dcp_rank = cp_rank_as_data(dcp_axis_name, dcp_size)
        local_page_indices = jnp.mod(page_indices, jnp.int32(cache_kv.shape[0]))

        idxs, scores = streamindex_topk(
            q,
            indexer_weights,
            cache_kv,
            seq_lens,
            local_page_indices,
            cu_q_lens,
            distribution,
            k=k,
            compression_ratio=compression_ratio,
            num_kv_pages_per_block=num_kv_pages_per_block,
            num_queries_per_block=num_queries_per_block,
            buffer_count=buffer_count,
            vmem_limit_bytes=vmem_limit_bytes,
            decode_req_batch_size=decode_req_batch_size,
            enable_early_exit=False,
            kv_layout=kv_layout,
            chunk_tokens=chunk_tokens,
            cp_size=dcp_size,
            cp_rank=dcp_rank,
            interleave_size=interleave_size,
            return_scores=True,
            scheduling_group_slot=scheduling_group_slot,
        )

        if a2a_merge:
            # Stage 1. Rank `j` collects every rank's scores for token block
            # `j`: [T, k] -> [T / dcp, dcp * k], rank-major like the gather.
            scores = lax.all_to_all(
                scores, dcp_axis_name, split_axis=0, concat_axis=1, tiled=True
            )
            # Stage 2. This block's exact global top-k. Full width as the row
            # length: -inf entries (unfilled local slots, padding tokens) are
            # never selected, so they need no masking.
            slots = sparsecore_topk(
                scores,
                k,
                row_lengths=jnp.full(
                    (scores.shape[0],), scores.shape[1], dtype=jnp.int32
                ),
                write_empty_rows=True,
            )
            # Stage 3. Every rank's merged block back, in token order: [T, k]
            # slots. A slot names its source rank and that rank's own list, so
            # the owner filter resolves it against this rank's `idxs` as is.
            slots = lax.all_gather(slots, dcp_axis_name, axis=0, tiled=True)
            return dcp_sc_compact.pack_owned_winners(slots, idxs, dcp_rank)

        # Stage 1. All-gather the scores; the indices stay home.
        scores = lax.all_gather(
            scores,
            dcp_axis_name,
            axis=1,
            tiled=True,
        )

        # Stage 2. Fused SparseCore global top-k threshold selection, owner
        # filtering, local index resolution, and prefix compaction.
        return sparsecore_topk_dcp_merge(
            scores,
            idxs,
            k,
            dcp_rank=dcp_rank,
            dcp_size=dcp_size,
        )

    replicated = P()
    return jax.shard_map(
        _local,
        mesh=mesh,
        in_specs=(
            replicated,  # q
            replicated,  # indexer_weights
            P(dcp_axis_name),  # cache_kv
            replicated,  # seq_lens
            replicated,  # page_indices
            replicated,  # cu_q_lens
            replicated,  # distribution
        ),
        out_specs=P(dcp_axis_name),
        check_vma=False,
    )(
        q,
        indexer_weights,
        cache_kv,
        seq_lens,
        page_indices,
        cu_q_lens,
        distribution,
    )
