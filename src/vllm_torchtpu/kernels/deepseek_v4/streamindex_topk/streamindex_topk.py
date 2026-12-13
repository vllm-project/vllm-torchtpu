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

from vllm_torchtpu.kernels.deepseek_v4.sparsecore_topk import (
    BITS_NEG_INF,
    bitmask_a2a_fits,
    rank_major_merge_fits,
    sparsecore_topk,
    sparsecore_topk_dcp_bitmask,
    sparsecore_topk_dcp_merge,
)
from vllm_torchtpu.kernels.deepseek_v4.sparsecore_topk_dcp import sparsecore_topk_dcp
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    bref_override,
    config,
    dcp_sc_compact,
    dcp_tc_bitmask,
    metadata,
)
from vllm_torchtpu.kernels.experimental.small_collectives import (
    all_gather as small_collectives_all_gather,
)
from vllm_torchtpu.kernels.experimental.small_collectives import (
    indexer_a2a as small_indexer_a2a,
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
# Packed decode body options (TPU_STREAMIDX_DECODE_PACK). buffer_count: KV ring
# depth of a packed pass (at least); the packed body is short enough that a
# deeper lookahead still pays (−3…−4.5 % at 47k–67k keys per rank, bkvp 32, v7x).
# tail_min_keys: the fewest keys a half block may hold for a request's last block
# to be scored as one (0: every block whole).
_DECODE_PACK_OPTS = {"buffer_count": 6, "tail_min_keys": 4096}
# Score blocks of the packed body's manual ring (TPU_STREAMIDX_DECODE_RING):
# step i fills one while step i - 1's is copied out and step i - 2's lands.
_DECODE_RING_SCORE_SLOTS = 3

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
        enabled = seq_batch_size == 1 and bq_sz > 1 and tok_blk % q_sublane_tiling == 0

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
        bf16_reduce = get_dtype_bitwidth(q_dtype) == 8 and tok_blk % 16 == 0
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
    decode_pack: bool = False,
    decode_page_major: bool = False,
    decode_ring: int = 0,
):
    """Executes the n-buffered Pallas scoring pipeline for StreamIndex Top-K."""
    scores_hbm_ref = score_refs[-1]
    buffer_cnt = buffer_count
    seq_along_lane = kv_layout == KVLayout.SEQ_ALONG_LANE

    _, num_q_heads, head_dim = q_hbm_ref.shape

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
        page_size = page_size_per_kv_packing * kv_packing
        kv_sublane_groups = None
        kv_head_dim_groups = None

    max_num_seqs = seq_lens_ref.shape[0]
    num_page_indices = page_indices_ref.shape[0]

    pages_per_seq = num_page_indices // max_num_seqs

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
    )

    # Decode under MTP (TPU_STREAMIDX_DECODE_PACK): a q block of
    # `q_packing` tokens (4 for FP8) scores [num_q_heads * 4, bkv] rows, so each
    # head owns half a (8, 128) f32 tile and the head reduction runs on
    # half-empty registers plus a sublane shift for every odd head. Packing
    # stacks the block's two KV halves on the sublanes instead: the MXU
    # contracts a block-diagonal [8H, 2D] query (row 8h + 2t + s holds head h
    # of token t against key half s, zeros against the other) with the two key
    # halves stacked along the contraction, so head h's scores for both halves
    # fill one aligned tile and the per-element arithmetic -- relu, weight, the
    # head sum in head order, scale, mask -- is unchanged: the scores are
    # bit-identical, on half the vector ops.
    q_packing = get_dtype_packing(q_hbm_ref.dtype)
    decode_pack = (
        decode_pack
        and seq_along_lane
        and not prefill_cfg.enabled
        and seq_batch_size == 1
        and bq_sz == q_packing
        and 2 * bq_sz == 8
        and num_sublanes_bkv % 2 == 0
    )
    # Page-major KV block (with the packed decode body): the SEQ_ALONG_LANE
    # block is gathered as `bkv_p` whole pages stacked on the sublane-group
    # axis, [bkv_p * groups, packing, page_size], instead of side by side on
    # the lane axis, [groups, packing, bkv_p * page_size]. A page is
    # contiguous in HBM, so each page copy lands in one contiguous VMEM range
    # instead of being cut into a strided lane window of every group row.
    # Only the addressing of the key and scale tiles changes.
    page_major = (
        decode_page_major
        and seq_along_lane
        and not prefill_cfg.enabled
        and seq_batch_size == 1
        and page_size % 128 == 0
    )
    # Packed page-major decode as a manual pipeline (TPU_STREAMIDX_DECODE_RING);
    # see `run_decode_ring`.
    decode_ring = decode_ring if decode_pack and page_major else 0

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
    if seq_along_lane and page_major:
        assert kv_sublane_groups is not None
        kv_spec = pl.BlockSpec(
            (
                pl.BoundedSlice(seq_batch_size),
                bkv_p * kv_sublane_groups,
                kv_packing,
                page_size,
            ),
            lambda p_id: (seq_tile(p_id), bkv_block(p_id), 0, 0),
            pipeline_mode=pl.Buffered(buffer_count=buffer_cnt, use_lookahead=True),
        )
    elif seq_along_lane:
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
                cache_kv_hbm_ref.shape[-1],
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
        chunk_tokens=scores_hbm_ref.shape[0],
        chunk_idx=chunk_idx,
    )
    weights_alloc = bref_override.StreamIndexQBufferedRef.input(
        spec=weights_spec,
        dtype_or_type=indexer_weights_hbm_ref,
        buffer_count=buffer_cnt,
        use_lookahead=True,
        bq_sz=bq_sz,
        seq_batch_size=seq_batch_size,
        chunk_tokens=scores_hbm_ref.shape[0],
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
            page_major_groups=(kv_sublane_groups or 0) if page_major else 0,
        )
    else:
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
    # Packed decode ring: a request's last block whose local keys fit half the
    # block scores only that half (`half_step` of `packed_decode_step`), if half
    # a block holds whole (8, 128) score tiles per token and at least
    # tail_min_keys keys.
    half_tail = bool(
        decode_ring
        and _DECODE_PACK_OPTS["tail_min_keys"]
        and bkv_p % 2 == 0
        and num_lane_tiles_bkv // 2 * 128 >= _DECODE_PACK_OPTS["tail_min_keys"]
        and num_lane_tiles_bkv // 2 % 8 == 0
    )

    def seq_along_lane_block_rows(bkv_vmem):
        return bkv_vmem.bitcast(jnp.uint32).reshape(
            seq_batch_size, kv_sublane_groups * num_lane_tiles_bkv, 128
        )

    # Page-major block viewed as u32 rows: row (p * groups + g) * tpp + j is
    # group g of lane tile j of page p (tpp lane tiles per page).
    tiles_per_page = page_size // 128

    def _tile_row0(lane_tile_idx):
        """(first u32 row of the tile's group 0, row stride between groups)."""
        if page_major:
            p, j = divmod(lane_tile_idx, tiles_per_page)
            return p * kv_sublane_groups * tiles_per_page + j, tiles_per_page
        return lane_tile_idx, num_lane_tiles_bkv

    def seq_along_lane_key_tile(rows, batch_idx, lane_tile_idx):
        """[head_dim, 128] FP8 keys of lane tile `lane_tile_idx`."""
        row0, stride = _tile_row0(lane_tile_idx)
        words = rows[
            batch_idx,
            pl.ds(row0, kv_head_dim_groups, stride=stride),
            :,
        ]
        return pltpu.bitcast(words, jnp.float8_e4m3fn)

    def seq_along_lane_scale_tile(rows, batch_idx, lane_tile_idx):
        """[1, 128] f32 dequantization scales of lane tile `lane_tile_idx`."""
        row0, stride = _tile_row0(lane_tile_idx)
        row = row0 + kv_head_dim_groups * stride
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
        rows_hm = bq_rows if head_major else transpose_to_head_major(bq_rows, n_tok)
        st = qk(rows_hm).reshape(num_q_heads, n_tok, -1)
        acc = jnp.maximum(st[0], 0.0) * w[:, 0:1]
        # Loop over heads 1..H-1, accumulating the sum of relu(st[h] * w[:, h]).
        for h in range(1, num_q_heads):
            relu_st = jnp.maximum(st[h], 0.0)  # relu
            acc = acc + relu_st * w[:, h : h + 1]  # fused multiply-add.
        return acc

    def compute_scores(
        bq_vec,
        bkv_vec,
        scale_val_vec,
        bq_weights_vec,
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

            s_summed = reduce_heads(bq, bkv, bq_weights, head_major=q_is_head_major)
            # Positions a token cannot see are left unmasked, as in
            # `blocked_prefill_step`: the top-k reads each row only up to its
            # `row_lengths` entry, the causal and end-of-sequence limit.
            s_summed = s_summed * scale_val
            ret.append(s_summed.reshape(-1, num_sublanes_bkv, 128))
        return jnp.concatenate(ret, axis=0)

    def step_body(q_vmem, weights_vmem, bkv_vmem, scores_vmem, q_hm_ref=None):
        bkv_idx = bkv_block(pl.program_id(0))

        if q_hm_ref is not None:
            # The head-major reordering depends only on the q block, but the grid
            # iterates kv innermost (`bkv_idx = step % num_bkv`), so bq_idx is held
            # fixed for a whole run of steps. Reordering once per q block instead of
            # once per step avoids redoing identical work num_bkv times; `bkv_idx
            # == 0` marks exactly the first step of each new q block.
            @pl.when(bkv_idx == 0)
            def _():
                q_hm_ref[...] = transpose_to_head_major(q_vmem[...], bq_sz)

            bq_vec = [q_hm_ref[...]]
        else:
            q_data = q_vmem[...].reshape(seq_batch_size, -1, head_dim)
            bq_vec = [q_data[batch_idx] for batch_idx in range(seq_batch_size)]
        w_data = weights_vmem[...].reshape(seq_batch_size, -1, num_q_heads)
        bq_weights_vec = [w_data[batch_idx] for batch_idx in range(seq_batch_size)]

        bkvs = []
        bkv_scales = []
        for batch_idx in range(seq_batch_size):
            if seq_along_lane:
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
            q_is_head_major=q_hm_ref is not None,
        )
        scores_vmem[...] = pltpu.bitcast(scores, jnp.int32)

    def packed_decode_step(
        q_vmem,
        weights_vmem,
        bkv_vmem,
        scores_vmem,
        q_hm_ref,
        q2w_ref,
        q2_ref,
        w2_ref,
        p_id=None,
        before_store=None,
        scores_half=None,
        whole_block=None,
    ):
        """One (q block, kv block) step of the packed decode path.

        Row r = 8h + 2t + s of the block-diagonal query holds head h of token t
        in contraction block s (zeros in the other), and block s of the keys is
        KV half s, so each head's scores for both halves fill one (8, 128) f32
        tile with row 2t + s. That order makes every output tile one strided
        store (row 2t + s goes to score row t * nsub + s * nsub / 2 + j).

        With `scores_half`, a step `whole_block` says is not whole (a request's
        last block whose local keys fit its first half) scores only that half,
        into `scores_half` at half the token pitch.

        Args:
          q_vmem: [bq, H, D] query block (bq = q_packing tokens).
          weights_vmem: [bq, H] indexer weights.
          bkv_vmem: the SEQ_ALONG_LANE key block of this step.
          scores_vmem: [bq, nsub, 128] i32 output block.
          q_hm_ref: [H * bq, D] head-major q block (head h, token t at h*bq+t).
          q2w_ref: [2, 2 * H, D] u32 staging for the block-diagonal query.
          q2_ref: [8 * H, 2 * D] block-diagonal query, rebuilt once per q block.
          w2_ref: [8, H] f32 weights in query row order, once per q block.
          p_id: the step; `pl.program_id(0)` under `emit_pipeline`.
          before_store: runs before the scores are stored.
          scores_half: [bq, nsub / 2, 128] i32 output block of a half step.
          whole_block: step -> whether it scores the whole block.
        """
        if p_id is None:
            p_id = pl.program_id(0)
        bkv_idx = bkv_block(p_id)
        tiles_half = num_lane_tiles_bkv // 2
        rows8 = 2 * bq_sz

        @pl.when(bkv_idx == 0)
        def _():
            # One u32 word row packs 4 query rows (byte i = row 4r + i). Word
            # row h of the head-major block holds tokens 0..3 of head h; rows
            # 8h..8h+7 = (t, s) pairs (0,0)(0,1)(1,0)(1,1) | (2,0)(2,1)(3,0)(3,1),
            # so block s gets token bytes at positions s and s + 2 of each word.
            q_hm_ref[...] = transpose_to_head_major(q_vmem[...], bq_sz)
            words = pltpu.bitcast(q_hm_ref[...], jnp.uint32)  # [H, D]
            lo = (words & 0xFF) | ((words & 0xFF00) << 8)  # [t0, 0, t1, 0]
            hi = ((words >> 16) & 0xFF) | ((words >> 8) & 0xFF0000)  # [t2, 0, t3, 0]
            q2w_ref[0, pl.ds(0, num_q_heads, stride=2), :] = lo
            q2w_ref[0, pl.ds(1, num_q_heads, stride=2), :] = hi
            q2w_ref[1, pl.ds(0, num_q_heads, stride=2), :] = lo << 8
            q2w_ref[1, pl.ds(1, num_q_heads, stride=2), :] = hi << 8
            q2_ref[...] = pltpu.bitcast(
                jnp.concatenate([q2w_ref[0], q2w_ref[1]], axis=1), q_hbm_ref.dtype
            )
            w = weights_vmem[...].reshape(bq_sz, num_q_heads).astype(jnp.float32)
            for r in range(rows8):
                w2_ref[pl.ds(r, 1), :] = w[r // 2 : r // 2 + 1, :]

        rows = seq_along_lane_block_rows(bkv_vmem)
        scores_rows = scores_vmem.reshape(bq_sz * num_sublanes_bkv, 128)

        def head_sum(th):
            """relu(q . k) weighted-summed over heads for the block's first
            2 * th lane tiles (half s = tiles [s * th, (s + 1) * th)), scaled."""
            keys = [seq_along_lane_key_tile(rows, 0, j) for j in range(2 * th)]
            scls = [seq_along_lane_scale_tile(rows, 0, j) for j in range(2 * th)]
            # [2D, th * 128]: key dims of the first half on top of the second's.
            k2 = jnp.concatenate(
                [
                    jnp.concatenate(keys[:th], axis=1),
                    jnp.concatenate(keys[th:], axis=1),
                ],
                axis=0,
            )
            st = jnp.einsum(
                "nd,dm->nm", q2_ref[...], k2, preferred_element_type=jnp.float32
            ).reshape(num_q_heads, rows8, th * 128)
            w2 = w2_ref[...]
            acc = jnp.maximum(st[0], 0.0) * w2[:, 0:1]
            for h in range(1, num_q_heads):
                acc = acc + jnp.maximum(st[h], 0.0) * w2[:, h : h + 1]
            sel_hi = (lax.broadcasted_iota(jnp.int32, acc.shape, 0) & 1) == 1
            scale2 = jnp.where(
                sel_hi,
                jnp.concatenate(scls[th:], axis=1),
                jnp.concatenate(scls[:th], axis=1),
            )
            return acc * scale2

        def store(score_rows, vals, th):
            # Row 2t + s of lane tile j -> score row (2t + s) * th + j.
            for jj in range(th):
                score_rows[pl.ds(jj, rows8, stride=th)] = pltpu.bitcast(
                    vals[:, jj * 128 : (jj + 1) * 128], jnp.int32
                )

        # Positions a row cannot see (past its sequence, or causally after its
        # token) are stored unmasked: the SparseCore top-k reads each score row
        # only up to its `row_lengths` entry, which is exactly that bound
        # (`_effective_row_lengths`), so a mask would change no word it reads.
        def full_step():
            acc = head_sum(tiles_half)
            if before_store is not None:
                before_store()
            store(scores_rows, acc, tiles_half)

        if scores_half is None:
            full_step()
            return

        def half_step():
            # The block's first half, as if it were the whole block, at half the
            # token pitch.
            th = tiles_half // 2
            vals = head_sum(th)
            if before_store is not None:
                before_store()
            store(scores_half.reshape(bq_sz * 2 * th, 128), vals, th)

        whole = whole_block(p_id)
        pl.when(whole)(full_step)
        pl.when(jnp.logical_not(whole))(half_step)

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
            groups_per_chunk = lane_chunk // kv_packing

            def load_chunk(c):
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

    def run_decode_ring(q_hm_ref, q2w_ref, q2_ref, w2_ref):
        """The packed decode pass as a manual `decode_ring`-slot pipeline.

        q and weights of the pass's tokens are copied in once, and the weights
        are laid out once per token offset as the [bq, H] block that a q block
        starting there reads. Step i waits for its KV slot, and after its head
        sum, with no branch between, starts step i + decode_ring - 1's page
        copies and step i - 1's score copy; copies past either end are empty.
        Their scalar work then shares the block of the MXU and head-sum work.
        Same operands, same arithmetic, so the same scores as `emit_pipeline`.
        """
        # decode_ring is nonzero only with page_major, so SEQ_ALONG_LANE.
        assert kv_sublane_groups is not None
        slots, score_slots = decode_ring, _DECODE_RING_SCORE_SLOTS
        chunk_tokens = scores_hbm_ref.shape[0]
        chunk_start = start_end_seq_idx_ref[2]
        chunk_end = chunk_start + chunk_tokens
        tok_lo = jnp.clip(
            cu_q_lens_ref[start_end_seq_idx_ref[0]], chunk_start, chunk_end
        )
        tok_hi = jnp.clip(
            cu_q_lens_ref[start_end_seq_idx_ref[1]], chunk_start, chunk_end
        )
        num_tok = tok_hi - tok_lo
        num_steps = metadata_ref.num_steps[chunk_idx]
        kv_src = (cache_kv_hbm_ref, page_indices_ref, metadata_ref)
        scores_dst = (
            scores_hbm_ref,
            cu_q_lens_ref,
            metadata_ref,
            start_end_seq_idx_ref,
        )
        w_rows = align_to(chunk_tokens, 8)

        def block_is_whole(p_id):
            """Whether step `p_id` scores its whole block (else only its first
            half, which holds every local key of the step's request). A half
            step leaves the second half's score rows unwritten: the top-k reads
            a row only up to its row length."""
            kv_len = seq_lens_ref[seq_tile(p_id)] >> shift_comp
            local_len = cp_local_length(kv_len, cp_rank_ref[0], cp_size, interleave_c)
            return local_len - bkv_block(p_id) * bkv_sz > bkv_sz // 2

        # A step's width is read when its copies start, when it waits for them,
        # scores, copies its scores out and waits for that (steps p - 3 .. p +
        # slots - 1 of step p): computed once, at the first, into a ring of flags.
        num_whole_flags = 1 << (slots + _DECODE_RING_SCORE_SLOTS).bit_length()

        def run_steps(
            q_res,
            w_res,
            w_blk,
            kv_ring,
            scores_ring,
            qw_sems,
            kv_sems,
            o_sems,
            scores_half_ring=None,
            whole_flags=None,
        ):
            def whole_block(p_id):
                return whole_flags[p_id % num_whole_flags] != 0

            def copy_kv_in(p_id, slot, enabled):
                if half_tail:
                    p_c = jnp.minimum(p_id, num_steps - 1)
                    whole_flags[p_c % num_whole_flags] = block_is_whole(p_c).astype(
                        jnp.int32
                    )
                ring.copy_kv_in(kv_src, p_id, slot, enabled)

            ring = bref_override.StreamIndexDecodeRing(
                kv_ring=kv_ring,
                kv_sems=kv_sems,
                scores_ring=scores_ring,
                scores_sems=o_sems,
                bkv_p=bkv_p,
                groups=kv_sublane_groups,
                pages_per_seq=pages_per_seq,
                bq_sz=bq_sz,
                num_sublanes=num_sublanes_bkv,
                chunk_idx=chunk_idx,
                whole_block=whole_block if half_tail else None,
                scores_half_ring=scores_half_ring,
            )
            q_copy = pltpu.make_async_copy(
                q_hbm_ref.at[pl.ds(tok_lo, num_tok)],
                q_res.at[pl.ds(0, num_tok)],
                qw_sems.at[0],
            )
            w_copy = pltpu.make_async_copy(
                indexer_weights_hbm_ref.at[pl.ds(tok_lo, num_tok)],
                w_res.at[pl.ds(0, num_tok)],
                qw_sems.at[1],
            )
            q_copy.start()
            w_copy.start()

            def prime(p_id, carry):
                copy_kv_in(p_id, p_id, p_id < num_steps)
                return carry

            # A loop, not unrolled: one slot's page copies of code, not slots - 1.
            lax.fori_loop(0, slots - 1, prime, 0)
            w_copy.wait()

            def spread_weights(tile, _):
                base = pl.multiple_of(tile * 8, 8)
                w = w_res[pl.ds(base, 16)]
                for s in range(8):
                    for t in range(bq_sz):
                        w_blk[base + s, pl.ds(t, 1)] = w[s + t : s + t + 1]

            lax.fori_loop(0, pl.cdiv(num_tok, 8), spread_weights, None)
            q_copy.wait()

            def step(p_id, carry):
                slot, score_slot = carry
                ring.wait_kv_in(slot, p_id)

                def before_store():
                    ahead = p_id + slots - 1
                    copy_kv_in(
                        ahead,
                        jnp.where(slot == 0, slots - 1, slot - 1),
                        ahead < num_steps,
                    )
                    ring.copy_scores_out(
                        scores_dst,
                        p_id - 1,
                        jnp.where(score_slot == 0, score_slots - 1, score_slot - 1),
                        p_id > 0,
                    )

                    @pl.when(p_id >= score_slots)
                    def _():
                        ring.wait_scores_out(scores_dst, p_id - score_slots, score_slot)

                q_off = (
                    jnp.maximum(cu_q_lens_ref[seq_tile(p_id)], chunk_start)
                    + bq_block(p_id) * bq_sz
                    - tok_lo
                )
                packed_decode_step(
                    q_res.at[pl.ds(q_off, bq_sz)],
                    w_blk.at[q_off],
                    kv_ring.at[slot],
                    scores_ring.at[score_slot],
                    q_hm_ref,
                    q2w_ref,
                    q2_ref,
                    w2_ref,
                    p_id=p_id,
                    before_store=before_store,
                    scores_half=(
                        None
                        if scores_half_ring is None
                        else scores_half_ring.at[score_slot]
                    ),
                    whole_block=whole_block if half_tail else None,
                )
                return (
                    jnp.where(slot == slots - 1, 0, slot + 1),
                    jnp.where(score_slot == score_slots - 1, 0, score_slot + 1),
                )

            lax.fori_loop(0, num_steps, step, (jnp.int32(0), jnp.int32(0)))
            last = num_steps - 1
            ring.copy_scores_out(scores_dst, last, last % score_slots, True)
            for d in range(score_slots):
                p_id = num_steps - score_slots + d

                @pl.when(p_id >= 0)
                def _(*, p_id=p_id):
                    ring.wait_scores_out(scores_dst, p_id, p_id % score_slots)

        pl.run_scoped(
            lambda *scoped: pl.when(num_steps > 0)(
                functools.partial(run_steps, *scoped)
            ),
            pltpu.VMEM((chunk_tokens + bq_sz, num_q_heads, head_dim), q_hbm_ref.dtype),
            pltpu.VMEM((w_rows + 8, num_q_heads), indexer_weights_hbm_ref.dtype),
            pltpu.VMEM((w_rows, bq_sz, num_q_heads), indexer_weights_hbm_ref.dtype),
            pltpu.VMEM(
                (
                    slots,
                    seq_batch_size,
                    bkv_p * kv_sublane_groups,
                    kv_packing,
                    page_size,
                ),
                cache_kv_hbm_ref.dtype,
            ),
            pltpu.VMEM(
                (score_slots, bq_sz, prefill_cfg.score_pitch, 128), scores_hbm_ref.dtype
            ),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((slots,)),
            pltpu.SemaphoreType.DMA((score_slots,)),
            *(
                (
                    pltpu.VMEM(
                        (score_slots, bq_sz, num_sublanes_bkv // 2, 128),
                        scores_hbm_ref.dtype,
                    ),
                    pltpu.SMEM((num_whole_flags,), jnp.int32),
                )
                if half_tail
                else ()
            ),
        )

    def _run_all(q_hm_ref=None, wb_ref=None, q2_ref=None, w2_ref=None):
        if decode_ring:
            run_decode_ring(q_hm_ref, wb_ref, q2_ref, w2_ref)
            return
        if prefill_cfg.enabled:
            body = functools.partial(
                blocked_prefill_step, q_hm_ref=q_hm_ref, wb_ref=wb_ref
            )
        elif decode_pack:
            body = functools.partial(
                packed_decode_step,
                q_hm_ref=q_hm_ref,
                q2w_ref=wb_ref,
                q2_ref=q2_ref,
                w2_ref=w2_ref,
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
                (cache_kv_hbm_ref, page_indices_ref, metadata_ref),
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
    elif decode_pack:
        pl.run_scoped(
            _run_all,
            pltpu.VMEM((num_q_heads * bq_sz, head_dim), q_hbm_ref.dtype),
            pltpu.VMEM((2, 2 * num_q_heads, head_dim), jnp.uint32),
            pltpu.VMEM((8 * num_q_heads, 2 * head_dim), q_hbm_ref.dtype),
            pltpu.VMEM((2 * bq_sz, num_q_heads), jnp.float32),
        )
    elif seq_batch_size == 1 and bq_sz > 1:
        pl.run_scoped(
            _run_all,
            pltpu.VMEM((num_q_heads * bq_sz, head_dim), q_hbm_ref.dtype),
        )
    else:
        _run_all()

    ### ------- Kernel end ------- ###


# Words per HBM -> SMEM copy of a table piece (`chunk_tables_kernel`): a DMA's
# contiguous run must be a multiple of 512 bytes, so the tables it copies from
# must be too (`_chunk_tables_fit`).
_TABLE_PIECE_WORDS = 128


def _chunk_tables_fit(*tables) -> bool:
    return all(t.shape[0] % _TABLE_PIECE_WORDS == 0 for t in tables)


def _copy_table_rows(src_hbm, dst_smem, lo, hi, sem):
    """Starts copies of words [lo, hi) of `src_hbm` into `dst_smem`, in whole
    pieces; returns how many it started (`_wait_table_rows` takes that)."""
    piece = _TABLE_PIECE_WORDS
    assert src_hbm.shape[0] % piece == 0, src_hbm.shape
    first = lo // piece
    last = jnp.maximum(first, (hi + piece - 1) // piece)

    def start(i, carry):
        rows = pl.ds(pl.multiple_of(i * piece, piece), piece)
        pltpu.make_async_copy(src_hbm.at[rows], dst_smem.at[rows], sem).start()
        return carry

    lax.fori_loop(first, last, start, 0)
    return last - first


def _wait_table_rows(src_hbm, dst_smem, count, sem):
    rows = pl.ds(0, _TABLE_PIECE_WORDS)

    def wait(_, carry):
        pltpu.make_async_copy(src_hbm.at[rows], dst_smem.at[rows], sem).wait()
        return carry

    lax.fori_loop(0, count, wait, 0)


def chunk_tables_kernel(
    # Prefetch
    seq_lens_ref,  # [max_num_seqs]
    cu_q_lens_ref,  # [max_num_seqs + 1]
    start_end_seq_idx_ref,  # [3] (start_seq, end_seq, chunk_token_start)
    num_steps_ref,  # [num_chunks]
    cp_rank_ref,  # [1]
    # Input
    q_hbm_ref,
    indexer_weights_hbm_ref,
    cache_kv_hbm_ref,
    page_indices_hbm_ref,  # [max_num_seqs * pages_per_seq], HBM
    batch_tile_idx_hbm_ref,  # [max_steps], HBM
    bq_idx_hbm_ref,  # [max_steps], HBM
    bkv_idx_hbm_ref,  # [max_steps], HBM
    *score_refs,
    chunk_tokens: int,
    **kernel_kw,
):
    """`kernel` for one chunk of a single-sequence-tile pass, with only that
    chunk's rows of the page table and schedule in SMEM.

    As scalar prefetch the whole page table (max_num_seqs * pages_per_seq
    words) and every chunk's schedule are copied into SMEM before each call,
    though a chunk reads only its own schedule rows and the pages of the
    sequences it holds. Here those rows are copied in a few pieces at the
    start of the call; the scoring itself is `kernel`, unchanged.
    """
    assert kernel_kw["seq_batch_size"] == 1
    chunk_idx = kernel_kw["chunk_idx"]
    compression_ratio = kernel_kw["compression_ratio"]
    cp_size = kernel_kw.get("cp_size", 1)
    interleave_c = kernel_kw.get("interleave_c", 1)
    if kernel_kw.get("kv_layout") == KVLayout.SEQ_ALONG_LANE:
        page_size = cache_kv_hbm_ref.shape[-1]
    else:
        page_size = cache_kv_hbm_ref.shape[1] * cache_kv_hbm_ref.shape[2]
    bkv_p = kernel_kw["bkv_p"]
    bkv_sz = bkv_p * page_size
    max_num_seqs = seq_lens_ref.shape[0]
    num_page_indices = page_indices_hbm_ref.shape[0]
    pages_per_seq = num_page_indices // max_num_seqs
    max_steps = batch_tile_idx_hbm_ref.shape[0]

    def body(page_indices_ref, batch_tile_idx_ref, bq_idx_ref, bkv_idx_ref, sems):
        # The pipeline evaluates block indices at most one step past the
        # chunk's last, so one more row is copied.
        step_offset = sum(num_steps_ref[m] for m in range(chunk_idx))
        num_steps = num_steps_ref[chunk_idx]
        sched_hi = jnp.minimum(step_offset + num_steps + 1, max_steps)
        sched = (
            (batch_tile_idx_hbm_ref, batch_tile_idx_ref),
            (bq_idx_hbm_ref, bq_idx_ref),
            (bkv_idx_hbm_ref, bkv_idx_ref),
        )
        sched_counts = [
            _copy_table_rows(src, dst, step_offset, sched_hi, sems.at[0])
            for src, dst in sched
        ]

        # The sequences of [start, end) with a token in this chunk: the only
        # ones the chunk's schedule names. Each reads its first num_bkv KV
        # blocks' pages, num_bkv as `compute_batched_seq_metadata` counts it.
        chunk_lo = start_end_seq_idx_ref[2]
        chunk_hi = chunk_lo + chunk_tokens

        def copy_seq_pages(s, count):
            in_chunk = (cu_q_lens_ref[s] < chunk_hi) & (cu_q_lens_ref[s + 1] > chunk_lo)
            kv_len = seq_lens_ref[s] // compression_ratio
            if cp_size > 1:
                kv_len = metadata.cp_local_length(
                    kv_len, cp_rank_ref[0], cp_size, interleave_c
                )
            num_bkv = jnp.maximum(1, (kv_len + bkv_sz - 1) // bkv_sz)
            lo = s * pages_per_seq
            hi = jnp.minimum(lo + num_bkv * bkv_p, num_page_indices)
            hi = jnp.where(in_chunk, hi, lo)
            return count + _copy_table_rows(
                page_indices_hbm_ref, page_indices_ref, lo, hi, sems.at[1]
            )

        page_count = lax.fori_loop(
            start_end_seq_idx_ref[0],
            jnp.minimum(start_end_seq_idx_ref[1], max_num_seqs),
            copy_seq_pages,
            0,
        )
        for (src, dst), count in zip(sched, sched_counts):
            _wait_table_rows(src, dst, count, sems.at[0])
        _wait_table_rows(page_indices_hbm_ref, page_indices_ref, page_count, sems.at[1])

        kernel(
            seq_lens_ref,
            page_indices_ref,
            cu_q_lens_ref,
            start_end_seq_idx_ref,
            metadata.MetadataRef.create(
                num_steps_ref, batch_tile_idx_ref, bq_idx_ref, bkv_idx_ref
            ),
            cp_rank_ref,
            q_hbm_ref,
            indexer_weights_hbm_ref,
            cache_kv_hbm_ref,
            *score_refs,
            **kernel_kw,
        )

    pl.run_scoped(
        body,
        pltpu.SMEM((num_page_indices,), jnp.int32),
        pltpu.SMEM((max_steps,), jnp.int32),
        pltpu.SMEM((max_steps,), jnp.int32),
        pltpu.SMEM((max_steps,), jnp.int32),
        pltpu.SemaphoreType.DMA((2,)),
    )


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

    `sal` requires `block_size` to be a positive multiple of 128. Raiden GLM
    Stage-3 admission ships it only as whole pages (`build_glm_mla_pool_manifest`
    / `lower_glm_row_spans` otherwise require packed-row `HEAD_ALONG_SUBLANE`
    geometry). When `sal` is selected by default and Raiden GLM admission is enabled, or
    when `block_size < 128` or `block_size % 128 != 0`, this helper selects
    `KVLayout.HEAD_ALONG_SUBLANE` (logging a one-time warning) so cache
    allocation and op execution always agree on the layout. Explicitly
    requesting `sal` under Raiden GLM admission keeps `SEQ_ALONG_LANE`: the
    connector then accepts it only for whole-page transfers, from a pipeline
    TP1 prefill to a DCP decode at interleave == block size (on both legs).
    `TPU_RAIDEN_GLM_DCP_IDENTITY` transfers ship whole pages too, so they need
    no packed-row geometry either.
    """
    try:
        from vllm_torchtpu import envs

        raiden_glm_admission = (
            envs.use_raiden_glm_admission() and not envs.TPU_RAIDEN_GLM_DCP_IDENTITY
        )
        explicit_env = envs.is_indexer_kv_cache_mode_explicit()
        env_mode = envs.VLLM_TPU_INDEXER_KV_CACHE_MODE
    except ImportError:
        raiden_glm_admission = False
        explicit_env = False
        env_mode = DEFAULT_INDEXER_KV_CACHE_MODE

    if mode is None:
        raw_mode = env_mode
        explicit_mode = explicit_env
    else:
        raw_mode = mode
        explicit_mode = True
    resolved = raw_mode.strip().lower()
    if resolved not in ("xla", "has", "sal"):
        raise ValueError(
            f"Invalid VLLM_TPU_INDEXER_KV_CACHE_MODE={raw_mode!r}; "
            "expected one of ('xla', 'has', 'sal')."
        )
    if resolved == "sal":
        if raiden_glm_admission and not explicit_mode:
            key: tuple[str, int | str] = (resolved, "raiden_glm_admission")
            if key not in _INDEXER_KV_LAYOUT_FALLBACK_LOGGED:
                _INDEXER_KV_LAYOUT_FALLBACK_LOGGED.add(key)
                logger.warning(
                    "Default VLLM_TPU_INDEXER_KV_CACHE_MODE='sal' is incompatible "
                    "with Raiden GLM admission except for whole-page transfers "
                    "(pipeline prefill -> DCP decode at interleave == block "
                    "size); falling back to HEAD_ALONG_SUBLANE layout with "
                    "'has' writer. Set VLLM_TPU_INDEXER_KV_CACHE_MODE=has to "
                    "silence this warning, or =sal on both legs of such a "
                    "transfer.",
                )
            return KVLayout.HEAD_ALONG_SUBLANE
        if block_size < 128 or block_size % 128 != 0:
            key = (resolved, int(block_size))
            if key not in _INDEXER_KV_LAYOUT_FALLBACK_LOGGED:
                _INDEXER_KV_LAYOUT_FALLBACK_LOGGED.add(key)
                logger.warning(
                    "VLLM_TPU_INDEXER_KV_CACHE_MODE=%r requires block_size to be a "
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
) -> jax.Array:  # i32[num_tokens]
    """Visible compressed KV positions per token row of the score matrix.

    Under context parallelism the score matrix is rank-local, so the row length
    is the number of globally-visible positions that *this* rank owns.

    Each token's sequence is picked by a `[max_num_seqs, num_tokens]` membership
    mask (tokens on lanes) rather than gathering per-sequence values by a
    per-token sequence id: XLA lowers those `[num_tokens]` gathers to select
    chains over `[num_tokens, 1]` arrays, ~30 us at 4096 tokens on TPU7x. Both
    pick the same sequence because `cu_q_lens` counts up from 0.
    """
    max_num_seqs = seq_lens.shape[0]
    num_seqs = distribution[2]
    token_ids = jnp.arange(num_tokens, dtype=jnp.int32)[None, :]
    seq_ids = jnp.arange(max_num_seqs, dtype=jnp.int32)[:, None]
    member = (
        (token_ids >= cu_q_lens[:-1, None])
        & (token_ids < cu_q_lens[1:, None])
        & (seq_ids < num_seqs)
    )
    # token_pos = seq_len - q_len + (token - q_start) = token + seq_len - q_end.
    token_pos = token_ids + (seq_lens - cu_q_lens[1:])[:, None]
    kv_len = (seq_lens // compression_ratio)[:, None]
    visible = jnp.minimum(kv_len, token_pos // compression_ratio + 1)
    visible = jnp.sum(jnp.where(member, visible, 0), axis=0)
    visible = cp_local_length(visible, cp_rank, cp_size, interleave_c)
    valid = token_ids[0] < cu_q_lens[num_seqs]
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
        "lane_gather_axis",
        "cp_size",
        "interleave_size",
        "return_scores",
        "skip_empty_decode",
        "skip_empty_decode_chunked",
        "decode_pack",
        "decode_page_major",
        "decode_ring",
        "shared_meta",
        "chunk_tables",
        "causal_blocks",
        "dcp_axis_name",
        "overlap_fn",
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
    lane_gather_axis: str | None = None,
    cp_size: int = 1,
    cp_rank: jax.Array | int = 0,
    interleave_size: int = 1,
    return_scores: bool = False,
    skip_empty_decode: bool = False,
    skip_empty_decode_chunked: bool = False,
    final_sc_tie: tuple = (),
    decode_pack: bool = False,
    decode_page_major: bool | None = None,
    decode_ring: int = 0,
    shared_meta: bool = False,
    chunk_tables: bool = False,
    causal_blocks: bool = False,
    dcp_axis_name: str | None = None,
    overlap_fn=None,
    overlap_args: tuple = (),
) -> jax.Array | tuple[Any, ...]:  # (out, [scores,] [tied | overlap_out])
    """StreamIndex Top-K retrieval.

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
        kv_len for all sequences in the batch. The step schedule is built before
        the cond either way (once per step across layers). Defaults to False.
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
      lane_gather_axis: all-gather each chunk's top-k over this mesh axis
        instead of once at the end, and return every lane's rows, lane-major
        (TPU_DCP_INDEXER_LANE_SPLIT_CHUNK_GATHER).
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
      skip_empty_decode: when the batch has no decode (q_len 1) sequence --
        every step under speculative decoding, whose decode rows have q_len
        gamma + 1 and go to the MIXED pass -- branch at runtime around the two
        DECODE passes, which would launch over an empty range. Unchunked calls
        only. The MIXED pass writes the same rows either way, so the result is
        identical.
      skip_empty_decode_chunked: the chunked counterpart. The DECODE passes
        cover sequences `[0, distribution[1])`, one token each, so their rows
        are the first `distribution[1] <= max_num_seqs` tokens: every chunk
        starting at or past `max_num_seqs` drops them statically, and chunk 0
        branches around them at runtime as `skip_empty_decode` does. Exact
        for the same reason.
      final_sc_tie: arrays to tie, with an `optimization_barrier`, to the
        scores the last chunk's SparseCore top-k reads; returned last (as a
        tuple) so work on them cannot be scheduled before those scores exist.
        The barrier takes a one-row slice of the scores, not the scores, so
        the SparseCore operand keeps its layout (a barrier on the whole
        buffer costs two relayout copies of it). Values are untouched. Needs
        `enable_early_exit=False`.
      decode_pack: score `num_queries_per_block == 4` MIXED blocks (decode
        under MTP) with the block-diagonal packed body (see `kernel` and
        `packed_decode_step`), a KV ring at least `_DECODE_PACK_OPTS
        ["buffer_count"]` deep, and -- unless `decode_page_major` says
        otherwise -- the page-major KV block. Same indices and scores bit for
        bit; SEQ_ALONG_LANE and FP8 queries only, other passes ignore it.
      decode_page_major: gather those blocks page-major (one contiguous copy
        per page). None follows `decode_pack`. Same scores.
      decode_ring: run the packed page-major blocks as a manual pipeline with
        a KV ring this many slots deep instead of `emit_pipeline`: q and
        weights resident for the call, page copies issued `decode_ring - 1`
        steps ahead and score copies one step behind, both in the block of
        the MXU and head-sum work (see `run_decode_ring` in `kernel`). 0
        keeps `emit_pipeline`. Same indices and scores bit for bit.
      shared_meta: build the per-step inputs every indexer layer derives from
        the same step metadata so XLA keeps one copy per step instead of one
        per layer: the MIXED pass's schedule without its empty-pass cond
        (`compute_metadata(branchless=True)`), and its `[start, end,
        chunk_start]` scalar operand outside the skip-empty conditional.
        Where the DECODE passes run only inside the skip-empty branch
        (`skip_empty_decode` unchunked, or `skip_empty_decode_chunked` with
        every decode row in chunk 0), their schedules are built inside it, so
        a step with no q_len-1 sequence (every step under MTP) builds none.
        Same operands bit for bit, so the same result.
      chunk_tables: with `chunk_tokens`, each chunk's single-sequence-tile
        scoring call copies only its own rows of the page table and schedule
        into SMEM (`chunk_tables_kernel`) instead of taking both whole as
        scalar prefetch, when the page table's length is a multiple of 128
        words (the schedule's always is). Same scores bit for bit.
      causal_blocks: with `chunk_tokens`, each (chunk, sequence) segment of a
        single-sequence-tile pass scores only the KV blocks its last row can
        see, instead of every block of the sequence: a chunk before the
        sequence's last skips the blocks past its causal limit. The top-k
        reads each row only up to that limit, so the same indices and scores.
      dcp_axis_name: with `cp_size > 1`, inside a `shard_map` over this axis:
        each chunk's top-k is the exact top-k over every rank's shard
        (`sparsecore_topk_dcp`, which sums the radix histograms over the
        ranks), and the result is this rank's share of it, as rank-local
        positions packed into a prefix and `-1` padded. No merge is needed
        afterwards. Needs `return_scores=False`.
      overlap_fn: optional TensorCore work, independent of the top-k, run in
        the last chunk's SparseCore top-k window: `overlap_args[0]` goes
        through the `final_sc_tie` barrier, so `overlap_fn(*overlap_args)`
        cannot start before that chunk's scores exist, and its result is
        returned last. Unlike `final_sc_tie` it works with
        `enable_early_exit`: the barrier sits inside the branch, and the
        short-sequence branch runs `overlap_fn` unpinned.
      overlap_args: tuple of arrays `overlap_fn` takes.

    Returns:
      Top-K indices (rank-local when `cp_size > 1`, global compressed positions
      when `cp_size == 1`), or `(indices, scores)` if `return_scores`. Unfilled
      slots are `-1` with score `-inf`. With `overlap_fn`, its output is
      appended.
    """
    # Scale factors for the FP8 index cache format are packed directly inside
    # `cache_kv`, keeping HBM transactions fused.

    kv_layout = KVLayout.parse(kv_layout)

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
    if dcp_axis_name is not None and (cp_size == 1 or return_scores):
        raise ValueError("dcp_axis_name needs cp_size > 1 and return_scores=False.")
    if enable_early_exit and return_scores:
        raise NotImplementedError(
            "return_scores is not supported with enable_early_exit."
        )
    if decode_ring < 0 or decode_ring == 1:
        raise ValueError(f"decode_ring must be 0 or at least 2, got {decode_ring}.")
    if overlap_fn is not None and final_sc_tie:
        raise ValueError("overlap_fn ties its own input; drop final_sc_tie.")
    if overlap_args and overlap_fn is None:
        raise ValueError("overlap_args needs overlap_fn")
    sc_tie = tuple(final_sc_tie) or tuple(overlap_args[:1])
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

    # distribution[0] is sized for attention's decode stage, which takes
    # (gamma+1)-token verify requests once reorder_batch_threshold > 1. These
    # decode passes are static_q_len=1, so keep only the leading one-token
    # requests here; the mixed pass takes the rest.
    q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
    one_token = (q_lens == 1) & (jnp.arange(max_num_seqs) < distribution[1])
    num_one_token = jnp.sum(jnp.cumprod(one_token.astype(jnp.int32)))
    distribution = jnp.stack(
        [jnp.minimum(distribution[0], num_one_token), num_one_token, distribution[2]]
    ).astype(jnp.int32)

    original_dtype = q.dtype
    actual_head_dim = q.shape[-1]

    prepared_indexer_weights = prepare_index_weights(indexer_weights, original_dtype)
    q = prepare_q_inputs(q)
    head_dim = q.shape[-1]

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
        page_size = page_size_per_kv_packing * kv_packing
    pages_per_seq = page_indices.shape[0] // max_num_seqs

    # On small packed decode buckets (T <= 8, e.g. c8) with local contexts up
    # to 256k keys/rank (pages_per_seq <= 1024), 16 KV pages per block halves
    # ring fill/drain latency versus 32 pages with bit-identical scores.
    if (
        decode_pack
        and decode_ring > 0
        and num_kv_pages_per_blocks[2] == 32
        and q.shape[0] <= 8
        and kv_layout == KVLayout.SEQ_ALONG_LANE
        and page_size >= 256
        and pages_per_seq <= 1024
    ):
        num_kv_pages_per_blocks = (
            num_kv_pages_per_blocks[0],
            num_kv_pages_per_blocks[1],
            16,
        )

    for bkv_p in num_kv_pages_per_blocks:
        bkv_sz = page_size * bkv_p
        if bkv_sz % 128 != 0:
            raise ValueError(
                f"bkv_sz ({page_size} * {bkv_p} = {bkv_sz}) must be a multiple of 128."
            )

    num_sublanes_total = max(
        align_to(pages_per_seq, bkv_p) * page_size // 128
        for bkv_p in num_kv_pages_per_blocks
    )

    def _block_sizes(num_queries_per_block, bkv_p, static_q_len):
        """Query and KV block sizes a pass runs with."""
        if static_q_len is not None:
            bq_sz = min(num_queries_per_block, static_q_len)
        else:
            bq_sz = num_queries_per_block
        bkv_sz = page_size * bkv_p
        return bq_sz, bkv_sz

    def _pack_flags(case, seq_batch_size, bq_sz):
        pack = (
            decode_pack
            and case == MlaCase.MIXED
            and kv_layout == KVLayout.SEQ_ALONG_LANE
            and seq_batch_size == 1
            and bq_sz == get_dtype_packing(q.dtype)
            and 2 * bq_sz == 8
        )
        page_major = (
            (decode_pack if decode_page_major is None else decode_page_major)
            and case == MlaCase.MIXED
            and kv_layout == KVLayout.SEQ_ALONG_LANE
            and seq_batch_size == 1
            and bq_sz == get_dtype_packing(q.dtype)
        )
        return pack, page_major

    def _start_end(start_seq_idx, end_seq_idx, chunk_token_start):
        """The kernel's `[start_seq_idx, end_seq_idx, chunk_start]` operand."""
        chunk_start = 0 if chunk_token_start is None else chunk_token_start
        return jnp.array([start_seq_idx, end_seq_idx, chunk_start], jnp.int32)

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
        start_end=None,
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

        if start_end is None:
            start_end = _start_end(start_seq_idx, end_seq_idx, chunk_token_start)
        layout_tag = "" if kv_layout == KVLayout.HEAD_ALONG_SUBLANE else "-sal"
        pack, pack_page_major = _pack_flags(case, seq_batch_size, bq_sz)
        ring = decode_ring if pack and pack_page_major else 0

        cp_rank_arr = jnp.asarray([cp_rank], jnp.int32)
        use_chunk_tables = (
            chunk_tables
            and chunked
            and seq_batch_size == 1
            and not ring
            and _chunk_tables_fit(page_indices, pass_meta.batch_tile_idx)
        )
        if use_chunk_tables:
            scalar_prefetches = (
                seq_lens,
                cu_q_lens,
                start_end,
                pass_meta.num_steps,
                cp_rank_arr,
            )
            tables = (
                page_indices,
                pass_meta.batch_tile_idx,
                pass_meta.bq_idx,
                pass_meta.bkv_idx,
            )
            in_specs[3:3] = [hbm_spec] * len(tables)
            kernel_fn = functools.partial(
                chunk_tables_kernel, chunk_tokens=chunk_tokens
            )
        else:
            scalar_prefetches = (
                seq_lens,
                page_indices,
                cu_q_lens,
                start_end,
                pass_meta,
                cp_rank_arr,
            )
            tables = ()
            kernel_fn = kernel

        num_scalar_prefetch = len(scalar_prefetches)
        num_flat_prefetches = len(jax.tree_util.tree_leaves(scalar_prefetches))
        # The aliased `scores_init` follows q, the weights, the cache and the
        # tables passed in HBM.
        input_output_aliases = (
            {num_flat_prefetches + 3 + len(tables): 0} if aliased else {}
        )
        if pack:
            buffer_count = max(buffer_count, _DECODE_PACK_OPTS["buffer_count"])
        if pack:
            layout_tag += "-pk"
        if pack_page_major:
            layout_tag += "-pm"
        if ring:
            layout_tag += f"-rg{ring}"
        scope_name = f"StreamIdxTC-{case.symbol}-bq_{bq_sz}-bkvp_{bkv_p}{layout_tag}"
        if chunked:
            # The chunk count is part of the kernel's identity, so a sweep over chunk
            # sizes shows up in the profile instead of silently reusing one shape.
            scope_name += f"-c{max_num_tokens // chunk_tokens}"
        pallas_kernel = jax.named_scope(scope_name)(
            pl.pallas_call(
                functools.partial(
                    kernel_fn,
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
                    decode_pack=pack,
                    decode_page_major=pack_page_major,
                    decode_ring=ring,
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
                    shape=(chunk_tokens, num_sublanes_total, 128),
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
            *tables,
            *((scores_init,) if aliased else ()),
        )
        if scheduling_group_id is not None:
            scores = xla_metadata.set_xla_metadata(
                scores, _scheduling_group_id=scheduling_group_id
            )
        return scores

    def _pass_specs(decode_batch_end):
        """`run_scores_kernel` kwargs for the passes over the batch."""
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
        return (
            *batched_decode,
            # Handle num_decode_seqs % decode_req_batch_size != 0 case.
            dict(
                start_seq_idx=decode_batch_end,
                end_seq_idx=distribution[1],
                seq_batch_size=1,
                **decode_cfg,
            ),
            dict(
                num_kv_pages_per_block=num_kv_pages_per_blocks[2],
                num_queries_per_block=num_queries_per_blocks[2],
                buffer_count=buffer_counts[2],
                start_seq_idx=distribution[1],
                end_seq_idx=distribution[2],
                static_q_len=None,
                seq_batch_size=1,
                case=MlaCase.MIXED,
            ),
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
            branchless=shared_meta and spec["case"] == MlaCase.MIXED,
            causal_blocks=causal_blocks,
        )

    def _scores_for_chunk(
        passes,
        chunk_idx,
        chunk_token_start,
        chunk_tokens,
        out_dtype,
        scheduling_group_id,
        scores=None,
    ):
        """Scores for one window of the flat token axis, in a private buffer
        (or into `scores`, which the passes then donate onward)."""
        # `scores=None`: no -inf pre-fill. It would write all of HBM scores, and
        # XLA would common the identical per-chunk fills into one buffer then clone
        # it back out (~370us on 1GB of scores). `row_lengths` bounds the reads.
        for spec, pass_meta, start_end in passes:
            if callable(pass_meta):
                # TPU_STREAMIDX_SHARED_META: a DECODE schedule built here, in
                # the branch that runs the pass.
                pass_meta = pass_meta()
            scores = run_scores_kernel(
                q,
                prepared_indexer_weights,
                cache_kv,
                scores,
                seq_lens,
                page_indices,
                cu_q_lens,
                pass_meta=pass_meta,
                start_end=start_end,
                chunk_idx=chunk_idx,
                chunk_token_start=chunk_token_start,
                chunk_tokens=chunk_tokens,
                out_dtype=out_dtype,
                scheduling_group_id=scheduling_group_id,
                **spec,
            )
        assert scores is not None
        return scores

    # Everything below up to `_common_path` depends only on the step's metadata,
    # never on this layer's q, weights or cache. It is built here, outside the
    # early-exit cond, because a cond's branches are never CSE'd: inside it,
    # every indexer layer would pay for its own copy of the same schedules.
    max_num_tokens = q.shape[0]

    # TODO: we shall sort the sequences by length, so that multiple decode
    # sequences in one batch have similar lengths to reduce waste of compute.
    # With the same batch size, the longest sequence will determine number of
    # blocks to run computation for.
    decode_batch_end = (
        jnp.array(0)
        if max_num_seqs < decode_req_batch_size
        else distribution[0] // decode_req_batch_size * decode_req_batch_size
    )

    num_positions = max(num_sublanes_total * 128, k)
    eff_row_lengths = _effective_row_lengths(
        seq_lens=seq_lens,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        num_tokens=max_num_tokens,
        num_positions=num_positions,
        compression_ratio=compression_ratio,
        cp_rank=cp_rank,
        cp_size=cp_size,
        interleave_c=interleave_c,
    )
    # Rank 0 owns the first interleave block of every row, so its row
    # lengths bound every rank's, and every rank computes the same (only
    # `dcp_axis_name` reads them).
    row_bounds = _effective_row_lengths(
        seq_lens=seq_lens,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        num_tokens=max_num_tokens,
        num_positions=num_positions,
        compression_ratio=compression_ratio,
        cp_rank=0,
        cp_size=cp_size,
        interleave_c=interleave_c,
    )

    if chunk_tokens is None or max_num_tokens % chunk_tokens:
        num_chunks, chunk_len = 1, max_num_tokens
    else:
        num_chunks, chunk_len = max_num_tokens // chunk_tokens, chunk_tokens

    chunk_starts = (
        (None,) if num_chunks == 1 else tuple(m * chunk_len for m in range(num_chunks))
    )
    # skip_empty_decode_chunked: the DECODE passes run only in the chunks
    # starting before `max_num_seqs`, so their schedules hold only those.
    if skip_empty_decode_chunked and num_chunks > 1:
        decode_chunk_starts = chunk_starts[: cdiv(max_num_seqs, chunk_len)]
    else:
        decode_chunk_starts = chunk_starts
    # shared_meta: when the DECODE passes run only behind the skip-empty cond
    # (unchunked, or chunked with every decode row in chunk 0), their
    # schedules are built inside it, lazily.
    lazy_decode_meta = shared_meta and (
        (skip_empty_decode and num_chunks == 1)
        or (
            skip_empty_decode_chunked
            and num_chunks > 1
            and len(decode_chunk_starts) == 1
        )
    )

    def _meta(spec):
        if spec["case"] == MlaCase.MIXED:
            return _pass_metadata(spec, chunk_starts, chunk_len)
        if lazy_decode_meta:
            return functools.partial(
                _pass_metadata, spec, decode_chunk_starts, chunk_len
            )
        return _pass_metadata(spec, decode_chunk_starts, chunk_len)

    passes = tuple((spec, _meta(spec)) for spec in _pass_specs(decode_batch_end))
    # shared_meta: every eagerly built pass gets its scalar operand here too; a
    # lazy (DECODE) pass builds its own inside the branch.
    start_ends = [
        [
            _start_end(spec["start_seq_idx"], spec["end_seq_idx"], chunk_starts[m])
            if shared_meta and not callable(meta)
            else None
            for spec, meta in passes
        ]
        for m in range(num_chunks)
    ]
    if enable_early_exit:
        # Pins the schedule outside the cond: XLA would otherwise sink its
        # tail into every layer's branch, one copy per layer again.
        metas = [None if callable(meta) else meta for _, meta in passes]
        eff_row_lengths, row_bounds, metas, start_ends = lax.optimization_barrier(
            (eff_row_lengths, row_bounds, metas, start_ends)
        )
        passes = tuple(
            (spec, meta if barred is None else barred)
            for (spec, meta), barred in zip(passes, metas)
        )
    chunk_passes_list = [
        tuple((spec, meta, se) for (spec, meta), se in zip(passes, chunk_start_ends))
        for chunk_start_ends in start_ends
    ]

    def _common_path(_):
        # Raw f32 bits, not f32. The SparseCore top-k compares bits, and this is
        # the dtype it wants to read, so nothing has to reformat HBM scores.
        out_dtype = jnp.int32

        # Ids count from 1, so the 0 is never a real group: a single chunk has no
        # pair to annotate and takes the `None` branch below both times.
        group_base = 0
        if num_chunks > 1:
            group_base = config.reserve_scheduling_group_ids(num_chunks - 1)

        # Each chunk's top-k writes its rows of one shared output in place (the
        # first chunk's call allocates it) instead of a concatenation copying
        # every chunk's rows; the rows must not be padded (`_sc_topk_direct`).
        from vllm_torchtpu import envs

        in_place = (
            envs.TPU_SC_TOPK_IN_PLACE_ROWS
            and num_chunks > 1
            and dcp_axis_name is None
            # The lane gather reads each chunk's own rows (`lane_parts`).
            and lane_gather_axis is None
            and not return_scores
            and chunk_len % 32 == 0
            and k % 128 == 0
        )
        topk_idxs = []
        topk_scores_list = []
        lane_parts = []
        tied = ()
        for m in range(num_chunks):
            # Group g holds chunk g's SparseCore top-k and chunk g+1's TensorCore
            # scoring, so the scheduler emits `sc(g).start, tc(g+1), sc(g).done`.
            # Chunk 0's scoring and the last top-k have no partner.
            tc_group = None if m == 0 else group_base + m - 1
            sc_group = None if m == num_chunks - 1 else group_base + m

            start = m * chunk_len
            chunk_passes = chunk_passes_list[m]
            scores_for = functools.partial(
                _scores_for_chunk,
                chunk_idx=m,
                chunk_token_start=chunk_starts[m],
                chunk_tokens=chunk_len,
                out_dtype=out_dtype,
                scheduling_group_id=tc_group,
            )
            mixed_only = tuple(p for p in chunk_passes if p[0]["case"] == MlaCase.MIXED)
            if (
                skip_empty_decode_chunked
                and num_chunks > 1
                and m * chunk_len >= max_num_seqs
            ):
                # No DECODE row can sit in this chunk: they are the first
                # distribution[1] <= max_num_seqs tokens.
                scores = scores_for(mixed_only)
            elif (skip_empty_decode and num_chunks == 1) or (
                skip_empty_decode_chunked and num_chunks > 1 and m == 0
            ):
                # The DECODE passes cover [0, distribution[1]) and the MIXED
                # pass the rows after it, so their order does not matter: the
                # MIXED pass runs first and allocates the buffer, and only the
                # DECODE passes sit behind the cond (an empty range skips them).
                # Keeping the large MIXED kernel out of the cond's branches
                # keeps the branch return cheap.
                decode_only = tuple(
                    p for p in chunk_passes if p[0]["case"] != MlaCase.MIXED
                )
                scores = jax.lax.cond(
                    distribution[1] > 0,
                    lambda s, f=scores_for, p=decode_only: f(p, scores=s),
                    lambda s: s,
                    scores_for(mixed_only),
                )
            else:
                scores = scores_for(chunk_passes)
            scores = scores.reshape(chunk_len, -1)
            if scores.shape[1] < k:
                scores = jnp.pad(
                    scores,
                    ((0, 0), (0, k - scores.shape[1])),
                    constant_values=BITS_NEG_INF,
                )
            if sc_tie and m == num_chunks - 1:
                _, tied = lax.optimization_barrier((scores[:1, :128], sc_tie))

            if dcp_axis_name is not None:
                # Chained: every rank must run the chunks' calls in one order.
                chunk_topk_idxs = sparsecore_topk_dcp(
                    scores,
                    k,
                    eff_row_lengths[start : start + chunk_len],
                    row_bounds[start : start + chunk_len],
                    dcp_size=cp_size,
                    axis_name=dcp_axis_name,
                    scheduling_group_id=sc_group,
                    after=topk_idxs[-1] if topk_idxs else None,
                )
            elif return_scores:
                chunk_topk_idxs, chunk_topk_scores = sparsecore_topk(
                    scores,
                    k,
                    row_lengths=eff_row_lengths[start : start + chunk_len],
                    write_empty_rows=True,
                    scheduling_group_id=sc_group,
                    return_scores=True,
                )
                topk_scores_list.append(chunk_topk_scores)
            else:
                chunk_topk_idxs = sparsecore_topk(
                    scores,
                    k,
                    row_lengths=eff_row_lengths[start : start + chunk_len],
                    write_empty_rows=True,
                    scheduling_group_id=sc_group,
                    return_scores=False,
                    out_rows=max_num_tokens if in_place else 0,
                    row_offset=start,
                    out=topk_idxs[-1] if in_place and topk_idxs else None,
                )
            topk_idxs.append(chunk_topk_idxs)
            if lane_gather_axis is not None:
                lane_parts.append(
                    lax.all_gather(
                        chunk_topk_idxs[:, :k], lane_gather_axis, axis=0, tiled=False
                    )
                )

        if overlap_fn is not None:
            extra = (overlap_fn(*tied, *overlap_args[1:]),)
        else:
            extra = (tied,) if final_sc_tie else ()
        if lane_gather_axis is not None:
            # [chunk, lane, row, k] -> every lane's rows, lane-major.
            out = jnp.stack(lane_parts).transpose(1, 0, 2, 3).reshape(-1, k)
            return (out, *extra) if extra else out
        if in_place:
            out = topk_idxs[-1]
        else:
            out = topk_idxs[0] if len(topk_idxs) == 1 else jnp.concatenate(topk_idxs)
        out = out[:max_num_tokens, :k]

        if cp_size == 1 and not return_scores:
            return (out, *extra) if extra else out

        # Columns in `out` are rank-local compressed positions. Even when
        # `cp_size > 1`, `streamindex_topk` only returns rank-local indices (callers
        # like `streamindex_topk_dcp` resolve winners directly against their local
        # candidate list without converting to global coordinates).
        if not return_scores:
            return (out, *extra) if extra else out

        scores_out = (
            topk_scores_list[0]
            if len(topk_scores_list) == 1
            else jnp.concatenate(topk_scores_list)
        )
        scores_out = scores_out[:max_num_tokens, :k]
        return (out, scores_out, *extra)

    def _fast_path(_):
        token_idx = jnp.arange(q.shape[0])
        seq_idx = jnp.minimum(
            jnp.searchsorted(cu_q_lens[1:], token_idx, side="right"),
            seq_lens.shape[0] - 1,
        )
        seq_len = seq_lens[seq_idx]
        q_len = cu_q_lens[seq_idx + 1] - cu_q_lens[seq_idx]
        q_start = cu_q_lens[seq_idx]
        q_abs_pos = (seq_len - q_len) + (token_idx - q_start)
        max_valid_idx = jnp.minimum(
            seq_len // compression_ratio - 1,
            q_abs_pos // compression_ratio,
        )
        max_valid_idx = jnp.where(token_idx < cu_q_lens[-1], max_valid_idx, -1)
        s_idx = jnp.arange(k, dtype=jnp.int32)[None, :]
        out = jnp.where(s_idx <= max_valid_idx[:, None], s_idx, -1)
        if overlap_fn is not None:
            return out, overlap_fn(*overlap_args)
        return out

    if not enable_early_exit:
        return _common_path(None)
    if lane_gather_axis is not None:
        raise ValueError("lane_gather_axis needs enable_early_exit=False")
    if final_sc_tie:
        raise ValueError("final_sc_tie needs enable_early_exit=False")
    return jax.lax.cond(
        jnp.max(seq_lens) // compression_ratio <= k,
        _fast_path,
        _common_path,
        None,
    )


# TPU_DCP_INDEXER_SMALL_AG takes buckets of at most this many tokens
# (`T <= 8`, a power of 2): there the kernel all-gather halves XLA's (twin,
# DCP8 on one host: 13.5 -> 7.0 us per call at T = 4, 14.2 -> 9.9 at T = 8);
# at T = 16 (128 KiB a rank) it ties XLA's and the step got slower.
SMALL_AG_MAX_TOKENS = 8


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
        "hist_merge",
        "skip_empty_decode",
        "skip_empty_decode_chunked",
        "global_scheduling_group_id",
        "overlap_fn",
        "merge_overlap_fn",
        "overlap_in_specs",
        "merge_overlap_in_specs",
        "overlap_out_specs",
        "overlap_pin_max_tokens",
        "flat_merge",
        "small_all_gather",
        "a2a_small_coll",
        "lane_split",
        "lane_local",
        "chunk_gather",
        "decode_pack",
        "decode_ring",
        "shared_meta",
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
    hist_merge: bool = False,
    skip_empty_decode: bool = False,
    skip_empty_decode_chunked: bool = False,
    global_scheduling_group_id: int | None = None,
    dcp_rank_ids: jax.Array | None = None,
    dcp_lane_ids: jax.Array | None = None,
    overlap_fn=None,
    overlap_args: tuple = (),
    merge_overlap_fn=None,
    merge_overlap_args: tuple = (),
    overlap_in_specs: tuple | None = None,
    merge_overlap_in_specs: tuple | None = None,
    overlap_out_specs: Any = None,
    overlap_pin_max_tokens: int | None = None,
    flat_merge: bool | None = None,
    small_all_gather: bool | None = None,
    a2a_small_coll: bool | None = None,
    decode_pack: bool = False,
    decode_ring: int = 0,
    shared_meta: bool = False,
    lane_split: bool = False,
    lane_local: bool = False,
    chunk_gather: bool = False,
) -> jax.Array | tuple[jax.Array, Any]:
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

    `hist_merge` collapses steps 1-3 into one pass: every chunk's SparseCore
    top-k sums its radix histograms over the ranks before picking each bucket
    (`sparsecore_topk_dcp`), so it finds the global threshold directly and
    each rank emits its own winners. No candidates are exchanged and no merge
    runs; the only traffic is 1 KB of histogram per token and radix level,
    inside the chunk pipeline, where it overlaps the next chunk's scoring.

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
      hist_merge: find the global top-k in each chunk's SparseCore pass by
        summing radix histograms over the ranks; see above. Same result up to
        how ties at the k-th score are split.
      skip_empty_decode: forwarded to `streamindex_topk`; see there.
      skip_empty_decode_chunked: forwarded to `streamindex_topk`; see there.
      decode_pack: forwarded to `streamindex_topk`; see there. Same result.
      decode_ring: forwarded to `streamindex_topk`; see there. Same result.
      shared_meta: forwarded to `streamindex_topk`; see there. Same result.
      lane_split: each lane (the mesh axis beside `dcp_axis_name`, whose ranks
        hold replicas of the same shards) scores only its share of the tokens;
        an all-gather over the lanes restores the token axis. Needs
        `dcp_lane_ids` and the hist or all-to-all merge. Same result. The
        all-to-all merge's small-collective and bitmask variants are picked
        by the tokens each lane scores.
      lane_local: with `lane_split`, skip the lane all-gather: each rank
        returns only its lane's rows, `[padded_num_tokens / lanes, k]` local
        (TPU_DCP_MLA_TOKEN_SPLIT).
      chunk_gather: with `lane_split` and the hist merge, all-gather each
        top-k chunk's rows over the lanes instead of once at the end
        (TPU_DCP_INDEXER_LANE_SPLIT_CHUNK_GATHER).
      global_scheduling_group_id: XLA scheduling group of the cross-rank
        SparseCore merge (stage 2), which the layer's independent TensorCore
        work joins from outside this op (`TPU_IDX_TOPK_SCHED_GROUPS`). None =
        no group. Same result.
      dcp_rank_ids: optional i32[dcp_size] sharded over `dcp_axis_name`, entry
        r = r (`TPU_DCP_RANK_OPERAND`): each shard reads its own rank from its
        one element instead of an `all_to_all` of an iota. Same result.
      overlap_fn: optional TensorCore work, independent of the top-k, to run while the
        TensorCore would otherwise idle on the SparseCore calls.
        `overlap_fn(*overlap_args)` is pinned between the local top-k's input
        scores and the candidate exchange by `optimization_barrier`s -- the only
        window it can then land in is the local SparseCore call's. Only
        `overlap_args[0]` (the activation) goes through the first barrier; the
        rest (weights) are passed as they are, since a barrier on a parameter
        makes XLA copy it. `merge_overlap_fn(result, *merge_overlap_args)`, if
        given, is pinned the same way between the candidate exchange and the
        merge's consumers, i.e. under the merge call. The barriers only add
        ordering edges: the top-k and the work compute the same values as apart.
      overlap_args: tuple of arrays `overlap_fn` takes.
      merge_overlap_fn: see `overlap_fn`.
      merge_overlap_args: optional extra arrays passed into `merge_overlap_fn`
        through `shard_map` without passing through the local top-k barrier.
      overlap_in_specs: optional `PartitionSpec`s for `overlap_args` (defaults
        to replicated).
      merge_overlap_in_specs: optional `PartitionSpec`s for `merge_overlap_args`
        (defaults to replicated).
      overlap_out_specs: optional `PartitionSpec` pytree for the second output
        returned alongside `local_topk` (defaults to replicated).
      overlap_pin_max_tokens: pin only buckets of at most this many tokens
        (the decode buckets, whose TensorCore idles on the SparseCore calls);
        larger ones run the work unpinned. None pins every bucket.
      flat_merge: all-gather merge only, `padded_num_tokens <= 32`: gather the
        scores flat (`[T * k] -> [dcp_size * T * k]`, rank-major) and merge
        them in place (`sparsecore_topk_dcp_merge(rank_major=True)`), with no
        32-row pad or 2-D relayout around the merge. None reads
        `TPU_SC_TOPK_DCP_MERGE_FLAT`. Same result.
      small_all_gather: with `flat_merge` and `padded_num_tokens <=
        SMALL_AG_MAX_TOKENS` only: run the flat candidate all-gather as one
        Pallas remote-DMA kernel (`small_collectives.all_gather`) instead of
        XLA's all-gather. Under
        a mesh with a lane axis of size > 1 the torch bridge must pass
        `dcp_lane_ids`. None reads `TPU_DCP_INDEXER_SMALL_AG`. Same
        bytes, so the same result.
      a2a_small_coll: with `a2a_merge` on eligible buckets
        (`supports_indexer_score_all_to_all`), run both the score `all_to_all`
        and the slot `all_gather` as Pallas remote-DMA small collectives over
        flat 1-D HBM buffers instead of XLA collectives. Same bytes, same
        result.
      dcp_lane_ids: optional i32[dcp_size] sharded over `dcp_axis_name`,
        each shard holding its index on the mesh's other (lane) axis
        (`dcp_lane_operand`): the small collectives' peer addresses under the
        torch bridge, where `lax.axis_index` is refused.

    Returns:
      With `overlap_fn`, a pair `(local_topk, overlap_out)`. Otherwise:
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
    # Only the all-to-all merge splits the token axis over the DCP ranks; the
    # all-gather merge gathers the candidate axis and takes any token count, so
    # a decode bucket smaller than dcp_size (TPU_TOKEN_BUCKET_EXTRA=8 at DCP16)
    # stays legal on it.
    if a2a_merge and hist_merge:
        raise ValueError("a2a_merge and hist_merge are exclusive.")
    if a2a_merge and q.shape[0] % dcp_size != 0:
        raise ValueError(
            f"padded_num_tokens={q.shape[0]} must be divisible by dcp_size={dcp_size}."
        )

    if overlap_fn is None and merge_overlap_fn is not None:
        raise ValueError("merge_overlap_fn needs overlap_fn")
    if merge_overlap_args and merge_overlap_fn is None:
        raise ValueError("merge_overlap_args needs merge_overlap_fn")
    from vllm_torchtpu import envs as _envs

    lane_axes = tuple(a for a in mesh.axis_names if a != dcp_axis_name)
    num_lanes = math.prod(mesh.shape[a] for a in lane_axes)
    lane_split = bool(lane_split) and num_lanes > 1
    # The tokens each rank scores and merges: under the lane split, its lane's.
    scored_tokens = q.shape[0] // num_lanes if lane_split else q.shape[0]
    if flat_merge is None:
        flat_merge = _envs.TPU_SC_TOPK_DCP_MERGE_FLAT
    flat_merge = (
        bool(flat_merge) and not a2a_merge and rank_major_merge_fits(q.shape[0])
    )
    if small_all_gather is None:
        small_all_gather = _envs.TPU_DCP_INDEXER_SMALL_AG
    small_all_gather = (
        bool(small_all_gather) and flat_merge and q.shape[0] <= SMALL_AG_MAX_TOKENS
    )
    a2a_small_coll = (
        bool(a2a_small_coll)
        and a2a_merge
        and small_indexer_a2a.supports_indexer_score_all_to_all(
            scored_tokens,
            dcp_size,
            k,
        )
    )
    bitmask_a2a = (
        a2a_merge
        and not hist_merge
        and _envs.TPU_DCP_INDEXER_BITMASK_A2A
        and bitmask_a2a_fits(scored_tokens // dcp_size, dcp_size, k)
    )
    small_ag_hbm = _envs.TPU_SMALL_COLL_HBM_OPERAND
    small_ag_mode = (
        "pairs"
        if (
            _envs.TPU_SMALL_ALL_GATHER_CHIP_PAIRS
            and dcp_size >= 4
            and dcp_size % 2 == 0
        )
        else "oneshot"
    )
    if (small_all_gather or a2a_small_coll) and len(lane_axes) > 1:
        raise ValueError(
            f"small collectives take at most one axis beside {dcp_axis_name!r},"
            f" got mesh axes {mesh.axis_names}"
        )
    if lane_split:
        if len(lane_axes) != 1 or dcp_lane_ids is None:
            raise ValueError("lane_split needs one lane axis and dcp_lane_ids.")
        if not (hist_merge or a2a_merge) or small_all_gather:
            raise ValueError("lane_split needs the hist or all-to-all merge.")
        if q.shape[0] % (num_lanes * dcp_size) != 0:
            raise ValueError(
                f"padded_num_tokens={q.shape[0]} must be divisible by"
                f" lanes * dcp_size={num_lanes * dcp_size}."
            )
    pin = (
        overlap_fn is not None
        and (overlap_pin_max_tokens is None or q.shape[0] <= overlap_pin_max_tokens)
        and (
            chunk_tokens is None
            or q.shape[0] % chunk_tokens != 0
            or q.shape[0] == chunk_tokens
        )
    )
    if lane_split and pin:
        raise ValueError("lane_split cannot pin the overlap work to the local top-k.")
    if lane_local and not lane_split:
        raise ValueError("lane_local needs lane_split over more than one lane.")
    # The hist merge's chunks already hold this rank's share of the top-k.
    chunk_gather = chunk_gather and lane_split and hist_merge and not lane_local
    ov_leaves = tuple(overlap_args) if overlap_fn is not None else ()
    mov_leaves = tuple(merge_overlap_args) if merge_overlap_fn is not None else ()

    def _local(
        q,
        indexer_weights,
        cache_kv,
        seq_lens,
        page_indices,
        cu_q_lens,
        distribution,
        *extra,
    ):
        # Trailing operands: this shard's rank (TPU_DCP_RANK_OPERAND), lane,
        # overlap_fn's arguments, then merge_overlap_fn's extra arguments.
        n_rank = 0 if dcp_rank_ids is None else 1
        n_lane = 0 if dcp_lane_ids is None else 1
        n_ov = len(ov_leaves)
        rank_ids = extra[:n_rank]
        lane_ids = extra[n_rank : n_rank + n_lane]
        ov_args = extra[n_rank + n_lane : n_rank + n_lane + n_ov]
        mov_args = extra[n_rank + n_lane + n_ov :]
        if rank_ids:
            dcp_rank = rank_ids[0][0]
        else:
            dcp_rank = cp_rank_as_data(dcp_axis_name, dcp_size)
        lane_axis = lane_axes[0] if lane_axes else None
        lane = None
        if lane_axis is not None:
            if lane_ids:
                lane = lane_ids[0]
            elif mesh.shape[lane_axis] == 1:
                lane = jnp.zeros((1,), jnp.int32)
        if lane_ids:
            # Keep the lane operand live on every bucket: the torch op passes
            # it on all of them, and JAX prunes an unused argument from the
            # exported call (which then takes one operand fewer than the op
            # hands it). Adds zero.
            dcp_rank = dcp_rank + jnp.int32(0) * lane_ids[0][0]
        if lane_split:
            # This lane's share of the tokens; the KV shard is the same on every lane.
            assert lane is not None
            size = q.shape[0] // num_lanes
            start = lane[0] * size
            q = lax.dynamic_slice_in_dim(q, start, size, 0)
            indexer_weights = lax.dynamic_slice_in_dim(indexer_weights, start, size, 0)
            seq_lens, cu_q_lens = metadata.lane_slice_q_metadata(
                seq_lens, cu_q_lens, start, size
            )
        local_page_indices = jnp.mod(page_indices, jnp.int32(cache_kv.shape[0]))

        local = streamindex_topk(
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
            return_scores=not hist_merge,
            skip_empty_decode=skip_empty_decode,
            skip_empty_decode_chunked=skip_empty_decode_chunked,
            final_sc_tie=tuple(ov_args[:1]) if pin else (),
            decode_pack=decode_pack,
            decode_ring=decode_ring,
            shared_meta=shared_meta,
            dcp_axis_name=dcp_axis_name if hist_merge else None,
            lane_gather_axis=lane_axis if chunk_gather else None,
        )
        scores = None
        if pin:
            if hist_merge:
                idxs, tied = local
            else:
                idxs, scores, tied = local
            ov_in = (*tied, *ov_args[1:])
        else:
            if hist_merge:
                idxs = local
            else:
                idxs, scores = local
            ov_in = tuple(ov_args)
        if (flat_merge or a2a_small_coll or bitmask_a2a) and scores is not None:
            # Flat from here on, so the overlap barrier below holds the local
            # kernel's own [T * k] output rather than a 2-D relayout of it.
            scores = scores.reshape(-1)

        merge_pinned_a2a = a2a_merge and pin and merge_overlap_fn is not None
        ov = None
        merged_early = False
        if overlap_fn is not None:
            ov = overlap_fn(*ov_in)
            if pin and not hist_merge:
                # For large decode buckets (T >= 64, e.g. c48/c54), local
                # SparseCore top-k exceeds q_b_proj alone: run absorb_q
                # (merge_overlap_fn) under local top-k too so the TensorCore
                # stays busy instead of stalling on SC and overhanging Stage 4.
                if bitmask_a2a and merge_pinned_a2a and q.shape[0] >= 64:
                    ov = (
                        merge_overlap_fn(ov, *mov_args)
                        if mov_args
                        else merge_overlap_fn(ov)
                    )
                    merged_early = True
                # The candidate exchange, and so the merge, waits for the work.
                scores, ov = lax.optimization_barrier((scores, ov))

        def _ret(topk, merge_pinned=False):
            if lane_split and not chunk_gather and not lane_local:
                topk = lax.all_gather(topk, lane_axis, axis=0, tiled=True)
            if overlap_fn is None:
                return topk
            if merge_overlap_fn is None or merged_early:
                return topk, ov
            out = merge_overlap_fn(ov, *mov_args) if mov_args else merge_overlap_fn(ov)
            if merge_pinned:
                topk, out = lax.optimization_barrier((topk, out))
            return topk, out

        if hist_merge:
            # The chunks' top-k already is this rank's share of the global one.
            return _ret(idxs)

        if a2a_merge:
            # Not hist_merge (returned above), so the local top-k returned scores.
            assert scores is not None
            tokens_per_core = q.shape[0] // dcp_size
            rank_1d = jnp.reshape(dcp_rank, (1,))
            merge_pinned = pin and merge_overlap_fn is not None
            if bitmask_a2a:
                mask_words = k // 32
                slot_words = align_to(tokens_per_core * mask_words, 1024)
                # Stage 1. Rank-major flat all-to-all (zero VMEM/HBM transpose).
                if a2a_small_coll:
                    scores_1d = small_indexer_a2a.small_indexer_score_all_to_all(
                        scores,
                        num_cores=dcp_size,
                        tokens_per_core=tokens_per_core,
                        k=k,
                        axis=dcp_axis_name,
                        rank=rank_1d,
                        lane_axis=lane_axis,
                        lane=lane,
                        hbm_operand=small_ag_hbm,
                        rank_major_out=True,
                    )
                else:
                    scores_1d = lax.all_to_all(
                        scores,
                        dcp_axis_name,
                        split_axis=0,
                        concat_axis=0,
                        tiled=True,
                    )
                if merge_pinned and not merged_early:
                    _, ov = lax.optimization_barrier((scores_1d[:128], ov))
                # Stage 2. Exact global top-k emitting 2048-bit lane-packed
                # winner bitmasks per rank directly to HBM. On the TensorCore
                # only when no work is to be overlapped with this stage.
                if (
                    _envs.TPU_DCP_INDEXER_BITMASK_TC
                    and not (merge_pinned and not merged_early)
                    and dcp_tc_bitmask.tc_bitmask_fits(
                        tokens_per_core, dcp_size, k, slot_words
                    )
                ):
                    masks_1d = dcp_tc_bitmask.tc_topk_dcp_bitmask(
                        scores_1d,
                        k,
                        num_rows=tokens_per_core,
                        dcp_size=dcp_size,
                        slot_words=slot_words,
                    )
                else:
                    masks_1d = sparsecore_topk_dcp_bitmask(
                        scores_1d,
                        k,
                        num_rows=tokens_per_core,
                        dcp_size=dcp_size,
                        slot_words=slot_words,
                        scheduling_group_id=global_scheduling_group_id,
                    )
                # For smaller decode buckets (T < 64, e.g. c16/c32), overlap
                # absorb_q with Stage 2 SC top-k instead of hanging after Stage 3.
                if merge_pinned and not merged_early:
                    ov = (
                        merge_overlap_fn(ov, *mov_args)
                        if mov_args
                        else merge_overlap_fn(ov)
                    )
                    merged_early = True
                    masks_1d, ov = lax.optimization_barrier((masks_1d, ov))
                # Stage 3. Exchange 32x-smaller bitmasks via all-to-all.
                if a2a_small_coll:
                    recv_masks = small_indexer_a2a.small_indexer_score_all_to_all(
                        masks_1d,
                        num_cores=dcp_size,
                        tokens_per_core=1,
                        k=slot_words,
                        axis=dcp_axis_name,
                        rank=rank_1d,
                        lane_axis=lane_axis,
                        lane=lane,
                        collective_id=small_indexer_a2a.MASK_COLLECTIVE_ID,
                        hbm_operand=small_ag_hbm,
                        rank_major_out=True,
                    )
                else:
                    recv_masks = lax.all_to_all(
                        masks_1d,
                        dcp_axis_name,
                        split_axis=0,
                        concat_axis=0,
                        tiled=True,
                    )
                # Stage 4. Sequential bitmask compaction (no random gather).
                return _ret(
                    dcp_sc_compact.pack_owned_winners_bitmask(
                        recv_masks,
                        idxs,
                        dcp_size=dcp_size,
                        tokens_per_core=tokens_per_core,
                        slot_words=slot_words,
                    ),
                    merge_pinned=False,
                )
            # Stage 1. Rank `j` collects every rank's scores for token block
            # `j`: [T, k] -> [T / dcp, dcp * k], rank-major like the gather.
            if a2a_small_coll:
                scores_1d = small_indexer_a2a.small_indexer_score_all_to_all(
                    scores,
                    num_cores=dcp_size,
                    tokens_per_core=tokens_per_core,
                    k=k,
                    axis=dcp_axis_name,
                    rank=rank_1d,
                    lane_axis=lane_axis,
                    lane=lane,
                    hbm_operand=small_ag_hbm,
                )
                if merge_pinned and not merged_early:
                    _, ov = lax.optimization_barrier((scores_1d[:128], ov))
                scores = scores_1d.reshape(tokens_per_core, dcp_size * k)
            else:
                scores = lax.all_to_all(
                    scores, dcp_axis_name, split_axis=0, concat_axis=1, tiled=True
                )
                if merge_pinned and not merged_early:
                    _, ov = lax.optimization_barrier((scores[:1, :128], ov))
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
            if a2a_small_coll:
                slots_1d = small_collectives_all_gather.small_all_gather(
                    slots.reshape(-1),
                    num_cores=dcp_size,
                    axis=dcp_axis_name,
                    rank=rank_1d,
                    lane_axis=lane_axis,
                    lane=lane,
                    hbm_operand=small_ag_hbm,
                    mode=small_ag_mode,
                )
                slots = slots_1d.reshape(q.shape[0], k)
            else:
                slots = lax.all_gather(slots, dcp_axis_name, axis=0, tiled=True)
            return _ret(
                dcp_sc_compact.pack_owned_winners(slots, idxs, dcp_rank),
                merge_pinned,
            )

        # Stage 1. All-gather the scores; the indices stay home. Flat, the
        # gather is rank-major over whole [T * k] lists, which the merge reads
        # in place.
        if small_all_gather:
            scores = small_collectives_all_gather.small_all_gather(
                scores,
                num_cores=dcp_size,
                axis=dcp_axis_name,
                rank=jnp.reshape(dcp_rank, (1,)),
                lane_axis=lane_axis,
                lane=lane,
                hbm_operand=small_ag_hbm,
                mode=small_ag_mode,
            )
        else:
            scores = lax.all_gather(
                scores,
                dcp_axis_name,
                axis=0 if flat_merge else 1,
                tiled=True,
            )

        merge_pinned = pin and merge_overlap_fn is not None
        if merge_pinned:
            # The merge stage's work starts once the candidates have landed
            # (a slice, so the merge's operand keeps its layout).
            head = scores[:128] if flat_merge else scores[:1, :128]
            _, ov = lax.optimization_barrier((head, ov))

        # Stage 2. Fused SparseCore global top-k threshold selection, owner
        # filtering, local index resolution, and prefix compaction.
        return _ret(
            sparsecore_topk_dcp_merge(
                scores,
                idxs,
                k,
                dcp_rank=dcp_rank,
                dcp_size=dcp_size,
                scheduling_group_id=global_scheduling_group_id,
                rank_major=flat_merge,
            ),
            merge_pinned,
        )

    replicated = P()
    eff_ov_in = (
        tuple(overlap_in_specs)
        if overlap_in_specs is not None
        else (replicated,) * len(ov_leaves)
    )
    eff_mov_in = (
        tuple(merge_overlap_in_specs)
        if merge_overlap_in_specs is not None
        else (replicated,) * len(mov_leaves)
    )
    eff_ov_out = replicated if overlap_out_specs is None else overlap_out_specs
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
            *((P(dcp_axis_name),) if dcp_rank_ids is not None else ()),  # rank ids
            *((P(dcp_axis_name),) if dcp_lane_ids is not None else ()),  # lane ids
            *eff_ov_in,  # overlap_args
            *eff_mov_in,  # merge_overlap_args
        ),
        out_specs=(
            P(dcp_axis_name) if overlap_fn is None else (P(dcp_axis_name), eff_ov_out)
        ),
        check_vma=False,
    )(
        q,
        indexer_weights,
        cache_kv,
        seq_lens,
        page_indices,
        cu_q_lens,
        distribution,
        *((dcp_rank_ids,) if dcp_rank_ids is not None else ()),
        *((dcp_lane_ids,) if dcp_lane_ids is not None else ()),
        *ov_leaves,
        *mov_leaves,
    )
