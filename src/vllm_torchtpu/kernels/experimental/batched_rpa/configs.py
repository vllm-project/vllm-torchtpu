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
import enum
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.batched_rpa import utils


@dataclasses.dataclass(frozen=True)
class BlockSizes:
    """Tuning parameters for the RPA kernel.

    Attributes:
        bq_sz: Query block size.
        bq_c_sz: Query chunk block size for prefill.
        bkv_sz: Key/Value block size.
        batch_size: Batch size.
    """

    bq_sz: int
    bq_c_sz: int
    bkv_sz: int
    batch_size: int


@dataclasses.dataclass(frozen=True)
class ModelConfigs:
    """Model config that will always stay constant.

    Attributes:
        num_q_heads: Number of query attention heads.
        num_kv_heads: Number of key/value attention heads.
        head_dim: Dimensionality of each attention head.
        mask_value: Attention mask value for masked positions.
        sm_scale: Softmax scaling factor.
        soft_cap: Soft-capping threshold for attention logits.
        sliding_window: Size of the sliding attention window.
        causal: If False, every query attends to all of its sequence's KV
            positions, including later ones in the same step (e.g. DFlash
            draft blocks). With a sliding window, a query at position q sees
            keys with |q - k| < sliding_window within [0, kv_len).
    """

    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    mask_value: float
    sm_scale: float = 1.0
    soft_cap: float | None = None
    sliding_window: int | None = None
    causal: bool = True

    @property
    def num_q_heads_per_kv_head(self) -> int:
        return self.num_q_heads // self.num_kv_heads


class AttentionScope(enum.StrEnum):
    """Which KV positions to attend to.

    FULL:            attend all positions (default).
    CACHE_ONLY:      attend only cached tokens, skip new tokens.
    NEW_TOKENS_ONLY: attend only new tokens, skip cached tokens.
    """

    FULL = enum.auto()
    CACHE_ONLY = enum.auto()
    NEW_TOKENS_ONLY = enum.auto()


class KVLayout(enum.StrEnum):
    """Represents the different layouts for KV cache.

    - HEAD_ALONG_SUBLANE: Number of heads on sublane, head_dim on lane.
    - SEQ_ALONG_LANE: Sequence is packed along the lane, head_dim on sublane.
    """

    HEAD_ALONG_SUBLANE = enum.auto()
    SEQ_ALONG_LANE = enum.auto()

    @property
    def symbol(self) -> str:
        match self:
            case KVLayout.HEAD_ALONG_SUBLANE:
                return "snh"
            case KVLayout.SEQ_ALONG_LANE:
                return "nhs"


class RpaCase(enum.StrEnum):
    """Represents the different cases for Ragged Paged Attention.

    - DECODE: Sequences are in decode-only mode (q_len = 1).
    - PREFILL: Sequences are in prefill-only mode (q_len > 1, static). Note that
        Batched RPA folds PREFILL into MIXED, but the enum value is kept because
        distribution still has three entries and RPA v3 / MLA use it.
    - MIXED: Sequences can be a mix of prefill and decode (q_len > 1, dynamic).
    """

    DECODE = enum.auto()
    PREFILL = enum.auto()
    MIXED = enum.auto()

    @property
    def symbol(self) -> str:
        match self:
            case RpaCase.DECODE:
                return "d"
            case RpaCase.PREFILL:
                return "p"
            case RpaCase.MIXED:
                return "m"

    def get_range(
        self, distribution: jax.Array
    ) -> tuple[jax.typing.ArrayLike, jax.typing.ArrayLike]:
        assert distribution.shape == (3,)
        match self:
            case RpaCase.DECODE:
                return 0, distribution[0]
            case RpaCase.PREFILL:
                return distribution[0], distribution[1]
            case RpaCase.MIXED:
                return distribution[1], distribution[2]


# Inputs need three slots. The fetch for a tile is issued throughout the
# preceding tile rather than all at once at its start, so it cannot be waited
# on right away -- it needs one extra tile in flight for the DMA to land.
NUM_INPUT_SLOTS = 3

# Outputs only need two. The writeback issued at step N is waited at the top of
# step N + 2, which is exactly when slot N % 2 comes back around, so the DMA
# still gets all of step N + 1 to land.
NUM_OUTPUT_SLOTS = 2


@dataclasses.dataclass(frozen=True)
class ServingConfigs:
    """Serving config that can change depending on use cases."""

    num_seqs: int
    page_size: int
    total_q_tokens: int
    num_page_indices: int
    dtype_q: jnp.dtype
    dtype_kv: jnp.dtype
    dtype_out: jnp.dtype
    per_token_scale: bool | None = None
    per_token_scale_dtype: jnp.dtype | None = None
    scale_q: int | None = None
    scale_k: int | None = None
    scale_v: int | None = None
    kv_layout: KVLayout = KVLayout.HEAD_ALONG_SUBLANE
    smem_fraction_limit_for_schedule_generation: float = 0.33
    max_schedule_size_multiplier: int = 16
    page_indices_window_size: int = 2048
    decode_query_size: int = 1
    cp_group_size: int | None = None
    attention_scope: AttentionScope = AttentionScope.FULL
    return_lse: bool = False
    compact_lse: bool = False
    skip_kv_update: bool = False
    mask_invalid_v: bool | None = None
    fp8_mode: str = "off"
    cache_run_ratio: int = 1
    skip_interior_masks: bool = False
    defer_v_load: bool = False
    trim_sched_flush: bool = False
    dcp_new_partition_bkv: int | None = None
    mixed_cache_skip_masks: bool = False
    mixed_cache_carry_only: bool = False
    mixed_cache_qc64: bool = False
    direct_fp8_q_qc64: bool = True
    q_resident_enabled: bool = False
    half_width_decode: bool = False

    def __post_init__(self):
        if self.cache_run_ratio < 1:
            raise ValueError(
                f"cache_run_ratio must be >= 1, got {self.cache_run_ratio}"
            )
        if self.mask_invalid_v is None:
            object.__setattr__(
                self,
                "mask_invalid_v",
                self.kv_layout == KVLayout.SEQ_ALONG_LANE,
            )
        if self.fp8_mode.lower() not in ("off", "prefill", "all"):
            raise ValueError(
                f"Unsupported batched_rpa fp8_mode={self.fp8_mode!r}; "
                "expected 'off', 'prefill', or 'all'"
            )

    def use_fp8_compute(self, is_decode: bool) -> bool:
        """True when FP8xFP8 QK and PV compute is active for this phase."""
        kv_is_fp8 = (
            jnp.issubdtype(self.dtype_kv, jnp.floating)
            and jnp.dtype(self.dtype_kv).itemsize == 1
        )
        if not kv_is_fp8 or self.per_token_scale:
            return False
        mode = self.fp8_mode.lower()
        return mode == "all" or (mode == "prefill" and not is_decode)

    @property
    def max_decode_bkv_p_new(self) -> int:
        return 1 + pl.cdiv(self.decode_query_size - 1, self.page_size)

    @property
    def pages_per_seq(self) -> int:
        return self.num_page_indices // self.num_seqs

    @property
    def page_size_log2(self) -> int:
        return (self.page_size - 1).bit_length()

    @property
    def page_size_mask(self) -> int:
        return self.page_size - 1

    @property
    def packing_q(self) -> int:
        return utils.get_dtype_packing(self.dtype_q)

    @property
    def packing_out(self) -> int:
        return utils.get_dtype_packing(self.dtype_out)

    @property
    def packing_kv(self) -> int:
        return utils.get_dtype_packing(self.dtype_kv)

    @property
    def scale_channels(self) -> int:
        if self.per_token_scale:
            assert self.per_token_scale_dtype is not None
            scale_bits = jax.dtypes.itemsize_bits(self.per_token_scale_dtype)
            kv_bits = jax.dtypes.itemsize_bits(self.dtype_kv)
            return max(1, scale_bits // kv_bits)
        return 0


def get_lse_compact_shape(
    total_q_tokens: int,
    num_kv_heads: int,
    aligned_num_q_heads_per_kv_head: int,
    num_lanes: int,
) -> tuple[int, int, int]:
    """Return the compact 3D LSE buffer shape `(max_blks, kv_h * aq, num_lanes)`."""
    max_blks = pl.cdiv(total_q_tokens, num_lanes)
    return (
        max_blks,
        num_kv_heads * aligned_num_q_heads_per_kv_head,
        num_lanes,
    )


@dataclasses.dataclass(frozen=True, eq=True)
class RpaConfigs:
    block: BlockSizes
    model: ModelConfigs
    serve: ServingConfigs
    mode: RpaCase
    vmem_limit_bytes: int

    # Expose block sizes for ease of use.

    @property
    def bq_sz(self) -> int:
        return self.block.bq_sz

    @property
    def bq_c_sz(self) -> int:
        return self.block.bq_c_sz

    @property
    def bkv_sz(self) -> int:
        return self.block.bkv_sz

    @property
    def batch_size(self) -> int:
        return self.block.batch_size

    @property
    def use_fp8_compute(self) -> bool:
        return self.serve.use_fp8_compute(self.mode == RpaCase.DECODE)

    @property
    def use_log2_fp8_softmax(self) -> bool:
        """Fold 256x FP8 P scaling into exp2 softmax when no soft_cap is set."""
        return self.use_fp8_compute and self.model.soft_cap is None

    def seq_range(
        self, distribution: jax.Array | jax.Ref
    ) -> tuple[jax.typing.ArrayLike, jax.typing.ArrayLike]:
        """Sequences this kernel call schedules.

        Batched RPA has no specialised prefill-only path, so MIXED also covers the
        prefill-only segment [distribution[0], distribution[1]).
        """
        if self.mode == RpaCase.DECODE:
            return 0, distribution[0]
        if self.mode == RpaCase.MIXED:
            return distribution[0], distribution[2]
        raise ValueError(f"Batched RPA does not dispatch {self.mode}; use MIXED.")

    # Define derived values.

    @property
    def max_steps_ub(self) -> int:
        """Get maximum upper bound of kernel steps based on SMEM limit."""

        fixed_bytes = 0
        fixed_bytes += self.serve.num_seqs  # kv_lens
        fixed_bytes += self.serve.num_seqs + 1  # cu_q_lens
        fixed_bytes += 2 * self.page_window_slot_len  # page_indices windows
        fixed_bytes += 3  # distribution
        fixed_bytes += self.block.batch_size  # lane_lengths
        fixed_bytes += 1  # actual_steps

        word_size_bytes = 4
        fixed_bytes *= word_size_bytes

        smem_limit_bytes = (
            pltpu.get_tpu_info().smem_capacity_bytes - 32 * 1024
        ) * self.serve.smem_fraction_limit_for_schedule_generation
        available_bytes = smem_limit_bytes - fixed_bytes

        # Per step per batch item:
        # s_idx, q_idx, k_idx, is_last_k, do_writeback: 5 * 4 = 20
        # dma_q: 2 * 4 = 8
        # dma_kv_cache: bkv_p_cache * 3 * 4 = 12 * bkv_p_cache
        # dma_kv_new: bkv_p_new * self.dma_kv_new_size * 4
        bytes_per_step = (
            28 + 12 * self.bkv_p_cache + 4 * self.dma_kv_new_size * self.bkv_p_new
        )
        bytes_per_step *= self.block.batch_size
        # Add 20 bytes for the 5 total_wait fields (total_wait_kv_in,
        # total_wait_kv_out, total_wait_q_in, total_wait_o_out, total_wait_lse_out)
        # which are 1D arrays (not multiplied by batch_size).
        bytes_per_step += 20

        max_steps_ub = available_bytes // bytes_per_step

        num_lanes = pltpu.get_tpu_info().num_lanes
        max_steps_ub = max(1, max_steps_ub // num_lanes) * num_lanes
        return int(max_steps_ub)

    @property
    def page_window_seqs(self) -> int:
        """Sequences per page_indices DMA window: a power of two dividing num_seqs."""
        max_rows = max(
            1, self.serve.page_indices_window_size // self.serve.pages_per_seq
        )
        rows = 1 << (max_rows.bit_length() - 1)
        return math.gcd(rows, self.serve.num_seqs)

    @property
    def page_window_entries(self) -> int:
        return self.page_window_seqs * self.serve.pages_per_seq

    @property
    def page_window_slot_len(self) -> int:
        """SMEM entries per window slot: lane-aligned, plus a lane group of slack
        when the window itself is not."""
        num_lanes = pltpu.get_tpu_info().num_lanes
        entries = self.page_window_entries
        return utils.align_to(entries, num_lanes) + (
            num_lanes if entries % num_lanes else 0
        )

    @property
    def bkv_p(self) -> int:
        return pl.cdiv(self.block.bkv_sz, self.serve.page_size)

    @property
    def reads_new_kv(self) -> bool:
        """Whether steps fetch and write back new tokens. A CACHE_ONLY call has
        none: the wrapper passes zero new tokens per sequence."""
        return self.serve.attention_scope != AttentionScope.CACHE_ONLY

    @property
    def stitches_new_kv(self) -> bool:
        """Whether SEQ_ALONG_LANE steps stitch new tokens into the KV window.
        Without new tokens the stitch only zero-fills lanes past the cache,
        which the V mask (mask_invalid_v) already zeroes."""
        return self.reads_new_kv or not self.serve.mask_invalid_v

    @property
    def zeroes_kv_window(self) -> bool:
        """Whether the kernel zeroes its KV window at entry, so window entries
        a step did not fetch hold no NaN. A CACHE_ONLY call writes nothing
        back, and with mask_invalid_v every such entry is selected out."""
        return self.stitches_new_kv

    @property
    def cache_run_coalesced(self) -> bool:
        """True when DECODE/CACHE_ONLY DCP coalesces intra-manager-block runs."""
        return (
            self.serve.cache_run_ratio > 1
            and self.mode == RpaCase.DECODE
            and self.serve.attention_scope == AttentionScope.CACHE_ONLY
            and self.serve.cp_group_size is not None
            and self.block.bkv_sz % self.serve.page_size == 0
        )

    @property
    def bkv_p_cache(self) -> int:
        if self.mode == RpaCase.PREFILL:
            return 0
        if self.cache_run_coalesced:
            r = self.serve.cache_run_ratio
            return pl.cdiv(self.bkv_p + r - 1, r)
        return self.bkv_p

    @property
    def bkv_p_new(self) -> int:
        if self.mode == RpaCase.DECODE or self.block.bq_sz == 1:
            return min(self.serve.max_decode_bkv_p_new, self.bkv_p)
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return self.bkv_p + 1
        return self.bkv_p

    @property
    def bkv_stride(self) -> int:
        bkv_stride = pl.cdiv(self.model.num_kv_heads * 2, self.serve.packing_kv)

        if utils.has_bank_conflicts(bkv_stride):
            bkv_stride += 1
        return bkv_stride

    @property
    def aligned_q_head_dim(self) -> int:
        num_lanes = pltpu.get_tpu_info().num_lanes
        return utils.align_to(self.model.head_dim, num_lanes)

    # Actual head dimension used for compute, does not include scale factors.
    @property
    def compute_kv_head_dim(self) -> int:
        num_lanes = pltpu.get_tpu_info().num_lanes
        num_sublanes = pltpu.get_tpu_info().num_sublanes
        kv_packing = utils.get_dtype_packing(self.serve.dtype_kv)
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return utils.align_to(self.model.head_dim, num_sublanes * kv_packing)
        return utils.align_to(self.model.head_dim, num_lanes)

    # Head dimension used for storing kv in VMEM, includes scale factors if
    # per_token_scale is enabled.
    @property
    def aligned_kv_head_dim(self) -> int:
        num_lanes = pltpu.get_tpu_info().num_lanes
        num_sublanes = pltpu.get_tpu_info().num_sublanes
        kv_packing = utils.get_dtype_packing(self.serve.dtype_kv)

        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            total_head_dim = self.model.head_dim
            if self.serve.dtype_kv == jnp.uint8:
                total_head_dim = total_head_dim // 2
            # If per-token scale is enabled, we need to add num_scale_channels to the
            # head dimension to account for the scale factor. Note that if per-token
            # scale is not enabled, self.serve.scale_channels is 0.
            total_head_dim += self.serve.scale_channels

            return utils.align_to(total_head_dim, num_sublanes * kv_packing)

        return utils.align_to(self.model.head_dim, num_lanes)

    @property
    def aligned_num_kv_heads_x2(self) -> int:
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return self.model.num_kv_heads * 2
        packing_kv = self.serve.packing_kv
        return utils.align_to(self.model.num_kv_heads * 2, packing_kv)

    @property
    def aligned_num_q_heads_per_kv_head(self) -> int:
        packing_q = self.serve.packing_q
        return utils.align_to(self.model.num_q_heads_per_kv_head, packing_q)

    @property
    def aligned_num_q_heads_per_kv_head_out(self) -> int:
        packing_out = self.serve.packing_out
        return utils.align_to(self.model.num_q_heads_per_kv_head, packing_out)

    @property
    def kv_hbm_stride(self) -> int:
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return self.model.num_kv_heads * 2
        kv_packing = utils.get_dtype_packing(self.serve.dtype_kv)
        return utils.align_to(self.model.num_kv_heads * 2, kv_packing) // kv_packing

    @property
    def fuse_accum(self) -> bool:
        return self.mode == RpaCase.DECODE

    @property
    def kv_bytes_per_token(self) -> int:
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            num_elements = self.model.num_kv_heads * 2 * self.aligned_kv_head_dim
        else:
            num_elements = self.aligned_num_kv_heads_x2 * self.aligned_kv_head_dim
        # Calculate byte size using bits to account for subbyte dtypes like fp4.
        kv_dtype_bytes = utils.get_dtype_bits(self.serve.dtype_kv)
        return int(num_elements * kv_dtype_bytes) >> 3  # 8 bits per byte

    @property
    def q_bytes_per_token(self) -> int:
        q_dtype_bytes = utils.get_dtype_bits(self.serve.dtype_q)
        return (
            int(
                self.model.num_kv_heads
                * self.aligned_num_q_heads_per_kv_head
                * self.aligned_q_head_dim
                * q_dtype_bytes
            )
            >> 3
        )

    @property
    def o_bytes_per_token(self) -> int:
        out_dtype_bytes = utils.get_dtype_bits(self.serve.dtype_out)
        return (
            int(
                self.model.num_kv_heads
                * self.aligned_num_q_heads_per_kv_head_out
                * self.aligned_q_head_dim
                * out_dtype_bytes
            )
            >> 3
        )

    @property
    def lse_bytes_per_token(self) -> int:
        num_lanes = pltpu.get_tpu_info().num_lanes
        return (
            self.model.num_kv_heads
            * self.aligned_num_q_heads_per_kv_head_out
            * num_lanes
            * jnp.dtype(self.serve.dtype_out).itemsize
        )

    @property
    def q_resident(self) -> bool:
        """Whether a decode call fetches the whole query into VMEM once at entry
        instead of each step's query blocks per step. Taken when opt-in
        enabled and the query takes at most twice the triple-buffered window."""
        if not self.serve.q_resident_enabled or self.mode != RpaCase.DECODE:
            return False
        q_shape = self.q_resident_shape
        window = NUM_INPUT_SLOTS * math.prod(self.q_vmem_shape)
        return 2 * window >= math.prod(q_shape)

    @property
    def q_resident_shape(self):
        """The whole query as `q_resident` keeps it: the prepared query's
        tokens plus a query block of zeroed rows, which a block starting near
        the end reads past the last token."""
        _, kv_heads, bq_sz, *minor = self.q_vmem_shape
        return (kv_heads, self.serve.total_q_tokens + bq_sz, *minor)

    @property
    def q_vmem_shape(self):
        q_per_kv_packing = self.aligned_num_q_heads_per_kv_head // self.serve.packing_q
        return (
            self.block.batch_size,
            self.model.num_kv_heads,
            self.block.bq_sz,
            q_per_kv_packing,
            self.serve.packing_q,
            self.aligned_q_head_dim,
        )

    @property
    def o_vmem_shape(self):
        q_per_kv_packing = (
            self.aligned_num_q_heads_per_kv_head_out // self.serve.packing_out
        )
        return (
            self.block.batch_size,
            self.model.num_kv_heads,
            self.block.bq_sz,
            q_per_kv_packing,
            self.serve.packing_out,
            self.aligned_q_head_dim,
        )

    @property
    def kv_token_align(self) -> int:
        """DMA token granularity: the 128-lane tile for SEQ_ALONG_LANE, else 1.

        SEQ_ALONG_LANE packs tokens along the lane dim, so every DMA token count
        must be a multiple of the 128-lane tile. HEAD_ALONG_SUBLANE puts tokens on
        the sublane dim, where single tokens are addressable.
        """
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return pltpu.get_tpu_info().num_lanes
        return 1

    @property
    def kv_vmem_lanes(self) -> int:
        """Lane-dim size of the KV VMEM buffer; SEQ_ALONG_LANE only."""
        # o = kv from cache, n = kv from new, - = pad. Each [] is a 128-lane cell:
        #
        #   want  [onnn][nnnn]
        #   got   [o---][---n][nnnn][nn--]
        #
        # because we fetch at 128-lane boundary, we need 2 extra padding slots
        return self.block.bkv_sz + 2 * self.kv_token_align

    @property
    def use_mixed_cache_skip_masks(self) -> bool:
        """Whether DCP MIXED CACHE_ONLY skips masks on full interior cache tiles."""
        return (
            self.serve.mixed_cache_skip_masks
            and self.mode == RpaCase.MIXED
            and self.serve.cp_group_size is not None
            and self.serve.cp_group_size > 1
            and self.serve.attention_scope == AttentionScope.CACHE_ONLY
            and self.model.causal
            and self.model.sliding_window is None
            and self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE
            and self.block.bq_sz > 1
            and not self.serve.skip_kv_update
            and not self.serve.per_token_scale
        )

    @property
    def use_mixed_cache_carry_only(self) -> bool:
        """Whether interior DCP MIXED CACHE_ONLY tiles run carry-only updates."""
        return self.serve.mixed_cache_carry_only and self.use_mixed_cache_skip_masks

    def should_use_mixed_cache_qc64(
        self, *, prefill_block_sizes_explicit: bool
    ) -> bool:
        """Whether to override `bq_c_sz` 128 -> 64 on eligible MIXED FP8 tiles."""
        block_key = (
            self.block.batch_size,
            self.block.bq_sz,
            self.block.bkv_sz,
            self.block.bq_c_sz,
        )
        matched_block = block_key == (2, 512, 512, 128) or (
            self.serve.direct_fp8_q_qc64
            and jnp.dtype(self.serve.dtype_q) == jnp.float8_e4m3fn
            and block_key == (2, 768, 768, 48)
        )
        return (
            self.serve.mixed_cache_qc64
            and not prefill_block_sizes_explicit
            and self.use_mixed_cache_skip_masks
            and self.use_log2_fp8_softmax
            and matched_block
            and (
                self.model.num_q_heads,
                self.model.num_kv_heads,
                self.model.head_dim,
            )
            == (16, 1, 256)
            and jnp.dtype(self.serve.dtype_q) in (jnp.bfloat16, jnp.float8_e4m3fn)
            and jnp.dtype(self.serve.dtype_out) == jnp.bfloat16
            and jnp.dtype(self.serve.dtype_kv) == jnp.float8_e4m3fn
        )

    @property
    def use_dcp_new_partition_window(self) -> bool:
        """Whether DCP NEW_TOKENS_ONLY DECODE keeps a legacy logical partition
        and stores each 512-token page-aligned window origin in ``k_idx``."""
        return (
            self.serve.dcp_new_partition_bkv == 4096
            and self.mode == RpaCase.DECODE
            and self.serve.cp_group_size is not None
            and self.serve.attention_scope == AttentionScope.NEW_TOKENS_ONLY
            and self.model.causal
            and self.model.sliding_window is None
            and not self.serve.skip_kv_update
            and self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE
            and self.serve.page_size in (128, 256)
            and self.serve.decode_query_size <= 8
            and self.bkv_sz == 512
        )

    @property
    def logical_bkv_sz(self) -> int:
        """Logical KV partition width used for schedule tile indexing."""
        if self.use_dcp_new_partition_window:
            assert self.serve.dcp_new_partition_bkv is not None
            return self.serve.dcp_new_partition_bkv
        return self.bkv_sz

    def dcp_new_window_origin(
        self, legacy_k_idx: jax.Array | int, kv_cache_len: jax.Array | int
    ) -> jax.Array:
        """Token origin ``O`` of the 512-token window inside legacy tile ``j``."""
        p_bkv = self.serve.dcp_new_partition_bkv
        assert p_bkv is not None
        legacy_start = legacy_k_idx * p_bkv
        first_new = jnp.maximum(kv_cache_len, legacy_start)
        page_log2 = self.serve.page_size_log2
        anchor = (first_new >> page_log2) << page_log2
        return jnp.clip(anchor, legacy_start, legacy_start + p_bkv - self.bkv_sz)

    @property
    def kv_vmem_shape(self):
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            if self.cache_run_coalesced:
                return (
                    self.block.batch_size,
                    self.bkv_p,
                    self.model.num_kv_heads * 2,
                    self.aligned_kv_head_dim // self.serve.packing_kv,
                    self.serve.packing_kv,
                    self.serve.page_size,
                )
            return (
                self.block.batch_size,
                self.model.num_kv_heads * 2,
                self.aligned_kv_head_dim // self.serve.packing_kv,
                self.serve.packing_kv,
                self.kv_vmem_lanes,
            )
        return (
            self.block.batch_size,
            self.block.bkv_sz,
            self.bkv_stride,
            self.serve.packing_kv,
            self.aligned_kv_head_dim,
        )

    @property
    def dma_kv_new_size(self) -> int:
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return 5
        if (
            self.serve.kv_layout == KVLayout.HEAD_ALONG_SUBLANE
            and self.serve.cp_group_size is not None
        ):
            return 5
        return 4

    @property
    def lm_scratch_shape(self):
        num_lanes = pltpu.get_tpu_info().num_lanes
        return (
            self.model.num_kv_heads,
            self.block.bq_sz * self.aligned_num_q_heads_per_kv_head,
            num_lanes,
        )

    @property
    def lse_compact_shape(self) -> tuple[int, int, int]:
        return get_lse_compact_shape(
            self.serve.total_q_tokens,
            self.model.num_kv_heads,
            self.aligned_num_q_heads_per_kv_head_out,
            pltpu.get_tpu_info().num_lanes,
        )

    @property
    def lse_vmem_shape(self):
        num_lanes = pltpu.get_tpu_info().num_lanes
        q_per_kv_packing = (
            self.aligned_num_q_heads_per_kv_head_out // self.serve.packing_out
        )
        return (
            self.block.batch_size,
            self.model.num_kv_heads,
            self.block.bq_sz,
            q_per_kv_packing,
            self.serve.packing_out,
            num_lanes,
        )

    @property
    def acc_scratch_shape(self):
        return (
            self.model.num_kv_heads,
            self.block.bq_sz * self.aligned_num_q_heads_per_kv_head,
            self.compute_kv_head_dim,
        )

    @property
    def max_schedule_size_multiplier(self) -> int:
        # By default, setting an upper bound of ~5x the SMEM capacity on schedule.
        multiplier = self.serve.max_schedule_size_multiplier
        # Without the causal triangle, a prefill visits every KV tile for every
        # Q tile: about twice the steps. DECODE queries end the sequence, so the
        # causal bound already covers every KV tile and needs no extra room.
        if not self.model.causal and self.mode == RpaCase.MIXED:
            multiplier *= 2
        return multiplier

    def validate_inputs(
        self,
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        kv_cache: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
    ):
        """Validate inputs to the RPA kernel statically."""

        if not q.ndim == k.ndim == v.ndim == 3:
            raise ValueError(
                f"Expected 3D array for {q.shape=}, {k.shape=}, {v.shape=}"
            )
        if k.shape != v.shape:
            raise ValueError(f"Expected {k.shape=} to be equal to {v.shape=}")
        if not (q.shape[0] == k.shape[0] == v.shape[0]):
            raise ValueError(
                "Expected number of sequences in Q, K, and V to be the same, but got"
                f" {q.shape[0]=}, {k.shape[0]=}, and {v.shape[0]=}"
            )
        expected_kv_head_dim = q.shape[2]
        if self.serve.dtype_kv == jnp.uint8:
            expected_kv_head_dim = q.shape[2] // 2

        if not (k.shape[2] == v.shape[2] == expected_kv_head_dim):
            raise ValueError(
                "Expected number of head dimensions in K and V to be"
                f" {expected_kv_head_dim} (matching Q shape {q.shape[2]} with"
                f" packing for {self.serve.dtype_kv}), but got {k.shape[2]=} and"
                f" {v.shape[2]=}"
            )

        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            if self.serve.page_size % 128 != 0:
                raise ValueError(
                    "Expected page_size to be a multiple of 128 for SEQ_ALONG_LANE"
                    f" tile alignment, but got {self.serve.page_size=}"
                )
            expected_kv_cache_shape = (
                kv_cache.shape[0],
                self.model.num_kv_heads * 2,
                self.aligned_kv_head_dim // self.serve.packing_kv,
                self.serve.packing_kv,
                self.serve.page_size,
            )
        else:
            expected_kv_cache_shape = (
                kv_cache.shape[0],
                self.serve.page_size,
                self.aligned_num_kv_heads_x2 // self.serve.packing_kv,
                self.serve.packing_kv,
                self.aligned_kv_head_dim,
            )

        if kv_cache.shape != expected_kv_cache_shape:
            raise ValueError(
                f"Expected {kv_cache.shape=} to be equal to {expected_kv_cache_shape=}"
            )

        # If we are using per-token quantization, we expect the kv-cache scale to be
        # in VMEM, and so it will not be in the configs.
        if self.serve.per_token_scale:
            if self.serve.kv_layout != KVLayout.SEQ_ALONG_LANE:
                raise ValueError(
                    "Expected kv_layout=KVLayout.SEQ_ALONG_LANE when per_token_scale is"
                    f" True, but got {self.serve.kv_layout=}."
                )
            if self.serve.scale_k is not None or self.serve.scale_v is not None:
                raise ValueError(
                    "Expected scale_k and scale_v to be None when per_token_scale is"
                    " True."
                )

        if not (
            jnp.int32
            == kv_lens.dtype
            == page_indices.dtype
            == cu_q_lens.dtype
            == distribution.dtype
        ):
            raise ValueError(
                f"Expected int32 dtype for {kv_lens.dtype=}, {page_indices.dtype=},"
                f" {cu_q_lens.dtype=}, {distribution.dtype=}"
            )

        if not (kv_lens.ndim == page_indices.ndim == cu_q_lens.ndim == 1):
            raise ValueError(
                f"Expected 1D array for {kv_lens.shape=}, {page_indices.shape=},"
                f" {cu_q_lens.shape=}"
            )

        max_num_seqs = kv_lens.shape[0]
        num_page_indices = page_indices.shape[0]
        if num_page_indices % max_num_seqs != 0:
            raise ValueError(
                f"Expected {num_page_indices=} to be divisible by {max_num_seqs=}."
            )
        if cu_q_lens.shape != (max_num_seqs + 1,):
            raise ValueError(
                f"Expected {cu_q_lens.shape=} to be ({max_num_seqs + 1},)."
            )
        if distribution.shape != (3,):
            raise ValueError(f"Expected {distribution.shape=} to be (3,).")

        if self.serve.packing_q < self.serve.packing_out:
            raise ValueError(
                "Batched RPA does not support query dtype wider than output dtype "
                f"(dtype_q={jnp.dtype(self.serve.dtype_q)}, "
                f"dtype_out={jnp.dtype(self.serve.dtype_out)})."
            )

        # Context Parallel Support
        if self.serve.cp_group_size is not None:
            if self.serve.attention_scope == AttentionScope.FULL:
                raise ValueError(
                    "Context Parallel does not support AttentionScope.FULL"
                    " where cache is sharded but current tokens is sequential"
                )
            if self.model.sliding_window is not None:
                raise ValueError(
                    "Context Parallel does not support sliding window right now"
                )

        if self.model.sliding_window is not None and self.model.sliding_window <= 0:
            raise ValueError(
                f"Expected sliding_window > 0, got {self.model.sliding_window}."
            )

        # Non-causal attention: features whose non-causal semantics are undefined.
        if not self.model.causal:
            if self.serve.cp_group_size is not None:
                raise NotImplementedError(
                    "Non-causal attention does not support Context Parallel."
                )
            if self.serve.attention_scope != AttentionScope.FULL:
                raise NotImplementedError(
                    "Non-causal attention only supports AttentionScope.FULL."
                )

        # The schedule maps KV block k_idx to tokens starting at k_idx * bkv_sz
        # and to pages starting at k_idx * bkv_p, which only agree when bkv_sz
        # is a multiple of page_size. This holds for both KV layouts.
        bkv_sz = self.block.bkv_sz
        page_size = self.serve.page_size
        if bkv_sz % page_size != 0:
            raise NotImplementedError(
                f"BatchedRPA expects {bkv_sz=} to be aligned to {page_size=}."
            )
