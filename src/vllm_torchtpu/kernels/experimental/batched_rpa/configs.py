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


def get_subspace_aligned_kv_head_dim(
    head_dim: int,
    subspace_k_rot_dim: int,
    kv_layout: KVLayout,
    kv_packing: int,
    num_lanes: int,
    num_sublanes: int,
) -> int:
    """Aligned KV head dim for Subspace-RPA (one packed slot per KV head)."""
    if kv_layout == KVLayout.SEQ_ALONG_LANE:
        return utils.align_to(subspace_k_rot_dim + head_dim, num_sublanes * kv_packing)
    return utils.align_to(
        pl.cdiv(head_dim + 2 * subspace_k_rot_dim, kv_packing),
        num_lanes,
    )


def validate_subspace_rpa_config(
    *,
    subspace_k_rot_dim: int,
    dtype_kv: jax.typing.DTypeLike,
    kv_layout: KVLayout,
    per_token_scale: bool | None = None,
    scale_q: int | float | None = None,
    cp_group_size: int | None = None,
    head_dim: int | None = None,
    num_lanes: int | None = None,
    num_sublanes: int | None = None,
) -> None:
    """Raise NotImplementedError for unsupported Subspace-RPA configurations."""
    if subspace_k_rot_dim <= 0:
        raise NotImplementedError(
            f"Subspace-RPA requires subspace_k_rot_dim > 0, got {subspace_k_rot_dim=}."
        )
    kv_dtype = jnp.dtype(dtype_kv)
    if not (
        jnp.issubdtype(kv_dtype, jnp.floating) and utils.get_dtype_bits(kv_dtype) == 8
    ):
        raise NotImplementedError(
            "Subspace-RPA requires an 8-bit floating KV cache dtype, "
            f"got dtype_kv={kv_dtype}."
        )
    if per_token_scale:
        raise NotImplementedError(
            f"Subspace-RPA does not support per_token_scale={per_token_scale}."
        )
    if scale_q is not None:
        raise NotImplementedError(
            f"Subspace-RPA does not support quantized queries ({scale_q=})."
        )
    if cp_group_size is not None:
        raise NotImplementedError(
            f"Subspace-RPA does not support context parallelism ({cp_group_size=})."
        )
    if num_lanes is not None and subspace_k_rot_dim % num_lanes != 0:
        raise NotImplementedError(
            f"Subspace-RPA requires subspace_k_rot_dim aligned to {num_lanes=}, "
            f"got {subspace_k_rot_dim=}."
        )
    if head_dim is not None:
        if subspace_k_rot_dim >= head_dim:
            raise NotImplementedError(
                "Subspace-RPA requires subspace_k_rot_dim < head_dim, "
                f"got {subspace_k_rot_dim=} and {head_dim=}."
            )
        if (
            kv_layout == KVLayout.HEAD_ALONG_SUBLANE
            and num_lanes is not None
            and num_sublanes is not None
        ):
            kv_packing = utils.get_dtype_packing(kv_dtype)
            aligned_dim = get_subspace_aligned_kv_head_dim(
                head_dim,
                subspace_k_rot_dim,
                kv_layout,
                kv_packing,
                num_lanes,
                num_sublanes,
            )
            compute_head_dim = utils.align_to(head_dim, num_lanes)
            if compute_head_dim > 2 * aligned_dim or subspace_k_rot_dim > aligned_dim:
                raise NotImplementedError(
                    "HEAD_ALONG_SUBLANE Subspace-RPA requires "
                    "compute_head_dim <= 2 * aligned_kv_head_dim and "
                    "subspace_k_rot_dim <= aligned_kv_head_dim, got "
                    f"{head_dim=}, {subspace_k_rot_dim=}, "
                    f"aligned_kv_head_dim={aligned_dim}."
                )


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
    skip_kv_update: bool = False
    mask_invalid_v: bool | None = None
    subspace_k_rot_dim: int | None = None

    def __post_init__(self):
        if self.mask_invalid_v is None:
            object.__setattr__(
                self,
                "mask_invalid_v",
                self.kv_layout == KVLayout.SEQ_ALONG_LANE,
            )
        if self.subspace_k_rot_dim is not None:
            validate_subspace_rpa_config(
                subspace_k_rot_dim=self.subspace_k_rot_dim,
                dtype_kv=self.dtype_kv,
                kv_layout=self.kv_layout,
                per_token_scale=self.per_token_scale,
                scale_q=self.scale_q,
                cp_group_size=self.cp_group_size,
            )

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
    def bkv_p_cache(self) -> int:
        if self.mode == RpaCase.PREFILL:
            return 0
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
        if self.serve.subspace_k_rot_dim is not None:
            bkv_stride = self.model.num_kv_heads
        else:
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

        if self.serve.subspace_k_rot_dim is not None:
            return get_subspace_aligned_kv_head_dim(
                self.model.head_dim,
                self.serve.subspace_k_rot_dim,
                self.serve.kv_layout,
                kv_packing,
                num_lanes,
                num_sublanes,
            )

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
        if self.serve.subspace_k_rot_dim is not None:
            if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
                return self.model.num_kv_heads
            return self.model.num_kv_heads * self.serve.packing_kv
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return self.model.num_kv_heads * 2
        packing_kv = self.serve.packing_kv
        return utils.align_to(self.model.num_kv_heads * 2, packing_kv)

    @property
    def aligned_num_q_heads_per_kv_head(self) -> int:
        packing_q = self.serve.packing_q
        return utils.align_to(self.model.num_q_heads_per_kv_head, packing_q)

    @property
    def kv_hbm_stride(self) -> int:
        if self.serve.subspace_k_rot_dim is not None:
            return self.model.num_kv_heads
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
            num_elements = self.kv_hbm_stride * self.aligned_kv_head_dim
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
                * self.aligned_num_q_heads_per_kv_head
                * self.aligned_q_head_dim
                * out_dtype_bytes
            )
            >> 3
        )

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
    def kv_vmem_shape(self):
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return (
                self.block.batch_size,
                self.kv_hbm_stride,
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
    def lse_vmem_shape(self):
        num_lanes = pltpu.get_tpu_info().num_lanes
        q_per_kv_packing = self.aligned_num_q_heads_per_kv_head // self.serve.packing_q
        return (
            self.block.batch_size,
            self.model.num_kv_heads,
            self.block.bq_sz,
            q_per_kv_packing,
            self.serve.packing_q,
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
        if not (q.shape[0] == k.shape[0] == v.shape[0]):
            raise ValueError(
                "Expected number of sequences in Q, K, and V to be the same, but got"
                f" {q.shape[0]=}, {k.shape[0]=}, and {v.shape[0]=}"
            )
        expected_kv_head_dim = q.shape[2]
        if self.serve.dtype_kv == jnp.uint8:
            expected_kv_head_dim = q.shape[2] // 2

        if self.serve.subspace_k_rot_dim is not None:
            tpu_info = pltpu.get_tpu_info()
            validate_subspace_rpa_config(
                subspace_k_rot_dim=self.serve.subspace_k_rot_dim,
                dtype_kv=self.serve.dtype_kv,
                kv_layout=self.serve.kv_layout,
                per_token_scale=self.serve.per_token_scale,
                scale_q=self.serve.scale_q,
                cp_group_size=self.serve.cp_group_size,
                head_dim=self.model.head_dim,
                num_lanes=tpu_info.num_lanes,
                num_sublanes=tpu_info.num_sublanes,
            )
            if k.shape != (
                q.shape[0],
                self.model.num_kv_heads,
                self.serve.subspace_k_rot_dim,
            ) or v.shape != (
                q.shape[0],
                self.model.num_kv_heads,
                expected_kv_head_dim,
            ):
                exp_k = (
                    q.shape[0],
                    self.model.num_kv_heads,
                    self.serve.subspace_k_rot_dim,
                )
                exp_v = (q.shape[0], self.model.num_kv_heads, expected_kv_head_dim)
                raise ValueError(
                    f"Subspace-RPA expected k={exp_k} and v={exp_v}, "
                    f"got {k.shape=}, {v.shape=}"
                )
        else:
            if k.shape != v.shape:
                raise ValueError(f"Expected {k.shape=} to be equal to {v.shape=}")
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
                self.kv_hbm_stride,
                self.aligned_kv_head_dim // self.serve.packing_kv,
                self.serve.packing_kv,
                self.serve.page_size,
            )
        else:
            expected_kv_cache_shape = (
                kv_cache.shape[0],
                self.serve.page_size,
                self.kv_hbm_stride,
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
