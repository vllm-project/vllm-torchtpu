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
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.gdn.v3 import recurrent_state as recurrent_state_lib
from vllm_torchtpu.kernels.gdn.v3 import triangular_solve

RecurrentStateFormat = recurrent_state_lib.RecurrentStateFormat


class AttentionMode(enum.StrEnum):
    # Gated Delta Net: one scalar gate per value head.
    GDN = enum.auto()
    # Kimi Delta Attention: the gate is per-channel, so it carries
    # `kq_head_dim` values per value head instead of one.
    KDA = enum.auto()


class GDNPrefillMode(enum.StrEnum):
    """Solver of the chunked GDN prefill recurrence."""

    # GDNConfig fallback chunked kernel (sequential triangular solve).
    SEQUENTIAL = enum.auto()
    # Schur block doubling with 16-bit matrix-unit (MXU) operands.
    BLOCK_DOUBLING_BF16 = enum.auto()
    # Schur block doubling with 8-bit MXU operands.
    BLOCK_DOUBLING_FP8 = enum.auto()

    @property
    def mxu_operand_dtype(self) -> jnp.dtype | None:
        """The 8-bit MXU operand dtype of this mode, or `None` for 16-bit modes."""
        if self == GDNPrefillMode.BLOCK_DOUBLING_FP8:
            return jnp.dtype(jnp.float8_e4m3fn)
        return None


_BLOCK_DOUBLING_MODES = frozenset(
    {
        GDNPrefillMode.BLOCK_DOUBLING_BF16,
        GDNPrefillMode.BLOCK_DOUBLING_FP8,
    }
)


class GDNMode(enum.StrEnum):
    # Multiple sequences per tile, one tile per sequence. Each sequence
    # carries `window_size` tokens: a single decoded token, or a speculative
    # verify window. See `GDNConfig.window_size`.
    BATCHED = enum.auto()
    PER_SEQ = enum.auto()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Dtypes:
    act_in: jnp.dtype
    act_out: jnp.dtype
    compute: jnp.dtype
    recurrent_state: jnp.dtype
    conv_state: jnp.dtype


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class GDNConfig:
    mode: GDNMode
    dtypes: Dtypes
    batch_size: int
    dim_size: int
    kernel_size: int
    tile_size: int
    num_kq_heads: int
    num_v_heads: int
    kq_head_dim: int
    v_head_dim: int
    attention_mode: AttentionMode = AttentionMode.GDN
    # KDA only, and must be negative. Selects the bounded gate form over the
    # unbounded one; see `fused_conv1d_gdn` for the two and their validation.
    gate_lower_bound: float | None = None
    # KDA only. Multiplies the delta-rule step size: beta = beta_scale *
    # sigmoid(b). 1.0 keeps beta in [0, 1]; OLMo 3.5's KDA trains with
    # allow_neg_eigval, i.e. 2.0 and beta in [0, 2).
    beta_scale: float = 1.0
    num_buffers: int = 2
    # Max tokens per speculative verify window (= num_speculative_tokens + 1),
    # which is also the number of state checkpoints kept per sequence. The
    # kernel reads a sequence's initial state from
    # `state_indices[s] + read_offset[s]` and writes one checkpoint per window
    # position to `state_indices[s] + t`, which is how rejected draft tokens
    # are rolled back (by checkpoint selection). It is 1 without speculative
    # decoding, where only the state after the last real token is kept, so
    # shapes and loops can be sized off it unconditionally and the extra axis
    # / iterations fold away in the non-speculative paths.
    window_size: int = 1
    # Indicate the use of unified pool.
    is_shared: bool = False
    # Solver of the chunked GDN prefill recurrence.
    gdn_prefill_mode: GDNPrefillMode = GDNPrefillMode.SEQUENTIAL
    # Optional packed recurrent state format (`f32`, `bf16`, `fp8`); `None`
    # infers `f32`/`bf16` from `dtypes.recurrent_state`.
    recurrent_state_format: RecurrentStateFormat | None = None
    # Hardware vector/MXU geometry populated by the TPU wrapper.
    num_lanes: int = 128
    mxu_column_size: int = 256

    @property
    def state_format(self) -> RecurrentStateFormat:
        return recurrent_state_lib.resolve_format(
            self.recurrent_state_format, self.dtypes.recurrent_state
        )

    @property
    def pair_v_heads(self) -> bool:
        """Whether chunked state matmuls pair sibling V heads along MXU columns."""
        return (
            self.v_per_kq_head % 2 == 0
            and self.v_head_dim % self.num_lanes == 0
            and 2 * self.v_head_dim <= self.mxu_column_size
        )

    @property
    def conv_hbm_offset(self) -> int:
        if self.is_shared:
            num_lanes = pltpu.get_tpu_info().num_lanes
            return recurrent_state_lib.slot_granules(
                self.state_format,
                self.num_v_heads,
                self.kq_head_dim,
                self.v_head_dim,
                num_lanes,
            )
        return 0

    @property
    def recurrent_hbm_offset(self) -> int:
        return 0

    @property
    def chunk_size(self) -> int:
        if self.mode == GDNMode.PER_SEQ:
            return self.tile_size
        # One tile per sequence, holding its whole verify window. BATCHED is
        # the single-token case of that (window_size == 1).
        return self.window_size

    @property
    def seq_tile_size(self) -> int:
        if self.mode == GDNMode.PER_SEQ:
            return 1
        return self.tile_size

    @property
    def prev_kernel_size(self) -> int:
        return self.kernel_size - 1

    @property
    def is_kda(self) -> bool:
        return self.attention_mode == AttentionMode.KDA

    @property
    def gate_dim(self) -> int:
        """Width of the gate activation `a`, in elements per token."""
        if self.is_kda:
            return self.num_v_heads * self.kq_head_dim
        return self.num_v_heads

    @property
    def aligned_gate_dim(self) -> int:
        num_lanes = pltpu.get_tpu_info().num_lanes
        return pl.cdiv(self.gate_dim, num_lanes) * num_lanes

    @property
    def triangular_block_size(self) -> int:
        """Diagonal block size B for the chunked GDN / KDA triangular solve.

        In KDA, the diagonal sub-blocks are evaluated on the VPU/XLU with exact
        pairwise gate differences and the off-diagonal ones as MXU GEMMs, so B
        trades the two units off against each other: raising B moves work from
        MXU to XLU. More value heads already means more XLU work, hence the
        smaller KDA blocks there.
        """
        head_groups = pl.cdiv(self.num_v_heads, self.HEADS_PER_GROUP)
        if self.is_kda:
            # KDA's row-by-row in-block substitution issues head_groups * B / 2
            # broadcasts per token, and KDA also tiles Aqk and L into O(1 / B^2)
            # sub-block matmuls per token, so scale B^2 inversely with
            # head_groups (head_groups * B**2 <= 16**2; B = 16 at 1 head group).
            for b in (16, 8, 4):
                if head_groups * b * b <= 256:
                    return b
            return 2
        # GDN (`solve_triangular_rhs`) updates the whole [B, n] block per
        # substitution step, so a block narrower than one 8-sublane tile costs
        # the same VALU work as B = 8 while issuing more between-block matmuls
        # and padding every solved block to 8 sublanes in VMEM. B = 8 is the
        # floor; B = 16 only pays when a single head group leaves VALU idle.
        return 16 if head_groups <= 1 else 8

    @property
    def use_recurrent(self) -> bool:
        """Whether GDN runs the token-recurrent scan instead of the chunked one.

        Keeping more than one state checkpoint mandates the recurrent scan,
        since the chunked path only ever produces the final state. Packed
        scaled states also route chunks unsupported by block doubling through
        the streamed recurrent path because sequential bulk prefill does not
        support packed state.
        """
        if self.chunk_size == 1 or self.window_size > 1:
            return True
        return (
            recurrent_state_lib.is_scaled(self.state_format)
            and not self.is_kda
            and not triangular_solve.supports_block_doubling_chunk(self.chunk_size)
        )

    @property
    def use_block_doubling(self) -> bool:
        """Whether GDN runs BF16 or FP8 block-doubling chunked prefill."""
        return (
            self.gdn_prefill_mode in _BLOCK_DOUBLING_MODES
            and not self.is_kda
            and not self.use_recurrent
            and triangular_solve.supports_block_doubling_chunk(self.chunk_size)
        )

    @property
    def v_dim_size(self) -> int:
        return self.num_v_heads * self.v_head_dim

    @property
    def kq_dim_size(self) -> int:
        return self.num_kq_heads * self.kq_head_dim

    @property
    def v_per_kq_head(self) -> int:
        return self.num_v_heads // self.num_kq_heads

    @property
    def aligned_num_v_heads(self) -> int:
        tpu_info = pltpu.get_tpu_info()
        num_lanes = tpu_info.num_lanes
        return pl.cdiv(self.num_v_heads, num_lanes) * num_lanes

    def get_kernel_name(self) -> str:
        # Windows of different sizes compile to different kernels; keep them
        # distinguishable in profiles.
        suffix = f"_w{self.window_size}" if self.window_size > 1 else ""
        if self.is_kda and self.gate_lower_bound is not None:
            suffix += "_bounded"
        if self.is_kda and self.beta_scale != 1.0:
            suffix += "_beta_scaled"
        if self.use_block_doubling:
            suffix += f"_{self.gdn_prefill_mode.value}"
        if recurrent_state_lib.is_scaled(self.state_format):
            suffix += f"_s{self.state_format.value}"
        return (
            f"fused_conv1d_{self.attention_mode.value}_{self.mode.value}"
            f"_b{self.seq_tile_size}_c{self.chunk_size}{suffix}"
        )

    def get_metadata(self) -> dict[str, str | int | float]:
        cfgs_dict = dataclasses.asdict(self)
        ret = {}
        for path, val in jax.tree_util.tree_leaves_with_path(cfgs_dict):
            key = jax.tree_util.keystr(path, simple=True, separator=".")
            if not isinstance(val, str | int | float):
                val = str(val)
            ret[key] = val
        return ret

    def get_out_shape(self) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(
            (self.batch_size, self.num_v_heads, self.v_head_dim),
            self.dtypes.act_out,
        )

    # Fraction of VMEM the kernel may use. A multi-token window holds one
    # state checkpoint per position in VMEM, so for large-head models the
    # default 0.80 budget is not enough; those get a higher limit and the
    # wrapper sizes the tile against the same factor.
    DEFAULT_VMEM_FRACTION: ClassVar[float] = 0.80
    WINDOWED_VMEM_FRACTION: ClassVar[float] = 0.90
    # 64 MiB TPU v7x VMEM capacity where dynamic tile timings were calibrated;
    # capping heuristic sizing here prevents larger-VMEM chips from picking
    # untimed tiles.
    CALIBRATED_VMEM_CAPACITY_BYTES: ClassVar[int] = 64 * 1024 * 1024
    # One TPU sublane group of 8 value heads; sizes triangular_block_size head
    # groups and gates the KDA full-group prefill chunk cap.
    HEADS_PER_GROUP: ClassVar[int] = 8
    # Once n_v >= HEADS_PER_GROUP fills one sublane group, C = 64 saturates the
    # KDA intra-chunk pipeline while C = 128 doubles per-token off-diagonal work.
    MAX_KDA_FULL_GROUP_CHUNK: ClassVar[int] = 64
    # Cap decode tiles at 16 sequences: larger tiles increase per-slot state DMA
    # descriptors and register spills without reducing per-slot compute.
    DECODE_TILE_SIZES: ClassVar[tuple[int, ...]] = (16, 8, 4, 2, 1)
    MIXED_TILE_SIZES: ClassVar[tuple[int, ...]] = (128, 64, 32, 16, 8, 4, 2, 1)

    @classmethod
    def get_vmem_limit_bytes(
        cls,
        window_size: int = 1,
        vmem_capacity_bytes: int | None = None,
    ) -> int:
        """Return the VMEM limit for a kernel keeping window_size checkpoints."""
        capacity = (
            pltpu.get_tpu_info().vmem_capacity_bytes
            if vmem_capacity_bytes is None
            else vmem_capacity_bytes
        )
        fraction = (
            cls.WINDOWED_VMEM_FRACTION if window_size > 1 else cls.DEFAULT_VMEM_FRACTION
        )
        return int(fraction * capacity)

    @classmethod
    def get_tiling_vmem_limit_bytes(cls, window_size: int = 1) -> int:
        """Return heuristic VMEM budget capped at CALIBRATED_VMEM_CAPACITY_BYTES."""
        return min(
            cls.get_vmem_limit_bytes(window_size),
            cls.get_vmem_limit_bytes(
                window_size, vmem_capacity_bytes=cls.CALIBRATED_VMEM_CAPACITY_BYTES
            ),
        )

    def qkv_pad_scratch_shape(self, num_lanes: int) -> tuple[int, int, int, int] | None:
        """Returns an odd-column VMEM scratch shape for conflict-free Q/K/V loads.

        Strided per-head loads step by one row per token. When the row width is an
        even multiple of `num_lanes` (for example 80 columns), consecutive tokens
        land in the same VMEM bank and each 8-token load splits into partial loads
        and merges. Adding one unused spacer column (80 -> 81) spreads 8 tokens
        across all 8 banks so each loads in one instruction.

        Args:
            num_lanes: TPU vector lane count.

        Returns:
            `(seq_tile_size, chunk_size, 1, (cols + 1) * num_lanes)`, or `None` when
            KDA is active, chunked strided loads are not used, head dims are not
            multiples of `num_lanes`, or `dim_size // num_lanes` is already odd.
        """
        if (
            self.is_kda
            or self.mode != GDNMode.PER_SEQ
            or self.use_recurrent
            or self.dim_size % num_lanes != 0
            or self.kq_head_dim % num_lanes != 0
            or self.v_head_dim % num_lanes != 0
        ):
            return None
        cols = self.dim_size // num_lanes
        if cols % 2 != 0:
            return None
        return (self.seq_tile_size, self.chunk_size, 1, (cols + 1) * num_lanes)

    def get_scratch_shape_dict(self) -> dict[str, Any]:
        """Returns Pallas VMEM scratch shape specs for inter-tile carries."""
        conv_shape = (self.seq_tile_size, self.prev_kernel_size, 1, self.dim_size)
        recurrent_shape = (
            self.seq_tile_size,
            self.num_v_heads,
            self.kq_head_dim,
            self.v_head_dim,
        )

        carry_conv_scratch = carry_recurrent_scratch = None
        # NOTE: In batched mode 1 seq = 1 tile, so inter-tile carry is not
        # needed.
        if self.mode == GDNMode.PER_SEQ:
            carry_conv_scratch = pltpu.VMEM(conv_shape, jnp.float32)
            carry_recurrent_scratch = pltpu.VMEM(recurrent_shape, jnp.float32)

        return dict(
            carry_conv_scratch_ref=carry_conv_scratch,
            carry_recurrent_scratch_ref=carry_recurrent_scratch,
        )
