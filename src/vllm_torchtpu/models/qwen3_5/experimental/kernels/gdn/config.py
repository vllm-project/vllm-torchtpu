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
# Copied from src/vllm_torchtpu/kernels/gdn/v3/config.py at main f65982e8d;
# modified for Qwen3.8-2.4T decode (models/qwen3_5/README.md, "Experimental
# kernel copies").
# Changes from the source:
# - window_tile verify windows (`window_tile`, `window_tile_fits`,
#   `window_tile_runs`, `per_head_windows` and their scratches), packed
#   verify rows (`packed_tokens`), two-slot checkpoints (`two_slot_ckpts`,
#   `two_slot_ckpts_fit`, `num_ckpt_tiles`, `two_slot_conv_rows`) and
#   paired value heads (`paired_heads`), each named in the kernel name.

import dataclasses
import enum
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


class AttentionMode(enum.StrEnum):
    # Gated Delta Net: one scalar gate per value head.
    GDN = enum.auto()
    # Kimi Delta Attention: the gate is per-channel, so it carries
    # `kq_head_dim` values per value head instead of one.
    KDA = enum.auto()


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


def window_tile_fits(
    dim_size: int, kq_head_dim: int, v_head_dim: int, num_lanes: int
) -> bool:
    """Whether window_tile can compute the GDN verify windows of a geometry:
    heads one lane row wide, and qkv rows (`dim_size / num_lanes`) that fill
    whole vector registers of 8 rows."""
    return (
        kq_head_dim == num_lanes
        and v_head_dim == num_lanes
        and dim_size % (8 * num_lanes) == 0
    )


def window_tile_runs(
    window_tile: bool,
    window_size: int,
    attention_mode: AttentionMode,
    dim_size: int,
    kq_head_dim: int,
    v_head_dim: int,
    num_lanes: int,
) -> bool:
    """Whether window_tile computes the tiles of a batched segment: GDN
    verify windows with `window_tile` set, whose geometry
    `window_tile_fits`."""
    return (
        window_tile
        and window_size > 1
        and attention_mode != AttentionMode.KDA
        and window_tile_fits(dim_size, kq_head_dim, v_head_dim, num_lanes)
    )


def two_slot_ckpts_fit(
    num_kq_heads: int,
    num_v_heads: int,
    kq_head_dim: int,
    v_head_dim: int,
    num_lanes: int = 128,
) -> bool:
    """Whether two-slot checkpoints (`GDNConfig.two_slot_ckpts`) support the
    GDN heads of one core: window_tile computes their verify windows, and
    each token's b and a fit one lane row each."""
    dim_size = 2 * num_kq_heads * kq_head_dim + num_v_heads * v_head_dim
    return (
        window_tile_fits(dim_size, kq_head_dim, v_head_dim, num_lanes)
        and num_v_heads <= num_lanes
    )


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
    # Number of vector lanes on the target TPU (128 on current chips).
    num_lanes: int = 128
    # Column width of the target TPU matrix unit (MXU).
    mxu_column_size: int = 256
    # GDN verify-window tiles run window_tile (`per_head_windows`): one
    # window position and one value head at a time, with dense activations.
    # False computes them in wrapper.inner_kernel like every other tile.
    window_tile: bool = False
    # The activations arrive as one [tokens, dim_size / num_lanes + 2,
    # num_lanes] FP32 array: each token's qkv rows, then its b row and its a
    # row (lanes padded with zeros), which window_tile reads directly. Only
    # tiles that window_tile computes take it.
    packed_tokens: bool = False
    # Speculative decoding with two state blocks per sequence instead of
    # `window_size`: block 0 of `ckpt_indices[s]` or block 1, picked by the
    # low bit of the read offset, holds the verify window's start state, and
    # the other receives the state after the window's last real token. The
    # offset's remaining bits count the tokens of the previous window that
    # were accepted but not yet folded into the start state; window_tile
    # recomputes them (outputs and checkpoints skipped) before the window.
    # The tokens of each window ride in the start block's conv region, past
    # the conv state (`two_slot_conv_rows`). A window that completes a mamba
    # block also leaves the state at that boundary in the block it completes
    # (`ckpt_indices[s, 2:]`). See `window_tile` and
    # `memory_ref.StateOutBufferedRef`.
    two_slot_ckpts: bool = False
    # window_tile multiplies [k; q] with two value heads of one key head at a
    # time where `pair_v_heads` allows it: one [kq_head_dim, 2 * v_head_dim]
    # MXU weight per dot instead of one [kq_head_dim, v_head_dim] weight per
    # head. Its window loop then selects no whole states either
    # (`window_tile`).
    paired_heads: bool = False

    @property
    def two_slot_tiles(self) -> bool:
        """Whether this tile writes back two-slot checkpoints."""
        return self.two_slot_ckpts and self.mode == GDNMode.BATCHED

    @property
    def num_ckpt_tiles(self) -> int:
        """State tiles per sequence in a tile's checkpoint window; two-slot
        verify tiles hold the start state, the last state and the state at a
        block boundary inside the window."""
        if self.two_slot_tiles:
            return 3
        return self.window_size

    @property
    def two_slot_conv_rows(self) -> int:
        """Lane rows of a two-slot conv tile: the conv state, then the conv
        inputs of the window's first `window_size - 1` tokens, then their b
        and a rows."""
        rows = self.dim_size // self.num_lanes
        return self.prev_kernel_size * rows + (self.window_size - 1) * (rows + 2)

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
            # In Unified pool. Conv state is stored after recurrent state.
            # Offset is calculated via recurrent state size.
            lane_bytes = pltpu.get_tpu_info().num_lanes * 4
            lane_elements = (
                lane_bytes // jnp.dtype(self.dtypes.recurrent_state).itemsize
            )
            num_elements = self.v_dim_size * self.kq_head_dim
            return num_elements // lane_elements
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
        """Sub-block size of the chunked GDN and KDA intra-chunk solves.

        The diagonal sub-blocks are evaluated on the VPU/XLU (forward
        substitution, plus KDA's exact pairwise gate differences) and the
        off-diagonal ones as MXU GEMMs, so this trades the two units off
        against each other: raising it moves work from MXU to XLU. More value
        heads already means more XLU work, hence the smaller blocks there.
        """
        # Within-block forward substitution issues head_groups * B / 2 broadcasts
        # per token. At 1 head group (<= 8 heads), B = 16 is optimal.
        # - GDN issues O(1 / B) between-block solver matmuls per token, so scale
        #   B inversely with head_groups (head_groups * B <= 16).
        # - KDA also tiles Aqk and L into O(1 / B^2) sub-block matmuls per token,
        #   so scale B^2 inversely with head_groups (head_groups * B**2 <= 16**2).
        #
        # B must divide the chunk: the intra-chunk solve walks the chunk in
        # whole sub-blocks and `invert_triangular_matrix` rejects a non-dividing
        # B (e.g. 24 local value heads, Qwen3.5/3.6-27B at TP=2, would get
        # B = 16 // 3 = 5, which does not divide a 128-row chunk).
        # Chunk sizes are powers of two, so pick the largest power of two
        # that satisfies the budget instead of the exact quotient.
        head_groups = pl.cdiv(self.num_v_heads, self.HEADS_PER_GROUP)
        if self.is_kda:
            for b in (16, 8, 4):
                if head_groups * b * b <= 256:
                    return b
            return 2
        # GDN: between-block updates scale as 1 / B.
        for b in (16, 8, 4):
            if head_groups * b <= 16:
                return b
        return 2

    @property
    def use_recurrent(self) -> bool:
        """Whether GDN runs the token-recurrent scan instead of the chunked one.

        Keeping more than one state checkpoint mandates the recurrent scan,
        since the chunked path only ever produces the final state.
        """
        return self.chunk_size == 1 or self.window_size > 1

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
        if self.per_head_windows:
            suffix += "_wt"
        if self.packed_tokens:
            suffix += "_packed"
        if self.two_slot_tiles:
            suffix += "_2slot"
        # "_pairs" names the switch: tiles that inner_kernel computes and key
        # heads whose value heads do not pair keep one head per dot.
        if self.paired_heads and self.per_head_windows:
            suffix += "_pairs"
        if self.is_kda and self.gate_lower_bound is not None:
            suffix += "_bounded"
        if self.is_kda and self.beta_scale != 1.0:
            suffix += "_beta_scaled"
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

    @property
    def per_head_windows(self) -> bool:
        """Whether window_tile computes this tile (`window_tile_runs`)."""
        return self.mode == GDNMode.BATCHED and window_tile_runs(
            self.window_tile,
            self.window_size,
            self.attention_mode,
            self.dim_size,
            self.kq_head_dim,
            self.v_head_dim,
            self.num_lanes,
        )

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

    def get_scratch_shape_dict(self) -> dict[str, Any]:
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

        # window_tile: the state of each head as the window advances, each
        # sequence's conv inputs (previous taps, then the window's tokens)
        # and the conv weights and bias, dense.
        window_scratches = None
        if self.per_head_windows:
            rows = self.dim_size // self.num_lanes
            window_scratches = (
                pltpu.VMEM(recurrent_shape, jnp.float32),
                pltpu.VMEM(
                    (
                        self.seq_tile_size,
                        self.chunk_size + self.prev_kernel_size,
                        rows,
                        self.num_lanes,
                    ),
                    jnp.float32,
                ),
                pltpu.VMEM((self.kernel_size + 1, rows, self.num_lanes), jnp.float32),
            )
            if self.two_slot_ckpts:
                # The previous window's conv inputs after the start state's
                # taps, and its b / a rows.
                window_scratches += (
                    pltpu.VMEM(
                        (
                            self.seq_tile_size,
                            self.prev_kernel_size + self.window_size - 1,
                            rows,
                            self.num_lanes,
                        ),
                        jnp.float32,
                    ),
                    pltpu.VMEM(
                        (self.seq_tile_size, self.window_size - 1, 2, self.num_lanes),
                        jnp.float32,
                    ),
                )

        return dict(
            carry_conv_scratch_ref=carry_conv_scratch,
            carry_recurrent_scratch_ref=carry_recurrent_scratch,
            window_scratch_refs=window_scratches,
        )
