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
# ==============================================================================
# Copied from src/vllm_torchtpu/kernels/gdn/v3/tiling.py at main f65982e8d;
# modified for Qwen3.8-2.4T decode (models/qwen3_5/README.md, "Experimental
# kernel copies").
# Changes from the source:
# - Imports point at this copy.
# - VMEM estimates count window_tile's scratches and two-slot tiles
#   (`window_tile`, `two_slot_ckpts`).
# Its KDA lines (such as the comment on compute_kda.chunked_kda_per_seq)
# describe kernels/gdn/v3's KDA path: this copy has no compute_kda.py and
# refuses KDA (wrapper.py).

"""Dynamic tiling heuristics and VMEM memory estimation for Fused Conv1D-GDN."""

import dataclasses

import jax.numpy as jnp
from jax.experimental import pallas as pl

from vllm_torchtpu.models.qwen3_5.experimental.kernels.gdn import config

GDNConfig = config.GDNConfig
DECODE_TILE_SIZES = GDNConfig.DECODE_TILE_SIZES
MIXED_TILE_SIZES = GDNConfig.MIXED_TILE_SIZES

# Decode step-vs-transfer balance. Each grid step pays a fixed pipeline
# overhead across (num_seqs / T) steps, while the unoverlapped first state
# fetch and last write-back scale with T * n_v. Balancing those terms gives
# T^2 * n_v <= K * num_seqs, where K is the step overhead in per-head state
# transfers.
_DECODE_STEP_COST_IN_HEAD_TRANSFERS = 16
# Default TPU sublane count (8 on TPU v6e/v7x) for callers that omit num_sublanes.
_DEFAULT_NUM_SUBLANES = 8
# KDA chunked prefill keeps 3 live [chunk_sz, d_k] decay-scaled buffers in
# compute_kda.chunked_kda_per_seq: k_beta_gating, q_gated, and k_gating_last.
_KDA_LIVE_DECAY_TENSORS = 3


@dataclasses.dataclass(frozen=True)
class VmemTileSpec:
    """Tile geometry and dtypes used to estimate declared and peak VMEM."""

    tile_b: int
    chunk_sz: int
    n_kq: int
    n_v: int
    d_k: int
    d_v: int
    kernel_size: int
    act_out_bytes: int
    rec_state_bytes: int
    num_lanes: int
    conv_state_dim_size: int
    is_decode: bool = False
    carry_scratch_bytes: int = 4
    window_size: int = 1
    attention_mode: config.AttentionMode = config.AttentionMode.GDN
    num_sublanes: int = _DEFAULT_NUM_SUBLANES
    window_tile: bool = False
    two_slot_ckpts: bool = False

    @property
    def per_head_windows(self) -> bool:
        """Whether window_tile computes the tile (`GDNConfig.per_head_windows`)."""
        return self.is_decode and config.window_tile_runs(
            self.window_tile,
            self.window_size,
            self.attention_mode,
            2 * self.n_kq * self.d_k + self.n_v * self.d_v,
            self.d_k,
            self.d_v,
            self.num_lanes,
        )

    @property
    def two_slot_tiles(self) -> bool:
        """Whether the tile writes back two-slot checkpoints
        (`GDNConfig.two_slot_tiles`)."""
        return self.two_slot_ckpts and self.is_decode

    @classmethod
    def from_config(
        cls,
        cfg: config.GDNConfig,
        conv_state_dim_size: int,
        num_lanes: int,
        num_sublanes: int = _DEFAULT_NUM_SUBLANES,
    ) -> "VmemTileSpec":
        """Build a VmemTileSpec directly from a GDNConfig."""
        return cls(
            tile_b=cfg.seq_tile_size,
            chunk_sz=cfg.chunk_size,
            n_kq=cfg.num_kq_heads,
            n_v=cfg.num_v_heads,
            d_k=cfg.kq_head_dim,
            d_v=cfg.v_head_dim,
            kernel_size=cfg.kernel_size,
            act_out_bytes=jnp.dtype(cfg.dtypes.act_out).itemsize,
            rec_state_bytes=jnp.dtype(cfg.dtypes.recurrent_state).itemsize,
            num_lanes=num_lanes,
            conv_state_dim_size=conv_state_dim_size,
            is_decode=cfg.mode == config.GDNMode.BATCHED,
            window_size=cfg.window_size,
            attention_mode=cfg.attention_mode,
            num_sublanes=num_sublanes,
            window_tile=cfg.window_tile,
            two_slot_ckpts=cfg.two_slot_ckpts,
        )


def get_declared_vmem_bytes(spec: VmemTileSpec) -> int:
    """Estimate declared VMEM buffer, carry scratch, and weight bytes."""
    aligned_num_v_heads = align_to(spec.n_v, spec.num_lanes)
    aligned_d_k = align_to(spec.d_k, spec.num_lanes)
    dim_size = align_to(2 * spec.n_kq * spec.d_k + spec.n_v * spec.d_v, spec.num_lanes)
    aligned_out_dim = align_to(spec.n_v * spec.d_v, spec.num_lanes)
    is_kda = spec.attention_mode == config.AttentionMode.KDA
    aligned_gate_dim = align_to(
        spec.n_v * spec.d_k if is_kda else spec.n_v, spec.num_lanes
    )

    # 1. Double-buffered input activation buffers (QKV, A, B), upcast to float32.
    inputs_bytes = (
        2
        * spec.tile_b
        * spec.chunk_sz
        * (dim_size + aligned_num_v_heads + aligned_gate_dim)
        * spec.carry_scratch_bytes
    )

    # 2. Double-buffered state cache buffers (convolution and recurrent states).
    # Input state windows hold 1 state per sequence; output state windows hold
    # `window_size` checkpoints per sequence (`1 + window_size` slots/buffer),
    # or two-slot verify tiles' 3 (`GDNConfig.num_ckpt_tiles`), whose conv
    # tiles also hold the window's first `window_size - 1` tokens and their b
    # and a rows (`GDNConfig.two_slot_conv_rows`).
    state_slots_per_seq = 1 + spec.window_size
    conv_state_elems = max(0, spec.kernel_size - 1) * spec.conv_state_dim_size
    if spec.two_slot_tiles:
        state_slots_per_seq = 1 + 3
        rows = dim_size // spec.num_lanes
        conv_rows = (spec.kernel_size - 1) * rows + (spec.window_size - 1) * (rows + 2)
        conv_state_elems = conv_rows * spec.num_lanes
    conv_state_buffer_bytes = (
        2
        * spec.tile_b
        * state_slots_per_seq
        * conv_state_elems
        * spec.carry_scratch_bytes
    )
    recurrent_state_buffer_bytes = (
        2
        * spec.tile_b
        * state_slots_per_seq
        * spec.n_v
        * spec.d_v
        * spec.d_k
        * spec.rec_state_bytes
    )

    # 3. Double-buffered output activation buffer.
    out_bytes = 2 * spec.tile_b * spec.chunk_sz * aligned_out_dim * spec.act_out_bytes

    # 4. Working carry scratch. Prefill keeps f32 copies of convolution and
    # recurrent carries for inter-tile chunking; decode mode has no carries.
    if spec.is_decode:
        scratch_bytes = 0
    else:
        scratch_conv_bytes = (
            spec.tile_b
            * max(0, spec.kernel_size - 1)
            * dim_size
            * spec.carry_scratch_bytes
        )
        scratch_recurrent_bytes = (
            spec.tile_b * spec.n_v * spec.d_v * spec.d_k * spec.carry_scratch_bytes
        )
        scratch_bytes = scratch_conv_bytes + scratch_recurrent_bytes
    if spec.per_head_windows:
        # window_tile's verify tiles: each head's f32 state, each sequence's
        # dense conv inputs (previous taps, then the window's tokens) and the
        # dense conv weights and bias (`GDNConfig.get_scratch_shape_dict`).
        scratch_bytes = (
            spec.tile_b * spec.n_v * spec.d_k * spec.d_v
            + spec.tile_b * (spec.chunk_sz + spec.kernel_size - 1) * dim_size
            + (spec.kernel_size + 1) * dim_size
        ) * spec.carry_scratch_bytes
        if spec.two_slot_ckpts:
            # The previous window's conv inputs after the start state's taps,
            # and its b / a rows.
            scratch_bytes += (
                spec.tile_b * (spec.kernel_size + spec.window_size - 2) * dim_size
                + spec.tile_b * (spec.window_size - 1) * 2 * spec.num_lanes
            ) * spec.carry_scratch_bytes

    # 5. Static weight cache references in on-chip memory.
    # Conv weight [K, dim] plus conv bias [dim] in f32; a_log [n_v] (1D
    # lane-aligned) and dt_bias ([n_v, d_k] 2D sublane-x-lane tiled for KDA,
    # or [n_v] 1D lane-aligned for GDN).
    dt_bias_elems = (
        align_to(spec.n_v, spec.num_sublanes) * aligned_d_k
        if is_kda
        else aligned_num_v_heads
    )
    weights_bytes = (spec.kernel_size + 1) * dim_size * spec.carry_scratch_bytes + (
        aligned_num_v_heads + dt_bias_elems
    ) * spec.carry_scratch_bytes

    return (
        inputs_bytes
        + conv_state_buffer_bytes
        + recurrent_state_buffer_bytes
        + out_bytes
        + scratch_bytes
        + weights_bytes
    )


def decode_tile_target(num_seqs: int, n_v: int) -> int:
    """Returns the largest candidate T with T^2 * n_v <= K * num_seqs, else 1."""
    budget = _DECODE_STEP_COST_IN_HEAD_TRANSFERS * num_seqs
    return next((t for t in DECODE_TILE_SIZES if t * t * n_v <= budget), 1)


def align_to(x: int, alignment: int) -> int:
    """Aligns an integer upward to the nearest multiple of alignment."""
    return pl.cdiv(x, alignment) * alignment


def get_vmem_estimate_bytes(
    tile_b: int,
    chunk_sz: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    act_out_bytes: int,
    rec_state_bytes: int,
    num_lanes: int,
    conv_state_dim_size: int,
    is_decode: bool = False,
    carry_scratch_bytes: int = 4,
    window_size: int = 1,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    num_sublanes: int = _DEFAULT_NUM_SUBLANES,
    window_tile: bool = False,
    two_slot_ckpts: bool = False,
) -> int:
    """Estimate total on-chip VMEM footprint in bytes for a GDN or KDA tile."""
    spec = VmemTileSpec(
        tile_b=tile_b,
        chunk_sz=chunk_sz,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        act_out_bytes=act_out_bytes,
        rec_state_bytes=rec_state_bytes,
        num_lanes=num_lanes,
        conv_state_dim_size=conv_state_dim_size,
        is_decode=is_decode,
        carry_scratch_bytes=carry_scratch_bytes,
        window_size=window_size,
        attention_mode=attention_mode,
        num_sublanes=num_sublanes,
        window_tile=window_tile,
        two_slot_ckpts=two_slot_ckpts,
    )
    declared_bytes = get_declared_vmem_bytes(spec)

    # 6. Working memory for intra-chunk recurrence and per-head projections
    # (chunk_sz is the verify window in decode) plus per-slot vector
    # temporaries and the working f32 recurrent state during decode, which
    # window_tile's tiles declare (4).
    aligned_d_k = align_to(d_k, num_lanes)
    aligned_d_v = align_to(d_v, num_lanes)
    is_kda = attention_mode == config.AttentionMode.KDA
    decode_working_recurrent_bytes = (
        tile_b * n_v * d_v * d_k * carry_scratch_bytes
        if is_decode and not spec.per_head_windows
        else 0
    )
    kda_decay_elems = _KDA_LIVE_DECAY_TENSORS * chunk_sz * aligned_d_k if is_kda else 0
    intermediate_bytes = (
        tile_b
        * (
            n_v
            * (
                5 * chunk_sz * chunk_sz
                + 3 * chunk_sz * (aligned_d_v + aligned_d_k)
                + kda_decay_elems
            )
            + num_sublanes * num_sublanes * num_lanes
        )
        * carry_scratch_bytes
    )

    return declared_bytes + decode_working_recurrent_bytes + intermediate_bytes


def calculate_decode_tile_size(
    batch_size: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    conv_state_dim_size: int,
    act_out_dtype: jnp.dtype,
    recurrent_state_dtype: jnp.dtype,
    num_lanes: int,
    vmem_capacity_limit_bytes: int,
    kernel_size: int = 4,
    window_size: int = 1,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    num_sublanes: int = _DEFAULT_NUM_SUBLANES,
    window_tile: bool = False,
    two_slot_ckpts: bool = False,
) -> int:
    """Largest decode tile whose VMEM estimate fits the limit.

    The speed optimum is decode_tile_target; this is the feasibility ceiling.

    Args:
      batch_size: Total batch size of the active decode sequence.
      n_kq: Number of key/query heads.
      n_v: Number of value heads.
      d_k: Key head dimension.
      d_v: Value head dimension.
      conv_state_dim_size: Feature dimension size for conv state.
      act_out_dtype: Data type for output activations.
      recurrent_state_dtype: Data type for recurrent state matrix.
      num_lanes: Number of lanes for TPU vector layout alignment.
      vmem_capacity_limit_bytes: Maximum allowed VMEM capacity in bytes.
      kernel_size: 1D convolution kernel window size.
      window_size: Number of state checkpoints per sequence in decode.
      attention_mode: Attention mode (GDN or KDA).
      num_sublanes: Number of sublanes for 2D TPU vector layout alignment.
      window_tile: Whether window_tile computes the verify windows where it
        fits (`GDNConfig.window_tile`).
      two_slot_ckpts: Whether verify tiles write back two-slot checkpoints
        (`GDNConfig.two_slot_ckpts`).

    Returns:
      Derived batch tile size fitting within VMEM capacity limits.
    """
    # Return a minimum valid tile size of 1 for empty or zero-length batches.
    if batch_size <= 0:
        return 1

    act_out_bytes = jnp.dtype(act_out_dtype).itemsize
    rec_state_bytes = jnp.dtype(recurrent_state_dtype).itemsize

    # Search descending power-of-2 tile candidates (up to 16) bounded by
    # batch size.
    decode_candidates = [c for c in DECODE_TILE_SIZES if c <= batch_size]
    decode_tile_size = decode_candidates[-1]

    for cand in decode_candidates:
        vmem_est = get_vmem_estimate_bytes(
            tile_b=cand,
            chunk_sz=window_size,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            act_out_bytes=act_out_bytes,
            rec_state_bytes=rec_state_bytes,
            num_lanes=num_lanes,
            conv_state_dim_size=conv_state_dim_size,
            is_decode=True,
            window_size=window_size,
            attention_mode=attention_mode,
            num_sublanes=num_sublanes,
            window_tile=window_tile,
            two_slot_ckpts=two_slot_ckpts,
        )
        if vmem_est <= vmem_capacity_limit_bytes:
            return cand

    return decode_tile_size


def calculate_mixed_tile_size(
    seq_len: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    conv_state_dim_size: int,
    act_out_dtype: jnp.dtype,
    recurrent_state_dtype: jnp.dtype,
    num_lanes: int,
    vmem_capacity_limit_bytes: int,
    kernel_size: int = 4,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    num_sublanes: int = _DEFAULT_NUM_SUBLANES,
) -> int:
    """Largest prefill chunk whose VMEM estimate fits the limit.

    Searches candidate tile sizes within maximum VMEM capacity limits.

    Args:
      seq_len: Upper bound on the longest prefill sequence, in tokens.
      n_kq: Number of key/query heads.
      n_v: Number of value heads.
      d_k: Key head dimension.
      d_v: Value head dimension.
      conv_state_dim_size: Feature dimension size for conv state.
      act_out_dtype: Data type for output activations.
      recurrent_state_dtype: Data type for recurrent state matrix.
      num_lanes: Number of lanes for TPU vector layout alignment.
      vmem_capacity_limit_bytes: Maximum allowed VMEM capacity in bytes.
      kernel_size: 1D convolution kernel window size.
      attention_mode: Attention mode (GDN or KDA).
      num_sublanes: Number of sublanes for 2D TPU vector layout alignment.

    Returns:
      Derived chunk tile size fitting within VMEM capacity limits.
    """
    # Return a minimum valid chunk size of 1 for empty or zero-length sequences.
    if seq_len <= 0:
        return 1

    act_out_bytes = jnp.dtype(act_out_dtype).itemsize
    rec_state_bytes = jnp.dtype(recurrent_state_dtype).itemsize

    # In KDA, each chunk solves O((C / B)^2) sub-blocks with per-channel [d_k]
    # gate decay. Once n_v >= HEADS_PER_GROUP fills a full sublane group,
    # C = MAX_KDA_FULL_GROUP_CHUNK saturates the intra-chunk pipeline and
    # C = 128 doubles per-token off-diagonal work.
    is_kda_full_group = (
        attention_mode == config.AttentionMode.KDA and n_v >= GDNConfig.HEADS_PER_GROUP
    )
    prefill_candidates = [
        c
        for c in MIXED_TILE_SIZES
        if c <= seq_len
        and (not is_kda_full_group or c <= GDNConfig.MAX_KDA_FULL_GROUP_CHUNK)
    ]
    mixed_tile_size = prefill_candidates[-1]
    for candidate in prefill_candidates:
        vmem_est = get_vmem_estimate_bytes(
            tile_b=1,
            chunk_sz=candidate,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            act_out_bytes=act_out_bytes,
            rec_state_bytes=rec_state_bytes,
            num_lanes=num_lanes,
            conv_state_dim_size=conv_state_dim_size,
            is_decode=False,
            attention_mode=attention_mode,
            num_sublanes=num_sublanes,
        )
        if vmem_est <= vmem_capacity_limit_bytes:
            return candidate

    return mixed_tile_size


def clip_mixed_tile_size(mixed_tile_size: int, batch_size: int) -> int:
    """Clips `mixed_tile_size` to `batch_size` and rounds down to a power of two.

    Guarantees a strictly positive (>= 1) power-of-two chunk size so
    `GDNConfig.triangular_block_size` divides the chunk even for small
    non-power-of-two token buckets or explicit tile overrides.
    """
    clipped = max(1, min(mixed_tile_size, batch_size))
    return 1 << (clipped.bit_length() - 1)


def get_tile_sizes(
    batch_size: int,
    num_seqs: int,
    padded_batch_size: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    conv_state_dim_size: int,
    act_out_dtype: jnp.dtype,
    recurrent_state_dtype: jnp.dtype,
    num_lanes: int,
    decode_vmem_limit_bytes: int,
    mixed_vmem_limit_bytes: int,
    window_size: int = 1,
    decode_tile_size: int | None = None,
    mixed_tile_size: int | None = None,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    num_sublanes: int = _DEFAULT_NUM_SUBLANES,
    window_tile: bool = False,
    two_slot_ckpts: bool = False,
) -> tuple[int, int]:
    """Derive decode and mixed tile sizes within each kernel's VMEM limit.

    The decode kernel holds window_size (num_spec_tokens + 1) state checkpoints
    per slot and compiles with decode_vmem_limit_bytes; the prefill/mixed kernel
    compiles with window_size = 1 under mixed_vmem_limit_bytes. The returned
    mixed tile size is clipped to batch_size and rounded down to a power of two.

    Args:
      batch_size: Total unpadded token count in the batch.
      num_seqs: Total number of sequence slots.
      padded_batch_size: Padded token count in the batch.
      n_kq: Number of key/query heads.
      n_v: Number of value heads.
      d_k: Key head dimension.
      d_v: Value head dimension.
      kernel_size: 1D convolution kernel window size.
      conv_state_dim_size: Feature dimension size for conv state.
      act_out_dtype: Data type for output activations.
      recurrent_state_dtype: Data type for recurrent state matrix.
      num_lanes: Number of lanes for TPU vector layout alignment.
      decode_vmem_limit_bytes: Maximum VMEM capacity in bytes for decode.
      mixed_vmem_limit_bytes: Maximum VMEM capacity in bytes for prefill/mixed.
      window_size: Number of state checkpoints per sequence in decode.
      decode_tile_size: Explicit decode sequence tile size override, if provided.
      mixed_tile_size: Explicit prefill/mixed chunk size override, if provided
        (clipped to batch_size and rounded down to a power of two).
      attention_mode: Attention mode (GDN or KDA).
      num_sublanes: Number of sublanes for 2D TPU vector layout alignment.
      window_tile: Whether window_tile computes the verify windows where it
        fits (`GDNConfig.window_tile`).
      two_slot_ckpts: Whether verify tiles write back two-slot checkpoints
        (`GDNConfig.two_slot_ckpts`).

    Returns:
      Tuple of (decode_tile_size, mixed_tile_size).
    """
    # A batch of padded_batch_size tokens spans at most padded_batch_size
    # active sequences even when num_seqs reflects a larger static slot table.
    active_num_seqs = max(1, min(padded_batch_size, num_seqs))
    if decode_tile_size is None or decode_tile_size <= 0:
        vmem_fit = calculate_decode_tile_size(
            batch_size=active_num_seqs,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            conv_state_dim_size=conv_state_dim_size,
            act_out_dtype=act_out_dtype,
            recurrent_state_dtype=recurrent_state_dtype,
            num_lanes=num_lanes,
            vmem_capacity_limit_bytes=decode_vmem_limit_bytes,
            kernel_size=kernel_size,
            window_size=window_size,
            attention_mode=attention_mode,
            num_sublanes=num_sublanes,
            window_tile=window_tile,
            two_slot_ckpts=two_slot_ckpts,
        )
        decode_tile_size = min(decode_tile_target(active_num_seqs, n_v), vmem_fit)

    if mixed_tile_size is None or mixed_tile_size <= 0:
        # Size C from the token bucket: a static (B, N, W) shape cannot tell a
        # decode step from a prefill, and an empty PER_SEQ launch costs the
        # same at any C.
        mixed_tile_size = calculate_mixed_tile_size(
            seq_len=batch_size,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            conv_state_dim_size=conv_state_dim_size,
            act_out_dtype=act_out_dtype,
            recurrent_state_dtype=recurrent_state_dtype,
            num_lanes=num_lanes,
            vmem_capacity_limit_bytes=mixed_vmem_limit_bytes,
            kernel_size=kernel_size,
            attention_mode=attention_mode,
            num_sublanes=num_sublanes,
        )

    # Guarantee strictly positive tile sizes (>= 1) for Pallas grid compilation,
    # keeping mixed_tile_size a power of two so triangular_block_size divides it.
    decode_tile_size = max(1, min(decode_tile_size, padded_batch_size))
    mixed_tile_size = clip_mixed_tile_size(mixed_tile_size, batch_size)
    return decode_tile_size, mixed_tile_size
