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
# Provenance: copied from src/vllm_torchtpu/kernels/gdn/v3/tiling.py at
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
# ==============================================================================

"""Dynamic tiling heuristics and VMEM memory estimation for Fused Conv1D-GDN."""

import math

import jax.numpy as jnp
from jax.experimental import pallas as pl

from vllm_torchtpu.models.qwen4_exp.experimental import envs

# Cap decode tiles at 16 sequences: larger tiles increase per-slot state DMA
# descriptors and register spills without reducing per-slot compute.
DECODE_TILE_SIZES = (16, 8, 4, 2, 1)
MIXED_TILE_SIZES = (128, 64, 32, 16, 8, 4, 2, 1)

# Decode step-vs-transfer balance. Each grid step pays a fixed pipeline
# overhead across (num_seqs / T) steps, while the unoverlapped first state
# fetch and last write-back scale with T * n_v. Balancing those terms gives
# T^2 * n_v <= K * num_seqs, where K is the step overhead in per-head state
# transfers.
_DECODE_STEP_COST_IN_HEAD_TRANSFERS = 16

# Extra VMEM per qkv column of a PER_SEQ tile when qkv streams as 2D bf16 rows
# (GDNConfig.qkv_2d) rather than f32 rows. Measured on the Qwen3.5 branch for
# TPU7x (AOT compile) as the smallest vmem_limit_bytes that compiles, dense and
# pooled states, dim 1536 to 12288, chunks 32 to 128: 68 to 136 bytes per
# column, the maximum at dim 12288. 64 of them are the two 16-row DMA tails of
# the double-buffered bf16 tile.
_QKV_2D_PER_SEQ_EXTRA_BYTES_PER_COLUMN = 136


def decode_tile_target(num_seqs: int, n_v: int) -> int:
    """Returns the largest candidate T with T^2 * n_v <= K * num_seqs, else 1."""
    budget = _DECODE_STEP_COST_IN_HEAD_TRANSFERS * num_seqs
    return next((t for t in DECODE_TILE_SIZES if t * t * n_v <= budget), 1)


def align_to(x: int, alignment: int) -> int:
    """Aligns an integer upward to the nearest multiple of alignment."""
    return pl.cdiv(x, alignment) * alignment


def resolve_prefill_vhead_tile(
    n_kq: int,
    n_v: int,
    requested: int = 0,
    auto_safe: bool = False,
) -> int:
    """Returns a sublane- and KQ-group-aligned prefill V-head tile `< n_v`, or 0.

    Each sub-group must hold a positive multiple of `v_per_kq = n_v // n_kq`
    value heads and a multiple of 8 value heads (the sublane axis of
    `out_slot_ref`), and divide `n_v` evenly.
    """
    if n_kq <= 0 or n_v <= 0 or n_v % n_kq != 0:
        return 0
    unit = math.lcm(n_v // n_kq, 8)
    valid = [
        cand
        for cand in range(unit, n_v, unit)
        if n_v % cand == 0
    ]
    if not valid:
        return 0
    if requested > 0:
        le = [c for c in valid if c <= requested]
        return le[-1] if le else valid[0]
    if auto_safe and n_v > 16:
        target = min(n_v // 2, 24)
        le = [c for c in valid if c <= target]
        return le[-1] if le else valid[0]
    return 0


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
    qkv_2d: bool = False,
    vhead_tile: int = 0,
) -> int:
    """Estimates total on-chip VMEM footprint in bytes for a GDN tile."""
    aligned_num_v_heads = align_to(n_v, num_lanes)
    aligned_d_k = align_to(d_k, num_lanes)
    aligned_d_v = align_to(d_v, num_lanes)
    dim_size = align_to(2 * n_kq * d_k + n_v * d_v, num_lanes)
    aligned_out_dim = align_to(n_v * d_v, num_lanes)

    # 1. Double-buffered input activation buffers (QKV, A, B), upcast to float32.
    qkv_bytes = 2 * (tile_b * chunk_sz * dim_size * carry_scratch_bytes)
    if qkv_2d and not is_decode:
        qkv_bytes += tile_b * dim_size * _QKV_2D_PER_SEQ_EXTRA_BYTES_PER_COLUMN
    b_bytes = 2 * (tile_b * chunk_sz * aligned_num_v_heads * carry_scratch_bytes)
    a_bytes = 2 * (tile_b * chunk_sz * aligned_num_v_heads * carry_scratch_bytes)

    # 2. Double-buffered state cache buffers (convolution and recurrent states).
    # Input state windows hold 1 state per sequence; output state windows hold
    # `window_size` checkpoints per sequence, giving `1 + window_size` state
    # slots per sequence per buffer.
    state_slots_per_seq = 1 + window_size
    conv_state_buffer_bytes = 2 * (
        tile_b
        * state_slots_per_seq
        * max(0, kernel_size - 1)
        * conv_state_dim_size
        * carry_scratch_bytes
    )
    recurrent_state_buffer_bytes = 2 * (
        tile_b * state_slots_per_seq * n_v * d_v * d_k * rec_state_bytes
    )

    # 3. Double-buffered output activation buffer.
    out_bytes = 2 * (tile_b * chunk_sz * aligned_out_dim * act_out_bytes)

    # 4. Working state. Both modes keep one f32 copy of the recurrent state
    # alongside the double-buffered state windows; prefill also keeps the
    # convolution carry.
    scratch_recurrent_bytes = tile_b * n_v * d_v * d_k * carry_scratch_bytes
    if is_decode:
        scratch_conv_bytes = 0
    else:
        scratch_conv_bytes = (
            tile_b * max(0, kernel_size - 1) * dim_size * carry_scratch_bytes
        )

    # 5. Static weight cache references in on-chip memory.
    # Conv weight [K, dim] plus conv bias [dim] in f32; a_log and dt_bias.
    weights_bytes = ((kernel_size + 1) * dim_size * carry_scratch_bytes) + (
        aligned_num_v_heads * 8
    )

    # 6. Working memory for intra-chunk recurrence and per-head projections
    # (chunk_sz is the verify window in decode) plus per-slot vector
    # temporaries.
    eff_n_v = (
        vhead_tile
        if (not is_decode and 0 < vhead_tile < n_v)
        else n_v
    )
    intermediate_bytes = (
        tile_b
        * (
            eff_n_v
            * (5 * chunk_sz * chunk_sz + 3 * chunk_sz * (aligned_d_v + aligned_d_k))
            + 8 * 8 * num_lanes
        )
        * carry_scratch_bytes
    )

    return (
        qkv_bytes
        + b_bytes
        + a_bytes
        + conv_state_buffer_bytes
        + recurrent_state_buffer_bytes
        + out_bytes
        + scratch_conv_bytes
        + scratch_recurrent_bytes
        + weights_bytes
        + intermediate_bytes
    )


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
    qkv_2d: bool = False,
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

    Returns:
      Derived chunk tile size fitting within VMEM capacity limits.
    """
    # Return a minimum valid chunk size of 1 for empty or zero-length sequences.
    if seq_len <= 0:
        return 1

    act_out_bytes = jnp.dtype(act_out_dtype).itemsize
    rec_state_bytes = jnp.dtype(recurrent_state_dtype).itemsize

    vhead_tile = 0
    if envs.VLLM_TPU_GDN_PAIR_VMEM_SAFE or envs.VLLM_TPU_GDN_PREFILL_VHEAD_TILE > 0:
        vhead_tile = resolve_prefill_vhead_tile(
            n_kq,
            n_v,
            requested=envs.VLLM_TPU_GDN_PREFILL_VHEAD_TILE,
            auto_safe=envs.VLLM_TPU_GDN_PAIR_VMEM_SAFE,
        )

    # Select the largest candidate chunk (up to 128 tokens) that fits in VMEM.
    prefill_candidates = [c for c in MIXED_TILE_SIZES if c <= seq_len]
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
            qkv_2d=qkv_2d,
            vhead_tile=vhead_tile,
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
    qkv_2d: bool = False,
) -> tuple[int, int]:
    """Derives decode and mixed tile sizes within each kernel's VMEM limit.

    The decode kernel holds window_size (num_spec_tokens + 1) state checkpoints
    per slot and compiles with decode_vmem_limit_bytes; the prefill/mixed kernel
    compiles with window_size = 1 under mixed_vmem_limit_bytes.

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
        mixed_tile_size: Explicit prefill/mixed chunk size override, if provided.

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
        )
        decode_tile_size = min(decode_tile_target(active_num_seqs, n_v), vmem_fit)

    if mixed_tile_size is None or mixed_tile_size <= 0:
        # Size the prefill/mixed chunk from batch_size rather than comparing
        # against num_seqs * window_size, because num_seqs can be a static slot
        # capacity (such as under DCP=4) when a single prefill occupies the bucket.
        vmem_fit = calculate_mixed_tile_size(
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
            qkv_2d=qkv_2d,
        )
        mixed_tile_size = vmem_fit

    # Guarantee strictly positive tile sizes (>= 1) for Pallas grid compilation,
    # keeping mixed_tile_size a power of two so triangular_block_size divides it.
    decode_tile_size = max(1, min(decode_tile_size, padded_batch_size))
    mixed_tile_size = clip_mixed_tile_size(mixed_tile_size, batch_size)
    return decode_tile_size, mixed_tile_size
