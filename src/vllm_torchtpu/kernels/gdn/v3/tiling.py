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

import dataclasses
import math

import jax.numpy as jnp
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels.gdn.v3 import config
from vllm_torchtpu.kernels.gdn.v3 import recurrent_state as recurrent_state_lib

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
    recurrent_state_slot_bytes: int | None = None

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
            recurrent_state_slot_bytes=recurrent_state_lib.slot_bytes(
                cfg.state_format, cfg.num_v_heads, cfg.kq_head_dim, cfg.v_head_dim
            ),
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
    # `window_size` checkpoints per sequence (`1 + window_size` slots/buffer).
    state_slots_per_seq = 1 + spec.window_size
    conv_state_buffer_bytes = (
        2
        * spec.tile_b
        * state_slots_per_seq
        * max(0, spec.kernel_size - 1)
        * spec.conv_state_dim_size
        * spec.carry_scratch_bytes
    )
    rec_slot_bytes = (
        spec.n_v * spec.d_v * spec.d_k * spec.rec_state_bytes
        if spec.recurrent_state_slot_bytes is None
        else spec.recurrent_state_slot_bytes
    )
    recurrent_state_buffer_bytes = (
        2 * spec.tile_b * state_slots_per_seq * rec_slot_bytes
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


# In a mixed batch, use C = 128 only if at least 256 prefill tokens (two
# 128-token chunks) remain once every other active slot is assumed to be a
# decode or verify window. Bigger chunks amortize per-chunk setup, but each
# prefill sequence pads up to a whole chunk; below 256 prefill tokens, that
# ragged-tail padding outweighs the setup saving.
_MIN_MIXED_PREFILL_TOKENS = 256
_CAPPED_MIXED_TILE_SIZE = 64


def _has_prefill_tokens(
    batch_size: int, active_num_seqs: int, window_size: int
) -> bool:
    """Whether a batch holds more tokens than `active_num_seqs` decode windows.

    A pure decode or speculative-verify bucket gives every sequence at most
    `window_size` tokens (1 for decode, `num_spec_tokens + 1` for verify), so
    its token count is at most `active_num_seqs * window_size`. Any token
    beyond that must belong to a sequence being prefilled, which is the only
    kind of sequence the chunked `PER_SEQ` path pads up to a whole chunk.
    """
    return batch_size > active_num_seqs * window_size


def _min_prefill_tokens_in_batch(
    batch_size: int, active_num_seqs: int, window_size: int
) -> int:
    """Lower bound on the prefill tokens of a mixed batch.

    The slot table says how many sequences are active, not which are prefills.
    In the worst case for padding, all but one of them are decode or verify
    windows, so at least `batch_size - (active_num_seqs - 1) * window_size`
    tokens belong to prefills.
    """
    return batch_size - (active_num_seqs - 1) * window_size


def mixed_tile_target(
    batch_size: int,
    active_num_seqs: int,
    window_size: int = 1,
) -> int:
    """Returns the speed-optimal upper bound (64 or 128) on the mixed chunk size.

    `calculate_mixed_tile_size` only checks whether a chunk fits in VMEM. On
    fragmented mixed steps, up to `active_num_seqs - 1` slots hold
    `window_size`-token decodes, leaving
    `batch_size - (active_num_seqs - 1) * window_size` prefill tokens; below
    256 of them, 128-token ragged-tail padding costs more than the per-chunk
    overhead it saves, so this caps the chunk at 64.

    Single-sequence prefills and pure decode/verify buckets (no prefill tokens,
    see `_has_prefill_tokens`) are left uncapped at 128.

    Args:
        batch_size: Token count of the compiled batch bucket (`qkv.shape[0]`),
            which the caller has already padded; not the number of live tokens.
        active_num_seqs: Upper bound on active sequences in the batch.
        window_size: Tokens per decode or speculative-verify sequence.

    Returns:
        Upper bound on the prefill/mixed chunk size (64 or 128).
    """
    max_chunk = MIXED_TILE_SIZES[0]

    # Only a batch with more than one active sequence and at least one prefill
    # token can be fragmented; a single prefill or pure decode/verify bucket
    # cannot.
    if active_num_seqs > 1 and _has_prefill_tokens(
        batch_size, active_num_seqs, window_size
    ):
        effective_prefill_tokens = _min_prefill_tokens_in_batch(
            batch_size, active_num_seqs, window_size
        )
        if effective_prefill_tokens < _MIN_MIXED_PREFILL_TOKENS:
            return _CAPPED_MIXED_TILE_SIZE

    return max_chunk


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
    recurrent_state_slot_bytes: int | None = None,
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
        recurrent_state_slot_bytes=recurrent_state_slot_bytes,
    )
    declared_bytes = get_declared_vmem_bytes(spec)

    # 6. Working memory for intra-chunk recurrence and per-head projections
    # (chunk_sz is the verify window in decode) plus per-slot vector
    # temporaries and the working f32 recurrent state during decode.
    aligned_d_k = align_to(d_k, num_lanes)
    aligned_d_v = align_to(d_v, num_lanes)
    is_kda = attention_mode == config.AttentionMode.KDA
    decode_working_recurrent_bytes = (
        tile_b * n_v * d_v * d_k * carry_scratch_bytes if is_decode else 0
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


def fits_qkv_pad_scratch(
    cfg: config.GDNConfig,
    qpad_shape: tuple[int, int, int, int],
    vmem_limit_bytes: int,
    num_lanes: int,
) -> bool:
    """Returns whether chunked GDN prefill has VMEM headroom for padding.

    Args:
        cfg: Chunked prefill GDN configuration.
        qpad_shape: Candidate float32 odd-column scratch shape from
            `GDNConfig.qkv_pad_scratch_shape`.
        vmem_limit_bytes: Target per-core VMEM budget in bytes.
        num_lanes: TPU vector lane count.
    """
    qpad_bytes = math.prod(qpad_shape) * 4
    vmem_est = get_vmem_estimate_bytes(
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
        conv_state_dim_size=cfg.dim_size,
        is_decode=False,
        window_size=cfg.window_size,
        recurrent_state_slot_bytes=recurrent_state_lib.slot_bytes(
            cfg.state_format, cfg.num_v_heads, cfg.kq_head_dim, cfg.v_head_dim
        ),
    )
    # Sequential chunked prefill keeps one f32 working state live alongside
    # `carry_recurrent_scratch_ref`; block doubling streams heads instead of
    # holding a full extra working state, so only sequential needs that margin.
    working_state_bytes = (
        0
        if cfg.use_block_doubling
        else cfg.seq_tile_size * cfg.num_v_heads * cfg.kq_head_dim * cfg.v_head_dim * 4
    )
    return vmem_est + working_state_bytes + qpad_bytes <= vmem_limit_bytes


def _resolve_slot_bytes(
    recurrent_state_format: config.RecurrentStateFormat | str | None,
    n_v: int,
    d_k: int,
    d_v: int,
) -> int | None:
    """Returns stored bytes per sequence slot when a state format is set."""
    if recurrent_state_format is None:
        return None
    fmt = recurrent_state_lib.resolve_format(recurrent_state_format)
    return recurrent_state_lib.slot_bytes(fmt, n_v, d_k, d_v)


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
    recurrent_state_format: config.RecurrentStateFormat | str | None = None,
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
      recurrent_state_format: Optional packed recurrent-state format (`"f32"`,
        `"bf16"`, or `"fp8"`); overrides `recurrent_state_dtype` sizing when set.

    Returns:
      Derived batch tile size fitting within VMEM capacity limits.
    """
    # Return a minimum valid tile size of 1 for empty or zero-length batches.
    if batch_size <= 0:
        return 1

    act_out_bytes = jnp.dtype(act_out_dtype).itemsize
    rec_state_bytes = jnp.dtype(recurrent_state_dtype).itemsize
    rec_slot_bytes = _resolve_slot_bytes(recurrent_state_format, n_v, d_k, d_v)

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
            recurrent_state_slot_bytes=rec_slot_bytes,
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
    recurrent_state_format: config.RecurrentStateFormat | str | None = None,
) -> int:
    """Largest prefill chunk whose VMEM estimate fits the limit.

    The speed optimum is mixed_tile_target; this is the feasibility ceiling.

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
      recurrent_state_format: Optional packed recurrent-state format (`"f32"`,
        `"bf16"`, or `"fp8"`); overrides `recurrent_state_dtype` sizing when set.

    Returns:
      Derived chunk tile size fitting within VMEM capacity limits.
    """
    # Return a minimum valid chunk size of 1 for empty or zero-length sequences.
    if seq_len <= 0:
        return 1

    act_out_bytes = jnp.dtype(act_out_dtype).itemsize
    rec_state_bytes = jnp.dtype(recurrent_state_dtype).itemsize
    rec_slot_bytes = _resolve_slot_bytes(recurrent_state_format, n_v, d_k, d_v)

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
            recurrent_state_slot_bytes=rec_slot_bytes,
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
    recurrent_state_format: config.RecurrentStateFormat | str | None = None,
) -> tuple[int, int]:
    """Derive decode and mixed tile sizes within each kernel's VMEM limit.

    The decode kernel holds window_size (num_spec_tokens + 1) state checkpoints
    per slot and compiles with decode_vmem_limit_bytes; the prefill/mixed kernel
    compiles with window_size = 1 under mixed_vmem_limit_bytes. The returned
    mixed tile size is clipped to batch_size and rounded down to a power of two.

    Args:
      batch_size: Token count of the compiled batch bucket (`qkv.shape[0]`).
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
      recurrent_state_format: Optional packed recurrent-state format (`"f32"`,
        `"bf16"`, or `"fp8"`); overrides `recurrent_state_dtype` sizing when set.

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
            recurrent_state_format=recurrent_state_format,
        )
        decode_tile_size = min(decode_tile_target(active_num_seqs, n_v), vmem_fit)

    if mixed_tile_size is None or mixed_tile_size <= 0:
        # Take the smaller of the largest chunk that fits in VMEM
        # (`calculate_mixed_tile_size`) and the speed-optimal chunk bound
        # (`mixed_tile_target`), mirroring `decode_tile_size` above. When
        # `num_seqs` is a static slot capacity (e.g., DCP=4), `mixed_tile_target`
        # only caps down to 64 and skips `padded_batch_size <= active_num_seqs *
        # window_size`.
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
            attention_mode=attention_mode,
            num_sublanes=num_sublanes,
            recurrent_state_format=recurrent_state_format,
        )
        mixed_tile_size = min(
            mixed_tile_target(
                batch_size=padded_batch_size,
                active_num_seqs=active_num_seqs,
                window_size=window_size,
            ),
            vmem_fit,
        )

    # Guarantee strictly positive tile sizes (>= 1) for Pallas grid compilation,
    # keeping mixed_tile_size a power of two so triangular_block_size divides it.
    decode_tile_size = max(1, min(decode_tile_size, padded_batch_size))
    mixed_tile_size = clip_mixed_tile_size(mixed_tile_size, batch_size)
    return decode_tile_size, mixed_tile_size
