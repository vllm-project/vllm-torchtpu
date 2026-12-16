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
import os
from collections.abc import Callable
from typing import cast

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.experimental.batched_rpa import (
    bref_override,
    configs,
    flash_attention,
    pipeline,
    schedule,
    stitch_utils,
    utils,
)


def _skip_empty_init_enabled() -> bool:
    """Opt-in TPU_BATCHED_RPA_SKIP_EMPTY_INIT (default off, read at trace time).

    When on, a pass whose schedule has zero steps skips the kernel's VMEM
    prologue (scratch -inf / zero fills and Q / KV window zeroing) entirely.
    Outputs are bit-identical: with zero steps no HBM write happens either way.
    """
    return os.environ.get("TPU_BATCHED_RPA_SKIP_EMPTY_INIT", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def strided_load_bkv(
    kv_in_vref: jax.Ref,
    b_idx: int,
    start: int,
    valid_mask: jax.Array | None = None,
    *,
    cfgs: configs.RpaConfigs,
) -> list[tuple[jax.Array, jax.Array]]:
    assert start % cfgs.serve.packing_kv == 0
    start //= cfgs.serve.packing_kv
    kv_u32_ref = kv_in_vref.at[b_idx].bitcast(jnp.uint32)
    kv_ref = kv_u32_ref.reshape(-1, cfgs.aligned_kv_head_dim)

    # kv_ref must be annotated with no_hazard_no_deps so XLA knows not to add a
    # dependency between the HBM->VMEM DMA copy-in from stage n - 1 and the vld
    # instructions for matmuls at stage n.
    kv_ref = pltpu.annotate(kv_ref, no_hazard_no_deps=True)

    if cfgs.serve.packing_kv == 1:
        k = utils.strided_load(
            kv_ref,
            start,
            cfgs.bkv_sz * cfgs.bkv_stride,
            cfgs.bkv_stride,
            dtype=cfgs.serve.dtype_kv,
        )
        v = utils.strided_load(
            kv_ref,
            start + 1,
            cfgs.bkv_sz * cfgs.bkv_stride,
            cfgs.bkv_stride,
            dtype=cfgs.serve.dtype_kv,
        )
        if valid_mask is not None:
            v = jnp.where(valid_mask, v, jnp.zeros_like(v))
        return [(k, v)]

    kv = utils.strided_load(
        kv_ref, start, cfgs.bkv_sz * cfgs.bkv_stride, cfgs.bkv_stride
    )
    if valid_mask is not None:
        kv = jnp.where(valid_mask, kv, jnp.zeros_like(kv))
    bitwidth = jax.dtypes.itemsize_bits(cfgs.serve.dtype_kv)

    return utils.convert_to_target_bitwidth(
        kv, target_bitwidth=bitwidth, kv_dtype=cfgs.serve.dtype_kv
    )


def calculate_and_store_out(
    step_idx: jax.Array,
    schedule_ref: schedule.RpaSchedule,
    acc_list: jax.Array,
    l_list: jax.Array,
    m_list: jax.Array,
    o_vref: jax.Ref,
    lse_o_vref: jax.Ref | None,
    *,
    cfgs: configs.RpaConfigs,
):
    def _accum(b_idx: int | jax.Array, batch_acc: jax.Array, batch_l: jax.Array):
        batch_l = utils.broadcast_minor(batch_l, batch_acc.shape)

        if (
            cfgs.serve.dtype_out == jnp.float32
            or cfgs.serve.dtype_out == batch_l.dtype == jnp.bfloat16
        ):
            result = lax.div(batch_acc, batch_l)
        else:
            result = batch_acc * pl.reciprocal(batch_l, approx=True)
        out = result.astype(cfgs.serve.dtype_out)

        o_u32_vref = o_vref.at[b_idx].bitcast(jnp.uint32)
        out_ref = o_u32_vref.reshape(-1, cfgs.aligned_q_head_dim)
        pad_width = [[0, 0] for _ in range(out.ndim)]
        pad_width[-1][-1] = cfgs.aligned_q_head_dim - cfgs.compute_kv_head_dim
        out = jnp.pad(out, pad_width, constant_values=0)
        out = pltpu.bitcast(out, out_ref.dtype).reshape(out_ref.shape)
        utils.strided_store(out_ref, 0, out_ref.shape[0], 1, out)

    def _stage_lse(b_idx: int, batch_m: jax.Array, batch_l: jax.Array):
        assert lse_o_vref is not None
        lse_val = batch_m + jnp.log(jnp.maximum(batch_l, 1e-9))
        lse_u32 = lse_o_vref.at[b_idx].bitcast(jnp.uint32)
        lse_ref = lse_u32.reshape(-1, lse_o_vref.shape[-1])
        lse_val = pltpu.bitcast(
            lse_val.astype(cfgs.serve.dtype_out), jnp.uint32
        ).reshape(lse_ref.shape)
        utils.strided_store(lse_ref, 0, lse_ref.shape[0], 1, lse_val)

    if cfgs.fuse_accum:
        for b in range(cfgs.batch_size):
            _accum(b, acc_list[b], l_list[b])
    else:
        # Adding a conditional causes a scheduling barrier. In prefill, we often
        # use small block sizes, so it's not worth executing the accumulation
        # on every block. In decode, because of the large block sizes / and or
        # batch sizes, we almost always use accumulation on every block. Please
        # tune `fuse_accum` for your use case.
        for b in range(cfgs.batch_size):
            is_last_k = schedule_ref.is_last_k[step_idx, b] == 1
            acc_val = acc_list[b]
            l_val = l_list[b]
            accum_named_call = jax.named_call(_accum, name=f"accum_{b}")
            jax.lax.cond(
                is_last_k, accum_named_call, lambda *_: None, b, acc_val, l_val
            )

    if cfgs.serve.return_lse:
        for b in range(cfgs.batch_size):
            is_last_k = schedule_ref.is_last_k[step_idx, b] == 1
            m_val = m_list[b]
            l_val = l_list[b]
            jax.lax.cond(is_last_k, _stage_lse, lambda *_: None, b, m_val, l_val)


def get_scale_factors(
    k: jax.Array,
    v: jax.Array,
    *,
    cfgs: configs.RpaConfigs,
):
    if not cfgs.serve.per_token_scale:
        return k, v, cfgs.serve.scale_k, cfgs.serve.scale_v

    b = k.shape[0]
    num_heads = k.shape[1]
    # Number of scale channels in VMEM is determined by the scale factor bitwidth
    # and the VMEM kv bitwidth (k.dtype). However, we cannot use the
    # scale_channels configs.py member variable because of the case of unpacking
    # uint8_t to fp4_e2m1fn.
    if cfgs.serve.per_token_scale_dtype is None:
        scale_channels = 0
    else:
        scale_bits = jax.dtypes.itemsize_bits(cfgs.serve.per_token_scale_dtype)
        kv_bits = jax.dtypes.itemsize_bits(k.dtype)
        scale_channels = max(1, scale_bits // kv_bits)

    # Extract multi-channel scale factor slices from the trailing sublanes
    k_scale_slice = k[
        :, :, cfgs.model.head_dim : cfgs.model.head_dim + scale_channels, :
    ]
    v_scale_slice = v[
        :, :, cfgs.model.head_dim : cfgs.model.head_dim + scale_channels, :
    ]

    # If there are multiple scale channels, pltpu.bitcast operates on the
    # second to last dimension, which is the head dimension, which is the same
    # as the scale_channels dimension, so this works out of the box.
    if scale_channels > 1:
        assert cfgs.serve.per_token_scale_dtype is not None
        k_scale = pltpu.bitcast(k_scale_slice, cfgs.serve.per_token_scale_dtype)
        v_scale = pltpu.bitcast(v_scale_slice, cfgs.serve.per_token_scale_dtype)

    # If there is only one scale channel, just change dtype to the scale dtype.
    else:
        k_scale = k_scale_slice.astype(cfgs.serve.per_token_scale_dtype)
        v_scale = v_scale_slice.astype(cfgs.serve.per_token_scale_dtype)

    # In QK multiplication, we always scale after the qk matmul, so we can
    # unify per-token and per-tensor scaling by broadcasting the scale factor
    # to the head dimension outside of the flash attention kernel.
    s_dim = k.shape[-1]
    k_scale = k_scale.reshape(b, num_heads, s_dim)
    # To match the accumulation dtype of qk.
    k_scale = k_scale.astype(jnp.float32)
    # Add a new dimension for the head dimension.
    k_scale = k_scale[:, :, jnp.newaxis, :]

    # In PV multiplication, we scale the p rather than the pv for per-token
    # scaling (as it is mathematically necessary to scale before the matmul for
    # per-token scaling) so we can NOT unify per-token and per-tensor scaling,
    # so we broadcast the scale factor along the head dimension inside the
    # flash attention kernel itself and do not do so here.
    v_scale = v_scale.reshape(b, num_heads, s_dim)

    k = k[:, :, : cfgs.compute_kv_head_dim, :]
    v = v[:, :, : cfgs.compute_kv_head_dim, :]

    return k, v, k_scale, v_scale


# The `pl.when` region in `rpa_body` is a basic block boundary, so splitting
# these keeps the mask arithmetic isolated to the bodies that need it.
@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class StitchMetadata:
    """Scalars needed to merge newly arrived KV into the cached KV window."""

    bkv_sz_frm_cache: list[jax.Array]
    bkv_sz_frm_new: list[jax.Array]
    new_kv_len_start: list[jax.Array]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ComputeMetadata:
    """Scalars needed to build the QK mask, but not needed by the stitch."""

    causal_offset: list[jax.Array]
    local_k_start: list[jax.Array] | None = None
    local_k_end: list[jax.Array] | None = None


def _compute_valid_kv_mask(
    token: jax.Array,
    b_idx: int,
    stitch_meta: StitchMetadata,
    step_meta: ComputeMetadata,
) -> jax.Array:
    """Builds a boolean mask for valid token slices before PV."""
    # PV reduces over the whole tile: zero probabilities do not isolate NaNs
    # from stale VMEM or another request in a fetched new-KV page.
    valid = token < (
        stitch_meta.bkv_sz_frm_cache[b_idx] + stitch_meta.bkv_sz_frm_new[b_idx]
    )
    if step_meta.local_k_start is not None:
        valid &= token >= step_meta.local_k_start[b_idx]
    if step_meta.local_k_end is not None:
        valid &= token < step_meta.local_k_end[b_idx]
    return valid


def _is_interior_step(
    stitch_meta: StitchMetadata,
    step_meta: ComputeMetadata,
    cfgs: configs.RpaConfigs,
) -> jax.Array:
    """Return scalar True iff every batch lane in this step is strictly interior.

    When True, for every b_idx in [0, cfgs.batch_size):
    - Every KV position in [0, cfgs.bkv_sz) is valid and inside the active
      attention scope (and no lane is an s_idx == -1 padding slot, since invalid
      slots have bkv_sz_frm_cache == bkv_sz_frm_new == 0 < cfgs.bkv_sz), so
      ``_compute_valid_kv_mask`` is identically all-True.
    - Every (q, k) pair across all bq_start chunks in [0, cfgs.bq_sz) satisfies
      causal (q >= k), sliding window (q - k < sliding_window), and attention
      scope ([local_k_start, local_k_end)), so ``generate_mask`` is identically
      all-True.
    """
    is_interior = jnp.asarray(True)
    for b_idx in range(cfgs.batch_size):
        valid_len = (
            stitch_meta.bkv_sz_frm_cache[b_idx]
            + stitch_meta.bkv_sz_frm_new[b_idx]
        )
        lane_ok = valid_len >= cfgs.bkv_sz
        # Causal: min(q_iota - kv_iota) = -(bkv_sz - 1) >= causal_offset - bq_start.
        # Most restrictive bq_start is 0 => causal_offset + bkv_sz - 1 <= 0.
        lane_ok = jnp.logical_and(
            lane_ok, step_meta.causal_offset[b_idx] + cfgs.bkv_sz - 1 <= 0
        )
        if (sliding_window := cfgs.model.sliding_window) is not None:
            # Sliding window: max(q_iota - kv_iota) < sliding_window + causal_offset - bq_start.
            # Most restrictive bq_end is cfgs.bq_sz => bq_sz - 1 < sliding_window + causal_offset.
            lane_ok = jnp.logical_and(
                lane_ok,
                (cfgs.bq_sz - 1) < sliding_window + step_meta.causal_offset[b_idx],
            )
        if step_meta.local_k_start is not None:
            lane_ok = jnp.logical_and(
                lane_ok, step_meta.local_k_start[b_idx] <= 0
            )
        if step_meta.local_k_end is not None:
            lane_ok = jnp.logical_and(
                lane_ok, step_meta.local_k_end[b_idx] >= cfgs.bkv_sz
            )
        is_interior = jnp.logical_and(is_interior, lane_ok)
    return is_interior


def _can_use_zero_spill_stream(cfgs: configs.RpaConfigs) -> bool:
    """True when pure-unrolled zero-spill streaming is active.

    Applies to ``SEQ_ALONG_LANE`` non-subtile paths (``+0`` new ``scf.for``
    loops, ``bkv_c_sz == bkv_sz``) without per-token KV scales, eliminating the
    bulk ``q`` (512V), ``k_b``/``v_b`` (2048-4980V), ``prev_p`` (1024V),
    ``stitch_results`` (B*stitch), and ``acc_new_list`` VREG spills at 0-ULP.
    """
    zss = cfgs.serve.zero_spill_stream
    if isinstance(zss, str):
        mode_s = zss.strip().lower()
        if mode_s in ("", "0", "false", "no", "off"):
            return False
        if mode_s in ("decode", "dec") and cfgs.mode != configs.RpaCase.DECODE:
            return False
        if mode_s in ("prefill", "pre", "mixed") and cfgs.mode == configs.RpaCase.DECODE:
            return False
    elif not zss:
        return False
    return (
        cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE
        and not cfgs.serve.per_token_scale
        and not (
            cfgs.batch_size == 1
            and cfgs.bkv_c_sz < cfgs.bkv_sz
            and cfgs.bq_c_sz == cfgs.bq_sz
        )
    )


def _should_skip_kv_zero_init(cfgs: configs.RpaConfigs) -> bool:
    """True when opt-in KV VMEM zero-init skip is enabled and NaN-safe."""
    return (
        cfgs.serve.skip_kv_zero_init
        and bool(cfgs.serve.mask_invalid_v)
        and cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE
    )


def _store_single_seq_out(
    b_idx: int | jax.Array,
    batch_acc: jax.Array,
    batch_l: jax.Array,
    batch_m: jax.Array,
    o_vref: jax.Ref,
    lse_o_vref: jax.Ref | None,
    *,
    cfgs: configs.RpaConfigs,
):
    """Normalize and store a single sequence's output (and optional LSE) to VMEM."""
    batch_l_b = utils.broadcast_minor(batch_l, batch_acc.shape)
    if (
        cfgs.serve.dtype_out == jnp.float32
        or cfgs.serve.dtype_out == batch_l.dtype == jnp.bfloat16
    ):
        result = lax.div(batch_acc, batch_l_b)
    else:
        result = batch_acc * pl.reciprocal(batch_l_b, approx=True)
    out = result.astype(cfgs.serve.dtype_out)

    o_u32_vref = o_vref.at[b_idx].bitcast(jnp.uint32)
    out_ref = o_u32_vref.reshape(-1, cfgs.aligned_q_head_dim)
    pad_width = [[0, 0] for _ in range(out.ndim)]
    pad_width[-1][-1] = cfgs.aligned_q_head_dim - cfgs.compute_kv_head_dim
    out = jnp.pad(out, pad_width, constant_values=0)
    out = pltpu.bitcast(out, out_ref.dtype).reshape(out_ref.shape)
    utils.strided_store(out_ref, 0, out_ref.shape[0], 1, out)

    if cfgs.serve.return_lse:
        assert lse_o_vref is not None
        lse_val = batch_m + jnp.log(jnp.maximum(batch_l, 1e-9))
        lse_u32 = lse_o_vref.at[b_idx].bitcast(jnp.uint32)
        lse_ref = lse_u32.reshape(-1, lse_o_vref.shape[-1])
        lse_val = pltpu.bitcast(
            lse_val.astype(cfgs.serve.dtype_out), jnp.uint32
        ).reshape(lse_ref.shape)
        utils.strided_store(lse_ref, 0, lse_ref.shape[0], 1, lse_val)


def _fill_ref_chunked(ref: jax.Ref, fill_value: float, chunk_rows: int = 128) -> None:
    """Fill a 2D/3D VMEM scratch ref in <=chunk_rows slices to avoid VREG spills."""
    sublane_tiling = pltpu.get_tpu_info().get_sublane_tiling(ref.dtype)
    if ref.ndim == 3:
        num_h, total_rows, cols = ref.shape
        rem = total_rows % chunk_rows
        if (
            total_rows > chunk_rows
            and chunk_rows % sublane_tiling == 0
            and rem % sublane_tiling == 0
        ):
            tile = jnp.full((chunk_rows, cols), fill_value, dtype=ref.dtype)
            for h in range(num_h):
                @pl.loop(0, total_rows // chunk_rows)
                def _fill_loop_3d(c_idx, h=h):
                    ref[h, pl.ds(c_idx * chunk_rows, chunk_rows), :] = tile

                if rem > 0:
                    ref[h, pl.ds((total_rows // chunk_rows) * chunk_rows, rem), :] = (
                        jnp.full((rem, cols), fill_value, dtype=ref.dtype)
                    )
        else:
            ref[...] = jnp.full_like(ref, fill_value)
        return

    total_rows, cols = ref.shape
    rem = total_rows % chunk_rows
    if (
        total_rows > chunk_rows
        and chunk_rows % sublane_tiling == 0
        and rem % sublane_tiling == 0
    ):
        tile = jnp.full((chunk_rows, cols), fill_value, dtype=ref.dtype)

        @pl.loop(0, total_rows // chunk_rows)
        def _fill_loop(c_idx):
            ref[pl.ds(c_idx * chunk_rows, chunk_rows), :] = tile

        if rem > 0:
            ref[pl.ds((total_rows // chunk_rows) * chunk_rows, rem), :] = jnp.full(
                (rem, cols), fill_value, dtype=ref.dtype
            )
    else:
        ref[...] = jnp.full_like(ref, fill_value)


def fetch_stitch_metadata(
    step: jax.Array,
    schedule_ref: schedule.RpaSchedule,
    cu_q_lens_ref: jax.Ref,
    kv_cache_lens_ref: jax.Ref,
    kv_new_lens_ref: jax.Ref,
    *,
    cfgs: configs.RpaConfigs,
) -> StitchMetadata:
    """Fetches the scalars consumed by the KV stitch.

    Args:
        step: Current pipeline step.
        schedule_ref: Per-step sequence, query, and KV block indices.
        cu_q_lens_ref: Cumulative query lengths, indexed by sequence.
        kv_cache_lens_ref: Cached KV length per sequence.
        kv_new_lens_ref: Newly arrived KV length per sequence.
        cfgs: Kernel configs.

    Returns:
        The stitch boundaries for every batch element in this step.
    """
    bkv_sz_frm_cache_list = []
    bkv_sz_frm_new_list = []
    new_kv_len_start_list = []

    for b_idx in range(cfgs.batch_size):
        s_idx = schedule_ref.s_idx[step, b_idx]
        is_valid = s_idx != -1
        k_idx = schedule_ref.k_idx[step, b_idx]
        k_id = jnp.where(is_valid, k_idx * cfgs.bkv_sz, 0)
        kv_cache_len_val = jnp.where(is_valid, kv_cache_lens_ref[s_idx], 0)
        kv_new_len_val = jnp.where(is_valid, kv_new_lens_ref[s_idx], 0)
        q_end = jnp.where(is_valid, cu_q_lens_ref[s_idx + 1], 0)

        # KV stitch boundaries: where the cached tokens end and the newly arrived
        # tokens begin, which is what `stitch_utils.stitch_new_kv_lane` merges on.
        total_kv_len = kv_cache_len_val + kv_new_len_val
        kv_left = jnp.maximum(total_kv_len - k_id, 0)
        if cfgs.serve.skip_kv_update:
            kv_left_frm_cache = kv_left
        else:
            kv_left_frm_cache = jnp.maximum(kv_cache_len_val - k_id, 0)
        kv_left_frm_new = jnp.maximum(kv_left - kv_left_frm_cache, 0)
        bkv_sz_frm_cache = jnp.minimum(kv_left_frm_cache, cfgs.bkv_sz)
        bkv_sz_frm_cache_list.append(bkv_sz_frm_cache)
        bkv_sz_frm_new_list.append(jnp.minimum(kv_left, cfgs.bkv_sz) - bkv_sz_frm_cache)
        new_kv_len_start_list.append(q_end - kv_left_frm_new)

    return StitchMetadata(
        bkv_sz_frm_cache=bkv_sz_frm_cache_list,
        bkv_sz_frm_new=bkv_sz_frm_new_list,
        new_kv_len_start=new_kv_len_start_list,
    )


def fetch_compute_metadata(
    step: jax.Array,
    schedule_ref: schedule.RpaSchedule,
    q_offsets_ref: jax.Ref,
    kv_cache_lens_ref: jax.Ref,
    *,
    cfgs: configs.RpaConfigs,
) -> ComputeMetadata:
    """Fetches the scalars consumed by the QK mask.

    Args:
        step: Current pipeline step.
        schedule_ref: Per-step sequence, query, and KV block indices.
        q_offsets_ref: Query offset per sequence.
        kv_cache_lens_ref: Cached KV length per sequence. Only read when the
            attention scope needs `local_k_end`.
        cfgs: Kernel configs.

    Returns:
        The mask intervals for every batch element in this step.
    """
    causal_offset_list = []
    local_k_start_list = (
        []
        if cfgs.serve.attention_scope == configs.AttentionScope.NEW_TOKENS_ONLY
        else None
    )
    local_k_end_list = (
        [] if cfgs.serve.attention_scope == configs.AttentionScope.CACHE_ONLY else None
    )

    for b_idx in range(cfgs.batch_size):
        s_idx = schedule_ref.s_idx[step, b_idx]
        is_valid = s_idx != -1
        q_idx = schedule_ref.q_idx[step, b_idx]
        k_idx = schedule_ref.k_idx[step, b_idx]
        k_id = jnp.where(is_valid, k_idx * cfgs.bkv_sz, 0)
        q_offset = jnp.where(is_valid, q_offsets_ref[s_idx], 0)

        # Causal base offset: K_base - Q_base
        q_base = q_idx * cfgs.bq_sz + q_offset
        causal_offset = k_id - q_base
        causal_offset_list.append(causal_offset)

        if local_k_start_list is not None:
            local_k_start_list.append(q_offset - k_id)
        if local_k_end_list is not None:
            kv_cache_len_val = jnp.where(is_valid, kv_cache_lens_ref[s_idx], 0)
            local_k_end_list.append(kv_cache_len_val - k_id)

    return ComputeMetadata(
        causal_offset=causal_offset_list,
        local_k_start=local_k_start_list,
        local_k_end=local_k_end_list,
    )


def generate_mask(
    shape: tuple[int, int, int, int],
    *,
    bq_start: int,
    step_meta: ComputeMetadata,
    cfgs: configs.RpaConfigs,
    kv_offset: int | jax.Array = 0,
) -> jax.Array:
    """Generates causal, sliding window, and attention scope mask for QK computation."""
    b, k_heads, tq, s = shape

    kv_iota = lax.broadcasted_iota(jnp.int32, (k_heads, tq, s), 2)
    q_iota = lax.broadcasted_iota(jnp.int32, (k_heads, tq, s), 1)
    q_iota //= cfgs.aligned_num_q_heads_per_kv_head
    q_kv_diff = q_iota - kv_iota

    masks = []
    for b_idx in range(b):
        # NOTE: Goal is to compute q_len >= kv_len. But we want to utilize scalar
        # compute as much as possible before involving vector compute. Therefore, we
        # break down a computational steps into following equations to separate out
        # scalar and vector compute.
        # q_len = q_iota + (bq_start + processed_q_len)
        # kv_len = kv_iota + kv_offset + processed_kv_len
        # Step 1: We already preprocessed causal_offset
        #   causal_offset = processed_kv_len - processed_q_len
        # Step 2
        #   offset = causal_offset - bq_start + kv_offset
        offset = step_meta.causal_offset[b_idx] - bq_start + kv_offset
        mask_b = q_kv_diff >= offset
        if (sliding_window := cfgs.model.sliding_window) is not None:
            mask_b = jnp.logical_and(mask_b, q_kv_diff < sliding_window + offset)

        if step_meta.local_k_start is not None:
            mask_b = jnp.logical_and(
                mask_b, kv_iota >= step_meta.local_k_start[b_idx] - kv_offset
            )
        if step_meta.local_k_end is not None:
            mask_b = jnp.logical_and(
                mask_b, kv_iota < step_meta.local_k_end[b_idx] - kv_offset
            )

        masks.append(mask_b)

    return masks


def rpa_body(
    step: jax.Array,
    slot: int | jax.Array,
    # Inputs.
    q_vref: jax.Ref,
    kv_in_vref: jax.Ref,
    # Outputs
    o_vref: jax.Ref,
    lse_o_vref: jax.Ref | None,
    # Scratches.
    schedule_ref: schedule.RpaSchedule,
    m_scratch_ref: jax.Ref,
    l_scratch_ref: jax.Ref,
    acc_scratch_ref: jax.Ref,
    *,
    # Passed refs
    cu_q_lens_ref: jax.Ref,
    q_offsets_ref: jax.Ref,
    kv_cache_lens_ref: jax.Ref,
    kv_new_lens_ref: jax.Ref,
    # Configs.
    cfgs: configs.RpaConfigs,
    # DMA-issue hooks. Both only start copies; the matching waits live in
    # `pipeline.py`
    start_next_fetch: Callable[[], None],
    start_kv_writeback: Callable[[], None],
):
    del slot

    # pyrefly: ignore[bad-assignment]
    kv_in_vref = pltpu.annotate(kv_in_vref, no_hazard_no_deps=True)

    # Step 1: Fetch the metadata the stitch needs. Everything the mask needs is
    # deferred until after the fence below, so it does not gate the writeback.
    stitch_meta = fetch_stitch_metadata(
        step,
        schedule_ref,
        cu_q_lens_ref,
        kv_cache_lens_ref,
        kv_new_lens_ref,
        cfgs=cfgs,
    )

    always_true = kv_cache_lens_ref[0] >= 0

    # This conditional always executes. We create a basic block boundary here so:
    # 1. We force our KV writeback to be scheduled at the beginning of the
    #    compute region (as soon as stitching completes).
    # 2. We guarantee our stitching is correct: with `no_hazard_no_deps=True`, the
    #    boundary ensures VMEM writes from stitching finish before subsequent
    #    loads read the updated KV cache.

    @pl.when(always_true)
    @jax.named_scope("stitch_and_issue_writeback")
    def _kv_store_fence():
        if cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
            if _can_use_zero_spill_stream(cfgs):
                for b_idx in range(cfgs.batch_size):
                    res = stitch_utils.stitch_new_kv_lane(
                        kv_in_vref,
                        b_idx,
                        stitch_meta.bkv_sz_frm_cache[b_idx],
                        stitch_meta.new_kv_len_start[b_idx],
                        stitch_meta.bkv_sz_frm_new[b_idx],
                        cfgs=cfgs,
                    )
                    stitch_utils.store_new_kv_lane(
                        kv_in_vref,
                        b_idx,
                        res,
                        cfgs=cfgs,
                    )
            else:
                stitch_results = []
                for b_idx in range(cfgs.batch_size):
                    res = stitch_utils.stitch_new_kv_lane(
                        kv_in_vref,
                        b_idx,
                        stitch_meta.bkv_sz_frm_cache[b_idx],
                        stitch_meta.new_kv_len_start[b_idx],
                        stitch_meta.bkv_sz_frm_new[b_idx],
                        cfgs=cfgs,
                    )
                    stitch_results.append(res)
                for b_idx in range(cfgs.batch_size):
                    stitch_utils.store_new_kv_lane(
                        kv_in_vref,
                        b_idx,
                        stitch_results[b_idx],
                        cfgs=cfgs,
                    )

        start_kv_writeback()

    start_next_fetch()

    # Step 2a: Fetch mask metadata after the fence to overlap with compute and
    # in-flight writeback.
    step_meta = fetch_compute_metadata(
        step,
        schedule_ref,
        q_offsets_ref,
        kv_cache_lens_ref,
        cfgs=cfgs,
    )

    if _can_use_zero_spill_stream(cfgs):
        # Pure unrolled per-(b_idx, kv_head) streaming compute
        # with ZERO inner scf.for loops (exact same basic-block scheduling as
        # baseline, 0-ULP bit-exact, 16x-108x lower live VREG pressure).
        q_p = cfgs.aligned_num_q_heads_per_kv_head // cfgs.serve.packing_q
        pack_dim = cfgs.aligned_kv_head_dim // cfgs.serve.packing_kv
        kv_target_shape = (-1, cfgs.kv_vmem_lanes)
        gqa = cfgs.aligned_num_q_heads_per_kv_head
        pad_cols = cfgs.aligned_q_head_dim - cfgs.compute_kv_head_dim
        is_pow2_gqa = gqa > 0 and (gqa & (gqa - 1)) == 0
        gqa_shift = gqa.bit_length() - 1

        def _prep_q_dtype(q_arr: jax.Array) -> jax.Array:
            if cfgs.serve.scale_q is not None:
                q_arr = q_arr / cfgs.serve.scale_q
                k_compute_dtype = (
                    jnp.float4_e2m1fn
                    if cfgs.serve.dtype_kv == jnp.uint8
                    else cfgs.serve.dtype_kv
                )
                if jnp.issubdtype(k_compute_dtype, jnp.floating):
                    dtype_info = jnp.finfo(k_compute_dtype)
                    q_arr = jnp.clip(
                        q_arr,
                        min=float(dtype_info.min),
                        max=float(dtype_info.max),
                    )
                q_arr = q_arr.astype(k_compute_dtype)
            return q_arr

        def _load_kv_head(
            b_idx: int, kv_head: int, is_v: bool, valid_mask: jax.Array | None
        ) -> jax.Array:
            slot_idx = kv_head * 2 + (1 if is_v else 0)
            kv_ref = (
                kv_in_vref.at[b_idx, slot_idx]
                .bitcast(jnp.uint32)
                .reshape(kv_target_shape)
            )
            u32 = utils.strided_load(kv_ref, 0, pack_dim, 1)
            if valid_mask is not None and (is_v or _should_skip_kv_zero_init(cfgs)):
                u32 = jnp.where(
                    valid_mask,
                    u32[:, : cfgs.bkv_sz],
                    jnp.zeros_like(u32[:, : cfgs.bkv_sz]),
                )
            if cfgs.serve.dtype_kv == jnp.uint8:
                return pltpu.bitcast(u32, jnp.float4_e2m1fn)[:, : cfgs.bkv_sz]
            loaded = pltpu.bitcast(u32, cfgs.serve.dtype_kv)[:, : cfgs.bkv_sz]
            return loaded.reshape(cfgs.aligned_kv_head_dim, cfgs.bkv_sz)[
                : cfgs.compute_kv_head_dim, :
            ]

        def _build_mask_2d(
            b_idx: int,
            bq_start: int,
            q_kv_diff_2d: jax.Array,
            kv_iota_2d: jax.Array,
        ) -> jax.Array:
            offset = step_meta.causal_offset[b_idx] - bq_start
            mask_b = q_kv_diff_2d >= offset
            if (sliding_window := cfgs.model.sliding_window) is not None:
                mask_b = jnp.logical_and(
                    mask_b, q_kv_diff_2d < sliding_window + offset
                )
            if step_meta.local_k_start is not None:
                mask_b = jnp.logical_and(
                    mask_b, kv_iota_2d >= step_meta.local_k_start[b_idx]
                )
            if step_meta.local_k_end is not None:
                mask_b = jnp.logical_and(
                    mask_b, kv_iota_2d < step_meta.local_k_end[b_idx]
                )
            return mask_b

        def _compute_qk_softmax_1h(
            q_2d: jax.Array,
            k_2d: jax.Array,
            m_prev_2d: jax.Array,
            l_prev_2d: jax.Array,
            mask_2d: jax.Array | None,
        ):
            qk = lax.dot(
                q_2d,
                k_2d,
                dimension_numbers=(([1], [0]), ((), ())),
                preferred_element_type=jnp.float32,
            )
            qk *= cfgs.model.sm_scale
            if cfgs.serve.scale_q is not None:
                qk *= cfgs.serve.scale_q
            if cfgs.serve.scale_k is not None:
                qk *= cfgs.serve.scale_k
            qk = qk.astype(cfgs.serve.dtype_out)
            if cfgs.model.soft_cap is not None:
                qk = cfgs.model.soft_cap * jnp.tanh(qk / cfgs.model.soft_cap)
            if mask_2d is not None:
                qk = jnp.where(mask_2d, qk, cfgs.model.mask_value)
            m_curr = jnp.max(qk, axis=-1, keepdims=True)
            m_next = jnp.maximum(m_prev_2d, m_curr)
            alpha = jnp.exp(m_prev_2d - m_next)
            p = jnp.exp(qk - utils.broadcast_minor(m_next, qk.shape))
            p_rowsum = jnp.sum(
                p, axis=-1, keepdims=True, dtype=cfgs.serve.dtype_out
            )
            l_next = alpha * l_prev_2d + p_rowsum
            return p, alpha, m_next, l_next

        def _compute_pv_1h(
            p_2d: jax.Array,
            v_2d: jax.Array,
            alpha_2d: jax.Array,
            o_prev_2d: jax.Array,
        ) -> jax.Array:
            pv = lax.dot(
                p_2d[None],
                v_2d[None],
                dimension_numbers=(([2], [2]), ([0], [0])),
                preferred_element_type=jnp.float32,
            )[0]
            pv = pv.astype(cfgs.serve.dtype_out)
            if cfgs.serve.scale_v is not None:
                pv *= cfgs.serve.scale_v
            alpha_b = utils.broadcast_minor(alpha_2d, o_prev_2d.shape)
            return alpha_b * o_prev_2d + pv

        def _norm_out_2d(
            acc_2d: jax.Array, l_2d: jax.Array, *, guard_zero_l: bool
        ) -> jax.Array:
            l_eff = (
                jnp.where(l_2d == 0.0, jnp.ones_like(l_2d), l_2d)
                if guard_zero_l
                else l_2d
            )
            l_b = utils.broadcast_minor(l_eff, acc_2d.shape)
            if (
                cfgs.serve.dtype_out == jnp.float32
                or cfgs.serve.dtype_out == l_2d.dtype == jnp.bfloat16
            ):
                res = lax.div(acc_2d, l_b)
            else:
                res = acc_2d * pl.reciprocal(l_b, approx=True)
            out = res.astype(cfgs.serve.dtype_out)
            if pad_cols > 0:
                out = jnp.pad(out, ((0, 0), (0, pad_cols)), constant_values=0)
            return out

        def _run_stream_compute(masked: bool) -> None:
            token = (
                lax.broadcasted_iota(jnp.int32, (pack_dim, cfgs.bkv_sz), 1)
                if (masked and cfgs.serve.mask_invalid_v)
                else None
            )

            if cfgs.bq_sz == cfgs.bq_c_sz:
                # Decode path (single q chunk): carry (m, l, o) in VREGs across
                # b_idx (0 VMEM scratch round-trips inside loop), load 1 seq of
                # Q (2.25V vs 72V), 1 head of K -> dead -> 1 head of V -> dead!
                tq = cfgs.bq_sz * gqa
                if masked:
                    q_iota_1d = lax.broadcasted_iota(jnp.int32, (tq, 1), 0)
                    q_iota_1d = (
                        lax.shift_right_logical(q_iota_1d, jnp.int32(gqa_shift))
                        if is_pow2_gqa
                        else (q_iota_1d // gqa)
                    )
                    kv_iota_2d = lax.broadcasted_iota(
                        jnp.int32, (tq, cfgs.bkv_sz), 1
                    )
                    q_kv_diff_2d = q_iota_1d - kv_iota_2d
                else:
                    kv_iota_2d = q_kv_diff_2d = None

                m_carry = [
                    m_scratch_ref[h, :] for h in range(cfgs.model.num_kv_heads)
                ]
                l_carry = [
                    l_scratch_ref[h, :] for h in range(cfgs.model.num_kv_heads)
                ]
                o_carry = [
                    acc_scratch_ref[h, :] for h in range(cfgs.model.num_kv_heads)
                ]

                for b_idx in range(cfgs.batch_size):
                    is_last = schedule_ref.is_last_k[step, b_idx] == 1
                    valid = (
                        _compute_valid_kv_mask(token, b_idx, stitch_meta, step_meta)
                        if token is not None
                        else None
                    )
                    mask_b = (
                        _build_mask_2d(b_idx, 0, q_kv_diff_2d, kv_iota_2d)
                        if masked
                        else None
                    )
                    q_b_ref = (
                        q_vref.at[b_idx]
                        .bitcast(jnp.uint32)
                        .reshape(-1, cfgs.aligned_q_head_dim)
                    )
                    q_b = utils.strided_load(
                        q_b_ref,
                        0,
                        cfgs.model.num_kv_heads * cfgs.bq_sz * q_p,
                        1,
                        dtype=cfgs.serve.dtype_q,
                    ).reshape(
                        cfgs.model.num_kv_heads, tq, cfgs.aligned_q_head_dim
                    )[..., : cfgs.compute_kv_head_dim]
                    q_b = _prep_q_dtype(q_b)

                    o_heads = []
                    l_heads = []
                    m_heads = []
                    for kv_h in range(cfgs.model.num_kv_heads):
                        k_h = _load_kv_head(b_idx, kv_h, False, valid)
                        p_h, alpha_h, m_next_h, l_next_h = _compute_qk_softmax_1h(
                            q_b[kv_h], k_h, m_carry[kv_h], l_carry[kv_h], mask_b
                        )
                        v_h = _load_kv_head(b_idx, kv_h, True, valid)
                        o_next_h = _compute_pv_1h(
                            p_h, v_h, alpha_h, o_carry[kv_h]
                        )
                        o_heads.append(o_next_h)
                        l_heads.append(l_next_h)
                        m_heads.append(m_next_h)
                        m_carry[kv_h] = jnp.where(is_last, -jnp.inf, m_next_h)
                        if cfgs.fuse_accum:
                            l_carry[kv_h] = jnp.where(is_last, 0.0, l_next_h)
                            o_carry[kv_h] = jnp.where(is_last, 0.0, o_next_h)
                        else:
                            l_carry[kv_h] = l_next_h
                            o_carry[kv_h] = o_next_h

                    acc_b = jnp.stack(o_heads, axis=0)
                    l_b = jnp.stack(l_heads, axis=0)
                    m_b = jnp.stack(m_heads, axis=0)
                    if cfgs.fuse_accum:
                        _store_single_seq_out(
                            b_idx, acc_b, l_b, m_b, o_vref, lse_o_vref, cfgs=cfgs
                        )
                    else:
                        jax.lax.cond(
                            is_last,
                            lambda _b, _a, _l, _m: _store_single_seq_out(
                                _b, _a, _l, _m, o_vref, lse_o_vref, cfgs=cfgs
                            ),
                            lambda *_: None,
                            b_idx,
                            acc_b,
                            l_b,
                            m_b,
                        )

                for kv_h in range(cfgs.model.num_kv_heads):
                    m_scratch_ref[kv_h, :] = m_carry[kv_h]
                    l_scratch_ref[kv_h, :] = l_carry[kv_h]
                    acc_scratch_ref[kv_h, :] = o_carry[kv_h]
                return

            # Prefill / Mixed path (bq_sz > bq_c_sz): stream 1 (b_idx, kv_head)
            # of K+V at a time and 1 q_chunk (16V vs 512V!) at a time, with
            # ZERO inner scf.for and ZERO lax.cond scheduling barriers!
            for b_idx in range(cfgs.batch_size):
                is_last = schedule_ref.is_last_k[step, b_idx] == 1
                valid = (
                    _compute_valid_kv_mask(token, b_idx, stitch_meta, step_meta)
                    if token is not None
                    else None
                )
                for kv_h in range(cfgs.model.num_kv_heads):
                    k_h = _load_kv_head(b_idx, kv_h, False, valid)
                    v_h = _load_kv_head(b_idx, kv_h, True, valid)
                    for bq_start in range(0, cfgs.bq_sz, cfgs.bq_c_sz):
                        bq_end = min(bq_start + cfgs.bq_c_sz, cfgs.bq_sz)
                        bq_len = bq_end - bq_start
                        q_start = bq_start * gqa
                        q_end = bq_end * gqa
                        tq = q_end - q_start
                        q_sl = slice(q_start, q_end)
                        bq_sl = pl.ds(bq_start, bq_len)

                        q_ch_ref = (
                            q_vref.at[b_idx, kv_h, bq_sl]
                            .bitcast(jnp.uint32)
                            .reshape(-1, cfgs.aligned_q_head_dim)
                        )
                        q_ch = utils.strided_load(
                            q_ch_ref,
                            0,
                            bq_len * q_p,
                            1,
                            dtype=cfgs.serve.dtype_q,
                        ).reshape(tq, cfgs.aligned_q_head_dim)[
                            :, : cfgs.compute_kv_head_dim
                        ]
                        q_ch = _prep_q_dtype(q_ch)

                        if masked:
                            q_iota_1d = lax.broadcasted_iota(
                                jnp.int32, (tq, 1), 0
                            )
                            q_iota_1d = (
                                lax.shift_right_logical(
                                    q_iota_1d, jnp.int32(gqa_shift)
                                )
                                if is_pow2_gqa
                                else (q_iota_1d // gqa)
                            )
                            kv_iota_2d = lax.broadcasted_iota(
                                jnp.int32, (tq, cfgs.bkv_sz), 1
                            )
                            mask_ch = _build_mask_2d(
                                b_idx, bq_start, q_iota_1d - kv_iota_2d, kv_iota_2d
                            )
                        else:
                            mask_ch = None

                        m_prev = m_scratch_ref[kv_h, q_sl]
                        l_prev = l_scratch_ref[kv_h, q_sl]
                        o_prev = acc_scratch_ref[kv_h, q_sl]

                        p_ch, alpha_ch, m_next, l_next = _compute_qk_softmax_1h(
                            q_ch, k_h, m_prev, l_prev, mask_ch
                        )
                        o_next = _compute_pv_1h(p_ch, v_h, alpha_ch, o_prev)

                        m_scratch_ref[kv_h, q_sl] = jnp.where(
                            is_last, -jnp.inf, m_next
                        )
                        if cfgs.fuse_accum:
                            l_scratch_ref[kv_h, q_sl] = jnp.where(
                                is_last, 0.0, l_next
                            )
                            acc_scratch_ref[kv_h, q_sl] = jnp.where(
                                is_last, 0.0, o_next
                            )
                        else:
                            l_scratch_ref[kv_h, q_sl] = l_next
                            acc_scratch_ref[kv_h, q_sl] = o_next

                        # BatchingORef.copy_out guards HBM writeback by is_last_k
                        # (sz=0 when !is_last), so unconditional VMEM store avoids
                        # lax.cond scheduling barriers with 0-ULP parity on last_k.
                        out_ch = _norm_out_2d(o_next, l_next, guard_zero_l=True)
                        o_ch_ref = (
                            o_vref.at[b_idx, kv_h, bq_sl]
                            .bitcast(jnp.uint32)
                            .reshape(-1, cfgs.aligned_q_head_dim)
                        )
                        out_u32 = pltpu.bitcast(out_ch, jnp.uint32).reshape(
                            o_ch_ref.shape
                        )
                        utils.strided_store(
                            o_ch_ref, 0, o_ch_ref.shape[0], 1, out_u32
                        )
                        if cfgs.serve.return_lse:
                            assert lse_o_vref is not None
                            lse_ch = (
                                m_next + jnp.log(jnp.maximum(l_next, 1e-9))
                            ).astype(cfgs.serve.dtype_out)
                            lse_ch_ref = (
                                lse_o_vref.at[b_idx, kv_h, bq_sl]
                                .bitcast(jnp.uint32)
                                .reshape(-1, lse_o_vref.shape[-1])
                            )
                            lse_u32 = pltpu.bitcast(lse_ch, jnp.uint32).reshape(
                                lse_ch_ref.shape
                            )
                            utils.strided_store(
                                lse_ch_ref, 0, lse_ch_ref.shape[0], 1, lse_u32
                            )

        if (
            cfgs.serve.unmasked_interior_prefill
            and cfgs.mode == configs.RpaCase.MIXED
        ):
            is_interior = _is_interior_step(stitch_meta, step_meta, cfgs)

            @pl.when(is_interior)
            def _run_stream_unmasked():
                _run_stream_compute(False)

            @pl.when(jnp.logical_not(is_interior))
            def _run_stream_masked():
                _run_stream_compute(True)
        else:
            _run_stream_compute(True)
        return

    # Step 2b: Fetch inputs.
    q_p = cfgs.aligned_num_q_heads_per_kv_head // cfgs.serve.packing_q
    q_ref = q_vref.bitcast(jnp.uint32).reshape(-1, cfgs.aligned_q_head_dim)
    q_loaded = utils.strided_load(
        q_ref,
        0,
        cfgs.batch_size * cfgs.model.num_kv_heads * cfgs.bq_sz * q_p,
        1,
        dtype=cfgs.serve.dtype_q,
    )
    q = q_loaded.reshape(
        cfgs.batch_size,
        cfgs.model.num_kv_heads,
        cfgs.bq_sz * cfgs.aligned_num_q_heads_per_kv_head,
        cfgs.aligned_q_head_dim,
    )
    q = q[..., : cfgs.compute_kv_head_dim]

    # K2b sub-tiled SEQ_ALONG_LANE decode path: streams large HBM tiles
    # (bkv_sz = 16384..32768) while bounding VMEM->VREG live state to bkv_c_sz
    # tokens per sub-tile, skipping empty trailing sub-tiles and bypassing
    # mask_invalid_v + generate_mask on unmasked interior sub-tiles.
    if (
        cfgs.batch_size == 1
        and cfgs.bkv_c_sz < cfgs.bkv_sz
        and cfgs.bq_c_sz == cfgs.bq_sz
        and cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE
    ):
        bkv_c_sz = cfgs.bkv_c_sz
        num_bkv_c = cfgs.bkv_sz // bkv_c_sz
        pack_dim = cfgs.aligned_kv_head_dim // cfgs.serve.packing_kv
        target_shape = (-1, cfgs.kv_vmem_lanes)
        bkv_valid_len = (
            stitch_meta.bkv_sz_frm_cache[0] + stitch_meta.bkv_sz_frm_new[0]
        )
        eff_valid_end = bkv_valid_len
        if step_meta.local_k_end is not None:
            eff_valid_end = jnp.minimum(eff_valid_end, step_meta.local_k_end[0])
        can_skip_mask_static = (
            cfgs.model.sliding_window is None and step_meta.local_k_start is None
        )
        sub_token_iota = (
            lax.broadcasted_iota(jnp.int32, (pack_dim, bkv_c_sz), 1)
            if cfgs.serve.mask_invalid_v
            else None
        )

        @pl.loop(0, num_bkv_c)
        def _bkv_subtile_loop(c_idx):
            c_start = c_idx * bkv_c_sz
            has_work = jnp.logical_or(c_idx == 0, c_start < eff_valid_end)

            @pl.when(has_work)
            def _do_subtile():
                def _run_subtile(masked: bool):
                    valid = (
                        _compute_valid_kv_mask(
                            sub_token_iota + c_start, 0, stitch_meta, step_meta
                        )
                        if (masked and sub_token_iota is not None)
                        else None
                    )
                    ks = []
                    vs = []
                    for kv_head in range(cfgs.model.num_kv_heads):
                        k_slice = kv_in_vref.at[0, kv_head * 2].bitcast(jnp.uint32)
                        v_slice = kv_in_vref.at[0, kv_head * 2 + 1].bitcast(jnp.uint32)
                        k_head_u32 = utils.strided_load_cols(
                            k_slice.reshape(target_shape),
                            0,
                            pack_dim,
                            c_start,
                            bkv_c_sz,
                        )
                        v_head_u32 = utils.strided_load_cols(
                            v_slice.reshape(target_shape),
                            0,
                            pack_dim,
                            c_start,
                            bkv_c_sz,
                        )
                        if valid is not None:
                            zeros_u32 = jnp.zeros_like(v_head_u32)
                            v_head_u32 = jnp.where(valid, v_head_u32, zeros_u32)
                            if _should_skip_kv_zero_init(cfgs):
                                k_head_u32 = jnp.where(valid, k_head_u32, zeros_u32)
                        if cfgs.serve.dtype_kv == jnp.uint8:
                            fp4 = jnp.float4_e2m1fn
                            ks.append(pltpu.bitcast(k_head_u32, fp4))
                            vs.append(pltpu.bitcast(v_head_u32, fp4))
                        else:
                            k_head = pltpu.bitcast(
                                k_head_u32, cfgs.serve.dtype_kv
                            ).reshape(cfgs.aligned_kv_head_dim, bkv_c_sz)
                            v_head = pltpu.bitcast(
                                v_head_u32, cfgs.serve.dtype_kv
                            ).reshape(cfgs.aligned_kv_head_dim, bkv_c_sz)
                            ks.append(k_head)
                            vs.append(v_head)

                    k_sub = jnp.stack(ks, axis=0)[None]
                    v_sub = jnp.stack(vs, axis=0)[None]
                    k_sub, v_sub, k_scale, v_scale = get_scale_factors(
                        k_sub, v_sub, cfgs=cfgs
                    )
                    custom_mask = (
                        generate_mask(
                            shape=(
                                1,
                                cfgs.model.num_kv_heads,
                                q.shape[2],
                                bkv_c_sz,
                            ),
                            bq_start=0,
                            step_meta=step_meta,
                            cfgs=cfgs,
                            kv_offset=c_start,
                        )
                        if masked
                        else None
                    )
                    m_val = m_scratch_ref[...]
                    l_val = l_scratch_ref[...]
                    acc_val = acc_scratch_ref[...]
                    p, alpha_list, _, _, m_carry, l_carry = (
                        flash_attention.flash_attention_qk_softmax(
                            step,
                            q,
                            k_sub,
                            m_val,
                            l_val,
                            schedule_ref.is_last_k,
                            custom_mask=custom_mask,
                            cfgs=cfgs,
                            bq_start=0,
                            k_scale=k_scale,
                            reset_on_last_k=False,
                        )
                    )
                    _, o_carry = flash_attention.flash_attention_pv(
                        p,
                        v_sub,
                        alpha_list,
                        acc_val,
                        step,
                        schedule_ref.is_last_k,
                        cfgs=cfgs,
                        v_scale=v_scale,
                        reset_on_last_k=False,
                    )
                    m_scratch_ref[...] = m_carry
                    l_scratch_ref[...] = l_carry
                    acc_scratch_ref[...] = o_carry

                if can_skip_mask_static:
                    c_end = c_start + bkv_c_sz
                    is_interior = jnp.logical_and(
                        c_end <= eff_valid_end,
                        step_meta.causal_offset[0] + c_end <= 0,
                    )

                    @pl.when(is_interior)
                    def _run_unmasked():
                        _run_subtile(False)

                    @pl.when(jnp.logical_not(is_interior))
                    def _run_masked():
                        _run_subtile(True)
                else:
                    _run_subtile(True)

        m_final = m_scratch_ref[...]
        l_final = l_scratch_ref[...]
        acc_final = acc_scratch_ref[...]
        calculate_and_store_out(
            step,
            schedule_ref,
            acc_final[None],
            l_final[None],
            m_final[None],
            o_vref,
            lse_o_vref,
            cfgs=cfgs,
        )
        is_last = schedule_ref.is_last_k[step, 0] == 1
        m_scratch_ref[...] = jnp.where(is_last, -jnp.inf, m_final)
        if cfgs.fuse_accum:
            l_scratch_ref[...] = jnp.where(is_last, 0.0, l_final)
            acc_scratch_ref[...] = jnp.where(is_last, 0.0, acc_final)
        return

    def _run_step_compute(masked: bool) -> None:
        # We want to load k, v from (batch, bkv_sz, bkv_stride, kv_packing, d)
        # where bkv_stride ~= num_kv_heads * 2 // kv_packing
        # to 2x (batch, num_kv_heads, bkv_sz, d)
        # We use strided_load to avoid the expensive transpose.
        k_b = []
        v_b = []

        if cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
            pack_dim = cfgs.aligned_kv_head_dim // cfgs.serve.packing_kv
            token = (
                lax.broadcasted_iota(jnp.int32, (pack_dim, cfgs.bkv_sz), 1)
                if (masked and cfgs.serve.mask_invalid_v)
                else None
            )
            for b_idx in range(cfgs.batch_size):
                valid = (
                    _compute_valid_kv_mask(token, b_idx, stitch_meta, step_meta)
                    if token is not None
                    else None
                )
                ks = []
                vs = []
                for kv_head in range(cfgs.model.num_kv_heads):
                    k_slice = kv_in_vref.at[b_idx, kv_head * 2].bitcast(jnp.uint32)
                    v_slice = kv_in_vref.at[b_idx, kv_head * 2 + 1].bitcast(
                        jnp.uint32
                    )

                    target_shape = (-1, cfgs.kv_vmem_lanes)
                    k_head_ref = k_slice.reshape(target_shape)
                    v_head_ref = v_slice.reshape(target_shape)

                    # Load as uint32 to avoid dtype conversion during strided load
                    k_head_u32 = utils.strided_load(k_head_ref, 0, pack_dim, 1)
                    v_head_u32 = utils.strided_load(v_head_ref, 0, pack_dim, 1)
                    if valid is not None:
                        # HND packs channels of one token together. Mask the words
                        # before unpacking, including any co-located V scale channels.
                        zeros_u32 = jnp.zeros_like(v_head_u32[:, : cfgs.bkv_sz])
                        v_head_u32 = jnp.where(
                            valid,
                            v_head_u32[:, : cfgs.bkv_sz],
                            zeros_u32,
                        )
                        if _should_skip_kv_zero_init(cfgs):
                            k_head_u32 = jnp.where(
                                valid,
                                k_head_u32[:, : cfgs.bkv_sz],
                                zeros_u32,
                            )

                    if cfgs.serve.dtype_kv == jnp.uint8:
                        fp4 = jnp.float4_e2m1fn
                        k_head = pltpu.bitcast(k_head_u32, fp4)[:, : cfgs.bkv_sz]
                        v_head = pltpu.bitcast(v_head_u32, fp4)[:, : cfgs.bkv_sz]
                        ks.append(k_head)
                        vs.append(v_head)
                    else:
                        k_head_loaded = pltpu.bitcast(
                            k_head_u32, cfgs.serve.dtype_kv
                        )
                        v_head_loaded = pltpu.bitcast(
                            v_head_u32, cfgs.serve.dtype_kv
                        )
                        k_head = k_head_loaded[:, : cfgs.bkv_sz]
                        v_head = v_head_loaded[:, : cfgs.bkv_sz]
                        ks.append(
                            k_head.reshape(cfgs.aligned_kv_head_dim, cfgs.bkv_sz)
                        )
                        vs.append(
                            v_head.reshape(cfgs.aligned_kv_head_dim, cfgs.bkv_sz)
                        )

                k_b.append(jnp.stack(ks, axis=0))
                v_b.append(jnp.stack(vs, axis=0))
        else:
            token = None
            if masked and cfgs.serve.mask_invalid_v:
                token = lax.broadcasted_iota(
                    jnp.int32, (cfgs.bkv_sz, cfgs.aligned_kv_head_dim), 0
                )
            for b_idx in range(cfgs.batch_size):
                valid = (
                    _compute_valid_kv_mask(token, b_idx, stitch_meta, step_meta)
                    if token is not None
                    else None
                )
                heads_per_load = pl.cdiv(cfgs.serve.packing_kv, 2)
                ks = []
                vs = []
                for kv_head_start in range(
                    0, cfgs.model.num_kv_heads, heads_per_load
                ):
                    bkv_lst = strided_load_bkv(
                        kv_in_vref,
                        b_idx,
                        kv_head_start * 2,
                        valid_mask=valid,
                        cfgs=cfgs,
                    )
                    ks.append(jnp.stack([k for k, _ in bkv_lst], axis=0))
                    vs.append(jnp.stack([v for _, v in bkv_lst], axis=0))
                k, v = jnp.concat(ks, axis=0), jnp.concat(vs, axis=0)
                k = k.reshape(-1, cfgs.bkv_sz, cfgs.aligned_kv_head_dim)
                v = v.reshape(-1, cfgs.bkv_sz, cfgs.aligned_kv_head_dim)

                k = k[: cfgs.model.num_kv_heads]
                v = v[: cfgs.model.num_kv_heads]
                k_b.append(k)
                v_b.append(v)

        # Stack to (batch, num_heads, bkv_sz, num_lanes)
        k = jnp.stack(k_b, axis=0)
        v = jnp.stack(v_b, axis=0)

        k, v, k_scale, v_scale = get_scale_factors(k, v, cfgs=cfgs)

        # Step 3: Perform compute.
        m_val = m_scratch_ref[...]
        l_val = l_scratch_ref[...]
        acc_val = acc_scratch_ref[...]

        l_new_list = []
        m_new_list = []
        acc_new_list = []

        prev_p = prev_alpha_list = prev_q_slice = None
        for bq_start in range(0, cfgs.bq_sz, cfgs.bq_c_sz):
            bq_end = min(bq_start + cfgs.bq_c_sz, cfgs.bq_sz)
            q_start = bq_start * cfgs.aligned_num_q_heads_per_kv_head
            q_end = bq_end * cfgs.aligned_num_q_heads_per_kv_head
            q_slice = slice(q_start, q_end)

            custom_mask = (
                generate_mask(
                    shape=(
                        cfgs.batch_size,
                        cfgs.model.num_kv_heads,
                        q_end - q_start,
                        cfgs.bkv_sz,
                    ),
                    bq_start=bq_start,
                    step_meta=step_meta,
                    cfgs=cfgs,
                )
                if masked
                else None
            )

            p, alpha_list, m_next, l_next, m_carry, l_carry = (
                flash_attention.flash_attention_qk_softmax(
                    step,
                    q[:, :, q_slice],
                    k,
                    m_val[:, q_slice],
                    l_val[:, q_slice],
                    schedule_ref.is_last_k,
                    custom_mask=custom_mask,
                    cfgs=cfgs,
                    bq_start=bq_start,
                    k_scale=k_scale,
                )
            )
            m_scratch_ref[:, q_slice] = m_carry
            l_scratch_ref[:, q_slice] = l_carry
            if cfgs.serve.return_lse:
                m_new_list.append(m_next)
            l_new_list.append(l_next)

            if prev_p is not None:
                o_next, o_carry = flash_attention.flash_attention_pv(
                    prev_p,
                    v,
                    cast(list[jax.Array], prev_alpha_list),
                    acc_val[:, prev_q_slice],
                    step,
                    schedule_ref.is_last_k,
                    cfgs=cfgs,
                    v_scale=v_scale,
                )
                acc_scratch_ref[:, prev_q_slice] = o_carry
                acc_new_list.append(o_next)

            prev_p = p
            prev_alpha_list = alpha_list
            prev_q_slice = q_slice

        assert prev_p is not None
        o_next, o_carry = flash_attention.flash_attention_pv(
            prev_p,
            v,
            cast(list[jax.Array], prev_alpha_list),
            acc_val[:, prev_q_slice],
            step,
            schedule_ref.is_last_k,
            cfgs=cfgs,
            v_scale=v_scale,
        )
        acc_scratch_ref[:, prev_q_slice] = o_carry
        acc_new_list.append(o_next)
        if cfgs.serve.return_lse:
            m_next = jnp.concatenate(m_new_list, axis=2)
        l_next = jnp.concatenate(l_new_list, axis=2)
        acc_next = jnp.concatenate(acc_new_list, axis=2)

        # Step 4: Write back outputs.
        calculate_and_store_out(
            step,
            schedule_ref,
            acc_next,
            l_next,
            m_next,
            o_vref,
            lse_o_vref,
            cfgs=cfgs,
        )

    if cfgs.serve.unmasked_interior_prefill and cfgs.mode == configs.RpaCase.MIXED:
        is_interior = _is_interior_step(stitch_meta, step_meta, cfgs)

        @pl.when(is_interior)
        def _run_unmasked():
            _run_step_compute(False)

        @pl.when(jnp.logical_not(is_interior))
        def _run_masked():
            _run_step_compute(True)
    else:
        _run_step_compute(True)


# Define main kernel.


def create_allocs(
    kv_cache_hbm_ref: jax.Ref,
    o_hbm_ref: jax.Ref,
    lse_hbm_ref: jax.Ref | None,
    cfgs: configs.RpaConfigs,
) -> tuple[
    bref_override.BatchingQRef,
    bref_override.KVBufferedRefSeqAlongLane
    | bref_override.KVBufferedRefHeadAlongSublane,
    bref_override.BatchingORef,
    bref_override.BatchingLSERef | None,
]:
    # `use_lookahead` is disabled everywhere: slot rotation and prefetch depth are
    # driven explicitly by `pipeline.run_manual_triple_buffer`.
    in_slots = configs.NUM_INPUT_SLOTS
    out_slots = configs.NUM_OUTPUT_SLOTS
    kv_cache_spec = pl.BlockSpec(
        block_shape=cfgs.kv_vmem_shape,
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i,),
        pipeline_mode=pl.Buffered(buffer_count=in_slots, use_lookahead=False),
    )
    q_spec = pl.BlockSpec(
        block_shape=cfgs.q_vmem_shape,
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i,),
        pipeline_mode=pl.Buffered(buffer_count=in_slots, use_lookahead=False),
    )
    o_spec = pl.BlockSpec(
        block_shape=cfgs.q_vmem_shape,
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i,),
        pipeline_mode=pl.Buffered(buffer_count=out_slots, use_lookahead=False),
    )

    if cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        kv_cache_alloc_cls = bref_override.KVBufferedRefSeqAlongLane
    else:
        kv_cache_alloc_cls = bref_override.KVBufferedRefHeadAlongSublane

    kv_cache_alloc = kv_cache_alloc_cls.input_output(
        spec=kv_cache_spec,
        dtype_or_type=kv_cache_hbm_ref,
        buffer_count=in_slots,
        use_lookahead=False,
        cfgs=cfgs,
    )
    q_alloc = bref_override.BatchingQRef.input(
        spec=q_spec,
        dtype_or_type=o_hbm_ref,
        buffer_count=in_slots,
        use_lookahead=False,
        cfgs=cfgs,
    )
    o_alloc = bref_override.BatchingORef.output(
        spec=o_spec,
        dtype_or_type=o_hbm_ref,
        buffer_count=out_slots,
        use_lookahead=False,
        cfgs=cfgs,
    )

    lse_alloc = None
    if cfgs.serve.return_lse:
        lse_spec = pl.BlockSpec(
            block_shape=cfgs.lse_vmem_shape,
            memory_space=pltpu.VMEM,
            index_map=lambda i: (i,),
            pipeline_mode=pl.Buffered(buffer_count=out_slots, use_lookahead=False),
        )
        lse_alloc = bref_override.BatchingLSERef.output(
            spec=lse_spec,
            dtype_or_type=lse_hbm_ref,
            buffer_count=out_slots,
            use_lookahead=False,
            cfgs=cfgs,
        )

    return q_alloc, kv_cache_alloc, o_alloc, lse_alloc


def get_kernel_name(cfgs: configs.RpaConfigs) -> str:
    serve = cfgs.serve
    name = f"RPA{cfgs.mode.symbol}-{serve.kv_layout.symbol}-p{serve.page_size}"
    name += f"-b{cfgs.batch_size}-q{cfgs.bq_sz}-k{cfgs.bkv_sz}"
    if cfgs.bkv_c_sz < cfgs.bkv_sz:
        name += f"-kc{cfgs.bkv_c_sz}"
    if _should_skip_kv_zero_init(cfgs):
        name += "-nz"
    if _can_use_zero_spill_stream(cfgs):
        name += "-zss"
    if cfgs.model.sliding_window:
        name += f"-sw{cfgs.model.sliding_window}"
    return name


def get_kernel_metadata(
    cfgs: configs.RpaConfigs,
) -> dict[str, str | int | float]:
    cfgs_dict = dataclasses.asdict(cfgs)
    ret = {}
    for path, val in jax.tree_util.tree_leaves_with_path(cfgs_dict):
        key = jax.tree_util.keystr(path, simple=True, separator=".")
        if not isinstance(val, str | int | float):
            val = str(val)
        ret[key] = val
    return ret


def rpa_kernel(
    cu_q_lens: jax.Array,
    q_offsets: jax.Array,
    kv_cache_lens: jax.Array,
    kv_new_lens: jax.Array,
    schedule_hbm: schedule.RpaSchedule,
    q_hbm: jax.Array,
    new_kv_hbm: jax.Array,
    kv_cache_hbm: jax.Array,
    lse_hbm: jax.Array | None,
    *,
    cfgs: configs.RpaConfigs,
    computer_cls: type[schedule.BaseMetadataComputer] = schedule.BaseMetadataComputer,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """Perform batched ragged paged attention with scheduler data.

    Args:
        cu_q_lens: [max_num_seqs + 1]. Cumulative sum of each sequence's query
            length. queries[a:b], keys[a:b], and values[a:b] where a=cu_q_lens[i] and
            b=cu_q_lens[i+1] represents q/k/v of sequence i.
        q_offsets: [max_num_seqs]. Token offset for queries in each sequence.
        kv_cache_lens: [max_num_seqs]. Existing kv cache length of each sequence.
        kv_new_lens: [max_num_seqs]. New kv length of each sequence.
        schedule_hbm: Output of scheduler kernel. It informs which: 1. seqs 2. q
            block 3. kv block that should be processed at a given step.
        q_hbm: [max_num_tokens, num_q_heads_per_kv_heads, cdiv(num_kv_heads,
            q_packing), q_packing, head_dim]. Output of q projection that has been
            pre-processed to align with existing kv cache data layout.
        new_kv_hbm: [max_num_tokens, cdiv(num_kv_heads * 2, kv_packing), kv_packing,
            head_dim]. Output of k & v projection that has been pre-processed to align
            with existing kv cache data layout.
        kv_cache_hbm: [num_pages, page_size, cdiv(num_kv_heads * 2, kv_packing),
            kv_packing, head_dim]. Stores existing kv cache data where k & vs are
            concatenated along num kv heads dim.
        lse_hbm: pre-allocated buffer for LSE output. None when return_lse=False.
        cfgs: Configuration of the kernel.

    Returns:
        out: [max_num_tokens, num_q_heads, head_dim]. Output of self attention.
        new_kv_cache: [num_pages, page_size, num_kv_heads // kv_packing, kv_packing,
            head_dim]. Result of new kv cache.
        lse_out: [max_num_tokens, num_q_heads] LSE values, or None.
    """
    return_lse = cfgs.serve.return_lse

    def ragged_paged_attention_pipeline(
        # Scalar prefetch.
        cu_q_lens_ref: jax.Ref,
        q_offsets_ref: jax.Ref,
        kv_cache_lens_ref: jax.Ref,
        kv_new_lens_ref: jax.Ref,
        # Inputs.
        schedule_hbm_ref: schedule.RpaSchedule,
        q_hbm_ref: jax.Ref,
        new_kv_hbm_ref: jax.Ref,
        kv_cache_hbm_ref: jax.Ref,
        lse_hbm_ref: jax.Ref | None,
        # Outputs.
        o_hbm_ref: jax.Ref,
        o_kv_cache_hbm_ref: jax.Ref,
        o_lse_hbm_ref: jax.Ref | None = None,
    ):
        del o_kv_cache_hbm_ref
        if o_lse_hbm_ref is not None:
            del o_lse_hbm_ref

        q_alloc, kv_cache_alloc, o_alloc, lse_alloc = create_allocs(
            kv_cache_hbm_ref, q_hbm_ref, lse_hbm_ref, cfgs
        )

        actual_steps = schedule_hbm_ref.actual_steps[0]
        num_safe_step_iterations = pl.cdiv(actual_steps, cfgs.max_steps_ub)

        @pl.with_scoped(
            final_allocs=(q_alloc, kv_cache_alloc, o_alloc, lse_alloc),
            schedule_ref=computer_cls.get_rpa_schedule(cfgs).scratch_shapes(),
            dma_sem=pltpu.SemaphoreType.DMA((1,)),
            scratches=(
                pltpu.VMEM(
                    cfgs.lm_scratch_shape,
                    dtype=cfgs.serve.dtype_out,
                ),  # m
                pltpu.VMEM(
                    cfgs.lm_scratch_shape,
                    dtype=cfgs.serve.dtype_out,
                ),  # l
                pltpu.VMEM(
                    cfgs.acc_scratch_shape,
                    dtype=cfgs.serve.dtype_out,
                ),  # acc
            ),
        )
        def _run(final_allocs, schedule_ref, dma_sem, scratches):
            if _skip_empty_init_enabled():
                # An empty pass (e.g. the MIXED pass of a pure-decode step) has
                # zero schedule steps: the loop below would run no iterations and
                # every HBM write (o / kv / lse) happens inside it, so skipping
                # the VMEM prologue as well leaves all outputs bit-identical.
                pl.when(actual_steps > 0)(
                    lambda: _run_body(final_allocs, schedule_ref, dma_sem, scratches)
                )
            else:
                _run_body(final_allocs, schedule_ref, dma_sem, scratches)

        def _run_body(final_allocs, schedule_ref, dma_sem, scratches):
            # Initialize Q to zeros to prevent NaN pollution.
            #
            # When a query block is partially filled, tail slots in uninitialized VMEM
            # may contain residual NaNs. In our implementation, invalid Q rows bypass
            # invalid row masking and produce NaNs in p_rowsum and later pollute
            # l_scratch and acc_scratch. Once l_scratch / acc_scratch becomes NaN,
            # subsequent iterations cannot recover (0 * NaN = NaN).

            # Initialize KV cache to zeros.
            # When perfomring p * v, we perform causal masking on lhs (p) by zeroing
            # out columns that should not be processed for a given row. Even if we
            # don't perform masking on rows of rhs (v), the output is still correct
            # since reuslt of multiplication will be zero thanks zero on lhs. However,
            # this assumption does not hold if a row of rhs has NaNs. To avoid this,
            # we initiallize scratch memory with non-zero values. Even if the scratch
            # memory is storing kv cache from previous step, as long as the data is
            # not NaNs, there will be no numeric concerns.

            skip_kv_zero_init = _should_skip_kv_zero_init(cfgs)
            if skip_kv_zero_init:
                _fill_ref_chunked(scratches[0], -jnp.inf)
            else:
                scratches[0][...] = jnp.full_like(scratches[0], -jnp.inf)

            q_alloc, kv_cache_alloc, o_alloc, lse_alloc = final_allocs

            num_lanes = pltpu.get_tpu_info().num_lanes
            q_ref_flat = q_alloc.window_ref.bitcast(jnp.uint32).reshape(-1, num_lanes)
            kv_ref_flat = kv_cache_alloc.window_ref.bitcast(jnp.uint32).reshape(
                -1, num_lanes
            )

            # Explicitly zero out scratches and Q/KV buffers. When mask_invalid_v
            # is True on SEQ_ALONG_LANE, every valid KV token is overwritten by
            # HBM DMA/stitch before read and every invalid V/K token is masked
            # before PV/softmax, so opt-in skip_kv_zero_init omits the 36-42 MiB
            # kv_ref_flat zero-fill prologue and chunks q_ref_flat to <=16 VREGs.
            if skip_kv_zero_init:
                _fill_ref_chunked(scratches[1], 0.0)
                _fill_ref_chunked(scratches[2], 0.0)
                _fill_ref_chunked(q_ref_flat, 0)
            else:
                for ref in (scratches[1], scratches[2], q_ref_flat, kv_ref_flat):
                    ref[...] = jnp.zeros_like(ref)

            def execute_schedule_chunk(start_step, num_steps):
                # All reads are aligned to 128 and some extra steps are copied in the
                # process.
                aligned_start_step = (start_step // 128) * 128
                prefix_steps = start_step - aligned_start_step

                flat_hbm = jax.tree_util.tree_leaves(schedule_hbm_ref)
                flat_smem = jax.tree_util.tree_leaves(schedule_ref)
                dma_list = []
                for h, s in zip(flat_hbm, flat_smem):
                    if jax.typeof(h).memory_space == pltpu.HBM:
                        element_size = s.shape[0] // cfgs.max_steps_ub
                        read_size = element_size * (num_steps + prefix_steps)
                        read_size = utils.align_to(read_size, 1024)
                        read_size = jnp.minimum(read_size, s.shape[0])

                        src_off = element_size * aligned_start_step
                        src_off = pl.multiple_of(src_off, 128)

                        copy = pltpu.make_async_copy(
                            h.at[pl.ds(src_off, read_size)],
                            s.at[pl.ds(0, read_size)],
                            dma_sem.at[0],
                        )
                        copy.start()
                        dma_list.append(copy)
                jax.tree.map(lambda x: x.wait(), dma_list)

                total_steps = num_steps + prefix_steps
                kv_bound = kv_cache_alloc.bind(
                    src_ref=(kv_cache_hbm_ref, new_kv_hbm_ref, schedule_ref),
                    dst_ref=(kv_cache_hbm_ref, new_kv_hbm_ref, schedule_ref),
                )
                q_bound = q_alloc.bind(src_ref=(q_hbm_ref, schedule_ref))
                o_bound = o_alloc.bind(dst_ref=(o_hbm_ref, schedule_ref))
                lse_bound = (
                    lse_alloc.bind(dst_ref=(lse_hbm_ref, schedule_ref))
                    if return_lse
                    else None
                )

                def compute_fn(
                    step,
                    slot,
                    total_steps,
                    out_slot,
                    start_next_fetch,
                    start_kv_writeback,
                ):
                    del total_steps
                    rpa_body(
                        step,
                        slot,
                        q_alloc.window_ref.at[slot],
                        kv_cache_alloc.window_ref.at[slot],
                        o_alloc.window_ref.at[out_slot],
                        lse_alloc.window_ref.at[out_slot] if return_lse else None,
                        schedule_ref,
                        scratches[0],
                        scratches[1],
                        scratches[2],
                        cu_q_lens_ref=cu_q_lens_ref,
                        q_offsets_ref=q_offsets_ref,
                        kv_cache_lens_ref=kv_cache_lens_ref,
                        kv_new_lens_ref=kv_new_lens_ref,
                        cfgs=cfgs,
                        start_next_fetch=start_next_fetch,
                        start_kv_writeback=start_kv_writeback,
                    )

                pipeline.run_manual_triple_buffer(
                    total_steps,
                    compute_fn,
                    q_bound,
                    o_bound,
                    kv_bound,
                    lse_bref=lse_bound,
                )

            @pl.loop(0, num_safe_step_iterations)
            def loop_body(step_idx):
                start = step_idx * cfgs.max_steps_ub
                rem = actual_steps % cfgs.max_steps_ub
                last_step_size = jnp.where(rem == 0, cfgs.max_steps_ub, rem)
                is_last_step = step_idx == num_safe_step_iterations - 1
                size = jnp.where(is_last_step, last_step_size, cfgs.max_steps_ub)

                execute_schedule_chunk(start, size)

        _run()

    scalar_prefetches = (
        cu_q_lens,
        q_offsets,
        kv_cache_lens,
        kv_new_lens,
    )
    num_scalar_prefetch = len(scalar_prefetches)
    num_active_scalers = len(scalar_prefetches)

    out_shape = [q_hbm, kv_cache_hbm, lse_hbm if return_lse else None]

    schedule_leaves = len(jax.tree_util.tree_leaves(schedule_hbm))
    input_output_aliases = {
        num_active_scalers + schedule_leaves: 0,
        num_active_scalers + schedule_leaves + 2: 1,
    }
    if return_lse:
        input_output_aliases[num_active_scalers + schedule_leaves + 3] = (
            2  # lse_hbm -> out[2]
        )

    return pl.pallas_call(
        ragged_paged_attention_pipeline,
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=num_scalar_prefetch,
            in_specs=[
                schedule_hbm.in_specs(),
                pl.BlockSpec(memory_space=pltpu.HBM),  # q_hbm_ref
                pl.BlockSpec(memory_space=pltpu.HBM),  # new_kv_hbm_ref
                pl.BlockSpec(memory_space=pltpu.HBM),  # kv_cache_hbm_ref
                pl.BlockSpec(memory_space=pltpu.HBM) if return_lse else None,
            ],
            out_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),  # aliased_o_hbm_ref
                pl.BlockSpec(memory_space=pltpu.HBM),  # aliased_kv_cache_hbm_ref
                pl.BlockSpec(memory_space=pltpu.HBM) if return_lse else None,
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=cfgs.vmem_limit_bytes,
            disable_bounds_checks=True,
            flags={
                "XLA_TPU_EVENLY_DISTRIBUTE_CRITICAL_NODES": True,
            },
        ),
        input_output_aliases=input_output_aliases,
        name=get_kernel_name(cfgs),
        metadata=get_kernel_metadata(cfgs),
    )(
        cu_q_lens,
        q_offsets,
        kv_cache_lens,
        kv_new_lens,
        schedule_hbm,
        q_hbm,
        new_kv_hbm,
        kv_cache_hbm,
        lse_hbm if return_lse else None,
    )
