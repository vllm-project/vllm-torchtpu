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
import functools
from collections.abc import Callable, Sequence
from typing import Any, cast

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
        if (
            cfgs.aligned_num_q_heads_per_kv_head
            != cfgs.aligned_num_q_heads_per_kv_head_out
        ):
            out = out.reshape(
                out.shape[0],
                cfgs.bq_sz,
                cfgs.aligned_num_q_heads_per_kv_head,
                out.shape[-1],
            )[:, :, : cfgs.aligned_num_q_heads_per_kv_head_out, :].reshape(
                out.shape[0],
                cfgs.bq_sz * cfgs.aligned_num_q_heads_per_kv_head_out,
                out.shape[-1],
            )

        o_u32_vref = o_vref.at[b_idx].bitcast(jnp.uint32)
        out_ref = o_u32_vref.reshape(-1, cfgs.aligned_q_head_dim)
        pad_width = [[0, 0] for _ in range(out.ndim)]
        pad_width[-1][-1] = cfgs.aligned_q_head_dim - cfgs.compute_kv_head_dim
        out = jnp.pad(out, pad_width, constant_values=0)
        out = pltpu.bitcast(out, out_ref.dtype).reshape(out_ref.shape)
        utils.strided_store(out_ref, 0, out_ref.shape[0], 1, out)

    def _stage_lse(b_idx: int, batch_m: jax.Array, batch_l: jax.Array):
        assert lse_o_vref is not None
        lse_val = flash_attention.compute_lse(batch_m, batch_l, cfgs)
        if (
            cfgs.aligned_num_q_heads_per_kv_head
            != cfgs.aligned_num_q_heads_per_kv_head_out
        ):
            lse_val = lse_val.reshape(
                lse_val.shape[0],
                cfgs.bq_sz,
                cfgs.aligned_num_q_heads_per_kv_head,
                lse_val.shape[-1],
            )[:, :, : cfgs.aligned_num_q_heads_per_kv_head_out, :].reshape(
                lse_val.shape[0],
                cfgs.bq_sz * cfgs.aligned_num_q_heads_per_kv_head_out,
                lse_val.shape[-1],
            )
        if cfgs.serve.compact_lse:
            num_lanes = pltpu.get_tpu_info().num_lanes
            max_blks = lse_o_vref.shape[0]
            kv_h = cfgs.model.num_kv_heads
            aq = cfgs.aligned_num_q_heads_per_kv_head_out
            q_src, q_sz = schedule_ref.get_dma_q(step_idx, b_idx)
            blk0 = q_src // num_lanes
            off0 = q_src % num_lanes
            if cfgs.bq_sz == 1:
                lse_out = lse_val.astype(cfgs.serve.dtype_out)
                lse_3d = lse_out.reshape(1, kv_h * aq, num_lanes)
                cols_2d = jax.lax.broadcasted_iota(jnp.int32, (kv_h * aq, num_lanes), 1)
                mask = cols_2d == off0

                @pl.when((q_sz > 0) & (blk0 < max_blks))
                def _store_one():
                    cur = lse_o_vref[blk0, :, :]
                    lse_o_vref[blk0, :, :] = jnp.where(mask, lse_3d[0], cur)

            else:
                lse_f32 = lse_val.astype(jnp.float32)
                if kv_h == 1:
                    lse_3d = lse_f32.reshape(cfgs.bq_sz, aq, num_lanes)
                else:
                    lse_3d = (
                        lse_f32.reshape(kv_h, cfgs.bq_sz, aq, num_lanes)
                        .transpose(1, 0, 2, 3)
                        .reshape(cfgs.bq_sz, kv_h * aq, num_lanes)
                    )
                rows = jax.lax.broadcasted_iota(jnp.int32, (cfgs.bq_sz, num_lanes), 0)
                cols = jax.lax.broadcasted_iota(jnp.int32, (cfgs.bq_sz, num_lanes), 1)
                valid = rows < q_sz
                pos = off0 + rows
                num_spans = (cfgs.bq_sz + num_lanes - 1) // num_lanes + 1
                for s_i in range(num_spans):
                    shift = s_i * num_lanes
                    blk = blk0 + s_i
                    m_b = valid & (pos == cols + shift)

                    def _store_span(blk=blk, m_b=m_b):
                        hit = jnp.any(m_b, axis=0)
                        hit_2d = jnp.broadcast_to(hit[None, :], (kv_h * aq, num_lanes))
                        val = jnp.sum(
                            jnp.where(m_b[:, None, :], lse_3d, jnp.float32(0.0)),
                            axis=0,
                        ).astype(cfgs.serve.dtype_out)
                        cur = lse_o_vref[blk, :, :]
                        lse_o_vref[blk, :, :] = jnp.where(hit_2d, val, cur)

                    @pl.when((q_sz > 0) & (off0 + q_sz > shift) & (blk < max_blks))
                    def _(fn=_store_span):
                        fn()

            return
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
    k_scale = k_scale.reshape(b, num_heads, cfgs.bkv_sz)
    # To match the accumulation dtype of qk.
    k_scale = k_scale.astype(jnp.float32)
    # Add a new dimension for the head dimension.
    k_scale = k_scale[:, :, jnp.newaxis, :]

    # In PV multiplication, we scale the p rather than the pv for per-token
    # scaling (as it is mathematically necessary to scale before the matmul for
    # per-token scaling) so we can NOT unify per-token and per-tensor scaling,
    # so we broadcast the scale factor along the head dimension inside the
    # flash attention kernel itself and do not do so here.
    v_scale = v_scale.reshape(b, num_heads, cfgs.bkv_sz)

    k = k[:, :, : cfgs.compute_kv_head_dim, :]
    v = v[:, :, : cfgs.compute_kv_head_dim, :]

    return k, v, k_scale, v_scale


# The `pl.when` region in `rpa_body` is a basic block boundary, so splitting
# these keeps the mask arithmetic isolated to the bodies that need it.
@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class StitchMetadata:
    """Scalars that merge newly arrived KV into the cached KV window.

    Their sum is also the tile's valid KV count, which bounds the V mask and
    the non-causal QK mask (see `_tile_kv_len`).
    """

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


def _tile_kv_len(stitch_meta: StitchMetadata, b_idx: int) -> jax.Array:
    """Number of valid KV tokens in this lane's KV tile.

    That is `min(kv_len - k_id, bkv_sz)` clamped at 0: the whole tile, or in a
    sequence's last tile, where its KV ends. Both the V mask and the non-causal
    QK mask bound keys with it.
    """
    return stitch_meta.bkv_sz_frm_cache[b_idx] + stitch_meta.bkv_sz_frm_new[b_idx]


def _compute_valid_kv_mask(
    token: jax.Array,
    b_idx: int,
    stitch_meta: StitchMetadata,
    step_meta: ComputeMetadata,
) -> jax.Array:
    """Builds a boolean mask for valid token slices before PV."""
    # PV reduces over the whole tile: zero probabilities do not isolate NaNs
    # from stale VMEM or another request in a fetched new-KV page.
    valid = token < _tile_kv_len(stitch_meta, b_idx)
    if step_meta.local_k_start is not None:
        valid &= token >= step_meta.local_k_start[b_idx]
    if step_meta.local_k_end is not None:
        valid &= token < step_meta.local_k_end[b_idx]
    return valid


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
        k_origin = k_idx if cfgs.use_dcp_new_partition_window else k_idx * cfgs.bkv_sz
        k_id = jnp.where(is_valid, k_origin, 0)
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
        k_origin = k_idx if cfgs.use_dcp_new_partition_window else k_idx * cfgs.bkv_sz
        k_id = jnp.where(is_valid, k_origin, 0)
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
    stitch_meta: StitchMetadata,
    cfgs: configs.RpaConfigs,
) -> list[jax.Array]:
    """Generates the per-batch-lane QK masks.

    Causal attention combines the causal, sliding-window and attention-scope
    masks. Non-causal attention bounds keys by the tile's valid KV count and,
    with a sliding window, covers keys with `|q - k| < sliding_window`.
    """
    b, k_heads, tq, s = shape

    kv_iota = lax.broadcasted_iota(jnp.int32, (k_heads, tq, s), 2)
    sliding_window = cfgs.model.sliding_window
    if not cfgs.model.causal and sliding_window is None:
        # The causal mask stops keys at each query's position, which also keeps
        # them off the stale tail of a partial last tile; this bound does that
        # instead. Attention scopes are rejected in `RpaConfigs.validate_inputs`.
        return [kv_iota < _tile_kv_len(stitch_meta, b_idx) for b_idx in range(b)]

    if (
        cfgs.serve.attention_scope == configs.AttentionScope.CACHE_ONLY
        and cfgs.model.causal
        and sliding_window is None
        and step_meta.local_k_end is not None
    ):
        # Every cached key precedes every query of the step, so the causal term
        # is always true and the mask depends on the key position only.
        kv_row = lax.broadcasted_iota(jnp.int32, (k_heads, 1, s), 2)
        return [kv_row < step_meta.local_k_end[b_idx] for b_idx in range(b)]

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
        # kv_len = kv_iota + processed_kv_len
        # Step 1: We already preprocessed causal_offset
        #   causal_offset = kv_len - q_len
        # Step 2
        #   offset = causal_offset - bq_start
        offset = step_meta.causal_offset[b_idx] - bq_start
        if cfgs.model.causal:
            mask_b = q_kv_diff >= offset
        else:
            mask_b = kv_iota < _tile_kv_len(stitch_meta, b_idx)

        if sliding_window is not None:
            mask_b = jnp.logical_and(mask_b, q_kv_diff < sliding_window + offset)
            if not cfgs.model.causal:
                mask_b = jnp.logical_and(mask_b, q_kv_diff > -sliding_window + offset)

        if step_meta.local_k_start is not None:
            mask_b = jnp.logical_and(mask_b, kv_iota >= step_meta.local_k_start[b_idx])
        if step_meta.local_k_end is not None:
            mask_b = jnp.logical_and(mask_b, kv_iota < step_meta.local_k_end[b_idx])

        masks.append(mask_b)

    return masks


def _load_seq_along_lane_side(
    kv_in_vref: jax.Ref,
    *,
    is_v: bool,
    cfgs: configs.RpaConfigs,
    step_meta: ComputeMetadata,
    stitch_meta: StitchMetadata,
    masked: bool,
) -> jax.Array:
    pack_dim = cfgs.aligned_kv_head_dim // cfgs.serve.packing_kv
    head_offset = 1 if is_v else 0
    token = (
        lax.broadcasted_iota(jnp.int32, (pack_dim, cfgs.bkv_sz), 1)
        if (is_v and masked and cfgs.serve.mask_invalid_v)
        else None
    )
    out_b = []
    for b_idx in range(cfgs.batch_size):
        valid = (
            _compute_valid_kv_mask(token, b_idx, stitch_meta, step_meta)
            if token is not None
            else None
        )
        heads = []
        for kv_head in range(cfgs.model.num_kv_heads):
            head_slot = kv_head * 2 + head_offset
            if cfgs.cache_run_coalesced:
                pages = []
                for p_i in range(cfgs.bkv_p):
                    p_ref = kv_in_vref.at[b_idx, p_i, head_slot].bitcast(jnp.uint32)
                    pages.append(
                        utils.strided_load(
                            p_ref.reshape(-1, cfgs.serve.page_size), 0, pack_dim, 1
                        )
                    )
                head_u32 = jnp.concatenate(pages, axis=1)
            else:
                h_slice = kv_in_vref.at[b_idx, head_slot].bitcast(jnp.uint32)
                head_u32 = utils.strided_load(
                    h_slice.reshape((-1, cfgs.kv_vmem_lanes)), 0, pack_dim, 1
                )
            if valid is not None:
                # HND packs channels of one token together. Mask the words
                # before unpacking, including any co-located V scale channels.
                head_u32 = jnp.where(
                    valid,
                    head_u32[:, : cfgs.bkv_sz],
                    jnp.zeros_like(head_u32[:, : cfgs.bkv_sz]),
                )
            if cfgs.serve.dtype_kv == jnp.uint8:
                heads.append(
                    pltpu.bitcast(head_u32, jnp.float4_e2m1fn)[:, : cfgs.bkv_sz]
                )
            else:
                heads.append(
                    pltpu.bitcast(head_u32, cfgs.serve.dtype_kv)[
                        :, : cfgs.bkv_sz
                    ].reshape(cfgs.aligned_kv_head_dim, cfgs.bkv_sz)
                )
        out_b.append(jnp.stack(heads, axis=0))
    return jnp.stack(out_b, axis=0)


def _skips_masks_on_interior_blocks(cfgs: configs.RpaConfigs) -> bool:
    """Whether a full cache block implies all-true masks for this config."""
    decode_ok = (
        cfgs.serve.skip_interior_masks
        and cfgs.mode == configs.RpaCase.DECODE
        and cfgs.model.causal
        and cfgs.model.sliding_window is None
        and cfgs.serve.attention_scope
        in (configs.AttentionScope.FULL, configs.AttentionScope.CACHE_ONLY)
        and not cfgs.serve.skip_kv_update
    )
    return decode_ok or cfgs.use_mixed_cache_skip_masks


def _defers_v_load(cfgs: configs.RpaConfigs) -> bool:
    """Whether single-chunk decode/verify defers V load until PV matmul."""
    return (
        cfgs.serve.defer_v_load
        and cfgs.mode == configs.RpaCase.DECODE
        and cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE
        and cfgs.bq_c_sz >= cfgs.bq_sz
        and not cfgs.serve.per_token_scale
    )


def _is_interior_block(
    step: jax.Array | int,
    schedule_ref: schedule.RpaSchedule,
    stitch_meta: StitchMetadata,
    cfgs: configs.RpaConfigs,
) -> jax.Array:
    """Whether every lane in ``step`` is a full unmasked interior cache tile."""
    if not cfgs.use_mixed_cache_skip_masks:
        return functools.reduce(
            jnp.logical_and,
            [
                (c == cfgs.bkv_sz) & (n == 0)
                for c, n in zip(
                    stitch_meta.bkv_sz_frm_cache, stitch_meta.bkv_sz_frm_new
                )
            ],
        )
    preds = []
    for b_idx, (c, n) in enumerate(
        zip(stitch_meta.bkv_sz_frm_cache, stitch_meta.bkv_sz_frm_new)
    ):
        s_idx = schedule_ref.s_idx[step, b_idx]
        _, q_sz = schedule_ref.get_dma_q(step, b_idx)
        is_last_k = schedule_ref.is_last_k[step, b_idx]
        do_wb = schedule_ref.do_writeback[step, b_idx]
        preds.append(
            (s_idx != -1)
            & (q_sz > 0)
            & (c == cfgs.bkv_sz)
            & (n == 0)
            & (is_last_k == 0)
            & (do_wb == 0)
        )
    return functools.reduce(jnp.logical_and, preds)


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
    q_resident: bool = False,
):
    """One pipeline step over cfgs.batch_size lanes. q_resident: q_vref is
    the whole query (`RpaConfigs.q_resident`), not this step's window slot."""
    del slot

    # pyrefly: ignore[bad-assignment]
    kv_in_vref = pltpu.annotate(kv_in_vref, no_hazard_no_deps=True)

    # Step 1: Fetch the metadata the stitch needs. Everything else the masks
    # need is deferred until after the fence below, so it does not gate the
    # writeback.
    stitch_meta = fetch_stitch_metadata(
        step,
        schedule_ref,
        cu_q_lens_ref,
        kv_cache_lens_ref,
        kv_new_lens_ref,
        cfgs=cfgs,
    )
    attend = functools.partial(
        _attend,
        step,
        q_vref,
        kv_in_vref,
        o_vref,
        lse_o_vref,
        schedule_ref,
        m_scratch_ref,
        l_scratch_ref,
        acc_scratch_ref,
        q_offsets_ref=q_offsets_ref,
        kv_cache_lens_ref=kv_cache_lens_ref,
        stitch_meta=stitch_meta,
        cfgs=cfgs,
        start_next_fetch=start_next_fetch,
        start_kv_writeback=start_kv_writeback,
        q_resident=q_resident,
    )
    if _skips_masks_on_interior_blocks(cfgs):
        interior = _is_interior_block(step, schedule_ref, stitch_meta, cfgs)
        lax.cond(
            interior,
            functools.partial(attend, masked=False),
            functools.partial(attend, masked=True),
        )
    else:
        attend(masked=True)


def _attend(
    step: jax.Array,
    q_vref: jax.Ref,
    kv_in_vref: jax.Ref,
    o_vref: jax.Ref,
    lse_o_vref: jax.Ref | None,
    schedule_ref: schedule.RpaSchedule,
    m_scratch_ref: jax.Ref,
    l_scratch_ref: jax.Ref,
    acc_scratch_ref: jax.Ref,
    *,
    q_offsets_ref: jax.Ref,
    kv_cache_lens_ref: jax.Ref,
    stitch_meta: StitchMetadata,
    cfgs: configs.RpaConfigs,
    start_next_fetch: Callable[[], None],
    start_kv_writeback: Callable[[], None],
    masked: bool,
    q_resident: bool = False,
):
    """Steps 2-4 of one pipeline step; `masked=False` skips stitch and masks."""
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
        if not masked or cfgs.cache_run_coalesced:
            return
        if (
            cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE
            and cfgs.stitches_new_kv
        ):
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

    # Step 2b: Fetch inputs.
    q_p = cfgs.aligned_num_q_heads_per_kv_head // cfgs.serve.packing_q
    if q_resident:
        # Each lane's query block, from the whole query at its first token.
        # Rows past a block's own may hold any bits (padding tokens included):
        # each stays in its own row, and decode's select resets at is_last_k
        # keep it from the next sequence's rows.
        q_u32 = cast(Any, q_vref).bitcast(jnp.uint32)
        blocks = []
        for b_idx in range(cfgs.batch_size):
            q_start = schedule_ref.dma_q[step, b_idx, 0]
            for kv_head in range(cfgs.model.num_kv_heads):
                block_ref = q_u32.at[kv_head, pl.ds(q_start, cfgs.bq_sz)]
                block_ref = block_ref.reshape(-1, cfgs.aligned_q_head_dim)
                blocks.append(utils.strided_load(block_ref, 0, cfgs.bq_sz * q_p, 1))
        q_loaded = pltpu.bitcast(jnp.concatenate(blocks, axis=0), cfgs.serve.dtype_q)
    else:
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

    # We want to load k, v from (batch, bkv_sz, bkv_stride, kv_packing, d)
    # where bkv_stride ~= num_kv_heads * 2 // kv_packing
    # to 2x (batch, num_kv_heads, bkv_sz, d)
    # We use strided_load to avoid the expensive transpose.
    k_b = []
    v_b = []

    defer_v = _defers_v_load(cfgs)
    if cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        k = _load_seq_along_lane_side(
            kv_in_vref,
            is_v=False,
            cfgs=cfgs,
            step_meta=step_meta,
            stitch_meta=stitch_meta,
            masked=masked,
        )
        v = (
            None
            if defer_v
            else _load_seq_along_lane_side(
                kv_in_vref,
                is_v=True,
                cfgs=cfgs,
                step_meta=step_meta,
                stitch_meta=stitch_meta,
                masked=masked,
            )
        )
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
            for kv_head_start in range(0, cfgs.model.num_kv_heads, heads_per_load):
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

    if defer_v:
        k, _, k_scale, _ = get_scale_factors(k, k, cfgs=cfgs)
        v_scale = None
    else:
        assert v is not None
        k, v, k_scale, v_scale = get_scale_factors(k, v, cfgs=cfgs)

    # Step 3: Perform compute.
    carry_only = cfgs.use_mixed_cache_carry_only and not masked
    if carry_only:
        prev_p = prev_alpha_list = prev_q_slice = None
        for bq_start in range(0, cfgs.bq_sz, cfgs.bq_c_sz):
            bq_end = min(bq_start + cfgs.bq_c_sz, cfgs.bq_sz)
            q_start = bq_start * cfgs.aligned_num_q_heads_per_kv_head
            q_end = bq_end * cfgs.aligned_num_q_heads_per_kv_head
            q_slice = slice(q_start, q_end)

            q_chunk = cast(jax.Array, q)[:, :, q_slice]
            p, alpha_list, _, _, m_carry, l_carry = (
                flash_attention.flash_attention_qk_softmax(
                    step,
                    q_chunk,
                    k,
                    m_scratch_ref[:, q_slice],
                    l_scratch_ref[:, q_slice],
                    schedule_ref.is_last_k,
                    custom_mask=None,
                    cfgs=cfgs,
                    bq_start=bq_start,
                    k_scale=k_scale,
                    carry_only=True,
                )
            )
            m_scratch_ref[:, q_slice] = m_carry
            l_scratch_ref[:, q_slice] = l_carry

            if prev_p is not None:
                assert v is not None
                _, o_carry = flash_attention.flash_attention_pv(
                    prev_p,
                    v,
                    cast(list[jax.Array], prev_alpha_list),
                    acc_scratch_ref[:, prev_q_slice],
                    step,
                    schedule_ref.is_last_k,
                    cfgs=cfgs,
                    # pyrefly: ignore[bad-argument-type]
                    v_scale=v_scale,
                    carry_only=True,
                )
                acc_scratch_ref[:, prev_q_slice] = o_carry

            prev_p = p
            prev_alpha_list = alpha_list
            prev_q_slice = q_slice

        assert prev_p is not None and v is not None
        _, o_carry = flash_attention.flash_attention_pv(
            prev_p,
            v,
            cast(list[jax.Array], prev_alpha_list),
            acc_scratch_ref[:, prev_q_slice],
            step,
            schedule_ref.is_last_k,
            cfgs=cfgs,
            # pyrefly: ignore[bad-argument-type]
            v_scale=v_scale,
            carry_only=True,
        )
        acc_scratch_ref[:, prev_q_slice] = o_carry
        return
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
                stitch_meta=stitch_meta,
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
            assert v is not None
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

    if defer_v:
        v = _load_seq_along_lane_side(
            kv_in_vref,
            is_v=True,
            cfgs=cfgs,
            step_meta=step_meta,
            stitch_meta=stitch_meta,
            masked=masked,
        )
    assert prev_p is not None and v is not None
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


# Define main kernel.


def create_allocs(
    kv_cache_hbm_ref: jax.Ref,
    q_hbm_ref: jax.Ref,
    o_hbm_ref: jax.Ref,
    lse_hbm_ref: jax.Ref | None,
    cfgs: configs.RpaConfigs,
) -> tuple[
    bref_override.BatchingQRef | None,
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
        block_shape=cfgs.o_vmem_shape,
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
    q_alloc = None
    if not cfgs.q_resident:
        q_alloc = bref_override.BatchingQRef.input(
            spec=q_spec,
            dtype_or_type=q_hbm_ref,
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
    if cfgs.serve.return_lse and not cfgs.serve.compact_lse:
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

    return (
        cast(bref_override.BatchingQRef | None, q_alloc),
        cast(
            bref_override.KVBufferedRefSeqAlongLane
            | bref_override.KVBufferedRefHeadAlongSublane,
            kv_cache_alloc,
        ),
        cast(bref_override.BatchingORef, o_alloc),
        cast(bref_override.BatchingLSERef | None, lse_alloc),
    )


def get_kernel_name(cfgs: configs.RpaConfigs) -> str:
    serve = cfgs.serve
    name = f"RPA{cfgs.mode.symbol}-{serve.kv_layout.symbol}-p{serve.page_size}"
    name += f"-b{cfgs.batch_size}-q{cfgs.bq_sz}-k{cfgs.bkv_sz}"
    if cfgs.model.sliding_window:
        name += f"-sw{cfgs.model.sliding_window}"
    if not cfgs.model.causal:
        name += "-nc"
    if cfgs.cache_run_coalesced:
        name += f"-cr{cfgs.serve.cache_run_ratio}"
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


def schedule_read_size(
    element_size: int, num_steps: int | jax.Array, capacity: int
) -> int | jax.Array:
    """Entries of one schedule leaf a chunk fetches into SMEM: its steps'
    entries rounded up to 128 (whole 512-byte rows), at most `capacity`."""
    return jnp.minimum(utils.align_to(element_size * num_steps, 128), capacity)


def rpa_kernel(
    cu_q_lens: jax.Array,
    q_offsets: jax.Array,
    kv_cache_lens: jax.Array,
    kv_new_lens: jax.Array,
    schedule_hbm: schedule.RpaSchedule,
    q_hbm: jax.Array,
    new_kv_hbm: jax.Array,
    kv_cache_hbm: jax.Array,
    lse_hbm: jax.Array | jax.ShapeDtypeStruct | None,
    *,
    cfgs: configs.RpaConfigs,
    computer_cls: type[schedule.BaseMetadataComputer] = schedule.BaseMetadataComputer,
    o_hbm: jax.Array | None = None,
    alias_q_hbm: bool = False,
    extra_phases: Sequence[tuple[configs.RpaConfigs, schedule.RpaSchedule]] = (),
) -> (
    tuple[jax.Array, jax.Array, jax.Array | None]
    | tuple[jax.Array, jax.Array, jax.Array | None, jax.Array]
):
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
        o_hbm: Optional separate output buffer when query and output dtypes
            differ; None aliases ``q_hbm``.
        alias_q_hbm: When True and ``o_hbm`` is not None, append ``q_hbm`` as
            a fourth return value so a second kernel stage can consume the
            already prepared queries.

    Returns:
        out: [max_num_tokens, num_q_heads, head_dim]. Output of self attention.
        new_kv_cache: [num_pages, page_size, num_kv_heads // kv_packing, kv_packing,
            head_dim]. Result of new kv cache.
        lse_out: [max_num_tokens, num_q_heads] LSE values, or None.
        aliased_q_hbm: Present only when ``alias_q_hbm=True`` and ``o_hbm`` is
            not None.
    """
    return_lse = cfgs.serve.return_lse
    fresh_lse = isinstance(lse_hbm, jax.ShapeDtypeStruct)
    lse_is_input = return_lse and not fresh_lse
    compact_lse = return_lse and cfgs.serve.compact_lse
    extra_phases = tuple(extra_phases)
    assert all(c.serve == cfgs.serve for c, _ in extra_phases)
    all_phases = (cfgs, *(c for c, _ in extra_phases))
    all_schedules = (schedule_hbm, *(s for _, s in extra_phases))

    def ragged_paged_attention_pipeline(
        # Scalar prefetch.
        cu_q_lens_ref: jax.Ref,
        q_offsets_ref: jax.Ref,
        kv_cache_lens_ref: jax.Ref,
        kv_new_lens_ref: jax.Ref,
        # Inputs.
        schedule_hbm_ref: schedule.RpaSchedule | tuple[schedule.RpaSchedule, ...],
        q_hbm_ref: jax.Ref,
        new_kv_hbm_ref: jax.Ref,
        kv_cache_hbm_ref: jax.Ref,
        lse_hbm_ref: jax.Ref | None,
        o_hbm_in_ref: jax.Ref | None,
        # Outputs.
        o_hbm_ref: jax.Ref,
        o_kv_cache_hbm_ref: jax.Ref,
        o_lse_hbm_ref: jax.Ref | None = None,
        o_q_hbm_ref: jax.Ref | None = None,
    ):
        del o_kv_cache_hbm_ref
        # An aliased LSE buffer is written through its input ref.
        if lse_hbm_ref is None:
            lse_hbm_ref = o_lse_hbm_ref
        if o_q_hbm_ref is not None:
            del o_q_hbm_ref
        del o_hbm_in_ref

        def run_phase(cfgs, schedule_hbm_ref):
            q_alloc, kv_cache_alloc, o_alloc, lse_alloc = create_allocs(
                kv_cache_hbm_ref, q_hbm_ref, o_hbm_ref, lse_hbm_ref, cfgs
            )

            actual_steps = schedule_hbm_ref.actual_steps[0]
            num_safe_step_iterations = pl.cdiv(actual_steps, cfgs.max_steps_ub)

            scratches_spec = (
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
            )
            if compact_lse:
                scratches_spec = (
                    *scratches_spec,
                    pltpu.VMEM(cfgs.lse_compact_shape, dtype=cfgs.serve.dtype_out),
                )

            @pl.with_scoped(
                final_allocs=(q_alloc, kv_cache_alloc, o_alloc, lse_alloc),
                schedule_ref=computer_cls.get_rpa_schedule(cfgs).scratch_shapes(),
                # [0]: schedule fetch (and compact_lse); [1]: resident query.
                dma_sem=pltpu.SemaphoreType.DMA((2 if cfgs.q_resident else 1,)),
                q_resident_ref=(
                    pltpu.VMEM(cfgs.q_resident_shape, q_hbm_ref.dtype)
                    if cfgs.q_resident
                    else None
                ),
                scratches=scratches_spec,
            )
            def _run(final_allocs, schedule_ref, dma_sem, q_resident_ref, scratches):
                q_alloc, kv_cache_alloc, o_alloc, lse_alloc = final_allocs
                num_tokens = cfgs.serve.total_q_tokens
                q_resident_copy = (
                    pltpu.make_async_copy(
                        q_hbm_ref,
                        q_resident_ref.at[:, pl.ds(0, num_tokens)],
                        dma_sem.at[1],
                    )
                    if cfgs.q_resident
                    else None
                )

                def schedule_copies(start_step, num_steps):
                    """The chunk's schedule fetch, HBM -> SMEM. All reads start
                    at a 128-step boundary, so some extra steps may be copied.
                    """
                    aligned_start_step = (start_step // 128) * 128
                    prefix_steps = start_step - aligned_start_step

                    flat_hbm = jax.tree_util.tree_leaves(schedule_hbm_ref)
                    flat_smem = jax.tree_util.tree_leaves(schedule_ref)
                    dma_list = []
                    for h, s in zip(flat_hbm, flat_smem):
                        if jax.typeof(h).memory_space == pltpu.HBM:
                            element_size = s.shape[0] // cfgs.max_steps_ub
                            read_size = schedule_read_size(
                                element_size, num_steps + prefix_steps, s.shape[0]
                            )

                            src_off = element_size * aligned_start_step
                            src_off = pl.multiple_of(src_off, 128)

                            dma_list.append(
                                pltpu.make_async_copy(
                                    h.at[pl.ds(src_off, read_size)],
                                    s.at[pl.ds(0, read_size)],
                                    dma_sem.at[0],
                                )
                            )
                    return dma_list

                def chunk_steps(step_idx):
                    """The steps of schedule chunk `step_idx`."""
                    rem = actual_steps % cfgs.max_steps_ub
                    last_step_size = jnp.where(rem == 0, cfgs.max_steps_ub, rem)
                    is_last_step = step_idx == num_safe_step_iterations - 1
                    return jnp.where(is_last_step, last_step_size, cfgs.max_steps_ub)

                # Start the first chunk's fetch at entry, ahead of VMEM init.
                @pl.when(actual_steps > 0)
                def _prefetch_first_schedule():
                    for copy in schedule_copies(0, chunk_steps(0)):
                        copy.start()

                # Skip dead VMEM initialization when the kernel has no scheduled steps
                # (e.g. RPAm on pure-decode steps).
                @pl.when(actual_steps > 0)
                def _init_vmem():
                    if q_resident_copy is not None:
                        q_resident_copy.start()
                    scratches[0][...] = jnp.full_like(scratches[0], -jnp.inf)

                    num_lanes = pltpu.get_tpu_info().num_lanes
                    if q_resident_copy is None:
                        q_zeroed = q_alloc.window_ref
                    else:
                        q_zeroed = q_resident_ref.at[:, pl.ds(num_tokens, cfgs.bq_sz)]
                    zeroed = [
                        scratches[1],
                        scratches[2],
                        q_zeroed.bitcast(jnp.uint32).reshape(-1, num_lanes),
                    ]
                    if cfgs.zeroes_kv_window:
                        zeroed.append(
                            kv_cache_alloc.window_ref.bitcast(jnp.uint32).reshape(
                                -1, num_lanes
                            )
                        )

                    # Explicitly zero out scratches and Q/(KV) buffers.
                    for ref in zeroed:
                        ref[...] = jnp.zeros_like(ref)

                def execute_schedule_chunk(start_step, num_steps):
                    dma_list = schedule_copies(start_step, num_steps)

                    @pl.when(start_step > 0)
                    def _start_later_schedule():
                        for copy in dma_list:
                            copy.start()

                    for copy in dma_list:
                        copy.wait()

                    prefix_steps = start_step - (start_step // 128) * 128
                    total_steps = num_steps + prefix_steps
                    kv_bound = kv_cache_alloc.bind(
                        src_ref=(kv_cache_hbm_ref, new_kv_hbm_ref, schedule_ref),
                        dst_ref=(kv_cache_hbm_ref, new_kv_hbm_ref, schedule_ref),
                    )
                    q_bound = (
                        None
                        if q_alloc is None
                        else q_alloc.bind(src_ref=(q_hbm_ref, schedule_ref))
                    )
                    o_bound = o_alloc.bind(dst_ref=(o_hbm_ref, schedule_ref))
                    lse_bound = (
                        lse_alloc.bind(dst_ref=(lse_hbm_ref, schedule_ref))
                        if (return_lse and not compact_lse)
                        else None
                    )
                    lse_compact_vmem = scratches[3] if compact_lse else None

                    def compute_fn(
                        step,
                        slot,
                        total_steps,
                        out_slot,
                        start_next_fetch,
                        start_kv_writeback,
                    ):
                        del total_steps

                        def body(body_cfgs):
                            rpa_body(
                                step,
                                slot,
                                q_resident_ref
                                if q_alloc is None
                                else q_alloc.window_ref.at[slot],
                                kv_cache_alloc.window_ref.at[slot],
                                o_alloc.window_ref.at[out_slot],
                                (
                                    lse_compact_vmem
                                    if compact_lse
                                    else (
                                        lse_alloc.window_ref.at[out_slot]
                                        if return_lse
                                        else None
                                    )
                                ),
                                schedule_ref,
                                scratches[0],
                                scratches[1],
                                scratches[2],
                                cu_q_lens_ref=cu_q_lens_ref,
                                q_offsets_ref=q_offsets_ref,
                                kv_cache_lens_ref=kv_cache_lens_ref,
                                kv_new_lens_ref=kv_new_lens_ref,
                                cfgs=body_cfgs,
                                start_next_fetch=start_next_fetch,
                                start_kv_writeback=start_kv_writeback,
                                q_resident=cfgs.q_resident,
                            )

                        if (
                            not cfgs.serve.half_width_decode
                            or cfgs.mode != configs.RpaCase.DECODE
                            or cfgs.batch_size < 2
                        ):
                            body(cfgs)
                            return
                        # The schedule fills lanes in order (k_loop and
                        # flush_carry), so a decode call's last step may leave
                        # lanes empty: when its second half is, compute only the
                        # first half (its carry is never read by later steps).
                        half = dataclasses.replace(
                            cfgs,
                            block=dataclasses.replace(
                                cfgs.block, batch_size=cfgs.batch_size // 2
                            ),
                        )
                        half_empty = functools.reduce(
                            jnp.logical_and,
                            [
                                schedule_ref.s_idx[step, b] == -1
                                for b in range(half.batch_size, cfgs.batch_size)
                            ],
                        )
                        pl.when(half_empty)(lambda: body(half))
                        pl.when(jnp.logical_not(half_empty))(lambda: body(cfgs))

                    after_prologue = None
                    if q_resident_copy is not None:
                        # Wait for the single resident query copy on chunk 0.
                        def after_prologue():
                            pl.when(start_step == 0)(q_resident_copy.wait)

                    pipeline.run_manual_triple_buffer(
                        total_steps,
                        compute_fn,
                        q_bound,
                        o_bound,
                        kv_bound,
                        lse_bref=lse_bound,
                        after_prologue=after_prologue,
                    )

                if compact_lse:
                    assert lse_hbm_ref is not None

                    @pl.when(actual_steps > 0)
                    def _load_compact_lse():
                        cp = pltpu.make_async_copy(
                            lse_hbm_ref, scratches[3], dma_sem.at[0]
                        )
                        cp.start()
                        cp.wait()

                @pl.loop(0, num_safe_step_iterations)
                def loop_body(step_idx):
                    execute_schedule_chunk(
                        step_idx * cfgs.max_steps_ub, chunk_steps(step_idx)
                    )

                if compact_lse:
                    assert lse_hbm_ref is not None

                    @pl.when(actual_steps > 0)
                    def _store_compact_lse():
                        cp = pltpu.make_async_copy(
                            scratches[3], lse_hbm_ref, dma_sem.at[0]
                        )
                        cp.start()
                        cp.wait()

            _run()

        schedule_hbm_refs: tuple[Any, ...] = (
            schedule_hbm_ref
            if isinstance(schedule_hbm_ref, tuple)
            else (schedule_hbm_ref,)
        )
        for cfgs_i, sched_i in zip(all_phases, schedule_hbm_refs, strict=True):
            run_phase(cfgs_i, sched_i)

    scalar_prefetches = (
        cu_q_lens,
        q_offsets,
        kv_cache_lens,
        kv_new_lens,
    )
    num_scalar_prefetch = len(scalar_prefetches)
    num_active_scalers = len(scalar_prefetches)

    use_alias_q = alias_q_hbm and o_hbm is not None and not extra_phases
    out_shape = [
        o_hbm if o_hbm is not None else q_hbm,
        kv_cache_hbm,
        lse_hbm if return_lse else None,
        q_hbm if use_alias_q else None,
    ]

    schedule_arg = all_schedules if extra_phases else schedule_hbm
    schedule_in_spec = (
        tuple(s.in_specs() for s in all_schedules)
        if extra_phases
        else schedule_hbm.in_specs()
    )
    schedule_leaves = len(jax.tree_util.tree_leaves(schedule_arg))
    lse_shift = 1 if lse_is_input else 0
    if o_hbm is not None:
        # Separate read-only q_hbm (e.g. FP8 E4M3FN) from aliased BF16 o_hbm.
        # `None` drops out of pallas_call's pytree leaves, so shift when
        # lse_hbm is omitted from inputs (return_lse=False or fresh_lse=True).
        input_output_aliases = {
            num_active_scalers + schedule_leaves + 2: 1,
            num_active_scalers + schedule_leaves + 3 + lse_shift: 0,
        }
        if use_alias_q:
            # Alias read-only q_hbm through DECODE so XLA converts its HBM
            # layout once before DECODE and reuses it directly in MIXED.
            input_output_aliases[num_active_scalers + schedule_leaves] = (
                3 if return_lse else 2
            )
    else:
        input_output_aliases = {
            num_active_scalers + schedule_leaves: 0,
            num_active_scalers + schedule_leaves + 2: 1,
        }
    if lse_is_input:
        input_output_aliases[num_active_scalers + schedule_leaves + 3] = (
            2  # lse_hbm -> out[2]
        )

    kernel_name = get_kernel_name(cfgs) + "".join(
        f"_{c.mode.symbol}-b{c.batch_size}-q{c.bq_sz}-k{c.bkv_sz}"
        for c in all_phases[1:]
    )
    kernel_metadata = (
        {
            f"{c.mode.symbol}.{k}": v
            for c in all_phases
            for k, v in get_kernel_metadata(c).items()
        }
        if extra_phases
        else get_kernel_metadata(cfgs)
    )

    result = pl.pallas_call(
        ragged_paged_attention_pipeline,
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=num_scalar_prefetch,
            in_specs=[
                schedule_in_spec,
                pl.BlockSpec(memory_space=pltpu.HBM),  # q_hbm_ref
                pl.BlockSpec(memory_space=pltpu.HBM),  # new_kv_hbm_ref
                pl.BlockSpec(memory_space=pltpu.HBM),  # kv_cache_hbm_ref
                pl.BlockSpec(memory_space=pltpu.HBM) if lse_is_input else None,
                pl.BlockSpec(memory_space=pltpu.HBM) if o_hbm is not None else None,
            ],
            out_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),  # aliased_o_hbm_ref
                pl.BlockSpec(memory_space=pltpu.HBM),  # aliased_kv_cache_hbm_ref
                pl.BlockSpec(memory_space=pltpu.HBM) if return_lse else None,
                pl.BlockSpec(memory_space=pltpu.HBM) if use_alias_q else None,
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
        name=kernel_name,
        metadata=get_kernel_metadata(cfgs) if not extra_phases else kernel_metadata,
    )(
        cu_q_lens,
        q_offsets,
        kv_cache_lens,
        kv_new_lens,
        schedule_arg,
        q_hbm,
        new_kv_hbm,
        kv_cache_hbm,
        lse_hbm if lse_is_input else None,
        o_hbm,
    )
    return result if use_alias_q else result[:3]
