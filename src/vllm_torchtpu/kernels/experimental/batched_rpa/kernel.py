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
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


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
        lse_val = pltpu.bitcast(lse_val.astype(jnp.float32), jnp.uint32).reshape(
            lse_ref.shape
        )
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


def _all_items_unmasked(
    stitch_meta: StitchMetadata,
    step_meta: ComputeMetadata,
    *,
    cfgs: configs.RpaConfigs,
) -> jax.Array | None:
    """Whether no batch item of this step needs the QK or V mask.

    True when, for every item, the whole KV block holds valid tokens and its
    last token precedes the item's first query, so the causal mask keeps every
    score. None when the configuration always masks (decode, sliding window,
    a restricted attention scope) or the call is too short to repay the branch.
    """
    # The unmasked body costs ~5 us per call (v7x) and saves ~0.6 us per full
    # step; a fresh prefill of n q blocks has ~n^2/4 full steps, so it pays from
    # n ~ 7. Shorter calls keep the single masked body.
    min_q_tokens = 8 * cfgs.bq_sz
    if (
        cfgs.mode != configs.RpaCase.MIXED
        or cfgs.model.sliding_window is not None
        or cfgs.serve.attention_scope != configs.AttentionScope.FULL
        or cfgs.serve.total_q_tokens < min_q_tokens
    ):
        return None
    full = None
    for b_idx in range(cfgs.batch_size):
        valid_kv = (
            stitch_meta.bkv_sz_frm_cache[b_idx] + stitch_meta.bkv_sz_frm_new[b_idx]
        )
        # causal_offset = k_start - q_start: the last key precedes the first
        # query iff causal_offset <= 1 - bkv_sz.
        item = jnp.logical_and(
            valid_kv == cfgs.bkv_sz,
            step_meta.causal_offset[b_idx] <= 1 - cfgs.bkv_sz,
        )
        full = item if full is None else jnp.logical_and(full, item)
    return full


def generate_mask(
    shape: tuple[int, int, int, int],
    *,
    bq_start: int,
    step_meta: ComputeMetadata,
    cfgs: configs.RpaConfigs,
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
        # kv_len = kv_iota + processed_kv_len
        # Step 1: We already preprocessed causal_offset
        #   causal_offset = kv_len - q_len
        # Step 2
        #   offset = causal_offset - bq_start
        offset = step_meta.causal_offset[b_idx] - bq_start
        mask_b = q_kv_diff >= offset
        if (sliding_window := cfgs.model.sliding_window) is not None:
            mask_b = jnp.logical_and(mask_b, q_kv_diff < sliding_window + offset)

        if step_meta.local_k_start is not None:
            mask_b = jnp.logical_and(mask_b, kv_iota >= step_meta.local_k_start[b_idx])
        if step_meta.local_k_end is not None:
            mask_b = jnp.logical_and(mask_b, kv_iota < step_meta.local_k_end[b_idx])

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

    full = _all_items_unmasked(stitch_meta, step_meta, cfgs=cfgs)
    compute = functools.partial(
        rpa_compute,
        step,
        q_vref,
        kv_in_vref,
        o_vref,
        lse_o_vref,
        schedule_ref,
        m_scratch_ref,
        l_scratch_ref,
        acc_scratch_ref,
        stitch_meta=stitch_meta,
        step_meta=step_meta,
        cfgs=cfgs,
    )
    if full is None:
        compute(masked=True)
    else:
        # Blocks wholly below the causal diagonal (most of a long prefill) skip
        # the mask iotas, the mask select and the V zeroing.
        lax.cond(
            full,
            lambda: compute(masked=False),
            lambda: compute(masked=True),
        )


def rpa_compute(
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
    stitch_meta: StitchMetadata,
    step_meta: ComputeMetadata,
    masked: bool,
    cfgs: configs.RpaConfigs,
):
    """Loads one step's Q and KV, runs flash attention and stores the output.

    `masked=False` drops the QK mask and the V zeroing; only for steps where
    `_all_items_unmasked` holds.
    """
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
            if masked and cfgs.serve.mask_invalid_v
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
                v_slice = kv_in_vref.at[b_idx, kv_head * 2 + 1].bitcast(jnp.uint32)

                target_shape = (-1, cfgs.kv_vmem_lanes)
                k_head_ref = k_slice.reshape(target_shape)
                v_head_ref = v_slice.reshape(target_shape)

                # Load as uint32 to avoid dtype conversion during strided load
                k_head_u32 = utils.strided_load(k_head_ref, 0, pack_dim, 1)
                v_head_u32 = utils.strided_load(v_head_ref, 0, pack_dim, 1)
                if valid is not None:
                    # HND packs channels of one token together. Mask the words
                    # before unpacking, including any co-located V scale channels.
                    v_head_u32 = jnp.where(
                        valid,
                        v_head_u32[:, : cfgs.bkv_sz],
                        jnp.zeros_like(v_head_u32[:, : cfgs.bkv_sz]),
                    )

                if cfgs.serve.dtype_kv == jnp.uint8:
                    fp4 = jnp.float4_e2m1fn
                    k_head = pltpu.bitcast(k_head_u32, fp4)[:, : cfgs.bkv_sz]
                    v_head = pltpu.bitcast(v_head_u32, fp4)[:, : cfgs.bkv_sz]
                    ks.append(k_head)
                    vs.append(v_head)
                else:
                    k_head_loaded = pltpu.bitcast(k_head_u32, cfgs.serve.dtype_kv)
                    v_head_loaded = pltpu.bitcast(v_head_u32, cfgs.serve.dtype_kv)
                    k_head = k_head_loaded[:, : cfgs.bkv_sz]
                    v_head = v_head_loaded[:, : cfgs.bkv_sz]
                    ks.append(k_head.reshape(cfgs.aligned_kv_head_dim, cfgs.bkv_sz))
                    vs.append(v_head.reshape(cfgs.aligned_kv_head_dim, cfgs.bkv_sz))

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


# ---------------------------------------------------------------------------
# Fast TP=1 (batch_size=1) Dual-FP8 RPAm Fast Path
# ---------------------------------------------------------------------------

FAST_COMPUTE_MODE = "dual_fp8_m1024_tq128"
FAST_P_BARRIER = "static_slot"

_FAST_HEAD_UNROLL = (
    8  # All 8 KV heads pipelined continuously per step (0 IMEM overlays)
)
_FAST_BQ_C_SZ_BASE = 32  # 32 tokens * 8 q_per_kv = 256 query rows (Path B & Q staging)
_KV_FAST_SLOTS = 8  # 8-slot KV DMA ring (bitwise step & 7, 5.00 MiB VMEM)
_LOG2E = 1.4426950408889634  # Exact log2(e) for exp(x) == exp2(x * LOG2E)
_FP8_QK_MIN_Q_BASE = (
    1536  # Short-context exact-BF16 guard (max_abs=0.0156, 0 fails / 2.1M)
)

# Mode table: (req_m_pv, req_tq, use_fp8_qk)
_COMPUTE_MODES: dict[str, tuple[int, int, bool]] = {
    "dual_fp8_m1024_tq128": (1024, 128, True),
    "dual_fp8_m2048_tq128": (2048, 128, True),
    "dual_fp8_m1024_tq256": (1024, 256, True),
    "dual_fp8_m2048_tq256": (2048, 256, True),
    "fp8_pv_m1024_tq128": (1024, 128, False),
    "fp8_pv_m2048_tq256": (2048, 256, False),
}


def _can_use_fast_rpam_b1(cfgs: configs.RpaConfigs) -> bool:
    """Static trace-time predicate selecting the optimized RPAm fast path."""
    q_per_kv = cfgs.aligned_num_q_heads_per_kv_head
    is_v6e = pltpu.get_tpu_info().generation == 6
    kv_dtype_ok = (
        cfgs.serve.dtype_kv in (jnp.float8_e4m3fn, jnp.float8_e5m2)
        if is_v6e
        else cfgs.serve.dtype_kv == jnp.float8_e4m3fn
    )
    return (
        cfgs.mode == configs.RpaCase.MIXED
        and cfgs.batch_size == 1
        and cfgs.serve.kv_layout == configs.KVLayout.HEAD_ALONG_SUBLANE
        and cfgs.model.sliding_window is None
        and cfgs.model.soft_cap is None
        and not cfgs.serve.per_token_scale
        and not cfgs.serve.return_lse
        and cfgs.serve.scale_q is None
        and float(cfgs.model.sm_scale) > 0.0
        and (cfgs.serve.scale_k is None or float(cfgs.serve.scale_k) > 0.0)
        and cfgs.serve.attention_scope == configs.AttentionScope.FULL
        and not cfgs.serve.mask_invalid_v
        and cfgs.serve.dtype_q == jnp.bfloat16
        and cfgs.serve.dtype_out == jnp.bfloat16
        and kv_dtype_ok
        and cfgs.aligned_q_head_dim == cfgs.compute_kv_head_dim == 128
        and cfgs.aligned_kv_head_dim == 128
        and cfgs.bkv_sz == 256
        and cfgs.bq_sz % _FAST_BQ_C_SZ_BASE == 0
        and (_FAST_BQ_C_SZ_BASE * q_per_kv) == 256
        and (128 % q_per_kv) == 0
        and (cfgs.bq_sz * q_per_kv) % 256 == 0
        and cfgs.serve.packing_q == 2
        and cfgs.serve.packing_kv == 4
        and cfgs.model.num_kv_heads % 2 == 0
    )


def _unpack_kv_slot_flat(
    kv_slot_vref: jax.Ref,  # Shape: (1, 256, bkv_stride, 4, 128) f8e4m3fn, Memory: VMEM
    k_stage_vref: jax.Ref,  # Shape: (num_kv_heads, 512, 128) f8e4m3fn, Memory: VMEM
    # Shape: (num_kv_heads, 512, 256) f8e4m3fn (V_aug=[V|1.0]), Memory: VMEM
    v_stage_vref: jax.Ref,
    tok_offset: int,  # Static token offset: 0 or 256
    *,
    cfgs: configs.RpaConfigs,
) -> None:
    """Branchless 128-token sub-chunked KV unpack preserving V_aug cols 128:256."""
    # View VMEM slot as (256 * bkv_stride, 128) uint32 with no_hazard_no_deps.
    kv_u32_ref = kv_slot_vref.at[0].bitcast(
        jnp.uint32
    )  # Shape: (256, bkv_stride, 128) u32, Memory: VMEM
    kv_flat = pltpu.annotate(
        kv_u32_ref.reshape(
            -1, cfgs.aligned_kv_head_dim
        ),  # Shape: (256 * bkv_stride, 128) u32, Memory: VMEM
        no_hazard_no_deps=True,
    )
    stride = cfgs.bkv_stride  # 5 for num_kv_heads=8 (bank-conflict free)
    num_groups = cfgs.model.num_kv_heads // 2  # 4 u32 groups (2 KV heads each)

    for half_idx in range(2):
        tok_start = tok_offset + half_idx * 128
        tok_slice = slice(tok_start, tok_start + 128)
        base_row = half_idx * 128 * stride

        for g in range(num_groups):
            # Load: VMEM -> Registers, Shape: (128, 128) uint32 (16 VREGs)
            kv_u32 = kv_flat[pl.ds(base_row + g, 128, stride), :]
            # Unpack 16 u32 VREGs -> [(k0, v0), (k1, v1)], each (128, 128) f8e4m3fn (4
            # VREGs)
            bkv_lst = utils.convert_to_target_bitwidth(
                kv_u32, target_bitwidth=8, kv_dtype=cfgs.serve.dtype_kv
            )
            h0 = 2 * g
            h1 = 2 * g + 1
            k0_h, v0_h = bkv_lst[0]  # Shape: (128, 128) f8, Memory: Registers
            k1_h, v1_h = bkv_lst[1]  # Shape: (128, 128) f8, Memory: Registers

            # Store: Registers -> VMEM (preserves v_stage_vref[..., 128:256] == 1.0 for
            # V_aug); upcast once per tile when staging in bf16 (TPU v6e).
            stage_dtype = k_stage_vref.dtype
            if stage_dtype != cfgs.serve.dtype_kv:
                k_stage_vref[h0, tok_slice, :] = k0_h.astype(stage_dtype)
                k_stage_vref[h1, tok_slice, :] = k1_h.astype(stage_dtype)
                v_stage_vref[h0, tok_slice, 0:128] = v0_h.astype(stage_dtype)
                v_stage_vref[h1, tok_slice, 0:128] = v1_h.astype(stage_dtype)
            else:
                k_stage_vref[h0, tok_slice, :] = k0_h
                k_stage_vref[h1, tok_slice, :] = k1_h
                v_stage_vref[h0, tok_slice, 0:128] = v0_h
                v_stage_vref[h1, tok_slice, 0:128] = v1_h


def _fast_rpam_b1_kernel(
    # Scalar prefetch (Memory: SMEM).
    cu_q_lens_ref: jax.Ref,  # Shape: (max_num_seqs + 1,) s32, Memory: SMEM
    q_offsets_ref: jax.Ref,  # Shape: (max_num_seqs,) s32, Memory: SMEM
    kv_cache_lens_ref: jax.Ref,  # Shape: (max_num_seqs,) s32, Memory: SMEM
    kv_new_lens_ref: jax.Ref,  # Shape: (max_num_seqs,) s32, Memory: SMEM
    # Inputs (Memory: HBM; actual_steps in SMEM).
    schedule_hbm_ref: schedule.RpaSchedule,
    # Shape: (num_kv_heads, T, q_per_kv//2, 2, 128) bf16, Memory: HBM
    q_hbm_ref: jax.Ref,
    new_kv_hbm_ref: jax.Ref,  # Shape: (T, kv_hbm_stride, 4, 128) f8e4m3fn, Memory: HBM
    # Shape: (num_pages, page_size, kv_hbm_stride, 4, 128) f8e4m3fn, Memory: HBM
    kv_cache_hbm_ref: jax.Ref,
    lse_hbm_ref: jax.Ref | None,
    # Outputs (Memory: HBM, aliased to inputs).
    # Shape: (num_kv_heads, T, q_per_kv//2, 2, 128) bf16, Memory: HBM
    o_hbm_ref: jax.Ref,
    o_kv_cache_hbm_ref: jax.Ref,
    o_lse_hbm_ref: jax.Ref | None = None,
    *,
    cfgs: configs.RpaConfigs,
    computer_cls: type[schedule.BaseMetadataComputer] = schedule.BaseMetadataComputer,
) -> None:
    """Fast TP=1 RPAm Pallas kernel: zero-scale Dual-FP8, tq=128 zero-spill QK, dyn_slot
    P
    barrier, M=1024/2048 WS FP8 PV.
    """
    del o_kv_cache_hbm_ref, lse_hbm_ref, o_lse_hbm_ref

    is_v6e = pltpu.get_tpu_info().generation == 6
    req_m_pv, req_tq, use_fp8_qk = _COMPUTE_MODES[FAST_COMPUTE_MODE]
    if is_v6e:
        # TPU v6e lacks a native FP8xFP8 MXU; use the BF16 MXU with 256-row PV
        # tiles split into two K=256 passes (fills the 256x256 MXU, <=64 VREGs).
        req_m_pv = 256
        req_tq = 128
        use_fp8_qk = False
    stage_dtype = jnp.bfloat16 if is_v6e else cfgs.serve.dtype_kv
    p_dtype = jnp.bfloat16 if is_v6e else jnp.float8_e4m3fn
    use_dyn_p_barrier = FAST_P_BARRIER == "dyn_slot"

    actual_steps = schedule_hbm_ref.actual_steps[
        0
    ]  # Shape: () s32, Memory: SMEM scalar

    # Fast early exit when actual_steps == 0 (pure decode steps -> ~0.8 us device time).
    @pl.when(actual_steps > 0)
    def _non_empty_rpam():
        num_kv_heads = cfgs.model.num_kv_heads  # 8
        head_dim = cfgs.aligned_q_head_dim  # 128
        q_per_kv = cfgs.aligned_num_q_heads_per_kv_head  # 8
        half_bq = 128 // q_per_kv  # 16 query tokens per 128-row half
        total_q_rows = cfgs.bq_sz * q_per_kv  # 2048
        tq_256 = _FAST_BQ_C_SZ_BASE * q_per_kv  # 256 (Path B, init, Q staging, O store)
        num_chunks_256 = total_q_rows // tq_256  # 8
        tq = req_tq if (total_q_rows % req_tq == 0) else tq_256  # 128 or 256 for Path A
        num_chunks = total_q_rows // tq  # 16 (tq=128) or 8 (tq=256)
        bkv = cfgs.bkv_sz  # 256
        s512 = 2 * bkv  # 512 (coalesced Path A width)

        # Generalize cleanly if total_q_rows is not divisible by req_m_pv.
        if total_q_rows % req_m_pv == 0 and req_m_pv % tq == 0:
            m_pv = req_m_pv  # 1024 or 2048
        elif total_q_rows % 1024 == 0:
            m_pv = 1024
        elif total_q_rows % 512 == 0:
            m_pv = 512
        else:
            m_pv = tq_256
        chunks_per_pv = m_pv // tq  # 4, 8, or 16
        num_pv_groups = num_chunks // chunks_per_pv  # 2 (M=1024) or 1 (M=2048)

        target_head_unroll = (
            min(_FAST_HEAD_UNROLL, num_kv_heads) if (num_kv_heads % 2 == 0) else 1
        )
        head_unroll = (
            target_head_unroll
            if (target_head_unroll >= 1 and num_kv_heads % target_head_unroll == 0)
            else 1
        )
        path_b_unroll = 2 if (num_kv_heads % 2 == 0) else 1

        k_scale_val = 1.0 if cfgs.serve.scale_k is None else float(cfgs.serve.scale_k)
        v_scale_val = None if cfgs.serve.scale_v is None else float(cfgs.serve.scale_v)
        q_eff_scale = float(cfgs.model.sm_scale) * k_scale_val * _LOG2E

        # Direct zero-scale FP8 Q (dual_S1) stays inside normal f8e4m3fn dynamic range
        # [0.0156, 448.0] whenever 0.02 <= q_eff_scale <= 64.0; outside that range
        # gracefully fall back to exact BF16 Q@K^T.
        use_fp8_qk_eff = use_fp8_qk and (0.02 <= q_eff_scale <= 64.0)

        # 8-slot KV DMA ring (5.00 MiB, bitwise step & 7) + 2-slot Output DMA ring (8.00
        # MiB).
        kv_spec = pl.BlockSpec(
            block_shape=cfgs.kv_vmem_shape,
            memory_space=pltpu.VMEM,
            index_map=lambda i: (i,),
            pipeline_mode=pl.Buffered(buffer_count=_KV_FAST_SLOTS, use_lookahead=False),
        )
        o_spec = pl.BlockSpec(
            block_shape=cfgs.q_vmem_shape,
            memory_space=pltpu.VMEM,
            index_map=lambda i: (i,),
            pipeline_mode=pl.Buffered(
                buffer_count=configs.NUM_OUTPUT_SLOTS, use_lookahead=False
            ),
        )
        kv_alloc = bref_override.KVBufferedRefHeadAlongSublane.input_output(
            spec=kv_spec,
            dtype_or_type=kv_cache_hbm_ref,
            buffer_count=_KV_FAST_SLOTS,
            use_lookahead=False,
            cfgs=cfgs,
        )
        o_alloc = bref_override.BatchingORef.output(
            spec=o_spec,
            dtype_or_type=q_hbm_ref,
            buffer_count=configs.NUM_OUTPUT_SLOTS,
            use_lookahead=False,
            cfgs=cfgs,
        )

        # Universal V_aug = [V | 1.0]: 256 columns saturating TPU v7x MXU width.
        v_cols = 256
        # Extra 128 rows on disjoint p_buf0/1 & p_mask0/1 prevent MLIR bounds analysis
        # from folding runtime-opaque dyn_zero (always 0 at runtime) back to constant 0.
        p_buf_rows = m_pv + 128 if use_dyn_p_barrier else m_pv
        p_mask_rows = tq_256 + 128 if use_dyn_p_barrier else tq_256

        # Explicit VMEM footprint: 36.25 - 39.94 MiB (56.7% - 62.5% of 63.94 MiB TPU v7x
        # budget).
        scoped_kwargs = dict(
            kv_alloc=kv_alloc,  # 5.00 MiB
            o_alloc=o_alloc,  # 8.00 MiB
            schedule_ref=computer_cls.get_rpa_schedule(cfgs).scratch_shapes(),  # SMEM
            dma_sem=pltpu.SemaphoreType.DMA((2,)),  # [0]: sched, [1]: Q
            q_dma_vmem=pltpu.VMEM(cfgs.q_vmem_shape, dtype=jnp.bfloat16),  # 4.00 MiB
            q_work_vmem=pltpu.VMEM(
                (num_kv_heads, total_q_rows, head_dim), jnp.bfloat16
            ),  # 4.00 MiB
            q_fp8_vmem=(
                pltpu.VMEM((num_kv_heads, total_q_rows, head_dim), jnp.float8_e4m3fn)
                if use_fp8_qk_eff
                else None
            ),  # 0 or 2.00 MiB
            k_stage_vmem=pltpu.VMEM(
                (num_kv_heads, s512, head_dim), stage_dtype
            ),  # 0.50 MiB (f8) or 0.25-0.50 MiB (bf16 on v6e)
            v_stage_vmem=pltpu.VMEM(
                (num_kv_heads, s512, v_cols), stage_dtype
            ),  # 1.00 MiB (V_aug)
            m_scratch_ref=pltpu.VMEM(
                cfgs.lm_scratch_shape, dtype=jnp.bfloat16
            ),  # 4.00 MiB
            l_scratch_ref=pltpu.VMEM(
                cfgs.lm_scratch_shape, dtype=jnp.bfloat16
            ),  # 4.00 MiB
            acc_scratch_ref=pltpu.VMEM(
                cfgs.acc_scratch_shape, dtype=jnp.bfloat16
            ),  # 4.00 MiB
            # Two completely disjoint VMEM buffers for Path A P (zero false WAR
            # hazard!).
            p_buf0_vmem=pltpu.VMEM((p_buf_rows, s512), p_dtype),  # 0.25-1.06 MiB
            p_buf1_vmem=pltpu.VMEM((p_buf_rows, s512), p_dtype),  # 0.25-1.06 MiB
            alpha_buf_vmem=pltpu.VMEM(
                (2, m_pv, head_dim), jnp.bfloat16
            ),  # 0.50-1.00 MiB
            # Two disjoint VMEM buffers for exact BF16 Path B P.
            p_mask0_vmem=pltpu.VMEM((p_mask_rows, bkv), jnp.bfloat16),  # 0.125-0.19 MiB
            p_mask1_vmem=pltpu.VMEM((p_mask_rows, bkv), jnp.bfloat16),  # 0.125-0.19 MiB
            # [0]: skip_next, [1]: cur_q_src, [2]: o_cnt, [3]: o_s0, [4]: o_s1, [5]:
            # dyn_zero
            state_smem=pltpu.SMEM((6,), jnp.int32),
        )

        @pl.with_scoped(**scoped_kwargs)
        def _run_fast(
            kv_alloc,
            o_alloc,
            schedule_ref,
            dma_sem,
            q_dma_vmem,
            q_work_vmem,
            q_fp8_vmem,
            k_stage_vmem,
            v_stage_vmem,
            m_scratch_ref,
            l_scratch_ref,
            acc_scratch_ref,
            p_buf0_vmem,
            p_buf1_vmem,
            alpha_buf_vmem,
            p_mask0_vmem,
            p_mask1_vmem,
            state_smem,
        ):
            num_lanes = pltpu.get_tpu_info().num_lanes  # 128

            q_dma_flat = q_dma_vmem.bitcast(jnp.uint32).reshape(-1, num_lanes)
            kv_dma_flat = kv_alloc.window_ref.bitcast(jnp.uint32).reshape(-1, num_lanes)

            def _zero_flat_ref(flat_ref):
                """Compact @pl.loop VMEM zeroing (~10 static bundles, 0 spills)."""
                total_rows = flat_ref.shape[0]
                n_blocks = total_rows // 128

                @pl.loop(0, n_blocks)
                def _z(i):
                    off = pl.multiple_of(i * 128, 128)
                    flat_ref[pl.ds(off, 128), :] = jnp.zeros(
                        (128, num_lanes), dtype=jnp.uint32
                    )

                rem_rows = total_rows % 128
                if rem_rows > 0:
                    flat_ref[n_blocks * 128 : total_rows, :] = jnp.zeros(
                        (rem_rows, num_lanes), dtype=jnp.uint32
                    )

            # One-time compact VMEM initialization (NaN prevention + universal V_aug
            # ones column).
            @pl.loop(0, num_kv_heads)
            def _init_head(h):
                @pl.loop(0, num_chunks_256)
                def _init_chunk(c):
                    q_off = pl.multiple_of(c * 256, 256)
                    # Store: Registers -> VMEM, Shape: (256, 128) bf16
                    m_scratch_ref[h, pl.ds(q_off, 256), :] = jnp.full(
                        (256, head_dim), -jnp.inf, dtype=jnp.bfloat16
                    )
                    l_scratch_ref[h, pl.ds(q_off, 256), :] = jnp.zeros(
                        (256, head_dim), dtype=jnp.bfloat16
                    )
                    acc_scratch_ref[h, pl.ds(q_off, 256), :] = jnp.zeros(
                        (256, head_dim), dtype=jnp.bfloat16
                    )

                # Initialize columns 128:256 of v_stage_vmem to exact 1.0 ONCE per
                # kernel call.
                # Feeds idle MXU columns for free f32 rowsum in both Path A and Path B.
                ones_v = jnp.ones((256, 128), dtype=jnp.float32).astype(
                    stage_dtype
                )  # Shape: (256, 128) stage_dtype, Memory: Registers
                v_stage_vmem[h, 0:256, 128:256] = ones_v
                v_stage_vmem[h, 256:512, 128:256] = ones_v

            _zero_flat_ref(q_dma_flat)
            _zero_flat_ref(kv_dma_flat)

            # cur_q_src = -1 ensures step 0 always fetches and pre-scales the first Q
            # block.
            state_smem[1] = -1
            # Runtime-opaque zero (always 0 since kv_cache_lens >= 0; 128 fallback stays
            # in-bounds for (m_pv + 128, s512) and blocks MLIR constant/bounds
            # folding!).
            state_smem[5] = jnp.where(kv_cache_lens_ref[0] >= 0, 0, 128)

            def _fetch_and_stage_q(step, q_base):
                """Lazy HBM -> VMEM Q fetch (once per Q block) + pre-scaling (+
                conditional
                FP8 Q).
                """
                q_src, q_sz = schedule_ref.get_dma_q(step, 0)
                q_wait_lanes = schedule_ref.total_wait_q_in[step]

                # Clear stale tail tokens only on partial Q blocks (once per sequence).
                @pl.when(q_sz < cfgs.bq_sz)
                def _zero_q_tail():
                    _zero_flat_ref(q_dma_flat)

                # Transfer: HBM -> VMEM, Shape: (num_kv_heads, q_sz, q_per_kv//2, 2,
                # 128) bf16
                pltpu.make_async_copy(
                    q_hbm_ref.at[:, pl.ds(q_src, q_sz)],
                    q_dma_vmem.at[0, :, pl.ds(0, q_sz)],
                    dma_sem.at[1],
                ).start()
                pltpu.make_async_copy(
                    q_dma_flat.at[pl.ds(0, q_wait_lanes), :],
                    q_dma_flat.at[pl.ds(0, q_wait_lanes), :],
                    dma_sem.at[1],
                ).wait()

                # Pre-scale Q once into contiguous VMEM (amortized across 11-45 KV
                # steps).
                @pl.loop(0, num_kv_heads)
                def _stage_head(h):
                    q_h_u32 = (
                        q_dma_vmem.at[0, h].bitcast(jnp.uint32).reshape(-1, head_dim)
                    )

                    @pl.loop(0, num_chunks_256)
                    def _stage_chunk(c):
                        u_off = pl.multiple_of(c * 128, 128)
                        q_off = pl.multiple_of(c * 256, 256)
                        # Load: VMEM -> Registers, Shape: (128, 128) u32 -> (256, 128)
                        # bf16
                        q_raw_u32 = q_h_u32[pl.ds(u_off, 128), :]
                        q_raw = pltpu.bitcast(
                            q_raw_u32, jnp.bfloat16
                        )  # Shape: (256, 128) bf16
                        q_scaled = (
                            q_raw.astype(jnp.float32) * jnp.float32(q_eff_scale)
                        ).astype(
                            jnp.bfloat16
                        )  # Shape: (256, 128) bf16, Memory: Registers
                        # Store: Registers -> VMEM (used by Path B & exact-QK Path A)
                        q_work_vmem[h, pl.ds(q_off, 256), :] = q_scaled

                if use_fp8_qk_eff:
                    # Stage zero-scale FP8 Q (dual_S1) ONLY when q_base >= 1536!
                    # Short contexts (Case 6) skip this completely (zero staging
                    # overhead).
                    @pl.when(q_base >= _FP8_QK_MIN_Q_BASE)
                    def _stage_q_fp8():
                        @pl.loop(0, num_kv_heads)
                        def _stage_head_fp8(h):
                            @pl.loop(0, num_chunks_256)
                            def _stage_chunk_fp8(c):
                                q_off = pl.multiple_of(c * 256, 256)
                                # Load: VMEM -> Registers, Shape: (256, 128) bf16
                                q_s = q_work_vmem[h, pl.ds(q_off, 256), :]
                                # Direct zero-scale FP8 quantization (no q_scale_vmem,
                                # no post-QK mul!)
                                q_fp8 = jnp.clip(
                                    q_s.astype(jnp.float32),
                                    jnp.float32(-448.0),
                                    jnp.float32(448.0),
                                ).astype(
                                    jnp.float8_e4m3fn
                                )  # Shape: (256, 128) f8 (8 VREGs)
                                # Store: Registers -> VMEM
                                q_fp8_vmem[h, pl.ds(q_off, 256), :] = q_fp8

                state_smem[1] = q_src

            # -----------------------------------------------------------------
            # Path A (Unmasked Coalesced S=512): Dual-FP8 / FP8-PV + V_aug + Disjoint P
            # -----------------------------------------------------------------
            p_bufs = (p_buf0_vmem, p_buf1_vmem)
            p_masks = (p_mask0_vmem, p_mask1_vmem)

            def _emit_vmem_pv_512(
                h_ref: jax.Array,  # Scalar KV head index
                pv_slot: int,  # Static disjoint buffer index (0 or 1)
                q_base_row: int,  # Static starting query row (multiple of m_pv)
                dyn_zero: jax.Array,  # Runtime-opaque 0 from state_smem[5]
            ) -> None:
                """Weight-stationary M=1024/2048 FP8 P @ V_aug streaming P from disjoint
                p_buf.
                """
                p_ref = p_bufs[pv_slot]
                if is_v6e:
                    # Split K=512 into two K=256 BF16 MXU passes (each (256,256) bf16 =
                    # 32 VREGs, no spills on the 256x256 v6e MXU) and fold
                    # acc_scratch/l_scratch between passes to keep peak VREGs <= 64.
                    v0 = v_stage_vmem[h_ref, 0:bkv, :]
                    if use_dyn_p_barrier:
                        r_base = pl.multiple_of(dyn_zero, 128)
                        p0_lhs = p_ref[pl.ds(r_base, m_pv), 0:bkv]
                    else:
                        p0_lhs = p_ref[0:m_pv, 0:bkv]
                    pv0 = lax.dot(
                        p0_lhs,
                        v0,
                        dimension_numbers=(([1], [0]), ((), ())),
                        preferred_element_type=jnp.float32,
                    ).astype(jnp.bfloat16)
                    for sub in range(chunks_per_pv):
                        r0 = sub * tq
                        r1 = r0 + tq
                        q_sl = slice(q_base_row + r0, q_base_row + r1)
                        alpha_sub = alpha_buf_vmem[pv_slot, r0:r1, :]
                        acc_prev = acc_scratch_ref[h_ref, q_sl, :]
                        acc_scratch_ref[h_ref, q_sl, :] = (
                            alpha_sub * acc_prev + pv0[r0:r1, 0:128]
                        )
                        l_prev = l_scratch_ref[h_ref, q_sl, :]
                        l_scratch_ref[h_ref, q_sl, :] = (
                            alpha_sub * l_prev + pv0[r0:r1, 128:256]
                        )

                    v1 = v_stage_vmem[h_ref, bkv:s512, :]
                    if use_dyn_p_barrier:
                        r_base = pl.multiple_of(dyn_zero, 128)
                        p1_lhs = p_ref[pl.ds(r_base, m_pv), bkv:s512]
                    else:
                        p1_lhs = p_ref[0:m_pv, bkv:s512]
                    pv1 = lax.dot(
                        p1_lhs,
                        v1,
                        dimension_numbers=(([1], [0]), ((), ())),
                        preferred_element_type=jnp.float32,
                    ).astype(jnp.bfloat16)
                    for sub in range(chunks_per_pv):
                        r0 = sub * tq
                        r1 = r0 + tq
                        q_sl = slice(q_base_row + r0, q_base_row + r1)
                        acc_scratch_ref[h_ref, q_sl, :] = (
                            acc_scratch_ref[h_ref, q_sl, :] + pv1[r0:r1, 0:128]
                        )
                        l_scratch_ref[h_ref, q_sl, :] = (
                            l_scratch_ref[h_ref, q_sl, :] + pv1[r0:r1, 128:256]
                        )
                    return

                # Load: VMEM -> Registers, Shape: (512, 256) f8e4m3fn (32 VREGs; cols
                # 128:256 == 1.0)
                v_mat = v_stage_vmem[h_ref, 0:s512, :]
                if use_dyn_p_barrier:
                    r_base = pl.multiple_of(dyn_zero, 128)
                    # Load: VMEM -> Registers (4x-packed f8 VLD, mem2reg-proof!), Shape:
                    # (m_pv, 512) f8
                    p_lhs = p_ref[pl.ds(r_base, m_pv), 0:s512]
                else:
                    p_lhs = p_ref[0:m_pv, 0:s512]

                # Native 2x FP8 MXU: (m_pv, 512) f8 @ (512, 256) f8 -> (m_pv, 256) bf16
                pv_out = lax.dot(
                    p_lhs,
                    v_mat,
                    dimension_numbers=(([1], [0]), ((), ())),
                    preferred_element_type=jnp.float32,
                ).astype(jnp.bfloat16)  # Shape: (m_pv, 256) bf16, Memory: Registers

                # Update acc_scratch and l_scratch in tq-row slices matching
                # alpha_buf_vmem chunks.
                for sub in range(chunks_per_pv):
                    r0 = sub * tq
                    r1 = r0 + tq
                    q_sl = slice(q_base_row + r0, q_base_row + r1)
                    # Load: VMEM -> Registers, Shape: (tq, 128) bf16 (8 or 16 VREGs)
                    alpha_sub = alpha_buf_vmem[pv_slot, r0:r1, :]
                    acc_prev = acc_scratch_ref[h_ref, q_sl, :]
                    # Store: Registers -> VMEM
                    acc_scratch_ref[h_ref, q_sl, :] = (
                        alpha_sub * acc_prev + pv_out[r0:r1, 0:128]
                    )
                    # Columns 128:256 carry exact f32-accumulated p_rowsum broadcast to
                    # 128 lanes!
                    l_prev = l_scratch_ref[h_ref, q_sl, :]
                    l_scratch_ref[h_ref, q_sl, :] = (
                        alpha_sub * l_prev + pv_out[r0:r1, 128:256]
                    )

            def _compute_unmasked_512_m_ws():
                """Hot Path A: N=512 QK (Dual-FP8 or BF16) + disjoint VMEM P + WS
                M=1024/2048 FP8 P@V_aug.
                """
                num_head_iters = num_kv_heads // head_unroll
                dyn_zero = state_smem[
                    5
                ]  # Shape: () s32 (runtime 0), Memory: SMEM -> SREG

                @pl.loop(0, num_head_iters)
                def _head_group_loop(g):
                    h_list = [g * head_unroll + u for u in range(head_unroll)]

                    prev_h = None
                    prev_q_base = 0
                    prev_slot = 0
                    pv_step = 0

                    for h in h_list:
                        for pv_g in range(num_pv_groups):
                            cur_slot = pv_step & 1
                            cur_q_base = pv_g * m_pv
                            p_cur_ref = p_bufs[cur_slot]

                            for sub in range(chunks_per_pv):
                                c = pv_g * chunks_per_pv + sub
                                q_slice = slice(c * tq, (c + 1) * tq)
                                buf_r0 = sub * tq
                                buf_r1 = buf_r0 + tq

                                # 1. Single N=512 Q @ K_512^T: MXU 0 gets K0, MXU 1 gets
                                # K1!
                                # Load: VMEM -> Registers, Shape: (512, 128) f8 (16
                                # VREGs)
                                k_512 = k_stage_vmem[h, 0:s512, :]
                                if use_fp8_qk_eff:
                                    # Native 2x FP8 Q@K^T (dual_S1): (tq, 128) f8 (4 or
                                    # 8 VREGs)
                                    q_c = q_fp8_vmem[h, q_slice, :]
                                else:
                                    # Exact BF16 Q@K^T: (tq, 128) bf16 (8 or 16 VREGs)
                                    q_c = q_work_vmem[h, q_slice, :]

                                # Shape: (tq, 512) bf16 (32 VREGs at tq=128 -> zero qk
                                # spills; 64 at tq=256)
                                qk_512 = lax.dot(
                                    q_c,
                                    k_512,
                                    dimension_numbers=(([1], [1]), ((), ())),
                                    preferred_element_type=jnp.float32,
                                ).astype(jnp.bfloat16)

                                qk_c0 = qk_512[
                                    :, 0:128
                                ]  # Shape: (tq, 128) bf16 (zero-cost slice)
                                qk_c1 = qk_512[:, 128:256]  # Shape: (tq, 128) bf16
                                qk_c2 = qk_512[:, 256:384]  # Shape: (tq, 128) bf16
                                qk_c3 = qk_512[:, 384:512]  # Shape: (tq, 128) bf16

                                # 2. Fused s=512 online softmax max via single 128-wide
                                # XLU reduction.
                                m_col = jnp.maximum(
                                    jnp.maximum(qk_c0, qk_c1),
                                    jnp.maximum(qk_c2, qk_c3),
                                )  # Shape: (tq, 128) bf16 (8 or 16 VREGs)
                                m_curr = jnp.max(
                                    m_col, axis=-1, keepdims=True
                                )  # Shape: (tq, 1) bf16

                                m_prev = m_scratch_ref[
                                    h, q_slice, :
                                ]  # Shape: (tq, 128) bf16, Load: VMEM -> Regs
                                m_next = jnp.maximum(
                                    m_prev, m_curr
                                )  # Shape: (tq, 128) bf16
                                m_scratch_ref[h, q_slice, :] = (
                                    m_next  # Store: Registers -> VMEM
                                )

                                alpha = jnp.exp2(
                                    m_prev - m_next
                                )  # Shape: (tq, 128) bf16
                                alpha_buf_vmem[cur_slot, buf_r0:buf_r1, :] = alpha

                                # 3. Exact 2^8 = 256.0 shift (< 448 f8e4m3fn max);
                                # cancels identically in acc / l!
                                # Direct bf16 -> f8e4m3fn cast skips explicit f32 upcast
                                # & clip.
                                m_shift = m_next - jnp.bfloat16(
                                    8.0
                                )  # Shape: (tq, 128) bf16

                                if tq == 128:
                                    r_dyn = (
                                        pl.multiple_of(dyn_zero + buf_r0, 128)
                                        if use_dyn_p_barrier
                                        else None
                                    )
                                    for col_idx, qk_col in enumerate(
                                        (qk_c0, qk_c1, qk_c2, qk_c3)
                                    ):
                                        c0 = col_idx * 128
                                        # Shape: (128, 128) bf16 (8 VREGs) -> (128, 128)
                                        # f8 (4 VREGs)
                                        p_col_bf16 = jnp.exp2(qk_col - m_shift)
                                        p_col_store = (
                                            p_col_bf16
                                            if p_dtype == jnp.bfloat16
                                            else p_col_bf16.astype(p_dtype)
                                        )
                                        if use_dyn_p_barrier:
                                            p_cur_ref[
                                                pl.ds(r_dyn, 128), c0 : c0 + 128
                                            ] = p_col_store
                                        else:
                                            p_cur_ref[buf_r0:buf_r1, c0 : c0 + 128] = (
                                                p_col_store
                                            )
                                else:
                                    for col_idx, qk_col in enumerate(
                                        (qk_c0, qk_c1, qk_c2, qk_c3)
                                    ):
                                        c0 = col_idx * 128
                                        for h_idx in range(2):
                                            hr0 = h_idx * 128
                                            hr1 = hr0 + 128
                                            p_half_bf16 = jnp.exp2(
                                                qk_col[hr0:hr1, :] - m_shift[hr0:hr1, :]
                                            )
                                            p_half_store = (
                                                p_half_bf16
                                                if p_dtype == jnp.bfloat16
                                                else p_half_bf16.astype(p_dtype)
                                            )
                                            if use_dyn_p_barrier:
                                                r_dyn = pl.multiple_of(
                                                    dyn_zero + buf_r0 + hr0, 128
                                                )
                                                p_cur_ref[
                                                    pl.ds(r_dyn, 128), c0 : c0 + 128
                                                ] = p_half_store
                                            else:
                                                p_cur_ref[
                                                    buf_r0 + hr0 : buf_r0 + hr1,
                                                    c0 : c0 + 128,
                                                ] = p_half_store

                                # 4. Fire previous group's PV AFTER sub==0 softmax (0
                                # live QK/P VREGs!).
                                # Disjoint p_bufs[prev_slot] vs p_bufs[cur_slot] -> zero
                                # WAR hazard!
                                if sub == 0 and prev_h is not None:
                                    _emit_vmem_pv_512(
                                        prev_h, prev_slot, prev_q_base, dyn_zero
                                    )

                            prev_h = h
                            prev_q_base = cur_q_base
                            prev_slot = cur_slot
                            pv_step += 1

                    # Drain final pipelined PV for the 8-head group.
                    if prev_h is not None:
                        _emit_vmem_pv_512(prev_h, prev_slot, prev_q_base, dyn_zero)

            # -----------------------------------------------------------------
            # Path B (Masked Diagonal / Ragged Single S=256):
            # Exact BF16 + Universal V_aug + 128x128 Quadrant Mask + Disjoint P + 2-Head
            # Unroll
            # -----------------------------------------------------------------

            def _emit_masked_pv_256(
                h_ref: jax.Array,
                pv_slot: int,
                q_sl: slice,
                dyn_zero: jax.Array,
            ) -> None:
                """Exact BF16 s=256 P@V_aug streaming from disjoint p_masks."""
                p_m_ref = p_masks[pv_slot]
                # Load: VMEM -> Registers, Shape: (256, 256) f8e4m3fn (16 VREGs; cols
                # 128:256 == 1.0)
                v0 = v_stage_vmem[h_ref, 0:bkv, :]
                if use_dyn_p_barrier:
                    r_base = pl.multiple_of(dyn_zero, 128)
                    p_lhs = p_m_ref[pl.ds(r_base, tq_256), 0:bkv]
                else:
                    p_lhs = p_m_ref[0:tq_256, 0:bkv]

                pv_out = lax.dot(
                    p_lhs,
                    v0,
                    dimension_numbers=(([1], [0]), ((), ())),
                    preferred_element_type=jnp.float32,
                ).astype(
                    jnp.bfloat16
                )  # Shape: (256, 256) bf16 (32 VREGs), Memory: Registers
                alpha_m = alpha_buf_vmem[
                    pv_slot, 0:tq_256, :
                ]  # Shape: (256, 128) bf16 (16 VREGs)
                acc_prev = acc_scratch_ref[h_ref, q_sl, :]
                acc_scratch_ref[h_ref, q_sl, :] = alpha_m * acc_prev + pv_out[:, 0:128]
                # Universal V_aug fuses exact f32 rowsum -> 0 ADD_REDUCE_BF16!
                l_prev = l_scratch_ref[h_ref, q_sl, :]
                l_scratch_ref[h_ref, q_sl, :] = alpha_m * l_prev + pv_out[:, 128:256]

            def _compute_masked_256(causal_offset):
                """Overhauled Path B: V_aug + 128x128 quadrant s32 mask + disjoint P +
                2-head unroll.
                """
                num_b_iters = num_kv_heads // path_b_unroll
                mask_val = jnp.bfloat16(cfgs.model.mask_value)
                dyn_zero = state_smem[
                    5
                ]  # Shape: () s32 (runtime 0), Memory: SMEM -> SREG

                @pl.loop(0, num_b_iters)
                def _head_group_b(g):
                    h_list = [g * path_b_unroll + u for u in range(path_b_unroll)]

                    # Single (128, 128) s32 template (16 VREGs) reused across all 4
                    # quadrants.
                    kv_iota_128 = lax.broadcasted_iota(jnp.int32, (128, 128), 1)
                    q_iota_128 = (
                        lax.broadcasted_iota(jnp.int32, (128, 128), 0) // q_per_kv
                    )
                    diff_128 = (
                        q_iota_128 - kv_iota_128
                    )  # Shape: (128, 128) s32 (16 VREGs)

                    prev_h = None
                    prev_q_slice = None
                    prev_slot = 0
                    pv_step = 0

                    for h in h_list:
                        for c in range(num_chunks_256):
                            cur_slot = pv_step & 1
                            q_slice = slice(c * tq_256, (c + 1) * tq_256)
                            p_m_cur = p_masks[cur_slot]

                            # 1. QK(c): Load q_c (16 VREGs), k0 (8 VREGs) -> qk_b (32
                            # VREGs).
                            q_c = q_work_vmem[
                                h, q_slice, :
                            ]  # Shape: (256, 128) bf16, Load: VMEM -> Regs
                            k0 = k_stage_vmem[
                                h, 0:bkv, :
                            ]  # Shape: (256, 128) f8, Load: VMEM -> Regs
                            qk_b = lax.dot(
                                q_c,
                                k0,
                                dimension_numbers=(([1], [1]), ((), ())),
                                preferred_element_type=jnp.float32,
                            ).astype(jnp.bfloat16)  # Shape: (256, 256) bf16 (32 VREGs)

                            # 2. Quadrant-split 128x128 causal mask + softmax in two
                            # 128-row halves.
                            bq_start = c * _FAST_BQ_C_SZ_BASE
                            off0 = causal_offset - bq_start

                            for h_r in range(2):
                                hr0 = h_r * 128
                                hr1 = hr0 + 128
                                row_off = off0 if h_r == 0 else (off0 - half_bq)
                                q_half_sl = slice(c * tq_256 + hr0, c * tq_256 + hr1)

                                qk_h0 = jnp.where(
                                    diff_128 >= row_off,
                                    qk_b[hr0:hr1, 0:128],
                                    mask_val,
                                )  # Shape: (128, 128) bf16 (8 VREGs)
                                qk_h1 = jnp.where(
                                    diff_128 >= (row_off + 128),
                                    qk_b[hr0:hr1, 128:256],
                                    mask_val,
                                )  # Shape: (128, 128) bf16 (8 VREGs)

                                m_curr_h = jnp.max(
                                    jnp.maximum(qk_h0, qk_h1), axis=-1, keepdims=True
                                )  # Shape: (128, 1) bf16
                                m_prev_h = m_scratch_ref[
                                    h, q_half_sl, :
                                ]  # Shape: (128, 128) bf16
                                m_next_h = jnp.maximum(
                                    m_prev_h, m_curr_h
                                )  # Shape: (128, 128) bf16
                                m_scratch_ref[h, q_half_sl, :] = (
                                    m_next_h  # Store: Registers -> VMEM
                                )

                                alpha_h = jnp.exp2(
                                    m_prev_h - m_next_h
                                )  # Shape: (128, 128) bf16
                                alpha_buf_vmem[cur_slot, hr0:hr1, :] = alpha_h

                                # Match exact 2^8 shift with Path A so 2^8 cancels
                                # identically in acc / l!
                                m_shift_h = m_next_h - jnp.bfloat16(8.0)

                                p_h0 = jnp.exp2(
                                    qk_h0 - m_shift_h
                                )  # Shape: (128, 128) bf16 (8 VREGs)
                                p_h1 = jnp.exp2(
                                    qk_h1 - m_shift_h
                                )  # Shape: (128, 128) bf16 (8 VREGs)
                                if use_dyn_p_barrier:
                                    r_dyn = pl.multiple_of(dyn_zero + hr0, 128)
                                    p_m_cur[pl.ds(r_dyn, 128), 0:128] = p_h0
                                    p_m_cur[pl.ds(r_dyn, 128), 128:256] = p_h1
                                else:
                                    p_m_cur[hr0:hr1, 0:128] = p_h0
                                    p_m_cur[hr0:hr1, 128:256] = p_h1

                            # 3. Fire PV(prev) AFTER Softmax(c) when QK/P/mask VREGs are
                            # dead!
                            if prev_h is not None and prev_q_slice is not None:
                                _emit_masked_pv_256(
                                    prev_h, prev_slot, prev_q_slice, dyn_zero
                                )

                            prev_h = h
                            prev_q_slice = q_slice
                            prev_slot = cur_slot
                            pv_step += 1

                    # Drain final pipelined PV for the 2-head group.
                    if prev_h is not None and prev_q_slice is not None:
                        _emit_masked_pv_256(prev_h, prev_slot, prev_q_slice, dyn_zero)

            def _normalize_store_and_reset_m(out_slot):
                """Normalizes acc/l (cancelling 2^8 shift) into o_alloc and resets m to
                -inf.
                """
                o_vref = o_alloc.window_ref.at[out_slot]

                @pl.loop(0, num_kv_heads)
                def _store_head(h):
                    o_u32 = o_vref.at[0, h].bitcast(jnp.uint32).reshape(-1, head_dim)

                    @pl.loop(0, num_chunks_256)
                    def _store_chunk(c):
                        q_off = pl.multiple_of(c * 256, 256)
                        u_off = pl.multiple_of(c * 128, 128)
                        # Load: VMEM -> Registers, Shape: (256, 128) bf16 -> f32
                        acc_c = acc_scratch_ref[h, pl.ds(q_off, 256), :].astype(
                            jnp.float32
                        )
                        l_c = l_scratch_ref[h, pl.ds(q_off, 256), :].astype(jnp.float32)
                        if v_scale_val is not None:
                            acc_c = acc_c * v_scale_val
                        out_c = lax.div(acc_c, l_c).astype(
                            jnp.bfloat16
                        )  # Shape: (256, 128) bf16
                        # Store: Registers -> VMEM
                        o_u32[pl.ds(u_off, 128), :] = pltpu.bitcast(out_c, jnp.uint32)
                        # Reset ONLY m_scratch to -inf; alpha = exp2(-inf - m) == 0
                        # resets l/acc.
                        m_scratch_ref[h, pl.ds(q_off, 256), :] = jnp.full(
                            (256, head_dim), -jnp.inf, dtype=jnp.bfloat16
                        )

            def execute_schedule_chunk_fast(start_step, num_steps):
                aligned_start_step = (start_step // 128) * 128
                prefix_steps = start_step - aligned_start_step

                flat_hbm = jax.tree_util.tree_leaves(schedule_hbm_ref)
                flat_smem = jax.tree_util.tree_leaves(schedule_ref)
                dma_list = []
                for h_leaf, s_leaf in zip(flat_hbm, flat_smem):
                    if jax.typeof(h_leaf).memory_space == pltpu.HBM:
                        element_size = s_leaf.shape[0] // cfgs.max_steps_ub
                        read_size = element_size * (num_steps + prefix_steps)
                        read_size = utils.align_to(read_size, 1024)
                        read_size = jnp.minimum(read_size, s_leaf.shape[0])

                        src_off = element_size * aligned_start_step
                        src_off = pl.multiple_of(src_off, 128)

                        copy = pltpu.make_async_copy(
                            h_leaf.at[pl.ds(src_off, read_size)],
                            s_leaf.at[pl.ds(0, read_size)],
                            dma_sem.at[0],
                        )
                        copy.start()
                        dma_list.append(copy)
                jax.tree.map(lambda x: x.wait(), dma_list)

                total_steps = num_steps + prefix_steps
                kv_bound = kv_alloc.bind(
                    src_ref=(kv_cache_hbm_ref, new_kv_hbm_ref, schedule_ref),
                    dst_ref=(kv_cache_hbm_ref, new_kv_hbm_ref, schedule_ref),
                )
                o_bound = o_alloc.bind(dst_ref=(o_hbm_ref, schedule_ref))

                state_smem[0] = 0  # skip_next = 0
                state_smem[2] = 0  # o_out_count = 0

                # Prologue: prefetch first 8 KV steps into slots 0..7.
                for init_s in range(_KV_FAST_SLOTS):
                    kv_bound.copy_in(init_s, init_s, total_steps)

                def _maybe_emit_output(step, is_last_k):
                    @pl.when(is_last_k)
                    def _emit_out():
                        cnt = state_smem[2]
                        out_slot = cnt & 1

                        @pl.when(cnt >= 2)
                        def _wait_prev_o():
                            prev_step = jnp.where(
                                out_slot == 0, state_smem[3], state_smem[4]
                            )
                            o_bound.wait_out(prev_step, out_slot, total_steps)

                        _normalize_store_and_reset_m(out_slot)
                        o_bound.copy_out(step, out_slot, total_steps)
                        state_smem[3] = jnp.where(out_slot == 0, step, state_smem[3])
                        state_smem[4] = jnp.where(out_slot == 1, step, state_smem[4])
                        state_smem[2] = cnt + 1

                @pl.loop(0, total_steps)
                def _step_loop_512(step):
                    is_skipped = state_smem[0] == 1

                    def _do_skip():
                        state_smem[0] = 0

                    def _do_active():
                        s_idx = schedule_ref.s_idx[step, 0]
                        is_valid = s_idx >= 0
                        q_idx = schedule_ref.q_idx[step, 0]
                        s_idx_safe = jnp.where(is_valid, s_idx, 0)
                        q_offset = jnp.where(is_valid, q_offsets_ref[s_idx_safe], 0)
                        q_base = q_idx * cfgs.bq_sz + q_offset

                        q_src, _ = schedule_ref.get_dma_q(step, 0)
                        need_q = is_valid & (q_src != state_smem[1])

                        @pl.when(need_q)
                        def _on_new_q():
                            _fetch_and_stage_q(step, q_base)

                        k_idx0 = schedule_ref.k_idx[step, 0]
                        total_kv_len = jnp.where(
                            is_valid,
                            kv_cache_lens_ref[s_idx_safe] + kv_new_lens_ref[s_idx_safe],
                            0,
                        )
                        k_id0 = jnp.where(is_valid, k_idx0 * bkv, 0)
                        causal_offset0 = k_id0 - q_base

                        is_last_k0 = schedule_ref.is_last_k[step, 0] == 1
                        has_next = step + 1 < total_steps
                        next_step_safe = jnp.where(has_next, step + 1, step)
                        s_idx1 = schedule_ref.s_idx[next_step_safe, 0]
                        q_idx1 = schedule_ref.q_idx[next_step_safe, 0]
                        is_last_k1 = schedule_ref.is_last_k[next_step_safe, 0] == 1
                        k_idx1 = schedule_ref.k_idx[next_step_safe, 0]
                        k_id1 = jnp.where(is_valid, k_idx1 * bkv, 0)

                        same_sq = (s_idx1 == s_idx) & (q_idx1 == q_idx)
                        unmasked0 = (k_id0 + bkv - 1 <= q_base) & (
                            k_id0 + bkv <= total_kv_len
                        )
                        unmasked1 = (k_id1 + bkv - 1 <= q_base) & (
                            k_id1 + bkv <= total_kv_len
                        )
                        can_coalesce = (
                            is_valid
                            & has_next
                            & same_sq
                            & jnp.logical_not(is_last_k0)
                            & jnp.logical_not(is_last_k1)
                            & unmasked0
                            & unmasked1
                        )
                        if use_fp8_qk_eff:
                            # Short contexts (q_base < 1536) keep exact BF16 Path B so
                            # Dual-FP8 passes strict atol=0.02, rtol=0.02 on all cases!
                            can_coalesce = can_coalesce & (q_base >= _FP8_QK_MIN_Q_BASE)

                        slot_mask = _KV_FAST_SLOTS - 1  # 7 for 8-slot bitwise ring
                        slot0 = step & slot_mask
                        slot1 = (step + 1) & slot_mask

                        def _run_coalesced_512():
                            kv_bound.wait_in(step, slot0, total_steps)
                            kv_bound.wait_in(step + 1, slot1, total_steps)
                            kv_bound.copy_out(step, slot0, total_steps)
                            kv_bound.copy_out(step + 1, slot1, total_steps)

                            _unpack_kv_slot_flat(
                                kv_alloc.window_ref.at[slot0],
                                k_stage_vmem,
                                v_stage_vmem,
                                0,
                                cfgs=cfgs,
                            )
                            _unpack_kv_slot_flat(
                                kv_alloc.window_ref.at[slot1],
                                k_stage_vmem,
                                v_stage_vmem,
                                bkv,
                                cfgs=cfgs,
                            )

                            _compute_unmasked_512_m_ws()

                            kv_bound.wait_out(step, slot0, total_steps)
                            kv_bound.wait_out(step + 1, slot1, total_steps)
                            kv_bound.copy_in(step + _KV_FAST_SLOTS, slot0, total_steps)
                            kv_bound.copy_in(
                                step + 1 + _KV_FAST_SLOTS, slot1, total_steps
                            )
                            state_smem[0] = 1  # Skip step + 1 on next loop iteration.

                        def _run_single_256():
                            kv_bound.wait_in(step, slot0, total_steps)
                            kv_bound.copy_out(step, slot0, total_steps)

                            _unpack_kv_slot_flat(
                                kv_alloc.window_ref.at[slot0],
                                k_stage_vmem,
                                v_stage_vmem,
                                0,
                                cfgs=cfgs,
                            )

                            _compute_masked_256(causal_offset0)
                            _maybe_emit_output(step, is_last_k0)

                            kv_bound.wait_out(step, slot0, total_steps)
                            kv_bound.copy_in(step + _KV_FAST_SLOTS, slot0, total_steps)

                        jax.lax.cond(can_coalesce, _run_coalesced_512, _run_single_256)

                    jax.lax.cond(is_skipped, _do_skip, _do_active)

                # Epilogue: drain up to 2 in-flight O writeback DMAs.
                cnt = state_smem[2]

                @pl.when(cnt >= 1)
                def _drain_o_last():
                    last_slot = (cnt - 1) & 1
                    last_step = jnp.where(last_slot == 0, state_smem[3], state_smem[4])
                    o_bound.wait_out(last_step, last_slot, total_steps)

                @pl.when(cnt >= 2)
                def _drain_o_prev():
                    prev_slot = (cnt - 2) & 1
                    prev_step = jnp.where(prev_slot == 0, state_smem[3], state_smem[4])
                    o_bound.wait_out(prev_step, prev_slot, total_steps)

            num_safe_step_iterations = pl.cdiv(actual_steps, cfgs.max_steps_ub)

            @pl.loop(0, num_safe_step_iterations)
            def _chunk_outer(step_idx):
                start = step_idx * cfgs.max_steps_ub
                rem = actual_steps % cfgs.max_steps_ub
                last_step_size = jnp.where(rem == 0, cfgs.max_steps_ub, rem)
                is_last_step = step_idx == num_safe_step_iterations - 1
                size = jnp.where(is_last_step, last_step_size, cfgs.max_steps_ub)
                execute_schedule_chunk_fast(start, size)

        _run_fast()


# ---------------------------------------------------------------------------
# Fast TP=2 (batch_size=2) LATCH3 RPAm Fast Path
# ---------------------------------------------------------------------------

SCHEDULE_MODE = "batched_4h"
PV_MODE = "k512_pv"
LOG2_E = 1.4426950408889634
MASK_VAL_F32 = -1.0e30
NUM_Q_RING_SLOTS = 6


def _hot_bq_c_sz() -> int:
    """Query chunk size for the hot path matching SCHEDULE_MODE."""
    return 16 if SCHEDULE_MODE == "batched_4h" else 32


def _fill_vmem_2d(ref_2d: jax.Ref, val: int | float):
    """Fill a 2D (rows, 128) VMEM ref via compact runtime @pl.loop (avoids unrolled
    VSTOREs).
    """
    # ref_2d: Shape (rows, 128), Memory: VMEM
    rows, cols = ref_2d.shape
    assert cols == 128
    if rows <= 128:
        ref_2d[...] = jnp.full((rows, cols), val, dtype=ref_2d.dtype)
        return
    # Tile-aligned chunk size (multiple of 16 satisfies both u32 (8) and bf16 (16)
    # sublane tiles)
    chunk = 256
    while chunk > 16 and (rows % chunk != 0):
        chunk //= 2
    if rows % chunk != 0:
        ref_2d[...] = jnp.full((rows, cols), val, dtype=ref_2d.dtype)
        return
    tile = jnp.full(
        (chunk, cols), val, dtype=ref_2d.dtype
    )  # Shape: (chunk, 128), Memory: Registers

    @pl.loop(0, rows // chunk)
    def _zero_loop(i):
        off = pl.multiple_of(i * chunk, chunk)
        ref_2d[pl.ds(off, chunk), :] = tile  # Store: Registers -> VMEM


def _can_use_fast_rpam_b2(cfgs: configs.RpaConfigs) -> bool:
    """Static predicate selecting the optimized TP=2 (batch_size=2) RPAm path."""
    is_v6e = pltpu.get_tpu_info().generation == 6
    kv_dtype_ok = (
        cfgs.serve.dtype_kv in (jnp.float8_e4m3fn, jnp.float8_e5m2)
        if is_v6e
        else cfgs.serve.dtype_kv == jnp.float8_e4m3fn
    )
    bkv_ok = (cfgs.bkv_sz == 256) if is_v6e else (cfgs.bkv_sz % 128 == 0)
    return (
        cfgs.mode == configs.RpaCase.MIXED
        and cfgs.serve.kv_layout == configs.KVLayout.HEAD_ALONG_SUBLANE
        and cfgs.batch_size == 2
        and not cfgs.serve.per_token_scale
        and not cfgs.serve.return_lse
        and cfgs.model.soft_cap is None
        and cfgs.model.sliding_window is None
        and cfgs.serve.attention_scope == configs.AttentionScope.FULL
        and cfgs.serve.scale_q is None
        and not cfgs.serve.mask_invalid_v
        and cfgs.serve.dtype_q == jnp.bfloat16
        and cfgs.serve.dtype_out == jnp.bfloat16
        and kv_dtype_ok
        and cfgs.model.num_kv_heads % 2 == 0
        and cfgs.serve.packing_kv == 4
        and cfgs.serve.packing_q == 2
        and bkv_ok
        and cfgs.bq_sz % 32 == 0
        and cfgs.aligned_q_head_dim == cfgs.compute_kv_head_dim == 128
        and cfgs.aligned_kv_head_dim == 128
    )


def _acc_update_bf16(
    acc_prev: jax.Array,  # Shape: (..., tq, head_dim) bf16, Memory: Registers
    alpha: jax.Array,  # Shape: (..., tq, 128) bf16, Memory: Registers
    pv_f32: jax.Array,  # Shape: (..., tq, head_dim) f32, Memory: Registers
    apply_v_scale: bool,
    v_scale_val: float,
    scratch_dtype: jnp.dtype,
) -> jax.Array:
    """Rescale previous bf16 attention accumulator by alpha and add PV."""
    pv = pv_f32 * v_scale_val if apply_v_scale else pv_f32
    alpha_bcast = utils.broadcast_minor(alpha, acc_prev.shape)
    return alpha_bcast * acc_prev + pv.astype(scratch_dtype)


def _stage_kv_work(
    kv_in_vref: jax.Ref,  # Shape: (2, 256, 3, 4, 128) f8, Memory: VMEM
    k_work_vmem: jax.Ref,  # Shape: (H, 2*bkv/work_pack, 128) u32, Memory: VMEM
    v_work_vmem: jax.Ref,  # Shape: (H, 2*bkv/work_pack, 128) u32, Memory: VMEM
    *,
    cfgs: configs.RpaConfigs,
    work_dtype: jnp.dtype | None = None,
):
    """Zero-spill, zero-transpose @pl.loop(0, 4) 128-token KV staging.

    Processes 128 tokens (16 uint32 VREGs -> ~36 peak VREGs < 64) per iteration,
    eliminating Iter 3's 123 staging spills and storing both K and V directly as
    zero-cost packed uint32 views for balanced LATCH3 P @ V (0 XLU transposes).
    On TPU v6e (work_dtype=bf16), upcasts f8 -> bf16 once per tile to avoid
    8x repeated VPU emulation across Q chunks.
    """
    num_kv_heads = cfgs.model.num_kv_heads  # 4 or 2
    kv_dtype = cfgs.serve.dtype_kv  # f8e4m3fn or f8e5m2
    if work_dtype is None:
        work_dtype = kv_dtype
    work_packing = 2 if work_dtype == jnp.bfloat16 else 4
    sub_tokens = 128
    sub_u32_rows = sub_tokens // work_packing  # 32 (f8) or 64 (bf16)
    num_sub_blocks = (2 * cfgs.bkv_sz) // sub_tokens  # 4
    sub_rows = sub_tokens * cfgs.bkv_stride  # 384 (divisible by 8)
    bitwidth = jax.dtypes.itemsize_bits(kv_dtype)  # 8

    # Flat (1536, 128) uint32 view covering both batch lanes contiguously
    kv_flat = kv_in_vref.bitcast(jnp.uint32).reshape(
        -1, cfgs.aligned_kv_head_dim
    )  # Shape: (1536, 128) u32, Memory: VMEM
    kv_flat = pltpu.annotate(kv_flat, no_hazard_no_deps=True)

    @pl.loop(0, num_sub_blocks)
    def _stage_loop(b_sub):
        sub_base = pl.multiple_of(b_sub * sub_rows, sub_rows)
        kv_sub = kv_flat.at[
            pl.ds(sub_base, sub_rows), :
        ]  # Shape: (384, 128) u32, Memory: VMEM
        k_row_off = pl.multiple_of(b_sub * sub_u32_rows, sub_u32_rows)

        for kv_head_start in range(0, num_kv_heads, 2):
            start_u32 = kv_head_start // 2  # Compile-time static offset: 0 or 1
            # Strided VMEM load of 128 packed uint32 rows (16 VREGs)
            kv_u32 = kv_sub[
                pl.ds(start_u32, sub_tokens, cfgs.bkv_stride)
            ]  # Load: VMEM -> Registers
            pair = utils.convert_to_target_bitwidth(
                kv_u32, target_bitwidth=bitwidth, kv_dtype=kv_dtype
            )
            for h_off in range(2):
                kv_head = kv_head_start + h_off
                k_h, v_h = pair[h_off]  # Each Shape: (128, 128) f8, Memory: Registers
                if work_dtype != kv_dtype:
                    k_h = k_h.astype(work_dtype)
                    v_h = v_h.astype(work_dtype)
                # Zero-cost bitcast -> u32; Store: Registers -> VMEM
                k_work_vmem[kv_head, pl.ds(k_row_off, sub_u32_rows), :] = pltpu.bitcast(
                    k_h, jnp.uint32
                )
                v_work_vmem[kv_head, pl.ds(k_row_off, sub_u32_rows), :] = pltpu.bitcast(
                    v_h, jnp.uint32
                )


def _flush_out_and_reset_scratches(
    b_out_idx: int | jax.Array,
    m_scratch_ref: jax.Ref,  # Shape: (num_kv_heads, bq_sz * g, 128) bf16, Memory: VMEM
    l_scratch_ref: jax.Ref,  # Shape: (num_kv_heads, bq_sz * g, 128) bf16, Memory: VMEM
    # Shape: (num_kv_heads, bq_sz * g, head_dim) bf16, Memory: VMEM
    acc_scratch_ref: jax.Ref,
    # Shape: (2, num_kv_heads, bq_sz, g//2, 2, head_dim) bf16, Memory: VMEM
    o_vref: jax.Ref,
    *,
    cfgs: configs.RpaConfigs,
):
    """Flat single-loop 256-row output normalization (acc / l -> o_vref[b_out_idx]) and
    scratch reset.

    Flattening (4, 2048, 128) -> (8192, 128) replaces nested 4x16=64 loops with one
    @pl.loop(0, 32) of 256-row chunks (~16 bf16 VREGs/operand -> 0 spills on lax.div).
    """
    g = cfgs.aligned_num_q_heads_per_kv_head  # 8
    total_rows = cfgs.model.num_kv_heads * cfgs.bq_sz * g  # 8192 bf16 rows
    flush_rows = 256
    while flush_rows > 16 and (total_rows % flush_rows != 0):
        flush_rows //= 2
    flush_u32 = flush_rows // cfgs.serve.packing_q  # 128 u32 rows = 256 bf16 rows
    n_trips = total_rows // flush_rows  # 32

    m_flat = m_scratch_ref.reshape(total_rows, 128)  # Memory: VMEM
    l_flat = l_scratch_ref.reshape(total_rows, 128)  # Memory: VMEM
    acc_flat = acc_scratch_ref.reshape(
        total_rows, cfgs.compute_kv_head_dim
    )  # Memory: VMEM
    o_u32 = (
        o_vref.at[b_out_idx].bitcast(jnp.uint32).reshape(-1, cfgs.aligned_q_head_dim)
    )  # Shape: (4096, 128) u32, Memory: VMEM

    neg_inf = jnp.full(
        (flush_rows, 128), -jnp.inf, dtype=m_scratch_ref.dtype
    )  # Shape: (256, 128)
    zeros_l = jnp.zeros(
        (flush_rows, 128), dtype=l_scratch_ref.dtype
    )  # Shape: (256, 128)
    zeros_acc = jnp.zeros(
        (flush_rows, cfgs.compute_kv_head_dim), dtype=acc_scratch_ref.dtype
    )  # Shape: (256, 128)

    @pl.loop(0, n_trips)
    def _flush_loop(i):
        m_off = pl.multiple_of(i * flush_rows, flush_rows)
        q_off = pl.multiple_of(i * flush_u32, flush_u32)
        # Load: VMEM -> Registers
        acc_c = acc_flat[pl.ds(m_off, flush_rows), :]  # Shape: (256, 128) bf16
        l_c = l_flat[pl.ds(m_off, flush_rows), :]  # Shape: (256, 128) bf16
        l_bcast = utils.broadcast_minor(l_c, acc_c.shape)
        if (
            cfgs.serve.dtype_out == jnp.float32
            or cfgs.serve.dtype_out == l_bcast.dtype == jnp.bfloat16
        ):
            res = lax.div(acc_c, l_bcast)
        else:
            res = acc_c * pl.reciprocal(l_bcast, approx=True)
        out_bf16 = res.astype(cfgs.serve.dtype_out)  # Shape: (256, 128) bf16
        # Store: Registers -> VMEM (contiguous packed uint32 write)
        o_u32[pl.ds(q_off, flush_u32), :] = pltpu.bitcast(out_bf16, jnp.uint32)
        # Reset online-softmax scratches cleanly for the next Q block
        m_flat[pl.ds(m_off, flush_rows), :] = neg_inf
        l_flat[pl.ds(m_off, flush_rows), :] = zeros_l
        acc_flat[pl.ds(m_off, flush_rows), :] = zeros_acc


def _rpa_body_fast_rpam(
    step: jax.Array,
    q0_slot: jax.Array,
    q1_slot: jax.Array,
    # Shape: (6, 4, 256, 4, 2, 128) bf16 (pre-scaled if use_prescale_q), Memory: VMEM
    q_ring_ref: jax.Ref,
    kv_in_vref: jax.Ref,  # Shape: (2, 256, 3, 4, 128) f8e4m3fn, Memory: VMEM
    o_vref: jax.Ref,  # Shape: (2, 4, 256, 4, 2, 128) bf16, Memory: VMEM
    k_work_vmem: jax.Ref,  # Shape: (4, 128, 128) u32 (packed 512 f8 rows), Memory: VMEM
    v_work_vmem: jax.Ref,  # Shape: (4, 128, 128) u32 (packed 512 f8 rows), Memory: VMEM
    schedule_ref: schedule.RpaSchedule,  # Memory: SMEM
    m_scratch_ref: jax.Ref,  # Shape: (4, 2048, 128) bf16, Memory: VMEM
    l_scratch_ref: jax.Ref,  # Shape: (4, 2048, 128) bf16, Memory: VMEM
    acc_scratch_ref: jax.Ref,  # Shape: (4, 2048, 128) bf16, Memory: VMEM
    *,
    q_offsets_ref: jax.Ref,  # Shape: (max_num_seqs,), Memory: SMEM
    use_prescale_q: bool,
    cfgs: configs.RpaConfigs,
    start_next_fetch: Callable[[], None],
    start_kv_writeback: Callable[[], None],
    work_dtype: jnp.dtype | None = None,
    is_v6e: bool = False,
):
    """Balanced LATCH3 P@V RPAm body with pre-scaled Q, 0-spill KV staging, and 3-way
    cold
    path.
    """
    # HEAD_ALONG_SUBLANE performs zero VMEM stitching: issue writeback & next fetch
    # immediately.
    kv_in_vref = pltpu.annotate(kv_in_vref, no_hazard_no_deps=True)
    start_kv_writeback()
    start_next_fetch()

    # Fetch scalar schedule metadata from SMEM
    s_idx_0 = schedule_ref.s_idx[step, 0]
    s_idx_1 = schedule_ref.s_idx[step, 1]
    is_valid_0 = s_idx_0 != -1
    is_valid_1 = s_idx_1 != -1
    is_last_0 = schedule_ref.is_last_k[step, 0] == 1
    is_last_1 = schedule_ref.is_last_k[step, 1] == 1

    q_idx_0 = schedule_ref.q_idx[step, 0]
    k_idx_0 = schedule_ref.k_idx[step, 0]
    k_id_0 = jnp.where(is_valid_0, k_idx_0 * cfgs.bkv_sz, 0)
    q_off_0 = jnp.where(is_valid_0, q_offsets_ref[jnp.where(is_valid_0, s_idx_0, 0)], 0)
    causal_offset_0 = k_id_0 - (q_idx_0 * cfgs.bq_sz + q_off_0)

    q_idx_1 = schedule_ref.q_idx[step, 1]
    k_idx_1 = schedule_ref.k_idx[step, 1]
    k_id_1 = jnp.where(is_valid_1, k_idx_1 * cfgs.bkv_sz, 0)
    q_off_1 = jnp.where(is_valid_1, q_offsets_ref[jnp.where(is_valid_1, s_idx_1, 0)], 0)
    causal_offset_1 = k_id_1 - (q_idx_1 * cfgs.bq_sz + q_off_1)

    # Static geometry & compile-time folded scales
    num_kv_heads = cfgs.model.num_kv_heads  # 4 or 2
    g = cfgs.aligned_num_q_heads_per_kv_head  # 8
    q_p = g // cfgs.serve.packing_q  # 4
    schedule_mode = "head_pipe_u2" if (is_v6e or num_kv_heads == 2) else SCHEDULE_MODE
    pv_mode = "split_acc" if (is_v6e or num_kv_heads == 2) else PV_MODE
    bq_c_sz = 16 if schedule_mode == "batched_4h" else 32
    tq = bq_c_sz * g  # 256 or 128
    chunk_qp = bq_c_sz * q_p  # 128 or 64
    n_chunks = cfgs.bq_sz // bq_c_sz  # 8 or 16
    kv_dtype = cfgs.serve.dtype_kv  # f8e4m3fn or f8e5m2
    if work_dtype is None:
        work_dtype = kv_dtype
    work_packing = 2 if work_dtype == jnp.bfloat16 else 4
    kv_u32_rows = cfgs.bkv_sz // work_packing  # 64 (f8) or 128 (bf16)
    q_dtype = cfgs.serve.dtype_q  # bf16
    scratch_dtype = m_scratch_ref.dtype  # bf16

    k_scale_val = 1.0 if cfgs.serve.scale_k is None else float(cfgs.serve.scale_k)
    qk_scale_log2 = float(cfgs.model.sm_scale) * k_scale_val * LOG2_E
    v_scale_raw = cfgs.serve.scale_v
    apply_v_scale = (v_scale_raw is not None) and (float(v_scale_raw) != 1.0)
    v_scale_val = 1.0 if v_scale_raw is None else float(v_scale_raw)

    # Zero-spill, zero-transpose @pl.loop(0, 4) 128-token KV staging into k_work/v_work
    _stage_kv_work(
        kv_in_vref, k_work_vmem, v_work_vmem, cfgs=cfgs, work_dtype=work_dtype
    )

    # Hot-path predicate (>91% of prefill steps): same Q block AND 100% causally visible
    is_same_q = jnp.logical_and(
        jnp.logical_and(is_valid_0, is_valid_1),
        jnp.logical_not(is_last_0),
    )
    all_unmasked = (causal_offset_1 + cfgs.bkv_sz - 1) <= 0
    is_hot_unmasked = jnp.logical_and(is_same_q, all_unmasked)

    def _hot_unmasked():
        """Mask-free fused s=512 hot path (>91% of steps) with balanced LATCH3 P @ V."""
        q0_u32 = (
            q_ring_ref.at[q0_slot]
            .bitcast(jnp.uint32)
            .reshape(num_kv_heads, cfgs.bq_sz * q_p, cfgs.aligned_q_head_dim)
        )  # Shape: (4, 1024, 128) u32, Memory: VMEM

        # -------------------------------------------------------------------
        # Single-head helpers for SCHEDULE_MODE in ("head_pipe_u4", "head_pipe_u2")
        # -------------------------------------------------------------------
        def _softmax_512_single(kv_head, c: int, qk_obj):
            """Fused s=512 online softmax (1 XLU max, 1 alpha EUP, 1 XLU sum) with JIT
            m/l.
            """
            m_s = c * tq
            m_e = (c + 1) * tq
            if pv_mode == "split_acc":
                qk0_bf16, qk1_bf16 = (
                    qk_obj  # Each Shape: (tq, 256) bf16, Memory: Registers
                )
                # Fold 512 -> 256 on 4-wide VALU before 1 XLU cross-lane max
                m_curr = jnp.max(
                    jnp.maximum(qk0_bf16, qk1_bf16), axis=-1, keepdims=True
                )  # Shape: (tq, 1) bf16
                # JIT Load: VMEM -> Registers
                m_prev = m_scratch_ref[kv_head, m_s:m_e, :]  # Shape: (tq, 128) bf16
                m_next = jnp.maximum(m_prev, m_curr)  # Shape: (tq, 128) bf16
                m_scratch_ref[kv_head, m_s:m_e, :] = (
                    m_next  # Immediate Store: Registers -> VMEM
                )
                alpha = jnp.exp2(m_prev - m_next)  # Shape: (tq, 128) bf16 (1 EUP)
                m_bcast = utils.broadcast_minor(
                    m_next, qk0_bf16.shape
                )  # Shape: (tq, 256) bf16
                p0 = jnp.exp2(qk0_bf16 - m_bcast)  # Shape: (tq, 256) bf16
                p1 = jnp.exp2(qk1_bf16 - m_bcast)  # Shape: (tq, 256) bf16
                # Fold 512 -> 256 on VALU before 1 XLU cross-lane sum
                p_rowsum = jnp.sum(
                    p0 + p1, axis=-1, keepdims=True, dtype=jnp.bfloat16
                )  # Shape: (tq, 1) bf16
                # JIT Load & Immediate Store of l_scratch
                l_prev = l_scratch_ref[kv_head, m_s:m_e, :]  # Shape: (tq, 128) bf16
                l_scratch_ref[kv_head, m_s:m_e, :] = alpha * l_prev + p_rowsum
                return (p0, p1), alpha

            # PV_MODE == "k512_pv": single (tq, 512) tensor for single K=512 PV
            # contraction
            qk_bf16 = qk_obj  # Shape: (tq, 512) bf16, Memory: Registers
            m_curr = jnp.max(qk_bf16, axis=-1, keepdims=True)  # Shape: (tq, 1) bf16
            m_prev = m_scratch_ref[kv_head, m_s:m_e, :]  # Load: VMEM -> Registers
            m_next = jnp.maximum(m_prev, m_curr)
            m_scratch_ref[kv_head, m_s:m_e, :] = m_next  # Store: Registers -> VMEM
            alpha = jnp.exp2(m_prev - m_next)  # Shape: (tq, 128) bf16
            p_bf16 = jnp.exp2(
                qk_bf16 - utils.broadcast_minor(m_next, qk_bf16.shape)
            )  # Shape: (tq, 512) bf16
            p_rowsum = jnp.sum(
                p_bf16, axis=-1, keepdims=True, dtype=jnp.bfloat16
            )  # Shape: (tq, 1) bf16
            l_prev = l_scratch_ref[kv_head, m_s:m_e, :]  # Load: VMEM -> Registers
            l_scratch_ref[kv_head, m_s:m_e, :] = alpha * l_prev + p_rowsum
            return p_bf16, alpha

        def _qk_single(kv_head, c: int):
            """Compute QK^T for (kv_head, c) using pre-scaled Q (0 MULTIPLY_F32)."""
            q_s = c * chunk_qp
            q_e = (c + 1) * chunk_qp
            q_c = pltpu.bitcast(
                q0_u32[kv_head, q_s:q_e, :], q_dtype
            )  # Shape: (tq, 128) bf16, Load: VMEM -> Registers
            if pv_mode == "split_acc":
                k0 = pltpu.bitcast(
                    k_work_vmem[kv_head, 0:kv_u32_rows, :], work_dtype
                )  # Shape: (256, 128) work_dtype, Load: VMEM -> Registers
                qk0_f32 = lax.dot_general(
                    q_c,
                    k0,
                    dimension_numbers=(((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )  # Shape: (tq, 256) f32
                qk0_bf16 = (
                    qk0_f32 if use_prescale_q else qk0_f32 * qk_scale_log2
                ).astype(jnp.bfloat16)  # Shape: (tq, 256) bf16

                k1 = pltpu.bitcast(
                    k_work_vmem[kv_head, kv_u32_rows : 2 * kv_u32_rows, :], work_dtype
                )  # Shape: (256, 128) work_dtype, Load: VMEM -> Registers
                qk1_f32 = lax.dot_general(
                    q_c,
                    k1,
                    dimension_numbers=(((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )  # Shape: (tq, 256) f32
                qk1_bf16 = (
                    qk1_f32 if use_prescale_q else qk1_f32 * qk_scale_log2
                ).astype(jnp.bfloat16)  # Shape: (tq, 256) bf16
                return (qk0_bf16, qk1_bf16)

            k_h = pltpu.bitcast(
                k_work_vmem[kv_head, :, :], work_dtype
            )  # Shape: (512, 128) work_dtype, Load: VMEM -> Registers
            qk_f32 = lax.dot_general(
                q_c,
                k_h,
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # Shape: (tq, 512) f32
            return (qk_f32 if use_prescale_q else qk_f32 * qk_scale_log2).astype(
                jnp.bfloat16
            )  # Shape: (tq, 512) bf16

        def _pv_single(kv_head, c: int, p_obj, alpha):
            """Compute PV epilogue for (kv_head, c) and update acc_scratch JIT."""
            m_s = c * tq
            m_e = (c + 1) * tq
            if pv_mode == "split_acc":
                p0, p1 = p_obj
                v0 = pltpu.bitcast(
                    v_work_vmem[kv_head, 0:kv_u32_rows, :], work_dtype
                )  # Shape: (256, 128) work_dtype, Load: VMEM -> Registers
                pv0 = lax.dot_general(
                    p0,
                    v0,
                    dimension_numbers=(((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )  # Shape: (tq, 128) f32
                pv0_bf16 = (pv0 * v_scale_val if apply_v_scale else pv0).astype(
                    scratch_dtype
                )  # Shape: (tq, 128) bf16
                acc_prev = acc_scratch_ref[
                    kv_head, m_s:m_e, :
                ]  # Load: VMEM -> Registers
                acc_mid = (
                    utils.broadcast_minor(alpha, acc_prev.shape) * acc_prev + pv0_bf16
                )  # Shape: (tq, 128) bf16; alpha and pv0 die before PV1!
                v1 = pltpu.bitcast(
                    v_work_vmem[kv_head, kv_u32_rows : 2 * kv_u32_rows, :], work_dtype
                )  # Shape: (256, 128) work_dtype, Load: VMEM -> Registers
                pv1 = lax.dot_general(
                    p1,
                    v1,
                    dimension_numbers=(((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )  # Shape: (tq, 128) f32
                pv1_bf16 = (pv1 * v_scale_val if apply_v_scale else pv1).astype(
                    scratch_dtype
                )  # Shape: (tq, 128) bf16
                acc_scratch_ref[kv_head, m_s:m_e, :] = (
                    acc_mid + pv1_bf16
                )  # Store: Registers -> VMEM
                return

            v_h = pltpu.bitcast(
                v_work_vmem[kv_head, :, :], work_dtype
            )  # Shape: (512, 128) work_dtype, Load: VMEM -> Registers
            pv_f32 = lax.dot_general(
                p_obj,
                v_h,
                dimension_numbers=(((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # Shape: (tq, 128) f32
            acc_prev = acc_scratch_ref[kv_head, m_s:m_e, :]  # Load: VMEM -> Registers
            acc_scratch_ref[kv_head, m_s:m_e, :] = _acc_update_bf16(
                acc_prev, alpha, pv_f32, apply_v_scale, v_scale_val, scratch_dtype
            )  # Store: Registers -> VMEM

        def _overlapped_step_single(
            curr_h, curr_c: int, prev_h, prev_c: int, prev_p_obj, prev_alpha
        ):
            """Issue independent LATCH3 PV(prev) || QK(curr) concurrently on MXU 0 & MXU
            1.

            In split_acc mode, folds acc_mid = prev_alpha * acc_prev + pv0.bf16 after
            PV0||QK0, freeing 32 VREGs (prev_alpha + half of pv0) before PV1||QK1 starts
            and eliminating 1,024 ADD_F32 ops/step.
            """
            q_s = curr_c * chunk_qp
            q_e = (curr_c + 1) * chunk_qp
            prev_m_s = prev_c * tq
            prev_m_e = (prev_c + 1) * tq
            q_c = pltpu.bitcast(
                q0_u32[curr_h, q_s:q_e, :], q_dtype
            )  # Shape: (tq, 128) bf16, Load: VMEM -> Registers

            if pv_mode == "split_acc":
                prev_p0, prev_p1 = prev_p_obj
                # Pair 0: PV0(prev) || QK0(curr) -> prev_p0 dies immediately
                prev_v0 = pltpu.bitcast(
                    v_work_vmem[prev_h, 0:kv_u32_rows, :], work_dtype
                )  # Shape: (256, 128) work_dtype
                k0 = pltpu.bitcast(
                    k_work_vmem[curr_h, 0:kv_u32_rows, :], work_dtype
                )  # Shape: (256, 128) work_dtype
                pv0 = lax.dot_general(
                    prev_p0,
                    prev_v0,
                    dimension_numbers=(((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )  # Shape: (tq, 128) f32
                qk0_f32 = lax.dot_general(
                    q_c,
                    k0,
                    dimension_numbers=(((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )  # Shape: (tq, 256) f32
                qk0_bf16 = (
                    qk0_f32 if use_prescale_q else qk0_f32 * qk_scale_log2
                ).astype(jnp.bfloat16)  # Shape: (tq, 256) bf16

                # Early acc_mid fold: kills prev_alpha (16 VREGs) and pv0 (32 VREGs)
                pv0_bf16 = (pv0 * v_scale_val if apply_v_scale else pv0).astype(
                    scratch_dtype
                )  # Shape: (tq, 128) bf16
                acc_prev = acc_scratch_ref[
                    prev_h, prev_m_s:prev_m_e, :
                ]  # Load: VMEM -> Registers
                acc_mid = (
                    utils.broadcast_minor(prev_alpha, acc_prev.shape) * acc_prev
                    + pv0_bf16
                )  # Shape: (tq, 128) bf16 (16 VREGs vs 48 VREGs!)

                # Pair 1: PV1(prev) || QK1(curr) -> prev_p1 and q_c die immediately
                prev_v1 = pltpu.bitcast(
                    v_work_vmem[prev_h, kv_u32_rows : 2 * kv_u32_rows, :], work_dtype
                )  # Shape: (256, 128) work_dtype
                k1 = pltpu.bitcast(
                    k_work_vmem[curr_h, kv_u32_rows : 2 * kv_u32_rows, :], work_dtype
                )  # Shape: (256, 128) work_dtype
                pv1 = lax.dot_general(
                    prev_p1,
                    prev_v1,
                    dimension_numbers=(((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )  # Shape: (tq, 128) f32
                qk1_f32 = lax.dot_general(
                    q_c,
                    k1,
                    dimension_numbers=(((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )  # Shape: (tq, 256) f32
                qk1_bf16 = (
                    qk1_f32 if use_prescale_q else qk1_f32 * qk_scale_log2
                ).astype(jnp.bfloat16)  # Shape: (tq, 256) bf16

                pv1_bf16 = (pv1 * v_scale_val if apply_v_scale else pv1).astype(
                    scratch_dtype
                )  # Shape: (tq, 128) bf16
                acc_scratch_ref[prev_h, prev_m_s:prev_m_e, :] = (
                    acc_mid + pv1_bf16
                )  # Store: Registers -> VMEM
                return _softmax_512_single(curr_h, curr_c, (qk0_bf16, qk1_bf16))

            # pv_mode == "k512_pv": single K=512 PV(prev) || N=512 QK(curr) across both
            # MXUs
            prev_v_h = pltpu.bitcast(
                v_work_vmem[prev_h, :, :], work_dtype
            )  # Shape: (512, 128) work_dtype
            k_h = pltpu.bitcast(
                k_work_vmem[curr_h, :, :], work_dtype
            )  # Shape: (512, 128) work_dtype
            pv_f32 = lax.dot_general(
                prev_p_obj,
                prev_v_h,
                dimension_numbers=(((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # Shape: (tq, 128) f32
            qk_f32 = lax.dot_general(
                q_c,
                k_h,
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # Shape: (tq, 512) f32
            qk_bf16 = (qk_f32 if use_prescale_q else qk_f32 * qk_scale_log2).astype(
                jnp.bfloat16
            )  # Shape: (tq, 512) bf16
            acc_prev = acc_scratch_ref[prev_h, prev_m_s:prev_m_e, :]
            acc_scratch_ref[prev_h, prev_m_s:prev_m_e, :] = _acc_update_bf16(
                acc_prev, prev_alpha, pv_f32, apply_v_scale, v_scale_val, scratch_dtype
            )
            return _softmax_512_single(curr_h, curr_c, qk_bf16)

        if schedule_mode == "head_pipe_u4":
            # Unbroken 32-tile QK(t) || PV(t-1) software pipeline across all 4 KV heads
            tiles = [(h, c) for h in range(num_kv_heads) for c in range(n_chunks)]
            h0, c0 = tiles[0]
            qk_0 = _qk_single(h0, c0)
            prev_p, prev_alpha = _softmax_512_single(h0, c0, qk_0)
            prev_h, prev_c = h0, c0
            for curr_h, curr_c in tiles[1:]:
                prev_p, prev_alpha = _overlapped_step_single(
                    curr_h, curr_c, prev_h, prev_c, prev_p, prev_alpha
                )
                prev_h, prev_c = curr_h, curr_c
            _pv_single(prev_h, prev_c, prev_p, prev_alpha)

        elif schedule_mode == "head_pipe_u2":
            # 2-head bounded pipeline (@pl.loop(0, num_kv_heads // 2) of 16 tiles/iter)
            @pl.loop(0, num_kv_heads // 2)
            def _head_pair_loop(h_pair):
                h_base = h_pair * 2
                tiles = [(h_base + dh, c) for dh in range(2) for c in range(n_chunks)]
                h0, c0 = tiles[0]
                qk_0 = _qk_single(h0, c0)
                prev_p, prev_alpha = _softmax_512_single(h0, c0, qk_0)
                prev_h, prev_c = h0, c0
                for curr_h, curr_c in tiles[1:]:
                    prev_p, prev_alpha = _overlapped_step_single(
                        curr_h, curr_c, prev_h, prev_c, prev_p, prev_alpha
                    )
                    prev_h, prev_c = curr_h, curr_c
                _pv_single(prev_h, prev_c, prev_p, prev_alpha)

        else:
            # schedule_mode == "batched_4h": 4-head batched unrolled 16-chunk
            # (BQ_C_SZ=16)
            # fused s=512 pipeline with pre-scaled Q and early acc_mid fold / k512_pv
            def _load_kv_all_u32_to_f8(ref_u32, r_start: int, r_end: int):
                rows = r_end - r_start
                raw_2d = ref_u32[:, r_start:r_end, :].reshape(
                    -1, cfgs.aligned_kv_head_dim
                )
                return pltpu.bitcast(raw_2d, work_dtype).reshape(
                    num_kv_heads, rows * work_packing, cfgs.aligned_kv_head_dim
                )

            def _load_q_all(c: int):
                q_s = c * chunk_qp
                q_e = (c + 1) * chunk_qp
                raw_2d = q0_u32[:, q_s:q_e, :].reshape(-1, cfgs.aligned_q_head_dim)
                return pltpu.bitcast(raw_2d, q_dtype).reshape(
                    num_kv_heads, tq, cfgs.aligned_q_head_dim
                )  # Shape: (4, 128, 128) bf16

            def _softmax_512_batched(c: int, qk_obj):
                m_s = c * tq
                m_e = (c + 1) * tq
                if pv_mode == "split_acc":
                    qk0_bf16, qk1_bf16 = qk_obj  # Shape: (4, 128, 256) bf16
                    m_curr = jnp.max(
                        jnp.maximum(qk0_bf16, qk1_bf16), axis=-1, keepdims=True
                    )
                    m_prev = m_scratch_ref[:, m_s:m_e, :]
                    m_next = jnp.maximum(m_prev, m_curr)
                    m_scratch_ref[:, m_s:m_e, :] = m_next
                    alpha = jnp.exp2(m_prev - m_next)
                    m_bcast = utils.broadcast_minor(m_next, qk0_bf16.shape)
                    p0 = jnp.exp2(qk0_bf16 - m_bcast)
                    p1 = jnp.exp2(qk1_bf16 - m_bcast)
                    p_rowsum = jnp.sum(
                        p0 + p1, axis=-1, keepdims=True, dtype=jnp.bfloat16
                    )
                    l_prev = l_scratch_ref[:, m_s:m_e, :]
                    l_scratch_ref[:, m_s:m_e, :] = alpha * l_prev + p_rowsum
                    return (p0, p1), alpha

                qk_bf16 = qk_obj  # Shape: (4, 128, 512) bf16
                m_curr = jnp.max(qk_bf16, axis=-1, keepdims=True)
                m_prev = m_scratch_ref[:, m_s:m_e, :]
                m_next = jnp.maximum(m_prev, m_curr)
                m_scratch_ref[:, m_s:m_e, :] = m_next
                alpha = jnp.exp2(m_prev - m_next)
                p_bf16 = jnp.exp2(
                    qk_bf16 - utils.broadcast_minor(m_next, qk_bf16.shape)
                )
                p_rowsum = jnp.sum(p_bf16, axis=-1, keepdims=True, dtype=jnp.bfloat16)
                l_prev = l_scratch_ref[:, m_s:m_e, :]
                l_scratch_ref[:, m_s:m_e, :] = alpha * l_prev + p_rowsum
                return p_bf16, alpha

            def _qk_batched(c: int):
                q_c = _load_q_all(c)  # Shape: (4, 128, 128) bf16
                if pv_mode == "split_acc":
                    k0 = _load_kv_all_u32_to_f8(k_work_vmem, 0, kv_u32_rows)
                    qk0_f32 = lax.dot_general(
                        q_c,
                        k0,
                        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                        preferred_element_type=jnp.float32,
                    )
                    qk0 = (
                        qk0_f32 if use_prescale_q else qk0_f32 * qk_scale_log2
                    ).astype(jnp.bfloat16)
                    k1 = _load_kv_all_u32_to_f8(
                        k_work_vmem, kv_u32_rows, 2 * kv_u32_rows
                    )
                    qk1_f32 = lax.dot_general(
                        q_c,
                        k1,
                        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                        preferred_element_type=jnp.float32,
                    )
                    qk1 = (
                        qk1_f32 if use_prescale_q else qk1_f32 * qk_scale_log2
                    ).astype(jnp.bfloat16)
                    return (qk0, qk1)

                k_all = _load_kv_all_u32_to_f8(k_work_vmem, 0, 2 * kv_u32_rows)
                qk_f32 = lax.dot_general(
                    q_c,
                    k_all,
                    dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                )
                return (qk_f32 if use_prescale_q else qk_f32 * qk_scale_log2).astype(
                    jnp.bfloat16
                )

            def _pv_batched(c: int, p_obj, alpha):
                m_s = c * tq
                m_e = (c + 1) * tq
                if pv_mode == "split_acc":
                    p0, p1 = p_obj
                    v0 = _load_kv_all_u32_to_f8(v_work_vmem, 0, kv_u32_rows)
                    pv0 = lax.dot_general(
                        p0,
                        v0,
                        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                        preferred_element_type=jnp.float32,
                    )
                    pv0_bf16 = (pv0 * v_scale_val if apply_v_scale else pv0).astype(
                        scratch_dtype
                    )
                    acc_prev = acc_scratch_ref[:, m_s:m_e, :]
                    # Early fold frees alpha (32 VREGs) + pv0 (64 VREGs) before PV1
                    acc_mid = (
                        utils.broadcast_minor(alpha, acc_prev.shape) * acc_prev
                        + pv0_bf16
                    )
                    v1 = _load_kv_all_u32_to_f8(
                        v_work_vmem, kv_u32_rows, 2 * kv_u32_rows
                    )
                    pv1 = lax.dot_general(
                        p1,
                        v1,
                        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                        preferred_element_type=jnp.float32,
                    )
                    pv1_bf16 = (pv1 * v_scale_val if apply_v_scale else pv1).astype(
                        scratch_dtype
                    )
                    acc_scratch_ref[:, m_s:m_e, :] = acc_mid + pv1_bf16
                    return

                v_all = _load_kv_all_u32_to_f8(v_work_vmem, 0, 2 * kv_u32_rows)
                pv_f32 = lax.dot_general(
                    p_obj,
                    v_all,
                    dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                )
                acc_prev = acc_scratch_ref[:, m_s:m_e, :]
                acc_scratch_ref[:, m_s:m_e, :] = _acc_update_bf16(
                    acc_prev, alpha, pv_f32, apply_v_scale, v_scale_val, scratch_dtype
                )

            prev_p = prev_alpha = None
            for c in range(n_chunks):
                qk_c = _qk_batched(c)
                p_c, alpha_c = _softmax_512_batched(c, qk_c)
                if prev_p is not None:
                    _pv_batched(c - 1, prev_p, prev_alpha)
                prev_p, prev_alpha = p_c, alpha_c
            assert prev_p is not None
            _pv_batched(n_chunks - 1, prev_p, prev_alpha)

        @pl.when(is_last_1)
        def _finish_b1():
            _flush_out_and_reset_scratches(
                1, m_scratch_ref, l_scratch_ref, acc_scratch_ref, o_vref, cfgs=cfgs
            )

    def _cold_general():
        """Fast 3-way cold path at BQ_C_SZ=32: unmasked lane, half-KV diagonal, and
        general
        mask.
        """
        cold_bq_c_sz = 32
        cold_tq = cold_bq_c_sz * g  # 256 bf16 rows
        cold_chunk_qp = cold_bq_c_sz * q_p  # 128 u32 rows
        cold_n_chunks = cfgs.bq_sz // cold_bq_c_sz  # 8
        half_kv_tokens = cfgs.bkv_sz // 2  # 128 KV tokens
        half_kv_u32 = kv_u32_rows // 2  # 32 u32 rows (divisible by 8)

        @pl.loop(0, 2)
        def _lane_loop(b_idx):
            is_valid_b = jnp.where(b_idx == 0, is_valid_0, is_valid_1)
            q_slot_b = jnp.where(b_idx == 0, q0_slot, q1_slot)
            causal_off_b = jnp.where(b_idx == 0, causal_offset_0, causal_offset_1)
            is_last_b = jnp.where(b_idx == 0, is_last_0, is_last_1)

            @pl.when(is_valid_b)
            def _do_lane():
                q_u32 = (
                    q_ring_ref.at[q_slot_b]
                    .bitcast(jnp.uint32)
                    .reshape(num_kv_heads, cfgs.bq_sz * q_p, cfgs.aligned_q_head_dim)
                )  # Shape: (4, 1024, 128) u32, Memory: VMEM
                k_row_off = pl.multiple_of(b_idx * kv_u32_rows, kv_u32_rows)

                is_unmasked_lane = (causal_off_b + cfgs.bkv_sz - 1) <= 0
                is_diag_lane = causal_off_b >= 0

                def _run_cold_lane(mode_tag: str):
                    """Trace one specialized cold-lane variant inside @pl.loop(0,
                    num_kv_heads).
                    """

                    @pl.loop(0, num_kv_heads)
                    def _head_loop(kv_head):
                        def _chunk_kv_rows(c: int) -> tuple[int, int]:
                            if (
                                mode_tag == "diag"
                                and (c + 1) * cold_bq_c_sz <= half_kv_tokens
                            ):
                                # Exact upper-triangle skip: for causal_off >= 0 and
                                # q_local < 128,
                                # kv_local >= 128 is strictly masked (0 contribution).
                                return half_kv_u32, half_kv_tokens
                            return kv_u32_rows, cfgs.bkv_sz

                        def _qk_sm(c: int):
                            m_s = c * cold_tq
                            m_e = (c + 1) * cold_tq
                            q_s = c * cold_chunk_qp
                            q_e = (c + 1) * cold_chunk_qp
                            kv_rows_c, kv_toks_c = _chunk_kv_rows(c)
                            q_c = pltpu.bitcast(
                                q_u32[kv_head, q_s:q_e, :], q_dtype
                            )  # Shape: (256, 128) bf16, Load: VMEM -> Registers
                            k_b = pltpu.bitcast(
                                k_work_vmem[kv_head, pl.ds(k_row_off, kv_rows_c), :],
                                work_dtype,
                            )
                            qk_f32 = lax.dot_general(
                                q_c,
                                k_b,
                                dimension_numbers=(((1,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32,
                            )  # Shape: (256, kv_toks_c) f32
                            qk_bf16 = (
                                qk_f32 if use_prescale_q else qk_f32 * qk_scale_log2
                            ).astype(jnp.bfloat16)
                            if mode_tag != "unmasked":
                                kv_iota = lax.broadcasted_iota(
                                    jnp.int32, (cold_tq, kv_toks_c), 1
                                )
                                q_iota = (
                                    lax.broadcasted_iota(
                                        jnp.int32, (cold_tq, kv_toks_c), 0
                                    )
                                    // g
                                )
                                offset_c = causal_off_b - c * cold_bq_c_sz
                                qk_bf16 = jnp.where(
                                    (q_iota - kv_iota) >= offset_c,
                                    qk_bf16,
                                    jnp.bfloat16(MASK_VAL_F32),
                                )
                            m_curr = jnp.max(qk_bf16, axis=-1, keepdims=True)
                            m_prev = m_scratch_ref[kv_head, m_s:m_e, :]
                            m_next = jnp.maximum(m_prev, m_curr)
                            m_scratch_ref[kv_head, m_s:m_e, :] = m_next
                            alpha = jnp.exp2(m_prev - m_next)
                            p_bf16 = jnp.exp2(
                                qk_bf16 - utils.broadcast_minor(m_next, qk_bf16.shape)
                            )
                            p_rowsum = jnp.sum(
                                p_bf16, axis=-1, keepdims=True, dtype=jnp.bfloat16
                            )
                            l_prev = l_scratch_ref[kv_head, m_s:m_e, :]
                            l_scratch_ref[kv_head, m_s:m_e, :] = (
                                alpha * l_prev + p_rowsum
                            )
                            return p_bf16, alpha

                        def _pv(c: int, p_bf16, alpha):
                            m_s = c * cold_tq
                            m_e = (c + 1) * cold_tq
                            kv_rows_c, _ = _chunk_kv_rows(c)
                            v_b = pltpu.bitcast(
                                v_work_vmem[kv_head, pl.ds(k_row_off, kv_rows_c), :],
                                work_dtype,
                            )
                            pv_f32 = lax.dot_general(
                                p_bf16,
                                v_b,
                                dimension_numbers=(((1,), (0,)), ((), ())),
                                preferred_element_type=jnp.float32,
                            )  # Shape: (256, 128) f32
                            acc_prev = acc_scratch_ref[kv_head, m_s:m_e, :]
                            acc_scratch_ref[kv_head, m_s:m_e, :] = _acc_update_bf16(
                                acc_prev,
                                alpha,
                                pv_f32,
                                apply_v_scale,
                                v_scale_val,
                                scratch_dtype,
                            )

                        # Unrolled 8-chunk QK(c) || PV(c-1) pipeline inside compact
                        # _head_loop
                        prev_p = prev_alpha = None
                        for c in range(cold_n_chunks):
                            p_c, alpha_c = _qk_sm(c)
                            if prev_p is not None:
                                _pv(c - 1, prev_p, prev_alpha)
                            prev_p, prev_alpha = p_c, alpha_c
                        assert prev_p is not None
                        _pv(cold_n_chunks - 1, prev_p, prev_alpha)

                jax.lax.cond(
                    is_unmasked_lane,
                    lambda: _run_cold_lane("unmasked"),
                    lambda: jax.lax.cond(
                        is_diag_lane,
                        lambda: _run_cold_lane("diag"),
                        lambda: _run_cold_lane("general"),
                    ),
                )

                @pl.when(is_last_b)
                def _finish_lane():
                    _flush_out_and_reset_scratches(
                        b_idx,
                        m_scratch_ref,
                        l_scratch_ref,
                        acc_scratch_ref,
                        o_vref,
                        cfgs=cfgs,
                    )

    jax.lax.cond(is_hot_unmasked, _hot_unmasked, _cold_general)


def _copy_schedule_chunk_to_smem(
    schedule_hbm_ref: schedule.RpaSchedule,  # Memory: HBM
    schedule_ref: schedule.RpaSchedule,  # Memory: SMEM
    dma_sem: jax.Ref,  # Memory: SEMAPHORE
    aligned_start_step: jax.Array,
    total_steps: jax.Array,
    *,
    cfgs: configs.RpaConfigs,
):
    """Transfer one chunk of schedule metadata from HBM -> SMEM."""
    flat_hbm = jax.tree_util.tree_leaves(schedule_hbm_ref)
    flat_smem = jax.tree_util.tree_leaves(schedule_ref)
    dma_list = []
    for h, s in zip(flat_hbm, flat_smem):
        if jax.typeof(h).memory_space == pltpu.HBM:
            element_size = s.shape[0] // cfgs.max_steps_ub
            read_size = element_size * total_steps
            read_size = utils.align_to(read_size, 1024)
            read_size = jnp.minimum(read_size, s.shape[0])
            src_off = pl.multiple_of(element_size * aligned_start_step, 128)
            copy = pltpu.make_async_copy(
                h.at[pl.ds(src_off, read_size)],
                s.at[pl.ds(0, read_size)],
                dma_sem.at[0],
            )  # Transfer: HBM -> SMEM
            copy.start()
            dma_list.append(copy)
    jax.tree.map(lambda x: x.wait(), dma_list)


def _fast_rpam_b2_kernel(
    # Scalar prefetch (Memory: SMEM)
    cu_q_lens_ref: jax.Ref,  # Shape: (max_num_seqs + 1,) s32
    q_offsets_ref: jax.Ref,  # Shape: (max_num_seqs,) s32
    kv_cache_lens_ref: jax.Ref,  # Shape: (max_num_seqs,) s32
    kv_new_lens_ref: jax.Ref,  # Shape: (max_num_seqs,) s32
    # Inputs (Memory: HBM, except actual_steps in SMEM)
    schedule_hbm_ref: schedule.RpaSchedule,
    q_hbm_ref: jax.Ref,  # Shape: (num_kv_heads, T, q_p, 2, head_dim) bf16
    new_kv_hbm_ref: jax.Ref,  # Shape: (T, kv_hbm_stride, 4, head_dim) f8e4m3fn
    # Shape: (num_pages, page_size, kv_hbm_stride, 4, head_dim)
    kv_cache_hbm_ref: jax.Ref,
    lse_hbm_ref: jax.Ref | None,
    # Aliased outputs (Memory: HBM)
    o_hbm_ref: jax.Ref,  # Aliased with q_hbm_ref
    o_kv_cache_hbm_ref: jax.Ref,  # Aliased with kv_cache_hbm_ref
    o_lse_hbm_ref: jax.Ref | None = None,
    *,
    cfgs: configs.RpaConfigs,
    computer_cls: type[schedule.BaseMetadataComputer] = schedule.BaseMetadataComputer,
):
    """Module-level Pallas kernel for optimized TP=2 (batch_size=2) RPAm prefill."""
    del o_kv_cache_hbm_ref
    if o_lse_hbm_ref is not None:
        del o_lse_hbm_ref

    actual_steps = schedule_hbm_ref.actual_steps[0]
    num_safe_step_iterations = pl.cdiv(actual_steps, cfgs.max_steps_ub)

    # -------------------------------------------------------------------
    # Fast RPAm path: 6-slot pre-scaled lazy Q ring + balanced LATCH3 P@V
    # Total static VMEM: 28.75 MiB (vs 63.94 MiB TPU v7x usable limit)
    # -------------------------------------------------------------------
    in_slots = configs.NUM_INPUT_SLOTS
    out_slots = configs.NUM_OUTPUT_SLOTS
    kv_cache_spec = pl.BlockSpec(
        block_shape=cfgs.kv_vmem_shape,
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
    kv_cache_alloc = bref_override.KVBufferedRefHeadAlongSublane.input_output(
        spec=kv_cache_spec,
        dtype_or_type=kv_cache_hbm_ref,
        buffer_count=in_slots,
        use_lookahead=False,
        cfgs=cfgs,
    )
    o_alloc = bref_override.BatchingORef.output(
        spec=o_spec,
        dtype_or_type=q_hbm_ref,
        buffer_count=out_slots,
        use_lookahead=False,
        cfgs=cfgs,
    )

    num_kv_heads = cfgs.model.num_kv_heads
    g = cfgs.aligned_num_q_heads_per_kv_head  # 8
    q_p = g // cfgs.serve.packing_q  # 4
    q_dtype = cfgs.serve.dtype_q  # bf16
    scratch_dtype = cfgs.serve.dtype_out  # bf16
    total_q_u32_rows = num_kv_heads * cfgs.bq_sz * q_p  # 4096
    scale_u32_rows = 128
    while scale_u32_rows > 8 and (total_q_u32_rows % scale_u32_rows != 0):
        scale_u32_rows //= 2

    k_scale_val = 1.0 if cfgs.serve.scale_k is None else float(cfgs.serve.scale_k)
    qk_scale_log2 = float(cfgs.model.sm_scale) * k_scale_val * LOG2_E
    use_prescale_q = 1e-4 < abs(qk_scale_log2) < 1e4

    is_v6e = pltpu.get_tpu_info().generation == 6
    work_dtype = jnp.bfloat16 if is_v6e else cfgs.serve.dtype_kv
    work_packing = 2 if work_dtype == jnp.bfloat16 else 4
    # Single-batch Q ring: (6, H, 256, 4, 2, 128) bf16
    q_ring_shape = (NUM_Q_RING_SLOTS, *cfgs.q_vmem_shape[1:])
    # Packed K/V staging: (H, 2*bkv/work_packing, 128) u32 (0 transposes!)
    kv_work_shape = (
        num_kv_heads,
        (2 * cfgs.bkv_sz) // work_packing,
        cfgs.aligned_kv_head_dim,
    )

    @pl.with_scoped(
        kv_o_allocs=(kv_cache_alloc, o_alloc),
        q_ring=pltpu.VMEM(q_ring_shape, dtype=q_dtype),
        k_work_vmem=pltpu.VMEM(kv_work_shape, dtype=jnp.uint32),
        v_work_vmem=pltpu.VMEM(kv_work_shape, dtype=jnp.uint32),
        q_sem=pltpu.SemaphoreType.DMA((NUM_Q_RING_SLOTS,)),
        q_gen_smem=pltpu.SMEM((2,), jnp.int32),
        q_wait_lanes_smem=pltpu.SMEM((NUM_Q_RING_SLOTS,), jnp.int32),
        schedule_ref=computer_cls.get_rpa_schedule(cfgs).scratch_shapes(),
        dma_sem=pltpu.SemaphoreType.DMA((1,)),
        scratches=(
            pltpu.VMEM(cfgs.lm_scratch_shape, dtype=scratch_dtype),  # m: 2.0 MiB
            pltpu.VMEM(cfgs.lm_scratch_shape, dtype=scratch_dtype),  # l: 2.0 MiB
            pltpu.VMEM(cfgs.acc_scratch_shape, dtype=scratch_dtype),  # acc: 2.0 MiB
        ),
    )
    def _run_fast(
        kv_o_allocs,
        q_ring,
        k_work_vmem,
        v_work_vmem,
        q_sem,
        q_gen_smem,
        q_wait_lanes_smem,
        schedule_ref,
        dma_sem,
        scratches,
    ):
        # Guard entire init + execution: empty RPAm dispatches (Case 7) skip 20.25 MiB
        # zeroing
        @pl.when(actual_steps > 0)
        def _exec_non_empty():
            kv_cache_alloc_sc, o_alloc_sc = kv_o_allocs
            num_lanes = pltpu.get_tpu_info().num_lanes
            dma_chunk_size = num_lanes * 4  # 512 bytes per 128-lane u32 row

            # Compact @pl.loop VMEM initialization
            _fill_vmem_2d(scratches[0].reshape(-1, num_lanes), -jnp.inf)
            _fill_vmem_2d(scratches[1].bitcast(jnp.uint32).reshape(-1, num_lanes), 0)
            _fill_vmem_2d(scratches[2].bitcast(jnp.uint32).reshape(-1, num_lanes), 0)
            _fill_vmem_2d(q_ring.bitcast(jnp.uint32).reshape(-1, num_lanes), 0)
            _fill_vmem_2d(
                kv_cache_alloc_sc.window_ref.bitcast(jnp.uint32).reshape(-1, num_lanes),
                0,
            )

            def execute_schedule_chunk(start_step, num_steps):
                aligned_start_step = (start_step // 128) * 128
                prefix_steps = start_step - aligned_start_step
                total_steps = num_steps + prefix_steps

                _copy_schedule_chunk_to_smem(
                    schedule_hbm_ref,
                    schedule_ref,
                    dma_sem,
                    aligned_start_step,
                    total_steps,
                    cfgs=cfgs,
                )

                kv_bound = kv_cache_alloc_sc.bind(
                    src_ref=(kv_cache_hbm_ref, new_kv_hbm_ref, schedule_ref),
                    dst_ref=(kv_cache_hbm_ref, new_kv_hbm_ref, schedule_ref),
                )
                o_bound = o_alloc_sc.bind(dst_ref=(o_hbm_ref, schedule_ref))

                # Reset Q ring monotonic generation counters for this chunk
                q_gen_smem[0] = -1  # fetch_gen
                q_gen_smem[1] = -1  # comp_gen

                def _need_q(step_arg, b_idx: int):
                    in_range = jnp.logical_and(step_arg >= 0, step_arg < total_steps)
                    safe_step = jnp.where(in_range, step_arg, 0)
                    valid = jnp.logical_and(
                        in_range, schedule_ref.s_idx[safe_step, b_idx] != -1
                    )
                    if b_idx == 0:
                        prev_step = jnp.maximum(safe_step - 1, 0)
                        is_new = jnp.logical_or(
                            safe_step == 0,
                            schedule_ref.is_last_k[prev_step, 1] == 1,
                        )
                    else:
                        is_new = schedule_ref.is_last_k[safe_step, 0] == 1
                    return jnp.logical_and(valid, is_new), safe_step

                def issue_q(step_arg):
                    """Issue single-batch Q DMA HBM -> q_ring when Q block changes."""
                    for b_idx in range(2):
                        need, safe_step = _need_q(step_arg, b_idx)

                        @pl.when(need)
                        def _do_issue(*, safe_step=safe_step, b_idx=b_idx):
                            gen = q_gen_smem[0] + 1
                            q_gen_smem[0] = gen
                            slot_q = lax.rem(gen, NUM_Q_RING_SLOTS)
                            q_src, q_sz = schedule_ref.get_dma_q(safe_step, b_idx)
                            q_wait_lanes_smem[slot_q] = (
                                q_sz * cfgs.q_bytes_per_token
                            ) // dma_chunk_size
                            # Transfer: HBM -> VMEM (single batch Q block)
                            pltpu.make_async_copy(
                                q_hbm_ref.at[:, pl.ds(q_src, q_sz)],
                                q_ring.at[slot_q, :, pl.ds(0, q_sz)],
                                q_sem.at[slot_q],
                            ).start()

                def acquire_q(step_arg, b_idx: int):
                    """Wait on newly-fetched Q slot and pre-scale it ONCE in f32 ->
                    bf16.
                    """
                    need, _ = _need_q(step_arg, b_idx)

                    @pl.when(need)
                    def _do_wait():
                        gen = q_gen_smem[1] + 1
                        q_gen_smem[1] = gen
                        slot_q = lax.rem(gen, NUM_Q_RING_SLOTS)
                        wait_lanes = q_wait_lanes_smem[slot_q]
                        flat_q = (
                            q_ring.at[slot_q].bitcast(jnp.uint32).reshape((-1, 128))
                        )
                        pltpu.make_async_copy(
                            flat_q.at[pl.ds(0, wait_lanes), :],
                            flat_q.at[pl.ds(0, wait_lanes), :],
                            q_sem.at[slot_q],
                        ).wait()

                        # Pre-scale Q once on arrival (~24.5x reuse), eliminating all
                        # 4,096 hot-loop + 512 cold-loop MULTIPLY_F32 ops/step (0
                        # spills).
                        if use_prescale_q:

                            @pl.loop(0, total_q_u32_rows // scale_u32_rows)
                            def _scale_q_loop(i):
                                r_off = pl.multiple_of(
                                    i * scale_u32_rows, scale_u32_rows
                                )
                                q_raw = pltpu.bitcast(
                                    flat_q[pl.ds(r_off, scale_u32_rows), :],
                                    q_dtype,
                                )  # Shape: (256, 128) bf16, Load: VMEM -> Registers
                                q_sc = (
                                    q_raw.astype(jnp.float32)
                                    * jnp.float32(qk_scale_log2)
                                ).astype(q_dtype)  # Shape: (256, 128) bf16
                                flat_q[pl.ds(r_off, scale_u32_rows), :] = pltpu.bitcast(
                                    q_sc, jnp.uint32
                                )  # Store: Registers -> VMEM

                    return lax.rem(jnp.maximum(q_gen_smem[1], 0), NUM_Q_RING_SLOTS)

                # Prologue: prefetch KV (steps 0, 1) and unique Q blocks (steps 0, 1)
                with jax.named_scope("ep_initialize"):
                    issue_q(0)
                    kv_bound.copy_in(0, 0, total_steps)
                    issue_q(1)
                    kv_bound.copy_in(1, 1, total_steps)

                @pl.loop(0, total_steps)
                def steady_state(step):
                    comp_slot = lax.rem(step.astype(jnp.int32), in_slots)
                    comm_slot = lax.rem((step + 2).astype(jnp.int32), in_slots)
                    out_slot = lax.rem(step.astype(jnp.int32), out_slots)
                    wait_out_slot = lax.rem((step - 2).astype(jnp.int32), out_slots)

                    with jax.named_scope("wait_in_q_kv"):
                        q0_slot = acquire_q(step, 0)
                        q1_slot = acquire_q(step, 1)
                        kv_bound.wait_in(step, comp_slot, total_steps)

                    with jax.named_scope("wait_out_o"):
                        o_bound.wait_out(step - 2, wait_out_slot, total_steps)

                    with jax.named_scope("ep_run_kernel"):

                        def start_next_fetch():
                            issue_q(step + 2)
                            kv_bound.copy_in(step + 2, comm_slot, total_steps)

                        def start_kv_writeback():
                            kv_bound.copy_out(step, comp_slot, total_steps)

                        _rpa_body_fast_rpam(
                            step,
                            q0_slot,
                            q1_slot,
                            q_ring,
                            kv_cache_alloc_sc.window_ref.at[comp_slot],
                            o_alloc_sc.window_ref.at[out_slot],
                            k_work_vmem,
                            v_work_vmem,
                            schedule_ref,
                            scratches[0],
                            scratches[1],
                            scratches[2],
                            q_offsets_ref=q_offsets_ref,
                            use_prescale_q=use_prescale_q,
                            cfgs=cfgs,
                            start_next_fetch=start_next_fetch,
                            start_kv_writeback=start_kv_writeback,
                            work_dtype=work_dtype,
                            is_v6e=is_v6e,
                        )

                        with jax.named_scope("wait_out_kv"):
                            kv_bound.wait_out(step, comp_slot, total_steps)

                        # Writeback: VMEM -> HBM
                        o_bound.copy_out(step, out_slot, total_steps)

                with jax.named_scope("epilogue"):
                    last_two = total_steps - 2
                    last_one = total_steps - 1
                    o_bound.wait_out(
                        last_two,
                        lax.rem(last_two.astype(jnp.int32), out_slots),
                        total_steps,
                    )
                    o_bound.wait_out(
                        last_one,
                        lax.rem(last_one.astype(jnp.int32), out_slots),
                        total_steps,
                    )

            @pl.loop(0, num_safe_step_iterations)
            def loop_body(step_idx):
                start = step_idx * cfgs.max_steps_ub
                rem = actual_steps % cfgs.max_steps_ub
                last_step_size = jnp.where(rem == 0, cfgs.max_steps_ub, rem)
                is_last_step = step_idx == num_safe_step_iterations - 1
                size = jnp.where(is_last_step, last_step_size, cfgs.max_steps_ub)
                execute_schedule_chunk(start, size)

    _run_fast()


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

            scratches[0][...] = jnp.full_like(scratches[0], -jnp.inf)

            q_alloc, kv_cache_alloc, o_alloc, lse_alloc = final_allocs

            num_lanes = pltpu.get_tpu_info().num_lanes
            q_ref_flat = q_alloc.window_ref.bitcast(jnp.uint32).reshape(-1, num_lanes)
            kv_ref_flat = kv_cache_alloc.window_ref.bitcast(jnp.uint32).reshape(
                -1, num_lanes
            )

            # Explicitly zero out scratches and Q/KV buffers.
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

        @pl.when(actual_steps > 0)
        def _non_empty_stock():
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

    if _can_use_fast_rpam_b1(cfgs):
        logger.info(
            "Selected _fast_rpam_b1_kernel for %s (kv=%s, heads=%d)",
            get_kernel_name(cfgs),
            cfgs.serve.dtype_kv,
            cfgs.model.num_kv_heads,
        )
        selected_kernel = functools.partial(
            _fast_rpam_b1_kernel, cfgs=cfgs, computer_cls=computer_cls
        )
    elif _can_use_fast_rpam_b2(cfgs):
        logger.info(
            "Selected _fast_rpam_b2_kernel for %s (kv=%s, heads=%d)",
            get_kernel_name(cfgs),
            cfgs.serve.dtype_kv,
            cfgs.model.num_kv_heads,
        )
        selected_kernel = functools.partial(
            _fast_rpam_b2_kernel, cfgs=cfgs, computer_cls=computer_cls
        )
    else:
        selected_kernel = ragged_paged_attention_pipeline

    return pl.pallas_call(
        selected_kernel,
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
