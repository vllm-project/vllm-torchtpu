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
"""Opt-in unified Tokamax Splash streaming kernel for PCP ragged paged attention.

Performs local fresh-KV writeback (window 0 plus overflow windows when token
ownership is misaligned with cache ownership), gathers sorted active virtual
pages once per group across PCP ranks, and runs unified segmented Splash
attention with a single-group rung ladder and multi-group online LSE merging.
"""

import dataclasses
import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa import (
    splash_attention_kernel as _splash_kernel,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa import (
    splash_attention_mask as _splash_mask,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.kernel import (
    _validate_packed_kv_layout,
    write_captured_kv_to_local_cache,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.stage_plan import (
    _INACTIVE_KV_SEGMENT_ID,
    PCP_AXIS_NAME,
    PCP_STREAMING_RPA_SINGLE_GROUP_RUNGS,
    PCP_STREAMING_RPA_VPAGE_GROUP_SIZE,
    PCPStageConfig,
    PCPStageMetadata,
    PCPStagePlan,
    _compute_misaligned_writeback_window,
    _supports_single_group_rung_ladder,
    build_pcp_local_stage_plan,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.wrapper import (
    KVLayout,
    _build_writeback_segment_descriptors,
    _prepare_packed_kv_for_cache,
    _reshape_packed_kv_cache_for_attention,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Canonical unified PCP Splash tile parameters tuned from TPU v7x
# prefill measurements (Qwen3.5 PP4 x PCP8 workloads).
SPLASH_BLOCK_Q = 128
SPLASH_BLOCK_KV_MIN = 512
SPLASH_BLOCK_KV_MAX = 1024
SPLASH_BLOCK_KV_COMPUTE = 256
SPLASH_MAX_STACKED_Q_HEADS = 16


class PCPSplashConfig(NamedTuple):
    """Static geometry, scaling, and sharding config for unified PCP Splash."""

    pcp_size: int
    interleave_size: int
    sm_scale: float
    vpage_group_size: int = PCP_STREAMING_RPA_VPAGE_GROUP_SIZE
    k_scale: float | None = None
    v_scale: float | None = None
    kv_layout: KVLayout = KVLayout.HEAD_ALONG_SUBLANE
    pcp_axis_name: str = PCP_AXIS_NAME


class PCPSplashUnpackedInputs(NamedTuple):
    """Unpacked per-shard Q/K/V and KV-cache tensors passed from wrapper.py."""

    q_local: jax.Array
    k_local: jax.Array
    v_local: jax.Array
    kv_cache: jax.Array


@dataclasses.dataclass(frozen=True, slots=True)
class _SplashStreamSpec:
    """Static PCP geometry, layout, and SplashConfig for vpage streaming."""

    kv_heads: int
    head_dim: int
    page_size: int
    pcp_size: int
    interleave_size: int
    kv_layout: KVLayout
    pcp_axis_name: str
    splash_config: _splash_kernel.SplashConfig
    vpage_group_size: int = PCP_STREAMING_RPA_VPAGE_GROUP_SIZE


@dataclasses.dataclass(frozen=True, slots=True)
class _SplashGroupContext:
    """Loop-invariant state for single-group and multi-group Splash execution."""

    stage_plan: PCPStagePlan
    splash_base: _splash_kernel.SplashAttentionKernel
    spec: _SplashStreamSpec


def _build_splash_config(
    page_size: int,
    pcp_size: int,
    q_per_kv: int,
) -> _splash_kernel.SplashConfig:
    """Derive base-2 prescaled SplashConfig aligned to virtual page and GQA."""
    virtual_page_size = page_size * pcp_size
    block_kv = max(
        SPLASH_BLOCK_KV_MIN, math.gcd(virtual_page_size, SPLASH_BLOCK_KV_MAX)
    )
    return _splash_kernel.SplashConfig(
        block_q=SPLASH_BLOCK_Q,
        block_kv=block_kv,
        block_kv_compute=SPLASH_BLOCK_KV_COMPUTE,
        num_stacked_q_heads=math.gcd(SPLASH_MAX_STACKED_Q_HEADS, q_per_kv),
        use_base2_exp=True,
        q_prescaled_log2e=True,
    )


def _gather_vpages_to_head_major(
    kv_cache_local: jax.Array,
    block_ids: jax.Array,
    *,
    spec: _SplashStreamSpec,
) -> tuple[jax.Array, jax.Array]:
    """Gather block_ids from all PCP ranks into head-major K and V tensors.

    Each output has shape [kv_heads, num_vpages * page_size * pcp_size, head_dim];
    pages are transposed before all_gather at 1 / pcp_size of the gathered volume.
    """
    num_vpages = int(block_ids.shape[0])
    chunks_per_page = spec.page_size // spec.interleave_size
    virtual_page_size = spec.page_size * spec.pcp_size
    num_tokens = num_vpages * virtual_page_size

    local_pages = kv_cache_local[block_ids]
    if spec.kv_layout == KVLayout.SEQ_ALONG_LANE:
        local_head_major = jnp.transpose(
            local_pages.reshape(
                num_vpages,
                spec.kv_heads,
                2,
                spec.head_dim,
                chunks_per_page,
                spec.interleave_size,
            ),
            (2, 1, 0, 4, 5, 3),
        )
        pages_head_major = lax.all_gather(
            local_head_major, axis_name=spec.pcp_axis_name, axis=4, tiled=True
        ).reshape(2, spec.kv_heads, num_tokens, spec.head_dim)
        return pages_head_major[0], pages_head_major[1]

    packed_planes = local_pages.shape[2] * local_pages.shape[3]
    local_head_major = jnp.transpose(
        local_pages.reshape(
            num_vpages,
            chunks_per_page,
            spec.interleave_size,
            packed_planes,
            spec.head_dim,
        ),
        (3, 0, 1, 2, 4),
    )
    pages_head_major = lax.all_gather(
        local_head_major, axis_name=spec.pcp_axis_name, axis=3, tiled=True
    )
    # Slicing after all_gather keeps axis 0 divisible by the cache dtype
    # packing (e.g., 4 for FP8) before trimming padded planes to 2 * kv_heads.
    if packed_planes != 2 * spec.kv_heads:
        pages_head_major = pages_head_major[: 2 * spec.kv_heads]
    pages_head_major = pages_head_major.reshape(
        spec.kv_heads, 2, num_tokens, spec.head_dim
    )
    return pages_head_major[:, 0, :, :], pages_head_major[:, 1, :, :]


def _merge_attention_partials(
    output_acc: jax.Array,
    lse_acc: jax.Array,
    output_part: jax.Array,
    lse_part: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Merge attention outputs [h, t, d] by natural-log LSE [h, t] in float32."""
    lse_max = jnp.maximum(lse_acc, lse_part)
    lse_max = jnp.where(jnp.isneginf(lse_max), 0.0, lse_max)
    weight_acc = jnp.exp(lse_acc - lse_max)
    weight_part = jnp.exp(lse_part - lse_max)
    weight_sum = weight_acc + weight_part
    inv_weight_sum = 1.0 / jnp.maximum(weight_sum, 1.0)
    acc_term = jnp.where(
        (weight_acc > 0.0)[..., None],
        output_acc * (weight_acc * inv_weight_sum)[..., None],
        0.0,
    )
    part_term = jnp.where(
        (weight_part > 0.0)[..., None],
        output_part.astype(jnp.float32) * (weight_part * inv_weight_sum)[..., None],
        0.0,
    )
    return acc_term + part_term, lse_max + jnp.log(weight_sum)


def _gather_vpage_group_kv_and_seg(
    kv_cache_local: jax.Array,
    stage_plan: PCPStagePlan,
    start: int | jax.Array,
    group_size: int,
    *,
    spec: _SplashStreamSpec,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Gather unpacked K, V, and token segment IDs for one vpage group."""
    virtual_page_size = spec.page_size * spec.pcp_size
    block_ids = lax.dynamic_slice_in_dim(stage_plan.sorted_block_ids, start, group_size)
    seg_ids = lax.dynamic_slice_in_dim(stage_plan.sorted_seg_ids, start, group_size)
    valid_tokens = lax.dynamic_slice_in_dim(
        stage_plan.sorted_vpage_valid_tokens, start, group_size
    )
    k_head_major, v_head_major = _gather_vpages_to_head_major(
        kv_cache_local,
        block_ids,
        spec=spec,
    )
    token_in_vpage = lax.broadcasted_iota(jnp.int32, (group_size, virtual_page_size), 1)
    # Zero unwritten slots so uninitialized FP8 NaNs cannot propagate through s @ v.
    kv_valid = (token_in_vpage < valid_tokens[:, None]) & (seg_ids[:, None] >= 0)
    kv_valid = kv_valid.reshape(1, group_size * virtual_page_size, 1)
    k_head_major = jnp.where(
        kv_valid, k_head_major, jnp.zeros((), dtype=k_head_major.dtype)
    )
    v_head_major = jnp.where(
        kv_valid, v_head_major, jnp.zeros((), dtype=v_head_major.dtype)
    )
    kv_seg_ids = jnp.where(
        token_in_vpage < valid_tokens[:, None],
        seg_ids[:, None],
        _INACTIVE_KV_SEGMENT_ID,
    ).reshape(group_size * virtual_page_size)
    return k_head_major, v_head_major, kv_seg_ids


def _causal_mask_function(q_ids: jax.Array, kv_ids: jax.Array) -> jax.Array:
    """Apply causal token ordering q_ids >= kv_ids."""
    return q_ids >= kv_ids


def _prepare_splash_group_call(
    kv_cache_local: jax.Array,
    context: _SplashGroupContext,
    start: int | jax.Array,
    group_size: int,
) -> tuple[
    _splash_kernel.SplashAttentionKernel,
    jax.Array,
    jax.Array,
    _splash_kernel.SegmentIds,
]:
    """Gather one vpage group and bind its shifted q_sequence Splash callable."""
    spec = context.spec
    virtual_page_size = spec.page_size * spec.pcp_size
    k_head_major, v_head_major, kv_seg_ids = _gather_vpage_group_kv_and_seg(
        kv_cache_local,
        context.stage_plan,
        start,
        group_size,
        spec=spec,
    )
    q_sequence = context.stage_plan.q_sequence - start * virtual_page_size
    splash_fn = _splash_kernel.SplashAttentionKernel(
        context.splash_base.fwd_mask_info._replace(q_sequence=q_sequence),
        **{**context.splash_base.kwargs, "mask_function": _causal_mask_function},
    )
    segment_ids = _splash_kernel.SegmentIds(
        q=context.stage_plan.q_seg_ids, kv=kv_seg_ids
    )
    return splash_fn, k_head_major, v_head_major, segment_ids


def _attend_single_vpage_group(
    kv_cache_local: jax.Array,
    q_scaled_head_major: jax.Array,
    stage_plan: PCPStagePlan,
    group_size: int,
    *,
    spec: _SplashStreamSpec,
) -> jax.Array:
    """Run one Splash call without LSE residuals over a single vpage group."""
    group_tokens = group_size * spec.page_size * spec.pcp_size
    splash_single = _splash_kernel.make_splash_mha_single_device(
        _splash_mask.FullMask((q_scaled_head_major.shape[1], group_tokens)),
        config=spec.splash_config,
        save_residuals=False,
    )
    context = _SplashGroupContext(
        stage_plan=stage_plan, splash_base=splash_single, spec=spec
    )
    splash_fn, k_head_major, v_head_major, segment_ids = _prepare_splash_group_call(
        kv_cache_local, context, 0, group_size
    )
    output_group = splash_fn(
        q_scaled_head_major,
        k_head_major,
        v_head_major,
        segment_ids,
        save_residuals=False,
    )
    return output_group.astype(jnp.float32)


def _attend_vpage_group_with_lse(
    group_idx: jax.Array,
    carry: tuple[jax.Array, jax.Array],
    *,
    kv_cache_local: jax.Array,
    q_scaled_head_major: jax.Array,
    context: _SplashGroupContext,
) -> tuple[jax.Array, jax.Array]:
    """Accumulate one vpage group's output and log-sum-exp into running state."""
    group_size = context.spec.vpage_group_size
    start = group_idx * group_size
    splash_fn, k_head_major, v_head_major, segment_ids = _prepare_splash_group_call(
        kv_cache_local, context, start, group_size
    )
    output_group, stats = splash_fn(
        q_scaled_head_major,
        k_head_major,
        v_head_major,
        segment_ids,
        save_residuals=True,
    )
    return _merge_attention_partials(*carry, output_group, stats["logsumexp"])


def _attend_multi_vpage_groups(
    kv_cache_local: jax.Array,
    q_scaled_head_major: jax.Array,
    stage_plan: PCPStagePlan,
    *,
    spec: _SplashStreamSpec,
) -> jax.Array:
    """Stream Splash across multiple vpage groups with online LSE reduction."""
    group_size = spec.vpage_group_size
    group_tokens = group_size * spec.page_size * spec.pcp_size
    splash_base = _splash_kernel.make_splash_mha_single_device(
        _splash_mask.FullMask((q_scaled_head_major.shape[1], group_tokens)),
        config=spec.splash_config,
        save_residuals=True,
    )
    num_groups = (stage_plan.num_active_vpages + group_size - 1) // group_size
    context = _SplashGroupContext(
        stage_plan=stage_plan, splash_base=splash_base, spec=spec
    )
    body_fn = functools.partial(
        _attend_vpage_group_with_lse,
        kv_cache_local=kv_cache_local,
        q_scaled_head_major=q_scaled_head_major,
        context=context,
    )
    init_output = jnp.zeros(q_scaled_head_major.shape, dtype=jnp.float32)
    init_lse = jnp.full(q_scaled_head_major.shape[:2], -jnp.inf, dtype=jnp.float32)
    output_acc, _ = lax.fori_loop(0, num_groups, body_fn, (init_output, init_lse))
    return output_acc


def _dispatch_single_group_rungs(
    remaining_rungs: tuple[int, ...],
    stage_plan: PCPStagePlan,
    kv_cache_local: jax.Array,
    q_scaled_head_major: jax.Array,
    *,
    spec: _SplashStreamSpec,
) -> jax.Array:
    """Dispatch to the smallest single-group rung covering active vpages."""
    first_rung = remaining_rungs[0]

    def _single_fn(_: None) -> jax.Array:
        """Run single-group Splash at first_rung."""
        return _attend_single_vpage_group(
            kv_cache_local,
            q_scaled_head_major,
            stage_plan,
            first_rung,
            spec=spec,
        )

    if len(remaining_rungs) == 1:

        def _fallback_fn(_: None) -> jax.Array:
            """Stream multi-group Splash when active vpages exceed max rung."""
            return _attend_multi_vpage_groups(
                kv_cache_local,
                q_scaled_head_major,
                stage_plan,
                spec=spec,
            )

    else:

        def _fallback_fn(_: None) -> jax.Array:
            """Recurse to the next single-group rung."""
            return _dispatch_single_group_rungs(
                remaining_rungs[1:],
                stage_plan,
                kv_cache_local,
                q_scaled_head_major,
                spec=spec,
            )

    return lax.cond(
        stage_plan.num_active_vpages <= first_rung,
        _single_fn,
        _fallback_fn,
        operand=None,
    )


def _attend_over_vpage_groups(
    kv_cache_local: jax.Array,
    q_scaled_head_major: jax.Array,
    stage_plan: PCPStagePlan,
    *,
    spec: _SplashStreamSpec,
) -> jax.Array:
    """Run Splash over active vpages via rung ladder or multi-group LSE streaming."""
    total_vpages = stage_plan.sorted_block_ids.shape[0]
    if total_vpages == 0:
        return jnp.zeros(q_scaled_head_major.shape, dtype=jnp.float32)
    if total_vpages % spec.vpage_group_size:
        msg = (
            "The stage plan must hold whole vpage groups: "
            f"{stage_plan.sorted_block_ids.shape=} {spec.vpage_group_size=}."
        )
        raise ValueError(msg)

    if _supports_single_group_rung_ladder(spec.vpage_group_size):
        virtual_page_size = spec.page_size * spec.pcp_size
        rungs = tuple(
            rung
            for rung in PCP_STREAMING_RPA_SINGLE_GROUP_RUNGS
            if rung <= total_vpages
            and (rung * virtual_page_size) % spec.splash_config.block_kv == 0
        )
        if rungs:
            return _dispatch_single_group_rungs(
                rungs,
                stage_plan,
                kv_cache_local,
                q_scaled_head_major,
                spec=spec,
            )
        logger.debug(
            "No block_kv-aligned single-group rungs fit total_vpages=%d; "
            "falling back to direct multi-group streaming.",
            total_vpages,
        )

    return _attend_multi_vpage_groups(
        kv_cache_local,
        q_scaled_head_major,
        stage_plan,
        spec=spec,
    )


def _route_current_kv_from_source_rows(
    current_kv_local: jax.Array,
    source_rows: jax.Array,
    valid_rows: jax.Array,
    *,
    kv_layout: KVLayout,
    pcp_axis_name: str,
) -> jax.Array:
    """All-gather current KV rows across PCP ranks and select cache-owned rows."""
    if kv_layout == KVLayout.SEQ_ALONG_LANE:
        all_current_kv = lax.all_gather(
            current_kv_local, axis_name=pcp_axis_name, axis=-1, tiled=True
        )
        gathered = jnp.take(all_current_kv, source_rows, axis=-1)
        return jnp.where(
            valid_rows.reshape((1,) * (gathered.ndim - 1) + (-1,)),
            gathered,
            jnp.zeros((), dtype=gathered.dtype),
        )
    all_current_kv = lax.all_gather(
        current_kv_local, axis_name=pcp_axis_name, axis=0, tiled=True
    )
    gathered = all_current_kv[source_rows]
    return jnp.where(
        valid_rows.reshape((-1,) + (1,) * (gathered.ndim - 1)),
        gathered,
        jnp.zeros((), dtype=gathered.dtype),
    )


def _validate_splash_geometry(
    q_local: jax.Array,
    current_kv_local: jax.Array,
    kv_cache_local: jax.Array,
    config: PCPSplashConfig,
) -> tuple[int, _splash_kernel.SplashConfig]:
    """Validate packed KV layout and Splash tiling alignment."""
    _validate_packed_kv_layout(
        q_local,
        kv_cache_local,
        kv_layout=config.kv_layout,
        k_scale=config.k_scale,
        v_scale=config.v_scale,
    )
    if config.kv_layout == KVLayout.SEQ_ALONG_LANE:
        if (
            current_kv_local.shape[:-1] != kv_cache_local.shape[1:-1]
            or current_kv_local.shape[-1] < q_local.shape[0]
        ):
            msg = (
                "SEQ_ALONG_LANE fresh KV must match the cache head layout and "
                "cover all local Q rows: "
                f"{current_kv_local.shape=} {q_local.shape[0]=} "
                f"cache_head_layout={kv_cache_local.shape[1:-1]}."
            )
            raise ValueError(msg)
        page_size = int(kv_cache_local.shape[-1])
    else:
        if current_kv_local.shape != (q_local.shape[0], *kv_cache_local.shape[2:]):
            msg = (
                "Fresh packed KV layout must match local Q rows and cache "
                f"tail: {current_kv_local.shape=} {q_local.shape[0]=} "
                f"cache_tail={kv_cache_local.shape[2:]}."
            )
            raise ValueError(msg)
        page_size = int(kv_cache_local.shape[1])

    local_tokens = int(q_local.shape[0])
    q_per_kv = int(q_local.shape[2])
    splash_config = _build_splash_config(page_size, config.pcp_size, q_per_kv)
    virtual_page_size = page_size * config.pcp_size
    if local_tokens <= 0 or local_tokens % SPLASH_BLOCK_Q != 0:
        msg = (
            "PCP unified Splash requires positive local_tokens divisible by "
            f"{SPLASH_BLOCK_Q}, got {local_tokens=}."
        )
        raise ValueError(msg)
    if (
        config.vpage_group_size <= 0
        or (config.vpage_group_size * virtual_page_size) % splash_config.block_kv != 0
    ):
        msg = (
            "PCP unified Splash requires positive vpage_group_size with group_tokens "
            f"divisible by block_kv, got vpage_group_size={config.vpage_group_size} "
            f"{virtual_page_size=} block_kv={splash_config.block_kv}."
        )
        raise ValueError(msg)
    return page_size, splash_config


def _write_kv_windows_to_local_cache(
    current_kv_local: jax.Array,
    kv_cache_local: jax.Array,
    metadata: PCPStageMetadata,
    stage_plan: PCPStagePlan,
    stage_config: PCPStageConfig,
) -> jax.Array:
    """Write window 0 and any misaligned overflow windows into kv_cache_local."""
    local_tokens = stage_config.local_tokens
    kv_layout = stage_config.kv_layout
    pcp_axis_name = stage_config.pcp_axis_name
    if (
        kv_layout == KVLayout.SEQ_ALONG_LANE
        and current_kv_local.shape[-1] != local_tokens
    ):
        # _pack_kv_for_cache pads SEQ_ALONG_LANE fresh KV to a page_size
        # multiple. Trim to local_tokens (a multiple of SPLASH_BLOCK_Q=128) so
        # both lax.cond branches share shape and all_gather matches source_rows.
        current_kv_local = current_kv_local[..., :local_tokens]

    captured_kv_local = lax.cond(
        stage_plan.needs_reroute,
        lambda kv_in: _route_current_kv_from_source_rows(
            kv_in,
            stage_plan.window0_source_rows,
            stage_plan.window0_valid_rows,
            kv_layout=kv_layout,
            pcp_axis_name=pcp_axis_name,
        ),
        lambda kv_in: kv_in,
        current_kv_local,
    )

    # Keep window 0 outside lax.cond so donated kv_cache_local aliases cleanly.
    kv_cache_local = write_captured_kv_to_local_cache(
        kv_cache_local,
        captured_kv_local,
        stage_plan.segment_descriptors,
        stage_plan.num_segments,
        kv_layout=kv_layout,
    )

    num_writeback_windows = jnp.where(
        stage_plan.needs_reroute,
        jnp.maximum(
            1,
            (
                jnp.asarray(stage_plan.max_writeback_count, dtype=jnp.int32)
                + local_tokens
                - 1
            )
            // local_tokens,
        ),
        1,
    )
    max_writeback_segments = int(stage_plan.segment_descriptors.shape[1])

    def _write_overflow_window(
        window_idx: jax.Array, cache_carry: jax.Array
    ) -> jax.Array:
        """Route and scatter one overflow KV writeback window."""
        # Tie loop-invariant current KV and metadata to `window_idx` so both
        # routing and all_gather stay inside this loop on 0-trip steps.
        (
            window_idx_barrier,
            current_kv_barrier,
            kv_lens_barrier,
            cu_q_lens_barrier,
            distribution_barrier,
            block_tables_barrier,
        ) = lax.optimization_barrier(
            (
                window_idx,
                current_kv_local,
                metadata.kv_lens,
                metadata.cu_q_lens,
                metadata.distribution,
                stage_plan.block_tables,
            )
        )
        window_offset = window_idx_barrier * local_tokens
        window_metadata = PCPStageMetadata(
            kv_lens=kv_lens_barrier,
            page_indices=metadata.page_indices,
            cu_q_lens=cu_q_lens_barrier,
            distribution=distribution_barrier,
        )
        overflow = _compute_misaligned_writeback_window(
            window_metadata,
            block_tables_barrier,
            stage_plan.pcp_rank,
            stage_config,
            window_offset=window_offset,
        )
        captured_window = _route_current_kv_from_source_rows(
            current_kv_barrier,
            overflow.source_rows,
            overflow.valid_rows,
            kv_layout=kv_layout,
            pcp_axis_name=pcp_axis_name,
        )
        window_descriptors, window_num_segments = _build_writeback_segment_descriptors(
            overflow.slot_ids,
            overflow.writeback_count,
            max_segments=max_writeback_segments,
            kv_layout=kv_layout,
            page_size=stage_config.page_size,
        )
        return write_captured_kv_to_local_cache(
            cache_carry,
            captured_window,
            window_descriptors,
            window_num_segments,
            kv_layout=kv_layout,
        )

    return lax.fori_loop(
        1, num_writeback_windows, _write_overflow_window, kv_cache_local
    )


def pcp_splash_attention_from_metadata(
    q_local: jax.Array,
    current_kv_local: jax.Array,
    kv_cache_local: jax.Array,
    metadata: PCPStageMetadata,
    config: PCPSplashConfig,
) -> tuple[jax.Array, jax.Array]:
    """Build local stage plan, write fresh KV windows, and run unified Splash.

    Args:
        q_local: Local queries ``[local_tokens, kv_heads, q_per_kv, head_dim]``.
        current_kv_local: Packed local fresh KV rows matching ``kv_layout``.
        kv_cache_local: Local KV-cache shard (donated/aliased across writeback).
        metadata: Replicated ``PCPStageMetadata`` for the active batch.
        config: ``PCPSplashConfig`` carrying PCP geometry, scaling, and layout.

    Returns:
        Tuple ``(output, kv_cache_local)`` with local output of shape
        ``[local_tokens, kv_heads, q_per_kv, head_dim]`` and updated KV cache.
    """
    page_size, splash_config = _validate_splash_geometry(
        q_local, current_kv_local, kv_cache_local, config
    )
    local_tokens, kv_heads, q_per_kv, head_dim = q_local.shape
    stage_config = PCPStageConfig(
        local_tokens=local_tokens,
        local_kv_cache_num_blocks=int(kv_cache_local.shape[0]),
        page_size=page_size,
        pcp_size=config.pcp_size,
        interleave_size=config.interleave_size,
        vpage_group_size=config.vpage_group_size,
        kv_layout=config.kv_layout,
        pcp_axis_name=config.pcp_axis_name,
    )
    stage_plan = build_pcp_local_stage_plan(metadata, config=stage_config)
    kv_cache_local = _write_kv_windows_to_local_cache(
        current_kv_local, kv_cache_local, metadata, stage_plan, stage_config
    )

    effective_q_scale = (
        float(config.sm_scale)
        * (1.0 if config.k_scale is None else float(config.k_scale))
        * _splash_kernel.LOG2E
    )
    q_head_major = jnp.transpose(q_local, (1, 2, 0, 3)).reshape(
        kv_heads * q_per_kv, local_tokens, head_dim
    )
    q_scaled_head_major = (q_head_major.astype(jnp.float32) * effective_q_scale).astype(
        q_head_major.dtype
    )
    stream_spec = _SplashStreamSpec(
        kv_heads=kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        pcp_size=config.pcp_size,
        interleave_size=config.interleave_size,
        kv_layout=config.kv_layout,
        pcp_axis_name=config.pcp_axis_name,
        splash_config=splash_config,
        vpage_group_size=config.vpage_group_size,
    )
    output_acc = _attend_over_vpage_groups(
        kv_cache_local,
        q_scaled_head_major,
        stage_plan,
        spec=stream_spec,
    )
    output_head_major = (
        output_acc * (1.0 if config.v_scale is None else float(config.v_scale))
    ).astype(q_local.dtype)
    output = jnp.transpose(
        output_head_major.reshape(kv_heads, q_per_kv, local_tokens, head_dim),
        (2, 0, 1, 3),
    )
    output = jnp.where((stage_plan.q_seg_ids >= 0)[:, None, None, None], output, 0)
    return output, kv_cache_local


def run_pcp_splash_local(
    unpacked: PCPSplashUnpackedInputs,
    metadata: PCPStageMetadata,
    config: PCPSplashConfig,
) -> tuple[jax.Array, jax.Array]:
    """Pack wrapper shard inputs and execute unified PCP Splash attention."""
    q_local, k_local, v_local, kv_cache = unpacked
    if q_local.shape[1] % k_local.shape[1] != 0:
        msg = "Q heads must be divisible by KV heads."
        raise ValueError(msg)
    q_per_kv = q_local.shape[1] // k_local.shape[1]
    packed_current_kv = _prepare_packed_kv_for_cache(
        k_local, v_local, kv_cache, kv_layout=config.kv_layout
    )
    q_streaming = q_local.reshape(
        q_local.shape[0], k_local.shape[1], q_per_kv, q_local.shape[2]
    )
    attention_kv_cache = _reshape_packed_kv_cache_for_attention(
        kv_cache, config.kv_layout
    )
    output, updated_cache = pcp_splash_attention_from_metadata(
        q_streaming,
        packed_current_kv,
        attention_kv_cache,
        metadata,
        config,
    )
    return output.reshape(q_local.shape), updated_cache
