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
"""CPU unit tests for the opt-in PCP unified Splash streaming backend."""

import dataclasses
import math
import re
import typing

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.kernels.experimental.pcp_streaming_rpa.test_splash_attention_kernel import (
    _compute_fp64_attention,
)
from vllm_torchtpu.kernels.experimental.batched_rpa.configs import KVLayout
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa import (
    splash_attention_kernel as splash_kernel_mod,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa import (
    splash_kernel as pcp_splash_kernel,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa import (
    stage_plan as pcp_stage_plan,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.splash_kernel import (
    PCPSplashConfig,
    _attend_over_vpage_groups,
    _build_splash_config,
    _gather_vpage_group_kv_and_seg,
    _gather_vpages_to_head_major,
    _merge_attention_partials,
    _SplashStreamSpec,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.stage_plan import (
    PCPStageConfig,
    PCPStageMetadata,
    PCPStagePlan,
    _compute_misaligned_writeback_window,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.wrapper import (
    _compute_pcp_rank_major_query_row_mapping_from_metadata,
)


def _make_stage_plan(
    local_tokens: int,
    total_vpages: int,
    *,
    num_active_vpages: int = 0,
) -> PCPStagePlan:
    """Build a minimal real PCPStagePlan for CPU unit tests."""
    return PCPStagePlan(
        segment_descriptors=jnp.zeros((3, 8), dtype=jnp.int32),
        num_segments=jnp.asarray(0, dtype=jnp.int32),
        sorted_block_ids=jnp.zeros((total_vpages,), dtype=jnp.int32),
        sorted_seg_ids=jnp.zeros((total_vpages,), dtype=jnp.int32),
        sorted_vpage_valid_tokens=jnp.zeros((total_vpages,), dtype=jnp.int32),
        num_active_vpages=jnp.asarray(num_active_vpages, dtype=jnp.int32),
        q_seg_ids=jnp.zeros((local_tokens,), dtype=jnp.int32),
        q_sequence=jnp.arange(local_tokens, dtype=jnp.int32),
        needs_reroute=jnp.zeros((), dtype=jnp.bool_),
        window0_source_rows=jnp.arange(local_tokens, dtype=jnp.int32),
        window0_valid_rows=jnp.ones((local_tokens,), dtype=jnp.bool_),
        max_writeback_count=jnp.asarray(0, dtype=jnp.int32),
        block_tables=jnp.zeros((1, 1), dtype=jnp.int32),
        pcp_rank=jnp.asarray(0, dtype=jnp.int32),
    )


@pytest.mark.parametrize(
    ("page_size", "pcp_size", "q_per_kv", "expected_block_kv", "expected_stacked"),
    [
        (256, 8, 16, 1024, 16),
        (128, 8, 8, 1024, 8),
        (64, 8, 6, 512, 2),
        (128, 2, 2, 512, 2),
        (128, 2, 1, 512, 1),
    ],
)
def test_build_splash_config_derives_stacked_heads_and_block_kv(
    page_size: int,
    pcp_size: int,
    q_per_kv: int,
    expected_block_kv: int,
    expected_stacked: int,
) -> None:
    """Verify _build_splash_config selects block_kv and stacked Q heads cleanly."""
    cfg = _build_splash_config(page_size, pcp_size, q_per_kv)
    assert cfg.block_q == pcp_splash_kernel.SPLASH_BLOCK_Q
    assert cfg.block_kv == expected_block_kv
    assert cfg.block_kv_compute == pcp_splash_kernel.SPLASH_BLOCK_KV_COMPUTE
    assert cfg.num_stacked_q_heads == expected_stacked
    assert cfg.use_base2_exp is True
    assert cfg.q_prescaled_log2e is True


@pytest.mark.parametrize(
    ("local_tokens", "page_size", "pcp_size", "vpage_group_size", "match"),
    [
        (64, 128, 8, 128, "divisible by 128"),
        (0, 128, 8, 128, "divisible by 128"),
        (128, 64, 4, 1, "divisible by block_kv"),
        (128, 64, 4, 0, "divisible by block_kv"),
        (128, 64, 4, -128, "divisible by block_kv"),
    ],
)
def test_validate_splash_geometry_rejects_unaligned_shapes(
    local_tokens: int,
    page_size: int,
    pcp_size: int,
    vpage_group_size: int,
    match: str,
) -> None:
    """Verify Splash entry rejects non-128 local_tokens and misaligned groups."""
    kv_heads, q_per_kv, head_dim = 2, 2, 128
    q_local = jnp.zeros(
        (local_tokens, kv_heads, q_per_kv, head_dim), dtype=jnp.bfloat16
    )
    current_kv_local = jnp.zeros((local_tokens, 2, 2, head_dim), dtype=jnp.bfloat16)
    kv_cache_local = jnp.zeros((4, page_size, 2, 2, head_dim), dtype=jnp.bfloat16)
    metadata = PCPStageMetadata(
        kv_lens=jnp.asarray([max(local_tokens, 1)], dtype=jnp.int32),
        page_indices=jnp.asarray([0, 1], dtype=jnp.int32),
        cu_q_lens=jnp.asarray([0, local_tokens], dtype=jnp.int32),
        distribution=jnp.asarray([0, 0, 1], dtype=jnp.int32),
    )
    config = PCPSplashConfig(
        pcp_size=pcp_size,
        interleave_size=page_size,
        sm_scale=1.0,
        vpage_group_size=vpage_group_size,
    )
    with pytest.raises(ValueError, match=match):
        pcp_splash_kernel.pcp_splash_attention_from_metadata(
            q_local, current_kv_local, kv_cache_local, metadata, config
        )


@pytest.mark.parametrize(
    ("q_lens", "hist_lens"),
    [
        ([192], [301]),
        ([95, 95], [0, 0]),
        ([96, 96], [0, 0]),
        ([97, 97], [0, 0]),
        ([127, 127], [0, 0]),
    ],
)
def test_capture_source_rows_follow_token_cache_owner(
    q_lens: list[int], hist_lens: list[int]
) -> None:
    """Verify misaligned writeback window routes active tokens by cache owner."""
    pcp_size, interleave_size, local_tokens, max_num_seqs = 2, 32, 128, 2
    pad = max_num_seqs - len(q_lens)
    cu_q_lens = jnp.asarray(
        np.concatenate([[0], np.cumsum(q_lens + [0] * pad)]), dtype=jnp.int32
    )
    kv_lens = jnp.asarray(
        [h + q for h, q in zip(hist_lens, q_lens, strict=True)] + [0] * pad,
        dtype=jnp.int32,
    )
    distribution = jnp.asarray([0, 0, len(q_lens)], dtype=jnp.int32)
    block_tables = jnp.arange(max_num_seqs * 16, dtype=jnp.int32).reshape(
        max_num_seqs, 16
    )
    stage_config = PCPStageConfig(
        local_tokens=local_tokens,
        local_kv_cache_num_blocks=32,
        page_size=interleave_size,
        pcp_size=pcp_size,
        interleave_size=interleave_size,
    )
    rows = _compute_pcp_rank_major_query_row_mapping_from_metadata(
        kv_lens,
        cu_q_lens,
        distribution,
        local_padded_tokens=local_tokens,
        pcp_size=pcp_size,
        interleave_size=interleave_size,
    )
    positions = np.asarray(rows.absolute_positions)
    requests = np.asarray(rows.request_indices)
    metadata = PCPStageMetadata(
        kv_lens=kv_lens,
        page_indices=block_tables.reshape(-1),
        cu_q_lens=cu_q_lens,
        distribution=distribution,
    )
    seen: list[int] = []
    for rank in range(pcp_size):
        window = _compute_misaligned_writeback_window(
            metadata, block_tables, rank, stage_config, window_offset=0
        )
        src_arr = np.asarray(window.source_rows)[np.asarray(window.valid_rows)]
        expected = [
            (r, p)
            for r, (h, q) in enumerate(zip(hist_lens, q_lens, strict=True))
            for p in range(h, h + q)
            if (p // interleave_size) % pcp_size == rank
        ]
        actual = [
            (int(r), int(p))
            for r, p in zip(requests[src_arr], positions[src_arr], strict=True)
        ]
        assert actual == expected
        assert int(window.writeback_count) == len(expected)
        seen.extend(src_arr.tolist())
    assert len(seen) == len(set(seen)) == sum(q_lens)


def test_gather_vpage_group_zeroes_unwritten_fp8_slots() -> None:
    """Verify unwritten FP8 NaN tail slots are zeroed across real vmap all_gather."""
    pcp_size, page_size, interleave_size, head_dim = 2, 4, 2, 128
    valid_tokens = 5
    k_val, v_val = 1.5, -2.0
    nan_fp8 = jnp.asarray(0x7F, dtype=jnp.uint8).view(jnp.float8_e4m3fn)
    virtual_page_size = pcp_size * page_size

    # Fill block 0 with valid K/V up to valid_tokens and FP8 NaN in unwritten tail;
    # fill inactive block 1 entirely with FP8 NaN.
    cache_fp8 = jnp.full(
        (pcp_size, 2, page_size, 1, 4, head_dim), nan_fp8, dtype=jnp.float8_e4m3fn
    )
    for pos in range(valid_tokens):
        chunk = pos // interleave_size
        rank = chunk % pcp_size
        local_off = (chunk // pcp_size) * interleave_size + (pos % interleave_size)
        cache_fp8 = cache_fp8.at[rank, 0, local_off, 0, 0, :].set(
            jnp.asarray(k_val, dtype=jnp.float8_e4m3fn)
        )
        cache_fp8 = cache_fp8.at[rank, 0, local_off, 0, 1, :].set(
            jnp.asarray(v_val, dtype=jnp.float8_e4m3fn)
        )

    plan = _make_stage_plan(128, 2, num_active_vpages=1)._replace(
        sorted_block_ids=jnp.asarray([0, 1], dtype=jnp.int32),
        sorted_seg_ids=jnp.asarray([0, -2], dtype=jnp.int32),
        sorted_vpage_valid_tokens=jnp.asarray([valid_tokens, 0], dtype=jnp.int32),
    )
    spec = _SplashStreamSpec(
        kv_heads=1,
        head_dim=head_dim,
        page_size=page_size,
        pcp_size=pcp_size,
        interleave_size=interleave_size,
        kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
        pcp_axis_name=pcp_stage_plan.PCP_AXIS_NAME,
        splash_config=_build_splash_config(page_size, pcp_size, 1),
    )
    gathered_k, gathered_v, kv_seg_ids = jax.vmap(
        lambda cache_shard: _gather_vpage_group_kv_and_seg(
            cache_shard, plan, 0, 2, spec=spec
        ),
        in_axes=0,
        out_axes=0,
        axis_name=pcp_stage_plan.PCP_AXIS_NAME,
    )(cache_fp8)

    k0 = np.asarray(gathered_k[0], dtype=np.float32)
    v0 = np.asarray(gathered_v[0], dtype=np.float32)
    assert np.all(np.isfinite(k0))
    assert np.all(np.isfinite(v0))
    assert np.all(k0[:, :valid_tokens] == k_val)
    assert np.all(v0[:, :valid_tokens] == v_val)
    assert np.all(k0[:, valid_tokens : 2 * virtual_page_size] == 0.0)
    assert np.all(v0[:, valid_tokens : 2 * virtual_page_size] == 0.0)
    assert int((kv_seg_ids[0] == 0).sum()) == valid_tokens


@pytest.mark.parametrize("kv_heads", [1, 3])
@pytest.mark.parametrize("chunks_per_page", [1, 2])
def test_gather_vpages_to_head_major_with_odd_fp8_kv_heads(
    kv_heads: int, chunks_per_page: int
) -> None:
    """Verify FP8 gather slices padded sublane planes after all_gather."""
    pcp_size, interleave_size = 8, 16
    page_size = chunks_per_page * interleave_size
    num_vpages, num_blocks, head_dim, kv_packing = 4, 6, 128, 4
    block_ids = jnp.asarray([1, 3, 0, 5], dtype=jnp.int32)
    virtual_page_size = page_size * pcp_size
    num_tokens = num_vpages * virtual_page_size
    packed_groups = math.ceil(2 * kv_heads / kv_packing)

    rng = np.random.default_rng(100 + kv_heads * 10 + chunks_per_page)
    k_true = rng.choice(
        np.array([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0], dtype=np.float32),
        size=(kv_heads, num_blocks * virtual_page_size, head_dim),
    ).astype(jnp.float8_e4m3fn)
    v_true = rng.choice(
        np.array([-1.5, -0.5, 0.25, 0.75, 1.5, 3.0], dtype=np.float32),
        size=(kv_heads, num_blocks * virtual_page_size, head_dim),
    ).astype(jnp.float8_e4m3fn)

    kv_interleaved = np.full(
        (
            num_blocks,
            chunks_per_page,
            pcp_size,
            interleave_size,
            packed_groups * kv_packing,
            head_dim,
        ),
        -7.0,
        dtype=np.float32,
    )
    k_np = np.asarray(k_true, dtype=np.float32).reshape(
        kv_heads, num_blocks, chunks_per_page, pcp_size, interleave_size, head_dim
    )
    v_np = np.asarray(v_true, dtype=np.float32).reshape(
        kv_heads, num_blocks, chunks_per_page, pcp_size, interleave_size, head_dim
    )
    for head_idx in range(kv_heads):
        kv_interleaved[:, :, :, :, 2 * head_idx, :] = k_np[head_idx]
        kv_interleaved[:, :, :, :, 2 * head_idx + 1, :] = v_np[head_idx]

    local_caches = jnp.asarray(
        np.transpose(kv_interleaved, (2, 0, 1, 3, 4, 5)).reshape(
            pcp_size, num_blocks, page_size, packed_groups, kv_packing, head_dim
        ),
        dtype=jnp.float8_e4m3fn,
    )
    gather_spec = _SplashStreamSpec(
        kv_heads=kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        pcp_size=pcp_size,
        interleave_size=interleave_size,
        kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
        pcp_axis_name=pcp_stage_plan.PCP_AXIS_NAME,
        splash_config=_build_splash_config(page_size, pcp_size, 1),
    )
    gathered_k, gathered_v = jax.vmap(
        lambda cache_shard: _gather_vpages_to_head_major(
            cache_shard, block_ids, spec=gather_spec
        ),
        in_axes=0,
        out_axes=0,
        axis_name=pcp_stage_plan.PCP_AXIS_NAME,
    )(local_caches)

    expected_k = (
        np.asarray(k_true, dtype=np.float32)
        .reshape(kv_heads, num_blocks, virtual_page_size, head_dim)[
            :, np.asarray(block_ids), :, :
        ]
        .reshape(kv_heads, num_tokens, head_dim)
    )
    expected_v = (
        np.asarray(v_true, dtype=np.float32)
        .reshape(kv_heads, num_blocks, virtual_page_size, head_dim)[
            :, np.asarray(block_ids), :, :
        ]
        .reshape(kv_heads, num_tokens, head_dim)
    )
    for rank in range(pcp_size):
        np.testing.assert_array_equal(
            np.asarray(gathered_k[rank], dtype=np.float32), expected_k
        )
        np.testing.assert_array_equal(
            np.asarray(gathered_v[rank], dtype=np.float32), expected_v
        )


def test_merge_attention_partials_matches_full_softmax() -> None:
    """Verify online LSE partial merging matches full FP64 softmax."""
    rng = np.random.default_rng(2026)
    heads, q_tokens, s1, s2, head_dim = 4, 32, 96, 64, 128
    sm_scale = 1.0 / math.sqrt(head_dim)
    q = (rng.normal(size=(heads, q_tokens, head_dim)) * sm_scale).astype(np.float64)
    k = rng.normal(size=(heads, s1 + s2, head_dim)).astype(np.float64)
    v = rng.normal(size=(heads, s1 + s2, head_dim)).astype(np.float64)

    o1_f64, lse1_f64 = _compute_fp64_attention(
        q, k[:, :s1], v[:, :s1], np.ones((q_tokens, s1), dtype=np.bool_)
    )
    o2_f64, lse2_f64 = _compute_fp64_attention(
        q, k[:, s1:], v[:, s1:], np.ones((q_tokens, s2), dtype=np.bool_)
    )
    o_full, lse_full = _compute_fp64_attention(
        q, k, v, np.ones((q_tokens, s1 + s2), dtype=np.bool_)
    )

    o_merged, lse_merged = _merge_attention_partials(
        jnp.asarray(o1_f64, dtype=jnp.float32),
        jnp.asarray(lse1_f64, dtype=jnp.float32),
        jnp.asarray(o2_f64, dtype=jnp.float32),
        jnp.asarray(lse2_f64, dtype=jnp.float32),
    )
    o_merged_np = np.asarray(o_merged, dtype=np.float64)
    lse_merged_np = np.asarray(lse_merged, dtype=np.float64)

    u_f32 = 2.0**-24
    max_abs_v = float(np.max(np.abs(v)))
    max_abs_lse = float(np.max(np.abs(lse_full)))
    tol_o = 8.0 * u_f32 * max_abs_v
    tol_lse = 8.0 * u_f32 * max(1.0, max_abs_lse)

    assert float(np.max(np.abs(o_merged_np - o_full))) <= tol_o
    assert float(np.max(np.abs(lse_merged_np - lse_full))) <= tol_lse
    assert float(np.max(np.abs(o1_f64 - o_full))) > 100.0 * tol_o


def test_merge_attention_partials_ignores_empty_splash_group() -> None:
    """Verify empty Splash group sentinels and -inf rows preserve finite outputs."""
    rng = np.random.default_rng(7)
    o_valid = jnp.asarray(rng.normal(size=(2, 16, 64)).astype(np.float32))
    lse_valid = jnp.asarray(rng.normal(size=(2, 16)).astype(np.float32))
    o_zero = jnp.zeros_like(o_valid)
    sentinel = float(splash_kernel_mod.DEFAULT_MASK_VALUE / splash_kernel_mod.LOG2E)
    lse_sentinel = jnp.full_like(lse_valid, sentinel)

    o_right, lse_right = _merge_attention_partials(
        o_valid, lse_valid, o_zero, lse_sentinel
    )
    np.testing.assert_array_equal(np.asarray(o_right), np.asarray(o_valid))
    np.testing.assert_array_equal(np.asarray(lse_right), np.asarray(lse_valid))

    o_left, lse_left = _merge_attention_partials(
        o_zero, lse_sentinel, o_valid, lse_valid
    )
    np.testing.assert_array_equal(np.asarray(o_left), np.asarray(o_valid))
    np.testing.assert_array_equal(np.asarray(lse_left), np.asarray(lse_valid))

    lse_neginf = jnp.full_like(lse_valid, -jnp.inf)
    o_empty, lse_empty = _merge_attention_partials(
        o_zero, lse_neginf, o_zero, lse_neginf
    )
    assert bool(jnp.isfinite(o_empty).all())
    assert not bool(jnp.isnan(lse_empty).any())
    np.testing.assert_array_equal(
        np.asarray(o_empty), np.zeros_like(np.asarray(o_valid))
    )
    assert bool(jnp.isneginf(lse_empty).all())


def test_merge_attention_partials_guards_nan_on_zero_weight() -> None:
    """Verify zero-weight accumulator or partial carrying NaN cannot poison merge."""
    o_valid = jnp.ones((2, 16, 64), dtype=jnp.float32) * 2.5
    lse_valid = jnp.zeros((2, 16), dtype=jnp.float32)
    o_nan = jnp.full_like(o_valid, jnp.nan)
    lse_neginf = jnp.full_like(lse_valid, -jnp.inf)

    out_from_nan_acc, lse_from_nan_acc = _merge_attention_partials(
        o_nan, lse_neginf, o_valid, lse_valid
    )
    assert bool(jnp.isfinite(out_from_nan_acc).all())
    np.testing.assert_array_equal(np.asarray(out_from_nan_acc), np.asarray(o_valid))
    np.testing.assert_array_equal(np.asarray(lse_from_nan_acc), np.asarray(lse_valid))

    out_from_nan_part, lse_from_nan_part = _merge_attention_partials(
        o_valid, lse_valid, o_nan, lse_neginf
    )
    assert bool(jnp.isfinite(out_from_nan_part).all())
    np.testing.assert_array_equal(np.asarray(out_from_nan_part), np.asarray(o_valid))
    np.testing.assert_array_equal(np.asarray(lse_from_nan_part), np.asarray(lse_valid))


@pytest.mark.parametrize(
    ("total_vpages", "active_vpages", "vpage_group_size", "expected_sentinel"),
    [
        (512, 1, 128, 32.0),
        (512, 32, 128, 32.0),
        (512, 33, 128, 64.0),
        (512, 80, 128, 96.0),
        (512, 96, 128, 96.0),
        (512, 128, 128, 128.0),
        (512, 257, 128, 512.0),
        (512, 512, 128, 512.0),
        (8192, 8, 128, 32.0),
        (8192, 40, 128, 64.0),
        (8192, 80, 128, 96.0),
        (8192, 96, 128, 96.0),
        (640, 513, 128, -128.0),
        (6, 6, 2, -2.0),
    ],
)
def test_attend_over_vpage_groups_routes_rungs_and_multi_group(
    monkeypatch: pytest.MonkeyPatch,
    total_vpages: int,
    active_vpages: int,
    vpage_group_size: int,
    expected_sentinel: float,
) -> None:
    """Verify single-group rung ladder selection and multi-group fallback."""

    def _record_single(
        _kv: jax.Array,
        q_scaled_head_major: jax.Array,
        _plan: PCPStagePlan,
        group_size: int,
        **_kwargs: object,
    ) -> jax.Array:
        """Return positive rung size sentinel for single-group dispatch."""
        return jnp.full_like(q_scaled_head_major, float(group_size), dtype=jnp.float32)

    def _record_multi(
        _kv: jax.Array,
        q_scaled_head_major: jax.Array,
        _plan: PCPStagePlan,
        *,
        spec: _SplashStreamSpec,
    ) -> jax.Array:
        """Return negative group size sentinel for multi-group dispatch."""
        return jnp.full_like(
            q_scaled_head_major, -float(spec.vpage_group_size), dtype=jnp.float32
        )

    monkeypatch.setattr(pcp_splash_kernel, "_attend_single_vpage_group", _record_single)
    monkeypatch.setattr(pcp_splash_kernel, "_attend_multi_vpage_groups", _record_multi)

    q_scaled_head_major = jnp.zeros((2, 128, 128), dtype=jnp.bfloat16)
    kv_cache_local = jnp.zeros((8, 128, 1, 2, 128), dtype=jnp.bfloat16)
    spec = _SplashStreamSpec(
        kv_heads=1,
        head_dim=128,
        page_size=128,
        pcp_size=2,
        interleave_size=32,
        kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
        pcp_axis_name=pcp_stage_plan.PCP_AXIS_NAME,
        vpage_group_size=vpage_group_size,
        splash_config=_build_splash_config(128, 2, 2),
    )
    plan = _make_stage_plan(128, total_vpages, num_active_vpages=active_vpages)
    out = _attend_over_vpage_groups(
        kv_cache_local, q_scaled_head_major, plan, spec=spec
    )
    assert float(out[0, 0, 0]) == expected_sentinel


def test_attend_over_vpage_groups_returns_zeros_on_empty_table() -> None:
    """Verify empty block tables (total_vpages == 0) return zeros without OOB."""
    q_scaled_head_major = jnp.zeros((2, 128, 128), dtype=jnp.bfloat16)
    kv_cache_local = jnp.zeros((4, 128, 1, 2, 128), dtype=jnp.bfloat16)
    spec = _SplashStreamSpec(
        kv_heads=1,
        head_dim=128,
        page_size=128,
        pcp_size=2,
        interleave_size=32,
        kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
        pcp_axis_name=pcp_stage_plan.PCP_AXIS_NAME,
        vpage_group_size=128,
        splash_config=_build_splash_config(128, 2, 2),
    )
    empty_plan = _make_stage_plan(128, 0, num_active_vpages=0)
    out = _attend_over_vpage_groups(
        kv_cache_local, q_scaled_head_major, empty_plan, spec=spec
    )
    assert out.shape == q_scaled_head_major.shape
    np.testing.assert_array_equal(
        np.asarray(out), np.zeros(q_scaled_head_major.shape, dtype=np.float32)
    )

    bad_plan = _make_stage_plan(128, 130, num_active_vpages=1)
    with pytest.raises(ValueError, match="whole vpage groups"):
        _attend_over_vpage_groups(
            kv_cache_local, q_scaled_head_major, bad_plan, spec=spec
        )


def test_stage_plan_widens_segment_cap_when_interleave_is_small(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify stage plan widens segment cap above 512 on fine interleave."""
    monkeypatch.setattr(
        pcp_stage_plan,
        "_get_pcp_rank_without_axis_index",
        lambda axis_name, _pcp_size: jax.lax.axis_index(axis_name),
    )
    num_vpages = 600
    widened_local_tokens = 1024
    pcp_size = 2
    page_numbers = jnp.arange(num_vpages, dtype=jnp.int32) * 2
    metadata = PCPStageMetadata(
        kv_lens=jnp.asarray([num_vpages * 2, 0], dtype=jnp.int32),
        page_indices=jnp.pad(page_numbers[None, :], ((0, 1), (0, 0))).reshape(-1),
        cu_q_lens=jnp.asarray([0, num_vpages * 2, num_vpages * 2], dtype=jnp.int32),
        distribution=jnp.asarray([0, 0, 1], dtype=jnp.int32),
    )
    stage_config = PCPStageConfig(
        local_tokens=widened_local_tokens,
        local_kv_cache_num_blocks=2048,
        page_size=1,
        pcp_size=pcp_size,
        interleave_size=1,
        vpage_group_size=32,
    )
    plans = jax.vmap(
        lambda _: pcp_stage_plan.build_pcp_local_stage_plan(
            metadata, config=stage_config
        ),
        in_axes=0,
        out_axes=0,
        axis_name=pcp_stage_plan.PCP_AXIS_NAME,
    )(jnp.arange(pcp_size, dtype=jnp.int32))
    assert plans.segment_descriptors[0].shape == (3, widened_local_tokens)
    assert int(plans.num_segments[0]) == num_vpages
    assert int(jnp.sum(plans.segment_descriptors[0, 2])) == num_vpages


def _collect_nested_primitives(jaxpr: jax.extend.core.Jaxpr) -> list[str]:
    """Recursively collect primitive names from a Jaxpr and its nested subjaxprs."""
    names: list[str] = []
    for eqn in jaxpr.eqns:
        names.append(eqn.primitive.name)
        for subjaxpr in jax.extend.core.jaxprs_in_params(eqn.params):
            names.extend(_collect_nested_primitives(subjaxpr))
    return names


def test_stage_plan_computes_pcp_rank_with_single_collective() -> None:
    """Verify unpatched build_pcp_local_stage_plan emits exactly one collective."""
    assert "pcp_rank" in PCPStagePlan._fields
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()[:1]), (pcp_stage_plan.PCP_AXIS_NAME,)
    )
    stage_config = PCPStageConfig(
        local_tokens=128,
        local_kv_cache_num_blocks=8,
        page_size=128,
        pcp_size=1,
        interleave_size=128,
        vpage_group_size=4,
    )
    metadata = PCPStageMetadata(
        kv_lens=jnp.asarray([64, 0], dtype=jnp.int32),
        page_indices=jnp.zeros((4,), dtype=jnp.int32),
        cu_q_lens=jnp.asarray([0, 64, 64], dtype=jnp.int32),
        distribution=jnp.asarray([0, 0, 1], dtype=jnp.int32),
    )

    def _trace_plan(meta: PCPStageMetadata) -> jax.Array:
        """Build stage plan under real shard_map and return the rank scalar."""
        return jax.shard_map(
            lambda m: pcp_stage_plan.build_pcp_local_stage_plan(
                m, config=stage_config
            ).pcp_rank,
            mesh=mesh,
            in_specs=jax.sharding.PartitionSpec(),
            out_specs=jax.sharding.PartitionSpec(),
            check_vma=False,
        )(meta)

    closed_jaxpr = jax.make_jaxpr(_trace_plan)(metadata)
    collective_prims = {"all_gather", "all_to_all", "ppermute", "psum", "axis_index"}
    seen_collectives = [
        name
        for name in _collect_nested_primitives(closed_jaxpr.jaxpr)
        if name in collective_prims
    ]
    assert seen_collectives == ["all_to_all"]
    assert int(_trace_plan(metadata)) == 0


def test_seq_along_lane_padded_current_kv_slices_to_local_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SEQ_ALONG_LANE trims page-padded fresh KV (256 -> 128) cleanly."""
    pcp_size, page_size, interleave_size, local_tokens = 2, 256, 256, 128
    kv_heads, q_per_kv, head_dim, kv_packing, num_blocks = 2, 2, 128, 4, 4
    monkeypatch.setattr(
        pcp_splash_kernel,
        "write_captured_kv_to_local_cache",
        _run_pure_write_slots,
    )
    monkeypatch.setattr(
        pcp_splash_kernel,
        "_attend_over_vpage_groups",
        lambda _kv, q_scaled_head_major, _plan, **_kwargs: jnp.zeros(
            q_scaled_head_major.shape, dtype=jnp.float32
        ),
    )
    monkeypatch.setattr(
        pcp_stage_plan,
        "_get_pcp_rank_without_axis_index",
        lambda axis_name, _pcp_size: jax.lax.axis_index(axis_name),
    )

    splash_config = PCPSplashConfig(
        pcp_size=pcp_size,
        interleave_size=interleave_size,
        sm_scale=1.0,
        vpage_group_size=4,
        k_scale=1.0,
        v_scale=1.0,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        pcp_axis_name=pcp_stage_plan.PCP_AXIS_NAME,
    )
    q_sharded = jnp.zeros(
        (pcp_size, local_tokens, kv_heads, q_per_kv, head_dim), dtype=jnp.bfloat16
    )
    rank0_fill = 1.5
    rank1_fill = 2.5
    poison_fill = -4.0
    # _pack_kv_for_cache pads SEQ_ALONG_LANE fresh KV to page_size=256
    # (> local_tokens=128). Fill trailing padding [128:256] with distinct
    # poison (-4.0) while rank 0/1 active rows [0:128] carry 1.5 and 2.5.
    cur_np = np.full(
        (pcp_size, 2 * kv_heads, head_dim // kv_packing, kv_packing, page_size),
        poison_fill,
        dtype=np.float32,
    )
    cur_np[0, :, :, :, :local_tokens] = rank0_fill
    cur_np[1, :, :, :, :local_tokens] = rank1_fill
    cache_sharded = jnp.zeros(
        (
            pcp_size,
            num_blocks,
            2 * kv_heads,
            head_dim // kv_packing,
            kv_packing,
            page_size,
        ),
        dtype=jnp.float8_e4m3fn,
    )
    # History=256 shifts q_starts=0 by one interleave chunk (needs_reroute=True):
    # rank 0's local rows [0:128] belong to cache rank 1 at local offset [0:128].
    metadata = PCPStageMetadata(
        kv_lens=jnp.asarray([384, 0], dtype=jnp.int32),
        page_indices=jnp.asarray([0, 1, 0, 0], dtype=jnp.int32),
        cu_q_lens=jnp.asarray([0, 128, 128], dtype=jnp.int32),
        distribution=jnp.asarray([0, 0, 1], dtype=jnp.int32),
    )

    def _per_rank(
        q_loc: jax.Array, kv_loc: jax.Array, cache_loc: jax.Array
    ) -> jax.Array:
        """Run Splash metadata writeback with page-padded SEQ_ALONG_LANE KV."""
        _, next_cache = pcp_splash_kernel.pcp_splash_attention_from_metadata(
            q_loc, kv_loc, cache_loc, metadata, splash_config
        )
        return next_cache

    updated_cache = jax.jit(
        jax.vmap(
            _per_rank,
            in_axes=(0, 0, 0),
            out_axes=0,
            axis_name=pcp_stage_plan.PCP_AXIS_NAME,
        )
    )(q_sharded, jnp.asarray(cur_np, dtype=jnp.float8_e4m3fn), cache_sharded)

    cache_np = np.asarray(updated_cache, dtype=np.float32)
    # Cache rank 1 block 0 offsets [0:128] must receive rank 0's value (1.5),
    # never the -4.0 padding from trailing slots [128:256].
    assert np.all(cache_np[1, 0, :, :, :, :local_tokens] == rank0_fill)
    assert not np.any(cache_np == poison_fill)


def _run_pure_write_slots(
    kv_cache_local: jax.Array,
    captured_kv_local: jax.Array,
    segment_descriptors: jax.Array,
    num_segments: jax.Array,
    *,
    kv_layout: KVLayout = KVLayout.HEAD_ALONG_SUBLANE,
) -> jax.Array:
    """Execute pure JAX slot writeback matching write_captured_kv_to_local_cache."""
    max_segments = int(segment_descriptors.shape[1])
    capacity = int(
        captured_kv_local.shape[-1]
        if kv_layout == KVLayout.SEQ_ALONG_LANE
        else captured_kv_local.shape[0]
    )
    seg_ids = jnp.arange(max_segments, dtype=jnp.int32)[:, None]
    offsets = jnp.arange(capacity, dtype=jnp.int32)[None, :]
    src = segment_descriptors[0, :][:, None] + offsets
    valid = (seg_ids < jnp.reshape(num_segments, ())) & (
        offsets < segment_descriptors[2, :][:, None]
    )
    src_safe = jnp.clip(src, 0, capacity - 1)
    flat_slots = segment_descriptors[1, :][:, None] + offsets
    if kv_layout == KVLayout.SEQ_ALONG_LANE:
        page_size = kv_cache_local.shape[-1]
        total_slots = kv_cache_local.shape[0] * page_size
        flat_cache = kv_cache_local.transpose(0, 4, 1, 2, 3).reshape(
            total_slots, *kv_cache_local.shape[1:4]
        )
        vals = captured_kv_local.transpose(3, 0, 1, 2)[src_safe.reshape(-1)]
        idx = jnp.where(valid.reshape(-1), flat_slots.reshape(-1), total_slots)
        return (
            flat_cache.at[idx]
            .set(vals, mode="drop")
            .reshape(kv_cache_local.shape[0], page_size, *kv_cache_local.shape[1:4])
            .transpose(0, 2, 3, 4, 1)
        )
    page_size = kv_cache_local.shape[1]
    total_slots = kv_cache_local.shape[0] * page_size
    flat_cache = kv_cache_local.reshape(total_slots, *kv_cache_local.shape[2:])
    vals = captured_kv_local[src_safe.reshape(-1)]
    idx = jnp.where(valid.reshape(-1), flat_slots.reshape(-1), total_slots)
    return flat_cache.at[idx].set(vals, mode="drop").reshape(kv_cache_local.shape)


@dataclasses.dataclass(frozen=True, slots=True)
class _OverflowStepSpec:
    """Batch geometry for multi-window overflow writeback verification."""

    pcp_size: int = 8
    page_size: int = 128
    interleave_size: int = 128
    local_tokens: int = 128
    kv_heads: int = 2
    q_per_kv: int = 2
    head_dim: int = 128
    kv_packing: int = 4
    num_blocks: int = 8
    max_seqs: int = 4


def _make_step_runner_for_layout(
    kv_layout_val: KVLayout,
    spec: _OverflowStepSpec,
) -> typing.Callable[..., jax.Array]:
    """Construct a JIT-compiled vmap step runner over PCP ranks."""
    splash_config = PCPSplashConfig(
        pcp_size=spec.pcp_size,
        interleave_size=spec.interleave_size,
        sm_scale=1.0,
        vpage_group_size=4,
        k_scale=1.0,
        v_scale=1.0,
        kv_layout=kv_layout_val,
        pcp_axis_name=pcp_stage_plan.PCP_AXIS_NAME,
    )

    @jax.jit
    def _run_step(
        q_sharded: jax.Array,
        kv_sharded: jax.Array,
        cache_sharded: jax.Array,
        metadata: PCPStageMetadata,
    ) -> jax.Array:
        """Execute one simulated prefill step across all PCP ranks."""

        def _per_rank(
            q_loc: jax.Array, kv_loc: jax.Array, cache_loc: jax.Array
        ) -> jax.Array:
            """Run Splash metadata writeback on one PCP rank."""
            _, next_cache = pcp_splash_kernel.pcp_splash_attention_from_metadata(
                q_loc, kv_loc, cache_loc, metadata, splash_config
            )
            return next_cache

        return jax.vmap(
            _per_rank,
            in_axes=(0, 0, 0),
            out_axes=0,
            axis_name=pcp_stage_plan.PCP_AXIS_NAME,
        )(q_sharded, kv_sharded, cache_sharded)

    return _run_step


def _fill_rank_step_tokens(
    buffers: tuple[np.ndarray, np.ndarray, np.ndarray],
    step_ctx: tuple[int, list[int], list[int], list[int]],
    spec: _OverflowStepSpec,
    *,
    layout: KVLayout,
) -> int:
    """Populate cur_kv_np and cache_ref for one step and return rank-0 write count."""
    cur_kv_np, cache_ref, block_tables_np = buffers
    step_idx, added, seq_so_far, q_starts = step_ctx
    cycle = spec.pcp_size * spec.interleave_size
    rank0_writes = 0
    for rank in range(spec.pcp_size):
        owner_rows: list[tuple[int, int]] = []
        for req_idx, add_len in enumerate(added):
            history_start = seq_so_far[req_idx] - add_len
            owner_rows.extend(
                (req_idx, history_start + (owner_pos - q_starts[req_idx]))
                for owner_pos in range(q_starts[req_idx], q_starts[req_idx + 1])
                if (owner_pos % cycle) // spec.interleave_size == rank
            )
        for row_cursor, (req_idx, abs_pos) in enumerate(owner_rows):
            val = float(((step_idx + 1) * 3 + req_idx + abs_pos) % 7 + 1)
            vpage = abs_pos // (spec.pcp_size * spec.page_size)
            page_rem = abs_pos % (spec.pcp_size * spec.page_size)
            cache_rank = (page_rem // spec.interleave_size) % spec.pcp_size
            page_offset = (page_rem // cycle) * spec.interleave_size + (
                page_rem % spec.interleave_size
            )
            block_id = int(block_tables_np[req_idx, vpage])
            if layout == KVLayout.HEAD_ALONG_SUBLANE:
                cur_kv_np[rank, row_cursor] = val
                cache_ref[cache_rank, block_id, page_offset] = val
            else:
                cur_kv_np[rank, :, :, :, row_cursor] = val
                cache_ref[cache_rank, block_id, :, :, :, page_offset] = val
            if step_idx == 0 and cache_rank == 0:
                rank0_writes += 1
    return rank0_writes


@pytest.mark.parametrize(
    "layout", [KVLayout.HEAD_ALONG_SUBLANE, KVLayout.SEQ_ALONG_LANE]
)
def test_packed_local_from_metadata_with_overflow_writeback(
    monkeypatch: pytest.MonkeyPatch,
    layout: KVLayout,
) -> None:
    """Verify multi-window writeback when a cache rank owns > local_tokens rows."""
    spec = _OverflowStepSpec()
    steps_added = [[53, 1, 129], [1, 3, 2], [2, 1, 1]]
    block_tables_np = np.zeros((spec.max_seqs, 2), dtype=np.int32)
    block_tables_np[0], block_tables_np[1], block_tables_np[2] = [0, 1], [2, 3], [4, 5]
    seen_desc_shapes: list[tuple[int, ...]] = []

    def _recording_write(
        kv_cache_local: jax.Array,
        captured_kv_local: jax.Array,
        segment_descriptors: jax.Array,
        num_segments: jax.Array,
        *,
        kv_layout: KVLayout = KVLayout.HEAD_ALONG_SUBLANE,
    ) -> jax.Array:
        """Record descriptor shape and execute pure JAX slot writeback."""
        seen_desc_shapes.append(tuple(int(d) for d in segment_descriptors.shape))
        return _run_pure_write_slots(
            kv_cache_local,
            captured_kv_local,
            segment_descriptors,
            num_segments,
            kv_layout=kv_layout,
        )

    monkeypatch.setattr(
        pcp_splash_kernel, "write_captured_kv_to_local_cache", _recording_write
    )
    monkeypatch.setattr(
        pcp_splash_kernel,
        "_attend_over_vpage_groups",
        lambda _kv, q_scaled_head_major, _plan, **_kwargs: jnp.zeros(
            q_scaled_head_major.shape, dtype=jnp.float32
        ),
    )
    monkeypatch.setattr(
        pcp_stage_plan,
        "_get_pcp_rank_without_axis_index",
        lambda axis_name, _pcp_size: jax.lax.axis_index(axis_name),
    )

    is_head_along_sublane = layout == KVLayout.HEAD_ALONG_SUBLANE
    cache_shape = (
        (
            spec.pcp_size,
            spec.num_blocks,
            spec.page_size,
            1,
            spec.kv_packing,
            spec.head_dim,
        )
        if is_head_along_sublane
        else (
            spec.pcp_size,
            spec.num_blocks,
            2 * spec.kv_heads,
            spec.head_dim // spec.kv_packing,
            spec.kv_packing,
            spec.page_size,
        )
    )
    cur_shape = (
        (spec.pcp_size, spec.local_tokens, 1, spec.kv_packing, spec.head_dim)
        if is_head_along_sublane
        else (
            spec.pcp_size,
            2 * spec.kv_heads,
            spec.head_dim // spec.kv_packing,
            spec.kv_packing,
            spec.local_tokens,
        )
    )
    run_step_fn = _make_step_runner_for_layout(layout, spec)
    cache_actual = jnp.full(cache_shape, -2.0, dtype=jnp.float8_e4m3fn)
    cache_ref = np.full(cache_shape, -2.0, dtype=np.float32)
    seq_so_far = [0, 0, 0]
    step0_meta: PCPStageMetadata | None = None
    step0_expected_writes: int | None = None

    for step_idx, added in enumerate(steps_added):
        q_starts = [0, *np.cumsum(added).tolist()]
        cu_q_np = np.full((spec.max_seqs + 1,), q_starts[-1], dtype=np.int32)
        cu_q_np[: len(q_starts)] = q_starts
        for req_idx, add_len in enumerate(added):
            seq_so_far[req_idx] += add_len
        kv_lens_np = np.array([*seq_so_far, 0], dtype=np.int32)
        cur_kv_np = np.zeros(cur_shape, dtype=np.float32)
        rank0_writes = _fill_rank_step_tokens(
            (cur_kv_np, cache_ref, block_tables_np),
            (step_idx, added, seq_so_far, q_starts),
            spec,
            layout=layout,
        )
        metadata = PCPStageMetadata(
            kv_lens=jnp.asarray(kv_lens_np),
            page_indices=jnp.asarray(block_tables_np.reshape(-1)),
            cu_q_lens=jnp.asarray(cu_q_np),
            distribution=jnp.asarray([0, 0, 3], dtype=jnp.int32),
        )
        if step_idx == 0:
            step0_expected_writes = rank0_writes
            step0_meta = metadata
        q_dummy = jnp.zeros(
            (
                spec.pcp_size,
                spec.local_tokens,
                spec.kv_heads,
                spec.q_per_kv,
                spec.head_dim,
            ),
            dtype=jnp.bfloat16,
        )
        cache_actual = run_step_fn(
            q_dummy,
            jnp.asarray(cur_kv_np, dtype=jnp.float8_e4m3fn),
            cache_actual,
            metadata,
        )

    expected_fp8 = np.asarray(
        jnp.asarray(cache_ref, dtype=jnp.float8_e4m3fn), dtype=np.float32
    )
    np.testing.assert_array_equal(
        np.asarray(cache_actual, dtype=np.float32), expected_fp8
    )
    assert step0_meta is not None
    assert step0_expected_writes is not None
    assert step0_expected_writes > spec.local_tokens
    step0_stage_config = PCPStageConfig(
        local_tokens=spec.local_tokens,
        local_kv_cache_num_blocks=spec.num_blocks,
        page_size=spec.page_size,
        pcp_size=spec.pcp_size,
        interleave_size=spec.interleave_size,
        vpage_group_size=4,
        kv_layout=layout,
        pcp_axis_name=pcp_stage_plan.PCP_AXIS_NAME,
    )
    step0_plan = jax.vmap(
        lambda _: pcp_stage_plan.build_pcp_local_stage_plan(
            step0_meta, config=step0_stage_config
        ),
        in_axes=0,
        out_axes=0,
        axis_name=pcp_stage_plan.PCP_AXIS_NAME,
    )(jnp.arange(spec.pcp_size, dtype=jnp.int32))
    assert int(np.asarray(step0_plan.max_writeback_count)[0]) == step0_expected_writes
    assert bool(seen_desc_shapes)
    descriptor_rows = int(step0_plan.segment_descriptors.shape[1])
    assert all(
        shape[0] == descriptor_rows and 0 < shape[1] <= spec.local_tokens
        for shape in seen_desc_shapes
    )
    assert int(jnp.max(step0_plan.num_segments)) <= seen_desc_shapes[0][1]


def test_overflow_writeback_barrier_keeps_routing_inside_while_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify compiled HLO retains opt-barrier and un-gathered KV inside while body."""
    spec = _OverflowStepSpec()
    monkeypatch.setattr(
        pcp_splash_kernel,
        "write_captured_kv_to_local_cache",
        _run_pure_write_slots,
    )
    monkeypatch.setattr(
        pcp_splash_kernel,
        "_attend_over_vpage_groups",
        lambda _kv, q_scaled_head_major, _plan, **_kwargs: jnp.zeros(
            q_scaled_head_major.shape, dtype=jnp.float32
        ),
    )
    monkeypatch.setattr(
        pcp_stage_plan,
        "_get_pcp_rank_without_axis_index",
        lambda axis_name, _pcp_size: jax.lax.axis_index(axis_name),
    )
    run_step = _make_step_runner_for_layout(KVLayout.HEAD_ALONG_SUBLANE, spec)
    q_sharded = jnp.zeros(
        (spec.pcp_size, spec.local_tokens, spec.kv_heads, spec.q_per_kv, spec.head_dim),
        dtype=jnp.bfloat16,
    )
    kv_sharded = jnp.zeros(
        (spec.pcp_size, spec.local_tokens, 1, spec.kv_packing, spec.head_dim),
        dtype=jnp.float8_e4m3fn,
    )
    cache_sharded = jnp.zeros(
        (
            spec.pcp_size,
            spec.num_blocks,
            spec.page_size,
            1,
            spec.kv_packing,
            spec.head_dim,
        ),
        dtype=jnp.float8_e4m3fn,
    )
    metadata = PCPStageMetadata(
        kv_lens=jnp.asarray([64, 0, 0, 0], dtype=jnp.int32),
        page_indices=jnp.zeros((spec.max_seqs * 2,), dtype=jnp.int32),
        cu_q_lens=jnp.asarray([0, 64, 64, 64, 64], dtype=jnp.int32),
        distribution=jnp.asarray([0, 0, 1], dtype=jnp.int32),
    )

    hlo_text = (
        run_step.lower(q_sharded, kv_sharded, cache_sharded, metadata)
        .compile()
        .as_text()
    )
    body_names = re.findall(r"while\([^)]*\).*?body=%([^\s,]+)", hlo_text)
    assert body_names, "Expected compiled overflow while loop in HLO."
    blocks = {
        blk.lstrip().split()[0].lstrip("%"): blk
        for blk in hlo_text.split("\n\n")
        if blk.strip()
    }
    bodies = [blocks[name] for name in body_names if name in blocks]
    assert any("optimization_barrier" in body for body in bodies)
    # Un-gathered current_kv_local must enter the while body behind the barrier
    # rather than being hoisted outside as a pre-gathered (pcp * local_tokens) tensor.
    gathered_rows = spec.pcp_size * spec.local_tokens
    assert all(f"[{gathered_rows}," not in body.splitlines()[0] for body in bodies)
