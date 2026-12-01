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
"""TPU multichip FP64 oracle for Splash rung-ladder fallback above 512 vpages."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.kernels.experimental.pcp_streaming_rpa.test_pallas_dual_coordinates import (
    AXIS,
    HEAD_DIM,
    INTERLEAVE_SIZE,
    PAGE_SIZE,
    PCP_SIZE,
    P,
    _pack_current_kv_rank_major,
    _pack_multi_request_queries,
    _require_tpu_devices,
)
from tests.kernels.experimental.pcp_streaming_rpa.test_ring_3slot_race_and_vmem import (
    _derived_fp64_tolerances,
    _naive_causal_attention_fp64,
    _rms,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa import (
    splash_kernel as pcp_splash_kernel,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa import (
    stage_plan as pcp_stage_plan,
)

pytestmark = [pytest.mark.tpu_test, pytest.mark.multichip]


def _pack_kv_cache_vectorized(
    k_requests: list[np.ndarray],
    v_requests: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Pack multi-request K/V history into striped local PCP pages using NumPy."""
    virtual_page_size = PCP_SIZE * PAGE_SIZE
    chunks_per_page = PAGE_SIZE // INTERLEAVE_SIZE
    pages_per_request = [
        (req.shape[0] + virtual_page_size - 1) // virtual_page_size
        for req in k_requests
    ]
    request_page_starts = np.cumsum([0, *pages_per_request[:-1]])
    total_local_pages = sum(pages_per_request)
    cache = np.zeros(
        (PCP_SIZE, total_local_pages, PAGE_SIZE, 1, 2, HEAD_DIM),
        dtype=np.float32,
    )
    block_tables = np.zeros((len(k_requests), max(pages_per_request)), dtype=np.int32)
    for req_idx, (k_req, v_req) in enumerate(zip(k_requests, v_requests, strict=True)):
        num_pages = pages_per_request[req_idx]
        req_page_start = int(request_page_starts[req_idx])
        block_tables[req_idx, :num_pages] = req_page_start + np.arange(
            num_pages, dtype=np.int32
        )
        padded_tokens = num_pages * virtual_page_size
        k_pad = np.zeros((padded_tokens, HEAD_DIM), dtype=np.float32)
        v_pad = np.zeros((padded_tokens, HEAD_DIM), dtype=np.float32)
        k_pad[: k_req.shape[0]] = k_req[:, 0, :]
        v_pad[: v_req.shape[0]] = v_req[:, 0, :]
        k_grid = k_pad.reshape(
            num_pages, chunks_per_page, PCP_SIZE, INTERLEAVE_SIZE, HEAD_DIM
        )
        v_grid = v_pad.reshape(
            num_pages, chunks_per_page, PCP_SIZE, INTERLEAVE_SIZE, HEAD_DIM
        )
        cache[:, req_page_start : req_page_start + num_pages, :, 0, 0, :] = (
            np.transpose(k_grid, (2, 0, 1, 3, 4)).reshape(
                PCP_SIZE, num_pages, PAGE_SIZE, HEAD_DIM
            )
        )
        cache[:, req_page_start : req_page_start + num_pages, :, 0, 1, :] = (
            np.transpose(v_grid, (2, 0, 1, 3, 4)).reshape(
                PCP_SIZE, num_pages, PAGE_SIZE, HEAD_DIM
            )
        )
    return (
        cache.reshape((PCP_SIZE * total_local_pages, PAGE_SIZE, 1, 2, HEAD_DIM)),
        block_tables,
    )


def _generate_long_multi_request_inputs(
    q_lens: list[int],
    kv_lens_list: list[int],
    request_absolute_starts: list[int],
    group0_cutoff_tokens: int,
    req1_rung512_cutoff: int,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
]:
    """Generate 2-request bf16-scale inputs with distinct group-0/1/4 signal."""
    rng = np.random.default_rng(2026)
    total_q = sum(q_lens)
    total_kv = sum(kv_lens_list)
    global_q = rng.normal(size=(total_q, 1, 1, HEAD_DIM)).astype(np.float32)
    global_k = rng.normal(size=(total_kv, 1, HEAD_DIM)).astype(np.float32)
    global_v = rng.normal(size=(total_kv, 1, HEAD_DIM)).astype(np.float32)

    q_requests = [global_q[: q_lens[0]], global_q[q_lens[0] :]]
    k_requests = [global_k[: kv_lens_list[0]], global_k[kv_lens_list[0] :]]
    v_requests = [global_v[: kv_lens_list[0]], global_v[kv_lens_list[0] :]]

    # Plant unit-norm keys in group 0, group 1, and group 4 (past rung 512)
    # so dropping any group moves output well beyond the FP64 RMSE tolerance.
    rng_sig = np.random.default_rng(2029)
    proto_k = rng_sig.normal(size=(HEAD_DIM,)).astype(np.float32)
    proto_k = proto_k / np.linalg.norm(proto_k) * math.sqrt(HEAD_DIM / 4.0)
    proto_v0 = np.where(np.arange(HEAD_DIM) % 2 == 0, 1.0, -1.0).astype(np.float32)
    proto_v1 = -proto_v0
    virtual_page_size = PCP_SIZE * PAGE_SIZE
    g0_pos = np.arange(0, 32, 8)
    g1_pos = group0_cutoff_tokens + np.arange(0, 128, 8)
    g4_pos = req1_rung512_cutoff + np.arange(0, virtual_page_size, 8)

    k_history_only: list[np.ndarray] = []
    v_history_only: list[np.ndarray] = []
    for req_idx in range(len(q_requests)):
        q_requests[req_idx] = (
            0.3 * q_requests[req_idx] + 0.95 * proto_k[None, None, None, :]
        ).astype(np.float32)
        k_requests[req_idx][g0_pos, 0, :] = proto_k
        v_requests[req_idx][g0_pos, 0, :] = proto_v0
        k_requests[req_idx][g1_pos, 0, :] = proto_k
        v_requests[req_idx][g1_pos, 0, :] = proto_v1
        if req_idx == 1:
            k_requests[req_idx][g4_pos, 0, :] = proto_k
            v_requests[req_idx][g4_pos, 0, :] = proto_v0
        k_hist = k_requests[req_idx].copy()
        v_hist = v_requests[req_idx].copy()
        start = request_absolute_starts[req_idx]
        k_hist[start:] = 0.0
        v_hist[start:] = 0.0
        k_history_only.append(k_hist)
        v_history_only.append(v_hist)
    return q_requests, k_requests, v_requests, k_history_only, v_history_only


@pytest.mark.usefixtures("release_jax_backend")
def test_real_pallas_rung_ladder_fallback_to_multi_group_128() -> None:
    """Verify production rung fallback (>512 vpages) and KV cache writeback."""
    devices = _require_tpu_devices()
    vpage_group_size = pcp_stage_plan.PCP_STREAMING_RPA_VPAGE_GROUP_SIZE
    virtual_page_size = PCP_SIZE * PAGE_SIZE
    q_lens = [120, 90]
    req0_vpages = 260
    req1_vpages = 256
    kv_lens_list = [req0_vpages * virtual_page_size, req1_vpages * virtual_page_size]
    max_single_rung = max(pcp_stage_plan.PCP_STREAMING_RPA_SINGLE_GROUP_RUNGS)
    req1_rung512_cutoff = (max_single_rung - req0_vpages) * virtual_page_size
    group0_cutoff_tokens = vpage_group_size * virtual_page_size
    request_absolute_starts = [
        kv_len - q_len for kv_len, q_len in zip(kv_lens_list, q_lens, strict=True)
    ]

    (
        q_requests,
        k_requests,
        v_requests,
        k_history_only,
        v_history_only,
    ) = _generate_long_multi_request_inputs(
        q_lens,
        kv_lens_list,
        request_absolute_starts,
        group0_cutoff_tokens,
        req1_rung512_cutoff,
    )
    q_packed, token_order, inverse_order = _pack_multi_request_queries(
        q_requests, [0, q_lens[0]]
    )
    kv_cache_hist, block_tables = _pack_kv_cache_vectorized(
        k_history_only, v_history_only
    )
    expected_cache_full, _ = _pack_kv_cache_vectorized(k_requests, v_requests)
    current_kv = _pack_current_kv_rank_major(
        k_requests, v_requests, request_absolute_starts, token_order
    )

    sm_scale = 1.0 / math.sqrt(HEAD_DIM)
    splash_config = pcp_splash_kernel.PCPSplashConfig(
        pcp_size=PCP_SIZE,
        interleave_size=INTERLEAVE_SIZE,
        sm_scale=sm_scale,
        vpage_group_size=vpage_group_size,
        pcp_axis_name=AXIS,
    )
    mesh = jax.sharding.Mesh(np.asarray(devices[:PCP_SIZE]), (AXIS,))

    def _local_splash(
        q_local: jax.Array,
        current_kv_local: jax.Array,
        kv_cache_local: jax.Array,
        metadata_local: pcp_stage_plan.PCPStageMetadata,
    ) -> tuple[jax.Array, jax.Array]:
        """Run production unified Splash attention on one PCP shard."""
        return pcp_splash_kernel.pcp_splash_attention_from_metadata(
            q_local,
            current_kv_local,
            kv_cache_local,
            metadata_local,
            splash_config,
        )

    mapped = jax.shard_map(
        _local_splash,
        mesh=mesh,
        in_specs=(
            P(AXIS, None, None, None),
            P(AXIS, None, None, None),
            P(AXIS, None, None, None, None),
            P(),
        ),
        out_specs=(P(AXIS, None, None, None), P(AXIS, None, None, None)),
        check_vma=False,
    )
    metadata = pcp_stage_plan.PCPStageMetadata(
        kv_lens=jnp.asarray(kv_lens_list, dtype=jnp.int32),
        page_indices=jnp.asarray(block_tables, dtype=jnp.int32),
        cu_q_lens=jnp.asarray([0, q_lens[0], sum(q_lens)], dtype=jnp.int32),
        distribution=jnp.asarray([0, 0, len(q_lens)], dtype=jnp.int32),
    )
    output, new_cache = jax.jit(mapped)(
        jnp.asarray(q_packed, dtype=jnp.bfloat16),
        jnp.asarray(current_kv, dtype=jnp.bfloat16),
        jnp.asarray(kv_cache_hist, dtype=jnp.bfloat16),
        metadata,
    )

    # Verify exact KV cache writeback parity across all local pages and ranks.
    actual_cache = np.asarray(jax.device_get(new_cache), dtype=np.float32)
    expected_cache = np.asarray(
        jnp.asarray(expected_cache_full, dtype=jnp.bfloat16), dtype=np.float32
    )
    np.testing.assert_array_equal(actual_cache, expected_cache)

    # Verify FP64 attention parity with RMSE, max_abs, and >5x negative controls.
    output_request_major = np.asarray(jax.device_get(output), dtype=np.float64)[
        inverse_order
    ]
    assert np.all(np.isfinite(output_request_major))
    q_offset = 0
    for req_idx, q_req in enumerate(q_requests):
        q_len = int(q_req.shape[0])
        start = request_absolute_starts[req_idx]
        q_f64 = np.asarray(q_req, dtype=jnp.bfloat16).astype(np.float64)[:, :, 0, :]
        k_f64 = np.asarray(k_requests[req_idx], dtype=jnp.bfloat16).astype(np.float64)
        v_f64 = np.asarray(v_requests[req_idx], dtype=jnp.bfloat16).astype(np.float64)
        expected = _naive_causal_attention_fp64(q_f64, k_f64, v_f64, start, sm_scale)
        num_kv_tiles = math.ceil(k_f64.shape[0] / pcp_splash_kernel.SPLASH_BLOCK_KV_MIN)
        tol_rmse, tol_max_abs = _derived_fp64_tolerances(
            expected, v_f64, num_kv_tiles=num_kv_tiles
        )
        actual = output_request_major[q_offset : q_offset + q_len, :, 0, :]
        assert _rms(actual - expected) <= tol_rmse
        assert float(np.max(np.abs(actual - expected))) <= tol_max_abs

        group0_only = (
            _naive_causal_attention_fp64(
                q_f64,
                k_f64[:group0_cutoff_tokens],
                v_f64[:group0_cutoff_tokens],
                start,
                sm_scale,
            )
            if req_idx == 0
            else np.zeros_like(expected)
        )
        assert _rms(actual - group0_only) > 5.0 * tol_rmse
        if req_idx == 1:
            truncated = _naive_causal_attention_fp64(
                q_f64,
                k_f64[:req1_rung512_cutoff],
                v_f64[:req1_rung512_cutoff],
                start,
                sm_scale,
            )
            assert _rms(actual - truncated) > 5.0 * tol_rmse
        q_offset += q_len
