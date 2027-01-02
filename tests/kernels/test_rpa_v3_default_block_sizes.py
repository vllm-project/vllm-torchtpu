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
"""Tests for RPA v3 default block sizes and divisibility validation (Issue #2662)."""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as rpa_v3_kernel
from vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel import (
    RpaCase,
    get_default_block_sizes,
    validate_block_sizes,
)
from vllm_torchtpu.layers.core.attention_interface import (
    sharded_ragged_paged_attention,
)


def test_validate_block_sizes_valid():
    """Verify valid block sizes in tuple or dict form pass validation."""
    # Tuple format: (bq_sz, bkv_sz, bq_csz, bkv_csz)
    validate_block_sizes((128, 1568, 64, 784), page_size=392, prefix="test")
    validate_block_sizes((256, 1024, 128, 512), page_size=16, prefix="test")

    # Dict format
    validate_block_sizes(
        {"bq_sz": 128, "bkv_sz": 1568, "bq_csz": 64, "bkv_csz": 784},
        page_size=392,
        prefix="test",
    )
    # None passes (optional)
    validate_block_sizes(None, page_size=16)


@pytest.mark.parametrize(
    "block_sizes,page_size,expected_error_match",
    [
        # bkv_sz % bkv_csz != 0 (the exact bug in #2662: 1176 % 784 != 0)
        ((128, 1176, 64, 784), 392, "bkv_sz % bkv_csz == 0"),
        # bq_sz % bq_csz != 0
        ((128, 1568, 50, 784), 392, "bq_sz % bq_csz == 0"),
        # zero-size fetch or compute block sizes must be rejected before cdiv()
        ((0, 1568, 64, 784), 392, r"0 < bq_csz <= bq_sz"),
        ((128, 0, 64, 784), 392, r"0 < bkv_csz <= bkv_sz"),
        ((128, 1568, 0, 784), 392, r"0 < bq_csz <= bq_sz"),
        ((128, 1568, 64, 0), 392, r"0 < bkv_csz <= bkv_sz"),
        # bkv_sz % page_size != 0
        ((128, 1024, 64, 512), 392, "bkv_sz=1024 must be divisible by page_size=392"),
        # bkv_csz % page_size != 0 (with bkv_sz % bkv_csz == 0, bkv_sz % page_size == 0)
        ((128, 784, 64, 196), 392, "bkv_csz=196 must be divisible"),
    ],
)
def test_validate_block_sizes_invalid(block_sizes, page_size, expected_error_match):
    """Verify invalid block sizes violate invariants and raise ValueError."""
    with pytest.raises(ValueError, match=expected_error_match):
        validate_block_sizes(block_sizes, page_size=page_size, prefix="invalid_test")


def _build_tpu_v3_test_inputs(
    page_size: int = 448, kv_len: int = 3136, q_len: int = 64
):
    """Build deterministic RPA v3 inputs with non-power-of-two page size."""
    rng = np.random.default_rng(0)
    dtype = jnp.bfloat16
    head_dim = 128
    num_kv_heads, num_q_heads = 2, 4
    pages_per_seq = 8
    total_pages = pages_per_seq
    sm_scale = head_dim**-0.5

    q = (rng.standard_normal((q_len, num_q_heads, head_dim)) * 0.5).astype(np.float32)
    hist_k = (
        rng.standard_normal((kv_len - q_len, num_kv_heads, head_dim)) * 0.5
    ).astype(np.float32)
    hist_v = (
        rng.standard_normal((kv_len - q_len, num_kv_heads, head_dim)) * 0.5
    ).astype(np.float32)
    # Give V O(1) contrast across the 2240-row v7x boundary so both an all-zero
    # output and out-of-bounds reads in the unfixed (2240, 896) loop fail atol=2e-2.
    hist_v[:2240] += 1.0
    hist_v[2240:] -= 1.0
    new_k = (rng.standard_normal((q_len, num_kv_heads, head_dim)) * 0.5).astype(
        np.float32
    )
    new_v = (rng.standard_normal((q_len, num_kv_heads, head_dim)) * 0.5).astype(
        np.float32
    ) - 1.0

    cache_shape = rpa_v3_kernel.get_kv_cache_shape(
        total_pages, page_size, num_kv_heads, head_dim, dtype
    )
    merged_hist = np.asarray(
        rpa_v3_kernel.merge_kv(
            jnp.asarray(hist_k, dtype), jnp.asarray(hist_v, dtype)
        ).astype(np.float32)
    )
    cache_np = np.zeros(cache_shape, np.float32)
    flat = cache_np.reshape(total_pages * page_size, *cache_shape[2:])
    flat[: kv_len - q_len] = merged_hist
    cache_np = flat.reshape(cache_shape)

    return dict(
        q=q,
        k=new_k,
        v=new_v,
        cache_np=cache_np,
        kv_lens=jnp.array([kv_len], jnp.int32),
        page_indices=jnp.arange(pages_per_seq, dtype=jnp.int32),
        cu_q_lens=jnp.array([0, q_len], jnp.int32),
        distribution=jnp.array([0, 0, 1], jnp.int32),
        sm_scale=sm_scale,
        dtype=dtype,
    )


@pytest.mark.tpu_test
def test_rpa_v3_non_power_of_two_page_size_kernel_parity():
    """Verify RPA v3 Pallas compute loop matches ref for page_size=448."""
    try:
        backend = jax.default_backend()
    except Exception as exc:
        pytest.fail(f"JAX TPU backend failed to initialize: {exc}")
    if backend != "tpu":
        pytest.skip(f"Requires TPU backend, found {backend!r}.")

    inputs = _build_tpu_v3_test_inputs(page_size=448, kv_len=3136, q_len=64)
    dtype = inputs["dtype"]

    ref_out, ref_cache = rpa_v3_kernel.ref_ragged_paged_attention(
        jnp.asarray(inputs["q"], dtype),
        jnp.asarray(inputs["k"], dtype),
        jnp.asarray(inputs["v"], dtype),
        jnp.asarray(inputs["cache_np"], dtype),
        inputs["kv_lens"],
        inputs["page_indices"],
        inputs["cu_q_lens"],
        inputs["distribution"],
        sm_scale=inputs["sm_scale"],
    )
    out, cache = rpa_v3_kernel.ragged_paged_attention(
        jnp.asarray(inputs["q"], dtype),
        jnp.asarray(inputs["k"], dtype),
        jnp.asarray(inputs["v"], dtype),
        jnp.asarray(inputs["cache_np"], dtype),
        inputs["kv_lens"],
        inputs["page_indices"],
        inputs["cu_q_lens"],
        inputs["distribution"],
        sm_scale=inputs["sm_scale"],
    )

    np.testing.assert_allclose(
        np.asarray(out.astype(jnp.float32)),
        np.asarray(ref_out.astype(jnp.float32)),
        atol=2e-2,
        rtol=2e-2,
    )
    np.testing.assert_allclose(
        np.asarray(cache.astype(jnp.float32)),
        np.asarray(ref_cache.astype(jnp.float32)),
        atol=2e-2,
        rtol=2e-2,
    )


def test_get_default_block_sizes_regression_issue_2662():
    """Regression test for Issue #2662: Qwen3.5-27B at TP=8 on TPU v6e (page_size=392).

    Previously, get_default_block_sizes independently aligned bkv_sz to 392 (= 1176)
    and bkv_csz to 392 (= 784), resulting in 1176 % 784 = 392 != 0.
    With the fix, bkv_sz is aligned to bkv_csz (= 1568), satisfying 1568 % 784 == 0.
    """
    with patch(
        "vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel.get_tpu_version",
        return_value=6,
    ):
        res = get_default_block_sizes(
            q_dtype=jnp.bfloat16,
            kv_dtype=jnp.bfloat16,
            actual_num_q_heads=6,
            actual_num_kv_heads=1,
            head_dim=256,
            page_size=392,
            max_num_tokens=131072,
            max_num_seqs=64,
            pages_per_seq=335,
            case=RpaCase.MIXED,
        )
        assert res["bkv_csz"] == 784
        assert res["bkv_sz"] == 1568
        assert res["bkv_sz"] % res["bkv_csz"] == 0
        assert res["bkv_sz"] % 392 == 0
        assert res["bkv_csz"] % 392 == 0
        assert res["bq_sz"] % res["bq_csz"] == 0


@pytest.mark.parametrize("tpu_version", [5, 6, 7])
@pytest.mark.parametrize(
    "page_size",
    [16, 32, 64, 128, 256, 392, 400, 448, 512, 784],
)
@pytest.mark.parametrize("pages_per_seq", [1, 3, 13, 500])
@pytest.mark.parametrize("case", [RpaCase.MIXED, RpaCase.PREFILL, RpaCase.DECODE])
def test_get_default_block_sizes_divisibility_invariants(
    tpu_version, page_size, pages_per_seq, case
):
    """Ensure divisibility invariants hold across TPU versions, page sizes,
    sequence capacities (`max_kv`), and cases.
    """
    with patch(
        "vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel.get_tpu_version",
        return_value=tpu_version,
    ):
        res = get_default_block_sizes(
            q_dtype=jnp.bfloat16,
            kv_dtype=jnp.bfloat16,
            actual_num_q_heads=8,
            actual_num_kv_heads=2,
            head_dim=256,
            page_size=page_size,
            max_num_tokens=16384,
            max_num_seqs=32,
            pages_per_seq=pages_per_seq,
            case=case,
        )
        assert res["bkv_csz"] > 0
        assert res["bkv_sz"] >= res["bkv_csz"]
        assert res["bkv_sz"] % res["bkv_csz"] == 0
        assert res["bkv_sz"] % page_size == 0
        assert res["bkv_csz"] % page_size == 0
        assert res["bq_csz"] > 0
        assert res["bq_sz"] % res["bq_csz"] == 0
        assert res["bq_csz"] <= res["bq_sz"]


@pytest.mark.parametrize("tpu_version", [5, 6])
def test_get_default_block_sizes_power_of_two_parity(tpu_version):
    """Verify that power-of-two page sizes retain identical behavior to baseline."""
    with patch(
        "vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel.get_tpu_version",
        return_value=tpu_version,
    ):
        for ps in [16, 32, 64, 128, 256, 512]:
            res = get_default_block_sizes(
                q_dtype=jnp.bfloat16,
                kv_dtype=jnp.bfloat16,
                actual_num_q_heads=8,
                actual_num_kv_heads=2,
                head_dim=256,
                page_size=ps,
                max_num_tokens=16384,
                max_num_seqs=32,
                pages_per_seq=500,
                case=RpaCase.MIXED,
            )
            assert res["bkv_sz"] == 1024
            assert res["bkv_csz"] == 512


def test_get_default_block_sizes_v7_small_max_kv_alignment():
    """Verify v7 small-`max_kv` path aligns `bkv_sz` cleanly to `bkv_csz`."""
    with patch(
        "vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel.get_tpu_version",
        return_value=7,
    ):
        # max_kv = 13 * 128 = 1664 -> bkv_csz = 512, bkv_sz aligns up to 2048
        res = get_default_block_sizes(
            q_dtype=jnp.bfloat16,
            kv_dtype=jnp.bfloat16,
            actual_num_q_heads=8,
            actual_num_kv_heads=2,
            head_dim=256,
            page_size=128,
            max_num_tokens=16384,
            max_num_seqs=32,
            pages_per_seq=13,
            case=RpaCase.MIXED,
        )
        assert res["bkv_csz"] == 512
        assert res["bkv_sz"] == 2048
        assert res["bkv_sz"] % res["bkv_csz"] == 0


@pytest.mark.parametrize("page_size", [16, 32, 64, 128, 256, 392, 400, 448, 512, 784])
@pytest.mark.parametrize("kv_block_cap", [256, 512, 1024, 1176, 1200, 1500, 2048])
def test_speculative_decoding_draft_cap_divisibility(page_size, kv_block_cap):
    """Verify sharded_ragged_paged_attention draft capping preserves validity."""
    captured: dict[str, tuple[int, int, int, int]] = {}

    def stub_rpa(q, k, v, kv_cache, *args, **kwargs):
        for key in ("d_block_sizes", "m_block_sizes", "p_block_sizes"):
            assert key in kwargs
            captured[key] = kwargs[key]
        return q, kv_cache

    q = jnp.zeros((16, 8, 256), jnp.bfloat16)
    k = jnp.zeros((16, 2, 256), jnp.bfloat16)
    v = jnp.zeros((16, 2, 256), jnp.bfloat16)
    kv_cache = jnp.zeros((1, page_size, 2, 2, 256), jnp.bfloat16)
    kv_lens = jnp.zeros((32,), jnp.int32)
    page_indices = jnp.zeros((32 * 500,), jnp.int32)
    cu_q_lens = jnp.zeros((33,), jnp.int32)
    distribution = jnp.zeros((3,), jnp.int32)

    with patch(
        "vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel.get_tpu_version",
        return_value=6,
    ):
        sharded_ragged_paged_attention(
            mesh=None,  # type: ignore[arg-type]
            q=q,
            k=k,
            v=v,
            kv_cache=kv_cache,
            kv_lens=kv_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            attention_sink=None,
            sm_scale=1.0,
            attention_chunk_size=128,
            rpa_func=stub_rpa,
            shard=False,
            chunk_prefill_size=2048,
            kv_block_cap=kv_block_cap,
        )

    cap_tokens = max(page_size, (kv_block_cap // page_size) * page_size)
    for key in ("d_block_sizes", "m_block_sizes", "p_block_sizes"):
        bs = captured[key]
        validate_block_sizes(bs, page_size=page_size, prefix=key)
        _, bkv_sz, _, bkv_csz = bs
        assert bkv_sz <= cap_tokens
        assert bkv_csz <= cap_tokens
        assert bkv_sz % bkv_csz == 0
        assert bkv_sz % page_size == 0
        assert bkv_csz % page_size == 0
