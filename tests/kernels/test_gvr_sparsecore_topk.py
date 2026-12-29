# Copyright contributors to the vLLM project
# Adapted from sgl-project/sglang-torchtpu (Apache-2.0).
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
"""Unit tests for the SparseCore Top-K kernel."""

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v41.index_selection.gvr_sparsecore_topk import (
    _ordered_bits,
    _ordered_u32_to_f32,
    _vmem_usage_bytes,
    is_supported,
    sparsecore_topk,
)
from vllm_torchtpu.kernels.scheduling_groups import reserve_scheduling_group_ids

_CANONICAL_QNAN_U32 = np.uint32(0x7FC00000)


def _cpu_ordered_u32(values_f32: np.ndarray) -> np.ndarray:
    """Reference order-preserving uint32 key for float32 arrays."""
    bits = values_f32.view(np.uint32)
    sign = (bits.view(np.int32) >> 31).view(np.uint32)
    ordered = bits ^ (sign | np.uint32(0x80000000))
    is_nan = (ordered > np.uint32(0xFF800000)) | (ordered < np.uint32(0x007FFFFF))
    ordered = np.where(is_nan, np.uint32(0x00000000), ordered)
    return np.where(ordered == np.uint32(0x7FFFFFFF), np.uint32(0x80000000), ordered)


def _canonical_f32_u32(values_f32: np.ndarray) -> np.ndarray:
    """Canonical float32 bit pattern after NaN/-0.0 normalization."""
    bits = values_f32.view(np.uint32)
    bits = np.where(bits == np.uint32(0x80000000), np.uint32(0x00000000), bits)
    is_nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    return np.where(is_nan, _CANONICAL_QNAN_U32, bits)


def _stable_topk_row_ref(
    row_scores: np.ndarray,
    valid_len: int,
    k: int,
    *,
    exclude_neg_inf: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact CPU stable Top-K in ascending physical column order."""
    length = min(max(int(valid_len), 0), row_scores.shape[0])
    out_ids = np.full((k,), -1, dtype=np.int32)
    out_vals = np.full((k,), -np.inf, dtype=np.float32)
    if length == 0:
        return out_vals, out_ids

    prefix = row_scores[:length]
    keys = _cpu_ordered_u32(prefix)
    if exclude_neg_inf:
        eligible = np.flatnonzero(keys >= np.uint32(0x00800000)).astype(np.int32)
    else:
        eligible = np.arange(length, dtype=np.int32)
    if eligible.size == 0:
        return out_vals, out_ids

    elig_keys = keys[eligible]
    # lexsort sorts ascending by last key: primary ~elig_keys (descending score),
    # secondary eligible (ascending column index for ties).
    rank_order = np.lexsort((eligible, ~elig_keys))[:k]
    winners = np.sort(eligible[rank_order]).astype(np.int32)
    n = winners.size
    out_ids[:n] = winners
    out_vals[:n] = prefix[winners]
    return out_vals, out_ids


def _stable_topk_batch_ref(
    scores: np.ndarray,
    valid_lengths: np.ndarray | None,
    k: int,
    *,
    exclude_neg_inf: bool,
) -> tuple[np.ndarray, np.ndarray]:
    rows, width = scores.shape
    lengths = (
        np.full((rows,), width, dtype=np.int32)
        if valid_lengths is None
        else valid_lengths.reshape(-1)
    )
    ref_pairs = [
        _stable_topk_row_ref(
            scores[r], int(lengths[r]), k, exclude_neg_inf=exclude_neg_inf
        )
        for r in range(rows)
    ]
    ref_vals = np.stack([p[0] for p in ref_pairs], axis=0)
    ref_ids = np.stack([p[1] for p in ref_pairs], axis=0)
    return ref_vals, ref_ids


def _make_distribution(
    distribution: str, rows: int, width: int, seed: int = 17, *, k: int = 2048
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scores = rng.normal(size=(rows, width)).astype(np.float32)
    if distribution == "ascending":
        scores[:] = np.arange(width, dtype=np.float32)
    elif distribution == "descending":
        scores[:] = -np.arange(width, dtype=np.float32)
    elif distribution == "all_equal":
        scores[:] = np.float32(1.25)
    elif distribution == "all_equal_nonpow2":
        # Non-zero low mantissa byte (0x3DCCCCCD) exercises exact 32-bit tie detection.
        scores[:] = np.float32(0.1)
    elif distribution == "heavy_ties":
        scores[:] = (np.arange(width) // 4096) % 7
    elif distribution == "heavy_pos_inf":
        scores[:, ::2] = np.inf
    elif distribution == "zero_with_subnormals":
        # Massive ±0.0 ties plus late positive subnormals for FTZ-safe >0 filtering.
        scores[:] = np.float32(0.0)
        scores[:, ::3] = np.float32(-0.0)
        subnormals = np.arange(1, 257, dtype=np.uint32).view(np.float32)
        scores[:, width - 256 :] = subnormals[None, :]
    elif distribution == "shifted_relu":
        scores = np.maximum(scores - np.float32(1.0), np.float32(0.0))
    elif distribution == "relu_sparse":
        mask = rng.random(size=(rows, width)) < 0.02
        scores = np.where(mask, np.abs(scores) + 0.1, -np.inf).astype(np.float32)
    elif distribution == "sink_plus_local":
        scores = (rng.normal(size=(rows, width)) * 0.25 - 5.0).astype(np.float32)
        scores[:, :32] = 25.0 + rng.normal(size=(rows, 32)).astype(np.float32)
        tail = min(2048, width // 4)
        scores[:, width - tail :] = 6.0 + rng.normal(size=(rows, tail)).astype(
            np.float32
        )
    elif distribution == "needle_in_haystack":
        scores = rng.uniform(-10.0, 0.0, size=(rows, width)).astype(np.float32)
        start = min(max(width // 7, 1024), max(0, width - 3000))
        scores[:, start : start + 2200] = rng.uniform(
            5.0, 10.0, size=(rows, 2200)
        ).astype(np.float32)
    elif distribution == "narrow_bf16_collision":
        base = np.float32(1.0).view(np.uint32)
        low_bits = rng.integers(0, 65536, size=(rows, width), dtype=np.uint32)
        scores = (base | low_bits).view(np.float32)
    elif distribution == "signed_zero":
        scores[:] = np.float32(0.0)
        scores[:, ::2] = np.float32(-0.0)
    elif distribution == "with_neg_inf":
        scores[:, ::3] = -np.inf
        scores[0] = -np.inf
    elif distribution == "with_pos_inf":
        scores[:, :5] = np.inf
        scores[:, 100::500] = np.inf
        scores[:, 101::500] = -np.inf
    elif distribution == "with_nans":
        scores[:, ::11] = np.nan
        scores[:, 1::13] = -np.nan
        scores[:, ::17] = -np.inf
        scores[:, 7] = np.inf
    elif distribution == "all_neg_inf":
        scores[:] = -np.inf
    elif distribution == "all_nan":
        scores[:] = np.nan
    elif distribution == "heavy_tail_pareto":
        scores = np.minimum(
            np.maximum(rng.random((rows, width), dtype=np.float32), np.float32(1e-4))
            ** np.float32(-0.6),
            np.float32(1e6),
        )
    elif distribution == "prefix_sink_512":
        scores = rng.uniform(0.0, 0.5, size=(rows, width)).astype(np.float32)
        sink = min(512, width)
        scores[:, :sink] = rng.uniform(500.0, 510.0, size=(rows, sink)).astype(
            np.float32
        )
    elif distribution == "local_burst_25k":
        scores = rng.uniform(0.0, 0.5, size=(rows, width)).astype(np.float32)
        burst = min(25000, max(1, width // 3))
        start = min(width // 2, width - burst)
        scores[:, start : start + burst] = rng.uniform(
            20.0, 21.0, size=(rows, burst)
        ).astype(np.float32)
    elif distribution == "midpoint_hidden_peak":
        scores = rng.uniform(-1.0, 0.0, size=(rows, width)).astype(np.float32)
        burst = min(max(2 * k, 18000), max(1, width // 5))
        start = min(max(0, width // 4 - burst // 2), width - burst)
        scores[:, start : start + burst] = rng.uniform(
            10.0, 12.0, size=(rows, burst)
        ).astype(np.float32)
    elif distribution == "midpoint_only_winners":
        # Winners stay < k and inside 4-strata midpoints to stress overestimation.
        scores = rng.uniform(-5.0, -1.0, size=(rows, width)).astype(np.float32)
        stratum = max(1, width // 4)
        eff_slice = min(2048, stratum)
        mid_pad = (stratum - eff_slice) // 2
        target = max(1, min(k - 1 if k > 1 else 1, width // 2))
        per_win = max(1, target // 4)
        placed = 0
        for s in range(4):
            start = ((s * stratum + mid_pad) // 128) * 128
            take = min(max(0, width - start), eff_slice, per_win, target - placed)
            if take > 0:
                scores[:, start : start + take] = rng.uniform(
                    10.0, 12.0, size=(rows, take)
                ).astype(np.float32)
                placed += take
    elif distribution in ("odd_period_127", "gvr_guard_plateau"):
        high_step = 127 if distribution == "odd_period_127" else 128
        row = np.zeros(width, dtype=np.float32)
        row[::8] = np.float32(1.0)
        row[::high_step] = np.float32(3.0)
        scores[:] = row
    elif distribution == "relu_sparse_995":
        scores = np.zeros((rows, width), dtype=np.float32)
        pos_cnt = max(1, width // 200)
        for row in range(rows):
            idx = rng.choice(width, size=pos_cnt, replace=False)
            scores[row, idx] = rng.uniform(0.5, 2.5, size=pos_cnt).astype(np.float32)
    elif distribution == "tie_30pct":
        scores = rng.uniform(-2.0, -1.0, size=(rows, width)).astype(np.float32)
        tie_cnt = max(1, (width * 3) // 10)
        scores[:, :tie_cnt] = np.float32(0.0)
        above = min(512, max(1, k // 2), max(1, width // 256), width - tie_cnt)
        if above > 0:
            scores[:, tie_cnt : tie_cnt + above] = rng.uniform(
                1.0, 2.0, size=(rows, above)
            ).astype(np.float32)
    elif distribution == "zero_prefix":
        scores = np.zeros((rows, width), dtype=np.float32)
        tail = min(1500, max(1, width // 8))
        scores[:, width - tail :] = rng.normal(size=(rows, tail)).astype(np.float32)
    elif distribution == "few_above":
        scores = np.zeros((rows, width), dtype=np.float32)
        count = max(1, min(k // 3 if k >= 3 else 1, width))
        for row in range(rows):
            scores[row, rng.choice(width, size=count, replace=False)] = np.float32(1.0)
    elif distribution == "span_overflow":
        scores = rng.uniform(0.0, 0.5, size=(rows, width)).astype(np.float32)
        scores[:, ::8] = np.float32(-3e38)
        scores[:, 1::8] = np.float32(3e38)
    elif distribution == "dual_extreme":
        scores = rng.uniform(0.0, 0.5, size=(rows, width)).astype(np.float32)
        scores[:, : min(32, width)] = np.float32(1e6)
        if width > 32:
            scores[:, 32::16] = np.float32(-1e6)
    elif distribution == "neg_outlier":
        scores = rng.uniform(0.0, 0.5, size=(rows, width)).astype(np.float32)
        scores[:, ::16] = np.float32(-1e6)
    elif distribution == "neginf_kth_tie":
        scores = np.full((rows, width), np.float32(-np.inf), dtype=np.float32)
        finite = max(0, min(width, k - 100))
        if finite > 0:
            scores[:, :finite] = rng.normal(size=(rows, finite)).astype(np.float32)
    elif distribution != "normal":
        raise ValueError(f"Unknown distribution: {distribution}")
    return scores


def _assert_topk_exact(
    actual_ids: np.ndarray,
    actual_vals: np.ndarray | None,
    scores_np: np.ndarray,
    lengths_np: np.ndarray | None,
    k: int,
    *,
    exclude_neg_inf: bool,
) -> None:
    ref_vals, ref_ids = _stable_topk_batch_ref(
        scores_np, lengths_np, k, exclude_neg_inf=exclude_neg_inf
    )
    np.testing.assert_array_equal(actual_ids, ref_ids)
    if actual_vals is not None:
        np.testing.assert_array_equal(
            _canonical_f32_u32(actual_vals),
            _canonical_f32_u32(ref_vals),
        )


def test_ordered_bits_roundtrip_and_total_order():
    specials = np.array(
        [
            -np.nan,
            np.nan,
            np.uint32(0x7FC01234).view(np.float32),
            -np.inf,
            -3.4e38,
            -1.0,
            -1e-30,
            np.float32(-0.0),
            np.float32(0.0),
            1e-30,
            1.0,
            3.4e38,
            np.inf,
        ],
        dtype=np.float32,
    )
    bits = np.asarray(_ordered_bits(jnp.asarray(specials)))
    # NaNs tie at 0 (< -inf), strictly monotonic thereafter with -0.0 == +0.0.
    assert bits[0] == bits[1] == bits[2] == np.uint32(0)
    assert bits[7] == bits[8] == np.uint32(0x80000000)
    assert np.all(np.diff(bits[2:8].astype(np.int64)) > 0)
    assert np.all(np.diff(bits[8:].astype(np.int64)) > 0)

    roundtrip = np.asarray(_ordered_u32_to_f32(jnp.asarray(bits)))
    np.testing.assert_array_equal(
        roundtrip.view(np.uint32),
        _canonical_f32_u32(specials),
    )


@pytest.mark.parametrize(
    "width,k,return_values,expected_max_bytes",
    [
        (16384, 512, False, 384 * 1024),
        (1048576, 512, False, 384 * 1024),
        (1048576, 2048, False, 384 * 1024),
        (1048576, 4096, False, 384 * 1024),
        (1048576, 4096, True, 384 * 1024),
    ],
)
def test_vmem_budget_within_headroom(width, k, return_values, expected_max_bytes):
    used, _ = _vmem_usage_bytes(width, k, return_values=return_values)
    assert used <= expected_max_bytes


@pytest.mark.parametrize(
    "width,k", [(1000, 1), (1000, 17), (2048, 100), (16384, 512), (16384, 2048)]
)
@pytest.mark.parametrize("exclude_neg_inf", [False, True])
@pytest.mark.parametrize("return_values", [False, True])
@pytest.mark.tpu_test
def test_short_resident_exact(width, k, exclude_neg_inf, return_values):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    info = pltpu.get_tpu_info()
    if info.sparse_core is None:
        pytest.skip("SparseCore selection requires TPU with SparseCore")
    assert is_supported(width, k, return_values=return_values)
    rows = 35
    scores_np = _make_distribution("with_nans", rows, width, seed=21)
    lengths_np = np.resize(
        np.array(
            [0, 1, max(1, k - 1), k, k + 1, width // 2, width - 1, width], np.int32
        ),
        rows,
    )
    out = sparsecore_topk(
        jnp.asarray(scores_np),
        k=k,
        valid_lengths=jnp.asarray(lengths_np),
        exclude_neg_inf=exclude_neg_inf,
        return_values=return_values,
    )
    actual_vals, actual_ids = (
        (np.asarray(out[0]), np.asarray(out[1]))
        if return_values
        else (None, np.asarray(out))
    )
    _assert_topk_exact(
        actual_ids,
        actual_vals,
        scores_np,
        lengths_np,
        k,
        exclude_neg_inf=exclude_neg_inf,
    )


@pytest.mark.parametrize("width,k", [(20000, 512), (24576, 512), (32768, 2048)])
@pytest.mark.parametrize(
    "distribution",
    [
        "normal",
        "shifted_relu",
        "all_equal_nonpow2",
        "heavy_pos_inf",
        "zero_with_subnormals",
        "with_nans",
        "all_neg_inf",
    ],
)
@pytest.mark.parametrize("exclude_neg_inf", [False, True])
@pytest.mark.tpu_test
def test_mid_width_exact(width, k, distribution, exclude_neg_inf):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    info = pltpu.get_tpu_info()
    if info.sparse_core is None:
        pytest.skip("SparseCore selection requires TPU with SparseCore")
    rows = 35
    scores_np = _make_distribution(distribution, rows, width, seed=29)
    lengths_np = np.resize(
        np.array(
            [0, 1, k, 16384, 16385, width - 512, width - 1, width], dtype=np.int32
        ),
        rows,
    )
    out_vals, out_ids = sparsecore_topk(
        jnp.asarray(scores_np),
        k=k,
        valid_lengths=jnp.asarray(lengths_np),
        exclude_neg_inf=exclude_neg_inf,
        return_values=True,
    )
    _assert_topk_exact(
        np.asarray(out_ids),
        np.asarray(out_vals),
        scores_np,
        lengths_np,
        k,
        exclude_neg_inf=exclude_neg_inf,
    )


@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize(
    "distribution",
    [
        "normal",
        "shifted_relu",
        "relu_sparse",
        "sink_plus_local",
        "needle_in_haystack",
        "ascending",
        "descending",
        "all_equal",
        "all_equal_nonpow2",
        "heavy_ties",
        "heavy_pos_inf",
        "zero_with_subnormals",
        "narrow_bf16_collision",
        "signed_zero",
        "with_neg_inf",
        "with_pos_inf",
        "with_nans",
        "all_neg_inf",
        "all_nan",
        "heavy_tail_pareto",
        "prefix_sink_512",
        "local_burst_25k",
        "midpoint_hidden_peak",
        "midpoint_only_winners",
        "odd_period_127",
        "gvr_guard_plateau",
        "relu_sparse_995",
        "tie_30pct",
        "zero_prefix",
        "few_above",
        "span_overflow",
        "dual_extreme",
        "neg_outlier",
        "neginf_kth_tie",
    ],
)
@pytest.mark.parametrize("exclude_neg_inf", [False, True])
@pytest.mark.tpu_test
def test_wide_64k_distributions(k, distribution, exclude_neg_inf):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    info = pltpu.get_tpu_info()
    if info.sparse_core is None:
        pytest.skip("SparseCore selection requires TPU with SparseCore")
    rows, width = 32, 65536
    scores_np = _make_distribution(distribution, rows, width, seed=17, k=k)
    out_vals, out_ids = sparsecore_topk(
        jnp.asarray(scores_np),
        k=k,
        valid_lengths=None,
        exclude_neg_inf=exclude_neg_inf,
        return_values=True,
    )
    _assert_topk_exact(
        np.asarray(out_ids),
        np.asarray(out_vals),
        scores_np,
        None,
        k,
        exclude_neg_inf=exclude_neg_inf,
    )


@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize(
    "distribution", ["normal", "heavy_ties", "with_nans", "all_neg_inf"]
)
@pytest.mark.parametrize("exclude_neg_inf", [False, True])
@pytest.mark.tpu_test
def test_wide_unaligned_distributions(k, distribution, exclude_neg_inf):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    info = pltpu.get_tpu_info()
    if info.sparse_core is None:
        pytest.skip("SparseCore selection requires TPU with SparseCore")
    rows, width = 32, 65408
    scores_np = _make_distribution(distribution, rows, width, seed=17)
    out = sparsecore_topk(
        jnp.asarray(scores_np),
        k=k,
        valid_lengths=None,
        exclude_neg_inf=exclude_neg_inf,
        return_values=False,
    )
    _assert_topk_exact(
        np.asarray(out),
        None,
        scores_np,
        None,
        k,
        exclude_neg_inf=exclude_neg_inf,
    )


@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize(
    "distribution",
    [
        "normal",
        "shifted_relu",
        "relu_sparse",
        "sink_plus_local",
        "needle_in_haystack",
        "heavy_ties",
        "narrow_bf16_collision",
        "with_nans",
        "all_neg_inf",
    ],
)
@pytest.mark.parametrize("exclude_neg_inf", [False, True])
@pytest.mark.tpu_test
def test_1m_distributions(k, distribution, exclude_neg_inf):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    info = pltpu.get_tpu_info()
    if info.sparse_core is None:
        pytest.skip("SparseCore selection requires TPU with SparseCore")
    rows, width = 32, 1048576
    scores_np = _make_distribution(distribution, rows, width, seed=17)
    return_values = distribution in ("with_nans", "normal")
    out = sparsecore_topk(
        jnp.asarray(scores_np),
        k=k,
        valid_lengths=None,
        exclude_neg_inf=exclude_neg_inf,
        return_values=return_values,
    )
    actual_vals, actual_ids = (
        (np.asarray(out[0]), np.asarray(out[1]))
        if return_values
        else (None, np.asarray(out))
    )
    _assert_topk_exact(
        actual_ids,
        actual_vals,
        scores_np,
        None,
        k,
        exclude_neg_inf=exclude_neg_inf,
    )


@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize("exclude_neg_inf", [False, True])
@pytest.mark.parametrize("return_values", [False, True])
@pytest.mark.tpu_test
def test_1m_dynamic_valid_lengths(k, exclude_neg_inf, return_values):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    info = pltpu.get_tpu_info()
    if info.sparse_core is None:
        pytest.skip("SparseCore selection requires TPU with SparseCore")
    rows, width = 37, 1048576
    scores_np = _make_distribution("with_nans", rows, width, seed=43)
    sample_lens = [
        0,
        1,
        k - 1,
        k,
        k + 1,
        4095,
        4096,
        4097,
        16383,
        16384,
        16385,
        32769,
        100000,
        524289,
        width - 1,
        width,
    ]
    lengths_np = np.resize(np.array(sample_lens, dtype=np.int32), rows)
    out = sparsecore_topk(
        jnp.asarray(scores_np),
        k=k,
        valid_lengths=jnp.asarray(lengths_np),
        exclude_neg_inf=exclude_neg_inf,
        return_values=return_values,
    )
    actual_vals, actual_ids = (
        (np.asarray(out[0]), np.asarray(out[1]))
        if return_values
        else (None, np.asarray(out))
    )
    _assert_topk_exact(
        actual_ids,
        actual_vals,
        scores_np,
        lengths_np,
        k,
        exclude_neg_inf=exclude_neg_inf,
    )


@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("width", [131072, 1048576])
@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize("with_lengths", [False, True])
@pytest.mark.parametrize("exclude_neg_inf", [False, True])
@pytest.mark.tpu_test
def test_small_batch_long_context(rows, width, k, with_lengths, exclude_neg_inf):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    info = pltpu.get_tpu_info()
    if info.sparse_core is None:
        pytest.skip("SparseCore selection requires TPU with SparseCore")
    scores_np = _make_distribution("with_nans", rows, width, seed=91)
    lengths_np = (
        np.resize(
            np.array([0, 777, 16385, width // 2 + 123, width], dtype=np.int32), rows
        )
        if with_lengths
        else None
    )
    lengths_jax = None if lengths_np is None else jnp.asarray(lengths_np)
    out_vals, out_ids = sparsecore_topk(
        jnp.asarray(scores_np),
        k=k,
        valid_lengths=lengths_jax,
        exclude_neg_inf=exclude_neg_inf,
        return_values=True,
    )
    _assert_topk_exact(
        np.asarray(out_ids),
        np.asarray(out_vals),
        scores_np,
        lengths_np,
        k,
        exclude_neg_inf=exclude_neg_inf,
    )


@pytest.mark.tpu_test
def test_bf16_input_and_scheduling_group():
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    info = pltpu.get_tpu_info()
    if info.sparse_core is None:
        pytest.skip("SparseCore selection requires TPU with SparseCore")
    rows, width, k = 16, 65536, 512
    rng = np.random.default_rng(7)
    scores_bf16 = jnp.asarray(
        rng.normal(size=(rows, width)).astype(np.float32), dtype=jnp.bfloat16
    )
    group = reserve_scheduling_group_ids(1)

    @jax.jit
    def fn(x):
        return sparsecore_topk(x, k=k, scheduling_group_id=group)

    ids = np.asarray(fn(scores_bf16))
    _assert_topk_exact(
        ids,
        None,
        np.asarray(scores_bf16.astype(jnp.float32)),
        None,
        k,
        exclude_neg_inf=False,
    )


@pytest.mark.parametrize("with_lengths", [True, False])
@pytest.mark.tpu_test
def test_inside_fori_loop(with_lengths):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    info = pltpu.get_tpu_info()
    if info.sparse_core is None:
        pytest.skip("SparseCore selection requires TPU with SparseCore")
    tiles, tile_rows, width, k = 2, 16, 65536, 512
    rows = tiles * tile_rows
    rng = np.random.default_rng(29)
    scores = jnp.asarray(rng.normal(size=(rows, width)).astype(np.float32))
    lengths = jnp.asarray(rng.integers(k + 1, width + 1, size=(rows,), dtype=np.int32))

    def run_tile(tile_scores, tile_lengths):
        return sparsecore_topk(
            tile_scores,
            k=k,
            valid_lengths=tile_lengths if with_lengths else None,
            exclude_neg_inf=True,
        )

    @jax.jit
    def run_looped(all_scores, all_lengths):
        init = jnp.full((rows, k), -1, jnp.int32)

        def body(tile, out):
            start = tile * tile_rows
            selected = run_tile(
                jax.lax.dynamic_slice_in_dim(all_scores, start, tile_rows),
                jax.lax.dynamic_slice_in_dim(all_lengths, start, tile_rows),
            )
            return jax.lax.dynamic_update_slice_in_dim(out, selected, start, axis=0)

        return jax.lax.fori_loop(0, tiles, body, init)

    looped = np.asarray(run_looped(scores, lengths))
    direct = np.asarray(run_tile(scores, lengths))
    np.testing.assert_array_equal(looped, direct)


@pytest.mark.parametrize(
    "distribution",
    [
        "midpoint_hidden_peak",
        "midpoint_only_winners",
        "prefix_sink_512",
        "local_burst_25k",
        "odd_period_127",
        "gvr_guard_plateau",
        "relu_sparse_995",
        "tie_30pct",
        "zero_prefix",
        "few_above",
    ],
)
@pytest.mark.parametrize("width", [131072, 1048576])
@pytest.mark.tpu_test
def test_adversarial_sampling_wide(distribution, width):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    info = pltpu.get_tpu_info()
    if info.sparse_core is None:
        pytest.skip("SparseCore selection requires TPU with SparseCore")
    rows, k = 32, 2048
    scores_np = _make_distribution(distribution, rows, width, seed=17, k=k)
    out_vals, out_ids = sparsecore_topk(
        jnp.asarray(scores_np),
        k=k,
        exclude_neg_inf=True,
        return_values=True,
    )
    _assert_topk_exact(
        np.asarray(out_ids),
        np.asarray(out_vals),
        scores_np,
        None,
        k,
        exclude_neg_inf=True,
    )


@pytest.mark.tpu_test
def test_deterministic_pilot_retry():
    """Force >10x oversampling of the first pilot window to hit the 2x retry path."""
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    info = pltpu.get_tpu_info()
    if info.sparse_core is None:
        pytest.skip("SparseCore selection requires TPU with SparseCore")
    rows, width, k = 8, 131072, 2048
    rng = np.random.default_rng(7)
    scores_np = rng.uniform(-1.0, 0.0, size=(rows, width)).astype(np.float32)
    stratum = width // 8
    win_start = (((stratum - 128) // 2) // 128) * 128
    # Pack 128 distinct high scores into window 0 (exceeds pilot_rank=44 -> cnt < k),
    # and hide the remaining winners outside all pilot windows.
    scores_np[:, win_start : win_start + 128] = np.linspace(
        10.0, 20.0, 128, dtype=np.float32
    )
    scores_np[:, 512 : 512 + k] = rng.uniform(1.0, 5.0, size=(rows, k)).astype(
        np.float32
    )
    out_vals, out_ids = sparsecore_topk(
        jnp.asarray(scores_np),
        k=k,
        exclude_neg_inf=True,
        return_values=True,
    )
    _assert_topk_exact(
        np.asarray(out_ids),
        np.asarray(out_vals),
        scores_np,
        None,
        k,
        exclude_neg_inf=True,
    )


@pytest.mark.tpu_test
def test_nonpow2_width_and_poisoned_lengths():
    """Exercise non-power-of-two strata (cdiv(163775, 16384)=10) with poisoned tails."""
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    info = pltpu.get_tpu_info()
    if info.sparse_core is None:
        pytest.skip("SparseCore selection requires TPU with SparseCore")
    rows, width, k = 32, 163775, 2048
    scores_np = _make_distribution("prefix_sink_512", rows, width, seed=13, k=k)
    sample_lens = [0, 1, 16384, 16385, 20000, width - 1, width]
    lengths_np = np.resize(np.array(sample_lens, dtype=np.int32), rows)
    for r, valid_len in enumerate(lengths_np):
        if valid_len < width:
            scores_np[r, valid_len:] = np.float32(3e38)
    out_vals, out_ids = sparsecore_topk(
        jnp.asarray(scores_np),
        k=k,
        valid_lengths=jnp.asarray(lengths_np),
        exclude_neg_inf=True,
        return_values=True,
    )
    _assert_topk_exact(
        np.asarray(out_ids),
        np.asarray(out_vals),
        scores_np,
        lengths_np,
        k,
        exclude_neg_inf=True,
    )


@pytest.mark.parametrize("k", [500, 2000])
@pytest.mark.parametrize("distribution", ["normal", "neginf_kth_tie"])
@pytest.mark.tpu_test
def test_unaligned_k_tail_clear(k, distribution):
    """Cover tail-only clear_output (total >= k) and full clear (total < k)."""
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    info = pltpu.get_tpu_info()
    if info.sparse_core is None:
        pytest.skip("SparseCore selection requires TPU with SparseCore")
    rows, width = 16, 65536
    scores_np = _make_distribution(distribution, rows, width, seed=31, k=k)
    out_vals, out_ids = sparsecore_topk(
        jnp.asarray(scores_np),
        k=k,
        exclude_neg_inf=True,
        return_values=True,
    )
    _assert_topk_exact(
        np.asarray(out_ids),
        np.asarray(out_vals),
        scores_np,
        None,
        k,
        exclude_neg_inf=True,
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
