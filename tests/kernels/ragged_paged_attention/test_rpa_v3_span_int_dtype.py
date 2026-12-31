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
"""Regression tests for RPA v3 sliding-window int16 span overflow (RPA-V3-001)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel import (
    _select_span_int_dtype,
)


@pytest.mark.parametrize(
    ("max_kv_len", "sliding_window", "expected"),
    [
        # Global attention (no sliding window): int16 safe up to 32767.
        (32767, None, jnp.int16),
        (32768, None, jnp.int32),
        # Sliding window: k_span + sliding_window must fit in int16.
        (32255, 512, jnp.int16),
        (32256, 512, jnp.int32),
        # Gemma 4 SWA case (kv_len=32500, sw=512): int16(k_span + 512) wraps.
        (32500, 512, jnp.int32),
        (32000, 1024, jnp.int32),
        (16384, 1024, jnp.int16),
    ],
)
def test_select_span_int_dtype_guards_sliding_window_overflow(
    max_kv_len: int, sliding_window: int | None, expected: jnp.dtype
) -> None:
    got = _select_span_int_dtype(
        jnp.bfloat16, max_kv_len, sliding_window, tpu_version=7
    )
    assert got == expected


def test_select_span_int_dtype_falls_back_on_fp32_and_pre_v6() -> None:
    assert _select_span_int_dtype(jnp.float32, 1024, 512, tpu_version=7) == jnp.int32
    assert _select_span_int_dtype(jnp.bfloat16, 1024, 512, tpu_version=5) == jnp.int32


def test_sliding_window_mask_at_32500_keeps_self_attention_and_full_window() -> None:
    kv_len, sliding_window = 32500, 512
    span_dtype = np.dtype(
        _select_span_int_dtype(jnp.bfloat16, kv_len, sliding_window, tpu_version=7)
    )
    q_span = np.array([[kv_len - 1]], dtype=span_dtype)
    k_span = np.arange(0, kv_len, dtype=span_dtype)[None, :]
    mask = (q_span >= k_span) & (q_span < k_span + span_dtype.type(sliding_window))
    assert bool(mask[0, -1]) is True
    assert int(mask.sum()) == sliding_window
