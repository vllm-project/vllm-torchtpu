# SPDX-License-Identifier: Apache-2.0
"""SparseCore publication writes exactly the valid records, at any count."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41.csa2.cache import publish_csa2_kv


@pytest.mark.parametrize("banked", [False, True])
@pytest.mark.parametrize("count", [16, 48, 512, 40, 1024])
def test_publish_writes_valid_records(banked, count):
    if jax.default_backend() != "tpu":
        pytest.skip("Publication is a SparseCore kernel")
    rng = np.random.default_rng(count + banked)
    rows = (1500, 700) if banked else (2200,)
    words = tuple(
        rng.integers(-(2**31), 2**31, (r, 128)).astype(np.int32) for r in rows
    )
    scales = tuple(rng.random(r, np.float32) for r in rows)
    records = rng.permutation(sum(rows))[:count].astype(np.int32)
    records[rng.random(count) < 0.3] = -1  # skipped rows
    values = rng.integers(-(2**31), 2**31, (count, 128)).astype(np.int32)
    value_scales = rng.random((count, 1), np.float32)
    expected_words, expected_scales = np.concatenate(words), np.concatenate(scales)
    valid = records >= 0
    expected_words[records[valid]] = values[valid]
    expected_scales[records[valid]] = value_scales[valid, 0]
    out_words, out_scales = publish_csa2_kv(
        tuple(map(jnp.asarray, words)) if banked else jnp.asarray(words[0]),
        tuple(map(jnp.asarray, scales)) if banked else jnp.asarray(scales[0]),
        jnp.asarray(records),
        jnp.asarray(values),
        jnp.asarray(value_scales),
    )
    if not banked:
        out_words, out_scales = (out_words,), (out_scales,)
    np.testing.assert_array_equal(np.concatenate(out_words), expected_words)
    np.testing.assert_array_equal(np.concatenate(out_scales), expected_scales)
