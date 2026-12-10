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

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.kernels.test_gmm_v2 import (
    _require_tpu,
    _validation_tpu_info,
    make_mxfp4_rhs,
    paired_scale_words,
)
from vllm_torchtpu.kernels.megablox.gmm_v2 import gmm_v2
from vllm_torchtpu.kernels.megablox.gmm_v2_decode_mlp import (
    decode_mlp_supported,
    gmm_v2_decode_mlp,
)


def _pair(lhs, w1, s1, w2, s2, group_sizes, group_offset):
    hidden = gmm_v2(
        lhs,
        w1,
        group_sizes,
        rhs_scale=s1,
        group_offset=group_offset,
        fuse_act="silu",
        maybe_quantize_lhs=False,
    )
    return gmm_v2(
        hidden,
        w2,
        group_sizes,
        rhs_scale=s2,
        group_offset=group_offset,
        preferred_element_type=lhs.dtype,
        maybe_quantize_lhs=False,
    )


def _experts(key, num_groups, size_k, size_inter, size_n):
    k1, k2 = jax.random.split(key)
    w1, e1 = make_mxfp4_rhs(k1, num_groups, size_k, 2 * size_inter)
    w2, e2 = make_mxfp4_rhs(k2, num_groups, size_inter, size_n)
    # Keep the products in a normal range: exponents near the middle of what
    # paired scales admit.
    e1 = jnp.clip(e1, -12, -6)
    e2 = jnp.clip(e2, -12, -6)
    return w1, paired_scale_words(e1), w2, paired_scale_words(e2)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("size_m", "group_sizes", "group_offset"),
    [
        # Decode: one or two rows per local expert, empty experts between.
        (128, [1, 0, 2, 1, 0, 0, 1, 2, 0, 1, 1, 0, 2, 0, 1, 0], 0),
        # Rows that straddle a sublane block and need two row windows.
        (256, [15, 1, 17, 0, 33, 2, 16, 31, 0, 3, 0, 0, 1, 0, 0, 24], 0),
        # EP: groups before the offset are another rank's rows.
        (128, [3, 1, 0, 2, 1, 0, 2, 1, 1, 0, 2, 1, 0, 0, 1, 1], 4),
    ],
    ids=["decode", "row_windows", "group_offset"],
)
def test_decode_mlp_matches_gmm_v2_pair(size_m, group_sizes, group_offset):
    _require_tpu()
    num_lhs_groups = len(group_sizes)
    num_groups = num_lhs_groups - group_offset
    size_k, size_inter, size_n = 512, 512, 512
    lhs_key, rhs_key = jax.random.split(jax.random.key(23))
    lhs = jax.random.normal(lhs_key, (size_m, size_k), jnp.bfloat16)
    w1, s1, w2, s2 = _experts(rhs_key, num_groups, size_k, size_inter, size_n)
    sizes = jnp.asarray(group_sizes, jnp.int32)
    offset = jnp.asarray([group_offset], jnp.int32)

    actual = gmm_v2_decode_mlp(lhs, w1, s1, w2, s2, sizes, offset, fuse_act="silu")
    expected = _pair(lhs, w1, s1, w2, s2, sizes, offset[0])

    first = int(sum(group_sizes[:group_offset]))
    rows = slice(first, int(sum(group_sizes)))
    np.testing.assert_array_equal(
        np.asarray(actual[rows].astype(jnp.float32)),
        np.asarray(expected[rows].astype(jnp.float32)),
    )


def test_decode_mlp_supported_wants_fp4_paired_scales(monkeypatch):
    _validation_tpu_info(monkeypatch)
    lhs = jax.ShapeDtypeStruct((128, 4096), jnp.bfloat16)
    w1 = jax.ShapeDtypeStruct((32, 4096, 4096), jnp.float4_e2m1fn)
    s1 = jax.ShapeDtypeStruct((32, 128, 1, 4096), jnp.int32)
    w2 = jax.ShapeDtypeStruct((32, 2048, 4096), jnp.float4_e2m1fn)
    s2 = jax.ShapeDtypeStruct((32, 64, 1, 4096), jnp.int32)
    assert decode_mlp_supported(lhs, w1, s1, w2, s2)
    f32_scale = jax.ShapeDtypeStruct(s1.shape, jnp.float32)
    assert not decode_mlp_supported(lhs, w1, f32_scale, w2, s2)
    assert not decode_mlp_supported(lhs, w1, None, w2, s2)
    # Each of the four gate/up column parts must hold whole 128-lane chunks.
    narrow_w1 = jax.ShapeDtypeStruct((32, 4096, 512), jnp.float4_e2m1fn)
    narrow_s1 = jax.ShapeDtypeStruct((32, 128, 1, 512), jnp.int32)
    narrow_w2 = jax.ShapeDtypeStruct((32, 256, 4096), jnp.float4_e2m1fn)
    narrow_s2 = jax.ShapeDtypeStruct((32, 8, 1, 4096), jnp.int32)
    assert not decode_mlp_supported(lhs, narrow_w1, narrow_s1, narrow_w2, narrow_s2)


def test_decode_mlp_supported_wants_mxu_twice_the_lanes(monkeypatch):
    _validation_tpu_info(monkeypatch, mxu_column_size=128)
    lhs = jax.ShapeDtypeStruct((128, 4096), jnp.bfloat16)
    w1 = jax.ShapeDtypeStruct((32, 4096, 4096), jnp.float4_e2m1fn)
    s1 = jax.ShapeDtypeStruct((32, 128, 1, 4096), jnp.int32)
    w2 = jax.ShapeDtypeStruct((32, 2048, 4096), jnp.float4_e2m1fn)
    s2 = jax.ShapeDtypeStruct((32, 64, 1, 4096), jnp.int32)
    assert not decode_mlp_supported(lhs, w1, s1, w2, s2)
