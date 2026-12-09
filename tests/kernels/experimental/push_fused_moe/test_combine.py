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
"""Single-device coverage for the guarded Push-EP epilogue."""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.push_fused_moe import layer

pytestmark = pytest.mark.tpu_test


@pytest.mark.parametrize(
    "rows,mirror_kind,expected_pregather",
    [
        (96, "small", None),
        (256, "small", False),
        (256, "at_capacity", True),
        (256, "oversized", True),
        (384, "oversized", True),  # 12 steps, 192 coefficients padded to 256.
    ],
)
def test_combine_preserves_mask_and_bf16_rounding(
    rows, mirror_kind, expected_pregather
):
    rng = np.random.default_rng(34)
    k, hidden = 6, 1024
    capacity = pltpu.get_tpu_info().smem_capacity_bytes
    mirror_tiles = {
        "small": 3,
        "at_capacity": (capacity // 4 - 3 * rows * k) // 128,
        "oversized": capacity // (4 * 128),
    }[mirror_kind]
    arrivals = rng.normal(size=(129, hidden // 128, 128)).astype(jnp.float8_e4m3fn)
    arrivals[-1] = np.nan
    mirror = rng.integers(1, 129, (mirror_tiles, 128)).astype(np.float32) / 128
    weights = rng.integers(1, 129, (rows, k)).astype(np.float32) / 128
    pos = rng.integers(0, 128, (rows, k), dtype=np.int32)
    idx = rng.integers(0, mirror.size + 256, (rows, k), dtype=np.int32)
    keep = (np.arange(rows) % 7 != 0)[:, None]
    pos[~keep[:, 0]] = 130
    weights[~keep[:, 0]] = 0

    def run(arrivals, mirror, pos, idx, weights, keep):
        out = layer._combine_arrivals_fs(
            arrivals, mirror, pos, idx, weights, jnp.bfloat16
        )
        return jnp.where(keep, out, 0)

    with patch.object(
        layer, "build_combine_fs_kernel", wraps=layer.build_combine_fs_kernel
    ) as build:
        got = jax.jit(run, compiler_options={"xla_allow_excess_precision": False})(
            arrivals, mirror, pos, idx, weights, keep
        )
    if expected_pregather is None:
        build.assert_not_called()
    else:
        build.assert_called_once()
        assert build.call_args.kwargs["pregather"] is expected_pregather
    # Accumulate in slot order, then round the complete routed sum.
    coef = mirror.ravel()[np.minimum(idx, mirror.size - 1)] * weights
    wire = arrivals.astype(np.float32).reshape(-1, hidden)
    terms = wire[np.minimum(pos, 128)] * coef[:, :, None]
    out = terms[:, 0]
    for i in range(1, k):
        out = out + terms[:, i]
    want = np.where(keep, out, 0).astype(jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(got).view(np.uint16), want.view(np.uint16))
