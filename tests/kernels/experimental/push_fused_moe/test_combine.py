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

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.push_fused_moe.layer import _combine_arrivals_fs


@pytest.mark.parametrize("rows,mirror_tiles", [(96, 3), (256, 3), (256, 2048)])
def test_combine_preserves_mask_and_bf16_rounding(rows, mirror_tiles):
    rng = np.random.default_rng(34)
    k, hidden = 6, 1024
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
        out = _combine_arrivals_fs(arrivals, mirror, pos, idx, weights, jnp.bfloat16)
        return jnp.where(keep, out, 0)

    got = jax.jit(run, compiler_options={"xla_allow_excess_precision": False})(
        arrivals, mirror, pos, idx, weights, keep
    )
    # Accumulate in slot order, then round the complete routed sum.
    coef = mirror.ravel()[np.minimum(idx, mirror.size - 1)] * weights
    wire = arrivals.astype(np.float32).reshape(-1, hidden)
    terms = wire[np.minimum(pos, 128)] * coef[:, :, None]
    out = terms[:, 0]
    for i in range(1, k):
        out = out + terms[:, i]
    want = np.where(keep, out, 0).astype(jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(got).view(np.uint16), want.view(np.uint16))
