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
"""Tests for the mean over flat mHC streams."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v4.mhc import post_kernel


@pytest.mark.parametrize("hc_mult, hidden", [(4, 256), (2, 128)])
def test_stream_mean_2d_matches_the_mean_over_the_stream_axis(hc_mult, hidden):
    """The column-block mean of (T, hc_mult * hidden) streams is the f32 mean
    over the stream axis of their (T, hc_mult, hidden) view, rounded once to
    the streams' dtype; a block taken from the wrong columns would not be."""
    rng = np.random.default_rng(0)
    streams = jnp.asarray(
        rng.standard_normal((16, hc_mult * hidden)) * 4.0, jnp.bfloat16
    )
    got = post_kernel.stream_mean_2d(streams, hc_mult)
    view = streams.reshape(16, hc_mult, hidden).astype(jnp.float32)
    want = jnp.mean(view, axis=1).astype(jnp.bfloat16)
    assert got.dtype == jnp.bfloat16 and got.shape == (16, hidden)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
