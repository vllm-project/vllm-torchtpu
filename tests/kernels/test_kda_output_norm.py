# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""The Pallas KDA gated output norm against the op's XLA form."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import parameterized

from vllm_torchtpu.kernels.gdn.v3 import output_norm
from vllm_torchtpu.layers.adapter.custom_ops import kda_attention_op


@pytest.mark.tpu_test
class KdaOutputNormTest(parameterized.TestCase):
    @parameterized.named_parameters(
        # GLM-5.3-Flash TP8, a full 8192-token step with a padded tail.
        dict(testcase_name="glm53_tp8", num_tokens=8192, heads=8, dim=128, total=8000),
        # Whole blocks past the tokens.
        dict(testcase_name="short_step", num_tokens=8192, heads=8, dim=128, total=4000),
        # Fewer heads than a sublane tile (Kimi-Linear at TP8).
        dict(testcase_name="four_heads", num_tokens=8192, heads=4, dim=128, total=8192),
        # Fewer rows than one block, and a wide value head (OLMo 3.5).
        dict(testcase_name="wide_head", num_tokens=48, heads=4, dim=512, total=48),
    )
    def test_matches_the_xla_norm(self, num_tokens, heads, dim, total):
        rngs = iter(jax.random.split(jax.random.key(3), 3))
        out = jax.random.normal(next(rngs), (num_tokens, heads, dim), jnp.bfloat16)
        # Recycled buffer bytes past the step's tokens must not leak through.
        out = out.at[total:].set(jnp.nan)
        gate = jax.random.normal(next(rngs), (num_tokens, heads * dim), jnp.bfloat16)
        weight = 1 + 0.1 * jax.random.normal(next(rngs), (dim,), jnp.bfloat16)
        eps = 1e-5

        got = output_norm.gated_output_norm(out, gate, weight, eps, jnp.int32(total))

        valid = (jnp.arange(num_tokens) < total)[:, None]
        want = kda_attention_op._gated_output_norm(
            jnp.where(valid[:, :, None], out, 0),
            jnp.where(valid, gate, 0),
            weight,
            eps,
            jnp.bfloat16,
        )
        got = np.asarray(got, np.float32)
        self.assertTrue(np.isfinite(got).all())
        np.testing.assert_array_equal(got[total:], 0)
        # One bf16 rounding apart: the kernel keeps the sigmoid in f32.
        np.testing.assert_allclose(
            got, np.asarray(want, np.float32), rtol=2e-2, atol=1e-2
        )

    @parameterized.named_parameters(
        dict(testcase_name="four_chunks", num_tokens=8192, parts=4, total=7895),
        dict(testcase_name="two_chunks", num_tokens=5120, parts=2, total=5120),
    )
    def test_row_windows_match_the_whole_norm(self, num_tokens, parts, total):
        """Windowed calls, with the rows below each split read from a second
        buffer, give the whole norm's rows bit for bit."""
        heads, dim = 8, 128
        rngs = iter(jax.random.split(jax.random.key(5), 4))
        out = jax.random.normal(next(rngs), (num_tokens, heads, dim), jnp.bfloat16)
        gate = jax.random.normal(next(rngs), (num_tokens, heads * dim), jnp.bfloat16)
        weight = 1 + 0.1 * jax.random.normal(next(rngs), (dim,), jnp.bfloat16)
        # Each window's rows below its split live only in the previous buffer.
        noise = jax.random.normal(next(rngs), out.shape, jnp.bfloat16)
        want = output_norm.gated_output_norm(out, gate, weight, 1e-5, jnp.int32(total))
        rows = num_tokens // parts
        prev = out
        got = []
        for j in range(parts):
            split = j * rows + 37 * (j > 0)
            row = jnp.arange(num_tokens)[:, None, None]
            cur = jnp.where(row < split, noise, out)
            got.append(
                output_norm.gated_output_norm(
                    cur,
                    gate,
                    weight,
                    1e-5,
                    jnp.int32(total),
                    row_window=(j * rows, (j + 1) * rows),
                    below=(prev, jnp.int32(split)),
                )
            )
            prev = cur
        np.testing.assert_array_equal(
            np.asarray(jnp.concatenate(got), np.float32), np.asarray(want, np.float32)
        )
