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
"""The GQA DSpark draft's one RoPE table spreads, in the kernel, into exactly
the q and packed K | V rows the per-use tables held (cos x3 | sin x3, and
cos | ones | sin | zeros), BF16-rounded as the kernel uses them."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.kimi_k3.kernels import dspark

pytestmark = pytest.mark.cpu_test

CONFIG = dspark.DraftConfig(
    aux_layers=(76, 80, 84, 88, 92), mask_token=163839, markov_rank=512
)


def test_rows_match_the_per_use_tables():
    table = dspark.rope_table(CONFIG, 1 << 20)
    positions = np.array(
        [0, 1, 7, 2047, 2048, 65535, 262143, 524287, 1048575], np.int64
    )
    rows = jnp.asarray(table[positions]).astype(jnp.bfloat16)
    cos_q, sin_q, cos_kv, sin_kv = (
        np.asarray(x) for x in dspark._rope_rows(rows, CONFIG.head_dim, 3)
    )
    hd = CONFIG.head_dim
    cos, sin = table[positions, :hd], table[positions, hd:]

    def bf16(x):
        return np.asarray(
            jnp.asarray(x, jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)
        )

    np.testing.assert_array_equal(cos_q, bf16(np.concatenate([cos] * 3, axis=1)))
    np.testing.assert_array_equal(sin_q, bf16(np.concatenate([sin] * 3, axis=1)))
    np.testing.assert_array_equal(
        cos_kv, bf16(np.concatenate((cos, np.ones_like(cos)), axis=1))
    )
    np.testing.assert_array_equal(
        sin_kv, bf16(np.concatenate((sin, np.zeros_like(sin)), axis=1))
    )
