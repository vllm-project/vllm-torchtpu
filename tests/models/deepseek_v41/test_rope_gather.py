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

from vllm_torchtpu.models.deepseek_v41.kernels.preprocessing import (
    rope_gather,
)


@pytest.mark.parametrize("rows", [5, 240, 256, 257, 288, 520, 1024, 2048])
def test_blocked_rope_gather_matches_one_gather(rows):
    table = jax.random.normal(jax.random.PRNGKey(0), (4096, 64), jnp.float32)
    positions = jax.random.randint(jax.random.PRNGKey(1), (rows,), -8, 4104)
    ref = rope_gather.gather_rows(table, positions)
    got = rope_gather.gather_rows_blocked(table, positions)
    np.testing.assert_array_equal(np.asarray(ref), np.asarray(got))
    inside = jnp.clip(positions, 0, table.shape[0] - 1)
    ref = table[inside]
    got = rope_gather.by_row_blocks(lambda r: table[r], inside, True)
    np.testing.assert_array_equal(np.asarray(ref), np.asarray(got))


def _paired(table):
    """Two table rows per 128-lane row; an odd table repeats its last row."""
    if table.shape[0] % 2:
        table = jnp.concatenate((table, table[-1:]))
    return table.reshape(-1, 2 * table.shape[1])


@pytest.mark.parametrize("rows", [7, 288])
@pytest.mark.parametrize("table_rows", [4096, 4097])
def test_paired_rows_equal_plain_rows(rows, table_rows):
    table = jax.random.normal(jax.random.PRNGKey(2), (table_rows, 64), jnp.float32)
    positions = jax.random.randint(jax.random.PRNGKey(3), (rows,), -8, table_rows + 8)
    want = rope_gather.gather_rows(table, positions)
    got = rope_gather.gather_paired_rows(_paired(table), positions)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.tpu_test
@pytest.mark.parametrize("rows", [6, 288, 2048])
def test_sparse_core_paired_rows_equal_plain_rows(rows):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore row gather")
    table = jax.random.normal(jax.random.PRNGKey(4), (98816, 64), jnp.float32)
    positions = jax.random.randint(jax.random.PRNGKey(5), (rows,), -8, 98824)
    want = rope_gather.gather_rows(table, positions)
    got = jax.jit(rope_gather.gather_paired_rows_sc)(_paired(table), positions)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
