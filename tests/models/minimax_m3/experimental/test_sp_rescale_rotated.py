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
"""sp_quant_rows.rescale_rotated (interpret mode) against the XLA block
rotation + rescale of sp_o_proj's replicated e4m3 path, bit for bit."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental.kernels import sp_quant_rows

FP8 = jnp.float8_e4m3fn


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


def _reference(q, r, rank):
    """sp_o_proj._rotate_blocks, then _o_proj_e4m3's rescale."""
    blocks = q.shape[0]
    order = (jnp.arange(blocks, dtype=jnp.int32) + rank) % blocks
    q, r = q[order], r[order]
    top = jnp.max(r, axis=0)
    return (q.astype(jnp.float32) * (r / top)).astype(FP8)


@pytest.mark.parametrize("rank", [0, 3, 7])
@pytest.mark.parametrize("rows", [256, 1024])
def test_rescale_rotated_matches_xla(rank, rows):
    blocks, width = 8, 256
    rng = np.random.default_rng(rank * 31 + rows)
    q = rng.standard_normal((blocks, rows, width)) * 100
    q = jnp.asarray(q, jnp.float32).astype(FP8)
    # Power-of-two row scales spread over 2**-20..2**4, so rows shift into
    # e4m3's subnormals and underflow.
    r = jnp.asarray(2.0 ** rng.integers(-20, 5, (blocks, rows, 1)), jnp.float32)
    rk = jnp.full((1, 1), rank, jnp.int32)
    got = sp_quant_rows.rescale_rotated(q, r, rk, interpret=True)
    ref = jax.jit(_reference)(q, r, rank)
    assert got.shape == q.shape and got.dtype == FP8
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint8), np.asarray(ref).view(np.uint8)
    )


def test_rescale_rotated_tile():
    assert sp_quant_rows.rescale_rotated_tile(1024, 1024) == 512
    assert sp_quant_rows.rescale_rotated_tile(384, 1024) == 128
    assert sp_quant_rows.rescale_rotated_tile(16, 32) is None
    assert sp_quant_rows.rescale_rotated_tile(100, 1024) is None
    assert sp_quant_rows.rescale_rotated_tile(1024, 4096) == 128
    assert sp_quant_rows.rescale_rotated_tile(1024, 8192) is None
