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
"""TPU_MINIMAX_M3_K29_GLUE levers on CPU: the head-major unrotation into
token-major rows (interpret mode) and the cond-free decode-row merge, both
against the paths they replace, bit for bit."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads, msa_fp4


def test_unrotate_head_major_rows_matches_xla(monkeypatch):
    monkeypatch.setenv("TPU_MINIMAX_M3_K29_GLUE", "unrot2d")
    monkeypatch.setattr(msa_fp4, "ROT_INTERPRET", True)
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.standard_normal((8, 4096, 128)) * 3, jnp.bfloat16)
    got = msa_fp4.unrotate_head_major_rows(x)
    monkeypatch.setenv("TPU_MINIMAX_M3_K29_GLUE", "")
    assert msa_fp4.unrotate_head_major_rows(x) is None
    ref = msa_fp4.unrotate_head_major(x).reshape(4096, -1)
    assert got.shape == (4096, 1024) and got.dtype == jnp.bfloat16
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(ref).view(np.uint16)
    )


def _merge_cond(out, dcp_out, src_row, num_decode):
    """attend_and_merge's lax.cond form."""
    num_tokens, rows = out.shape[0], dcp_out.shape[0]
    p = jnp.arange(rows, dtype=jnp.int32)

    def decode_prefix(out):
        head = jnp.where((p < num_decode)[:, None], dcp_out, out[:rows])
        return jax.lax.dynamic_update_slice_in_dim(out, head, 0, 0)

    def scatter(out):
        dest = jnp.where(p < num_decode, src_row, num_tokens)
        return out.at[dest].set(dcp_out, mode="drop")

    prefix = jnp.all((p >= num_decode) | (src_row == p))
    return jax.lax.cond(prefix, decode_prefix, scatter, out)


@pytest.mark.parametrize("case", ["prefix", "scatter", "none"])
def test_merge_decode_rows_flat_matches_cond(case):
    rng = np.random.default_rng(1)
    t, rows, w = 256, 24, 128
    out = jnp.asarray(rng.standard_normal((t, w)), jnp.bfloat16)
    dcp = jnp.asarray(rng.standard_normal((rows, w)), jnp.bfloat16)
    num_decode = {"prefix": 10, "scatter": 10, "none": 0}[case]
    src = np.arange(rows, dtype=np.int32)
    if case == "scatter":
        src[:num_decode] = rng.choice(np.arange(rows, t), num_decode, replace=False)
    src = jnp.asarray(src)
    nd = jnp.int32(num_decode)
    got = jax.jit(msa_dcp_heads.merge_decode_rows_flat)(out, dcp, src, nd)
    ref = jax.jit(_merge_cond)(out, dcp, src, nd)
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(ref).view(np.uint16)
    )
