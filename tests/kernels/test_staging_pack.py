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
"""The Pallas staging pack writes the XLA pack's bytes (interpret mode)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import staging_pack
from vllm_torchtpu.offload import raiden_staging as rs

NB, ROWS = 12, 9
# The MiniMax M3 kinds: KV (spread), index keys (copy), f32 scales (lanes),
# drafter KV with two array rows per block (copy), plus a page only XLA lays
# out (bf16 scales: an XLA span).
SHAPES = (
    [((NB, 16, 4, 1024), "uint8")] * 2
    + [((NB, 17, 4, 128), "uint8")] * 3
    + [((NB, 8, 128), "float32")] * 2
    + [((2 * NB, 64, 2, 4, 128), "float8_e4m3fn")]
    + [((NB, 16, 128), "bfloat16")]
)


def _pools(rng):
    out = []
    for shape, dtype in SHAPES:
        item = jnp.dtype(dtype).itemsize
        raw = rng.integers(0, 256, size=shape + ((item,) * (item > 1)), dtype=np.uint8)
        arr = jnp.asarray(raw)
        out.append(
            arr if dtype == "uint8" else jax.lax.bitcast_convert_type(arr, dtype)
        )
    return out


def _layout(pools):
    geoms = tuple(
        rs.PoolGeometry(tuple(p.shape), str(p.dtype), p.dtype.itemsize) for p in pools
    )
    return rs.StagingLayout(num_blocks=NB, rows=ROWS, pools=geoms)


def test_plan_kinds():
    plan = staging_pack.make_plan(_layout(_pools(np.random.default_rng(0))))
    kinds = ["spread"] * 2 + ["copy"] * 3 + ["lanes"] * 2 + ["copy", "xla"]
    assert [p.kind for p in plan.pools] == kinds
    assert [s.pools for s in plan.spans] == [(8,)]


@pytest.mark.parametrize("repeat_last", [False, True])
def test_kernel_pack_matches_xla(monkeypatch, repeat_last):
    rng = np.random.default_rng(1)
    pools = _pools(rng)
    layout = _layout(pools)
    staging = jnp.asarray(rng.integers(-128, 128, layout.staging_shape, np.int8))
    blocks, rows = rs.pad_pairs([3, 7, 0, 11, 5], [4, 0, 8, 2, 6], repeat_last)
    blocks, rows = jnp.array(blocks, jnp.int32), jnp.array(rows, jnp.int32)
    monkeypatch.setattr(
        staging_pack, "pack", functools.partial(staging_pack.pack, interpret=True)
    )
    want = rs.make_pack_fn(layout)(staging, pools, blocks, rows)
    got = rs.make_pack_fn(layout, kernel=True)(staging, pools, blocks, rows)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_unsupported_layout_falls_back_to_xla():
    pools = [jnp.zeros((NB, 3, 100), jnp.uint8)]  # page bytes not word-aligned
    layout = _layout(pools)
    assert staging_pack.make_plan(layout) is None
    staging = jnp.zeros(layout.staging_shape, jnp.int8)
    idx = jnp.zeros((8,), jnp.int32)
    out = rs.make_pack_fn(layout, kernel=True)(staging, pools, idx, idx)
    assert out.shape == staging.shape
