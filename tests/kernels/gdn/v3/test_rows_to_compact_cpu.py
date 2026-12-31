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
"""CPU tests for the KDA PER_SEQ row window (`memory_ref.row_window`,
`vmem_ldst.rows_to_compact`)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.kernels.gdn.v3 import config, memory_ref, vmem_ldst

COLS = 256


def _cfg(tile_size: int, rows_dtype) -> config.GDNConfig:
    return config.GDNConfig(
        mode=config.GDNMode.PER_SEQ,
        dtypes=config.Dtypes(
            act_in=jnp.float32,
            act_out=jnp.bfloat16,
            compute=jnp.float32,
            recurrent_state=jnp.float32,
            conv_state=jnp.float32,
        ),
        batch_size=tile_size,
        dim_size=COLS,
        kernel_size=4,
        tile_size=tile_size,
        num_kq_heads=1,
        num_v_heads=1,
        kq_head_dim=128,
        v_head_dim=128,
        attention_mode=config.AttentionMode.KDA,
        rows_dtype=rows_dtype,
    )


def _metadata(r_base: int) -> memory_ref.MetadataRef:
    tiles = jnp.asarray([r_base], jnp.int32)
    zeros = jnp.zeros((1,), jnp.int32)
    return memory_ref.MetadataRef(
        num_tiles=1,
        p_id_to_s_idx=memory_ref.SmemWrapper(zeros, (1, 1)),
        p_id_to_r_base=memory_ref.SmemWrapper(tiles, (1, 1)),
        p_id_to_r_size=memory_ref.SmemWrapper(zeros, (1, 1)),
        p_id_is_first_tile=memory_ref.SmemWrapper(zeros, (1, 1)),
        p_id_is_last_tile=memory_ref.SmemWrapper(zeros, (1, 1)),
        s_idx_has_initial_state=zeros,
        s_idx_to_state_indices=zeros,
        s_idx_to_read_offset=zeros,
    )


# (rows in the array, tile rows, first row of the tile, dtype): an unaligned
# start, one past the last whole window, and an array no longer than a window.
@pytest.mark.parametrize(
    "num_rows, tile, r_base, dtype",
    [
        (256, 64, 27, jnp.float32),
        (256, 64, 27, jnp.bfloat16),
        (256, 64, 200, jnp.bfloat16),
        (64, 32, 21, jnp.bfloat16),
        (16, 16, 5, jnp.float32),
    ],
)
def test_rows_to_compact_picks_the_tile_rows(num_rows, tile, r_base, dtype):
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        cfg = _cfg(tile, dtype)
        p = cfg.rows_per_group
        num_groups = num_rows // p
        window = cfg.row_window_groups(num_groups)
        first, offset = memory_ref.row_window(_metadata(r_base), 0, num_groups, cfg)
        first, offset = int(first), int(offset)
        assert first * p <= r_base
        assert first * p + window * p >= min(r_base + tile, num_rows)
        assert 0 <= first <= num_groups - window

        rows = np.arange(num_rows * COLS, dtype=np.float32).reshape(num_rows, COLS)
        rows = np.asarray(jnp.asarray(rows % 251, dtype))
        win = rows[first * p : (first + window) * p].reshape(1, window, p, COLS)
        scratch_rows = cfg.get_scratch_shape_dict()["qkv_rows_scratch_ref"].shape[1]

        def kernel(win_ref, out_ref, compact_ref):
            compact_ref[...] = jnp.zeros(compact_ref.shape, compact_ref.dtype)
            view = vmem_ldst.rows_to_compact(win_ref, compact_ref, offset, tile)
            out_ref[...] = view[...]

        out = pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((1, tile, 1, COLS), jnp.float32),
            scratch_shapes=[pltpu.VMEM((1, scratch_rows, 1, COLS), jnp.float32)],
            interpret=True,
        )(jnp.asarray(win))

    real = min(tile, num_rows - r_base)
    np.testing.assert_array_equal(
        np.asarray(out)[0, :real, 0], rows[r_base : r_base + real].astype(np.float32)
    )


def test_row_window_covers_any_alignment():
    cfg = _cfg(64, jnp.bfloat16)
    assert cfg.rows_per_group == 16
    assert cfg.row_window_groups(1024) == 5
    assert cfg.row_window_groups(3) == 3
