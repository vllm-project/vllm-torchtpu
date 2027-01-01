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
"""CPU tests for the KDA PER_SEQ column layout (`vmem_ldst.rows_to_columns`,
`compute_conv1d.causal_conv1d_columns`): bitwise equal to the compact path."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.kernels.gdn.v3 import compute_conv1d, config, memory_ref, vmem_ldst

COLS = 256
KERNEL_SIZE = 4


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
        kernel_size=KERNEL_SIZE,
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


# (rows in the array, tile rows, first row of the tile, real rows, dtype,
# bias): an unaligned start with a full tile and with checkpoints reaching
# into the carried state (1, 2), a clamped window, a short array, an empty
# tile, tiles shorter than a row group.
@pytest.mark.parametrize(
    "num_rows, tile, r_base, real_size, dtype, bias",
    [
        (256, 64, 27, 64, jnp.bfloat16, False),
        (256, 64, 27, 64, jnp.bfloat16, True),
        (256, 64, 27, 2, jnp.bfloat16, False),
        (256, 64, 27, 1, jnp.float32, False),
        (256, 64, 200, 56, jnp.bfloat16, True),
        (64, 32, 21, 11, jnp.bfloat16, False),
        (16, 16, 5, 0, jnp.float32, False),
        (64, 4, 21, 4, jnp.bfloat16, True),
        (64, 2, 29, 1, jnp.float32, False),
    ],
)
def test_columns_conv_matches_compact(num_rows, tile, r_base, real_size, dtype, bias):
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        cfg = _cfg(tile, dtype)
        assert cfg.rows_in_columns
        p, prev = cfg.rows_per_group, cfg.prev_kernel_size
        num_groups = num_rows // p
        window = cfg.row_window_groups(num_groups)
        first, offset = memory_ref.row_window(_metadata(r_base), 0, num_groups, cfg)
        first, offset = int(first), int(offset)

        rng = np.random.default_rng(0)
        rows = np.asarray(jnp.asarray(rng.normal(size=(num_rows, COLS)), dtype))
        win = rows[first * p : (first + window) * p].reshape(1, window, p, COLS)
        state = rng.normal(size=(prev, 1, COLS)).astype(np.float32)
        weight = rng.normal(size=(KERNEL_SIZE, 1, COLS)).astype(np.float32)
        conv_bias = rng.normal(size=(COLS,)).astype(np.float32)
        columns_shape = cfg.get_scratch_shape_dict()["qkv_rows_scratch_ref"].shape
        compact_rows = columns_shape[1]

        def kernel(
            win_ref,
            state_ref,
            weight_ref,
            bias_ref,
            out_c,
            st_c,
            out_l,
            st_l,
            compact_ref,
            col_ref,
        ):
            compact_ref[...] = jnp.zeros(compact_ref.shape, compact_ref.dtype)
            col_ref[...] = jnp.zeros(col_ref.shape, col_ref.dtype)
            size = jnp.int32(real_size)
            bias_val = bias_ref[...] if bias else None

            view = vmem_ldst.rows_to_compact(win_ref, compact_ref, offset, tile)
            lhs = jnp.concat([state_ref[...][None], view[...]], axis=1)
            out, st = compute_conv1d.causal_conv1d(
                real_sizes=size.reshape(1),
                lhs=lhs,
                conv_weight=weight_ref[...],
                conv_bias=bias_val,
                cfg=cfg,
                rows_ref=view,
                row_counts=[size],
            )
            out_c[...] = out[0, :, 0]
            st_c[...] = st

            vmem_ldst.rows_to_columns(win_ref, col_ref, offset)
            columns, st = compute_conv1d.causal_conv1d_columns(
                real_size=size,
                prev_conv_state=state_ref[...],
                columns_ref=col_ref,
                first_row=p,
                conv_weight_ref=weight_ref,
                conv_bias=bias_val,
                cfg=cfg,
            )
            out_l[...] = jnp.concat(columns, axis=-1)
            st_l[...] = st

        out_s = jax.ShapeDtypeStruct((tile, COLS), jnp.float32)
        st_s = jax.ShapeDtypeStruct((1, 1, prev, 1, COLS), jnp.float32)
        out_c, st_c, out_l, st_l = pl.pallas_call(
            kernel,
            out_shape=(out_s, st_s, out_s, st_s),
            scratch_shapes=[
                pltpu.VMEM((1, compact_rows, 1, COLS), jnp.float32),
                pltpu.VMEM(columns_shape, jnp.float32),
            ],
            interpret=True,
        )(
            jnp.asarray(win),
            jnp.asarray(state),
            jnp.asarray(weight),
            jnp.asarray(conv_bias),
        )

    real = min(tile, num_rows - r_base)
    np.testing.assert_array_equal(np.asarray(out_l)[:real], np.asarray(out_c)[:real])
    np.testing.assert_array_equal(np.asarray(st_l), np.asarray(st_c))


def test_activation_from_columns_matches_large():
    """Two heads of 256 channels: the q/k/v/a head split by column offset."""
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        heads, head_dim, tile, first_row = 2, 256, 32, 16
        dim = 3 * heads * head_dim
        cfg = dataclasses.replace(
            _cfg(tile, jnp.bfloat16),
            dim_size=dim,
            num_kq_heads=heads,
            num_v_heads=heads,
            kq_head_dim=head_dim,
            v_head_dim=head_dim,
        )
        gate = cfg.aligned_gate_dim
        rng = np.random.default_rng(1)
        qkv = rng.normal(size=(1, tile, 1, dim)).astype(np.float32)
        b = rng.normal(size=(1, tile, 1, 128)).astype(np.float32)
        a = rng.normal(size=(1, tile, 1, gate)).astype(np.float32)
        a_cols = np.zeros((gate // 128, first_row + tile, 128), np.float32)
        a_cols[:, first_row:] = a[0, :, 0].reshape(tile, -1, 128).swapaxes(0, 1)
        q, k, v = (
            jax.ShapeDtypeStruct((1, heads, tile, head_dim), jnp.float32)
            for _ in range(3)
        )
        a_s = jax.ShapeDtypeStruct((1, heads, tile, head_dim), jnp.float32)

        def kernel(qkv_ref, b_ref, a_ref, a_cols_ref, *refs):
            outs, scratch = refs[:8], refs[8]
            large = vmem_ldst.load_activation_as_large(
                qkv_vreg=qkv_ref[...],
                qkv_vmem_ref=scratch,
                b_vmem_ref=b_ref,
                a_vmem_ref=a_ref,
                cfgs=cfg,
            )
            value = qkv_ref[...][0, :, 0]
            columns = [value[:, c * 128 : (c + 1) * 128] for c in range(dim // 128)]
            from_columns = vmem_ldst.load_activation_from_columns(
                qkv_columns=columns,
                b_vmem_ref=b_ref,
                a_columns_ref=a_cols_ref,
                first_row=first_row,
                cfgs=cfg,
            )
            for ref, x in zip(
                outs, (*large[:3], large[4], *from_columns[:3], from_columns[4])
            ):
                ref[...] = x

        outs = pl.pallas_call(
            kernel,
            out_shape=(q, k, v, a_s) * 2,
            scratch_shapes=[pltpu.VMEM((1, tile, 1, dim), jnp.float32)],
            interpret=True,
        )(*map(jnp.asarray, (qkv, b, a, a_cols)))

    for x, y in zip(outs[:4], outs[4:]):
        np.testing.assert_array_equal(np.asarray(y), np.asarray(x))
