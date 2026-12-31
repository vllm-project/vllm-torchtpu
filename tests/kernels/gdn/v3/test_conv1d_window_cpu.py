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
"""CPU tests for the conv checkpoints `compute_conv1d.causal_conv1d` reads
from the tile's VMEM rows."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.kernels.gdn.v3 import compute_conv1d, config

DIM = 128
KERNEL_SIZE = 4


def _cfg(mode, tile_size: int, window_size: int) -> config.GDNConfig:
    return config.GDNConfig(
        mode=mode,
        dtypes=config.Dtypes(
            act_in=jnp.float32,
            act_out=jnp.float32,
            compute=jnp.float32,
            recurrent_state=jnp.float32,
            conv_state=jnp.float32,
        ),
        batch_size=64,
        dim_size=DIM,
        kernel_size=KERNEL_SIZE,
        tile_size=tile_size,
        window_size=window_size,
        num_kq_heads=1,
        num_v_heads=1,
        kq_head_dim=128,
        v_head_dim=128,
        attention_mode=config.AttentionMode.KDA,
    )


# (mode, tile, window, rows per sequence): PER_SEQ tiles whose last real row
# leaves the checkpoint inside the carried state (1, 2), at it (3), inside the
# tile and at its end; BATCHED verify windows of ragged lengths.
@pytest.mark.parametrize(
    "mode, tile, window, real_sizes",
    [
        (config.GDNMode.PER_SEQ, 16, 1, [1]),
        (config.GDNMode.PER_SEQ, 16, 1, [2]),
        (config.GDNMode.PER_SEQ, 16, 1, [3]),
        (config.GDNMode.PER_SEQ, 16, 1, [11]),
        (config.GDNMode.PER_SEQ, 16, 1, [16]),
        (config.GDNMode.PER_SEQ, 16, 1, [0]),
        (config.GDNMode.BATCHED, 3, 4, [4, 1, 3]),
    ],
)
def test_checkpoints_from_rows_match_selected(mode, tile, window, real_sizes):
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        selected, from_rows = _run(mode, tile, window, real_sizes)
    np.testing.assert_array_equal(np.asarray(from_rows), np.asarray(selected))


def _run(mode, tile, window, real_sizes):
    cfg = _cfg(mode, tile, window)
    seqs, prev = cfg.seq_tile_size, cfg.prev_kernel_size
    rng = np.random.default_rng(0)
    lhs = rng.normal(size=(seqs, prev + cfg.chunk_size, 1, DIM)).astype(np.float32)
    weight = rng.normal(size=(KERNEL_SIZE, 1, DIM)).astype(np.float32)
    sizes = jnp.asarray(real_sizes, jnp.int32)

    def kernel(sizes_ref, lhs_ref, weight_ref, sel_ref, rows_out_ref):
        lhs_val = lhs_ref[...]
        real = jnp.stack([sizes_ref[s] for s in range(seqs)])
        args = dict(
            real_sizes=real,
            lhs=lhs_val,
            conv_weight=weight_ref[...],
            conv_bias=None,
            cfg=cfg,
        )
        _, selected = compute_conv1d.causal_conv1d(**args)
        _, from_rows = compute_conv1d.causal_conv1d(
            **args,
            rows_ref=lhs_ref.at[:, pl.ds(prev, cfg.chunk_size)],
            row_counts=[sizes_ref[s] for s in range(seqs)],
        )
        sel_ref[...] = selected
        rows_out_ref[...] = from_rows

    state = jax.ShapeDtypeStruct((seqs, window, prev, 1, DIM), jnp.float32)
    selected, from_rows = pl.pallas_call(
        kernel,
        out_shape=(state, state),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        interpret=True,
    )(sizes, jnp.asarray(lhs), jnp.asarray(weight))
    return selected, from_rows
