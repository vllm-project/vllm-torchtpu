# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Interpret-mode check of the in-kernel RoPE row gather."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.deepseek_v41.kernels import attn_input

from .helpers import interpret_params

pytestmark = pytest.mark.cpu_test


def test_gather_rope_rows_matches_table():
    rng = np.random.default_rng(0)
    table = rng.standard_normal((1001, 64)).astype(np.float32)
    # The paired form: row i holds positions 2i and 2i + 1, an odd table
    # padded with a copy of its last row (rope_gather.gather_paired_rows).
    padded = np.concatenate([table, table[-1:]])
    pairs = padded.reshape(-1, 128)
    rows = 16
    positions = np.array([0, 1, 2, 999, 1000, 7, 8, 513] * 2, np.int32)

    def kernel(pos_ref, pairs_hbm, out_ref, staging, sem):
        attn_input.gather_rope_rows(pos_ref, rows, pairs_hbm, staging, sem, out_ref)

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, 64), jnp.float32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM),
        scratch_shapes=[
            pltpu.VMEM((rows, 128), jnp.float32),
            pltpu.SemaphoreType.DMA(()),
        ],
        interpret=interpret_params() or False,
    )
    got = np.asarray(call(jnp.asarray(positions), jnp.asarray(pairs)))
    np.testing.assert_array_equal(got, table[positions])
