# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copies from pools split in banks (``layered.by_bank`` / ``layered.rows``)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.deepseek_v41.kernels import layered

pytestmark = pytest.mark.cpu_test

ROWS = (64, 96)
GROUP = 8
COPIES = 32


def _kernel(ids, bank0, bank1, out, buf, sem):
    pool = layered.Banked((bank0, bank1), ROWS)

    @pl.loop(0, COPIES // GROUP)
    def _(g):
        rows = [ids[g * GROUP + k] for k in range(GROUP)]

        def local(j):
            return buf.at[pl.ds(j, 1)]

        def one_bank(refs, starts):
            for k, start in enumerate(starts):
                layered.rows(refs[0], start, 1, local(g * GROUP + k), sem).start()

        def mixed():
            @pl.loop(0, GROUP)
            def _(k):
                j = g * GROUP + k
                layered.rows(pool, ids[j], 1, local(j), sem).start()

        layered.by_bank((pool,), rows, one_bank, mixed)

    wait = layered.rows(pool, 0, 1, buf.at[pl.ds(0, 1)], sem)
    pl.loop(0, COPIES)(lambda _: wait.wait())
    out[...] = buf[...]


@pytest.mark.parametrize("banks", ["low", "high", "split", "mixed"])
def test_by_bank_copies_each_row_from_its_bank(banks):
    rng = np.random.default_rng(0)
    total = sum(ROWS)
    ids = {
        "low": lambda: rng.integers(0, ROWS[0], COPIES),
        "high": lambda: rng.integers(ROWS[0], total, COPIES),
        # Uniform groups of either bank, then one with both.
        "split": lambda: np.concatenate(
            [
                rng.integers(0, ROWS[0], GROUP),
                rng.integers(ROWS[0], total, GROUP),
                rng.integers(0, ROWS[0], GROUP),
                [0, ROWS[0] - 1, ROWS[0], total - 1, 1, total - 2, 2, 3],
            ]
        ),
        "mixed": lambda: rng.integers(0, total, COPIES),
    }[banks]().astype(np.int32)
    pool = rng.integers(-(2**31), 2**31 - 1, (total, 128), np.int64).astype(np.int32)
    call = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((COPIES, 128), jnp.int32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.VMEM((COPIES, 128), jnp.int32),
            pltpu.SemaphoreType.DMA,
        ],
        interpret=jax.default_backend() != "tpu",
    )
    got = call(
        jnp.asarray(ids), jnp.asarray(pool[: ROWS[0]]), jnp.asarray(pool[ROWS[0] :])
    )
    np.testing.assert_array_equal(np.asarray(got), pool[ids])
