# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MOE_FUSED_EP_PUSH_SHARED_CHIP_SPLIT gives the shared expert's unfused
gate_up projection bit for bit.

The paired kernel runs on the two TensorCores of each tpu7x chip, so the check
needs a tpu7x host's 8 devices and is skipped elsewhere.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.distributed.ep_mesh import chip_groups
from vllm_torchtpu.kernels.quantized_matmul import shared_expert as se
from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import get_tpu_version

WORLD = 8
HIDDEN, INTER, LIMIT = 5120, 2304, 10.0


def _abstract(tokens):
    return (
        jax.ShapeDtypeStruct((tokens, HIDDEN), jnp.bfloat16),
        jax.ShapeDtypeStruct((HIDDEN, 2 * INTER), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((2 * INTER,), jnp.float32),
        jax.ShapeDtypeStruct((INTER, HIDDEN), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((HIDDEN,), jnp.float32),
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "tokens,expected",
    [
        (16, True),
        (32, True),
        (64, True),
        (128, True),
        (8, False),
        (48, False),
        (144, False),
        (256, False),
    ],
)
def test_envelope(tokens, expected):
    # 48 rows would put half 1's rows mid-tile in the FP8 row scratch.
    assert se.is_pair_supported(*_abstract(tokens)) is expected


@pytest.mark.parametrize("rows", [16, 32, se.PAIR_MAX_ROWS])
def test_pairs_match_unfused(rows):
    if not (
        jax.default_backend() == "tpu"
        and len(jax.devices()) >= WORLD
        and get_tpu_version() == 7
    ):
        pytest.skip("needs the 8 TensorCores of a tpu7x host")
    devices = jax.devices()[:WORLD]
    mesh = Mesh(np.array(devices), ("d",))
    pairs = [None] * WORLD
    for group in chip_groups(devices):
        for half, rank in enumerate(group):
            pairs[rank] = (group[1 - half], half)
    pairs = tuple(pairs)
    keys = jax.random.split(jax.random.PRNGKey(rows), 5)
    x = (jax.random.normal(keys[0], (WORLD * rows, HIDDEN)) * 2).astype(jnp.bfloat16)
    x = x.at[3].set(0)  # a padded row
    w13 = (jax.random.normal(keys[1], (HIDDEN, 2 * INTER)) * 32).astype(
        jnp.float8_e4m3fn
    )
    s13 = jax.random.uniform(keys[2], (1, 2 * INTER), minval=2e-4, maxval=6e-4)
    w2 = (jax.random.normal(keys[3], (INTER, HIDDEN)) * 32).astype(jnp.float8_e4m3fn)
    s2 = jax.random.uniform(keys[4], (1, HIDDEN), minval=2e-4, maxval=6e-4)
    weights = tuple(jnp.tile(a, (WORLD, 1)) for a in (w13, s13, w2, s2))
    assert se.is_pair_supported(x[:rows], w13, s13[0], w2, s2[0])
    spec = P("d")

    def run(local, *args):
        return jax.jit(
            jax.shard_map(
                local,
                mesh=mesh,
                in_specs=(spec,) * len(args),
                out_specs=spec,
                check_vma=False,
            )
        )(*args)

    def unfused(x, w13, s13, w2, s2):
        h = se.fp8_swiglu_gate_up(x, w13, s13[0], limit=LIMIT)
        return se.fp8_swiglu_down(h, w2, s2[0])

    def paired(x, w13, s13, w2, s2, rank):
        return se.fp8_swiglu_mlp_pair(
            x, w13, s13[0], w2, s2[0], rank[0], pairs=pairs, limit=LIMIT
        )

    want = run(unfused, x, *weights)
    got = run(paired, x, *weights, jnp.arange(WORLD, dtype=jnp.int32))
    assert got.shape == (WORLD * rows, HIDDEN) and got.dtype == jnp.bfloat16
    assert np.any(np.asarray(want) != 0)
    np.testing.assert_array_equal(
        np.asarray(got.view(jnp.uint16)), np.asarray(want.view(jnp.uint16))
    )


@pytest.mark.parametrize("rows", [16, 32])
def test_resident_down_matches_unfused(rows):
    """fp8_down_resident on a down weight copied as u32 words into slot 1 of
    a VMEM buffer (as the chip-pair gate_up kernel stages it into the push
    expert kernel's weight slots) gives fp8_swiglu_down bit for bit."""
    if not (jax.default_backend() == "tpu" and get_tpu_version() == 7):
        pytest.skip("needs a tpu7x TensorCore")
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    keys = jax.random.split(jax.random.PRNGKey(rows), 3)
    h = (jax.random.normal(keys[0], (rows, INTER)) * 4).astype(jnp.bfloat16)
    h = h.at[3].set(0)  # a padded row
    w2 = (jax.random.normal(keys[1], (INTER, HIDDEN)) * 32).astype(jnp.float8_e4m3fn)
    s2 = jax.random.uniform(keys[2], (HIDDEN,), minval=2e-4, maxval=6e-4)
    # The push expert kernel's served slots: 2 x (hidden / 8, 2 x 2560) words.
    slots = (2, HIDDEN // 8, 2 * 2560)

    def stage(w2_hbm, buf, sem):
        words = w2_hbm.bitcast(jnp.uint32)
        k, n = words.shape
        pltpu.make_async_copy(words, buf.at[1, pl.ds(0, k), pl.ds(0, n)], sem).start()

    def staged(h, w2, s2):
        buf, sem = pl.pallas_call(
            stage,
            out_shape=(pltpu.VMEM(slots, jnp.uint32), pltpu.SemaphoreType.DMA),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=(
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
            ),
            # The copy is left in flight for fp8_down_resident to wait.
            compiler_params=pltpu.CompilerParams(disable_semaphore_checks=True),
        )(w2)
        return se.fp8_down_resident(h, buf, sem, s2, index=1)

    want = jax.jit(se.fp8_swiglu_down)(h, w2, s2)
    got = jax.jit(staged)(h, w2, s2)
    assert np.any(np.asarray(want) != 0)
    np.testing.assert_array_equal(
        np.asarray(got.view(jnp.uint16)), np.asarray(want.view(jnp.uint16))
    )
