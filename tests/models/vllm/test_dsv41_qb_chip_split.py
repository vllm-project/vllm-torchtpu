# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TPU_DEEPSEEK_V41_QB_CHIP_SPLIT gives the single-core Q-B projection.

The paired kernel runs on the two TensorCores of each tpu7x chip, so the check
needs a tpu7x host's 8 devices and is skipped elsewhere.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.distributed.ep_mesh import chip_groups
from vllm_torchtpu.kernels.attention_preprocessing import qb_rope
from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import get_tpu_version
from vllm_torchtpu.models.vllm.deepseek_v41.v2 import preprocess_ops

WORLD = 8


def _on_tpu7x() -> bool:
    return (
        jax.default_backend() == "tpu"
        and len(jax.devices()) >= WORLD
        and get_tpu_version() == 7
    )


# 128 rows per rank is past PAIR_MAX_ROWS: those steps keep the single-core
# kernel. 8, 10 and 40 rows (the DSpark draft's) pair in 16 and 48-row slots;
# 1, 3 and 33 copy out fewer rows (8, 8, 40) than their slots hold.
@pytest.mark.parametrize(
    "rows", [1, 3, 8, 10, 16, 33, 40, 48, qb_rope.PAIR_MAX_ROWS, 128]
)
def test_pairs_match_single_core(rows):
    if not _on_tpu7x():
        pytest.skip("needs the 8 TensorCores of a tpu7x host")
    devices = jax.devices()[:WORLD]
    mesh = Mesh(np.array(devices), ("d",))
    ids = np.zeros((WORLD, 2), np.int32)
    for group in chip_groups(devices):
        for half, rank in enumerate(group):
            ids[rank] = (group[1 - half], half)
    keys = jax.random.split(jax.random.PRNGKey(rows), 4)
    qr = jax.random.normal(keys[0], (WORLD * rows, 1280)).astype(jnp.bfloat16)
    qr = qr.at[3].set(0)  # a padded row
    w = (jax.random.normal(keys[1], (1280, 32768)) * 64).astype(jnp.float8_e4m3fn)
    scale = jax.random.uniform(keys[2], (1, 32768), minval=1e-4, maxval=2e-4)
    rope = jax.random.uniform(keys[3], (WORLD * rows, 64), minval=-1.0, maxval=1.0)
    head = w[:, : qb_rope.head_columns(1280, 64)]
    weights = tuple(jnp.tile(a, (WORLD, 1)) for a in (w, scale, head))
    # Each core's paired head: the first pairs of its half's first window.
    pair_heads = jnp.concatenate(
        [w[:, slice(*qb_rope.pair_head_columns(1280, 64, half))] for _, half in ids]
    )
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

    want = run(preprocess_ops._qb, qr, *weights[:2], weights[2], rope)
    pairs = tuple((int(mate), int(half)) for mate, half in ids)
    rank = jnp.arange(WORLD, dtype=jnp.int32).reshape(WORLD, 1)
    got = run(
        functools.partial(preprocess_ops._qb_pairs, pairs=pairs),
        qr,
        *weights[:2],
        pair_heads,
        rope,
        rank,
    )
    assert got.shape == (WORLD * rows, 64, 512) and got.dtype == jnp.bfloat16
    assert np.any(np.asarray(want) != 0)
    np.testing.assert_array_equal(
        np.asarray(got.view(jnp.uint16)), np.asarray(want.view(jnp.uint16))
    )
