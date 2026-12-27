# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TPU_DEEPSEEK_V41_OPROJ_CHIP_SPLIT gives the replicated output projection.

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

from vllm_torchtpu.kernels.deepseek_v41 import output_projection
from vllm_torchtpu.models.vllm.deepseek_v41.common.engram_columns import chip_groups
from vllm_torchtpu.models.vllm.deepseek_v41.v2 import csa2_adapter

WORLD = 8


def _on_tpu7x() -> bool:
    return (
        jax.default_backend() == "tpu"
        and len(jax.devices()) >= WORLD
        and output_projection.get_tpu_version() == 7
    )


# 128 rows per rank is past PAIR_MAX_ROWS: those steps keep the replicated
# kernel. 8 and 40 rows (the DSpark draft's) pair in zero-padded 16 and 48-row
# slots.
# A head of 2 groups is XLA's staged copy; 3 and 4 (every group of the half:
# no wo_a stream) are the decode attention kernel's (``csa2(stage=...)``).
@pytest.mark.parametrize(
    ("head_groups", "x_in_vmem"),
    [(0, False), (2, False), (3, False), (4, False), (3, True)],
    ids=["head0", "head2", "head3", "head4", "head3-vmem-x"],
)
@pytest.mark.parametrize("rows", [8, 16, 40, 48, output_projection.PAIR_MAX_ROWS, 128])
def test_pairs_match_replicated(rows, head_groups, x_in_vmem):
    if not _on_tpu7x():
        pytest.skip("needs the 8 TensorCores of a tpu7x host")
    devices = jax.devices()[:WORLD]
    mesh = Mesh(np.array(devices), ("d",))
    groups = chip_groups(devices)
    ids = np.zeros((WORLD, 2), np.int32)
    for group in groups:
        for half, rank in enumerate(group):
            ids[rank] = (group[1 - half], half)
    keys = jax.random.split(jax.random.PRNGKey(rows), 5)
    x = jax.random.normal(keys[0], (WORLD * rows, 64, 512)).astype(jnp.bfloat16)
    x = x.at[3].set(0)  # a padded row
    wa = (jax.random.normal(keys[1], (4096, 8192)) * 64).astype(jnp.float8_e4m3fn)
    wb = (jax.random.normal(keys[2], (8192, 5120)) * 64).astype(jnp.float8_e4m3fn)
    sa = jax.random.uniform(keys[3], (1, 8192), minval=1e-4, maxval=2e-4)
    sb = jax.random.uniform(keys[4], (1, 5120), minval=1e-4, maxval=2e-4)
    weights = tuple(jnp.tile(w, (WORLD, 1)) for w in (wa, sa, wb, sb))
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

    def replicated(x, wa, sa, wb, sb):
        return csa2_adapter._project_out(x, wa, sa, wb, sb.reshape(-1))

    want = run(replicated, x, *weights)

    # Each core's staged head: the first wo_a groups of its half.
    def pair_heads(halves):
        return jnp.concatenate(
            [
                wa[
                    :,
                    slice(
                        *output_projection.pair_head_columns(h, head_groups=head_groups)
                    ),
                ]
                for h in halves
            ]
        )

    heads = pair_heads(ids[:, 1])
    pairs = tuple((int(mate), int(half)) for mate, half in ids)
    rank = jnp.arange(WORLD, dtype=jnp.int32).reshape(WORLD, 1)
    paired = functools.partial(
        csa2_adapter._project_out_pairs, pairs=pairs, x_in_vmem=x_in_vmem
    )
    if head_groups:
        got = run(paired, x, *weights, rank, heads)
        # The head is read: the mate's columns in its place show.
        wrong = run(paired, x, *weights, rank, pair_heads(1 - ids[:, 1]))
        if rows <= output_projection.PAIR_MAX_ROWS:  # the paired kernel ran
            assert np.any(np.asarray(wrong) != np.asarray(want))
    else:

        def streamed(x, wa, sa, wb, sb, rank):
            return paired(x, wa, sa, wb, sb, rank, None)

        got = run(streamed, x, *weights, rank)
    assert got.shape == (WORLD * rows, 5120) and got.dtype == jnp.bfloat16
    assert np.any(np.asarray(want) != 0)
    np.testing.assert_array_equal(
        np.asarray(got.view(jnp.uint16)), np.asarray(want.view(jnp.uint16))
    )
