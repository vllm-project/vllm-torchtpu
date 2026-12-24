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
"""The B32x4/B48x4/B64x4 verifies' held embedding rows sent by their owners
(decode_megakernel._receive_held_embedding_rows, EMBEDDING_HOLDER_SHAPES) on 32
interpreted DP2 ranks, against the XLA TP sum they replace."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_test

# A rank's vocabulary shard and the rows' width (two 128-column halves).
VOCABULARY, HIDDEN = 16, 256


def _check(held_rows, shards):
    """(32 CPU devices) every rank's held rows have the TP sum's bits, with ids
    from the first ``shards`` vocabulary shards."""
    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    tokens_per_pair = 2 * held_rows
    batch = 4 * tokens_per_pair
    rng = np.random.default_rng(held_rows)
    table = rng.standard_normal((32, VOCABULARY, HIDDEN)).astype(jnp.bfloat16)
    table[:, :, ::7] = -0.0
    table[:, :, 3::7] = 0.0
    tokens = rng.integers(0, shards * VOCABULARY, batch).astype(np.int32)
    tokens[:4] = [-1, 32 * VOCABULARY, tokens[4], tokens[4]]  # out of range, repeated

    def owned_rows(table, tokens):
        # decode_local's owner rows: zero elsewhere, signed zeros cleared, halves
        # packed in words.
        rank = jax.lax.axis_index("tp")
        local_ids = tokens - rank * VOCABULARY
        local = table[jnp.clip(local_ids, 0, VOCABULARY - 1)]
        local = jnp.where(
            ((local_ids >= 0) & (local_ids < VOCABULARY))[:, None] & (local != 0),
            local,
            jnp.zeros((), local.dtype),
        )
        bits = jax.lax.bitcast_convert_type(local, jnp.uint16).astype(jnp.uint32)
        return (bits[:, HIDDEN // 2 :] << 16) | bits[:, : HIDDEN // 2]

    def tp_sum(table, tokens):
        # decode_local's BF16 TP sum.
        rank = jax.lax.axis_index("tp")
        local_ids = tokens - rank * VOCABULARY
        local = table[jnp.clip(local_ids, 0, VOCABULARY - 1)]
        return jax.lax.psum(
            jnp.where(((local_ids >= 0) & (local_ids < VOCABULARY))[:, None], local, 0),
            "tp",
        )

    def kernel(owners, rows, held, inbox, semaphores, entered):
        me = jax.lax.axis_index("tp")
        for offset in range(1, 32):
            pl.semaphore_signal(
                entered,
                1,
                device_id=(me ^ offset,),
                device_id_type=pl.DeviceIdType.MESH,
            )
        pl.semaphore_wait(entered, 31)
        dm._receive_held_embedding_rows(
            rows,
            lambda row: owners[row],
            held,
            inbox,
            semaphores,
            tokens_per_pair=tokens_per_pair,
            sp_owners=4,
            attention_dp=2,
        )

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((held_rows, HIDDEN), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=[
                pltpu.VMEM((held_rows, HIDDEN // 2), jnp.uint32),
                dm.held_embedding_semaphores(held_rows, sp_owners=4, attention_dp=2),
                pltpu.SemaphoreType.REGULAR,
            ],
        ),
        interpret=pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        ),
    )

    def body(table, tokens):
        owners = jnp.clip(tokens // VOCABULARY, 0, 31)
        return call(owners, owned_rows(table[0], tokens))[None], tp_sum(
            table[0], tokens
        )[None]

    mesh = Mesh(np.array(jax.devices()[:32]), ("tp",))
    held, summed = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=(P("tp"), P()),
        out_specs=(P("tp"), P("tp")),
        check_vma=False,
    )(jnp.asarray(table), jnp.asarray(tokens))
    assert not interpret_pallas_call.races.races_found
    held, summed = np.asarray(held).view(np.uint16), np.asarray(summed).view(np.uint16)
    assert (summed[0] == 0x8000).sum() == 0 and (summed[0] == 0).any()
    for r in range(32):
        first = (r % 8) // 2 * tokens_per_pair + r // 16 * held_rows
        np.testing.assert_array_equal(
            held[r], summed[r][first : first + held_rows], err_msg=f"rank {r}"
        )


@pytest.mark.parametrize("shards", [32, 1])  # one shard: one owner sends every row
@pytest.mark.parametrize("held_rows", [16, 24, 32])
def test_held_embedding_rows_are_the_tp_sum(held_rows, shards):
    root = Path(__file__).resolve().parents[3]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=32",
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    code = (
        "from tests.megakernel.kimi_k3 import test_held_embedding_rows as t; "
        f"t._check({held_rows!r}, {shards!r})"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
