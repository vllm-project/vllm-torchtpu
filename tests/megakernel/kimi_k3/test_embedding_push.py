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
"""The vocab-sharded embedding's row push (prefill_megakernel.embedding_rows)
on 8 interpreted ranks: every rank's rows match, bit for bit, the BF16
reduce-scatter of each rank's matched table rows, with most or all ids in one
shard, ids outside the vocab, -0 and subnormal entries, with no races."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

RANKS, ROWS, VOCAB, WIDTH = 8, 16, 64, 256


def _push_on_8_ranks():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_megakernel as k

    n, seq = RANKS, RANKS * ROWS
    mesh = Mesh(np.asarray(jax.devices()[:n]), ("k3_sp",))
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 1 << 16, (n, VOCAB, WIDTH), dtype=np.uint16)
    # No NaN or Inf, so the sums below stay exact.
    bits[(bits & 0x7F80) == 0x7F80] &= 0xBFFF
    bits[:, ::3, ::5] = 0x8000  # -0
    bits[:, 1::3, ::7] &= 0x807F  # subnormals and +0
    table = jnp.asarray(bits.view(jnp.bfloat16))
    # Most tokens in vocab shard 0 (as in real text), odd and even rows, padding
    # (-1) and ids past the vocab; then every token in shard 0.
    skewed = np.where(
        rng.random(seq) < 0.8,
        rng.integers(0, VOCAB, seq),
        rng.integers(0, n * VOCAB, seq),
    )
    skewed[rng.random(seq) < 0.05] = -1
    skewed[rng.random(seq) < 0.03] = n * VOCAB + 5
    valid = jnp.asarray(rng.random((n, ROWS)) < 0.9)

    def pushed(tokens, table, valid):
        token_ids = jax.lax.all_gather(tokens[0], "k3_sp").reshape(seq)
        return k.embedding_rows(
            token_ids,
            table[0],
            valid[0],
            axis_name="k3_sp",
            ranks=n,
            collective_id=54,
            tile=8,
        )[None]

    def summed(tokens, table, valid):
        token_ids = jax.lax.all_gather(tokens[0], "k3_sp").reshape(seq)
        local_ids = token_ids - jax.lax.axis_index("k3_sp") * VOCAB
        matched = (local_ids >= 0) & (local_ids < VOCAB)
        partial = jnp.where(
            matched[:, None], table[0][jnp.clip(local_ids, 0, VOCAB - 1)], 0
        )
        hidden = jax.lax.psum_scatter(partial, "k3_sp", scatter_dimension=0, tiled=True)
        return jnp.where(valid[0][:, None], hidden, 0)[None]

    def run(f, tokens):
        op = jax.jit(
            jax.shard_map(
                f,
                mesh=mesh,
                in_specs=(P("k3_sp"),) * 3,
                out_specs=P("k3_sp"),
                check_vma=False,
            )
        )
        got = jax.block_until_ready(op(tokens, table, valid))
        return np.asarray(got).view(np.uint16)

    for ids in (skewed, rng.integers(0, VOCAB, seq)):
        tokens = jnp.asarray(ids.reshape(n, ROWS).astype(np.int32))
        want = run(summed, tokens)
        # The sum flushes subnormals and -0 to +0.
        assert not ((want & 0x7F80) == 0)[want != 0].any()
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
            pltpu.reset_tpu_interpret_mode_state()
            got = run(pushed, tokens)
            assert not interpret_pallas_call.races.races_found
        assert (got == want).all(), np.argwhere(got != want)[:8]


def test_embedding_push_matches_the_reduce_scatter_on_8_interpreted_ranks():
    root = Path(__file__).resolve().parents[3]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=8",
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    code = (
        "from tests.megakernel.kimi_k3 import test_embedding_push as t; "
        "t._push_on_8_ranks()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
