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
"""The stage dense FFN's gathered gate/up (prefill_megakernel.dense_gate_up_gathered)
on 8 interpreted ranks: every rank's product matches the all-gathered XLA
product bit for bit (integer-valued operands, so every sum is exact), over a
ring in a non-mesh order, with a narrower last column block and no races."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

RANKS, ROWS, DEPTH, WIDTH = 8, 32, 256, 640
RING = (0, 1, 3, 2, 6, 7, 5, 4)


def _gathered_on_8_ranks():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_megakernel as k

    mesh = Mesh(np.asarray(jax.devices()[:RANKS]), ("k3_sp",))
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.integers(-4, 5, (RANKS, ROWS, DEPTH)), jnp.bfloat16)
    w = jnp.asarray(rng.integers(-4, 5, (RANKS, DEPTH, WIDTH)), jnp.bfloat16)

    def gathered(x, w):
        return k.dense_gate_up_gathered(
            x[0],
            w[0],
            RING,
            axis_name="k3_sp",
            collective_id=55,
            tile_rows=16,
            block_cols=256,
        )[None]

    def reference(x, w):
        rows = jax.lax.all_gather(x[0], "k3_sp", tiled=True)
        return jnp.dot(rows, w[0], preferred_element_type=jnp.float32).astype(
            jnp.bfloat16
        )[None]

    def run(f):
        op = jax.jit(
            jax.shard_map(
                f,
                mesh=mesh,
                in_specs=(P("k3_sp"),) * 2,
                out_specs=P("k3_sp"),
                check_vma=False,
            )
        )
        return np.asarray(jax.block_until_ready(op(x, w))).view(np.uint16)

    want = run(reference)
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        pltpu.reset_tpu_interpret_mode_state()
        got = run(gathered)
        assert not interpret_pallas_call.races.races_found
    assert (got == want).all(), np.argwhere(got != want)[:8]


def test_dense_gate_up_gathered_matches_the_gathered_product_on_8_interpreted_ranks():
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
        "from tests.megakernel.kimi_k3 import test_dense_gate_up_gather as t; "
        "t._gathered_on_8_ranks()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
