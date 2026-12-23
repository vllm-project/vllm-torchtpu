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
"""The stage dense FFN's scattered down (prefill_megakernel.dense_down_scattered)
on 8 interpreted ranks: every rank's rows match, bit for bit, XLA's
reduce-scatter tree (chip pairs, then x then y for a rank's first row half, y
then x for its second) over exactly computed partials whose cross-rank sums
round, for ranks numbering the cores in a non-identity bit order, with no
races. The tree itself is read from deviceless tpu7x dumps."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

RANKS, TILE, DEPTH, WIDTH, BLOCK = 8, 16, 128, 384, 128
CORES = (0, 4, 1, 5, 2, 6, 3, 7)  # rank bits 0, 1, 2 -> core bits 2, 0, 1


def _tree(partials, cores):
    """Each rank's rows of XLA's tree sum of ``partials`` [rank, rows, width]."""
    import numpy as np

    rank_at = {c: r for r, c in enumerate(cores)}
    chip = {
        (x, y): partials[rank_at[2 * x + 4 * y]] + partials[rank_at[1 + 2 * x + 4 * y]]
        for x in (0, 1)
        for y in (0, 1)
    }
    x_first = (chip[0, 0] + chip[1, 0]) + (chip[0, 1] + chip[1, 1])
    y_first = (chip[0, 0] + chip[0, 1]) + (chip[1, 0] + chip[1, 1])
    out = []
    for r in range(RANKS):
        rows = slice(r * 2 * TILE, (r + 1) * 2 * TILE)
        out.append(np.concatenate([x_first[rows][:TILE], y_first[rows][TILE:]]))
    return np.stack(out), x_first, y_first


def _scattered_on_8_ranks(width=WIDTH):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_megakernel as k

    assert k.xla_scatter_tree(CORES) and not k.xla_scatter_tree(
        (1, 0, 3, 2, 5, 4, 7, 6)
    )
    mesh = Mesh(np.asarray(jax.devices()[:RANKS]), ("k3_sp",))
    rng = np.random.default_rng(0)
    rows = RANKS * 2 * TILE
    middle = rng.integers(-8, 9, (RANKS, rows, DEPTH)).astype(np.float32)
    # Each rank's partials are exact (integers times a power of two); sums round.
    w = (
        rng.integers(-8, 9, (RANKS, DEPTH, width))
        * (2.0 ** (5 * np.arange(RANKS)))[:, None, None]
    )
    partials = np.einsum("rtk,rkn->rtn", middle, w).astype(np.float32)
    want, x_first, y_first = _tree(partials, CORES)
    assert (x_first.view(np.uint32) != y_first.view(np.uint32)).mean() > 0.1

    def scattered(middle, w):
        return k.dense_down_scattered(
            middle[0],
            w[0],
            CORES,
            axis_name="k3_sp",
            collective_id=57,
            tile_rows=TILE,
            block_cols=BLOCK,
        )[None]

    op = jax.jit(
        jax.shard_map(
            scattered,
            mesh=mesh,
            in_specs=(P("k3_sp"),) * 2,
            out_specs=P("k3_sp"),
            check_vma=False,
        )
    )
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        pltpu.reset_tpu_interpret_mode_state()
        got = np.asarray(
            jax.block_until_ready(
                op(jnp.asarray(middle, jnp.bfloat16), jnp.asarray(w, jnp.bfloat16))
            )
        )
        assert not interpret_pallas_call.races.races_found
    got = got.reshape(want.shape)
    assert (got.view(np.uint32) == want.view(np.uint32)).all(), np.argwhere(
        got != want
    )[:8]


@pytest.mark.parametrize("blocks", [3, 5])
def test_dense_down_scattered_matches_xlas_tree_on_8_interpreted_ranks(blocks):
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
        "from tests.megakernel.kimi_k3 import test_dense_down_scatter as t; "
        f"t._scattered_on_8_ranks({blocks * BLOCK})"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
