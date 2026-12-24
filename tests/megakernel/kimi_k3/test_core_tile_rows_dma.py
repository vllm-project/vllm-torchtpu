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
"""Compile-only guard: each core tile's remote copy (decode_megakernel._core_tile_rows)
moves exactly its rows, so a half sent a tile at a time signals the bytes its
whole-half wait counts. Interpret mode cannot see this: it is how Mosaic sizes the
copy. Compiled for tpu7x from abstract operands (no device) in a subprocess, whose
LLO dump gives each copy's size."""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.tpu_test

ROWS, COLUMNS, CHUNKS = 32, 1792, 4


def _compile(dump):
    """The LLO of copies of a column chunk of a [32, 4 x 1792] BF16 half pair (as the
    gathers send): the whole 16-row half, then each tile of it (``_core_tile_rows``),
    in that order."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    def kernel(value, out, source, landing, sends, recvs):
        rank = jax.lax.axis_index("tp")
        source[...] = value[...]

        def copy(rows):
            chunk = pl.ds(COLUMNS, COLUMNS)
            return pltpu.make_async_remote_copy(
                source.at[rows, chunk],
                landing.at[rows, chunk],
                sends.at[0],
                recvs.at[0],
                device_id=(rank ^ 1,),
                device_id_type=pl.DeviceIdType.MESH,
            )

        copies = [copy(pl.ds(0, ROWS // 2))] + [
            copy(dm._core_tile_rows(start, jnp.minimum(rank, 0)))
            for start in range(0, ROWS // 2, dm.CORE_TILE_SEND_ROWS)
        ]
        for one in copies:
            one.start()
            one.wait_send()
            one.wait_recv()
        out[...] = landing[...]

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((ROWS, CHUNKS * COLUMNS), jnp.bfloat16),
        in_specs=[vmem],
        out_specs=vmem,
        scratch_shapes=[
            pltpu.VMEM((ROWS, CHUNKS * COLUMNS), jnp.bfloat16),
            pltpu.VMEM((ROWS, CHUNKS * COLUMNS), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
        ],
    )
    topology = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x1")
    mesh = Mesh(np.array(topology.devices), ("tp",))
    step = jax.jit(
        jax.shard_map(
            call, mesh=mesh, in_specs=P("tp"), out_specs=P("tp"), check_vma=False
        )
    )
    operand = jax.ShapeDtypeStruct(
        (ROWS * mesh.size, CHUNKS * COLUMNS),
        jnp.bfloat16,
        sharding=NamedSharding(mesh, P("tp")),
    )
    step.lower(operand).compile()


def test_core_tile_copies_move_exactly_their_rows():
    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    root = Path(__file__).resolve().parents[3]
    with tempfile.TemporaryDirectory() as dump:
        env = {
            **os.environ,
            "JAX_PLATFORMS": "cpu",
            "ALLOW_MULTIPLE_LIBTPU_LOAD": "1",
            "PYTHONPATH": os.pathsep.join(
                [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
            ),
            "LIBTPU_INIT_ARGS": f"--xla_jf_dump_to={dump} --xla_jf_dump_llo_text=true "
            "--xla_jf_dump_llo_pass_label_regex=^(packed-bundles-post-ra)$",
        }
        code = (
            "from tests.megakernel.kimi_k3.test_core_tile_rows_dma import _compile; "
            f"_compile({dump!r})"
        )
        done = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True
        )
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
        (llo,) = [
            path
            for path in Path(dump).glob("*shard_map*packed-bundles-post-ra.txt")
            if "schedule-analysis" not in path.name
        ]
        sizes = [
            int(size)
            for size in re.findall(
                r"dma\.general .*?size_in_granules=\*/(\d+)", llo.read_text()
            )
        ]
    tiles = (ROWS // 2) // dm.CORE_TILE_SEND_ROWS
    granules = 2 * COLUMNS // 32  # one BF16 row in 32-byte granules
    assert sizes == [ROWS // 2 * granules] + [dm.CORE_TILE_SEND_ROWS * granules] * tiles
