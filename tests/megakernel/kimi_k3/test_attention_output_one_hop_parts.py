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
"""The one-hop attention-output reduction in column parts
(decode_megakernel._reduce_one_hop_attention_output_in_parts) on 32 interpreted ranks:
in one part and in two, the full-rows form (B2x8/B4x4 verifies: both cores get their
pair's rows, with or without each part's cross-host partials forwarded die-to-die) and
the single-owner form (B8x4: each core its own half of them) carry the bits of the
one-hop sums, with no races."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

HIDDEN = 7168  # the model's: a column half of 28 tiles, two parts of 16 and 12
# (DP group rows, single owner, BF16 host sums, wire slot rows): the B2x8/B4x4 verifies'
# full rows (unpadded slots) and the B8x4 verify's single owners (whole BF16 tiles).
FORMS = ((8, False, True, 56), (16, True, False, 64))


def _on_32_ranks(rows, single_owner, bf16_host, slot_rows, parts, forward_parts):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    def reduce(comm, out, send_slots, host_slots, sends, recvs, part_semaphores):
        out[...] = jnp.zeros(out.shape, out.dtype)
        dm._reduce_one_hop_attention_output_in_parts(
            comm,
            out,
            send_slots,
            host_slots,
            sends,
            recvs,
            (part_semaphores.at[0], part_semaphores.at[1]),
            rows // 4,
            slot_rows=slot_rows,
            single_owner=single_owner,
            bf16_host=bf16_host,
            parts=parts,
            project_tiles=lambda tiles: None,
            forward_parts=forward_parts,
        )

    call = pl.pallas_call(
        reduce,
        out_shape=jax.ShapeDtypeStruct((rows // 4, HIDDEN), jnp.bfloat16),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.VMEM((8 * slot_rows, 128), jnp.bfloat16),
            pltpu.VMEM((4, 8 * slot_rows, 128), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((2, max(parts - 1 + forward_parts, 1))),
        ],
        compiler_params=pltpu.CompilerParams(collective_id=0),
    )
    mesh = Mesh(
        np.asarray(sorted(jax.devices("cpu"), key=lambda d: d.id)[:32]), ("tp",)
    )
    return jax.jit(
        jax.shard_map(
            lambda x: call(x[0])[None],
            mesh=mesh,
            in_specs=P("tp"),
            out_specs=P("tp"),
            check_vma=False,
        )
    )


def _one_hop_sums(comm, rows, bf16_host):
    """Every rank's pair's [rows / 4, HIDDEN] rows as the one-hop forms sum them: column
    half l from the group's lane-l ranks' BF16 wires, each host's four pairs in pair
    order (FP32, rounded to BF16 at ``bf16_host``), then the two hosts in order."""
    import jax.numpy as jnp
    import numpy as np

    half = HIDDEN // 2
    held = rows // 4
    wires = jnp.asarray(comm).astype(jnp.bfloat16).astype(jnp.float32)
    out = np.zeros((32, held, HIDDEN), np.float32)
    for rank in range(32):
        group, pair = rank // 16, (rank % 8) // 2
        pair_rows = slice(pair * held, (pair + 1) * held)
        for lane in range(2):
            host_sums = []
            for host in range(2):
                sources = [group * 16 + host * 8 + 2 * q + lane for q in range(4)]
                total = jnp.sum(
                    jnp.stack([wires[s, pair_rows, :half] for s in sources]), axis=0
                )
                if bf16_host:
                    total = total.astype(jnp.bfloat16).astype(jnp.float32)
                host_sums.append(total)
            out[rank, :, lane * half : (lane + 1) * half] = np.asarray(
                host_sums[0] + host_sums[1]
            )
    return np.asarray(jnp.asarray(out).astype(jnp.bfloat16)).view(np.uint16)


def _parts_on_32_ranks():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu

    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        for rows, single_owner, bf16_host, slot_rows in FORMS:
            keys = jax.random.split(jax.random.key(rows), 2)
            scale = 1 + 30 * jax.random.uniform(keys[1], (32, rows, 1))
            comm = jax.random.normal(keys[0], (32, rows, 8192), jnp.float32) * scale
            want = _one_hop_sums(comm, rows, bf16_host)
            held = rows // 4
            if single_owner:
                # Each core gets only its own half of its pair's rows.
                kept = (np.arange(held)[None, :] < held // 2) == (
                    np.arange(32)[:, None] % 2 == 0
                )
            else:
                kept = np.ones((32, held), bool)
            # (parts, forwarded parts): the full rows also with forwarded crossings.
            splits = [(1, 0), (2, 0)]
            if not single_owner:
                splits += [(1, 1), (2, 1), (2, 2)]
            for parts, forward_parts in splits:
                pltpu.reset_tpu_interpret_mode_state()
                got = jax.block_until_ready(
                    _on_32_ranks(
                        rows, single_owner, bf16_host, slot_rows, parts, forward_parts
                    )(comm)
                )
                got = np.asarray(got).view(np.uint16)
                form = (rows, single_owner, parts, forward_parts)
                assert (got[kept] == want[kept]).all(), form
                assert not interpret_pallas_call.races.races_found, form


def test_one_hop_parts_on_32_interpreted_ranks():
    root = Path(__file__).resolve().parents[3]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        # The interpreted kernel's BF16 roundings of FP32 sums must not be folded away.
        "XLA_FLAGS": "--xla_force_host_platform_device_count=32"
        " --xla_allow_excess_precision=false",
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    code = (
        "from tests.megakernel.kimi_k3 import test_attention_output_one_hop_parts "
        "as t; t._parts_on_32_ranks()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
