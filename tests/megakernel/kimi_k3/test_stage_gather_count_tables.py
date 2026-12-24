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
"""The stage latent all-gather (fused.latent_all_gather_shared) with the v2
visit tables as its ``count_tables`` on 8 interpreted ranks: its other outputs
are unchanged, each rank's tables are ``build_visits``' of its counts, and its
busiest count is the most routes of any rank."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

TOKENS, LAYERS, SLOT = 512, 3, 2
# A token-owner permutation, as a stage's ring tables may carry.
OWNERS = (3, 0, 5, 1, 7, 2, 6, 4)


def _gather_on_8_ranks():
    import types

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic import tpu_info
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3 import config
    from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_megakernel as k
    from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_moe import fused
    from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_moe.v2 import entry

    # The kernel's tile choices read the core's parameters: a TPU7x core's, on these CPU
    # devices.
    tpu7x = tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion.TPU_7X, 1)
    tpu_info.get_tpu_info = pltpu.get_tpu_info = lambda *args, **kwargs: tpu7x
    config.install(config.KernelConfig())
    n, rows = 8, TOKENS // 8
    chips = [(0, 0), (1, 0), (0, 1), (1, 1)]
    records = [
        types.SimpleNamespace(coords=(*chips[r // 2], 0), core_on_chip=r % 2)
        for r in range(n)
    ]
    tables = k.stage_ring_tables(records, OWNERS)
    mesh = Mesh(np.asarray(jax.devices()[:n]), ("k3_sp",))
    rng = np.random.default_rng(0)
    latent = jnp.asarray(rng.standard_normal((n, rows, 2, 1792)), jnp.bfloat16)
    hidden = jnp.asarray(rng.standard_normal((n, rows, 7168)), jnp.bfloat16)
    gate_up = jnp.asarray(
        rng.standard_normal((n, LAYERS, 7168, 6144)) * 0.02, jnp.bfloat16
    )
    popular = (
        rng.random(896) ** 6
    )  # skewed: some experts take more than one 128-row visit
    popular /= popular.sum()
    ids = np.stack(
        [
            [rng.choice(896, 16, replace=False, p=popular) for _ in range(rows)]
            for _ in range(n)
        ]
    )
    probs = rng.random((n, rows, 16)).astype(np.float32)
    probs[:, ::7, 3] = 0  # some dropped routes
    ids = jnp.asarray(ids.astype(np.int32).reshape(n, rows // 8, 128))
    probs = jnp.asarray(probs.reshape(n, rows // 8, 128))
    slot = jnp.full((1,), SLOT, jnp.int32)
    capacity = TOKENS * 16

    def gather(with_tables):
        def body(latent, hidden, slot, gate_up, ids, probs):
            outs = fused.latent_all_gather_shared(
                latent[0],
                hidden[0],
                slot,
                gate_up[0],
                tables,
                ids[0],
                probs[0],
                experts=896,
                local_experts=entry.NE,
                capacity=capacity,
                count_tables=entry.gather_visit_tables(capacity)
                if with_tables
                else None,
            )
            return tuple(
                o[None] for o in (*outs[:6], *(outs[6] if with_tables else ()))
            )

        return jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(P("k3_sp"),) * 2 + (P(),) + (P("k3_sp"),) * 3,
                out_specs=P("k3_sp"),
                check_vma=False,
            )
        )

    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()):
        outs = []
        for with_tables in (False, True):
            pltpu.reset_tpu_interpret_mode_state()
            outs.append(
                [
                    np.asarray(o)
                    for o in jax.block_until_ready(
                        gather(with_tables)(latent, hidden, slot, gate_up, ids, probs)
                    )
                ]
            )
        plain, built = outs
        for a, b in zip(plain, built[:6], strict=True):
            assert a.tobytes() == b.tobytes()
        counts = plain[4]
        # routed_experts_v2 takes the busiest count for a pmax of the ranks' route
        # counts.
        assert (plain[5] == counts.sum(1).max()).all()
        for rank in range(n):
            vis, nvs, nv = entry.build_visits(
                min(capacity, entry.CHUNK), jnp.asarray(counts[rank]), SLOT * entry.NE
            )
            want = [table for rows_ in entry.RCS for table in vis[rows_]] + [nvs, *nv]
            for got, table in zip(built[6:], want, strict=True):
                np.testing.assert_array_equal(got[rank], np.asarray(table))


def test_count_tables_are_each_ranks_visit_tables_on_8_interpreted_ranks():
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
        "from tests.megakernel.kimi_k3 import test_stage_gather_count_tables as t; "
        "t._gather_on_8_ranks()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
