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
"""Compile-only guard: the fused MLA DSpark draft of 7-draft verifies (8-row
sequences) under attention DP2 x DCP16 fits TPU7x VMEM at every DP2 spec batch
that drafts them (B2/B4/B8), with serving's 128-entry block tables and FP8 pools.
Each fused call is compiled as the decoder drafts it (``MlaDsparkDraft.parts``)
for the 32 devices of tpu7x:2x2x4 from abstract operands (no device, no weights),
with the Kimi-K3.1 DSpark draft's dimensions, in a subprocess (kernel modules read
the process-wide kernel config at import)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.tpu_test

DP = 2
ROWS = 8
PAGES = 128


def _weights(c):
    """One rank's kernel weights (``dspark_mla.kernel_weight_shards``, the
    head-sharded ones holding ``DP`` shards' heads)."""
    import jax
    import jax.numpy as jnp

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dspark_mla, dspark_mla_kernel

    heads = c.heads // dspark_mla.RANKS * DP
    layers, hidden, mlp = c.layers, c.hidden, dspark_mla.MLP_PADDED
    shapes = {
        "ln1": (layers, 1, hidden),
        "ln2": (layers, 1, hidden),
        "q_norm": (layers, 1, c.q_lora),
        "kv_norm": (layers, 1, dspark_mla.LANES),
        "context_norm": (1, hidden),
        "final_norm": (1, hidden),
        "mask_embed": (1, hidden),
        "rot": (c.rope, c.rope),
        "qkv_tile": (layers, hidden, dspark_mla.TILE),
        "context_tile": (hidden, dspark_mla.TILE),
        "q_b": (layers, c.q_lora, heads * (c.nope + dspark_mla.TILE)),
        "w_uk": (layers, heads, c.nope, c.kv_lora),
        "w_uv": (layers, heads, c.kv_lora, c.v_head),
        "o": (layers, heads * c.v_head, hidden),
        "gate": (layers, hidden, mlp),
        "up": (layers, hidden, mlp),
        "down": (layers, mlp, hidden),
        "fc": (dspark_mla.FC_IN, dspark_mla.CHUNK),
        "w2t": (c.markov_rank, c.vocab // dspark_mla.RANKS),
        "w1": (c.vocab, c.markov_rank),
        "lm_head": (hidden, c.vocab // dspark_mla.RANKS),
        "embed": (c.vocab // dspark_mla.RANKS, hidden),
    }
    weights = {
        name: jax.ShapeDtypeStruct(shape, jnp.bfloat16)
        for name, shape in shapes.items()
    }
    weights["rope"] = jax.ShapeDtypeStruct((1 << 20, 2 * c.rope), jnp.float32)
    return {name: weights[name] for name in dspark_mla_kernel.WEIGHT_NAMES}


def _compile_parts(batch: int) -> None:
    """Compile each fused call of a B``batch`` x 8 verify's draft (run in a fresh
    process)."""
    from vllm_torchtpu.megakernel.kimi_k3 import config

    config.install(config.KernelConfig(attention_dp=DP, dcp_group=16))
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3 import layout
    from vllm_torchtpu.megakernel.kimi_k3.draft_mla import MlaDsparkDraft
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dspark_mla, dspark_mla_kernel

    c = dspark_mla.MlaDraftConfig(
        heads=96, markov_rank=512, aux_layers=(76, 80, 84, 88, 92)
    )
    topology = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x4")
    mesh = Mesh(np.array(topology.devices[: dspark_mla.RANKS]), ("tp",))
    cache = layout.cache_layout("fp8")
    for requests in sorted(
        {len(part) for part in MlaDsparkDraft.parts(batch, DP, ROWS)}
    ):
        operands = (
            _weights(c),
            tuple(
                jax.ShapeDtypeStruct(
                    (1 + requests * PAGES, *cache.block_shape), jnp.dtype(cache.dtype)
                )
                for _ in range(c.layers)
            ),
            jax.ShapeDtypeStruct(
                (len(c.aux_layers), requests * ROWS, c.hidden), jnp.bfloat16
            ),
            jax.ShapeDtypeStruct(
                (requests, ROWS, c.vocab // dspark_mla.RANKS), jnp.float32
            ),
            jax.ShapeDtypeStruct((requests, 128), jnp.int32),
            *(jax.ShapeDtypeStruct((requests,), jnp.int32) for _ in range(3)),
            jax.ShapeDtypeStruct((requests, PAGES), jnp.int32),
        )
        fused = dspark_mla_kernel.fused_draft_local(
            c,
            requests=requests,
            pages=PAGES,
            block=min(c.block, ROWS - 1),
            rows=ROWS,
            attention_dp=DP,
        )
        call = jax.shard_map(
            fused, mesh=mesh, in_specs=P(), out_specs=P(), check_vma=False
        )
        with jax.set_mesh(mesh):
            text = jax.jit(call).lower(*operands).compile().as_text()
        assert "dspark_mla_fused_draft" in text, f"{requests} requests: no draft kernel"


@pytest.mark.parametrize("batch", [2, 4, 8])
def test_dp2_seven_draft_mla_draft_compiles_at_serving_tables(batch):
    root = Path(__file__).resolve().parents[3]
    path = [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "ALLOW_MULTIPLE_LIBTPU_LOAD": "1",
        "PYTHONPATH": os.pathsep.join(path),
    }
    code = (
        "from tests.megakernel.kimi_k3.test_dspark_mla_vmem import _compile_parts; "
        f"_compile_parts({batch})"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
