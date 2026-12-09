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
"""TPU_MINIMAX_M3_DCP_HEADS_QCAND_GATHER_MAX_TOKENS: (host devices) the query
heads and packed candidates of a DCP-4 DCP-attention step crossing one all-gather
(`msa_dcp_heads._gather_queries_and_candidates`) equal the two all-gathers bit
for bit, NaN and subnormal candidate words included; the flag is read from
`envs` at trace time."""

import subprocess
import sys
import textwrap

import pytest

_E2E = textwrap.dedent(
    """
    import os
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    import numpy as np, jax, jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H

    dcp, Hl, D = 4, 8, 128
    mesh = Mesh(np.array(jax.devices()).reshape(2, dcp), ("g", "d"))
    spec = P(("g", "d"))
    sh = NamedSharding(mesh, spec)
    # C = 64 fills one int16 head row; 40 and 200 leave a padded tail.
    for rows, C in ((8, 64), (64, 64), (96, 64), (96, 40), (64, 200)):
        rng = np.random.default_rng(rows)
        q = jnp.asarray(rng.standard_normal((8, rows, Hl, D)), jnp.bfloat16)
        words = rng.integers(-(2**31), 2**31 - 1, size=(8, rows, C), dtype=np.int64)
        words[0, 0, :3] = (0x7FC00001, 0x00000001, 0x80000000)  # NaN, subnormal, -0
        cand = jnp.asarray(words.astype(np.int32).view(np.float32))
        q_d, c_d = jax.device_put(q, sh), jax.device_put(cand, sh)

        def run(fn):
            f = jax.shard_map(lambda a, b: tuple(x[None] for x in fn(a[0], b[0])),
                              mesh=mesh, in_specs=(spec, spec), out_specs=(spec, spec),
                              check_vma=False)
            return [np.asarray(x) for x in jax.jit(f)(q_d, c_d)]

        def two(a, b):
            return (jax.lax.all_gather(a, "d", axis=1, tiled=True),
                    jax.lax.all_gather(b, "d", axis=0))

        qa, ca = run(two)
        qb, cb = run(lambda a, b: H._gather_queries_and_candidates(a, b, "d"))
        assert qa.shape == qb.shape and ca.shape == cb.shape, (qb.shape, cb.shape)
        assert np.array_equal(qa.view(np.int16), qb.view(np.int16)), rows
        assert np.array_equal(ca.view(np.int32), cb.view(np.int32)), rows

    envs.TPU_MINIMAX_M3_DCP_HEADS_QCAND_GATHER_MAX_TOKENS = 0
    assert H._qcand_max_tokens() == 0
    envs.TPU_MINIMAX_M3_DCP_HEADS_QCAND_GATHER_MAX_TOKENS = 96
    assert H._qcand_max_tokens() == 96
    print("OK")
    """
)


@pytest.mark.timeout(900)
def test_queries_and_candidates_share_one_gather_bitwise():
    res = subprocess.run(
        [sys.executable, "-c", _E2E], capture_output=True, text=True, timeout=880
    )
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert "OK" in res.stdout
