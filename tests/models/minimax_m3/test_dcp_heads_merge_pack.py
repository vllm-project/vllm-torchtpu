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
"""(host devices, interpret) `msa_dcp_heads._merge_partials_a2a` packs each
head block's f32 LSEs into its partial's all-to-all: the LSE bits round-trip
(subnormals and -inf included) and the merge equals the two separate
all-to-alls of partials and LSEs bit for bit, at DCP 4 with dead rows."""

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
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_fp4
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H

    def two_all_to_alls(out, lse, axis):
        num_heads, num_tokens, head_dim = out.shape
        dcp = jax.lax.axis_size(axis)
        local = num_heads // dcp
        parts = out.reshape(dcp, local, num_tokens, head_dim)
        lses = lse.reshape(dcp, local, num_tokens).transpose(0, 2, 1)
        parts = jax.lax.all_to_all(parts, axis, 0, 0, tiled=True)
        lses = jax.lax.all_to_all(lses, axis, 0, 0, tiled=True)
        hadamard = jnp.asarray(msa_fp4.hadamard(head_dim), jnp.bfloat16)
        merged = msa_dcp.merge_partials(parts, lses, hadamard, interpret=True)
        return merged.reshape(num_tokens, local, head_dim)

    dcp, Hl, D = 4, 8, 128
    mesh = Mesh(np.array(jax.devices()).reshape(2, dcp), ("g", "d"))
    spec = P(("g", "d"))
    sh = NamedSharding(mesh, spec)
    for rows in (8, 96, 136, 192):
        rng = np.random.default_rng(rows)
        out = rng.standard_normal((8, dcp * Hl, rows, D)).astype(np.float32)
        lse = (rng.standard_normal((8, dcp * Hl, rows)) * 3 + 5).astype(np.float32)
        dead = rng.uniform(size=(8, 1, rows)) < 0.25
        dead[0] = dead[4] = False
        out = np.where(dead[..., None], 0.0, out)
        lse = np.where(dead, -np.inf, lse).astype(np.float32)
        lse[1, 0, 0] = 1e-40
        out_bf = jnp.asarray(out, jnp.bfloat16)

        packed = H._pack_partials(out_bf[1], jnp.asarray(lse[1]))
        assert packed.shape == (dcp * Hl, rows + -(-2 * rows // D), D), packed.shape
        parts, lses = H._unpack_partials(packed, rows, jnp.bfloat16)
        assert np.array_equal(np.asarray(lses).view(np.int32), lse[1].view(np.int32))
        assert np.array_equal(
            np.asarray(parts.astype(jnp.float32)),
            np.asarray(out_bf[1].astype(jnp.float32)),
        )

        o_d, l_d = jax.device_put(out_bf, sh), jax.device_put(jnp.asarray(lse), sh)

        def run(fn):
            f = jax.shard_map(lambda o, l: fn(o[0], l[0])[None], mesh=mesh,
                              in_specs=(spec, spec), out_specs=spec, check_vma=False)
            return np.asarray(jax.jit(f)(o_d, l_d).astype(jnp.float32))

        want = run(lambda o, l: two_all_to_alls(o, l, "d"))
        got = run(lambda o, l: H._merge_partials_a2a(o, l, "d", interpret=True))
        assert np.all(np.isfinite(got))
        assert np.array_equal(got.view(np.int32), want.view(np.int32)), rows
    print("OK")
    """
)


@pytest.mark.timeout(900)
def test_merge_partials_a2a_packs_lses_bitwise():
    res = subprocess.run(
        [sys.executable, "-c", _E2E], capture_output=True, text=True, timeout=880
    )
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert "OK" in res.stdout
