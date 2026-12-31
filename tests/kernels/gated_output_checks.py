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
"""`mla_gated_output_reduce_scatter_shard` in the Pallas interpreter on 8
devices, against the float32 sum of every device's unfused output.

`test_mla_gated_output.py` runs it on 8 CPU devices in a subprocess (the
CPU device count is fixed when JAX starts).

Run:  JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 \
          python gated_output_checks.py
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.mla import gated_output

N, RING = 8, (0, 2, 4, 6, 7, 5, 3, 1)
# Small shapes the interpreter runs fast: 256 tokens per device make 16 ring
# blocks of 16 rows.
TOKENS, HEADS, LATENT, V_DIM, HIDDEN = 256, 2, 128, 128, 256


def _f32(a):
    return a.astype(jnp.float32)


def _unfused(attn, x, w_uv, w_gate, w_o):
    """The output with the kernel's bf16 roundings, as XLA ops. The products
    run in f32 (exact for bf16 inputs): XLA's CPU dot takes no bf16 inputs
    with an f32 result."""
    v = jnp.einsum("thl,hlv->thv", _f32(attn), _f32(w_uv))
    v = v.astype(jnp.bfloat16).reshape(attn.shape[0], -1)
    gate = jnp.dot(_f32(x), _f32(w_gate).T).astype(jnp.bfloat16)
    y = _f32(v) * jax.nn.sigmoid(_f32(gate))
    out = jnp.dot(_f32(y.astype(jnp.bfloat16)), _f32(w_o).T)
    return out.astype(jnp.bfloat16)


def main() -> None:
    rng = np.random.default_rng(0)

    def array(*shape, scale=1.0):
        return jnp.asarray(rng.standard_normal(shape) * scale, jnp.bfloat16)

    width = HEADS * V_DIM
    args = (
        array(N * TOKENS, HEADS, LATENT),
        array(N * TOKENS, HIDDEN),
        array(N * HEADS, LATENT, V_DIM, scale=LATENT**-0.5),
        array(N * width, HIDDEN, scale=HIDDEN**-0.5),
        array(N * HIDDEN, width, scale=width**-0.5),
    )
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    for group in (None, 1, 4):

        def fused(*a, group=group):
            return gated_output.mla_gated_output_reduce_scatter_shard(
                *a,
                axis_name="x",
                num_devices=N,
                ring=RING,
                collective_id=0,
                group=group,
                interpret=True,
            )

        run = jax.jit(
            jax.shard_map(
                fused, mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False
            )
        )
        height = TOKENS // (2 * N)
        got = np.asarray(run(*args), np.float32).reshape(N, 2 * height, HIDDEN)
        parts = [np.split(np.asarray(a), N) for a in args]
        total = sum(
            np.asarray(_unfused(*(p[d] for p in parts)), np.float32) for d in range(N)
        )
        for device in range(N):
            pos = RING.index(device)
            blocks = ((pos + 1) % N, N + (pos - 1) % N)
            want = np.concatenate(
                [total[b * height : (b + 1) * height] for b in blocks]
            )
            # The bf16 roundings of each device's output, then of each of the
            # 7 ring hops.
            np.testing.assert_allclose(
                got[device], want, rtol=0, atol=0.03 * np.abs(total).max()
            )
    print("ok")


if __name__ == "__main__":
    main()
