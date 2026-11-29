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
"""fast.prefill vs reference.prefill on 8 devices, small layer / expert counts.

Needs TPU devices: the QSA SparseCore top-k and attention kernels have no interpret path
(CPU runs stop there). Env L: layers (default 4, one QSA layer).
"""

import os
import sys

os.environ["XLA_FLAGS"] = (
    "--xla_force_host_platform_device_count=8 --xla_cpu_collective_timeout_seconds=3600"
    " --xla_cpu_collective_call_terminate_timeout_seconds=3600"
)  # interpreted kernels are slow
os.environ.setdefault("Q38JAX_PALLAS_INTERPRET", "1")
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../src")
)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh
from synth import synth

from q38jax import config as C
from q38jax import fast as Fz
from q38jax import layout
from q38jax import reference as R


def rel(a, b):
    a, b = jnp.asarray(a, jnp.float32), jnp.asarray(b, jnp.float32)
    return float(jnp.max(jnp.abs(a - b)) / (jnp.max(jnp.abs(b)) + 1e-30))


if __name__ == "__main__":
    mesh = Mesh(np.array(jax.devices()), ("x",))
    # SP QSA: T a multiple of NDEV * SP_PAGE; c0 + T within ML
    L, E, T, ML = int(os.environ.get("L", 4)), 16, C.NDEV * layout.SP_PAGE, 8192
    w = synth(layout.weight_specs(mesh, L, E, replicas=1), jax.random.key(0))
    for k in ("w13_s", "w2_s"):
        w["moe"][k] = jnp.full(w["moe"][k].shape, 0.02 / 16, jnp.float32)
    w["moe"] = jax.jit(
        lambda m: layout.mirror_moe(m, layout.moe_replicas()),
        out_shardings=jax.tree.map(
            lambda s: s.sharding, layout.weight_specs(mesh, L, E)["moe"]
        ),
    )(w["moe"])  # mirrored experts
    st = jax.tree.map(
        lambda s: jax.device_put(
            (jax.random.normal(jax.random.key(3), s.shape) * 0.05).astype(s.dtype),
            s.sharding,
        ),
        layout.state_specs(mesh, ML, L),
    )
    st["kv"] = jax.vmap(layout.kv_replicate)(
        st["kv"]
    )  # devices sharing a cache shard agree
    st["kc"] = jax.vmap(layout.kc_replicate)(st["kc"])
    ids = (jnp.arange(T, dtype=jnp.int32) * 7919) % C.VOCAB
    ple_e = (jax.random.normal(jax.random.key(1), (T, C.H)) * 0.02).astype(C.BF16)
    with jax.set_mesh(mesh):
        fr = jax.jit(R.prefill)
        ff = jax.jit(Fz.prefill)
        for c0 in (0, 1024):
            hr, sr = fr(w, st, ids, ple_e, jnp.int32(c0))
            hf, sf = ff(w, st, ids, ple_e, jnp.int32(c0))
            print(
                f"c0={c0} h rel={rel(hf, hr):.3e}",
                {k: f"{rel(sf[k], sr[k]):.2e}" for k in sr},
            )
