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
"""fast.moe_local (baseline fused EP kernel, interpreted) vs reference.moe_layer on 8
CPU devices.

Cases: random routing, and skewed routing (router biased onto a few experts of one
shard) to exercise multi-tile experts and the no-drop bound. Env: E (experts, default
64), T (tokens; default 2048 = 256 per device, the combine kernel path).
"""

import os
import sys

os.environ["XLA_FLAGS"] = (
    "--xla_force_host_platform_device_count=8 --xla_cpu_collective_timeout_seconds=3600"
    " --xla_cpu_collective_call_terminate_timeout_seconds=3600"
)
os.environ.setdefault("Q38JAX_PALLAS_INTERPRET", "1")
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../src")
)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from synth import synth

from q38jax import config as C
from q38jax import fast as Fz
from q38jax import layout
from q38jax import reference as R

if __name__ == "__main__":
    mesh = Mesh(np.array(jax.devices()), ("x",))
    E, T, L = int(os.environ.get("E", 64)), int(os.environ.get("T", 2048)), 1
    w = synth(layout.weight_specs(mesh, L, E, replicas=1), jax.random.key(0))["moe"]
    for k in ("w13_s", "w2_s"):
        w[k] = jax.device_put(
            jax.random.uniform(jax.random.key(5), w[k].shape, jnp.float32, 0.5, 1.5)
            * 0.02
            / 16,
            w[k].sharding,
        )
    w = jax.jit(
        lambda w: layout.mirror_moe(w, layout.moe_replicas()),
        out_shardings=jax.tree.map(
            lambda s: s.sharding, layout.weight_specs(mesh, L, E)["moe"]
        ),
    )(w)
    wspec = layout.weight_specs(None, L, E)["moe"]

    def rel(a, b):
        a, b = jnp.asarray(a, jnp.float32), jnp.asarray(b, jnp.float32)
        return float(jnp.max(jnp.abs(a - b)) / (jnp.max(jnp.abs(b)) + 1e-30))

    fast = jax.jit(
        jax.shard_map(
            lambda w, x: Fz.moe_local(x, w, 0),
            mesh=mesh,
            in_specs=(wspec, P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    ref = jax.jit(lambda w, x: R.moe_layer(x, jax.tree.map(lambda a: a[0], w)))
    x = (jax.random.normal(jax.random.key(7), (T, C.H)) * 0.5).astype(C.BF16)
    ok = True
    for name, bias, hot in (
        ("random", None, 0),
        ("skewed", 10.0, 12),
        ("skewed_dev0", 10.0, E // 8 - 2),
    ):
        ww, xx = dict(w), x
        if (
            bias is not None
        ):  # every token prefers experts 0..hot-1 (shards 0-1, or shard 0 alone)
            xx = (x.astype(jnp.float32) + 1.0).astype(C.BF16)
            ww["router"] = w["router"].at[:, :, :hot].add(bias / C.H)
        yf, yr = fast(ww, xx), ref(ww, xx)
        e = rel(yf, yr)
        ok &= e < 2e-2 and bool(jnp.all(jnp.isfinite(yf.astype(jnp.float32))))
        print(
            f"{name}: rel={e:.3e} "
            f"max|ref|={float(jnp.max(jnp.abs(yr.astype(jnp.float32)))):.3e}",
            flush=True,
        )
    print("PASS" if ok else "FAIL")
