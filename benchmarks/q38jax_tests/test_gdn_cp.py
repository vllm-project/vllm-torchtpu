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
"""fast.gdn_cp (tokens split over 8 CPU devices, state sharded by head) vs a
token-by-token scan.

All 16 qk / 48 v heads; Tl tokens per device (env TL, default 256); decay drawn as in
test_gdn_chunked so the state carries across devices.
"""

import os
import sys

os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
os.environ["Q38JAX_PALLAS_INTERPRET"] = "1"
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../src")
)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from test_gdn_chunked import rel, scan_ref

from q38jax import config as C
from q38jax import fast as Fz
from q38jax import reference as R

if __name__ == "__main__":
    ND, TL, HK, HV, D = 8, int(os.environ.get("TL", 256)), 16, 48, 128
    T = ND * TL
    ks = jax.random.split(jax.random.key(0), 8)
    q = R._l2n(jax.random.normal(ks[0], (T, HK, D)))
    k = R._l2n(jax.random.normal(ks[1], (T, HK, D)))
    v = jax.random.normal(ks[2], (T, HV, D)).astype(jnp.bfloat16)
    A = jax.random.uniform(ks[3], (HV,), minval=1.0, maxval=16.0)
    dt = jax.random.uniform(ks[4], (HV,), minval=1e-3, maxval=0.1)
    dt_bias = dt + jnp.log(-jnp.expm1(-dt))
    g = -A * jax.nn.softplus(jax.random.normal(ks[5], (T, HV)) * 0.5 + dt_bias)
    beta = jax.nn.sigmoid(jax.random.normal(ks[6], (T, HV)))
    s0 = jax.random.normal(ks[7], (HV, D, D)) * 0.05
    a_in = jax.random.normal(jax.random.key(1), (T, C.H)).astype(jnp.bfloat16)
    wz = (jax.random.normal(jax.random.key(3), (1, C.H, HV * D)) * 0.02).astype(
        jnp.bfloat16
    )
    z = R._bf(R.mm(a_in, wz[0])).reshape(T, HV, D)
    norm_w = (1.0 + 0.1 * jax.random.normal(jax.random.key(2), (D,))).astype(
        jnp.bfloat16
    )

    def gate(o):
        of = o.astype(jnp.bfloat16).astype(jnp.float32)
        y = (
            of
            * jax.lax.rsqrt(jnp.mean(of * of, -1, keepdims=True) + 1e-6)
            * norm_w.astype(jnp.float32)
        )
        return (y * jax.nn.sigmoid(z.astype(jnp.float32))).astype(jnp.bfloat16)

    o_r, s_r = jax.jit(lambda *a: scan_ref(*a, rep=HV // HK))(q, k, v, g, beta, s0)
    mesh = Mesh(np.array(jax.devices()), ("x",))

    def flat(x):
        return x.reshape(T, -1)

    f = jax.shard_map(
        lambda q, k, v, a, w, g, b, s: Fz.gdn_cp(
            q, k, v, a, (w, 0), g, b, norm_w[None, None], s, chunk=min(128, TL)
        ),
        in_specs=(P("x"),) * 4 + (P(),) + (P("x"),) * 2 + (P(None, "x"),),
        out_specs=P("x"),
        check_vma=False,
    )
    with jax.set_mesh(mesh):
        y_f, s_f = jax.jit(f)(flat(q), flat(k), flat(v), a_in, wz, g, beta, s0[None])
    print(
        f"TL={TL} y rel={rel(y_f.reshape(T, HV, D), gate(o_r)):.2e} "
        f"state rel={rel(s_f, s_r):.2e}"
    )
