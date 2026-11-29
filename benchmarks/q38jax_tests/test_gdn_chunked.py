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
"""fast.gdn_chunked vs a token-by-token delta-rule scan (one device's 2 qk / 6 v heads),
f32 on CPU.

Decay drawn like the Qwen3-Next init (A in [1, 16], dt in [1e-3, 0.1]) so the state
remembers across the whole sequence; T env (default 8192).
"""

import os
import sys

os.environ["Q38JAX_PALLAS_INTERPRET"] = "1"
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../src")
)
import jax
import jax.numpy as jnp
import numpy as np

from q38jax import fast as Fz
from q38jax import reference as R

T, HK, HV, D = int(os.environ.get("T", 8192)), 2, 6, 128


def scan_ref(q, k, v, g, beta, s0, rep=HV // HK):
    qv = jnp.repeat(q, rep, 1).astype(jnp.float32) * D**-0.5
    kv = jnp.repeat(k, rep, 1).astype(jnp.float32)

    def step(st, x):
        qt, kt, vt, gt, bt = x
        st = st * jnp.exp(gt)[:, None, None]
        u = bt[:, None] * (vt.astype(jnp.float32) - jnp.einsum("hvk,hk->hv", st, kt))
        st = st + u[:, :, None] * kt[:, None, :]
        return st, jnp.einsum("hvk,hk->hv", st, qt)

    return jax.lax.scan(step, s0, (qv, kv, v, g, beta))[::-1]


def rel(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return float(np.max(np.abs(a - b)) / (np.max(np.abs(b)) + 1e-30))


if __name__ == "__main__":
    ks = jax.random.split(jax.random.key(0), 8)
    q = R._l2n(jax.random.normal(ks[0], (T, HK, D)))
    k = R._l2n(jax.random.normal(ks[1], (T, HK, D)))
    v = jax.random.normal(ks[2], (T, HV, D)).astype(jnp.bfloat16)
    A = jax.random.uniform(ks[3], (HV,), minval=1.0, maxval=16.0)
    dt = jax.random.uniform(ks[4], (HV,), minval=1e-3, maxval=0.1)
    dt_bias = dt + jnp.log(-jnp.expm1(-dt))  # softplus^-1
    g = -A * jax.nn.softplus(jax.random.normal(ks[5], (T, HV)) * 0.5 + dt_bias)
    beta = jax.nn.sigmoid(jax.random.normal(ks[6], (T, HV)))
    s0 = jax.random.normal(ks[7], (HV, D, D)) * 0.05
    z = jax.random.normal(jax.random.key(1), (T, HV, D)).astype(jnp.bfloat16)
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

    o_r, s_r = jax.jit(scan_ref)(q, k, v, g, beta, s0)
    for chunk in (64, 128):

        def flat(x):
            return x.reshape(T, -1)

        y_f, s_f = jax.jit(lambda *a, c=chunk: Fz.gdn_chunked(*a, chunk=c))(
            flat(q), flat(k), flat(v), flat(z), g, beta, norm_w, s0
        )
        print(
            f"T={T} chunk={chunk} mean g={float(g.mean()):.3f} "
            f"y rel={rel(y_f.reshape(T, HV, D), gate(o_r)):.2e} "
            f"state rel={rel(s_f, s_r):.2e}"
        )
