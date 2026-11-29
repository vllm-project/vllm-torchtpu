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
"""ple_kernel.ple (Pallas interpret) vs reference hc_combine + ple_layer."""

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../src")
)
import jax
import jax.numpy as jnp

from q38jax import config as C
from q38jax import ple_kernel
from q38jax import reference as R

T = 256
ks = jax.random.split(jax.random.key(0), 12)


def nrm(k, s, sc):
    return (jax.random.normal(k, s) * sc).astype(C.BF16)


w = {
    "wkey": nrm(ks[0], (C.H, C.HS), 0.02),
    "wval": nrm(ks[1], (C.H, C.H), 0.02),
    "norm_key": nrm(ks[2], (C.HS,), 0.1),
    "norm_query": nrm(ks[3], (C.HS,), 0.1),
    "norm_conv": nrm(ks[4], (C.HS,), 0.1),
    "conv": nrm(ks[5], (C.PLE_CONV_K, C.HS), 0.3),
}
x, mo, inj = (
    nrm(ks[6], (T, C.HS), 1.0),
    nrm(ks[7], (T, C.H), 1.0),
    nrm(ks[8], (T, C.S), 1.0),
)
ple_e, state = nrm(ks[9], (T, C.H), 0.02), nrm(ks[10], (C.PLE_STATE, C.HS), 1.0)


def rel(a, b):
    a, b = jnp.asarray(a, jnp.float32), jnp.asarray(b, jnp.float32)
    return float(jnp.max(jnp.abs(a - b)) / (jnp.max(jnp.abs(b)) + 1e-30))


value = jnp.dot(ple_e, w["wval"], preferred_element_type=jnp.float32).astype(C.BF16)
halo = jnp.concatenate(
    [jnp.zeros((ple_kernel.HALO - C.PLE_STATE, C.HS), C.BF16), state], 0
)
for combine in (False, True):
    # jitted: eager op-by-op rounds differently (XLA fusion rewrites)
    ref, _ = jax.jit(
        lambda c, *a: R.ple_layer(R.hc_combine(*a[:3]) if c else a[0], *a[3:]),
        static_argnums=0,
    )(combine, x, mo, inj, ple_e, w, state)
    args = (mo, inj) if combine else (None, None)
    for tr in (64, 256):
        out = ple_kernel.ple(x, *args, ple_e, value, halo, w, tr=tr, interpret=True)
        bad = int(jnp.sum(out != ref))
        print(
            f"combine={combine} tr={tr} rel {rel(out, ref):.2e} "
            f"mismatched {bad}/{out.size}"
        )
