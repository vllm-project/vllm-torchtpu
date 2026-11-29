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
"""hc_kernel.combine_mix (Pallas interpret) vs reference hc_combine + hc_mix, stacked
weights."""

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../src")
)
import jax
import jax.numpy as jnp

from q38jax import config as C
from q38jax import hc_kernel
from q38jax import reference as R

if __name__ == "__main__":
    T = 256
    ks = jax.random.split(jax.random.key(0), 8)

    def nrm(k, s, sc):
        return (jax.random.normal(k, s) * sc).astype(C.BF16)

    p = {
        "norm": nrm(ks[0], (2, 2, C.HS), 0.1),
        "wd": nrm(ks[1], (2, 2, C.HS, C.HC_RANK), 0.02),
        "wu": nrm(ks[2], (2, 2, C.HC_RANK, C.HS), 0.05),
        "wi": nrm(ks[3], (2, 2, C.HS, C.S), 0.02),
    }
    x, out, inj = (
        nrm(ks[4], (T, C.HS), 1.0),
        nrm(ks[5], (T, C.H), 1.0),
        nrm(ks[6], (T, C.S), 1.0),
    )

    def rel(a, b):
        a, b = jnp.asarray(a, jnp.float32), jnp.asarray(b, jnp.float32)
        return float(jnp.max(jnp.abs(a - b)) / (jnp.max(jnp.abs(b)) + 1e-30))

    for combine in (False, True):
        for idx, tile in (((1, 0), {"tm": 128}), ((0, 1), {"tm": 32, "mr": 128})):
            args = (out, inj) if combine else (None, None)
            xo, b, i = hc_kernel.combine_mix(x, *args, p, idx, interpret=True, **tile)
            xr = R.hc_combine(x, out, inj) if combine else x
            br, ir = R.hc_mix(xr, jax.tree.map(lambda a, idx=idx: a[idx], p))
            print(
                f"combine={combine} idx={idx} {tile} x {rel(xo, xr):.2e} "
                f"block_in {rel(b, br):.2e} inj {rel(i, ir):.2e}"
            )
    _, b, i = hc_kernel.combine_mix(
        x,
        out,
        inj,
        {k: v[0, 0] for k, v in p.items() if k != "wi"},
        emit_x=False,
        tm=128,
        interpret=True,
    )
    br, _ = R.hc_mix(
        R.hc_combine(x, out, inj), {k: v[0, 0] for k, v in p.items()}, inject=False
    )
    print(f"final: block_in {rel(b, br):.2e}, inj {i}")
