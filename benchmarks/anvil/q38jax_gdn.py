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
"""q38jax GDN layers alone (fast.gdn_local + out proj), 8k chunk on one tpu7x 2x2x1
host.

Q38JAX_GDN_LAYERS (default 6) GDN layers chained through a bf16 residual; weights at the
served geometry, N(0, 0.02) except conv / decay / norm drawn like test_gdn_chunked.
forward = fast, reference_forward = reference.gdn_layer on the whole chunk. Sweep with
RECIPE=q38jax_gdn sweep.sh <wt> (scopes: gdn/*, divide by the layer count).
"""

from __future__ import annotations

import hashlib
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from anvil.agent_sdk.lib import Bucket, JaxBenchCase, bucket_param
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

SOURCE = {
    "repo": "vllm",
    "branch": "main",
    "commit": "aa710ea68a0d9a8f03ac1b65d4ea6ade63d3a1b4",
}
TOPOLOGY = "2x2x1"

for _m in [m for m in sys.modules if m == "q38jax" or m.startswith("q38jax.")]:
    del sys.modules[_m]
from q38jax import config as C  # noqa: E402
from q38jax import fast, layout, reference  # noqa: E402
from q38jax.layout import AX  # noqa: E402

CONV = ("conv_q", "conv_k", "conv_v")


def _ng() -> int:
    return int(os.environ.get("Q38JAX_GDN_LAYERS", "6"))


@dataclass(frozen=True, order=True)
class TokBucket(Bucket):
    tokens: int = bucket_param("prefill chunk tokens")


def _wspecs(mesh: Mesh | None) -> dict:
    return layout.weight_specs(mesh, C.QSA_EVERY * _ng() // 3)["gdn"]


class Q38JaxGdn(JaxBenchCase):
    BUCKET = TokBucket
    RUNTIME: ClassVar[str] = "vllm"
    GRID: ClassVar[dict[str, list[Any]]] = {
        "tokens": [8192],
        "llo": ["tokens8192"],
        "xprof": ["tokens8192"],
    }

    @property
    def MODEL(self) -> str:  # noqa: N802
        return (
            f"q38jax-gdn-{_ng()}-"
            + hashlib.sha1(str(_wspecs(None)).encode()).hexdigest()[:10]
        )

    WEIGHT_ENV = ("Q38JAX_GDN_LAYERS",)

    def mesh(self, devices: Sequence[jax.Device]) -> Mesh:
        self._mesh = fast.dcp_mesh(devices)
        return self._mesh

    def bucket(self, s: TokBucket) -> TokBucket:
        return s

    def weight_specs(self, mesh: Mesh) -> Any:
        return _wspecs(mesh)

    def load_weights(self, mesh: Mesh) -> Any:
        specs = _wspecs(mesh)
        ng = _ng()

        def make() -> dict:
            names = sorted(specs)
            ks = dict(zip(names, jax.random.split(jax.random.key(3), len(names))))
            w = {
                n: (jax.random.normal(ks[n], specs[n].shape) * 0.02).astype(
                    specs[n].dtype
                )
                for n in names
            }
            a = jax.random.uniform(ks["A_log"], (ng, C.HV), minval=1.0, maxval=16.0)
            dt = jax.random.uniform(ks["dt_bias"], (ng, C.HV), minval=1e-3, maxval=0.1)
            w["A_log"] = jnp.log(a)
            w["dt_bias"] = (dt + jnp.log(-jnp.expm1(-dt))).astype(
                specs["dt_bias"].dtype
            )
            for n in CONV:
                w[n] = (jax.random.normal(ks[n], specs[n].shape) * 0.5).astype(C.BF16)
            w["norm"] = (
                1.0 + 0.1 * jax.random.normal(ks["norm"], specs["norm"].shape)
            ).astype(C.BF16)
            return w

        return jax.jit(make, out_shardings={k: s.sharding for k, s in specs.items()})()

    def input_specs(self, mesh: Mesh, bucket: TokBucket) -> Any:
        ng = _ng()
        rep = NamedSharding(mesh, P())

        def sd(s, dt, sh=rep):
            return jax.ShapeDtypeStruct(s, dt, sharding=sh)

        return {
            "a": sd((bucket.tokens, C.H), C.BF16, NamedSharding(mesh, P(AX))),
            "conv": {
                n: sd((ng, C.CONV_K - 1, d), C.BF16)
                for n, d in zip(CONV, (C.KEY_DIM, C.KEY_DIM, C.VAL_DIM))
            },
            "ssm": sd((ng, C.HV, C.DV, C.DK), C.F32, NamedSharding(mesh, P(None, AX))),
        }

    def init_inputs(
        self, mesh: Mesh, bucket: TokBucket, run_params: Mapping[str, jax.Array]
    ) -> Any:
        specs = self.input_specs(mesh, bucket)

        def make() -> dict:
            ks = jax.random.split(jax.random.key(9), 5)
            return {
                "a": jax.random.normal(ks[0], specs["a"].shape).astype(C.BF16),
                "conv": {
                    n: jax.random.normal(k, specs["conv"][n].shape).astype(C.BF16)
                    for n, k in zip(CONV, ks[1:4])
                },
                "ssm": jax.random.normal(ks[4], specs["ssm"].shape) * 0.05,
            }

        return jax.jit(make, out_shardings=jax.tree.map(lambda s: s.sharding, specs))()

    def forward(self, weights: Any, inputs: Any, bucket: TokBucket) -> Any:
        wspec = _wspecs(None)
        cspec = {n: P() for n in CONV}

        def body(w, a, conv, ssm):
            w = dict(
                w,
                norm=w["norm"][:, None, :],
                wb_t=jnp.swapaxes(w["wb"], 1, 2),
                wa_t=jnp.swapaxes(w["wa"], 1, 2),
            )
            out_ss = []
            for gi in range(_ng()):
                with jax.named_scope("gdn"):
                    y, _, ss = fast.gdn_local(
                        a, w, gi, tuple(conv[n][gi] for n in CONV), ssm
                    )
                    with jax.named_scope("out"):
                        out = fast._bf(fast.mm(y, w["wout"][gi]))
                a = fast._bf(a.astype(C.F32) + out.astype(C.F32))
                out_ss.append(ss)
            return a, jnp.stack(out_ss)

        f = jax.shard_map(
            body,
            in_specs=(wspec, P(AX), cspec, P(None, AX)),
            out_specs=(P(AX), P(None, AX)),
            check_vma=False,
        )
        return f(weights, inputs["a"], inputs["conv"], inputs["ssm"])

    def reference_forward(self, weights: Any, inputs: Any, bucket: TokBucket) -> Any:
        a, out_ss = inputs["a"], []
        for gi in range(_ng()):
            w = jax.tree.map(lambda x, gi=gi: x[gi], weights)
            out, _, ss = reference.gdn_layer(
                a, w, tuple(inputs["conv"][n][gi] for n in CONV), inputs["ssm"][gi]
            )
            a = reference._bf(a.astype(C.F32) + out.astype(C.F32))
            out_ss.append(ss)
        return a, jnp.stack(out_ss)
