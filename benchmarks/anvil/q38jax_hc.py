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
"""q38jax hyper-connection combine + mix alone (fast._combine_mix vs reference), tpu7x
2x2x1.

Q38JAX_HC_LAYERS layers of the two HC sites on a sequence-parallel [tokens, 4 * 2560]
residual, then the final HC; each site's block_in stands in for the block output.
Synthetic N(0, 0.02) weights. Knobs as in q38jax_prefill (Q38JAX_HC_*). Sweep with
--checkout <wt> --roots src.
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
import numpy as np
from anvil.agent_sdk.lib import Bucket, JaxBenchCase, Unsupported, bucket_param
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

SOURCE = {
    "repo": "vllm",
    "branch": "main",
    "commit": "aa710ea68a0d9a8f03ac1b65d4ea6ade63d3a1b4",
}
TOPOLOGY = "2x2x1"

# Runner processes outlive sweeps: drop a q38jax imported from an earlier sweep's
# checkout.
for _m in [m for m in sys.modules if m == "q38jax" or m.startswith("q38jax.")]:
    del sys.modules[_m]
# Bind now: the checkout roots are on sys.path while the recipe imports, not at setup /
# run.
from q38jax import config as C  # noqa: E402
from q38jax import fast, layout, reference  # noqa: E402


def _layers() -> int:
    """Read per call: the env may be applied after this module is imported."""
    return int(os.environ.get("Q38JAX_HC_LAYERS", "8"))


def _specs(mesh: Mesh | None) -> dict:
    w = layout.weight_specs(mesh, _layers())
    return {"hc": w["hc"], "final": w["final"]}


@dataclass(frozen=True, order=True)
class TokBucket(Bucket):
    tokens: int = bucket_param("tokens in the chunk")


class Q38JaxHc(JaxBenchCase):
    BUCKET = TokBucket
    RUNTIME: ClassVar[str] = "vllm"

    @property
    def MODEL(self) -> str:  # noqa: N802
        """Runners cache weights by MODEL: key it on the weight layout so layouts never
        mix."""
        return "q38jax-hc-" + hashlib.sha1(str(_specs(None)).encode()).hexdigest()[:10]

    WEIGHT_ENV = ("Q38JAX_HC_LAYERS",)
    GRID: ClassVar[dict[str, list[Any]]] = {
        "tokens": [8192],
        "xprof": ["tokens8192"],
        "llo": ["tokens8192"],
    }

    def mesh(self, devices: Sequence[jax.Device]) -> Mesh:
        self._mesh = Mesh(np.array(devices).reshape(-1), ("x",))
        return self._mesh

    def bucket(self, s: TokBucket) -> TokBucket:
        if s.tokens % 1024:
            raise Unsupported(f"{s.label()}: tokens must be a multiple of 1024")
        return s

    def weight_specs(self, mesh: Mesh) -> Any:
        return _specs(mesh)

    def load_weights(self, mesh: Mesh) -> Any:
        leaves, tree = jax.tree.flatten(_specs(mesh))

        def make(key):
            keys = jax.random.split(key, len(leaves))
            return [
                (jax.random.normal(k, s.shape, jnp.float32) * 0.02).astype(s.dtype)
                for k, s in zip(keys, leaves)
            ]

        return jax.tree.unflatten(
            tree,
            jax.jit(make, out_shardings=[s.sharding for s in leaves])(
                jax.random.key(0)
            ),
        )

    def input_specs(self, mesh: Mesh, bucket: TokBucket) -> Any:
        sh = NamedSharding(mesh, P("x"))
        t = bucket.tokens
        return {
            "x": jax.ShapeDtypeStruct((t, C.HS), C.BF16, sharding=sh),
            "out": jax.ShapeDtypeStruct((t, C.H), C.BF16, sharding=sh),
            "inj": jax.ShapeDtypeStruct((t, C.S), C.BF16, sharding=sh),
        }

    def init_inputs(
        self, mesh: Mesh, bucket: TokBucket, run_params: Mapping[str, jax.Array]
    ) -> Any:
        out = {}
        for i, (k, s) in enumerate(self.input_specs(mesh, bucket).items()):
            out[k] = jax.jit(
                lambda s=s, i=i: jax.random.normal(jax.random.key(i), s.shape).astype(
                    s.dtype
                ),
                out_shardings=s.sharding,
            )()
        return out

    def forward(self, weights: Any, inputs: Any, bucket: TokBucket) -> Any:
        layers = _layers()
        spec = _specs(None)

        def body(w, x, out, inj):
            for li in range(layers):
                with jax.named_scope("hc"):
                    x, a, ia = fast._combine_mix(x, out, inj, w["hc"], (li, 0))
                    x, out, inj = fast._combine_mix(x, a, ia, w["hc"], (li, 1))
            with jax.named_scope("hc"):
                return fast._combine_mix(x, out, inj, w["final"], emit_x=False)[1]

        f = jax.shard_map(
            body,
            in_specs=(spec, P("x"), P("x"), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
        return f(weights, inputs["x"], inputs["out"], inputs["inj"])

    def reference_forward(self, weights: Any, inputs: Any, bucket: TokBucket) -> Any:
        x, out, inj = inputs["x"], inputs["out"], inputs["inj"]

        def site(x, out, inj, p):
            x = reference.hc_combine(x, out, inj)
            b, i = reference.hc_mix(x, p, inject="wi" in p)
            return x, b, i

        for li in range(_layers()):
            for s in range(2):
                p = jax.tree.map(lambda a, li=li, s=s: a[li, s], weights["hc"])
                x, out, inj = site(x, out, inj, p)
        return site(x, out, inj, weights["final"])[1]
