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
"""q38jax MoE block alone (fast.moe_local vs reference.moe_layer), served geometry,
tpu7x 2x2x1.

Q38JAX_MOE_LAYERS MoE blocks chained on a sequence-parallel [tokens, 2560] stream
(random input, synthetic weights, so routing is near uniform). Q38JAX_MOE_SKEW=s adds
s * a fixed unit direction to device 0's router columns: tokens on its side pile onto
device 0's experts.
Q38JAX_MOE_REPLICAS: expert copies per device group (layout.MOE_REPLICAS). Sweep with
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


def _synthetic(specs: Any) -> Any:
    """JaxBenchCase.load_weights' N(0, 0.02) weights for specs (same key, same
    values)."""
    leaves, tree = jax.tree.flatten(specs)
    if not leaves:
        return specs

    def make(key):
        keys = jax.random.split(key, len(leaves))
        return [
            (jax.random.normal(k, s.shape, jnp.float32) * 0.02).astype(s.dtype)
            for k, s in zip(keys, leaves)
        ]

    return jax.tree.unflatten(
        tree,
        jax.jit(make, out_shardings=[s.sharding for s in leaves])(jax.random.key(0)),
    )


def _layers() -> int:
    """Read per call: the env may be applied after this module is imported."""
    return int(os.environ.get("Q38JAX_MOE_LAYERS", "4"))


@dataclass(frozen=True, order=True)
class TokBucket(Bucket):
    tokens: int = bucket_param("tokens in the chunk")


class Q38JaxMoe(JaxBenchCase):
    BUCKET = TokBucket
    RUNTIME: ClassVar[str] = "vllm"

    @property
    def MODEL(self) -> str:  # noqa: N802
        """Runners cache weights by MODEL: key it on the weight layout so layouts never
        mix."""
        specs = layout.weight_specs(None, _layers())["moe"]
        return "q38jax-moe-" + hashlib.sha1(str(specs).encode()).hexdigest()[:10]

    WEIGHT_ENV = (
        "Q38JAX_MOE_LAYERS",
        "Q38JAX_MOE_SKEW",
        "Q38JAX_MOE_REPLICAS",
        "Q38JAX_MOE_DIAG",
    )
    GRID: ClassVar[dict[str, list[Any]]] = {
        "tokens": [8192],
        "xprof": ["tokens8192"],
        "llo": ["tokens8192"],
    }

    def mesh(self, devices: Sequence[jax.Device]) -> Mesh:
        layout.check_replica_groups(list(devices))
        self._mesh = Mesh(np.array(devices).reshape(-1), ("x",))
        return self._mesh

    def bucket(self, s: TokBucket) -> TokBucket:
        if s.tokens % 1024:
            raise Unsupported(f"{s.label()}: tokens must be a multiple of 1024")
        return s

    def weight_specs(self, mesh: Mesh) -> Any:
        return layout.weight_specs(mesh, _layers())["moe"]

    def load_weights(self, mesh: Mesh) -> Any:
        w = _synthetic(layout.weight_specs(mesh, _layers(), replicas=1)["moe"])
        specs = self.weight_specs(mesh)
        for k in layout.SCALE_KEYS:
            s = w[k]
            w[k] = jax.jit(
                lambda s=s: jnp.full(s.shape, 0.02 / 16, s.dtype),
                out_shardings=s.sharding,
            )()
        skew = float(os.environ.get("Q38JAX_MOE_SKEW", "0"))
        if skew:
            hot = C.E // C.NDEV
            u = jnp.sign(jax.random.normal(jax.random.key(11), (C.H,))) / C.H**0.5
            w["router"] = jax.jit(
                lambda r: r.at[:, :, :hot].add((skew * u[:, None]).astype(r.dtype)),
                out_shardings=w["router"].sharding,
            )(w["router"])
        return layout.place_moe(w, specs)

    def input_specs(self, mesh: Mesh, bucket: TokBucket) -> Any:
        return {
            "x": jax.ShapeDtypeStruct(
                (bucket.tokens, C.H), C.BF16, sharding=NamedSharding(mesh, P("x"))
            )
        }

    def init_inputs(
        self, mesh: Mesh, bucket: TokBucket, run_params: Mapping[str, jax.Array]
    ) -> Any:
        s = self.input_specs(mesh, bucket)["x"]
        x = jax.jit(
            lambda: jax.random.normal(jax.random.key(7), s.shape).astype(s.dtype),
            out_shardings=s.sharding,
        )()
        return {"x": x}

    def forward(self, weights: Any, inputs: Any, bucket: TokBucket) -> Any:
        layers = _layers()
        wspec = layout.weight_specs(None, layers)["moe"]

        def body(w, x):
            for li in range(layers):
                with jax.named_scope("moe"):
                    x = fast.moe_local(x, w, li)
            return x

        f = jax.shard_map(
            body, in_specs=(wspec, P("x")), out_specs=P("x"), check_vma=False
        )
        return f(weights, inputs["x"])

    def reference_forward(self, weights: Any, inputs: Any, bucket: TokBucket) -> Any:
        x = inputs["x"]
        for li in range(_layers()):
            x = reference.moe_layer(x, jax.tree.map(lambda a, li=li: a[li], weights))
        return x
