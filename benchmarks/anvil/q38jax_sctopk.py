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
"""SparseCore top-k alone (baseline_kernels.sparsecore_topk), the QSA split geometry,
tpu7x 2x2x1.

Each device runs Q38JAX_SCT_CALLS sequential top-512 calls over its own [rows, n] f32
score bits.
kind 0: random positive scores; 1: zeros with the last 1024 columns positive (a
zero-cache row past k positives); 2: zeros with the last 256 positive (k-th score 0); 3:
indexer-like sum_h relu(N(0, 1)) over 4 heads. Q38JAX_SCT_FLOORS=1: prefilter floors
from XLA (class_floors) instead of the kernel's class-max pass; exact: just under the
k-th score (the tightest floor); c1024 / c2048 / c4096: the k-th largest of that many
class maxima (the refined floors). The reference is the default kernel (variants must
select the same columns in the same order).
Sweep with --checkout <wt> --roots src.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from anvil.agent_sdk.lib import Bucket, JaxBenchCase, bucket_param, run_param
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
from q38jax.baseline_kernels.sparsecore_topk import (  # noqa: E402
    class_floors,
    sparsecore_topk,
)
from q38jax.env import env_bool  # noqa: E402

K = 512


def _row_len() -> int:
    """Q38JAX_SCT_LEN: row lengths (live columns), default the whole row."""
    return int(os.environ.get("Q38JAX_SCT_LEN", str(1 << 30)))


@dataclass(frozen=True, order=True)
class SctBucket(Bucket):
    rows: int = bucket_param("score rows per device")
    n: int = bucket_param("score columns")
    kind: int = run_param(
        "0 random, 1 zeros + 1024 positives, 2 zeros + 256 positives, 3 relu sum"
    )


def _exact_floors(s: jax.Array, lens: jax.Array) -> jax.Array:
    """[b, 2] row_floors just under the k-th largest live score (raw bits, positive
    scores), so the kernel's strict compare keeps exactly the top k."""
    live = jnp.where(
        jnp.arange(s.shape[1])[None] < lens[:, None], s, jnp.iinfo(jnp.int32).min
    )
    kth = jax.lax.top_k(live, K)[0][:, -1]
    return jnp.stack([kth - 1, jnp.zeros_like(kth)], 1)


def _kth_max_floors(s: jax.Array, lens: jax.Array, classes: int) -> jax.Array:
    """[b, 2] row_floors: the k-th largest of the maxima of column classes c %
    classes."""
    live = jnp.where(
        jnp.arange(s.shape[1])[None] < lens[:, None], s, jnp.iinfo(jnp.int32).min
    )
    cmax = jnp.max(live.reshape(s.shape[0], -1, classes), axis=1)
    kth = jax.lax.top_k(cmax, K)[0][:, -1]
    return jnp.stack([kth, jnp.zeros_like(kth)], 1)


class Q38JaxScTopk(JaxBenchCase):
    BUCKET = SctBucket
    RUNTIME: ClassVar[str] = "vllm"
    MODEL: ClassVar[str] = "q38jax-sctopk"
    GRID: ClassVar[dict[str, list[Any]]] = {
        "rows": [512],
        "n": [32768],
        "kind": [0, 1, 2],
        "xprof": ["all"],
    }

    def mesh(self, devices: Sequence[jax.Device]) -> Mesh:
        return Mesh(np.array(devices).reshape(-1), ("x",))

    def bucket(self, s: SctBucket) -> SctBucket:
        return SctBucket(s.rows, s.n, 0)

    def weight_specs(self, mesh: Mesh) -> Any:
        return {}

    def input_specs(self, mesh: Mesh, bucket: SctBucket) -> Any:
        nd = mesh.devices.size
        return {
            "s": jax.ShapeDtypeStruct(
                (nd * bucket.rows, bucket.n),
                jnp.int32,
                sharding=NamedSharding(mesh, P("x")),
            )
        }

    def init_inputs(
        self, mesh: Mesh, bucket: SctBucket, run_params: Mapping[str, jax.Array]
    ) -> Any:
        spec = self.input_specs(mesh, bucket)["s"]
        kind = run_params["kind"]

        def make(kind):
            r = jax.random.uniform(jax.random.key(3), spec.shape, jnp.float32, 1.0, 2.0)
            col = jnp.arange(spec.shape[1])[None, :]
            pos = jnp.where(kind == 1, 1024, 256)
            v = jnp.where((kind == 0) | (col >= spec.shape[1] - pos), r, 0.0)
            g = jax.random.normal(jax.random.key(5), (4, *spec.shape), jnp.float32)
            v = jnp.where(kind == 3, jnp.sum(jnp.maximum(g, 0.0), 0), v)
            return jax.lax.bitcast_convert_type(v, jnp.int32)

        return {"s": jax.jit(make, out_shardings=spec.sharding)(kind)}

    def forward(self, weights: Any, inputs: Any, bucket: SctBucket) -> Any:
        calls = int(os.environ.get("Q38JAX_SCT_CALLS", "4"))
        bounded = env_bool("Q38JAX_SC_BOUNDED", False)
        prefilter = env_bool("Q38JAX_SC_PREFILTER", False)
        floors = os.environ.get("Q38JAX_SCT_FLOORS", "0")
        if floors not in ("0", "1", "exact", "c1024", "c2048", "c4096"):
            raise ValueError(f"Q38JAX_SCT_FLOORS={floors}")

        def body(s):
            outs = []
            for c in range(calls):
                lens = jnp.full(
                    (s.shape[0],), min(s.shape[1], _row_len()) - c, jnp.int32
                )
                fl = (
                    None
                    if floors == "0"
                    else class_floors(s, lens, K)
                    if floors == "1"
                    else _exact_floors(s, lens)
                    if floors == "exact"
                    else _kth_max_floors(s, lens, int(floors[1:]))
                )
                outs.append(
                    sparsecore_topk(
                        s,
                        K,
                        lens,
                        bounded_copy=bounded,
                        prefilter=prefilter,
                        row_floors=fl,
                    )
                )
            return jnp.stack(outs)

        return jax.shard_map(
            body, in_specs=(P("x"),), out_specs=P(None, "x"), check_vma=False
        )(inputs["s"])

    def reference_forward(self, weights: Any, inputs: Any, bucket: SctBucket) -> Any:
        """The default kernel: the selections (column order included) must match bit for
        bit."""
        calls = int(os.environ.get("Q38JAX_SCT_CALLS", "4"))

        def body(s):
            return jnp.stack(
                [
                    sparsecore_topk(
                        s,
                        K,
                        jnp.full(
                            (s.shape[0],), min(s.shape[1], _row_len()) - c, jnp.int32
                        ),
                    )
                    for c in range(calls)
                ]
            )

        return jax.shard_map(
            body, in_specs=(P("x"),), out_specs=P(None, "x"), check_vma=False
        )(inputs["s"])
