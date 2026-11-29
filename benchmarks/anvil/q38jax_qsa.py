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
"""One q38jax QSA layer (fast.qsa_local, the q38mm baseline's kernels) vs
reference.qsa_layer, tpu7x 2x2x1.

Outputs checked against the reference: out [T, H]; blocks [T, 512] (ascending, -1
padded); and 1 + the count of rows whose selection differs from the reference top-k on
the reference's own scores, so that part's ref_err is the mismatch count. Sweep with
--checkout <wt> --roots src.
Q38JAX_CACHE_INIT=zero: zero prior caches (prior scores all exactly 0, the tie-heavy
case); default: pattern KV, standard-normal indexer keys (as q38jax_prefill).
Q38JAX_QSA_STRESS=f: q (and so every attention score) scaled by f, a large-logit stress
case.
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
from anvil.agent_sdk.lib import (
    Bucket,
    JaxBenchCase,
    Unsupported,
    bucket_param,
    run_param,
)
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
from q38jax.env import env_bool, env_choice  # noqa: E402

MAX_LEN = 262144
LAYERS = 4  # one QSA layer (layer 3)


@dataclass(frozen=True, order=True)
class ChunkBucket(Bucket):
    tokens: int = bucket_param("prefill chunk tokens (one request)")
    context: int = run_param("tokens the request has cached")


def _pattern(shape, dtype, salt: int, scale: float = 0.05):
    i = jax.lax.iota(jnp.float32, int(np.prod(shape))).reshape(shape)
    return (jnp.sin(i * 0.61803 + salt) * scale).astype(dtype)


def _sorted_blocks(g, ok):
    big = jnp.iinfo(jnp.int32).max
    s = jnp.sort(jnp.where(ok, g, big), axis=1)
    s = jnp.where(s == big, -1, s)
    return jnp.pad(s, ((0, 0), (0, C.TOPK_BLOCKS - s.shape[1])), constant_values=-1)


class Q38JaxQsa(JaxBenchCase):
    BUCKET = ChunkBucket
    RUNTIME: ClassVar[str] = "vllm"

    @property
    def MODEL(self) -> str:  # noqa: N802
        specs = layout.weight_specs(None, LAYERS)["qsa"]
        return "q38jax-qsa-" + hashlib.sha1(str(specs).encode()).hexdigest()[:10]

    WEIGHT_ENV = ("Q38JAX_QSA_LAYOUT",)  # wq sharding
    DONATE_INPUTS: ClassVar[bool] = True
    GRID: ClassVar[dict[str, list[Any]]] = {
        "tokens": [8192],
        "context": [0, 4096, 131072, 253952],
        "xprof": ["tokens8192-context131072"],
    }

    def mesh(self, devices: Sequence[jax.Device]) -> Mesh:
        self._mesh = fast.dcp_mesh(devices)
        return self._mesh

    def bucket(self, s: ChunkBucket) -> ChunkBucket:
        if s.tokens % 8192 or s.context % 1024 or s.context + s.tokens > MAX_LEN:
            raise Unsupported(
                f"{s.label()}: tokens % 8192, context % 1024 or past {MAX_LEN}"
            )
        return ChunkBucket(s.tokens, 0)

    def weight_specs(self, mesh: Mesh) -> Any:
        return layout.weight_specs(mesh, LAYERS)["qsa"]

    def input_specs(self, mesh: Mesh, bucket: ChunkBucket) -> Any:
        st = layout.cache_specs(mesh, MAX_LEN)
        rep = NamedSharding(mesh, P())
        return {
            "kv": st["kv"],
            "kc": st["kc"],
            "a_in": jax.ShapeDtypeStruct(
                (bucket.tokens, C.H), C.BF16, sharding=NamedSharding(mesh, P("x"))
            ),
            "c0": jax.ShapeDtypeStruct((), jnp.int32, sharding=rep),
        }

    def init_inputs(
        self, mesh: Mesh, bucket: ChunkBucket, run_params: Mapping[str, jax.Array]
    ) -> Any:
        s = self.input_specs(mesh, bucket)
        a = jax.random.normal(jax.random.key(7), (bucket.tokens, C.H)).astype(C.BF16)
        if (
            env_choice("Q38JAX_CACHE_INIT", "pattern", ("pattern", "zero")) == "zero"
        ):  # all-tied prior scores
            kv, kc = jnp.zeros(s["kv"].shape, C.FP8), jnp.zeros(s["kc"].shape, C.BF16)
        else:
            kv = layout.kv_replicate(_pattern(s["kv"].shape, C.FP8, 1))
            kc = layout.kc_replicate(
                jax.random.normal(jax.random.key(7), s["kc"].shape, C.BF16)
            )
        return {"kv": kv, "kc": kc, "a_in": a, "c0": run_params["context"]}

    def _w(self, weights):
        w = jax.tree.map(lambda a: a[0], weights)
        f = float(
            os.environ.get("Q38JAX_QSA_STRESS", "1")
        )  # scales q, so attention scores, by f
        if f != 1:
            qn = w["q_norm"]
            w = dict(w, q_norm=(f * (1 + qn.astype(jnp.float32)) - 1).astype(qn.dtype))
        return w

    def _ref_select(self, w, a_in, kc_all, c0):
        t = a_in.shape[0]
        pos = c0 + jnp.arange(t, dtype=jnp.int32)
        R = reference
        idx = R.mm(a_in, w["widx"])
        qi = R._bf(
            R.rope(
                R._bf(
                    R.gemma_rms(
                        R._bf(idx[:, : C.NIDX * C.DIDX].reshape(t, C.NIDX, C.DIDX)),
                        w["iq_norm"],
                    )
                ),
                pos,
            )
        )
        nb = t // 256

        def one(args):
            return _sorted_blocks(*R.qsa_select(args[0], kc_all, args[1]))

        return jax.lax.map(
            one, (qi.reshape(nb, 256, C.NIDX, C.DIDX), pos.reshape(nb, 256))
        ).reshape(t, -1)

    def forward(self, weights: Any, inputs: Any, bucket: ChunkBucket) -> Any:
        w = self._w(weights)
        wspec = jax.tree.map(
            lambda s: P(*s[1:]), layout.weight_specs(None, LAYERS)["qsa"]
        )
        sspec = layout.cache_specs(None, MAX_LEN)

        bad_chunk = fast.check_chunk(inputs["c0"], bucket.tokens, MAX_LEN)

        def body(w, kv, kc, a, c0):
            tl = a.shape[0]
            pos = c0 + jax.lax.axis_index("x") * tl + jnp.arange(tl, dtype=jnp.int32)
            return fast.qsa_local(a, w, kv, kc, c0, pos, return_blocks=True)

        out, kv, kc, blocks = jax.shard_map(
            body,
            in_specs=(wspec, sspec["kv"], sspec["kc"], P("x"), P()),
            out_specs=(P("x"), sspec["kv"], sspec["kc"], P()),
            check_vma=False,
        )(w, inputs["kv"], inputs["kc"], inputs["a_in"], inputs["c0"])
        bad = jnp.zeros((), jnp.float32)
        if env_bool(
            "Q38JAX_QSA_CHECK", True
        ):  # 0: time the layer alone (out2 then fails)
            ref_blocks = self._ref_select(
                w, inputs["a_in"], layout.kc_groups(kc), inputs["c0"]
            )
            bad = jnp.sum(jnp.any(ref_blocks != blocks, axis=1)).astype(jnp.float32)
        new = dict(inputs, kv=kv, kc=kc)
        return (fast.poison(out, bad_chunk), blocks, (1.0 + bad).reshape(1)), new

    def reference_forward(self, weights: Any, inputs: Any, bucket: ChunkBucket) -> Any:
        w = self._w(weights)
        t = inputs["a_in"].shape[0]
        c0 = inputs["c0"]
        pos = c0 + jnp.arange(t, dtype=jnp.int32)
        k0, v0 = layout.kv_tokens(inputs["kv"])
        out, _, _, kc = reference.qsa_layer(
            inputs["a_in"], w, k0, v0, layout.kc_groups(inputs["kc"]), c0, pos
        )
        return (
            out,
            self._ref_select(w, inputs["a_in"], kc, c0),
            jnp.ones((1,), jnp.float32),
        )
