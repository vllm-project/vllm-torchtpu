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
"""Qwen3.8-Flash-Next 8k prefill chunk, from-scratch JAX (src/q38jax) on one tpu7x 2x2x1
host.

One request: a chunk of `tokens` new tokens after `context` cached ones, all 48 layers,
synthetic weights at the served geometry (routed experts fp8 per-channel as the q38mm
baseline serves them, rest bf16), KV / indexer caches as wide as the 256k model (context
is a runtime input: one program serves every context). The PLE table lives on the host
as in serving, so its looked-up rows are an input. forward = q38jax.fast,
reference_forward = q38jax.reference. Sweep with --checkout <wt> --roots src.
Knobs (--env, read at trace time): Q38JAX_LAYERS, Q38JAX_HC_KERNEL (0: XLA HC path),
Q38JAX_CACHE_INIT=zero (zero prior QSA caches, like the baseline's dummy pool:
selections concentrate on few pages; default pattern: standard-normal prior indexer
keys), Q38JAX_WEIGHT_INIT (WEIGHT_INITS: sets MoE routing balance).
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
# Runners cache recipe objects (and the q38jax they imported) by recipe text: keep it
# unique.

# Runner processes outlive sweeps: drop a q38jax imported from an earlier sweep's
# checkout.
for _m in [m for m in sys.modules if m == "q38jax" or m.startswith("q38jax.")]:
    del sys.modules[_m]
# Bind now: the checkout roots are on sys.path while the recipe imports, not at setup /
# run.
from q38jax import config as C  # noqa: E402
from q38jax import fast, layout, reference  # noqa: E402
from q38jax.env import env_choice  # noqa: E402

MAX_LEN = 262144  # max_model_len: cache rows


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
        tree, jax.jit(make, out_shardings=[s.format for s in leaves])(jax.random.key(0))
    )


def _layers() -> int:
    """Read per call: the env may be applied after this module is imported."""
    return int(os.environ.get("Q38JAX_LAYERS", "48"))


# anvil: N(0, 0.02) everywhere (routing collapses onto few experts from layer ~4).
# vllm_dummy: the baseline's vLLM v0.32 dummy load on torch_tpu (OOT platform): every
# float tensor
#   U(-1e-3, 1e-3) reseeded per tensor (same shape, same values: one slice for all
# layers), fp8 via
#   fp16 (mostly 0); ids = context + i as VllmPrefillCase feeds them, past the vocab
# clamped.
# balanced: anvil, with the per-layer output projections scaled by OUT_DAMP so the
# residual stays
#   token-specific (the embedding) and routing near uniform, a proxy for trained
# routing.
WEIGHT_INITS = ("anvil", "vllm_dummy", "balanced")
OUT_DAMP = 0.01
_OUT_PROJ = {("qsa", "wo"), ("gdn", "wout"), ("moe", "w2_s"), ("moe", "sw2")}
_STACKED = {
    "hc": 2,
    "qsa": 1,
    "gdn": 1,
    "moe": 1,
}  # leading stack dims (layer [, HC site])


def _winit() -> str:
    return env_choice("Q38JAX_WEIGHT_INIT", "anvil", WEIGHT_INITS)


def dummy_leaf(path: tuple[str, ...], shape: tuple[int, ...], dtype: Any) -> jax.Array:
    """vllm_dummy value of one weight leaf (see WEIGHT_INITS)."""
    lead = _STACKED.get(path[0], 0)
    sl = tuple(shape[lead:])
    salt = int(hashlib.sha1(str(sl).encode()).hexdigest()[:7], 16)
    key = jax.random.fold_in(jax.random.key(1234), salt)
    u = jax.random.uniform(key, sl, jnp.float32, -1e-3, 1e-3)
    if jnp.dtype(dtype).itemsize == 1:
        u = u.astype(jnp.float16)
    return jnp.broadcast_to(u.astype(dtype), shape)


def init_ids(t: int, context: jax.Array) -> jax.Array:
    if _winit() == "vllm_dummy":
        return jnp.minimum(context + jax.lax.iota(jnp.int32, t), C.VOCAB - 1)
    return (jax.lax.iota(jnp.int32, t) * 7919) % C.VOCAB


def init_ple(t: int) -> jax.Array:
    if (
        _winit() == "vllm_dummy"
    ):  # PLE table rows of the dummy table, distinct per token
        u = jax.random.uniform(jax.random.key(7), (t, C.H), jnp.float32, -1e-3, 1e-3)
        return u.astype(C.BF16)
    return _pattern((t, C.H), C.BF16, 99, 0.02)


@dataclass(frozen=True, order=True)
class ChunkBucket(Bucket):
    tokens: int = bucket_param("prefill chunk tokens (one request)")
    context: int = run_param("tokens the request has cached")


def _pattern(shape, dtype, salt: int, scale: float = 0.05):
    n = int(np.prod(shape))
    i = jax.lax.iota(jnp.float32, n).reshape(shape)
    return (jnp.sin(i * 0.61803 + salt) * scale).astype(dtype)


class Q38JaxPrefill(JaxBenchCase):
    BUCKET = ChunkBucket
    RUNTIME: ClassVar[str] = "vllm"

    @property
    def MODEL(self) -> str:  # noqa: N802
        """Runners cache weights by MODEL: key it on the weight layout so layouts never
        mix (rm: the row-major embed, which the PartitionSpecs below do not show)."""
        specs = layout.weight_specs(None, _layers())
        init = _winit()
        return (
            "q38jax-prefill-rm-"
            + hashlib.sha1(str(specs).encode()).hexdigest()[:10]
            + ("" if init == "anvil" else f"-{init}")
        )

    WEIGHT_ENV = (
        "Q38JAX_LAYERS",
        "Q38JAX_WEIGHT_INIT",
        "Q38JAX_MOE_REPLICAS",
        "Q38JAX_QSA_LAYOUT",
        "Q38JAX_MOE_DIAG",
    )
    DONATE_INPUTS: ClassVar[bool] = True
    GRID: ClassVar[dict[str, list[Any]]] = {
        "tokens": [8192],
        "context": [0, 4096, 65536, 131072, 253952],
        "llo": ["tokens8192"],
        "xprof": ["tokens8192-context4096", "tokens8192-context131072"],
    }

    def mesh(self, devices: Sequence[jax.Device]) -> Mesh:
        layout.check_replica_groups(list(devices))
        self._mesh = fast.dcp_mesh(devices)
        return self._mesh

    def bucket(self, s: ChunkBucket) -> ChunkBucket:
        if s.tokens % layout.token_align():
            raise Unsupported(
                f"{s.label()}: tokens must be a multiple of {layout.token_align()}"
            )
        if (
            s.context % 1024 or s.context + s.tokens > MAX_LEN
        ):  # QSA writes whole DCP page pairs
            raise Unsupported(f"{s.label()}: context % 1024 != 0 or past {MAX_LEN}")
        return ChunkBucket(s.tokens, 0)

    def weight_specs(self, mesh: Mesh) -> Any:
        return layout.weight_specs(mesh, _layers())

    def load_weights(self, mesh: Mesh) -> Any:
        init = _winit()
        canon = layout.weight_specs(mesh, _layers(), replicas=1)
        if init == "vllm_dummy":  # leaf by leaf: one f32 slice at a time
            w = jax.tree_util.tree_map_with_path(
                lambda p, s: jax.jit(
                    lambda: dummy_leaf(tuple(k.key for k in p), s.shape, s.dtype),
                    out_shardings=s.format,
                )(),
                canon,
            )
            w["moe"] = layout.place_moe(w["moe"], self.weight_specs(mesh)["moe"])
            return w
        w = _synthetic(canon)
        for k in layout.SCALE_KEYS:  # fp8 per-channel scales
            s = w["moe"][k]
            w["moe"][k] = jax.jit(
                lambda s=s: jnp.full(s.shape, 0.02 / 16, s.dtype),
                out_shardings=s.sharding,
            )()
        if init == "balanced":
            for grp, k in _OUT_PROJ:
                w[grp][k] = jax.jit(
                    lambda a: (a.astype(jnp.float32) * OUT_DAMP).astype(a.dtype),
                    donate_argnums=0,
                )(w[grp][k])
        w["moe"] = layout.place_moe(w["moe"], self.weight_specs(mesh)["moe"])
        return w

    def input_specs(self, mesh: Mesh, bucket: ChunkBucket) -> Any:
        rep = NamedSharding(mesh, P())
        return {
            "state": layout.state_specs(mesh, MAX_LEN, _layers()),
            "ids": jax.ShapeDtypeStruct((bucket.tokens,), jnp.int32, sharding=rep),
            "ple_e": jax.ShapeDtypeStruct((bucket.tokens, C.H), C.BF16, sharding=rep),
            "c0": jax.ShapeDtypeStruct((), jnp.int32, sharding=rep),
        }

    def init_inputs(
        self, mesh: Mesh, bucket: ChunkBucket, run_params: Mapping[str, jax.Array]
    ) -> Any:
        specs = self.input_specs(mesh, bucket)
        st, salt = {}, 0
        for k, s in sorted(specs["state"].items()):  # salts of one leaf per QSA layer
            n = s.shape[0] if k in ("kv", "kc") else 1
            parts = [
                _pattern(
                    s.shape[1:] if k in ("kv", "kc") else s.shape, s.dtype, salt + i
                )
                for i in range(n)
            ]
            st[k] = jnp.stack(parts) if k in ("kv", "kc") else parts[0]
            salt += n
        st["gdn_ssm"] = st["gdn_ssm"] * 0.1
        # Standard random prior indexer keys: a 0.05-scale prior loses every top-k to
        # the chunk.
        st["kc"] = jax.random.normal(jax.random.key(7), st["kc"].shape, st["kc"].dtype)
        st["kv"] = jax.vmap(layout.kv_replicate)(
            st["kv"]
        )  # devices sharing a cache shard agree
        st["kc"] = jax.vmap(layout.kc_replicate)(st["kc"])
        if (
            env_choice("Q38JAX_CACHE_INIT", "pattern", ("pattern", "zero")) == "zero"
        ):  # prior QSA context all zeros
            st["kv"] = jnp.zeros_like(st["kv"])
            st["kc"] = jnp.zeros_like(st["kc"])
        t = bucket.tokens
        return {
            "state": st,
            "ids": init_ids(t, run_params["context"]),
            "ple_e": init_ple(t),
            "c0": run_params["context"],
        }

    def forward(self, weights: Any, inputs: Any, bucket: ChunkBucket) -> Any:
        h, st = fast.prefill(
            weights, inputs["state"], inputs["ids"], inputs["ple_e"], inputs["c0"]
        )
        specs = self.input_specs(self._mesh, bucket)[
            "state"
        ]  # donated: next step's input
        st = jax.tree.map(
            lambda a, s: jax.lax.with_sharding_constraint(a, s.sharding), st, specs
        )
        return h, dict(inputs, state=st)

    def reference_forward(self, weights: Any, inputs: Any, bucket: ChunkBucket) -> Any:
        h, _ = reference.prefill(
            weights, inputs["state"], inputs["ids"], inputs["ple_e"], inputs["c0"]
        )
        return h
