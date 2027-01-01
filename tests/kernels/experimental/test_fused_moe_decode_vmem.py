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
"""The fused MoE decode kernel declares the VMEM it allocates plus a reserve,
not all of VMEM: compile the served layer shapes for tpu7x without a chip (as
the warm-up would) to check that Mosaic fits in the declaration."""

import dataclasses

import jax
import jax.numpy as jnp
import pytest
from jax.experimental import topologies
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    fused_moe_decode,
    fused_moe_decode_routed,
)

F8, F32 = jnp.float8_e4m3fn, jnp.float32


@dataclasses.dataclass(frozen=True)
class Layer:
    """One EP layer per rank: experts of `inter`, a shared slice of `inter_s`."""

    topology: str
    ranks: int
    hidden: int
    inter: int
    inter_s: int
    experts: int
    replicas: int = 0
    topk: int = 8
    routed_in_kernel: bool = False
    gated: bool = False
    swiglu_limit: float | None = None


# GLM-5.3-Flash EP8 (blocked experts, replica slots, routing in the kernel:
# its one-hop all-reduce buffers at 16 rows, two top-k passes at 256),
# Qwen3.5-397B EP8 (whole experts, gated shared expert) and GLM-5.2 EP16
# (blocked experts of hidden 6144).
GLM53 = Layer("tpu7x=2x2x1", 8, 4096, 2048, 256, 36, 18, 8, True, False, 10.0)
QWEN35 = Layer("tpu7x=2x2x1", 8, 4096, 1024, 128, 64, topk=10, gated=True)
GLM52 = Layer("tpu7x=2x2x2", 16, 6144, 2048, 128, 16)


def _per_rank(layer, rank, x, *rest):
    n = layer.ranks
    w1, w2, w1s, w2s, sw1, sw1s, sw2, sw2s, gate = rest[:9]
    replicas = tuple(rest[9:13]) if layer.replicas else None
    scores, bias = rest[-2:]
    kwargs = dict(
        n_ranks=n,
        expert_start=rank[0, 1],
        swiglu_limit=layer.swiglu_limit,
        replica_weights=replicas,
    )
    shared = (sw1, sw1s.reshape(1, -1), sw2, sw2s.reshape(1, -1))
    if layer.routed_in_kernel:
        return fused_moe_decode_routed(
            rank[0, :1], x, w1, w2, w1s, w2s, *shared, scores, bias,
            topk=layer.topk, renormalize=True, route_scale=2.5, **kwargs,
        )  # fmt: skip
    _, ids = jax.lax.top_k(scores + bias, layer.topk)
    weights = jnp.take_along_axis(scores, ids, axis=1).astype(jnp.bfloat16)
    return fused_moe_decode(
        rank[0, :1], x, w1, w2, w1s, w2s, *shared,
        gate if layer.gated else None, weights, ids, **kwargs,
    )  # fmt: skip


@pytest.mark.parametrize(
    "layer, tokens",
    [(GLM53, 16), (GLM53, 128), (GLM53, 256), (QWEN35, 256), (GLM52, 256)],
)
def test_decode_vmem_declaration_compiles(layer, tokens):
    topo = topologies.get_topology_desc(platform="tpu", topology_name=layer.topology)
    mesh = Mesh(topo.devices[: layer.ranks], ("d",))
    split, rep = NamedSharding(mesh, P("d")), NamedSharding(mesh, P())
    n, h, i, i_s, e = (
        layer.ranks,
        layer.hidden,
        layer.inter,
        layer.inter_s,
        layer.experts,
    )
    experts = [
        ((n * e, h, 2 * i), F8),
        ((n * e, i, h), F8),
        ((n * e, 1, 1, 2 * i), F32),
        ((n * e, 1, 1, h), F32),
    ]
    shared = [
        ((n * h, 2 * i_s), F8),
        ((n, 2 * i_s), F32),
        ((n * i_s, h), F8),
        ((n, h), F32),
    ]
    replicas = [((n * layer.replicas,) + s[1:], d) for s, d in experts]
    shapes = [((n, 2), jnp.int32, split), ((tokens, h), jnp.bfloat16, rep)]
    shapes += [(s, d, split) for s, d in experts + shared]
    shapes += [((h, 1), jnp.bfloat16, rep)]
    shapes += [(s, d, split) for s, d in replicas * bool(layer.replicas)]
    shapes += [((tokens, n * e), F32, rep), ((n * e,), F32, rep)]
    args = [jax.ShapeDtypeStruct(s, d, sharding=sh) for s, d, sh in shapes]
    specs = tuple(a.sharding.spec for a in args)
    call = jax.shard_map(
        lambda *a: _per_rank(layer, *a),
        mesh=mesh,
        in_specs=specs,
        out_specs=P(),
        check_vma=False,
    )
    with jax.set_mesh(mesh):
        hlo = jax.jit(call).lower(*args).compile().as_text()
    assert "fused_moe_decode" in hlo
