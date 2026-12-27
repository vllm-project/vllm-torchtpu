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
"""EP4 prefill with one shared FP8 representation for dispatch and gate/up."""

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.collectives.paired_reduce_scatter import (
    paired_reduce_scatter,
)
from vllm_torchtpu.kernels.megablox import packed_lhs
from vllm_torchtpu.layers.core.fused_moe_gmm import fused_moe_func


def paired_ep_moe(
    x: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    s1: jax.Array,
    s2: jax.Array,
    weights: jax.Array,
    ids: jax.Array,
    experts_start: jax.Array,
    *,
    axis_name: str,
    onehot_threshold: int,
    use_paired_rs: bool,
) -> jax.Array:
    """Per-rank shard with local hidden states and globally routed tokens.

    Specialize only on static lowered sizes. Other buckets still need both
    collectives because the layer has already claimed them from the runner.
    """
    packed = x.shape == (1024, packed_lhs.HIDDEN) and x.dtype == jnp.bfloat16
    gathered = lax.all_gather(
        packed_lhs.pack(x) if packed else x, axis_name, axis=0, tiled=True
    )
    result = fused_moe_func(
        gathered,
        w1,
        w2,
        s1,
        s2,
        None,
        None,
        weights,
        ids,
        # An axis_index outside Pallas becomes a partition-id that the
        # TorchTPU bridge cannot recompile. Consume the same rank-local
        # expert offset as the stock op.
        experts_start=experts_start.reshape(()),
        topk=8,
        activation="silu",
        use_ep=True,
        use_sparse_core=True,
        onehot_moe_permute_threshold=onehot_threshold,
        lhs_prepacked=packed,
    )
    if packed and use_paired_rs:
        return paired_reduce_scatter(result, axis_name=axis_name)
    return lax.psum_scatter(result, axis_name, scatter_dimension=0, tiled=True)
