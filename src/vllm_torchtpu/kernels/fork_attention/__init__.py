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
"""Block-sparse Pallas fork attention kernel package (JAX-only, torch-free).

PyTorch callers should import the ``pallas.jax_op`` bridge from
``vllm_torchtpu.layers.adapter.custom_ops.fork_attention_op``.
"""

from vllm_torchtpu.kernels.fork_attention.kernel import (
    FORK_ATTENTION_TILE_CANDIDATES,
    pallas_fork_attention_jax,
    select_fork_attention_block_sizes,
    validate_fork_attention_budget,
)
from vllm_torchtpu.kernels.fork_attention.plan import (
    DEFAULT_BLOCK_K,
    DEFAULT_BLOCK_Q,
    NEG_INF,
    build_block_sparse_plan_jax,
    validate_block_sizes,
)

__all__ = [
    "DEFAULT_BLOCK_K",
    "DEFAULT_BLOCK_Q",
    "FORK_ATTENTION_TILE_CANDIDATES",
    "NEG_INF",
    "build_block_sparse_plan_jax",
    "pallas_fork_attention_jax",
    "select_fork_attention_block_sizes",
    "validate_block_sizes",
    "validate_fork_attention_budget",
]
