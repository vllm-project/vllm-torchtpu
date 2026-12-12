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
"""MiniMax-M2's QK RMSNorm over all heads, in the TPU graph.

The norm spans every head of q (and of k), so with TP each rank holds a slice
and the mean of squares is all-reduced. Upstream routes this through the opaque
`torch.ops.vllm.minimax_qk_norm_fusion` op (CUDA Lamport / Triton kernels with
an eager fallback); here it stays plain torch, so the compiled TPU graph lowers
the reductions and the all-reduce like any other layer.
"""

import torch
from vllm.distributed import tensor_model_parallel_all_reduce


def forward_qkv(q_norm, k_norm, qkv: torch.Tensor, q_size: int, kv_size: int):
    """Drop-in for `MiniMaxText01RMSNormTP.forward_qkv`: returns normed q, k and v."""
    assert qkv.ndim == 2
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q32 = q.to(torch.float32)
    k32 = k.to(torch.float32)
    # One [tokens, 2] all-reduce of the per-rank means; every rank holds an
    # equal share of q (and of k), so their mean is the global mean.
    variance = torch.stack([q32.pow(2).mean(dim=-1), k32.pow(2).mean(dim=-1)], dim=-1)
    tp_world = q_norm.tp_world
    if tp_world > 1:
        variance = tensor_model_parallel_all_reduce(variance) / tp_world
    q_var, k_var = variance.unsqueeze(-1).unbind(dim=-2)
    q_eps, k_eps = q_norm.variance_epsilon, k_norm.variance_epsilon
    q = (q32 * torch.rsqrt(q_var + q_eps) * q_norm.weight).to(qkv.dtype)
    k = (k32 * torch.rsqrt(k_var + k_eps) * k_norm.weight).to(qkv.dtype)
    return q, k, v
