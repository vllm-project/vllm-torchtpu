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
"""Inkling2 block attention residual.

Each query mixes the unweighted-RMS-normalized sources (the block states and
the partial block) with softmax weights of ``query . normed / sqrt(hidden)``
over the sources, in fp32. Plain torch, traced into the model graph.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def block_attn_res(
    blocks: Sequence[torch.Tensor],
    partial: torch.Tensor,
    queries: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, ...]:
    """Returns one fp32 ``[T, hidden]`` mix per query.

    Args:
      blocks: block states, each ``[T, hidden]``.
      partial: ``[T, hidden]`` partial block, the last source.
      queries: ``[num_queries, hidden]`` raw checkpoint queries (not pre-scaled).
      eps: RMSNorm epsilon.
    """
    hidden = partial.shape[-1]
    queries = queries.float().reshape(-1, hidden)
    # Per source: the normalized values stay implicit as source * inv_rms, so
    # no [T, sources, hidden] stack is materialized.
    sources = [s.float() for s in (*blocks, partial)]
    inv_rms = [torch.rsqrt(s.square().mean(-1, keepdim=True) + eps) for s in sources]
    logits = torch.stack(
        [
            (s.unsqueeze(1) * queries).sum(-1) * (r * hidden**-0.5)
            for s, r in zip(sources, inv_rms, strict=True)
        ],
        dim=-1,
    )  # [T, num_queries, sources]
    # Softmax weight times the source's inverse RMS, per [T, query, source].
    weights = logits.softmax(dim=-1) * torch.stack(inv_rms, dim=-1)
    out = weights[..., :1] * sources[0].unsqueeze(1)
    for i in range(1, len(sources)):
        out = out + weights[..., i : i + 1] * sources[i].unsqueeze(1)
    return tuple(out.unbind(1))
