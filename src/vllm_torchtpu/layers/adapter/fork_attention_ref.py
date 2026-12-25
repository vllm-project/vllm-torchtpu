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
"""PyTorch CPU online-softmax reference for dual-span fork attention.

Kept outside ``vllm_torchtpu/kernels/`` so edits to the CPU reference do not
invalidate compiled XLA caches hashed by ``tpu_compiler._RUNTIME_CACHE_KEY_PATHS``.
"""

from __future__ import annotations

import torch

from vllm_torchtpu.kernels.fork_attention.plan import DEFAULT_BLOCK_K, NEG_INF


def fork_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ranges: torch.Tensor,
    scaling: float,
    *,
    k_block: int = DEFAULT_BLOCK_K,
    mask_invalid_v: bool = False,
) -> torch.Tensor:
    """CPU/PyTorch FP32 tiled online-softmax reference for dual-span fork attention.

    Shapes & dtypes:
      - ``q``: ``[T, Hq, D]``, ``k``/``v``: ``[T, Hkv, D]``, ``Hq % Hkv == 0``.
      - ``ranges``: ``[4, T]`` integer ``(lo1, hi1, lo2, hi2)``.
      - Returns ``[T, Hq, D]`` in ``q.dtype``.
    """
    seq_len, hq, head_dim = q.shape
    hkv = k.shape[1]
    if hq <= 0 or hkv <= 0 or hq % hkv != 0:
        raise ValueError(f"Hq ({hq}) must be > 0 and divisible by Hkv ({hkv})")
    groups = hq // hkv

    qf = q.float() * scaling
    kf = k.float().repeat_interleave(groups, dim=1)
    vf = v.float().repeat_interleave(groups, dim=1)

    lo1 = ranges[0].long()[:, None]
    hi1 = ranges[1].long()[:, None]
    lo2 = ranges[2].long()[:, None]
    hi2 = ranges[3].long()[:, None]

    m_i = torch.full((seq_len, hq), NEG_INF, dtype=torch.float32, device=q.device)
    l_i = torch.zeros((seq_len, hq), dtype=torch.float32, device=q.device)
    acc = torch.zeros((seq_len, hq, head_dim), dtype=torch.float32, device=q.device)

    for k0 in range(0, seq_len, k_block):
        k1 = min(k0 + k_block, seq_len)
        kb = torch.arange(k0, k1, device=q.device)[None, :]
        vis = ((kb >= lo1) & (kb < hi1)) | ((kb >= lo2) & (kb < hi2))
        scores = torch.einsum("thd,khd->thk", qf, kf[k0:k1])
        scores = scores.masked_fill(~vis.unsqueeze(1), NEG_INF)
        block_max = scores.max(dim=-1).values
        m_new = torch.maximum(m_i, block_max)
        alpha = torch.where(
            m_new > (NEG_INF * 0.5),
            torch.exp(m_i - m_new),
            torch.zeros_like(m_i),
        )
        p = torch.where(
            vis.unsqueeze(1),
            torch.exp(scores - m_new.unsqueeze(-1)),
            torch.zeros_like(scores),
        )
        v_tile = vf[k0:k1]
        if mask_invalid_v:
            v_valid = vis.any(dim=0)[:, None, None]
            v_tile = torch.where(v_valid, v_tile, torch.zeros_like(v_tile))
        l_i = l_i * alpha + p.sum(dim=-1)
        acc = acc * alpha.unsqueeze(-1) + torch.einsum("thk,khd->thd", p, v_tile)
        m_i = m_new

    out = acc / torch.where(l_i > 0, l_i, torch.ones_like(l_i)).unsqueeze(-1)
    return out.to(q.dtype)
