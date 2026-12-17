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
"""Shared padded Pallas flash_attention dispatch helper."""

import torch
import torch.nn.functional as F

# Flash kernel q-block size; packed sequences are padded up to a multiple.
_FLASH_BLOCK_SIZE = 128


def run_padded_flash_attention(
    op,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """Run a padded Pallas flash_attention op on ``[batch, seq, heads, dim]``."""
    bsz, seq_len = q.shape[:2]
    pad = (-seq_len) % _FLASH_BLOCK_SIZE
    padded = seq_len + pad

    # segment ids (compile-safe): seg[t] = number of cu_seqlens boundaries
    # <= t. Real sequence i -> id i+1; flash-padding positions (>=
    # cu_seqlens[-1]) -> the highest id. The kernel mask is pure equality, so
    # real tokens attend only within their sequence and never to padding.
    positions = torch.arange(padded, device=q.device)
    if cu_seqlens is not None:
        cu = cu_seqlens.to(positions.dtype)
        seg = (positions[None, :] >= cu[:, None]).sum(dim=0).to(torch.int32)
        seg = seg.unsqueeze(0).expand(bsz, padded).contiguous()
    else:
        seg = torch.zeros((bsz, padded), dtype=torch.int32, device=q.device)
        seg[:, :seq_len] = 1

    def _prep(x: torch.Tensor) -> torch.Tensor:
        # Unconditional pad avoids a second Dynamo trace across token buckets
        # caused by guarding on `(-seq_len) % 128 == 0`.
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        return x.permute(0, 2, 1, 3).contiguous()

    # Fold sm_scale into q so the op stays scale-agnostic.
    out = op(_prep(q * scale), _prep(k), _prep(v), seg, seg)
    out = out.permute(0, 2, 1, 3)  # [b, s_pad, h, d]
    return out[:, :seq_len].contiguous()
