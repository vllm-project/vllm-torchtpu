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
"""Shared torch references for the GLM-5.3-Flash kpool indexer tests.

These re-implement the reference GPU math (fused FWHT-128 + ue8m0 FP8 query
quantization, softmax kpool compression and the sequential tail-ring update)
in plain torch, independently of the JAX code under test.
"""

import numpy as np
import torch

HEAD_DIM = 128
KPOOL = 4
_FWHT_STAGES = ((64, 1), (32, 2), (16, 4), (8, 8), (4, 16), (2, 32), (1, 64))


def ref_fwht128(x: torch.Tensor) -> torch.Tensor:
    """Butterflies in the reference stage order: (groups, 2, stride) splits."""
    x = x.float().reshape(-1, HEAD_DIM)
    for groups, stride in _FWHT_STAGES:
        x3 = x.reshape(-1, groups, 2, stride)
        a, b = x3[:, :, 0, :], x3[:, :, 1, :]
        x = torch.stack((a + b, a - b), dim=2).reshape(-1, HEAD_DIM)
    return x * torch.tensor(0.08838834764831845, dtype=torch.float32)


def ref_ue8m0_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """absmax floor 1e-4, scale = 2^ceil(log2(absmax * (1/448))), clamp, E4M3."""
    x = x.float()
    absmax = torch.clamp(x.abs().amax(dim=-1), min=1e-4)
    inv = torch.tensor(1.0 / 448.0, dtype=torch.float32)
    scale = torch.exp2(torch.ceil(torch.log2(absmax * inv)))
    y = torch.clamp(x / scale[..., None], -448.0, 448.0)
    return y.to(torch.float8_e4m3fn), scale


def ref_quantize_query(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """q: [T, H, 128] bf16 -> (fp8 [T, H, 128], scale [T, H])."""
    t, h, d = q.shape
    x = ref_fwht128(q.reshape(-1, d)).to(torch.bfloat16).float()
    q8, s = ref_ue8m0_quant(x)
    return q8.reshape(t, h, d), s.reshape(t, h)


def ref_pool_compress(
    slot_k: torch.Tensor, slot_gate: torch.Tensor, ape: torch.Tensor
) -> torch.Tensor:
    """[N, 4, 128] bf16 k/gate + [4, 128] fp32 ape -> rotated bf16 [N, 128]."""
    score = slot_gate.float() + ape.float()[None]
    max_score = torch.full_like(score[:, 0], -float("inf"))
    for j in range(score.shape[1]):
        max_score = torch.maximum(max_score, score[:, j])
    acc = torch.zeros_like(max_score)
    denom = torch.zeros_like(max_score)
    for j in range(score.shape[1]):
        prob = torch.exp(score[:, j] - max_score)
        denom = denom + prob
        acc = acc + slot_k[:, j].float() * prob
    x = (acc / denom).to(torch.bfloat16)
    return ref_fwht128(x).to(torch.bfloat16)


def ref_records(pooled_bf16: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Quantize rotated pooled keys -> (fp8 bytes [N, 128] u8, scale bits [N] u32)."""
    q8, s = ref_ue8m0_quant(pooled_bf16.float())
    return q8.view(torch.uint8).numpy(), s.view(torch.int32).numpy().view(np.uint32)


class RefTailState:
    """Sequential per-token reference of the decode tail-ring kernel.

    For each token in position order: if ``pos % 4 == 3`` the pool is built
    from the ring (earlier tokens) and the current token, compressed and
    recorded; then the token is stashed at ``ring[slot, :, pos % ring]``.
    """

    def __init__(self, num_slots: int, ring: int, ape: torch.Tensor):
        self.ring = torch.zeros(num_slots, 2, ring, HEAD_DIM, dtype=torch.bfloat16)
        self.ape = ape
        self.records: dict[tuple[int, int], torch.Tensor] = {}

    def step(self, slot: int, pos: int, k: torch.Tensor, gate: torch.Tensor):
        ring = self.ring.shape[2]
        if pos % KPOOL == KPOOL - 1:
            start = pos - (KPOOL - 1)
            ks, gs = [], []
            for p in range(start, pos):
                ks.append(self.ring[slot, 0, p % ring])
                gs.append(self.ring[slot, 1, p % ring])
            ks.append(k)
            gs.append(gate)
            pooled = ref_pool_compress(
                torch.stack(ks)[None], torch.stack(gs)[None], self.ape
            )[0]
            self.records[(slot, pos // KPOOL)] = pooled
        self.ring[slot, 0, pos % ring] = k
        self.ring[slot, 1, pos % ring] = gate
