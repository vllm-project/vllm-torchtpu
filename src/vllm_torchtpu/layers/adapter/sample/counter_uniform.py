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
"""Counter-based in-graph uniform draws using MurmurHash3's 32-bit finalizer.

Provides ``fmix32`` (shared with ``experimental/export/sampling.py``) and
indexed uniform draws (``counter_uniform_at``) for vocab-parallel speculative
verification (VPS, e.g. ``vocab_shard_verify`` / ``vp_sampler``), which
partitions each verification step into disjoint index ranges for bonus-token
rows, draft-acceptance slots, and target-recovery rows via ``vps_rng_layout``.
"""

import torch

_FMIX_C1 = -2048144789  # 0x85EBCA6B as int32
_FMIX_C2 = -1028477387  # 0xC2B2AE35 as int32
_GOLDEN = -1640531527  # 0x9E3779B9 as int32
_KEY2_SALT = 0x5BD1E995
# Distinct salt so the VPS counter stream stays disjoint from plain counter draws.
_VPS_SALT = 0x56505352  # "VPSR"
_INT32_SPAN = 1 << 31


def fmix32(x: torch.Tensor) -> torch.Tensor:
    """MurmurHash3 32-bit finalizer on int32 words (wrapping mul, logical shifts)."""
    x = x ^ ((x >> 16) & 0xFFFF)
    x = x * _FMIX_C1
    x = x ^ ((x >> 13) & 0x7FFFF)
    x = x * _FMIX_C2
    x = x ^ ((x >> 16) & 0xFFFF)
    return x


def counter_uniform_at(counter: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Return float32 uniforms in [0, 1) at int32 indices ``idx`` for ``counter``."""
    k1 = fmix32(counter * _GOLDEN)
    k2 = fmix32(counter ^ _KEY2_SALT)
    h = fmix32(fmix32(idx ^ k1) + k2)
    return ((h >> 8) & 0xFFFFFF).to(torch.float32) * (1.0 / 16777216.0)


def initial_counter(seed: int) -> int:
    """Return the initial int32 counter value for ``seed``."""
    x = (seed * 0x9E3779B9 + 0x7F4A7C15) & 0xFFFFFFFF
    return x - (1 << 32) if x >= (1 << 31) else x


def vps_initial_counter(seed: int) -> int:
    """Return the initial int32 counter value for the VPS RNG stream."""
    return initial_counter((seed ^ _VPS_SALT) & 0xFFFFFFFF)


def vps_rng_layout(
    num_bonus: int, num_accept: int, num_target: int, vocab: int
) -> tuple[int, int, int]:
    """Return ``(accept_base, recover_base, total_elements)`` for a VPS verify call."""
    total = (num_bonus + num_target) * vocab + num_accept
    if total >= _INT32_SPAN:
        raise ValueError(
            f"VPS in-graph RNG: {num_bonus} bonus + {num_target} target rows x "
            f"vocab {vocab} + {num_accept} accept slots = {total} elements, "
            "exceeds int32 range"
        )
    return num_bonus * vocab, num_bonus * vocab + num_accept, total
