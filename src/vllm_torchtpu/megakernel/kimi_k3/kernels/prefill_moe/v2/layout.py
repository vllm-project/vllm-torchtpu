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
"""Weight layout of the v2 prefill MoE expert loops (numpy only, applied by the weight loader on the host).

* GU weights ``[..., 3072]`` = ``[gate 1536 | up 1536]``: gate and up chunks interleaved per 128 lanes (``gate_0, up_0, gate_1, ...``, production's ``interleave_lane``),
* GU and down block scales: by default the u8 block exponents as they are (the kernel expands them in the tile code); with ``preexpand`` they are PRE-EXPANDED to u32 words
  (``exponent * 0x00800080``: 2^(e-127) in both bf16 halves): 4x the bytes, faster layers,
* down weights unchanged."""
import numpy as np

V2_FAMILIES = ("expert_gu", "expert_gus", "expert_down", "expert_ds")


def v2_expert_layout(name: str, arr: np.ndarray, preexpand: bool = False) -> np.ndarray:
    """``arr`` of one expert family (production layout) -> the v2 layout."""
    if name == "expert_down":
        return arr
    if preexpand and name in ("expert_gus", "expert_ds"):
        arr = arr.astype(np.uint32) * np.uint32(0x00800080)
    if name in ("expert_gu", "expert_gus"):
        shape = arr.shape
        out = np.empty(shape, arr.dtype)
        view = out.reshape(*shape[:-1], 12, 2, 128)
        view[..., 0, :] = arr[..., :1536].reshape(*shape[:-1], 12, 128)
        view[..., 1, :] = arr[..., 1536:].reshape(*shape[:-1], 12, 128)
        return out
    return arr


def v2_bytes_factor(name: str, preexpand: bool = False) -> int:
    """bytes of the v2 layout / bytes of the production layout of a family"""
    return 4 if preexpand and name in ("expert_gus", "expert_ds") else 1
