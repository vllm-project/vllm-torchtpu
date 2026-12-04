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
"""Per-output-channel FP4 weights for the Qwen3.8 decode step.

Format (the FP4 checkpoint, `QWEN4_EXP_FP4_DENSE`, and the FP4D experts share it):
e2m1 codes with one f32 scale per output channel, `w[k, n] ~= e2m1(q[k, n]) * s[n]`.
A per-output-channel scale commutes with the matmul (`x @ W = (x @ Q) * s`), so a
kernel widens `Q` exactly (every e2m1 value is exact in e4m3 and bf16), runs its
existing dot and scales the output, as it already does for per-channel FP8.

The FP4 checkpoint stores dense weights as `<name>.weight` uint8 `[N, K/2]` + f32
`<name>.weight_scale` `[N]`; the loader dequantizes them into the BF16 parameters
(`dequant_nk`), so prefill and every BF16 path see the FP4 model's values. Decode
consumers then call `quant_kn` on their K-major operand. Its absmax/6 scale
reproduces the checkpoint codes exactly: every non-zero checkpoint row holds a +-6
code (tools/fp4ckpt keeps amax/s > 5), so the BF16 rounding of `code * s` (relative
2^-9) cannot move a code across an e2m1 rounding boundary, and the re-derived scale
is the checkpoint scale to within the BF16 rounding of `6 * s`.
"""

from __future__ import annotations

import torch

# e2m1 magnitudes by code (bit 3 is the sign).
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
F4X2 = getattr(torch, "float4_e2m1fn_x2", None)


def codes(y: torch.Tensor) -> torch.Tensor:
    """Round f32 `y` (scaled, |y| <= 6 after clamping) to e2m1 uint8 codes, RNE."""
    from vllm_torchtpu.megakernel.adapter.expert_views import fp4mk_codes

    return fp4mk_codes(torch.clamp(y, -6.0, 6.0))


def quant_kn(
    w_kn: torch.Tensor, *, native: bool = True, chunk: int = 4096
) -> tuple[torch.Tensor, torch.Tensor]:
    """K-major weight `[K, N]` -> (`q`, `s`).

    `q`: `[K, N // 2]` e2m1 codes packed along N (low nibble = even n), as
    `float4_e2m1fn_x2` in its own buffer when `native`, else uint8.
    `s`: f32 `[N]`, absmax over K / 6 (0 for an all-zero column)."""
    if w_kn.dim() != 2 or int(w_kn.shape[1]) % 2:
        raise ValueError(f"quant_kn: want [K, N] with even N, got {tuple(w_kn.shape)}")
    k, n = (int(d) for d in w_kn.shape)
    q = torch.empty((k, n // 2), dtype=torch.uint8, device=w_kn.device)
    s = torch.empty((n,), dtype=torch.float32, device=w_kn.device)
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        f = w_kn[:, c0:c1].float()
        sc = f.abs().amax(dim=0) / 6.0
        inv = torch.where(sc == 0, torch.zeros_like(sc), 1.0 / sc)
        c = codes(f * inv[None, :])
        q[:, c0 // 2 : c1 // 2] = c[:, 0::2] + c[:, 1::2] * 16
        s[c0:c1] = sc
    if native:
        from vllm_torchtpu.megakernel.adapter.expert_views import fp4mk_native

        q = fp4mk_native(q)
    return q, s


def unpack(q: torch.Tensor) -> torch.Tensor:
    """Packed e2m1 (`uint8` or `float4_e2m1fn_x2`, `[..., M // 2]`) -> uint8 codes `[..., M]`."""
    u = q.view(torch.uint8) if q.dtype != torch.uint8 else q
    lo, hi = u & 15, u >> 4
    return torch.stack((lo, hi), dim=-1).reshape(*u.shape[:-1], u.shape[-1] * 2)


def values(c: torch.Tensor) -> torch.Tensor:
    """uint8 e2m1 codes -> f32 values."""
    lut = torch.tensor(E2M1 + tuple(-v for v in E2M1), dtype=torch.float32, device=c.device)
    return lut[c.long()]


def dequant_kn(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """`quant_kn` output -> f32 `[K, N]`."""
    return values(unpack(q)) * s.float()[None, :]


def dequant_nk(
    q_nk: torch.Tensor, s: torch.Tensor, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Checkpoint layout: uint8 `[N, K/2]` (low nibble = even k) + f32 `[N]` -> `[N, K]`."""
    return (values(unpack(q_nk)) * s.float()[:, None]).to(dtype)
