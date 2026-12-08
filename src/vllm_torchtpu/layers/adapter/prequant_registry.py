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
"""Leaf registry connecting fused norm+quant producers to linear consumers.

Kept outside ``custom_ops/`` with no JAX or Pallas imports so ``linear_common``
can look up pre-quantized activations without introducing an import cycle
through ``custom_ops/__init__.py``.
"""

import torch

from vllm_torchtpu import envs

# Bounded module-level ring of `(key_tensor, x_q, x_scale, out_dtype)` entries.
# Uses `is` identity matching (no `id()`) so TorchDynamo can trace hits under
# `fullgraph=True` without graph breaks.
_PREQUANT_SLOTS: list[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.dtype]
] = []
_MAX_PREQUANT_SLOTS = 4


def is_fuse_norm_quant_enabled() -> bool:
    """Returns True when fused norm+FP8 activation quantization is enabled."""
    return bool(envs.VLLM_TPU_FUSE_NORM_QUANT)


def register_prequantized(
    key: torch.Tensor,
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> None:
    """Associates a norm output tensor with its pre-quantized FP8 form."""
    if len(_PREQUANT_SLOTS) >= _MAX_PREQUANT_SLOTS:
        _PREQUANT_SLOTS.pop(0)
    _PREQUANT_SLOTS.append((key, x_q, x_scale, out_dtype))


def lookup_prequantized(
    x: torch.Tensor,
    target_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.dtype] | None:
    """Returns `(x_q, x_scale, out_dtype)` if `x` matches `target_dtype`."""
    for entry in reversed(_PREQUANT_SLOTS):
        if entry[0] is x and entry[1].dtype == target_dtype:
            return entry[1], entry[2], entry[3]
    return None


def clear_prequantized() -> None:
    """Clears the pre-quantized activation ring."""
    _PREQUANT_SLOTS.clear()
