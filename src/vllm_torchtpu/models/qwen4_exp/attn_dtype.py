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
"""Shared validation/resolution for ``additional_config['tpu_attn_dtype']``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm_torchtpu.dtype_utils import TPU_STR_DTYPE_TO_TORCH_DTYPE

if TYPE_CHECKING:
    from collections.abc import Mapping

SUPPORTED_ATTN_DTYPE_NAMES: tuple[str, ...] = (
    "auto",
    *sorted(
        name
        for name, dtype in TPU_STR_DTYPE_TO_TORCH_DTYPE.items()
        if dtype == torch.float8_e4m3fn
    ),
)


def resolve_attn_dtype(
    additional_config: Mapping[str, object] | None,
) -> torch.dtype | None:
    """Validates and resolves ``additional_config['tpu_attn_dtype']``.

    Returns ``None`` for ``"auto"`` or when unset, or ``torch.float8_e4m3fn``
    for supported FP8 names. Raises ``ValueError`` for any other value.
    """
    if additional_config is None or "tpu_attn_dtype" not in additional_config:
        return None
    raw = additional_config["tpu_attn_dtype"]
    normalized = raw.lower().strip() if isinstance(raw, str) else None
    if normalized == "auto":
        return None
    resolved = (
        TPU_STR_DTYPE_TO_TORCH_DTYPE.get(normalized) if normalized is not None else None
    )
    if resolved != torch.float8_e4m3fn:
        raise ValueError(
            "additional_config['tpu_attn_dtype'] must be one of "
            f"{SUPPORTED_ATTN_DTYPE_NAMES}, got {raw!r}."
        )
    return resolved
