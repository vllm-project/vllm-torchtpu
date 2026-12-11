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
"""Shared marker class and pool alias for DeepSeek-V4.1 word-pool KV caches."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from vllm_torchtpu.kernels.experimental.deepseek_v41.cache import (
    ROPE_WORDS,
    ROW_WORDS,
)

type RawCachePool = Tensor

ROPE_COMPANION_DIVISOR: int = ROW_WORDS // ROPE_WORDS


class DsV41CacheLayer(nn.Module):
    """Base marker class for DeepSeek-V4.1 layers bound to word-pool caches."""

    def bind_kv_cache(
        self,
        kv_cache: Any,
        *,
        raw_cache: RawCachePool | None = None,
        layout: tuple[tuple[int, ...], torch.dtype, int, int] | None = None,
        rope_pool: RawCachePool | None = None,
    ) -> None:
        raise NotImplementedError
