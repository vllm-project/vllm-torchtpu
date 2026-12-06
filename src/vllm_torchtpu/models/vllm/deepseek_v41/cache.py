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
"""Temporary Draft-PR stub for DeepSeek-V4.1 cache helpers (PR-10/12a/12b).

Drop this commit on rebase once the full ``deepseek_v41`` cache, metadata, and
attention modules land on ``main`` (``git rebase --onto origin/main <commit1>``).
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn


class DsV41CacheMixin(nn.Module):
    """Temporary cache-binding mixin matching the real ``DsV41CacheMixin``.

    Only the ``kv_cache`` binding that ``attention.py``'s SWA cache stub needs;
    the paged-row view, null-block handling, and write path belong to the real
    DeepSeek-V4.1 cache PR.
    """

    _bound_cache: Any = None

    @property
    def kv_cache(self) -> Any:
        return self._bound_cache

    @kv_cache.setter
    def kv_cache(self, cache: Any) -> None:
        self._bound_cache = cache


__all__ = [
    "DsV41CacheMixin",
]
