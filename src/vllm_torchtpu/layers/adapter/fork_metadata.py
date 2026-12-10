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
"""Per-layer attention metadata for ephemeral zero-decode fork-prefill steps."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass
class ForkAttentionMetadata:
    """Forward-context metadata read by attention and GDN layer adapters.

    Dispatched inside ``PallasAttentionBackendImpl.forward`` and
    ``VllmGatedDeltaNetAttention.forward_projected`` so ``ForkPrefillRunner``
    invokes each decoder layer's upstream ``forward`` directly without
    duplicating model-specific attention or decoder loops. Kept mutable so
    ``ForkPrefillRunner`` reuses one persistent metadata object per layer
    across steps without triggering Dynamo object-identity recompilations.
    """

    ranges: torch.Tensor
    attn_tpu_op: Callable[..., torch.Tensor] | None = None
    prefix_cu: torch.Tensor | None = None
    n_prefixes: torch.Tensor | None = None
    branch_cu: torch.Tensor | None = None
    branch_parent_idx: torch.Tensor | None = None
    n_branches: torch.Tensor | None = None
    gdn_tpu_op: Callable[..., torch.Tensor] | None = None
