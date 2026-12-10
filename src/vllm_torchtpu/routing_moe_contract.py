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
"""Shared quant-method protocol for Tokamax routing_moe / routing_gmm callers."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class RoutingMoEQuantMethod(Protocol):
    """Quant method that can pack weights for Tokamax routing_moe."""

    def enable_routing_moe_weight_carrier(self) -> None: ...

    @property
    def routing_moe_scale_ndim(self) -> int | None: ...

    @property
    def routing_moe_weight_quant_dtype(self) -> str | None: ...

    @property
    def routing_moe_acc_dtype(self) -> str | None: ...
