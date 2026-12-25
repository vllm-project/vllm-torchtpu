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
"""Speculative decoding method groups the TPU runner dispatches on.

Imports nothing at runtime, so the platform module can use it at startup.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

# Methods whose drafter reads the target model's hidden states: the set
# SpeculativeConfig.use_eagle() returned before vLLM v0.35 removed it. vLLM
# normalizes every MTP model type (e.g. "deepseek_mtp") to "mtp".
EAGLE_STYLE_METHODS = frozenset({"eagle", "eagle3", "mtp", "dflash", "dspark"})


def use_eagle(speculative_config: SpeculativeConfig | None) -> bool:
    """Whether speculative decoding uses an EAGLE-style (hidden-state) drafter."""
    return (
        speculative_config is not None
        and speculative_config.method in EAGLE_STYLE_METHODS
    )
