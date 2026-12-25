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
"""Runtime KV-cache options for GLM-5.4 Loop Transformer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig


@dataclass(frozen=True)
class GlmLoopKVCacheOptions:
    """Controls later-cycle SWA-128 KV retention via ``additional_config``.

    Setting ``additional_config={"loop_kv_cache_swa": False}`` retains full KV
    in later-cycle layers for debugging comparisons while attention still reads
    only the trailing causal ``loop_swa_window`` window.
    """

    swa: bool = True

    @classmethod
    def from_vllm_config(cls, vllm_config: VllmConfig) -> GlmLoopKVCacheOptions:
        additional = vllm_config.additional_config
        if not isinstance(additional, dict):
            return cls()
        swa = additional.get("loop_kv_cache_swa", True)
        if not isinstance(swa, bool):
            raise ValueError(
                f"additional_config.loop_kv_cache_swa must be a boolean, got {swa!r}"
            )
        return cls(swa=swa)
