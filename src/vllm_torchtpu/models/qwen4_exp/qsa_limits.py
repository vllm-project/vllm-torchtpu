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
"""Pure-Python QSA dense/sparse cutoff shared by config and attention layers.

Kept free of runtime imports so both ``config.py`` (which cannot depend on
``layers/``) and ``layers/`` (which cannot transitively import ``envs.py``
through ``config.py``) can read the same sparse cutoff.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import Qwen4ExpTextConfig


def dense_max_model_len(config: Qwen4ExpTextConfig) -> int:
    """Longest sequence where every token fits in topk_blocks + open tail."""
    ratio = config.indexer_compress_ratio
    budget = config.indexer_budget
    if ratio is None or budget is None:
        raise ValueError(
            "Qwen4Exp config requires indexer_compress_ratio and indexer_budget."
        )
    if ratio <= 0 or budget < 0:
        raise ValueError(
            "Qwen4Exp QSA requires indexer_compress_ratio > 0 and "
            f"indexer_budget >= 0, got ratio={ratio}, budget={budget}."
        )
    return (budget // ratio + 1) * ratio - 1
