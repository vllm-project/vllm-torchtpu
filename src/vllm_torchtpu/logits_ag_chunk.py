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
"""Opt-in row chunking for LogitsProcessor._gather_logits bf16 all-gather."""

from __future__ import annotations

from typing import Any, cast

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def install_patch() -> bool:
    """Split bf16 LogitsProcessor._gather_logits along rows when opted in.

    Runs strictly after the lm_head projection so the weight matrix is read only
    once. Default ``TPU_LOGITS_AG_CHUNK_ROWS=0`` is an exact no-op.
    """
    chunk_rows = int(envs.TPU_LOGITS_AG_CHUNK_ROWS)
    if chunk_rows <= 0:
        return False

    import torch
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    if getattr(LogitsProcessor._gather_logits, "_tpu_ag_chunk_patch", False):
        return True

    orig_gather = LogitsProcessor._gather_logits

    def _gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
        rows_per_chunk = int(envs.TPU_LOGITS_AG_CHUNK_ROWS)
        if (
            rows_per_chunk <= 0
            or not self.use_all_gather
            or logits.ndim != 2
            or logits.dtype != torch.bfloat16
            or logits.shape[0] <= rows_per_chunk
        ):
            return orig_gather(self, logits)
        parts = [
            orig_gather(self, logits[start : start + rows_per_chunk].contiguous())
            for start in range(0, logits.shape[0], rows_per_chunk)
        ]
        return torch.cat(parts, dim=0)

    cast(Any, _gather_logits)._tpu_ag_chunk_patch = True
    LogitsProcessor._gather_logits = _gather_logits  # type: ignore[method-assign]
    logger.info(
        "Enabled TPU_LOGITS_AG_CHUNK_ROWS=%d for LogitsProcessor._gather_logits",
        chunk_rows,
    )
    return True
