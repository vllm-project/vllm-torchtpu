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
"""Shared rank operands for DCP / request-sharded / token-sharded QSA ops.

Each QSA layer passes its DCP rank (``dcp_rank``) and TP rank
(``token_shard_index`` / ``row_shard_index``) as an int32 [1] operand so that
every rank traces the same program. With ``VLLM_TPU_QSA_SHARED_RANK_OPERANDS``
on, all layers on a rank share one tensor object for each (kind, value, device),
so the compiled step takes one input instead of one per layer and XLA can CSE
the per-step selection metadata derived from it. Off (default): a fresh tensor
per call.
"""

import torch

from vllm_torchtpu.logger import init_logger

from . import envs

logger = init_logger(__name__)

_SHARED: dict[tuple[str, int, str], torch.Tensor] = {}
_LOGGED = False


def rank_operand(kind: str, value: int, device=None) -> torch.Tensor:
    """``torch.full((1,), value, dtype=int32, device=device)``; one shared object
    per (kind, value, device) when VLLM_TPU_QSA_SHARED_RANK_OPERANDS is on."""
    if not envs.VLLM_TPU_QSA_SHARED_RANK_OPERANDS:
        return torch.full((1,), value, dtype=torch.int32, device=device)
    key = (
        kind,
        int(value),
        str(torch.device(device)) if device is not None else "default",
    )
    tensor = _SHARED.get(key)
    if tensor is None:
        tensor = torch.full((1,), value, dtype=torch.int32, device=device)
        _SHARED[key] = tensor
        return tensor
    global _LOGGED
    if not _LOGGED:
        _LOGGED = True
        logger.info(
            "QSA shared rank operands: on (%s %d reused across QSA layers)",
            kind,
            int(value),
        )
    return tensor
