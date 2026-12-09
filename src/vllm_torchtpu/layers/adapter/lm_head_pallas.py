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
"""bf16 LM head as one Pallas call for decode-sized calls
(``TPU_LM_HEAD_PALLAS_MAX_ROWS``, `kernels.bf16_lm_head`).

Every decode logits call (the verify rows and the DSpark draft rows) reads
this rank's whole vocab shard, 25008 x 6144 bf16 = 307 MB at TP 8. XLA's dot
fusion streams it at ~2.3 TB/s (served j-6036a4c3: 132 us at 154 draft rows,
120 us at 32 verify rows); the Pallas call at ~2.5-2.75 TB/s (anvil: 122 /
112 us). Same weight and precision: bf16 operands, f32 accumulation.
"""

import math

import torch
from torch_tpu._internal import pallas
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.bf16_lm_head import bf16_lm_head
from vllm_torchtpu.layers.adapter.lm_head_e4m3 import _blocker
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Built at import: torch_tpu cannot create a jax_op inside a traced forward.
_logits = pallas.jax_op("pallas::bf16_lm_head", bf16_lm_head)
_logits.register_fake(
    lambda x, w: torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
)


class PallasLMHeadMethod(UnquantizedEmbeddingMethod):
    """The unquantized LM head, with calls of at most
    TPU_LM_HEAD_PALLAS_MAX_ROWS bf16 rows and no bias on the Pallas call."""

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rows = math.prod(x.shape[:-1])
        # Rows are static at trace time, so each bucket picks one path.
        if (
            bias is None
            and rows <= envs.TPU_LM_HEAD_PALLAS_MAX_ROWS
            and x.dtype == layer.weight.dtype == torch.bfloat16
        ):
            out = _logits(x.reshape(rows, x.shape[-1]), layer.weight)
            return out.reshape(*x.shape[:-1], layer.weight.shape[0])
        return super().apply(layer, x, bias)


def arm(model: torch.nn.Module, draft: torch.nn.Module | None) -> bool:
    """Route the target's LM head (and the draft's, when it is the same
    module) through `PallasLMHeadMethod`. Returns whether it was armed."""
    head = getattr(model, "lm_head", None)
    if head is None:
        logger.warning("TPU_LM_HEAD_PALLAS_MAX_ROWS ignored: the model has no lm_head")
        return False
    draft_head = getattr(draft, "lm_head", None) if draft is not None else None
    procs = [
        getattr(model, "logits_processor", None),
        getattr(draft, "logits_processor", None) if draft is not None else None,
    ]
    why = _blocker(head, procs)
    if why is not None:
        logger.warning("TPU_LM_HEAD_PALLAS_MAX_ROWS ignored: %s", why)
        return False
    head.quant_method = PallasLMHeadMethod()
    logger.info(
        "TPU_LM_HEAD_PALLAS_MAX_ROWS=%d: LM head shard %s on the Pallas call for "
        "calls of 1..%d rows (shared with the draft: %s)",
        envs.TPU_LM_HEAD_PALLAS_MAX_ROWS,
        tuple(head.weight.shape),
        envs.TPU_LM_HEAD_PALLAS_MAX_ROWS,
        draft_head is head,
    )
    return True
