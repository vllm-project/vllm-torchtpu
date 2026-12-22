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
"""bf16 LM head calls of few rows on the streaming Pallas kernel
(``kernels/lm_head_stream.py``, ``TPU_LM_HEAD_STREAM``), for models that opt
in with a true ``stream_lm_head`` class attribute.

The weight and its values are unchanged: only the matmul that reads it is
replaced, for calls whose rows fit the kernel (`kernel.fits`; rows are static
per compiled bucket, so each bucket takes one path)."""

import math

import jax
import torch
from torch_tpu._internal import pallas
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

from vllm_torchtpu.kernels import lm_head_stream as kernel
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def _logits(x: jax.Array, w: jax.Array) -> jax.Array:
    return kernel.lm_head_logits(x, w)


# Registered at import: Dynamo cannot trace a registration inside a forward.
_LOGITS_OP = pallas.jax_op("pallas::lm_head_stream", _logits)
_LOGITS_OP.register_fake(
    lambda x, w: torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
)


class StreamLMHeadMethod(UnquantizedEmbeddingMethod):
    """`UnquantizedEmbeddingMethod` whose few-row applies stream the weight."""

    def __init__(self, vmem_budget: int):
        super().__init__()
        self.vmem_budget = vmem_budget

    def streams(self, rows: int, x: torch.Tensor, weight: torch.Tensor) -> bool:
        """Whether a ``rows``-row call takes the kernel (else the XLA matmul:
        too many rows, not bf16, or its buffers do not fit VMEM)."""
        return x.dtype == weight.dtype == torch.bfloat16 and kernel.fits(
            rows, weight.shape[1], weight.shape[0], self.vmem_budget
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rows = math.prod(x.shape[:-1])
        if not self.streams(rows, x, layer.weight):
            return super().apply(layer, x, bias)
        out = _LOGITS_OP(x.reshape(rows, x.shape[-1]), layer.weight)
        out = out.reshape(*x.shape[:-1], layer.weight.shape[0])
        return out if bias is None else out + bias


def arm(model: torch.nn.Module) -> bool:
    """Put the target's LM head (a draft that shares the module with it
    included) on the streaming method. Returns whether it was armed."""
    lm = model.get_language_model() if hasattr(model, "get_language_model") else model
    if not getattr(lm, "stream_lm_head", False):
        return False
    head = getattr(lm, "lm_head", None)
    method = getattr(head, "quant_method", None)
    if type(method) is not UnquantizedEmbeddingMethod:
        logger.info(
            "TPU_LM_HEAD_STREAM: not armed, the LM head uses %s",
            type(method).__name__,
        )
        return False
    budget = kernel.vmem_budget()
    head.quant_method = StreamLMHeadMethod(budget)
    logger.info(
        "TPU_LM_HEAD_STREAM=1: LM head shard %s streamed by the Pallas kernel "
        "for calls of at most %d rows (VMEM budget %d MiB)",
        tuple(head.weight.shape),
        kernel.MAX_ROWS,
        budget >> 20,
    )
    return True
