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

A decode logits call reads this rank's whole vocab shard, 25008 x 6144 bf16 =
307 MB at TP 8. XLA's dot fusion streams it at ~2.3 TB/s (r5 served trace:
132 us at 154 draft rows, 120 us at 32 verify rows); the Pallas call at
~2.5-2.75 TB/s (r5 bench: 122 / 112 us). Same weight and precision: bf16
operands, f32 accumulation.

`arm` runs after TPU_LM_HEAD_TARGET_FP8: a head that is no longer the bf16
unquantized module (the target's e4m3 copy) is left alone, so with that flag
only the draft's bf16 head (the DSpark draft logits) takes the Pallas call.
"""

import math

import torch
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter.lm_head_e4m3 import _blocker
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_logits_op = None


def _logits():
    """The `pallas::bf16_lm_head` op, built on first use (at arm time, before
    any trace: torch_tpu cannot create a jax_op inside a traced forward)."""
    global _logits_op
    if _logits_op is None:
        from torch_tpu._internal import pallas

        from vllm_torchtpu.kernels.bf16_lm_head import bf16_lm_head

        op = pallas.jax_op("pallas::bf16_lm_head", bf16_lm_head)
        op.register_fake(
            lambda x, w: torch.empty(
                (x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device
            )
        )
        _logits_op = op
    return _logits_op


def takes_pallas(rows: int, x_dtype: torch.dtype, w_dtype: torch.dtype, bias) -> bool:
    """Whether a logits call of `rows` rows runs the Pallas call (rows are
    static at trace time, so each bucket picks one path)."""
    return (
        bias is None
        and 0 < rows <= envs.TPU_LM_HEAD_PALLAS_MAX_ROWS
        and x_dtype == w_dtype == torch.bfloat16
    )


class PallasLMHeadMethod(UnquantizedEmbeddingMethod):
    """The unquantized LM head, with calls of at most
    TPU_LM_HEAD_PALLAS_MAX_ROWS bf16 rows and no bias on the Pallas call."""

    def __init__(self) -> None:
        super().__init__()
        self._op = _logits()

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rows = math.prod(x.shape[:-1])
        if takes_pallas(rows, x.dtype, layer.weight.dtype, bias):
            out = self._op(x.reshape(rows, x.shape[-1]), layer.weight)
            return out.reshape(*x.shape[:-1], layer.weight.shape[0])
        return super().apply(layer, x, bias)


def arm(model: torch.nn.Module, draft: torch.nn.Module | None) -> list[str]:
    """Route every still-bf16 unquantized LM head of the target and the draft
    through `PallasLMHeadMethod`. Returns the armed heads' names ("target",
    "draft"; one module shared by both is armed once)."""
    heads: list[tuple[str, torch.nn.Module, list]] = []
    for name, owner in (("target", model), ("draft", draft)):
        head = getattr(owner, "lm_head", None) if owner is not None else None
        if head is None:
            continue
        proc = getattr(owner, "logits_processor", None)
        for i, (_, h, procs) in enumerate(heads):
            if h is head:
                heads[i] = (heads[i][0] + "+" + name, h, procs + [proc])
                break
        else:
            heads.append((name, head, [proc]))
    armed = []
    for name, head, procs in heads:
        why = _blocker(head, procs)
        if why is not None:
            logger.info("TPU_LM_HEAD_PALLAS_MAX_ROWS: %s head left as is: %s", name, why)
            continue
        head.quant_method = PallasLMHeadMethod()
        armed.append(name)
        logger.info(
            "TPU_LM_HEAD_PALLAS_MAX_ROWS=%d: %s LM head shard %s on the Pallas call "
            "for calls of 1..%d rows",
            envs.TPU_LM_HEAD_PALLAS_MAX_ROWS,
            name,
            tuple(head.weight.shape),
            envs.TPU_LM_HEAD_PALLAS_MAX_ROWS,
        )
    if not armed:
        logger.warning("TPU_LM_HEAD_PALLAS_MAX_ROWS ignored: no bf16 unquantized LM head")
    return armed
