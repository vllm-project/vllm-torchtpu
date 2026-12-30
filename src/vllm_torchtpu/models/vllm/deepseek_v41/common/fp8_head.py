# SPDX-License-Identifier: Apache-2.0
"""Replicated FP8 LM head (``TPU_DEEPSEEK_V41_FP8_LM_HEAD``).

A decode step reads the whole [vocab, D] head twice, for the target's logits
and for DSpark's draft logits (the draft shares the target's ``lm_head``
module). Held in FP8 (e4m3) with one float32 scale per vocabulary row, each
read halves. The rows are quantized per row inside the op and multiply on the
FP8 MXU, so the head stays bound by its weight read for any decode row count
(FP8's ridge on v7x is ~720 FLOP per byte, i.e. ~360 rows); at BF16 rate the
MXU would bind first from ~180 rows. Not bit-exact: the logits change.
"""

import functools
from typing import Any, cast

import jax
import torch
from jax.sharding import PartitionSpec as P
from torch_tpu._internal import pallas

from vllm_torchtpu.kernels.logits_head import (
    PAIR_MAX_ROWS,
    logits_head_fp8,
    logits_head_fp8_pair,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.deepseek_v41.common.engram_columns import (
    ep_mesh_and_chip_groups,
)
from vllm_torchtpu.models.vllm.deepseek_v41.common.vocab_parallel_head import (
    _logits_processor_reason,
)
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

# Rows quantized per host pass: bounds the float32 copy to ~170 MB.
_QUANTIZE_ROWS = 8192


def quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[V, D] head -> FP8 (e4m3) rows and their [1, V] float32 scales (row
    max |w| over the FP8 maximum; 1 for a zero row), on ``weight``'s device.
    Quantized on the host, once."""
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    quantized = torch.empty(weight.shape, dtype=torch.float8_e4m3fn)
    scale = torch.empty((weight.shape[0], 1), dtype=torch.float32)
    for start in range(0, weight.shape[0], _QUANTIZE_ROWS):
        rows = weight[start : start + _QUANTIZE_ROWS].cpu().float()
        part = rows.abs().amax(dim=1, keepdim=True) / fp8_max
        part = torch.where(part == 0.0, torch.ones_like(part), part)
        quantized[start : start + rows.shape[0]] = (rows / part).to(torch.float8_e4m3fn)
        scale[start : start + rows.shape[0]] = part
    return quantized.to(weight.device), scale.reshape(1, -1).to(weight.device)


@functools.cache
def _op():
    op = pallas.jax_op(
        "pallas::logits_head_fp8",
        logits_head_fp8,
        mesh=None,
        input_partition_specs=cast(Any, (P(),) * 3),
    )
    op.register_fake(
        lambda hidden, weight, scale: hidden.new_empty(
            (hidden.shape[0], weight.shape[0]), dtype=torch.bfloat16
        )
    )
    return op


def _pair_logits(
    hidden: jax.Array, weight: jax.Array, scale: jax.Array, ids: jax.Array
) -> jax.Array:
    # Every rank scores the same row count, so both cores of a chip take the
    # same branch.
    if hidden.shape[0] <= PAIR_MAX_ROWS:
        return logits_head_fp8_pair(hidden, weight, scale, ids)
    return logits_head_fp8(hidden, weight, scale)


@functools.cache
def _pair_op():
    mesh, _ = ep_mesh_and_chip_groups()
    rows = P(mesh.axis_names[0], None)
    specs = (rows,) * 4

    # jax_op reads the annotations.
    def head(
        hidden: jax.Array, weight: jax.Array, scale: jax.Array, ids: jax.Array
    ) -> jax.Array:
        return jax.shard_map(
            _pair_logits, mesh=mesh, in_specs=specs, out_specs=rows, check_vma=False
        )(hidden, weight, scale, ids)

    op = pallas.jax_op(
        "pallas::logits_head_fp8_pair",
        head,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=rows,
    )
    op.register_fake(
        lambda hidden, weight, scale, ids: hidden.new_empty(
            (hidden.shape[0], weight.shape[0]), dtype=torch.bfloat16
        )
    )
    return op


def pair(lm_head: torch.nn.Module, ids: tuple[int, int]) -> None:
    """Let ``logits(..., paired=True)`` split the head's weight with the
    chip-mate (``logits_head_fp8_pair``); ``ids`` is the rank's
    ``csa2_adapter.chip_pair_ids``. Outside a trace: it builds the EP mesh."""
    if not is_fp8(lm_head):
        raise ValueError(
            "An LM head split over a chip's cores needs TPU_DEEPSEEK_V41_FP8_LM_HEAD=1"
        )
    lm_head.fp8_pair_ids = torch.tensor(
        [ids], dtype=torch.int32, device=lm_head.weight.device
    )
    lm_head.fp8_pair_op = _pair_op()


def apply(lm_head: torch.nn.Module, logits_processor) -> None:
    """Replace the whole BF16 head with its FP8 form and attach the op."""
    reason = _logits_processor_reason(lm_head, logits_processor)
    weight = lm_head.weight
    if reason is None and weight.dtype != torch.bfloat16:
        reason = f"the head is {weight.dtype}, not BF16"
    if reason is not None:
        raise ValueError(f"TPU_DEEPSEEK_V41_FP8_LM_HEAD=1 cannot apply: {reason}")
    quantized, scale = quantize(weight.data)
    synchronize_tensors([quantized, scale])
    lm_head.weight = torch.nn.Parameter(quantized, requires_grad=False)
    lm_head.fp8_scale = scale
    lm_head.fp8_op = _op()
    logger.info("FP8 LM head: %s e4m3, one scale per vocab row", tuple(weight.shape))


def is_fp8(lm_head: torch.nn.Module | None) -> bool:
    return getattr(lm_head, "fp8_op", None) is not None


def logits(
    lm_head: torch.nn.Module, hidden: torch.Tensor, *, paired: bool = False
) -> torch.Tensor:
    """[T, D] rows -> [T, V] BF16 logits. ``paired``: every EP rank makes this
    call, with the same T, in a program its chip-mate runs too (``pair``);
    same logits."""
    if paired:
        return lm_head.fp8_pair_op(
            hidden, lm_head.weight, lm_head.fp8_scale, lm_head.fp8_pair_ids
        )
    return lm_head.fp8_op(hidden, lm_head.weight, lm_head.fp8_scale)
