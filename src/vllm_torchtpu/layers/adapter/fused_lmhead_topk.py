# SPDX-License-Identifier: Apache-2.0
"""Torch/vLLM adapter for VLLM_TPU_FUSED_LMHEAD_TOPK (Wave 8B DD2).

Armed once outside torch.compile (`arm_fused_lmhead_topk` in
`tpu_runner._resolve_shard_head_owner`) and invoked from
``runner/vocab_shard_verify.shard_candidates`` inside Dynamo-compiled
`compute_selected_candidates` with zero lazy imports or on-the-fly custom-op
registration.

Strictly per-rank (each TP worker passes its own ``head.weight [V_shard, H]``
and replicated ``hidden_states [T, H]``); returns ``(values_f32 [T, k],
local_ids_i32 [T, k])`` ready for the existing TP all-gather.
"""

from typing import Any

import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.fused_lmhead_topk import (
    DEFAULT_V_TILE,
    MAX_K,
    MAX_VOCAB_SHARD,
    fused_lmhead_topk,
)
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.logger import init_logger

try:
    import jax
    from torch_tpu._internal.pallas import jax_op
except ImportError:  # pure-CPU unit-test hosts without jax / torch_tpu
    jax = None  # type: ignore[assignment]
    jax_op = None  # type: ignore[assignment]

logger = init_logger(__name__)

FUSED_LMHEAD_TOPK_OP_ATTR = "_vllm_tpu_fused_lmhead_topk_op"
_OPS: dict[tuple[int, int, int], Any] = {}
_UNQUANTIZED_HEAD_METHODS = (
    "UnquantizedEmbeddingMethod",
    "UnquantizedLinearMethod",
    "VllmUnquantizedLinearMethod",
)


def _head_eligible(processor: Any, head: Any, k: int) -> bool:
    """Static head/processor eligibility (independent of runtime hidden_states)."""
    if not envs.VLLM_TPU_FUSED_LMHEAD_TOPK:
        return False
    if getattr(processor, "logits_as_input", False):
        return False
    if getattr(processor, "soft_cap", None) is not None:
        return False
    if float(getattr(processor, "scale", 1.0)) != 1.0:
        return False
    if getattr(head, "bias", None) is not None:
        return False
    if getattr(head, WEIGHT_FLIPPED_ATTR, False):
        return False
    weight = getattr(head, "weight", None)
    if weight is None or weight.dim() != 2 or weight.dtype != torch.bfloat16:
        return False
    v_shard, h_w = int(weight.shape[0]), int(weight.shape[1])
    num_pad = int(
        getattr(getattr(head, "shard_indices", None), "num_org_vocab_padding", 0)
    )
    if (
        h_w % 128 != 0
        or v_shard % 16 != 0
        or v_shard > MAX_VOCAB_SHARD
        or k < 1
        or k > MAX_K
        or k > v_shard - num_pad
    ):
        return False
    qm = getattr(head, "quant_method", None)
    if qm is not None and type(qm).__name__ not in _UNQUANTIZED_HEAD_METHODS:
        return False
    return True


def can_run_fused_lmhead_topk(
    processor: Any, head: Any, hidden_states: torch.Tensor, k: int
) -> bool:
    """Whether `fused_lmhead_topk` is BF16-exact and supported for this head."""
    if getattr(head, FUSED_LMHEAD_TOPK_OP_ATTR, None) is not None:
        return (
            hidden_states.dtype == torch.bfloat16
            and hidden_states.dim() == 2
            and int(hidden_states.shape[-1]) == int(head.weight.shape[1])
        )
    if hidden_states.dtype != torch.bfloat16 or hidden_states.dim() != 2:
        return False
    if not _head_eligible(processor, head, k):
        return False
    return int(head.weight.shape[1]) == int(hidden_states.shape[-1])


def _get_op(k: int, num_pad: int, v_tile: int = DEFAULT_V_TILE):
    key = (int(k), int(num_pad), int(v_tile))
    op = _OPS.get(key)
    if op is not None:
        return op
    if jax is None or jax_op is None:
        raise RuntimeError(
            "VLLM_TPU_FUSED_LMHEAD_TOPK requires jax and torch_tpu._internal.pallas.jax_op"
        )
    k_i, pad_i, vt_i = key

    def fn(x: jax.Array, w: jax.Array) -> tuple[jax.Array, jax.Array]:
        return fused_lmhead_topk(x, w, k=k_i, num_pad=pad_i, v_tile=vt_i)

    op = jax_op(f"pallas::fused_lmhead_topk_k{k_i}_p{pad_i}_vt{vt_i}", fn)

    def _fake(x: torch.Tensor, w: torch.Tensor):
        return (
            torch.empty((x.shape[0], k_i), dtype=torch.float32, device=x.device),
            torch.empty((x.shape[0], k_i), dtype=torch.int32, device=x.device),
        )

    op.register_fake(_fake)
    _OPS[key] = op
    return op


def arm_fused_lmhead_topk(owner: Any, k: int, v_tile: int = DEFAULT_V_TILE) -> bool:
    """Eagerly register & attach the fused LM-head+top-k op on `owner.lm_head`
    OUTSIDE torch.compile so Dynamo traces only the pre-registered custom op."""
    if not envs.VLLM_TPU_FUSED_LMHEAD_TOPK:
        return False
    processor = getattr(owner, "logits_processor", None)
    head = getattr(owner, "lm_head", None)
    if processor is None or head is None or not _head_eligible(processor, head, k):
        return False
    num_pad = int(
        getattr(getattr(head, "shard_indices", None), "num_org_vocab_padding", 0)
    )
    op = _get_op(k, num_pad, v_tile)
    setattr(head, FUSED_LMHEAD_TOPK_OP_ATTR, op)
    logger.info(
        "Armed VLLM_TPU_FUSED_LMHEAD_TOPK (k=%d, v_shard=%d, h=%d, num_pad=%d, v_tile=%d)",
        int(k),
        int(head.weight.shape[0]),
        int(head.weight.shape[1]),
        num_pad,
        int(v_tile),
    )
    return True


def fused_lmhead_topk_torch(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    k: int,
    num_pad: int = 0,
    v_tile: int = DEFAULT_V_TILE,
    head: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the pre-armed (or cached) fused Pallas LM-head + per-rank top-k op."""
    op = getattr(head, FUSED_LMHEAD_TOPK_OP_ATTR, None) if head is not None else None
    if op is None:
        op = _get_op(k, num_pad, v_tile)
    return op(hidden_states, weight)
