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
"""TPU_MINIMAX_M3_MK_HEAD: the verify head of the fused post-backbone body
(`compute_selected_logits`: row gather, e4m3 LM head, vocab all-gather) as
one MKB head stage call (`mkb/head_stage.head_logits`, norm "none": the rows
are the served final norm's output, which the backbone returns).

Same bits as `compute_selected_logits` ([R, org_vocab] bf16, rows in
``logits_indices`` order). The fused post-backbone program, the
TPU_MINIMAX_M3_WHOLE_STEP regions and the post_split verify launch all trace
the head through the body `TPUModelRunner._fused_post_body_fns` returns, so the
one swap there covers them. Steps whose padded token count
`head_stage.applies` refuses (above TPU_MINIMAX_M3_MK_HEAD_MAX_TOKENS) keep
the served head; the choice is static per program (the token count is a
static shape).

The op is built once on the host before the first trace (Dynamo cannot build
a jax_op inside a traced body). The TP rank enters as data (the armed Pallas
all-reduce's rank tensor): torch_tpu's SPMD partitioner refuses the
partition-id that `lax.axis_index` lowers to.
"""

from __future__ import annotations

import functools
from typing import Any, NamedTuple

import torch

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# The padded token counts the head may take (whole 8-row tiles); which of
# them do is `head_stage.applies`.
_TOKEN_TILE = 8
_MAX_TOKENS_SCANNED = 512


class MkbHead(NamedTuple):
    op: Any  # (rank i32[1, 1], idx i32[R], normed bf16[T, H], w, ws) -> [R, org_vocab]
    rank: torch.Tensor
    tokens: frozenset  # padded token counts that take the MKB head
    org_vocab: int


def _refuse(reason: str) -> None:
    logger.warning(
        "TPU_MINIMAX_M3_MK_HEAD=1 refused (%s); the verify head stays "
        "compute_selected_logits.",
        reason,
    )


def head_tokens() -> frozenset:
    """The padded token counts `head_stage.applies` takes (the one MK_HEAD
    gate, read once on the host)."""
    from vllm_torchtpu.kernels.experimental.mkb import head_stage

    return frozenset(
        t
        for t in range(_TOKEN_TILE, _MAX_TOKENS_SCANNED + 1, _TOKEN_TILE)
        if head_stage.applies(t)
    )


def refusal(model: Any, tp: int) -> str | None:
    """Why the model's head cannot take the MKB head stage, or None."""
    lm_head = getattr(model, "lm_head", None)
    processor = getattr(model, "logits_processor", None)
    if lm_head is None or processor is None:
        return "the model has no lm_head / logits_processor"
    weight = getattr(lm_head, "weight", None)
    scale = getattr(lm_head, "weight_scale", None)
    if weight is None or weight.dtype != torch.float8_e4m3fn or scale is None:
        return "the LM head is not the e4m3 head (TPU_LM_HEAD_TARGET_FP8=1)"
    if getattr(lm_head, "bias", None) is not None:
        return "the LM head has a bias"
    if (
        getattr(processor, "logits_as_input", False)
        or getattr(processor, "soft_cap", None) is not None
        or getattr(processor, "scale", 1.0) != 1.0
    ):
        return "the logits processor scales, caps or passes the logits through"
    vs = weight.shape[0]
    org = processor.org_vocab_size
    if vs % 16 or not vs * (tp - 1) < org <= vs * tp:
        return f"vocab shard {vs} x tp {tp} does not cover org vocab {org}"
    return None


@functools.lru_cache(maxsize=None)
def _parts(t: int, r: int, h: int, vs: int, tp: int, org_vocab: int, bv: int):
    from vllm_torchtpu.kernels.experimental.mkb import head_stage

    return head_stage.head_parts(
        t, r, h=h, vs=vs, tp=tp, org_vocab=org_vocab, bv=bv, norm="none"
    )


def head_body(tp: int, org_vocab: int, interpret: bool = False):
    """The per-rank jax body: (rank i32[1, 1], idx i32[R], normed [T, H],
    w e4m3 [Vs, H], ws f32 [1, Vs]) -> [R, org_vocab] bf16."""
    from vllm_torchtpu.kernels import fp8_lm_head
    from vllm_torchtpu.kernels.experimental.mkb import head_stage

    def body(rank, idx, normed, w, ws):
        # The served kernel's vocab tile: the stage runs its grid step's body
        # per tile, and the tile width changes the dot's bits.
        parts = _parts(
            normed.shape[0],
            idx.shape[0],
            normed.shape[1],
            w.shape[0],
            tp,
            org_vocab,
            fp8_lm_head.BLOCK_V,
        )
        return head_stage.head_logits(
            parts, rank.reshape(1), idx, normed, w, ws, interpret=interpret
        )

    return body


def build(model: Any) -> MkbHead | None:
    """The MKB head for ``model`` (the runner's model: lm_head,
    logits_processor), or None when TPU_MINIMAX_M3_MK_HEAD is off or refused
    (logged)."""
    from vllm_torchtpu import envs

    if not envs.TPU_MINIMAX_M3_MK_HEAD:
        return None
    tokens = head_tokens()
    if not tokens:
        _refuse("no padded token count passes head_stage.applies")
        return None
    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed import pallas_all_reduce

    ranks = tuple(get_tp_group().ranks)
    armed = pallas_all_reduce.armed_for(ranks)
    rank = pallas_all_reduce.armed_rank(ranks)
    if armed is None or rank is None:
        _refuse("needs the Pallas TP all-reduce armed on a rank-ordered mesh")
        return None
    tp = len(ranks)
    if (reason := refusal(model, tp)) is not None:
        _refuse(reason)
        return None
    org = int(model.logits_processor.org_vocab_size)
    op = _build_op(armed.mesh, tp, org)
    logger.info(
        "TPU_MINIMAX_M3_MK_HEAD=1: the verify head is the MKB head stage at "
        "padded token counts %s (tp %d, vocab shard %d, org vocab %d); larger "
        "steps keep compute_selected_logits.",
        sorted(tokens),
        tp,
        model.lm_head.weight.shape[0],
        org,
    )
    return MkbHead(op, rank, tokens, org)


def _build_op(mesh: Any, tp: int, org_vocab: int):
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.models.minimax_m3 import mkb_backbone

    axis = mesh.axis_names[0]
    names = ("rank", "idx", "normed", "weight", "weight_scale")

    def fake(rank, idx, normed, weight, weight_scale):
        return torch.empty(
            (idx.shape[0], org_vocab), dtype=torch.bfloat16, device=normed.device
        )

    return mkb_backbone._jax_op(
        "pallas::minimax_m3_mkb_head",
        mesh,
        head_body(tp, org_vocab),
        names,
        (P(axis),) * len(names),
        P(axis),
        fake,
    )


def selected_logits(
    head: MkbHead | None,
    served: Any,
    runner: Any,
    hidden_states: torch.Tensor,
    logits_indices: torch.Tensor,
) -> torch.Tensor:
    """The verify head body (traced): the MKB head stage when ``head`` takes
    this step's padded token count, else ``served`` (the uncompiled
    `compute_selected_logits`)."""
    if (
        head is None
        or hidden_states.dim() != 2
        or hidden_states.shape[0] not in head.tokens
        or hidden_states.dtype != torch.bfloat16
    ):
        return served(runner, hidden_states, logits_indices)
    lm_head = runner.model.lm_head
    return head.op(
        head.rank,
        logits_indices.to(torch.int32),
        hidden_states,
        lm_head.weight,
        lm_head.weight_scale,
    )
