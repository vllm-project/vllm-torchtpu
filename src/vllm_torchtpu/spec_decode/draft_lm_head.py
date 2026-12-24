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
"""Draft-only FP8 lm_head quantization and vocab-parallel greedy argmax.

Speculative MTP5 drafting invokes the language-model head 5 times per decode
step, only to take a single greedy argmax token id per request row. Two
independent optimizations apply without ever mutating the target model's BF16
``lm_head``:

1. **Vocab-parallel local argmax** (both EP-sharded under
   ``TPU_DP_VOCAB_PARALLEL=1`` and TP-sharded otherwise): each rank projects
   onto its local vocabulary shard, masks padding columns, takes the local
   ``(max_val, global_id)`` pair, and exchanges only two ``int32`` values per
   row instead of all-gathering full-vocabulary logits. Ties resolve to the
   lowest token id, matching ``torch.argmax`` over the full vocabulary.
2. **Draft-only per-channel FP8 ``lm_head``** (``TPU_DRAFT_FP8_LM_HEAD=1``):
   quantizes a private K-major ``float8_e4m3fn`` + ``float32`` per-vocab-row
   scale copy of the shared ``lm_head`` shard at model load time and runs
   W8A16 matmul (BF16 activations x FP8 weights) during draft steps, halving
   HBM weight reads while leaving target verification 100% untouched BF16.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.collectives import all_to_all
from vllm_torchtpu.layers.adapter import dp_vocab_parallel
from vllm_torchtpu.layers.core.quantization import FP8_E4M3_MAX, _safe_inverse_scale
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

logger = init_logger(__name__)

# Private draft-only FP8 weights stored on the draft model, never on the shared
# target ParallelLMHead.
DRAFT_FP8_LM_HEAD_ATTR = "_tpu_draft_fp8_lm_head"

# Keep draft lm_head activations in BF16 (W8A16) for all draft token buckets to
# halve HBM weight reads with minimal quantization noise on draft acceptance.
_DRAFT_FP8_W8A16_MAX_ROWS = 4096


@dataclass
class DraftFp8HeadWeights:
    """Draft-only per-output-channel FP8 copy of an lm_head weight shard."""

    # Canonical K-major layout [hidden_size, vocab_shard] in float8_e4m3fn.
    weight_kn: torch.Tensor
    # Per-output-channel (per-vocab-row) float32 scale [vocab_shard].
    weight_scale: torch.Tensor
    # Identity of the ParallelLMHead whose weight was quantized.
    head_id: int


def resolve_draft_head(
    draft_model: torch.nn.Module,
    spec_step_idx: int = 0,
) -> (
    tuple[
        Callable[[torch.Tensor], torch.Tensor] | None,
        VocabParallelEmbedding,
        LogitsProcessor,
    ]
    | None
):
    """Resolve ``(shared_head_norm_fn, lm_head, logits_processor)`` for a draft.

    Supports DeepSeek / GLM MTP drafts (per-layer ``shared_head`` +
    ``model.logits_processor``) and generic drafts with top-level ``lm_head``
    and ``logits_processor``. Returns None when a ``draft_id_to_target_id``
    remapping table is present or no compatible head/processor is found.
    """
    if getattr(draft_model, "draft_id_to_target_id", None) is not None:
        return None
    inner = getattr(draft_model, "model", None)
    layers = getattr(inner, "layers", None)
    inner_lp = getattr(inner, "logits_processor", None)
    if layers is not None and inner_lp is not None:
        num_mtp = getattr(inner, "num_mtp_layers", None)
        start_idx = getattr(inner, "mtp_start_layer_idx", None)
        if num_mtp is not None and start_idx is not None:
            layer_key = str(start_idx + (spec_step_idx % num_mtp))
            mtp_layer = (
                layers[layer_key]
                if isinstance(layers, torch.nn.ModuleDict)
                else layers[spec_step_idx % num_mtp]
            )
            shared_head = getattr(mtp_layer, "shared_head", None)
            head = getattr(shared_head, "head", None)
            if shared_head is not None and head is not None:
                return shared_head, head, inner_lp
    lp = getattr(draft_model, "logits_processor", None)
    head = getattr(draft_model, "lm_head", None)
    if lp is not None and head is not None:
        return None, head, lp
    return None


def quantize_weight_fp8_per_channel(
    weight_nk: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a ``[vocab_shard, hidden]`` weight to K-major FP8 e4m3fn + f32 scales.

    Returns ``(weight_kn, weight_scale)`` with shapes ``[hidden, vocab_shard]``
    (``torch.float8_e4m3fn``) and ``[vocab_shard]`` (``torch.float32``).
    All-zero rows remain exact zeros without producing NaNs.
    """
    if weight_nk.ndim != 2:
        raise ValueError(
            f"Expected 2-D lm_head weight [vocab, hidden], got {tuple(weight_nk.shape)}"
        )
    w_f32 = weight_nk.detach().to(torch.float32)
    absmax = w_f32.abs().amax(dim=-1)
    w_scale = absmax / FP8_E4M3_MAX
    inv_scale = _safe_inverse_scale(w_scale)
    w_q_nk = torch.clamp(
        w_f32 * inv_scale.unsqueeze(-1), -FP8_E4M3_MAX, FP8_E4M3_MAX
    ).to(torch.float8_e4m3fn)
    w_q_kn = w_q_nk.t().contiguous()
    return w_q_kn, w_scale


def maybe_quantize_draft_lm_head(draft_model: torch.nn.Module) -> bool:
    """Create a private draft-only FP8 copy of the draft's lm_head shard.

    Controlled by ``TPU_DRAFT_FP8_LM_HEAD=1``. Never mutates the shared target
    ``ParallelLMHead`` so target verification remains bit-exact BF16.
    """
    if not envs.TPU_DRAFT_FP8_LM_HEAD:
        return False
    resolved = resolve_draft_head(draft_model, spec_step_idx=0)
    if resolved is None:
        return False
    _, head, _ = resolved
    weight = getattr(head, "weight", None)
    if weight is None or not isinstance(weight, torch.Tensor):
        return False
    if weight.ndim != 2 or not torch.is_floating_point(weight):
        return False
    fp8_dtypes = tuple(
        dt
        for dt in (
            getattr(torch, "float8_e4m3fn", None),
            getattr(torch, "float8_e5m2", None),
        )
        if dt is not None
    )
    if weight.dtype in fp8_dtypes:
        return False
    w_q_kn, w_scale = quantize_weight_fp8_per_channel(weight)
    if w_q_kn.device.type == "tpu":
        synchronize_tensors([w_q_kn, w_scale])
    setattr(
        draft_model,
        DRAFT_FP8_LM_HEAD_ATTR,
        DraftFp8HeadWeights(weight_kn=w_q_kn, weight_scale=w_scale, head_id=id(head)),
    )
    logger.info(
        "Created draft-only FP8 lm_head shard %s (%.1f MiB, W8A16); target "
        "lm_head stays untouched %s.",
        tuple(w_q_kn.shape),
        w_q_kn.numel() / (1024 * 1024),
        weight.dtype,
    )
    return True


def _project_draft_head(
    processor: Any,
    hidden_states: torch.Tensor,
    head: Any,
    embedding_bias: torch.Tensor | None,
    fp8_weights: DraftFp8HeadWeights | None,
) -> torch.Tensor:
    if fp8_weights is not None and fp8_weights.head_id == id(head):
        if hidden_states.device.type == "cpu":
            local = (
                torch.matmul(
                    hidden_states.to(torch.float32),
                    fp8_weights.weight_kn.to(torch.float32),
                )
                * fp8_weights.weight_scale.unsqueeze(0)
            ).to(hidden_states.dtype)
        else:
            from vllm_torchtpu.layers.adapter.linear_common import quantized_matmul

            local = quantized_matmul(
                hidden_states,
                fp8_weights.weight_kn,
                fp8_weights.weight_scale,
                w8a16_max_rows=_DRAFT_FP8_W8A16_MAX_ROWS,
            )
        if embedding_bias is not None:
            local = local + embedding_bias
        return local
    return processor._apply_head(head, hidden_states, embedding_bias)


def _shard_vocab_bounds(head: Any) -> tuple[Any, Any]:
    vocab_start = getattr(head, "org_vocab_start_index", None)
    vocab_end = getattr(head, "org_vocab_end_index", None)
    if vocab_start is None or vocab_end is None:
        shard_indices = head.shard_indices
        if vocab_start is None:
            vocab_start = shard_indices.org_vocab_start_index
        if vocab_end is None:
            vocab_end = shard_indices.org_vocab_end_index
    return vocab_start, vocab_end


def _local_shard_max(
    local: torch.Tensor,
    processor: Any,
    head: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply soft_cap/scale, mask padding, and return ``(max_vals, global_idx)``."""
    scale = getattr(processor, "scale", 1.0)
    if scale <= 0.0 and scale != 1.0:
        raise ValueError(
            "Vocab-parallel draft argmax does not support non-positive "
            f"logit scale {scale}."
        )
    soft_cap = getattr(processor, "soft_cap", None)
    if soft_cap is not None:
        local = torch.tanh(local / soft_cap) * soft_cap
    if scale != 1.0:
        local = local * scale

    shard_size = local.shape[-1]
    vocab_start, vocab_end = _shard_vocab_bounds(head)
    col_ids = (
        torch.arange(shard_size, device=local.device, dtype=torch.int64) + vocab_start
    )
    local = local.masked_fill(col_ids >= vocab_end, float("-inf"))
    local_vals, local_idx = local.max(dim=-1)
    global_idx = (local_idx + vocab_start).to(torch.int32)
    return local_vals, global_idx


def _vocab_matches_logits(head: Any, processor: Any) -> bool:
    """True when the shard bounds cover the exact vocabulary the logits keep."""
    head_org_vocab = getattr(head, "org_vocab_size", None)
    head_num_emb = getattr(head, "num_embeddings", None)
    proc_org_vocab = getattr(processor, "org_vocab_size", None)
    if (
        head_org_vocab is not None
        and head_num_emb is not None
        and head_num_emb != head_org_vocab
    ):
        return False
    return not (
        head_org_vocab is not None
        and proc_org_vocab is not None
        and proc_org_vocab != head_org_vocab
    )


def draft_top_tokens(
    draft_model: torch.nn.Module,
    hidden_states: torch.Tensor,
    spec_step_idx: int = 0,
    *,
    draft_replicated: bool = False,
) -> torch.Tensor | None:
    """Return greedy ``[rows]`` int32 draft token ids using vocab-parallel local
    argmax (and draft-only FP8 lm_head when enabled), else None.

    Dispatch order:
    1. EP-sharded ``ParallelLMHead`` (``TPU_DP_VOCAB_PARALLEL=1``): DP all-gather
       of hidden states, local shard projection (FP8 or BF16), local argmax,
       and ``[EP, 2, rows]`` int32 all-to-all.
    2. TP-sharded ``ParallelLMHead`` (``tp_size > 1`` and not replicated): local
       shard projection (FP8 or BF16), local argmax, and ``[rows, 2 * TP]``
       int32 TP all-gather (eliminating the full ``[rows, vocab]`` all-gather).
    3. Single-shard (``tp_size == 1`` or replicated) with draft-only FP8
       weights: FP8 projection + local argmax.
    """
    resolved = resolve_draft_head(draft_model, spec_step_idx=spec_step_idx)
    if resolved is None:
        return None
    shared_head, head, processor = resolved
    if getattr(processor, "logits_as_input", False):
        return None
    if not _vocab_matches_logits(head, processor):
        return None

    fp8_weights: DraftFp8HeadWeights | None = getattr(
        draft_model, DRAFT_FP8_LM_HEAD_ATTR, None
    )
    is_dp_vocab = bool(getattr(head, dp_vocab_parallel.DP_VOCAB_ATTR, False))
    tp_size = 1 if draft_replicated else int(getattr(head, "tp_size", 1))
    if not is_dp_vocab and tp_size <= 1 and fp8_weights is None:
        return None

    normed = shared_head(hidden_states) if shared_head is not None else hidden_states
    bias = getattr(head, "bias", None)

    if is_dp_vocab:
        group = head.parallel_group
        assert group is not None
        dp, tp = dp_vocab_parallel._groups()
        rows = normed.shape[0]
        gathered = dp.all_gather(normed, dim=0)  # [dp * rows, hidden]
        local = _project_draft_head(processor, gathered, head, bias, fp8_weights)
        local_vals, global_idx = _local_shard_max(local, processor, head)
        vals_bits = local_vals.to(torch.float32).contiguous().view(torch.int32)
        pair = torch.stack(
            [vals_bits.view(dp.world_size, rows), global_idx.view(dp.world_size, rows)],
            dim=1,
        )  # [dp, 2, rows]
        send = (
            pair.unsqueeze(1)
            .expand(-1, tp.world_size, -1, -1)
            .reshape(group.world_size, 2, rows)
        )
        recv = all_to_all(send, group)  # [EP, 2, rows]
        recv_vals = recv[:, 0, :].contiguous().view(torch.float32)  # [EP, rows]
        recv_idx = recv[:, 1, :]  # [EP, rows]
        best_shard = recv_vals.argmax(dim=0, keepdim=True)  # [1, rows]
        return recv_idx.gather(0, best_shard).squeeze(0)

    local = _project_draft_head(processor, normed, head, bias, fp8_weights)
    local_vals, global_idx = _local_shard_max(local, processor, head)
    if tp_size <= 1:
        return global_idx

    from vllm.distributed import tensor_model_parallel_all_gather

    rows = normed.shape[0]
    vals_bits = local_vals.to(torch.float32).contiguous().view(torch.int32)
    pair = torch.stack([vals_bits, global_idx], dim=-1)  # [rows, 2]
    gathered_pairs = tensor_model_parallel_all_gather(pair, dim=-1).reshape(
        rows, tp_size, 2
    )
    shard_vals = gathered_pairs[:, :, 0].contiguous().view(torch.float32)
    shard_idx = gathered_pairs[:, :, 1]
    best_shard = shard_vals.argmax(dim=-1, keepdim=True)  # [rows, 1]
    return shard_idx.gather(-1, best_shard).squeeze(-1)
