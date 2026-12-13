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

# Provenance: copied from src/vllm_torchtpu/models/vllm/qwen4_exp/mtp.py at
# 31f5b61dcb10bc804dd665b2a9e4584bb22e44dc.
#   Owned by models/qwen4_exp from this copy on.
"""Qwen4Exp (Qwen3.8 Flash Next) MTP draft on the TPU-native backbone.

Follows upstream ``vllm.models.qwen4_exp.{nvidia,amd}.mtp`` exactly:

* the token embedding (shared with the target) passes ``pre_fc_norm_embedding``
  and ``fc_embedding`` to [T, H];
* the target's *pre-final-mixer* multi-stream hidden state [T, hc*H] passes one
  RMSNorm over all hc*H elements (``pre_fc_norm_hidden``), then the shared
  ``fc_hidden`` per HC stream; the embedding is added to every stream;
* one full-attention decoder layer (QSA with its indexer, routed + shared MoE
  and both hyper-connections; no PLE) runs on that multi-stream state;
* the MTP's own ``hyper_connection_mixer`` collapses it to [T, H] for the
  shared LM head, while the multi-stream state feeds the next draft step.

The QSA layer owns ordinary unified-pool pages (``mtp.layers.<L>.self_attn``
plus its compressed-key and raw-ring groups), planned by ``native_cache_specs``
and bound by ``Qwen4ExpPooledCache``. Its ragged geometry comes from its own
forward-context metadata, which the runner's MTP proposer builds for step 0
(the target's chunk) and for the one-token loop steps.
"""

import copy
import importlib
import itertools
import re
from collections.abc import Iterable
from typing import Any, ClassVar, Literal, cast

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers import logits_processor as lp_module
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import (
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
    get_masked_input_and_mask,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.v1.kv_cache_interface import CircularBufferSpec, FullAttentionSpec

from vllm_torchtpu.layers.adapter.linear_common import KEEP_VLLM_LAYOUT_ATTR
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

from . import envs, plan
from .attention import QSAMetadata
from .config import mtp_layer_prefixes
from .hyperconnection import GatedResidual, legacy_prefill_policy
from .megakernel import envs as mk_envs
from .model import (
    Qwen4ExpDecoderLayer,
    Qwen4ExpForCausalLM,
    _parameter_storage_key,
    hc_config,
    is_remote_expert_block_scale,
    load_layer_mlp_weights,
    local_expert_ids,
    moe_weights_mapper,
    replicated_lookup,
    verify_moe_checkpoint,
)
from .ops.fp8_linear import (
    _call_bf16_linear_top1,
    _call_fp8_linear,
    _call_fp8_linear_top1,
    _call_mtp_fc_fuse_fp8,
    _get_bf16_linear_top1_op,
    _get_fp8_linear_op,
    _get_fp8_linear_top1_op,
    _get_mtp_fc_fuse_fp8_op,
)
from .quant import (
    Qwen4ExpFp8LinearMethod,
    enable_fp8_projection,
    quantize_weight_per_channel,
)

logger = init_logger(__name__)
_VllmLogitsProcessor = LogitsProcessor

_CHECKPOINT_LAYER = re.compile(r"^mtp\.layers\.(\d+)\.")


def remap_mtp_ignored_layers(names, first_layer):
    """Checkpoint ``mtp.layers.<i>`` -> draft module ``mtp.layers.<first+i>``."""
    return [
        _CHECKPOINT_LAYER.sub(
            lambda m: f"mtp.layers.{first_layer + int(m.group(1))}.", name
        )
        if name.startswith("mtp.layers.")
        else name
        for name in names
    ]


def draft_quant_config(quant_config, first_layer):
    """The target's FP8 config with the MTP layer's BF16 modules renamed.

    The draft shares the target's quant config object; mutating it would
    change the target's layer matching, so return a shallow copy with only
    the skip list replaced.
    """
    if quant_config is None:
        return None
    ignored = getattr(quant_config, "ignored_layers", None)
    if not ignored:
        return quant_config
    config = copy.copy(quant_config)
    config.ignored_layers = remap_mtp_ignored_layers(ignored, first_layer)
    return config


# The target's embedding in the checkpoint (Qwen4ExpForCausalLM.hf_to_vllm_mapper maps
# "model.language_model." to "model."); the draft shares it.
TARGET_EMBED_CHECKPOINT_NAMES = (
    "model.language_model.embed_tokens.weight",
    "model.embed_tokens.weight",
)


def draft_needs_own_embedding(vllm_config) -> bool:
    """Whether this engine's draft must hold its own copy of the shared embedding.

    A pipeline builds the target's ``embed_tokens`` on its first stage only
    (``Qwen4ExpBackbone``: ``PPMissingLayer`` elsewhere), while the draft runs
    on the last stage: there the draft loads the checkpoint embedding itself;
    everywhere else it borrows the target's.
    """
    from .pp import is_first_stage, pipeline_size

    return pipeline_size(vllm_config) > 1 and not is_first_stage(vllm_config)


def draft_kv_producer(vllm_config) -> bool:
    """Whether this engine ships KV to another engine (kv_producer or kv_both).

    ``VLLM_TPU_QSA_DRAFT_NO_INDEX_STATE`` leaves the draft's compressed keys,
    raw ring and tags unwritten, which is only valid on a decode consumer; a
    producer would ship that stale index state to its peer.
    """
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    return getattr(transfer, "kv_role", None) in ("kv_producer", "kv_both")


def _gather_tp_agreement(vec: list[int]) -> list[list[int]]:
    """Gather ``vec`` from every TP rank over the TP CPU group (fail-stop)."""
    from vllm.distributed.parallel_state import get_tp_group

    group = get_tp_group()
    world = int(getattr(group, "world_size", 1))
    if world <= 1:
        return [list(vec)]
    tensor = torch.tensor([int(v) for v in vec], dtype=torch.int64)
    gathered = [torch.zeros_like(tensor) for _ in range(world)]
    try:
        torch.distributed.all_gather(gathered, tensor, group=group.cpu_group)
    except Exception as exc:
        raise RuntimeError(
            "TP ranks could not agree on replicated-embedding flags "
            "(CPU-group all_gather failed); stopping rather than diverging."
        ) from exc
    return [row.tolist() for row in gathered]


def agree_draft_embed_repl(on: bool, target: bool = False) -> list[tuple[int, int]]:
    """Verify every TP rank agrees on (DRAFT_EMBED_REPL, TARGET_EMBED_REPL).

    The draft and target programs omit the embedding all-reduce only where these
    flags are on, so disagreeing ranks would execute mismatched TP collectives.
    """
    votes = [
        (int(v[0]), int(v[1]))
        for v in _gather_tp_agreement([int(bool(on)), int(bool(target))])
    ]
    if len(set(votes)) != 1:
        raise RuntimeError(
            "VLLM_TPU_DRAFT_EMBED_REPL / VLLM_TPU_TARGET_EMBED_REPL differ across "
            f"TP ranks (per-rank values {votes}); the draft / target programs would "
            "carry different collectives. Set them identically on every worker."
        )
    return votes


def _vocab_parallel_partial(emb: Any, input_ids: torch.Tensor) -> torch.Tensor:
    """This rank's masked embedding lookup before the TP all-reduce."""
    tpu_partial = getattr(emb, "_tpu_partial", None)
    if tpu_partial is not None:
        return tpu_partial(input_ids)
    masked_input, input_mask = get_masked_input_and_mask(
        input_ids,
        getattr(emb, "org_vocab_start_index", emb.shard_indices.org_vocab_start_index),
        getattr(emb, "org_vocab_end_index", emb.shard_indices.org_vocab_end_index),
        getattr(emb, "num_org_vocab_padding", emb.shard_indices.num_org_vocab_padding),
        getattr(
            emb, "added_vocab_start_index", emb.shard_indices.added_vocab_start_index
        ),
        getattr(emb, "added_vocab_end_index", emb.shard_indices.added_vocab_end_index),
    )
    output_parallel = emb.quant_method.embedding(emb, masked_input.long())
    return output_parallel.masked_fill(input_mask.unsqueeze(-1), 0)


_CACHED_TP_AR_DECODE: Any = None


def _load_tp_ar_decode() -> Any | None:
    """Return the experimental or shared TP8 H8 decode all-reduce module if present."""
    global _CACHED_TP_AR_DECODE
    if _CACHED_TP_AR_DECODE is not None:
        return _CACHED_TP_AR_DECODE
    for mod_name in (
        f"{__package__}.ops.tp_ar_decode",
        "vllm_torchtpu.layers.adapter.tp_ar_decode",
    ):
        try:
            _CACHED_TP_AR_DECODE = importlib.import_module(mod_name)
            return _CACHED_TP_AR_DECODE
        except ImportError:
            continue
    return None


class HiddenMajorLMHeadMethod(UnquantizedEmbeddingMethod):
    """LM head whose weight is stored ``[hidden, vocab_shard]`` row-major.

    Replaces the ``(m, k) @ (n, k)^T`` projection with ``(m, k) @ (k, n)`` so
    XLA streams the draft LM head weight from HBM without transposing.
    """

    def __init__(self) -> None:
        super().__init__()
        self._top1_op = _get_bf16_linear_top1_op()

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is None:
            return torch.matmul(x, layer.weight)
        out_shape = (*x.shape[:-1], layer.weight.shape[-1])
        return torch.addmm(bias, x.reshape(-1, x.shape[-1]), layer.weight).reshape(
            out_shape
        )

    def top1(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        valid_cols: int,
        vocab_start: int,
    ) -> torch.Tensor:
        return _call_bf16_linear_top1(
            self._top1_op,
            x,
            cast(torch.Tensor, layer.weight),
            valid_cols,
            vocab_start,
        )

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("a [hidden, vocab] LM head is not an embedding table")


class FP8HiddenMajorLMHeadMethod(UnquantizedEmbeddingMethod):
    """W8A8 FP8 draft LM head stored ``[hidden, vocab_shard]`` row-major.

    Uses ``w8a16_max_rows=0`` so small/medium MTP draft token buckets
    (``m = 1..256``) run native ``f8E4M3FN x f8E4M3FN`` MXU contractions
    without per-step BF16 weight widening.
    """

    def __init__(self, w8a16_max_rows: int | None = None) -> None:
        super().__init__()
        if w8a16_max_rows is None:
            w8a16_max_rows = -1 if envs.VLLM_TPU_MTP_PURE_W8A8_DECODE else 0
        self.w8a16_max_rows = w8a16_max_rows
        self._op = _get_fp8_linear_op()
        self._top1_op = _get_fp8_linear_top1_op()

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = _call_fp8_linear(
            self._op,
            x,
            cast(torch.Tensor, layer.weight),
            cast(torch.Tensor, layer.weight_scale),
            self.w8a16_max_rows,
        )
        if bias is not None:
            out = out + bias
        return out

    def top1(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        valid_cols: int,
        vocab_start: int,
    ) -> torch.Tensor:
        return _call_fp8_linear_top1(
            self._top1_op,
            x,
            cast(torch.Tensor, layer.weight),
            cast(torch.Tensor, layer.weight_scale),
            valid_cols,
            vocab_start,
            self.w8a16_max_rows,
        )

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("a [hidden, vocab] FP8 LM head is not an embedding table")


def _combine_top_token_candidates(gathered: torch.Tensor) -> torch.Tensor:
    """Winning global token id ``[rows] int64`` from ``[rows, 2 * tp] float32``.

    Uses ``int32`` tie-breaking (lowest rank / global id wins, matching
    ``torch.argmax``) so no ``int64`` ``X64Split`` reduction ops are emitted.
    """
    vals = gathered[..., 0::2]
    ids = gathered[..., 1::2]
    is_max = vals == vals.amax(dim=-1, keepdim=True)
    first = is_max & (is_max.cumsum(dim=-1, dtype=torch.int32) == 1)
    best_id = torch.where(first, ids, 0.0).sum(dim=-1).to(torch.int32)
    return best_id.to(torch.int64)


class _DraftTopTokensLogitsProcessor(_VllmLogitsProcessor):
    """``LogitsProcessor`` with VMEM-fused local top-1 for the MTP draft head."""

    def _fused_top1_eligible(
        self, lm_head: Any, embedding_bias: torch.Tensor | None
    ) -> bool:
        if not envs.VLLM_TPU_LMH_FUSED_TOP_TOKENS:
            return False
        if embedding_bias is not None or getattr(lm_head, "bias", None) is not None:
            return False
        if getattr(self, "logits_as_input", False):
            return False
        if getattr(self, "soft_cap", None) is not None:
            return False
        if float(getattr(self, "scale", 1.0)) != 1.0:
            return False
        if int(getattr(self, "org_vocab_size", 0)) > (1 << 24):
            return False
        if getattr(lm_head, "num_embeddings_padded", None) != getattr(
            lm_head, "org_vocab_size_padded", None
        ):
            return False
        qm = getattr(lm_head, "quant_method", None)
        return qm is not None and hasattr(qm, "top1")

    def get_top_tokens(
        self,
        lm_head: Any,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self._fused_top1_eligible(lm_head, embedding_bias):
            return super().get_top_tokens(lm_head, hidden_states, embedding_bias)
        shard_cols = int(lm_head.weight.shape[1])
        shard_indices = getattr(lm_head, "shard_indices", None)
        if shard_indices is not None:
            vocab_start = int(shard_indices.org_vocab_start_index)
            num_pad = int(getattr(shard_indices, "num_org_vocab_padding", 0))
            valid_cols = max(
                0,
                min(shard_cols - num_pad, int(self.org_vocab_size) - vocab_start),
            )
        else:
            tp_rank = int(getattr(lm_head, "tp_rank", 0))
            vocab_start = tp_rank * shard_cols
            valid_cols = max(
                0, min(shard_cols, int(self.org_vocab_size) - vocab_start)
            )
        pair = lm_head.quant_method.top1(
            lm_head, hidden_states, valid_cols, vocab_start
        )
        if int(getattr(lm_head, "tp_size", 1)) <= 1 or not getattr(
            self, "use_all_gather", True
        ):
            return pair[:, 1].to(torch.int32).to(torch.int64)
        gathered = lp_module.tensor_model_parallel_all_gather(pair, dim=-1)
        return _combine_top_token_candidates(gathered)


def hidden_major_refusal(head: Any, processor: Any, embed: Any) -> str | None:
    """Return why ``head`` cannot be stored ``[hidden, vocab_shard]``, or None."""
    if not isinstance(head, ParallelLMHead):
        return f"the head is a {type(head).__name__}, not a ParallelLMHead"
    if type(head.quant_method) is not UnquantizedEmbeddingMethod:
        return (
            f"the head's quant method is {type(head.quant_method).__name__}, "
            "not UnquantizedEmbeddingMethod"
        )
    if head.weight.ndim != 2:
        return f"the head's weight is {head.weight.ndim}-D"
    if embed is not None and getattr(embed, "weight", None) is head.weight:
        return "the head is tied to the input embedding"
    if processor is None:
        return "no logits_processor next to the head"
    if processor.head_dtype not in (None, head.weight.dtype):
        return (
            f"the logits processor projects in {processor.head_dtype}, the head is "
            f"{head.weight.dtype}"
        )
    return None


def _hidden_major_weight(head: torch.nn.Module) -> torch.nn.Parameter:
    """Return ``head``'s weight transposed to ``[hidden, vocab_shard]`` row-major."""
    transposed = head.weight.data.t().contiguous()
    if transposed.device.type == "tpu":
        from vllm_torchtpu.runner import utils as runner_utils

        transposed = runner_utils._to_row_major(transposed)
    return torch.nn.Parameter(transposed, requires_grad=False)


def hidden_major_head_copy(head: ParallelLMHead) -> ParallelLMHead:
    """Shallow-copy ``head`` with a ``[hidden, vocab_shard]`` hidden-major weight.

    The original ``head`` module, its weight, and its quant method are left
    untouched so a shared target verify head is unaffected.
    """
    new = copy.copy(head)
    new._parameters = head._parameters.copy()
    new._buffers = head._buffers.copy()
    new._modules = head._modules.copy()
    new.weight = _hidden_major_weight(head)
    new.quant_method = HiddenMajorLMHeadMethod()
    return new


def _head_census(head: Any) -> str:
    w = head.weight
    return (
        f"{tuple(w.shape)} {str(w.dtype).replace('torch.', '')} "
        f"{w.numel() * w.element_size()} B"
    )


def arm_draft_lm_head_hidden_major(
    target_model: torch.nn.Module | None,
    draft_model: torch.nn.Module,
) -> dict[str, str]:
    """``VLLM_TPU_LMH_HIDDEN_MAJOR_DRAFT``: store the draft LM head hidden-major.

    When the draft shares the target's LM head module, the draft receives its
    own ``[hidden, vocab_shard]`` copy and the target head stays untouched; an
    unshared draft head is relayouted in place. Idempotent once armed.
    """
    draft_head: Any = getattr(draft_model, "lm_head", None)
    if isinstance(
        getattr(draft_head, "quant_method", None),
        (HiddenMajorLMHeadMethod, FP8HiddenMajorLMHeadMethod),
    ):
        return {"draft": "already hidden-major " + _head_census(draft_head)}
    target_lm = (
        target_model.get_language_model()
        if target_model is not None and hasattr(target_model, "get_language_model")
        else target_model
    )
    target_head = getattr(target_lm, "lm_head", None) if target_lm is not None else None
    shared = draft_head is not None and draft_head is target_head
    why = hidden_major_refusal(
        draft_head,
        getattr(draft_model, "logits_processor", None),
        getattr(getattr(draft_model, "model", None), "embed_tokens", None),
    )
    if why is not None:
        raise ValueError(
            f"VLLM_TPU_LMH_HIDDEN_MAJOR_DRAFT=1: draft {why}; unset it for this model."
        )
    if not isinstance(draft_head, ParallelLMHead):
        raise ValueError(
            "VLLM_TPU_LMH_HIDDEN_MAJOR_DRAFT=1: draft has no ParallelLMHead; "
            "unset it for this model."
        )
    if shared:
        draft_model.lm_head = hidden_major_head_copy(draft_head)
        desc = "own hidden-major copy " + _head_census(draft_model.lm_head)
    else:
        head = cast(Any, draft_head)
        head.weight = _hidden_major_weight(head)
        head.quant_method = HiddenMajorLMHeadMethod()
        desc = "hidden-major in place " + _head_census(head)
    if draft_model.lm_head.weight.device.type == "tpu":
        from vllm_torchtpu.runner import utils as runner_utils

        runner_utils._install_entry_layout_pin()
    census = {"draft": desc}
    if target_head is not None and hasattr(target_head, "weight"):
        census["verify"] = "kept [vocab, hidden] " + _head_census(target_head)
    logger.info(
        "MTP draft LM head armed hidden-major: draft=%s verify=%s",
        census["draft"],
        census.get("verify", "off"),
    )
    return census


def fp8_head_refusal(head: Any, processor: Any, embed: Any) -> str | None:
    """Return why ``head`` cannot be armed as an FP8 hidden-major draft head."""
    if not isinstance(head, ParallelLMHead):
        return f"the head is a {type(head).__name__}, not a ParallelLMHead"
    if type(head.quant_method) not in (
        UnquantizedEmbeddingMethod,
        HiddenMajorLMHeadMethod,
    ):
        return (
            f"the head's quant method is {type(head.quant_method).__name__}, "
            "not UnquantizedEmbeddingMethod / HiddenMajorLMHeadMethod"
        )
    if head.weight.ndim != 2:
        return f"the head's weight is {head.weight.ndim}-D"
    if head.weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return f"the head's weight dtype is {head.weight.dtype}, expected float"
    if embed is not None and getattr(embed, "weight", None) is head.weight:
        return "the head is tied to the input embedding"
    if processor is None:
        return "no logits_processor next to the head"
    if processor.head_dtype not in (None, head.weight.dtype):
        return (
            f"the logits processor projects in {processor.head_dtype}, the head is "
            f"{head.weight.dtype}"
        )
    return None


def _fp8_hidden_major_weights(
    head: torch.nn.Module,
) -> tuple[torch.nn.Parameter, torch.nn.Parameter]:
    """Quantize ``head.weight`` to ``([hidden, shard] fp8, [shard] f32)``."""
    src = (
        head.weight.data.t()
        if isinstance(getattr(head, "quant_method", None), HiddenMajorLMHeadMethod)
        else head.weight.data
    )
    w_q, w_scale = quantize_weight_per_channel(src, transpose=True)
    p_q = torch.nn.Parameter(fresh_buffer(w_q), requires_grad=False)
    p_s = torch.nn.Parameter(fresh_buffer(w_scale), requires_grad=False)
    if p_q.device.type == "tpu":
        synchronize_tensors([p_q, p_s])
    return p_q, p_s


def fp8_hidden_major_head_copy(
    head: ParallelLMHead,
    w8a16_max_rows: int | None = None,
    *,
    prequant: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> ParallelLMHead:
    """Shallow-copy ``head`` with a W8A8 FP8 ``[hidden, vocab_shard]`` weight.

    Leaves the shared target verify head untouched in ``[vocab_shard, hidden]``
    ``bfloat16``.
    """
    new = copy.copy(head)
    new._parameters = head._parameters.copy()
    new._buffers = head._buffers.copy()
    new._modules = head._modules.copy()
    if prequant is not None:
        w_q = torch.nn.Parameter(prequant[0], requires_grad=False)
        w_scale = torch.nn.Parameter(prequant[1], requires_grad=False)
    else:
        w_q, w_scale = _fp8_hidden_major_weights(head)
    new.weight = w_q
    new.weight_scale = w_scale
    new.quant_method = FP8HiddenMajorLMHeadMethod(w8a16_max_rows=w8a16_max_rows)
    return new


def _reusable_attached_fp8_head(
    draft_model: torch.nn.Module, draft_head: ParallelLMHead
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return pre-attached ``(draft_head_fp8, draft_head_scale)`` if reusable."""
    if not envs.VLLM_TPU_MTP_PURE_W8A8_DECODE:
        return None
    fp8_buf = getattr(draft_model, "draft_head_fp8", None)
    scale_buf = getattr(draft_model, "draft_head_scale", None)
    if not isinstance(fp8_buf, torch.Tensor) or not isinstance(scale_buf, torch.Tensor):
        return None
    if fp8_buf.dtype != torch.float8_e4m3fn or scale_buf.dtype != torch.float32:
        return None
    if (
        fp8_buf.device != draft_head.weight.device
        or scale_buf.device != draft_head.weight.device
    ):
        return None
    w_shape = tuple(draft_head.weight.shape)
    expected = (
        w_shape
        if isinstance(
            getattr(draft_head, "quant_method", None), HiddenMajorLMHeadMethod
        )
        else (w_shape[1], w_shape[0])
    )
    if tuple(fp8_buf.shape) != expected or tuple(scale_buf.shape) != (expected[1],):
        return None
    return fp8_buf, scale_buf


def arm_draft_lm_head_fp8(
    target_model: torch.nn.Module | None,
    draft_model: torch.nn.Module,
) -> dict[str, str]:
    """``VLLM_TPU_LMH_FP8_DRAFT``: arm a W8A8 FP8 ``[hidden, vocab_shard]`` draft head.

    Halves draft LM-head HBM bytes (``79.46 MB`` -> ``39.73 MB`` per TP=8 rank)
    and runs all MTP draft token buckets (``m = 1..256``) on native FP8 x FP8
    MXU (``w8a16_max_rows=0``, or ``-1`` single-pass pure W8A8 when
    ``VLLM_TPU_MTP_PURE_W8A8_DECODE=1``), while keeping the target verify
    ``lm_head`` untouched in ``[vocab_shard, hidden] bfloat16``. Idempotent once
    armed.
    """
    draft_head: Any = getattr(draft_model, "lm_head", None)
    if isinstance(
        getattr(draft_head, "quant_method", None), FP8HiddenMajorLMHeadMethod
    ):
        if envs.VLLM_TPU_MTP_PURE_W8A8_DECODE:
            draft_head.quant_method.w8a16_max_rows = -1
        return {"draft": "already fp8 hidden-major " + _head_census(draft_head)}
    target_lm = (
        target_model.get_language_model()
        if target_model is not None and hasattr(target_model, "get_language_model")
        else target_model
    )
    target_head = getattr(target_lm, "lm_head", None) if target_lm is not None else None
    shared = draft_head is not None and draft_head is target_head
    why = fp8_head_refusal(
        draft_head,
        getattr(draft_model, "logits_processor", None),
        getattr(getattr(draft_model, "model", None), "embed_tokens", None),
    )
    if why is not None:
        raise ValueError(
            f"VLLM_TPU_LMH_FP8_DRAFT=1: draft {why}; unset it for this model."
        )
    if not isinstance(draft_head, ParallelLMHead):
        raise ValueError(
            "VLLM_TPU_LMH_FP8_DRAFT=1: draft has no ParallelLMHead; "
            "unset it for this model."
        )
    max_rows = -1 if envs.VLLM_TPU_MTP_PURE_W8A8_DECODE else 0
    prequant = _reusable_attached_fp8_head(draft_model, draft_head)
    if shared:
        draft_model.lm_head = fp8_hidden_major_head_copy(
            draft_head, w8a16_max_rows=max_rows, prequant=prequant
        )
        desc = "own fp8 hidden-major copy " + _head_census(draft_model.lm_head)
    else:
        head = cast(Any, draft_head)
        if prequant is not None:
            w_q = torch.nn.Parameter(prequant[0], requires_grad=False)
            w_scale = torch.nn.Parameter(prequant[1], requires_grad=False)
        else:
            w_q, w_scale = _fp8_hidden_major_weights(head)
        head.weight = w_q
        head.weight_scale = w_scale
        head.quant_method = FP8HiddenMajorLMHeadMethod(w8a16_max_rows=max_rows)
        desc = "fp8 hidden-major in place " + _head_census(head)
    census = {"draft": desc}
    if target_head is not None and hasattr(target_head, "weight"):
        census["verify"] = "kept [vocab, hidden] " + _head_census(target_head)
    logger.info(
        "MTP draft LM head armed W8A8 FP8 hidden-major: draft=%s verify=%s",
        census["draft"],
        census.get("verify", "off"),
    )
    return census


def _single_pass_fp8_weights(
    proj: Any,
) -> tuple[torch.Tensor, torch.Tensor, int] | None:
    """Return ``(w_q_kn, w_scale, w8a16_max_rows)`` if ``proj`` runs single-pass FP8."""
    qm = getattr(proj, "quant_method", None)
    if not isinstance(qm, Qwen4ExpFp8LinearMethod):
        return None
    if qm.prefill_high_prec and qm._dual_op is not None:
        return None
    if getattr(proj, "bias", None) is not None:
        return None
    w_q = getattr(proj, "weight", None)
    w_scale = getattr(proj, "weight_scale", None)
    if not isinstance(w_q, torch.Tensor) or not isinstance(w_scale, torch.Tensor):
        return None
    if w_q.dtype != torch.float8_e4m3fn or w_scale.dtype != torch.float32:
        return None
    if getattr(proj, KEEP_VLLM_LAYOUT_ATTR, False):
        w_q = w_q.transpose(0, 1)
    return w_q, w_scale, int(qm.w8a16_max_rows)


def _enable_mtp_projection_fp8(proj: Any, *, pure_w8a8: bool) -> bool:
    """Configure an MTP projection for native W8A8 FP8 execution.

    When ``pure_w8a8`` is True (``VLLM_TPU_MTP_PURE_W8A8_DECODE=1``), also
    upgrades projections pre-wrapped with ``Qwen4ExpFp8LinearMethod`` (e.g. by
    ``VLLM_TPU_QSA_LOAD_FP8=1`` at ``w8a16_max_rows=64``) to pure single-pass
    ``W8A8`` (``w8a16_max_rows=-1``, ``prefill_high_prec=False``) so MTP draft
    steps avoid W8A16 BF16 weight widening and 2x residual HBM buffers.
    """
    if proj is None:
        return False
    max_rows = -1 if pure_w8a8 else 0
    qm = getattr(proj, "quant_method", None)
    if isinstance(qm, UnquantizedLinearMethod):
        ok = enable_fp8_projection(proj, w8a16_max_rows=max_rows)
        qm = getattr(proj, "quant_method", None)
        if ok and pure_w8a8 and isinstance(qm, Qwen4ExpFp8LinearMethod):
            qm.prefill_high_prec = False
            qm._dual_op = None
        return ok
    if pure_w8a8 and isinstance(qm, Qwen4ExpFp8LinearMethod):
        qm.w8a16_max_rows = -1
        qm.prefill_high_prec = False
        qm._dual_op = None
        return True
    return False


def mtp_checkpoint_name(name):
    """Draft parameter name for a checkpoint tensor; None for target tensors.

    The draft shares the target's embedding and LM head, so only ``mtp.*``
    tensors belong to it. Checkpoint layer ``i`` is ModuleList entry ``i``.
    """
    if not name.startswith("mtp."):
        return None
    return "model." + name.removeprefix("mtp.")


def draft_additional_config(additional_config):
    """The target's additional_config without the HC prefill tile options.

    The tiled HC kernels are chosen by `tokens >= tile and tokens % tile == 0`
    while tracing. The backbone is re-traced per token-bucket group, but the
    draft is traced once and its graph serves every bucket, so a draft traced
    at fewer than `tile` tokens cannot serve a larger bucket
    (ShapeSpecializationError) and vice versa. The draft's HC therefore keeps
    the untiled path at every token count.
    """
    qwen = {
        k: v
        for k, v in additional_config.get("qwen4_exp", {}).items()
        if not k.startswith("hc_prefill_")
    }
    return {**additional_config, "qwen4_exp": qwen}


class Qwen4ExpMultiTokenPredictor(nn.Module):
    fc_embedding: ReplicatedLinear
    fc_hidden: ReplicatedLinear

    def __init__(self, cfg, prefixes):
        super().__init__()
        t = cfg.model_config.hf_text_config
        self.hidden_size = t.hidden_size
        self.hc_count = t.hc_count
        self.embed_tokens = VocabParallelEmbedding(t.vocab_size, t.hidden_size)
        # Read once at build time (static per traced draft graph).
        self.embed_h8 = bool(
            envs.VLLM_TPU_DRAFT_EMBED_H8 or envs.VLLM_TPU_MTP_FAST_STEP
        )
        if self.embed_h8:
            _load_tp_ar_decode()
        self.embed_repl = bool(envs.VLLM_TPU_DRAFT_EMBED_REPL)
        self.embed_repl_tgt = bool(envs.VLLM_TPU_TARGET_EMBED_REPL)
        self.pre_fc_norm_embedding = GemmaRMSNorm(t.hidden_size, eps=t.rms_norm_eps)
        self.pre_fc_norm_hidden = GemmaRMSNorm(
            t.hidden_size * t.hc_count, eps=t.rms_norm_eps
        )
        # BF16 in the checkpoint (modules_to_not_convert); replicated so the
        # [T*hc, H] projection needs no collective.
        for name in ("fc_embedding", "fc_hidden"):
            setattr(
                self,
                name,
                ReplicatedLinear(
                    t.hidden_size,
                    t.hidden_size,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=None,
                    prefix=f"mtp.{name}",
                    return_bias=False,
                ),
            )
        self.layers = nn.ModuleList(
            Qwen4ExpDecoderLayer(
                cfg,
                t.num_hidden_layers + i,
                prefix,
                layer_type="full_attention",
            )
            for i, prefix in enumerate(prefixes)
        )
        tiles = cfg.additional_config.get("qwen4_exp", {})
        hc_full_tile = tiles.get("hc_prefill_full_tile", 0)
        self.hyper_connection_mixer = GatedResidual(
            hc_config(t),
            use_combine=False,
            prefill_up_tile=int(tiles.get("hc_prefill_up_tile", 0)),
            prefill_norm_tile=int(tiles.get("hc_prefill_norm_tile", 0)),
            prefill_full_tile=hc_full_tile if isinstance(hc_full_tile, int) else 0,
        )
        # The draft is traced once for every token bucket (see
        # draft_additional_config): its attention must not choose its
        # structure by the token count either, and its HCs keep the unfused
        # decode/prefill mix (auto prefill and decode fusion pick by token count).
        for layer in self.layers:
            cast(Any, layer.self_attn).single_graph = True
        if envs.VLLM_TPU_MTP_LOAD_FP8 or envs.VLLM_TPU_MTP_PURE_W8A8_DECODE:
            pure_w8a8 = bool(envs.VLLM_TPU_MTP_PURE_W8A8_DECODE)
            for proj in (self.fc_embedding, self.fc_hidden):
                _enable_mtp_projection_fp8(proj, pure_w8a8=pure_w8a8)
            if not mk_envs.VLLM_TPU_MK_DRAFT:
                mk_spec = str(mk_envs.VLLM_TPU_MEGAKERNEL or "")
                allow_o_proj = "mtptail=1" not in mk_spec
                for layer in self.layers:
                    attn = cast(Any, layer.self_attn)
                    attn_projs = [
                        getattr(attn, "q_proj", None),
                        getattr(attn, "k_proj", None),
                        getattr(attn, "v_proj", None),
                        getattr(getattr(attn, "indexer", None), "index_qk_proj", None),
                    ]
                    if allow_o_proj and not getattr(attn, "_proj_merge", False):
                        attn_projs.append(getattr(attn, "o_proj", None))
                    for proj in attn_projs:
                        _enable_mtp_projection_fp8(proj, pure_w8a8=pure_w8a8)
        for module in self.modules():
            if isinstance(module, GatedResidual):
                module.disable_decode_fused()
                if not legacy_prefill_policy():
                    module.disable_prefill_fused()
        # Set by the Qwen3.8 megakernel driver before the first trace: the
        # layer's o_proj, both HCs and the MoE as one tail-kernel call.
        self.mk_tail: nn.Module | None = None
        # VLLM_TPU_MK_DRAFT: the whole draft step as one kernel call
        # (megakernel_runtime.qwen38_draft.MkDraft), attached by the MK driver.
        self.mk_draft: nn.Module | None = None
        # Trace-time switch for DRAFT_ASM_ONE / DRAFT_ASM_CAP: keep ragged
        # metadata in int32 instead of casting to int64 (avoids X64Split pairs).
        self.meta_i32 = False
        self._mtp_fc_fuse_fp8_op: Any = (
            _get_mtp_fc_fuse_fp8_op() if envs.VLLM_TPU_MTP_FUSED_INPUT_FP8 else None
        )

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token embedding lookup for the draft.

        - ``VLLM_TPU_DRAFT_EMBED_REPL`` (takes precedence when TP > 1): looks
          up the replicated table bound at load (``embed_full``), eliminating
          the per-pass embedding all-reduce.
        - ``VLLM_TPU_DRAFT_EMBED_H8`` (when TP > 1): reduces this rank's
          masked partial through the armed H8 decode all-reduce kernel when
          eligible, falling back to the standard TP all-reduce otherwise.
        """
        emb = self.embed_tokens
        if getattr(self, "embed_repl", False) and int(getattr(emb, "tp_size", 1)) > 1:
            table = getattr(self, "embed_full", None)
            if table is None:
                raise RuntimeError(
                    "VLLM_TPU_DRAFT_EMBED_REPL is set but the draft's replicated "
                    "embedding was never bound (Qwen4ExpMTP.bind_replicated_embedding "
                    "at load); refusing to trace mismatched TP collectives."
                )
            return replicated_lookup(table, input_ids)
        if not getattr(self, "embed_h8", False) or int(getattr(emb, "tp_size", 1)) <= 1:
            return emb(input_ids)
        if (
            getattr(emb, "reduce_results", True) is not True
            or getattr(emb, "parallel_group", None) is not None
            or getattr(emb, "use_fused_embedding", False)
        ):
            return emb(input_ids)
        tp_ar_decode = _load_tp_ar_decode()
        if tp_ar_decode is None or getattr(tp_ar_decode, "_ARMED", None) is None:
            return emb(input_ids)
        partial = _vocab_parallel_partial(emb, input_ids)
        if tp_ar_decode.use_kernel(partial):
            return tp_ar_decode.kernel_all_reduce(partial)
        return tensor_model_parallel_all_reduce(partial)

    def fuse_inputs(self, input_ids, hidden_states, inputs_embeds=None):
        """[T, hc*H] decoder input from the token and the previous hidden."""
        tokens = hidden_states.shape[0]
        embeds = self.embed(input_ids) if inputs_embeds is None else inputs_embeds
        if envs.VLLM_TPU_MTP_FUSED_INPUT_FP8:
            emb_fp8 = _single_pass_fp8_weights(self.fc_embedding)
            hid_fp8 = _single_pass_fp8_weights(self.fc_hidden)
            if emb_fp8 is not None and hid_fp8 is not None:
                norm_embeds = self.pre_fc_norm_embedding(embeds)
                norm_hidden = self.pre_fc_norm_hidden(hidden_states)
                if norm_embeds.ndim == 2 and norm_hidden.ndim == 2:
                    op = self._mtp_fc_fuse_fp8_op
                    if op is None:
                        op = _get_mtp_fc_fuse_fp8_op()
                        self._mtp_fc_fuse_fp8_op = op
                    return _call_mtp_fc_fuse_fp8(
                        op,
                        norm_embeds,
                        norm_hidden,
                        emb_fp8[0],
                        emb_fp8[1],
                        hid_fp8[0],
                        hid_fp8[1],
                        emb_fp8[2],
                        hid_fp8[2],
                    )
        embeds = self.fc_embedding(self.pre_fc_norm_embedding(embeds))
        hidden = self.pre_fc_norm_hidden(hidden_states)
        hidden = self.fc_hidden(hidden.reshape(tokens * self.hc_count, -1))
        hidden = hidden.reshape(tokens, self.hc_count, self.hidden_size)
        return (hidden + embeds.unsqueeze(1)).reshape(tokens, -1)

    def _step_inputs(
        self,
        input_ids,
        positions,
        hidden_states,
        inputs_embeds,
        step,
        query_start_loc: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
    ):
        """`(fused input, layer, starts, seq_lens, context, block tables)` of a step."""
        hidden = self.fuse_inputs(input_ids, hidden_states, inputs_embeds)
        layer = cast(Qwen4ExpDecoderLayer, self.layers[step % len(self.layers)])
        metadata = cast(
            dict[str, AttentionMetadata], get_forward_context().attn_metadata
        )[layer.self_attn.prefix]
        starts = cast(
            torch.Tensor,
            metadata.query_start_loc if query_start_loc is None else query_start_loc,
        )
        seq_lens_t = cast(
            torch.Tensor, metadata.seq_lens if seq_lens is None else seq_lens
        )
        # The same ragged geometry the target adapter derives: context is the
        # length before this chunk. Loop steps advance seq_lens in place.
        idx_dtype = torch.int32 if self.meta_i32 else torch.int64
        context = (seq_lens_t - (starts[1:] - starts[:-1])).to(idx_dtype)
        tables = cast(torch.Tensor, metadata.block_tables)
        return hidden, layer, starts, seq_lens_t, context, tables

    @staticmethod
    def _tail_attention(
        hidden,
        positions,
        layer,
        starts,
        seq_lens,
        context,
        tables,
        rows=None,
        loop_step=False,
        idx_dtype: torch.dtype = torch.int64,
    ):
        """Stock attention (caches written for every token) before the tail kernel:
        `(hidden at the attended rows, attention)`. `loop_step` (a fused-loop step,
        VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY): main K/V only."""
        block, _ = layer.attn_hyper_connection.mix(hidden)
        qsa_md = QSAMetadata(
            starts,
            context,
            torch.zeros_like(seq_lens, dtype=torch.int32),
            tables,
            tables,
        )
        pos = positions.to(idx_dtype)
        if rows is not None:
            rows = rows.to(idx_dtype)
            attention = layer.self_attn.attend_with_indices(
                block, pos, qsa_md, rows=rows
            )[0]
            return hidden[rows.clamp_min(0)], attention
        main_kv_only = loop_step and envs.VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY
        return hidden, layer.self_attn.attend(
            block, pos, qsa_md, main_kv_only=main_kv_only
        )

    def forward_greedy(self, input_ids, positions, hidden_states, step):
        """`(next hidden carry, greedy tokens int32)` of a fused-loop step through the
        tail kernel that also runs the final mixer, lm_head and greedy pick
        (`VLLM_TPU_MEGAKERNEL=...,mtpgreedy=1`): `forward` followed by the draft's
        `compute_logits(...).argmax(-1)`, in one kernel call after attention."""
        tail = self.mk_tail
        assert tail is not None and tail.greedy_kind is not None
        hidden, layer, starts, seq_lens, context, tables = self._step_inputs(
            input_ids, positions, hidden_states, None, step
        )
        idx_dtype = torch.int32 if self.meta_i32 else torch.int64
        hidden, attention = self._tail_attention(
            hidden,
            positions,
            layer,
            starts,
            seq_lens,
            context,
            tables,
            loop_step=step > 0,
            idx_dtype=idx_dtype,
        )
        return tail.greedy(hidden, attention)

    def forward(
        self,
        input_ids,
        positions,
        hidden_states,
        inputs_embeds,
        step,
        rows=None,
        query_start_loc: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
    ):
        hidden, layer, starts, seq_lens_t, context, tables = self._step_inputs(
            input_ids,
            positions,
            hidden_states,
            inputs_embeds,
            step,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
        )
        seq_lens = seq_lens_t
        idx_dtype = torch.int32 if self.meta_i32 else torch.int64
        tail = self.mk_tail
        # No branch on the token count: vLLM rejects a traced graph that does
        # (ShapeSpecializationError). The tail op resolves concrete rows itself;
        # the driver attaches it only when step 0 uses draft rows, so the
        # all-token path below is the fused loop's (<= request capacity rows).
        if tail is not None:
            hidden, attention = self._tail_attention(
                hidden,
                positions,
                layer,
                starts,
                seq_lens,
                context,
                tables,
                rows,
                loop_step=step > 0,
                idx_dtype=idx_dtype,
            )
            hidden = tail(hidden, attention)
            return self.hyper_connection_mixer.mix(hidden)[0], hidden
        if rows is not None:
            hidden = layer.forward_rows(
                hidden,
                positions.to(idx_dtype),
                rows.to(idx_dtype),
                starts,
                torch.zeros_like(seq_lens, dtype=torch.int32),
                context,
                tables,
                tables,
            )
            return self.hyper_connection_mixer.mix(hidden)[0], hidden
        hidden = layer(
            hidden,
            positions.to(idx_dtype),
            input_ids.to(idx_dtype),
            starts,
            None,
            # Pooled QSA reads its ring slot and page tables from the
            # per-group forward-context metadata; these are placeholders.
            torch.zeros_like(seq_lens, dtype=torch.int32),
            context,
            torch.arange(hidden.shape[0], device=hidden.device, dtype=idx_dtype)
            < starts[-1],
            tables,
            tables,
        )
        return self.hyper_connection_mixer.mix(hidden)[0], hidden


# Only the token dimension is dynamic. `draft_rows` (draft step 0's per-request
# rows) must stay static: vLLM compiles one trace per token bucket by setting
# every symbol of the trace to the bucket size (create_concrete_args), so a
# dynamic draft_rows dim was compiled at the bucket size (s64[256] at bucket
# 256) and failed against the request-sized rows a step passes. The proposer
# always passes it at the chunk's fixed request capacity instead.
QWEN4_EXP_MTP_DYNAMIC_ARG_DIMS: dict[str, Any] = {
    "input_ids": 0,
    "positions": 0,
    "hidden_states": 0,
}


@support_torch_compile(dynamic_arg_dims=QWEN4_EXP_MTP_DYNAMIC_ARG_DIMS)
class Qwen4ExpMTP(nn.Module):
    """Draft returning (LM-head input [T, H], next-step hidden [T, hc*H])."""

    # Draft step 0 consumes the target's second output, the multi-stream
    # hidden state, rather than its LM-head input (see Eagle3Proposer).
    uses_target_aux_hidden_states = True
    # Borrowed from the target, except on a pipeline stage without the target's
    # embedding (draft_needs_own_embedding, set per instance in __init__).
    has_own_embed_tokens = False
    has_own_lm_head = False
    # compute_logits is exactly lm_head + logits_processor (spec_step_idx is
    # unused), so vocabulary-parallel argmax reproduces its argmax.
    plain_compute_logits = True
    # Draft cache specs a prefill-only producer may hold: the QSA main KV and
    # compressed keys (FullAttentionSpec family) and the raw ring.
    prefill_only_kv_spec_types = (FullAttentionSpec, CircularBufferSpec)
    # Draft step 0 may pass `draft_rows` (each request's last token): the
    # draft then writes its QSA caches for every token but evaluates the
    # layer, and returns both outputs, at those rows only.
    supports_draft_rows = True
    # VLLM_TPU_FUSED_DRAFT_ALL_STEPS: forward accepts optional explicit
    # query_start_loc / seq_lens for loop steps inside the all-steps program.
    supports_explicit_step_metadata = True
    # Identical to the target's: vLLM writes this onto the shared quant config.
    packed_modules_mapping = Qwen4ExpForCausalLM.packed_modules_mapping
    # A pipeline producer runs this draft (prefill-only, K = 1) whole on its
    # last stage. vLLM's config check requires every model under a pipeline to
    # satisfy SupportsPP.
    supports_pp: ClassVar[Literal[True]] = True
    kv_producer = False

    def make_empty_intermediate_tensors(self, batch_size, dtype, device):
        raise NotImplementedError(
            "the Qwen4Exp MTP draft runs whole on the last pipeline stage; it has "
            "no intermediate tensors"
        )

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        prefixes = mtp_layer_prefixes(vllm_config)
        if len(prefixes) != 1:
            raise ValueError("Qwen4Exp TPU MTP requires exactly one MTP layer")
        t = vllm_config.model_config.hf_text_config
        cfg = copy.copy(vllm_config)
        cfg.quant_config = draft_quant_config(
            vllm_config.quant_config, t.num_hidden_layers
        )
        cfg.additional_config = draft_additional_config(vllm_config.additional_config)
        self.config = t
        self.has_own_embed_tokens = draft_needs_own_embedding(vllm_config)
        self.kv_producer = draft_kv_producer(vllm_config)
        self.model = Qwen4ExpMultiTokenPredictor(cfg, prefixes)
        self.lm_head = ParallelLMHead(t.vocab_size, t.hidden_size, prefix="lm_head")
        lp = LogitsProcessor(t.vocab_size)
        if type(lp) is _VllmLogitsProcessor:
            lp.__class__ = _DraftTopTokensLogitsProcessor
        self.logits_processor = lp
        # Hidden width of draft step 0's target input and the loop carry.
        self.target_hidden_size = t.hidden_size * t.hc_count

    def embed_input_ids(self, input_ids):
        return self.model.embed(input_ids)

    def forward(
        self,
        input_ids,
        positions,
        hidden_states,
        intermediate_tensors=None,
        inputs_embeds=None,
        spec_step_idx: int = 0,
        draft_rows: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
    ):
        if intermediate_tensors is not None:
            raise NotImplementedError("Qwen4Exp MTP runs whole on one stage")
        return self.model(
            input_ids,
            positions,
            hidden_states,
            inputs_embeds,
            spec_step_idx,
            draft_rows,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
        )

    def bind_replicated_embedding(self) -> bool:
        """``VLLM_TPU_DRAFT_EMBED_REPL`` / ``VLLM_TPU_TARGET_EMBED_REPL``:
        assemble and bind the replicated embedding table once at load.

        Every TP rank agrees on both flags (``agree_draft_embed_repl``). When
        enabled on a vocab-parallel (TP > 1) embedding, the full table is
        assembled via ``gather_sharded_weight`` and registered as
        ``model.embed_full`` (and, with ``VLLM_TPU_TARGET_EMBED_REPL=1``,
        shared onto the borrowed target embedding as ``_q38_repl_table``).
        """
        model = getattr(self, "model", None)
        emb = getattr(model, "embed_tokens", None)
        if emb is None or int(getattr(emb, "tp_size", 1) or 1) <= 1:
            return False
        on = bool(getattr(model, "embed_repl", False))
        tgt = bool(getattr(model, "embed_repl_tgt", False))
        votes = agree_draft_embed_repl(on, tgt)
        if tgt and not on:
            raise ValueError(
                "VLLM_TPU_TARGET_EMBED_REPL=1 needs VLLM_TPU_DRAFT_EMBED_REPL=1 "
                "(it reuses the draft's replicated table); set both or neither."
            )
        if not on:
            return False
        weight = getattr(emb, "weight", None)
        if (
            hasattr(emb, "weight_scale")
            or weight is None
            or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        ):
            raise ValueError(
                "VLLM_TPU_DRAFT_EMBED_REPL needs an unquantized shared embedding; "
                f"this one is {getattr(weight, 'dtype', None)}"
                f"{' with a weight_scale' if hasattr(emb, 'weight_scale') else ''}. "
                "Unset VLLM_TPU_DRAFT_EMBED_REPL."
            )
        from vllm_torchtpu.spec_decode.utils import gather_sharded_weight

        full, org_vocab, dim, _ = gather_sharded_weight(emb)
        if tuple(full.shape) != (int(emb.org_vocab_size), int(emb.embedding_dim)):
            raise ValueError(
                f"VLLM_TPU_DRAFT_EMBED_REPL: assembled table {tuple(full.shape)} != "
                f"({emb.org_vocab_size}, {emb.embedding_dim})"
            )
        if full.device.type == "tpu":
            from vllm_torchtpu.utils import synchronize_tensors

            synchronize_tensors(full)
        if model is None:
            return False
        model.register_buffer("embed_full", full, persistent=False)
        if tgt:
            # Shared tensor, no extra copy: emb is the target's borrowed module.
            emb.register_buffer("_q38_repl_table", full, persistent=False)
            logger.info(
                "VLLM_TPU_TARGET_EMBED_REPL engaged: target embedding uses the "
                "replicated table (no extra HBM, no embedding all-reduce)."
            )
        logger.info(
            "VLLM_TPU_DRAFT_EMBED_REPL engaged: MTP draft embeds from replicated "
            "table [%d, %d] %s (%.3f GiB on this rank; TP ranks agree: %s).",
            org_vocab,
            dim,
            str(full.dtype).removeprefix("torch."),
            full.numel() * full.element_size() / 1024**3,
            votes,
        )
        return True

    def arm_fp8_lm_head(
        self, target_model: nn.Module | None = None
    ) -> dict[str, str]:
        """Arm ``VLLM_TPU_LMH_FP8_DRAFT`` once after LM-head sharing."""
        if not envs.VLLM_TPU_LMH_FP8_DRAFT:
            return {}
        return arm_draft_lm_head_fp8(target_model, self)

    def arm_hidden_major_lm_head(
        self, target_model: nn.Module | None = None
    ) -> dict[str, str]:
        """Arm ``VLLM_TPU_LMH_HIDDEN_MAJOR_DRAFT`` once after LM-head sharing."""
        if envs.VLLM_TPU_LMH_FP8_DRAFT:
            return self.arm_fp8_lm_head(target_model)
        if not envs.VLLM_TPU_LMH_HIDDEN_MAJOR_DRAFT:
            return {}
        return arm_draft_lm_head_hidden_major(target_model, self)

    def bind_shared_selection(self, target_model: nn.Module, max_tokens: int) -> bool:
        """Load-time draft hooks and ``VLLM_TPU_QSA_DRAFT_SHARED_SELECTION``.

        Called once per rank by the proposer after borrowing the target's
        embedding and LM head and before tracing any draft graph:
        1. Replicated-embedding bind and TP-rank agreement
           (``VLLM_TPU_DRAFT_EMBED_REPL`` / ``VLLM_TPU_TARGET_EMBED_REPL``).
        2. Draft W8A8 FP8 / hidden-major LM head relayout
           (``VLLM_TPU_LMH_FP8_DRAFT`` / ``VLLM_TPU_LMH_HIDDEN_MAJOR_DRAFT``).
        3. KV-producer guard for ``VLLM_TPU_QSA_DRAFT_NO_INDEX_STATE``.
        4. Shared target-to-draft QSA selection buffers when enabled.
        """
        self.bind_replicated_embedding()
        self.arm_fp8_lm_head(target_model)
        self.arm_hidden_major_lm_head(target_model)
        if envs.VLLM_TPU_QSA_DRAFT_NO_INDEX_STATE and self.kv_producer:
            raise ValueError(
                "VLLM_TPU_QSA_DRAFT_NO_INDEX_STATE=1 on a KV producer "
                "(kv_role kv_producer / kv_both): the draft's compressed keys, "
                "raw ring and tags would go unwritten and be shipped stale to "
                "the consumer. Set it on the decode (kv_consumer) only."
            )
        if not plan.value("VLLM_TPU_QSA_DRAFT_SHARED_SELECTION"):
            return False
        backbone = getattr(target_model, "model", None)
        layers = [
            layer
            for layer in getattr(backbone, "layers", ())
            if getattr(layer, "layer_type", None) == "full_attention"
        ]
        drafts = [
            cast(Qwen4ExpDecoderLayer, layer).self_attn for layer in self.model.layers
        ]
        # The shared ops are built when the pool is bound, after this load-time
        # call; the forward takes the shared path only once they exist.
        if not layers:
            return False
        target = layers[-1].self_attn
        width = target.max_selected_tokens
        # VLLM_TPU_MTP_DRAFT_DECODE_ROWS: one row past the budget. The draft
        # slices the carried rows by its token count, and a bound at the largest
        # bucket can pin that bucket's trace (compilation/shape_variants.py).
        if envs.VLLM_TPU_MTP_DRAFT_DECODE_ROWS:
            max_tokens += 1
        from vllm_torchtpu.models.qwen4_exp.experimental import hixglue as _hxg

        alloc = _hxg.sink_alloc_width(width)
        sink = torch.full(
            (max_tokens, alloc), -1, dtype=torch.int32, device=target.rope_cache.device
        )
        target.register_buffer("_selection_sink", sink, persistent=False)
        for attention in drafts:
            assert attention.max_selected_tokens == width
            attention.register_buffer("_selection_source", sink, persistent=False)
            attention.register_buffer(
                "_selection_rows", torch.full_like(sink, -1), persistent=False
            )
        if alloc != width:
            _hxg.bind_line(
                "VLLM_TPU_HXG_SINK_LAYOUT",
                _hxg.rank_of(target),
                f"shared-selection sink + {len(drafts)} draft carried-rows buffer(s) "
                f"[{max_tokens}, {alloc}] int32 (logical width {width}, "
                f"{alloc - width} pad columns of -1, never read)",
            )
        return True

    def mk_draft_step(
        self,
        input_ids,
        positions,
        hidden_states,
        rows_per_request: int,
        starts=None,
        seq_lens=None,
    ):
        """VLLM_TPU_MK_DRAFT: `(next hidden carry, greedy tokens int32)` of one draft
        step: `forward(...)` then `compute_logits(...).argmax(-1)` as one kernel call
        (the input fusion stays here). `starts` / `seq_lens`: see `MkDraft.step`."""
        mk = self.model.mk_draft
        assert mk is not None
        hidden = self.model.fuse_inputs(input_ids, hidden_states, None)
        metadata = get_forward_context().attn_metadata
        return mk.step(
            hidden,
            positions,
            rows_per_request,
            metadata,
            starts=starts,
            seq_lens=seq_lens,
        )

    def mk_tail_greedy_step(self, input_ids, positions, hidden_states, step: int):
        """`(next hidden carry, greedy tokens int32)` of one fused-loop step with the
        greedy tail kernel attached (`Qwen4ExpMultiTokenPredictor.forward_greedy`)."""
        return self.model.forward_greedy(input_ids, positions, hidden_states, step)

    def has_mk_tail_greedy(self) -> bool:
        tail = self.model.mk_tail
        return tail is not None and getattr(tail, "greedy_kind", None) is not None

    def compute_logits(self, hidden_states, spec_step_idx: int = 0):
        return self.logits_processor(self.lm_head, hidden_states)

    def is_unused_checkpoint_weight(self, weight_name: str) -> bool:
        """Checkpoint tensors the draft does not load (the main model's, and
        other EP ranks' routed-expert FP8 block scales), so the loader can
        skip them before reading their bytes."""
        if (
            getattr(self, "has_own_embed_tokens", False)
            and weight_name in TARGET_EMBED_CHECKPOINT_NAMES
        ):
            return False
        if mtp_checkpoint_name(weight_name) is None:
            return True
        if not weight_name.endswith(".weight_scale_inv"):
            return False
        # Called once per checkpoint tensor: resolve this rank's experts once.
        if "_unused_check_local_ids" not in self.__dict__:
            layers = cast(nn.ModuleList, self.model.layers)
            self._unused_check_local_ids = (
                local_expert_ids(layers[0].mlp) if len(layers) else None
            )
        return is_remote_expert_block_scale(weight_name, self._unused_check_local_ids)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        parameters = dict(self.named_parameters())
        moe_mapper = moe_weights_mapper()
        layers = cast(nn.ModuleList, self.model.layers)
        moe_loaders = [
            AutoWeightsLoader(cast(nn.Module, layer.mlp)) for layer in layers
        ]
        loaded: set[str] = set()
        source: set[str] = set()
        own_embed = bool(self.has_own_embed_tokens)
        seen_embed = False

        def _classified_weights():
            """(("mlp", layer), item) for MLP tensors, (None, item) otherwise,
            so consecutive tensors of one layer's MLP load as one batch."""
            nonlocal seen_embed
            for original, weight in weights:
                if own_embed and original in TARGET_EMBED_CHECKPOINT_NAMES:
                    if seen_embed:
                        raise ValueError(f"Duplicate checkpoint embedding {original}")
                    seen_embed = True
                    yield None, (original, "model.embed_tokens.weight", "", weight)
                    continue
                name = mtp_checkpoint_name(original)
                if name is None:
                    continue
                if name in source:
                    raise ValueError(f"Duplicate checkpoint tensor {original}")
                source.add(name)
                if name.startswith("model.layers."):
                    _, _, idx, family, relative = name.split(".", 4)
                    if int(idx) >= len(layers):
                        raise ValueError(f"Unexpected Qwen4Exp MTP layer {original}")
                    if family == "mlp":
                        yield ("mlp", int(idx)), (original, name, relative, weight)
                        continue
                yield None, (original, name, "", weight)

        for group_key, group in itertools.groupby(
            _classified_weights(), key=lambda item: item[0]
        ):
            if group_key is not None:
                _, layer_idx = group_key
                loaded.update(
                    load_layer_mlp_weights(
                        moe_loaders[layer_idx],
                        cast(nn.Module, layers[layer_idx].mlp),
                        ((relative, weight) for _, (_, _, relative, weight) in group),
                        moe_mapper,
                        layer_idx,
                    )
                )
                continue
            for _, (original, name, _, weight) in group:
                if name.startswith("model.layers."):
                    _, _, idx, family, relative = name.split(".", 4)
                    layer = cast(Qwen4ExpDecoderLayer, layers[int(idx)])
                    if family == "self_attn":
                        layer.self_attn.load_weights([(relative, weight)])
                        continue
                if name not in parameters:
                    raise ValueError(
                        f"Unknown Qwen4Exp MTP checkpoint tensor {original}"
                    )
                param = parameters[name]
                getattr(param, "weight_loader", default_weight_loader)(param, weight)
                loaded.add(name)
        for i, layer in enumerate(layers):
            verify_moe_checkpoint(
                layer.mlp,
                f"model.layers.{i}.mlp.",
                source,
                moe_mapper,
                f"MTP layer{i}",
            )
            cast(Any, layer.self_attn).finalize_weights()
        ordinary = {
            name
            for name in parameters
            if not name.startswith(("model.embed_tokens.", "lm_head."))
            and not any(marker in name for marker in (".mlp.experts.", ".self_attn."))
        }
        # Quantization methods may register names for the same storage.
        loaded_storage = {
            _parameter_storage_key(parameters[name])
            for name in loaded & parameters.keys()
        }
        missing = {
            name
            for name in ordinary - loaded
            if _parameter_storage_key(parameters[name]) not in loaded_storage
        }
        if own_embed and "model.embed_tokens.weight" not in loaded:
            missing.add("model.embed_tokens.weight (the shared checkpoint embedding)")
        if missing:
            raise ValueError(f"Incomplete Qwen4Exp MTP checkpoint: {sorted(missing)}")
        for module in self.modules():
            if isinstance(module, GatedResidual) and module.use_mix:
                module.transpose_up_weight()
            qm = getattr(module, "quant_method", None)
            if isinstance(qm, Qwen4ExpFp8LinearMethod):
                qm.process_weights_after_loading(module)
        return set(dict(self.named_parameters()))
