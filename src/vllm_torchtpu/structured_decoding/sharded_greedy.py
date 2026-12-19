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
"""Vocabulary-sharded 2-stage structured greedy top-token sampling for TPU.

Eliminates full-vocabulary logits AllGather, full-logits HBM materialization,
spec bonus/target logits copies, and separate full-vocabulary bitmask unpacking
for all-greedy steps (both plain and speculative verification, with or without
structured outputs).

Each TP rank keeps only the selected ``[rows, hidden_size]`` hidden states from
``execute_model``, projects onto its ``[rows, V_local]`` LM-head shard via
``LogitsProcessor(..., skip_gather=True)``, applies only its ``1/TP`` slice of
the packed ``int32`` xgrammar bitmask via a 2-stage ``(rows, W_local, 32)``
masked reduction, and exchanges a single ``[2, rows]`` ``int32`` payload
(``float32`` max-logit bitcast + ``int32`` global token id) across TP.

Tie-breaking matches ``torch.argmax`` over full-vocabulary masked logits
bit-exactly: within each 32-token word, across words in a shard, and across
TP ranks, exact ties resolve to the strictly lowest global token ID.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.lora.layers import LogitsProcessorWithLoRA
from vllm.model_executor.layers.logits_processor import LogitsProcessor

from vllm_torchtpu import envs
from vllm_torchtpu.kernels import v6e_lm_head_grammar_kernel as lm_head_pallas
from vllm_torchtpu.layers.adapter import dp_vocab_parallel
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import distributed_sampling

if TYPE_CHECKING:
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

logger = init_logger(__name__)

# Signed int32 single-bit masks for bit positions 0..31 (bit 31 = -2147483648).
POW2_I32_VALUES: tuple[int, ...] = tuple(
    (1 << b) if b < 31 else -(1 << 31) for b in range(32)
)

_PALLAS_W_KMAJ_ATTR = "_pallas_lm_head_w_i8_kmaj"
_PALLAS_SCALE_KMAJ_ATTR = "_pallas_lm_head_scale_kmaj"
_PALLAS_VALID_WORDS_ATTR = "_pallas_lm_head_valid_words"
_PALLAS_SINGLE_COPY_ATTR = "_pallas_lm_head_single_copy"
_PALLAS_W8A16_MAX_M = 768


def resolve_sharded_structured_head_owner(
    model: torch.nn.Module, dp_lockstep: bool
) -> torch.nn.Module | None:
    """Resolve the module owning ``lm_head`` and ``logits_processor`` if eligible.

    Returns ``None`` (with one ``warning_once``) when the model or head sharding
    cannot use the 32-bit-aligned sharded structured greedy path, so the runner
    falls back cleanly to standard full-logits structured decoding.
    """
    owner, reason = distributed_sampling._find_passthrough_head_owner(model)
    if owner is None:
        logger.warning_once(
            "Ignoring TPU_SHARDED_STRUCTURED_GREEDY: %s. Falling back to "
            "full-logits structured decoding.",
            reason,
        )
        return None
    processor = owner.logits_processor
    head = cast("VocabParallelEmbedding", owner.lm_head)
    ineligible: str | None = None
    if (
        getattr(head, dp_vocab_parallel.DP_VOCAB_ATTR, False)
        or getattr(head, "parallel_group", None) is not None
    ):
        ineligible = "lm_head is sharded over a custom or EP group"
    elif dp_lockstep and head.tp_size > 1:
        ineligible = "expert-parallel data parallelism with TP > 1 is enabled"
    elif head.shard_indices.num_added_elements > 0:
        ineligible = "lm_head has added vocabulary elements"
    elif isinstance(processor, LogitsProcessorWithLoRA):
        ineligible = "LoRA-wrapped LogitsProcessor requires full logits"
    elif type(processor) not in (
        LogitsProcessor,
        dp_vocab_parallel.TpuLogitsProcessor,
    ):
        ineligible = f"unsupported logits processor {type(processor).__name__}"
    else:
        proc = cast(LogitsProcessor, processor)
        if proc.logits_as_input:
            ineligible = "logits_as_input=True requires full logits"
        elif proc.soft_cap is not None and proc.soft_cap <= 0.0:
            ineligible = f"non-positive soft_cap={proc.soft_cap}"
        elif not isinstance(getattr(head, "org_vocab_start_index", None), torch.Tensor):
            ineligible = "lm_head.org_vocab_start_index is not a registered buffer"
        elif not isinstance(getattr(head, "num_org_vocab_padding", None), torch.Tensor):
            ineligible = "lm_head.num_org_vocab_padding is not a registered buffer"
        elif int(head.num_embeddings_per_partition) % 32 != 0:
            ineligible = (
                f"shard vocab {head.num_embeddings_per_partition} "
                "is not a multiple of 32"
            )
        elif int(head.shard_indices.org_vocab_start_index) % 32 != 0:
            ineligible = (
                f"org_vocab_start_index {head.shard_indices.org_vocab_start_index} "
                "is not a multiple of 32"
            )
    if ineligible is not None:
        logger.warning_once(
            "Ignoring TPU_SHARDED_STRUCTURED_GREEDY: %s. Falling back to "
            "full-logits structured decoding.",
            ineligible,
        )
        return None
    return owner


def compute_shard_logits(
    owner: torch.nn.Module, hidden_states: torch.Tensor
) -> torch.Tensor:
    """Projects ``hidden_states`` onto this TP rank's ``[rows, V_local]`` slice."""
    processor = cast("LogitsProcessor", owner.logits_processor)
    head = cast("VocabParallelEmbedding", owner.lm_head)
    bias = getattr(head, "bias", None)
    logits = processor(head, hidden_states, bias, skip_gather=True)
    assert logits is not None
    return logits


def sharded_structured_greedy_argmax(
    require_sd: torch.Tensor,
    local_bitmask: torch.Tensor,
    local_logits: torch.Tensor,
    pow2_i32: torch.Tensor,
    vocab_start: torch.Tensor,
    num_padding: torch.Tensor,
    tp_size: int,
    *,
    all_gather_fn=None,
) -> torch.Tensor:
    """Vocab-sharded 2-stage masked greedy argmax -> ``[rows, 1]`` int64.

    Bit-exact with ``torch.argmax`` over the full masked vocabulary.

    Args:
      require_sd: ``[rows, 1]`` bool; True enables grammar masking on the row.
      local_bitmask: ``[rows, W_local]`` int32 packed bitmask for this TP shard.
      local_logits: ``[rows, V_local]`` logits for this shard
        (``V_local == W_local * 32``).
      pow2_i32: ``[32]`` int32 precomputed bit-mask constants ``POW2_I32_VALUES``.
      vocab_start: 0-d int32 device scalar (``head.org_vocab_start_index``).
      num_padding: 0-d int32 device scalar (``head.num_org_vocab_padding``).
      tp_size: tensor-parallel group size (``>= 1``).
      all_gather_fn: optional override for TP all-gather (unit tests only).
    """
    rows, v_local = local_logits.shape
    w_local = local_bitmask.shape[1]
    torch._assert(
        v_local == w_local * 32,
        f"sharded_structured_greedy requires V_local ({v_local}) == "
        f"32 * W_local ({w_local * 32})",
    )

    neg_inf = torch.full(
        (), float("-inf"), dtype=local_logits.dtype, device=local_logits.device
    )

    # Stage 1: mask and reduce within each 32-token bitmask word -> [rows, W_local].
    # Use int32 bitwise AND with precomputed powers of two (avoids variable shifts).
    bit_allowed = (local_bitmask.unsqueeze(-1) & pow2_i32.view(1, 1, 32)) != 0
    allowed = bit_allowed | (~require_sd.unsqueeze(-1))

    # Mask trailing vocab padding columns on the last shard (rank-invariant scalar).
    local_cols = torch.arange(v_local, dtype=torch.int32, device=local_logits.device)
    vocab_valid = v_local - num_padding
    valid = (local_cols < vocab_valid).view(1, w_local, 32)
    keep = allowed & valid

    logits_3d = local_logits.reshape(rows, w_local, 32)
    masked_3d = torch.where(keep, logits_3d, neg_inf)

    word_val, word_bit = masked_3d.max(dim=-1)  # [rows, W_local]

    # Stage 2: reduce across W_local words -> [rows].
    best_val, best_word = word_val.max(dim=-1)  # [rows]
    best_bit = torch.gather(word_bit, 1, best_word.unsqueeze(-1)).squeeze(-1)
    best_tok = (best_word.to(torch.int32) * 32 + best_bit.to(torch.int32)) + vocab_start

    if tp_size <= 1:
        return best_tok.to(torch.int64).unsqueeze(-1)

    return _reduce_tp_argmax(best_val, best_tok, tp_size, all_gather_fn)


def _reduce_tp_argmax(
    best_val: torch.Tensor,
    best_tok: torch.Tensor,
    tp_size: int,
    all_gather_fn=None,
) -> torch.Tensor:
    """All-gather (best_val, best_tok) over TP; ties pick the lowest token."""
    rows = best_val.shape[0]
    packed = torch.stack(
        [best_val.to(torch.float32).view(torch.int32), best_tok.to(torch.int32)],
        dim=0,
    )
    gather = (
        all_gather_fn if all_gather_fn is not None else tensor_model_parallel_all_gather
    )
    gathered = gather(packed, dim=0).reshape(tp_size, 2, rows)
    all_vals = gathered[:, 0, :].view(torch.float32)  # [tp_size, rows]
    all_toks = gathered[:, 1, :]  # [tp_size, rows] int32

    # torch.argmax breaks exact ties toward the lowest rank index, which owns
    # strictly lower global token IDs, matching full-vocab torch.argmax.
    win_rank = torch.argmax(all_vals, dim=0)  # [rows]
    ranks = torch.arange(
        tp_size, dtype=win_rank.dtype, device=win_rank.device
    ).unsqueeze(1)
    win_tok = torch.where(
        ranks == win_rank.unsqueeze(0), all_toks, torch.zeros_like(all_toks)
    ).sum(dim=0, dtype=torch.int32)
    return win_tok.to(torch.int64).unsqueeze(-1)


def maybe_prepare_pallas_w8a16(
    owner: torch.nn.Module, *, allow_drop_weight: bool = True
) -> bool:
    """One-time K-major permute of the INT8 lm_head weight/scale, if eligible.

    The permuted tensors are registered as non-persistent buffers on the head.
    When ``TPU_SHARDED_STRUCTURED_GREEDY_PALLAS_SINGLE_COPY`` is enabled and
    ``lm_head.weight`` is an untied ``ParallelLMHead`` weight backed by
    ``VllmFp8LinearMethodTPU``, frees the original ``(K, V_local)`` HBM buffer
    after materializing ``w_kmaj`` so the kernel adds ~0 extra HBM (fallback
    logits paths contract ``w_kmaj`` directly via ``matmul_lm_head_kmaj_torch``).
    """
    processor = getattr(owner, "logits_processor", None)
    head = cast("VocabParallelEmbedding", getattr(owner, "lm_head", None))
    if head is None or processor is None:
        return False
    if isinstance(
        getattr(head, _PALLAS_W_KMAJ_ATTR, None), torch.Tensor
    ) and isinstance(getattr(head, _PALLAS_SCALE_KMAJ_ATTR, None), torch.Tensor):
        return True
    weight = getattr(head, "weight", None)
    weight_scale = getattr(head, "weight_scale", None)
    if not isinstance(weight, torch.Tensor) or not isinstance(
        weight_scale, torch.Tensor
    ):
        return False
    assert weight is not None and weight_scale is not None
    if weight.dtype != torch.int8 or weight_scale.ndim != 1:
        return False
    if getattr(head, "bias", None) is not None:
        return False
    if (
        float(getattr(processor, "scale", 1.0)) != 1.0
        or getattr(processor, "soft_cap", None) is not None
    ):
        return False
    v_local = int(head.num_embeddings_per_partition)
    k = int(head.embedding_dim)
    vocab_start = int(head.shard_indices.org_vocab_start_index)
    if not lm_head_pallas.supports_vocab_shard(v_local, k, vocab_start):
        return False
    if (
        v_local * int(head.tp_size) >= (1 << 24)
        or int(weight_scale.shape[0]) != v_local
    ):
        return False
    is_kn_layout = tuple(weight.shape) == (k, v_local)
    if is_kn_layout:
        w_vk = weight.data.transpose(0, 1)
    elif tuple(weight.shape) == (v_local, k):
        w_vk = weight.data
    else:
        return False

    w_kmaj, scale_kmaj = lm_head_pallas.permute_lm_head_weight_kmaj_torch(
        w_vk, weight_scale.data
    )
    w_local = v_local // lm_head_pallas.BITS_PER_WORD
    num_padding_int = int(head.shard_indices.num_org_vocab_padding)
    local_cols_cpu = torch.arange(v_local, dtype=torch.int32)
    pow2_cpu = torch.tensor(POW2_I32_VALUES, dtype=torch.int32)
    bit_valid_cpu = (
        (local_cols_cpu < (v_local - num_padding_int)).view(w_local, 32).to(torch.int32)
    )
    valid_words = (
        (bit_valid_cpu * pow2_cpu.view(1, 32))
        .sum(dim=-1, dtype=torch.int32)
        .to(w_kmaj.device)
    )
    if w_kmaj.device.type == "tpu":
        from vllm_torchtpu.utils import synchronize_tensors

        synchronize_tensors([w_kmaj, scale_kmaj, valid_words])
        lm_head_pallas.get_lm_head_grammar_w8a16_op()
    head.register_buffer(_PALLAS_W_KMAJ_ATTR, w_kmaj, persistent=False)
    head.register_buffer(_PALLAS_SCALE_KMAJ_ATTR, scale_kmaj, persistent=False)
    head.register_buffer(_PALLAS_VALID_WORDS_ATTR, valid_words, persistent=False)

    if allow_drop_weight and envs.TPU_SHARDED_STRUCTURED_GREEDY_PALLAS_SINGLE_COPY:
        import gc

        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

        from vllm_torchtpu.layers.adapter.linear_common import KEEP_VLLM_LAYOUT_ATTR
        from vllm_torchtpu.layers.adapter.quantization.fp8 import (
            VllmFp8LinearMethodTPU,
        )

        # Only reclaim lm_head.weight when it is an untied ParallelLMHead whose
        # fallback logits projection goes through VllmFp8LinearMethodTPU.apply.
        # Note: VL wrappers (e.g. Qwen3VLForConditionalGeneration) alias
        # `model.lm_head` and `model.language_model.lm_head` to the exact same
        # ParallelLMHead instance, so `named_parameters(remove_duplicate=False)`
        # visits `head.weight` twice even when untied. Check instead whether any
        # *distinct* module in `owner.modules()` owns `weight` directly.
        tied_elsewhere = any(
            mod is not head and any(p is weight for p in mod.parameters(recurse=False))
            for mod in owner.modules()
        )
        is_plmh = isinstance(head, ParallelLMHead)
        is_fp8_method = isinstance(
            getattr(head, "quant_method", None), VllmFp8LinearMethodTPU
        )
        keep_layout = bool(getattr(head, KEEP_VLLM_LAYOUT_ATTR, False))
        head_dtype = getattr(processor, "head_dtype", None)
        # Live vLLM LogitsProcessor sets head_dtype = model_config.head_dtype
        # (typically torch.bfloat16, never None) and dispatches straight to
        # lm_head.quant_method.apply whenever head_dtype matches hidden_states.
        head_dtype_ok = head_dtype in (None, torch.bfloat16, torch.float16)
        can_drop = (
            is_kn_layout
            and is_plmh
            and is_fp8_method
            and not keep_layout
            and head_dtype_ok
            and not tied_elsewhere
        )
        if can_drop:
            reclaimed_mib = (weight.numel() * weight.element_size()) / (1024.0 * 1024.0)
            w_dtype = weight.dtype
            w_device = weight.device
            head.weight.data = torch.empty((0,), dtype=w_dtype, device=w_device)
            setattr(head, _PALLAS_SINGLE_COPY_ATTR, True)
            del w_vk, weight
            if w_kmaj.device.type == "tpu":
                from vllm_torchtpu.utils import synchronize_device

                gc.collect()
                synchronize_device()
            logger.info(
                "TPU_SHARDED_STRUCTURED_GREEDY_PALLAS: single-copy K-major w_kmaj "
                "active (reclaimed ~%.1f MiB from original lm_head.weight)",
                reclaimed_mib,
            )
        else:
            logger.info(
                "TPU_SHARDED_STRUCTURED_GREEDY_PALLAS: single-copy skipped "
                "(is_kn_layout=%s is_plmh=%s is_fp8_method=%s keep_layout=%s "
                "head_dtype=%s tied_elsewhere=%s)",
                is_kn_layout,
                is_plmh,
                is_fp8_method,
                keep_layout,
                head_dtype,
                tied_elsewhere,
            )
    return True


def _can_use_pallas_w8a16(owner: torch.nn.Module, hidden_states: torch.Tensor) -> bool:
    # The INT8 lm_head is always W8A16 (never W8A8), so every decode/verify
    # bucket up to _PALLAS_W8A16_MAX_M rows can use the kernel.
    rows = int(hidden_states.shape[0])
    if rows <= 0 or rows > _PALLAS_W8A16_MAX_M or hidden_states.dtype != torch.bfloat16:
        return False
    head = owner.lm_head
    return isinstance(
        getattr(head, _PALLAS_W_KMAJ_ATTR, None), torch.Tensor
    ) and isinstance(getattr(head, _PALLAS_SCALE_KMAJ_ATTR, None), torch.Tensor)


def sample_sharded_structured_greedy(
    owner: torch.nn.Module,
    hidden_states: torch.Tensor,
    require_sd: torch.Tensor,
    local_bitmask: torch.Tensor,
    pow2_i32: torch.Tensor,
    *,
    all_gather_fn=None,
) -> torch.Tensor:
    """Fused shard LM-head projection + 2-stage bitmask argmax + TP winner reduce."""
    head = cast("VocabParallelEmbedding", owner.lm_head)
    vocab_start = cast(torch.Tensor, head.org_vocab_start_index).to(torch.int32)
    num_padding = cast(torch.Tensor, head.num_org_vocab_padding).to(torch.int32)
    if envs.TPU_SHARDED_STRUCTURED_GREEDY_PALLAS and _can_use_pallas_w8a16(
        owner, hidden_states
    ):
        rows = int(hidden_states.shape[0])
        v_local = int(head.num_embeddings_per_partition)
        w_local = int(local_bitmask.shape[1])
        torch._assert(
            v_local == w_local * 32,
            f"sharded_structured_greedy requires V_local ({v_local}) == "
            f"32 * W_local ({w_local * 32})",
        )
        bm_eff = torch.where(
            require_sd,
            local_bitmask,
            torch.full_like(local_bitmask, -1),
        )
        valid_words = cast(torch.Tensor, getattr(head, _PALLAS_VALID_WORDS_ATTR))
        bm_eff = bm_eff & valid_words.unsqueeze(0)

        num_blocks = (w_local + lm_head_pallas.LANE - 1) // lm_head_pallas.LANE
        pad_w = num_blocks * lm_head_pallas.LANE - w_local
        if pad_w > 0:
            bm_eff = F.pad(bm_eff, (0, pad_w), value=0)
        m_pad = max(8, ((rows + 7) // 8) * 8)
        if m_pad != rows:
            bm_eff = F.pad(bm_eff, (0, 0, 0, m_pad - rows), value=0)
        bm_blk = (
            bm_eff.reshape(m_pad, num_blocks, lm_head_pallas.LANE)
            .transpose(0, 1)
            .contiguous()
        )

        w_kmaj = cast(torch.Tensor, getattr(head, _PALLAS_W_KMAJ_ATTR))
        scale_kmaj = cast(torch.Tensor, getattr(head, _PALLAS_SCALE_KMAJ_ATTR))
        best_val, local_idx = lm_head_pallas.get_lm_head_grammar_w8a16_op()(
            hidden_states, w_kmaj, scale_kmaj, bm_blk
        )
        best_tok = local_idx.to(torch.int32) + vocab_start
        tp_size = int(head.tp_size)
        if tp_size <= 1:
            return best_tok.to(torch.int64).unsqueeze(-1)
        return _reduce_tp_argmax(best_val, best_tok, tp_size, all_gather_fn)

    local_logits = compute_shard_logits(owner, hidden_states)
    return sharded_structured_greedy_argmax(
        require_sd,
        local_bitmask,
        local_logits,
        pow2_i32,
        vocab_start,
        num_padding,
        int(head.tp_size),
        all_gather_fn=all_gather_fn,
    )
