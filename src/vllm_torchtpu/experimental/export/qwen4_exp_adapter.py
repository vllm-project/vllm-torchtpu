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
"""ExportableTextOnlyLLM adapter for Qwen4Exp (Qwen3.8-Flash-Next) in vllm-torchtpu.

Reuses Qwen4Exp's live vllm-torchtpu model, whole-step megakernel (`L=45`),
prefill layers (`model_sp` / `model_rp` / `model`), and MTP draft megakernel
directly—no duplicated model or kernel code—while bridging vLLM's unified pool
and host-prepared metadata onto the TPU Serving Artifact Contract v1:

- Three target state pools: paged `qsa_pool` (`num_blocks`), recurrent
  `state_pool` (`num_state_slots`), and a dedicated recurrent `ngram_pool`
  (`int32 [num_state_slots, 2]`), plus one paged `mtp_pool` (`num_blocks`)
  when MTP speculative decoding is enabled.
- In-graph `ngram_context` persisted in the dedicated `ngram_pool`,
  including per-verify-token checkpoints for speculative rollback, without
  touching or relayouting the multi-GiB `state_pool`.
- Small uniform verify buckets (`B <= 64`, `B % 4 == 0`) composed via
  `case_compose.compose_by_selector` between the layer-by-layer fallback and
  the `Qwen38WholeStep` megakernel fast path.
"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import logging
import math
import os
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn

from vllm_torchtpu.experimental.export import (
    api,
    qwen4_exp_pool,
    sampling,
    tpu_lowering,
    universal_adapter,
)
from vllm_torchtpu.experimental.export.trace import trace
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

logger = logging.getLogger(__name__)

# Verified TPU7x XLA / libtpu flags matching the AgentX c8 baseline.
QWEN4_EXP_COMPILE_ENV: dict[str, bool] = {
    "xla_tpu_enable_sparse_core_collective_offload_all_reduce": False,
    "xla_tpu_control_large_2nd_minor_layout_for_x16": False,
    "xla_tpu_mxu_latency_balancing_use_sequence_dependencies": True,
    "xla_tpu_sink_dma_done": True,
}

QWEN4_EXP_LIBTPU_INIT_ARGS: tuple[str, ...] = (
    "--xla_tpu_use_dynamic_smem_negotiation=true",
    "--xla_tpu_dvfs_p_state=7",
    "--xla_tpu_use_enhanced_launch_barrier=true",
    "--xla_enable_async_all_gather=true",
    "--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true",
    "--xla_tpu_enable_sparse_core_collective_offload_all_gather=false",
)

# Default megakernel and prefill/decode optimization knobs (can be overridden via env).
_DEFAULT_MK_ENV: dict[str, str] = {
    "VLLM_TPU_MEGAKERNEL": (
        "whole=1,wholeshard=1,wholeunion=1,wholeloop=1,wholerows=64,"
        "wholecap=262144,wholekeylanes=128,wholekeyslots=auto,wholephys=1,"
        "mtp=1,mtpgreedy=1"
    ),
    "VLLM_TPU_MK_WHOLE_L45": "1",
    "VLLM_TPU_MK_WHOLE_L47": "1",
    "VLLM_TPU_MK_EXPERT_COPIES": "0",
    "VLLM_TPU_MK_HC_FP8": "1",
    "VLLM_TPU_MK_STACKED_QSA_WRITES": "1",
    "VLLM_TPU_MK_COMPRESSED_UNIQUE_WRITE": "1",
    "VLLM_TPU_MK_WHOLE_BATCHED_INPUTS": "1",
    "VLLM_TPU_MK_WHOLE_SKIP_IDLE": "1",
    "VLLM_TPU_MK_QSA_XMERGE": "1",
    "VLLM_TPU_MK_QSA_UNION_SPLIT": "4",
    "VLLM_TPU_MK_QSA_THR_FAST": "t",
    "VLLM_TPU_MK_QSA_XREQ_PREFETCH": "2",
    "VLLM_TPU_QSA_MAIN_KV_DCP": "2",
    "VLLM_TPU_QSA_COMPRESSED_DCP": "0",
    "VLLM_TPU_QSA_MTP_KV_DCP": "0",
    "VLLM_TPU_MK_QSEL_ASYNC": "1",
    "VLLM_TPU_MK_SCATTER_DEEP": "1",
    "VLLM_TPU_MK_AR_HIER_SMALL": "1",
    "VLLM_TPU_MK_BUCKET_TUNE": "1",
    "VLLM_TPU_MK_BUCKET_TUNE_WIDE": "1",
    "VLLM_TPU_MK_DRAFT": "0",
    "VLLM_TPU_MK_DRAFT_FUSED_LOOP": "0",
    "VLLM_TPU_DRAFT_LM_HEAD_FP8": "1",
    "VLLM_TPU_MTP_DRAFT_ROWS": "1",
    "VLLM_TPU_DRAFT_CARRY_FUSED": "1",
    "VLLM_TPU_DRAFT_SHARD_ARGMAX": "1",
    "VLLM_TPU_MTP_DRAFT_PADDING_MASK": "1",
    "VLLM_TPU_PAW_SKIP_FULL": "1",
    "VLLM_TPU_QSA_DECODE_KV_BLOCK": "3328",
    # Stock decode / QSA RPA & indexer optimizations (active above wholerows=64).
    "VLLM_TPU_QSA_DECODE_COMPACT_SCHEDULE": "1",
    "VLLM_TPU_QSA_DECODE_SHARED_SCHEDULE": "1",
    "VLLM_TPU_QSA_DECODE_FAST_FETCH": "1",
    "VLLM_TPU_QSA_DECODE_LEAN_FETCH": "1",
    "VLLM_TPU_QSA_DECODE_SLOT_READ": "1",
    "VLLM_TPU_QSA_DECODE_POOL_PAGE_DMA": "1",
    "VLLM_TPU_QSA_DECODE_POOL_PAGE_TABLE": "1",
    "VLLM_TPU_QSA_DECODE_INDEXER_REQ_SHARD": "1",
    "VLLM_TPU_QSA_DECODE_QUERY_BLOCK": "4",
    "VLLM_TPU_QSA_DECODE_RPA_BKV": "512",
    "VLLM_TPU_QSA_DECODE_RPA_LANES": "4",
    "VLLM_TPU_QSA_DECODE_RPA_MAX_QUERIES": "128",
    "VLLM_TPU_QSA_DECODE_RPA_SKIP_EMPTY": "16",
    "VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK": "1024",
    "VLLM_TPU_RPA_SCHEDULE_HBM": "1",
    "VLLM_TPU_QSA_PREFIX_SLICE": "1",
    "VLLM_TPU_QSA_DRAFT_SHARED_SELECTION": "1",
    "VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY": "1",
    "VLLM_TPU_SORTED_SEARCH_MASK": "1",
    # DCP-2 kernel optimizations (no-ops when dcp == 1).
    "VLLM_TPU_QSA_DCP_FINE_PREFIX": "1",
    "VLLM_TPU_QSA_DCP_FINE_PREFIX_SEQ_TAIL": "1",
    "VLLM_TPU_QSA_DCP_GATE_IN_COMBINE": "1",
    "VLLM_TPU_QSA_DCP_HEAD_EXCHANGE": "1",
    "VLLM_TPU_QSA_DCP_PACK_LISTS": "1",
    "VLLM_TPU_QSA_DCP_QGATE_PAIR_MAJOR": "1",
    "VLLM_TPU_QSA_DCP_Q_GATHER": "1",
    "VLLM_TPU_QSA_DCP_SPLIT_LSE": "1",
    "VLLM_TPU_MAMBA_TAIL_FOLD_DCP": "1",
    # Fused MoE decode kernel (covers 65..256 tokens above wholestep) and adaptive EP.
    "FUSED_MOE_DECODE_KERNEL": "1",
    "FUSED_MOE_DECODE_KERNEL_FOLD": "xla",
    "FUSED_MOE_DECODE_KERNEL_MAX_TOKENS": "256",
    "FUSED_MOE_DECODE_EXACT_WIDTH": "1",
    "FUSED_MOE_DECODE_KERNEL_PADDING_MASK": "1",
    "USE_MOE_FUSED_EP_KERNEL": "1",
    "USE_MOE_SPARSE_CORE": "1",
    "MOE_FUSED_EP_KERNEL_IMPL": "adaptive",
    "MOE_FUSED_EP_KERNEL_MIN_TOKENS": "1024",
    "MOE_ADAPTIVE_SKIP_UNROUTED": "1",
    "MOE_ADAPTIVE_2D_CHANNEL_SCALES": "1",
    "MOE_ADAPTIVE_AG_LEAD_AXIS": "1",
    "MOE_ADAPTIVE_COMBINE_LANDED": "1",
    "MOE_ADAPTIVE_PREFILL_RUNGS": "1",
    "TPU_MOE_ROUTER_TOPK": "rowmax",
    "TPU_MOE_DENSE_EXPERT_THRESHOLD": "0",
    "TPU_MOE_SINGLE_SORT": "1",
    "TPU_MOE_SKIP_PADDED_TOKENS": "1",
    # Keep adaptive_fused_moe on the rank-ordered EP mesh so _RANK_BUFFER
    # (0..ep-1) and expert routing match get_pallas_mesh() / device_assignment.
    "MOE_FUSED_EP_SORTED_GATHER": "1",
    "RAGGED_GATHER_REDUCE_VERSION": "v3",
    "ONEHOT_MOE_PERMUTE_THRESHOLD": "2048",
    "TPU_SAMPLER_TOPK_CANDIDATES": "64",
    # Small-batch TP one-shot all-reduce and RoPE cache layout.
    "VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS": "128",
    "TPU_ROPE_CACHE_ROW_MAJOR": "1",
    "TPU_ROPE_CACHE_TRUNCATE": "1",
    # Prefill sequence parallelism and microbatch overlap.
    "QWEN4_EXP_PREFILL_SP": "1",
    "QWEN4_EXP_PREFILL_SP_MOE": "1",
    "QWEN4_EXP_PREFILL_SP_EXIT_ALL_TO_ALL": "1",
    "QWEN4_EXP_PREFILL_SP_GATHER_FP8": "1",
    "QWEN4_EXP_PREFILL_SP_SHARED_LOCAL": "1",
    "VLLM_TPU_SP_MICROBATCH_OVERLAP": "1",
    # KV packing, QSA prefill, GDN, PLE, and HC prefill optimizations.
    "QWEN4_EXP_PACK_COMPRESSED_K": "1",
    "QWEN4_EXP_PACK_MAIN_KV": "1",
    "VLLM_TPU_QSA_PREFILL_BITSET_RANGED": "1",
    "VLLM_TPU_QSA_PREFILL_BITSET_OWNED": "1",
    "VLLM_TPU_QSA_PREFILL_PAGE_COPIES": "1",
    "VLLM_TPU_QSA_PREFILL_LEAN": "1",
    "VLLM_TPU_QSA_PREFILL_LEAN_WRAPPER": "1",
    "VLLM_TPU_QSA_PREFILL_LIVE_MASK_PADDED": "1",
    "VLLM_TPU_QSA_PREFILL_LANE_SUM": "1",
    "VLLM_TPU_QSA_PREFILL_PREFIX_PAGES": "1",
    "VLLM_TPU_QSA_PREFILL_ALIGN_DMA": "1",
    "VLLM_TPU_QSA_PREFILL_ALIGN_GATHER": "1",
    "VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD": "1",
    "VLLM_TPU_QSA_PREFILL_INDEXER_BKV": "2048",
    "VLLM_TPU_QSA_PREFILL_INDEXER_SMALL_CHUNK": "256",
    "VLLM_TPU_QSA_PREFILL_BOUND_STAB": "1",
    "VLLM_TPU_QSA_PREFILL_SC_BOUNDED_COPY": "1",
    "VLLM_TPU_QSA_INDEXER_SC_BOUNDED_COPY": "1",
    "VLLM_TPU_QSA_INDEXER_TOKEN_SHARD": "1",
    "VLLM_TPU_QSA_INDEXER_UPDATE_SHIFT": "1",
    "VLLM_TPU_QSA_INDEXER_HOIST_META": "1",
    "VLLM_TPU_QSA_INDEXER_MIXED_ONLY": "1",
    "VLLM_TPU_QSA_INDEXER_TILE_ALIGNED_SCORES": "1",
    "VLLM_TPU_QSA_MAIN_RUN_WRITE": "1",
    "VLLM_TPU_QSA_MAIN_RUN_WRITE_TILE": "1024",
    "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE": "1",
    "VLLM_TPU_QSA_COMPRESSED_PAIR_SHIFT": "1",
    "VLLM_TPU_QSA_DCP_PREFILL_QUERY_BLOCK": "0",
    "VLLM_TPU_QSA_VISIBLE_BYPASS": "1",
    "VLLM_TPU_QSA_RING_SELECT": "1",
    "VLLM_TPU_QSA_RING_DMA_BATCH": "32",
    "VLLM_TPU_MAMBA_TAIL_FOLD": "1",
    "TPU_ENABLE_GDN_DYNAMIC_TILING": "1",
    "TPU_GDN_CHUNK_PAIR": "1",
    "TPU_GDN_KERNEL_ZERO_OUT": "1",
    "TPU_GDN_RAW_BA": "1",
    "TPU_GDN_RAW_QKV": "1",
    "VLLM_TPU_GDN_HOIST_METADATA": "1",
    "VLLM_TPU_GDN_PREFILL_RAW_QKV": "1",
    "VLLM_TPU_GDN_V3_SINGLE_LAUNCH": "1",
    "VLLM_TPU_GDN_CONV_WEIGHT_KMAJOR": "1",
    "VLLM_TPU_PLE_FUSED_GATE": "1",
    "VLLM_TPU_PLE_CONV_HISTORY_FAST": "1",
    "VLLM_TPU_PLE_LOOKUP_CHUNK_TOKENS": "1024",
    "VLLM_TPU_PLE_OWNED_GATHER_PCT": "20",
    "TPU_QWEN4_HC_PREFILL_NORM": "bf16ep64",
    "VLLM_TPU_HC_PREFILL_COMBINE_MIX": "1",
    "VLLM_TPU_HC_PREFILL_INJECT": "1",
    "VLLM_TPU_HC_PREFILL_UP_T": "1",
    "VLLM_TPU_HC_PREFILL_WIDE_TILE": "256",
}

_WHOLESTEP_MAX_ROWS = 64
_T_VERIFY = 4


def _step_seq_and_context_lens(
    kv_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Splits runtime ``kv_lens`` (total length) into ``(seq_lens, context_lens)``."""
    qsl = query_start_loc.to(torch.int32)
    q_lens = qsl[1:] - qsl[:-1]
    seq_lens = kv_lens.to(torch.int32)
    context_lens = (seq_lens - q_lens).clamp_min(0)
    return seq_lens, context_lens


def _mtp_loop_controls(
    q_lens: torch.Tensor,
    positions: torch.Tensor,
    idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns ``(live, loop_starts, cur_pos, cur_seq)`` with idle slots masked.

    Masking idle request slots (``q_len == 0``) keeps ``starts[r+1] == starts[r]``
    and zeroes ``cur_pos`` / ``cur_seq`` so ``wholestep_qsa_writes`` never writes
    garbage K/V into shared prefix block 0 for inactive rows.
    """
    ql = q_lens.to(torch.int32)
    live = ql > 0
    zero = torch.zeros(1, dtype=torch.int32, device=ql.device)
    loop_starts = torch.cat([zero, torch.cumsum(live.to(torch.int32), dim=0)])
    zeros = torch.zeros_like(ql)
    cur_pos = torch.where(live, positions[idx].to(torch.int32), zeros)
    cur_seq = torch.where(live, cur_pos + 1, zeros)
    return live, loop_starts, cur_pos, cur_seq


def is_qwen4_exp_model(model: Any) -> bool:
    """True when ``model`` is Qwen4Exp's experimental causal LM."""
    return type(model).__name__ in (
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
    )


def apply_default_mk_env() -> None:
    """Populates baseline Qwen3.8-Flash megakernel env defaults if unset."""
    for k, v in _DEFAULT_MK_ENV.items():
        os.environ.setdefault(k, v)


def _resolve_dcp_config(
    *,
    tp_size: int,
    unified_hybrid_pool: bool,
) -> tuple[int, bool, bool, int]:
    """Resolves ``(main_kv_dcp, compressed_dcp, mtp_kv_dcp, xreq_prefetch)`` from env.

    DCP-2 requires ``unified_hybrid_pool`` and an even ``tp_size >= 2``.
    When unavailable (legacy 3-pool mode or ``tp_size == 1``), DCP is disabled
    and ``xreq_prefetch`` stays 0 so b64 does not overflow the 1 MiB SMEM budget.
    """
    if not unified_hybrid_pool or tp_size < 2 or tp_size % 2 != 0:
        return 1, False, False, 0

    raw_dcp = os.environ.get("VLLM_TPU_QSA_MAIN_KV_DCP")
    if raw_dcp is None or raw_dcp == "":
        dcp = 2
    else:
        dcp_val = int(raw_dcp)
        if dcp_val not in (0, 1, 2):
            raise ValueError(
                f"VLLM_TPU_QSA_MAIN_KV_DCP must be 0, 1, or 2, got {raw_dcp!r}"
            )
        dcp = max(dcp_val, 1)

    if dcp == 1:
        return 1, False, False, 0

    compressed_dcp = bool(int(os.environ.get("VLLM_TPU_QSA_COMPRESSED_DCP", "0")))
    mtp_kv_dcp = bool(int(os.environ.get("VLLM_TPU_QSA_MTP_KV_DCP", "0")))
    if compressed_dcp and not mtp_kv_dcp:
        raise ValueError(
            "VLLM_TPU_QSA_COMPRESSED_DCP=1 requires VLLM_TPU_QSA_MTP_KV_DCP=1 "
            "when VLLM_TPU_QSA_MAIN_KV_DCP=2"
        )
    xreq_prefetch = int(os.environ.get("VLLM_TPU_MK_QSA_XREQ_PREFETCH", "2"))
    return dcp, compressed_dcp, mtp_kv_dcp, xreq_prefetch


def _resolve_mtp_shared_selection_config(
    *,
    has_mtp: bool,
    unified_hybrid_pool: bool,
    mtp_kv_dcp: bool,
) -> tuple[bool, bool]:
    """Returns ``(shared_selection, mtp_main_kv_only)`` for MTP draft export.

    When ``MkDraft`` is off and ``VLLM_TPU_QSA_DRAFT_SHARED_SELECTION`` is on
    (the agentx-c32 default), target forward emits layer 47's compact group
    selection as an on-device intermediate and MTP attends it directly. When
    ``VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY`` is also on (and MTP KV is unsplit),
    neither step 0 nor the draft loop writes compressed keys or raw rings, so
    ``mtp_pool`` stores main KV only.
    """
    if not has_mtp:
        return False, False
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.qwen4_exp.experimental import plan as qwen4_plan

    def _plan_flag(key: str) -> bool:
        if qwen4_plan._bound is not None:
            return bool(qwen4_plan.value(key))
        return _DEFAULT_MK_ENV.get(key, "0").strip().lower() in ("1", "true", "on")

    raw_mk = envs.VLLM_TPU_MEGAKERNEL or _DEFAULT_MK_ENV["VLLM_TPU_MEGAKERNEL"]
    mk_parts = set(raw_mk.split(","))
    use_mk_draft = (
        _plan_flag("VLLM_TPU_MK_DRAFT") or "mkdraft=1" in mk_parts
    ) and "mkdraft=0" not in mk_parts
    if use_mk_draft:
        return False, False
    if not _plan_flag("VLLM_TPU_QSA_DRAFT_SHARED_SELECTION"):
        return False, False
    main_kv_only = (
        unified_hybrid_pool
        and not mtp_kv_dcp
        and _plan_flag("VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY")
    )
    return True, main_kv_only


def _compact_selection_groups(
    selected: torch.Tensor, *, compress_ratio: int, token_topk: int
) -> torch.Tensor:
    """Compacts ``[B, token_topk + compress_ratio - 1]`` token indices to
    ``[B, token_topk // compress_ratio]`` int32 group IDs (``-1`` for invalid)."""
    block_topk = token_topk // compress_ratio
    if selected.shape[-1] == block_topk:
        return selected.to(torch.int32)
    groups = selected[:, :token_topk:compress_ratio].to(torch.int32)
    return torch.where(
        groups >= 0,
        torch.div(groups.clamp_min(0), compress_ratio, rounding_mode="floor"),
        torch.full_like(groups, -1),
    )


@contextlib.contextmanager
def _capture_last_qsa_selection(last_attn: Any) -> Iterator[list[torch.Tensor]]:
    """Captures the last QSA layer's ``write_selection_sink`` tensor purely
    functionally during export tracing without mutating any registered buffer."""
    captured: list[torch.Tensor] = []
    if last_attn is None:
        yield captured
        return
    had_sink = "_selection_sink" in last_attn.__dict__
    prev_sink = last_attn.__dict__.get("_selection_sink")
    had_write = "write_selection_sink" in last_attn.__dict__
    prev_write = last_attn.__dict__.get("write_selection_sink")
    last_attn.__dict__["_selection_sink"] = True
    last_attn.__dict__["write_selection_sink"] = captured.append
    try:
        yield captured
    finally:
        if had_sink:
            last_attn.__dict__["_selection_sink"] = prev_sink
        else:
            last_attn.__dict__.pop("_selection_sink", None)
        if had_write:
            last_attn.__dict__["write_selection_sink"] = prev_write
        else:
            last_attn.__dict__.pop("write_selection_sink", None)


@contextlib.contextmanager
def _bind_functional_shared_selection(
    mtp_attn: Any, source: torch.Tensor, *, main_kv_only_all: bool
) -> Iterator[None]:
    """Binds a traced target selection tensor onto ``mtp_attn`` without
    registering buffers or performing in-place ``update_rows_`` mutations."""
    keys = (
        "_selection_source",
        "_functional_selection",
        "_functional_selection_rows",
        "_main_kv_only_all",
    )
    saved = {k: (k in mtp_attn.__dict__, mtp_attn.__dict__.get(k)) for k in keys}
    mtp_attn.__dict__["_selection_source"] = source
    mtp_attn.__dict__["_functional_selection"] = True
    mtp_attn.__dict__["_functional_selection_rows"] = None
    mtp_attn.__dict__["_main_kv_only_all"] = bool(main_kv_only_all)
    try:
        yield
    finally:
        for k, (had, val) in saved.items():
            if had:
                mtp_attn.__dict__[k] = val
            else:
                mtp_attn.__dict__.pop(k, None)


def _configure_attn_dcp(attn: Any, dcp: int) -> None:
    """Sets ``attn.main_kv_dcp`` and registers ``dcp_rank`` when ``dcp > 1``."""
    attn.main_kv_dcp = dcp
    if dcp > 1 and getattr(attn, "dcp_rank", None) is None:
        tp_rank = int(getattr(attn, "tp_rank", 0))
        device: torch.device | str = "cpu"
        if isinstance(attn, nn.Module):
            first_tensor = next(
                itertools.chain(attn.parameters(), attn.buffers()), None
            )
            if first_tensor is not None:
                device = first_tensor.device
        rank_buf = torch.full((1,), tp_rank % dcp, dtype=torch.int32, device=device)
        if isinstance(attn, nn.Module):
            attn.register_buffer("dcp_rank", rank_buf, persistent=False)
        else:
            attn.dcp_rank = rank_buf


def _wholestep_qsa_budget_and_max_groups(
    cfg: Any,
    *,
    max_model_len: int,
    qsa_attn: Any = None,
) -> tuple[int, int]:
    """Computes whole-step QSA ``(budget, max_groups)`` in compressed groups.

    Matches ``qwen38_driver.py``: ``budget`` is ``token_topk // compress_ratio``
    (e.g. 2048 // 4 = 512 groups, not raw tokens) and ``max_groups`` rounds up
    to 1024-group blocks.
    """
    raw_topk = getattr(qsa_attn, "token_topk", None)
    if raw_topk is None:
        raw_topk = getattr(cfg, "indexer_budget", getattr(cfg, "index_topk", 2048))
    raw_ratio = getattr(qsa_attn, "compress_ratio", None)
    if raw_ratio is None:
        raw_ratio = getattr(
            cfg, "indexer_compress_ratio", qwen4_exp_pool.COMPRESS_RATIO
        )
    token_topk = int(raw_topk)
    compress_ratio = int(raw_ratio)
    if compress_ratio <= 0:
        raise ValueError(f"compress_ratio must be positive, got {compress_ratio}")
    budget = token_topk // compress_ratio
    if budget <= 0:
        raise ValueError(
            f"QSA group budget must be positive: token_topk={token_topk}, "
            f"compress_ratio={compress_ratio}"
        )
    max_groups = -(-int(max_model_len) // compress_ratio // 1024) * 1024
    return budget, max_groups


def _valid_tokens_and_count(
    query_start_loc: torch.Tensor, req_dist: torch.Tensor, bucket_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns ``(valid_mask [bucket_size], num_valid [1] int32)``."""
    qsl = query_start_loc.to(torch.int32)
    num_seqs = req_dist[2].to(torch.int32).clamp(0, qsl.shape[0] - 1)
    qsl_idx = torch.arange(qsl.shape[0], device=qsl.device, dtype=torch.int32)
    num_valid = (qsl * (qsl_idx == num_seqs).to(torch.int32)).sum()
    valid_mask = (
        torch.arange(bucket_size, device=qsl.device, dtype=torch.int32) < num_valid
    )
    return valid_mask, num_valid.reshape(1)


def _valid_tokens(
    query_start_loc: torch.Tensor, req_dist: torch.Tensor, bucket_size: int
) -> torch.Tensor:
    """Returns ``[bucket_size]`` bool mask of valid tokens without ``local_scalar_dense``."""
    return _valid_tokens_and_count(query_start_loc, req_dist, bucket_size)[0]


_MODULE_RANK_BUFFER_MODULES: tuple[str, ...] = (
    "vllm_torchtpu.kernels.experimental.adaptive_fused_moe.vllm_adapter",
    (
        "vllm_torchtpu.models.qwen4_exp.experimental.kernels"
        ".adaptive_fused_moe.vllm_adapter"
    ),
    "vllm_torchtpu.models.qwen4_exp.experimental.moe_decode",
    "vllm_torchtpu.layers.adapter.fused_moe_ep",
    "vllm_torchtpu.layers.adapter.fused_moe_decode",
    "vllm_torchtpu.layers.adapter.moe_tp_decode",
)


_EXPORT_SP_TP_RANK_BUFFER = "_export_sp_tp_rank"


def _register_sp_tp_rank_buffer(model: nn.Module, tp_size: int) -> None:
    """Registers each rank's TP index as a ``[1]`` ``int32`` buffer on ``model``.

    ``sequence_parallel.chunk_rows`` normally calls vLLM's rank-dependent
    ``sequence_parallel_chunk`` op, which bakes rank 0's slice into a single
    SPMD exported StableHLO program. Exposing the rank as a per-rank sharded
    buffer lets ``_spmd_sequence_parallel_chunk`` slice each rank's rows
    identically across all TP shards.
    """
    if tp_size <= 1 or _EXPORT_SP_TP_RANK_BUFFER in dict(model.named_buffers()):
        return
    tp_rank = 0
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            model_parallel_is_initialized,
        )

        if model_parallel_is_initialized():
            tp_rank = int(get_tensor_model_parallel_rank())
    except Exception:
        logger.debug("TP rank lookup unavailable; falling back to module tp_rank")
    if tp_rank == 0:
        for sub in model.modules():
            r = getattr(sub, "tp_rank", None)
            if isinstance(r, int) and r != 0:
                tp_rank = r
                break
    dev: torch.device | str = "cpu"
    for tensor in itertools.chain(model.parameters(), model.buffers()):
        if not tensor.is_meta:
            dev = tensor.device
            break
    model.register_buffer(
        _EXPORT_SP_TP_RANK_BUFFER,
        torch.full((1,), tp_rank, dtype=torch.int32, device=dev),
        persistent=False,
    )


@contextlib.contextmanager
def _spmd_sequence_parallel_chunk(model: nn.Module, tp_size: int) -> Iterator[None]:
    """Replaces ``sequence_parallel.chunk_rows`` with a per-rank buffer slice."""
    if tp_size <= 1 or not hasattr(model, _EXPORT_SP_TP_RANK_BUFFER):
        yield
        return
    from vllm_torchtpu.models.qwen4_exp.experimental import sequence_parallel as sp

    orig = sp.chunk_rows

    def _spmd_chunk_rows(x: torch.Tensor) -> torch.Tensor:
        rank = getattr(model, _EXPORT_SP_TP_RANK_BUFFER)
        return x.unflatten(0, (tp_size, -1)).index_select(0, rank).squeeze(0)

    sp.chunk_rows = _spmd_chunk_rows
    try:
        yield
    finally:
        sp.chunk_rows = orig


@contextlib.contextmanager
def _spmd_shard_argmax_rank(model: nn.Module, tp_size: int) -> Iterator[None]:
    """Replaces ``shard_argmax.local_candidates``'s static ``tp_rank`` int with
    the per-rank sharded ``_export_sp_tp_rank`` buffer for SPMD AOT export."""
    if tp_size <= 1 or not hasattr(model, _EXPORT_SP_TP_RANK_BUFFER):
        yield
        return
    from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode import shard_argmax

    orig = shard_argmax.local_candidates

    def _spmd_local_candidates(
        local_logits: torch.Tensor, _tp_rank: int, org_vocab_size: int
    ) -> torch.Tensor:
        rank = getattr(model, _EXPORT_SP_TP_RANK_BUFFER).to(torch.int64)
        return orig(local_logits, rank, org_vocab_size)  # type: ignore[arg-type]

    shard_argmax.local_candidates = _spmd_local_candidates  # type: ignore[assignment]
    try:
        yield
    finally:
        shard_argmax.local_candidates = orig


@contextlib.contextmanager
def _traced_token_padding_state(
    valid_tokens: torch.Tensor, valid_count: torch.Tensor
) -> Iterator[None]:
    """Binds an in-graph ``TokenPaddingState`` so fused MoE decode and adaptive
    EP MoE mask padded rows without capturing mutable host-updated buffers."""
    from vllm_torchtpu.layers.adapter import token_padding

    prev = token_padding._padding_state
    token_padding.set_padding_state(
        token_padding.TokenPaddingState(
            local_padding_mask=~valid_tokens.to(torch.bool),
            local_valid_tokens=valid_count.to(torch.int32).reshape(1),
        )
    )
    try:
        yield
    finally:
        token_padding.set_padding_state(prev)


def _register_module_rank_buffers(model: nn.Module) -> None:
    """Registers module-global MoE ``_RANK_BUFFER`` tensors as buffers on ``model``.

    Fused EP MoE adapters hold each rank's ``[1, 1]`` (or ``[1, 2]``) ``int32``
    mesh index in a module-level ``_RANK_BUFFER``. Registering those tensors on
    the model exposes them to ``checkpoint.local_tensors``, ``abstract_params``,
    and ``_bind_all_weights`` so lowering passes them as traced arguments instead
    of capturing live device tensors.
    """
    existing_ids = {id(b) for _, b in model.named_buffers()}
    for idx, mod_name in enumerate(_MODULE_RANK_BUFFER_MODULES):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        buf = getattr(mod, "_RANK_BUFFER", None)
        if not isinstance(buf, torch.Tensor) or buf.is_meta:
            continue
        if id(buf) in existing_ids:
            continue
        model.register_buffer(f"_export_rank_buf_{idx}", buf, persistent=False)
        existing_ids.add(id(buf))


@contextlib.contextmanager
def _bind_all_weights(module: nn.Module, weights: Mapping[str, Any]) -> Iterator[None]:
    """Rebinds parameters, buffers, and holder-object tensor refs to traced placeholders."""
    bound: dict[int, torch.Tensor] = {}
    for name, tensor in itertools.chain(
        module.named_parameters(remove_duplicate=False),
        module.named_buffers(remove_duplicate=False),
    ):
        value = weights.get(name)
        if isinstance(value, torch.Tensor):
            bound[id(tensor)] = value
    sub_snapshots: list[
        tuple[nn.Module, dict[str, Any], dict[str, Any], dict[str, Any]]
    ] = []
    restore: list[tuple[Any, str, Any]] = []
    try:
        for sub in module.modules():
            sub_snapshots.append(
                (
                    sub,
                    dict(sub._parameters),
                    dict(sub._buffers),
                    dict(vars(sub)),
                )
            )
            for k, p in list(sub._parameters.items()):
                if p is not None and id(p) in bound:
                    sub._parameters[k] = nn.Parameter(bound[id(p)], requires_grad=False)
            for k, b in list(sub._buffers.items()):
                if b is not None and id(b) in bound:
                    sub._buffers[k] = bound[id(b)]
            for k, v in list(vars(sub).items()):
                if isinstance(v, torch.Tensor) and id(v) in bound:
                    sub.__dict__[k] = bound[id(v)]
                elif isinstance(v, list) and any(
                    isinstance(x, torch.Tensor) and id(x) in bound for x in v
                ):
                    sub.__dict__[k] = [
                        bound.get(id(x), x) if isinstance(x, torch.Tensor) else x
                        for x in v
                    ]
                elif isinstance(v, tuple) and any(
                    isinstance(x, torch.Tensor) and id(x) in bound for x in v
                ):
                    sub.__dict__[k] = tuple(
                        bound.get(id(x), x) if isinstance(x, torch.Tensor) else x
                        for x in v
                    )
                elif not isinstance(v, (nn.Module, torch.Tensor)) and hasattr(
                    v, "__dict__"
                ):
                    for attr, held in list(vars(v).items()):
                        if isinstance(held, torch.Tensor) and id(held) in bound:
                            restore.append((v, attr, held))
                            setattr(v, attr, bound[id(held)])
        for mod_name in _MODULE_RANK_BUFFER_MODULES:
            mod = sys.modules.get(mod_name)
            if mod is None:
                continue
            held = getattr(mod, "_RANK_BUFFER", None)
            if isinstance(held, torch.Tensor) and id(held) in bound:
                restore.append((mod, "_RANK_BUFFER", held))
                mod._RANK_BUFFER = bound[id(held)]
        yield
    finally:
        for holder, attr, held in reversed(restore):
            setattr(holder, attr, held)
        for sub, orig_params, orig_buffers, orig_vars in reversed(sub_snapshots):
            sub._parameters.clear()
            sub._parameters.update(orig_params)
            sub._buffers.clear()
            sub._buffers.update(orig_buffers)
            sub_vars = vars(sub)
            for k in list(sub_vars):
                if k not in orig_vars:
                    del sub_vars[k]
            sub_vars.update(orig_vars)


class _ForwardBranchProxy:
    """Thin proxy presenting an alternate ``forward`` method to ``tpu_lowering``."""

    def __init__(
        self,
        owner: Qwen4ExpExportableLLM,
        fn: Callable[..., tuple[Sequence[Any], ...]],
    ) -> None:
        self._owner = owner
        self._fn = fn

    @property
    def export_config(self) -> api.TextOnlyLLMExportConfig:
        return self._owner.export_config

    def forward(self, *args: Any, **kwargs: Any) -> tuple[Sequence[Any], ...]:
        return self._fn(*args, **kwargs)


class _DraftBranchProxy:
    """Thin proxy presenting an alternate ``mtp_draft`` method to ``tpu_lowering``."""

    def __init__(
        self,
        owner: Qwen4ExpExportableLLM,
        fn: Callable[..., tuple[list[torch.Tensor], torch.Tensor]],
    ) -> None:
        self._owner = owner
        self._fn = fn

    @property
    def export_config(self) -> api.TextOnlyLLMExportConfig:
        return self._owner.export_config

    def mtp_draft(
        self, *args: Any, **kwargs: Any
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        return self._fn(*args, **kwargs)


class Qwen4ExpExportableLLM:
    """Implements ``ExportableTextOnlyLLM`` for ``Qwen4ExpForCausalLM``."""

    def __init__(
        self,
        model: nn.Module,
        export_config: api.TextOnlyLLMExportConfig,
        vllm_config: Any,
        *,
        enable_megakernel: bool = True,
        unified_hybrid_pool: bool = False,
    ) -> None:
        self._model = model
        self._export_config = export_config
        self._vllm_config = vllm_config
        self._enable_megakernel = enable_megakernel
        self._pallas_interpret = False

        backbone = getattr(model, "model", model)
        layers = list(getattr(backbone, "layers", ()))
        self._qsa_layer_ids = [
            i
            for i, ly in enumerate(layers)
            if getattr(ly, "layer_type", "") == "full_attention"
        ]
        self._gdn_layer_ids = [
            i
            for i, ly in enumerate(layers)
            if getattr(ly, "layer_type", "") == "linear_attention"
        ]
        self._ple_layer_ids = [
            i for i, ly in enumerate(layers) if getattr(ly, "ple", None) is not None
        ]
        self._hc_count = int(getattr(backbone, "hc_count", 4))
        self._unified_hybrid_pool = bool(
            unified_hybrid_pool or export_config.recurrent_pages_per_slot is not None
        )
        (
            self._main_kv_dcp,
            self._compressed_dcp,
            self._mtp_kv_dcp,
            self._xreq_prefetch,
        ) = _resolve_dcp_config(
            tp_size=export_config.tensor_parallel_size,
            unified_hybrid_pool=self._unified_hybrid_pool,
        )
        self._mtp_draft = getattr(model, universal_adapter.MTP_DRAFT_ATTR, None)
        self._has_mtp = (
            export_config.speculative_config is not None
            and export_config.speculative_config.get("method") == "mtp"
            and self._mtp_draft is not None
        )
        self._mtp_shared_selection, self._mtp_main_kv_only = (
            _resolve_mtp_shared_selection_config(
                has_mtp=self._has_mtp,
                unified_hybrid_pool=self._unified_hybrid_pool,
                mtp_kv_dcp=self._mtp_kv_dcp,
            )
        )
        last_qsa_attn = (
            getattr(layers[self._qsa_layer_ids[-1]], "self_attn", None)
            if self._qsa_layer_ids and self._qsa_layer_ids[-1] < len(layers)
            else None
        )
        self._qsa_token_topk = int(getattr(last_qsa_attn, "token_topk", 2048))
        self._qsa_compress_ratio = int(
            getattr(last_qsa_attn, "compress_ratio", qwen4_exp_pool.COMPRESS_RATIO)
        )
        self._qsa_budget = self._qsa_token_topk // self._qsa_compress_ratio
        self._layout = qwen4_exp_pool.Qwen4ExpPoolLayout(
            block_tokens=export_config.block_size,
            n_qsa=len(self._qsa_layer_ids),
            n_gdn=len(self._gdn_layer_ids),
            main_kv_dcp=self._main_kv_dcp,
            compressed_dcp=self._compressed_dcp,
            mtp_kv_dcp=self._mtp_kv_dcp,
            mtp_main_kv_only=self._mtp_main_kv_only,
        )
        self._use_unified_mtp_pool = (
            self._unified_hybrid_pool
            and self._layout.nb == qwen4_exp_pool.MANAGER_BLOCKS
        )
        if self._unified_hybrid_pool:
            pages_per_slot = self._layout.pages_per_slot
            if (
                export_config.recurrent_pages_per_slot is not None
                and export_config.recurrent_pages_per_slot != pages_per_slot
            ):
                raise ValueError(
                    "export_config.recurrent_pages_per_slot "
                    f"({export_config.recurrent_pages_per_slot}) != "
                    f"layout.pages_per_slot ({pages_per_slot})"
                )
            self._export_config = dataclasses.replace(
                export_config,
                block_size=self._layout.logical_block_tokens,
                recurrent_pages_per_slot=pages_per_slot,
            )
        if self._has_mtp:
            backbone.emit_mtp_hidden = True

        self._segments: nn.Module | None = None
        self._whole: nn.Module | None = None
        self._mk_draft: Any = None
        self._mtp_tail: nn.Module | None = None
        self._mesh: Any = None
        self._weight_aliases: dict[str, str] = {}
        # Configure DCP-2 (or DCP-1 fallback) consistently on both the model
        # plan and every QSA layer (prefill, whole-step megakernel, MTP).
        # Under DCP-2, each logical block-table entry covers 2 * 512 = 1024
        # tokens (512 physical rows per rank) across main KV, compressed K, and
        # MTP KV, and xreq_prefetch=2 is safe because DCP-2 suppresses bit 0
        # above 48 rows. Under DCP-1, xreq_prefetch stays 0 to avoid b64 SMEM
        # overflow.
        if layers:
            try:
                from vllm_torchtpu.models.qwen4_exp.experimental import (
                    plan as qwen4_plan,
                )

                qwen4_plan._features["VLLM_TPU_QSA_MAIN_KV_DCP"] = (
                    self._main_kv_dcp if self._main_kv_dcp > 1 else 0
                )
                qwen4_plan._features["VLLM_TPU_QSA_COMPRESSED_DCP"] = (
                    self._compressed_dcp
                )
                qwen4_plan._features["VLLM_TPU_QSA_MTP_KV_DCP"] = self._mtp_kv_dcp
                qwen4_plan._features["VLLM_TPU_MK_QSA_XREQ_PREFETCH"] = (
                    self._xreq_prefetch
                )
                if self._compressed_dcp or self._mtp_shared_selection:
                    qwen4_plan._features["VLLM_TPU_QSA_DRAFT_SHARED_SELECTION"] = True
                if self._has_mtp:
                    qwen4_plan._features["VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY"] = (
                        self._mtp_main_kv_only
                    )
                qwen4_plan._features["MOE_FUSED_EP_SORTED_GATHER"] = True
                qwen4_plan.configure_kernels(import_all=False)
            except Exception:
                pass
            for idx in self._qsa_layer_ids:
                attn = getattr(layers[idx], "self_attn", None)
                if attn is not None:
                    _configure_attn_dcp(attn, self._main_kv_dcp)
            if self._mtp_draft is not None:
                mtp_backbone = getattr(self._mtp_draft, "model", None)
                mtp_dcp = self._main_kv_dcp if self._mtp_kv_dcp else 1
                for ly in getattr(mtp_backbone, "layers", ()):
                    attn = getattr(ly, "self_attn", None)
                    if attn is not None:
                        _configure_attn_dcp(attn, mtp_dcp)
        if enable_megakernel and len(layers) == 48:
            self._maybe_attach_megakernel()
        self._finalize_ple_weights()
        if layers:
            self._arm_decode_fast_paths()
        _register_module_rank_buffers(self._model)
        _register_sp_tp_rank_buffer(
            self._model, self._export_config.tensor_parallel_size
        )

    def _arm_decode_fast_paths(self) -> None:
        """Arms post-load decode fast paths matching vLLM's live Qwen4Exp runner:

        1. ``moe_decode.arm_model`` on target (with in-kernel padding mask) and
           MTP draft so buckets above ``wholerows`` (e.g. 96, 128, 256) run the
           fused Pallas MoE decode kernel instead of unfused GMM MoE + AR.
        2. ``tpu_communicator.install_model_all_reduce`` so BF16 TP all-reduces
           at ``<= VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS`` use one-shot all-gather.
        3. ``shard_argmax.attach_fp8_head`` on the MTP draft model so non-MK
           draft steps run FP8 vocab-sharded argmax instead of full logits gather.
        """
        from vllm_torchtpu.layers.adapter import token_padding
        from vllm_torchtpu.models.qwen4_exp.experimental import (
            moe_decode,
        )
        from vllm_torchtpu.models.qwen4_exp.experimental import (
            plan as qwen4_plan,
        )

        dev: torch.device | str = "cpu"
        for tensor in itertools.chain(self._model.parameters(), self._model.buffers()):
            if not tensor.is_meta:
                dev = tensor.device
                break

        padding_mask = bool(
            qwen4_plan.value("FUSED_MOE_DECODE_KERNEL_PADDING_MASK")
            if qwen4_plan._bound is not None
            else _DEFAULT_MK_ENV.get("FUSED_MOE_DECODE_KERNEL_PADDING_MASK") == "1"
        )
        # Provide a temporary TokenPaddingState during arm_model so
        # _padding_mask_declined() accepts in-kernel padding mask; each traced
        # forward supplies the live in-graph state via _traced_token_padding_state.
        prev_padding = token_padding._padding_state
        if padding_mask and prev_padding is None:
            token_padding.set_padding_state(
                token_padding.TokenPaddingState(
                    local_padding_mask=torch.zeros(1, dtype=torch.bool, device=dev),
                    local_valid_tokens=torch.zeros(1, dtype=torch.int32, device=dev),
                )
            )
        try:
            moe_decode.arm_model(self._model, "target model", padding_mask=padding_mask)
            if self._has_mtp and self._mtp_draft is not None:
                moe_decode.arm_model(self._mtp_draft, "draft model")
        finally:
            token_padding.set_padding_state(prev_padding)

        try:
            from vllm.distributed import model_parallel_is_initialized

            mp_ready = bool(model_parallel_is_initialized())
        except Exception:
            mp_ready = False
        if mp_ready:
            from vllm_torchtpu.distributed import tpu_communicator

            tpu_communicator.install_model_all_reduce(
                self._model, self._vllm_config, torch.device(dev)
            )

        if self._has_mtp and self._mtp_draft is not None:
            fp8_head = bool(
                qwen4_plan.value("VLLM_TPU_DRAFT_LM_HEAD_FP8")
                if qwen4_plan._bound is not None
                else _DEFAULT_MK_ENV.get("VLLM_TPU_DRAFT_LM_HEAD_FP8") == "1"
            )
            if fp8_head:
                from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode import (
                    shard_argmax,
                )

                shard_argmax.attach_fp8_head(self._mtp_draft)

    @property
    def model(self) -> nn.Module:
        return self._model

    @property
    def vllm_config(self) -> Any:
        return self._vllm_config

    @property
    def pallas_interpret(self) -> bool:
        return self._pallas_interpret

    @property
    def export_config(self) -> api.TextOnlyLLMExportConfig:
        return self._export_config

    @trace("export.fit_num_blocks")
    def fit_num_blocks_to_hbm(
        self,
        gpu_memory_utilization: float,
        kv_cache_memory_bytes: int | None = None,
        devices: Sequence[Any] | None = None,
        rvllm_runtime_reserve_bytes: int = (
            universal_adapter.DEFAULT_RVLLM_RUNTIME_RESERVE_BYTES
        ),
    ) -> int:
        """Sets `num_blocks` to the blocks that fit this rank's HBM budget."""
        fitted, self._export_config = universal_adapter.fit_num_blocks_to_hbm_budget(
            self._export_config,
            self._state_bytes,
            gpu_memory_utilization,
            kv_cache_memory_bytes=kv_cache_memory_bytes,
            devices=devices,
            rvllm_runtime_reserve_bytes=rvllm_runtime_reserve_bytes,
        )
        return fitted

    def _state_bytes(self, num_blocks: int) -> int:
        """Bytes of this rank's state tensors when exported with `num_blocks`."""
        saved = self._export_config
        self._export_config = dataclasses.replace(saved, num_blocks=num_blocks)
        try:
            states = list(self.abstract_states())
            if self._has_mtp:
                states += self.mtp_abstract_states()
            return sum(
                math.prod(s.shape) * tpu_lowering.torch_dtype(s.dtype).itemsize
                for s in states
            )
        finally:
            self._export_config = saved

    # ------------------------------------------------------------------ megakernel setup
    def _maybe_attach_megakernel(self) -> None:
        """Attaches Qwen38Segments (head 0..2), Qwen38WholeStep (L=45), and Qwen38Draft."""
        apply_default_mk_env()
        try:
            from torch_tpu._internal.pallas import get_pallas_mesh

            from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models import (
                qwen38,
            )
            from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_driver import (
                Qwen38Segments,
            )
            from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_wholestep import (
                Qwen38WholeStep,
            )
        except Exception:
            logger.warning(
                "Qwen4Exp megakernel attachment skipped due to import/init error",
                exc_info=True,
            )
            return

        tp = self._export_config.tensor_parallel_size
        self._mesh = get_pallas_mesh(axis_names=("tp",))
        if int(self._mesh.devices.size) != tp:
            logger.warning(
                "Qwen4Exp megakernel skipped: pallas mesh size %d != tp %d",
                int(self._mesh.devices.size),
                tp,
            )
            return
        cfg = self._vllm_config.model_config.hf_text_config
        g = qwen38.FULL
        mk_max_rows = min(
            _WHOLESTEP_MAX_ROWS, self._export_config.max_num_seqs * _T_VERIFY
        )
        mk_buckets = tuple(
            b
            for b in self._export_config.token_buckets
            if 0 < b <= mk_max_rows and b % _T_VERIFY == 0
        )
        if not mk_buckets:
            return

        backbone = getattr(self._model, "model", self._model)
        layers = getattr(backbone, "layers", ())
        first_qsa_attn = (
            getattr(layers[self._qsa_layer_ids[0]], "self_attn", None)
            if self._qsa_layer_ids and self._qsa_layer_ids[0] < len(layers)
            else None
        )
        budget, max_groups = _wholestep_qsa_budget_and_max_groups(
            cfg,
            max_model_len=self._export_config.max_model_len,
            qsa_attn=first_qsa_attn,
        )

        from vllm_torchtpu.models.qwen4_exp.experimental import plan as qwen4_plan
        from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import (
            options as mk_options,
        )
        from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
            qwen38_wholestep_call,
        )

        # Push plan features into megakernel.options now that it is imported,
        # including options present in variants/options.py but omitted from
        # plan.KERNEL_OPTIONS.
        qwen4_plan.configure_kernels(import_all=False)
        mk_options.configure(
            VLLM_TPU_MK_BUCKET_TUNE_WIDE=bool(
                qwen4_plan._features.get("VLLM_TPU_MK_BUCKET_TUNE_WIDE", False)
            ),
            VLLM_TPU_MK_QSA_THR_FAST=str(
                qwen4_plan._features.get("VLLM_TPU_MK_QSA_THR_FAST", "0")
            ),
        )

        raw_mk = os.environ.get("VLLM_TPU_MEGAKERNEL", "")
        mk_parts = set(raw_mk.split(","))
        if "wholeshard=1" in mk_parts:
            qwen38_wholestep_call.SHARD_INDEX = True
        if "wholeunion=1" in mk_parts:
            qwen38_wholestep_call.UNION_ATTN = True
        if "wholephys=1" in mk_parts:
            qwen38_wholestep_call.UNION_PHYS = True
        if "wholeloop=1" in mk_parts:
            qwen38_wholestep_call.LOOP_REQUESTS = True
        if "wholekeylanes=128" in mk_parts:
            qwen38_wholestep_call.KEY_LANES = 128
        if "wholekeyslots=auto" in mk_parts and not self._compressed_dcp:
            qwen38_wholestep_call.KEY_SLOTS = qwen38_wholestep_call.KEY_SLOTS_AUTO
        else:
            qwen38_wholestep_call.KEY_SLOTS = 2

        # Bind a tiny dummy pool before constructing Qwen38WholeStep so every
        # QSA layer populates `_select_keywords` (norm_eps, rotary_dim, etc.).
        dev = next(self._model.parameters()).device
        dummy_qsa = torch.empty(
            (4, qwen4_exp_pool.KB, *qwen4_exp_pool.ROW_SHAPE),
            dtype=torch.float8_e4m3fn,
            device=dev,
        )
        dummy_state = torch.empty(
            (4, qwen4_exp_pool.KB, *qwen4_exp_pool.ROW_SHAPE),
            dtype=torch.float8_e4m3fn,
            device=dev,
        )
        self._bind_pools_for_layers(dummy_qsa, dummy_state)

        self._segments = Qwen38Segments(
            self._model,
            g,
            self._mesh,
            mk_buckets,
            head=True,
        )
        self._whole = Qwen38WholeStep(
            self._model,
            g,
            self._mesh,
            mk_buckets,
            budget=budget,
            max_groups=max_groups,
            write=True,
            tag="whole_export",
            hold="buffer",
            emit_last_selection=self._mtp_shared_selection,
        )
        # Register as submodules so checkpoint.local_tensors / abstract_params pick up
        # all packed megakernel operands automatically.
        self._model._export_mk_segments = self._segments
        self._model._export_mk_whole = self._whole

        if self._has_mtp and self._mtp_draft is not None:
            from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
                qwen38_gdn_state,
            )

            mtp_attn = self._mtp_draft.model.layers[0].self_attn
            mtp_attn.main_cache_name = mtp_attn.prefix
            mtp_attn.compressed_cache_name = mtp_attn.prefix + ".compressed_k"
            mtp_pool_rows = (
                qwen4_exp_pool.KB * qwen4_exp_pool.MANAGER_BLOCKS
                if self._use_unified_mtp_pool
                else qwen4_exp_pool.KB
            )
            dummy_pool = torch.empty(
                (4, mtp_pool_rows, *qwen4_exp_pool.ROW_SHAPE),
                dtype=torch.float8_e4m3fn,
                device=mtp_attn.k_norm.weight.device,
            )
            mtp_pool_layout = qwen38_gdn_state.Qwen38GdnPoolLayout(
                pool_shape=tuple(int(d) for d in dummy_pool.shape),
                pool_dtype="float8_e4m3fn",
            )
            use_mk_draft = (
                bool(mk_options.VLLM_TPU_MK_DRAFT) or "mkdraft=1" in mk_parts
            ) and "mkdraft=0" not in mk_parts
            if use_mk_draft:
                from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (  # noqa: E501
                    qwen38_draft,
                )

                norm_eps = float(mtp_attn.q_norm.variance_epsilon)
                rotary_dim = int(getattr(mtp_attn, "rotary_dim", 64))
                self._mk_draft = qwen38_draft.MkDraft(
                    self._mtp_draft,
                    g,
                    self._mesh,
                    mtp_pool_layout,
                    dummy_pool,
                    budget=budget,
                    max_groups=max_groups,
                    norm_eps=norm_eps,
                    rotary_dim=rotary_dim,
                )
                self._mtp_draft.model.mk_draft = self._mk_draft
            if "mtp=1" in mk_parts and not self._mtp_kv_dcp:
                from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (  # noqa: E501
                    qwen38_driver,
                    qwen38_mtp_tail,
                )

                # Disable main-KV-only loop mode only when no shared target
                # selection is wired to the exported draft subgraph.
                if (
                    not self._mtp_shared_selection
                    and getattr(mtp_attn, "_selection_source", None) is None
                ):
                    qwen4_plan._features["VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY"] = False
                    qwen4_plan.configure_kernels(import_all=False)
                chunk = min(max(mk_buckets), _WHOLESTEP_MAX_ROWS)
                tail_kind = qwen38_mtp_tail.MtpTailKind(
                    self._mesh,
                    g,
                    mtp_pool_layout,
                    True,
                    chunk,
                )
                greedy_kind = None
                if "mtpgreedy=1" in mk_parts:
                    lm = self._mtp_draft.lm_head
                    lp = self._mtp_draft.logits_processor
                    vocab_shard = int(lm.weight.shape[0])
                    org_vocab = int(
                        getattr(lm, "org_vocab_size", vocab_shard * tp)
                        or vocab_shard * tp
                    )
                    if (
                        vocab_shard * tp == org_vocab
                        and getattr(lp, "soft_cap", None) is None
                        and getattr(lp, "scale", 1.0) == 1.0
                    ):
                        greedy_kind = qwen38_mtp_tail.MtpTailKind(
                            self._mesh,
                            g,
                            mtp_pool_layout,
                            True,
                            chunk,
                            tail=dict(
                                vocab_shard=vocab_shard,
                                fp8=mk_options.VLLM_TPU_DRAFT_LM_HEAD_FP8,
                            ),
                        )
                self._mtp_tail = qwen38_driver.MtpTail(
                    self._mtp_draft,
                    g,
                    self._mesh,
                    tail_kind,
                    mk_buckets,
                    greedy_kind,
                )
                self._mtp_draft.model.mk_tail = self._mtp_tail

    # ------------------------------------------------------------------ contract metadata
    def compile_env(self) -> dict[str, bool]:
        return dict(QWEN4_EXP_COMPILE_ENV)

    def libtpu_init_args(self) -> tuple[str, ...]:
        return QWEN4_EXP_LIBTPU_INIT_ARGS

    def device_assignment(self) -> list[int] | None:
        if self._mesh is None:
            return None
        return [int(d.id) for d in self._mesh.devices.flat]

    def req_dist_len(self) -> int:
        return 6

    def extra_user_inputs(self) -> list[tuple[str, tuple[int, ...]]]:
        cfg = self._export_config
        if self._unified_hybrid_pool:
            pages = self._layout.pages_per_slot
            extras: list[tuple[str, tuple[int, ...]]] = [
                ("mamba_state_blocks", (cfg.max_num_seqs, pages)),
            ]
            if cfg.recurrent_window > 1:
                extras += [
                    (
                        "mamba_ckpt_blocks",
                        (cfg.max_num_seqs, cfg.recurrent_window, pages),
                    ),
                    ("mamba_slot_read_offsets", (cfg.num_blocks,)),
                ]
            return extras
        extras = [
            ("mamba_state_indices", (cfg.max_num_seqs,)),
        ]
        if cfg.recurrent_window > 1:
            extras += [
                ("mamba_ckpt_indices", (cfg.max_num_seqs, cfg.recurrent_window)),
                ("mamba_slot_read_offsets", (cfg.num_state_slots,)),
            ]
        return extras

    def forward_extra_outputs(
        self,
    ) -> list[tuple[str, int] | tuple[str, int, str]]:
        if not self._has_mtp:
            return []
        outs: list[tuple[str, int] | tuple[str, int, str]] = [
            ("aux_hidden_states", self._hc_count * self._export_config.hidden_size),
        ]
        if self._mtp_shared_selection:
            outs.append(("qsa_last_selection", self._qsa_budget, "i32"))
        return outs

    def drafter_intermediates(self) -> tuple[str, ...]:
        if self._has_mtp:
            if self._mtp_shared_selection:
                return ("aux_hidden_states", "qsa_last_selection")
            return ("aux_hidden_states",)
        return ("hidden_states",)

    def abstract_params(self) -> Mapping[str, api.ShapeDtypeStruct]:
        """All model, megakernel, and MTP parameters/buffers deduplicated by storage id."""
        seen_ids: dict[int, str] = {}
        self._weight_aliases = {}
        out: dict[str, api.ShapeDtypeStruct] = {}

        tp = self._export_config.tensor_parallel_size

        def _add(name: str, tensor: torch.Tensor) -> None:
            if tensor.is_meta:
                return
            tid = id(tensor)
            if tid in seen_ids:
                # Aliased tensor (e.g. routed experts shared between layer path and
                # megakernel): keep one slot in HBM / serving_checkpoint and rebind
                # the alias to the same traced placeholder during lowering.
                self._weight_aliases[name] = seen_ids[tid]
                return
            seen_ids[tid] = name
            shape = tuple(int(d) for d in tensor.shape)
            # Shard every non-scalar tensor along axis 0 across the TP mesh so
            # checkpoint saving/loading preserves each rank's exact local shard
            # (megakernel packed weights, PLE tables, per-rank index buffers,
            # TP-sharded parameters) without broadcasting rank 0 over ranks 1..tp-1.
            sharding: list[str | None] | None = None
            if tp > 1:
                sharding = (
                    ["model", *([None] * (len(shape) - 1))] if shape else ["model"]
                )
            out[name] = api.ShapeDtypeStruct(
                shape,
                tpu_lowering.dtype_name(tensor.dtype),
                sharding=sharding,
            )

        for name, param in self._model.named_parameters():
            if not name.startswith("_mtp_draft."):
                _add(name, param)
        for name, buf in self._model.named_buffers():
            if not name.startswith("_mtp_draft."):
                _add(name, buf)
        for name, tensor in universal_adapter.mtp_draft_tensors(self._model).items():
            _add(name, tensor)
        return out

    def _expand_aliases(self, weights: Mapping[str, Any]) -> dict[str, Any]:
        if not self._weight_aliases:
            return dict(weights)
        expanded = dict(weights)
        for alias, canon in self._weight_aliases.items():
            if canon in weights:
                expanded[alias] = weights[canon]
        return expanded

    def abstract_states(self) -> list[api.ShapeDtypeStruct]:
        """Unified ``[unified_pool, ngram_pool]`` or legacy 3-pool state specs."""
        cfg = self._export_config
        sharding = [None, "model", None, None, None, None]
        if self._unified_hybrid_pool:
            return [
                api.ShapeDtypeStruct(
                    self._layout.qsa_shape(cfg.num_blocks),
                    "f8E4M3FN",
                    sharding=sharding,
                ),
                api.ShapeDtypeStruct(
                    self._layout.ngram_shape(cfg.num_blocks),
                    "i32",
                    sharding=[None, None],
                ),
            ]
        return [
            api.ShapeDtypeStruct(
                self._layout.qsa_shape(cfg.num_blocks),
                "f8E4M3FN",
                sharding=sharding,
            ),
            api.ShapeDtypeStruct(
                self._layout.state_shape(cfg.num_state_slots),
                "f8E4M3FN",
                sharding=sharding,
            ),
            api.ShapeDtypeStruct(
                self._layout.ngram_shape(cfg.num_state_slots),
                "i32",
                sharding=[None, None],
            ),
        ]

    def mtp_abstract_states(self) -> list[api.ShapeDtypeStruct]:
        """Single paged ``mtp_pool`` holding MTP main KV, compressed K, and ring."""
        cfg = self._export_config
        return [
            api.ShapeDtypeStruct(
                self._layout.mtp_shape(cfg.num_blocks),
                "f8E4M3FN",
                sharding=[None, "model", None, None, None, None],
            )
        ]

    # ------------------------------------------------------------------ case composition
    def forward_case_variants(
        self, bucket_size: int
    ) -> tuple[Callable[..., torch.Tensor], list[Any]] | None:
        """Composes ``[layer_fallback, megakernel]`` for small verify buckets."""
        mk_max_rows = min(
            _WHOLESTEP_MAX_ROWS, self._export_config.max_num_seqs * _T_VERIFY
        )
        if (
            self._whole is None
            or self._segments is None
            or bucket_size > mk_max_rows
            or bucket_size % _T_VERIFY != 0
            or self._export_config.recurrent_window < _T_VERIFY
        ):
            return None
        max_cap = self._export_config.max_model_len

        def _selector(
            _input_ids: torch.Tensor,
            _positions: torch.Tensor,
            kv_lens: torch.Tensor,
            _block_tables: torch.Tensor,
            query_start_loc: torch.Tensor,
            _req_dist: torch.Tensor,
        ) -> torch.Tensor:
            return qwen4_exp_pool.wholestep_eligible(
                query_start_loc,
                kv_lens,
                bucket_size=bucket_size,
                max_cap=max_cap,
                t_verify=_T_VERIFY,
            )

        return (
            _selector,
            [
                _ForwardBranchProxy(self, self._forward_layers),
                _ForwardBranchProxy(self, self._forward_megakernel),
            ],
        )

    def draft_case_variants(
        self, bucket_size: int
    ) -> tuple[Callable[..., torch.Tensor], list[Any]] | None:
        """Composes ``[layer_fallback, verify_fast_path]`` for small verify buckets."""
        mk_max_rows = min(
            _WHOLESTEP_MAX_ROWS, self._export_config.max_num_seqs * _T_VERIFY
        )
        if (
            (self._mk_draft is None and self._mtp_tail is None)
            or bucket_size > mk_max_rows
            or bucket_size % _T_VERIFY != 0
        ):
            return None
        max_cap = self._export_config.max_model_len

        def _selector(
            _input_ids: torch.Tensor,
            _positions: torch.Tensor,
            kv_lens: torch.Tensor,
            _block_tables: torch.Tensor,
            query_start_loc: torch.Tensor,
            _req_dist: torch.Tensor,
            *_extra: torch.Tensor,
        ) -> torch.Tensor:
            return qwen4_exp_pool.wholestep_eligible(
                query_start_loc,
                kv_lens,
                bucket_size=bucket_size,
                max_cap=max_cap,
                t_verify=_T_VERIFY,
            )

        return (
            _selector,
            [
                _DraftBranchProxy(self, self._mtp_draft_layers),
                _DraftBranchProxy(self, self._mtp_draft_megakernel),
            ],
        )

    # ------------------------------------------------------------------ forward helpers
    def _build_attn_metadata(
        self,
        *,
        positions: torch.Tensor,
        block_tables: torch.Tensor,
        kv_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        req_dist: torch.Tensor,
        mamba_state_indices: torch.Tensor | None = None,
        mamba_ckpt_indices: torch.Tensor | None = None,
        mamba_state_blocks: torch.Tensor | None = None,
        mamba_ckpt_blocks: torch.Tensor | None = None,
        mamba_slot_read_offsets: torch.Tensor | None = None,
    ) -> dict[str, AttentionMetadata]:
        cfg = self._export_config
        pages_per_seq = max(
            1, (cfg.max_model_len + cfg.block_size - 1) // cfg.block_size
        )
        bt_2d = block_tables.reshape(cfg.max_num_seqs, pages_per_seq)
        attn_rd = req_dist[:3]
        mamba_rd = req_dist[3:6]
        qsl = query_start_loc.to(torch.int32)
        # Runtime kv_lens is already total seq_lens = context_len + query_len.
        seq_lens, _ = _step_seq_and_context_lens(kv_lens, qsl)
        # Expand per-page (unified) or per-slot (legacy) read offsets so
        # indexing by physical GDN or PLE manager block resolves back to the
        # page's or slot's accepted checkpoint offset.
        expand_factor = (
            self._layout.mb_per_page
            if self._unified_hybrid_pool
            else self._layout.slot_mb
        )
        gdn_read_offsets = (
            mamba_slot_read_offsets.to(torch.int32)
            .unsqueeze(1)
            .expand(-1, expand_factor)
            .reshape(-1)
            if mamba_slot_read_offsets is not None
            else None
        )
        ple_read_offsets = gdn_read_offsets

        backbone = self._model.model
        layers = list(backbone.layers)
        md: dict[str, AttentionMetadata] = {}

        for o, idx in enumerate(self._qsa_layer_ids):
            attn = layers[idx].self_attn
            if self._unified_hybrid_pool:
                assert mamba_state_blocks is not None
                ring_bt = self._layout.unified_ring_ids(mamba_state_blocks, o).reshape(
                    -1
                )
            else:
                assert mamba_state_indices is not None
                ring_bt = self._layout.ring_ids(mamba_state_indices, o).reshape(-1)
            md[attn.prefix + ".raw_ring"] = AttentionMetadata(
                input_positions=positions,
                block_tables=ring_bt,
            )
            md[attn.main_cache_name] = AttentionMetadata(
                input_positions=positions,
                block_tables=(
                    self._layout.unified_main_table(bt_2d, o)
                    if self._unified_hybrid_pool
                    else self._layout.main_table(bt_2d, o)
                ).reshape(-1),
            )
            md[attn.compressed_cache_name] = AttentionMetadata(
                input_positions=positions,
                block_tables=(
                    self._layout.unified_comp_table(bt_2d, o)
                    if self._unified_hybrid_pool
                    else self._layout.comp_table(bt_2d, o)
                ).reshape(-1),
            )

        for l_idx, idx in enumerate(self._gdn_layer_ids):
            gdn = layers[idx].linear_attn
            if self._unified_hybrid_pool:
                assert mamba_state_blocks is not None
                gdn_si = self._layout.unified_gdn_state_blocks(
                    mamba_state_blocks, l_idx
                )
                gdn_ck = (
                    self._layout.unified_gdn_state_blocks(mamba_ckpt_blocks, l_idx)
                    if mamba_ckpt_blocks is not None
                    else None
                )
            else:
                assert mamba_state_indices is not None
                gdn_si = self._layout.gdn_state_blocks(mamba_state_indices, l_idx)
                gdn_ck = (
                    self._layout.gdn_state_blocks(mamba_ckpt_indices, l_idx)
                    if mamba_ckpt_indices is not None
                    else None
                )
            md[gdn.prefix] = AttentionMetadata(
                input_positions=positions,
                query_start_loc=qsl,
                seq_lens=seq_lens,
                request_distribution=attn_rd,
                mamba_request_distribution=mamba_rd,
                mamba_state_indices=gdn_si,
                mamba_ckpt_indices=gdn_ck,
                mamba_slot_read_offsets=gdn_read_offsets,
            )

        for idx in self._ple_layer_ids:
            ple = layers[idx].ple
            if self._unified_hybrid_pool:
                assert mamba_state_blocks is not None
                ple_si = self._layout.unified_ple_block_ids(mamba_state_blocks)
                ple_ck = (
                    self._layout.unified_ple_block_ids(mamba_ckpt_blocks)
                    if mamba_ckpt_blocks is not None
                    else None
                )
            else:
                assert mamba_state_indices is not None
                ple_si = self._layout.ple_block_ids(mamba_state_indices)
                ple_ck = (
                    self._layout.ple_block_ids(mamba_ckpt_indices)
                    if mamba_ckpt_indices is not None
                    else None
                )
            md[ple.prefix] = AttentionMetadata(
                input_positions=positions,
                query_start_loc=qsl,
                seq_lens=seq_lens,
                request_distribution=attn_rd,
                mamba_request_distribution=mamba_rd,
                mamba_state_indices=ple_si,
                mamba_ckpt_indices=ple_ck,
                mamba_slot_read_offsets=ple_read_offsets,
            )

        return md

    def _finalize_ple_weights(self) -> None:
        """Finalizes PLE storage weights eagerly outside FX tracing."""
        backbone = getattr(self._model, "model", self._model)
        layers = getattr(backbone, "layers", ())
        for idx in self._ple_layer_ids:
            if idx >= len(layers):
                continue
            ple = getattr(layers[idx], "ple", None)
            if ple is None or getattr(ple, "_finalized", True):
                continue
            if hasattr(ple, "storage") and not getattr(ple.storage, "_finalized", True):
                if not getattr(ple.storage, "_owned_ranges", None):
                    ple.storage._owned_ranges = [
                        (0, ple.storage.shard_indices.num_org_elements)
                    ]
                ple.storage.finalize_weights()
            ple._finalized = True

    def _bind_pools_for_layers(
        self,
        qsa_pool_view: torch.Tensor,
        state_kb_view: torch.Tensor,
        state_mb_view: torch.Tensor | None = None,
    ) -> None:
        if state_mb_view is None:
            state_mb_view = self._layout.manager_view(state_kb_view)
        backbone = self._model.model
        layers = list(backbone.layers)
        for o, idx in enumerate(self._qsa_layer_ids):
            attn = layers[idx].self_attn
            attn.bind_pool(
                qsa_pool_view,
                compressed_owner=(
                    f"comp_{self._layout.comp_region(o)}",
                    self._layout.comp_slot(o),
                ),
                main_owner=(
                    f"pair_{self._layout.main_region(o)}",
                    self._layout.main_slot(o),
                ),
                ring_pool=None if self._unified_hybrid_pool else state_kb_view,
            )
        for idx in self._gdn_layer_ids:
            layers[idx].linear_attn.kv_cache = (state_mb_view,)
        for idx in self._ple_layer_ids:
            ple = layers[idx].ple
            if not getattr(ple, "_finalized", True):
                if hasattr(ple, "storage") and not getattr(
                    ple.storage, "_finalized", True
                ):
                    if not getattr(ple.storage, "_owned_ranges", None):
                        ple.storage._owned_ranges = [
                            (0, ple.storage.shard_indices.num_org_elements)
                        ]
                    ple.storage.finalize_weights()
                ple._finalized = True
            ple.bind_pool(state_mb_view)

    def _select_backbone_mode(self, num_tokens: int) -> tuple[bool, bool]:
        """Returns ``(sequence_parallel, replicated_token_shard)`` matching
        ``Qwen4ExpForCausalLM.forward``'s ``model_sp`` / ``model_rp`` router."""
        model_sp = getattr(self._model, "model_sp", None)
        model_rp = getattr(self._model, "model_rp", None)
        if model_sp is None and model_rp is None:
            return False, False
        from vllm_torchtpu.compilation import bucket_filter

        if model_sp is not None and bucket_filter.module_serves(model_sp, num_tokens):
            return True, False
        if model_rp is not None and bucket_filter.module_serves(model_rp, num_tokens):
            return False, True
        return False, False

    def _forward_layers(
        self,
        weights: Mapping[str, Any],
        kv_caches: Sequence[Any],
        *,
        input_ids: Any,
        positions: Any,
        kv_lens: Any,
        block_tables: Any,
        query_start_loc: Any,
        req_dist: Any,
        mamba_state_indices: Any = None,
        mamba_ckpt_indices: Any = None,
        mamba_state_blocks: Any = None,
        mamba_ckpt_blocks: Any = None,
        mamba_slot_read_offsets: Any = None,
    ) -> tuple[Any, ...]:
        from vllm.forward_context import set_forward_context

        _, context_lens = _step_seq_and_context_lens(kv_lens, query_start_loc)
        valid_tokens, valid_count = _valid_tokens_and_count(
            query_start_loc, req_dist, int(input_ids.shape[0])
        )
        if self._unified_hybrid_pool:
            qsa_pool, ngram_pool = kv_caches[0], kv_caches[1]
            state_pool = qsa_pool
            ngram_context = qwen4_exp_pool.read_ngram_context_unified(
                ngram_pool,
                mamba_state_blocks,
                context_lens,
                mamba_ckpt_blocks,
                mamba_slot_read_offsets,
            )
            qsa_view = self._layout.manager_view(qsa_pool)
            state_view = qsa_view
            state_slots = mamba_state_blocks[..., 0]
        else:
            qsa_pool, state_pool, ngram_pool = kv_caches[0], kv_caches[1], kv_caches[2]
            ngram_context = qwen4_exp_pool.read_ngram_context(
                ngram_pool,
                mamba_state_indices,
                context_lens,
                mamba_ckpt_indices,
                mamba_slot_read_offsets,
            )
            qsa_view = self._layout.kernel_view(qsa_pool)
            state_view = self._layout.kernel_view(state_pool)
            state_slots = mamba_state_indices
        self._bind_pools_for_layers(
            qsa_view,
            state_view,
            state_mb_view=qsa_view if self._unified_hybrid_pool else None,
        )
        attn_md = self._build_attn_metadata(
            positions=positions,
            block_tables=block_tables,
            kv_lens=kv_lens,
            query_start_loc=query_start_loc,
            req_dist=req_dist,
            mamba_state_indices=mamba_state_indices,
            mamba_ckpt_indices=mamba_ckpt_indices,
            mamba_state_blocks=mamba_state_blocks,
            mamba_ckpt_blocks=mamba_ckpt_blocks,
            mamba_slot_read_offsets=mamba_slot_read_offsets,
        )
        backbone = self._model.model
        sequence_parallel, replicated_token_shard = self._select_backbone_mode(
            int(input_ids.shape[0])
        )
        sp_ctx = (
            _spmd_sequence_parallel_chunk(
                self._model, self._export_config.tensor_parallel_size
            )
            if sequence_parallel
            else contextlib.nullcontext()
        )
        last_qsa_attn = (
            getattr(backbone.layers[self._qsa_layer_ids[-1]], "self_attn", None)
            if self._mtp_shared_selection
            and self._qsa_layer_ids
            and self._qsa_layer_ids[-1] < len(backbone.layers)
            else None
        )
        with (
            _bind_all_weights(self._model, self._expand_aliases(weights)),
            set_forward_context(attn_md, self._vllm_config),
            _traced_token_padding_state(valid_tokens, valid_count),
            sp_ctx,
            _capture_last_qsa_selection(last_qsa_attn) as captured_sel,
        ):
            if (sequence_parallel or replicated_token_shard) and hasattr(
                backbone, "_forward_impl"
            ):
                out = backbone._forward_impl(
                    input_ids,
                    positions,
                    None,
                    sequence_parallel=sequence_parallel,
                    query_start_loc=query_start_loc,
                    ngram_context=ngram_context,
                    state_slots=state_slots,
                    context_lens=context_lens,
                    valid_tokens=valid_tokens,
                    main_block_table=block_tables,
                    compressed_block_table=block_tables,
                    replicated_token_shard=replicated_token_shard,
                )
            else:
                out = backbone(
                    input_ids,
                    positions,
                    query_start_loc=query_start_loc,
                    ngram_context=ngram_context,
                    state_slots=state_slots,
                    context_lens=context_lens,
                    valid_tokens=valid_tokens,
                    main_block_table=block_tables,
                    compressed_block_table=block_tables,
                )
        if self._unified_hybrid_pool:
            ngram_pool = qwen4_exp_pool.write_ngram_context_unified(
                ngram_pool,
                input_ids,
                query_start_loc,
                ngram_context,
                mamba_state_blocks,
                mamba_ckpt_blocks,
            )
            out_states = [qsa_view.reshape(qsa_pool.shape), ngram_pool]
        else:
            ngram_pool = qwen4_exp_pool.write_ngram_context(
                ngram_pool,
                input_ids,
                query_start_loc,
                ngram_context,
                mamba_state_indices,
                mamba_ckpt_indices,
            )
            out_states = [
                qsa_view.reshape(qsa_pool.shape),
                state_view.reshape(state_pool.shape),
                ngram_pool,
            ]
        if self._has_mtp and isinstance(out, tuple):
            mixed, raw_hidden = out[0], out[1]
            if self._mtp_shared_selection:
                if captured_sel:
                    last_sel = _compact_selection_groups(
                        captured_sel[-1],
                        compress_ratio=self._qsa_compress_ratio,
                        token_topk=self._qsa_token_topk,
                    )
                else:
                    last_sel = torch.full(
                        (int(input_ids.shape[0]), self._qsa_budget),
                        -1,
                        dtype=torch.int32,
                        device=input_ids.device,
                    )
                return (out_states, mixed, raw_hidden, last_sel)
            return (out_states, mixed, raw_hidden)
        return (out_states, out)

    def _forward_megakernel(
        self,
        weights: Mapping[str, Any],
        kv_caches: Sequence[Any],
        *,
        input_ids: Any,
        positions: Any,
        kv_lens: Any,
        block_tables: Any,
        query_start_loc: Any,
        req_dist: Any,
        mamba_state_indices: Any = None,
        mamba_ckpt_indices: Any = None,
        mamba_state_blocks: Any = None,
        mamba_ckpt_blocks: Any = None,
        mamba_slot_read_offsets: Any = None,
    ) -> tuple[Any, ...]:
        from vllm.forward_context import set_forward_context

        from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_driver import (
            _SegmentKind,
        )
        from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_gdn_state import (
            Qwen38GdnPoolLayout,
        )

        assert self._whole is not None and self._segments is not None
        _, context_lens = _step_seq_and_context_lens(kv_lens, query_start_loc)
        valid_tokens, valid_count = _valid_tokens_and_count(
            query_start_loc, req_dist, int(input_ids.shape[0])
        )
        if self._unified_hybrid_pool:
            qsa_pool, ngram_pool = kv_caches[0], kv_caches[1]
            state_pool = qsa_pool
            ngram_context = qwen4_exp_pool.read_ngram_context_unified(
                ngram_pool,
                mamba_state_blocks,
                context_lens,
                mamba_ckpt_blocks,
                mamba_slot_read_offsets,
            )
            qsa_view = self._layout.manager_view(qsa_pool)
            state_view = qsa_view
            state_slots = mamba_state_blocks[..., 0]
        else:
            qsa_pool, state_pool, ngram_pool = kv_caches[0], kv_caches[1], kv_caches[2]
            ngram_context = qwen4_exp_pool.read_ngram_context(
                ngram_pool,
                mamba_state_indices,
                context_lens,
                mamba_ckpt_indices,
                mamba_slot_read_offsets,
            )
            qsa_view = self._layout.kernel_view(qsa_pool)
            state_view = self._layout.kernel_view(state_pool)
            state_slots = mamba_state_indices
        self._bind_pools_for_layers(
            qsa_view,
            state_view,
            state_mb_view=qsa_view if self._unified_hybrid_pool else None,
        )
        gdn_layout = Qwen38GdnPoolLayout(
            pool_shape=tuple(int(d) for d in state_view.shape),
            pool_dtype="float8_e4m3fn",
        )
        self._segments.pool = state_view
        if self._segments.layout != gdn_layout or not self._segments.kinds:
            self._segments.layout = gdn_layout
            for length in sorted({len(gr) for gr in self._segments.head_groups}):
                self._segments.kinds[(length, True)] = _SegmentKind(
                    self._segments.mesh,
                    self._segments.g,
                    length,
                    gdn_layout,
                    self._segments.write_ckpts,
                    head=True,
                )
        self._whole.bind_pool(
            qsa_view,
            gdn_layout,
            state_pool=None if self._unified_hybrid_pool else state_view,
        )
        attn_md = self._build_attn_metadata(
            positions=positions,
            block_tables=block_tables,
            kv_lens=kv_lens,
            query_start_loc=query_start_loc,
            req_dist=req_dist,
            mamba_state_indices=mamba_state_indices,
            mamba_ckpt_indices=mamba_ckpt_indices,
            mamba_state_blocks=mamba_state_blocks,
            mamba_ckpt_blocks=mamba_ckpt_blocks,
            mamba_slot_read_offsets=mamba_slot_read_offsets,
        )
        backbone = self._model.model
        whole_has_last = bool(getattr(self._whole, "tail", False))
        last_qsa_attn = (
            getattr(backbone.layers[self._qsa_layer_ids[-1]], "self_attn", None)
            if self._mtp_shared_selection
            and not whole_has_last
            and self._qsa_layer_ids
            and self._qsa_layer_ids[-1] < len(backbone.layers)
            else None
        )
        whole_last_sel: torch.Tensor | None = None
        if whole_has_last and self._mtp_shared_selection:
            self._whole.last_selection = None
        with (
            _bind_all_weights(self._model, self._expand_aliases(weights)),
            set_forward_context(attn_md, self._vllm_config),
            _capture_last_qsa_selection(last_qsa_attn) as captured_sel,
        ):
            out = type(backbone).forward_wholestep(
                backbone,
                input_ids,
                positions,
                self._segments,
                self._whole,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                state_slots=state_slots,
                context_lens=context_lens,
                valid_tokens=valid_tokens,
                main_block_table=block_tables,
                compressed_block_table=block_tables,
            )
            if whole_has_last and self._mtp_shared_selection:
                whole_last_sel = getattr(self._whole, "last_selection", None)
        if self._unified_hybrid_pool:
            ngram_pool = qwen4_exp_pool.write_ngram_context_unified(
                ngram_pool,
                input_ids,
                query_start_loc,
                ngram_context,
                mamba_state_blocks,
                mamba_ckpt_blocks,
            )
            out_states = [qsa_view.reshape(qsa_pool.shape), ngram_pool]
        else:
            ngram_pool = qwen4_exp_pool.write_ngram_context(
                ngram_pool,
                input_ids,
                query_start_loc,
                ngram_context,
                mamba_state_indices,
                mamba_ckpt_indices,
            )
            out_states = [
                qsa_view.reshape(qsa_pool.shape),
                state_view.reshape(state_pool.shape),
                ngram_pool,
            ]
        if self._has_mtp and isinstance(out, tuple):
            mixed, raw_hidden = out[0], out[1]
            if self._mtp_shared_selection:
                if whole_has_last:
                    assert whole_last_sel is not None, (
                        "Qwen38WholeStep did not emit last_selection"
                    )
                    last_sel = whole_last_sel
                elif captured_sel:
                    last_sel = _compact_selection_groups(
                        captured_sel[-1],
                        compress_ratio=self._qsa_compress_ratio,
                        token_topk=self._qsa_token_topk,
                    )
                else:
                    last_sel = torch.full(
                        (int(input_ids.shape[0]), self._qsa_budget),
                        -1,
                        dtype=torch.int32,
                        device=input_ids.device,
                    )
                return (out_states, mixed, raw_hidden, last_sel)
            return (out_states, mixed, raw_hidden)
        return (out_states, out)

    def forward(self, *args: Any, **kwargs: Any) -> tuple[Any, ...]:
        return self._forward_layers(*args, **kwargs)

    # ------------------------------------------------------------------ logits & sampling
    def compute_logits(self, hidden_states: Any, lm_head_weight: Any) -> Any:
        lm_head = self._model.lm_head
        with _bind_all_weights(lm_head, {"weight": lm_head_weight}):
            return self._model.compute_logits(hidden_states)

    def sample_tokens(
        self,
        logits: Any,
        *,
        temperature: Any | None = None,
        top_k: Any | None = None,
        top_p: Any | None = None,
        min_p: Any | None = None,
        uniform: Any | None = None,
        repetition_penalty: Any | None = None,
        presence_penalty: Any | None = None,
        frequency_penalty: Any | None = None,
        history: Any | None = None,
        output_start: Any | None = None,
    ) -> Any:
        if temperature is None:
            return sampling.greedy_tokens(logits)
        if repetition_penalty is not None:
            return sampling.penalized_sample_tokens(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                uniform=uniform,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                history=history,
                output_start=output_start,
            )
        if top_k is not None:
            return sampling.stochastic_sample_tokens(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                uniform=uniform,
            )
        return sampling.temperature_sample_tokens(
            logits,
            temperature=temperature,
            uniform=uniform,
        )

    # ------------------------------------------------------------------ MTP draft
    def _mtp_draft_layers(
        self, *args: Any, **kwargs: Any
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        return self._mtp_draft_impl(*args, use_mk=False, **kwargs)

    def _mtp_draft_megakernel(
        self, *args: Any, **kwargs: Any
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        return self._mtp_draft_impl(*args, use_mk=True, **kwargs)

    def mtp_draft(
        self,
        weights: Mapping[str, Any],
        kv_caches: Sequence[Any],
        *,
        input_ids: Any,
        positions: Any,
        kv_lens: Any,
        block_tables: Any,
        query_start_loc: Any,
        req_dist: Any,
        last_token_indices: Any,
        aux_hidden_states: Any,
        qsa_last_selection: Any = None,
        mamba_state_indices: Any = None,
        mamba_state_blocks: Any = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Runs Qwen4Exp's MTP drafter over ``mtp_pool`` for ``k`` steps."""
        return self._mtp_draft_impl(
            weights,
            kv_caches,
            input_ids=input_ids,
            positions=positions,
            kv_lens=kv_lens,
            block_tables=block_tables,
            query_start_loc=query_start_loc,
            req_dist=req_dist,
            last_token_indices=last_token_indices,
            aux_hidden_states=aux_hidden_states,
            qsa_last_selection=qsa_last_selection,
            mamba_state_indices=mamba_state_indices,
            mamba_state_blocks=mamba_state_blocks,
            use_mk=False,
        )

    def _mtp_draft_impl(
        self,
        weights: Mapping[str, Any],
        kv_caches: Sequence[Any],
        *,
        input_ids: Any,
        positions: Any,
        kv_lens: Any,
        block_tables: Any,
        query_start_loc: Any,
        req_dist: Any,
        last_token_indices: Any,
        aux_hidden_states: Any,
        qsa_last_selection: Any = None,
        mamba_state_indices: Any = None,
        mamba_state_blocks: Any = None,
        use_mk: bool = False,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        from vllm.forward_context import set_forward_context

        from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_draft import (
            LOOP_T,
            STEP0_T,
        )
        from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.shard_argmax import (
            greedy_draft_token,
        )

        cfg = self._export_config
        k = int(cfg.speculative_config["num_speculative_tokens"])  # type: ignore[index]
        mtp = self._mtp_draft
        assert mtp is not None
        mtp_pool = kv_caches[0]
        pages_per_seq = max(
            1, (cfg.max_model_len + cfg.block_size - 1) // cfg.block_size
        )
        bt_2d = block_tables.reshape(cfg.max_num_seqs, pages_per_seq)
        ring_state_indices = (
            mamba_state_blocks[..., 0]
            if mamba_state_blocks is not None
            else mamba_state_indices
        )
        if self._use_unified_mtp_pool:
            mtp_view = self._layout.manager_view(mtp_pool)
            ring, main, comp = self._layout.unified_mtp_tables(
                bt_2d, state_indices=ring_state_indices
            )
        else:
            mtp_view = self._layout.kernel_view(mtp_pool)
            ring, main, comp = self._layout.mtp_tables(
                bt_2d, state_indices=ring_state_indices
            )

        mtp_attn = mtp.model.layers[0].self_attn
        mtp_attn.bind_pool(
            mtp_view,
            compressed_owner=(mtp_attn.prefix + ".compressed_k", 0),
            main_owner=(mtp_attn.prefix, -1),
        )
        qsl = query_start_loc.to(torch.int32)
        q_lens = qsl[1:] - qsl[:-1]
        step0_seq_lens = kv_lens.to(torch.int32)
        attn_md = {
            mtp_attn.prefix: AttentionMetadata(
                input_positions=positions,
                query_start_loc=qsl,
                seq_lens=step0_seq_lens,
                block_tables=main.reshape(-1),
            ),
            mtp_attn.prefix + ".raw_ring": AttentionMetadata(
                input_positions=positions,
                block_tables=ring.reshape(-1),
            ),
            mtp_attn.compressed_cache_name: AttentionMetadata(
                input_positions=positions,
                block_tables=comp.reshape(-1),
            ),
        }

        all_weights = self._expand_aliases(weights)
        draft_names = universal_adapter._draft_export_names(
            self._model, universal_adapter.MTP_DRAFT_ATTR, "mtp."
        )
        mtp_weights = {
            local_name: all_weights[export_name]
            for local_name, export_name in draft_names.items()
            if export_name in all_weights
        }
        target_weights = {
            name: val
            for name, val in all_weights.items()
            if not name.startswith("mtp.")
        }
        bucket_size = int(input_ids.shape[0])
        mk_max_rows = min(_WHOLESTEP_MAX_ROWS, cfg.max_num_seqs * _T_VERIFY)
        uniform_verify_slice = (
            use_mk and bucket_size <= mk_max_rows and bucket_size % STEP0_T == 0
        )
        use_mk_draft = uniform_verify_slice and self._mk_draft is not None
        if use_mk_draft:
            object.__setattr__(self._mk_draft, "pool", mtp_view)

        tokens: list[torch.Tensor] = []
        idx = last_token_indices.to(torch.int64).clamp(0, bucket_size - 1)
        live, loop_starts, cur_pos, cur_seq = _mtp_loop_controls(q_lens, positions, idx)
        # On the wholestep_eligible branch (use_mk=True), live requests are
        # packed contiguously in [0, active_reqs), where active_reqs =
        # min(max_num_seqs, bucket_size // 4). Slicing loop steps 1..k-1 (and
        # step-0 draft_rows) avoids executing 16-32x idle padding rows.
        active_reqs = (
            min(cfg.max_num_seqs, bucket_size // STEP0_T)
            if uniform_verify_slice
            else cfg.max_num_seqs
        )
        loop_idx = idx[:active_reqs]
        loop_live = live[:active_reqs]
        loop_starts_a = loop_starts[: active_reqs + 1]
        cur_pos_a = cur_pos[:active_reqs]
        cur_seq_a = cur_seq[:active_reqs]
        loop_ring = ring[:active_reqs].reshape(-1)
        loop_main = main[:active_reqs].reshape(-1)
        loop_comp = comp[:active_reqs].reshape(-1)
        zeros = torch.zeros_like(cur_pos_a)

        def _set_loop_metadata(pos_t: torch.Tensor, seq_t: torch.Tensor) -> None:
            attn_md[mtp_attn.prefix] = AttentionMetadata(
                input_positions=pos_t,
                query_start_loc=loop_starts_a,
                seq_lens=seq_t,
                block_tables=loop_main,
            )
            attn_md[mtp_attn.prefix + ".raw_ring"] = AttentionMetadata(
                input_positions=pos_t,
                block_tables=loop_ring,
            )
            attn_md[mtp_attn.compressed_cache_name] = AttentionMetadata(
                input_positions=pos_t,
                block_tables=loop_comp,
            )

        draft_valid_count = loop_live.sum(dtype=torch.int32).reshape(1)
        shared_sel_ctx = (
            _bind_functional_shared_selection(
                mtp_attn,
                qsa_last_selection,
                main_kv_only_all=self._mtp_main_kv_only,
            )
            if (
                self._mtp_shared_selection
                and qsa_last_selection is not None
                and not use_mk_draft
            )
            else contextlib.nullcontext()
        )
        with (
            _bind_all_weights(self._model, target_weights),
            _bind_all_weights(mtp, mtp_weights),
            set_forward_context(attn_md, self._vllm_config),
            _traced_token_padding_state(loop_live, draft_valid_count),
            _spmd_shard_argmax_rank(self._model, cfg.tensor_parallel_size),
            shared_sel_ctx,
        ):
            if use_mk_draft:
                carry0, tok0 = mtp.mk_draft_step(
                    input_ids,
                    positions,
                    aux_hidden_states,
                    STEP0_T,
                    starts=qsl,
                    seq_lens=step0_seq_lens,
                )
                tok = torch.where(loop_live, tok0[loop_idx].to(torch.int32), zeros)
                tokens.append(tok)
                cur_h = carry0[loop_idx]
                for _ in range(1, k):
                    cur_pos_a = torch.where(loop_live, cur_pos_a + 1, zeros)
                    cur_seq_a = torch.where(loop_live, cur_seq_a + 1, zeros)
                    _set_loop_metadata(cur_pos_a, cur_seq_a)
                    cur_h, tok = mtp.mk_draft_step(
                        tok,
                        cur_pos_a,
                        cur_h,
                        LOOP_T,
                        starts=loop_starts_a,
                        seq_lens=cur_seq_a,
                    )
                    tok = torch.where(loop_live, tok.to(torch.int32), zeros)
                    tokens.append(tok)
            else:
                use_draft_rows = bool(getattr(mtp, "supports_draft_rows", False))
                if use_draft_rows:
                    step0_rows = torch.where(
                        loop_live, loop_idx, torch.full_like(loop_idx, -1)
                    )
                    out0 = mtp(
                        input_ids,
                        positions,
                        aux_hidden_states,
                        draft_rows=step0_rows,
                    )
                    last_h, carry_h = out0 if isinstance(out0, tuple) else (out0, out0)
                    tok = greedy_draft_token(mtp, last_h).to(torch.int32)
                    cur_h = carry_h
                else:
                    out0 = mtp(input_ids, positions, aux_hidden_states)
                    last_h, carry_h = out0 if isinstance(out0, tuple) else (out0, out0)
                    tok = greedy_draft_token(mtp, last_h[loop_idx]).to(torch.int32)
                    cur_h = carry_h[loop_idx]
                    if self._mtp_shared_selection and qsa_last_selection is not None:
                        mtp_attn.__dict__["_functional_selection_rows"] = (
                            qsa_last_selection[loop_idx]
                        )
                tok = torch.where(loop_live, tok, zeros)
                tokens.append(tok)
                has_greedy_fn = getattr(mtp, "has_mk_tail_greedy", None)
                use_tail_greedy = bool(callable(has_greedy_fn) and has_greedy_fn())
                for step_i in range(1, k):
                    cur_pos_a = torch.where(loop_live, cur_pos_a + 1, zeros)
                    cur_seq_a = torch.where(loop_live, cur_seq_a + 1, zeros)
                    _set_loop_metadata(cur_pos_a, cur_seq_a)
                    if use_tail_greedy:
                        cur_h, tok = mtp.mk_tail_greedy_step(
                            tok, cur_pos_a, cur_h, step_i
                        )
                        tok = tok.to(torch.int32)
                    else:
                        out_i = mtp(tok, cur_pos_a, cur_h, spec_step_idx=step_i)
                        lh, cur_h = (
                            out_i if isinstance(out_i, tuple) else (out_i, out_i)
                        )
                        tok = greedy_draft_token(mtp, lh).to(torch.int32)
                    tok = torch.where(loop_live, tok, zeros)
                    tokens.append(tok)

        draft_tokens = torch.stack(tokens, dim=1)
        if active_reqs < cfg.max_num_seqs:
            pad_rows = cfg.max_num_seqs - active_reqs
            draft_tokens = torch.cat(
                [
                    draft_tokens,
                    torch.zeros(
                        (pad_rows, k),
                        dtype=draft_tokens.dtype,
                        device=draft_tokens.device,
                    ),
                ],
                dim=0,
            )
        return [mtp_view.reshape(mtp_pool.shape)], draft_tokens
