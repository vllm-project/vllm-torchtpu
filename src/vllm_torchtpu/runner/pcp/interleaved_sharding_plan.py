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
"""InterleavedPcpShardingPlan

Deals each step's request-major tokens round-robin across PCP ranks in chunks
of `cp_kv_cache_interleave_size` tokens for streamed PCP attention and GDN.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.pcp import all_gather_equal_tokens
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.kernel import (
    PCP_STREAMING_RPA_LOCAL_COMPILE_TOKEN_MULTIPLE,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.pcp_layout import (
    apply_pcp_rank_major_token_order as _apply_pcp_rank_major_token_order,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.pcp_layout import (
    pcp_local_token_counts,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.pcp_sharding_plan import PcpShardingPlanName
from vllm_torchtpu.platforms.pcp_validation import (
    interleaved_max_local_tokens,
    validate_interleaved_pcp_params,
)
from vllm_torchtpu.runner.pcp.sharding_plan import (
    PcpDraftLayout,
    PcpShardingPlan,
    assert_host_token_buffer_capacity,
    round_up_to_bucket,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_torchtpu.layers.core.pcp_metadata import PcpMetadata

logger = init_logger(__name__)


@dataclass(frozen=True)
class InterleavedPcpChunkSizing:
    token_owner_starts: np.ndarray
    local_counts: np.ndarray
    local_required_tokens: int
    local_padded_tokens: int | None
    global_padded_tokens: int | None


@dataclass(frozen=True)
class _ChunkTokenCounts:
    q_lens: np.ndarray
    absolute_query_starts: np.ndarray
    sizing: InterleavedPcpChunkSizing
    local_padded_tokens: int


@dataclass(frozen=True)
class _PackedInterleavedPcpChunk:
    local_token_slice: slice
    global_padded_tokens: int
    local_padded_tokens: int
    local_num_tokens: int
    local_start: int
    local_end: int
    num_chunk_reqs: int
    request_major_to_packed: np.ndarray
    packed_to_request_major: np.ndarray
    logits_indices_cpu: torch.Tensor
    logits_local_indices_cpu: torch.Tensor
    logits_owner_mask_cpu: torch.Tensor


def _debug_pcp_layout_window(
    runner: Any,
    *,
    pcp_rank: int,
    local_token_slice: slice,
    local_padded_tokens: int,
    logits_indices: np.ndarray,
) -> dict[str, Any]:
    local_ids = runner.input_ids_cpu[local_token_slice]
    local_positions = runner.positions_cpu[local_token_slice]
    selected_windows = []
    rank_start = pcp_rank * local_padded_tokens
    rank_end = rank_start + local_padded_tokens
    for index in logits_indices.tolist():
        index = int(index)
        if rank_start <= index < rank_end:
            local_offset = index - rank_start
            start = max(0, local_offset - 8)
            end = min(local_padded_tokens, local_offset + 9)
            selected_windows.append(
                {
                    "global_index": index,
                    "local_offset": local_offset,
                    "ids": local_ids[start:end].tolist(),
                    "positions": local_positions[start:end].tolist(),
                }
            )
    head = min(40, local_padded_tokens)
    return {
        "head_ids": local_ids[:head].tolist(),
        "head_positions": local_positions[:head].tolist(),
        "selected_windows": selected_windows,
    }


def crosses_prompt_decode_boundary(
    computed_tokens: int,
    scheduled_tokens: int,
    prompt_tokens: int,
) -> bool:
    return (
        scheduled_tokens > 0
        and computed_tokens < prompt_tokens
        and computed_tokens + scheduled_tokens > prompt_tokens
    )


def size_interleaved_pcp_chunk(
    q_lens: np.ndarray,
    *,
    pcp_size: int,
    interleave_size: int,
    num_tokens_paddings: Sequence[int] | None,
    max_num_tokens: int | None,
    dp_target_bucket: int | None,
) -> InterleavedPcpChunkSizing:
    """Compute PCP owner starts, rank-local counts, and bucketed token length."""
    if np.any(q_lens <= 0):
        raise NotImplementedError(
            "PCP streaming requires scheduled query tokens for every "
            "request in the chunk."
        )
    token_owner_starts = np.zeros(q_lens.shape, dtype=np.int64)
    if q_lens.size > 1:
        np.cumsum(q_lens[:-1], dtype=np.int64, out=token_owner_starts[1:])
    local_counts = pcp_local_token_counts(
        q_lens,
        pcp_size,
        interleave_size,
        token_owner_start_offsets_per_req=token_owner_starts,
    )
    local_required_tokens = int(local_counts.max(initial=0))
    local_padded_tokens = None
    global_padded_tokens = None
    if num_tokens_paddings is not None:
        paddings = sorted(int(padding) for padding in num_tokens_paddings)
        local_padded_tokens = round_up_to_bucket(paddings, local_required_tokens)
        if dp_target_bucket is not None and dp_target_bucket > local_padded_tokens:
            local_padded_tokens = int(dp_target_bucket)
        if max_num_tokens is not None and local_padded_tokens > int(max_num_tokens):
            raise ValueError(
                "PCP local padded token length exceeds runner max token "
                f"buffer: {local_padded_tokens=} "
                f"max_num_tokens={int(max_num_tokens)}."
            )
        global_padded_tokens = local_padded_tokens * pcp_size
    return InterleavedPcpChunkSizing(
        token_owner_starts=token_owner_starts,
        local_counts=local_counts,
        local_required_tokens=local_required_tokens,
        local_padded_tokens=local_padded_tokens,
        global_padded_tokens=global_padded_tokens,
    )


def pack_interleaved_pcp_chunk(
    *,
    runner: Any,
    q_lens: np.ndarray,
    pcp_size: int,
    pcp_rank: int,
    interleave_size: int,
    local_padded_tokens: int,
    token_owner_starts: np.ndarray,
    absolute_query_starts: np.ndarray,
    local_counts: np.ndarray,
    padded_num_reqs: int,
) -> _PackedInterleavedPcpChunk:
    """Repack host staging buffers rank-major and compute PCP logits indices."""
    padded_total_num_scheduled_tokens = local_padded_tokens * pcp_size
    mrope_slice = None
    if runner.uses_mrope:
        mrope_slice = runner.mrope_positions.cpu[
            :, :padded_total_num_scheduled_tokens
        ].numpy()
    request_major_to_packed = _apply_pcp_rank_major_token_order(
        runner.input_ids_cpu[:padded_total_num_scheduled_tokens].numpy(),
        runner.positions_np[:padded_total_num_scheduled_tokens],
        q_lens,
        pcp_size,
        interleave_size,
        padded_total_num_scheduled_tokens,
        mrope_slice,
        token_owner_start_offsets_per_req=token_owner_starts,
    )
    packed_to_request_major = np.full(
        padded_total_num_scheduled_tokens, -1, dtype=np.int64
    )
    packed_to_request_major[request_major_to_packed] = np.arange(
        request_major_to_packed.size, dtype=np.int64
    )

    local_total_tokens = int(local_counts[pcp_rank])
    local_start = pcp_rank * local_padded_tokens
    local_end = local_start + local_padded_tokens
    local_token_slice = slice(local_start, local_end)

    pcp_logits_indices = request_major_to_packed[
        np.cumsum(q_lens, dtype=np.int64) - 1
    ].astype(np.int32)
    num_chunk_reqs = int(q_lens.size)
    logits_indices_cpu = torch.full(
        (padded_num_reqs,), -1, dtype=torch.int32, device="cpu"
    )
    logits_indices_cpu[:num_chunk_reqs] = torch.from_numpy(pcp_logits_indices)
    logits_owner_mask_np = (pcp_logits_indices >= local_start) & (
        pcp_logits_indices < local_end
    )
    logits_local_indices_np = np.zeros(num_chunk_reqs, dtype=np.int32)
    logits_local_indices_np[logits_owner_mask_np] = (
        pcp_logits_indices[logits_owner_mask_np] - local_start
    )
    logits_local_indices_cpu = torch.zeros(
        (padded_num_reqs,), dtype=torch.int32, device="cpu"
    )
    logits_local_indices_cpu[:num_chunk_reqs] = torch.from_numpy(
        logits_local_indices_np
    )
    logits_owner_mask_cpu = torch.zeros(
        (padded_num_reqs,), dtype=torch.bool, device="cpu"
    )
    logits_owner_mask_cpu[:num_chunk_reqs] = torch.from_numpy(logits_owner_mask_np)

    if envs.VLLM_TPU_DEBUG_PCP_LAYOUT:
        layout_debug = _debug_pcp_layout_window(
            runner,
            pcp_rank=pcp_rank,
            local_token_slice=local_token_slice,
            local_padded_tokens=local_padded_tokens,
            logits_indices=pcp_logits_indices,
        )
        logger.warning(
            "PCP_LAYOUT_DEBUG rank=%s scheduled=%s absolute_q_starts=%s "
            "token_owner_starts=%s "
            "local_counts=%s local_padded=%s global_padded=%s logits=%s "
            "query_start=%s seq_lens=%s layout=%s",
            pcp_rank,
            q_lens.tolist(),
            absolute_query_starts.tolist(),
            token_owner_starts.tolist(),
            local_counts.tolist(),
            local_padded_tokens,
            padded_total_num_scheduled_tokens,
            pcp_logits_indices.tolist(),
            np.cumsum(np.concatenate([np.array([0], dtype=np.int32), q_lens])).tolist(),
            runner.seq_lens_np[:num_chunk_reqs].copy().tolist(),
            layout_debug,
        )

    return _PackedInterleavedPcpChunk(
        local_token_slice=local_token_slice,
        global_padded_tokens=padded_total_num_scheduled_tokens,
        local_padded_tokens=local_padded_tokens,
        local_num_tokens=local_total_tokens,
        local_start=local_start,
        local_end=local_end,
        num_chunk_reqs=num_chunk_reqs,
        request_major_to_packed=request_major_to_packed,
        packed_to_request_major=packed_to_request_major,
        logits_indices_cpu=logits_indices_cpu,
        logits_local_indices_cpu=logits_local_indices_cpu,
        logits_owner_mask_cpu=logits_owner_mask_cpu,
    )


class InterleavedPcpShardingPlan(PcpShardingPlan):
    """Interleaved round-robin PCP token sharding plan (`dcp_size == 1`)."""

    plan_name = PcpShardingPlanName.INTERLEAVED
    requires_backend_preinit = True
    local_compile_token_multiple = PCP_STREAMING_RPA_LOCAL_COMPILE_TOKEN_MULTIPLE
    uses_pcp_streaming = True

    def __init__(
        self,
        *,
        pcp_size: int,
        pcp_rank: int,
        interleave_size: int,
        max_num_batched_tokens: int,
    ) -> None:
        validate_interleaved_pcp_params(pcp_size, 1, interleave_size)
        if not 0 <= pcp_rank < pcp_size:
            raise ValueError(f"pcp_rank must be in [0, {pcp_size}), got {pcp_rank}.")
        super().__init__(pcp_size=pcp_size, pcp_rank=pcp_rank, dcp_size=1)
        self.interleave_size = int(interleave_size)
        self._max_local_num_tokens = interleaved_max_local_tokens(
            max_num_batched_tokens, self.pcp_size, self.interleave_size
        )

    def _reset_step_state(self) -> None:
        super()._reset_step_state()
        self._request_major_to_packed: np.ndarray | None = None

    @property
    def max_local_num_tokens(self) -> int:
        return self._max_local_num_tokens

    def _evaluate_chunk(
        self,
        *,
        runner: Any,
        start_index: int,
        num_reqs: int,
        num_scheduled_tokens_per_req: Any,
    ) -> _ChunkTokenCounts | None:
        scheduled = np.asarray(num_scheduled_tokens_per_req, dtype=np.int64)
        if scheduled.ndim != 1:
            raise ValueError("num_scheduled_tokens_per_req must be a 1D array.")
        if scheduled.size < num_reqs:
            raise ValueError(
                "num_scheduled_tokens_per_req must cover every request in the chunk."
            )

        input_batch = runner.input_batch
        req_ids = input_batch.req_ids[start_index : start_index + num_reqs]
        if len(req_ids) < num_reqs:
            raise ValueError(
                "input_batch.req_ids does not cover the requested chunk: "
                f"start_index={start_index}, num_reqs={num_reqs}, "
                f"available={len(req_ids)}."
            )
        q_lens_list: list[int] = []
        absolute_query_starts_list: list[int] = []
        crosses_boundary = False
        seen_empty_slot = False
        for chunk_offset, req_id in enumerate(req_ids):
            scheduled_tokens = int(scheduled[chunk_offset])
            if req_id is None:
                if scheduled_tokens != 0:
                    raise ValueError(
                        "Scheduled tokens cannot be assigned to an empty request "
                        f"slot: chunk_offset={chunk_offset}, "
                        f"scheduled_tokens={scheduled_tokens}."
                    )
                seen_empty_slot = True
                continue
            if seen_empty_slot:
                raise ValueError(
                    "Live requests cannot follow empty request slots in a chunk: "
                    f"chunk_offset={chunk_offset}, req_id={req_id!r}."
                )
            req_index = input_batch.req_id_to_index[req_id]
            computed_tokens = int(input_batch.num_computed_tokens_cpu[req_index])
            q_lens_list.append(scheduled_tokens)
            absolute_query_starts_list.append(computed_tokens)
            if crosses_prompt_decode_boundary(
                computed_tokens,
                scheduled_tokens,
                int(input_batch.num_prompt_tokens[req_index]),
            ):
                crosses_boundary = True

        if any(n < 0 for n in q_lens_list):
            raise ValueError(
                f"num_scheduled_tokens_per_req must be non-negative, got {q_lens_list}."
            )
        if not q_lens_list or all(n == 0 for n in q_lens_list):
            return None
        if crosses_boundary:
            raise NotImplementedError(
                "Interleaved PCP does not support prompt/decode "
                "boundary-crossing schedules yet."
            )

        q_lens = np.asarray(q_lens_list, dtype=np.int32)
        absolute_query_starts = np.asarray(absolute_query_starts_list, dtype=np.int64)
        sizing = size_interleaved_pcp_chunk(
            q_lens,
            pcp_size=self.pcp_size,
            interleave_size=self.interleave_size,
            num_tokens_paddings=runner.num_tokens_paddings,
            max_num_tokens=runner.max_num_tokens,
            dp_target_bucket=runner._dp_target_bucket,
        )
        assert sizing.local_padded_tokens is not None
        return _ChunkTokenCounts(
            q_lens=q_lens,
            absolute_query_starts=absolute_query_starts,
            sizing=sizing,
            local_padded_tokens=sizing.local_padded_tokens,
        )

    def chunk_local_padded_num_tokens(
        self,
        *,
        runner: Any,
        scheduler_output: Any,
        start_index: int,
        num_scheduled_tokens_per_req: Any,
    ) -> int:
        del scheduler_output
        scheduled = np.asarray(num_scheduled_tokens_per_req, dtype=np.int64)
        if scheduled.ndim != 1:
            raise ValueError("num_scheduled_tokens_per_req must be a 1D array.")
        chunk = self._evaluate_chunk(
            runner=runner,
            start_index=start_index,
            num_reqs=int(scheduled.shape[0]),
            num_scheduled_tokens_per_req=scheduled,
        )
        if chunk is None:
            return 0
        return chunk.local_padded_tokens

    def prepare_real(
        self,
        *,
        runner: Any,
        scheduler_output: Any,
        start_index: int,
        num_reqs: int,
        num_scheduled_tokens_per_req: Any,
        total_num_scheduled_tokens: int,
        target_num_reqs: int,
        padded_num_reqs: int,
    ) -> None:
        del target_num_reqs
        self._reset_step_state()
        if num_reqs <= 0 or total_num_scheduled_tokens <= 0:
            return
        q_lens = np.asarray(num_scheduled_tokens_per_req[:num_reqs], dtype=np.int32)
        if int(q_lens.sum()) != int(total_num_scheduled_tokens):
            raise ValueError(
                "total_num_scheduled_tokens must match "
                "sum(num_scheduled_tokens_per_req): "
                f"got {total_num_scheduled_tokens} vs {int(q_lens.sum())}."
            )
        encoder_inputs = scheduler_output.scheduled_encoder_inputs
        if encoder_inputs:
            req_ids = runner.input_batch.req_ids[start_index : start_index + num_reqs]
            if any(
                req_id is not None and bool(encoder_inputs.get(req_id))
                for req_id in req_ids
            ):
                raise NotImplementedError(
                    "Interleaved PCP does not support multimodal encoder inputs."
                )

        chunk = self._evaluate_chunk(
            runner=runner,
            start_index=start_index,
            num_reqs=num_reqs,
            num_scheduled_tokens_per_req=q_lens,
        )
        if chunk is None:
            return

        local_padded_tokens = chunk.local_padded_tokens
        assert_host_token_buffer_capacity(runner, local_padded_tokens * self.pcp_size)
        packed = pack_interleaved_pcp_chunk(
            runner=runner,
            q_lens=chunk.q_lens,
            pcp_size=self.pcp_size,
            pcp_rank=self.pcp_rank,
            interleave_size=self.interleave_size,
            local_padded_tokens=local_padded_tokens,
            token_owner_starts=chunk.sizing.token_owner_starts,
            absolute_query_starts=chunk.absolute_query_starts,
            local_counts=chunk.sizing.local_counts,
            padded_num_reqs=padded_num_reqs,
        )

        local_to_request_major = packed.packed_to_request_major[
            packed.local_token_slice
        ].copy()
        owned_tokens = (packed.request_major_to_packed >= packed.local_start) & (
            packed.request_major_to_packed < packed.local_end
        )
        request_major_to_local = np.where(
            owned_tokens, packed.request_major_to_packed - packed.local_start, -1
        ).astype(np.int32)

        self.token_slice = packed.local_token_slice
        self.global_num_tokens = int(chunk.q_lens.sum())
        self.global_padded_num_tokens = packed.global_padded_tokens
        self.local_num_tokens = packed.local_num_tokens
        self.local_padded_num_tokens = packed.local_padded_tokens
        self.local_num_reqs = packed.num_chunk_reqs
        self.local_to_request_major_token_indices = local_to_request_major
        self.request_major_to_local = request_major_to_local
        self._request_major_to_packed = packed.request_major_to_packed
        self.logits_indices_cpu = packed.logits_indices_cpu
        self._stage_logits_selection(
            runner.device,
            packed.logits_local_indices_cpu,
            packed.logits_owner_mask_cpu,
        )

    def draft_layout(self) -> PcpDraftLayout | None:
        if (
            self.local_to_request_major_token_indices is None
            or self._request_major_to_packed is None
        ):
            return None
        return PcpDraftLayout.from_mappings(
            local_to_request_major=self.local_to_request_major_token_indices,
            request_to_packed=self._request_major_to_packed,
            local_start=int(self.token_slice.start or 0),
            local_end=int(self.token_slice.stop),
            global_padded_num_tokens=self.global_padded_num_tokens,
        )

    def prepare_dummy(
        self, *, num_tokens: int, num_reqs: int, max_num_tokens: int
    ) -> None:
        del max_num_tokens
        self._reset_step_state()
        num_tokens = int(num_tokens)
        num_reqs = int(num_reqs)
        num_packed = num_tokens * self.pcp_size
        self.token_slice = slice(0, num_tokens)
        self.global_num_tokens = num_packed
        self.global_padded_num_tokens = num_packed
        self.local_num_tokens = num_tokens
        self.local_padded_num_tokens = num_tokens
        self.local_num_reqs = num_reqs

    def build_metadata(
        self,
        *,
        runner: Any,
        block_table_obj: Any,
        target_num_reqs: int,
        target_num_blocks: int,
        split_block_tables: torch.Tensor | None = None,
    ) -> PcpMetadata | None:
        del runner, block_table_obj, target_num_reqs
        del target_num_blocks, split_block_tables
        return None

    def finalize_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return all_gather_equal_tokens(hidden_states, dim=0)


def pcp_streaming_hbm_reserve_bytes(
    vllm_config: VllmConfig, local_num_tokens: int, max_num_seqs: int
) -> int:
    """Peak single-layer HBM for skipped interleaved PCP kernels.

    ``profile_run`` runs on an empty KV cache and skips streamed PCP attention
    and GDN kernels; layers execute sequentially, so take the per-layer max.
    """
    pcp_size = int(vllm_config.parallel_config.prefill_context_parallel_size)
    model_config = vllm_config.model_config
    if pcp_size <= 1 or local_num_tokens <= 0 or model_config is None:
        return 0

    # Deferred: only used during post-profile sizing; avoids import cycles with
    # layers/adapter and keeps module import light.
    from vllm.config import get_layers_from_vllm_config
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )
    from vllm.utils.math_utils import cdiv

    from vllm_torchtpu.gdn_pool_layout import (
        prefill_checkpoint_enabled,
        unified_kv_layout_enabled_for_architecture,
    )
    from vllm_torchtpu.kernels.experimental.gdn_pcp_fused import (
        TPU_TILE_COLUMNS,
        fused_qkvz_z_tile_rows,
    )
    from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.kernel import (
        ONLINE_STATE_PADDED_LANES,
    )
    from vllm_torchtpu.kernels.gdn.head_geometry import (
        GdnHeadGeometry,
        derive_gdn_head_geometry,
    )
    from vllm_torchtpu.layers.adapter.attention import (
        PallasAttentionBackendImpl,
        get_dtype_packing,
    )

    dtype = model_config.dtype
    act_dtype = dtype if isinstance(dtype, torch.dtype) else torch.bfloat16
    act_bytes = act_dtype.itemsize
    q_packing = get_dtype_packing(act_dtype)
    fp32 = torch.float32.itemsize
    peak_bytes = 0

    attn_layers = get_layers_from_vllm_config(
        vllm_config,
        AttentionLayerBase,  # type: ignore[type-abstract]
    )
    for layer in attn_layers.values():
        impl = getattr(layer, "impl", None)
        if not isinstance(impl, PallasAttentionBackendImpl):
            continue
        kv_dtype = (
            impl.kv_cache_quantized_dtype
            if impl.kv_cache_quantized_dtype is not None
            else act_dtype
        )
        q_heads, kv_heads, head_dim = (
            int(impl.num_heads),
            int(impl.num_kv_heads),
            int(impl.head_size),
        )
        q_per_kv = q_heads // kv_heads
        q_heads_padded = kv_heads * cdiv(q_per_kv, q_packing) * q_packing
        kv_packing = get_dtype_packing(kv_dtype)
        kv_heads_x2_padded = cdiv(2 * kv_heads, kv_packing) * kv_packing
        # m/l online state (2 * padded_lanes) + fp32 accumulator + captured KV.
        layer_bytes = local_num_tokens * (
            q_heads_padded * (2 * ONLINE_STATE_PADDED_LANES + head_dim) * fp32
            + pcp_size * kv_heads_x2_padded * head_dim * kv_dtype.itemsize
        )
        peak_bytes = max(peak_bytes, layer_bytes)

    # Query the shared base so both VllmGatedDeltaNetAttention and
    # Qwen4ExpGatedDeltaNetAttention are accounted for.
    gdn_layers = get_layers_from_vllm_config(vllm_config, QwenGatedDeltaNetAttention)
    unified = bool(gdn_layers) and unified_kv_layout_enabled_for_architecture(
        model_config.architecture
    )
    ckpt_copies = 2 if unified and prefill_checkpoint_enabled(vllm_config) else 1
    for layer in gdn_layers.values():
        tp_geom = cast(GdnHeadGeometry, layer.tp_head_geometry)
        pcp_geom = derive_gdn_head_geometry(
            tp_geom.local_num_kq_heads, tp_geom.local_num_v_heads, pcp_size
        )
        d_k, d_v = int(layer.head_k_dim), int(layer.head_v_dim)
        tp_v_dim = tp_geom.local_num_v_heads * d_v
        pcp_conv_dim = pcp_geom.local_conv_dim(d_k, d_v)
        # projected_qkv + packed_out + gdn_out (+ fused pooled Z tile output).
        layer_width = pcp_size * pcp_conv_dim + 2 * tp_v_dim
        if unified:
            shard_v_dim = pcp_geom.local_num_v_heads * d_v
            layer_width += (
                pcp_size * fused_qkvz_z_tile_rows(shard_v_dim) * TPU_TILE_COLUMNS
            )
        layer_bytes = local_num_tokens * layer_width * act_bytes
        if unified and max_num_seqs > 0:
            rec_dtype = layer.get_state_dtype()[1]
            rec_bytes = (
                rec_dtype.itemsize if isinstance(rec_dtype, torch.dtype) else fp32
            )
            conv_bytes = max(0, int(layer.conv_kernel_size) - 1) * pcp_conv_dim * fp32
            state_per_seq = (
                pcp_geom.local_num_v_heads * d_k * d_v * rec_bytes + conv_bytes
            )
            layer_bytes += ckpt_copies * max_num_seqs * state_per_seq
        peak_bytes = max(peak_bytes, layer_bytes)

    return peak_bytes
