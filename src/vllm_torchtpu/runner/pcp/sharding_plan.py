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
"""`PcpShardingPlan`: how the PCP manager shards a step's tokens over the PCP
ranks and restores them after the forward (`prepare -> forward -> restore`).
Token rows are packed rank-major (`[pcp_size * num_local_tokens_padded]`).
"""

from __future__ import annotations

import bisect
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm_torchtpu.distributed.pcp import all_reduce_sum
from vllm_torchtpu.layers.core.sequence_layout import (
    DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR,
    SequenceLayoutDescriptor,
)
from vllm_torchtpu.pcp_sharding_plan import PcpShardingPlanName

if TYPE_CHECKING:
    from vllm_torchtpu.layers.core.pcp_metadata import PcpMetadata


def assert_host_token_buffer_capacity(runner: Any, required_num_tokens: int) -> None:
    """Assert host token staging buffers cover `required_num_tokens`."""
    required = int(required_num_tokens)
    if required <= 0:
        return
    input_cap = int(runner.input_ids_cpu.shape[0])
    pos_cap = int(runner.positions_cpu.shape[0])
    arange_cap = len(runner.arange_np)
    if input_cap < required or pos_cap < required or arange_cap < required:
        raise RuntimeError(
            "Host token staging buffers are smaller than required: "
            f"required={required}, input_ids_cpu={input_cap}, "
            f"positions_cpu={pos_cap}, arange_np={arange_cap}."
        )
    if runner.uses_mrope:
        mrope_cols = int(runner.mrope_positions.cpu.shape[1])
        if mrope_cols < required + 1:
            raise RuntimeError(
                "Host mrope_positions buffer is smaller than required: "
                f"required={required + 1}, mrope_cols={mrope_cols}."
            )


def round_up_to_bucket(paddings: list[int] | tuple[int, ...], value: int) -> int:
    index = bisect.bisect_left(paddings, value)
    if index >= len(paddings):
        raise ValueError(
            "PCP local token count exceeds the runner's max compile bucket: "
            f"required_tokens={value} "
            f"max_compile_bucket={paddings[-1] if paddings else None}."
        )
    return int(paddings[index])


@dataclass(frozen=True)
class PcpDraftLayout:
    """Immutable per-chunk draft token localization and reduction snapshot."""

    local_to_request_major: np.ndarray
    padded_request_to_packed: np.ndarray
    local_start: int
    local_end: int

    @classmethod
    def from_mappings(
        cls,
        *,
        local_to_request_major: np.ndarray,
        request_to_packed: np.ndarray,
        local_start: int,
        local_end: int,
        global_padded_num_tokens: int,
    ) -> PcpDraftLayout:
        """Build an immutable chunk draft layout with bucketed gather mapping."""
        num_tokens = request_to_packed.size
        assert num_tokens <= global_padded_num_tokens, (
            "Request-major mapping exceeds the PCP global token capacity: "
            f"{num_tokens=} {global_padded_num_tokens=}"
        )
        padded_request_to_packed = np.full(
            global_padded_num_tokens, -1, dtype=request_to_packed.dtype
        )
        padded_request_to_packed[:num_tokens] = request_to_packed
        return cls(
            local_to_request_major=local_to_request_major.copy(),
            padded_request_to_packed=padded_request_to_packed,
            local_start=int(local_start),
            local_end=int(local_end),
        )

    def localize_token_tensor_and_gather_indices(
        self,
        request_major_token_tensor: torch.Tensor,
        request_major_gather_indices: torch.Tensor,
        *,
        num_valid_gathers: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Localize request-major tokens and request-aligned gather indices."""
        num_gathers = request_major_gather_indices.shape[0]
        request_major_gather_indices = torch.nn.functional.pad(
            request_major_gather_indices[:num_valid_gathers],
            (0, num_gathers - num_valid_gathers),
            value=-1,
        )

        source_indices = torch.tensor(
            self.local_to_request_major,
            dtype=torch.long,
            device=request_major_token_tensor.device,
        )
        source_valid = source_indices.ge(0)
        safe_source_indices = source_indices.clamp_min(0)
        local_tokens = torch.index_select(
            request_major_token_tensor, 0, safe_source_indices
        )
        source_mask_shape = (source_valid.shape[0],) + (1,) * (local_tokens.ndim - 1)
        local_tokens = torch.where(
            source_valid.reshape(source_mask_shape),
            local_tokens,
            torch.zeros_like(local_tokens),
        )

        request_to_packed_tensor = torch.tensor(
            self.padded_request_to_packed,
            dtype=torch.long,
            device=request_major_gather_indices.device,
        )
        request_gathers = request_major_gather_indices.to(torch.long)
        gather_valid = request_gathers.ge(0)
        safe_request_gathers = request_gathers.clamp_min(0)
        packed_gathers = torch.index_select(
            request_to_packed_tensor, 0, safe_request_gathers.reshape(-1)
        ).reshape(request_gathers.shape)
        owner_mask = (
            gather_valid
            & packed_gathers.ge(self.local_start)
            & packed_gathers.lt(self.local_end)
        )
        local_gathers = torch.where(
            owner_mask,
            packed_gathers - self.local_start,
            torch.full_like(packed_gathers, -1),
        )
        return local_tokens, local_gathers.to(request_major_gather_indices.dtype)

    def aggregate_request_aligned_tensor(
        self,
        local_tensor: torch.Tensor,
        owner_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Zero non-owner rows and sum request-aligned rows across PCP ranks."""
        masked = torch.where(
            owner_mask.unsqueeze(-1), local_tensor, torch.zeros_like(local_tensor)
        )
        return all_reduce_sum(masked)


class PcpShardingPlan(ABC):
    """How a step's tokens are sharded over PCP ranks and restored after.

    `prepare_real` / `prepare_dummy` overwrite the step state below; the
    runner reads it until the next prepare.
    """

    plan_name: PcpShardingPlanName
    local_reqs_per_req: int = 1
    sequence_layout_descriptor: SequenceLayoutDescriptor = (
        DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR
    )
    requires_backend_preinit: bool = False
    local_compile_token_multiple: int = 1
    uses_pcp_metadata: bool = False

    def __init__(self, pcp_size: int, pcp_rank: int, dcp_size: int) -> None:
        self.pcp_size = int(pcp_size)
        self.pcp_rank = int(pcp_rank)
        self.dcp_size = int(dcp_size)
        self.page_size = 0
        self._reset_step_state()

    def _reset_step_state(self) -> None:
        self._keepalive: list[torch.Tensor] = []
        # This rank's rows `token_slice` of the rank-major packed tokens.
        self.token_slice = slice(0, 0)
        self.global_num_tokens = 0
        self.global_padded_num_tokens = 0
        self.local_num_tokens = 0
        self.local_padded_num_tokens = 0
        # Requests of the attention metadata.
        self.local_num_reqs = 0
        # Request-major token index for each local padded row (-1 for padding).
        self.local_to_request_major_token_indices: np.ndarray | None = None
        # This rank's local row of each request-major token, -1 if another
        # rank holds it (None: `token_slice` maps it).
        self.request_major_to_local: np.ndarray | None = None
        # Global request-major sampling rows; each request's last token is
        # local row `logits_local_indices[i]` on the ranks in
        # `logits_owner_mask`. Both are on the device, uploaded in
        # `prepare_real` before the runner's input staging fence.
        self.logits_indices_cpu: torch.Tensor | None = None
        self.logits_local_indices: torch.Tensor | None = None
        self.logits_owner_mask: torch.Tensor | None = None
        # No split request: every rank holds every sampling row.
        self.logits_all_local = False

    @property
    @abstractmethod
    def max_local_num_tokens(self) -> int: ...

    def set_page_size(self, page_size: int) -> None:
        self.page_size = int(page_size)

    def configure_kv_cache(self, kv_cache_config: Any) -> None:
        del kv_cache_config

    def step_global_padded_num_tokens(
        self,
        *,
        runner: Any,
        scheduler_output: Any,
    ) -> int:
        """Return the step's global padded token count without staging."""
        num_reqs = runner.input_batch.num_reqs
        req_ids = runner.input_batch.req_ids[:num_reqs]
        q_lens = np.array(
            [
                0
                if req_id is None
                else int(scheduler_output.num_scheduled_tokens[req_id])
                for req_id in req_ids
            ],
            dtype=np.int32,
        )
        if q_lens.size == 0 or int(q_lens.sum()) <= 0:
            return 0
        local_padded = self.chunk_local_padded_num_tokens(
            runner=runner,
            scheduler_output=scheduler_output,
            start_index=0,
            num_scheduled_tokens_per_req=q_lens,
        )
        return local_padded * self.pcp_size

    @abstractmethod
    def chunk_local_padded_num_tokens(
        self,
        *,
        runner: Any,
        scheduler_output: Any,
        start_index: int,
        num_scheduled_tokens_per_req: Any,
    ) -> int:
        """Return `local_padded_num_tokens` for one chunk without staging."""

    @abstractmethod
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
        """Repack the runner's host buffers for this rank and plan the step."""

    @abstractmethod
    def prepare_dummy(
        self, *, num_tokens: int, num_reqs: int, max_num_tokens: int
    ) -> None:
        """Plan a dummy/warmup step of `num_tokens` local tokens, in the shapes
        a real step of the runner's `max_num_tokens` bucket set uses."""

    @abstractmethod
    def build_metadata(
        self,
        *,
        runner: Any,
        block_table_obj: Any,
        target_num_reqs: int,
        target_num_blocks: int,
        split_block_tables: torch.Tensor | None = None,
    ) -> PcpMetadata | None: ...

    def draft_layout(self) -> PcpDraftLayout | None:
        return None

    def split_mask(self, q_lens: Any) -> np.ndarray:
        """Which requests are split over the PCP ranks: those scheduling more
        than one token. The rest (decodes) are replicated on every rank."""
        # TODO: Spec decode verify windows also schedule several
        # tokens; tell them apart here once PCP x DCP supports spec decode.
        return np.asarray(q_lens) > 1

    def num_reqs_in_chunk(self, q_lens: Any, seq_lens: Any, capacity: int) -> int:
        """Requests that fit `capacity` local requests, given each one's
        scheduled tokens (`q_lens`; a split request can become
        `local_reqs_per_req` of them) and its context length after this step
        (`seq_lens`)."""
        del seq_lens
        if self.local_reqs_per_req == 1:
            return min(len(q_lens), max(capacity, 1))
        # TODO: Remove once the head and tail chunks share one
        # page table row.
        num_local = 0
        is_split = self.split_mask(q_lens)
        for i, split in enumerate(is_split):
            num_local += self.local_reqs_per_req if split else 1
            if num_local > capacity:
                return max(i, 1)
        return len(is_split)

    def request_distribution_counts(
        self, chunk_num_decode: int, num_reqs: int
    ) -> tuple[int, int]:
        """`(decode_end, num_reqs)` of the main attention metadata."""
        return chunk_num_decode, num_reqs

    def local_index_for_request_major_token(
        self, request_major_index: int
    ) -> int | None:
        idx = int(request_major_index)
        if self.request_major_to_local is not None:
            num_tokens = self.request_major_to_local.shape[0]
            if not 0 <= idx < num_tokens:
                raise IndexError(
                    f"request_major_index {idx} out of range for chunk of "
                    f"{num_tokens} tokens."
                )
            local = int(self.request_major_to_local[idx])
            return None if local < 0 else local
        start, stop = self.token_slice.start, self.token_slice.stop
        if not start <= idx < stop:
            return None
        return idx - start

    def _stage_logits_selection(
        self,
        device: Any,
        local_indices_cpu: torch.Tensor,
        owner_mask_cpu: torch.Tensor,
    ) -> None:
        # Upload before the runner records its input staging fence; the next
        # step's prepare waits on that fence before dropping these host tensors.
        hosts = (local_indices_cpu, owner_mask_cpu)
        self._keepalive.extend(hosts)
        self.logits_local_indices, self.logits_owner_mask = (
            t.to(device, non_blocking=True) for t in hosts
        )

    def maybe_select_logits_hidden_states(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor | None:
        """The sampling rows of every request, or None to sample from
        `finalize_hidden_states`."""
        if self.logits_local_indices is None or self.logits_owner_mask is None:
            return None
        selected = hidden_states.index_select(0, self.logits_local_indices)
        if self.logits_all_local:
            return selected
        # The owner of each request's last token contributes it, the others
        # zeros, summed over PCP.
        mask = self.logits_owner_mask
        selected = torch.where(mask.unsqueeze(1), selected, torch.zeros_like(selected))
        return all_reduce_sum(selected)

    def finalize_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states
