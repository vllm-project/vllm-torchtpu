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
"""Runner-side state and microbatch snapshotting for Looping PP4.

Isolates per-microbatch Cycle 0 -> Cycle 1 state on loop stages (PP1/PP2) so
two microbatches can be simultaneously in flight inside the PP1 <-> PP2 loop:

* ``PendingLoopMicrobatch`` stores snapshotted device tensors (``positions``,
  ``attn_metadata`` tensors, local Cycle 0 anchor ``topk_indices`` buffers, and
  PP1's ``cycle_input``) so the next step's Cycle 0 forward never overwrites
  the previous microbatch's Cycle 1 inputs.
* ``LoopPPRunnerState`` owns the ``LoopPPBuffered`` transport, explicit
  incoming/outgoing Top-K buffers, HBM reserve/KV budget accounting, and
  abort/eviction pre-drain detection.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.distributed.pp_loop_buffered import (
    LoopPPBuffered,
    loop_pp_hbm_reserve_bytes,
)
from vllm_torchtpu.models.vllm.glm_loop.layout import GlmLoopPPPlan
from vllm_torchtpu.models.vllm.glm_loop.model import CYCLE_INPUT_KEY
from vllm_torchtpu.utils import fresh_buffer

_TOPK_INDICES = "topk_indices"


def _clone_value(value: Any, seen: dict[int, Any]) -> Any:
    """Clone tensors inside an attention metadata object once per unique id."""
    obj_id = id(value)
    if obj_id in seen:
        return seen[obj_id]
    if isinstance(value, torch.Tensor):
        cloned = fresh_buffer(value)
        seen[obj_id] = cloned
        return cloned
    if isinstance(value, tuple):
        out = tuple(_clone_value(item, seen) for item in value)
        seen[obj_id] = out
        return out
    if isinstance(value, list):
        out = [_clone_value(item, seen) for item in value]
        seen[obj_id] = out
        return out
    if isinstance(value, dict):
        out = {k: _clone_value(v, seen) for k, v in value.items()}
        seen[obj_id] = out
        return out
    return value


def snapshot_attn_metadata(attn_metadata: Any) -> Any:
    """Snapshot per-layer attention metadata tensors for a deferred Cycle 1 pass.

    ``TPUModelRunner._prepare_inputs`` reuses persistent staging buffers across
    steps. All layers in the same KV cache group share one metadata instance,
    so deduplicating by ``id(meta)`` clones only ~2 tiny metadata objects.
    """
    if attn_metadata is None:
        return None
    if isinstance(attn_metadata, dict):
        seen_objs: dict[int, Any] = {}
        seen_tensors: dict[int, Any] = {}
        out: dict[Any, Any] = {}
        for layer_name, meta in attn_metadata.items():
            meta_id = id(meta)
            if meta_id in seen_objs:
                out[layer_name] = seen_objs[meta_id]
                continue
            cloned_meta = copy.copy(meta)
            if hasattr(cloned_meta, "__dict__"):
                for field_name, field_val in list(cloned_meta.__dict__.items()):
                    if isinstance(field_val, (torch.Tensor, list, tuple, dict)):
                        setattr(
                            cloned_meta,
                            field_name,
                            _clone_value(field_val, seen_tensors),
                        )
            seen_objs[meta_id] = cloned_meta
            out[layer_name] = cloned_meta
        return out
    seen_tensors = {}
    cloned_meta = copy.copy(attn_metadata)
    if hasattr(cloned_meta, "__dict__"):
        for field_name, field_val in list(cloned_meta.__dict__.items()):
            if isinstance(field_val, (torch.Tensor, list, tuple, dict)):
                setattr(cloned_meta, field_name, _clone_value(field_val, seen_tensors))
    return cloned_meta


@dataclass
class PendingLoopMicrobatch:
    """Deferred Cycle 1 state held on PP1/PP2 between Cycle 0 and Cycle 1."""

    is_dummy: bool
    num_tokens_padded: int
    positions: torch.Tensor | None = None
    attn_metadata: Any = None
    saved_topk: tuple[torch.Tensor, ...] = ()
    cycle_input: torch.Tensor | None = None
    num_tokens_across_dp: torch.Tensor | None = None
    req_ids: frozenset[str] = frozenset()

    @classmethod
    def dummy(cls, num_tokens_padded: int) -> PendingLoopMicrobatch:
        return cls(is_dummy=True, num_tokens_padded=int(num_tokens_padded))


class LoopPPRunnerState:
    """Runner-side controller for a looping pipeline model (e.g. GLM-5.4 PP4)."""

    def __init__(
        self,
        plan: GlmLoopPPPlan,
        hidden_spec: tuple[tuple[int, ...], torch.dtype],
        topk_spec: tuple[tuple[int, ...], torch.dtype] | None,
        incoming_topk: torch.Tensor | None,
        outgoing_topk: dict[int, torch.Tensor],
        cycle0_topk: tuple[torch.Tensor, ...],
    ) -> None:
        self.plan = plan
        self.hidden_spec = hidden_spec
        self.topk_spec = topk_spec
        self.incoming_topk = incoming_topk
        self.outgoing_topk = dict(outgoing_topk)
        self.cycle0_topk = tuple(cycle0_topk)
        self.handoff: LoopPPBuffered | None = None
        self.pending: PendingLoopMicrobatch | None = None

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        model_config: Any,
        device: torch.device,
    ) -> LoopPPRunnerState | None:
        inner = getattr(model, "model", None)
        plan = getattr(inner, "pp_loop_plan", None)
        if plan is None or not plan.is_looping_pp:
            return None
        hidden_size = int(model_config.hf_text_config.hidden_size)
        dtype = model_config.dtype
        hidden_spec = ((hidden_size,), dtype)

        incoming_topk: torch.Tensor | None = getattr(
            inner, "pp_incoming_topk_buffer", None
        )
        outgoing_topk: dict[int, torch.Tensor] = dict(
            getattr(inner, "pp_outgoing_topk_buffers", {})
        )
        cycle0_topk: tuple[torch.Tensor, ...] = tuple(
            getattr(inner, "pp_cycle0_topk_buffers", ())
        )
        # Initialize all Top-K buffers to -1 ("no token").
        seen_ids: set[int] = set()
        for buf in (
            *(b for b in (incoming_topk,) if b is not None),
            *outgoing_topk.values(),
            *cycle0_topk,
        ):
            if id(buf) not in seen_ids:
                seen_ids.add(id(buf))
                buf.fill_(-1)

        sample_topk: torch.Tensor | None = getattr(inner, "topk_indices_buffer", None)
        topk_spec = (
            (tuple(sample_topk.shape[1:]), sample_topk.dtype)
            if sample_topk is not None
            else None
        )
        return cls(
            plan=plan,
            hidden_spec=hidden_spec,
            topk_spec=topk_spec,
            incoming_topk=incoming_topk,
            outgoing_topk=outgoing_topk,
            cycle0_topk=cycle0_topk,
        )

    def build_handoff(
        self, device: torch.device, max_rows: int, depth: int
    ) -> LoopPPBuffered:
        if self.handoff is None:
            self.handoff = LoopPPBuffered(
                plan=self.plan,
                device=device,
                max_rows=max_rows,
                hidden_spec=self.hidden_spec,
                topk_spec=self.topk_spec,
                cycle_input_key=CYCLE_INPUT_KEY,
                topk_key=_TOPK_INDICES,
                depth=depth,
            )
            self.handoff.warmup()
        return self.handoff

    def hbm_reserve_bytes(
        self, max_rows: int, depth: int, zero_residual_rows: int
    ) -> int:
        hop_templates: dict[int, dict[str, tuple[tuple[int, ...], torch.dtype]]] = {}
        for pass_idx in range(self.plan.num_passes):
            out_hop = self.plan.outgoing_hop(pass_idx)
            if out_hop is None:
                continue
            tmpl: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
                "hidden_states": self.hidden_spec
            }
            if out_hop.carries_topk and self.topk_spec is not None:
                tmpl[_TOPK_INDICES] = self.topk_spec
            if out_hop.carries_cycle_input:
                tmpl[CYCLE_INPUT_KEY] = self.hidden_spec
            hop_templates[pass_idx] = tmpl
        return loop_pp_hbm_reserve_bytes(
            max_rows=max_rows,
            hop_templates=hop_templates,
            residual_spec=self.hidden_spec,
            depth=depth,
            zero_residual_rows=zero_residual_rows,
        )

    def kv_budget_scale(self, kv_cache_specs: dict[str, Any]) -> float:
        """HBM budget scale for disjoint Full + SWA backing tensors on PP1/PP2."""
        if not self.plan.is_loop_stage or not kv_cache_specs:
            return 1.0
        from vllm.v1.kv_cache_interface import MLAAttentionSpec, SlidingWindowMLASpec

        n_swa = sum(
            1
            for spec in kv_cache_specs.values()
            if isinstance(spec, SlidingWindowMLASpec)
        )
        if n_swa == 0:
            return 1.0
        n_full = sum(
            1
            for spec in kv_cache_specs.values()
            if isinstance(spec, MLAAttentionSpec)
            and not isinstance(spec, SlidingWindowMLASpec)
        )
        if n_full == 0:
            return 1.0
        # HMA budgets max(n_full, n_swa) overlaid regions, while disjoint
        # allocation materializes n_full + n_swa physical layer tensors.
        return max(n_full, n_swa) / (n_full + n_swa)

    def take_incoming_topk(
        self,
        pass_idx: int,
        intermediate_tensors: IntermediateTensors | None,
        rows: int,
    ) -> None:
        if pass_idx != 0 or self.incoming_topk is None or intermediate_tensors is None:
            return
        received = intermediate_tensors.tensors.pop(_TOPK_INDICES, None)
        if received is None:
            raise RuntimeError(
                f"Loop PP stage {self.plan.pp_rank} pass 0 expected incoming "
                f"{_TOPK_INDICES!r} but received {sorted(intermediate_tensors.tensors)}"
            )
        self.incoming_topk[:rows].copy_(received)

    def outgoing_tensors(
        self,
        pass_idx: int,
        tensors: dict[str, torch.Tensor],
        rows: int,
    ) -> dict[str, torch.Tensor]:
        buf = self.outgoing_topk.get(pass_idx)
        if buf is None:
            return tensors
        return {**tensors, _TOPK_INDICES: fresh_buffer(buf[:rows])}

    def make_pending(
        self,
        *,
        positions: torch.Tensor,
        attn_metadata: Any,
        cycle_input: torch.Tensor | None,
        num_tokens_padded: int,
        num_tokens_across_dp: torch.Tensor | None,
        req_ids: frozenset[str],
    ) -> PendingLoopMicrobatch:
        saved_topk = tuple(
            fresh_buffer(buf[:num_tokens_padded]) for buf in self.cycle0_topk
        )
        return PendingLoopMicrobatch(
            is_dummy=False,
            num_tokens_padded=num_tokens_padded,
            positions=fresh_buffer(positions),
            attn_metadata=snapshot_attn_metadata(attn_metadata),
            saved_topk=saved_topk,
            cycle_input=(
                fresh_buffer(cycle_input) if cycle_input is not None else None
            ),
            num_tokens_across_dp=num_tokens_across_dp,
            req_ids=req_ids,
        )

    def restore_cycle0_topk(self, pending: PendingLoopMicrobatch) -> None:
        rows = pending.num_tokens_padded
        for buf, saved in zip(self.cycle0_topk, pending.saved_topk, strict=True):
            buf[:rows].copy_(saved)

    def needs_pre_drain(self, finished_req_ids: set[str]) -> bool:
        """True if any finished/aborted request is still in ``self.pending``."""
        if self.pending is None or self.pending.is_dummy or not finished_req_ids:
            return False
        return not self.pending.req_ids.isdisjoint(finished_req_ids)
