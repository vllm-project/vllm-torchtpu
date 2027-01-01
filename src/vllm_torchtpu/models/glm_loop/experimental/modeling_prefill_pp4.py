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
"""Dedicated Folded PP4 x DP4/EP4 Prefill backbone for GLM-Loop.

Stage schedule:
* PP0: prelude slots ``[0..25]``
* PP1: Cycle-0 ``[26..39]`` (Phase 0) + Cycle-1 ``[54..67]`` (Phase 1)
* PP2: Cycle-0 ``[40..53]`` (Phase 0) + Cycle-1 ``[68..81]`` (Phase 1)
* PP3: coda slots ``[82..105]``

Zero DCP/Decode branches, zero ``jax.lax.cond``, and zero ``layer.__dict__``
side-channel mutations: persistent gathered-KV buffers flow explicitly via
``GkvSlotHandle`` into ``PrefillPP4Cycle0MLAAttention`` and
``PrefillPP4Cycle1MLAAttention``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn as nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.deepseek_v2 import DeepseekV2Model
from vllm.model_executor.models.utils import PPMissingLayer, make_layers
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import VllmTPUMLAAttention
from vllm_torchtpu.models.glm_loop.experimental.adapter.mla_common import (
    GkvSlotHandle,
)
from vllm_torchtpu.models.glm_loop.experimental.adapter.prefill_pp4_mla import (
    PrefillPP4Cycle0MLAAttention,
    PrefillPP4Cycle1MLAAttention,
    forward_pp4_mla_wrapper,
)
from vllm_torchtpu.models.glm_loop.experimental.ops.gkv_slots import GATHERED_KV_SLOTS
from vllm_torchtpu.models.glm_loop.experimental.parallel.pp4_gkv_pool import (
    GlmLoopPP4GkvPool,
)
from vllm_torchtpu.models.glm_loop.experimental.plan import (
    GlmLoopPlan,
    resolve_glm_loop_plan,
)
from vllm_torchtpu.models.glm_loop.layers import (
    GlmLoopCycleState,
    GlmLoopSlotBuilder,
    enter_loop_region,
    normalize_positions,
)
from vllm_torchtpu.models.glm_loop.layout import (
    expand_glm_loop_config,
    glm_loop_pp4_partition,
    glm_loop_pp4_phases,
)
from vllm_torchtpu.utils import fresh_buffer


def _mla_core_of(layer: nn.Module) -> Any:
    self_attn = getattr(layer, "self_attn", None)
    wrapper = getattr(self_attn, "mla_attn", None)
    return getattr(wrapper, "mla_attn", None)


def _forward_pp4_layer(
    layer: nn.Module,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    *,
    gkv_slot: GkvSlotHandle | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one decoder slot, passing ``gkv_slot`` explicitly without side channels."""
    core = _mla_core_of(layer)
    if gkv_slot is None or not isinstance(
        core, (PrefillPP4Cycle0MLAAttention, PrefillPP4Cycle1MLAAttention)
    ):
        return layer(positions, hidden_states, residual)
    if residual is None:
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)
    else:
        hidden_states, residual = layer.input_layernorm(hidden_states, residual)
    hidden_states = forward_pp4_mla_wrapper(
        layer.self_attn.mla_attn, positions, hidden_states, gkv_slot=gkv_slot
    )
    hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)
    hidden_states = layer.mlp(hidden_states)
    return hidden_states, residual


@support_torch_compile(dynamic_arg_dims={"positions": 0, "intermediate_tensors": 0})
class _GlmLoopPP4Phase1Graph(nn.Module):
    """Distinct TorchDynamo compile wrapper for PP1/PP2 Cycle-1 visit."""

    backbone: GlmLoopPrefillPP4Model

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str,
        backbone: GlmLoopPrefillPP4Model,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        # Non-submodule reference keeps one parameter owner for weight loading.
        self.__dict__["backbone"] = backbone

    def forward(
        self,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors,
        gathered_kv_slot: tuple[torch.Tensor, ...] | None = None,
    ) -> IntermediateTensors:
        return self.backbone._run_phase(
            positions,
            intermediate_tensors,
            phase=1,
            gathered_kv_slot=gathered_kv_slot,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class GlmLoopPrefillPP4Model(DeepseekV2Model):
    """Dedicated Folded PP4 x DP4/EP4 Prefill backbone."""

    loop_damp_gates: nn.ModuleList

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        plan: GlmLoopPlan | None = None,
    ) -> None:
        nn.Module.__init__(self)
        base_prefix = prefix or "model"
        self.prefix = base_prefix
        self.plan = plan or resolve_glm_loop_plan(vllm_config)
        config = vllm_config.model_config.hf_text_config
        layout = expand_glm_loop_config(config)
        self.config = config
        self.loop_layout = layout
        self.quant_config = vllm_config.quant_config
        self.device = current_platform.device_type
        self.vocab_size = config.vocab_size
        self.use_mha = False
        self.is_v32 = True

        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
            device=self.device,
        )

        pp = get_pp_group()
        rank = int(pp.rank_in_group)
        self._is_first_rank = bool(pp.is_first_rank)
        self._is_last_rank = bool(pp.is_last_rank)
        if self._is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=f"{base_prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.phases: tuple[tuple[int, ...], ...] = glm_loop_pp4_phases(
            rank, layout.effective_layers
        )
        cycle0_idx_by_slot: dict[int, int] = (
            {slot: i for i, slot in enumerate(self.phases[0])}
            if len(self.phases) == 2
            else {}
        )
        allow_compact_window = self.plan.compact_swa128

        def _bind_pp4_cycle1(
            dst_mla: VllmTPUMLAAttention,
            *,
            source_mla: VllmTPUMLAAttention,
            window_size: int,
            swa_kv_cache: bool,
            dcp_sharded: bool,
        ) -> PrefillPP4Cycle1MLAAttention:
            src_slot = getattr(source_mla, "_pp4_slot_layer_idx", 0)
            return PrefillPP4Cycle1MLAAttention.bind(
                dst_mla,
                source_mla=source_mla,
                window_size=window_size,
                swa_kv_cache=swa_kv_cache,
                dcp_sharded=dcp_sharded,
                slot_layer_idx=src_slot,
                allow_compact_window=allow_compact_window,
            )

        slot_builder = GlmLoopSlotBuilder(
            vllm_config=vllm_config,
            text_config=config,
            layout=layout,
            shared_buffer=self.topk_indices_buffer,
            bind_later_cycle_mla=_bind_pp4_cycle1,
        )
        self.start_layer, self.end_layer, self.layers = self._build_folded_layers(
            slot_builder, rank, f"{base_prefix}.layers", cycle0_idx_by_slot
        )
        self._cycle0_topk_buffers = list(
            {id(b): b for b in slot_builder.slot_buffers.values()}.values()
        )

        self.boundary_topk: torch.Tensor | None = None
        self.cycle0_anchor_buffers: tuple[torch.Tensor, ...] = ()
        source_mlas: list[Any] = []
        target_mlas: list[tuple[int, Any]] = []
        if rank == 1:
            self.boundary_topk = slot_builder.slot_buffers[self.phases[0][-1]]
        if len(self.phases) == 2:
            self.prefix = f"{base_prefix}.pp{rank}_cycle0"
            anchors: list[torch.Tensor] = []
            seen_anchors: set[int] = set()
            for slot in self.phases[0]:
                if config.index_topk_pattern[slot] == "F":
                    buf = slot_builder.slot_buffers[slot]
                    if id(buf) not in seen_anchors:
                        seen_anchors.add(id(buf))
                        anchors.append(buf)
                core = _mla_core_of(self.layers[slot])
                if core is not None:
                    source_mlas.append(core)
            self.cycle0_anchor_buffers = tuple(anchors)
            for idx, slot in enumerate(self.phases[1]):
                core = _mla_core_of(self.layers[slot])
                if core is not None:
                    target_mlas.append((idx, core))

        self.gkv_pool = GlmLoopPP4GkvPool(
            source_mlas=source_mlas,
            target_mlas=target_mlas,
            index_topk=int(config.index_topk),
            enabled=self.plan.share_gather_kv and self.plan.use_slot_gkv,
        )

        if pp.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.aux_hidden_state_layers: tuple[int, ...] = ()
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        self.fused_shared_expert_layers: frozenset[int] = frozenset()
        self.loop_damp_gates = nn.ModuleList(
            nn.Linear(config.hidden_size, 1, bias=True) for _ in range(layout.cycles)
        )

        self.second_phase: _GlmLoopPP4Phase1Graph | None = (
            _GlmLoopPP4Phase1Graph(
                vllm_config=vllm_config,
                prefix=f"{base_prefix}.pp{rank}_cycle1",
                backbone=self,
            )
            if len(self.phases) == 2
            else None
        )

    def _build_folded_layers(
        self,
        slot_builder: GlmLoopSlotBuilder,
        rank: int,
        prefix: str,
        cycle0_idx_by_slot: dict[int, int],
    ) -> tuple[int, int, nn.ModuleList]:
        """Map vLLM's contiguous PP slice onto folded noncontiguous slots."""
        slots = tuple(i for phase in self.phases for i in phase)
        offset = sum(glm_loop_pp4_partition(self.loop_layout.effective_layers)[:rank])

        def build_local(prefix: str) -> nn.Module:
            base, index = prefix.rsplit(".", 1)
            slot = slots[int(index) - offset]
            layer = slot_builder.build(f"{base}.{slot}")
            if slot in cycle0_idx_by_slot:
                core = _mla_core_of(layer)
                if isinstance(core, VllmTPUMLAAttention):
                    PrefillPP4Cycle0MLAAttention.bind(
                        core, slot_layer_idx=cycle0_idx_by_slot[slot]
                    )
            return layer

        start, end, layers = make_layers(
            self.loop_layout.effective_layers, build_local, prefix=prefix
        )
        if (start, end) != (offset, offset + len(slots)):
            raise ValueError("Inconsistent GLM Loop PP4 layer partition")
        local = {slot: layers[start + i] for i, slot in enumerate(slots)}
        return (
            start,
            end,
            nn.ModuleList(
                local[i] if i in local else PPMissingLayer()
                for i in range(self.loop_layout.effective_layers)
            ),
        )

    def _enter_region(
        self,
        slot: int,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        state: GlmLoopCycleState,
    ) -> tuple[torch.Tensor, None]:
        return enter_loop_region(
            self.loop_layout,
            self.loop_damp_gates,
            slot,
            hidden_states,
            residual,
            state,
        )

    def _run_phase(
        self,
        positions: torch.Tensor,
        inputs: IntermediateTensors,
        *,
        phase: int,
        gathered_kv_slot: tuple[torch.Tensor, ...] | None = None,
    ) -> IntermediateTensors:
        """Execute one folded PP4 visit (Phase 0 or Phase 1) on PP1/PP2."""
        hidden = inputs["hidden_states"]
        residual: torch.Tensor | None = inputs["residual"]
        state = (
            GlmLoopCycleState(inputs["cycle_input"], inputs["beta"].reshape(-1, 1))
            if phase == 1
            else GlmLoopCycleState()
        )
        slots = self.phases[phase]
        if slots[0] in self.loop_layout.cycle_starts:
            hidden, residual = self._enter_region(slots[0], hidden, residual, state)
        positions_1d = normalize_positions(positions)

        gkv_handle: GkvSlotHandle | None = None
        topk = int(self.config.index_topk)
        if (
            gathered_kv_slot is not None
            and self.gkv_pool.num_source_layers > 0
            and positions_1d.shape[0] % GATHERED_KV_SLOTS == 0
            and topk % (GATHERED_KV_SLOTS * 4) == 0
        ):
            gkv_handle = GkvSlotHandle.from_flat(
                gathered_kv_slot, num_local_layers=self.gkv_pool.num_source_layers
            )

        for slot in slots:
            hidden, residual = _forward_pp4_layer(
                self.layers[slot], positions_1d, hidden, residual, gkv_slot=gkv_handle
            )

        if slots[-1] + 1 == self.loop_layout.first_coda_slot:
            hidden, _ = self._enter_region(slots[-1] + 1, hidden, residual, state)
            residual = torch.zeros_like(hidden)
        assert residual is not None
        result: dict[str, torch.Tensor] = {
            "hidden_states": hidden,
            "residual": residual,
        }
        if state.cycle_input is not None:
            assert state.beta is not None
            result["cycle_input"] = state.cycle_input
            result["beta"] = state.beta
        return IntermediateTensors(result)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        gathered_kv_slot: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if len(self.phases) == 2:
            assert intermediate_tensors is not None
            return self._run_phase(
                positions,
                intermediate_tensors,
                phase=0,
                gathered_kv_slot=gathered_kv_slot,
            )

        positions_1d = normalize_positions(positions)
        if self._is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                assert input_ids is not None
                hidden_states = self.embed_input_ids(input_ids)
            residual: torch.Tensor | None = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        for slot in self.phases[0]:
            hidden_states, residual = self.layers[slot](
                positions_1d, hidden_states, residual
            )

        if not self._is_last_rank:
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    "residual": (
                        residual
                        if residual is not None
                        else torch.zeros_like(hidden_states)
                    ),
                }
            )

        if residual is None:
            return cast(torch.Tensor, self.norm(hidden_states))
        hidden_states, _ = cast(
            tuple[torch.Tensor, torch.Tensor], self.norm(hidden_states, residual)
        )
        return hidden_states

    def snapshot_topk(self, rows: int) -> tuple[torch.Tensor, ...]:
        """Copy local Cycle-0 anchor Top-K rows into independent buffers."""
        return tuple(fresh_buffer(buf[:rows]) for buf in self.cycle0_anchor_buffers)

    def restore_topk(
        self,
        saved: tuple[torch.Tensor, ...],
        rows: int,
        *,
        boundary_topk: torch.Tensor | None = None,
    ) -> None:
        """Restore saved Top-K tables before Phase 1 of that microbatch."""
        if boundary_topk is not None:
            if rows == self.topk_indices_buffer.shape[0]:
                self.topk_indices_buffer.copy_(boundary_topk)
            else:
                self.topk_indices_buffer[:rows].copy_(boundary_topk)
        for buf, snap in zip(self.cycle0_anchor_buffers, saved, strict=True):
            if rows == buf.shape[0]:
                buf.copy_(snap)
            else:
                buf[:rows].copy_(snap)

    def forward_phase0(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors,
        inputs_embeds: torch.Tensor | None = None,
        *,
        snapshot_topk: bool = True,
        gkv_slot: GkvSlotHandle | None = None,
    ) -> tuple[IntermediateTensors, tuple[torch.Tensor, ...]]:
        """Run Cycle-0 visit on a middle stage (PP1/PP2) and snapshot Top-K."""
        assert self.second_phase is not None
        flat_slot = None if gkv_slot is None else gkv_slot.to_flat()
        first = cast(Callable[..., Any], self)(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            gathered_kv_slot=flat_slot,
        )
        assert isinstance(first, IntermediateTensors)
        rows = first["hidden_states"].shape[0]
        saved_topk = self.snapshot_topk(rows) if snapshot_topk else ()
        if self.boundary_topk is not None and snapshot_topk:
            first["boundary_topk"] = fresh_buffer(self.boundary_topk[:rows])
        return first, saved_topk

    def forward_phase1(
        self,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors,
        *,
        gkv_slot: GkvSlotHandle | None = None,
    ) -> IntermediateTensors:
        """Run Cycle-1 visit on a middle stage (PP1/PP2)."""
        assert self.second_phase is not None
        flat_slot = None if gkv_slot is None else gkv_slot.to_flat()
        return self.second_phase(
            positions, intermediate_tensors, gathered_kv_slot=flat_slot
        )

    def make_dummy_phase1_inputs(self, hidden: torch.Tensor) -> IntermediateTensors:
        """Build zero return-trip tensors matching the real Phase-1 signature."""
        rows = hidden.shape[0]
        beta_shape = (rows, 1) if self.boundary_topk is not None else (rows,)
        return IntermediateTensors(
            {
                "hidden_states": hidden,
                "residual": torch.zeros_like(hidden),
                "cycle_input": torch.zeros_like(hidden),
                "beta": hidden.new_zeros(beta_shape),
            }
        )

    def forward_with_exchange(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        *,
        loop_exchange: Callable[[IntermediateTensors], IntermediateTensors]
        | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        """Run depth-1 / profile / standalone-warmup forward across both phases."""
        if self.second_phase is None:
            return cast(Callable[..., Any], self)(
                input_ids, positions, intermediate_tensors, inputs_embeds
            )
        assert intermediate_tensors is not None
        gkv_slot = self.gkv_pool.get(0)
        flat_slot = None if gkv_slot is None else gkv_slot.to_flat()
        first = cast(Callable[..., Any], self)(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            gathered_kv_slot=flat_slot,
        )
        assert isinstance(first, IntermediateTensors)
        if self.boundary_topk is not None:
            first["boundary_topk"] = fresh_buffer(
                self.boundary_topk[: first["hidden_states"].shape[0]]
            )
        if loop_exchange is not None:
            second = loop_exchange(first)
        else:
            hidden = first["hidden_states"] + first["residual"]
            second = IntermediateTensors(
                {
                    "hidden_states": hidden,
                    "residual": torch.zeros_like(hidden),
                    "cycle_input": (
                        first["cycle_input"]
                        if self.boundary_topk is not None
                        else torch.zeros_like(hidden)
                    ),
                    "beta": (
                        first["beta"]
                        if self.boundary_topk is not None
                        else hidden.new_zeros((hidden.shape[0],))
                    ),
                }
            )
        return self.second_phase(positions, second, gathered_kv_slot=flat_slot)
