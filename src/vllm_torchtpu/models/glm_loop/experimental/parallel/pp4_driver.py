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
"""Folded PP4 depth-2 ping-pong driver implementing ``PipelinePhaseDriver``.

Extracted from ``src/vllm_torchtpu/runner/tpu_runner.py`` (commit ``b9816568b5``),
removing 450+ LOC of GLM-Loop-specific state machine logic from the shared
``TPUModelRunner``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch
from vllm.forward_context import set_forward_context

import vllm_torchtpu.envs as envs  # experimental-env-read: PP handoff depth
from vllm_torchtpu import utils
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.megakernel import adapter as megakernel_adapter
from vllm_torchtpu.models.glm_loop.experimental.parallel.pp4_handoff import (
    GlmLoopHandoff,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.runner.model_adapters import PipelinePhaseDriver
from vllm_torchtpu.tracing.annotation import TraceAnnotation
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

logger = init_logger(__name__)
_TOPK_INDICES = "topk_indices"


@dataclass
class _PendingPhase1:
    """Deferred Cycle-1 visit state on folded PP4 middle stages (PP1/PP2)."""

    num_tokens_padded: int
    is_dummy: bool
    generation: int | None
    positions: torch.Tensor
    attn_metadata: dict[str, Any]
    saved_topk: tuple[torch.Tensor, ...]
    boundary_topk: torch.Tensor | None
    cycle_input: torch.Tensor | None
    beta: torch.Tensor | None
    num_reqs: int
    valid_tokens: int
    trace_kwargs: dict[str, Any]
    dp_lockstep: bool
    gkv_slot_idx: int | None = None


def _handoff_depth() -> int:
    return int(envs.TPU_PP_HANDOFF_DEPTH)  # experimental-env-read: depth


class FoldedPP4PhaseDriver(PipelinePhaseDriver):
    """Depth-1/2 folded PP4 phase driver for ``GlmLoopPrefillPP4Model``."""

    handles_outgoing_topk: bool = True

    def __init__(self) -> None:
        self._handoff: GlmLoopHandoff | None = None
        self._pending: _PendingPhase1 | None = None
        self._next_step_probe: Callable[[], bool] | None = None

    @property
    def handoff(self) -> GlmLoopHandoff | None:
        return self._handoff

    @property
    def is_active(self) -> bool:
        return (
            self._handoff is not None
            and self._handoff.depth == 2
            and self._handoff.stage in (1, 2)
        )

    def set_next_step_probe(self, probe: Callable[[], bool] | None) -> None:
        self._next_step_probe = probe

    def on_model_loaded(self, runner: Any) -> None:
        from vllm.distributed.parallel_state import get_pp_group

        # Only stage 2 consumes another stage's Top-K table. Other anchors stay
        # local across both visits, including stage 2's own.
        if get_pp_group().rank_in_group == 2:
            runner._pp_topk_buffer = runner.model.model.topk_indices_buffer
            runner._pp_topk_buffer.fill_(-1)
        else:
            runner._pp_topk_buffer = None

    def extra_hbm_reserve_bytes(self, runner: Any) -> int:
        backbone = getattr(getattr(runner, "model", None), "model", None)
        gkv_pool = getattr(backbone, "gkv_pool", None)
        if gkv_pool is None:
            return 0
        hf_cfg = runner.model_config.hf_text_config
        head_size = int(hf_cfg.kv_lora_rank) + int(hf_cfg.qk_rope_head_dim)
        return gkv_pool.reserve_bytes(
            max_tokens=runner.max_num_tokens,
            depth=_handoff_depth(),
            block_size=runner.cache_config.block_size,
            head_size=head_size,
            cache_dtype=runner.cache_config.cache_dtype,
        )

    def on_kv_cache_ready(self, runner: Any) -> GlmLoopHandoff:
        config = runner.model_config.hf_text_config
        depth = _handoff_depth()
        self._handoff = GlmLoopHandoff(
            runner.device,
            runner.max_num_tokens,
            config.hidden_size,
            config.index_topk,
            cast(torch.dtype, runner.model_config.dtype),
            depth=depth,
        )
        backbone = getattr(getattr(runner, "model", None), "model", None)
        gkv_pool = getattr(backbone, "gkv_pool", None)
        if gkv_pool is not None:
            with set_vllm_model_wrapper_context(
                mesh=runner.mesh, vllm_config=runner.vllm_config
            ):
                gkv_bytes = gkv_pool.allocate(
                    runner.max_num_tokens, depth, runner.device
                )
            if gkv_bytes > 0:
                logger.info(
                    "Allocated %d persistent PP4 gathered-KV ping-pong slots "
                    "(%.2f GiB total)",
                    depth,
                    gkv_bytes / utils.GBYTES,
                )
        return self._handoff

    def _should_defer_phase1(self, runner: Any, *, more_chunks_in_step: bool) -> bool:
        """Agree across DP ranks and PP1/PP2 whether another forward follows."""
        if more_chunks_in_step:
            return True
        handoff = self._handoff
        if handoff is not None and handoff.stage == 2:
            return handoff.recv_defer_decision()

        probe = self._next_step_probe
        defer = False
        if probe is not None:
            if not runner._dp_lockstep_enabled():
                defer = bool(probe())
            else:
                from vllm.distributed.parallel_state import get_dp_group

                dp_group = get_dp_group()
                dp_size = dp_group.world_size
                if dp_size <= 1:
                    defer = bool(probe())
                else:
                    buf = torch.empty((1,), dtype=torch.int32, device="cpu")
                    for attempt in range(4):
                        buf[0] = 1 if probe() else 0
                        torch.distributed.all_reduce(
                            buf,
                            op=torch.distributed.ReduceOp.SUM,
                            group=dp_group.cpu_group,
                        )
                        ready = int(buf[0].item())
                        if ready == dp_size:
                            defer = True
                            break
                        if ready == 0:
                            break
                        if attempt < 3:
                            time.sleep(0.00025)
        if handoff is not None and handoff.stage == 1:
            handoff.send_defer_decision(defer)
        return defer

    def _post_next_recv(self) -> None:
        if self._handoff is not None:
            self._handoff.post_next()

    def _run_real_phase0(
        self,
        runner: Any,
        *,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        attn_metadata: dict[str, Any],
        num_tokens_padded: int,
        num_reqs: int,
        trace_kwargs: dict[str, Any],
    ) -> _PendingPhase1:
        handoff = self._handoff
        assert handoff is not None
        backbone = runner.model.model
        gen, phase0_inputs = handoff.start_phase0(num_tokens_padded)
        boundary_topk: torch.Tensor | None = None
        if runner._pp_topk_buffer is not None:
            received_topk = phase0_inputs.tensors.get(_TOPK_INDICES)
            if received_topk is not None:
                boundary_topk = fresh_buffer(received_topk)
        runner._pp_take_topk_indices(phase0_inputs, num_tokens_padded)
        local_num_tokens = runner._last_non_pcp_local_num_tokens
        if runner.pcp_manager is None and local_num_tokens is not None:
            valid_tokens = min(local_num_tokens, num_tokens_padded)
        else:
            valid_tokens = num_tokens_padded
        trace_name = f"ModelForwardPhase0: {num_reqs} reqs, {num_tokens_padded} toks"
        if "min_kv_len" in trace_kwargs:
            trace_name += (
                f", kv_len min={trace_kwargs['min_kv_len']} "
                f"avg={trace_kwargs['avg_kv_len']} "
                f"max={trace_kwargs['max_kv_len']}"
            )
        gkv_slot_idx, gkv_slot = backbone.gkv_pool.next_slot()
        with (
            TraceAnnotation(name=trace_name, num_reqs=num_reqs, **trace_kwargs),
            set_forward_context(
                attn_metadata,
                runner.vllm_config,
                num_tokens=num_tokens_padded,
                num_tokens_across_dp=runner._dp_num_tokens_across_dp(num_tokens_padded),
            ),
            set_vllm_model_wrapper_context(
                mesh=runner.mesh,
                vllm_config=runner.vllm_config,
                kv_cache_bundle=runner._kv_cache_bundle,
            ),
            runner._stage_timing.stage("main_forward"),
        ):
            first, saved_topk = backbone.forward_phase0(
                input_ids,
                positions,
                phase0_inputs,
                inputs_embeds,
                gkv_slot=gkv_slot,
            )
        cycle_input = first.tensors.get("cycle_input")
        beta = first.tensors.get("beta")
        handoff.finish_phase0(
            gen,
            num_tokens_padded,
            runner._pp_outgoing_tensors(first.tensors, num_tokens_padded),
        )
        return _PendingPhase1(
            num_tokens_padded=num_tokens_padded,
            is_dummy=False,
            generation=gen,
            positions=positions,
            attn_metadata=attn_metadata,
            saved_topk=saved_topk,
            boundary_topk=boundary_topk,
            cycle_input=cycle_input,
            beta=beta,
            num_reqs=num_reqs,
            valid_tokens=valid_tokens,
            trace_kwargs=trace_kwargs,
            dp_lockstep=False,
            gkv_slot_idx=gkv_slot_idx,
        )

    def _run_real_phase1(self, runner: Any, pending: _PendingPhase1) -> None:
        handoff = self._handoff
        assert handoff is not None and pending.generation is not None
        backbone = runner.model.model
        padding_state = getattr(runner, "_token_padding_state", None)
        if padding_state is not None:
            padding_state.update(pending.valid_tokens, pending.num_tokens_padded)
        second_inputs = handoff.start_phase1(
            pending.generation,
            pending.num_tokens_padded,
            cycle_input=pending.cycle_input,
            beta=pending.beta,
        )
        backbone.restore_topk(
            pending.saved_topk,
            pending.num_tokens_padded,
            boundary_topk=pending.boundary_topk,
        )
        trace_name = (
            f"ModelForwardPhase1: {pending.num_reqs} reqs, "
            f"{pending.num_tokens_padded} toks"
        )
        gkv_slot = backbone.gkv_pool.get(pending.gkv_slot_idx)
        with (
            TraceAnnotation(
                name=trace_name, num_reqs=pending.num_reqs, **pending.trace_kwargs
            ),
            set_forward_context(
                pending.attn_metadata,
                runner.vllm_config,
                num_tokens=pending.num_tokens_padded,
                num_tokens_across_dp=runner._dp_num_tokens_across_dp(
                    pending.num_tokens_padded
                ),
            ),
            set_vllm_model_wrapper_context(
                mesh=runner.mesh,
                vllm_config=runner.vllm_config,
                kv_cache_bundle=runner._kv_cache_bundle,
            ),
            runner._stage_timing.stage("main_forward"),
        ):
            phase1_out = backbone.forward_phase1(
                pending.positions, second_inputs, gkv_slot=gkv_slot
            )
        handoff.finish_phase1(
            pending.generation,
            pending.num_tokens_padded,
            runner._pp_outgoing_tensors(phase1_out.tensors, pending.num_tokens_padded),
        )

    def _run_dummy_phase0(
        self, runner: Any, bucket: int, *, dp_lockstep: bool
    ) -> _PendingPhase1:
        captured: list[_PendingPhase1] = []
        backbone = runner.model.model

        def _capture_phase0(
            *,
            input_ids: torch.Tensor | None,
            positions: torch.Tensor,
            inputs_embeds: torch.Tensor | None,
            intermediate_tensors: Any,
            attn_metadata: dict[str, Any],
            num_tokens: int,
            num_reqs: int,
            dp_lockstep: bool,
        ) -> None:
            assert intermediate_tensors is not None
            gkv_slot_idx, gkv_slot = backbone.gkv_pool.next_slot()
            backbone.forward_phase0(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                snapshot_topk=False,
                gkv_slot=gkv_slot,
            )
            captured.append(
                _PendingPhase1(
                    num_tokens_padded=num_tokens,
                    is_dummy=True,
                    generation=None,
                    positions=positions,
                    attn_metadata=attn_metadata,
                    saved_topk=(),
                    boundary_topk=None,
                    cycle_input=None,
                    beta=None,
                    num_reqs=num_reqs,
                    valid_tokens=0,
                    trace_kwargs={},
                    dp_lockstep=dp_lockstep,
                    gkv_slot_idx=gkv_slot_idx,
                )
            )
            synchronize_tensors(None, wait=not dp_lockstep)

        runner._dummy_run(
            bucket,
            runner.num_reqs_max_model_len,
            runner.max_num_blocks_per_req,
            use_max_model_len=True,
            dp_lockstep=dp_lockstep,
            _phase_forward_override=_capture_phase0,
        )
        assert len(captured) == 1
        return captured[0]

    def _run_dummy_phase1(self, runner: Any, pending: _PendingPhase1) -> None:
        backbone = runner.model.model
        padding_state = getattr(runner, "_token_padding_state", None)
        if padding_state is not None:
            padding_state.update(pending.valid_tokens, pending.num_tokens_padded)
        hidden = torch.zeros(
            (pending.num_tokens_padded, runner.model_config.get_hidden_size()),
            dtype=runner._hidden_states_dtype,
            device=runner.device,
        )
        gkv_slot = backbone.gkv_pool.get(pending.gkv_slot_idx)
        second_inputs = backbone.make_dummy_phase1_inputs(hidden)
        with (
            runner.maybe_select_dummy_loras(
                runner.lora_config,
                np.array([pending.num_tokens_padded], dtype=np.int32),
            ),
            set_forward_context(
                pending.attn_metadata,
                runner.vllm_config,
                num_tokens=pending.num_tokens_padded,
                num_tokens_across_dp=runner._dp_num_tokens_across_dp(
                    pending.num_tokens_padded
                ),
            ),
            set_vllm_model_wrapper_context(
                mesh=runner.mesh,
                vllm_config=runner.vllm_config,
                kv_cache_bundle=runner._kv_cache_bundle,
            ),
            megakernel_adapter.suppressed(runner),
        ):
            out = backbone.forward_phase1(
                pending.positions, second_inputs, gkv_slot=gkv_slot
            )
            synchronize_tensors(
                list(out.tensors.values()), wait=not pending.dp_lockstep
            )

    def _run_phase1(self, runner: Any, pending: _PendingPhase1) -> None:
        if pending.is_dummy:
            self._run_dummy_phase1(runner, pending)
        else:
            self._run_real_phase1(runner, pending)

    def _advance_phase(
        self,
        runner: Any,
        new_pending: _PendingPhase1,
        *,
        more_chunks_in_step: bool,
    ) -> None:
        prev = self._pending
        self._pending = None
        if prev is not None:
            self._run_phase1(runner, prev)
        if self._should_defer_phase1(runner, more_chunks_in_step=more_chunks_in_step):
            self._pending = new_pending
        else:
            self._run_phase1(runner, new_pending)
        self._post_next_recv()

    def run_chunk(
        self,
        runner: Any,
        *,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        attn_metadata: dict[str, Any],
        num_tokens_padded: int,
        num_reqs: int,
        trace_kwargs: dict[str, Any],
        more_chunks_in_step: bool,
    ) -> None:
        pending = self._run_real_phase0(
            runner,
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
            attn_metadata=attn_metadata,
            num_tokens_padded=num_tokens_padded,
            num_reqs=num_reqs,
            trace_kwargs=trace_kwargs,
        )
        self._advance_phase(runner, pending, more_chunks_in_step=more_chunks_in_step)

    def run_dummy_chunk(
        self,
        runner: Any,
        bucket: int,
        *,
        more_chunks_in_step: bool,
        dp_lockstep: bool = True,
    ) -> None:
        pending = self._run_dummy_phase0(runner, bucket, dp_lockstep=dp_lockstep)
        self._advance_phase(runner, pending, more_chunks_in_step=more_chunks_in_step)

    def run_handoff_warmup(
        self,
        runner: Any,
        *,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        attn_metadata: dict[str, Any],
        num_tokens: int,
    ) -> None:
        handoff = self._handoff
        assert handoff is not None
        backbone = runner.model.model
        gen, phase0_inputs = handoff.start_phase0(num_tokens)
        boundary_topk: torch.Tensor | None = None
        if runner._pp_topk_buffer is not None:
            received_topk = phase0_inputs.tensors.get(_TOPK_INDICES)
            if received_topk is not None:
                boundary_topk = fresh_buffer(received_topk)
        runner._pp_take_topk_indices(phase0_inputs, num_tokens)
        gkv_slot = backbone.gkv_pool.get(0)
        with (
            runner.maybe_select_dummy_loras(
                runner.lora_config, np.array([num_tokens], dtype=np.int32)
            ),
            set_forward_context(
                attn_metadata,
                runner.vllm_config,
                num_tokens=num_tokens,
                num_tokens_across_dp=runner._dp_num_tokens_across_dp(num_tokens),
            ),
            set_vllm_model_wrapper_context(
                mesh=runner.mesh,
                vllm_config=runner.vllm_config,
                kv_cache_bundle=runner._kv_cache_bundle,
            ),
            megakernel_adapter.suppressed(runner),
        ):
            first, saved_topk = backbone.forward_phase0(
                input_ids,
                positions,
                phase0_inputs,
                inputs_embeds,
                gkv_slot=gkv_slot,
            )
        cycle_input = first.tensors.get("cycle_input")
        beta = first.tensors.get("beta")
        handoff.finish_phase0(
            gen, num_tokens, runner._pp_outgoing_tensors(first.tensors, num_tokens)
        )
        second_inputs = handoff.start_phase1(
            gen, num_tokens, cycle_input=cycle_input, beta=beta
        )
        backbone.restore_topk(saved_topk, num_tokens, boundary_topk=boundary_topk)
        with (
            runner.maybe_select_dummy_loras(
                runner.lora_config, np.array([num_tokens], dtype=np.int32)
            ),
            set_forward_context(
                attn_metadata,
                runner.vllm_config,
                num_tokens=num_tokens,
                num_tokens_across_dp=runner._dp_num_tokens_across_dp(num_tokens),
            ),
            set_vllm_model_wrapper_context(
                mesh=runner.mesh,
                vllm_config=runner.vllm_config,
                kv_cache_bundle=runner._kv_cache_bundle,
            ),
            megakernel_adapter.suppressed(runner),
        ):
            phase1_out = backbone.forward_phase1(
                positions, second_inputs, gkv_slot=gkv_slot
            )
        handoff.finish_phase1(
            gen, num_tokens, runner._pp_outgoing_tensors(phase1_out.tensors, num_tokens)
        )
        synchronize_tensors(None, wait=False)

    def drain_pending(self, runner: Any) -> None:
        pending = self._pending
        if pending is None:
            return
        self._pending = None
        self._run_phase1(runner, pending)
        self._post_next_recv()

    def drain_handoff(self) -> None:
        if self._handoff is not None:
            self._handoff.drain()

    def augment_forward_kwargs(self, kwargs: dict[str, Any]) -> None:
        if self._handoff is not None and self._handoff.rows:
            kwargs["loop_exchange"] = self._handoff.exchange

    def end_last_stage_forward(
        self, num_tokens: int, hidden_states: torch.Tensor
    ) -> None:
        if self._handoff is not None:
            self._handoff.end_forward(None, num_tokens, output=hidden_states)

    def close(self, runner: Any = None) -> None:
        self._pending = None
        if runner is not None:
            backbone = getattr(getattr(runner, "model", None), "model", None)
            gkv_pool = getattr(backbone, "gkv_pool", None)
            if gkv_pool is not None:
                gkv_pool.release()
        if self._handoff is not None:
            self._handoff.close()
