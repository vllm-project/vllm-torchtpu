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
"""vLLM 0.34 decode schedulers for the GLM DCP fold's scratch reserve.

A fold decode (TPU_RAIDEN_GLM_DCP_FOLD) lands a load's head group, whose first
target page holds live prefix content, in a scratch block outside the
scheduler's pool. The scheduler's BlockPool must never hand those blocks out,
so the reserve is split off before vLLM's Scheduler builds its KV cache
manager: the scheduler gets the pool less the reserve, the workers keep every
block (``tpu_connector.glm_dcp_fold_scheduler_reserve``), and the reserved ids
are bound to the scheduler-side connector, which leases them per load.

The reserve is sized to --max-num-inflight-kv-loads, the cap on loads holding
blocks before they run: a load holds its scratch from its allocation until
every rank has reported its receive terminal, which is when vLLM stops
counting it as in flight. Under the lane wire a load needs at most one scratch
block (its head group's landing block).

Run the decode with ``--scheduler-cls
vllm_torchtpu.core.glm_dcp_fold_scheduler.GlmDcpFoldAsyncScheduler`` (or
``GlmDcpFoldScheduler`` without async scheduling). Without the fold both
classes are vLLM's own.

The fold's smoke fault injection (``_glm_dcp_fold_test_hooks``) also lives
here: the scheduler aborts marked requests at the two points a client abort
races the fold, and returns their abort outputs with the next
update_from_output.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def _split_fold_scratch(args: tuple, kwargs: dict) -> tuple[tuple, dict, tuple]:
    """Returns the constructor arguments with the scheduler's KV cache config
    less the fold's scratch reserve, and the reserved block ids."""
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        glm_dcp_fold_scheduler_reserve,
    )

    vllm_config = kwargs["vllm_config"] if "vllm_config" in kwargs else args[0]
    if "kv_cache_config" in kwargs:
        config, reserved = glm_dcp_fold_scheduler_reserve(
            vllm_config, kwargs["kv_cache_config"]
        )
        return args, {**kwargs, "kv_cache_config": config}, reserved
    config, reserved = glm_dcp_fold_scheduler_reserve(vllm_config, args[1])
    return (args[0], config, *args[2:]), kwargs, reserved


def _fold_test_hooks_on(vllm_config: Any) -> bool:
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        _glm_dcp_fold_test_hooks,
    )

    return _glm_dcp_fold_test_hooks(vllm_config) is not None


if TYPE_CHECKING:
    _MixinBase = Scheduler
else:
    _MixinBase = object


class _GlmDcpFoldMixin(_MixinBase):
    """Overrides for vLLM's Scheduler; see the module docstring."""

    def __init__(self, *args, **kwargs) -> None:
        args, kwargs, fold_scratch = _split_fold_scratch(args, kwargs)
        super().__init__(*args, **kwargs)
        if fold_scratch:
            assert self.connector is not None
            cast(Any, self.connector).bind_fold_scratch(fold_scratch)
        self._fold_test_aborts = bool(fold_scratch) and _fold_test_hooks_on(
            self.vllm_config
        )
        self._fold_test_outputs: list = []

    def schedule(self, *args, **kwargs):
        output = super().schedule(*args, **kwargs)
        if self._fold_test_aborts:
            # foldnameabort: an abort that reaches the scheduler right after
            # the metadata naming the load was built.
            names = getattr(output.kv_connector_metadata, "fold_list", None) or ()
            self._fold_test_abort([r for r in names if "foldnameabort" in r], "named")
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        if self._fold_test_aborts:
            # foldreadyabort: an abort processed just before the output that
            # carries the load's last ready report, as EngineCore drains its
            # abort queue; under the async scheduler the next step is already
            # scheduled by then.
            from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
                _glm_dcp_fold_parse_ready,
            )

            kv = model_runner_output.kv_connector_output
            ready = [
                parsed[1]
                for key in ((kv.finished_recving or ()) if kv is not None else ())
                if (parsed := _glm_dcp_fold_parse_ready(key)) is not None
            ]
            self._fold_test_abort(
                [r for r in ready if "foldreadyabort" in r], "last ready report"
            )
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        if self._fold_test_outputs:
            from vllm.v1.engine import EngineCoreOutputs

            for client_index, out in self._fold_test_outputs:
                eco = outputs.get(client_index)
                if eco is None:
                    outputs[client_index] = EngineCoreOutputs(outputs=[out])
                else:
                    eco.outputs.append(out)
            self._fold_test_outputs.clear()
        return outputs

    def _fold_test_abort(self, req_ids: list[str], where: str) -> None:
        if not req_ids:
            return
        from vllm.v1.engine import EngineCoreOutput

        for request in self.finish_requests(req_ids, RequestStatus.FINISHED_ABORTED):
            self._fold_test_outputs.append(
                (
                    request.client_index,
                    EngineCoreOutput(
                        request_id=request.request_id,
                        new_token_ids=[],
                        finish_reason=request.get_finished_reason(),
                        events=request.take_events(),
                        trace_headers=request.trace_headers,
                    ),
                )
            )
        logger.warning(
            "GLM DCP fold smoke: the scheduler aborts %s at the %s", req_ids, where
        )


class GlmDcpFoldScheduler(_GlmDcpFoldMixin, Scheduler):
    pass


class GlmDcpFoldAsyncScheduler(_GlmDcpFoldMixin, AsyncScheduler):
    pass
