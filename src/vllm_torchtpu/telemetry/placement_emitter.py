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
"""Publishes the engine's parallel configuration: an info gauge and a log line."""

from __future__ import annotations

import functools
import json
from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING, Any, cast

from prometheus_client import Gauge

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ParallelConfig
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core_client import AsyncMPClient

logger = init_logger(__name__)


@dataclass(frozen=True)
class ParallelSummary:
    """``ParallelConfig`` fields; ``world_size`` is one engine, not its DP replicas."""

    tensor_parallel_size: int
    pipeline_parallel_size: int
    data_parallel_size: int
    enable_expert_parallel: bool
    prefill_context_parallel_size: int
    decode_context_parallel_size: int
    world_size: int
    nnodes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parallel_summary(parallel_config: ParallelConfig) -> ParallelSummary:
    return ParallelSummary(
        tensor_parallel_size=parallel_config.tensor_parallel_size,
        pipeline_parallel_size=parallel_config.pipeline_parallel_size,
        data_parallel_size=parallel_config.data_parallel_size,
        enable_expert_parallel=parallel_config.enable_expert_parallel,
        prefill_context_parallel_size=parallel_config.prefill_context_parallel_size,
        decode_context_parallel_size=parallel_config.decode_context_parallel_size,
        world_size=parallel_config.world_size,
        nnodes=parallel_config.nnodes,
    )


# TODO(https://github.com/vllm-project/vllm/issues/77268): Remove this gauge
# once the pinned vLLM publishes `vllm:parallel_config_info` itself.
#
# Registered at first use: vLLM's `PrometheusStatLogger` unregisters every
# `vllm:` collector when the engine client is built, after this module is
# imported.
@functools.cache
def _parallel_config_gauge() -> Gauge:
    return Gauge(
        name="vllm:parallel_config_info",
        documentation="Information of the LLMEngine ParallelConfig",
        labelnames=["engine", *(field.name for field in fields(ParallelSummary))],
        # Several API server processes publish the same series; keep one.
        multiprocess_mode="mostrecent",
    )


def publish_placement(engine_client: AsyncLLM) -> None:
    """Publishes the report once, from the API server's lifespan startup."""
    summary = parallel_summary(engine_client.vllm_config.parallel_config)
    summary_dict = summary.to_dict()
    # The tracing decorator on vLLM's client factory hides the client's type.
    core = cast("AsyncMPClient", engine_client.engine_core)
    # One series per engine this API server manages, under the data-parallel
    # rank that vLLM labels its own per-engine metrics with.
    for engine in core.engine_ranks_managed:
        _parallel_config_gauge().labels(engine=engine, **summary_dict).set(1)
    logger.info(
        "rank_placement %s", json.dumps({"parallel": summary_dict}, sort_keys=True)
    )
