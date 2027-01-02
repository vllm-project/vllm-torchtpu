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
"""Emitter: the parallel-config gauge and log line."""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
import zmq
from vllm.config import DeviceConfig, ParallelConfig, VllmConfig
from vllm.engine.protocol import EngineClient
from vllm.utils.network_utils import get_open_zmq_ipc_path
from vllm.v1.engine import core_client
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core_client import EngineCoreClient
from vllm.v1.executor import Executor
from vllm.v1.metrics.loggers import PrometheusStatLogger
from vllm.v1.metrics.prometheus import get_prometheus_registry

from tests.log_capture import captured_records
from vllm_torchtpu.telemetry import placement_emitter as emitter

# What one API server process does at startup, for two engines.
PUBLISH_FROM_A_PROCESS = """
from types import SimpleNamespace

from vllm.config import ParallelConfig

from vllm_torchtpu.telemetry import placement_emitter as emitter

client = SimpleNamespace(
    engine_core=SimpleNamespace(engine_ranks_managed=[0, 1]),
    vllm_config=SimpleNamespace(parallel_config=ParallelConfig()),
)
emitter.publish_placement(client)
"""


def parallel_config(**kw):
    # Every field has its own value, so two fields read the wrong way round
    # cannot pass.
    base = dict(
        tensor_parallel_size=4,
        pipeline_parallel_size=2,
        data_parallel_size=3,
        enable_expert_parallel=True,
        prefill_context_parallel_size=5,
        decode_context_parallel_size=6,
        world_size=40,
        nnodes=7,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def engine_client(ranks, vllm_config):
    """Stands in for vLLM's ``AsyncLLM``: only its config and engines are read."""
    return SimpleNamespace(
        engine_core=SimpleNamespace(engine_ranks_managed=ranks),
        vllm_config=vllm_config,
    )


@contextlib.contextmanager
def pinned_engine_client(vllm_config, engines):
    """vLLM's ``AsyncLLM`` on its real core client; each engine only reports ready."""
    addresses = {
        "input_address": get_open_zmq_ipc_path(),
        "output_address": get_open_zmq_ipc_path(),
    }
    ctx = zmq.Context()
    ready = []
    core = None
    try:
        for rank in engines:
            sock = ctx.socket(zmq.DEALER)
            # Recorded first: `ctx.term()` below waits for every socket.
            ready.append(sock)
            sock.setsockopt(zmq.IDENTITY, rank.to_bytes(2, "little"))
            sock.setsockopt(zmq.LINGER, 0)
            sock.connect(addresses["input_address"])
            sock.send(b"")
        core = EngineCoreClient.make_async_mp_client(
            vllm_config, Executor, False, addresses
        )
        # No engine processes, tokenizer or event loop: only what is read.
        llm = AsyncLLM.__new__(AsyncLLM)
        llm.vllm_config = vllm_config
        llm.engine_core = core
        llm.output_handler = None
        yield llm
    finally:
        if core is not None:
            core.shutdown()
        for sock in ready:
            sock.close()
        ctx.term()


def published_payloads(client):
    with captured_records(emitter.logger) as records:
        emitter.publish_placement(client)
    lines = [r.getMessage() for r in records]
    assert all(line.startswith("rank_placement ") for line in lines)
    return [json.loads(line.split(" ", 1)[1]) for line in lines]


def test_parallel_summary_mirrors_parallel_config():
    summary = emitter.parallel_summary(parallel_config())
    assert summary.to_dict() == {
        "tensor_parallel_size": 4,
        "pipeline_parallel_size": 2,
        "data_parallel_size": 3,
        "enable_expert_parallel": True,
        "prefill_context_parallel_size": 5,
        "decode_context_parallel_size": 6,
        "world_size": 40,
        "nnodes": 7,
    }


def test_parallel_summary_reads_vllm_parallel_config_at_the_pin():
    """Every field is read from the real ParallelConfig, so a rename at a pin
    bump fails here rather than at server startup."""
    config = ParallelConfig(
        tensor_parallel_size=4,
        pipeline_parallel_size=3,
        data_parallel_size=5,
        enable_expert_parallel=True,
        prefill_context_parallel_size=2,
        decode_context_parallel_size=8,
    )
    summary = emitter.parallel_summary(config).to_dict()
    assert summary == {name: getattr(config, name) for name in summary}
    assert summary == {
        "tensor_parallel_size": 4,
        "pipeline_parallel_size": 3,
        "data_parallel_size": 5,
        "enable_expert_parallel": True,
        "prefill_context_parallel_size": 2,
        "decode_context_parallel_size": 8,
        "world_size": 24,
        "nnodes": 1,
    }


def test_pinned_engine_client_declares_the_config_that_is_read():
    """A rename at a pin bump fails here rather than at server startup."""
    assert "vllm_config" in EngineClient.__annotations__


def test_publish_sets_one_series_per_engine_and_logs_one_json_line(published_series):
    config = SimpleNamespace(parallel_config=parallel_config())
    payloads = published_payloads(engine_client([0, 2], config))
    labels = {
        "tensor_parallel_size": "4",
        "pipeline_parallel_size": "2",
        "data_parallel_size": "3",
        "enable_expert_parallel": "True",
        "prefill_context_parallel_size": "5",
        "decode_context_parallel_size": "6",
        "world_size": "40",
        "nnodes": "7",
    }
    assert published_series("vllm:parallel_config_info") == [
        ({"engine": "0", **labels}, 1.0),
        ({"engine": "2", **labels}, 1.0),
    ]
    assert payloads == [
        {"parallel": emitter.parallel_summary(parallel_config()).to_dict()}
    ]


def stat_logger_config():
    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    # No model is loaded: only what labels and sizes vLLM's metrics.
    vllm_config.model_config = SimpleNamespace(
        served_model_name="stub", max_model_len=8, is_diffusion=False
    )
    return vllm_config


def test_gauge_is_published_next_to_vllm_own_metrics(published_series):
    """vLLM's stat logger runs first in a server; it drops earlier ``vllm:`` metrics."""
    vllm_config = stat_logger_config()
    PrometheusStatLogger(vllm_config, [0]).log_engine_initialized()
    emitter.publish_placement(engine_client([0], vllm_config))
    assert len(published_series("vllm:cache_config_info")) == 1
    assert len(published_series("vllm:parallel_config_info")) == 1


def test_vllm_building_its_stat_logger_again_removes_the_gauge(published_series):
    """vLLM's elastic EP scale-up does; the user guide says so."""
    vllm_config = stat_logger_config()
    emitter.publish_placement(engine_client([0], vllm_config))
    assert len(published_series("vllm:parallel_config_info")) == 1
    PrometheusStatLogger(vllm_config, [0, 1])
    assert published_series("vllm:parallel_config_info") == []


@pytest.mark.parametrize(
    ("parallel", "engines"),
    [
        pytest.param({}, ["0"], id="one-engine"),
        pytest.param(
            {"data_parallel_size": 3, "data_parallel_size_local": 3},
            ["0", "1", "2"],
            id="internal-lb",
        ),
        pytest.param(
            {"data_parallel_size": 4, "data_parallel_size_local": 1},
            ["0", "1", "2", "3"],
            id="internal-lb-head-of-several-hosts",
        ),
        pytest.param(
            {
                "data_parallel_size": 4,
                "data_parallel_size_local": 2,
                "data_parallel_hybrid_lb": True,
                "data_parallel_rank": 2,
            },
            ["2", "3"],
            id="hybrid-lb",
        ),
        pytest.param(
            {
                "data_parallel_size": 2,
                "data_parallel_size_local": 1,
                "data_parallel_external_lb": True,
                "data_parallel_rank": 1,
            },
            ["1"],
            id="external-lb",
        ),
    ],
)
def test_one_series_per_engine_the_pinned_client_manages(
    parallel, engines, monkeypatch, published_series
):
    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    # Set after construction: building a VllmConfig around a data-parallel
    # config makes the TPU platform prepare the slice, which needs TPU devices.
    vllm_config.parallel_config = ParallelConfig(**parallel)
    # A wrong engine list would otherwise wait out vLLM's ten-minute timeout.
    monkeypatch.setattr(core_client, "VLLM_ENGINE_READY_TIMEOUT_S", 20)
    with pinned_engine_client(vllm_config, map(int, engines)) as llm:
        # ``AsyncLLM.errored`` itself reads the core client as ``engine_core``.
        assert llm.errored is False
        emitter.publish_placement(llm)
    published = published_series("vllm:parallel_config_info")
    assert [labels["engine"] for labels, _ in published] == engines


def test_api_server_processes_share_one_series_per_engine(tmp_path, monkeypatch):
    """With ``--api-server-count``, ``/metrics`` merges the files of every process."""
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    for _ in range(2):
        result = subprocess.run(
            [sys.executable, "-c", PUBLISH_FROM_A_PROCESS],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
    published = sorted(
        (sample.labels["engine"], sample.value)
        for metric in get_prometheus_registry().collect()
        for sample in metric.samples
        if sample.name == "vllm:parallel_config_info"
    )
    assert published == [("0", 1.0), ("1", 1.0)]


def test_world_size_counts_one_engine_not_data_parallel_replicas():
    """At the pinned vLLM, world_size is PP x TP x PCP; DP replicas are separate
    engines, and DCP does not change it."""
    config = ParallelConfig(
        tensor_parallel_size=2,
        pipeline_parallel_size=2,
        data_parallel_size=4,
        decode_context_parallel_size=2,
    )
    summary = emitter.parallel_summary(config)
    assert summary.world_size == 4
    assert summary.data_parallel_size == 4
