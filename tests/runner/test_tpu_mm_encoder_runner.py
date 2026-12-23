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
"""`TPUMMEncoderModelRunner` runs the multimodal encoder alone: no KV cache, an
encoder-only warm-up, and steps that publish encoder outputs and return no
tokens."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from ec_connector_test_utils import RecordingECConnector, active_ec_connector
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorMetadata
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT

from vllm_torchtpu.runner import tpu_mm_encoder_runner, tpu_runner
from vllm_torchtpu.runner.tpu_mm_encoder_runner import TPUMMEncoderModelRunner
from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import GPUModelRunner


def _runner(**attributes) -> TPUMMEncoderModelRunner:
    runner = object.__new__(TPUMMEncoderModelRunner)
    for name, value in attributes.items():
        setattr(runner, name, value)
    return runner


def test_kv_cache_spec_is_empty():
    assert _runner().get_kv_cache_spec() == {}


def test_initialize_kv_cache_rebuilds_the_input_batch_for_no_kv_cache_groups():
    runner = _runner()
    kv_cache_config = KVCacheConfig(
        num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
    )

    # The base rebuild, not TPUModelRunner's, which needs kernel block sizes.
    with patch.object(GPUModelRunner, "may_reinitialize_input_batch") as rebuild:
        runner.initialize_kv_cache(kv_cache_config)

    assert runner.kv_cache_config is kv_cache_config
    rebuild.assert_called_once_with(runner, kv_cache_config)


def test_initialize_kv_cache_rejects_kv_cache_groups():
    kv_cache_config = SimpleNamespace(kv_cache_groups=[object()])

    with pytest.raises(AssertionError, match="no KV cache groups"):
        _runner().initialize_kv_cache(kv_cache_config)


def _capture_runner(*, model, enforce_eager=False):
    return _runner(
        enforce_eager=enforce_eager,
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(cudagraph_mm_encoder=False)
        ),
        device=torch.device("cpu"),
        model=model,
        mm_budget=SimpleNamespace(get_encoder_budget=lambda: 2048),
        _precompile_timed=lambda _name: nullcontext(),
        _maybe_enable_host_batches=MagicMock(),
        # Reached only if capture_model warms up the language model.
        _add_pipeline_chunk_buckets=MagicMock(side_effect=AssertionError),
    )


def _capture(runner, *, manager, has_vision_encoder=True):
    """`capture_model` with `manager` as the vision encoder manager; returns
    the mock of the module logger's `warning`."""
    with (
        patch.object(
            tpu_runner, "maybe_create_mm_encoder_manager", return_value=manager
        ),
        patch.object(
            tpu_mm_encoder_runner,
            "supports_encoder_cudagraph",
            return_value=has_vision_encoder,
        ),
        patch.object(tpu_mm_encoder_runner.logger, "warning") as warning,
        # The row handles' warm-up needs a real runner.
        patch.object(tpu_runner.mm_encoder_rows, "precompile"),
    ):
        runner.capture_model()
    return warning


def test_capture_model_precompiles_the_vision_encoder_at_the_step_budget():
    manager = MagicMock()
    runner = _capture_runner(model=object())

    warning = _capture(runner, manager=manager)

    runner._maybe_enable_host_batches.assert_called_once_with(manager)
    manager.precompile_vision_encoder.assert_called_once_with(max_step_tokens=2048)
    warning.assert_not_called()


def test_capture_model_precompiles_the_audio_encoder_at_the_step_budget():
    model = SimpleNamespace(precompile_audio_encoder=MagicMock())

    warning = _capture(
        _capture_runner(model=model), manager=None, has_vision_encoder=False
    )

    model.precompile_audio_encoder.assert_called_once_with(max_step_tokens=2048)
    warning.assert_not_called()


def test_capture_model_warns_when_the_vision_encoder_is_not_precompiled():
    warning = _capture(_capture_runner(model=object()), manager=None)

    warning.assert_called_once()
    assert "cudagraph_mm_encoder=%s" in warning.call_args.args[0]
    assert warning.call_args.args[1] is False


def test_capture_model_compiles_nothing_with_enforce_eager():
    runner = _capture_runner(model=object(), enforce_eager=True)

    with patch.object(tpu_runner, "maybe_create_mm_encoder_manager") as create_manager:
        runner.capture_model()

    create_manager.assert_not_called()


def _execute(connector, encoder_cache, *, num_scheduled_tokens, encoder_inputs):
    """One `execute_model` step whose encoder forward caches the output
    "image"; the device sync and the encoder append to the connector's
    events."""

    def encode(_scheduler_output):
        assert not torch.is_grad_enabled()
        connector.events.append("encode")
        encoder_cache["image"] = torch.ones(4, 8)

    runner = _runner(
        _ec_connector=active_ec_connector(connector, encoder_cache),
        _update_states=MagicMock(),
        _update_num_xla_graphs=MagicMock(),
        _execute_mm_encoder=encode,
    )
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens=num_scheduled_tokens,
        scheduled_encoder_inputs=encoder_inputs,
        ec_connector_metadata=ECConnectorMetadata(),
        finished_req_ids=set(),
    )
    with (
        patch.object(
            tpu_mm_encoder_runner,
            "synchronize_tensors",
            side_effect=lambda: connector.events.append("sync"),
        ),
        torch.enable_grad(),
    ):
        output = runner.execute_model(scheduler_output)
    runner._update_states.assert_called_once_with(scheduler_output)
    runner._update_num_xla_graphs.assert_called_once_with("encoder_step")
    return output


def test_execute_model_publishes_the_encoder_output_and_returns_no_tokens():
    connector = RecordingECConnector(producer=True, finished={"r0"})

    output = _execute(
        connector, {}, num_scheduled_tokens={"r0": 16}, encoder_inputs={"r0": [0]}
    )

    assert connector.events == [
        "start_save",
        "sync",
        "encode",
        "sync",
        "save:image",
        "get_finished",
    ]
    assert output.req_ids == ["r0"]
    assert output.sampled_token_ids == [[]]
    assert output.ec_connector_output.finished_sending == {"r0"}


def test_execute_model_without_encoder_inputs_skips_the_encoder_and_the_sync():
    connector = RecordingECConnector(producer=True)

    output = _execute(connector, {}, num_scheduled_tokens={"r0": 4}, encoder_inputs={})

    assert connector.events == ["start_save", "get_finished"]
    assert output.req_ids == ["r0"]
    assert output.ec_connector_output is None


def test_execute_model_reports_finished_transfers_on_a_zero_token_step():
    connector = RecordingECConnector(producer=True, finished={"r0"})

    output = _execute(connector, {}, num_scheduled_tokens={}, encoder_inputs={})

    assert output.req_ids == []
    assert output.ec_connector_output.finished_sending == {"r0"}
    assert EMPTY_MODEL_RUNNER_OUTPUT.ec_connector_output is None
