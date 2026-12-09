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
"""Tests for encoder-cache (EC) transfer in the TPU model runners.

Covers the encode-only runner of an EC producer and the EC step of
TPUModelRunner on an EC consumer. The runners are built without `__init__`,
so no model or TPU is needed: the tests drive the EC connector calls around a
fake encoder.
"""

import contextlib
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from runner_output_test_utils import _host_copy_state, step_runner
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorBase
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import ECConnectorOutput

from vllm_torchtpu.runner import tpu_mm_encoder_runner, tpu_runner
from vllm_torchtpu.runner.tpu_mm_encoder_runner import TPUMMEncoderModelRunner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState
from vllm_torchtpu.runner.vllm_v1.worker import ec_connector_model_runner_mixin
from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import GPUModelRunner
from vllm_torchtpu.worker.tpu_worker import TPUWorker


def _connector(*, producer, consumer):
    connector = Mock(spec=ECConnectorBase)
    connector.is_producer = producer
    connector.is_consumer = consumer
    connector.get_finished.return_value = ({"finished-send"}, None)
    connector.build_connector_worker_meta.return_value = None
    return connector


@contextlib.contextmanager
def _ec_transfer(connector):
    """Installs `connector` as the worker's EC connector, or none for None."""
    with (
        patch.object(
            ec_connector_model_runner_mixin,
            "has_ec_transfer",
            return_value=connector is not None,
        ),
        patch.object(
            ec_connector_model_runner_mixin, "get_ec_transfer", return_value=connector
        ),
        patch.object(tpu_runner, "has_ec_transfer", return_value=connector is not None),
        patch.object(tpu_runner, "get_ec_transfer", return_value=connector),
    ):
        yield


def _scheduler_output(scheduled_encoder_inputs):
    return SimpleNamespace(
        num_scheduled_tokens={"req-a": 82, "req-b": 244},
        scheduled_encoder_inputs=scheduled_encoder_inputs,
        ec_connector_metadata=object(),
        finished_req_ids={"req-done"},
    )


def _encoder_runner():
    runner = TPUMMEncoderModelRunner.__new__(TPUMMEncoderModelRunner)
    runner.encoder_cache = {}
    runner._update_states = Mock()
    runner._execute_mm_encoder = Mock(return_value=[])
    runner._update_num_xla_graphs = Mock()
    return runner


def test_encode_only_step_publishes_and_finishes_without_sampling():
    """The step encodes inside the EC connector's step and emits no token.

    The engine does not call sample_tokens() on an encode-only instance, so
    execute_model itself must return each request's bookkeeping, and the
    connector output with it.
    """
    runner = _encoder_runner()
    connector = _connector(producer=True, consumer=False)
    scheduler_output = _scheduler_output({"req-a": [0]})
    steps = []
    connector.bind_connector_metadata.side_effect = lambda meta: steps.append("bind")
    runner._execute_mm_encoder.side_effect = lambda so: steps.append("encode") or []
    connector.clear_connector_metadata.side_effect = lambda: steps.append("clear")

    with (
        _ec_transfer(connector),
        patch.object(tpu_mm_encoder_runner, "synchronize_tensors") as synchronize,
    ):
        output = runner.execute_model(scheduler_output)

    assert steps == ["bind", "encode", "clear"]
    runner._update_states.assert_called_once_with(scheduler_output)
    connector.bind_connector_metadata.assert_called_once_with(
        scheduler_output.ec_connector_metadata
    )
    connector.start_save_caches.assert_called_once_with(
        encoder_cache=runner.encoder_cache
    )
    connector.start_load_caches.assert_not_called()
    connector.get_finished.assert_called_once_with({"req-done"})
    assert synchronize.call_count == 2
    runner._update_num_xla_graphs.assert_called_once_with("encoder_step")
    assert output.req_ids == ["req-a", "req-b"]
    assert output.sampled_token_ids == [[], []]
    assert isinstance(output.ec_connector_output, ECConnectorOutput)
    assert output.ec_connector_output.finished_sending == {"finished-send"}


def test_encode_only_step_without_encoder_inputs_skips_the_device_sync():
    runner = _encoder_runner()

    with (
        _ec_transfer(_connector(producer=True, consumer=False)),
        patch.object(tpu_mm_encoder_runner, "synchronize_tensors") as synchronize,
    ):
        runner.execute_model(_scheduler_output({}))

    synchronize.assert_not_called()
    runner._execute_mm_encoder.assert_called_once()


def test_encode_only_runner_runs_no_dummy_batch():
    """An idle engine of a MoE model with DP > 1 gets dummy batches.

    They keep the expert-parallel collectives of the language model in step,
    and an encode-only instance has no language model and no slot mappings.
    """
    runner = TPUMMEncoderModelRunner.__new__(TPUMMEncoderModelRunner)
    runner.model = Mock()
    runner._dp_coordinated_step = lambda *_args: (None, 0)
    runner.num_tokens_paddings = [16]
    runner.num_reqs_max_model_len = 1
    runner.max_num_blocks_per_req = 2

    TPUWorker.execute_dummy_batch(SimpleNamespace(model_runner=runner))

    assert not runner.model.mock_calls


def test_encode_only_runner_has_no_kv_cache():
    runner = TPUMMEncoderModelRunner.__new__(TPUMMEncoderModelRunner)
    reset = Mock()
    runner.input_batch = SimpleNamespace(
        thinking_budget_state_holder=object(),
        batch_update_builder=SimpleNamespace(reset=reset),
        refresh_metadata=Mock(),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
    )

    assert runner.get_kv_cache_spec() == {}
    with patch.object(GPUModelRunner, "may_reinitialize_input_batch") as reinit:
        runner.initialize_kv_cache(kv_cache_config)

    # The vLLM base rebuilds the input batch without block tables; the
    # TPUModelRunner override would index the first block table.
    reinit.assert_called_once_with(runner, kv_cache_config)
    assert runner.kv_cache_config is kv_cache_config
    assert runner.input_batch.thinking_budget_state_holder is None
    assert runner.input_batch.refresh_metadata is reset


def test_encode_only_runner_rejects_kv_cache_groups():
    runner = TPUMMEncoderModelRunner.__new__(TPUMMEncoderModelRunner)
    kv_cache_config = KVCacheConfig(
        num_blocks=8, kv_cache_tensors=[], kv_cache_groups=[MagicMock()]
    )

    with pytest.raises(AssertionError, match="no KV cache groups"):
        runner.initialize_kv_cache(kv_cache_config)


@pytest.mark.parametrize("enforce_eager", [False, True])
def test_encode_only_warm_up_compiles_the_vision_encoder_only(enforce_eager):
    """Warm-up compiles each encoder budget and no language-model program."""
    runner = TPUMMEncoderModelRunner.__new__(TPUMMEncoderModelRunner)
    runner.enforce_eager = enforce_eager
    runner.vllm_config = object()
    runner.device = torch.device("cpu")
    runner.model = object()
    runner.mm_budget = None
    runner.scheduler_config = SimpleNamespace(max_num_encoder_input_tokens=4096)
    runner.encoder_cudagraph_manager = None
    runner._maybe_enable_layout_free_encoder = Mock()
    runner._precompile_timed = MagicMock()
    runner._precompile_backbone = Mock()
    runner._precompile_sampling_subgraphs = Mock()
    manager = Mock()
    manager.layout_free = True
    manager.output_rows = {64: 64, 128: 128, 4096: 128}
    connector = _connector(producer=True, consumer=False)
    connector.configure_row_handles = Mock()

    with (
        _ec_transfer(connector),
        patch.object(
            tpu_mm_encoder_runner,
            "maybe_create_mm_encoder_manager",
            return_value=manager,
        ) as create,
    ):
        runner.capture_model()

    runner._precompile_backbone.assert_not_called()
    runner._precompile_sampling_subgraphs.assert_not_called()
    if enforce_eager:
        create.assert_not_called()
        runner._maybe_enable_layout_free_encoder.assert_not_called()
        assert runner.encoder_cudagraph_manager is None
        connector.configure_row_handles.assert_not_called()
    else:
        create.assert_called_once_with(runner.vllm_config, runner.device, runner.model)
        runner._maybe_enable_layout_free_encoder.assert_called_once_with(manager)
        assert runner.encoder_cudagraph_manager is manager
        manager.precompile_vision_encoder.assert_called_once_with(max_step_tokens=4096)
        # The producer publishes each item with the rows of its bucket.
        connector.configure_row_handles.assert_called_once_with([64, 128], upload=None)


def test_connector_gets_no_row_buckets_when_the_encoder_keeps_item_outputs():
    runner = TPUMMEncoderModelRunner.__new__(TPUMMEncoderModelRunner)
    runner.encoder_cudagraph_manager = SimpleNamespace(
        layout_free=False, output_rows={64: 64}
    )
    connector = _connector(producer=True, consumer=False)
    connector.configure_row_handles = Mock()

    with _ec_transfer(connector):
        runner._configure_ec_row_handles()

    connector.configure_row_handles.assert_not_called()


def _runner_with_fake_encoder(encoder_outputs):
    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.model = object()
    runner.model_config = SimpleNamespace(multimodal_config=None)
    runner.encoder_cudagraph_manager = None
    return runner, patch.object(
        GPUModelRunner, "_execute_mm_encoder", return_value=encoder_outputs
    )


@pytest.mark.parametrize(
    ("connector", "encoder_outputs", "warned"),
    [
        # A consumer that encodes was sent a request before its embedding.
        (_connector(producer=False, consumer=True), [torch.zeros(4, 8)], True),
        # The connector held every item: nothing was encoded here.
        (_connector(producer=False, consumer=True), [], False),
        # Producers and instances without EC transfer encode by design.
        (_connector(producer=True, consumer=False), [torch.zeros(4, 8)], False),
        (_connector(producer=True, consumer=True), [torch.zeros(4, 8)], False),
        (None, [torch.zeros(4, 8)], False),
    ],
)
def test_ec_consumer_warns_when_it_encodes_an_item_itself(
    connector, encoder_outputs, warned
):
    runner, fake_encoder = _runner_with_fake_encoder(encoder_outputs)

    with (
        _ec_transfer(connector),
        fake_encoder,
        patch.object(tpu_runner, "logger") as logger,
    ):
        outputs = runner._execute_mm_encoder(SimpleNamespace())

    assert outputs is encoder_outputs
    assert logger.warning.call_count == int(warned)


def _run_step(connector, steps):
    """Runs one step of one text request through TPUModelRunner.

    `steps` records the order of the EC load, the encoder and the gathering
    of the embeddings for the prompt. Returns the runner and the step output.
    """
    no_mm_tokens = torch.zeros(2, dtype=torch.bool)
    runner = step_runner(
        [[("r0", 2)]],
        2,
        MagicMock(return_value=(torch.zeros(2, 4), None)),
        supports_mm_inputs=True,
        encoder_cache={},
        _dp_lockstep_enabled=lambda: False,
        _execute_mm_encoder=lambda _so: steps.append("encode"),
        _gather_mm_embeddings=lambda _so: steps.append("gather") or ([], no_mm_tokens),
        maybe_get_ec_connector_output=TPUModelRunner.maybe_get_ec_connector_output,
    )
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=2,
        scheduled_encoder_inputs={},
        num_scheduled_tokens={"r0": 2},
        finished_req_ids={"req-done"},
        has_structured_output_requests=False,
        ec_connector_metadata=object(),
    )

    def no_context(*_args, **_kwargs):
        return contextlib.nullcontext()

    with (
        _ec_transfer(connector),
        patch.object(tpu_runner, "has_kv_transfer_group", return_value=False),
        patch.object(tpu_runner, "set_forward_context", side_effect=no_context),
        patch.object(
            tpu_runner, "set_vllm_model_wrapper_context", side_effect=no_context
        ),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=_host_copy_state
        ),
    ):
        assert runner.execute_model(scheduler_output) is None
        return runner, runner.sample_tokens(None)


@pytest.mark.parametrize("producer", [False, True])
def test_consumer_step_loads_embeddings_first_and_reports_them(producer):
    """A step of an EC consumer runs its encoder block inside the EC step.

    The connector loads the published embeddings before the runner looks for
    items to encode, so the runner encodes none of them. The output of the
    step tells the scheduler what the connector finished. An instance that
    also produces (ec_both) publishes in the same step.
    """
    steps = []
    connector = _connector(producer=producer, consumer=True)
    connector.start_load_caches.side_effect = lambda cache: steps.append("load")
    connector.get_finished.return_value = (None, {"mm-hash"})

    runner, output = _run_step(connector, steps)

    assert steps == ["load", "encode", "gather"]
    connector.start_load_caches.assert_called_once_with(runner.encoder_cache)
    assert connector.start_save_caches.call_count == int(producer)
    connector.get_finished.assert_called_once_with({"req-done"})
    connector.clear_connector_metadata.assert_called_once_with()
    assert output.sampled_token_ids == [[7]]
    assert output.ec_connector_output.finished_recving == {"mm-hash"}


def test_step_without_ec_transfer_has_no_connector_output():
    steps = []

    _, output = _run_step(None, steps)

    assert steps == ["encode", "gather"]
    assert output.sampled_token_ids == [[7]]
    assert output.ec_connector_output is None


def test_consumer_step_omits_empty_ec_connector_output():
    """Steps with no finished EC transfers omit empty ECConnectorOutput."""
    steps = []
    connector = _connector(producer=False, consumer=True)
    connector.get_finished.return_value = (None, None)

    _, output = _run_step(connector, steps)

    assert output.sampled_token_ids == [[7]]
    assert output.ec_connector_output is None


def test_capture_model_configures_connector_row_handles_and_warms_deepstack():
    """capture_model warms deepstack slices, and passes output_rows and its
    non-blocking upload to EC."""
    encoder_mgr = Mock()
    encoder_mgr.layout_free = True
    encoder_mgr.output_rows = {64: 64, 128: 128, 256: 256}
    connector = _connector(producer=False, consumer=True)
    connector.configure_row_handles = Mock()

    runner = MagicMock(spec=TPUModelRunner)
    runner.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
    runner.enforce_eager = False
    runner.lora_config = None
    runner.vllm_config = runner.device = runner.model = None
    runner.mm_budget = SimpleNamespace(get_encoder_budget=lambda: 256)
    runner.scheduler_config = SimpleNamespace(max_num_encoder_input_tokens=256)
    runner._mtp_prefill_only = False
    runner._is_async_drafter = False
    runner._configure_ec_row_handles = lambda **kwargs: (
        TPUModelRunner._configure_ec_row_handles(runner, **kwargs)
    )

    with (
        _ec_transfer(connector),
        patch.object(
            tpu_runner, "maybe_create_mm_encoder_manager", return_value=encoder_mgr
        ),
    ):
        TPUModelRunner.capture_model(runner)

    runner._precompile_deepstack_slices.assert_called_once_with()
    connector.configure_row_handles.assert_called_once_with(
        [64, 128, 256], upload=encoder_mgr.upload
    )
    host = torch.zeros(4, 2)
    with patch.object(tpu_runner, "stage_h2d_upload") as stage_h2d_upload:
        uploaded = encoder_mgr.upload(host)
    stage_h2d_upload.assert_called_once_with(runner, host)
    assert uploaded is stage_h2d_upload.return_value


def test_precompile_deepstack_slices_materializes_and_compiles_each_bucket():
    bufs = [torch.zeros(4, 2), torch.zeros(4, 2)]
    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.model = SimpleNamespace(
        deepstack_input_embeds=bufs,
        _get_deepstack_input_embeds=lambda n: SimpleNamespace(
            tensors={
                "deepstack_input_embeds_0": bufs[0][:n],
                "deepstack_input_embeds_1": bufs[1][:n],
            }
        ),
    )
    runner.num_tokens_paddings = [2, 4]

    with (
        patch.object(
            tpu_runner.torch, "compile", side_effect=lambda **kw: lambda fn: fn
        ),
        patch.object(tpu_runner, "synchronize_tensors") as sync,
    ):
        runner._precompile_deepstack_slices()

    assert sync.call_count == 3
    assert sync.call_args_list[0].args == (bufs,)


def test_configure_ec_row_handles_precompiles_sharded_all_gather_for_consumer():
    """A consumer supporting TP-sharded loads warms all_gather per divisible bucket."""
    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.device = torch.device("cpu")
    runner._wait_input_staging_fence = Mock()
    runner._record_input_staging_fence = Mock()
    manager = MagicMock(spec=tpu_runner.MMEncoderManager)
    manager.layout_free = True
    manager.output_rows = {12: 12, 64: 64, 128: 128}
    manager.config = SimpleNamespace(out_hidden_size=32)
    manager.dtype = torch.bfloat16
    runner.encoder_cudagraph_manager = manager

    connector = _connector(producer=False, consumer=True)
    connector.supports_tp_sharded_load = True
    connector.configure_row_handles = Mock()

    uploaded_shapes = []

    def upload(host: torch.Tensor) -> torch.Tensor:
        uploaded_shapes.append((tuple(host.shape), host.dtype))
        return host

    gathered_shapes = []

    def all_gather(local_dev: torch.Tensor, dim: int = 0) -> torch.Tensor:
        assert dim == 0
        out = local_dev.repeat(8, 1)
        gathered_shapes.append(tuple(out.shape))
        return out

    tp_group = SimpleNamespace(world_size=8, rank_in_group=0, all_gather=all_gather)

    with (
        _ec_transfer(connector),
        patch(
            "vllm.distributed.parallel_state.model_parallel_is_initialized",
            return_value=True,
        ),
        patch(
            "vllm.distributed.parallel_state.get_tp_group",
            return_value=tp_group,
        ),
        patch.object(tpu_runner, "synchronize_tensors") as sync,
    ):
        runner._configure_ec_row_handles(upload=upload)

    connector.configure_row_handles.assert_called_once_with(
        [12, 64, 128], upload=upload
    )
    assert uploaded_shapes == [((8, 32), torch.bfloat16), ((16, 32), torch.bfloat16)]
    assert gathered_shapes == [(64, 32), (128, 32)]
    assert sync.call_count == 2
    assert all(call.kwargs == {"wait": True} for call in sync.call_args_list)
    assert runner._record_input_staging_fence.call_count == 2
    assert runner._wait_input_staging_fence.call_count == 3


@pytest.mark.parametrize(
    ("producer", "consumer", "tp_size"),
    [(True, False, 8), (False, True, 1)],
)
def test_configure_ec_row_handles_skips_sharded_warmup_when_unused(
    producer, consumer, tp_size
):
    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.device = torch.device("cpu")
    runner._wait_input_staging_fence = Mock()
    runner._record_input_staging_fence = Mock()
    manager = MagicMock(spec=tpu_runner.MMEncoderManager)
    manager.layout_free = True
    manager.output_rows = {64: 64}
    manager.config = SimpleNamespace(out_hidden_size=32)
    manager.dtype = torch.bfloat16
    runner.encoder_cudagraph_manager = manager

    connector = _connector(producer=producer, consumer=consumer)
    connector.supports_tp_sharded_load = True
    connector.configure_row_handles = Mock()
    tp_group = SimpleNamespace(world_size=tp_size, rank_in_group=0, all_gather=Mock())

    with (
        _ec_transfer(connector),
        patch(
            "vllm.distributed.parallel_state.model_parallel_is_initialized",
            return_value=True,
        ),
        patch(
            "vllm.distributed.parallel_state.get_tp_group",
            return_value=tp_group,
        ),
    ):
        runner._configure_ec_row_handles()

    tp_group.all_gather.assert_not_called()
    runner._record_input_staging_fence.assert_not_called()
