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
"""Main's test cases for `test_model_adapters.py` that the submitted version
of that file does not carry.

Kept beside it unchanged (both sides kept); the helpers and imports are main's.
"""

import copy
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec

from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadataBuilder,
    AttentionMetadataBuilderContext,
    stage_block_table_uploads,
)
from vllm_torchtpu.runner import kv_cache_manager, model_adapters, tpu_runner
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager
from vllm_torchtpu.runner.model_adapters import (
    ModelAdapter,
    register_model_adapter,
    select_model_adapter,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

ARCH = "ToyAdapterForCausalLM"


def _runner(arch=ARCH):
    return NS(model_config=NS(architecture=arch))


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch):
    monkeypatch.setattr(model_adapters, "_FACTORIES", {})
    monkeypatch.setattr(model_adapters, "_SETUPS", {})


class _Adapter(ModelAdapter):
    def __init__(self, runner):
        self.runner = runner
        self.calls = []

    def bind_model(self, model):
        self.calls.append(("bind_model", model))

    def begin_step(self):
        return torch.zeros(1)

    def prepare_inputs(self, snapshot):
        return {}

    def get_kv_cache_spec(self):
        return {"layer.0": "spec"}

    def initialize_kv_cache(self, config):
        self.calls.append(("init", config))
        caches = {"layer.0": torch.zeros(1)}
        self.runner.kv_cache_config = config
        self.runner.attn_groups = [["group"]]
        self.runner.kv_caches = list(caches.values())
        return caches

    def dummy_run(self, num_tokens, num_reqs, profile_prefix=None, *, dp_lockstep):
        self.calls.append(("dummy", num_tokens, num_reqs, profile_prefix, dp_lockstep))
        return 1.5


def test_a_factory_must_return_model_hooks():
    register_model_adapter([ARCH], lambda runner: NS())
    with pytest.raises(TypeError, match="is not a ModelHooks"):
        select_model_adapter(_runner())


class _MetadataAdapter(_Adapter):
    def __init__(self, runner, owned):
        super().__init__(runner)
        self.owned = owned

    def build_attention_metadata(self, ctx, num_reqs_padded):
        self.calls.append(("metadata", ctx, num_reqs_padded))
        return self.owned


def _metadata_runner(adapter):
    """A runner with one real full-attention group (`attn.0`) and a fresh
    walk context, so `_build_attention_metadata` stages and builds for real."""
    runner = NS(
        model_adapter=adapter,
        device=torch.device("cpu"),
        block_size=16,
        max_num_reqs=4,
        most_model_len=None,
        position_ids=torch.zeros(8, dtype=torch.int32),
        _unfenced_h2d_sources=[],
        _free_h2d_sources={},
        _registered_h2d_sources=set(),
        _unified_kv_layout=False,
        pcp_manager=None,
    )
    bt = MagicMock()
    bt.max_num_blocks_per_req = 4
    bt.get_cpu_tensor.return_value = torch.arange(16, dtype=torch.int32).view(4, 4)
    runner.input_batch = NS(block_table=[bt])
    builder = AttentionMetadataBuilder(
        kv_cache_spec=FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=16384,
        ),
        layer_names=["attn.0"],
        vllm_config=MagicMock(),
        device=runner.device,
        runner=runner,
        kv_cache_group_id=0,
    )
    runner.attn_groups = [[NS(metadata_builders=[builder], layer_names=["attn.0"])]]
    runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
        num_reqs=4,
        start_index=0,
        use_max_model_len=True,
        seq_lens=torch.ones(4, dtype=torch.int32),
        query_start_loc=torch.arange(5, dtype=torch.int32),
        request_distribution=torch.tensor([4, 4, 4], dtype=torch.int32),
    )
    return runner


@pytest.fixture
def staged(monkeypatch):
    """The walks `stage_block_table_uploads` stages, by padded request count."""
    calls = []

    def spy(runner, ctx, num_reqs_padded, *args, **kwargs):
        calls.append(num_reqs_padded)
        return stage_block_table_uploads(runner, ctx, num_reqs_padded, *args, **kwargs)

    monkeypatch.setattr(tpu_runner, "stage_block_table_uploads", spy)
    return calls


@pytest.mark.parametrize("connector", [False, True])
def test_kv_cache_manager_delegates_spec_and_cache(monkeypatch, connector):
    registered = []
    fake_connector = NS(
        register_kv_caches=registered.append,
        register_runner=lambda runner: registered.append(("runner", runner)),
    )
    monkeypatch.setattr(kv_cache_manager, "has_kv_transfer_group", lambda: connector)
    monkeypatch.setattr(
        kv_cache_manager, "get_kv_transfer_group", lambda: fake_connector
    )
    manager = KVCacheManager.__new__(KVCacheManager)
    manager.runner = _fresh_runner()
    manager.model_adapter = adapter = _Adapter(manager.runner)
    assert manager.get_kv_cache_spec() == {"layer.0": "spec"}
    # The ordinary path would assert on num_blocks.
    config = NS(num_blocks=None, kv_cache_groups=["g0", "g1"])
    manager.initialize_kv_cache(config)
    assert adapter.calls == [("init", config)]
    # The manager keeps the bookkeeping the adapter does not own.
    assert {
        gid: tuple(t.shape) for gid, t in manager.runner.empty_slot_mappings.items()
    } == {0: (0,), 1: (0,)}
    assert manager.runner.precompiled == ["substitute"]
    assert registered == []
    if connector:
        assert manager.has_pending_kv_connector_caches is True
        assert manager.register_kv_connector_caches() is True
        assert list(registered[0]) == ["layer.0"]
        assert registered[1] == ("runner", manager.runner)
    else:
        assert manager.has_pending_kv_connector_caches is False
        assert manager.register_kv_connector_caches() is False
        assert registered == []


def test_kv_connector_needs_the_adapter_caches(monkeypatch):
    monkeypatch.setattr(kv_cache_manager, "has_kv_transfer_group", lambda: True)
    manager = KVCacheManager.__new__(KVCacheManager)
    manager.runner = _fresh_runner()
    adapter = _Adapter(manager.runner)
    full_init = adapter.initialize_kv_cache

    def init_without_named_caches(config):
        full_init(config)
        return None

    adapter.initialize_kv_cache = init_without_named_caches
    manager.model_adapter = adapter
    with pytest.raises(NotImplementedError):
        manager.initialize_kv_cache(NS(num_blocks=None, kv_cache_groups=[]))


def _fresh_runner(enforce_eager=False):
    runner = NS(
        kv_cache_config=None,
        attn_groups=[],
        kv_caches=[],
        device=torch.device("cpu"),
        enforce_eager=enforce_eager,
        precompiled=[],
    )
    runner._precompile_substitute_placeholder_token = lambda: runner.precompiled.append(
        "substitute"
    )
    return runner


def test_kv_cache_manager_accepts_an_adapter_that_deep_copies_the_config(
    monkeypatch,
):
    monkeypatch.setattr(kv_cache_manager, "has_kv_transfer_group", lambda: False)
    manager = KVCacheManager.__new__(KVCacheManager)
    manager.runner = _fresh_runner()
    adapter = _Adapter(manager.runner)
    full_init = adapter.initialize_kv_cache

    def init_with_copy(config):
        caches = full_init(config)
        manager.runner.kv_cache_config = copy.deepcopy(config)
        return caches

    adapter.initialize_kv_cache = init_with_copy
    manager.model_adapter = adapter
    config = NS(num_blocks=None, kv_cache_groups=["g0"])
    manager.initialize_kv_cache(config)
    assert manager.runner.kv_cache_config is not config
    assert manager.runner.precompiled == ["substitute"]


def test_kv_cache_manager_skips_the_substitute_precompile_when_eager(monkeypatch):
    monkeypatch.setattr(kv_cache_manager, "has_kv_transfer_group", lambda: False)
    manager = KVCacheManager.__new__(KVCacheManager)
    manager.runner = _fresh_runner(enforce_eager=True)
    manager.model_adapter = _Adapter(manager.runner)
    manager.initialize_kv_cache(NS(num_blocks=None, kv_cache_groups=["g0"]))
    assert manager.runner.precompiled == []
    assert list(manager.runner.empty_slot_mappings) == [0]


class _RunnerNS(NS):
    """A runner stand-in with the stock `forward_model`, which the support
    check compares by type."""

    forward_model = TPUModelRunner.forward_model


def _support_runner(pp=1, lora=None, spec=None, async_drafter=False, mm=False):
    return _RunnerNS(
        parallel_config=NS(pipeline_parallel_size=pp),
        lora_config=lora,
        supports_mm_inputs=mm,
        speculative_config=spec,
        _is_async_drafter=async_drafter,
        model_config=NS(architecture=ARCH),
    )


class _StopAfterAdapterSelection(RuntimeError):
    pass


def _load_model_runner(monkeypatch, *, pp=1):
    """The CPU stand-in of `load_model` (as in
    test_load_model_eagerly_initializes_sampling_generator_before_transfers),
    stopped at the quantization config right before weight loading."""
    real_device = torch.device
    monkeypatch.setattr(
        torch,
        "device",
        lambda dev, *args, **kwargs: (
            real_device("cpu") if dev == "tpu" else real_device(dev, *args, **kwargs)
        ),
    )
    reached = []

    def stop(_vllm_config):
        reached.append("get_tpu_quantization_config")
        raise _StopAfterAdapterSelection

    monkeypatch.setattr(tpu_runner, "get_tpu_quantization_config", stop)
    runner = _RunnerNS(
        device_config=NS(device=real_device("cpu")),
        device=real_device("cpu"),
        vllm_config=NS(device_config=None, quant_config=None),
        model_config=NS(quantization=None, seed=0, architecture=ARCH),
        kv_cache_manager=NS(model_adapter=None),
        is_pooling_model=True,
        parallel_config=NS(pipeline_parallel_size=pp),
        lora_config=None,
        supports_mm_inputs=False,
        speculative_config=None,
        _is_async_drafter=False,
    )
    runner._check_model_adapter_support = (
        TPUModelRunner._check_model_adapter_support.__get__(runner)
    )
    return runner, reached


def test_forward_model_signature_takes_model_kwargs():
    """forward_model takes the adapter's model_kwargs (overrides such as the
    experimental runner's pass them on); adapter kwargs reach
    _forward_model_with_kwargs."""
    import inspect

    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    params = list(inspect.signature(TPUModelRunner.forward_model).parameters)
    assert params == [
        "self",
        "input_ids",
        "positions",
        "inputs_embeds",
        "intermediate_tensors",
        "model_kwargs",
    ]
    assert (
        "model_kwargs"
        in inspect.signature(TPUModelRunner._forward_model_with_kwargs).parameters
    )
