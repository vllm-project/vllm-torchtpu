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
"""The optional model-owned runner adapter: off by default, delegated when set."""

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

    def dummy_run(
        self,
        num_tokens,
        num_reqs,
        profile_prefix=None,
        *,
        dp_lockstep=False,
        through_handoff=False,
    ):
        self.calls.append(
            (
                "dummy",
                num_tokens,
                num_reqs,
                profile_prefix,
                dp_lockstep,
                through_handoff,
            )
        )
        return 1.5


class _PPAdapter(_Adapter):
    supports_pipeline_parallel = True

    def dummy_run(
        self,
        num_tokens,
        num_reqs,
        profile_prefix=None,
        *,
        dp_lockstep=False,
        through_handoff=False,
    ):
        self.calls.append(
            (
                "dummy",
                num_tokens,
                num_reqs,
                profile_prefix,
                dp_lockstep,
                through_handoff,
            )
        )
        return None if through_handoff else 1.5


def test_no_registration_selects_no_adapter():
    assert select_model_adapter(_runner()) is None


def test_registered_factory_serves_only_its_architectures():
    register_model_adapter([ARCH, "ToyAdapterForConditionalGeneration"], _Adapter)
    runner = _runner()
    adapter = select_model_adapter(runner)
    assert isinstance(adapter, _Adapter) and adapter.runner is runner
    assert isinstance(
        select_model_adapter(_runner("ToyAdapterForConditionalGeneration")), _Adapter
    )
    assert select_model_adapter(_runner("OtherForCausalLM")) is None
    # A factory may still decline a runner.
    register_model_adapter([ARCH], lambda runner: None)
    assert select_model_adapter(runner) is None


def test_a_factory_must_return_model_hooks():
    register_model_adapter([ARCH], lambda runner: NS())
    with pytest.raises(TypeError, match="is not a ModelHooks"):
        select_model_adapter(_runner())


def test_optional_hooks_default_to_no_ops():
    adapter = _Adapter(None)
    assert ModelAdapter.supports_pipeline_parallel is False
    assert adapter.supports_pipeline_parallel is False
    assert adapter.bind_draft(object()) is None
    assert adapter.precompile_fused_inputs([16], [4, None]) is None
    assert adapter.kv_cache_memory_budget() is None
    assert adapter.build_attention_metadata(object(), 8) is None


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


@pytest.mark.parametrize("num_reqs_padded", [None, 8])
def test_build_attention_metadata_takes_the_adapter_metadata(staged, num_reqs_padded):
    owned = {"attn.0": object()}
    adapter = _MetadataAdapter(None, owned)
    runner = _metadata_runner(adapter)
    ctx = runner._attn_metadata_builder_ctx
    built, spec = TPUModelRunner._build_attention_metadata(
        runner, num_reqs=4, num_reqs_padded=num_reqs_padded
    )
    assert built is owned and spec is None
    assert adapter.calls == [("metadata", ctx, num_reqs_padded or 4)]
    # The hook runs before the walk: no block-table upload is staged.
    assert staged == [] and ctx.staged_block_tables is None


def test_build_attention_metadata_without_owned_metadata_runs_the_group_walk(
    staged,
):
    adapter = _MetadataAdapter(None, None)
    runner = _metadata_runner(adapter)
    ctx = runner._attn_metadata_builder_ctx
    built, spec = TPUModelRunner._build_attention_metadata(runner, num_reqs=4)
    assert adapter.calls == [("metadata", ctx, 4)]
    assert staged == [4] and set(ctx.staged_block_tables) == {0}
    assert set(built) == {"attn.0"} and spec is None
    assert built["attn.0"].block_tables.numel() == 16


@pytest.mark.parametrize("model_kwargs", [None, {"extra": 7}])
def test_forward_model_passes_adapter_kwargs(model_kwargs):
    seen = {}

    def model(**kwargs):
        seen.update(kwargs)
        return torch.zeros(2, 4)

    out, aux = TPUModelRunner._forward_model_with_kwargs(
        NS(model=model, _megakernel=None, _token_lookback=None),
        torch.zeros(2, dtype=torch.int32),
        torch.zeros(2, dtype=torch.int32),
        None,
        None,
        model_kwargs,
    )
    assert out.shape == (2, 4) and aux is None
    assert seen.get("extra") == (None if model_kwargs is None else 7)
    if model_kwargs is not None:
        assert model_kwargs == {"extra": 7}  # not mutated


def test_dummy_run_delegates_to_the_adapter():
    adapter = _Adapter(None)
    fenced = []
    runner = NS(
        model_adapter=adapter, _wait_input_staging_fence=lambda: fenced.append(1)
    )
    ms = TPUModelRunner._dummy_run(
        runner, 64, 4, 8, dp_lockstep=True, profile_prefix=128
    )
    assert ms == 1.5 and fenced == [1]
    assert adapter.calls == [("dummy", 64, 4, 128, True, False)]


@pytest.mark.parametrize(
    "mode", [{"through_handoff": True}, {"profile_decode_query_lens": [1, 2]}]
)
def test_dummy_run_rejects_modes_the_adapter_does_not_take(mode):
    adapter = _Adapter(None)
    runner = NS(model_adapter=adapter, _wait_input_staging_fence=lambda: None)
    with pytest.raises(NotImplementedError):
        TPUModelRunner._dummy_run(runner, 64, 4, 8, profile_prefix=128, **mode)
    assert adapter.calls == []


def test_dummy_run_forwards_through_handoff_for_pp_adapter():
    adapter = _PPAdapter(None)
    fenced = []
    runner = NS(
        model_adapter=adapter, _wait_input_staging_fence=lambda: fenced.append(1)
    )
    out = TPUModelRunner._dummy_run(runner, 64, 4, 8, through_handoff=True)
    assert out is None and fenced == [1]
    assert adapter.calls == [("dummy", 64, 4, None, False, True)]

    with pytest.raises(NotImplementedError):
        TPUModelRunner._dummy_run(
            runner, 64, 4, 8, profile_prefix=128, profile_decode_query_lens=[1, 2]
        )
    assert len(adapter.calls) == 1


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


@pytest.mark.parametrize("skipped", ["kv_cache_config", "attn_groups", "kv_caches"])
def test_kv_cache_manager_checks_the_runner_state_the_adapter_must_set(
    monkeypatch, skipped
):
    monkeypatch.setattr(kv_cache_manager, "has_kv_transfer_group", lambda: False)
    manager = KVCacheManager.__new__(KVCacheManager)
    manager.runner = _fresh_runner()
    adapter = _Adapter(manager.runner)
    full_init = adapter.initialize_kv_cache

    def init_but_skip(config):
        caches = full_init(config)
        setattr(manager.runner, skipped, getattr(_fresh_runner(), skipped))
        return caches

    adapter.initialize_kv_cache = init_but_skip
    manager.model_adapter = adapter
    with pytest.raises(RuntimeError, match=skipped):
        manager.initialize_kv_cache(NS(num_blocks=None, kv_cache_groups=[]))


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


def _spec(method, *, eagle=False, adaptive=False):
    return NS(
        method=method,
        use_eagle=lambda: eagle,
        enable_adaptive_verification=adaptive,
    )


def _support_runner(
    pp=1,
    lora=None,
    spec=None,
    async_drafter=False,
    mm=False,
    adapter=None,
    pp_is_last=True,
):
    return _RunnerNS(
        parallel_config=NS(pipeline_parallel_size=pp),
        lora_config=lora,
        supports_mm_inputs=mm,
        speculative_config=spec,
        _is_async_drafter=async_drafter,
        _pp_is_last=pp_is_last,
        model_adapter=adapter,
        model_config=NS(architecture=ARCH),
    )


def test_adapter_supports_one_stage_no_lora_and_the_async_drafter():
    TPUModelRunner._check_model_adapter_support(_support_runner())
    TPUModelRunner._check_model_adapter_support(
        _support_runner(
            spec=_spec("mtp", eagle=True),
            async_drafter=True,
        )
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pp": 2, "pp_is_last": False},
        {"pp": 2, "pp_is_last": True},
        {
            "pp": 2,
            "pp_is_last": False,
            "spec": _spec("mtp", eagle=True),
            "async_drafter": False,
        },
        {
            "pp": 2,
            "pp_is_last": False,
            "spec": _spec("dflash", eagle=True),
            "async_drafter": False,
        },
        {
            "pp": 2,
            "pp_is_last": True,
            "spec": _spec("mtp", eagle=True),
            "async_drafter": True,
        },
    ],
)
def test_pp_adapter_supports_pipeline_and_async_spec_across_stages(kwargs):
    TPUModelRunner._check_model_adapter_support(
        _support_runner(adapter=_PPAdapter(None), **kwargs)
    )


@pytest.mark.parametrize(
    "kwargs, what",
    [
        (
            {
                "pp": 2,
                "pp_is_last": True,
                "spec": _spec("ngram", eagle=False),
                "async_drafter": False,
            },
            "'ngram'",
        ),
        (
            {
                "pp": 2,
                "pp_is_last": False,
                "spec": _spec("ngram", eagle=False),
                "async_drafter": False,
            },
            "'ngram'",
        ),
        (
            {
                "pp": 2,
                "pp_is_last": False,
                "spec": _spec("dspark", eagle=True, adaptive=True),
                "async_drafter": False,
            },
            "adaptive verification",
        ),
        ({"pp": 2, "pp_is_last": False, "lora": object()}, "LoRA"),
        ({"pp": 2, "pp_is_last": False, "mm": True}, "multimodal inputs"),
    ],
)
def test_pp_adapter_still_rejects_unsupported_configurations(kwargs, what):
    with pytest.raises(NotImplementedError, match=what):
        TPUModelRunner._check_model_adapter_support(
            _support_runner(adapter=_PPAdapter(None), **kwargs)
        )


@pytest.mark.parametrize(
    "kwargs, what",
    [
        ({"pp": 2}, "pipeline parallelism"),
        ({"pp": 2, "adapter": _Adapter(None)}, "pipeline parallelism"),
        ({"lora": object()}, "LoRA"),
        ({"mm": True}, "multimodal inputs"),
        (
            {"spec": _spec("ngram", eagle=False)},
            "'ngram'",
        ),
        (
            {
                "spec": _spec("dspark", eagle=True, adaptive=True),
                "async_drafter": True,
            },
            "adaptive verification",
        ),
    ],
)
def test_adapter_rejects_unsupported_configurations_at_load(kwargs, what):
    with pytest.raises(NotImplementedError, match=what):
        TPUModelRunner._check_model_adapter_support(_support_runner(**kwargs))


def test_adapter_rejects_a_runner_that_overrides_forward_model():
    """The adapter path calls `_forward_model_with_kwargs` directly, so a
    runner subclass's `forward_model` (the omni runner's, say) would be
    skipped; the support check rejects the combination at load."""

    class _OverridingRunner(_RunnerNS):
        def forward_model(self, *args, **kwargs):
            raise AssertionError("never called on the adapter path")

    runner = _OverridingRunner(**vars(_support_runner()))
    with pytest.raises(NotImplementedError, match="overrides forward_model"):
        TPUModelRunner._check_model_adapter_support(runner)


def test_a_different_factory_for_the_same_architecture_warns(monkeypatch):
    warned = []
    monkeypatch.setattr(
        model_adapters.logger, "warning", lambda msg, *args: warned.append(args[0])
    )
    register_model_adapter([ARCH], _Adapter)
    register_model_adapter([ARCH], _Adapter)  # the same factory again: quiet
    register_model_adapter([ARCH], lambda runner: None)
    assert warned == [ARCH]


def test_capture_model_precompiles_the_adapter_inputs(monkeypatch):
    """capture_model hands the adapter the token buckets and both row options
    after the backbone, inside the same precompile pass."""
    monkeypatch.setattr(
        tpu_runner, "maybe_create_mm_encoder_manager", lambda *_args: None
    )
    runner = MagicMock(spec=TPUModelRunner)
    runner.parallel_config = NS(pipeline_parallel_size=1)
    runner.enforce_eager = False
    runner.lora_config = None
    runner.vllm_config = runner.device = runner.model = None
    runner._mtp_prefill_only = False
    runner._is_async_drafter = False
    runner._megakernel = None
    runner.num_tokens_paddings = [16, 32]
    runner.num_reqs_max_model_len, runner.num_reqs_most_model_len = 4, None
    calls = []
    runner._precompile_backbone.side_effect = lambda: calls.append("backbone")
    runner.model_adapter = MagicMock(spec=ModelAdapter)
    runner.model_adapter.precompile_fused_inputs.side_effect = (
        lambda paddings, rows: calls.append(("adapter", paddings, rows))
    )
    TPUModelRunner.capture_model(runner)
    assert calls == ["backbone", ("adapter", [16, 32], (4, None))]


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


def test_load_model_selects_the_registered_adapter(monkeypatch):
    """load_model builds the registered adapter for the runner, checks its
    configuration and hands the same adapter to the KV cache manager before
    weight loading."""
    register_model_adapter([ARCH], _Adapter)
    runner, reached = _load_model_runner(monkeypatch)
    with pytest.raises(_StopAfterAdapterSelection):
        TPUModelRunner.load_model(runner)
    assert reached == ["get_tpu_quantization_config"]
    assert isinstance(runner.model_adapter, _Adapter)
    assert runner.model_adapter.runner is runner
    assert runner.kv_cache_manager.model_adapter is runner.model_adapter


def test_load_model_rejects_an_unsupported_adapter_configuration(monkeypatch):
    """The support check runs in load_model, before weight loading and before
    the KV cache manager gets the adapter."""
    register_model_adapter([ARCH], _Adapter)
    runner, reached = _load_model_runner(monkeypatch, pp=2)
    with pytest.raises(NotImplementedError, match="pipeline parallelism"):
        TPUModelRunner.load_model(runner)
    assert reached == []
    assert runner.kv_cache_manager.model_adapter is None


def test_forward_model_signature_is_unchanged():
    """forward_model keeps main's signature (overrides such as the omni
    runner's stay valid); adapter kwargs go through _forward_model_with_kwargs."""
    import inspect

    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    params = list(inspect.signature(TPUModelRunner.forward_model).parameters)
    assert params == [
        "self",
        "input_ids",
        "positions",
        "inputs_embeds",
        "intermediate_tensors",
    ]
    assert (
        "model_kwargs"
        in inspect.signature(TPUModelRunner._forward_model_with_kwargs).parameters
    )


def test_load_model_admits_pp_adapter_with_pipeline_parallelism(monkeypatch):
    """An adapter that sets supports_pipeline_parallel=True passes load_model
    with pp > 1 and binds to the KV cache manager."""
    register_model_adapter([ARCH], _PPAdapter)
    runner, reached = _load_model_runner(monkeypatch, pp=2)
    with pytest.raises(_StopAfterAdapterSelection):
        TPUModelRunner.load_model(runner)
    assert reached == ["get_tpu_quantization_config"]
    assert isinstance(runner.model_adapter, _PPAdapter)
    assert runner.kv_cache_manager.model_adapter is runner.model_adapter
