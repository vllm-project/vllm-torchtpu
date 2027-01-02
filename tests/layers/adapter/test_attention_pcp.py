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
import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import vllm.envs as vllm_envs
from jax.sharding import PartitionSpec
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.config.attention import AttentionConfig
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

import vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.vllm_adapter as pcp_adapter
from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout, flat_kernel_ids
from vllm_torchtpu.distributed import pallas_shapes
from vllm_torchtpu.kernels.experimental.batched_rpa.configs import KVLayout
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackendImpl,
    PallasBatchedRPAAttentionBackend,
    PallasBatchedRPAAttentionBackendImpl,
    _pallas_rpa_kernel_local,
    get_tpu_min_page_size,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)


def _mesh():
    return SimpleNamespace(shape={"attn_dp": 1, "expert": 1, "model": 1})


def _vllm_config(pcp_size=2, interleave_size=4):
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=128),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp_size,
            cp_kv_cache_interleave_size=interleave_size,
        ),
    )


def _impl(kv_cache_dtype="bfloat16", head_size=128, sliding_window=None, **kwargs):
    return PallasAttentionBackendImpl(
        num_heads=2,
        head_size=head_size,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=sliding_window,
        kv_cache_dtype=kv_cache_dtype,
        **kwargs,
    )


def _batched_impl(kv_cache_dtype="bfloat16", **kwargs):
    return PallasBatchedRPAAttentionBackendImpl(
        num_heads=2,
        head_size=128,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype=kv_cache_dtype,
        **kwargs,
    )


def _layer(k_scale=0.0, v_scale=0.0):
    layer = MagicMock()
    layer._k_scale_float = k_scale
    layer._v_scale_float = v_scale
    return layer


def _tensors():
    query = torch.ones(3, 2, 128)
    key = torch.ones(3, 1, 128)
    value = torch.ones(3, 1, 128)
    kv_cache = torch.zeros(8, 16, 2, 1, 128)
    return query, key, value, kv_cache


def _metadata(*, pcp_streaming=False, block_tables=None):
    return AttentionMetadata(
        input_positions=torch.arange(3, dtype=torch.int32),
        block_tables=(
            torch.zeros(2, 4, dtype=torch.int32)
            if block_tables is None
            else block_tables
        ),
        seq_lens=torch.tensor([3, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3, 3], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
        use_pcp_streaming=pcp_streaming,
    )


def _capture_kernel(monkeypatch):
    captured = {}

    def fake_build(
        self,
        q_scale,
        k_scale,
        v_scale,
        *,
        skip_kv_update=False,
        use_pcp_streaming,
        cp_kv_cache_interleave_size,
        block_major=False,
        kv_update_only=False,
    ):
        captured["build"] = {
            "q_scale": q_scale,
            "k_scale": k_scale,
            "v_scale": v_scale,
            "skip_kv_update": skip_kv_update,
            "use_pcp_streaming": use_pcp_streaming,
            "cp_kv_cache_interleave_size": cp_kv_cache_interleave_size,
            "block_major": block_major,
            "kv_update_only": kv_update_only,
        }

        def fake_kernel(*args):
            captured["args"] = args
            return torch.full_like(args[1], 7.0)

        return fake_kernel

    monkeypatch.setattr(PallasAttentionBackendImpl, "_build_rpa_kernel", fake_build)
    monkeypatch.setattr(
        "vllm_torchtpu.layers.adapter.attention.synchronize_tensors",
        lambda *_args, **_kwargs: None,
    )
    return captured


@pytest.mark.tpu_test
def test_forward_routes_pcp_streaming_to_streaming_kernel(
    monkeypatch, vllm_config_context
):
    captured = _capture_kernel(monkeypatch)
    query, key, value, kv_cache = _tensors()
    metadata = _metadata(pcp_streaming=True)

    with set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()):
        outputs = _impl().forward(_layer(), query, key, value, kv_cache, metadata)

    assert outputs.shape == query.shape
    assert captured["build"]["use_pcp_streaming"] is True
    assert captured["build"]["cp_kv_cache_interleave_size"] == 4
    assert len(captured["args"]) == 9
    assert captured["args"][1].shape[0] == query.shape[0]
    assert captured["args"][8] is None
    assert torch.all(outputs == 7)


@pytest.mark.tpu_test
def test_forward_routes_fp8_pcp_streaming_with_kv_scales(
    monkeypatch, vllm_config_context
):
    captured = _capture_kernel(monkeypatch)
    query, key, value, kv_cache = _tensors()
    metadata = _metadata(pcp_streaming=True)
    layer = _layer(k_scale=0.125, v_scale=0.25)

    with set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()):
        outputs = _impl(kv_cache_dtype="fp8_e4m3").forward(
            layer, query, key, value, kv_cache, metadata
        )

    assert outputs.shape == query.shape
    assert captured["build"]["use_pcp_streaming"] is True
    assert captured["build"]["q_scale"] is None
    assert captured["build"]["k_scale"] == 0.125
    assert captured["build"]["v_scale"] == 0.25
    assert captured["args"][2].dtype == torch.float8_e4m3fn
    assert captured["args"][3].dtype == torch.float8_e4m3fn
    assert torch.all(outputs == 7)


@pytest.mark.tpu_test
def test_forward_routes_pcp_decode_metadata_to_streaming_kernel(
    monkeypatch, vllm_config_context
):
    captured = _capture_kernel(monkeypatch)
    query, key, value, kv_cache = _tensors()
    metadata = _metadata(pcp_streaming=True)

    with set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()):
        outputs = _impl().forward(_layer(), query, key, value, kv_cache, metadata)

    assert outputs.shape == query.shape
    assert captured["build"]["use_pcp_streaming"] is True
    assert captured["build"]["cp_kv_cache_interleave_size"] == 4
    assert len(captured["args"]) == 9
    assert captured["args"][8] is None


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("impl_kwargs", "expected_message"),
    [
        ({"sinks": torch.zeros(2)}, "attention sinks"),
        ({"logits_soft_cap": 30.0}, "logits soft cap"),
        ({"kv_sharing_target_layer_name": "shared"}, "skip_kv_update"),
        ({"use_causal_mask": False}, "non-causal attention"),
    ],
)
def test_forward_rejects_unsupported_pcp_streaming_features(
    impl_kwargs, expected_message, vllm_config_context
):
    query, key, value, kv_cache = _tensors()
    metadata = _metadata(pcp_streaming=True)

    with (
        set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()),
        pytest.raises(NotImplementedError, match=expected_message),
    ):
        _impl(**impl_kwargs).forward(_layer(), query, key, value, kv_cache, metadata)


@pytest.mark.parametrize(
    ("impl_kwargs", "expected_message"),
    [
        ({"logits_soft_cap": 30.0}, "logits soft cap"),
        ({"head_size": 64}, "head_size == 64"),
        ({"sliding_window": 128}, "sliding window"),
    ],
)
def test_initialize_kernel_rejects_unsupported_pcp_streaming_features(
    impl_kwargs,
    expected_message,
    cpu_vllm_config_context,
):
    with (
        set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()),
        pytest.raises(NotImplementedError, match=expected_message),
    ):
        _impl(**impl_kwargs).initialize_kernel(_layer())


@pytest.mark.tpu_test
def test_forward_keeps_non_pcp_batch_on_disabled_mode(monkeypatch, vllm_config_context):
    captured = _capture_kernel(monkeypatch)
    query, key, value, kv_cache = _tensors()
    metadata = _metadata()

    with set_vllm_model_wrapper_context(
        mesh=_mesh(), vllm_config=_vllm_config(pcp_size=1)
    ):
        _impl().forward(_layer(), query, key, value, kv_cache, metadata)

    assert captured["build"]["use_pcp_streaming"] is False
    assert captured["build"]["cp_kv_cache_interleave_size"] == 0


@pytest.mark.tpu_test
@pytest.mark.parametrize("kv_update_only", [False, True])
def test_forward_passes_kv_update_only_to_the_kernel_build(
    monkeypatch, vllm_config_context, kv_update_only
):
    # Not a PCP test (pcp_size=1): it lives here to reuse this file's forward
    # setup (`_capture_kernel`, `_impl`, `_tensors`, `_metadata`). The cache a
    # kv_update_only call leaves is the same as a normal call's, so only the
    # build arguments show whether forward asked for the fast kernel.
    captured = _capture_kernel(monkeypatch)
    query, key, value, kv_cache = _tensors()
    impl = _impl()
    impl.has_kv_update_only_kernel = True

    with set_vllm_model_wrapper_context(
        mesh=_mesh(), vllm_config=_vllm_config(pcp_size=1)
    ):
        impl.forward(
            _layer(), query, key, value, kv_cache, _metadata(),
            kv_update_only=kv_update_only,
        )  # fmt: skip

    assert captured["build"]["kv_update_only"] is kv_update_only


@pytest.mark.tpu_test
def test_initialize_kernel_prebuilds_streaming_variant_for_native_pcp(
    monkeypatch, vllm_config_context
):
    calls = []

    def fake_build(
        self,
        q_scale,
        k_scale,
        v_scale,
        skip_kv_update=False,
        use_pcp_streaming=False,
        cp_kv_cache_interleave_size=0,
        block_major=False,
        kv_update_only=False,
    ):
        calls.append((use_pcp_streaming, cp_kv_cache_interleave_size))
        return MagicMock()

    monkeypatch.setattr(PallasAttentionBackendImpl, "_build_rpa_kernel", fake_build)

    with set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()):
        _impl().initialize_kernel(_layer())

    assert calls == [(True, 4)]


@pytest.mark.tpu_test
def test_initialize_kernel_marks_the_batched_layer_as_streaming_under_pcp(
    monkeypatch, vllm_config_context
):
    monkeypatch.setattr(
        PallasAttentionBackendImpl,
        "_build_rpa_kernel",
        lambda self, *args, **kwargs: MagicMock(),
    )
    impl = _batched_impl()

    with set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()):
        impl.initialize_kernel(_layer())

    assert not impl.runs_batched_rpa_schedule()


@pytest.mark.tpu_test
def test_only_the_batched_kernel_reports_a_schedule_bound(vllm_config_context):
    """The batched kernel's HBM schedule has a capacity, which the runner
    checks each step against; the default kernel keeps no such schedule."""
    assert _batched_impl().runs_batched_rpa_schedule()
    assert not _impl().runs_batched_rpa_schedule()


@pytest.mark.parametrize(
    ("impl_cls", "state", "runs"),
    [
        (PallasBatchedRPAAttentionBackendImpl, {}, True),
        (PallasBatchedRPAAttentionBackendImpl, {"_pcp_streaming": True}, False),
        (PallasBatchedRPAAttentionBackendImpl, {"dcp_world_size": 4}, False),
        (
            PallasBatchedRPAAttentionBackendImpl,
            {"kv_replicated_over_dcp": True, "use_causal_mask": False},
            False,
        ),
        (PallasBatchedRPAAttentionBackendImpl, {"sharded_draft_dcp": object()}, False),
        (PallasBatchedRPAAttentionBackendImpl, {"head_size": 64}, False),
        (PallasBatchedRPAAttentionBackendImpl, {"sliding_window": 4096}, False),
        (
            PallasBatchedRPAAttentionBackendImpl,
            {"sliding_window": 4096, "use_causal_mask": False},
            False,
        ),
        (
            PallasBatchedRPAAttentionBackendImpl,
            {"_kernel_entry": _pallas_rpa_kernel_local},
            False,
        ),
        (
            PallasBatchedRPAAttentionBackendImpl,
            {"_batched_rpa_module": "a_model.kernels.batched_rpa"},
            False,
        ),
        (PallasAttentionBackendImpl, {}, False),
    ],
    ids=[
        "batched",
        "pcp",
        "dcp",
        "dcp-replicated-draft",
        "sharded-draft-dcp",
        "head-dim-64",
        "sliding-window",
        "non-causal-sliding-window",
        "local-draft",
        "model-kernel-package",
        "default",
    ],
)
def test_only_a_one_pass_batched_layer_reports_its_schedule(impl_cls, state, runs):
    """Read on the attributes that initialize_kernel, enable_sharded_draft_dcp
    and the runner's draft relocation set, without building a kernel. A layer with a
    sliding window, causal or not, runs the batched kernel in one pass but is
    not checked: the window bounds what the kernel schedules, not the
    runner's count."""
    impl = object.__new__(impl_cls)
    defaults = dict(
        _pcp_streaming=False,
        dcp_world_size=1,
        kv_replicated_over_dcp=False,
        sharded_draft_dcp=None,
        head_size=256,
        sliding_window=None,
        use_causal_mask=True,
    )
    for name, value in {**defaults, **state}.items():
        setattr(impl, name, value)
    assert impl.runs_batched_rpa_schedule() is runs


@pytest.mark.parametrize(
    ("head_size", "page_head_size", "runs"),
    [
        (64, None, False),
        (64, 64, False),
        (64, 128, True),
        (256, None, True),
        (256, 256, True),
    ],
    ids=[
        "hd64-unbound",
        "hd64-own-page",
        "hd64-on-a-wider-page",
        "hd256-unbound",
        "hd256",
    ],
)
def test_a_layer_reports_its_schedule_at_the_head_width_its_kernel_runs_at(
    cpu_vllm_config_context, head_size, page_head_size, runs
):
    """forward pads a layer's q/k/v to its page's head width
    (kv_page_head_size), and the hd64 kernel runs only a query of width 64.
    A head-size-64 layer in a wider page another spec defines runs the
    batched kernel, so with that page bound it reports its schedule."""
    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend

    impl = object.__new__(PallasBatchedRPAAttentionBackendImpl)
    state = dict(
        _pcp_streaming=False,
        dcp_world_size=1,
        kv_replicated_over_dcp=False,
        sharded_draft_dcp=None,
        head_size=head_size,
        num_kv_heads=4,
        _pool_is_seq_along_lane=False,
        sliding_window=None,
        use_causal_mask=True,
    )
    for name, value in state.items():
        setattr(impl, name, value)
    kv_cache = None
    if page_head_size is not None:
        kv_cache = torch.zeros(
            PallasAttentionBackend.get_kv_cache_shape(
                2, 16, 4, page_head_size, torch.bfloat16
            ),
            dtype=torch.bfloat16,
        )
    assert impl.runs_batched_rpa_schedule(kv_cache) is runs


@pytest.mark.parametrize(
    ("impl_cls", "state"),
    [
        (PallasAttentionBackendImpl, {}),
        (
            PallasBatchedRPAAttentionBackendImpl,
            {"_kernel_entry": _pallas_rpa_kernel_local},
        ),
    ],
    ids=["default", "local-draft"],
)
def test_a_layer_on_another_kernel_entry_reads_no_batched_layer_state(impl_cls, state):
    """The runner asks every attention layer whether it runs the batched
    kernel's schedule. A layer on another kernel entry answers from its
    entry alone, so it needs none of the attributes the batched kernel's
    answer reads (here none of them is set)."""
    impl = object.__new__(impl_cls)
    for name, value in state.items():
        setattr(impl, name, value)
    assert impl.runs_batched_rpa_schedule() is False


def test_a_sharded_draft_dcp_layer_reports_no_schedule(cpu_vllm_config_context):
    """A drafter layer whose KV is DCP-sharded like the target's
    (enable_sharded_draft_dcp, which the DFlash drafter calls under DCP)
    attends through the drafter's own implementation: initialize_kernel
    builds no kernel for it and leaves its DCP world size at 1. It runs no
    batched kernel, so it reports no schedule for the runner to check."""
    impl = _batched_impl()
    impl.kv_replicated_over_dcp = True
    layer = torch.nn.Module()
    layer.register_buffer("_k_scale", torch.ones(()))
    impl.enable_sharded_draft_dcp(
        layer, impl=MagicMock(), dcp=2, dcp_rank=1, kv_head_replicas=1
    )
    impl.initialize_kernel(layer)
    assert impl.dcp_world_size == 1 and impl.rpa_kernel is None
    assert not impl.runs_batched_rpa_schedule()


def test_streaming_rpa_partition_specs_cover_pcp_and_tp_axes():
    assert (
        PartitionSpec("pcp", None, "tp"),
        PartitionSpec("pcp", "tp"),
        PartitionSpec("pcp", "tp"),
        PartitionSpec("pcp", "tp"),
        PartitionSpec(),
        PartitionSpec(),
        PartitionSpec(),
        PartitionSpec(),
    ) == pcp_adapter.PCP_STREAMING_RPA_INPUT_PARTITION_SPECS
    assert (
        PartitionSpec("pcp", None, "tp"),
        PartitionSpec("pcp", "tp"),
    ) == pcp_adapter.PCP_STREAMING_RPA_OUTPUT_PARTITION_SPECS


def test_streaming_rpa_mesh_requests_full_pcp_tp_grid(monkeypatch):
    captured = {}
    mesh = object()

    def fake_get_mesh(axis_name, *, tp_axis_name):
        captured["axis_names"] = (axis_name, tp_axis_name)
        return mesh

    monkeypatch.setattr(pcp_adapter, "get_or_create_pcp_mesh", fake_get_mesh)

    assert pcp_adapter.get_pcp_streaming_mesh() is mesh
    assert captured["axis_names"] == ("pcp", "tp")


@pytest.mark.tpu_test
def test_build_rpa_kernel_reuses_prebuilt_config_before_mesh_lookup(
    monkeypatch, vllm_config_context
):
    impl = _impl()
    fake_mesh = object()

    monkeypatch.setattr(PallasAttentionBackendImpl, "_kernel_registry", {})

    def fake_select_kernel_mesh(_default_mesh, _use_pcp_streaming):
        return fake_mesh, fake_mesh, None

    class FakeOp:
        def register_fake(self, _fake_impl):
            pass

        def __call__(self, kv_cache, query, *_args, **_kwargs):
            return kv_cache, query

    monkeypatch.setattr(
        PallasAttentionBackendImpl,
        "_select_kernel_mesh",
        staticmethod(fake_select_kernel_mesh),
    )
    monkeypatch.setattr(
        "vllm_torchtpu.layers.adapter.attention.pcp_streaming_jax_op",
        lambda *_args, **_kwargs: FakeOp(),
    )

    with set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()):
        prebuilt = impl._build_rpa_kernel(
            None,
            None,
            None,
            use_pcp_streaming=True,
            cp_kv_cache_interleave_size=4,
        )

    def fail_select_kernel_mesh(_default_mesh, _use_pcp_streaming):
        raise AssertionError("mesh lookup should not run on prebuilt cache hit")

    monkeypatch.setattr(
        PallasAttentionBackendImpl,
        "_select_kernel_mesh",
        staticmethod(fail_select_kernel_mesh),
    )

    with set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()):
        cached = impl._build_rpa_kernel(
            None,
            None,
            None,
            use_pcp_streaming=True,
            cp_kv_cache_interleave_size=4,
        )

    assert cached is prebuilt


@pytest.mark.tpu_test
@pytest.mark.parametrize("block_major", [False, True])
def test_build_streaming_kernel_registers_eight_tensor_custom_op(
    monkeypatch, vllm_config_context, block_major
):
    impl = _impl()
    fake_mesh = object()
    captured = {}

    monkeypatch.setattr(PallasAttentionBackendImpl, "_kernel_registry", {})

    def fake_select_kernel_mesh(_default_mesh, use_pcp_streaming):
        assert use_pcp_streaming is True
        return (
            fake_mesh,
            fake_mesh,
            pcp_adapter.PCP_STREAMING_RPA_INPUT_PARTITION_SPECS,
        )

    class FakeOp:
        def register_fake(self, _fake_impl):
            pass

        def __call__(self, *args, **_kwargs):
            captured["op_args"] = args
            return args[0], args[1]

    def fake_jax_op(_name, fn, **kwargs):
        captured["signature"] = inspect.signature(fn, follow_wrapped=False)
        captured["input_partition_specs"] = kwargs["input_partition_specs"]
        captured["output_partition_specs"] = kwargs["output_partition_specs"]
        return FakeOp()

    monkeypatch.setattr(
        PallasAttentionBackendImpl,
        "_select_kernel_mesh",
        staticmethod(fake_select_kernel_mesh),
    )
    monkeypatch.setattr(
        "vllm_torchtpu.layers.adapter.attention.pcp_streaming_jax_op", fake_jax_op
    )

    with set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()):
        kernel = impl._build_rpa_kernel(
            None,
            None,
            None,
            use_pcp_streaming=True,
            cp_kv_cache_interleave_size=4,
            block_major=block_major,
        )

    params = list(captured["signature"].parameters.values())
    assert len(params) == 8
    assert all(p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for p in params)
    assert len(captured["input_partition_specs"]) == 8
    mesh = SimpleNamespace(shape={"pcp": 4, "tp": 2})
    local_cache = (8, 3, 16, 2, 1, 128) if block_major else (8, 16, 2, 1, 128)
    global_cache = (32, 3, 16, 4, 1, 128) if block_major else (32, 16, 4, 1, 128)
    assert (
        pallas_shapes.get_global_shape(
            local_cache, mesh, captured["input_partition_specs"][0]
        )
        == global_cache
    )
    assert (
        pallas_shapes.get_local_shape(
            global_cache, mesh, captured["output_partition_specs"][0]
        )
        == local_cache
    )

    query, key, value, kv_cache = _tensors()
    metadata = _metadata(pcp_streaming=True)

    kernel(
        kv_cache,
        query,
        key,
        value,
        metadata.seq_lens,
        metadata.block_tables,
        metadata.query_start_loc,
        metadata.request_distribution,
        None,
    )

    assert len(captured["op_args"]) == 8
    assert captured["op_args"][7] is metadata.request_distribution


@pytest.fixture
def hnd_vllm_config_context(monkeypatch):
    vllm_envs.disable_envs_cache()
    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "HND")
    config = VllmConfig(attention_config=AttentionConfig(backend="CUSTOM"))
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    with set_current_vllm_config(config):
        yield config


@pytest.mark.tpu_test
def test_pcp_hnd_layout_is_forwarded_to_streaming_kernel(
    monkeypatch, hnd_vllm_config_context
):
    impl = _batched_impl(kv_cache_dtype="fp8_e4m3")
    fake_mesh = object()
    captured = {}

    monkeypatch.setattr(PallasAttentionBackendImpl, "_kernel_registry", {})
    monkeypatch.setattr(
        PallasAttentionBackendImpl,
        "_select_kernel_mesh",
        staticmethod(lambda _mesh, _pcp: (fake_mesh, fake_mesh, None)),
    )

    def fake_make_kernel(**kwargs):
        captured.update(kwargs)
        return object()

    class FakeOp:
        def register_fake(self, _fake_impl):
            pass

    monkeypatch.setattr(
        "vllm_torchtpu.layers.adapter.attention.make_pcp_streaming_rpa_kernel",
        fake_make_kernel,
    )
    monkeypatch.setattr(
        "vllm_torchtpu.layers.adapter.attention.pcp_streaming_jax_op",
        lambda *_args, **_kwargs: FakeOp(),
    )

    with set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()):
        impl._build_rpa_kernel(
            None,
            0.125,
            0.25,
            use_pcp_streaming=True,
            cp_kv_cache_interleave_size=128,
        )

    assert captured["kv_layout"] == KVLayout.SEQ_ALONG_LANE


@pytest.mark.tpu_test
def test_pcp_hnd_layout_selects_sequence_cache_shape_and_page_sizes(
    hnd_vllm_config_context,
):
    shape = PallasBatchedRPAAttentionBackend.get_kv_cache_shape(
        8, 256, 1, 128, torch.float8_e4m3fn
    )

    assert shape == (8, 2, 32, 4, 256)
    parallel_config = hnd_vllm_config_context.parallel_config
    parallel_config.prefill_context_parallel_size = 8
    parallel_config.cp_kv_cache_interleave_size = 256
    assert PallasBatchedRPAAttentionBackend.get_supported_kernel_block_sizes() == [
        128,
        256,
        512,
        1024,
        2048,
        4096,
    ]


@pytest.mark.tpu_test
def test_pcp_hnd_layout_requires_custom_backend_and_fp8(hnd_vllm_config_context):
    with pytest.raises(NotImplementedError, match="non-CUSTOM"):
        _impl(kv_cache_dtype="fp8_e4m3")._validate_pcp_streaming_support(False)
    with pytest.raises(NotImplementedError, match="without an FP8"):
        _batched_impl()._validate_pcp_streaming_support(False)

    _batched_impl(kv_cache_dtype="fp8_e4m3")._validate_pcp_streaming_support(False)


def test_pcp_streaming_rejects_non_causal_layers():
    # The streaming kernel takes no causal flag, so a non-causal layer (e.g. a
    # DFlash draft) would silently run causal attention.
    impl = PallasAttentionBackendImpl.__new__(PallasAttentionBackendImpl)
    impl.kv_layout = KVLayout.HEAD_ALONG_SUBLANE
    impl.head_size = 128
    impl.sliding_window = None
    impl.sinks = None
    impl.logits_soft_cap = None
    impl.use_causal_mask = False
    with pytest.raises(NotImplementedError, match="non-causal attention"):
        impl._validate_pcp_streaming_support(skip_kv_update=False)
    impl.use_causal_mask = True
    impl._validate_pcp_streaming_support(skip_kv_update=False)


def test_initialize_kernel_rejects_non_causal_layers_under_dcp(
    cpu_vllm_config_context,
):
    # The DCP kernels take no causal flag, so a non-causal layer (e.g. a DFlash
    # draft) would silently run causal attention.
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=128),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=2
        ),
    )
    impl = _impl(use_causal_mask=False)
    with (
        set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=vllm_config),
        pytest.raises(NotImplementedError, match="non-causal layers"),
    ):
        impl.initialize_kernel(_layer())


def test_adapter_make_streaming_kernel_has_eight_tensor_signature_and_calls_wrapper(
    monkeypatch,
):
    captured = {}
    new_cache = object()
    output = object()

    def fake_pcp_wrapper(**kwargs):
        captured.update(kwargs)
        return output, new_cache

    monkeypatch.setattr(
        pcp_adapter, "sharded_pcp_ragged_paged_attention", fake_pcp_wrapper
    )

    mesh = SimpleNamespace(shape={"pcp": 16, "tp": 2})
    kernel = pcp_adapter.make_pcp_streaming_rpa_kernel(
        q_scale=None,
        k_scale=0.125,
        v_scale=0.25,
        mesh=mesh,
        sliding_window=None,
        sm_scale=1.0,
        soft_cap=None,
        skip_kv_update=False,
        cp_kv_cache_interleave_size=4,
    )

    params = list(inspect.signature(kernel).parameters.values())
    assert len(params) == 8
    assert all(p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for p in params)

    args = (
        object(),
        SimpleNamespace(shape=(8192, 64, 256)),
        *(object() for _ in range(6)),
    )
    assert kernel(*args) == (new_cache, output)
    assert captured["mesh"] is mesh
    assert captured["q"] is args[1]
    assert captured["k"] is args[2]
    assert captured["v"] is args[3]
    assert captured["kv_cache"] is args[0]
    assert captured["kv_lens"] is args[4]
    assert captured["page_indices"] is args[5]
    assert captured["cu_q_lens"] is args[6]
    assert captured["distribution"] is args[7]
    assert captured["attention_sink"] is None
    assert captured["sm_scale"] == 1.0
    assert captured["attention_chunk_size"] is None
    assert captured["q_scale"] is None
    assert captured["k_scale"] == 0.125
    assert captured["v_scale"] == 0.25
    assert captured["update_kv_cache"] is True
    assert captured["cp_kv_cache_interleave_size"] == 4


@pytest.mark.parametrize(
    ("kwargs", "expected_message"),
    [
        ({"soft_cap": 30.0, "skip_kv_update": False}, "logits soft cap"),
        ({"soft_cap": None, "skip_kv_update": True}, "skip_kv_update"),
    ],
)
def test_adapter_make_streaming_kernel_rejects_unsupported_features(
    kwargs, expected_message
):
    with pytest.raises(NotImplementedError, match=expected_message):
        pcp_adapter.make_pcp_streaming_rpa_kernel(
            q_scale=None,
            k_scale=None,
            v_scale=None,
            mesh=object(),
            sliding_window=None,
            sm_scale=1.0,
            cp_kv_cache_interleave_size=4,
            **kwargs,
        )


@pytest.mark.tpu_test
def test_build_pcp_streaming_callable_returns_stock_jax_callable(monkeypatch):
    """The callable must be stock, not a subclass that overrides __call__.

    It used to be a local subclass so it could size shard_map outputs from
    ``lowered._out_named_shardings``; stock derived them from
    ``lowered.out_avals``, which jax.export records as replicated. Now
    stock takes ``output_partition_specs`` directly, so the
    subclass is unnecessary -- and while it existed it silently dropped every
    argument stock's __call__ gained, ``mesh_device_ids`` included. Asserting
    the exact type is what keeps a subclass from creeping back in.
    """
    captured = {}

    monkeypatch.setattr(
        pcp_adapter.pallas_impl, "_verify_signature", lambda _signature: None
    )
    monkeypatch.setattr(
        pcp_adapter.pallas_impl, "_infer_static_argnums", lambda _signature: ()
    )
    monkeypatch.setattr(
        pcp_adapter.pallas_impl,
        "_get_kernel_invocation_key",
        lambda *_args, **_kwargs: "trace_key",
    )

    # Record the kwargs but hand back a genuinely jitted function:
    # JaxCallable.__init__ runs jax.export.export on it, which rejects
    # anything that is not the result of jit.
    real_jit = pcp_adapter.jax.jit

    def recording_jit(fn, **kwargs):
        captured["jit_kwargs"] = kwargs
        return real_jit(fn, **kwargs)

    monkeypatch.setattr(pcp_adapter.jax, "jit", recording_jit)

    mesh = object()
    callable_ = pcp_adapter.build_pcp_streaming_callable(
        "pcp::op",
        lambda tensor: tensor,
        donate_argnums=(0,),
        mesh=mesh,
        input_partition_specs=("input_spec",),
        output_partition_specs=("out_spec",),
    )

    assert type(callable_) is pcp_adapter.pallas_impl.JaxCallable
    assert callable_.name == "pcp::op"
    assert callable_.mesh is mesh
    assert callable_.input_partition_specs == ("input_spec",)
    assert callable_.output_partition_specs == ("out_spec",)
    assert callable_.donate_argnums == (0,)
    # Stock does not constrain the jit's outputs, and neither should this: the
    # shard_map body already declares out_specs, so pinning them again only
    # adds an advisory result attribute to a module whose partitioner is a
    # no-op. Matching stock is what makes the two paths interchangeable.
    assert "out_shardings" not in captured["jit_kwargs"]


@pytest.mark.tpu_test
def test_build_pcp_streaming_callable_defaults_output_specs(monkeypatch):
    monkeypatch.setattr(
        pcp_adapter.pallas_impl, "_verify_signature", lambda _signature: None
    )
    monkeypatch.setattr(
        pcp_adapter.pallas_impl, "_infer_static_argnums", lambda _signature: ()
    )
    monkeypatch.setattr(
        pcp_adapter.pallas_impl,
        "_get_kernel_invocation_key",
        lambda *_args, **_kwargs: "trace_key",
    )

    callable_ = pcp_adapter.build_pcp_streaming_callable(
        "pcp::op",
        lambda tensor: tensor,
        donate_argnums=None,
        mesh=object(),
        input_partition_specs=("input_spec",),
    )

    assert (
        callable_.output_partition_specs
        == pcp_adapter.PCP_STREAMING_RPA_OUTPUT_PARTITION_SPECS
    )


def test_adapter_converts_dimensions_sharded_over_pcp_and_tp():
    mesh = SimpleNamespace(shape={"pcp": 4, "tp": 2})
    spec = PartitionSpec(None, ("tp", "pcp"), None)

    global_shape = pallas_shapes._convert_partitioned_shape(
        (3, 8, 16), mesh, spec, to_global=True
    )
    local_shape = pallas_shapes._convert_partitioned_shape(
        global_shape, mesh, spec, to_global=False
    )

    assert global_shape == (3, 64, 16)
    assert local_shape == (3, 8, 16)


def test_adapter_rejects_nondivisible_compound_axis_output_shape():
    mesh = SimpleNamespace(shape={"pcp": 4, "tp": 2})
    with pytest.raises(ValueError, match="not divisible by mesh factor 8"):
        pallas_shapes._convert_partitioned_shape(
            (3, 63, 16),
            mesh,
            PartitionSpec(None, ("tp", "pcp"), None),
            to_global=False,
        )


def test_adapter_pcp_jax_op_uses_scoped_callable(monkeypatch):
    captured = {}

    class FakePcpCallable:
        def __init__(self, **kwargs):
            captured["callable_kwargs"] = kwargs

    class FakeCustomOp:
        def register_fake(self, fake_impl):
            captured["fake_impl"] = fake_impl

    def fake_custom_op(name, wrapped_fn, *, mutates_args):
        captured["custom_op"] = (name, wrapped_fn, mutates_args)
        return FakeCustomOp()

    monkeypatch.setattr(pcp_adapter.pallas_impl, "JaxCallable", FakePcpCallable)
    monkeypatch.setattr(
        pcp_adapter.pallas_impl, "_verify_signature", lambda _signature: None
    )
    monkeypatch.setattr(
        pcp_adapter.pallas_impl, "_infer_static_argnums", lambda _signature: ()
    )
    monkeypatch.setattr(
        pcp_adapter.pallas_impl,
        "_get_kernel_invocation_key",
        lambda *_args, **_kwargs: "trace_key",
    )
    monkeypatch.setattr(
        pcp_adapter.jax, "jit", lambda fn, **kwargs: ("jit_fn", fn, kwargs)
    )
    monkeypatch.setattr(pcp_adapter.torch.library, "custom_op", fake_custom_op)

    def fn(tensor):
        return tensor

    result = pcp_adapter.pcp_streaming_jax_op(
        "pcp::op",
        fn,
        donate_argnums=(0,),
        mesh=object(),
        input_partition_specs=("input_spec",),
    )

    assert isinstance(result, FakeCustomOp)
    assert isinstance(captured["custom_op"][1], FakePcpCallable)
    assert captured["callable_kwargs"]["name"] == "pcp::op"
    assert captured["callable_kwargs"]["jit_fn"][0] == "jit_fn"
    assert captured["callable_kwargs"]["donate_argnums"] == (0,)
    assert (
        captured["callable_kwargs"]["output_partition_specs"]
        == pcp_adapter.PCP_STREAMING_RPA_OUTPUT_PARTITION_SPECS
    )
    assert captured["custom_op"][2] == ()


def test_adapter_invoke_streaming_op_trims_generic_tensor_args():
    captured = {}
    kv_cache = object()
    generic_args = (*tuple(object() for _ in range(7)), None)
    expected = object()

    def fake_op(*args):
        captured["op_args"] = args
        return expected

    actual = pcp_adapter.invoke_pcp_streaming_op(fake_op, kv_cache, generic_args, {})

    assert actual is expected
    assert captured["op_args"] == (kv_cache, *generic_args[:7])


def test_adapter_invoke_streaming_op_rejects_unsupported_sink():
    args = tuple(object() for _ in range(8))

    with pytest.raises(NotImplementedError, match="attention sinks"):
        pcp_adapter.invoke_pcp_streaming_op(lambda *_args: None, object(), args, {})


def test_adapter_invoke_streaming_op_rejects_kwargs_and_wrong_arg_count():
    with pytest.raises(ValueError, match="does not accept keyword"):
        pcp_adapter.invoke_pcp_streaming_op(
            lambda *_args: None, object(), (), {"sink": object()}
        )

    with pytest.raises(ValueError, match="expects 8 tensor args"):
        pcp_adapter.invoke_pcp_streaming_op(lambda *_args: None, object(), (), {})


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "rebind_local, expects_kv_layout",
    [(False, True), (True, False)],
    ids=["batched entry", "tp=1 draft rebound to local entry"],
)
def test_kv_layout_kwarg_follows_the_bound_kernel_entry(
    monkeypatch, vllm_config_context, rebind_local, expects_kv_layout
):
    """`tpu_runner._initialize_attention_kernels` rebinds `_kernel_entry` on the
    instance for a tp=1 draft, so the kwarg must be decided per instance.

    Binding `kv_layout` into `_pallas_rpa_kernel_local`, which has no such
    parameter, took down both disagg spec-decode suites with
    `TypeError: got an unexpected keyword argument 'kv_layout'`.
    """
    from vllm_torchtpu.layers.adapter.attention import (
        PallasBatchedRPAAttentionBackendImpl,
    )

    impl = PallasBatchedRPAAttentionBackendImpl(
        num_heads=2,
        head_size=128,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="bfloat16",
    )
    if rebind_local:
        impl._kernel_entry = _pallas_rpa_kernel_local
        impl._kernel_op_prefix = "pallas::rpa_kernel_local"

    monkeypatch.setattr(PallasAttentionBackendImpl, "_kernel_registry", {})
    monkeypatch.setattr(
        PallasAttentionBackendImpl,
        "_select_kernel_mesh",
        staticmethod(lambda _mesh, _pcp: (object(), object(), None)),
    )

    captured = {}

    class FakeOp:
        def register_fake(self, _fake_impl):
            pass

        def __call__(self, kv_cache, query, *_args, **_kwargs):
            return kv_cache, query

    def fake_jax_op(_name, wrapped_fn, **_kwargs):
        captured["fn"] = wrapped_fn
        return FakeOp()

    monkeypatch.setattr(
        "vllm_torchtpu.layers.adapter.attention.pallas.jax_op", fake_jax_op
    )

    with set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()):
        impl._build_rpa_kernel(None, None, None)

    bound = captured["fn"]
    assert bound.func is impl._kernel_entry
    assert ("kv_layout" in bound.keywords) is expects_kv_layout
    # The partial must be callable with what it was bound to.
    inspect.signature(bound.func).bind_partial(**bound.keywords)


# --- block-major unified pool ---------------------------------------------------


@pytest.fixture
def cpu_vllm_config_context():
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    with set_current_vllm_config(config):
        yield


_BM_LAYOUT = BlockMajorPoolLayout(
    num_blocks=8, num_pools=3, split=4, pool_index_by_layer={}
)
_BM_POOL_INDEX = 1


def _reset_kernel_registry(monkeypatch, mesh_selection=None):
    """Empty the shared registry. Each build gets a new mesh unless
    `mesh_selection` is given, which every build then shares."""
    monkeypatch.setattr(PallasAttentionBackendImpl, "_kernel_registry", {})
    monkeypatch.setattr(
        PallasAttentionBackendImpl,
        "_select_kernel_mesh",
        staticmethod(lambda _mesh, _pcp: mesh_selection or (object(), object(), None)),
    )


@pytest.mark.parametrize("block_major", [True, False])
def test_forward_remaps_block_tables_for_the_block_major_pool(
    monkeypatch, cpu_vllm_config_context, block_major
):
    """Only a layer bound to a merged pool region hands the kernel remapped
    block tables; a per-region pool passes the scheduler's tables through."""
    captured = _capture_kernel(monkeypatch)
    query, key, value, kv_cache = _tensors()
    if block_major:
        kv_cache = torch.zeros(8, 3 * 4, 4, 2, 1, 128)
    block_tables = torch.arange(1, 9, dtype=torch.int32).reshape(2, 4)
    metadata = _metadata(block_tables=block_tables)
    impl = _impl()
    if block_major:
        impl._bm_kernel = True
        impl.set_block_major_pool(_BM_POOL_INDEX, _BM_LAYOUT)

    with set_vllm_model_wrapper_context(
        mesh=_mesh(), vllm_config=_vllm_config(pcp_size=1)
    ):
        impl.forward(_layer(), query, key, value, kv_cache, metadata)

    assert captured["build"]["block_major"] is block_major
    passed = captured["args"][5]
    if block_major:
        expected = flat_kernel_ids(block_tables, _BM_POOL_INDEX, 3, 4)
        assert passed.tolist() == expected.tolist()
        assert passed.tolist() != block_tables.tolist()
    else:
        assert passed is block_tables


def test_forward_accepts_missing_key_value_on_kv_shared_layer(
    monkeypatch, cpu_vllm_config_context
):
    """vLLM passes key=value=None to KV-shared layers; the kernel still gets
    K/V operands of the layer's shape and runs with skip_kv_update."""
    captured = _capture_kernel(monkeypatch)
    query, _, _, kv_cache = _tensors()
    impl = _impl(kv_sharing_target_layer_name="shared")

    with set_vllm_model_wrapper_context(
        mesh=_mesh(), vllm_config=_vllm_config(pcp_size=1)
    ):
        outputs = impl.forward(_layer(), query, None, None, kv_cache, _metadata())

    assert captured["build"]["skip_kv_update"] is True
    key, value = captured["args"][2:4]
    assert key.shape == value.shape == (query.shape[0], 1, 128)
    assert outputs.shape == query.shape


def test_build_rpa_kernel_rejects_an_entry_without_block_major(
    monkeypatch, cpu_vllm_config_context
):
    impl = _impl()
    impl._kernel_entry = _pallas_rpa_kernel_local
    impl._kernel_op_prefix = "pallas::rpa_kernel_local"
    _reset_kernel_registry(monkeypatch)

    with (
        set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()),
        pytest.raises(NotImplementedError, match="block-major"),
    ):
        impl._build_rpa_kernel(None, None, None, block_major=True)


def test_build_rpa_kernel_keys_the_registry_on_block_major(
    monkeypatch, cpu_vllm_config_context
):
    impl = _impl()
    _reset_kernel_registry(monkeypatch)
    registered = []

    class FakeOp:
        def register_fake(self, _fake_impl):
            pass

        def __call__(self, kv_cache, query, *_args, **_kwargs):
            return kv_cache, query

    def fake_jax_op(name, wrapped_fn, **_kwargs):
        registered.append((name, wrapped_fn))
        return FakeOp()

    monkeypatch.setattr(
        "vllm_torchtpu.layers.adapter.attention.pallas.jax_op", fake_jax_op
    )

    with set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()):
        layer_major = impl._build_rpa_kernel(None, None, None)
        block_major = impl._build_rpa_kernel(None, None, None, block_major=True)
        again = impl._build_rpa_kernel(None, None, None, block_major=True)

    assert layer_major is not block_major
    assert again is block_major
    assert len(PallasAttentionBackendImpl._kernel_registry) == 2
    (lm_name, lm_fn), (bm_name, bm_fn) = registered
    assert lm_name != bm_name
    assert "block_major" not in lm_fn.keywords
    assert bm_fn.keywords["block_major"] is True
    assert bm_fn.func is impl._kernel_entry


def _build_capturing_prefill_stage(monkeypatch, impl):
    """Build the layer's kernel, returning each wrapped entry it registers."""
    registered = []

    class FakeOp:
        def register_fake(self, _fake_impl):
            pass

    def fake_jax_op(_name, wrapped_fn, **_kwargs):
        registered.append(wrapped_fn)
        return FakeOp()

    monkeypatch.setattr(
        "vllm_torchtpu.layers.adapter.attention.pallas.jax_op", fake_jax_op
    )
    with set_vllm_model_wrapper_context(
        mesh=_mesh(), vllm_config=_vllm_config(pcp_size=1)
    ):
        impl.rpa_kernel = impl._build_rpa_kernel(None, None, None)
    return registered


@pytest.mark.parametrize("head_size", [128, 64], ids=["hd128", "hd64"])
@pytest.mark.parametrize(
    "kernel_entry", [None, _pallas_rpa_kernel_local], ids=["v3_sharded", "v3_local"]
)
def test_build_rpa_kernel_binds_the_prefill_stage(
    monkeypatch, cpu_vllm_config_context, kernel_entry, head_size
):
    # DFlash routes rows to the PREFILL stage when `fixed_length_stage` says
    # so; the kernel must be bound with that same size, or it does not run
    # them in that stage.
    impl = _impl(head_size=head_size)
    if kernel_entry is not None:
        impl._kernel_entry = kernel_entry
    impl.chunk_prefill_size = 16
    _reset_kernel_registry(monkeypatch)

    (fn,) = _build_capturing_prefill_stage(monkeypatch, impl)

    assert fn.keywords["chunk_prefill_size"] == 16
    assert impl.fixed_length_stage(16) == "prefill"
    assert impl.fixed_length_stage(5) is None


def test_build_rpa_kernel_binds_no_prefill_stage_on_batched_rpa(
    monkeypatch, cpu_vllm_config_context
):
    impl = _batched_impl()
    impl.chunk_prefill_size = 16
    _reset_kernel_registry(monkeypatch)

    (fn,) = _build_capturing_prefill_stage(monkeypatch, impl)

    assert "chunk_prefill_size" not in fn.keywords
    assert impl.fixed_length_stage(16) is None


def test_build_rpa_kernel_keys_the_registry_on_the_prefill_stage(
    monkeypatch, cpu_vllm_config_context
):
    # The registry is shared by all layers. Build every layer on one mesh, so
    # only `chunk_prefill_size` tells their registry keys apart.
    _reset_kernel_registry(monkeypatch, mesh_selection=(object(), object(), None))

    def build(chunk_prefill_size):
        impl = _impl()
        impl.chunk_prefill_size = chunk_prefill_size
        return impl, _build_capturing_prefill_stage(monkeypatch, impl)

    with_stage, (with_stage_fn,) = build(16)
    without_stage, (without_stage_fn,) = build(None)
    # A layer without the stage must not reuse the op that has it.
    assert with_stage_fn.keywords["chunk_prefill_size"] == 16
    assert "chunk_prefill_size" not in without_stage_fn.keywords
    assert without_stage.rpa_kernel is not with_stage.rpa_kernel
    assert len(PallasAttentionBackendImpl._kernel_registry) == 2
    assert with_stage.fixed_length_stage(16) == "prefill"
    assert without_stage.fixed_length_stage(16) is None

    # Another layer with the same stage reuses the registered op.
    again, registered = build(16)
    assert registered == []
    assert again.rpa_kernel is with_stage.rpa_kernel

    # A layer whose size changes builds again rather than keeping its cached
    # kernel, and gets the matching registered op.
    with_stage.chunk_prefill_size = None
    assert _build_capturing_prefill_stage(monkeypatch, with_stage) == []
    assert with_stage.rpa_kernel is without_stage.rpa_kernel


@pytest.mark.parametrize("pcp", [4, 16])
@pytest.mark.parametrize("max_num_seqs", [32, 64, 128])
def test_pcp_streaming_does_not_apply_smem_page_table_bound(pcp, max_num_seqs):
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=1048576),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=1,
        ),
    )
    assert get_tpu_min_page_size(config) == 1


@pytest.mark.parametrize(
    "dcp,max_num_seqs,expected",
    [
        (2, 32, 128),
        (2, 64, 256),
        (2, 128, 512),
        (8, 32, 32),
        (8, 64, 64),
        (8, 128, 128),
    ],
)
def test_dcp_keeps_rank_local_smem_page_table_bound(dcp, max_num_seqs, expected):
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=1048576),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=dcp,
        ),
    )
    # A configured 384-token page is too small for DCP2 at 128 sequences,
    # but remains valid for DCP8 under the same 512-KiB SMEM budget.
    assert get_tpu_min_page_size(config) == expected


def test_dcp_page_table_bound_rounds_up_incomplete_local_page():
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=1048577),
        scheduler_config=SimpleNamespace(max_num_seqs=128),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=2,
        ),
    )
    assert get_tpu_min_page_size(config) == 1024


@pytest.mark.parametrize("max_num_seqs,expected", [(32, 256), (64, 512), (128, 1024)])
def test_non_cp_keeps_page_table_lower_bound(max_num_seqs, expected):
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=1048576),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
    )
    assert get_tpu_min_page_size(config) == expected


@pytest.mark.parametrize("q_block_size", [None, 128])
def test_streaming_passes_q_tile_selection_to_wrapper(monkeypatch, q_block_size):
    captured = {}

    def fake_wrapper(**kwargs):
        captured.update(kwargs)
        return None, None

    monkeypatch.setattr(pcp_adapter, "sharded_pcp_ragged_paged_attention", fake_wrapper)
    kernel = pcp_adapter.make_pcp_streaming_rpa_kernel(
        q_scale=None,
        k_scale=None,
        v_scale=None,
        mesh=SimpleNamespace(shape={"pcp": 8, "tp": 1}),
        sliding_window=None,
        skip_kv_update=False,
        cp_kv_cache_interleave_size=128,
        q_block_size=q_block_size,
    )
    query = SimpleNamespace(shape=(32768, 64, 256))
    kernel(None, query, None, None, None, None, None, None)
    assert captured["q_block_size"] == q_block_size
