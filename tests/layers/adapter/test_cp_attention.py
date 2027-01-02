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
"""CPU tests for DCP layout propagation and kernel registry isolation.

Real TPU pass correctness is covered by test_attention_dcp_hnd.py. Here the
kernel builder and collectives are replaced so both adapter entry points and
the registry can be checked together, including reuse across layers/layouts.
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.config import (
    DeviceConfig,
    VllmConfig,
    get_current_vllm_config,
    set_current_vllm_config,
)
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

from vllm_torchtpu import additional_config_flags
from vllm_torchtpu.kernels.experimental.batched_rpa.configs import (
    AttentionScope,
    Fp8Operand,
    KVLayout,
    NativeFp8,
)
from vllm_torchtpu.layers.adapter import attention, cp_attention, native_fp8_scope
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)


@pytest.fixture
def cpu_vllm_config_context():
    # CPU CI does not register torch's TPU device type. These tests only
    # exercise layout propagation with CPU tensors and mocked kernels.
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    with set_current_vllm_config(config):
        yield


def _impl(cls=attention.PallasBatchedRPAAttentionBackendImpl, head_size=256):
    return cls(
        num_heads=8,
        head_size=head_size,
        scale=head_size**-0.5,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8",
    )


def _opted_in_impl(tiles):
    """A layer built with the batched RPA options in --additional-config: the
    tuned tiles only for the HND cache they take (a layer refuses them on
    another), as a model's config hook may set them, and the skip, as an
    explicit value sets it. The layer reads them when it is built."""
    config = get_current_vllm_config()
    hnd = config.cache_config.kv_cache_layout == "LBHNC"
    additional_config = config.additional_config
    additional_config[additional_config_flags.BATCHED_RPA_TUNED_TILES_KEY] = (
        tiles and hnd
    )
    additional_config[additional_config_flags.BATCHED_RPA_SKIP_EMPTY_MIXED_KEY] = tiles
    return _impl()


def _config():
    return SimpleNamespace(
        model_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=2,
        ),
    )


def _stub_dcp(monkeypatch, build_op, rank=0):
    """Replace the DCP group (two ranks: all_gather repeats this rank's tensor,
    reduce_scatter doubles it), the op builder and the sync, and start from an
    empty DCP kernel registry. Returns a layer with the KV scales the kernels
    read."""
    # The cases compile the forward of up to three layers each; start from a
    # clean dynamo cache so they do not add up to its recompile limit.
    torch._dynamo.reset()
    group = SimpleNamespace(
        world_size=2,
        rank_in_group=rank,
        all_gather=lambda tensor, dim: torch.cat([tensor, tensor], dim=dim),
        reduce_scatter=lambda tensor, dim: (2 * tensor).chunk(2, dim)[rank],
    )
    monkeypatch.setattr(attention, "_get_dcp_group", lambda: group)
    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: group)
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", build_op)
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)
    return SimpleNamespace(_k_scale_float=0.5, _v_scale_float=0.25)


def _dcp_forward(impl, layer, compiled):
    """`impl`'s DCP forward of three one-token decode sequences, under
    torch.compile (eager backend, full graph) when `compiled`."""
    metadata = SimpleNamespace(
        seq_lens=torch.tensor([2, 3, 4], dtype=torch.int32),
        block_tables=torch.zeros(3, 2, dtype=torch.int32),
        query_start_loc=torch.arange(4, dtype=torch.int32),
        request_distribution=torch.tensor([3, 3, 3], dtype=torch.int32),
    )
    query = torch.ones(3, 8, 256)
    key = torch.ones(3, 1, 256)
    forward = impl._run_dcp_forward
    if compiled:
        forward = torch.compile(forward, backend="eager", fullgraph=True)
    return forward(layer, query, key, key, torch.empty(1), metadata)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("tiles", [False, True])
def test_dcp_layout_survives_prebuild_forward_and_registry_reuse(
    monkeypatch, rank, compiled, tiles, cpu_vllm_config_context
):
    """With `tiles`, the layers take skip_empty_mixed, and the HND layer
    tuned_tiles, from --additional-config, as the served config sets
    them, and both DCP ops carry them. The DCP ops take no decode lanes:
    calculate_block_sizes gives the tuned lanes to FULL-scope calls only."""
    built, calls = [], []

    def build_op(_name, fn):
        built.append(fn)

        def kernel(_cache, query, *args):
            scope = fn.keywords["attention_scope"]
            calls.append((fn.keywords["kv_layout"], scope, query.shape))
            value = 1 if scope == AttentionScope.CACHE_ONLY else 3
            return torch.full_like(query, value), torch.zeros(query.shape[:2])

        return kernel

    layer = _stub_dcp(monkeypatch, build_op, rank)
    implementations = []
    # The third layer must reuse NHD's ops after HND has populated the registry.
    for layout in ("LBNHC", "LBHNC", "LBNHC"):
        get_current_vllm_config().cache_config.kv_cache_layout = layout
        impl = _opted_in_impl(tiles)
        hnd = layout == "LBHNC"
        assert (impl.tuned_tiles, impl.skip_empty_mixed) == (tiles and hnd, tiles)
        with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
            impl.initialize_kernel(layer)
        implementations.append(impl)

    assert len(built) == 4  # Two layouts, two scopes; shared by matching layers.
    # The NHD layer's two ops, then the HND layer's.
    assert [fn.keywords["tuned_tiles"] for fn in built] == [False, False, tiles, tiles]
    assert all(fn.keywords["skip_empty_mixed"] is tiles for fn in built)
    assert not any(
        {"decode_lanes", "decode_batch_size"} & set(fn.keywords) for fn in built
    )
    assert (
        implementations[0].rpa_dcp_cache_kernel
        is implementations[2].rpa_dcp_cache_kernel
    )
    assert (
        implementations[0].rpa_dcp_new_kernel is implementations[2].rpa_dcp_new_kernel
    )
    assert (
        implementations[0].rpa_dcp_cache_kernel
        is not implementations[1].rpa_dcp_cache_kernel
    )
    assert (
        implementations[0].rpa_dcp_new_kernel
        is not implementations[1].rpa_dcp_new_kernel
    )

    for impl, expected_layout in zip(
        implementations,
        (
            KVLayout.HEAD_ALONG_SUBLANE,
            KVLayout.SEQ_ALONG_LANE,
            KVLayout.HEAD_ALONG_SUBLANE,
        ),
    ):
        # The per-layer layout must survive even if the current config changes.
        get_current_vllm_config().cache_config.kv_cache_layout = "LBHNC"
        output = _dcp_forward(impl, layer, compiled)
        assert calls[-2:] == [
            (expected_layout, AttentionScope.CACHE_ONLY, (3, 16, 256)),
            (expected_layout, AttentionScope.NEW_TOKENS_ONLY, (3, 8, 256)),
        ]
        # Two cached partials (value=1, weight=1 each) and one new partial
        # (value=3, weight=1), including both production LSE merges.
        torch.testing.assert_close(output, torch.full((3, 8, 256), 5 / 3))
    assert len(built) == 4  # Forward must reuse the prebuilt ops for each layout.
    assert all(type(fn.keywords["kv_layout"]) is KVLayout for fn in built)


@pytest.mark.parametrize("draft", [False, True], ids=["target", "draft"])
@pytest.mark.parametrize("compiled", [False, True])
def test_dcp_forward_reuses_the_ops_built_with_the_layer_modes_and_tiles(
    monkeypatch, compiled, draft, cpu_vllm_config_context
):
    """The forward pass must run the DCP ops initialize_kernel built for the
    layer, with the layer's reduced-precision modes (every mode off for a
    draft) and tuned tiles. An op built in the forward would be built while
    torch.compile traces it, which torch_tpu's jax_op cannot do under
    dynamo."""
    built = []

    def build_op(_name, fn):
        built.append(fn)

        def kernel(_cache, query, *args):
            return torch.ones_like(query), torch.zeros(query.shape[:2])

        return kernel

    layer = _stub_dcp(monkeypatch, build_op)
    pv_static = NativeFp8(pv=Fp8Operand.STATIC)
    modes = native_fp8_scope.AttentionModes(
        native_fp8=pv_static, native_fp8_prefill=pv_static, decode_exp2=True
    )
    impl = _impl()
    # As the model's settings, its tile rule and an explicit skip set them
    # before the kernels are built.
    impl.attention_modes = modes
    impl.tuned_tiles = True
    impl.skip_empty_mixed = True
    impl.is_attention_draft = draft
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
        impl.initialize_kernel(layer)
    assert len(built) == 2
    expected_modes = native_fp8_scope.OFF if draft else modes
    assert all(fn.keywords["attention_modes"] == expected_modes for fn in built)
    assert all(fn.keywords["tuned_tiles"] is True for fn in built)
    assert all(fn.keywords["skip_empty_mixed"] is True for fn in built)

    _dcp_forward(impl, layer, compiled)
    assert len(built) == 2  # No op is built in the forward pass.


@pytest.mark.parametrize("compiled", [False, True])
def test_dcp_forward_runs_the_ops_built_at_init(
    monkeypatch, compiled, cpu_vllm_config_context
):
    """The forward runs the DCP ops initialize_kernel built for the layer, the
    cache pass and then the new-token pass, even after settings that select
    the ops have changed: it looks nothing up, so it never builds an op inside
    the torch.compile trace."""
    torch._dynamo.reset()
    built, calls = [], []

    def build_op(_name, fn):
        built.append(fn)

        def kernel(_cache, query, *args):
            calls.append(fn)
            return torch.ones_like(query), torch.zeros(query.shape[:2])

        return kernel

    group = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        all_gather=lambda tensor, dim: torch.cat([tensor, tensor], dim=dim),
        reduce_scatter=lambda tensor, dim: (2 * tensor).chunk(2, dim)[0],
    )
    monkeypatch.setattr(attention, "_get_dcp_group", lambda: group)
    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: group)
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", build_op)
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)
    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=0.25)
    impl = _impl()
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
        impl.initialize_kernel(layer)
    assert len(built) == 2
    # Settings the ops were built with, changed after initialize_kernel.
    impl.decode_query_size = 4
    impl.skip_empty_mixed = True

    metadata = SimpleNamespace(
        seq_lens=torch.tensor([2, 3, 4], dtype=torch.int32),
        block_tables=torch.zeros(3, 2, dtype=torch.int32),
        query_start_loc=torch.arange(4, dtype=torch.int32),
        request_distribution=torch.tensor([3, 3, 3], dtype=torch.int32),
    )
    forward = impl._run_dcp_forward
    if compiled:
        forward = torch.compile(forward, backend="eager", fullgraph=True)
    key = torch.ones(3, 1, 256)
    forward(layer, torch.ones(3, 8, 256), key, key, torch.empty(1), metadata)
    assert len(built) == 2
    assert calls == built


def test_dcp_forward_needs_the_ops_built_at_init(monkeypatch, cpu_vllm_config_context):
    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: SimpleNamespace())
    impl = _impl()
    key = torch.ones(3, 1, 256)
    with pytest.raises(RuntimeError, match="DCP kernels are not built"):
        impl._run_dcp_forward(
            SimpleNamespace(_k_scale_float=0.5, _v_scale_float=0.25),
            torch.ones(3, 8, 256),
            key,
            key,
            torch.empty(1),
            SimpleNamespace(),
        )


def test_dcp_kernel_default_layout_reuses_explicit_nhd(monkeypatch):
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", lambda name, fn: fn)
    kwargs = dict(
        sliding_window=None,
        sm_scale=0.0625,
        logits_soft_cap=None,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        cp_group_size=2,
        cp_rank=0,
    )
    implicit = cp_attention.build_dcp_kernels(**kwargs)
    explicit = cp_attention.build_dcp_kernels(
        **kwargs, kv_layout=KVLayout.HEAD_ALONG_SUBLANE
    )
    assert all(a is b for a, b in zip(implicit, explicit))


@pytest.mark.parametrize(
    "cls,head_size",
    [
        (attention.PallasAttentionBackendImpl, 256),
        (attention.PallasBatchedRPAAttentionBackendImpl, 64),
    ],
)
def test_dcp_hnd_rejects_backends_that_allocate_nhd(
    cls, head_size, cpu_vllm_config_context
):
    get_current_vllm_config().cache_config.kv_cache_layout = "LBHNC"
    impl = _impl(cls, head_size)
    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=0.25)
    with (
        set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()),
        pytest.raises(NotImplementedError, match="DCP with HND requires"),
    ):
        impl.initialize_kernel(layer)


def test_merge_attn_results_masks_zero_weight_nonfinite_without_nan_to_num():
    out_a = torch.tensor(
        [
            [[float("nan"), float("inf")]],  # lse_a=-inf, lse_b finite
            [[2.0, 4.0]],  # lse_a finite, lse_b=-inf
            [[float("nan"), float("-inf")]],  # both -inf
            [[1.0, 3.0]],  # both finite
            [[100.0, -200.0]],  # ea underflows to 0
        ],
        dtype=torch.bfloat16,
    )
    out_b = torch.tensor(
        [
            [[5.0, 7.0]],
            [[float("nan"), float("inf")]],
            [[float("inf"), float("nan")]],
            [[3.0, 5.0]],
            [[9.0, -11.0]],
        ],
        dtype=torch.bfloat16,
    )
    lse_a = torch.tensor(
        [[float("-inf")], [1.5], [float("-inf")], [0.0], [-1000.0]],
        dtype=torch.float32,
    )
    lse_b = torch.tensor(
        [[2.0], [float("-inf")], [float("-inf")], [0.0], [1.0]],
        dtype=torch.float32,
    )

    out, lse = cp_attention.merge_attn_results(out_a, lse_a, out_b, lse_b)
    assert out.dtype == torch.float32
    assert lse.dtype == torch.float32
    torch.testing.assert_close(
        out,
        torch.tensor(
            [
                [[5.0, 7.0]],
                [[2.0, 4.0]],
                [[0.0, 0.0]],
                [[2.0, 4.0]],
                [[9.0, -11.0]],
            ],
            dtype=torch.float32,
        ),
    )
    assert torch.isinf(lse[2, 0]) and lse[2, 0] < 0
    torch.testing.assert_close(lse[0, 0], torch.tensor(2.0))
    torch.testing.assert_close(lse[1, 0], torch.tensor(1.5))
    torch.testing.assert_close(lse[3, 0], torch.log(torch.tensor(2.0)))
    torch.testing.assert_close(lse[4, 0], torch.tensor(1.0))

    # Equal finite outputs under same dtype preserve exact values under compile.
    compiled_merge = torch.compile(
        cp_attention.merge_attn_results, backend="eager", fullgraph=True
    )
    c_out, c_lse = compiled_merge(out_a, lse_a, out_b, lse_b)
    torch.testing.assert_close(c_out, out)
    torch.testing.assert_close(c_lse, lse)

    # Confirm the exported graph does not emit nan_to_num ops.
    class _MergeMod(torch.nn.Module):
        def forward(self, oa, la, ob, lb):
            return cp_attention.merge_attn_results(oa, la, ob, lb)

    gm = torch.export.export(_MergeMod(), (out_a, lse_a, out_b, lse_b)).graph_module
    nan_to_num_nodes = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and "nan_to_num" in str(n.target)
    ]
    assert nan_to_num_nodes == [], f"Unexpected nan_to_num ops: {nan_to_num_nodes}"
