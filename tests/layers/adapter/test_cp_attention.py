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

import jax.numpy as jnp
import pytest
import torch
from vllm.config import (
    DeviceConfig,
    VllmConfig,
    get_current_vllm_config,
    set_current_vllm_config,
)
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental.batched_rpa.configs import (
    AttentionScope,
    KVLayout,
)
from vllm_torchtpu.layers.adapter import attention, cp_attention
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


def _config():
    return SimpleNamespace(
        model_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=2,
        ),
    )


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("compiled", [False, True])
def test_dcp_layout_survives_prebuild_forward_and_registry_reuse(
    monkeypatch, rank, compiled, cpu_vllm_config_context
):
    built, calls = [], []

    def build_op(_name, fn):
        built.append(fn)

        def kernel(_cache, query, *args):
            scope = fn.keywords["attention_scope"]
            calls.append((fn.keywords["kv_layout"], scope, query.shape))
            value = 1 if scope == AttentionScope.CACHE_ONLY else 3
            return torch.full_like(query, value), torch.zeros(query.shape[:2])

        return kernel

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
    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=0.25)
    implementations = []
    # The third layer must reuse NHD's ops after HND has populated the registry.
    for layout in ("LBNHC", "LBHNC", "LBNHC"):
        get_current_vllm_config().cache_config.kv_cache_layout = layout
        impl = _impl()
        with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
            impl.initialize_kernel(layer)
        implementations.append(impl)

    assert len(built) == 4  # Two layouts, two scopes; shared by matching layers.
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

    metadata = SimpleNamespace(
        seq_lens=torch.tensor([2, 3, 4], dtype=torch.int32),
        block_tables=torch.zeros(3, 2, dtype=torch.int32),
        query_start_loc=torch.arange(4, dtype=torch.int32),
        request_distribution=torch.tensor([3, 3, 3], dtype=torch.int32),
    )
    query = torch.ones(3, 8, 256)
    key = torch.ones(3, 1, 256)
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
        forward = impl._run_dcp_forward
        if compiled:
            forward = torch.compile(forward, backend="eager", fullgraph=True)
        output = forward(layer, query, key, key, torch.empty(1), metadata)
        assert calls[-2:] == [
            (expected_layout, AttentionScope.CACHE_ONLY, (3, 16, 256)),
            (expected_layout, AttentionScope.NEW_TOKENS_ONLY, (3, 8, 256)),
        ]
        # Two cached partials (value=1, weight=1 each) and one new partial
        # (value=3, weight=1), including both production LSE merges.
        torch.testing.assert_close(output, torch.full_like(query, 5 / 3))
    assert len(built) == 4  # Forward must reuse the prebuilt ops for each layout.
    assert all(type(fn.keywords["kv_layout"]) is KVLayout for fn in built)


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


def test_pallas_rpa_kernel_dcp_maps_compact_lse_env(monkeypatch):
    seen: list[tuple[AttentionScope, object]] = []

    def spy_rpa(**kwargs):
        seen.append((kwargs["attention_scope"], kwargs["compact_lse"]))
        return kwargs["queries"], kwargs["kv_cache"], jnp.zeros((1, 1))

    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", lambda _name, fn: fn)
    monkeypatch.setattr(
        cp_attention._batched_rpa_wrapper, "ragged_paged_attention", spy_rpa
    )
    build_kwargs = dict(
        sliding_window=None,
        sm_scale=0.0625,
        logits_soft_cap=None,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        cp_group_size=2,
        cp_rank=0,
    )
    q = jnp.zeros((1, 2, 128), dtype=jnp.bfloat16)
    kv = jnp.zeros((1, 1, 128), dtype=jnp.bfloat16)
    cache = jnp.zeros((1, 16, 1, 2, 128), dtype=jnp.bfloat16)
    i32 = jnp.zeros((1,), dtype=jnp.int32)
    call_args = (
        cache,
        q,
        kv,
        kv,
        i32,
        i32,
        jnp.array([0, 1], dtype=jnp.int32),
        jnp.array([1, 1, 1], dtype=jnp.int32),
        None,
        None,
        None,
    )

    monkeypatch.setattr(envs, "TPU_BATCHED_RPA_COMPACT_LSE", False)
    off_cache, off_new = cp_attention.build_dcp_kernels(**build_kwargs)
    monkeypatch.setattr(envs, "TPU_BATCHED_RPA_COMPACT_LSE", True)
    on_cache, on_new = cp_attention.build_dcp_kernels(**build_kwargs)
    # Toggling back must reuse the first cached pair rather than rebuilding.
    monkeypatch.setattr(envs, "TPU_BATCHED_RPA_COMPACT_LSE", False)
    off_cache_again, off_new_again = cp_attention.build_dcp_kernels(**build_kwargs)

    assert off_cache is not on_cache
    assert off_new is not on_new
    assert off_cache_again is off_cache
    assert off_new_again is off_new

    # Toggling the env var after build must not alter already-built ops.
    monkeypatch.setattr(envs, "TPU_BATCHED_RPA_COMPACT_LSE", True)
    off_cache(*call_args)
    off_new(*call_args)
    monkeypatch.setattr(envs, "TPU_BATCHED_RPA_COMPACT_LSE", False)
    on_cache(*call_args)
    on_new(*call_args)
    assert seen == [
        (AttentionScope.CACHE_ONLY, False),
        (AttentionScope.NEW_TOKENS_ONLY, False),
        (AttentionScope.CACHE_ONLY, "auto"),
        (AttentionScope.NEW_TOKENS_ONLY, "auto"),
    ]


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
