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


def test_cp_lse_ag_out_rs_rank_tensor_matches_slice():
    from vllm_torchtpu.distributed.dcp_comm import cp_lse_ag_out_rs

    torch.manual_seed(0)
    dcp_size = 4
    num_tokens, local_heads, head_dim = 5, 3, 8
    out_all = torch.randn(num_tokens, local_heads * dcp_size, head_dim)
    lse_all = torch.randn(num_tokens, local_heads * dcp_size)

    for rank in range(dcp_size):
        group = SimpleNamespace(
            world_size=dcp_size,
            rank_in_group=rank,
            all_gather=lambda t, dim: torch.cat([t] * dcp_size, dim=dim),
            reduce_scatter=lambda t, dim, r=rank: t.chunk(dcp_size, dim)[r],
        )
        out_ref, lse_ref = cp_lse_ag_out_rs(out_all, lse_all, group, return_lse=True)
        out_dyn, lse_dyn = cp_lse_ag_out_rs(
            out_all,
            lse_all,
            group,
            return_lse=True,
            rank_tensor=torch.tensor([rank], dtype=torch.int32),
        )
        torch.testing.assert_close(out_dyn, out_ref)
        torch.testing.assert_close(lse_dyn, lse_ref)


def test_dcp_forward_identical_fx_fingerprint_across_ranks(
    monkeypatch, cpu_vllm_config_context
):
    """All DCP ranks must produce the same FX graph fingerprint so
    TPU_PRECOMPILE_PEER_REPLAY can share compiled artifacts across local ranks."""
    from vllm_torchtpu.compilation.graph_fingerprint import _graph_fingerprint

    dcp_size = 8
    recorded_ranks = []

    def build_op(_name, fn):
        def kernel(
            _cache,
            query,
            key,
            value,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            cp_rank,
            q_scale,
            k_scale,
            v_scale,
        ):
            recorded_ranks.append((fn.keywords["attention_scope"], cp_rank))
            return torch.ones_like(query), torch.zeros(query.shape[:2])

        return kernel

    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", build_op)
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)

    class _FakeLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._k_scale_float = 0.5
            self._v_scale_float = 0.25
            self.register_buffer("_k_scale", torch.tensor(0.5), persistent=False)

    class _Wrapper(torch.nn.Module):
        def __init__(self, impl, layer):
            super().__init__()
            self.impl = impl
            self.layer = layer

        def forward(self, q, k, v, kv_cache, meta):
            return self.impl._run_dcp_forward(self.layer, q, k, v, kv_cache, meta)

    fingerprints = []
    q = torch.ones(3, 4, 16)
    k = torch.ones(3, 1, 16)
    kv_cache = torch.empty(1)
    meta = SimpleNamespace(
        seq_lens=torch.tensor([2, 3, 4], dtype=torch.int32),
        block_tables=torch.zeros(3, 2, dtype=torch.int32),
        query_start_loc=torch.arange(4, dtype=torch.int32),
        request_distribution=torch.tensor([3, 3, 3], dtype=torch.int32),
    )

    for rank in (0, 1, 5, 7):
        group = SimpleNamespace(
            world_size=dcp_size,
            rank_in_group=rank,
            all_gather=lambda t, dim: torch.cat([t] * dcp_size, dim=dim),
            reduce_scatter=lambda t, dim: t.chunk(dcp_size, dim)[0],
        )
        monkeypatch.setattr(attention, "_get_dcp_group", lambda g=group: g)
        monkeypatch.setattr(cp_attention, "get_dcp_group", lambda g=group: g)

        layer = _FakeLayer()
        impl = _impl(head_size=16)
        cfg = SimpleNamespace(
            model_config=None,
            parallel_config=SimpleNamespace(
                tensor_parallel_size=8,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=dcp_size,
            ),
        )
        with set_vllm_model_wrapper_context(mesh=None, vllm_config=cfg):
            impl.initialize_kernel(layer)
        assert hasattr(layer, "dcp_rank_tensor")
        assert layer.dcp_rank_tensor.tolist() == [rank]

        seen_fp = []

        def capture_backend(gm, _example_inputs, out=seen_fp):
            out.append(_graph_fingerprint(gm))
            return gm.forward

        torch._dynamo.reset()
        wrapper = _Wrapper(impl, layer)
        compiled = torch.compile(wrapper, backend=capture_backend, fullgraph=True)
        compiled(q, k, k, kv_cache, meta)
        assert len(seen_fp) == 1 and seen_fp[0] is not None
        fingerprints.append(seen_fp[0])

    assert len(set(fingerprints)) == 1, (
        f"Fingerprints differed across ranks: {fingerprints}"
    )
