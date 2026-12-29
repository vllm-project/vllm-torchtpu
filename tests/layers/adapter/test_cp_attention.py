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
            assert args[6] is layer.dcp_rank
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


def test_runtime_dcp_rank_buffer_shares_ops_and_slices_lse_per_rank(
    monkeypatch, cpu_vllm_config_context
):
    from vllm_torchtpu.distributed import dcp_comm

    built = []
    monkeypatch.setattr(attention, "_SHARED_DCP_RANK_BUFFERS", {})
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(
        cp_attention,
        "_build_dcp_kernel_op",
        lambda _name, fn: built.append(fn) or fn,
    )

    class _DummyLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._k_scale_float = 0.5
            self._v_scale_float = 0.25
            self.register_buffer("_k_scale", torch.tensor(0.5))

    impls, layers = [], []
    for rank in (0, 1):
        group = SimpleNamespace(world_size=2, rank_in_group=rank)
        monkeypatch.setattr(attention, "_get_dcp_group", lambda g=group: g)
        layer = _DummyLayer()
        impl = _impl()
        with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
            impl.initialize_kernel(layer)
        assert layer.dcp_rank.dtype == torch.int32
        assert layer.dcp_rank.tolist() == [rank]
        assert "dcp_rank" not in layer.state_dict()
        impls.append(impl)
        layers.append(layer)

    assert len(built) == 2
    assert impls[0].rpa_dcp_cache_kernel is impls[1].rpa_dcp_cache_kernel
    assert impls[0].rpa_dcp_new_kernel is impls[1].rpa_dcp_new_kernel

    # Rank-agnostic cp_lse_ag_out_rs slices each rank's LSE using rank_tensor.
    world_size = 4
    out_full = torch.arange(2 * world_size * 2 * 2, dtype=torch.float32).reshape(
        2, world_size * 2, 2
    )
    lse_full = (
        torch.arange(2 * world_size * 2, dtype=torch.float32).reshape(2, world_size * 2)
        * 0.3
    )
    for rank in range(world_size):

        def _make_grp(group_rank: int):
            return SimpleNamespace(
                world_size=world_size,
                rank_in_group=group_rank,
                all_gather=lambda t, dim=0: torch.cat(
                    [t + i * 0.5 for i in range(world_size)], dim=dim
                ),
                reduce_scatter=lambda t, dim=1, r=group_rank: t.chunk(
                    world_size, dim=dim
                )[r],
            )

        out_ref, lse_ref = dcp_comm.cp_lse_ag_out_rs(
            out_full, lse_full, _make_grp(rank), return_lse=True
        )
        # Keep reduce_scatter on rank while setting rank_in_group=0 so the test
        # fails if rank_tensor is ignored and group.rank_in_group is sliced instead.
        mismatched_grp = SimpleNamespace(
            world_size=world_size,
            rank_in_group=0,
            all_gather=lambda t, dim=0: torch.cat(
                [t + i * 0.5 for i in range(world_size)], dim=dim
            ),
            reduce_scatter=lambda t, dim=1, r=rank: t.chunk(world_size, dim=dim)[r],
        )
        out_got, lse_got = dcp_comm.cp_lse_ag_out_rs(
            out_full,
            lse_full,
            mismatched_grp,
            return_lse=True,
            rank_tensor=torch.tensor([rank], dtype=torch.int32),
        )
        torch.testing.assert_close(out_got, out_ref)
        torch.testing.assert_close(lse_got, lse_ref)


def test_shared_dcp_rank_buffer_dedups_dynamo_placeholder_and_enables_cse(
    monkeypatch, cpu_vllm_config_context
):
    """All DCP layers must share one dcp_rank tensor object so Dynamo lifts one
    placeholder instead of N distinct args that defeat rpa_metadata_schedule
    CSE."""
    monkeypatch.setattr(attention, "_SHARED_DCP_RANK_BUFFERS", {})
    monkeypatch.setattr(
        attention, "_build_dcp_kernels", lambda **_kw: (object(), object())
    )
    monkeypatch.setattr(
        attention,
        "_get_dcp_group",
        lambda: SimpleNamespace(world_size=4, rank_in_group=2, ranks=(0, 1, 2, 3)),
    )

    layers = []
    for _ in range(2):
        impl = _impl()
        layer = torch.nn.Module()
        layer._k_scale_float = 0.5
        layer._v_scale_float = 0.25
        layer.register_buffer("_k_scale", torch.tensor(0.5))
        with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
            impl.initialize_kernel(layer)
        layers.append(layer)

    assert layers[0].dcp_rank is layers[1].dcp_rank

    class TwoLayer(torch.nn.Module):
        def __init__(self, l0, l1):
            super().__init__()
            self.l0 = l0
            self.l1 = l1

        def forward(self, x):
            return x + self.l0.dcp_rank.to(x.dtype) + self.l1.dcp_rank.to(x.dtype)

    seen_phs: list[str] = []

    def _capture(gm, _ex):
        seen_phs.extend(n.name for n in gm.graph.nodes if n.op == "placeholder")
        return gm

    torch._dynamo.reset()
    torch.compile(TwoLayer(layers[0], layers[1]), backend=_capture)(torch.zeros(4))
    rank_phs = [p for p in seen_phs if "dcp_rank" in p]
    assert len(rank_phs) == 1, f"expected 1 shared dcp_rank placeholder, got {seen_phs}"
