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

    # Two layouts, two scopes; shared by matching layers. With the remote-DMA
    # ops, HND also prebuilds the cache pass that writes the new tokens.
    num_built = 4 + (envs.TPU_DCP_GQA_REMOTE_DMA_MAX_TOKENS > 0)
    assert len(built) == num_built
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
    assert len(built) == num_built  # Forward must reuse the prebuilt ops.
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


def test_remote_dma_ops_are_rank_dependent(monkeypatch):
    """The remote-DMA ops and the new-token KV write bake the rank's DCP index
    into their program under a name every rank shares: building them marks
    them rank-dependent, so no rank replays a peer's compiled artifact of a
    graph that calls them."""
    from vllm_torchtpu.compilation import graph_fingerprint

    names = []

    def jax_op(name, fn, **kwargs):
        names.append(name)
        return SimpleNamespace(register_fake=lambda fake: None)

    monkeypatch.setattr(graph_fingerprint, "_RANK_DEPENDENT_SCHEMA_PREFIXES", set())
    monkeypatch.setattr(cp_attention, "get_or_create_dcp_mesh", lambda: object())
    monkeypatch.setattr(cp_attention.pallas, "jax_op", jax_op)
    monkeypatch.setattr(cp_attention, "sharded_gather_heads", lambda *a: None)
    monkeypatch.setattr(cp_attention, "sharded_exchange_merge", lambda *a: None)
    cp_attention.build_dcp_remote_dma_ops.cache_clear()
    try:
        cp_attention.build_dcp_remote_dma_ops(
            3,
            8,
            cp_attention.NewTokenAttention(sm_scale=0.0625),
            KVLayout.SEQ_ALONG_LANE,
        )
    finally:
        cp_attention.build_dcp_remote_dma_ops.cache_clear()

    prefixes = ["pallas::dcp_gather_heads", "pallas::dcp_exchange_merge"]
    prefixes.append("pallas::dcp_kv_write")
    assert [n.rsplit("_", 1)[0] for n in names] == prefixes
    assert all(graph_fingerprint._schema_is_rank_dependent(n) for n in names)


def test_rpa_dcp_ops_are_rank_dependent(monkeypatch):
    """The DCP RPA passes hold the rank as a constant under per-process
    instance names: building them marks them rank-dependent too."""
    from vllm_torchtpu.compilation import graph_fingerprint

    monkeypatch.setattr(graph_fingerprint, "_RANK_DEPENDENT_SCHEMA_PREFIXES", set())
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", lambda name, fn: name)
    names = cp_attention.build_dcp_kernels(
        sliding_window=None,
        sm_scale=0.0625,
        logits_soft_cap=None,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        cp_group_size=2,
        cp_rank=1,
    )

    assert [n.rsplit("_", 1)[0] for n in names] == [
        "pallas::rpa_dcp_cache",
        "pallas::rpa_dcp_new",
    ]
    assert all(graph_fingerprint._schema_is_rank_dependent(n) for n in names)


@pytest.mark.parametrize(
    "layout,writes_in_cache_pass",
    [(KVLayout.SEQ_ALONG_LANE, True), (KVLayout.HEAD_ALONG_SUBLANE, False)],
)
def test_remote_dma_forward_writes_new_kv_once(
    monkeypatch, layout, writes_in_cache_pass
):
    """On the remote-DMA path the cache pass writes SEQ_ALONG_LANE pages
    itself (its op built with writes_new_kv) and the separate write op does not
    run; HEAD_ALONG_SUBLANE pages keep the write op and a plain cache pass."""
    cache_writes, kv_writes = [], []

    def build_op(_name, fn):
        def kernel(_cache, query, *args):
            if fn.keywords["attention_scope"] == AttentionScope.CACHE_ONLY:
                cache_writes.append(fn.keywords["writes_new_kv"])
            return torch.zeros_like(query), torch.zeros(query.shape[:2])

        return kernel

    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", build_op)
    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: object())
    monkeypatch.setattr(cp_attention, "_use_remote_dma_dcp", lambda *a: True)
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)
    ops = cp_attention.DcpRemoteDmaOps(
        gather_heads=lambda q, n: torch.cat([q, q], dim=1),
        exchange_merge=lambda out, lse, query, *a: torch.zeros_like(query),
        write_kv=lambda *a: kv_writes.append(a),
        attn=cp_attention.NewTokenAttention(sm_scale=0.0625),
    )
    metadata = SimpleNamespace(
        seq_lens=torch.tensor([5, 6], dtype=torch.int32),
        block_tables=torch.zeros(2, 2, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
    )
    query, key = torch.ones(8, 8, 256), torch.ones(8, 1, 256)
    cp_attention.forward_with_dcp(
        layer=SimpleNamespace(),
        query=query,
        key=key,
        value=key,
        kv_cache=torch.empty(1),
        attn_metadata=metadata,
        sliding_window=None,
        sm_scale=0.0625,
        logits_soft_cap=None,
        kv_cache_quantized_dtype=None,
        dcp_world_size=2,
        dcp_rank=0,
        kv_layout=layout,
        decode_query_size=4,
        remote_dma_ops=ops,
    )

    assert cache_writes == [writes_in_cache_pass]
    assert len(kv_writes) == (0 if writes_in_cache_pass else 1)
