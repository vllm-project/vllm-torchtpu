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
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.config import (
    DeviceConfig,
    VllmConfig,
    get_current_vllm_config,
    set_current_vllm_config,
)
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

from vllm_torchtpu.distributed import dcp_comm
from vllm_torchtpu.distributed.dcp_comm import (
    compute_dcp_gray_order,
    get_or_create_dcp_gray_group,
)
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


def _config(pp=1):
    return SimpleNamespace(
        model_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=2,
            pipeline_parallel_size=pp,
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


@pytest.mark.parametrize(
    "coords,expected",
    [
        # 2x4, long axis varies fastest.
        (
            [(x, y, 0) for x in range(2) for y in range(4)],
            (0, 1, 2, 3, 7, 6, 5, 4),
        ),
        # 2x4, short axis varies fastest (14 -> 8 hops).
        (
            [(x, y, 0) for y in range(4) for x in range(2)],
            (0, 2, 4, 6, 7, 5, 3, 1),
        ),
        # 4x2 (long-axis-first plane).
        (
            [(x, y, 0) for x in range(4) for y in range(2)],
            (0, 2, 4, 6, 7, 5, 3, 1),
        ),
        # Extent-1 on x: y x z plane.
        (
            [(3, y, z) for y in range(2) for z in range(4)],
            (0, 1, 2, 3, 7, 6, 5, 4),
        ),
        # 2x2 plane.
        (
            [(x, y, 1) for x in range(2) for y in range(2)],
            (0, 1, 3, 2),
        ),
        # Sparse 4-device diagonal with bounding extents (2, 4, 1): must skip cleanly.
        ([(0, 0, 0), (1, 1, 0), (0, 2, 0), (1, 3, 0)], None),
        # Duplicate chip coords with (2, 2, 1) extents so len(set) check runs.
        ([(0, 0, 0), (0, 0, 0), (0, 1, 0), (1, 0, 0)], None),
        # Unsupported degree.
        ([(0, 0, 0), (1, 0, 0)], None),
    ],
)
def test_compute_dcp_gray_order_layouts(coords, expected):
    order, reason = compute_dcp_gray_order(coords)
    assert order == expected, reason
    if order is not None:
        n = len(coords)
        for i in range(n):
            a, b = coords[order[i]], coords[order[(i + 1) % n]]
            assert sum(abs(a[d] - b[d]) for d in range(3)) == 1


def test_get_or_create_dcp_gray_group_builds_caches_and_restores(monkeypatch):
    monkeypatch.setattr(dcp_comm, "_DCP_GRAY_GROUP_CACHE", {})
    raw_devices = [
        SimpleNamespace(coords=(x, y, 0))
        for _lane in range(2)
        for y in range(2)
        for x in range(2)
    ]
    fake_mesh = SimpleNamespace(devices=np.array(raw_devices, dtype=object))
    built_calls: list[dict[str, object]] = []

    def orig_new_group(ranks=None, backend=None, sort_ranks=True):
        built_calls.append(
            {"ranks": list(ranks), "backend": backend, "sort_ranks": sort_ranks}
        )
        return SimpleNamespace(ranks=list(ranks))

    monkeypatch.setattr(dcp_comm, "get_or_create_dcp_mesh", lambda: fake_mesh)
    monkeypatch.setattr(
        dcp_comm.parallel_state,
        "get_world_group",
        lambda: SimpleNamespace(local_rank=0, device_group=object()),
    )
    monkeypatch.setattr(dcp_comm.dist, "get_backend", lambda _g: "tpu")
    monkeypatch.setattr(dcp_comm.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dcp_comm.dist, "new_group", orig_new_group)

    seen_groups: list[list[list[int]]] = []

    def fake_init_mpg(groups, local_rank, backend, group_name="dcp"):
        seen_groups.append([list(g) for g in groups])
        # Invoke dist.new_group for rank 0's lane to verify sort_ranks=False.
        pg = dcp_comm.dist.new_group(groups[0], backend=backend)
        assert built_calls[-1]["sort_ranks"] is False
        return SimpleNamespace(ranks=pg.ranks, group_name=group_name)

    monkeypatch.setattr(
        dcp_comm.parallel_state, "init_model_parallel_group", fake_init_mpg
    )

    grp = SimpleNamespace(world_size=4, rank_in_group=0)
    pg1 = get_or_create_dcp_gray_group(grp)
    assert seen_groups == [[[0, 2, 3, 1], [4, 6, 7, 5]]]
    assert pg1.ranks == [0, 2, 3, 1]
    assert dcp_comm.dist.new_group is orig_new_group
    # Cache hit does not rebuild.
    assert get_or_create_dcp_gray_group(grp) is pg1
    assert len(built_calls) == 1

    # Unsupported DCP > 1 size logs warning_once and returns None.
    with patch.object(dcp_comm.logger, "warning_once") as warn_once:
        assert get_or_create_dcp_gray_group(SimpleNamespace(world_size=2)) is None
        warn_once.assert_called_once()

    # Backend returning sorted ranks instead of expected Gray order raises RuntimeError.
    monkeypatch.setattr(dcp_comm, "_DCP_GRAY_GROUP_CACHE", {})
    monkeypatch.setattr(
        dcp_comm.parallel_state,
        "init_model_parallel_group",
        lambda groups, local_rank, backend, group_name="dcp": SimpleNamespace(
            ranks=sorted(groups[0]), group_name=group_name
        ),
    )
    with pytest.raises(RuntimeError, match="expected Gray order"):
        get_or_create_dcp_gray_group(grp)

    # Missing coords raise so ranks cannot diverge silently.
    bad_mesh = SimpleNamespace(
        devices=np.array([SimpleNamespace(coords=None) for _ in range(4)], dtype=object)
    )
    monkeypatch.setattr(dcp_comm, "get_or_create_dcp_mesh", lambda: bad_mesh)
    with pytest.raises(RuntimeError, match="device.coords"):
        get_or_create_dcp_gray_group(grp)

    # None skip outcome (duplicate coords) runs real compute_dcp_gray_order
    # once and caches None.
    dup_mesh = SimpleNamespace(
        devices=np.array(
            [
                SimpleNamespace(coords=c)
                for c in [(0, 0, 0), (0, 0, 0), (0, 1, 0), (1, 0, 0)]
            ],
            dtype=object,
        )
    )
    monkeypatch.setattr(dcp_comm, "get_or_create_dcp_mesh", lambda: dup_mesh)
    monkeypatch.setattr(
        dcp_comm,
        "compute_dcp_gray_order",
        MagicMock(wraps=dcp_comm.compute_dcp_gray_order),
    )
    assert get_or_create_dcp_gray_group(grp) is None
    assert get_or_create_dcp_gray_group(grp) is None
    assert dcp_comm.compute_dcp_gray_order.call_count == 1


def test_forward_with_dcp_uses_gray_group_when_configured(
    monkeypatch, cpu_vllm_config_context
):
    calls = []
    dcp_group = SimpleNamespace(
        world_size=4,
        rank_in_group=2,
        all_gather=lambda t, dim=1: (calls.append("orig_ag"), t)[1],
    )
    gray_group = SimpleNamespace(
        world_size=4,
        rank_in_group=3,
        all_gather=lambda t, dim=1: (
            calls.append("gray_ag"),
            torch.cat([t] * 4, dim=dim),
        )[1],
    )
    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: dcp_group)
    monkeypatch.setattr(
        cp_attention,
        "build_dcp_kernels",
        lambda **_kw: (
            lambda _kv, q, *_a: (torch.ones_like(q), torch.zeros(q.shape[:2])),
            lambda _kv, q, *_a: (torch.ones_like(q), torch.zeros(q.shape[:2])),
        ),
    )
    monkeypatch.setattr(
        cp_attention,
        "cp_lse_ag_out_rs",
        lambda out, lse, grp, return_lse=False: (
            calls.append(("rs", grp is gray_group)),
            (out[:, :8], lse[:, :8]),
        )[1],
    )
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)

    metadata = SimpleNamespace(
        seq_lens=torch.tensor([2], dtype=torch.int32),
        block_tables=torch.zeros(1, 2, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        request_distribution=torch.tensor([1, 1, 1], dtype=torch.int32),
    )
    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=0.25)
    q = torch.ones(2, 8, 256)
    k = torch.ones(2, 1, 256)
    out = cp_attention.forward_with_dcp(
        layer=layer,
        query=q,
        key=k,
        value=k,
        kv_cache=torch.empty(1),
        attn_metadata=metadata,
        sliding_window=None,
        sm_scale=0.0625,
        logits_soft_cap=None,
        kv_cache_quantized_dtype=None,
        dcp_world_size=4,
        dcp_rank=2,
        gray_group=gray_group,
    )
    assert out.shape == q.shape
    assert calls == ["gray_ag", ("rs", True)]

    monkeypatch.setattr(
        attention, "_build_dcp_kernels", lambda **_kw: (object(), object())
    )
    monkeypatch.setattr(attention, "_get_dcp_group", lambda: dcp_group)
    monkeypatch.setattr(
        attention, "_get_or_create_dcp_gray_group", lambda _g: gray_group
    )
    monkeypatch.setattr(attention.envs, "TPU_DCP_GRAY_ORDER", True)
    impl = _impl()
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
        impl.initialize_kernel(layer)
    assert impl.dcp_gray_group is gray_group
    out_impl = impl._run_dcp_forward(layer, q, k, k, torch.empty(1), metadata)
    assert out_impl.shape == q.shape
    assert calls[-2:] == ["gray_ag", ("rs", True)]

    # pp > 1 skips Gray ordering with warning_once instead of risking peer hang.
    impl_pp = _impl()
    with (
        set_vllm_model_wrapper_context(mesh=None, vllm_config=_config(pp=2)),
        patch.object(attention.logger, "warning_once") as warn_once,
    ):
        impl_pp.initialize_kernel(layer)
    assert impl_pp.dcp_gray_group is None
    warn_once.assert_called_once()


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
