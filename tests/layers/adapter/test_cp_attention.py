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

from vllm_torchtpu.additional_config_flags import DCP_GQA_RS_BF16_KEY
from vllm_torchtpu.distributed import dcp_comm
from vllm_torchtpu.kernels.experimental.batched_rpa.configs import (
    AttentionScope,
    KVLayout,
)
from vllm_torchtpu.layers.adapter import attention, cp_attention
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform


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


def test_dcp_gray_rank_buffer_selection_and_dynamo_dedup(
    monkeypatch, cpu_vllm_config_context
):
    """Verify forward_with_dcp selects dcp_gray_rank only when gray_group is set
    and shares a single dcp_gray_rank Dynamo placeholder across layers."""
    monkeypatch.setattr(attention, "_SHARED_DCP_RANK_BUFFERS", {})
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})

    ag_calls: list[str] = []
    rs_calls: list[tuple[object, torch.Tensor | None]] = []
    kernel_ranks: list[torch.Tensor] = []

    dcp_group = SimpleNamespace(
        world_size=4,
        rank_in_group=2,
        all_gather=lambda t, dim=1: (
            ag_calls.append("dcp"),
            torch.cat([t] * 4, dim=dim),
        )[1],
    )
    gray_group = SimpleNamespace(
        world_size=4,
        rank_in_group=3,
        all_gather=lambda t, dim=1: (
            ag_calls.append("gray"),
            torch.cat([t] * 4, dim=dim),
        )[1],
    )

    def _build_op(_name, fn):
        def _kernel(_kv, q, *args):
            kernel_ranks.append(args[6])
            return torch.ones_like(q), torch.zeros(q.shape[:2])

        return _kernel

    monkeypatch.setattr(attention, "_get_dcp_group", lambda: dcp_group)
    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: dcp_group)
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", _build_op)
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(
        cp_attention,
        "cp_lse_ag_out_rs",
        lambda out, lse, grp, return_lse=False, rank_tensor=None, **_kw: (
            rs_calls.append((grp, rank_tensor)),
            (out[:, :8], lse[:, :8]),
        )[1],
    )

    metadata = SimpleNamespace(
        seq_lens=torch.tensor([2], dtype=torch.int32),
        block_tables=torch.zeros(1, 2, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        request_distribution=torch.tensor([1, 1, 1], dtype=torch.int32),
    )
    q = torch.ones(2, 8, 256)
    k = torch.ones(2, 1, 256)

    def _make_layer():
        layer = torch.nn.Module()
        layer._k_scale_float = 0.5
        layer._v_scale_float = 0.25
        layer.register_buffer("_k_scale", torch.tensor(0.5))
        return layer

    # Case 1: dcp_gray_group=None passes dcp_rank to cp_lse_ag_out_rs.
    layer_no_gray = _make_layer()
    impl_no_gray = _impl()
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
        impl_no_gray.initialize_kernel(layer_no_gray)
    assert getattr(layer_no_gray, "dcp_gray_rank", None) is None
    impl_no_gray._run_dcp_forward(layer_no_gray, q, k, k, torch.empty(1), metadata)
    assert ag_calls[-1] == "dcp"
    assert rs_calls[-1][0] is dcp_group
    assert rs_calls[-1][1] is layer_no_gray.dcp_rank
    assert rs_calls[-1][1].tolist() == [2]

    # Case 2: non-identity dcp_gray_group (dcp_rank=2, gray_rank=3) passes
    # layer.dcp_gray_rank [3] to cp_lse_ag_out_rs, keeps dcp_rank [2] for RPA,
    # and shares one dcp_gray_rank buffer & Dynamo placeholder across layers.
    layers = []
    impls = []
    for _ in range(2):
        layer = _make_layer()
        impl = _impl()
        impl.dcp_gray_group = gray_group
        with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
            impl.initialize_kernel(layer)
        assert layer.dcp_rank.tolist() == [2]
        assert layer.dcp_gray_rank.dtype == torch.int32
        assert layer.dcp_gray_rank.tolist() == [3]
        assert "dcp_gray_rank" not in layer.state_dict()
        layers.append(layer)
        impls.append(impl)

    assert layers[0].dcp_gray_rank is layers[1].dcp_gray_rank
    kernel_ranks.clear()
    impls[0]._run_dcp_forward(layers[0], q, k, k, torch.empty(1), metadata)
    assert ag_calls[-1] == "gray"
    assert rs_calls[-1][0] is gray_group
    assert rs_calls[-1][1] is layers[0].dcp_gray_rank
    assert rs_calls[-1][1].tolist() == [3]
    assert all(r is layers[0].dcp_rank for r in kernel_ranks)

    class TwoGrayLayers(torch.nn.Module):
        def __init__(self, l0, l1):
            super().__init__()
            self.l0 = l0
            self.l1 = l1

        def forward(self, x):
            return (
                x
                + self.l0.dcp_gray_rank.to(x.dtype)
                + self.l1.dcp_gray_rank.to(x.dtype)
            )

    seen_phs: list[str] = []

    def _capture(gm, _ex):
        seen_phs.extend(n.name for n in gm.graph.nodes if n.op == "placeholder")
        return gm

    torch._dynamo.reset()
    torch.compile(TwoGrayLayers(layers[0], layers[1]), backend=_capture)(torch.zeros(4))
    gray_phs = [p for p in seen_phs if "dcp_gray_rank" in p]
    assert len(gray_phs) == 1, (
        f"expected 1 shared dcp_gray_rank placeholder, got {seen_phs}"
    )


@pytest.mark.parametrize("dcp_rank", [None, 0])
def test_forward_with_dcp_accepts_int_or_none_dcp_rank(
    monkeypatch, cpu_vllm_config_context, dcp_rank
):
    """Legacy/unit callers passing int or missing layer.dcp_rank fall back to
    rank_tensor=None cleanly without failing cp_lse_ag_out_rs."""
    seen_rank_tensors: list[torch.Tensor | None] = []
    dcp_group = SimpleNamespace(
        world_size=2,
        rank_in_group=1,
        all_gather=lambda t, dim=1: torch.cat([t, t], dim=dim),
        reduce_scatter=lambda t, dim=1: t.chunk(2, dim=dim)[1],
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
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)

    from vllm_torchtpu.distributed import dcp_comm

    real_merge = dcp_comm.cp_lse_ag_out_rs

    def _spy_merge(*args, **kwargs):
        seen_rank_tensors.append(kwargs.get("rank_tensor"))
        return real_merge(*args, **kwargs)

    monkeypatch.setattr(cp_attention, "cp_lse_ag_out_rs", _spy_merge)

    metadata = SimpleNamespace(
        seq_lens=torch.tensor([2], dtype=torch.int32),
        block_tables=torch.zeros(1, 2, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        request_distribution=torch.tensor([1, 1, 1], dtype=torch.int32),
    )
    q = torch.ones(2, 8, 16)
    k = torch.ones(2, 1, 16)
    out = cp_attention.forward_with_dcp(
        layer=SimpleNamespace(_k_scale_float=0.5, _v_scale_float=0.25),
        query=q,
        key=k,
        value=k,
        kv_cache=torch.empty(1),
        attn_metadata=metadata,
        sliding_window=None,
        sm_scale=0.25,
        logits_soft_cap=None,
        kv_cache_quantized_dtype=None,
        dcp_world_size=2,
        dcp_rank=dcp_rank,
    )
    assert out.shape == q.shape
    assert seen_rank_tensors == [None]

    # _run_dcp_forward on a bare SimpleNamespace() without initialize_kernel
    # forwards dcp_rank=None cleanly instead of raising AttributeError.
    captured: dict[str, object] = {}

    def _fake_forward(**kwargs):
        captured["dcp_rank"] = kwargs["dcp_rank"]
        captured["dcp_gray_rank"] = kwargs["dcp_gray_rank"]
        return torch.zeros_like(kwargs["query"])

    monkeypatch.setattr(attention, "_forward_with_dcp", _fake_forward)
    impl = _impl()
    impl._run_dcp_forward(SimpleNamespace(), q, k, k, torch.empty(1), metadata)
    assert captured == {"dcp_rank": None, "dcp_gray_rank": None}


def test_dcp_q_ag_dim0_prebuilds_compiles_and_matches_3d_prepare_inputs(
    monkeypatch, cpu_vllm_config_context
):
    """TPU_DCP_Q_AG_DIM0=1 prebuilds the 4D op for num_kv_heads=1, gathers on
    dim=0 under fullgraph torch.compile, keeps num_kv_heads>1 on 3D dim=1, and
    matches 3D prepare_inputs bit-for-bit."""
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.experimental.batched_rpa import (
        wrapper as batched_rpa_wrapper,
    )

    monkeypatch.setattr(attention, "_SHARED_DCP_RANK_BUFFERS", {})
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(envs, "TPU_DCP_Q_AG_DIM0", True)

    built: list[tuple[str, tuple[int, ...] | None]] = []

    def _build_op(op_name, fn, *, fake_fn=cp_attention._fake_dcp):
        built.append((op_name, None))

        def _kernel(_kv, q, *args):
            built.append((op_name, tuple(q.shape)))
            if q.ndim == 4:
                dcp_sz, m_tok, h_loc, d_head = q.shape
                out = q.transpose(0, 1).reshape(m_tok, dcp_sz * h_loc, d_head)
                return out, torch.zeros(m_tok, dcp_sz * h_loc)
            return torch.ones_like(q), torch.zeros(q.shape[:2])

        return _kernel

    ag_dims: list[tuple[int, tuple[int, ...]]] = []
    dcp_group = SimpleNamespace(
        world_size=2,
        rank_in_group=1,
        all_gather=lambda t, dim=1: (
            ag_dims.append((dim, tuple(t.shape))),
            torch.cat([t, t], dim=dim),
        )[1],
        reduce_scatter=lambda t, dim=1: t.chunk(2, dim=dim)[1],
    )
    monkeypatch.setattr(attention, "_get_dcp_group", lambda: dcp_group)
    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: dcp_group)
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", _build_op)

    layer = torch.nn.Module()
    layer._k_scale_float = 0.5
    layer._v_scale_float = 0.25
    layer.register_buffer("_k_scale", torch.tensor(0.5))
    impl = _impl()
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
        impl.initialize_kernel(layer)

    prebuild_names = [name for name, shape in built if shape is None]
    assert any("_q4d_" in name for name in prebuild_names)

    metadata = SimpleNamespace(
        seq_lens=torch.tensor([2, 3], dtype=torch.int32),
        block_tables=torch.zeros(2, 2, dtype=torch.int32),
        query_start_loc=torch.arange(3, dtype=torch.int32),
        request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
    )
    q = torch.arange(2 * 8 * 128, dtype=torch.bfloat16).reshape(2, 8, 128)
    k = torch.ones(2, 1, 128, dtype=torch.bfloat16)
    torch._dynamo.reset()
    compiled = torch.compile(impl._run_dcp_forward, backend="eager", fullgraph=True)
    out = compiled(layer, q, k, k, torch.empty(1, dtype=torch.bfloat16), metadata)
    assert out.shape == q.shape
    assert ag_dims[0] == (0, (1, 2, 8, 128))
    assert any(shape == (2, 2, 8, 128) for _, shape in built)

    # num_kv_heads > 1 stays on 3D dim=1 all-gather even with TPU_DCP_Q_AG_DIM0=1.
    ag_dims.clear()
    k_multi = torch.ones(2, 2, 128, dtype=torch.bfloat16)
    cp_attention.forward_with_dcp(
        layer=layer,
        query=q,
        key=k_multi,
        value=k_multi,
        kv_cache=torch.empty(1, dtype=torch.bfloat16),
        attn_metadata=metadata,
        sliding_window=None,
        sm_scale=128**-0.5,
        logits_soft_cap=None,
        kv_cache_quantized_dtype=None,
        dcp_world_size=2,
        dcp_rank=layer.dcp_rank,
    )
    assert ag_dims[0] == (1, (2, 8, 128))

    # prepare_inputs parity between 3D [T, dcp * H_loc, D] and 4D [dcp, T, H_loc, D].
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

    rng = np.random.default_rng(11)
    q_4d = jnp.asarray(
        rng.standard_normal((2, 4, 3, 128)).astype(np.float32), dtype=jnp.bfloat16
    )
    q_3d = q_4d.transpose(1, 0, 2, 3).reshape(4, 6, 128)
    k_j = jnp.asarray(
        rng.standard_normal((4, 1, 128)).astype(np.float32), dtype=jnp.bfloat16
    )
    v_j = jnp.asarray(
        rng.standard_normal((4, 1, 128)).astype(np.float32), dtype=jnp.bfloat16
    )
    abstract_mesh = AbstractMesh(
        (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
    )
    with use_abstract_mesh(abstract_mesh):
        for layout in (KVLayout.HEAD_ALONG_SUBLANE, KVLayout.SEQ_ALONG_LANE):
            q_hbm_3d, kv_3d = batched_rpa_wrapper.prepare_inputs(
                q_3d,
                k_j,
                v_j,
                jnp.bfloat16,
                jnp.bfloat16,
                kv_layout=layout,
                page_size=128,
            )
            q_hbm_4d, kv_4d = batched_rpa_wrapper.prepare_inputs(
                q_4d,
                k_j,
                v_j,
                jnp.bfloat16,
                jnp.bfloat16,
                kv_layout=layout,
                page_size=128,
            )
            np.testing.assert_array_equal(
                np.asarray(q_hbm_3d.view(jnp.uint16)),
                np.asarray(q_hbm_4d.view(jnp.uint16)),
            )
            np.testing.assert_array_equal(
                np.asarray(kv_3d.view(jnp.uint16)),
                np.asarray(kv_4d.view(jnp.uint16)),
            )


def test_dcp_gray_packed_a2a_routing_and_fallbacks(
    monkeypatch, cpu_vllm_config_context
):
    """initialize_kernel arms dcp_gray_packed_a2a_op only when all gates hold,
    and forward_with_dcp falls back to comm_group + dcp_gray_rank when T > 256
    or outside backbone."""
    from vllm.compilation import backends as vllm_compilation_backends

    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import shape_variants

    monkeypatch.setattr(attention, "_SHARED_DCP_RANK_BUFFERS", {})
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)

    dcp_group = SimpleNamespace(
        world_size=4,
        rank_in_group=2,
        all_gather=lambda t, dim=1: torch.cat([t] * 4, dim=dim),
    )
    gray_group = SimpleNamespace(
        world_size=4,
        rank_in_group=3,
        all_gather=lambda t, dim=1: torch.cat([t] * 4, dim=dim),
    )
    fake_op = object()
    monkeypatch.setattr(attention, "_get_dcp_group", lambda: dcp_group)
    monkeypatch.setattr(attention, "prebuild_gray_packed_a2a_op", lambda _g: fake_op)
    monkeypatch.setattr(attention, "prebuild_packed_a2a_op", lambda _g: None)
    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: dcp_group)
    monkeypatch.setattr(
        cp_attention,
        "_build_dcp_kernel_op",
        lambda _n, _f: (
            lambda _kv, q, *_a: (torch.ones_like(q), torch.zeros(q.shape[:2]))
        ),
    )
    monkeypatch.setattr(envs, "TPU_DCP_GRAY_PACKED_A2A", True)

    layer = torch.nn.Module()
    layer._k_scale_float = 0.5
    layer._v_scale_float = 0.25
    layer.register_buffer("_k_scale", torch.tensor(0.5))

    impl_off = _impl()
    impl_off.dcp_gray_group = gray_group
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
        impl_off.initialize_kernel(layer)
    assert impl_off.dcp_gray_packed_a2a_op is None

    impl_on = _impl()
    impl_on.dcp_gray_group = gray_group
    impl_on.dcp_comm_packed_a2a = True
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
        impl_on.initialize_kernel(layer)
    assert impl_on.dcp_gray_packed_a2a_op is fake_op

    routes: list[tuple[str, object, object]] = []
    monkeypatch.setattr(
        cp_attention,
        "cp_lse_gray_packed_a2a",
        lambda out, lse, grp, **kw: (
            routes.append(("gray_a2a", grp, kw.get("fallback_group"))),
            (out[:, :8], lse[:, :8]),
        )[1],
    )

    def _spy_ag_out_rs(out, lse, grp, **kw):
        routes.append(("ag_rs", grp, kw.get("rank_tensor")))
        return out[:, :8], lse[:, :8]

    monkeypatch.setattr(cp_attention, "cp_lse_ag_out_rs", _spy_ag_out_rs)
    monkeypatch.setattr(dcp_comm, "cp_lse_ag_out_rs", _spy_ag_out_rs)
    monkeypatch.setattr(vllm_compilation_backends, "model_tag", "backbone")
    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: True)

    metadata = SimpleNamespace(
        seq_lens=torch.tensor([2], dtype=torch.int32),
        block_tables=torch.zeros(1, 2, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        request_distribution=torch.tensor([1, 1, 1], dtype=torch.int32),
    )
    k_small = torch.ones(16, 1, 128)
    impl_on._run_dcp_forward(
        layer, torch.ones(16, 8, 128), k_small, k_small, torch.empty(1), metadata
    )
    assert routes[-1] == ("gray_a2a", dcp_group, gray_group)

    k_big = torch.ones(260, 1, 128)
    impl_on._run_dcp_forward(
        layer, torch.ones(260, 8, 128), k_big, k_big, torch.empty(1), metadata
    )
    assert routes[-1] == ("ag_rs", gray_group, layer.dcp_gray_rank)

    monkeypatch.setattr(vllm_compilation_backends, "model_tag", "drafter")
    impl_on._run_dcp_forward(
        layer, torch.ones(16, 8, 128), k_small, k_small, torch.empty(1), metadata
    )
    assert routes[-1] == ("ag_rs", gray_group, layer.dcp_gray_rank)


def test_fake_dcp_q4d_output_shape_and_fp8_u8_dtype():
    kv_cache = torch.empty((2, 4, 8), dtype=torch.bfloat16)
    for q_dtype in (torch.bfloat16, torch.uint8):
        query = torch.empty((2, 4, 2, 16), dtype=q_dtype)
        new_kv, out, lse = cp_attention._fake_dcp_q4d(kv_cache, query)
        assert new_kv.shape == kv_cache.shape
        assert out.shape == (4, 4, 16)
        assert lse.shape == (4, 4)
        assert out.dtype == torch.bfloat16
        assert lse.dtype == torch.bfloat16


@pytest.mark.parametrize("gqa_rs_bf16", [False, True])
def test_dcp_gqa_rs_bf16_switch_controls_reduce_scatter_dtype(monkeypatch, gqa_rs_bf16):
    seen = {}

    class _Group:
        world_size = 2
        rank_in_group = 0

        def all_gather(self, tensor, dim=0):
            return torch.cat([tensor, tensor], dim=dim)

        def reduce_scatter(self, tensor, dim=0):
            seen["rs_dtype"] = tensor.dtype
            return (2 * tensor).chunk(2, dim=dim)[0]

    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: _Group())
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)

    real_merge = dcp_comm.cp_lse_ag_out_rs
    real_weight = dcp_comm.weight_by_lse

    def _spy_merge(*args, **kwargs):
        seen["weight_in_out_dtype"] = kwargs.get("weight_in_out_dtype", False)
        seen["rs_dtype_arg"] = kwargs.get("rs_dtype")
        return real_merge(*args, **kwargs)

    def _spy_weight(*args, **kwargs):
        seen["weight_out_dtype"] = kwargs.get("out_dtype")
        return real_weight(*args, **kwargs)

    monkeypatch.setattr(cp_attention, "cp_lse_ag_out_rs", _spy_merge)
    monkeypatch.setattr(dcp_comm, "weight_by_lse", _spy_weight)

    def _cache_kernel(_kv, q_ag, *args):
        return torch.full_like(q_ag, 1.5), torch.zeros(
            q_ag.shape[:2], dtype=torch.bfloat16
        )

    def _new_kernel(_kv, q, *args):
        return torch.full_like(q, 2.5), torch.zeros(q.shape[:2], dtype=torch.bfloat16)

    monkeypatch.setattr(
        cp_attention, "build_dcp_kernels", lambda **_kw: (_cache_kernel, _new_kernel)
    )
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    meta = SimpleNamespace(
        seq_lens=torch.zeros(1, dtype=torch.int32),
        block_tables=torch.zeros(1, dtype=torch.int32),
        query_start_loc=torch.zeros(2, dtype=torch.int32),
        request_distribution=torch.zeros(3, dtype=torch.int32),
    )
    q = torch.ones(4, 8, 16, dtype=torch.bfloat16)
    k = torch.ones(4, 1, 16, dtype=torch.bfloat16)
    out = cp_attention.forward_with_dcp(
        layer=layer,
        query=q,
        key=k,
        value=k,
        kv_cache=torch.empty(1, dtype=torch.bfloat16),
        attn_metadata=meta,
        sliding_window=None,
        sm_scale=0.25,
        logits_soft_cap=None,
        kv_cache_quantized_dtype=None,
        dcp_world_size=2,
        dcp_rank=0,
        gqa_rs_bf16=gqa_rs_bf16,
    )
    expected_dtype = torch.bfloat16 if gqa_rs_bf16 else None
    assert seen["weight_in_out_dtype"] is gqa_rs_bf16
    assert seen["rs_dtype_arg"] == expected_dtype
    assert seen["weight_out_dtype"] == expected_dtype
    assert out.dtype == torch.bfloat16
    assert seen["rs_dtype"] == (torch.bfloat16 if gqa_rs_bf16 else torch.float32)
    torch.testing.assert_close(
        out, torch.full_like(q, 11.0 / 6.0), atol=1e-2, rtol=1e-2
    )


def test_dcp_gqa_rs_bf16_additional_config_validation_and_wiring(
    cpu_vllm_config_context, monkeypatch
):
    cfg = get_current_vllm_config()
    captured = {}

    def _fake_forward(**kwargs):
        captured["gqa_rs_bf16"] = kwargs["gqa_rs_bf16"]
        return torch.zeros_like(kwargs["query"])

    monkeypatch.setattr(attention, "_forward_with_dcp", _fake_forward)
    dummy = torch.zeros(2, 8, 16, dtype=torch.bfloat16)

    for extra, expected in [
        (None, False),
        ({}, False),
        ({DCP_GQA_RS_BF16_KEY: False}, False),
        ({DCP_GQA_RS_BF16_KEY: True}, True),
    ]:
        cfg.additional_config = extra
        impl = _impl()
        assert impl.dcp_gqa_rs_bf16 is expected
        captured.clear()
        impl._run_dcp_forward(
            SimpleNamespace(), dummy, dummy, dummy, dummy, SimpleNamespace()
        )
        assert captured["gqa_rs_bf16"] is expected

    cfg.additional_config = {DCP_GQA_RS_BF16_KEY: False}
    TpuPlatform.check_and_update_config(cfg)

    cfg.additional_config = {DCP_GQA_RS_BF16_KEY: "yes"}
    with pytest.raises(ValueError, match=DCP_GQA_RS_BF16_KEY):
        TpuPlatform.check_and_update_config(cfg)


def test_weight_by_lse_out_dtype_avoids_f32_output_cast_and_masks_nan():
    class _Group:
        def all_gather(self, tensor, dim=0):
            peer = torch.tensor(
                [[[1.0], [-float("inf")], [1.0], [1.0], [-float("inf")]]]
            )
            return torch.cat([tensor, peer], dim=dim)

    output = torch.tensor(
        [
            [[float("nan"), float("inf")]],  # lse=-inf -> weight=0
            [[2.0, -4.0]],  # peer=-inf -> weight=1
            [[1.0, 3.0]],  # equal finite -> weight=0.5
            [[9.0, -7.0]],  # lse=-1000 -> weight underflows to 0
            [[float("nan"), 5.0]],  # both lse=-inf -> weight=nan -> masked to 0
        ],
        dtype=torch.bfloat16,
    )
    lse = torch.tensor(
        [[-float("inf")], [2.0], [1.0], [-1000.0], [-float("inf")]],
        dtype=torch.float32,
    )

    w_bf16, merged_bf16 = dcp_comm.weight_by_lse(
        output, lse, _Group(), out_dtype=torch.bfloat16
    )
    w_f32, merged_f32 = dcp_comm.weight_by_lse(output, lse, _Group(), out_dtype=None)
    assert w_bf16.dtype == torch.bfloat16
    assert w_f32.dtype == torch.float32
    assert merged_bf16.dtype == torch.float32
    torch.testing.assert_close(merged_bf16, merged_f32)
    torch.testing.assert_close(
        w_bf16,
        torch.tensor(
            [
                [[0.0, 0.0]],
                [[2.0, -4.0]],
                [[0.5, 1.5]],
                [[0.0, 0.0]],
                [[0.0, 0.0]],
            ],
            dtype=torch.bfloat16,
        ),
    )

    # Also test out_dtype != output.dtype (e.g. f32 input narrowed to bf16).
    w_cast, merged_cast = dcp_comm.weight_by_lse(
        output.to(torch.float32), lse, _Group(), out_dtype=torch.bfloat16
    )
    assert w_cast.dtype == torch.bfloat16
    torch.testing.assert_close(w_cast, w_bf16)
    torch.testing.assert_close(merged_cast, merged_f32)

    # Verify fullgraph compile parity and zero 3D f32 casts in exported graph.
    compiled_fn = torch.compile(
        lambda o, lse_in: dcp_comm.weight_by_lse(
            o, lse_in, _Group(), out_dtype=torch.bfloat16
        ),
        backend="eager",
        fullgraph=True,
    )
    cw, cm = compiled_fn(output, lse)
    torch.testing.assert_close(cw, w_bf16)
    torch.testing.assert_close(cm, merged_bf16)

    def _is_3d_f32_cast(node: torch.fx.Node) -> bool:
        if node.op != "call_function":
            return False
        target = str(node.target)
        if "aten.to.dtype" not in target and "to_copy" not in target:
            return False
        dtype_arg = node.args[1] if len(node.args) > 1 else node.kwargs.get("dtype")
        return dtype_arg == torch.float32 and len(node.args[0].meta["val"].shape) == 3

    class _Mod(torch.nn.Module):
        def forward(self, o, lse_in):
            return dcp_comm.weight_by_lse(
                o, lse_in, _Group(), out_dtype=torch.bfloat16
            )[0]

    gm = torch.export.export(_Mod(), (output, lse)).graph_module
    f32_3d_casts = [n for n in gm.graph.nodes if _is_3d_f32_cast(n)]
    assert f32_3d_casts == [], f"Unexpected 3D f32 casts: {f32_3d_casts}"
    mul_dtypes = {
        n.meta["val"].dtype
        for n in gm.graph.nodes
        if n.op == "call_function" and "aten.mul" in str(n.target)
    }
    assert mul_dtypes == {torch.bfloat16}

    # Verify cp_lse_ag_out_rs preserves default f32 multiply for existing callers
    # (weight_in_out_dtype=False) while skipping the 3D f32 cast when enabled.
    class _PassThroughGroup:
        world_size = 2
        rank_in_group = 0

        def all_gather(self, tensor, dim=0):
            return torch.cat([tensor, tensor], dim=dim)

        def reduce_scatter(self, tensor, dim=0):
            return tensor.chunk(2, dim=dim)[0]

    def _export_merge(weight_in_out_dtype: bool):
        class _MergeMod(torch.nn.Module):
            def forward(self, o, lse_in):
                return dcp_comm.cp_lse_ag_out_rs(
                    o,
                    lse_in,
                    _PassThroughGroup(),
                    rs_dtype=torch.bfloat16,
                    weight_in_out_dtype=weight_in_out_dtype,
                )

        exported = torch.export.export(
            _MergeMod(), (output.repeat(1, 2, 1), lse.repeat(1, 2))
        ).graph_module
        casts = sum(1 for n in exported.graph.nodes if _is_3d_f32_cast(n))
        dtypes = {
            n.meta["val"].dtype
            for n in exported.graph.nodes
            if n.op == "call_function" and "aten.mul" in str(n.target)
        }
        return casts, dtypes

    casts_default, mul_default = _export_merge(False)
    casts_opt, mul_opt = _export_merge(True)
    assert casts_default > 0 and mul_default == {torch.float32}
    assert casts_opt == 0 and mul_opt == {torch.bfloat16}


def test_dcp_packed_a2a_and_gqa_rs_bf16_combined_decode_and_prefill(monkeypatch):
    """Combining tpu_dcp_comm_packed_a2a=True and tpu_dcp_gqa_rs_bf16=True must
    use packed A2A for T <= 512 decode and preserve bf16 weighting/reduce-scatter
    when T > 512 prefill falls back to cp_lse_ag_out_rs."""
    from vllm.compilation import backends as vllm_compilation_backends

    from vllm_torchtpu.compilation import shape_variants

    stub_calls: list[
        tuple[tuple[int, ...], torch.dtype, tuple[int, ...], torch.dtype]
    ] = []
    rs_dtypes: list[torch.dtype] = []
    ag_out_rs_calls: list[tuple[int, bool, torch.dtype | None]] = []
    weight_calls: list[tuple[int, torch.dtype | None]] = []

    @torch.library.custom_op(
        "test_dcp_comm::combined_packed_bf16_stub", mutates_args=()
    )
    def _packed_stub(
        out: torch.Tensor, lse_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        stub_calls.append(
            (tuple(out.shape), out.dtype, tuple(lse_t.shape), lse_t.dtype)
        )
        return torch.full_like(out[:, :4], 1.5), torch.zeros(
            (lse_t.shape[0], 4), dtype=torch.float32, device=lse_t.device
        )

    @_packed_stub.register_fake
    def _(out: torch.Tensor, lse_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty(
                (out.shape[0], 4, out.shape[2]), dtype=out.dtype, device=out.device
            ),
            torch.empty((lse_t.shape[0], 4), dtype=torch.float32, device=lse_t.device),
        )

    class _Group:
        world_size = 2
        rank_in_group = 0

        def all_gather(self, tensor, dim=0):
            return torch.cat([tensor, tensor], dim=dim)

        def reduce_scatter(self, tensor, dim=0):
            rs_dtypes.append(tensor.dtype)
            return (2 * tensor).chunk(2, dim=dim)[0]

    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: _Group())
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)

    real_packed = dcp_comm.cp_lse_packed_a2a
    real_ag_out_rs = dcp_comm.cp_lse_ag_out_rs
    real_weight = dcp_comm.weight_by_lse

    def _spy_ag_out_rs(output, lse, group, *args, **kwargs):
        ag_out_rs_calls.append(
            (
                output.shape[0],
                kwargs.get("weight_in_out_dtype", False),
                kwargs.get("rs_dtype"),
            )
        )
        return real_ag_out_rs(output, lse, group, *args, **kwargs)

    def _spy_weight(output, lse, group, *args, **kwargs):
        weight_calls.append((output.shape[0], kwargs.get("out_dtype")))
        return real_weight(output, lse, group, *args, **kwargs)

    monkeypatch.setattr(cp_attention, "cp_lse_packed_a2a", real_packed)
    monkeypatch.setattr(dcp_comm, "cp_lse_ag_out_rs", _spy_ag_out_rs)
    monkeypatch.setattr(dcp_comm, "weight_by_lse", _spy_weight)

    def _cache_kernel(_kv, q_ag, *args):
        return torch.full_like(q_ag, 1.5), torch.zeros(
            q_ag.shape[:2], dtype=torch.bfloat16
        )

    def _new_kernel(_kv, q, *args):
        return torch.full_like(q, 2.5), torch.zeros(q.shape[:2], dtype=torch.bfloat16)

    monkeypatch.setattr(
        cp_attention, "build_dcp_kernels", lambda **_kw: (_cache_kernel, _new_kernel)
    )
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    meta = SimpleNamespace(
        seq_lens=torch.zeros(1, dtype=torch.int32),
        block_tables=torch.zeros(1, dtype=torch.int32),
        query_start_loc=torch.zeros(2, dtype=torch.int32),
        request_distribution=torch.zeros(3, dtype=torch.int32),
    )

    monkeypatch.setattr(vllm_compilation_backends, "model_tag", "backbone")
    with shape_variants.warmup():
        # 1. Decode bucket (T=64 <= 512): uses packed A2A in bfloat16.
        q_dec = torch.ones(64, 4, 16, dtype=torch.bfloat16)
        k_dec = torch.ones(64, 1, 16, dtype=torch.bfloat16)
        out_dec = cp_attention.forward_with_dcp(
            layer=layer,
            query=q_dec,
            key=k_dec,
            value=k_dec,
            kv_cache=torch.empty(1, dtype=torch.bfloat16),
            attn_metadata=meta,
            sliding_window=None,
            sm_scale=0.25,
            logits_soft_cap=None,
            kv_cache_quantized_dtype=None,
            dcp_world_size=2,
            dcp_rank=0,
            gqa_rs_bf16=True,
            dcp_comm_packed_a2a=True,
            packed_a2a_op=_packed_stub,
        )
        assert stub_calls == [((64, 8, 16), torch.bfloat16, (64, 8), torch.bfloat16)]
        assert ag_out_rs_calls == []
        assert rs_dtypes == []
        assert out_dec.dtype == torch.bfloat16
        torch.testing.assert_close(out_dec, torch.full_like(q_dec, 2.0))

        # 2. Prefill bucket (T=1024 > 512): falls back to cp_lse_ag_out_rs
        #    while preserving rs_dtype=bfloat16 and weight_in_out_dtype=True.
        stub_calls.clear()
        q_pre = torch.ones(1024, 4, 16, dtype=torch.bfloat16)
        k_pre = torch.ones(1024, 1, 16, dtype=torch.bfloat16)
        out_pre = cp_attention.forward_with_dcp(
            layer=layer,
            query=q_pre,
            key=k_pre,
            value=k_pre,
            kv_cache=torch.empty(1, dtype=torch.bfloat16),
            attn_metadata=meta,
            sliding_window=None,
            sm_scale=0.25,
            logits_soft_cap=None,
            kv_cache_quantized_dtype=None,
            dcp_world_size=2,
            dcp_rank=0,
            gqa_rs_bf16=True,
            dcp_comm_packed_a2a=True,
            packed_a2a_op=_packed_stub,
        )
        assert stub_calls == []
        assert ag_out_rs_calls == [(1024, True, torch.bfloat16)]
        assert weight_calls == [(1024, torch.bfloat16)]
        assert rs_dtypes == [torch.bfloat16]
        assert out_pre.dtype == torch.bfloat16
        torch.testing.assert_close(
            out_pre, torch.full_like(q_pre, 11.0 / 6.0), atol=1e-2, rtol=1e-2
        )


def test_packed_a2a_fallback_forwards_rs_dtype_weight_flag_and_rank_tensor(monkeypatch):
    """cp_lse_packed_a2a fallback (T > max_tokens) and forward_with_dcp must
    forward rs_dtype, weight_in_out_dtype, and rank_tensor to cp_lse_ag_out_rs."""
    from vllm.compilation import backends as vllm_compilation_backends

    from vllm_torchtpu.compilation import shape_variants

    calls: list[dict[str, object]] = []

    def _spy_ag_out_rs(output, lse, group, **kwargs):
        calls.append({"tokens": output.shape[0], "group": group, **kwargs})
        heads = output.shape[1] // int(group.world_size)
        return output[:, :heads], lse[:, :heads].to(torch.float32)

    monkeypatch.setattr(dcp_comm, "cp_lse_ag_out_rs", _spy_ag_out_rs)
    monkeypatch.setattr(cp_attention, "cp_lse_ag_out_rs", _spy_ag_out_rs)
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)

    group = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        all_gather=lambda t, dim=1: torch.cat([t, t], dim=dim),
    )
    rank_tensor = torch.tensor([1], dtype=torch.int32)
    out = torch.ones(1024, 8, 16, dtype=torch.bfloat16)
    lse = torch.zeros(1024, 8, dtype=torch.bfloat16)

    with shape_variants.warmup():
        dcp_comm.cp_lse_packed_a2a(
            out,
            lse,
            group,
            prebuilt_op=object(),
            max_tokens=512,
            rs_dtype=torch.bfloat16,
            weight_in_out_dtype=True,
            rank_tensor=rank_tensor,
        )
    assert len(calls) == 1
    assert calls[0]["tokens"] == 1024
    assert calls[0]["group"] is group
    assert calls[0]["return_lse"] is True
    assert calls[0]["rs_dtype"] == torch.bfloat16
    assert calls[0]["weight_in_out_dtype"] is True
    assert calls[0]["rank_tensor"] is rank_tensor

    calls.clear()
    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: group)
    monkeypatch.setattr(
        cp_attention,
        "build_dcp_kernels",
        lambda **_kw: (
            lambda _kv, q_ag, *_a: (
                torch.ones_like(q_ag),
                torch.zeros(q_ag.shape[:2], dtype=torch.bfloat16),
            ),
            lambda _kv, q, *_a: (
                torch.ones_like(q),
                torch.zeros(q.shape[:2], dtype=torch.bfloat16),
            ),
        ),
    )
    monkeypatch.setattr(vllm_compilation_backends, "model_tag", "backbone")
    meta = SimpleNamespace(
        seq_lens=torch.zeros(1, dtype=torch.int32),
        block_tables=torch.zeros(1, dtype=torch.int32),
        query_start_loc=torch.zeros(2, dtype=torch.int32),
        request_distribution=torch.zeros(3, dtype=torch.int32),
    )
    q = torch.ones(1024, 4, 16, dtype=torch.bfloat16)
    k = torch.ones(1024, 1, 16, dtype=torch.bfloat16)
    with shape_variants.warmup():
        cp_attention.forward_with_dcp(
            layer=SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0),
            query=q,
            key=k,
            value=k,
            kv_cache=torch.empty(1, dtype=torch.bfloat16),
            attn_metadata=meta,
            sliding_window=None,
            sm_scale=0.25,
            logits_soft_cap=None,
            kv_cache_quantized_dtype=None,
            dcp_world_size=2,
            dcp_rank=rank_tensor,
            gqa_rs_bf16=True,
            dcp_comm_packed_a2a=True,
            packed_a2a_op=object(),
        )
    assert len(calls) == 1
    assert calls[0]["tokens"] == 1024
    assert calls[0]["group"] is group
    assert calls[0]["return_lse"] is True
    assert calls[0]["rs_dtype"] == torch.bfloat16
    assert calls[0]["weight_in_out_dtype"] is True
    assert calls[0]["rank_tensor"] is rank_tensor


@pytest.mark.parametrize("gqa_rs_bf16", [False, True])
def test_forward_with_dcp_threads_bf16_and_rank_tensor_all_three_merge_paths(
    monkeypatch, gqa_rs_bf16
):
    """forward_with_dcp passes rs_dtype, weight_in_out_dtype, and rank_tensor
    to cp_lse_gray_packed_a2a, cp_lse_packed_a2a, and cp_lse_ag_out_rs."""
    from vllm.compilation import backends as vllm_compilation_backends

    from vllm_torchtpu.compilation import shape_variants

    seen: list[tuple[str, dict[str, object]]] = []

    def _make_spy(name: str):
        def _spy(output, lse, group, **kwargs):
            seen.append((name, {"group": group, **kwargs}))
            heads = output.shape[1] // int(group.world_size)
            return output[:, :heads], lse[:, :heads].to(torch.float32)

        return _spy

    monkeypatch.setattr(
        cp_attention, "cp_lse_gray_packed_a2a", _make_spy("gray_packed")
    )
    monkeypatch.setattr(cp_attention, "cp_lse_packed_a2a", _make_spy("packed"))
    monkeypatch.setattr(cp_attention, "cp_lse_ag_out_rs", _make_spy("ag_out_rs"))
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)

    dcp_group = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        all_gather=lambda t, dim=1: torch.cat([t, t], dim=dim),
    )
    gray_group = SimpleNamespace(
        world_size=2,
        rank_in_group=1,
        all_gather=lambda t, dim=1: torch.cat([t, t], dim=dim),
    )
    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: dcp_group)
    monkeypatch.setattr(
        cp_attention,
        "build_dcp_kernels",
        lambda **_kw: (
            lambda _kv, q_ag, *_a: (
                torch.ones_like(q_ag),
                torch.zeros(q_ag.shape[:2], dtype=torch.bfloat16),
            ),
            lambda _kv, q, *_a: (
                torch.ones_like(q),
                torch.zeros(q.shape[:2], dtype=torch.bfloat16),
            ),
        ),
    )
    monkeypatch.setattr(vllm_compilation_backends, "model_tag", "backbone")

    dcp_rank_t = torch.tensor([0], dtype=torch.int32)
    gray_rank_t = torch.tensor([1], dtype=torch.int32)
    meta = SimpleNamespace(
        seq_lens=torch.zeros(1, dtype=torch.int32),
        block_tables=torch.zeros(1, dtype=torch.int32),
        query_start_loc=torch.zeros(2, dtype=torch.int32),
        request_distribution=torch.zeros(3, dtype=torch.int32),
    )
    q = torch.ones(16, 4, 16, dtype=torch.bfloat16)
    k = torch.ones(16, 1, 16, dtype=torch.bfloat16)
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    expected_rs = torch.bfloat16 if gqa_rs_bf16 else None

    cases = [
        ("gray_packed", gray_group, gray_rank_t, object(), True, object()),
        ("packed", None, dcp_rank_t, None, True, object()),
        ("ag_out_rs", None, dcp_rank_t, None, False, None),
    ]
    with shape_variants.warmup():
        for expected_name, grp, exp_rank, gray_op, packed_flag, packed_op in cases:
            seen.clear()
            cp_attention.forward_with_dcp(
                layer=layer,
                query=q,
                key=k,
                value=k,
                kv_cache=torch.empty(1, dtype=torch.bfloat16),
                attn_metadata=meta,
                sliding_window=None,
                sm_scale=0.25,
                logits_soft_cap=None,
                kv_cache_quantized_dtype=None,
                dcp_world_size=2,
                dcp_rank=dcp_rank_t,
                gray_group=grp,
                dcp_gray_rank=gray_rank_t if grp is not None else None,
                gray_packed_a2a_op=gray_op,
                gqa_rs_bf16=gqa_rs_bf16,
                dcp_comm_packed_a2a=packed_flag,
                packed_a2a_op=packed_op,
            )
            assert len(seen) == 1
            name, kw = seen[0]
            assert name == expected_name
            assert kw["rs_dtype"] == expected_rs
            assert kw["weight_in_out_dtype"] is gqa_rs_bf16
            assert kw["rank_tensor"] is exp_rank
