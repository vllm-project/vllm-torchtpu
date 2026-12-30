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
from unittest.mock import patch

import jax
import jax.numpy as jnp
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


def _impl(
    cls=attention.PallasBatchedRPAAttentionBackendImpl,
    head_size=256,
    kv_cache_dtype="fp8",
):
    return cls(
        num_heads=8,
        head_size=head_size,
        scale=head_size**-0.5,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype=kv_cache_dtype,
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

    def build_op(_name, fn, **_kwargs):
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
    monkeypatch.setattr(
        cp_attention, "_build_dcp_kernel_op", lambda name, fn, **_kw: fn
    )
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
    seen: list[tuple[AttentionScope, object, object]] = []

    def spy_rpa(**kwargs):
        seen.append(
            (kwargs["attention_scope"], kwargs["compact_lse"], kwargs["out_dtype"])
        )
        return kwargs["queries"], kwargs["kv_cache"], jnp.zeros((1, 1))

    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(
        cp_attention, "_build_dcp_kernel_op", lambda _name, fn, fake_fn=None: fn
    )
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
        (AttentionScope.CACHE_ONLY, False, jnp.bfloat16),
        (AttentionScope.NEW_TOKENS_ONLY, False, jnp.bfloat16),
        (AttentionScope.CACHE_ONLY, "auto", jnp.bfloat16),
        (AttentionScope.NEW_TOKENS_ONLY, "auto", jnp.bfloat16),
    ]


def test_pallas_rpa_kernel_dcp_q_is_fp8_u8_preserves_bytes(monkeypatch):
    seen: list[tuple[object, jax.Array, object, object]] = []

    def spy_rpa(**kwargs):
        seen.append(
            (
                kwargs["compact_lse"],
                kwargs["queries"],
                kwargs["out_dtype"],
                kwargs.get("q_compute_dtype"),
            )
        )
        return kwargs["queries"], kwargs["kv_cache"], jnp.zeros((1, 1))

    monkeypatch.setattr(
        cp_attention._batched_rpa_wrapper, "ragged_paged_attention", spy_rpa
    )
    kv = jnp.zeros((1, 1, 128), dtype=jnp.bfloat16)
    cache = jnp.zeros((1, 16, 1, 2, 128), dtype=jnp.bfloat16)
    i32 = jnp.zeros((1,), dtype=jnp.int32)
    vals = jnp.array([0.0, -0.0, 2.0**-9, 1.0, -3.5, 448.0], dtype=jnp.float8_e4m3fn)
    q_fp8_ref = jnp.broadcast_to(jnp.tile(vals[:4], 32).reshape(1, 1, 128), (1, 2, 128))
    q_u8 = q_fp8_ref.view(jnp.uint8)
    cp_attention._pallas_rpa_kernel_dcp(
        cache.astype(jnp.float8_e4m3fn),
        q_u8,
        kv.astype(jnp.float8_e4m3fn),
        kv.astype(jnp.float8_e4m3fn),
        i32,
        i32,
        jnp.array([0, 1], dtype=jnp.int32),
        jnp.array([1, 1, 1], dtype=jnp.int32),
        None,
        None,
        None,
        sliding_window=None,
        cp_group_size=2,
        cp_rank_val=0,
        attention_scope=AttentionScope.CACHE_ONLY,
        q_is_fp8_u8=True,
        compact_lse="auto",
    )
    assert len(seen) == 1
    compact_arg, got_q, got_out_dtype, got_q_compute_dtype = seen[0]
    assert compact_arg == "auto"
    assert got_q.dtype == jnp.uint8
    assert got_q_compute_dtype == jnp.float8_e4m3fn
    np.testing.assert_array_equal(np.asarray(got_q), np.asarray(q_u8))
    assert got_out_dtype == jnp.bfloat16


def test_initialize_kernel_prebuilds_direct_fp8_q_for_fullgraph_compile(
    monkeypatch, cpu_vllm_config_context
):
    built = []
    calls = []

    def build_op(_name, fn, fake_fn=None):
        built.append((_name, fn, fake_fn))

        def kernel(_cache, query, *args):
            scope = fn.keywords["attention_scope"]
            calls.append((scope, fn.keywords.get("q_is_fp8_u8"), query.dtype))
            out_dtype = torch.bfloat16 if query.dtype == torch.uint8 else query.dtype
            return (
                torch.ones(query.shape, dtype=out_dtype),
                torch.zeros(query.shape[:2], dtype=out_dtype),
            )

        return kernel

    group = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        all_gather=lambda tensor, dim: torch.cat([tensor, tensor], dim=dim),
        reduce_scatter=lambda tensor, dim: tensor.chunk(2, dim)[0],
    )
    monkeypatch.setattr(attention, "_get_dcp_group", lambda: group)
    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: group)
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", build_op)
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(envs, "TPU_DCP_Q_AG_FP8", True)
    monkeypatch.setattr(envs, "TPU_DCP_Q_AG_FP8_DIRECT", False)
    monkeypatch.setattr(envs, "TPU_BATCHED_RPA_FP8_MODE", "all")

    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=0.25)
    get_current_vllm_config().cache_config.kv_cache_layout = "LBNHC"
    impl_off = _impl()
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
        impl_off.initialize_kernel(layer)
    assert len(built) == 2
    assert all(not fn.keywords.get("q_is_fp8_u8") for _, fn, _ in built)

    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    built.clear()
    monkeypatch.setattr(envs, "TPU_DCP_Q_AG_FP8_DIRECT", True)
    impl_on = _impl()
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
        impl_on.initialize_kernel(layer)
    assert len(built) == 3  # BF16 cache fallback + direct FP8 cache + shared new.
    fp8_ops = [b for b in built if b[1].keywords.get("q_is_fp8_u8") is True]
    assert len(fp8_ops) == 1
    assert "_fp8q_" in fp8_ops[0][0]
    assert fp8_ops[0][2] is cp_attention._fake_dcp_fp8q

    metadata = SimpleNamespace(
        seq_lens=torch.tensor([2, 3, 4], dtype=torch.int32),
        block_tables=torch.zeros(3, 2, dtype=torch.int32),
        query_start_loc=torch.arange(4, dtype=torch.int32),
        request_distribution=torch.tensor([3, 3, 3], dtype=torch.int32),
    )
    query = torch.ones(3, 8, 256, dtype=torch.bfloat16)
    key = torch.ones(3, 1, 256, dtype=torch.bfloat16)
    kv_cache = torch.empty(1, dtype=torch.float8_e4m3fn)
    compiled_fwd = torch.compile(
        impl_on._run_dcp_forward, backend="eager", fullgraph=True
    )
    out = compiled_fwd(layer, query, key, key, kv_cache, metadata)
    assert out.dtype == torch.bfloat16
    assert len(built) == 3  # Must hit registry with zero new jax_op builds.
    assert calls == [
        (AttentionScope.CACHE_ONLY, True, torch.uint8),
        (AttentionScope.NEW_TOKENS_ONLY, None, torch.bfloat16),
    ]


def test_initialize_kernel_rejects_direct_fp8_without_q_ag_fp8(
    monkeypatch, cpu_vllm_config_context
):
    group = SimpleNamespace(world_size=2, rank_in_group=0)
    monkeypatch.setattr(attention, "_get_dcp_group", lambda: group)
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", lambda name, fn, **kw: fn)
    monkeypatch.setattr(envs, "TPU_DCP_Q_AG_FP8", False)
    monkeypatch.setattr(envs, "TPU_DCP_Q_AG_FP8_DIRECT", True)

    get_current_vllm_config().cache_config.kv_cache_layout = "LBNHC"
    impl = _impl()
    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=0.25)
    with (
        set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()),
        pytest.raises(ValueError, match="TPU_DCP_Q_AG_FP8_DIRECT=1 requires"),
    ):
        impl.initialize_kernel(layer)


def test_initialize_kernel_warns_when_q_ag_fp8_self_disables(
    monkeypatch, cpu_vllm_config_context
):
    built = []
    group = SimpleNamespace(world_size=2, rank_in_group=0)
    monkeypatch.setattr(attention, "_get_dcp_group", lambda: group)
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(
        cp_attention,
        "_build_dcp_kernel_op",
        lambda name, fn, **kw: built.append(fn) or fn,
    )
    monkeypatch.setattr(envs, "TPU_DCP_Q_AG_FP8", True)
    monkeypatch.setattr(envs, "TPU_DCP_Q_AG_FP8_DIRECT", True)
    monkeypatch.setattr(envs, "TPU_BATCHED_RPA_FP8_MODE", "all")

    get_current_vllm_config().cache_config.kv_cache_layout = "LBNHC"
    impl = _impl(kv_cache_dtype="auto")
    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=0.25)
    with (
        set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()),
        patch.object(cp_attention.logger, "warning_once") as warn_once,
    ):
        impl.initialize_kernel(layer)
    warn_once.assert_called_once()
    assert len(built) == 2
    assert all(not fn.keywords.get("q_is_fp8_u8") for fn in built)


def test_dcp_new_decode_block_env_and_registry_isolation(monkeypatch):
    import inspect

    from torch_tpu._internal.pallas import pallas as pallas_internal

    assert envs.TPU_BATCHED_RPA_DCP_NEW_DECODE_BLOCK is None
    monkeypatch.setenv("TPU_BATCHED_RPA_DCP_NEW_DECODE_BLOCK", "512,8")
    assert envs.TPU_BATCHED_RPA_DCP_NEW_DECODE_BLOCK == (512, 8, None)
    monkeypatch.setenv("TPU_BATCHED_RPA_DCP_NEW_DECODE_BLOCK", "256,8,3")
    assert envs.TPU_BATCHED_RPA_DCP_NEW_DECODE_BLOCK == (256, 8, 3)
    monkeypatch.setenv("TPU_BATCHED_RPA_DCP_NEW_DECODE_BLOCK", "0,8")
    with pytest.raises(ValueError, match="TPU_BATCHED_RPA_DCP_NEW_DECODE_BLOCK"):
        _ = envs.TPU_BATCHED_RPA_DCP_NEW_DECODE_BLOCK

    monkeypatch.setenv("TPU_BATCHED_RPA_DCP_NEW_DECODE_BLOCK", "512,8")
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(
        cp_attention, "_build_dcp_kernel_op", lambda _name, fn, **_kw: fn
    )
    cache_fn, new_fn = cp_attention.build_dcp_kernels(
        sliding_window=None,
        sm_scale=0.0625,
        logits_soft_cap=None,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        cp_group_size=2,
        cp_rank=0,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        decode_query_size=8,
        cache_run_ratio=3,
    )
    for fn in (cache_fn, new_fn):
        pallas_internal._verify_signature(
            inspect.signature(inspect.unwrap(fn), eval_str=True),
            pallas_internal._get_bound_names(fn),
        )
    # CACHE_ONLY untouched (keeps cache_run_ratio=3); NEW_TOKENS_ONLY gets (512, 8).
    assert cache_fn.keywords["cache_run_ratio"] == 3
    assert cache_fn.keywords.get("decode_block_bkv") is None
    assert new_fn.keywords["decode_block_bkv"] == 512
    assert new_fn.keywords["decode_block_batch"] == 8

    # Changing the NEW override must miss the registry and not reuse the old op.
    monkeypatch.setenv("TPU_BATCHED_RPA_DCP_NEW_DECODE_BLOCK", "256,8")
    cache_fn2, new_fn2 = cp_attention.build_dcp_kernels(
        sliding_window=None,
        sm_scale=0.0625,
        logits_soft_cap=None,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        cp_group_size=2,
        cp_rank=0,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        decode_query_size=8,
        cache_run_ratio=3,
    )
    assert cache_fn2 is cache_fn
    assert new_fn2 is not new_fn
    assert new_fn2.keywords["decode_block_bkv"] == 256
    assert new_fn2.keywords["decode_block_batch"] == 8


@pytest.mark.parametrize("use_dcp_new_decode_window", [False, True])
def test_dcp_and_batched_jax_op_signatures_valid(
    monkeypatch, use_dcp_new_decode_window
):
    import functools
    import inspect

    from torch_tpu._internal.pallas import pallas as pallas_internal

    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(
        cp_attention, "_build_dcp_kernel_op", lambda _name, fn, **_kw: fn
    )
    cache_fn, new_fn = cp_attention.build_dcp_kernels(
        sliding_window=None,
        sm_scale=0.0625,
        logits_soft_cap=None,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        cp_group_size=2,
        cp_rank=0,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        decode_query_size=4,
        use_dcp_new_decode_window=use_dcp_new_decode_window,
    )
    for fn in (cache_fn, new_fn):
        pallas_internal._verify_signature(
            inspect.signature(inspect.unwrap(fn), eval_str=True),
            pallas_internal._get_bound_names(fn),
        )
    raw_sig = inspect.signature(cp_attention._pallas_rpa_kernel_dcp, eval_str=True)
    assert "use_dcp_new_decode_window" in raw_sig.parameters
    assert not cache_fn.keywords.get("use_dcp_new_decode_window", False)
    assert new_fn.keywords["use_dcp_new_decode_window"] is use_dcp_new_decode_window

    batched_fn = functools.partial(
        attention._pallas_rpa_kernel_batched,
        mesh=None,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        sliding_window=None,
        skip_kv_update=False,
        decode_query_size=4,
    )
    pallas_internal._verify_signature(
        inspect.signature(inspect.unwrap(batched_fn), eval_str=True),
        pallas_internal._get_bound_names(batched_fn),
    )


def test_dcp_new_decode_window_flag_and_registry_isolation(
    monkeypatch, cpu_vllm_config_context
):
    from vllm_torchtpu.additional_config_flags import (
        BATCHED_RPA_DCP_NEW_DECODE_WINDOW_KEY,
    )

    cfg = get_current_vllm_config()
    cfg.cache_config.kv_cache_layout = "LBHNC"
    group = SimpleNamespace(world_size=2, rank_in_group=0)
    monkeypatch.setattr(attention, "_get_dcp_group", lambda: group)
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(
        cp_attention, "_build_dcp_kernel_op", lambda _name, fn, **_kw: fn
    )

    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=0.25)

    # Default OFF: no-op (use_dcp_new_decode_window=False).
    impl_off = _impl()
    assert impl_off.use_dcp_new_decode_window is False
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
        impl_off.initialize_kernel(layer)
    assert not impl_off.rpa_dcp_cache_kernel.keywords.get(
        "use_dcp_new_decode_window", False
    )
    assert impl_off.rpa_dcp_new_kernel.keywords["use_dcp_new_decode_window"] is False

    # Opt-in ON: CACHE_ONLY stays untouched and reuses cached kernel;
    # NEW_TOKENS_ONLY gets use_dcp_new_decode_window=True in a distinct slot.
    cfg.additional_config = {BATCHED_RPA_DCP_NEW_DECODE_WINDOW_KEY: True}
    impl_on = _impl()
    assert impl_on.use_dcp_new_decode_window is True
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
        impl_on.initialize_kernel(layer)
    assert impl_on.rpa_dcp_cache_kernel is impl_off.rpa_dcp_cache_kernel
    assert impl_on.rpa_dcp_new_kernel is not impl_off.rpa_dcp_new_kernel
    assert not impl_on.rpa_dcp_cache_kernel.keywords.get(
        "use_dcp_new_decode_window", False
    )
    assert impl_on.rpa_dcp_new_kernel.keywords["use_dcp_new_decode_window"] is True

    # Non-bool value raises loudly.
    for bad in ("true", 1, None):
        cfg.additional_config = {BATCHED_RPA_DCP_NEW_DECODE_WINDOW_KEY: bad}
        with pytest.raises(ValueError, match=BATCHED_RPA_DCP_NEW_DECODE_WINDOW_KEY):
            _impl()


def test_fake_dcp_fp8q_supports_3d_and_4d_queries():
    kv_cache = torch.empty((2, 4, 8), dtype=torch.bfloat16)
    for query in (
        torch.empty((4, 4, 16), dtype=torch.uint8),
        torch.empty((2, 4, 2, 16), dtype=torch.uint8),
    ):
        new_kv, out, lse = cp_attention._fake_dcp_fp8q(kv_cache, query)
        assert new_kv.shape == kv_cache.shape
        assert out.shape == (4, 4, 16)
        assert lse.shape == (4, 4)
        assert out.dtype == torch.bfloat16
        assert lse.dtype == torch.bfloat16


def test_initialize_kernel_prebuilds_combined_direct_fp8_q_and_q4d(
    monkeypatch, cpu_vllm_config_context
):
    import inspect

    built: list[tuple[str, bool, bool]] = []
    build_calls: list[tuple[bool, bool]] = []
    real_build = attention._build_dcp_kernels
    has_native_q4d = "q_is_dcp_4d" in inspect.signature(real_build).parameters

    def _build_op(name, fn, fake_fn=None):
        built.append((name, bool(fn.keywords.get("q_is_fp8_u8")), "_q4d_" in name))

        def kernel(_cache, query, *args):
            if query.ndim == 4:
                dcp_sz, m_tok, h_loc, d_head = query.shape
                return (
                    torch.ones((m_tok, dcp_sz * h_loc, d_head), dtype=torch.bfloat16),
                    torch.zeros((m_tok, dcp_sz * h_loc), dtype=torch.bfloat16),
                )
            out_dtype = torch.bfloat16 if query.dtype == torch.uint8 else query.dtype
            return (
                torch.ones(query.shape, dtype=out_dtype),
                torch.zeros(query.shape[:2], dtype=out_dtype),
            )

        return kernel

    def _recording_build(
        *args, direct_fp8_q: bool = False, q_is_dcp_4d: bool = False, **kwargs
    ):
        build_calls.append((bool(direct_fp8_q), bool(q_is_dcp_4d)))
        if has_native_q4d:
            return real_build(
                *args,
                direct_fp8_q=direct_fp8_q,
                q_is_dcp_4d=q_is_dcp_4d,
                **kwargs,
            )
        return real_build(*args, direct_fp8_q=direct_fp8_q, **kwargs)

    if not has_native_q4d:
        monkeypatch.setattr(
            _recording_build,
            "__signature__",
            inspect.signature(lambda *a, q_is_dcp_4d=False, **kw: None),
            raising=False,
        )

    group = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        all_gather=lambda tensor, dim: torch.cat([tensor, tensor], dim=dim),
        reduce_scatter=lambda tensor, dim: tensor.chunk(2, dim)[0],
    )
    monkeypatch.setattr(attention, "_get_dcp_group", lambda: group)
    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: group)
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", _build_op)
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(attention, "_build_dcp_kernels", _recording_build)
    monkeypatch.setattr(envs, "TPU_DCP_Q_AG_FP8", True)
    monkeypatch.setattr(envs, "TPU_DCP_Q_AG_FP8_DIRECT", True)
    monkeypatch.setattr(envs, "TPU_BATCHED_RPA_FP8_MODE", "all")
    monkeypatch.setattr(envs, "TPU_DCP_Q_AG_DIM0", True, raising=False)

    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=0.25)
    get_current_vllm_config().cache_config.kv_cache_layout = "LBNHC"

    impl = _impl()
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
        impl.initialize_kernel(layer)
    assert (False, False) in build_calls
    assert (True, False) in build_calls
    assert (True, True) in build_calls

    if has_native_q4d:
        assert any(
            k[0] == "dcp_cache" and k[-2:] == (True, True)
            for k in cp_attention._DCP_KERNEL_REGISTRY
        )
        built_count = len(built)
        metadata = SimpleNamespace(
            seq_lens=torch.tensor([2, 3, 4], dtype=torch.int32),
            block_tables=torch.zeros(3, 2, dtype=torch.int32),
            query_start_loc=torch.arange(4, dtype=torch.int32),
            request_distribution=torch.tensor([3, 3, 3], dtype=torch.int32),
        )
        query = torch.ones(3, 8, 256, dtype=torch.bfloat16)
        key = torch.ones(3, 1, 256, dtype=torch.bfloat16)
        kv_cache = torch.empty(1, dtype=torch.float8_e4m3fn)
        compiled_fwd = torch.compile(
            impl._run_dcp_forward, backend="eager", fullgraph=True
        )
        out = compiled_fwd(layer, query, key, key, kv_cache, metadata)
        assert out.dtype == torch.bfloat16
        assert len(built) == built_count

    # num_kv_heads > 1 must not prebuild the combined 4D op.
    build_calls.clear()
    impl_multi_kv = attention.PallasBatchedRPAAttentionBackendImpl(
        num_heads=8,
        head_size=256,
        scale=256**-0.5,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8",
    )
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
        impl_multi_kv.initialize_kernel(layer)
    assert (True, True) not in build_calls

    # TPU_DCP_Q_AG_DIM0=False must not prebuild the combined 4D op.
    build_calls.clear()
    monkeypatch.setattr(envs, "TPU_DCP_Q_AG_DIM0", False, raising=False)
    impl_no_q4d = _impl()
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
        impl_no_q4d.initialize_kernel(layer)
    assert (True, True) not in build_calls
