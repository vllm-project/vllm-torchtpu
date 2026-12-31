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
"""CPU tests for Qwen4Exp's opt-in tokamax QSA core (CoreAttn.TOKAMAX_QSA)."""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import numpy as np
import pytest
import torch
import vllm.model_executor.layers.linear as vllm_linear
import vllm.model_executor.layers.rotary_embedding as vllm_rope
import vllm.model_executor.parameter as vllm_parameter
from tokamax._src.ops.experimental.qsa.index_cache import update as tk_update
from tokamax.experimental.torch_tpu import ops as tokamax_ops
from transformers import Qwen4ExpTextConfig
from vllm.config import CacheConfig, DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbeddingBase
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.models.qwen4_exp.adapter import qsa as qsa_adapter
from vllm_torchtpu.models.qwen4_exp.layers.attention import Qwen4ExpAttention
from vllm_torchtpu.models.qwen4_exp.layers.attention import attention as attn_mod
from vllm_torchtpu.models.qwen4_exp.layers.attention import qsa as qsa_mod
from vllm_torchtpu.models.qwen4_exp.layers.attention.plan import (
    AttentionDesc,
    AttentionPlan,
    CoreAttn,
)
from vllm_torchtpu.runner.kv_cache_qsa import (
    NO_RING_SLOT,
    QsaSideCacheOwner,
    QsaSideCaches,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from vllm.config import ModelConfig

RATIO = 4
_FP8 = torch.float8_e4m3fn
_K_SCALE, _V_SCALE = 0.25, 0.5


class _FakeTokamaxOp:
    """Records calls; returns (0.5, pool = 1, index_pool = 2, raw_ring = 3)."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
        self.loads = 0

    def load(self) -> _FakeTokamaxOp:
        self.loads += 1
        return self

    def __call__(
        self, *args: object, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self.calls.append((args, kwargs))
        q, main_pool, index_pool, raw_ring = (
            cast("torch.Tensor", args[i]) for i in (0, 5, 6, 7)
        )
        return (
            torch.full_like(q, 0.5),
            _filled(main_pool, 1.0),
            _filled(index_pool, 2.0),
            _filled(raw_ring, 3.0),
        )


def _filled(like: torch.Tensor, value: float) -> torch.Tensor:
    # CPU fp8 lacks arithmetic kernels; build in fp32 and cast.
    return torch.full(like.shape, value, dtype=torch.float32).to(like.dtype)


def _install_op(monkeypatch: pytest.MonkeyPatch, op: _FakeTokamaxOp) -> None:
    monkeypatch.setattr(qsa_adapter, "load_tokamax_qsa_op", op.load)
    monkeypatch.setattr(qsa_mod, "load_tokamax_qsa_op", op.load)


def _assert_int32(arg: object, expected: list[int] | list[list[int]]) -> None:
    assert isinstance(arg, torch.Tensor)
    assert arg.dtype == torch.int32
    assert arg.tolist() == expected


# -- adapter/qsa.py: tokamax bridge -----------------------------------------


def _pools(
    main_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lanes = 128 if main_dtype == _FP8 else 256
    pack = 4 // torch.empty((), dtype=main_dtype).element_size()
    main_pool = torch.zeros((3, 16, 1, pack, lanes), dtype=torch.float32).to(main_dtype)
    index_pool = torch.zeros((3, 16 // RATIO // 2, 2, 128), dtype=torch.bfloat16)
    raw_ring = torch.zeros((3, 2 * RATIO, 128), dtype=torch.bfloat16)
    return main_pool, index_pool, raw_ring


def _bridge(
    pools: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    index_norm_weight: torch.Tensor,
    index_block_tables: torch.Tensor | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
) -> torch.Tensor:
    main_pool, index_pool, raw_ring = pools
    return qsa_adapter.tokamax_qsa_attention(
        q=torch.zeros((3, 2, 256), dtype=torch.bfloat16),
        k=torch.zeros((3, 1, 256), dtype=torch.bfloat16),
        v=torch.zeros((3, 1, 256), dtype=torch.bfloat16),
        index_q=torch.zeros((3, 4, 128), dtype=torch.bfloat16),
        index_k=torch.zeros((3, 128), dtype=torch.bfloat16),
        main_pool=main_pool,
        index_pool=index_pool,
        raw_ring=raw_ring,
        seq_lens=torch.tensor([5, 0], dtype=torch.int64),
        query_start_loc=torch.tensor([0, 3, 3], dtype=torch.int64),
        block_tables=torch.tensor([1, 2, 0, 0], dtype=torch.int64),
        distribution=torch.tensor([0, 0, 1], dtype=torch.int64),
        index_norm_weight=index_norm_weight,
        index_block_tables=index_block_tables,
        raw_ring_indices=torch.tensor([2, -1], dtype=torch.int64),
        compress_ratio=RATIO,
        topk_blocks=4,
        rope_dim=64,
        rope_theta=1e7,
        scale=256**-0.5,
        norm_eps=1e-6,
        prefill_group_size=16,
        k_scale=k_scale,
        v_scale=v_scale,
    )


def test_bridge_forwards_args_casts_int32_and_writes_back_pools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    op = _FakeTokamaxOp()
    monkeypatch.setattr(qsa_adapter, "load_tokamax_qsa_op", op.load)
    pools = _pools()
    main_pool, index_pool, raw_ring = pools
    ptrs = [t.data_ptr() for t in pools]
    norm_weight = torch.ones(128)
    out = _bridge(pools, index_norm_weight=norm_weight)

    assert len(op.calls) == 1
    args, kwargs = op.calls[0]
    assert len(args) == 16
    assert args[5] is main_pool
    assert args[6] is index_pool
    assert args[7] is raw_ring
    _assert_int32(args[8], [5, 0])  # seq_lens
    _assert_int32(args[9], [0, 3, 3])  # query_start_loc
    _assert_int32(args[10], [1, 2, 0, 0])  # block_tables
    _assert_int32(args[11], [0, 0, 1])  # distribution
    assert args[12] is None  # index_weights: tokamax default
    assert args[13] is norm_weight
    assert args[14] is None  # index_block_tables: shared tables
    _assert_int32(args[15], [2, -1])  # raw_ring_indices
    assert kwargs == {
        "compress_ratio": RATIO,
        "topk_blocks": 4,
        "rope_dim": 64,
        "rope_theta": 1e7,
        "scale": 256**-0.5,
        "norm_eps": 1e-6,
        "prefill_group_size": 16,
        "k_scale": None,
        "v_scale": None,
    }
    # The three donated pools are written back in place.
    assert [t.data_ptr() for t in pools] == ptrs
    assert torch.all(main_pool.float() == 1)
    assert torch.all(index_pool.float() == 2)
    assert torch.all(raw_ring.float() == 3)
    assert torch.all(out == 0.5)


def test_bridge_forwards_decoupled_index_tables_and_fp8_scales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    op = _FakeTokamaxOp()
    monkeypatch.setattr(qsa_adapter, "load_tokamax_qsa_op", op.load)
    _bridge(
        _pools(_FP8),
        index_norm_weight=torch.ones(128),
        index_block_tables=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        k_scale=_K_SCALE,
        v_scale=_V_SCALE,
    )
    args, kwargs = op.calls[0]
    _assert_int32(args[14], [0, 1, 2, 3])
    assert (kwargs["k_scale"], kwargs["v_scale"]) == (_K_SCALE, _V_SCALE)


def test_load_tokamax_qsa_op_returns_pinned_op() -> None:
    assert qsa_adapter.load_tokamax_qsa_op() is tokamax_ops.qsa_attention


# -- plan.py: CoreAttn.TOKAMAX_QSA resolution -------------------------------


def _desc(
    *,
    kv_cache_dtype: torch.dtype = torch.bfloat16,
    head_dim: int = 256,
    rope_1d_unscaled: bool = True,
    sparse: bool = True,
    tokamax_qsa: bool = True,
) -> AttentionDesc:
    return AttentionDesc(
        num_heads=2,
        num_kv_heads=1,
        head_dim=head_dim,
        dtype=torch.bfloat16,
        kv_cache_dtype=kv_cache_dtype,
        kv_layout=KVCacheLayout.LBNHC,
        sparse=sparse,
        tokamax_qsa=tokamax_qsa,
        rope_1d_unscaled=rope_1d_unscaled,
    )


@pytest.mark.parametrize(
    ("desc_kw", "expected"),
    [
        ({}, CoreAttn.TOKAMAX_QSA),
        ({"tokamax_qsa": False}, CoreAttn.QSA),  # default off
        ({"sparse": False}, CoreAttn.RPA_V3),  # dense layers ignore the opt-in
        ({"kv_cache_dtype": _FP8, "head_dim": 128}, CoreAttn.TOKAMAX_QSA),
        # Opted out, plain-XLA QSA keeps accepting what tokamax rejects.
        ({"tokamax_qsa": False, "rope_1d_unscaled": False}, CoreAttn.QSA),
        ({"tokamax_qsa": False, "kv_cache_dtype": _FP8}, CoreAttn.QSA),
    ],
)
def test_plan_resolves_tokamax_qsa_only_when_opted_in(
    desc_kw: dict[str, object], expected: CoreAttn
) -> None:
    plan = AttentionPlan.resolve(dataclasses.replace(_desc(), **desc_kw))
    assert plan.core_attn is expected
    assert plan.kv_cache_geometry is None


@pytest.mark.parametrize(
    ("desc_kw", "core_attn", "error", "match"),
    [
        ({"rope_1d_unscaled": False}, None, NotImplementedError, "RoPE"),
        ({"kv_cache_dtype": _FP8}, None, NotImplementedError, "fp8 KV folding"),
        ({"kv_cache_dtype": torch.float16}, None, NotImplementedError, "KV caches"),
        ({"sparse": False}, CoreAttn.TOKAMAX_QSA, ValueError, "sparse"),
        (
            {"tokamax_qsa": False, "rope_1d_unscaled": False},
            CoreAttn.TOKAMAX_QSA,
            NotImplementedError,
            "RoPE",
        ),
    ],
)
def test_plan_tokamax_qsa_fails_loud(
    desc_kw: dict[str, object],
    core_attn: CoreAttn | None,
    error: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error, match=match):
        AttentionPlan.resolve(
            dataclasses.replace(_desc(), **desc_kw), core_attn=core_attn
        )


# -- Qwen4ExpAttention / Qwen4ExpQSA: tokamax core on bound side caches ----

_PREFIX = "model.layers.0.self_attn"
_T, _HIDDEN, _H, _KVH, _D = 8, 256, 4, 2, 128
_RING_SIZE = 2 * RATIO
_NUM_RING_SLOTS = 4
# 0-based ring slot per request row; the second row is padding.
_RING_INDICES = [3, NO_RING_SLOT]
# vLLM TPU passes flattened [max_num_seqs * pages_per_seq] int32 tables.
_BLOCK_TABLES = [1, 2, 0, 0]


class _FakeAttn(torch.nn.Module):
    """Stands in for vLLM ``Attention``: cache, layer name, scales, calls."""

    def __init__(self, kv_cache: torch.Tensor) -> None:
        super().__init__()
        self.kv_cache = kv_cache
        self.layer_name = f"{_PREFIX}.attn"
        self._k_scale_float = _K_SCALE
        self._v_scale_float = _V_SCALE
        self._k_scale = torch.tensor(_K_SCALE)
        self._v_scale = torch.tensor(_V_SCALE)
        self.calls = 0

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        del k, v
        self.calls += 1
        return torch.zeros_like(q)


@pytest.fixture
def single_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    for mod in (parallel_state, vllm_linear, vllm_parameter, attn_mod):
        if hasattr(mod, "get_tensor_model_parallel_rank"):
            monkeypatch.setattr(mod, "get_tensor_model_parallel_rank", lambda: 0)
        if hasattr(mod, "get_tensor_model_parallel_world_size"):
            monkeypatch.setattr(mod, "get_tensor_model_parallel_world_size", lambda: 1)


@pytest.fixture
def bf16_default() -> Iterator[None]:
    vllm_rope._ROPE_DICT.clear()
    torch.set_default_dtype(torch.bfloat16)
    try:
        yield
    finally:
        vllm_rope._ROPE_DICT.clear()
        torch.set_default_dtype(torch.float32)


_DEFAULT_ROPE: dict[str, object] = {
    "rope_type": "default",
    "rope_theta": 1e7,
    "partial_rotary_factor": 0.5,
}


def _build_layer(
    monkeypatch: pytest.MonkeyPatch,
    op: _FakeTokamaxOp,
    *,
    cache_dtype: str = "auto",
    rope_parameters: dict[str, object] | None = None,
    qsa_prefill_group_size: int = 16,
    attn_tokamax_qsa: bool = True,
    head_dim: int = _D,
) -> Qwen4ExpAttention:
    _install_op(monkeypatch, op)
    cfg = Qwen4ExpTextConfig(
        vocab_size=512,
        hidden_size=_HIDDEN,
        num_hidden_layers=1,
        layer_types=["indexed_attention"],
        num_attention_heads=_H,
        num_key_value_heads=_KVH,
        head_dim=head_dim,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=16,
        indexer_compress_ratio=RATIO,
        rope_parameters=_DEFAULT_ROPE if rope_parameters is None else rope_parameters,
        max_position_embeddings=512,
    )
    cache_cfg = CacheConfig(cache_dtype=cache_dtype, block_size=16)
    monkeypatch.setattr(
        cache_cfg, "get_resolved_kv_cache_layout", lambda: KVCacheLayout.LBNHC
    )
    model_cfg = cast(
        "ModelConfig",
        SimpleNamespace(
            dtype=torch.bfloat16, max_model_len=64, hf_text_config=cfg, hf_config=cfg
        ),
    )
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        layer = Qwen4ExpAttention(
            cfg,
            model_config=model_cfg,
            cache_config=cache_cfg,
            quant_config=None,
            prefix=_PREFIX,
            attn_tokamax_qsa=attn_tokamax_qsa,
            qsa_prefill_group_size=qsa_prefill_group_size,
        )
    assert layer.indexer is not None
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for param in layer.parameters():
            param.copy_(0.05 * torch.randn(param.shape, generator=generator))
        layer.indexer.k_layernorm.weight.copy_(torch.linspace(-0.5, 0.5, 128))
    return layer


def _bind(
    layer: Qwen4ExpAttention,
    *,
    index_pool: bool = True,
    raw_ring: bool = True,
    ring_size: int = _RING_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Binds non-zero side caches the way QsaSideCaches does."""
    assert layer.indexer is not None
    pool = torch.full((3, 16 // RATIO // 2, 2, 128), 0.25, dtype=torch.bfloat16)
    ring = torch.full((_NUM_RING_SLOTS, ring_size, 128), 0.5, dtype=torch.bfloat16)
    layer.indexer.bind_side_caches(
        index_pool=pool if index_pool else None, raw_ring=ring if raw_ring else None
    )
    return pool, ring


def _step_metadata(raw_ring_indices: torch.Tensor | None) -> SimpleNamespace:
    return SimpleNamespace(
        query_start_loc=torch.tensor([0, _T, _T], dtype=torch.int32),
        seq_lens=torch.tensor([_T, 0], dtype=torch.int32),
        block_tables=torch.tensor(_BLOCK_TABLES, dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
        qsa_raw_ring_indices=raw_ring_indices,
    )


def _main_pool(dtype: torch.dtype, lanes: int, head_dim: int = _D) -> torch.Tensor:
    pack = 4 // torch.empty((), dtype=dtype).element_size()
    rows = 2 * _KVH * (head_dim // lanes)
    return torch.zeros((3, 16, rows // pack, pack, lanes), dtype=torch.float32).to(
        dtype
    )


def _patch_forward_context(
    monkeypatch: pytest.MonkeyPatch, layer: Qwen4ExpAttention, main_pool: torch.Tensor
) -> tuple[_FakeAttn, SimpleNamespace]:
    fake_attn = _FakeAttn(main_pool)
    monkeypatch.setattr(layer, "attn", fake_attn)
    ctx = SimpleNamespace(attn_metadata={})
    monkeypatch.setattr(attn_mod, "get_forward_context", lambda: ctx)
    return fake_attn, ctx


def _run(
    monkeypatch: pytest.MonkeyPatch,
    layer: Qwen4ExpAttention,
    main_pool: torch.Tensor,
    raw_ring_indices: torch.Tensor | None = None,
    *,
    with_ring_indices: bool = True,
) -> tuple[_FakeAttn, torch.Tensor, torch.Tensor, torch.Tensor]:
    fake_attn, ctx = _patch_forward_context(monkeypatch, layer, main_pool)
    if with_ring_indices and raw_ring_indices is None:
        raw_ring_indices = torch.tensor(_RING_INDICES, dtype=torch.int64)
    ctx.attn_metadata[fake_attn.layer_name] = _step_metadata(raw_ring_indices)
    generator = torch.Generator().manual_seed(0)
    positions = torch.arange(_T, dtype=torch.int64)
    hidden = torch.randn((_T, _HIDDEN), generator=generator).to(torch.bfloat16)
    out = layer(positions, hidden)
    return fake_attn, out, positions, hidden


def test_tokamax_path_contract_bf16(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
) -> None:
    op = _FakeTokamaxOp()
    layer = _build_layer(monkeypatch, op)
    indexer = layer.indexer
    assert indexer is not None
    assert layer.plan.core_attn is CoreAttn.TOKAMAX_QSA
    assert op.loads == 1  # Registered at init, outside torch.compile tracing.
    index_pool, raw_ring = _bind(layer)
    main_pool = _main_pool(torch.bfloat16, _D)
    fake_attn, out, positions, hidden = _run(monkeypatch, layer, main_pool)

    assert fake_attn.calls == 0  # tokamax writes the main KV pool itself.
    assert len(op.calls) == 1
    args, kwargs = op.calls[0]
    assert tuple(out.shape) == (_T, _HIDDEN)

    q, kv, _gate = layer._qkv_proj(positions, hidden)
    assert isinstance(kv, tuple)
    torch.testing.assert_close(args[0], q)  # q with RoPE
    torch.testing.assert_close(args[1], kv[0])  # k with RoPE
    torch.testing.assert_close(args[2], kv[1])
    # Indexer inputs reach the op normalized but without RoPE.
    qk, _ = indexer.index_qk_proj(hidden)
    index_q, index_k = qk.split([4 * 128, 128], -1)
    torch.testing.assert_close(
        args[3], indexer.q_layernorm(index_q.reshape(-1, 4, 128))
    )
    torch.testing.assert_close(args[4], index_k)
    # The runner-bound side caches are the donated pools, written in place.
    assert args[5] is main_pool
    assert args[6] is index_pool
    assert args[7] is raw_ring
    assert indexer.index_pool is index_pool
    assert indexer.raw_ring is raw_ring
    assert torch.all(index_pool.float() == 2)
    assert torch.all(raw_ring.float() == 3)
    _assert_int32(args[8], [_T, 0])
    _assert_int32(args[9], [0, _T, _T])
    _assert_int32(args[10], _BLOCK_TABLES)
    _assert_int32(args[11], [0, 0, 1])
    assert args[12] is None
    # GemmaRMSNorm's (1 + w) as tokamax's multiplicative weight.
    torch.testing.assert_close(args[13], 1.0 + indexer.k_layernorm.weight.float())
    assert args[14] is None  # index_pool shares the main block tables.
    _assert_int32(args[15], _RING_INDICES)
    # RoPE geometry comes from the main rotary embedding (rope_dim = 128 / 2).
    assert kwargs == {
        "compress_ratio": RATIO,
        "topk_blocks": 4,
        "rope_dim": 64,
        "rope_theta": 1e7,
        "scale": layer.scaling,
        "norm_eps": indexer.norm_eps,
        "prefill_group_size": 16,
        "k_scale": None,
        "v_scale": None,
    }


def test_tokamax_layer_is_a_discoverable_side_cache_owner(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
) -> None:
    """The runner finds, sizes and binds TOKAMAX_QSA layers like plain QSA."""
    layer = _build_layer(monkeypatch, _FakeTokamaxOp())
    assert layer.plan.core_attn is CoreAttn.TOKAMAX_QSA
    indexer = layer.indexer
    assert isinstance(indexer, QsaSideCacheOwner)
    assert indexer.main_attn_layer_name == layer.attn.layer_name
    # Side caches stay out of the checkpoint.
    assert not any("index_pool" in k or "raw_ring" in k for k in layer.state_dict())
    runner = SimpleNamespace(model=layer, max_num_reqs=4, speculative_config=None)
    side_caches = QsaSideCaches.for_runner(runner)
    assert side_caches is not None
    assert side_caches.owners == [indexer]
    assert side_caches.raw_ring_spec(indexer) == ((4, RATIO, 128), torch.bfloat16)


def test_tokamax_rope_geometry_honors_rope_dim(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
) -> None:
    layer = _build_layer(
        monkeypatch,
        _FakeTokamaxOp(),
        rope_parameters={"rope_theta": 1e4, "rope_dim": 32},
    )
    assert layer.indexer is not None
    assert layer.rotary_emb.rotary_dim == 32
    assert (layer.indexer.rope_dim, layer.indexer.rope_theta) == (32, 1e4)


@pytest.mark.parametrize("group", [1, 4, 32])
def test_tokamax_path_forwards_static_prefill_group_size(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
    group: int,
) -> None:
    op = _FakeTokamaxOp()
    layer = _build_layer(monkeypatch, op, qsa_prefill_group_size=group)
    _bind(layer)
    _run(monkeypatch, layer, _main_pool(torch.bfloat16, _D))
    assert op.calls[0][1]["prefill_group_size"] == group


@pytest.mark.parametrize("group", [0, 33])
def test_prefill_group_size_out_of_range_raises(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
    group: int,
) -> None:
    with pytest.raises(ValueError, match=r"prefill_group_size must be in \[1, 32\]"):
        _build_layer(monkeypatch, _FakeTokamaxOp(), qsa_prefill_group_size=group)


def test_tokamax_path_empty_pool_returns_zeros_before_cache_checks(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
) -> None:
    """Profiling runs before binding: no side caches and no ring slots yet."""
    op = _FakeTokamaxOp()
    layer = _build_layer(monkeypatch, op)
    fake_attn, out, _, _ = _run(
        monkeypatch,
        layer,
        torch.empty((0,), dtype=torch.bfloat16),
        with_ring_indices=False,
    )
    assert op.calls == []
    assert fake_attn.calls == 0
    assert tuple(out.shape) == (_T, _HIDDEN)


@pytest.mark.parametrize(
    ("index_pool", "raw_ring", "ring_indices"),
    [
        (False, False, True),
        (True, False, True),
        (False, True, True),
        (True, True, False),
    ],
    ids=["unbound", "only_index_pool", "only_raw_ring", "no_ring_indices"],
)
def test_tokamax_path_fails_loud_without_bound_side_caches(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
    *,
    index_pool: bool,
    raw_ring: bool,
    ring_indices: bool,
) -> None:
    op = _FakeTokamaxOp()
    layer = _build_layer(monkeypatch, op)
    _bind(layer, index_pool=index_pool, raw_ring=raw_ring)
    with pytest.raises(RuntimeError, match="bind_side_caches"):
        _run(
            monkeypatch,
            layer,
            _main_pool(torch.bfloat16, _D),
            with_ring_indices=ring_indices,
        )
    assert op.calls == []


@pytest.mark.parametrize(
    ("num_speculative_tokens", "ring_size", "ok"),
    [(0, RATIO, True), (1, RATIO, True), (3, RATIO, False), (3, 2 * RATIO, True)],
)
def test_tokamax_path_ring_covers_speculative_tokens(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
    *,
    num_speculative_tokens: int,
    ring_size: int,
    ok: bool,
) -> None:
    """ring_size must be >= align_to(compress_ratio - 1 + K, compress_ratio)."""
    op = _FakeTokamaxOp()
    layer = _build_layer(monkeypatch, op)
    monkeypatch.setattr(layer, "num_speculative_tokens", num_speculative_tokens)
    _bind(layer, ring_size=ring_size)
    pool = _main_pool(torch.bfloat16, _D)
    if ok:
        _run(monkeypatch, layer, pool)
        assert len(op.calls) == 1
    else:
        with pytest.raises(ValueError, match="speculative tokens need 8"):
            _run(monkeypatch, layer, pool)
        assert op.calls == []


def _pure_op(
    *args: object, **kwargs: object
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Side-effect-free fake op that dynamo can trace."""
    del kwargs
    q, main_pool, index_pool, raw_ring, ring_indices = (
        cast("torch.Tensor", args[i]) for i in (0, 5, 6, 7, 15)
    )
    shift = ring_indices.clamp(min=0).sum().to(index_pool.dtype)
    return (
        torch.full_like(q, 0.5),
        main_pool + 1,
        index_pool + shift,
        raw_ring + shift,
    )


def test_tokamax_bound_cache_read_traces_with_fullgraph(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
) -> None:
    """The bound side-cache and ring-slot read compiles without graph breaks."""
    layer = _build_layer(monkeypatch, _FakeTokamaxOp())
    monkeypatch.setattr(qsa_adapter, "load_tokamax_qsa_op", lambda: _pure_op)
    index_pool, raw_ring = _bind(layer)
    main_pool = _main_pool(torch.bfloat16, _D)
    fake_attn, ctx = _patch_forward_context(monkeypatch, layer, main_pool)
    ctx.attn_metadata[fake_attn.layer_name] = _step_metadata(
        torch.tensor(_RING_INDICES, dtype=torch.int32)
    )
    generator = torch.Generator().manual_seed(0)
    positions = torch.arange(_T, dtype=torch.int64)
    hidden = torch.randn((_T, _HIDDEN), generator=generator).to(torch.bfloat16)
    with torch.no_grad():
        q, kv, _gate = layer._qkv_proj(positions, hidden)
        torch._dynamo.reset()
        compiled = torch.compile(
            layer._run_tokamax_qsa, backend="eager", fullgraph=True
        )
        out = compiled(hidden, q, kv)
    torch.testing.assert_close(out, torch.full_like(q, 0.5))
    # Ring slot 3 shifts both side caches from their non-zero bound values.
    assert torch.all(index_pool.float() == 0.25 + 3)
    assert torch.all(raw_ring.float() == 0.5 + 3)
    assert torch.all(main_pool.float() == 1)


def test_default_off_keeps_plain_xla_qsa(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
) -> None:
    """Bound side caches and ring slots alone never select tokamax."""
    op = _FakeTokamaxOp()
    layer = _build_layer(monkeypatch, op, attn_tokamax_qsa=False)
    assert not layer.desc.tokamax_qsa
    assert layer.plan.core_attn is CoreAttn.QSA
    index_pool, raw_ring = _bind(layer)
    plain_calls: list[dict[str, object]] = []

    def _plain_qsa(**kwargs: object) -> torch.Tensor:
        plain_calls.append(kwargs)
        return cast("torch.Tensor", kwargs["dense_out"]).clone()

    monkeypatch.setattr(qsa_mod, "qsa_attention", _plain_qsa)
    fake_attn, out, _, _ = _run(monkeypatch, layer, _main_pool(torch.bfloat16, _D))
    assert op.calls == []
    assert op.loads == 0
    assert fake_attn.calls == 1  # plain path: self.attn writes KV + dense out
    assert len(plain_calls) == 1
    assert plain_calls[0]["index_pool"] is index_pool
    assert plain_calls[0]["raw_ring"] is raw_ring
    assert tuple(out.shape) == (_T, _HIDDEN)


def test_opt_in_rejects_unfolded_fp8_wide_head_at_init(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
) -> None:
    with pytest.raises(NotImplementedError, match="fp8 KV folding"):
        _build_layer(monkeypatch, _FakeTokamaxOp(), cache_dtype="fp8", head_dim=256)


def test_opt_in_rejects_scaled_rope_at_init(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
) -> None:
    rope = {"rope_type": "linear", "rope_theta": 1e7, "factor": 2.0}
    with pytest.raises(NotImplementedError, match="RoPE"):
        _build_layer(monkeypatch, _FakeTokamaxOp(), rope_parameters=rope)


@pytest.mark.parametrize("tokamax", [True, False], ids=["tokamax", "plain"])
def test_folded_fp8_pool_reaches_tokamax_but_not_plain_qsa(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
    *,
    tokamax: bool,
) -> None:
    """tokamax reads a lane-folded fp8 pool; plain-XLA QSA still refuses it."""
    head_dim = 256
    op = _FakeTokamaxOp()
    layer = _build_layer(monkeypatch, op, head_dim=head_dim, attn_tokamax_qsa=tokamax)
    _bind(layer)
    # Sparse folding is registered by a follow-up; bind a folded page here.
    monkeypatch.setattr(layer, "kv_fold_active", True)
    pool = _main_pool(_FP8, 128, head_dim=head_dim)
    assert tuple(pool.shape) == (3, 16, 2, 4, 128)
    if tokamax:
        fake_attn, out, _, _ = _run(monkeypatch, layer, pool)
        assert len(op.calls) == 1
        assert fake_attn.calls == 0
        assert op.calls[0][0][5] is pool
        kwargs = op.calls[0][1]
        assert (kwargs["k_scale"], kwargs["v_scale"]) == (_K_SCALE, _V_SCALE)
        assert tuple(out.shape) == (_T, _HIDDEN)
    else:
        with pytest.raises(AssertionError, match="lane-folded"):
            _run(monkeypatch, layer, pool)
        assert op.calls == []


@pytest.mark.parametrize(
    ("rope_parameters", "expected"),
    [
        ({"rope_type": "default", "rope_theta": 1e7}, True),
        ({"rope_theta": 1e4, "rope_dim": 32}, True),
        ({"rope_type": "yarn", "rope_theta": 1e7, "factor": 4.0}, False),
        ({"rope_type": "default", "mrope_section": [1, 1]}, False),
        ({"rope_type": "default", "use_fope": True}, False),
        (None, False),
    ],
)
def test_is_unscaled_1d_rope(
    rope_parameters: dict[str, object] | None, *, expected: bool
) -> None:
    cfg = cast("Qwen4ExpTextConfig", SimpleNamespace(rope_parameters=rope_parameters))
    assert attn_mod._is_unscaled_1d_rope(cfg) is expected


# -- Math contract: HF/qwen4_exp semantics vs tokamax's QSA math ------------


def _tk_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """tokamax: x * rsqrt(mean(x^2) + eps) * w (multiplicative w)."""
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.float()


def _tk_rope(
    x: torch.Tensor, pos: torch.Tensor, rope_dim: int, theta: float
) -> torch.Tensor:
    """tokamax: rotate-half theta RoPE on the leading rope_dim channels."""
    x = x.float()
    half = rope_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(half, dtype=torch.float64) * 2.0 / rope_dim)
    )
    angles = (pos.double()[..., None] * inv_freq).float()
    while angles.ndim < x.ndim:
        angles = angles.unsqueeze(-2)
    cos, sin = angles.cos(), angles.sin()
    x1, x2, rest = x[..., :half], x[..., half:rope_dim], x[..., rope_dim:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], dim=-1)


def _hf_rope(x: torch.Tensor, cos_sin: torch.Tensor) -> torch.Tensor:
    """qwen4_exp/HF: NeoX RoPE with the main rotary embedding's cos/sin rows."""
    rotary_dim = cos_sin.shape[-1]
    cos, sin = cos_sin.float().chunk(2, dim=-1)
    while cos.ndim < x.ndim:
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    rot, rest = x[..., :rotary_dim].float(), x[..., rotary_dim:].float()
    x1, x2 = rot.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], dim=-1)


def _contract_inputs() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    num_blocks, heads, dim = 6, 4, 128
    return {
        "raw": torch.randn((num_blocks * RATIO, dim), generator=generator),
        "iq": torch.randn((heads, dim), generator=generator),
        "w": 0.1 * torch.randn((dim,), generator=generator),
    }


@pytest.mark.parametrize("partial_rotary_factor", [0.25, 0.5])
def test_hf_semantics_match_tokamax_qsa_math(
    monkeypatch: pytest.MonkeyPatch, partial_rotary_factor: float
) -> None:
    """(1 + w) norm, theta RoPE on rotary_dim dims, 1/sqrt(D) weights."""
    monkeypatch.setattr(vllm_rope, "_ROPE_DICT", {})
    head_dim, theta, eps = 256, 1e7, 1e-6
    params: dict[str, object] = {
        "rope_type": "default",
        "rope_theta": theta,
        "partial_rotary_factor": partial_rotary_factor,
    }
    inputs = _contract_inputs()
    raw, iq, w = inputs["raw"], inputs["iq"], inputs["w"]
    num_blocks = raw.shape[0] // RATIO
    query_pos = torch.tensor(num_blocks * RATIO + 1)

    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        rotary = vllm_rope.get_rope(
            head_size=head_dim,
            max_position=4096,
            rope_parameters=params,
            dtype=torch.float32,
        )
        k_norm = GemmaRMSNorm(raw.shape[-1], eps=eps)
    with torch.no_grad():
        k_norm.weight.copy_(w)
    # The layer forwards exactly these to tokamax.
    rope_dim, rope_theta = rotary.rotary_dim, float(rotary.base)
    assert rope_dim == int(head_dim * partial_rotary_factor)
    # Upstream table; in-graph RoPE on TPU swaps cos_sin_cache for a stub.
    cos_sin = RotaryEmbeddingBase._compute_cos_sin_cache(rotary).float()
    assert rope_dim == cos_sin.shape[-1]

    # HF / qwen4_exp: GemmaRMSNorm(mean) then RoPE at each block's first token.
    starts = torch.arange(num_blocks) * RATIO
    pooled = raw.view(num_blocks, RATIO, -1).mean(1)
    with torch.no_grad():
        hf_keys = _hf_rope(k_norm.forward_native(pooled), cos_sin[starts])
    hf_q = _hf_rope(iq, cos_sin[query_pos])
    hf_scores = torch.relu(hf_q @ hf_keys.T).sum(0) / math.sqrt(raw.shape[-1])

    # tokamax with the bridge's mapping: index_norm_weight = 1 + w.
    tk_keys = _tk_rope(_tk_rms_norm(pooled, 1.0 + w, eps), starts, rope_dim, rope_theta)
    tk_q = _tk_rope(iq, query_pos, rope_dim, rope_theta)
    index_scale = raw.shape[-1] ** -0.5  # tokamax default index weight
    tk_scores = (index_scale * torch.relu(tk_q @ tk_keys.T)).sum(0)

    torch.testing.assert_close(tk_keys, hf_keys, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(tk_q, hf_q, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(tk_scores, hf_scores, rtol=1e-5, atol=1e-5)
    assert torch.equal(tk_scores.topk(3).indices, hf_scores.topk(3).indices)
    # Passing the raw Gemma weight (no 1 +) would break parity.
    wrong = _tk_rope(_tk_rms_norm(pooled, w, eps), starts, rope_dim, rope_theta)
    assert not torch.allclose(wrong, hf_keys, atol=1e-3)


def test_tokamax_reference_helpers_match_bridge_mapping() -> None:
    """Same contract against tokamax's own index-cache helpers."""
    inputs = _contract_inputs()
    raw, w = inputs["raw"], inputs["w"]
    pooled = raw.view(-1, RATIO, raw.shape[-1]).mean(1)
    starts = torch.arange(pooled.shape[0]) * RATIO
    rope_dim, theta, eps = 64, 1e7, 1e-6
    tk = tk_update.apply_rope(
        tk_update.rms_norm(
            jnp.asarray(pooled.numpy()), jnp.asarray((1.0 + w).numpy()), eps=eps
        ),
        jnp.asarray(starts.numpy()),
        rope_dim=rope_dim,
        theta=theta,
    )
    expected = _tk_rope(_tk_rms_norm(pooled, 1.0 + w, eps), starts, rope_dim, theta)
    torch.testing.assert_close(
        torch.from_numpy(np.asarray(tk).copy()), expected, rtol=1e-5, atol=1e-5
    )
