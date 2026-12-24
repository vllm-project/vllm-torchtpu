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
"""CPU tests for the tokamax QSA path of Qwen4Exp and its plain-XLA fallback."""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import sys
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import torch
import vllm.model_executor.layers.linear as vllm_linear
import vllm.model_executor.layers.rotary_embedding as vllm_rope
import vllm.model_executor.parameter as vllm_parameter
from transformers import Qwen4ExpTextConfig
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.models.qwen4_exp.adapter.qsa import (
    TokamaxQsaStatics,
    load_tokamax_qsa_op,
    tokamax_qsa_attention,
)
from vllm_torchtpu.models.qwen4_exp.layers.attention import Qwen4ExpAttention
from vllm_torchtpu.models.qwen4_exp.layers.attention import attention as attn_mod
from vllm_torchtpu.models.qwen4_exp.layers.attention import metadata as meta_mod
from vllm_torchtpu.models.qwen4_exp.layers.attention import qsa as qsa_mod
from vllm_torchtpu.models.qwen4_exp.layers.attention.metadata import (
    QsaCompactCache,
    qsa_compact_cache_key,
    read_qsa_compact_cache,
)
from vllm_torchtpu.models.qwen4_exp.layers.attention.plan import (
    AttentionDesc,
    CoreAttn,
    TokamaxQsaRuntime,
    _tokamax_qsa_static_supported,
    _tokamax_qsa_supported,
)
from vllm_torchtpu.models.qwen4_exp.layers.attention.qsa import qsa_rope_params

if TYPE_CHECKING:
    from collections.abc import Iterator

    from vllm.config import ModelConfig, SpeculativeConfig

    from vllm_torchtpu.models.qwen4_exp.adapter.qsa import TokamaxQsaOp

RATIO = 4
_STATICS = TokamaxQsaStatics(
    compress_ratio=RATIO,
    topk_blocks=4,
    rope_dim=64,
    rope_theta=1e7,
    scale=256**-0.5,
    norm_eps=1e-6,
)


class _FakeTokamaxOp:
    """Records calls; returns (zeros, pool + 1, index_pool + 2, raw_ring + 3)."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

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


# ── adapter/qsa.py: tokamax bridge ─────────────────────────────────────────


def _pools(
    *, main_dtype: torch.dtype = torch.bfloat16, page: int = 16, lanes: int = 256
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pack = 4 // torch.empty((), dtype=main_dtype).element_size()
    main_pool = torch.zeros((3, page, 1, pack, lanes), dtype=torch.float32).to(
        main_dtype
    )
    index_pool = torch.zeros((3, page // RATIO // 2, 2, 128), dtype=torch.bfloat16)
    raw_ring = torch.zeros((2, 2 * RATIO, 128), dtype=torch.bfloat16)
    return main_pool, index_pool, raw_ring


def _bridge(
    op: _FakeTokamaxOp,
    *,
    num_tokens: int = 3,
    pools: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    statics: TokamaxQsaStatics = _STATICS,
    k_scale: float | None = None,
    v_scale: float | None = None,
    index_block_tables: torch.Tensor | None = None,
) -> torch.Tensor:
    main_pool, index_pool, raw_ring = _pools() if pools is None else pools
    return tokamax_qsa_attention(
        cast("TokamaxQsaOp", op),
        q=torch.zeros((num_tokens, 2, 256), dtype=torch.bfloat16),
        k=torch.zeros((num_tokens, 1, 256), dtype=torch.bfloat16),
        v=torch.zeros((num_tokens, 1, 256), dtype=torch.bfloat16),
        index_q=torch.zeros((num_tokens, 4, 128), dtype=torch.bfloat16),
        index_k=torch.zeros((num_tokens, 128), dtype=torch.bfloat16),
        main_pool=main_pool,
        index_pool=index_pool,
        raw_ring=raw_ring,
        seq_lens=torch.tensor([5, 0], dtype=torch.int64),
        query_start_loc=torch.tensor([0, num_tokens, num_tokens], dtype=torch.int64),
        block_tables=torch.tensor([1, 2, 0, 0], dtype=torch.int64),
        distribution=torch.tensor([0, 0, 1], dtype=torch.int64),
        index_norm_weight=torch.ones(128),
        index_block_tables=index_block_tables,
        raw_ring_indices=torch.tensor([1, 0], dtype=torch.int64),
        statics=statics,
        k_scale=k_scale,
        v_scale=v_scale,
    )


def test_bridge_forwards_args_casts_int32_and_writes_back_pools() -> None:
    op = _FakeTokamaxOp()
    pools = _pools()
    main_pool, index_pool, raw_ring = pools
    ptrs = [t.data_ptr() for t in pools]
    out = _bridge(op, pools=pools)

    assert len(op.calls) == 1
    args, kwargs = op.calls[0]
    assert len(args) == 16
    for i in (8, 9, 10, 11, 15):
        arg = args[i]
        assert isinstance(arg, torch.Tensor)
        assert arg.dtype == torch.int32
    assert args[5] is main_pool
    assert args[6] is index_pool
    assert args[7] is raw_ring
    assert args[12] is None  # index_weights
    assert args[14] is None  # index_block_tables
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

    _bridge(op, index_block_tables=torch.tensor([[1], [2]], dtype=torch.int64))
    index_tables = op.calls[-1][0][14]
    assert isinstance(index_tables, torch.Tensor)
    assert index_tables.dtype == torch.int32


@pytest.mark.parametrize("group", [1, 4, 16])
@pytest.mark.parametrize("num_tokens", [1, 2, 64])
def test_bridge_forwards_prefill_group_size_verbatim(
    group: int, num_tokens: int
) -> None:
    # 2 request rows: neither a decode-sized (1, 2) nor a prefill-sized (64)
    # step may change the caller's static group size.
    op = _FakeTokamaxOp()
    statics = TokamaxQsaStatics(
        compress_ratio=RATIO,
        topk_blocks=4,
        rope_dim=64,
        rope_theta=1e7,
        scale=0.0625,
        norm_eps=1e-6,
        prefill_group_size=group,
    )
    _bridge(op, num_tokens=num_tokens, statics=statics)
    assert op.calls[0][1]["prefill_group_size"] == group


@pytest.mark.parametrize(
    ("main_dtype", "lanes", "k_scale", "v_scale", "ok"),
    [
        (torch.bfloat16, 256, None, None, True),
        (torch.bfloat16, 256, 1.0, 1.0, False),
        (torch.float8_e4m3fn, 128, 0.5, 2.0, True),
        (torch.float8_e4m3fn, 128, None, None, False),
        (torch.float8_e4m3fn, 128, 0.0, 1.0, False),
        (torch.float8_e4m3fn, 128, math.inf, 1.0, False),
        (torch.float8_e4m3fn, 128, 1.0, math.nan, False),
    ],
)
def test_bridge_scale_rules(
    main_dtype: torch.dtype,
    lanes: int,
    k_scale: float | None,
    v_scale: float | None,
    *,
    ok: bool,
) -> None:
    op = _FakeTokamaxOp()
    pools = _pools(main_dtype=main_dtype, lanes=lanes)
    if ok:
        _bridge(op, pools=pools, k_scale=k_scale, v_scale=v_scale)
        assert op.calls[0][1]["k_scale"] == k_scale
        assert op.calls[0][1]["v_scale"] == v_scale
    else:
        with pytest.raises(ValueError, match="scale"):
            _bridge(op, pools=pools, k_scale=k_scale, v_scale=v_scale)
        assert op.calls == []


def test_bridge_rejects_integer_scales_for_8bit_pool() -> None:
    op = _FakeTokamaxOp()
    pools = _pools(main_dtype=torch.float8_e4m3fn, lanes=128)
    with pytest.raises(ValueError, match="positive finite float"):
        _bridge(op, pools=pools, k_scale=cast("float", 1), v_scale=1.0)


def test_bridge_geometry_guards() -> None:
    op = _FakeTokamaxOp()
    main_pool, index_pool, raw_ring = _pools()
    bad_cases = [
        (main_pool[0], index_pool, raw_ring),  # 4D main pool
        (main_pool.transpose(0, 1), index_pool, raw_ring),  # strided view
        (_pools(page=12)[0], index_pool, raw_ring),  # 12 % (2 * 4) != 0
        (main_pool, index_pool.float(), raw_ring),  # fp32 index pool
        (main_pool, index_pool[0], raw_ring),  # 3D index pool
        (main_pool, index_pool, raw_ring.transpose(0, 1)),  # strided ring
        (main_pool, index_pool, raw_ring[0]),  # 2D ring
        (main_pool, index_pool[:2], raw_ring),  # 2 index pages < 3 main pages
        (main_pool, _pools(page=8)[1], raw_ring),  # 2 blocks/page != 16 // 4
        (_pools(page=RATIO)[0], index_pool, raw_ring),  # shared: 4 % 8 != 0
    ]
    for pools in bad_cases:
        with pytest.raises(NotImplementedError, match="tokamax QSA needs"):
            _bridge(op, pools=pools)
    bad_group = TokamaxQsaStatics(
        compress_ratio=RATIO,
        topk_blocks=4,
        rope_dim=64,
        rope_theta=1e7,
        scale=0.0625,
        norm_eps=1e-6,
        prefill_group_size=0,
    )
    with pytest.raises(ValueError, match="prefill_group_size"):
        _bridge(op, statics=bad_group)
    assert op.calls == []


def test_bridge_decoupled_index_tables_only_need_whole_blocks() -> None:
    op = _FakeTokamaxOp()
    index_tables = torch.tensor([[0], [1]], dtype=torch.int64)
    # page_size == compress_ratio and an index pool of any page geometry.
    main_pool, _, raw_ring = _pools(page=RATIO)
    index_pool = torch.zeros((7, 1, 2, 128), dtype=torch.bfloat16)
    _bridge(
        op, pools=(main_pool, index_pool, raw_ring), index_block_tables=index_tables
    )
    assert len(op.calls) == 1
    # Still whole compressed blocks per main page: 6 % 4 != 0.
    odd_main = _pools(page=6)[0]
    with pytest.raises(NotImplementedError, match="multiple of compress_ratio"):
        _bridge(
            op, pools=(odd_main, index_pool, raw_ring), index_block_tables=index_tables
        )
    assert len(op.calls) == 1


def _install_fake_tokamax(monkeypatch: pytest.MonkeyPatch, ops: ModuleType) -> None:
    names = ["tokamax", "tokamax.experimental", "tokamax.experimental.torch_tpu"]
    parents = [ModuleType(name) for name in names]
    for parent, child, attr in zip(
        parents, [*parents[1:], ops], ["experimental", "torch_tpu", "ops"], strict=True
    ):
        setattr(parent, attr, child)
    for module in (*parents, ops):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())


def test_load_tokamax_qsa_op(monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as m:
        m.setattr(importlib.util, "find_spec", lambda _name: None)
        assert load_tokamax_qsa_op() is None

    ops = ModuleType("tokamax.experimental.torch_tpu.ops")
    _install_fake_tokamax(monkeypatch, ops)
    assert load_tokamax_qsa_op() is None  # Wheel predates the op.

    op = _FakeTokamaxOp()
    monkeypatch.setattr(ops, "qsa_attention", op, raising=False)
    assert load_tokamax_qsa_op() is op


# ── plan.py: admission matrix ──────────────────────────────────────────────


def _desc(
    *,
    kv_cache_dtype: torch.dtype = torch.bfloat16,
    kv_layout: KVCacheLayout = KVCacheLayout.LBNHC,
    head_dim: int = 256,
    rope_1d_unscaled: bool = True,
    num_speculative_tokens: int = 0,
    sparse: bool = True,
    tokamax_qsa: bool = True,
    compress_ratio: int = RATIO,
    topk_blocks: int = 4,
    prefill_group_size: int = 16,
) -> AttentionDesc:
    return AttentionDesc(
        num_heads=2,
        num_kv_heads=1,
        head_dim=head_dim,
        dtype=torch.bfloat16,
        kv_cache_dtype=kv_cache_dtype,
        kv_layout=kv_layout,
        sparse=sparse,
        tokamax_qsa=tokamax_qsa,
        compress_ratio=compress_ratio,
        topk_blocks=topk_blocks,
        rope_1d_unscaled=rope_1d_unscaled,
        rope_dim=64,
        index_head_dim=128,
        num_speculative_tokens=num_speculative_tokens,
        prefill_group_size=prefill_group_size,
    )


def _runtime(
    *,
    op_available: bool = True,
    has_compact_cache: bool = True,
    main_pool_dtype: torch.dtype = torch.bfloat16,
    page_size: int = 16,
    pool_lane_dim: int = 256,
    ring_size: int = RATIO,
) -> TokamaxQsaRuntime:
    return TokamaxQsaRuntime(
        op_available=op_available,
        has_compact_cache=has_compact_cache,
        main_pool_dtype=main_pool_dtype,
        main_pages=3,
        page_size=page_size,
        pool_lane_dim=pool_lane_dim,
        index_pages=3,
        index_blocks_per_page=page_size // RATIO,
        shared_index_tables=True,
        ring_size=ring_size,
    )


_FP8 = torch.float8_e4m3fn
_FP8_DESC = {"kv_cache_dtype": _FP8}
_FP8_FOLDED = {"main_pool_dtype": _FP8, "pool_lane_dim": 128}
_DECOUPLED = {
    "shared_index_tables": False,
    "index_pages": 7,
    "index_blocks_per_page": 2,
}


@pytest.mark.parametrize(
    ("desc_kw", "runtime_kw", "expected"),
    [
        ({}, {}, True),  # bf16 pool, one lane row per head
        (_FP8_DESC, _FP8_FOLDED, True),  # 4-slot folded fp8
        (_FP8_DESC, {"main_pool_dtype": _FP8, "pool_lane_dim": 256}, False),
        ({"rope_1d_unscaled": False}, {}, False),  # scaled RoPE / M-RoPE
        ({}, {"has_compact_cache": False}, False),
        ({}, {"op_available": False}, False),
        ({"kv_layout": KVCacheLayout.LBHNC}, {}, False),
        ({"head_dim": 192}, {"pool_lane_dim": 192}, False),
        ({"sparse": False}, {}, False),
        ({"kv_cache_dtype": torch.float16}, {"main_pool_dtype": torch.float16}, False),
        ({}, {"main_pool_dtype": _FP8, "pool_lane_dim": 128}, False),  # dtype drift
        ({}, {"page_size": 12}, False),  # not a multiple of 2 * ratio
        ({}, {"ring_size": 6}, False),  # not a multiple of ratio
        ({"num_speculative_tokens": 3}, {}, False),  # ring 4 < align(3 + 3, 4)
        ({"num_speculative_tokens": 3}, {"ring_size": 8}, True),
        ({"num_speculative_tokens": 1}, {}, True),  # ring 4 covers 3 + 1
        # tokamax QsaConfig: opt-in flag, power-of-two compress_ratio <= 512,
        # positive topk_blocks, decode schedule < 2048 steps, group_union limits
        # and (8, 128) int32 tiling, even rope_dim <= D.
        ({"tokamax_qsa": False}, {}, False),
        ({"compress_ratio": 6}, {"page_size": 24, "ring_size": 6}, False),
        ({"compress_ratio": 0}, {}, False),
        ({"compress_ratio": 1024}, {"page_size": 2048, "ring_size": 1024}, False),
        ({"topk_blocks": 0}, {}, False),
        ({"topk_blocks": 895}, {}, True),  # budget 3580: 1792 decode steps < 2048
        ({"topk_blocks": 896}, {}, False),  # budget 3584: 2048 decode steps >= 2048
        ({"prefill_group_size": 32, "topk_blocks": 512}, {}, True),  # 16384 elems
        ({"prefill_group_size": 33}, {}, False),  # > MAX_GROUP_SIZE=32
        ({"prefill_group_size": 32, "topk_blocks": 513}, {}, False),  # > 16384
        ({"rope_dim": 63}, {}, False),
        ({"rope_dim": 130}, {}, False),  # > index_head_dim
        ({"rope_dim": -2}, {}, False),
        ({"rope_dim": 0}, {}, True),  # 0 disables RoPE in tokamax
        # Shared block tables: one index page per main page, page // ratio
        # compressed keys each.
        ({}, {"index_pages": 2}, False),
        ({}, {"index_blocks_per_page": 2}, False),
        ({}, {"page_size": RATIO, "index_blocks_per_page": 1}, False),
        # Decoupled index tables: whole blocks per main page suffice.
        ({}, {**_DECOUPLED, "page_size": RATIO}, True),
        ({}, {**_DECOUPLED, "page_size": 12}, True),
        ({}, {**_DECOUPLED, "page_size": 6}, False),
        ({}, {**_DECOUPLED, "page_size": RATIO, "index_pages": 0}, False),
    ],
)
def test_tokamax_qsa_admission_matrix(
    desc_kw: dict[str, object], runtime_kw: dict[str, object], *, expected: bool
) -> None:
    desc = dataclasses.replace(_desc(), **desc_kw)
    runtime = dataclasses.replace(_runtime(), **runtime_kw)
    assert _tokamax_qsa_supported(desc, runtime) is expected


def test_tokamax_qsa_static_gate_only_checks_configs() -> None:
    assert _tokamax_qsa_static_supported(_desc())
    assert _tokamax_qsa_static_supported(_desc(kv_cache_dtype=_FP8))
    assert not _tokamax_qsa_static_supported(_desc(rope_1d_unscaled=False))
    assert not _tokamax_qsa_static_supported(_desc(sparse=False))
    for ratio in (3, 5, 6, 12):
        assert not _tokamax_qsa_static_supported(_desc(compress_ratio=ratio))
    for ratio in (1, 2, 8, 16):
        assert _tokamax_qsa_static_supported(_desc(compress_ratio=ratio))


@pytest.mark.parametrize(
    ("rope_parameters", "expected"),
    [
        ({"rope_type": "default", "rope_theta": 1e7}, (256, 1e7)),
        (
            {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25},
            (64, 1e7),
        ),
        ({"rope_theta": 10000, "rope_dim": 32}, (32, 10000.0)),
        ({"rope_type": "yarn", "rope_theta": 1e7, "factor": 4.0}, None),
        ({"rope_type": "default", "rope_theta": 1e7, "mrope_section": [1, 1]}, None),
        ({"rope_type": "default"}, None),
        (None, None),
    ],
)
def test_qsa_rope_params(
    rope_parameters: dict[str, object] | None, expected: tuple[int, float] | None
) -> None:
    cfg = cast("Qwen4ExpTextConfig", SimpleNamespace(rope_parameters=rope_parameters))
    assert qsa_rope_params(cfg, 256) == expected


# ── metadata.py: compact cache contract ────────────────────────────────────


def _cache(
    ring_size: int = RATIO,
    *,
    prefill_group_size: int | None = None,
    index_block_tables: torch.Tensor | None = None,
) -> QsaCompactCache:
    return QsaCompactCache(
        index_pool=torch.zeros((3, 2, 2, 128), dtype=torch.bfloat16),
        raw_ring=torch.zeros((2, ring_size, 128), dtype=torch.bfloat16),
        raw_ring_indices=torch.tensor([1, 0], dtype=torch.int32),
        index_block_tables=index_block_tables,
        prefill_group_size=prefill_group_size,
    )


def _patch_forward_context(
    monkeypatch: pytest.MonkeyPatch, attn_metadata: object
) -> None:
    ctx = SimpleNamespace(attn_metadata=attn_metadata)
    monkeypatch.setattr(meta_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(meta_mod, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(attn_mod, "get_forward_context", lambda: ctx)


def test_read_qsa_compact_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    prefix = "model.layers.3.self_attn"
    assert qsa_compact_cache_key(prefix) == prefix + ".qsa_compact_cache"
    monkeypatch.setattr(meta_mod, "is_forward_context_available", lambda: False)
    assert read_qsa_compact_cache(prefix) is None

    cache = _cache()
    _patch_forward_context(monkeypatch, {qsa_compact_cache_key(prefix): cache})
    assert read_qsa_compact_cache(prefix) is cache
    assert read_qsa_compact_cache("model.layers.7.self_attn") is None
    assert cache.index_block_tables is None
    assert cache.prefill_group_size is None

    _patch_forward_context(monkeypatch, {qsa_compact_cache_key(prefix): object()})
    assert read_qsa_compact_cache(prefix) is None
    _patch_forward_context(monkeypatch, None)
    assert read_qsa_compact_cache(prefix) is None


# ── Qwen4ExpAttention / Qwen4ExpQSA: tokamax path vs fallback ──────────────

_PREFIX = "model.layers.0.self_attn"
_T, _HIDDEN, _H, _KVH, _D = 8, 256, 4, 2, 128


class _FakeAttn(torch.nn.Module):
    """Stands in for vLLM ``Attention``: cache, layer name, scales, calls."""

    def __init__(self, kv_cache: torch.Tensor) -> None:
        super().__init__()
        self.kv_cache = kv_cache
        self.layer_name = f"{_PREFIX}.attn"
        self._k_scale_float = 0.25
        self._v_scale_float = 0.5
        self._k_scale = torch.tensor(0.25)
        self._v_scale = torch.tensor(0.5)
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


def _text_config(
    rope_parameters: dict[str, object],
    *,
    head_dim: int = _D,
    indexer_budget: int = 16,
) -> Qwen4ExpTextConfig:
    return Qwen4ExpTextConfig(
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
        indexer_budget=indexer_budget,
        indexer_compress_ratio=RATIO,
        partial_rotary_factor=min(0.5, 128 / head_dim),
        rope_parameters=rope_parameters,
        max_position_embeddings=max(512, indexer_budget + 64),
    )


_DEFAULT_ROPE: dict[str, object] = {
    "rope_type": "default",
    "rope_theta": 1e7,
    "partial_rotary_factor": 0.5,
}
_DEFAULT_ROPE_256: dict[str, object] = {
    "rope_type": "default",
    "rope_theta": 1e7,
    "partial_rotary_factor": 0.25,
}


def _build_layer(
    monkeypatch: pytest.MonkeyPatch,
    op: _FakeTokamaxOp | None,
    *,
    cache_dtype: str = "auto",
    rope_parameters: dict[str, object] | None = None,
    qsa_prefill_group_size: int = 16,
    head_dim: int = _D,
    attn_tokamax_qsa: bool = True,
    num_speculative_tokens: int = 0,
    indexer_budget: int = 16,
    max_model_len: int | None = None,
) -> Qwen4ExpAttention:
    monkeypatch.setattr(attn_mod, "load_tokamax_qsa_op", lambda: op)
    default_rope = _DEFAULT_ROPE if head_dim == _D else _DEFAULT_ROPE_256
    cfg = _text_config(
        default_rope if rope_parameters is None else rope_parameters,
        head_dim=head_dim,
        indexer_budget=indexer_budget,
    )
    cache_cfg = CacheConfig(cache_dtype=cache_dtype, block_size=16)
    monkeypatch.setattr(
        cache_cfg, "get_resolved_kv_cache_layout", lambda: KVCacheLayout.LBNHC
    )
    resolved_max_len = (
        max(64, indexer_budget + 32) if max_model_len is None else max_model_len
    )
    model_cfg = cast(
        "ModelConfig",
        SimpleNamespace(
            dtype=torch.bfloat16,
            max_model_len=resolved_max_len,
            hf_text_config=cfg,
            hf_config=cfg,
        ),
    )
    vllm_cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    if num_speculative_tokens > 0:
        vllm_cfg.speculative_config = cast(
            "SpeculativeConfig",
            SimpleNamespace(
                num_speculative_tokens=num_speculative_tokens,
                enable_adaptive_verification=False,
            ),
        )
    with set_current_vllm_config(vllm_cfg):
        layer = Qwen4ExpAttention(
            cfg,
            model_config=model_cfg,
            cache_config=cache_cfg,
            quant_config=None,
            prefix=_PREFIX,
            attn_tokamax_qsa=attn_tokamax_qsa,
            qsa_prefill_group_size=qsa_prefill_group_size,
        )
    if max_model_len is None:
        assert layer.plan.core_attn is CoreAttn.QSA
        assert layer.indexer is not None
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for param in layer.parameters():
            param.copy_(0.05 * torch.randn(param.shape, generator=generator))
        if layer.indexer is not None:
            layer.indexer.k_layernorm.weight.copy_(torch.linspace(-0.5, 0.5, 128))
    return layer


def _step_metadata(
    raw_ring_indices: torch.Tensor | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        query_start_loc=torch.tensor([0, _T], dtype=torch.int32),
        seq_lens=torch.tensor([_T], dtype=torch.int32),
        block_tables=torch.tensor([1, 2], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
        qsa_raw_ring_indices=(
            torch.tensor([0], dtype=torch.int32)
            if raw_ring_indices is None
            else raw_ring_indices
        ),
    )


def _main_pool(
    dtype: torch.dtype, lanes: int, page: int = 16, *, head_dim: int = _D
) -> torch.Tensor:
    pack = 4 // torch.empty((), dtype=dtype).element_size()
    rows = 2 * _KVH * (head_dim // lanes)
    return torch.zeros((3, page, rows // pack, pack, lanes), dtype=torch.float32).to(
        dtype
    )


def _run(
    monkeypatch: pytest.MonkeyPatch,
    layer: Qwen4ExpAttention,
    main_pool: torch.Tensor,
    cache: QsaCompactCache | None,
    *,
    raw_ring_indices: torch.Tensor | None = None,
) -> tuple[_FakeAttn, torch.Tensor, torch.Tensor, torch.Tensor]:
    fake_attn = _FakeAttn(main_pool)
    monkeypatch.setattr(layer, "attn", fake_attn)
    attn_metadata: dict[str, object] = {
        fake_attn.layer_name: _step_metadata(raw_ring_indices=raw_ring_indices)
    }
    if cache is not None:
        attn_metadata[qsa_compact_cache_key(_PREFIX)] = cache
    _patch_forward_context(monkeypatch, attn_metadata)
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
    assert indexer.tokamax_op is op
    assert (indexer.rope_dim, indexer.rope_theta) == (64, 1e7)
    main_pool = _main_pool(torch.bfloat16, _D)
    cache = _cache()
    fake_attn, out, positions, hidden = _run(monkeypatch, layer, main_pool, cache)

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
    assert args[5] is main_pool
    assert args[6] is cache.index_pool
    assert args[7] is cache.raw_ring
    torch.testing.assert_close(
        args[13], 1.0 + indexer.k_layernorm.weight.float()
    )  # GemmaRMSNorm's (1 + w) as tokamax's multiplicative w
    assert args[12] is None
    assert kwargs["rope_dim"] == 64
    assert kwargs["rope_theta"] == 1e7
    assert kwargs["scale"] == layer.scaling
    assert kwargs["norm_eps"] == indexer.norm_eps
    assert kwargs["compress_ratio"] == RATIO
    assert kwargs["topk_blocks"] == 4
    assert kwargs["prefill_group_size"] == 16
    assert kwargs["k_scale"] is None
    assert kwargs["v_scale"] is None


def test_tokamax_path_folded_fp8_scales_and_group_size(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
) -> None:
    op = _FakeTokamaxOp()
    layer = _build_layer(monkeypatch, op, cache_dtype="fp8", qsa_prefill_group_size=1)
    fake_attn, _, _, _ = _run(
        monkeypatch, layer, _main_pool(torch.float8_e4m3fn, 128), _cache()
    )
    assert fake_attn.calls == 0
    kwargs = op.calls[0][1]
    assert kwargs["k_scale"] == 0.25
    assert kwargs["v_scale"] == 0.5
    assert kwargs["prefill_group_size"] == 1


@pytest.mark.parametrize(
    ("layer_default", "per_call", "expected"),
    [
        (16, 1, 1),  # decode-only step on a grouped-prefill layer
        (16, 4, 4),  # verify step with a smaller group
        (1, 16, 16),
        (16, None, 16),  # no override: layer default
        (4, None, 4),
    ],
)
def test_tokamax_path_per_call_prefill_group_size_override(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
    *,
    layer_default: int,
    per_call: int | None,
    expected: int,
) -> None:
    op = _FakeTokamaxOp()
    layer = _build_layer(monkeypatch, op, qsa_prefill_group_size=layer_default)
    _run(
        monkeypatch,
        layer,
        _main_pool(torch.bfloat16, _D),
        _cache(prefill_group_size=per_call),
    )
    assert op.calls[0][1]["prefill_group_size"] == expected
    assert layer.qsa_prefill_group_size == layer_default


def test_tokamax_path_rejects_non_positive_prefill_group_size(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
) -> None:
    with pytest.raises(ValueError, match="prefill_group_size must be >= 1"):
        _build_layer(monkeypatch, _FakeTokamaxOp(), qsa_prefill_group_size=0)
    op = _FakeTokamaxOp()
    layer = _build_layer(monkeypatch, op)
    with pytest.raises(ValueError, match="prefill_group_size must be >= 1"):
        _run(
            monkeypatch,
            layer,
            _main_pool(torch.bfloat16, _D),
            _cache(prefill_group_size=0),
        )
    assert op.calls == []


def test_tokamax_path_decoupled_index_tables_accept_page_of_one_block(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
) -> None:
    op = _FakeTokamaxOp()
    layer = _build_layer(monkeypatch, op)
    index_tables = torch.tensor([0, 1, 2], dtype=torch.int64)
    fake_attn, _, _, _ = _run(
        monkeypatch,
        layer,
        _main_pool(torch.bfloat16, _D, page=RATIO),
        _cache(index_block_tables=index_tables),
    )
    assert fake_attn.calls == 0
    forwarded = op.calls[0][0][14]
    assert isinstance(forwarded, torch.Tensor)
    assert forwarded.dtype == torch.int32
    torch.testing.assert_close(forwarded, index_tables.to(torch.int32))


@pytest.mark.parametrize("case", ["too_few_index_pages", "blocks_per_page_mismatch"])
def test_tokamax_path_shared_tables_index_pool_mismatch_falls_back(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
    case: str,
) -> None:
    op = _FakeTokamaxOp()
    layer = _build_layer(monkeypatch, op)
    assert layer.indexer is not None
    shape = (2, 2, 2, 128) if case == "too_few_index_pages" else (3, 1, 2, 128)
    cache = dataclasses.replace(
        _cache(), index_pool=torch.zeros(shape, dtype=torch.bfloat16)
    )
    layer.indexer.bind_side_caches(index_pool=cache.index_pool, raw_ring=cache.raw_ring)
    monkeypatch.setattr(
        qsa_mod,
        "qsa_attention",
        lambda **kw: cast("torch.Tensor", kw["dense_out"]).clone(),
    )
    fake_attn, _, _, _ = _run(monkeypatch, layer, _main_pool(torch.bfloat16, _D), cache)
    assert op.calls == []
    assert fake_attn.calls == 1


def test_tokamax_path_empty_pool_returns_zeros(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
) -> None:
    op = _FakeTokamaxOp()
    layer = _build_layer(monkeypatch, op)
    fake_attn, out, _, _ = _run(
        monkeypatch, layer, torch.empty((0,), dtype=torch.bfloat16), _cache()
    )
    assert op.calls == []
    assert fake_attn.calls == 0
    assert tuple(out.shape) == (_T, _HIDDEN)


@pytest.mark.parametrize(
    "case",
    ["no_op", "odd_page", "scaled_rope", "short_ring_mtp"],
)
def test_tokamax_path_falls_back_to_plain_xla(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
    case: str,
) -> None:
    op = _FakeTokamaxOp()
    page = 16
    cache: QsaCompactCache | None = _cache()
    rope = None
    if case == "odd_page":
        page = 12  # Not a multiple of 2 * compress_ratio.
    elif case == "scaled_rope":
        rope = {"rope_type": "linear", "rope_theta": 1e7, "factor": 2.0}
    layer = _build_layer(
        monkeypatch, None if case == "no_op" else op, rope_parameters=rope
    )
    assert layer.indexer is not None
    assert cache is not None
    layer.indexer.bind_side_caches(index_pool=cache.index_pool, raw_ring=cache.raw_ring)
    if case == "short_ring_mtp":
        # K=3 speculative tokens need ring_size >= align_to(3 + 3, 4) = 8.
        monkeypatch.setattr(
            layer,
            "desc",
            dataclasses.replace(layer.desc, num_speculative_tokens=3),
        )
    plain_calls: list[dict[str, object]] = []

    def _plain_qsa(**kwargs: object) -> torch.Tensor:
        plain_calls.append(kwargs)
        return cast("torch.Tensor", kwargs["dense_out"]).clone()

    monkeypatch.setattr(qsa_mod, "qsa_attention", _plain_qsa)
    fake_attn, out, _, _ = _run(
        monkeypatch,
        layer,
        _main_pool(torch.bfloat16, _D, page),
        cache,
    )
    assert op.calls == []
    assert fake_attn.calls == 1  # plain path: self.attn writes KV + dense out
    assert len(plain_calls) == 1
    assert tuple(out.shape) == (_T, _HIDDEN)


@pytest.mark.parametrize("case", ["unbound_side_cache", "odd_page"])
def test_tokamax_path_unfolded_bf16_warns_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
    case: str,
) -> None:
    """Unfolded BF16 QSA warns once and falls back to plain-XLA on mismatch."""
    op = _FakeTokamaxOp()
    layer = _build_layer(monkeypatch, op, cache_dtype="auto")
    assert not layer.kv_fold_active
    assert layer.indexer is not None
    plain_calls: list[dict[str, object]] = []
    warnings: list[tuple[str, tuple[object, ...]]] = []

    def _plain_qsa(**kwargs: object) -> torch.Tensor:
        plain_calls.append(kwargs)
        return cast("torch.Tensor", kwargs["dense_out"]).clone()

    fake_logger = SimpleNamespace(
        warning_once=lambda msg, *args: warnings.append((msg, args))
    )
    monkeypatch.setattr(attn_mod, "init_logger", lambda _name: fake_logger)
    monkeypatch.setattr(qsa_mod, "qsa_attention", _plain_qsa)
    if case == "unbound_side_cache":
        fake_attn = _FakeAttn(_main_pool(torch.bfloat16, _D))
        monkeypatch.setattr(layer, "attn", fake_attn)
        _patch_forward_context(
            monkeypatch,
            {fake_attn.layer_name: _step_metadata(raw_ring_indices=torch.tensor([0]))},
        )
        with pytest.raises(AssertionError, match="bind_side_caches"):
            layer(
                torch.arange(_T, dtype=torch.int64),
                torch.zeros((_T, _HIDDEN), dtype=torch.bfloat16),
            )
        assert op.calls == []
        assert fake_attn.calls == 1
        assert len(warnings) == 1
        assert "compact QSA side caches are not bound" in str(warnings[0][1])
        return

    cache = _cache()
    layer.indexer.bind_side_caches(index_pool=cache.index_pool, raw_ring=cache.raw_ring)
    fake_attn, out, _, _ = _run(
        monkeypatch, layer, _main_pool(torch.bfloat16, _D, page=12), cache=None
    )
    assert op.calls == []
    assert fake_attn.calls == 1
    assert len(plain_calls) == 1
    assert len(warnings) == 1
    assert "page geometry mismatch" in str(warnings[0][1])
    assert tuple(out.shape) == (_T, _HIDDEN)


def test_tokamax_path_uses_runner_bound_side_caches_with_mtp_ring(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
) -> None:
    """Runner-bound index_pool/raw_ring + metadata ring slots run tokamax QSA."""
    op = _FakeTokamaxOp()
    layer = _build_layer(monkeypatch, op, num_speculative_tokens=3)
    assert layer.desc.num_speculative_tokens == 3
    assert layer.indexer is not None
    index_pool = torch.zeros((3, 2, 2, 128), dtype=torch.bfloat16)
    raw_ring = torch.zeros((5, 8, 128), dtype=torch.bfloat16)
    ring_indices = torch.tensor([3, -1], dtype=torch.int32)
    layer.indexer.bind_side_caches(index_pool=index_pool, raw_ring=raw_ring)
    fake_attn, out, _, _ = _run(
        monkeypatch,
        layer,
        _main_pool(torch.bfloat16, _D),
        cache=None,
        raw_ring_indices=ring_indices,
    )
    assert fake_attn.calls == 0
    assert len(op.calls) == 1
    args, _ = op.calls[0]
    assert args[6] is index_pool
    assert args[7] is raw_ring
    assert torch.equal(cast("torch.Tensor", args[15]), ring_indices)
    assert tuple(out.shape) == (_T, _HIDDEN)


def test_tokamax_qsa_registers_folded_fp8_geometry_and_dispatches_mtp(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
) -> None:
    """head_dim=256 FP8 sparse QSA registers folded (4, 128) and runs tokamax."""
    op = _FakeTokamaxOp()
    load_calls = 0

    def _load_once() -> _FakeTokamaxOp:
        nonlocal load_calls
        load_calls += 1
        return op

    monkeypatch.setattr(attn_mod, "load_tokamax_qsa_op", _load_once)
    cfg = _text_config(_DEFAULT_ROPE_256, head_dim=256)
    cache_cfg = CacheConfig(cache_dtype="fp8", block_size=16)
    monkeypatch.setattr(
        cache_cfg, "get_resolved_kv_cache_layout", lambda: KVCacheLayout.LBNHC
    )
    model_cfg = cast(
        "ModelConfig",
        SimpleNamespace(
            dtype=torch.bfloat16, max_model_len=64, hf_text_config=cfg, hf_config=cfg
        ),
    )
    vllm_cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_cfg.speculative_config = cast(
        "SpeculativeConfig",
        SimpleNamespace(num_speculative_tokens=3, enable_adaptive_verification=False),
    )
    with set_current_vllm_config(vllm_cfg):
        layer = Qwen4ExpAttention(
            cfg,
            model_config=model_cfg,
            cache_config=cache_cfg,
            quant_config=None,
            prefix=_PREFIX,
            attn_tokamax_qsa=True,
        )
    assert load_calls == 1
    assert layer.desc.num_speculative_tokens == 3
    assert layer.plan.core_attn is CoreAttn.QSA
    assert layer.plan.kv_cache_geometry == (4, 128)
    assert layer.kv_fold_active
    assert (layer.attn.num_heads, layer.attn.num_kv_heads, layer.attn.head_size) == (
        8,
        4,
        128,
    )
    assert layer.indexer is not None
    assert layer.indexer.tokamax_op is op

    # Real step with MTP K=3 ring and folded 128-lane pool runs tokamax directly.
    main_pool = _main_pool(torch.float8_e4m3fn, 128, head_dim=256)
    assert main_pool.shape == (3, 16, 2, 4, 128)
    index_pool = torch.zeros((3, 2, 2, 128), dtype=torch.bfloat16)
    raw_ring = torch.zeros((5, 8, 128), dtype=torch.bfloat16)
    ring_indices = torch.tensor([2, -1], dtype=torch.int32)
    layer.indexer.bind_side_caches(index_pool=index_pool, raw_ring=raw_ring)
    fake_attn, out, _, _ = _run(
        monkeypatch,
        layer,
        main_pool,
        cache=None,
        raw_ring_indices=ring_indices,
    )
    assert fake_attn.calls == 0
    assert len(op.calls) == 1
    args, kwargs = op.calls[0]
    assert tuple(cast("torch.Tensor", args[0]).shape) == (_T, _H, 256)
    assert tuple(cast("torch.Tensor", args[1]).shape) == (_T, _KVH, 256)
    assert tuple(cast("torch.Tensor", args[2]).shape) == (_T, _KVH, 256)
    assert args[5] is main_pool
    assert args[6] is index_pool
    assert args[7] is raw_ring
    assert kwargs["k_scale"] == 0.25
    assert kwargs["v_scale"] == 0.5
    assert tuple(out.shape) == (_T, _HIDDEN)


def test_tokamax_qsa_folded_fp8_empty_pool_warmup_returns_zeros(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
) -> None:
    """Profiling/warmup before KV and side caches are bound returns zeros."""
    op = _FakeTokamaxOp()
    layer = _build_layer(monkeypatch, op, cache_dtype="fp8", head_dim=256)
    assert layer.kv_fold_active
    assert layer.indexer is not None
    assert layer.indexer.raw_ring.numel() == 0
    fake_attn, warmup_out, _, _ = _run(
        monkeypatch,
        layer,
        torch.empty((0,), dtype=torch.float8_e4m3fn),
        cache=None,
    )
    assert op.calls == []
    assert fake_attn.calls == 0
    assert tuple(warmup_out.shape) == (_T, _HIDDEN)


@pytest.mark.parametrize(
    (
        "attn_tokamax_qsa",
        "op_present",
        "cache_dtype",
        "rope",
        "indexer_budget",
    ),
    [
        (False, True, "fp8", None, 16),
        (True, False, "fp8", None, 16),
        (True, True, "auto", None, 16),
        (True, True, "fp8_e5m2", None, 16),
        (
            True,
            True,
            "fp8",
            {"rope_type": "linear", "rope_theta": 1e7, "factor": 2.0},
            16,
        ),
        # Budget 3584 -> topk_blocks=896 -> 2048 decode schedule steps (>= 2048).
        (True, True, "fp8", None, 3584),
    ],
)
def test_tokamax_qsa_stays_unfolded_when_folding_prerequisite_missing(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
    *,
    attn_tokamax_qsa: bool,
    op_present: bool,
    cache_dtype: str,
    rope: dict[str, object] | None,
    indexer_budget: int,
) -> None:
    layer = _build_layer(
        monkeypatch,
        _FakeTokamaxOp() if op_present else None,
        cache_dtype=cache_dtype,
        rope_parameters=rope,
        head_dim=256,
        attn_tokamax_qsa=attn_tokamax_qsa,
        indexer_budget=indexer_budget,
    )
    assert layer.plan.kv_cache_geometry is None
    assert not layer.kv_fold_active
    assert (layer.attn.num_kv_heads, layer.attn.head_size) == (_KVH, 256)
    if cache_dtype == "fp8" and (
        not attn_tokamax_qsa
        or not op_present
        or rope is not None
        or indexer_budget >= 3584
    ):
        assert layer.indexer is not None
        assert layer.indexer.tokamax_op is None


def test_tokamax_qsa_opt_in_default_skips_op_load(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
) -> None:
    """Default attn_tokamax_qsa=False never imports tokamax or emits warnings."""
    op_calls = 0
    warnings: list[tuple[object, ...]] = []

    def _fail_op() -> None:
        nonlocal op_calls
        op_calls += 1

    monkeypatch.setattr(attn_mod, "load_tokamax_qsa_op", _fail_op)
    monkeypatch.setattr(
        attn_mod,
        "init_logger",
        lambda _name: SimpleNamespace(warning_once=lambda *args: warnings.append(args)),
    )
    cfg = _text_config(_DEFAULT_ROPE_256, head_dim=256)
    cache_cfg = CacheConfig(cache_dtype="fp8", block_size=16)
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
        )
    assert op_calls == 0
    assert warnings == []
    assert not layer.kv_fold_active
    assert layer.indexer is not None
    assert layer.indexer.tokamax_op is None


@pytest.mark.parametrize(
    ("case", "expected_match"),
    [
        ("no_op", "op is unavailable"),
        ("schedule_overflow", "decode schedule needs"),
        ("group_size_overflow", "prefill_group_size=33"),
        ("dense_layer", "core_attn=rpa_v3"),
    ],
)
def test_tokamax_qsa_opt_in_warns_on_init_fallback(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
    case: str,
    expected_match: str,
) -> None:
    """Opt-in tpu_attn_tokamax_qsa=True logs warning_once when it falls back."""
    warnings: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        attn_mod,
        "init_logger",
        lambda _name: SimpleNamespace(warning_once=lambda *args: warnings.append(args)),
    )
    op = None if case == "no_op" else _FakeTokamaxOp()
    layer = _build_layer(
        monkeypatch,
        op,
        cache_dtype="fp8",
        head_dim=256,
        attn_tokamax_qsa=True,
        indexer_budget=3584 if case == "schedule_overflow" else 16,
        qsa_prefill_group_size=33 if case == "group_size_overflow" else 16,
        max_model_len=16 if case == "dense_layer" else None,
    )
    assert not layer.kv_fold_active
    assert len(warnings) == 1
    fmt, *fmt_args = warnings[0]
    msg = str(fmt) % tuple(fmt_args)
    assert "tpu_attn_tokamax_qsa" in msg
    assert expected_match in msg


@pytest.mark.parametrize(
    ("case", "expected_match"),
    [
        ("unbound_side_cache", "compact QSA side caches"),
        ("odd_page", "page geometry mismatch"),
        ("short_ring_mtp", "raw_ring length"),
        ("unfolded_pool_256", "main KV pool layout mismatch"),
        ("too_few_index_pages", "page geometry mismatch"),
        ("missing_metadata", "missing attention metadata"),
    ],
)
def test_folded_fp8_qsa_fails_fast_without_plain_xla_fallback(
    monkeypatch: pytest.MonkeyPatch,
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
    case: str,
    expected_match: str,
) -> None:
    """Folded FP8 QSA raises RuntimeError instead of calling plain-XLA/RPA v3."""
    op = _FakeTokamaxOp()
    layer = _build_layer(monkeypatch, op, cache_dtype="fp8", head_dim=256)
    assert layer.kv_fold_active
    assert layer.indexer is not None

    page = 12 if case == "odd_page" else 16
    lanes = 256 if case == "unfolded_pool_256" else 128
    main_pool = _main_pool(torch.float8_e4m3fn, lanes, page=page, head_dim=256)

    if case != "unbound_side_cache":
        idx_pages = 2 if case == "too_few_index_pages" else 3
        layer.indexer.bind_side_caches(
            index_pool=torch.zeros((idx_pages, 2, 2, 128), dtype=torch.bfloat16),
            raw_ring=torch.zeros((2, RATIO, 128), dtype=torch.bfloat16),
        )
    if case == "short_ring_mtp":
        monkeypatch.setattr(
            layer,
            "desc",
            dataclasses.replace(layer.desc, num_speculative_tokens=3),
        )

    plain_calls: list[object] = []
    monkeypatch.setattr(
        qsa_mod,
        "qsa_attention",
        lambda **kw: plain_calls.append(kw) or cast("torch.Tensor", kw["dense_out"]),
    )
    fake_attn = _FakeAttn(main_pool)
    monkeypatch.setattr(layer, "attn", fake_attn)
    attn_md: dict[str, object] = (
        {} if case == "missing_metadata" else {fake_attn.layer_name: _step_metadata()}
    )
    _patch_forward_context(monkeypatch, attn_md)

    with pytest.raises(RuntimeError, match=f"lane-folded.*{expected_match}"):
        layer(
            torch.arange(_T, dtype=torch.int64),
            torch.zeros((_T, _HIDDEN), dtype=torch.bfloat16),
        )
    assert op.calls == []
    assert fake_attn.calls == 0
    assert plain_calls == []


# ── Math contract: HF/qwen4_exp semantics vs tokamax's QSA math ────────────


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
    """(1 + w) norm, theta RoPE on head_dim * factor dims, 1/sqrt(D) weights."""
    monkeypatch.setattr(vllm_rope, "_ROPE_DICT", {})
    head_dim, theta, eps = 256, 1e7, 1e-6
    params: dict[str, object] = {
        "rope_type": "default",
        "rope_theta": theta,
        "partial_rotary_factor": partial_rotary_factor,
    }
    cfg = cast("Qwen4ExpTextConfig", SimpleNamespace(rope_parameters=params))
    rope = qsa_rope_params(cfg, head_dim)
    assert rope is not None
    rope_dim, rope_theta = rope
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
    cos_sin = cast("torch.Tensor", rotary.cos_sin_cache).float()
    assert rope_dim == cos_sin.shape[-1]

    # HF / qwen4_exp: GemmaRMSNorm(mean) then RoPE at each block's first token.
    starts = torch.arange(num_blocks) * RATIO
    pooled = raw.view(num_blocks, RATIO, -1).mean(1)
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
    """Same contract against tokamax's own index-cache helpers, when shipped."""
    update = pytest.importorskip("tokamax._src.ops.experimental.qsa.index_cache.update")
    jnp = pytest.importorskip("jax.numpy")
    inputs = _contract_inputs()
    raw, w = inputs["raw"], inputs["w"]
    pooled = raw.view(-1, RATIO, raw.shape[-1]).mean(1)
    starts = torch.arange(pooled.shape[0]) * RATIO
    rope_dim, theta, eps = 64, 1e7, 1e-6
    tk = update.apply_rope(
        update.rms_norm(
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
