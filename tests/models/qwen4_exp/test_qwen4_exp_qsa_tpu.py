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
"""Single-layer TPU parity of Qwen4ExpAttention's tokamax QSA path.

A real sparse ``Qwen4ExpAttention`` on ``CoreAttn.TOKAMAX_QSA`` runs prefill,
decode and verify-shaped steps on donated synthetic pools: a main KV pool and
side caches bound with ``bind_side_caches``, with 0-based
``qsa_raw_ring_indices`` as the runner sets them. Its core attention output is
compared with tokamax's
float32 QSA reference over the full key history, eagerly and under
``torch.compile``. The plan rejects 8-bit KV with head_dim > 128 until sparse
layers register the folded page, so the folded fp8 cases bind a lane-folded
pool to a layer planned for bf16 KV; dispatch and ``forward_tokamax`` are
dtype-agnostic and pass Python-float K/V scales for an 8-bit pool. A direct
adapter test checks that a ``NO_RING_SLOT`` row never writes the raw ring.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import vllm.model_executor.layers.linear as vllm_linear
import vllm.model_executor.layers.rotary_embedding as vllm_rope
import vllm.model_executor.parameter as vllm_parameter
from jax.experimental.pallas import tpu as pltpu
from tokamax._src.ops.experimental.qsa import reference as tk_reference
from tokamax._src.ops.experimental.qsa.common import config as tk_config
from transformers import Qwen4ExpTextConfig
from vllm.config import CacheConfig, DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.forward_context import set_forward_context
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.models.qwen4_exp.adapter.qsa import tokamax_qsa_attention
from vllm_torchtpu.models.qwen4_exp.layers.attention import Qwen4ExpAttention
from vllm_torchtpu.models.qwen4_exp.layers.attention import attention as attn_mod
from vllm_torchtpu.models.qwen4_exp.layers.attention.plan import CoreAttn
from vllm_torchtpu.runner.kv_cache_qsa import NO_RING_SLOT

if TYPE_CHECKING:
    from collections.abc import Iterator

    from vllm.config import ModelConfig

pytestmark = pytest.mark.tpu_test

_PREFIX = "model.layers.0.self_attn"
_HIDDEN = 256
_NUM_Q_HEADS = 4
_NUM_KV_HEADS = 1
_HEAD_DIM = 256
_INDEX_HEADS = 4
_INDEX_DIM = 128
_RATIO = 4
_BUDGET = 16  # topk_blocks = 4, dense_kv_limit = 4 * 4 + 4 - 1 = 19.
_ROPE: dict[str, object] = {
    "rope_type": "default",
    "rope_theta": 1e7,
    "partial_rotary_factor": 0.25,  # rope_dim = 64.
}
_PAGE = 16
_PAGES_PER_SEQ = 4  # Up to 64 tokens per request.
_MAX_NUM_SEQS = 3  # Two live requests and one padding slot.
_NUM_PAGES = _MAX_NUM_SEQS * _PAGES_PER_SEQ + 2
_RING_SIZE = 8  # The open block plus up to three verify tokens.
_NUM_RING_SLOTS = 5
# Shuffled ring slots; the padding request slot has none.
_RING_INDICES = (3, 1, NO_RING_SLOT)
_K_SCALE = 0.05
_V_SCALE = 0.03
_FP8_MAX = 448.0
# Steps as (q_len of request 0, q_len of request 1, padded token rows,
# request_distribution as vLLM serving sets it). Both prefills (32 and 20
# tokens) already exceed dense_kv_limit = 19, so every step selects top-k.
_STEPS = (
    (32, 20, 56, (0, 0, 2)),  # prefill
    (1, 1, 8, (2, 2, 2)),  # decode
    (1, 1, 8, (2, 2, 2)),  # decode
    (4, 4, 8, (0, 2, 2)),  # verify-shaped (q_len = 4)
)


class _NoCallAttn(torch.nn.Module):
    """Stands in for vLLM ``Attention``: holds the pool, never runs."""

    def __init__(self, kv_cache: torch.Tensor) -> None:
        super().__init__()
        self.kv_cache = kv_cache
        self.layer_name = f"{_PREFIX}.attn"
        self._k_scale_float = _K_SCALE
        self._v_scale_float = _V_SCALE
        self._k_scale = torch.tensor(_K_SCALE)
        self._v_scale = torch.tensor(_V_SCALE)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        del q, k, v
        raise AssertionError("tokamax QSA writes the main KV pool itself.")


@dataclass
class _History:
    """Full per-request K/V/indexer-key history for the float32 reference."""

    k: list[list[np.ndarray]] = field(default_factory=lambda: [[], []])
    v: list[list[np.ndarray]] = field(default_factory=lambda: [[], []])
    index_k: list[list[np.ndarray]] = field(default_factory=lambda: [[], []])


@pytest.fixture
def tpu_gen7() -> None:
    if jax.default_backend() != "tpu":
        pytest.skip("tokamax QSA needs a TPU backend.")
    if pltpu.get_tpu_info().generation < 7:  # pyrefly: ignore[missing-attribute]
        pytest.skip("tokamax QSA is supported on TPU generation 7+.")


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


def _vllm_config() -> VllmConfig:
    return VllmConfig(device_config=DeviceConfig(device="cpu"))


def _build_layer(group_size: int, device: torch.device) -> Qwen4ExpAttention:
    cfg = Qwen4ExpTextConfig(
        vocab_size=512,
        hidden_size=_HIDDEN,
        num_hidden_layers=1,
        layer_types=["indexed_attention"],
        num_attention_heads=_NUM_Q_HEADS,
        num_key_value_heads=_NUM_KV_HEADS,
        head_dim=_HEAD_DIM,
        indexer_n_heads=_INDEX_HEADS,
        indexer_kv_heads=1,
        indexer_head_dim=_INDEX_DIM,
        indexer_budget=_BUDGET,
        indexer_compress_ratio=_RATIO,
        rope_parameters=_ROPE,
        max_position_embeddings=512,
    )
    cache_cfg = CacheConfig(cache_dtype="auto", block_size=_PAGE)
    cache_cfg.get_resolved_kv_cache_layout = (  # pyrefly: ignore[bad-assignment]
        lambda: KVCacheLayout.LBNHC
    )
    model_cfg = cast(
        "ModelConfig",
        SimpleNamespace(
            dtype=torch.bfloat16, max_model_len=128, hf_text_config=cfg, hf_config=cfg
        ),
    )
    with set_current_vllm_config(_vllm_config()):
        layer = Qwen4ExpAttention(
            cfg,
            model_config=model_cfg,
            cache_config=cache_cfg,
            quant_config=None,
            prefix=_PREFIX,
            attn_tokamax_qsa=True,
            qsa_prefill_group_size=group_size,
        )
    assert layer.plan.core_attn is CoreAttn.TOKAMAX_QSA
    assert layer.indexer is not None
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for param in layer.parameters():
            param.copy_(0.05 * torch.randn(param.shape, generator=generator))
        layer.indexer.k_layernorm.weight.copy_(torch.linspace(-0.3, 0.3, _INDEX_DIM))
    return layer.to(device)


def _main_pool_shape(fp8: bool) -> tuple[int, ...]:
    # HEAD_ALONG_SUBLANE: bf16 keeps one 256-lane row per K/V head; fp8 folds
    # each head into two 128-lane rows, filling all four 8-bit sublane slots.
    if fp8:
        return (_NUM_PAGES, _PAGE, 1, 4, 128)
    return (_NUM_PAGES, _PAGE, 1, 2, _HEAD_DIM)


def _block_tables() -> np.ndarray:
    tables = np.random.default_rng(1).permutation(_NUM_PAGES)
    return tables[: _MAX_NUM_SEQS * _PAGES_PER_SEQ].astype(np.int32)


def _dequant(x: torch.Tensor, scale: float) -> np.ndarray:
    """What an 8-bit pool holds for ``x``, read back as float32."""
    q = torch.clamp(x.float() / scale, -_FP8_MAX, _FP8_MAX)
    return (q.to(torch.float8_e4m3fn).float() * scale).cpu().numpy()


@dataclass
class _Step:
    positions: torch.Tensor
    hidden: torch.Tensor
    seq_lens: np.ndarray
    query_start_loc: np.ndarray
    distribution: tuple[int, int, int]
    num_real: int


def _make_steps(device: torch.device) -> list[_Step]:
    rng = np.random.default_rng(2)
    computed = [0, 0]  # Both requests start empty.
    steps = []
    for q0, q1, rows, distribution in _STEPS:
        q_lens = [q0, q1]
        positions = np.zeros(rows, np.int64)
        offset = 0
        for req, q_len in enumerate(q_lens):
            positions[offset : offset + q_len] = np.arange(
                computed[req], computed[req] + q_len
            )
            offset += q_len
        seq_lens = np.array([computed[0] + q0, computed[1] + q1, 0], np.int32)
        qsl = np.array([0, q0, q0 + q1, q0 + q1], np.int32)
        hidden = rng.normal(size=(rows, _HIDDEN)).astype(np.float32)
        steps.append(
            _Step(
                positions=torch.from_numpy(positions).to(device),
                hidden=torch.from_numpy(hidden).to(torch.bfloat16).to(device),
                seq_lens=seq_lens,
                query_start_loc=qsl,
                distribution=distribution,
                num_real=q0 + q1,
            )
        )
        computed = [computed[0] + q0, computed[1] + q1]
    return steps


def _metadata(step: _Step, device: torch.device) -> SimpleNamespace:
    return SimpleNamespace(
        query_start_loc=torch.from_numpy(step.query_start_loc).to(device),
        seq_lens=torch.from_numpy(step.seq_lens).to(device),
        block_tables=torch.from_numpy(_block_tables()).to(device),
        request_distribution=torch.tensor(step.distribution, dtype=torch.int32).to(
            device
        ),
        qsa_raw_ring_indices=torch.tensor(_RING_INDICES, dtype=torch.int32).to(device),
    )


def _pools(
    fp8: bool, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(main_pool, index_pool, raw_ring), shaped as QsaSideCaches allocates."""
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    main_pool = torch.zeros(_main_pool_shape(fp8), dtype=torch.float32).to(dtype)
    index_pool = torch.zeros(
        (_NUM_PAGES, _PAGE // _RATIO // 2, 2, _INDEX_DIM), dtype=torch.bfloat16
    )
    raw_ring = torch.zeros(
        (_NUM_RING_SLOTS, _RING_SIZE, _INDEX_DIM), dtype=torch.bfloat16
    )
    return main_pool.to(device), index_pool.to(device), raw_ring.to(device)


def _record_history(
    layer: Qwen4ExpAttention, step: _Step, history: _History, *, fp8: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Appends this step's K/V/indexer keys; returns (q, index_q) as float32."""
    assert layer.indexer is not None
    with torch.no_grad():
        q, kv, _gate = layer._qkv_proj(step.positions, step.hidden)
        assert isinstance(kv, tuple)
        index_q, index_k = layer.indexer._index_qk(step.hidden)
    k, v = kv
    k_np = _dequant(k, _K_SCALE) if fp8 else k.float().cpu().numpy()
    v_np = _dequant(v, _V_SCALE) if fp8 else v.float().cpu().numpy()
    index_k_np = index_k.to(torch.bfloat16).float().cpu().numpy()
    qsl = step.query_start_loc
    for req in range(2):
        rows = slice(int(qsl[req]), int(qsl[req + 1]))
        history.k[req].append(k_np[rows])
        history.v[req].append(v_np[rows])
        history.index_k[req].append(index_k_np[rows])
    return q.float().cpu().numpy(), index_q.float().cpu().numpy()


def _reference(
    layer: Qwen4ExpAttention,
    step: _Step,
    history: _History,
    q: np.ndarray,
    index_q: np.ndarray,
) -> np.ndarray:
    """tokamax's float32 QSA reference over the full key history."""
    assert layer.indexer is not None
    max_len = _PAGES_PER_SEQ * _PAGE

    def stack(parts: list[list[np.ndarray]], width: tuple[int, ...]) -> np.ndarray:
        out = np.zeros((_MAX_NUM_SEQS, max_len, *width), np.float32)
        for req in range(2):
            if parts[req]:
                seq = np.concatenate(parts[req], axis=0)
                out[req, : seq.shape[0]] = seq
        return out

    config = tk_config.QsaConfig(
        num_q_heads=_NUM_Q_HEADS,
        num_kv_heads=_NUM_KV_HEADS,
        head_dim=_HEAD_DIM,
        index_num_heads=_INDEX_HEADS,
        index_head_dim=_INDEX_DIM,
        compress_ratio=_RATIO,
        topk_blocks=_BUDGET // _RATIO,
        rope_dim=layer.indexer.rope_dim,
        rope_theta=layer.indexer.rope_theta,
        scale=layer.scaling,
        norm_eps=layer.indexer.norm_eps,
    )
    with torch.no_grad():
        norm_weight = layer.indexer.index_norm_weight().cpu().numpy()
    out = tk_reference.qsa_reference(
        jnp.asarray(q),
        jnp.asarray(index_q),
        jnp.asarray(stack(history.k, (_NUM_KV_HEADS, _HEAD_DIM))),
        jnp.asarray(stack(history.v, (_NUM_KV_HEADS, _HEAD_DIM))),
        jnp.asarray(stack(history.index_k, (_INDEX_DIM,))),
        jnp.asarray(step.seq_lens),
        jnp.asarray(step.query_start_loc),
        num_seqs=2,
        index_norm_weight=jnp.asarray(norm_weight),
        config=config,
    )
    return np.asarray(out)[: step.num_real]


def _run_steps(
    layer: Qwen4ExpAttention,
    *,
    fp8: bool,
    compiled: bool,
    device: torch.device,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Runs every step on one set of donated pools.

    Returns per-step layer outputs, per-step core attention outputs (eager
    only, else empty) and the final ``(main_pool, index_pool, raw_ring)``.
    """
    main_pool, index_pool, raw_ring = _pools(fp8, device)
    layer.attn = _NoCallAttn(main_pool)
    assert layer.indexer is not None
    layer.indexer.bind_side_caches(index_pool=index_pool, raw_ring=raw_ring)
    pools = [main_pool, index_pool, raw_ring]
    ptrs = [t.data_ptr() for t in pools]
    core_outs: list[torch.Tensor] = []
    if not compiled:
        forward_tokamax = layer.indexer.forward_tokamax

        def _capture(**kwargs: object) -> torch.Tensor:
            out = forward_tokamax(**kwargs)  # pyrefly: ignore[bad-argument-type]
            core_outs.append(out.detach().clone())
            return out

        layer.indexer.forward_tokamax = _capture  # pyrefly: ignore[bad-assignment]
    run = (
        torch.compile(layer, backend="tpu", fullgraph=True, dynamic=False)
        if compiled
        else layer
    )
    outs = []
    for step in _make_steps(device):
        attn_metadata = {layer.attn.layer_name: _metadata(step, device)}
        with set_forward_context(attn_metadata, _vllm_config()), torch.no_grad():
            outs.append(run(step.positions, step.hidden).detach().clone())
    # Donated pools were written back in place, not replaced.
    assert layer.indexer.index_pool is index_pool
    assert layer.indexer.raw_ring is raw_ring
    assert [t.data_ptr() for t in pools] == ptrs
    return outs, core_outs, pools


@pytest.mark.parametrize("group_size", [1, 16], ids=["group1", "group16"])
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "folded_fp8"])
def test_tokamax_qsa_layer_matches_float32_reference(
    tpu_gen7: None,  # noqa: ARG001
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
    *,
    fp8: bool,
    group_size: int,
) -> None:
    device = torch.device("tpu")
    layer = _build_layer(group_size, device)
    history = _History()
    expected = []
    for step in _make_steps(device):
        q, index_q = _record_history(layer, step, history, fp8=fp8)
        expected.append(_reference(layer, step, history, q, index_q))

    _, core_outs, pools = _run_steps(layer, fp8=fp8, compiled=False, device=device)
    tol = 6e-2 if fp8 else 3e-2
    for got, want, step in zip(core_outs, expected, _make_steps(device), strict=True):
        np.testing.assert_allclose(
            got[: step.num_real].float().cpu().numpy(), want, rtol=tol, atol=tol
        )
    main_pool, index_pool, raw_ring = pools
    # Every pool received this run's writes.
    assert main_pool.float().abs().sum().item() > 0
    assert index_pool.float().abs().sum().item() > 0
    assert raw_ring.float().abs().sum().item() > 0
    # Ring slots of the live requests were written; the spares were not.
    ring_rows = raw_ring.float().abs().sum(dim=(1, 2)).cpu().numpy()
    live = [slot for slot in _RING_INDICES if slot >= 0]
    assert all(ring_rows[slot] > 0 for slot in live)
    assert all(
        ring_rows[slot] == 0 for slot in range(_NUM_RING_SLOTS) if slot not in live
    )


@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "folded_fp8"])
def test_tokamax_qsa_layer_compiled_matches_eager(
    tpu_gen7: None,  # noqa: ARG001
    single_rank: None,  # noqa: ARG001
    bf16_default: None,  # noqa: ARG001
    *,
    fp8: bool,
) -> None:
    device = torch.device("tpu")
    layer = _build_layer(16, device)
    eager_outs, _, eager_pools = _run_steps(
        layer, fp8=fp8, compiled=False, device=device
    )
    layer = _build_layer(16, device)
    compiled_outs, _, compiled_pools = _run_steps(
        layer, fp8=fp8, compiled=True, device=device
    )
    for got, want in zip(compiled_outs, eager_outs, strict=True):
        torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)
    for got, want in zip(compiled_pools, eager_pools, strict=True):
        torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)


def test_tokamax_qsa_no_ring_slot_does_not_overwrite_last_slot(
    tpu_gen7: None,  # noqa: ARG001
) -> None:
    """A NO_RING_SLOT row drops its ring write.

    It must neither wrap to slot ``num_ring_slots - 1`` nor alias the slot of
    row 0, so the whole ring changes only where the live request writes.
    """
    device = torch.device("tpu")
    num_ring_slots, ring_size, live_slot = 4, 2 * _RATIO, 1
    main_pool = torch.zeros((4, _PAGE, 1, 2, _HEAD_DIM), dtype=torch.bfloat16)
    index_pool = torch.zeros(
        (4, _PAGE // _RATIO // 2, 2, _INDEX_DIM), dtype=torch.bfloat16
    )
    ring_before = torch.zeros(
        (num_ring_slots, ring_size, _INDEX_DIM), dtype=torch.bfloat16
    )
    ring_before[num_ring_slots - 1] = 7.5  # Sentinel in the last slot.
    raw_ring = ring_before.to(device)
    # Row 0: live request in slot 1 with index key 3.0. Row 1: padding with
    # NO_RING_SLOT and a distinct index key 5.0 that would expose aliasing.
    index_k = torch.stack(
        [torch.full((_INDEX_DIM,), value, dtype=torch.bfloat16) for value in (3, 5)]
    )

    def tpu(*shape: int) -> torch.Tensor:
        return torch.ones(shape, dtype=torch.bfloat16, device=device)

    def i32(*values: int) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device=device)

    tokamax_qsa_attention(
        q=tpu(2, 2, _HEAD_DIM),
        k=tpu(2, 1, _HEAD_DIM),
        v=tpu(2, 1, _HEAD_DIM),
        index_q=tpu(2, _INDEX_HEADS, _INDEX_DIM),
        index_k=index_k.to(device),
        main_pool=main_pool.to(device),
        index_pool=index_pool.to(device),
        raw_ring=raw_ring,
        seq_lens=i32(1, 1),
        query_start_loc=i32(0, 1, 2),
        block_tables=i32(1, 0, 0, 0),
        distribution=i32(2, 2, 2),
        index_norm_weight=torch.ones(_INDEX_DIM, device=device),
        index_block_tables=None,
        raw_ring_indices=i32(live_slot, NO_RING_SLOT),
        compress_ratio=_RATIO,
        topk_blocks=_BUDGET // _RATIO,
        rope_dim=64,
        rope_theta=1e7,
        scale=_HEAD_DIM**-0.5,
        norm_eps=1e-6,
        prefill_group_size=1,
        k_scale=None,
        v_scale=None,
    )
    expected = ring_before.clone()
    expected[live_slot, 0] = 3.0  # The live request's first raw key.
    assert torch.equal(raw_ring.cpu(), expected)
