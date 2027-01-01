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
"""CPU and TPU unit tests for GLM-Loop Dual-Bank MLA ops and adapter."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, sentinel

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn as nn
from jax.experimental import shard_map
from jax.sharding import PartitionSpec as P
from vllm.v1.kv_cache_interface import KVCacheTensor

from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME
from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    KVCacheLayout as SparseKVCacheLayout,
)
from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    KVCacheType,
    SparseMLAKVCacheSpec,
)
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla_kernel
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import VllmTPUMLAAttention
from vllm_torchtpu.layers.core.attention_interface import (
    sparse_mla_cache_partition_spec,
    sparse_mla_write_kv_shard,
)
from vllm_torchtpu.models.glm_loop.adapter import dual_bank_mla as dual_bank_adapter
from vllm_torchtpu.models.glm_loop.adapter.dual_bank_mla import (
    GlmLoopDualBankMLAAttention,
    merge_attn_lse_pair,
    merge_rank0_window_lse,
)
from vllm_torchtpu.models.glm_loop.ops import dual_bank_mla as dual_bank_ops
from vllm_torchtpu.models.glm_loop.ops.dual_bank_mla import (
    build_causal_window_indices,
    dual_bank_prefix_read_lse,
    dual_bank_window_lse,
)
from vllm_torchtpu.runner.kv_cache_manager import _resolve_attention_regions


def _glm_loop_imports(path: Path, package: str) -> set[str]:
    """Return every ``vllm_torchtpu.models.glm_loop.*`` module imported by ``path``.

    Resolves both absolute and relative imports so ``from ..adapter import ...``
    cannot bypass tiering checks.
    """
    tree = ast.parse(path.read_text())
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("vllm_torchtpu.models.glm_loop"):
                    found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base = package.split(".")
                resolved_parts = base[: len(base) - (node.level - 1)]
                if node.module:
                    resolved_parts.append(node.module)
                resolved = ".".join(resolved_parts)
                if resolved.startswith("vllm_torchtpu.models.glm_loop"):
                    found.add(resolved)
                    for alias in node.names:
                        found.add(f"{resolved}.{alias.name}")
            elif node.module and node.module.startswith(
                "vllm_torchtpu.models.glm_loop"
            ):
                found.add(node.module)
    return found


def test_dual_bank_tiering_import_boundaries() -> None:
    """Enforce one-way tiering: ops/ has no model imports; adapter/ only uses ops/."""
    assert dual_bank_ops.__file__ is not None
    assert dual_bank_adapter.__file__ is not None
    ops_path = Path(dual_bank_ops.__file__).resolve()
    adapter_path = Path(dual_bank_adapter.__file__).resolve()

    assert _glm_loop_imports(ops_path, "vllm_torchtpu.models.glm_loop.ops") == set()
    adapter_imports = _glm_loop_imports(
        adapter_path, "vllm_torchtpu.models.glm_loop.adapter"
    )
    assert adapter_imports <= {"vllm_torchtpu.models.glm_loop.ops.dual_bank_mla"}


def test_build_causal_window_indices() -> None:
    """Verify causal window indices across prefill, decode, and padding rows."""
    # Seq 0: 3 new tokens ending at seq_len=3 (positions 0, 1, 2)
    # Seq 1: 1 decode token ending at seq_len=6 (position 5)
    # Token 4..5: padding rows
    seq_lens = jnp.array([3, 6], dtype=jnp.int32)
    query_start_loc = jnp.array([0, 3, 4], dtype=jnp.int32)
    idx = np.asarray(
        build_causal_window_indices(
            num_tokens=6,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            window_size=4,
            num_seqs=2,
        )
    )
    expected = np.array(
        [
            [0, -1, -1, -1],
            [1, 0, -1, -1],
            [2, 1, 0, -1],
            [5, 4, 3, 2],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
        ],
        dtype=np.int32,
    )
    np.testing.assert_array_equal(idx, expected)


def test_dual_bank_lse_merge_and_dcp2_rank0_equivalence() -> None:
    """Verify Dual-Bank LSE merge (with overlapping tokens) and DCP2 rank-0 merge."""
    rng = np.random.default_rng(2026)
    T, H, D, V = 6, 8, 32, 24
    scale = D**-0.5
    q = rng.standard_normal((T, H, D)).astype(np.float32)
    k_p0 = rng.standard_normal((T, 6, D)).astype(np.float32)
    v_p0 = rng.standard_normal((T, 6, V)).astype(np.float32)
    k_p1 = rng.standard_normal((T, 6, D)).astype(np.float32)
    v_p1 = rng.standard_normal((T, 6, V)).astype(np.float32)
    k_win = np.concatenate(
        [k_p0[:, :2, :], rng.standard_normal((T, 4, D)).astype(np.float32)], axis=1
    )
    v_win = np.concatenate(
        [v_p0[:, :2, :], rng.standard_normal((T, 4, V)).astype(np.float32)], axis=1
    )

    def _bank_attn(q_, k_, v_):
        scores = np.einsum("thd,tkd->thk", q_, k_) * scale
        m = np.max(scores, axis=-1, keepdims=True)
        ex = np.exp(scores - m)
        denom = np.sum(ex, axis=-1, keepdims=True)
        out = np.einsum("thk,tkv->thv", ex / denom, v_)
        lse = (m + np.log(denom)).squeeze(-1)
        return out, lse

    k_all = np.concatenate([k_p0, k_p1, k_win], axis=1)
    v_all = np.concatenate([v_p0, v_p1, v_win], axis=1)
    exact_out, exact_lse = _bank_attn(q, k_all, v_all)

    o_p0, l_p0 = _bank_attn(q, k_p0, v_p0)
    o_p1, l_p1 = _bank_attn(q, k_p1, v_p1)
    o_win, l_win = _bank_attn(q, k_win, v_win)

    for use_tensor_flag in (False, True):
        flag0: int | torch.Tensor = (
            torch.tensor(True, dtype=torch.bool) if use_tensor_flag else 0
        )
        flag1: int | torch.Tensor = (
            torch.tensor(False, dtype=torch.bool) if use_tensor_flag else 1
        )
        r0_o, r0_l = merge_rank0_window_lse(
            flag0,
            torch.from_numpy(o_p0),
            torch.from_numpy(l_p0),
            torch.from_numpy(o_win),
            torch.from_numpy(l_win),
        )
        r1_o, r1_l = merge_rank0_window_lse(
            flag1,
            torch.from_numpy(o_p1),
            torch.from_numpy(l_p1),
            torch.from_numpy(o_win),
            torch.from_numpy(l_win),
        )
        combined_o, combined_l = merge_attn_lse_pair(r0_o, r0_l, r1_o, r1_l)
        np.testing.assert_allclose(combined_o.numpy(), exact_out, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(combined_l.numpy(), exact_lse, atol=1e-5, rtol=1e-5)

    l_p0_empty = np.full_like(l_p0, -np.inf)
    exact_no_p0, lse_no_p0 = _bank_attn(
        q, np.concatenate([k_p1, k_win], axis=1), np.concatenate([v_p1, v_win], axis=1)
    )
    r0_o, r0_l = merge_rank0_window_lse(
        torch.tensor(True),
        torch.full_like(torch.from_numpy(o_p0), torch.nan),
        torch.from_numpy(l_p0_empty),
        torch.from_numpy(o_win),
        torch.from_numpy(l_win),
    )
    r1_o, r1_l = merge_rank0_window_lse(
        torch.tensor(False),
        torch.from_numpy(o_p1),
        torch.from_numpy(l_p1),
        torch.full_like(torch.from_numpy(o_win), torch.nan),
        torch.from_numpy(l_win),
    )
    torch.testing.assert_close(r1_o, torch.from_numpy(o_p1))
    combined_o, combined_l = merge_attn_lse_pair(r0_o, r0_l, r1_o, r1_l)
    np.testing.assert_allclose(combined_o.numpy(), exact_no_p0, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(combined_l.numpy(), lse_no_p0, atol=1e-5, rtol=1e-5)


def test_dual_bank_empty_heads_return_zero_and_negative_infinity() -> None:
    out = torch.tensor([[[torch.nan], [2.0]]], dtype=torch.bfloat16)
    lse = torch.tensor([[-torch.inf, 0.0]])
    merged, merged_lse = merge_attn_lse_pair(out, lse, out, lse)
    torch.testing.assert_close(merged, torch.tensor([[[0.0], [2.0]]], dtype=out.dtype))
    torch.testing.assert_close(merged_lse, torch.logaddexp(lse, lse))

    # Extreme-magnitude LSE values (+100 / -100) overflow or underflow unshifted
    # fp32 exp(); verify max-shift stabilization stays finite and exact.
    out_a = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype=torch.float32)
    out_b = torch.tensor([[[5.0, 6.0], [7.0, 8.0]]], dtype=torch.float32)
    lse_a = torch.tensor([[100.0, -100.0]], dtype=torch.float32)
    lse_b = torch.tensor([[101.0, -99.0]], dtype=torch.float32)
    merged_ext, lse_ext = merge_attn_lse_pair(out_a, lse_a, out_b, lse_b)
    w_a = 1.0 / (1.0 + math.e)
    w_b = math.e / (1.0 + math.e)
    expected_ext = w_a * out_a + w_b * out_b
    expected_lse = torch.logaddexp(lse_a, lse_b)
    assert torch.isfinite(merged_ext).all()
    assert torch.isfinite(lse_ext).all()
    torch.testing.assert_close(merged_ext, expected_ext, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lse_ext, expected_lse, atol=1e-5, rtol=1e-5)


def test_dual_bank_mla_bind_protocol_non_submodule_and_region_validation() -> None:
    """Verify bind() keeps source_mla out of _modules, satisfies
    LoopSourceAttentionLayer, and works with fail-fast _resolve_attention_regions."""

    def _make_stub_tpu_mla(layer_name: str) -> VllmTPUMLAAttention:
        inst = object.__new__(VllmTPUMLAAttention)
        nn.Module.__init__(inst)
        inst.layer_name = layer_name
        inst.use_sparse = True
        return inst

    prelude0 = _make_stub_tpu_mla("model.layers.0.self_attn.mla_attn")
    prelude1 = _make_stub_tpu_mla("model.layers.1.self_attn.mla_attn")
    src0 = _make_stub_tpu_mla("model.layers.2.self_attn.mla_attn")
    src1 = _make_stub_tpu_mla("model.layers.3.self_attn.mla_attn")
    dst0 = _make_stub_tpu_mla("model.layers.4.self_attn.mla_attn")
    dst1 = _make_stub_tpu_mla("model.layers.5.self_attn.mla_attn")

    bound0 = GlmLoopDualBankMLAAttention.bind(
        dst0, source_mla=src0, window_size=128, swa_kv_cache=True, dcp_sharded=True
    )
    bound1 = GlmLoopDualBankMLAAttention.bind(
        dst1, source_mla=src1, window_size=128, swa_kv_cache=False, dcp_sharded=False
    )

    assert bound0.loop_source_layer_name == src0.layer_name
    assert getattr(src0, "loop_source_layer_name", None) is None
    assert bound0.source_mla is src0
    assert src0 not in list(bound0.modules())
    assert bound0.sliding_window == 128
    assert bound1.sliding_window is None
    assert bound0.dcp_sharded is True
    assert bound1.dcp_sharded is False
    assert GlmLoopDualBankMLAAttention.supported_pcp_sharding_plans == frozenset()

    mla_page = 16 * 576
    ctx = {
        prelude0.layer_name: prelude0,
        prelude1.layer_name: prelude1,
        src0.layer_name: src0,
        src1.layer_name: src1,
        bound0.layer_name: bound0,
        bound1.layer_name: bound1,
    }
    # Non-colliding BLNHC topology: SWA overlays prelude layers (0, mla_page)
    # while Cycle 0 sources sit at 2*mla_page and 3*mla_page.
    block_stride = 4 * mla_page
    non_colliding = [
        KVCacheTensor(
            2 * block_stride,
            [
                prelude0.layer_name,
                prelude1.layer_name,
                src0.layer_name,
                src1.layer_name,
            ],
            mla_page,
            block_stride,
            0,
        ),
        KVCacheTensor(
            2 * block_stride,
            [bound0.layer_name, bound1.layer_name],
            mla_page,
            block_stride,
            0,
        ),
    ]
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    mla_spec = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8",
        page_size_padded=mla_page,
    )
    resolved = _resolve_attention_regions(non_colliding, ctx, lambda _n: mla_spec, {})
    assert resolved[bound0.layer_name] != resolved[src0.layer_name]
    assert resolved[bound1.layer_name] != resolved[src1.layer_name]

    # Colliding LBNHC topology (no prelude): augmenting-path resolver swaps SWA
    # regions so neither SWA layer aliases its own Cycle 0 source.
    layer_stride = 2 * mla_page
    colliding = [
        KVCacheTensor(
            2 * layer_stride,
            [src0.layer_name, src1.layer_name],
            layer_stride,
            mla_page,
            0,
        ),
        KVCacheTensor(
            2 * layer_stride,
            [bound0.layer_name, bound1.layer_name],
            layer_stride,
            mla_page,
            0,
        ),
    ]
    resolved_col = _resolve_attention_regions(colliding, ctx, lambda _n: mla_spec, {})
    assert resolved_col[bound0.layer_name] != resolved_col[src0.layer_name]
    assert resolved_col[bound1.layer_name] != resolved_col[src1.layer_name]


@pytest.mark.parametrize("shared_bank", [False, True])
def test_dual_bank_mla_forward_empty_cache_and_window_writeback(
    monkeypatch: pytest.MonkeyPatch, shared_bank: bool
) -> None:
    """Verify profile-run empty-cache guard and Bank B cache writeback."""
    T, H, qk_nope_dim, rope_dim, lkv_dim, v_dim = 3, 2, 4, 2, 6, 5
    src_core = object.__new__(VllmTPUMLAAttention)
    nn.Module.__init__(src_core)
    src_core.layer_name = "layers.0.mla"

    layer = object.__new__(VllmTPUMLAAttention)
    nn.Module.__init__(layer)
    layer.layer_name = "layers.1.mla"
    layer.num_heads = H
    layer.kv_lora_rank = lkv_dim
    layer.qk_rope_head_dim = rope_dim
    layer.v_head_dim = v_dim
    layer.W_UK_T = torch.randn(H, qk_nope_dim, lkv_dim)
    layer.W_UV = torch.randn(H, lkv_dim, v_dim)
    layer.impl = SimpleNamespace(
        dcp_size=1,
        _quantized_kv_latents=lambda _self, kv_c, k_pe: (kv_c, k_pe),
    )
    bound = GlmLoopDualBankMLAAttention.bind(
        layer,
        source_mla=src_core,
        window_size=128,
        swa_kv_cache=True,
        dcp_sharded=True,
    )

    q_nope = torch.randn(T, H, qk_nope_dim)
    q_pe = torch.randn(T, H, rope_dim)
    kv_c = torch.randn(T, lkv_dim)
    k_pe = torch.randn(T, rope_dim)

    # 1. Empty-cache profile_run guard (both output=None and pre-allocated output).
    monkeypatch.setattr(
        dual_bank_adapter,
        "get_attention_context",
        lambda name: (None, None, torch.empty(0), None),
    )
    probe_out = bound.forward((q_nope, q_pe), kv_c, k_pe)
    assert probe_out.shape == (T, H * v_dim)
    torch.testing.assert_close(probe_out, torch.ones(T, H * v_dim))
    prealloc = torch.zeros(T, H * v_dim)
    probe_out2 = bound.forward((q_nope, q_pe), kv_c, k_pe, output=prealloc)
    assert probe_out2 is prealloc
    torch.testing.assert_close(prealloc, torch.ones(T, H * v_dim))

    # 2. Normal forward: verify Bank B writeback updates win_nope & win_rope in place,
    # call order respects shared_bank, W_UK_T_scale/W_UV_scale apply, and each op
    # receives the exact caches, latents, and layer-specific metadata.
    bound.W_UK_T_scale = torch.full((H, 1, lkv_dim), 0.5)
    bound.W_UV_scale = torch.full((H, 1, v_dim), 2.0)
    win_nope = torch.zeros(2, 4)
    win_rope = torch.zeros(2, 2)
    src_nope = win_nope if shared_bank else torch.ones(2, 4)
    src_rope = win_rope if shared_bank else torch.ones(2, 2)
    updated_nope = torch.full_like(win_nope, 7.0)
    updated_rope = torch.full_like(win_rope, 9.0)
    prefix_out = torch.randn(T, H, lkv_dim)
    prefix_lse = torch.randn(T, H)
    window_out = torch.randn(T, H, lkv_dim)
    window_lse = torch.randn(T, H)
    call_order: list[str] = []
    prefix_seen: list[tuple[object, ...]] = []
    window_seen: list[tuple[object, ...]] = []

    def fake_prefix_op(*args):
        prefix_seen.append(args)
        call_order.append("prefix")
        return prefix_out, prefix_lse

    def fake_window_op(*args):
        window_seen.append(args)
        call_order.append("window")
        return updated_nope, updated_rope, window_out, window_lse

    bound._dual_bank_prefix_op = fake_prefix_op
    bound._dual_bank_window_op = fake_window_op
    win_meta = SimpleNamespace(
        seq_lens=torch.tensor([3]),
        block_tables=torch.tensor([[11]]),
        query_start_loc=torch.tensor([0, 3]),
        request_distribution=torch.tensor([0, 0, 1]),
    )
    src_meta = SimpleNamespace(
        seq_lens=torch.tensor([9]),
        block_tables=torch.tensor([[22]]),
        query_start_loc=torch.tensor([0, 2]),
        request_distribution=torch.tensor([0, 1, 1]),
    )
    contexts = {
        bound.layer_name: (win_meta, None, (win_nope, win_rope), None),
        src_core.layer_name: (src_meta, None, (src_nope, src_rope), None),
    }
    monkeypatch.setattr(
        dual_bank_adapter, "get_attention_context", lambda name: contexts[name]
    )

    topk_indices = torch.zeros((T, 4), dtype=torch.int32)
    out = bound.forward(
        (q_nope, q_pe),
        kv_c,
        k_pe,
        topk_indices=topk_indices,
    )
    assert call_order == (["window", "prefix"] if shared_bank else ["prefix", "window"])
    assert len(prefix_seen) == 1 and len(window_seen) == 1
    p_args = prefix_seen[0]
    w_args = window_seen[0]
    assert p_args[0] is src_nope and p_args[1] is src_rope
    assert p_args[4] is topk_indices
    assert p_args[5] is src_meta.block_tables
    assert p_args[6] is src_meta.query_start_loc
    assert p_args[7] is src_meta.request_distribution
    assert w_args[0] is win_nope and w_args[1] is win_rope
    assert w_args[4] is kv_c and w_args[5] is k_pe
    assert w_args[6] is win_meta.seq_lens
    assert w_args[7] is win_meta.block_tables
    assert w_args[8] is win_meta.query_start_loc
    assert w_args[9] is win_meta.request_distribution
    expected_ql = (
        torch.bmm(q_nope.transpose(0, 1), bound.W_UK_T) * bound.W_UK_T_scale
    ).transpose(0, 1)
    torch.testing.assert_close(p_args[2], expected_ql)
    torch.testing.assert_close(w_args[2], expected_ql)
    torch.testing.assert_close(win_nope, updated_nope)
    torch.testing.assert_close(win_rope, updated_rope)

    expected_merged, _ = merge_attn_lse_pair(
        prefix_out, prefix_lse, window_out, window_lse
    )
    expected = (
        (torch.bmm(expected_merged.transpose(0, 1), bound.W_UV) * bound.W_UV_scale)
        .transpose(0, 1)
        .reshape(T, H * v_dim)
    )
    torch.testing.assert_close(out, expected)


def test_dual_bank_window_and_single_prefix_op_builders_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _build_window_lse_op, _build_prefix_read_lse_op(dcp_size=1),
    their fake functions, and process_weights_after_loading fail-fast guards."""
    src_core = object.__new__(VllmTPUMLAAttention)
    nn.Module.__init__(src_core)
    src_core.layer_name = "layers.0.mla"
    src_core.kv_cache_quantized_dtype = torch.float8_e4m3fn
    src_core.mla_kv_spec = (sentinel.src_nope_spec, sentinel.src_rope_spec)
    src_core.W_UK_T = torch.randn(2, 4, 6)
    src_core.W_UV = torch.randn(2, 6, 5)

    layer = object.__new__(VllmTPUMLAAttention)
    nn.Module.__init__(layer)
    layer.layer_name = "layers.1.mla"
    layer.kv_cache_quantized_dtype = torch.float8_e4m3fn
    layer.mla_kv_spec = (sentinel.win_nope_spec, sentinel.win_rope_spec)
    layer.scale = 0.25
    scale_queried: list[object] = []
    layer.impl = SimpleNamespace(
        dcp_size=1,
        _get_kv_scales=lambda lyr: (scale_queried.append(lyr), 0.75, None),
    )
    bound = GlmLoopDualBankMLAAttention.bind(
        layer,
        source_mla=src_core,
        window_size=128,
        swa_kv_cache=True,
        dcp_sharded=True,
    )

    monkeypatch.setattr(
        dual_bank_adapter,
        "get_vllm_model_wrapper_context",
        lambda: SimpleNamespace(vllm_config=None, mesh=sentinel.single_mesh),
    )
    monkeypatch.setattr(
        dual_bank_adapter, "sparse_mla_sc_gather_ring", lambda cfg: False
    )

    jax_op_calls: list[dict[str, object]] = []

    def fake_jax_op(name, fn, **kwargs):
        entry: dict[str, object] = {"name": name, "fn": fn, **kwargs}
        op = MagicMock()
        op.register_fake.side_effect = lambda fake_fn: entry.__setitem__(
            "fake", fake_fn
        )
        jax_op_calls.append(entry)
        return op

    monkeypatch.setattr(dual_bank_adapter.pallas, "jax_op", fake_jax_op)

    bound._build_prefix_read_lse_op(dcp_size=1)
    bound._build_window_lse_op()
    assert scale_queried == [src_core, bound]
    assert len(jax_op_calls) == 2

    prefix_entry, window_entry = jax_op_calls
    assert prefix_entry["donate_argnums"] is None
    assert window_entry["donate_argnums"] == (0, 1)

    # Verify both core callbacks forward exact mesh, specs, k_scale, and window_size.
    prefix_core_seen: dict[str, object] = {}
    window_core_seen: dict[str, object] = {}

    def fake_prefix_lse(*args, **kwargs):
        prefix_core_seen["args"] = args
        prefix_core_seen.update(kwargs)
        return (sentinel.p_out, sentinel.p_lse)

    def fake_window_lse(*args, **kwargs):
        window_core_seen["args"] = args
        window_core_seen.update(kwargs)
        return (sentinel.wn, sentinel.wr, sentinel.w_out, sentinel.w_lse)

    monkeypatch.setattr(dual_bank_adapter, "dual_bank_prefix_read_lse", fake_prefix_lse)
    monkeypatch.setattr(dual_bank_adapter, "dual_bank_window_lse", fake_window_lse)

    assert prefix_entry["fn"](
        sentinel.sn,
        sentinel.sr,
        sentinel.ql,
        sentinel.qp,
        sentinel.tk,
        sentinel.bt,
        sentinel.qsl,
        sentinel.rd,
    ) == (sentinel.p_out, sentinel.p_lse)
    assert prefix_core_seen["args"][8] is sentinel.single_mesh
    assert prefix_core_seen["args"][9] is sentinel.src_nope_spec
    assert prefix_core_seen["args"][10] is sentinel.src_rope_spec
    assert prefix_core_seen["k_scale"] == 0.75
    assert prefix_core_seen["dcp_size"] == 1

    assert window_entry["fn"](
        sentinel.wn,
        sentinel.wr,
        sentinel.ql,
        sentinel.qp,
        sentinel.kvc,
        sentinel.kpe,
        sentinel.sl,
        sentinel.bt,
        sentinel.qsl,
        sentinel.rd,
    ) == (sentinel.wn, sentinel.wr, sentinel.w_out, sentinel.w_lse)
    assert window_core_seen["args"][10] is sentinel.single_mesh
    assert window_core_seen["args"][11] is sentinel.win_nope_spec
    assert window_core_seen["args"][12] is sentinel.win_rope_spec
    assert window_core_seen["window_size"] == 128
    assert window_core_seen["k_scale"] == 0.75

    # Verify both registered _fake functions produce exact shapes & dtypes.
    kv_n = torch.empty((2, 4), dtype=torch.uint8)
    kv_r = torch.empty((2, 2), dtype=torch.uint8)
    ql = torch.empty((3, 4, 512), dtype=torch.bfloat16)
    p_out_f, p_lse_f = prefix_entry["fake"](kv_n, kv_r, ql)
    assert p_out_f.shape == ql.shape and p_out_f.dtype == ql.dtype
    assert p_lse_f.shape == (3, 4) and p_lse_f.dtype == torch.float32
    w_n_f, w_r_f, w_out_f, w_lse_f = window_entry["fake"](kv_n, kv_r, ql)
    assert w_n_f.shape == kv_n.shape and w_r_f.shape == kv_r.shape
    assert w_out_f.shape == ql.shape and w_lse_f.shape == (3, 4)
    assert w_lse_f.dtype == torch.float32

    # Fail-fast guards in process_weights_after_loading:
    # (1) TurboQuant KV cache on either target or source raises NotImplementedError.
    bound.kv_cache_dtype = "turboquant_4bit_nc"
    with pytest.raises(NotImplementedError, match="TurboQuant"):
        bound.process_weights_after_loading()
    bound.kv_cache_dtype = "fp8"
    src_core.kv_cache_dtype = "turboquant_4bit_nc"
    with pytest.raises(NotImplementedError, match="TurboQuant"):
        bound.process_weights_after_loading()
    src_core.kv_cache_dtype = "fp8"

    # (2) dcp_size > 1 with dcp_sharded=True raises ValueError.
    bound.impl = SimpleNamespace(dcp_size=2)
    bound.dcp_sharded = True
    with pytest.raises(ValueError, match="dcp_sharded=False"):
        bound.process_weights_after_loading()

    # (3) dcp_size > 1 with missing DCP process group raises RuntimeError.
    bound.dcp_sharded = False
    monkeypatch.setattr(
        bound, "_build_prefix_read_lse_op", lambda dcp_size: MagicMock()
    )
    monkeypatch.setattr(bound, "_build_window_lse_op", lambda: MagicMock())
    monkeypatch.setattr(dual_bank_adapter, "get_dcp_group", lambda: None)
    with pytest.raises(RuntimeError, match="DCP process group"):
        bound.process_weights_after_loading()


def test_dual_bank_prefix_op_uses_source_scales_and_dcp_mesh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bank A prefix op reads source_layer scales and uses pcp_streaming_jax_op
    on impl._dcp_mesh when dcp_size > 1."""
    src_core = object.__new__(VllmTPUMLAAttention)
    nn.Module.__init__(src_core)
    src_core.layer_name = "layers.0.mla"
    src_core.kv_cache_quantized_dtype = torch.float8_e4m3fn
    src_core.mla_kv_spec = (sentinel.src_nope_spec, sentinel.src_rope_spec)

    layer = object.__new__(VllmTPUMLAAttention)
    nn.Module.__init__(layer)
    layer.layer_name = "layers.1.mla"
    layer.kv_cache_quantized_dtype = None
    layer.scale = 0.5
    scale_queried_for: list[object] = []
    dcp_mesh = sentinel.dcp_mesh
    layer.impl = SimpleNamespace(
        _dcp_mesh=dcp_mesh,
        _get_kv_scales=lambda lyr: (scale_queried_for.append(lyr), 0.25, None),
    )
    bound = GlmLoopDualBankMLAAttention.bind(
        layer,
        source_mla=src_core,
        window_size=128,
        swa_kv_cache=True,
        dcp_sharded=False,
    )

    monkeypatch.setattr(
        dual_bank_adapter,
        "get_vllm_model_wrapper_context",
        lambda: SimpleNamespace(vllm_config=None, mesh=sentinel.single_mesh),
    )
    monkeypatch.setattr(
        dual_bank_adapter, "sparse_mla_sc_gather_ring", lambda cfg: True
    )
    pcp_calls: list[dict] = []

    def fake_pcp_op(name, fn, **kwargs):
        pcp_calls.append({"name": name, "fn": fn, **kwargs})
        op = MagicMock()
        return op

    monkeypatch.setattr(dual_bank_adapter, "pcp_streaming_jax_op", fake_pcp_op)
    bound._build_prefix_read_lse_op(dcp_size=2)

    assert scale_queried_for == [src_core]
    assert len(pcp_calls) == 1
    assert pcp_calls[0]["mesh"] is dcp_mesh
    assert pcp_calls[0]["donate_argnums"] is None
    assert pcp_calls[0]["input_partition_specs"] == (
        P(DCP_AXIS_NAME),
        P(DCP_AXIS_NAME),
        P(),
        P(),
        P(DCP_AXIS_NAME),
        P(),
        P(),
        P(),
    )
    assert pcp_calls[0]["output_partition_specs"] == (
        P(DCP_AXIS_NAME),
        P(DCP_AXIS_NAME),
    )

    # Invoke the captured core callback to verify mesh, k_scale, dcp_size, and specs.
    recorded_core: dict[str, object] = {}

    def fake_prefix_read_lse(
        ql_nope,
        q_pe,
        kv_nope,
        kv_rope,
        topk_indices,
        block_tables,
        query_start_loc,
        request_distribution,
        mesh,
        nope_spec,
        rope_spec,
        **kwargs,
    ):
        del (
            ql_nope,
            q_pe,
            kv_nope,
            kv_rope,
            topk_indices,
            block_tables,
            query_start_loc,
            request_distribution,
        )
        recorded_core["mesh"] = mesh
        recorded_core["nope_spec"] = nope_spec
        recorded_core["rope_spec"] = rope_spec
        recorded_core.update(kwargs)
        return (sentinel.out, sentinel.lse)

    monkeypatch.setattr(
        dual_bank_adapter, "dual_bank_prefix_read_lse", fake_prefix_read_lse
    )
    core_ret = pcp_calls[0]["fn"](
        sentinel.kv_nope,
        sentinel.kv_rope,
        sentinel.ql_nope,
        sentinel.q_pe,
        sentinel.topk,
        sentinel.bt,
        sentinel.qsl,
        sentinel.req_dist,
    )
    assert core_ret == (sentinel.out, sentinel.lse)
    assert recorded_core["mesh"] is dcp_mesh
    assert recorded_core["nope_spec"] is sentinel.src_nope_spec
    assert recorded_core["rope_spec"] is sentinel.src_rope_spec
    assert recorded_core["k_scale"] == 0.25
    assert recorded_core["dcp_size"] == 2
    assert recorded_core["sm_scale"] == 0.5

    # Also verify dual_bank_prefix_read_lse rejects a mesh missing the dcp axis.
    fake_spec = SimpleNamespace(layout=SimpleNamespace(value="sparsecore"), num_pages=4)
    fake_mesh = SimpleNamespace(axis_names=("model",), shape={"model": 1})
    with pytest.raises(ValueError, match="requires a mesh with a 'dcp' axis"):
        dual_bank_prefix_read_lse(
            jnp.zeros((2, 4, 512), dtype=jnp.bfloat16),
            jnp.zeros((2, 4, 64), dtype=jnp.bfloat16),
            jnp.zeros((1,), dtype=jnp.uint8),
            jnp.zeros((1,), dtype=jnp.uint8),
            jnp.zeros((4, 8), dtype=jnp.int32),
            jnp.zeros((1, 1), dtype=jnp.int32),
            jnp.zeros((2,), dtype=jnp.int32),
            jnp.zeros((3,), dtype=jnp.int32),
            fake_mesh,
            fake_spec,
            fake_spec,
            dcp_size=2,
        )


@pytest.mark.parametrize("use_qrep", [False, True])
@pytest.mark.parametrize("fused_gather", [True, False])
@pytest.mark.parametrize("rank_in_group", [0, 1])
def test_dual_bank_mla_process_weights_and_dcp2_forward(
    monkeypatch: pytest.MonkeyPatch,
    use_qrep: bool,
    fused_gather: bool,
    rank_in_group: int,
) -> None:
    """Verify process_weights_after_loading and DCP=2 forward path covering
    head all-gather/qrep, merge_rank0_window_lse, and scatter-heads merge."""
    T, H_local, H_full, qk_nope_dim, rope_dim, lkv_dim, v_dim = 3, 2, 4, 4, 2, 6, 5
    src_core = object.__new__(VllmTPUMLAAttention)
    nn.Module.__init__(src_core)
    src_core.layer_name = "layers.0.mla"
    src_core.W_UK_T = torch.randn(H_local, qk_nope_dim, lkv_dim)
    src_core.W_UV = torch.randn(H_local, lkv_dim, v_dim)
    src_core.W_UK_T_dcp_qrep = torch.randn(H_full, qk_nope_dim, lkv_dim)

    layer = object.__new__(VllmTPUMLAAttention)
    nn.Module.__init__(layer)
    layer.layer_name = "layers.1.mla"
    layer.num_heads = H_local
    layer.kv_lora_rank = lkv_dim
    layer.qk_rope_head_dim = rope_dim
    layer.v_head_dim = v_dim
    layer.impl = SimpleNamespace(
        dcp_size=2,
        pcp_kv_gather=False,
        _quantized_kv_latents=lambda _self, kv_c, k_pe: (kv_c, k_pe),
    )
    bound = GlmLoopDualBankMLAAttention.bind(
        layer,
        source_mla=src_core,
        window_size=128,
        swa_kv_cache=True,
        dcp_sharded=False,
    )

    win_nope = torch.zeros(2, 4)
    win_rope = torch.zeros(2, 2)
    src_nope = torch.ones(2, 4)
    src_rope = torch.ones(2, 2)
    updated_nope = torch.full_like(win_nope, 3.0)
    updated_rope = torch.full_like(win_rope, 4.0)
    prefix_out = torch.randn(T, H_full, lkv_dim)
    prefix_lse = torch.randn(T, H_full)
    window_out = torch.randn(T, H_full, lkv_dim)
    window_lse = torch.randn(T, H_full)
    prefix_seen: list[tuple[object, ...]] = []
    window_seen: list[tuple[object, ...]] = []

    monkeypatch.setattr(
        bound,
        "_build_prefix_read_lse_op",
        lambda dcp_size: (
            lambda *args: (prefix_seen.append(args), (prefix_out, prefix_lse))[1]
        ),
    )
    monkeypatch.setattr(
        bound,
        "_build_window_lse_op",
        lambda: (
            lambda *args: (
                window_seen.append(args),
                (updated_nope, updated_rope, window_out, window_lse),
            )[1]
        ),
    )
    monkeypatch.setattr(
        dual_bank_adapter,
        "get_dcp_group",
        lambda: SimpleNamespace(rank_in_group=rank_in_group),
    )

    bound.process_weights_after_loading()
    assert bound.W_UK_T is src_core.W_UK_T
    assert bound.W_UV is src_core.W_UV
    assert bound.W_UK_T_dcp_qrep is src_core.W_UK_T_dcp_qrep
    assert "_dcp_is_rank0" in dict(bound.named_buffers())
    assert bound._dcp_is_rank0 is not None
    assert bool(bound._dcp_is_rank0.item()) is (rank_in_group == 0)

    gather_calls: list[str] = []

    def fake_fused_gather(ql_nope, q_pe, kv_lora_rank, *, spans_pcp=False):
        del kv_lora_rank
        assert spans_pcp is False
        gather_calls.append("fused")
        return ql_nope.repeat(1, 2, 1), q_pe.repeat(1, 2, 1)

    def fake_separate_gather(x, *, spans_pcp=False):
        assert spans_pcp is False
        gather_calls.append("separate")
        return x.repeat(1, 2, 1)

    scatter_seen: dict[str, torch.Tensor] = {}

    def fake_merge_scatter(partial, lse, *, is_backbone=False, spans_pcp=False):
        del is_backbone
        assert spans_pcp is False
        scatter_seen["partial"] = partial
        scatter_seen["lse"] = lse
        return partial[:, :H_local, :]

    monkeypatch.setattr(
        dual_bank_adapter.envs, "TPU_SPARSE_MLA_DCP_FUSED_Q_GATHER", fused_gather
    )
    monkeypatch.setattr(
        dual_bank_adapter, "all_gather_q_nope_pe_heads", fake_fused_gather
    )
    monkeypatch.setattr(dual_bank_adapter, "all_gather_heads", fake_separate_gather)
    monkeypatch.setattr(
        dual_bank_adapter, "merge_lse_partials_scatter_heads", fake_merge_scatter
    )

    win_meta = SimpleNamespace(
        seq_lens=torch.tensor([3]),
        block_tables=torch.tensor([[5]]),
        query_start_loc=torch.tensor([0, 3]),
        request_distribution=torch.tensor([0, 0, 1]),
    )
    src_meta = SimpleNamespace(
        seq_lens=torch.tensor([10]),
        block_tables=torch.tensor([[7]]),
        query_start_loc=torch.tensor([0, 2]),
        request_distribution=torch.tensor([0, 1, 1]),
    )
    contexts = {
        bound.layer_name: (win_meta, None, (win_nope, win_rope), None),
        src_core.layer_name: (src_meta, None, (src_nope, src_rope), None),
    }
    monkeypatch.setattr(
        dual_bank_adapter, "get_attention_context", lambda name: contexts[name]
    )

    q_local = (torch.randn(T, H_local, qk_nope_dim), torch.randn(T, H_local, rope_dim))
    q_rep = (torch.randn(T, H_full, qk_nope_dim), torch.randn(T, H_full, rope_dim))
    kv_c_in = torch.randn(T, lkv_dim)
    k_pe_in = torch.randn(T, rope_dim)
    topk_in = torch.zeros((T, 4), dtype=torch.int32)
    out = bound.forward(
        q_local,
        kv_c_in,
        k_pe_in,
        topk_indices=topk_in,
        q_dcp_replicated=q_rep if use_qrep else None,
    )
    expected_gather = (
        [] if use_qrep else (["fused"] if fused_gather else ["separate", "separate"])
    )
    assert gather_calls == expected_gather
    if use_qrep:
        expected_ql = torch.bmm(
            q_rep[0].transpose(0, 1), bound.W_UK_T_dcp_qrep
        ).transpose(0, 1)
        expected_qpe = q_rep[1]
    else:
        local_ql = torch.bmm(q_local[0].transpose(0, 1), bound.W_UK_T).transpose(0, 1)
        expected_ql = local_ql.repeat(1, 2, 1)
        expected_qpe = q_local[1].repeat(1, 2, 1)
    assert prefix_seen[0][0] is src_nope and prefix_seen[0][1] is src_rope
    torch.testing.assert_close(prefix_seen[0][2], expected_ql)
    torch.testing.assert_close(prefix_seen[0][3], expected_qpe)
    assert prefix_seen[0][4] is topk_in
    assert prefix_seen[0][5] is src_meta.block_tables
    assert window_seen[0][0] is win_nope and window_seen[0][1] is win_rope
    torch.testing.assert_close(window_seen[0][2], expected_ql)
    torch.testing.assert_close(window_seen[0][3], expected_qpe)
    assert window_seen[0][4] is kv_c_in and window_seen[0][5] is k_pe_in
    assert window_seen[0][7] is win_meta.block_tables
    torch.testing.assert_close(win_nope, updated_nope)
    torch.testing.assert_close(win_rope, updated_rope)

    exp_partial, exp_lse = merge_rank0_window_lse(
        rank_in_group, prefix_out, prefix_lse, window_out, window_lse
    )
    torch.testing.assert_close(scatter_seen["partial"], exp_partial)
    torch.testing.assert_close(scatter_seen["lse"], exp_lse)
    expected = (
        torch.bmm(exp_partial[:, :H_local, :].transpose(0, 1), bound.W_UV)
        .transpose(0, 1)
        .reshape(T, H_local * v_dim)
    )
    torch.testing.assert_close(out, expected)


@pytest.mark.tpu_test
def test_dual_bank_prefix_read_lse_dcp2_sharding_plumbing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DCP=2 sharding specs, block_tables modulo, owns->-inf mask, and
    TPU_DCP_MLA_TOPK_CAP plumbing on a 2-device ('dcp',) mesh."""
    dcp_size = 2
    devices = jax.local_devices()
    if len(devices) < dcp_size:
        pytest.skip(f"needs {dcp_size} local devices, got {len(devices)}")

    tokens, num_heads, topk = 4, 2, 16
    lkv_dim, rope_dim = 512, 64
    kv_packing = sparse_mla_kernel.get_dtype_packing(jnp.float8_e4m3fn)
    nope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.NOPE,
        SparseKVCacheLayout.SPARSECORE,
        16,
        32,
        lkv_dim,
        kv_packing,
    )
    rope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE,
        SparseKVCacheLayout.SPARSECORE,
        16,
        32,
        rope_dim,
        kv_packing,
    )
    mesh = jax.sharding.Mesh(np.array(devices[:dcp_size]), (DCP_AXIS_NAME,))
    recorded: dict[str, object] = {}

    def fake_kernel(q, kv_nope, kv_rope, safe_topk, local_bt, *args, **kwargs):
        del args
        recorded["q_shape"] = q.shape
        recorded["q_pe_shape"] = kwargs["q_pe"].shape if "q_pe" in kwargs else ()
        recorded["kv_nope_shape"] = kv_nope.shape
        recorded["kv_rope_shape"] = kv_rope.shape
        recorded["topk_shape"] = safe_topk.shape
        recorded["topk_cap"] = kwargs.get("topk_cap")
        recorded["chunk_size"] = kwargs.get("gather_and_attention_chunk_size")
        bt_out = jnp.broadcast_to(
            local_bt[:, None, None].astype(q.dtype), (q.shape[0], num_heads, lkv_dim)
        )
        return (
            bt_out,
            jnp.ones((q.shape[0], num_heads), dtype=jnp.float32),
        )

    monkeypatch.setattr(
        dual_bank_ops.sparse_mla_kernel, "sparse_ragged_paged_attention", fake_kernel
    )
    monkeypatch.setattr(dual_bank_ops.envs, "TPU_DCP_MLA_TOPK_CAP", 8)
    monkeypatch.setattr(dual_bank_ops.envs, "TPU_DCP_MLA_TOPK_CAP_CHUNK", 4)
    # Rank 1 owns no top-k for token 0 (all -1) so its LSE must be masked to -inf.
    topk_host = np.zeros((dcp_size * tokens, topk), dtype=np.int32)
    topk_host[tokens, :] = -1
    # Pass block indices >= nope_spec.num_pages to verify jnp.mod wrapping.
    block_tables = jnp.array([16, 17, 31, 32], dtype=jnp.int32)
    out, lse = dual_bank_prefix_read_lse(
        jnp.ones((tokens, num_heads, lkv_dim), dtype=jnp.bfloat16),
        jnp.ones((tokens, num_heads, rope_dim), dtype=jnp.bfloat16),
        jnp.zeros(
            (dcp_size * nope_spec.shape[0], *nope_spec.shape[1:]),
            dtype=nope_spec.jax_dtype,
        ),
        jnp.zeros(
            (dcp_size * rope_spec.shape[0], *rope_spec.shape[1:]),
            dtype=rope_spec.jax_dtype,
        ),
        jnp.asarray(topk_host, dtype=jnp.int32),
        block_tables,
        jnp.array([0, tokens], dtype=jnp.int32),
        jnp.array([0, 0, 1], dtype=jnp.int32),
        mesh,
        nope_spec,
        rope_spec,
        dcp_size=dcp_size,
    )
    assert recorded["q_shape"][0] == tokens
    assert recorded["q_pe_shape"] in ((), (tokens, num_heads, rope_dim))
    assert recorded["kv_nope_shape"] == nope_spec.shape
    assert recorded["kv_rope_shape"] == rope_spec.shape
    assert recorded["topk_shape"] == (tokens, topk)
    assert recorded["topk_cap"] == 8
    assert recorded["chunk_size"] == 4
    assert out.shape == (dcp_size * tokens, num_heads, lkv_dim)
    assert lse.shape == (dcp_size * tokens, num_heads)
    np.testing.assert_array_equal(
        np.asarray(out[:tokens, 0, 0], dtype=np.int32), np.array([0, 1, 15, 0])
    )
    lse_np = np.asarray(lse)
    assert np.all(np.isneginf(lse_np[tokens]))
    assert np.all(np.isfinite(lse_np[:tokens]))


@pytest.mark.tpu_test
@pytest.mark.parametrize("split_q", [False, True], ids=["concat_q", "split_q"])
@pytest.mark.parametrize(
    "cache_layout",
    [SparseKVCacheLayout.TENSORCORE, SparseKVCacheLayout.SPARSECORE],
    ids=["tensorcore", "sparsecore"],
)
def test_dual_bank_mla_ops_prefill_and_decode_tpu(
    monkeypatch: pytest.MonkeyPatch,
    cache_layout: SparseKVCacheLayout,
    split_q: bool,
) -> None:
    """Run real dual_bank_prefix_read_lse + dual_bank_window_lse +
    merge_attn_lse_pair on real split FP8 KV caches over 1 prefill step and
    2 decode steps, checking numerical parity against an FP32 NumPy reference."""
    if jax.devices()[0].platform != "tpu":
        pytest.skip("dual-bank sparse MLA ops require a TPU (SparseCore)")
    monkeypatch.setattr(dual_bank_ops.envs, "TPU_MLA_SPARSE_SPLIT_Q", split_q)

    rng = np.random.default_rng(20261230)
    lkv_dim, rope_dim, num_heads = 512, 64, 16
    page_size, pages_per_seq, total_pages = 32, 8, 24
    token_pad, window_size, topk = 16, 128, 128
    k_scale = 1.5
    sm_scale = 1.0 / math.sqrt(lkv_dim + rope_dim)
    kv_packing = sparse_mla_kernel.get_dtype_packing(jnp.float8_e4m3fn)

    nope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.NOPE, cache_layout, total_pages, page_size, lkv_dim, kv_packing
    )
    rope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE, cache_layout, total_pages, page_size, rope_dim, kv_packing
    )
    mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ("x",))

    def _quant_fp8(arr: np.ndarray) -> jax.Array:
        return jnp.asarray(arr / k_scale).astype(jnp.float8_e4m3fn)

    def _dequant(arr: jax.Array) -> np.ndarray:
        return np.asarray(arr.astype(jnp.float32)) * k_scale

    def _rand_latents(n: int) -> tuple[jax.Array, jax.Array]:
        kv_c = rng.standard_normal((n, lkv_dim)).astype(np.float32)
        k_pe = rng.standard_normal((n, rope_dim)).astype(np.float32)
        return _quant_fp8(kv_c), _quant_fp8(k_pe)

    def _rand_queries(n: int) -> tuple[jax.Array, jax.Array]:
        ql = jnp.asarray(
            rng.standard_normal((n, num_heads, lkv_dim)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        qp = jnp.asarray(
            rng.standard_normal((n, num_heads, rope_dim)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        return ql, qp

    def _select_topk(positions: list[int], total_rows: int) -> np.ndarray:
        rows = np.full((total_rows, topk), -1, dtype=np.int32)
        for i, pos in enumerate(positions):
            # Include early prefix positions (outside the 128-token window once
            # pos >= 128) plus recent positions, with strictly distinct indices.
            n_early = min(pos + 1, 8)
            early = np.arange(n_early, dtype=np.int32)
            rem = pos + 1 - n_early
            if rem > 0:
                n_extra = min(rem, 16)
                extra = rng.choice(
                    np.arange(n_early, pos + 1, dtype=np.int32),
                    size=n_extra,
                    replace=False,
                )
                sel = np.sort(np.concatenate([early, extra]))
            else:
                sel = early
            rows[i, : len(sel)] = sel
        return rows

    cache_spec = sparse_mla_cache_partition_spec()

    def _write_bank_a(
        kv_nope: jax.Array,
        kv_rope: jax.Array,
        kv_c: jax.Array,
        k_pe: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        def _local(n_, r_, kc_, kp_, sl_, bt_, qsl_, rd_):
            return sparse_mla_write_kv_shard(
                n_,
                r_,
                kc_,
                kp_,
                sl_,
                bt_,
                qsl_,
                nope_spec=nope_spec,
                rope_spec=rope_spec,
                num_seqs=rd_[2],
            )

        return jax.jit(
            shard_map.shard_map(
                _local,
                mesh=mesh,
                in_specs=(
                    cache_spec,
                    cache_spec,
                    P(None, None),
                    P(None, None),
                    P(None),
                    P(None),
                    P(None),
                    P(None),
                ),
                out_specs=(cache_spec, cache_spec),
                check_rep=False,
            )
        )(
            kv_nope,
            kv_rope,
            kv_c,
            k_pe,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
        )

    def _dual_bank_ref(
        ql_nope: jax.Array,
        q_pe: jax.Array,
        topk_rows: np.ndarray,
        q_lens: list[int],
        query_start_loc: list[int],
        seq_lens: list[int],
        src_kv_deq: list[np.ndarray],
        src_kpe_deq: list[np.ndarray],
        win_kv_deq: list[np.ndarray],
        win_kpe_deq: list[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        num_tokens = ql_nope.shape[0]
        q = np.concatenate(
            [
                np.asarray(ql_nope.astype(jnp.float32)),
                np.asarray(q_pe.astype(jnp.float32)),
            ],
            axis=-1,
        )
        out = np.zeros((num_tokens, num_heads, lkv_dim), dtype=np.float32)
        valid = np.zeros(num_tokens, dtype=bool)
        for s, q_len in enumerate(q_lens):
            start_pos = seq_lens[s] - q_len
            for local in range(q_len):
                t = query_start_loc[s] + local
                pos = start_pos + local
                a_sel = topk_rows[t][topk_rows[t] >= 0]
                b_sel = np.arange(pos, max(-1, pos - window_size), -1, dtype=np.int32)
                k_a = np.concatenate([src_kv_deq[s][a_sel], src_kpe_deq[s][a_sel]], -1)
                k_b = np.concatenate([win_kv_deq[s][b_sel], win_kpe_deq[s][b_sel]], -1)
                v_a = src_kv_deq[s][a_sel]
                v_b = win_kv_deq[s][b_sel]
                keys = np.concatenate([k_a, k_b], axis=0)
                vals = np.concatenate([v_a, v_b], axis=0)
                scores = q[t] @ keys.T * sm_scale
                scores -= scores.max(axis=-1, keepdims=True)
                probs = np.exp(scores)
                probs /= probs.sum(axis=-1, keepdims=True)
                out[t] = probs @ vals
                valid[t] = True
        return out, valid

    prior_lens = [144, 176]  # sum=320 (multiple of 64); both > window_size=128
    num_seqs = len(prior_lens)
    src_bt = jnp.asarray(
        rng.permutation(total_pages)[: num_seqs * pages_per_seq], dtype=jnp.int32
    )
    win_bt = jnp.asarray(
        rng.permutation(total_pages)[: num_seqs * pages_per_seq], dtype=jnp.int32
    )
    src_nope = jnp.zeros(nope_spec.shape, nope_spec.jax_dtype)
    src_rope = jnp.zeros(rope_spec.shape, rope_spec.jax_dtype)
    win_nope = jnp.zeros(nope_spec.shape, nope_spec.jax_dtype)
    win_rope = jnp.zeros(rope_spec.shape, rope_spec.jax_dtype)

    # Step 0: Prefill both sequences across Bank A (Cycle 0) and Bank B (Cycle 1).
    src_kv_deq: list[np.ndarray] = []
    src_kpe_deq: list[np.ndarray] = []
    win_kv_deq: list[np.ndarray] = []
    win_kpe_deq: list[np.ndarray] = []
    src_kv_rows, src_kpe_rows, win_kv_rows, win_kpe_rows = [], [], [], []
    positions: list[int] = []
    for q_len in prior_lens:
        sk, sp = _rand_latents(q_len)
        wk, wp = _rand_latents(q_len)
        src_kv_rows.append(sk)
        src_kpe_rows.append(sp)
        win_kv_rows.append(wk)
        win_kpe_rows.append(wp)
        src_kv_deq.append(_dequant(sk))
        src_kpe_deq.append(_dequant(sp))
        win_kv_deq.append(_dequant(wk))
        win_kpe_deq.append(_dequant(wp))
        positions.extend(range(q_len))

    total_prefill = sum(prior_lens)
    qsl_prefill = [0, prior_lens[0], total_prefill]
    rd_prefill = jnp.asarray([0, num_seqs, num_seqs], dtype=jnp.int32)
    sl_prefill = jnp.asarray(prior_lens, dtype=jnp.int32)
    qsl_prefill_j = jnp.asarray(qsl_prefill, dtype=jnp.int32)

    src_nope, src_rope = _write_bank_a(
        src_nope,
        src_rope,
        jnp.concatenate(src_kv_rows),
        jnp.concatenate(src_kpe_rows),
        sl_prefill,
        src_bt,
        qsl_prefill_j,
        rd_prefill,
    )
    ql_nope, q_pe = _rand_queries(total_prefill)
    topk_prefill = _select_topk(positions, total_prefill)
    prefix_out, prefix_lse = dual_bank_prefix_read_lse(
        ql_nope,
        q_pe,
        src_nope,
        src_rope,
        jnp.asarray(topk_prefill, dtype=jnp.int32),
        src_bt,
        qsl_prefill_j,
        rd_prefill,
        mesh,
        nope_spec,
        rope_spec,
        sm_scale=sm_scale,
        k_scale=k_scale,
    )
    win_nope, win_rope, win_out, win_lse = dual_bank_window_lse(
        ql_nope,
        q_pe,
        jnp.concatenate(win_kv_rows),
        jnp.concatenate(win_kpe_rows),
        win_nope,
        win_rope,
        sl_prefill,
        win_bt,
        qsl_prefill_j,
        rd_prefill,
        mesh,
        nope_spec,
        rope_spec,
        window_size=window_size,
        sm_scale=sm_scale,
        k_scale=k_scale,
    )
    merged_prefill, _ = merge_attn_lse_pair(
        torch.from_numpy(np.array(prefix_out.astype(jnp.float32), copy=True)),
        torch.from_numpy(np.array(prefix_lse.astype(jnp.float32), copy=True)),
        torch.from_numpy(np.array(win_out.astype(jnp.float32), copy=True)),
        torch.from_numpy(np.array(win_lse.astype(jnp.float32), copy=True)),
    )
    expected_prefill, valid_prefill = _dual_bank_ref(
        ql_nope,
        q_pe,
        topk_prefill,
        prior_lens,
        qsl_prefill,
        prior_lens,
        src_kv_deq,
        src_kpe_deq,
        win_kv_deq,
        win_kpe_deq,
    )
    np.testing.assert_allclose(
        merged_prefill.numpy()[valid_prefill],
        expected_prefill[valid_prefill],
        rtol=2e-2,
        atol=2e-2,
    )

    # Steps 1 & 2: Two sequential decode steps, verifying Bank B writes persist
    # across decode steps and Bank A + Bank B LSE merge matches NumPy reference.
    pad = token_pad - num_seqs
    qsl_dec = list(range(num_seqs + 1))
    qsl_dec_j = jnp.asarray(qsl_dec, dtype=jnp.int32)
    rd_dec = jnp.asarray([num_seqs, num_seqs, num_seqs], dtype=jnp.int32)
    zero_pad_kv = jnp.zeros((pad, lkv_dim), dtype=jnp.float8_e4m3fn)
    zero_pad_pe = jnp.zeros((pad, rope_dim), dtype=jnp.float8_e4m3fn)

    for step in (1, 2):
        seq_lens = [n + step for n in prior_lens]
        sl_dec = jnp.asarray(seq_lens, dtype=jnp.int32)
        decode_positions = [n + step - 1 for n in prior_lens]

        sk_new, sp_new = _rand_latents(num_seqs)
        wk_new, wp_new = _rand_latents(num_seqs)
        for s in range(num_seqs):
            src_kv_deq[s] = np.concatenate([src_kv_deq[s], _dequant(sk_new[s : s + 1])])
            src_kpe_deq[s] = np.concatenate(
                [src_kpe_deq[s], _dequant(sp_new[s : s + 1])]
            )
            win_kv_deq[s] = np.concatenate([win_kv_deq[s], _dequant(wk_new[s : s + 1])])
            win_kpe_deq[s] = np.concatenate(
                [win_kpe_deq[s], _dequant(wp_new[s : s + 1])]
            )

        src_nope, src_rope = _write_bank_a(
            src_nope,
            src_rope,
            jnp.concatenate([sk_new, zero_pad_kv]),
            jnp.concatenate([sp_new, zero_pad_pe]),
            sl_dec,
            src_bt,
            qsl_dec_j,
            rd_dec,
        )
        ql_dec, qp_dec = _rand_queries(token_pad)
        topk_dec = _select_topk(decode_positions, token_pad)
        prefix_out, prefix_lse = dual_bank_prefix_read_lse(
            ql_dec,
            qp_dec,
            src_nope,
            src_rope,
            jnp.asarray(topk_dec, dtype=jnp.int32),
            src_bt,
            qsl_dec_j,
            rd_dec,
            mesh,
            nope_spec,
            rope_spec,
            sm_scale=sm_scale,
            k_scale=k_scale,
        )
        win_nope, win_rope, win_out, win_lse = dual_bank_window_lse(
            ql_dec,
            qp_dec,
            jnp.concatenate([wk_new, zero_pad_kv]),
            jnp.concatenate([wp_new, zero_pad_pe]),
            win_nope,
            win_rope,
            sl_dec,
            win_bt,
            qsl_dec_j,
            rd_dec,
            mesh,
            nope_spec,
            rope_spec,
            window_size=window_size,
            sm_scale=sm_scale,
            k_scale=k_scale,
        )
        merged_dec, _ = merge_attn_lse_pair(
            torch.from_numpy(np.array(prefix_out.astype(jnp.float32), copy=True)),
            torch.from_numpy(np.array(prefix_lse.astype(jnp.float32), copy=True)),
            torch.from_numpy(np.array(win_out.astype(jnp.float32), copy=True)),
            torch.from_numpy(np.array(win_lse.astype(jnp.float32), copy=True)),
        )
        expected_dec, valid_dec = _dual_bank_ref(
            ql_dec,
            qp_dec,
            topk_dec,
            [1] * num_seqs,
            qsl_dec,
            seq_lens,
            src_kv_deq,
            src_kpe_deq,
            win_kv_deq,
            win_kpe_deq,
        )
        np.testing.assert_allclose(
            merged_dec.numpy()[valid_dec],
            expected_dec[valid_dec],
            rtol=2e-2,
            atol=2e-2,
        )
        assert np.all(np.isneginf(np.asarray(prefix_lse)[~valid_dec]))
        assert np.all(np.isneginf(np.asarray(win_lse)[~valid_dec]))


@pytest.mark.tpu_test
def test_dual_bank_prefix_read_lse_dcp2_real_kernel_tpu() -> None:
    """Exercise real dual_bank_prefix_read_lse on a 2-device DCP mesh,
    including page-table modulo and a token whose top-k lies solely on rank 0."""
    dcp_size = 2
    devices = jax.local_devices()
    if len(devices) < dcp_size or devices[0].platform != "tpu":
        pytest.skip(f"needs {dcp_size} TPU devices, got {len(devices)}")

    rng = np.random.default_rng(20270101)
    lkv_dim, rope_dim, num_heads = 512, 64, 16
    page_size, pages_per_seq, num_pages = 32, 4, 8
    seq_len, token_pad, topk = 64, 16, 128
    k_scale = 1.5
    sm_scale = 1.0 / math.sqrt(lkv_dim + rope_dim)
    kv_packing = sparse_mla_kernel.get_dtype_packing(jnp.float8_e4m3fn)

    nope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.NOPE,
        SparseKVCacheLayout.SPARSECORE,
        num_pages,
        page_size,
        lkv_dim,
        kv_packing,
    )
    rope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE,
        SparseKVCacheLayout.SPARSECORE,
        num_pages,
        page_size,
        rope_dim,
        kv_packing,
    )
    mesh = jax.sharding.Mesh(np.array(devices[:dcp_size]), (DCP_AXIS_NAME,))
    cache_spec = sparse_mla_cache_partition_spec(dcp_size, DCP_AXIS_NAME)

    kv_c_f32 = rng.standard_normal((seq_len, lkv_dim)).astype(np.float32)
    k_pe_f32 = rng.standard_normal((seq_len, rope_dim)).astype(np.float32)
    kv_c_fp8 = jnp.asarray(kv_c_f32 / k_scale).astype(jnp.float8_e4m3fn)
    k_pe_fp8 = jnp.asarray(k_pe_f32 / k_scale).astype(jnp.float8_e4m3fn)
    kv_c_deq = np.asarray(kv_c_fp8.astype(jnp.float32)) * k_scale
    k_pe_deq = np.asarray(k_pe_fp8.astype(jnp.float32)) * k_scale

    # Offset block table by num_pages to verify jnp.mod(block_tables, num_pages).
    local_bt = rng.permutation(num_pages)[:pages_per_seq].astype(np.int32)
    global_bt = jnp.asarray(local_bt + num_pages, dtype=jnp.int32)
    local_bt_j = jnp.asarray(local_bt, dtype=jnp.int32)
    src_nope = jnp.zeros(
        (dcp_size * nope_spec.shape[0], *nope_spec.shape[1:]),
        dtype=nope_spec.jax_dtype,
    )
    src_rope = jnp.zeros(
        (dcp_size * rope_spec.shape[0], *rope_spec.shape[1:]),
        dtype=rope_spec.jax_dtype,
    )
    sl_j = jnp.asarray([seq_len], dtype=jnp.int32)
    qsl_prefill_j = jnp.asarray([0, seq_len], dtype=jnp.int32)
    rd_prefill_j = jnp.asarray([0, 1, 1], dtype=jnp.int32)

    def _write_local(n_, r_, kc_, kp_, sl_, bt_, qsl_, rd_):
        return sparse_mla_write_kv_shard(
            n_,
            r_,
            kc_,
            kp_,
            sl_,
            bt_,
            qsl_,
            nope_spec=nope_spec,
            rope_spec=rope_spec,
            dcp_size=dcp_size,
            num_seqs=rd_[2],
        )

    src_nope, src_rope = jax.jit(
        shard_map.shard_map(
            _write_local,
            mesh=mesh,
            in_specs=(
                cache_spec,
                cache_spec,
                P(None, None),
                P(None, None),
                P(None),
                P(None),
                P(None),
                P(None),
            ),
            out_specs=(cache_spec, cache_spec),
            check_rep=False,
        )
    )(
        src_nope,
        src_rope,
        kv_c_fp8,
        k_pe_fp8,
        sl_j,
        local_bt_j,
        qsl_prefill_j,
        rd_prefill_j,
    )

    # Query 2 tokens: token 0 attends across both ranks; token 1 attends only even
    # global positions (rank 0 only, so rank 1 owns 0 entries and gets lse=-inf).
    ql = jnp.asarray(
        rng.standard_normal((token_pad, num_heads, lkv_dim)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    qp = jnp.asarray(
        rng.standard_normal((token_pad, num_heads, rope_dim)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    global_sel = [
        np.array([0, 1, 4, 5, 10, 11, 20, 21], dtype=np.int32),
        np.array([0, 2, 4, 6, 8, 10], dtype=np.int32),
    ]
    topk_dcp = np.full((dcp_size * token_pad, topk), -1, dtype=np.int32)
    for t, sel in enumerate(global_sel):
        for r in range(dcp_size):
            local_pos = sel[sel % dcp_size == r] // dcp_size
            topk_dcp[r * token_pad + t, : len(local_pos)] = local_pos

    qsl_q = jnp.asarray([0, 2], dtype=jnp.int32)
    rd_q = jnp.asarray([0, 1, 1], dtype=jnp.int32)
    out, lse = dual_bank_prefix_read_lse(
        ql,
        qp,
        src_nope,
        src_rope,
        jnp.asarray(topk_dcp, dtype=jnp.int32),
        global_bt,
        qsl_q,
        rd_q,
        mesh,
        nope_spec,
        rope_spec,
        sm_scale=sm_scale,
        k_scale=k_scale,
        dcp_size=dcp_size,
    )
    out_np = np.asarray(out.astype(jnp.float32))
    lse_np = np.asarray(lse.astype(jnp.float32))
    # Token 1 has zero rank-1 entries -> rank-1 LSE must be -inf.
    assert np.all(np.isneginf(lse_np[token_pad + 1]))

    merged, _ = merge_attn_lse_pair(
        torch.from_numpy(out_np[:token_pad].copy()),
        torch.from_numpy(lse_np[:token_pad].copy()),
        torch.from_numpy(out_np[token_pad:].copy()),
        torch.from_numpy(lse_np[token_pad:].copy()),
    )
    q_full = np.concatenate(
        [np.asarray(ql.astype(jnp.float32)), np.asarray(qp.astype(jnp.float32))],
        axis=-1,
    )
    for t, sel in enumerate(global_sel):
        keys = np.concatenate([kv_c_deq[sel], k_pe_deq[sel]], axis=-1)
        vals = kv_c_deq[sel]
        scores = q_full[t] @ keys.T * sm_scale
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        expected = probs @ vals
        np.testing.assert_allclose(merged.numpy()[t], expected, rtol=2e-2, atol=2e-2)
