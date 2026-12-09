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
"""CPU unit tests for 80/96/112/128-row opt-in decode fast-path extensions."""

from __future__ import annotations

from unittest.mock import Mock

import jax
import jax.numpy as jnp
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental import moe_tp_decode_nvfp4 as nvfp4_pkg
from vllm_torchtpu.kernels.experimental.moe_tp_decode_nvfp4 import (
    kernel as nvfp4_kernel,
)
from vllm_torchtpu.kernels.experimental.small_collectives import dcp_lse_combine
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla
from vllm_torchtpu.kernels.quantized_matmul import fp8_oproj_all_reduce
from vllm_torchtpu.layers.adapter import moe_tp_decode_nvfp4 as nvfp4_adapter
from vllm_torchtpu.layers.adapter import small_all_reduce_op
from vllm_torchtpu.layers.adapter.linear_common import FP8_PALLAS_N_ATTR

FP4 = jnp.float4_e2m1fn
FP8 = jnp.float8_e4m3fn
BF16 = jnp.bfloat16
F32 = jnp.float32

GLM52_TP8 = dict(h=6144, e=256, i=256, fs=256, topk=8, b13=512, b2=256, ep=1)
GLM52_EP2TP4 = dict(h=6144, e=256, i=512, fs=256, topk=8, b13=512, b2=512, ep=2)
GLM52_EP2TP4_B256 = dict(h=6144, e=256, i=512, fs=256, topk=8, b13=512, b2=256, ep=2)


def _tpu7x():
    return pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


def _nvfp4_shapes(m: int, cfg: dict):
    sds = jax.ShapeDtypeStruct
    h, i, fs = cfg["h"], cfg["i"], cfg["fs"]
    e_global = cfg["e"]
    el = e_global // cfg["ep"]
    b13, b2 = cfg["b13"], cfg["b2"]
    return (
        sds((m, h), BF16),
        sds((m, e_global), F32),
        sds((e_global,), F32),
        sds((el, h, 2 * i), FP4),
        sds((el, i, h), FP4),
        sds((el, h // b13, 1, 2 * i), F32),
        sds((el, i // b2, 1, h), F32),
        sds((h, 2 * fs), FP8),
        sds((2 * fs,), F32),
        sds((fs, h), FP8),
        sds((h,), F32),
    )


def test_new_decode_bucket_env_flags_default_off(monkeypatch):
    for name, expected in [
        ("TPU_MOE_TP_DECODE_NVFP4_ROWS_ABOVE_64", False),
        ("TPU_FUSED_OPROJ_AR_ABOVE_96", False),
        ("TPU_DCP_MLA_MIXED_BODY_SMALL_MAX_TOKENS", 0),
        ("TPU_DCP_ONLINE_LSE_COMBINE_MAX_SINGLE_PASS_TOKENS", 0),
    ]:
        monkeypatch.delenv(name, raising=False)
        assert envs.environment_variables[name]() == expected


def test_nvfp4_row_bucket_constants():
    assert nvfp4_pkg.ROW_BUCKETS == (16, 32, 48, 64, 80, 96)
    assert nvfp4_pkg.EXTENDED_ROW_BUCKETS == (16, 32, 48, 64, 80, 96, 112, 128)
    assert nvfp4_adapter._row_buckets(False) == nvfp4_pkg.ROW_BUCKETS
    assert nvfp4_adapter._row_buckets(True) == nvfp4_pkg.EXTENDED_ROW_BUCKETS


@pytest.mark.parametrize(
    "cfg",
    [GLM52_EP2TP4, GLM52_TP8, GLM52_EP2TP4_B256],
    ids=["ep2tp4_b512", "tp8_b256", "ep2tp4_b256"],
)
def test_nvfp4_can_use_default_vs_extended_row_buckets(monkeypatch, cfg):
    monkeypatch.setattr(nvfp4_kernel.pltpu, "get_tpu_info", _tpu7x)

    # Default ROW_BUCKETS admits 16..96 and rejects 112, 128, 256.
    for m in (16, 32, 48, 64, 80, 96):
        assert (
            nvfp4_pkg.can_use_moe_tp_decode_nvfp4(
                *_nvfp4_shapes(m, cfg), topk=cfg["topk"], n_ranks=8
            )
            is True
        ), f"Expected default admission at m={m}"
    for m in (112, 128, 256):
        assert (
            nvfp4_pkg.can_use_moe_tp_decode_nvfp4(
                *_nvfp4_shapes(m, cfg), topk=cfg["topk"], n_ranks=8
            )
            is False
        ), f"Expected default rejection at m={m}"

    # EXTENDED_ROW_BUCKETS admits 112 and 128 on TPU7x VMEM and rejects 256.
    for m in (16, 32, 48, 64, 80, 96, 112, 128):
        assert (
            nvfp4_pkg.can_use_moe_tp_decode_nvfp4(
                *_nvfp4_shapes(m, cfg),
                topk=cfg["topk"],
                n_ranks=8,
                row_buckets=nvfp4_pkg.EXTENDED_ROW_BUCKETS,
            )
            is True
        ), f"Expected extended admission at m={m}"
    assert (
        nvfp4_pkg.can_use_moe_tp_decode_nvfp4(
            *_nvfp4_shapes(256, cfg),
            topk=cfg["topk"],
            n_ranks=8,
            row_buckets=nvfp4_pkg.EXTENDED_ROW_BUCKETS,
        )
        is False
    )


def test_nvfp4_adapter_op_body_routes_112_and_128_only_when_enabled(monkeypatch):
    monkeypatch.setattr(nvfp4_kernel.pltpu, "get_tpu_info", _tpu7x)
    calls: list[tuple[str, int]] = []

    def fake_decode(x, scores, bias, n_valid, rank, *weights_and_e0, **kwargs):
        calls.append(("decode", int(x.shape[0])))
        return x + jnp.asarray(1.0, dtype=x.dtype)

    def fake_tp_chain(x, scores, bias, is_pad, *rest):
        calls.append(("tp_chain", int(x.shape[0])))
        return x + jnp.asarray(2.0, dtype=x.dtype)

    monkeypatch.setattr(nvfp4_adapter.kernel, "moe_tp_decode_nvfp4", fake_decode)
    monkeypatch.setattr(nvfp4_adapter.fp8_decode, "_tp_chain", fake_tp_chain)
    monkeypatch.setattr(jax.lax, "psum", lambda v, _axis: v)

    cfg = dict(h=2048, e=16, i=512, fs=128, topk=4, b13=512, b2=512, ep=2)

    def _run_for(rows_above_64: bool, n_rows: int) -> tuple[str, int, tuple[int, ...]]:
        calls.clear()
        statics = nvfp4_adapter._OpStatics(
            topk=cfg["topk"],
            routed_scale=1.0,
            activation="silu",
            use_sparse_core=False,
            onehot_threshold=64,
            use_ep=True,
            prefill_above=None,
            fast=True,
            hbm_operands=False,
            ag_pairs=64,
            exchange_pieces=64,
            pad_rows=True,
            rows_above_64=rows_above_64,
        )
        body = nvfp4_adapter._op_body(statics, n_ranks=8, axis="d")
        el = cfg["e"] // cfg["ep"]
        x = jnp.zeros((n_rows, cfg["h"]), dtype=BF16)
        scores = jnp.zeros((n_rows, cfg["e"]), dtype=F32)
        bias = jnp.zeros((cfg["e"],), dtype=F32)
        pad_mask = jnp.zeros((256,), dtype=jnp.bool_)
        w13 = jnp.zeros((el, cfg["h"], 2 * cfg["i"]), dtype=FP4)
        w2 = jnp.zeros((el, cfg["i"], cfg["h"]), dtype=FP4)
        s13 = jnp.ones((el, cfg["h"] // cfg["b13"], 1, 2 * cfg["i"]), dtype=F32)
        s2 = jnp.ones((el, cfg["i"] // cfg["b2"], 1, cfg["h"]), dtype=F32)
        sw13 = jnp.zeros((cfg["h"], 2 * cfg["fs"]), dtype=FP8)
        ss13 = jnp.ones((2 * cfg["fs"],), dtype=F32)
        sw2 = jnp.zeros((cfg["fs"], cfg["h"]), dtype=FP8)
        ss2 = jnp.ones((cfg["h"],), dtype=F32)
        rank = jnp.zeros((1,), dtype=jnp.int32)
        e0 = jnp.zeros((1,), dtype=jnp.int32)
        out = body(
            x, scores, bias, pad_mask, w13, w2, s13, s2, sw13, ss13, sw2, ss2, rank, e0
        )
        assert len(calls) == 1
        return calls[0][0], calls[0][1], tuple(out.shape)

    # Flag OFF: 80 and 96 take decode; 100, 112, 128 fall back to _tp_chain.
    assert _run_for(False, 72) == ("decode", 80, (72, 2048))
    assert _run_for(False, 80) == ("decode", 80, (80, 2048))
    assert _run_for(False, 96) == ("decode", 96, (96, 2048))
    assert _run_for(False, 100) == ("tp_chain", 100, (100, 2048))
    assert _run_for(False, 112) == ("tp_chain", 112, (112, 2048))
    assert _run_for(False, 128) == ("tp_chain", 128, (128, 2048))

    # Flag ON: 100 pads to 112, 120 pads to 128, 112 and 128 run decode directly;
    # 160 falls back to _tp_chain.
    assert _run_for(True, 100) == ("decode", 112, (100, 2048))
    assert _run_for(True, 112) == ("decode", 112, (112, 2048))
    assert _run_for(True, 120) == ("decode", 128, (120, 2048))
    assert _run_for(True, 128) == ("decode", 128, (128, 2048))
    assert _run_for(True, 160) == ("tp_chain", 160, (160, 2048))


def test_fused_oproj_above_96_gate(monkeypatch):
    assert fp8_oproj_all_reduce.LIMIT_M == 96
    # The opt-in limit is the kernel's VMEM bound (256 rows); the cap below
    # comes from TPU_FUSED_OPROJ_AR_MAX_ROWS.
    assert fp8_oproj_all_reduce.EXTENDED_LIMIT_M == 256

    mm_ar = Mock(name="mm_ar")
    uv_mm_ar = Mock(name="uv_mm_ar")
    monkeypatch.setattr(small_all_reduce_op, "_MM_AR_OP", mm_ar)
    monkeypatch.setattr(small_all_reduce_op, "_UV_MM_AR_OP", uv_mm_ar)
    monkeypatch.setattr(
        small_all_reduce_op, "_RANK", torch.tensor([0], dtype=torch.int32)
    )
    monkeypatch.setattr(small_all_reduce_op, "_CORES", 8)
    monkeypatch.setattr(small_all_reduce_op, "_MESH_RANKS", tuple(range(8)))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(small_all_reduce_op.shape_variants, "in_warmup", lambda: True)

    class _Layer:
        def __init__(self):
            self.weight = torch.zeros(1024, 6144).to(torch.float8_e4m3fn)
            self.weight_scale = torch.ones(6144)
            self.bias = None
            self.reduce_results = True
            self.tp_size = 8
            setattr(self, FP8_PALLAS_N_ATTR, 6144)

        def __call__(self, x):
            return (torch.zeros(x.shape[0], 6144, dtype=x.dtype), None)

    class _Attn:
        W_UV = torch.zeros(8, 512, 128, dtype=torch.bfloat16)
        W_UV_scale = None

    layer = _Layer()
    attn = _Attn()

    # Default TPU_FUSED_OPROJ_AR_ABOVE_96=False clamps fused_max_rows() at 96.
    monkeypatch.setattr(envs, "TPU_FUSED_OPROJ_AR_MAX_ROWS", 128)
    monkeypatch.setattr(envs, "TPU_FUSED_OPROJ_AR_ABOVE_96", False)
    assert small_all_reduce_op.fused_max_rows() == 96
    for rows, expected in [(80, True), (96, True), (112, False), (128, False)]:
        mm_ar.reset_mock()
        small_all_reduce_op.row_parallel_or(
            torch.zeros(rows, 1024, dtype=torch.bfloat16), layer
        )
        assert mm_ar.called is expected
        assert small_all_reduce_op.uv_oproj_fits(rows, attn, layer) is expected

    # Opt-in TPU_FUSED_OPROJ_AR_ABOVE_96=True unlocks 112 and 128 rows.
    monkeypatch.setattr(envs, "TPU_FUSED_OPROJ_AR_ABOVE_96", True)
    assert small_all_reduce_op.fused_max_rows() == 128
    for rows, expected in [
        (80, True),
        (96, True),
        (112, True),
        (128, True),
        (129, False),
    ]:
        mm_ar.reset_mock()
        small_all_reduce_op.row_parallel_or(
            torch.zeros(rows, 1024, dtype=torch.bfloat16), layer
        )
        assert mm_ar.called is expected
        assert small_all_reduce_op.uv_oproj_fits(rows, attn, layer) is expected


def test_dcp_online_lse_combine_single_pass_override():
    # Default max_single_pass_tokens=96 splits 112 -> (64, 48) and 128 -> (64, 64).
    assert dcp_lse_combine.combine_token_chunks(80, 64, 8, 512, "pairs") == (80,)
    assert dcp_lse_combine.combine_token_chunks(96, 64, 8, 512, "pairs") == (96,)
    assert dcp_lse_combine.combine_token_chunks(112, 64, 8, 512, "pairs") == (64, 48)
    assert dcp_lse_combine.combine_token_chunks(128, 64, 8, 512, "pairs") == (64, 64)

    # Raising max_single_pass_tokens=128 keeps 112 and 128 single-pass (22.18 MiB
    # and 25.31 MiB <= 25.60 MiB VMEM budget), while 256 still chunks into (128, 128)
    # because 256 exceeds VMEM budget.
    for t in (80, 96, 112, 128):
        assert dcp_lse_combine.combine_token_chunks(
            t, 64, 8, 512, "pairs", max_single_pass_tokens=128
        ) == (t,)
        assert (
            dcp_lse_combine.online_lse_combine_supported(
                t, 64, 8, 512, "pairs", max_single_pass_tokens=128
            )
            is True
        )
    assert dcp_lse_combine.combine_token_chunks(
        256, 64, 8, 512, "pairs", max_single_pass_tokens=128
    ) == (128, 128)


def test_sparse_mla_mixed_body_small_max_tokens_signature():
    import inspect

    sig = inspect.signature(sparse_mla.sparse_ragged_paged_attention)
    assert (
        sig.parameters["mixed_body_small_max_tokens"].default
        == sparse_mla.MIXED_BODY_MAX_SKIP_TOKENS
        == 64
    )
