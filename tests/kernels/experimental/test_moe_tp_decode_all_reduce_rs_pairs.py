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
"""2-stage chip-paired reduce-scatter + quantized wire (bf16/int16/int8) and
K3 decode schedule tests (compact_rows=16, w2_n_chunk, m=112 fixed rows).

The 8-device Pallas interpret-mode checks run this file as a script in a
subprocess with ``XLA_FLAGS=--xla_force_host_platform_device_count=8`` and
``detect_races=True`` to verify DMA/semaphore race-freedom, cross-rank bitwise
identity, padding semantics, and wire-precision bounds across both ``epilogue``
and ``epilogue_staged``, whole-chunk and piece-pipelined.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental import moe_tp_decode_nvfp4 as nvfp4_pkg
from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce, kernel_rg
from vllm_torchtpu.kernels.experimental.moe_tp_decode import kernel as fp8_kernel
from vllm_torchtpu.kernels.experimental.moe_tp_decode_nvfp4 import (
    kernel as nvfp4_kernel,
)


def _tpu7x():
    return pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


def _glm52_ep2tp4_shapes(m: int):
    sds = jax.ShapeDtypeStruct
    e, el, h, i, fs = 256, 128, 6144, 512, 256
    return (
        sds((m, h), jnp.bfloat16),
        sds((m, e), jnp.float32),
        sds((e,), jnp.float32),
        sds((el, h, 2 * i), jnp.float4_e2m1fn),
        sds((el, i, h), jnp.float4_e2m1fn),
        sds((el, h // 512, 1, 2 * i), jnp.float32),
        sds((el, i // 512, 1, h), jnp.float32),
        sds((h, 2 * fs), jnp.float8_e4m3fn),
        sds((2 * fs,), jnp.float32),
        sds((fs, h), jnp.float8_e4m3fn),
        sds((h,), jnp.float32),
    )


# ---------------------------------------------------------------------------
# Spec, naming, VMEM, and admission checks
# ---------------------------------------------------------------------------


def test_make_spec_rs_pairs_and_ag_pairs_threshold(monkeypatch):
    """AG_PAIRS=48 disables chip-paired AG at m=16, 32; AG_PAIRS=16 enables it.
    rs_pair_rows clamps cleanly to {0, tile_rows, m} and normalizes wire."""
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)

    # AG_PAIRS=48 leaves m=16, 32 flat; AG_PAIRS=16 activates chip-paired AG.
    for m in (16, 32):
        s48 = all_reduce.make_spec(8, m, 6144, pair_rows=48, piece_rows=16)
        s16 = all_reduce.make_spec(8, m, 6144, pair_rows=16, piece_rows=16)
        assert s48.pair_rows == 0 and not s48.pairs(m)
        assert s16.pair_rows == 16 and s16.pairs(m)

    # rs_pair_rows clamping & wire normalization
    s_off = all_reduce.make_spec(
        8, 32, 6144, pair_rows=16, rs_pair_rows=64, wire="int16"
    )
    assert s_off.rs_pair_rows == 0 and s_off.wire == "bf16"

    s_trim = all_reduce.make_spec(
        8, 96, 6144, pair_rows=16, piece_rows=16, rs_pair_rows=16, wire="INT16"
    )
    assert s_trim.rs_pair_rows == 16 and s_trim.wire == "int16"
    assert s_trim.rs_pairs(16) and s_trim.rs_pairs(96) and not s_trim.rs_pairs(8)
    assert all_reduce.kernel_name(s_trim).endswith(
        "-rspairs_16_int16-pairs_16-pieces_16"
    )

    s_full = all_reduce.make_spec(8, 96, 6144, rs_pair_rows=48, wire="bf16")
    assert s_full.rs_pair_rows == 96 and s_full.wire == "bf16"
    assert not s_full.rs_pairs(16) and s_full.rs_pairs(96)
    assert all_reduce.kernel_name(s_full).endswith("-rspairs_96")

    s_i8 = all_reduce.make_spec(8, 96, 6144, rs_pair_rows=16, wire="int8")
    assert all_reduce.kernel_name(s_i8).endswith("-rspairs_16_int8")

    with pytest.raises(ValueError, match="wire must be one of"):
        all_reduce.make_spec(8, 96, 6144, rs_pair_rows=16, wire="fp4")
    with pytest.raises(ValueError, match="even n"):
        all_reduce.make_spec(3, 96, 1536, rs_pair_rows=16, wire="int16")


def test_compact_fixed_rows_and_vmem_plan_m112_m128(monkeypatch):
    """compact_fixed_rows keeps 8 rows through m=128; compact_rows=16 cancels
    int16 RS VMEM overhead and keeps nb=4 through m=128 at GLM-5.2 EP2xTP4."""
    info = _tpu7x()
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)

    for m in (16, 32, 48, 64, 80, 96, 112, 128):
        assert nvfp4_kernel.compact_fixed_rows(m) == 8
        assert nvfp4_kernel.compact_fixed_rows(m, 16) == 8
    assert nvfp4_kernel.compact_fixed_rows(160) == 16
    assert nvfp4_kernel.compact_fixed_rows(192) == 16
    assert nvfp4_kernel.compact_fixed_rows(160, 16) == 16

    for m in (16, 32, 64, 80, 96, 112, 128):
        shapes = _glm52_ep2tp4_shapes(m)
        assert nvfp4_pkg.can_use_moe_tp_decode_nvfp4(
            *shapes,
            topk=8,
            n_ranks=8,
            w2_n_chunk=1024,
            ag_pairs=16,
            exchange_pieces=16,
            rs_pairs=16,
            ar_wire="int16",
            row_buckets=nvfp4_pkg.EXTENDED_ROW_BUCKETS,
            compact=True,
            compact_rows=16,
        ), m
        spec_base = all_reduce.make_spec(8, m, 6144, 48, 16)
        spec_k3 = all_reduce.make_spec(8, m, 6144, 16, 16, 16, "int16")
        plan_base = nvfp4_kernel._select_vmem_plan(
            m,
            6144,
            512,
            12,
            1,
            1,
            256,
            256,
            info,
            spec_base,
            compact=True,
            compact_rows=32,
            local_experts=128,
        )
        plan_k3 = nvfp4_kernel._select_vmem_plan(
            m,
            6144,
            512,
            12,
            1,
            1,
            256,
            256,
            info,
            spec_k3,
            compact=True,
            compact_rows=16,
            local_experts=128,
        )
        assert plan_base is not None and plan_k3 is not None
        assert plan_k3[0] == 4, (m, plan_k3)
        # compact_rows=16 savings nearly cancel int16 RS VMEM overhead.
        if m >= 64:
            assert plan_k3[1] - plan_base[1] < 256 * 1024, (m, plan_base, plan_k3)

    # Invalid compact_rows refused cleanly.
    assert not nvfp4_pkg.can_use_moe_tp_decode_nvfp4(
        *_glm52_ep2tp4_shapes(96),
        topk=8,
        n_ranks=8,
        compact=True,
        compact_rows=24,
    )


def test_kernel_names_with_rs_pairs_and_k3_options(monkeypatch):
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    name = nvfp4_pkg.kernel_name(
        128,
        96,
        6144,
        512,
        256,
        8,
        256,
        fast=True,
        pair_rows=16,
        piece_rows=16,
        rs_pair_rows=16,
        wire="int16",
        compact=True,
        compact_rows=16,
        w2_n_chunk=1024,
    )
    assert "-nc_1024-" in name
    assert name.endswith("-rspairs_16_int16-pairs_16-pieces_16-fast-cp16")

    name_default_cp = nvfp4_pkg.kernel_name(
        128,
        96,
        6144,
        512,
        256,
        8,
        256,
        fast=True,
        pair_rows=16,
        piece_rows=16,
        rs_pair_rows=16,
        wire="bf16",
        compact=True,
        compact_rows=32,
        w2_n_chunk=2048,
    )
    assert "-nc_" not in name_default_cp
    assert name_default_cp.endswith("-rspairs_16-pairs_16-pieces_16-fast-cp")

    assert "-rspairs_16_int16" in fp8_kernel.kernel_name(
        128,
        96,
        6144,
        512,
        256,
        8,
        256,
        fast=True,
        pair_rows=16,
        piece_rows=16,
        rs_pair_rows=16,
        wire="int16",
    )
    assert "-rspairs_16_int8" in kernel_rg.kernel_name(
        128,
        96,
        6144,
        512,
        256,
        8,
        256,
        pair_rows=16,
        piece_rows=16,
        rs_pair_rows=16,
        wire="int8",
    )


def test_tpu7x_lowering_k3_8_and_16_ranks(monkeypatch):
    """Verify Mosaic TPU7x lowering succeeds for both n=8 (2x2x1) and n=16 (2x2x2)
    with 2-stage int16 chip-paired RS, compact_rows=16, and w2_n_chunk=1024."""
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("d",))
    sds = jax.ShapeDtypeStruct
    specs = (P("d"), P("d"), P(), P(), P(), P()) + (P("d"),) * 8

    def _make_run(nr: int, cp: bool):
        def run(x_, sc_, b_, nv_, rk_, e0_, *w_):
            return nvfp4_pkg.moe_tp_decode_nvfp4(
                x_,
                sc_,
                b_,
                nv_,
                rk_,
                *w_,
                e0_,
                routed_scale=2.5,
                topk=8,
                n_ranks=nr,
                fast=True,
                w2_n_chunk=1024,
                ag_pairs=16,
                exchange_pieces=16,
                rs_pairs=16,
                ar_wire="int16",
                compact=cp,
                compact_rows=16,
            )

        return run

    for n_ranks, m in ((8, 16), (8, 32), (8, 96), (8, 112), (16, 96)):
        shapes = _glm52_ep2tp4_shapes(m)
        use_cp = m >= 64
        x, sc, b, *w = shapes
        sc_i32 = sds((), jnp.int32)
        args = (x, sc, b, sc_i32, sc_i32, sc_i32, *w)

        fn = jax.jit(
            jax.shard_map(
                _make_run(n_ranks, use_cp),
                mesh=mesh,
                in_specs=specs,
                out_specs=P("d"),
                check_vma=False,
            )
        )
        hlo = fn.trace(*args).lower(lowering_platforms=("tpu",)).as_text()
        assert "tpu_custom_call" in hlo
        assert "-nc_1024-" in hlo
        assert "-rspairs_16_int16-pairs_16-pieces_16-fast" in hlo
        if use_cp:
            assert "-cp16" in hlo


def test_fast_pairs_spec_vmem_and_tpu7x_lowering(monkeypatch):
    """Verify fast_pairs spec/naming, VMEM savings, and TPU7x lowering for 8c & 16c."""
    info = _tpu7x()
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    s_std = all_reduce.make_spec(8, 48, 6144, 32, 16, 32, "int16", fast_pairs=False)
    s_fp = all_reduce.make_spec(8, 48, 6144, 32, 0, 32, "int16", fast_pairs=True)
    assert s_fp.fast_pairs and not s_std.fast_pairs
    assert "-rspairs_48_int16_fp-pairs_48" in all_reduce.kernel_name(s_fp)
    assert all_reduce.vmem_bytes(s_fp, info) < all_reduce.vmem_bytes(s_std, info)

    # fast_pairs=True without rs_pairs clamps cleanly to False.
    s_off = all_reduce.make_spec(8, 48, 6144, 48, 16, 0, "bf16", fast_pairs=True)
    assert not s_off.fast_pairs

    mesh = Mesh(np.asarray(jax.devices()[:1]), ("d",))
    sds = jax.ShapeDtypeStruct
    specs = (P("d"), P("d"), P(), P(), P(), P()) + (P("d"),) * 8
    for n_ranks, m, cp in (
        (8, 32, False),
        (8, 48, True),
        (8, 96, True),
        (16, 96, True),
    ):
        x, sc, b, *w = _glm52_ep2tp4_shapes(m)
        sc_i32 = sds((), jnp.int32)
        fn = jax.jit(
            jax.shard_map(
                lambda x_, sc_, b_, nv_, rk_, e0_, *w_, nr=n_ranks, c=cp: (
                    nvfp4_pkg.moe_tp_decode_nvfp4(
                        x_,
                        sc_,
                        b_,
                        nv_,
                        rk_,
                        *w_,
                        e0_,
                        routed_scale=2.5,
                        topk=8,
                        n_ranks=nr,
                        fast=True,
                        w2_n_chunk=1024,
                        ag_pairs=32,
                        exchange_pieces=0,
                        rs_pairs=32,
                        ar_wire="int16",
                        ar_fast_pairs=True,
                        compact=c,
                        compact_rows=16,
                    )
                ),
                mesh=mesh,
                in_specs=specs,
                out_specs=P("d"),
                check_vma=False,
            )
        )
        hlo = (
            fn.trace(x, sc, b, sc_i32, sc_i32, sc_i32, *w)
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
        assert "tpu_custom_call" in hlo
        assert "_int16_fp-" in hlo


def test_k3_env_parsing_and_resolve_rs_pairs(monkeypatch):
    """Verify new K3 env knobs and _resolve_ar_rs_pairs precedence."""
    from vllm_torchtpu.layers.adapter import moe_tp_decode as fp8_adapter

    for k in (
        "TPU_MOE_TP_DECODE_AG_PAIRS",
        "TPU_MOE_TP_DECODE_RS_PAIRS",
        "TPU_MOE_TP_DECODE_AR_WIRE",
        "TPU_MOE_TP_DECODE_NVFP4_COMPACT_ROWS",
        "TPU_MOE_TP_DECODE_NVFP4_W2_N_CHUNK",
    ):
        monkeypatch.delenv(k, raising=False)

    assert envs.TPU_MOE_TP_DECODE_RS_PAIRS == 0
    assert envs.TPU_MOE_TP_DECODE_AR_WIRE == "bf16"
    assert envs.TPU_MOE_TP_DECODE_NVFP4_COMPACT_ROWS == 32
    assert envs.TPU_MOE_TP_DECODE_NVFP4_W2_N_CHUNK == 2048
    assert fp8_adapter._resolve_ar_rs_pairs(16) == (0, "bf16")

    # Setting AR_WIRE=int16 with unset RS_PAIRS inherits AG_PAIRS.
    monkeypatch.setenv("TPU_MOE_TP_DECODE_AR_WIRE", "int16")
    assert fp8_adapter._resolve_ar_rs_pairs(16) == (16, "int16")
    assert fp8_adapter._resolve_ar_rs_pairs(0) == (0, "bf16")

    # Explicit RS_PAIRS=0 overrides AR_WIRE inheritance.
    monkeypatch.setenv("TPU_MOE_TP_DECODE_RS_PAIRS", "0")
    assert fp8_adapter._resolve_ar_rs_pairs(16) == (0, "bf16")

    # Explicit RS_PAIRS=16 wins regardless of AG_PAIRS.
    monkeypatch.setenv("TPU_MOE_TP_DECODE_RS_PAIRS", "16")
    assert fp8_adapter._resolve_ar_rs_pairs(0) == (16, "int16")

    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_COMPACT_ROWS", "16")
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_W2_N_CHUNK", "1024")
    assert envs.TPU_MOE_TP_DECODE_NVFP4_COMPACT_ROWS == 16
    assert envs.TPU_MOE_TP_DECODE_NVFP4_W2_N_CHUNK == 1024

    # Validation errors
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_COMPACT_ROWS", "24")
    with pytest.raises(ValueError, match="COMPACT_ROWS"):
        _ = envs.TPU_MOE_TP_DECODE_NVFP4_COMPACT_ROWS

    monkeypatch.setenv("TPU_MOE_TP_DECODE_AR_WIRE", "fp4")
    with pytest.raises(ValueError, match="AR_WIRE"):
        _ = envs.TPU_MOE_TP_DECODE_AR_WIRE

    monkeypatch.setenv("TPU_MOE_TP_DECODE_RS_PAIRS", "-1")
    with pytest.raises(ValueError, match="RS_PAIRS"):
        _ = envs.TPU_MOE_TP_DECODE_RS_PAIRS


# ---------------------------------------------------------------------------
# 8-device Pallas CPU interpret-mode + race-detector verification
# ---------------------------------------------------------------------------


def _run_staged_standalone(spec: all_reduce.AllReduceSpec):
    """Standalone wrapper exercising all_reduce.epilogue_staged (the NVFP4 path)."""

    def body(meta_ref, x_ref, out_ref, *ar_scr):
        all_reduce.prologue(spec)
        nv = jnp.minimum(jnp.maximum(meta_ref[0], 0), spec.m)
        valid = jax.lax.broadcasted_iota(jnp.int32, (spec.m, spec.h), 0) < nv
        out_ref[...] = jnp.where(valid, x_ref[...], jnp.bfloat16(0.0))
        all_reduce.epilogue_staged(
            spec,
            meta_ref[1],
            meta_ref[0],
            out_ref,
            ar_scr,
        )

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct((spec.m, spec.h), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem],
            out_specs=vmem,
            scratch_shapes=all_reduce.scratch_shapes(spec),
        ),
        compiler_params=pltpu.CompilerParams(collective_id=all_reduce.COLLECTIVE_ID),
        name=all_reduce.kernel_name(spec) + "-staged",
    )


def _worker_8dev_verify() -> dict:
    """Runs inside a subprocess with 8 CPU devices and Pallas race detection."""
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call

    pltpu.get_tpu_info = _tpu7x
    assert jax.device_count() == 8, f"expected 8 devices, got {jax.device_count()}"
    mesh = Mesh(np.asarray(jax.devices()), ("d",))

    def _get_sharded(m, h, ag_p, pieces, rs_p, wire, staged):
        key = (m, h, ag_p, pieces, rs_p, wire, staged)
        if key not in compiled:
            spec = all_reduce.make_spec(8, m, h, ag_p, pieces, rs_p, wire)
            call = (
                _run_staged_standalone(spec) if staged else all_reduce.standalone(spec)
            )
            compiled[key] = (
                spec,
                jax.shard_map(
                    lambda meta, x: call(meta.reshape((2,)), x.reshape((m, h)))[None],
                    mesh=mesh,
                    in_specs=(P("d"), P("d")),
                    out_specs=P("d"),
                    check_vma=False,
                ),
            )
        return compiled[key]

    compiled: dict[tuple, tuple] = {}
    results = []
    # 1. Exhaustive selftest + race detection across epilogue & epilogue_staged,
    #    whole-chunk & pieced, bf16/int16/int8, m in (16, 32, 96).
    configs = [
        (16, 2048, 16, 0, 16, "bf16", False),
        (16, 2048, 16, 0, 16, "int16", False),
        (16, 2048, 16, 0, 16, "int16", True),
        (16, 2048, 16, 16, 16, "bf16", True),
        (16, 2048, 16, 16, 16, "int16", True),
        (16, 2048, 16, 16, 16, "int8", True),
        (32, 2048, 16, 0, 16, "int16", False),
        (32, 2048, 16, 16, 16, "bf16", True),
        (32, 2048, 16, 16, 16, "int16", True),
        (32, 2048, 16, 16, 16, "int8", True),
        (96, 6144, 16, 16, 16, "bf16", True),
        (96, 6144, 16, 16, 16, "int16", True),
        (96, 6144, 16, 16, 16, "int8", True),
    ]
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        for cfg in configs:
            m, h, ag_p, pieces, rs_p, wire, staged = cfg
            spec, sharded = _get_sharded(*cfg)
            x_np = all_reduce.selftest_inputs(spec)
            x_bf16 = jnp.asarray(x_np, jnp.bfloat16)
            for nv in all_reduce.selftest_row_counts(spec):
                metas = jnp.asarray([[nv, r] for r in range(8)], jnp.int32)
                out = sharded(metas, x_bf16)
                out.block_until_ready()
                assert not interpret_pallas_call.races.races_found, (
                    f"race found on {(cfg, nv)}"
                )
                out_bits = np.asarray(out.view(jnp.uint16))
                for r in range(1, 8):
                    assert np.array_equal(out_bits[r], out_bits[0]), (
                        f"rank {r} != rank 0 on {(cfg, nv)}"
                    )
                if nv < m:
                    assert np.all(out_bits[0, nv:] == 0), (
                        f"padding not +0.0 on {(cfg, nv)}"
                    )
                out_f32 = np.asarray(out[0], np.float32)
                assert all_reduce.selftest_ok(spec, x_np, out_f32, nv), (
                    f"selftest_ok failed on {(cfg, nv)}"
                )

        # 2. Wire precision comparison on realistic heavy-tail decode activations
        #    (Gaussian + sparse column outliers + zero column + tiny column).
        rng = np.random.default_rng(42)
        accuracy = {}
        for m, h in ((16, 2048), (32, 2048), (96, 6144)):
            x_f32 = rng.standard_normal((8, m, h)).astype(np.float32) * 0.5
            x_f32[:, :, ::64] *= 25.0
            x_f32[:, :, 1] = 0.0
            x_f32[:, :, 2] *= 1e-5
            x_bf16 = jnp.asarray(x_f32, jnp.bfloat16)
            x_q = np.asarray(x_bf16, np.float32)
            oracle = np.asarray(
                jnp.asarray(x_q.sum(axis=0, dtype=np.float32), jnp.bfloat16),
                np.float32,
            )
            oracle_norm = float(np.linalg.norm(oracle))
            row_acc = {}
            for wire in ("bf16", "int16", "int8"):
                _, sharded = _get_sharded(m, h, 16, 16, 16, wire, True)
                metas = jnp.asarray([[m, r] for r in range(8)], jnp.int32)
                out = sharded(metas, x_bf16)
                out.block_until_ready()
                assert not interpret_pallas_call.races.races_found
                out_f32 = np.asarray(out[0], np.float32)
                assert np.all(np.isfinite(out_f32))
                assert np.all(out_f32[:, 1] == 0.0)
                rel_l2 = float(np.linalg.norm(out_f32 - oracle)) / oracle_norm
                row_acc[wire] = rel_l2
            assert row_acc["int16"] <= 1.2e-3, (m, h, row_acc)
            assert row_acc["int16"] * 2.5 < row_acc["bf16"], (m, h, row_acc)
            assert row_acc["int8"] <= 2.5e-2, (m, h, row_acc)
            accuracy[f"m{m}_h{h}"] = row_acc
            results.append((m, h, row_acc))
    return {"ok": True, "accuracy": accuracy}


def test_rs_pairs_8dev_interpret_race_free_and_precision():
    """Run the 8-device Pallas interpret + race-detector suite in a subprocess."""
    env = dict(os.environ)
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    env["JAX_PLATFORMS"] = "cpu"
    proc = subprocess.run(
        [sys.executable, __file__, "--worker"],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, (
        f"8-device interpret worker failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True


if __name__ == "__main__" and "--worker" in sys.argv:
    print(json.dumps(_worker_8dev_verify()))
