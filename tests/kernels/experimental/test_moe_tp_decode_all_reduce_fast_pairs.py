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
"""Tests for pipelined 2-stage chip-paired bf16 MoE decode all-reduce
(`fast_pairs`) and 2-half pipelined RS/AG overlap (`fast_pairs_halves`).

The 8-device Pallas TPU interpret-mode checks run this file as a script in a
subprocess with ``XLA_FLAGS=--xla_force_host_platform_device_count=8`` and
``detect_races=True`` to verify DMA/semaphore race-freedom, cross-rank bitwise
identity, exact 0-ULP parity between ``fast_pairs`` and ``fast_pairs_halves``,
padding semantics, and TPU v7x MLIR export.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce
from vllm_torchtpu.kernels.experimental.moe_tp_decode import kernel as fp8_kernel


def _tpu7x():
    return pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


def test_make_spec_and_kernel_name_fast_pairs_halves(monkeypatch):
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    assert envs.TPU_MOE_TP_DECODE_AR_FAST_PAIRS is False
    assert envs.TPU_MOE_TP_DECODE_AR_FAST_PAIRS_HALVES is False

    # rs_pair_rows without fast_pairs is rejected explicitly.
    with pytest.raises(ValueError, match="requires fast_pairs"):
        all_reduce.make_spec(8, 96, 6144, rs_pair_rows=32)

    with pytest.raises(ValueError, match="even n"):
        all_reduce.make_spec(3, 96, 1536, rs_pair_rows=32, fast_pairs=True)

    # fast_pairs=True, fast_pairs_halves=False -> _fp
    s_fp = all_reduce.make_spec(
        8,
        96,
        6144,
        pair_rows=32,
        piece_rows=0,
        rs_pair_rows=32,
        fast_pairs=True,
        fast_pairs_halves=False,
    )
    assert s_fp.rs_pair_rows == 96
    assert s_fp.fast_pairs and not s_fp.fast_pairs_halves
    assert all_reduce.kernel_name(s_fp).endswith("-rspairs_96_fp-pairs_96")

    # fast_pairs=True, fast_pairs_halves=True on 8 ranks (chunk=768 -> 6 lane groups)
    s_h2 = all_reduce.make_spec(
        8,
        96,
        6144,
        pair_rows=32,
        piece_rows=0,
        rs_pair_rows=32,
        fast_pairs=True,
        fast_pairs_halves=True,
    )
    assert s_h2.fast_pairs_halves is True
    assert all_reduce.kernel_name(s_h2).endswith("-rspairs_96_fp_h2-pairs_96")

    # Odd lane groups per chunk (n=16, h=6144 -> chunk=384 = 3 lane groups) falls
    # back cleanly to single-chunk fast_pairs (_fp) and logs a warning_once.
    warnings: list[str] = []
    monkeypatch.setattr(
        all_reduce.logger,
        "warning_once",
        lambda fmt, *args: warnings.append(fmt % args if args else fmt),
    )
    s_odd = all_reduce.make_spec(
        16,
        96,
        6144,
        rs_pair_rows=32,
        fast_pairs=True,
        fast_pairs_halves=True,
    )
    assert s_odd.fast_pairs and not s_odd.fast_pairs_halves
    assert all_reduce.kernel_name(s_odd).endswith("-rspairs_96_fp")
    assert len(warnings) == 1
    assert "fast_pairs_halves disabled" in warnings[0]
    assert "lane_groups=3" in warnings[0]

    # Kernel make_spec does not read env vars (self-contained kernel).
    monkeypatch.setenv("TPU_MOE_TP_DECODE_AR_FAST_PAIRS_HALVES", "1")
    s_no_env = all_reduce.make_spec(8, 32, 6144, rs_pair_rows=32, fast_pairs=True)
    assert s_no_env.fast_pairs_halves is False
    assert all_reduce.kernel_name(s_no_env).endswith("-rspairs_32_fp")

    # Kernel name propagates into moe_tp_decode.kernel.kernel_name.
    kname = fp8_kernel.kernel_name(
        128,
        64,
        6144,
        512,
        256,
        8,
        256,
        fast=True,
        pair_rows=32,
        rs_pair_rows=32,
        ar_fast_pairs=True,
        ar_fast_pairs_halves=True,
    )
    assert "-rspairs_32_fp_h2-pairs_32" in kname


def test_adapter_ar_env_options(monkeypatch):
    from vllm_torchtpu.layers.adapter import moe_tp_decode as adapter

    monkeypatch.delenv("TPU_MOE_TP_DECODE_AR_FAST_PAIRS", raising=False)
    monkeypatch.delenv("TPU_MOE_TP_DECODE_AR_FAST_PAIRS_HALVES", raising=False)

    # Default off.
    _, _, rs_p, fp, halves = adapter._ar_env_options()
    assert (rs_p, fp, halves) == (0, False, False)

    # Setting HALVES without AR_FAST_PAIRS warns and keeps it inactive.
    warns = []
    monkeypatch.setattr(
        adapter.logger,
        "warning_once",
        lambda msg, *args: warns.append(msg % args if args else msg),
    )
    monkeypatch.setenv("TPU_MOE_TP_DECODE_AR_FAST_PAIRS_HALVES", "1")
    _, _, rs_p, fp, halves = adapter._ar_env_options()
    assert (rs_p, fp, halves) == (0, False, False)
    assert warns and "has no effect" in warns[0]

    # Enabling AR_FAST_PAIRS activates the 32-row cutoff + halves.
    monkeypatch.setenv("TPU_MOE_TP_DECODE_AR_FAST_PAIRS", "1")
    _, _, rs_p, fp, halves = adapter._ar_env_options()
    assert (rs_p, fp, halves) == (32, True, True)


def test_fast_pairs_halves_interpret_race_free_and_tpu7x_export():
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count=8",
    )
    proc = subprocess.run(
        [sys.executable, __file__, "worker"],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    res = json.loads(lines[-1][len("RESULT ") :])
    for key, val in res.items():
        if isinstance(val, dict):
            assert val["ok"] and not val["races"], (key, val)
        else:
            assert val is True, (key, val)


@pytest.mark.tpu_test
def test_moe_tp_decode_fast_pairs_halves_on_tpu():
    devices = sorted(jax.devices("tpu"), key=lambda d: d.id)
    if len(devices) < 8 or len(devices) % 2:
        pytest.skip("requires at least 8 TPU cores (4 chips) for fast_pairs_halves")
    n_ranks = 8
    mesh = Mesh(np.asarray(devices[:n_ranks]), ("d",))
    m, h, e, inter, shared_i, topk = 32, 2048, 16, 128, 128, 4
    rng = np.random.default_rng(7)
    sh_rep = NamedSharding(mesh, P())
    sh_tp = NamedSharding(mesh, P("d"))

    def put(arr, sh, dtype):
        return jax.device_put(jnp.asarray(arr, dtype=dtype), sh)

    x = put(rng.normal(0.0, 0.5, (m, h)), sh_rep, jnp.bfloat16)
    scores = put(rng.uniform(0.0, 1.0, (m, e)), sh_rep, jnp.float32)
    bias = put(np.zeros((e,), np.float32), sh_rep, jnp.float32)
    nv = put(np.array(24, np.int32), sh_rep, jnp.int32)
    rank = put(np.arange(n_ranks, dtype=np.int32), sh_tp, jnp.int32)
    w13 = put(
        rng.normal(0.0, 0.1, (n_ranks, e, h, 2 * inter)), sh_tp, jnp.float8_e4m3fn
    )
    w2 = put(rng.normal(0.0, 0.1, (n_ranks, e, inter, h)), sh_tp, jnp.float8_e4m3fn)
    s13 = put(np.ones((n_ranks, e, 1, 1, 2 * inter)), sh_tp, jnp.float32)
    s2 = put(np.ones((n_ranks, e, 1, 1, h)), sh_tp, jnp.float32)
    sw13 = put(
        rng.normal(0.0, 0.1, (n_ranks, h, 2 * shared_i)), sh_tp, jnp.float8_e4m3fn
    )
    ss13 = put(np.ones((n_ranks, 2 * shared_i)), sh_tp, jnp.float32)
    sw2 = put(rng.normal(0.0, 0.1, (n_ranks, shared_i, h)), sh_tp, jnp.float8_e4m3fn)
    ss2 = put(np.ones((n_ranks, h)), sh_tp, jnp.float32)

    def run_mode(*, ar_fast_pairs: bool, halves: bool):
        fn = jax.jit(
            jax.shard_map(
                lambda x_,
                sc_,
                b_,
                nv_,
                rk_,
                w13_,
                w2_,
                s13_,
                s2_,
                sw13_,
                ss13_,
                sw2_,
                ss2_: fp8_kernel.moe_tp_decode(
                    x_,
                    sc_,
                    b_,
                    nv_,
                    rk_[0],
                    w13_[0],
                    w2_[0],
                    s13_[0],
                    s2_[0],
                    sw13_[0],
                    ss13_[0],
                    sw2_[0],
                    ss2_[0],
                    routed_scale=1.0,
                    topk=topk,
                    n_ranks=n_ranks,
                    fast=True,
                    ag_pairs=32,
                    rs_pairs=32 if ar_fast_pairs else 0,
                    ar_fast_pairs=ar_fast_pairs,
                    ar_fast_pairs_halves=halves,
                )[None, ...],
                mesh=mesh,
                in_specs=(
                    P(),
                    P(),
                    P(),
                    P(),
                    P("d"),
                    P("d"),
                    P("d"),
                    P("d"),
                    P("d"),
                    P("d"),
                    P("d"),
                    P("d"),
                    P("d"),
                ),
                out_specs=P("d"),
                check_vma=False,
            )
        )
        return np.asarray(
            jax.block_until_ready(
                fn(x, scores, bias, nv, rank, w13, w2, s13, s2, sw13, ss13, sw2, ss2)
            ),
            dtype=np.float32,
        )

    out_ref = run_mode(ar_fast_pairs=False, halves=False)
    out_fp = run_mode(ar_fast_pairs=True, halves=False)
    out_h2 = run_mode(ar_fast_pairs=True, halves=True)
    assert np.array_equal(out_fp, out_h2)
    assert all(np.array_equal(out_h2[r], out_h2[0]) for r in range(n_ranks))
    np.testing.assert_allclose(out_fp, out_ref, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(out_h2, out_ref, rtol=2e-2, atol=2e-2)


def _run_standalone(mesh, spec, x_np, nv: int):
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call

    n = spec.n
    sh = NamedSharding(mesh, P("d"))
    x_dev = jax.device_put(jnp.asarray(x_np, dtype=jnp.bfloat16), sh)
    meta = np.stack([np.full((n,), nv, np.int32), np.arange(n, dtype=np.int32)], axis=1)
    m_dev = jax.device_put(jnp.asarray(meta), sh)

    pltpu.reset_tpu_interpret_mode_state()
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        call = all_reduce.standalone(spec)

        def body(meta_s, x_s):
            return call(meta_s[0], x_s[0])[None, ...]

        fn = jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(P("d"), P("d")),
                out_specs=P("d"),
                check_vma=False,
            )
        )
        got = np.asarray(jax.block_until_ready(fn(m_dev, x_dev)), dtype=np.float32)
    races = bool(interpret_pallas_call.races.races_found)
    return got, races


def _worker():
    from jax._src.pallas.mosaic import tpu_info

    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    assert len(devices) == 8, devices
    kind = devices[0].device_kind
    tpu_info.registry[kind] = lambda: tpu_info.get_tpu_info_for_chip(
        tpu_info.ChipVersion.TPU_7X, 1
    )
    tpu_info.get_tpu_info.cache_clear()
    mesh = Mesh(np.asarray(devices), ("d",))
    rng = np.random.default_rng(42)
    result = {}

    # 8 ranks, h=2048 -> chunk=256 (2 lane groups -> halves of 128 cols), m=32.
    m, h = 32, 2048
    x_rand = np.asarray(
        jnp.asarray(rng.normal(0.0, 2.0, size=(8, m, h)), dtype=jnp.bfloat16),
        dtype=np.float32,
    )
    s_fp = all_reduce.make_spec(
        8,
        m,
        h,
        pair_rows=16,
        rs_pair_rows=16,
        fast_pairs=True,
        fast_pairs_halves=False,
    )
    s_h2 = all_reduce.make_spec(
        8,
        m,
        h,
        pair_rows=16,
        rs_pair_rows=16,
        fast_pairs=True,
        fast_pairs_halves=True,
    )
    x_st = all_reduce.selftest_inputs(s_h2)
    for nv in (0, 8, 16, 25, 32):
        got_fp, r_fp = _run_standalone(mesh, s_fp, x_rand, nv)
        got_h2, r_h2 = _run_standalone(mesh, s_h2, x_rand, nv)
        same_bits = bool(
            np.array_equal(got_fp, got_h2)
            and all(np.array_equal(got_h2[r], got_h2[0]) for r in range(8))
        )
        pad = got_h2[:, nv:, :]
        pad_ok = bool(np.all((pad == 0) & ~np.signbit(pad)))
        ref = x_rand[:, :nv, :].sum(axis=0)
        close_ok = nv == 0 or bool(
            np.max(np.abs(got_h2[0, :nv] - ref)) / (np.max(np.abs(ref)) + 1e-6) < 0.02
        )
        got_st, r_st = _run_standalone(mesh, s_h2, x_st, nv)
        st_ok = all(all_reduce.selftest_ok(s_h2, x_st, got_st[r], nv) for r in range(8))
        result[f"bf16_nv{nv}"] = dict(
            ok=same_bits and pad_ok and close_ok and st_ok,
            races=r_fp or r_h2 or r_st,
        )

    # Production rs_pair_rows=32 boundary (trim path falls back to flat/pairs/pieces
    # while full path uses fast_pairs_halves; exercises _flat_recv_shape shrink &
    # _needs_pieced_ag_recv sizing).
    for label, pair_r, piece_r in (("rs32_flat", 0, 0), ("rs32_pieced", 0, 16)):
        s_prod_fp = all_reduce.make_spec(
            8,
            m,
            h,
            pair_rows=pair_r,
            piece_rows=piece_r,
            rs_pair_rows=32,
            fast_pairs=True,
            fast_pairs_halves=False,
        )
        s_prod_h2 = all_reduce.make_spec(
            8,
            m,
            h,
            pair_rows=pair_r,
            piece_rows=piece_r,
            rs_pair_rows=32,
            fast_pairs=True,
            fast_pairs_halves=True,
        )
        x_st_prod = all_reduce.selftest_inputs(s_prod_h2)
        for nv in (12, 16, 25):
            got_fp, r_fp = _run_standalone(mesh, s_prod_fp, x_rand, nv)
            got_h2, r_h2 = _run_standalone(mesh, s_prod_h2, x_rand, nv)
            got_st, r_st = _run_standalone(mesh, s_prod_h2, x_st_prod, nv)
            ok = bool(
                np.array_equal(got_fp, got_h2)
                and all(np.array_equal(got_h2[r], got_h2[0]) for r in range(8))
                and all(
                    all_reduce.selftest_ok(s_prod_h2, x_st_prod, got_st[r], nv)
                    for r in range(8)
                )
            )
            result[f"{label}_nv{nv}"] = dict(ok=ok, races=r_fp or r_h2 or r_st)

    # Deviceless TPU v7x MLIR export for GLM-5.2 geometry (n=8, m=96, h=6144)
    # including full moe_tp_decode jit entry point (verifies static_argnames).
    jax.clear_caches()
    S = jax.ShapeDtypeStruct
    sh8 = NamedSharding(mesh, P("d"))
    sh_rep = NamedSharding(mesh, P())
    for halves, tag in ((False, "_fp"), (True, "_fp_h2")):
        spec = all_reduce.make_spec(
            8,
            96,
            6144,
            pair_rows=32,
            rs_pair_rows=32,
            fast_pairs=True,
            fast_pairs_halves=halves,
        )
        call = all_reduce.standalone(spec)
        fn_exp = jax.jit(
            jax.shard_map(
                lambda m_s, x_s, _call=call: _call(m_s[0], x_s[0])[None, ...],
                mesh=mesh,
                in_specs=(P("d"), P("d")),
                out_specs=P("d"),
                check_vma=False,
            )
        )
        exported = jax.export.export(fn_exp, platforms=["tpu"])(
            S((8, 2), jnp.int32, sharding=sh8),
            S((8, 96, 6144), jnp.bfloat16, sharding=sh8),
        )
        mlir = exported.mlir_module()
        assert all_reduce.kernel_name(spec) in mlir
        assert tag in all_reduce.kernel_name(spec)

    # Export full moe_tp_decode with the new static kwargs to catch
    # static_argnames regressions.
    fn_moe = jax.jit(
        jax.shard_map(
            lambda x_,
            sc_,
            b_,
            nv_,
            rk_,
            w13_,
            w2_,
            s13_,
            s2_,
            sw13_,
            ss13_,
            sw2_,
            ss2_: fp8_kernel.moe_tp_decode(
                x_,
                sc_,
                b_,
                nv_,
                rk_[0],
                w13_[0],
                w2_[0],
                s13_[0],
                s2_[0],
                sw13_[0],
                ss13_[0],
                sw2_[0],
                ss2_[0],
                routed_scale=1.0,
                topk=4,
                n_ranks=8,
                fast=True,
                ag_pairs=32,
                rs_pairs=32,
                ar_fast_pairs=True,
                ar_fast_pairs_halves=True,
            )[None, ...],
            mesh=mesh,
            in_specs=(
                P(),
                P(),
                P(),
                P(),
                P("d"),
                P("d"),
                P("d"),
                P("d"),
                P("d"),
                P("d"),
                P("d"),
                P("d"),
                P("d"),
            ),
            out_specs=P("d"),
            check_vma=False,
        )
    )
    moe_exp = jax.export.export(fn_moe, platforms=["tpu"])(
        S((32, 2048), jnp.bfloat16, sharding=sh_rep),
        S((32, 16), jnp.float32, sharding=sh_rep),
        S((16,), jnp.float32, sharding=sh_rep),
        S((), jnp.int32, sharding=sh_rep),
        S((8,), jnp.int32, sharding=sh8),
        S((8, 16, 2048, 256), jnp.float8_e4m3fn, sharding=sh8),
        S((8, 16, 128, 2048), jnp.float8_e4m3fn, sharding=sh8),
        S((8, 16, 1, 1, 256), jnp.float32, sharding=sh8),
        S((8, 16, 1, 1, 2048), jnp.float32, sharding=sh8),
        S((8, 2048, 256), jnp.float8_e4m3fn, sharding=sh8),
        S((8, 256), jnp.float32, sharding=sh8),
        S((8, 128, 2048), jnp.float8_e4m3fn, sharding=sh8),
        S((8, 2048), jnp.float32, sharding=sh8),
    )
    assert "-rspairs_32_fp_h2-pairs_32" in moe_exp.mlir_module()
    result["tpu7x_export_ok"] = True
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__" and sys.argv[1:] == ["worker"]:
    _worker()
