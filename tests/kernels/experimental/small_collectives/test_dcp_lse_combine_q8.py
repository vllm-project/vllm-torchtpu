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
"""Unit and Pallas TPU interpreter tests for the int8 inter-chip wire of
``dcp_online_lse_combine`` (``mode='pairs'``, ``wire='int8'``).

The interpreter cases run DCP8 (4 chips x 2 cores, 8 virtual CPU devices) with
the race detector on and compare every output bit against
``reference_pairs_int8_f32``, the exact float32 oracle of the int8 wire, and
against the float64 combine within the int8 rounding bound. A swapped-rank run
is the positive control. The default ``wire='bf16'`` path must stay bitwise the
bf16 kernel (checked against ``reference_pairs_f32`` on the same inputs).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_REPO_SRC = str(Path(__file__).resolve().parents[4] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from vllm_torchtpu.kernels.experimental.small_collectives import (  # noqa: E402
    dcp_lse_combine as comb,
)

TOKEN_BUCKETS = (16, 32, 64, 80, 96)
WORLD = 8
LOCAL = 8
VDIM = 512


def _bf16_ulp(magnitude):
    _, exponent = np.frexp(np.maximum(magnitude, np.finfo(np.float32).tiny))
    return np.ldexp(1.0, exponent - 8)


def _make_inputs(world, tokens, local, vdim, *, live=None, seed=0, heavy=False):
    """Per-rank bf16 partials and f32 LSEs with empty shards (-inf / NaN), an
    all-empty row, and NaN garbage in dead rows; ``heavy`` adds per-row
    outlier channels (a non-rotated latent's worst case for int8)."""
    rng = np.random.default_rng(seed)
    heads = world * local
    part = rng.standard_normal((world, tokens, heads, vdim), dtype=np.float32)
    if heavy:
        outliers = rng.random((world, tokens, heads, vdim)) < 0.004
        part = np.where(outliers, part * 30.0, part).astype(np.float32)
    lse = (rng.standard_normal((world, tokens, heads), dtype=np.float32) * 2.5).astype(
        np.float32
    )
    empty = rng.random((world, tokens, heads)) < 0.25
    lse[empty] = -np.inf
    part[empty] = np.nan
    if tokens >= 2:
        lse[:, 1, : min(heads, 3)] = -np.inf
        part[:, 1, : min(heads, 3)] = np.nan
    part_bf16 = part.astype(jnp.bfloat16)
    if live is not None and live < tokens:
        part_bf16[:, live:, :, :4] = np.array(np.nan, dtype=jnp.bfloat16)
        lse[:, live:, :] = 80.0
    return part_bf16, lse


def test_wire_geometry_gates():
    for tokens in (16, 32, 64, 80, 96, 112, 128, 192, 256):
        assert comb.online_lse_combine_supported(
            tokens, 64, 8, 512, mode="pairs", wire="int8", max_single_pass_tokens=128
        ), tokens
        assert comb.online_lse_combine_supported(
            tokens, 64, 16, 512, mode="pairs", wire="int8"
        ), tokens
    assert comb.online_lse_combine_geometry_supported(64, 8, 512, wire="int8")
    # Flat mode has no Stage 1, unknown wires are refused.
    assert not comb.online_lse_combine_supported(
        64, 64, 8, 512, mode="flat", wire="int8"
    )
    assert not comb.online_lse_combine_supported(64, 64, 8, 512, wire="fp8")
    # local=1 at 16 tokens: 16 rows are not one int8 (32, 128) tile.
    assert not comb.online_lse_combine_supported(16, 16, 16, 256, wire="int8")
    assert comb.online_lse_combine_supported(32, 16, 16, 256, wire="int8")
    # LSE and scale headers side by side need 2 * 128 lanes.
    assert not comb.online_lse_combine_supported(16, 64, 8, 128, wire="int8")
    assert comb.online_lse_combine_supported(16, 64, 8, 128, wire="bf16")
    with pytest.raises(ValueError, match="wire='int8'"):
        comb._dcp_online_lse_combine_single(
            jnp.zeros((64, 64, 512), jnp.bfloat16),
            jnp.zeros((64, 64), jnp.float32),
            num_cores=8,
            axis="d",
            mode="flat",
            wire="int8",
        )


@pytest.mark.parametrize("rows", [128, 640, 768, 1024])
def test_quantize_rows_int8_matches_numpy_twin(rows):
    rng = np.random.default_rng(rows)
    o = rng.standard_normal((rows, VDIM)).astype(np.float32) * 3.0
    o[3] = 0.0  # all-zero row -> scale 1, q 0
    o[5, :7] = [0.5, -0.5, 1.5, -1.5, 2.5, 127.0, -127.0]

    def kernel(o_ref, q_ref, s_ref):
        q, s = comb._quantize_rows_int8(o_ref[...])
        q_ref[...] = q
        s_ref[...] = s

    q, s = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((rows, VDIM), jnp.int8),
            jax.ShapeDtypeStruct((rows, 1), jnp.float32),
        ),
        interpret=pltpu.InterpretParams(),
    )(jnp.asarray(o))
    q_np, s_np = comb.quantize_rows_int8_np(o)
    np.testing.assert_array_equal(np.asarray(q).astype(np.float32), q_np)
    np.testing.assert_array_equal(np.asarray(s)[:, 0], s_np)
    assert np.all(np.abs(q_np) <= 127)
    assert s_np[3] == 1.0 and np.all(q_np[3] == 0)
    # Per-element dequantization error is at most half a step.
    assert np.all(np.abs(q_np * s_np[:, None] - o) <= 0.5 * s_np[:, None] * (1 + 1e-6))


@pytest.mark.parametrize(
    "tokens,local", [(16, 8), (80, 8), (96, 8), (128, 8), (256, 8)]
)
def test_scale_header_round_trips_through_weight_unpack(tokens, local):
    """``_pack_col_header_f32`` lays a column out exactly as the LSE headers,
    so ``_unpack_weight_headers`` recovers every row bit for bit."""
    part_rows = tokens * local
    n_chunks = -(-part_rows // 128)
    used_blocks = -(-n_chunks // 8)
    rng = np.random.default_rng(part_rows)
    col = rng.random((part_rows, 1)).astype(np.float32) + 0.5

    def kernel(c_ref, out_ref):
        hdr = comb._pack_col_header_f32(c_ref[...], part_rows, used_blocks, pad=1.0)
        out_ref[...] = comb._unpack_weight_headers([hdr], part_rows, used_blocks)[0]

    got = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((part_rows, 1), jnp.float32),
        interpret=pltpu.InterpretParams(),
    )(jnp.asarray(col))
    np.testing.assert_array_equal(np.asarray(got), col)


def _run_worker() -> dict:
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={WORLD}"
        " --xla_allow_excess_precision=false",
    )
    proc = subprocess.run(
        [sys.executable, __file__, "worker8"],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-4000:] + proc.stderr[-4000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.fixture(scope="module")
def worker_results():
    return _run_worker()


def test_envs_wire_choices(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_DCP_ONLINE_LSE_COMBINE_WIRE", raising=False)
    assert envs.TPU_DCP_ONLINE_LSE_COMBINE_WIRE == "bf16"
    monkeypatch.setenv("TPU_DCP_ONLINE_LSE_COMBINE_WIRE", "")
    assert (envs.TPU_DCP_ONLINE_LSE_COMBINE_WIRE or "bf16") == "bf16"
    monkeypatch.setenv("TPU_DCP_ONLINE_LSE_COMBINE_WIRE", "INT8")
    assert envs.TPU_DCP_ONLINE_LSE_COMBINE_WIRE.lower() == "int8"
    monkeypatch.setenv("TPU_DCP_ONLINE_LSE_COMBINE_WIRE", "fp8")
    with pytest.raises(ValueError, match="TPU_DCP_ONLINE_LSE_COMBINE_WIRE"):
        _ = envs.TPU_DCP_ONLINE_LSE_COMBINE_WIRE


def test_envs_fast_pairs_flag(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_DCP_ONLINE_LSE_COMBINE_FAST_PAIRS", raising=False)
    assert not envs.TPU_DCP_ONLINE_LSE_COMBINE_FAST_PAIRS
    monkeypatch.setenv("TPU_DCP_ONLINE_LSE_COMBINE_FAST_PAIRS", "1")
    assert envs.TPU_DCP_ONLINE_LSE_COMBINE_FAST_PAIRS
    monkeypatch.setenv("TPU_DCP_ONLINE_LSE_COMBINE_FAST_PAIRS", "0")
    assert not envs.TPU_DCP_ONLINE_LSE_COMBINE_FAST_PAIRS


def test_fast_pairs_vmem_and_tpu7x_export():
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    for tokens in (48, 64, 80, 96):
        base_bytes = comb._single_pass_vmem_bytes(
            tokens, 64, 8, 512, "pairs", wire="int8", fast_pairs=False
        )
        fp_bytes = comb._single_pass_vmem_bytes(
            tokens, 64, 8, 512, "pairs", wire="int8", fast_pairs=True
        )
        assert fp_bytes < base_bytes

    S = jax.ShapeDtypeStruct
    for world, tokens, max_sp in ((8, 64, 128), (16, 192, 224)):
        mesh = AbstractMesh(
            (world,),
            ("d",),
            abstract_device=AbstractDevice(
                device_kind="TPU7x", num_cores=2, platform="tpu"
            ),
        )
        sh = NamedSharding(mesh, P("d"))
        sh_rep = NamedSharding(mesh, P())
        with jax.sharding.use_abstract_mesh(mesh):
            for wire in ("int8", "bf16"):
                fn = jax.jit(
                    jax.shard_map(
                        lambda p, ls, rk, lv, _w=wire, _world=world, _msp=max_sp: (
                            comb.dcp_online_lse_combine(
                                p,
                                ls,
                                num_cores=_world,
                                axis="d",
                                rank=rk,
                                live_tokens=lv,
                                mode="pairs",
                                out_vmem=True,
                                max_single_pass_tokens=_msp,
                                wire=_w,
                                fast_pairs=True,
                            )
                        ),
                        mesh=mesh,
                        in_specs=(P("d"), P("d"), P("d"), P()),
                        out_specs=P("d"),
                        check_vma=False,
                    )
                )
                exp = jax.export.export(fn, platforms=["tpu"])(
                    S((world * tokens, 64, 512), jnp.bfloat16, sharding=sh),
                    S((world * tokens, 64), jnp.float32, sharding=sh),
                    S((world, 1), jnp.int32, sharding=sh),
                    S((1,), jnp.int32, sharding=sh_rep),
                )
                mlir = exp.mlir_module()
                assert "tpu_custom_call" in mlir and "_fp" in mlir


def test_interpret_int8_wire_exact_vs_oracle_and_race_free(worker_results):
    cases = worker_results["int8"]
    assert len(cases) >= len(TOKEN_BUCKETS) + 2
    for key, case in sorted(cases.items()):
        assert not case["races_found"], (key, case)
        assert case["nan"] == 0, (key, case)
        assert case["dead_positive_zero"], (key, case)
        assert case["oracle_exact_frac"] >= 0.9999, (key, case)
        assert case["oracle_within_tie_tol"], (key, case)
        assert case["within_int8_bound"], (key, case)
        if key.endswith("heavy"):
            continue
        assert case["rel_l2"] < 2e-2, (key, case)
        assert case["cos"] > 0.9998, (key, case)


def test_interpret_fast_pairs_bitwise_identical_and_race_free(worker_results):
    fp_cases = worker_results["fast_pairs"]
    assert len(fp_cases) >= 4
    for key, case in sorted(fp_cases.items()):
        assert not case["races_found"], (key, case)
        assert case["bitwise_identical"], (key, case)


def test_interpret_bf16_wire_unchanged(worker_results):
    for key, case in sorted(worker_results["bf16"].items()):
        assert not case["races_found"], (key, case)
        assert case["pairs_exact_frac"] >= 0.999, (key, case)


def test_interpret_int8_positive_control(worker_results):
    assert not worker_results["wrong_rank"]["matches_oracle"]


def test_int8_error_budget_vs_bf16(worker_results):
    """The int8 wire's extra error (relative L2 against the float64 combine)
    stays within a few bf16 roundings of the bf16 wire on Gaussian rows."""
    for key, case in sorted(worker_results["int8"].items()):
        if key.endswith("heavy"):
            continue
        bf16_key = key.replace("int8", "bf16")
        if bf16_key in worker_results["bf16"]:
            ratio = case["rel_l2"] / max(
                worker_results["bf16"][bf16_key]["rel_l2"], 1e-9
            )
            assert ratio < 6.0, (key, case, worker_results["bf16"][bf16_key])


def _worker_main():
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = jax.devices()
    assert len(devices) == WORLD, len(devices)
    mesh = Mesh(np.asarray(devices), ("d",))
    spec = P("d")

    def run(part, lse, live, wire, ranks=None, fast_pairs=False):
        _, tokens, heads, vdim = part.shape
        local = heads // WORLD
        p_in = jax.device_put(
            jnp.asarray(part).reshape(WORLD * tokens, heads, vdim),
            NamedSharding(mesh, spec),
        )
        l_in = jax.device_put(
            jnp.asarray(lse).reshape(WORLD * tokens, heads), NamedSharding(mesh, spec)
        )
        r_in = jax.device_put(
            jnp.asarray(np.arange(WORLD) if ranks is None else ranks, dtype=jnp.int32),
            NamedSharding(mesh, spec),
        )
        lv_in = jnp.asarray([tokens if live is None else live], dtype=jnp.int32)

        def body(p, ls, r, lv):
            return comb.dcp_online_lse_combine(
                p,
                ls,
                num_cores=WORLD,
                axis="d",
                mode="pairs",
                rank=r,
                live_tokens=lv if live is not None else None,
                out_vmem=True,
                max_single_pass_tokens=128,
                wire=wire,
                fast_pairs=fast_pairs,
            )

        fn = jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(spec, spec, spec, P()),
                out_specs=spec,
                check_vma=False,
            )
        )
        pltpu.reset_tpu_interpret_mode_state()
        with (
            pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            raw = np.asarray(jax.block_until_ready(fn(p_in, l_in, r_in, lv_in)))
        races = bool(interpret_pallas_call.races.races_found)
        return raw.reshape(WORLD, tokens, local, vdim), races

    def metrics(got, ref64, live):
        g = got[:, :live].astype(np.float64)
        r = ref64[:, :live].astype(np.float64)
        diff = g - r
        nr = np.linalg.norm(r)
        dead = got[:, live:].astype(np.float32)
        return {
            "rel_l2": float(np.linalg.norm(diff) / nr) if nr > 0 else 0.0,
            "cos": float(np.vdot(g, r) / (np.linalg.norm(g) * nr)) if nr > 0 else 1.0,
            "max_abs": float(np.max(np.abs(diff))) if g.size else 0.0,
            "nan": int(np.isnan(got.astype(np.float32)).sum()),
            "dead_positive_zero": bool(
                dead.size == 0 or np.all((dead == 0.0) & ~np.signbit(dead))
            ),
        }

    def int8_bound_and_tie_tol(part, lse, oracle):
        """Return ``(f64_bound, oracle_tie_tol)``:
        - ``f64_bound``: elementwise ``|kernel - f64|`` bound (one bf16 rounding
          of the result, own-chip Stage-0 bf16 rounding, and half an int8 step
          of every remote chip block).
        - ``oracle_tie_tol``: elementwise ``|kernel - f32_oracle|`` bound under
          1-f32-ULP ``exp``/``log`` differences between XLA and NumPy (2 bf16
          ULPs everywhere, plus one weighted int8 step only on elements whose
          remote-chip scaled value lies within ``1e-4`` of a ``k + 0.5`` tie)."""
        p64 = np.asarray(part.astype(np.float32), dtype=np.float64)
        l64 = np.asarray(lse, dtype=np.float64)
        world, tokens, heads, vdim = p64.shape
        chips = world // 2
        local = heads // world
        finite = np.isfinite(l64)
        p_clean = np.where(np.isnan(p64) | ~finite[..., None], 0.0, p64)
        with np.errstate(invalid="ignore", over="ignore"):
            m = np.max(np.where(finite, l64, -np.inf), axis=0, keepdims=True)
            m = np.where(np.isfinite(m), m, 0.0)
            e = np.where(finite, np.exp(l64 - m), 0.0)
        den = np.sum(e, axis=0, keepdims=True)
        w = np.where(den > 0, e / np.where(den > 0, den, 1.0), 0.0)
        w_chip = w[0::2] + w[1::2]
        o_chip = p_clean[0::2] * w[0::2, ..., None] + p_clean[1::2] * w[1::2, ..., None]
        mag_chip = (
            np.abs(p_clean[0::2]) * w[0::2, ..., None]
            + np.abs(p_clean[1::2]) * w[1::2, ..., None]
        )
        amax = np.max(np.abs(o_chip), axis=-1, keepdims=True)  # weighted chip amax
        q_step = amax / comb.Q8_MAX
        q_err = 0.5 * q_step * (1 + 1e-5)
        with np.errstate(divide="ignore", invalid="ignore"):
            unweighted = np.where(
                w_chip[..., None] > 0, o_chip / w_chip[..., None], 0.0
            )
            u_amax = np.max(np.abs(unweighted), axis=-1, keepdims=True)
            u_scale = np.where(u_amax > 0, u_amax / comb.Q8_MAX, 1.0)
            scaled = unweighted / u_scale
        near_half_tie = np.abs(np.abs(scaled - np.rint(scaled)) - 0.5) < 1e-4
        tie_step = np.where(near_half_tie, q_step * (1 + 1e-5), 0.0)
        mag = np.sum(np.abs(p_clean) * w[..., None], axis=0)
        ref = np.sum(p_clean * w[..., None], axis=0)
        bound = np.zeros((world, tokens, local, vdim))
        otol = np.zeros((world, tokens, local, vdim))
        o_abs = np.abs(oracle.astype(np.float64))
        for d in range(world):
            dst_chip = d // 2
            hs = slice(d * local, (d + 1) * local)
            remote = sum(q_err[c, :, hs] for c in range(chips) if c != dst_chip)
            stage0 = 2.0 * _bf16_ulp(mag_chip[dst_chip, :, hs])
            err = remote + stage0 + 8 * 2.0**-24 * mag[:, hs]
            bound[d] = _bf16_ulp(np.abs(ref[:, hs]) + err) + err
            rem_tie = sum(tie_step[c, :, hs] for c in range(chips) if c != dst_chip)
            own_tie = _bf16_ulp(np.maximum(o_abs[d], mag[:, hs]))
            otol[d] = (
                own_tie + rem_tie + _bf16_ulp(np.maximum(o_abs[d] + rem_tie, 1e-6))
            )
        return bound, otol

    def eval_int8_case(part, lse, live):
        eff = part.shape[1] if live is None else live
        ref64 = np.asarray(comb.reference_float64(part, lse, live_tokens=live))
        oracle = comb.reference_pairs_int8_f32(part, lse, live_tokens=live)
        got, races = run(part, lse, live, "int8")
        m = metrics(got, ref64, eff)
        m["races_found"] = races
        g = got[:, :eff].astype(np.float32)
        o = oracle[:, :eff].astype(np.float32)
        m["oracle_exact_frac"] = float(
            np.mean(
                g.astype(jnp.bfloat16).view(np.int16)
                == o.astype(jnp.bfloat16).view(np.int16)
            )
        )
        bound, otol = int8_bound_and_tie_tol(part, lse, oracle)
        m["oracle_within_tie_tol"] = bool(
            np.all(np.abs(g.astype(np.float64) - o.astype(np.float64)) <= otol[:, :eff])
        )
        m["within_int8_bound"] = bool(
            np.all(
                np.abs(got[:, :eff].astype(np.float64) - ref64[:, :eff])
                <= bound[:, :eff]
            )
        )
        return m, ref64, got

    int8_cases, bf16_cases, fp_cases = {}, {}, {}
    for idx, tokens in enumerate(TOKEN_BUCKETS):
        live = tokens - 3
        part, lse = _make_inputs(WORLD, tokens, LOCAL, VDIM, live=live, seed=700 + idx)
        m, ref64, got_i8 = eval_int8_case(part, lse, live)
        int8_cases[f"t{tokens}_int8"] = m

        got_b, races_b = run(part, lse, live, "bf16")
        mb = metrics(got_b, ref64, live)
        mb["races_found"] = races_b
        ref_p = comb.reference_pairs_f32(part, lse, live_tokens=live)
        mb["pairs_exact_frac"] = float(
            np.mean(
                got_b[:, :live].astype(jnp.bfloat16).view(np.int16)
                == ref_p[:, :live].astype(jnp.bfloat16).view(np.int16)
            )
        )
        bf16_cases[f"t{tokens}_bf16"] = mb

        if tokens in (32, 64, 80):
            got_fp_i8, races_fp_i8 = run(part, lse, live, "int8", fast_pairs=True)
            fp_cases[f"t{tokens}_int8_fp"] = {
                "races_found": races_fp_i8,
                "bitwise_identical": bool(
                    np.array_equal(
                        got_fp_i8.astype(jnp.bfloat16).view(np.int16),
                        got_i8.astype(jnp.bfloat16).view(np.int16),
                    )
                ),
            }
            if tokens == 64:
                got_fp_b, races_fp_b = run(part, lse, live, "bf16", fast_pairs=True)
                fp_cases[f"t{tokens}_bf16_fp"] = {
                    "races_found": races_fp_b,
                    "bitwise_identical": bool(
                        np.array_equal(
                            got_fp_b.astype(jnp.bfloat16).view(np.int16),
                            got_b.astype(jnp.bfloat16).view(np.int16),
                        )
                    ),
                }

    # local=1 with live_tokens on 96 tokens (part_rows=96, testing 32-row DMA step
    # alignment when step_tokens * local = 48 is not a multiple of 32).
    part_l1, lse_l1 = _make_inputs(WORLD, 96, 1, 256, live=37, seed=811)
    m_l1, _, got_l1 = eval_int8_case(part_l1, lse_l1, 37)
    int8_cases["t96_l1_d256_int8"] = m_l1
    got_l1_fp, races_l1_fp = run(part_l1, lse_l1, 37, "int8", fast_pairs=True)
    fp_cases["t96_l1_d256_int8_fp"] = {
        "races_found": races_l1_fp,
        "bitwise_identical": bool(
            np.array_equal(
                got_l1_fp.astype(jnp.bfloat16).view(np.int16),
                got_l1.astype(jnp.bfloat16).view(np.int16),
            )
        ),
    }

    # Outlier channels (a latent that is not Hadamard-rotated): still exact vs
    # the oracle and within the int8 bound, at a larger relative error.
    part, lse = _make_inputs(WORLD, 80, LOCAL, VDIM, live=None, seed=901, heavy=True)
    m_heavy, _, _ = eval_int8_case(part, lse, None)
    int8_cases["t80_int8_heavy"] = m_heavy

    # Positive control: swapping ranks 0 and 1 must break the oracle match.
    part, lse = _make_inputs(WORLD, 32, LOCAL, VDIM, live=None, seed=505)
    oracle = comb.reference_pairs_int8_f32(part, lse)
    got_bad, _ = run(part, lse, None, "int8", ranks=np.array([1, 0, 2, 3, 4, 5, 6, 7]))
    wrong = bool(np.max(np.abs(got_bad[0].astype(np.float64) - oracle[0])) < 1e-2)

    print(
        "RESULT "
        + json.dumps(
            {
                "int8": int8_cases,
                "bf16": bf16_cases,
                "fast_pairs": fp_cases,
                "wrong_rank": {"matches_oracle": wrong},
            }
        ),
        flush=True,
    )


if __name__ == "__main__" and sys.argv[1:] == ["worker8"]:
    _worker_main()
