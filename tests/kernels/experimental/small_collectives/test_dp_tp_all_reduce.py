# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""2-D ``(dp_lane=2, d=8)`` intra-DP-replica TP small-collective and fused
``o_proj`` / ``W_UV + o_proj`` tests:

1. 16-CPU-device Pallas TPU interpreter + race-detector verification across
   ``small_all_reduce`` (``oneshot``, ``twoshot``, ``pairs``, and ``lax.axis_index``),
   ``small_all_reduce_valid_rows`` (including asymmetric folded + full valid-row
   counts across DP lanes), ``fp8_matmul_all_reduce`` (TP8 ``o_proj`` and
   ``down_proj``), and ``fp8_uv_matmul_all_reduce`` (unscaled ``bf16`` and scaled
   ``fp8`` ``W_UV``), verifying bit-for-bit agreement with independent per-replica
   reference sums and zero cross-lane leakage.
2. Deviceless ``tpu7x:2x2x2`` (16 TensorCores reshaped ``(2, 8)``) AoT XLA/Mosaic
   compilation verification for every 2-D ``(dp_lane, d)`` kernel and ``EP4xTP4``
   ``gmm_v2`` W4A8 routed MoE.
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
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.small_collectives import all_reduce as ar
from vllm_torchtpu.kernels.quantized_matmul import fp8_oproj_all_reduce as oproj

DP = 2
TP = 8
WORLD = DP * TP
LANE_AXIS = "dp_lane"
AXIS = "d"
HIDDEN = 6144
K_OPROJ = 2048
K_DOWN = 1536
HEADS = 8
LATENT = 512
VDIM = K_OPROJ // HEADS
TILE_ROWS = 16
F8 = jnp.float8_e4m3fn


def _partial_fp8(x: np.ndarray, w_q: np.ndarray, w_s: np.ndarray) -> np.ndarray:
    """Exact single-rank ``fp8_skinny`` partial in ``bfloat16``."""
    q_max = float(jnp.finfo(F8).max)
    xf = np.asarray(x, np.float32)
    scale = np.abs(xf).max(axis=1, keepdims=True) * np.float32(1.0 / q_max)
    scale = np.where(scale == 0, np.float32(1.0), scale)
    x_q = np.clip(xf * (np.float32(1.0) / scale), -q_max, q_max).astype(F8)
    y = (x_q.astype(np.float64) @ w_q.astype(np.float64)).astype(np.float32)
    return (y * scale * w_s).astype(jnp.bfloat16)


def _rank_order_sum(blocks: np.ndarray) -> np.ndarray:
    """Float32 accumulation in rank order ``0 .. TP - 1``, rounded once to bf16."""
    acc = np.zeros(blocks[0].shape, np.float32)
    for r in range(blocks.shape[0]):
        acc = acc + np.asarray(blocks[r], np.float32)
    return acc.astype(jnp.bfloat16)


def _pairs_sum(blocks: np.ndarray) -> np.ndarray:
    """Exact two-stage chip-pair sum matching ``_twoshot_pairs`` rounding order."""
    tp, rows, hidden = blocks.shape
    chips = tp // 2
    chip_sums = np.empty((chips, rows, hidden), dtype=jnp.bfloat16)
    for c in range(chips):
        s = np.asarray(blocks[2 * c], np.float32) + np.asarray(
            blocks[2 * c + 1], np.float32
        )
        chip_sums[c] = s.astype(jnp.bfloat16)
    return _rank_order_sum(chip_sums)


def _exact_activations(
    rng: np.random.Generator, dp: int, tp: int, m: int, k_dim: int
) -> np.ndarray:
    v = rng.integers(-16, 17, (dp, tp, m, k_dim)).astype(np.float32)
    for d in range(dp):
        for t in range(tp):
            v[d, t, np.arange(m), rng.integers(0, k_dim, m)] = 448.0 * rng.choice(
                [-1, 1], m
            )
    return (v * 2.0 ** rng.integers(-6, 3, (dp, tp, m, 1))).astype(jnp.bfloat16)


def _run_subprocess(mode: str) -> dict:
    flags = os.environ.get("XLA_FLAGS", "")
    if "--xla_force_host_platform_device_count=" not in flags:
        flags = f"{flags} --xla_force_host_platform_device_count={WORLD}"
    if "--xla_allow_excess_precision=" not in flags:
        flags = f"{flags} --xla_allow_excess_precision=false"
    env = dict(
        os.environ,
        ALLOW_MULTIPLE_LIBTPU_LOAD="true",
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=flags.strip(),
        PYTHONDONTWRITEBYTECODE="1",
    )
    proc = subprocess.run(
        [sys.executable, __file__, mode],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-4000:] + proc.stderr[-4000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.fixture(scope="module")
def dp_tp_interpret_results() -> dict:
    return _run_subprocess("interpret_worker")


@pytest.fixture(scope="module")
def tpu7x_aot_results() -> dict:
    return _run_subprocess("aot_worker")


@pytest.mark.parametrize(
    "case",
    [
        "oneshot_r2",
        "twoshot_r16",
        "twoshot_r32",
        "twoshot_r64",
        "axis_index_r16",
        "pairs_selftest_r64",
        "pairs_random_r16",
        "pairs_random_r64",
    ],
)
def test_dp2_tp8_small_all_reduce_exact_and_race_free(
    dp_tp_interpret_results, case
) -> None:
    got = dp_tp_interpret_results[case]
    assert got["dp0_equal"] and got["dp1_equal"] and not got["races"], (case, got)
    assert got["dp_distinct"], f"{case}: DP0 and DP1 outputs should differ"


@pytest.mark.parametrize(
    "case",
    [
        "valid_rows_r16_nv2_vs_12",
        "valid_rows_r16_nv1_vs_2",
        "valid_rows_r32_nv0_vs_32",
    ],
)
def test_dp2_tp8_valid_rows_asymmetric_across_dp_lanes(
    dp_tp_interpret_results, case
) -> None:
    got = dp_tp_interpret_results[case]
    assert got["dp0_ok"] and got["dp1_ok"] and not got["races"], (case, got)


def test_dp2_tp8_positive_control_detects_cross_lane_swap(
    dp_tp_interpret_results,
) -> None:
    assert dp_tp_interpret_results["swapped_lanes_detected"]


@pytest.mark.parametrize(
    "case",
    [
        "oproj_waves_m16",
        "oproj_nowaves_m16",
        "oproj_waves_m64",
        "down_waves_m16",
        "uv_bf16_m16",
        "uv_bf16_m64",
        "uv_fp8_3d_m16",
        "uv_fp8_2d_m64",
    ],
)
def test_dp2_tp8_fp8_oproj_and_uv_all_reduce_bit_exact_and_race_free(
    dp_tp_interpret_results, case
) -> None:
    got = dp_tp_interpret_results[case]
    assert got["dp0_equal"] and got["dp1_equal"] and not got["races"], (case, got)
    assert got["dp_distinct"], f"{case}: DP0 and DP1 outputs should differ"


def test_deviceless_tpu7x_2x2x2_dp2_tp8_aot_compiles(tpu7x_aot_results) -> None:
    for key, ok in tpu7x_aot_results.items():
        assert ok, f"tpu7x:2x2x2 AoT check failed for {key}: {ok}"


def _interpret_worker() -> None:
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    assert len(devices) >= WORLD, devices
    mesh = Mesh(np.asarray(devices[:WORLD]).reshape(DP, TP), (LANE_AXIS, AXIS))
    sh2d = NamedSharding(mesh, P(LANE_AXIS, AXIS))
    rng = np.random.default_rng(2026)

    ranks_2d = np.broadcast_to(np.arange(TP, dtype=np.int32)[None, :], (DP, TP))
    lanes_2d = np.broadcast_to(np.arange(DP, dtype=np.int32)[:, None], (DP, TP))

    def same_bits(a: np.ndarray, b: np.ndarray) -> bool:
        return np.array_equal(
            np.asarray(a).view(np.uint16), np.asarray(b).view(np.uint16)
        )

    def run_2d(body, *arrays, ranks=ranks_2d, lanes=lanes_2d):
        """Run ``body(rank [1], lane [1], *local_arrays)`` on ``(DP=2, TP=8)`` in
        the Pallas TPU interpreter with the race detector enabled."""

        def per_core(r_cell, l_cell, *xs):
            out = body(
                r_cell.reshape(1),
                l_cell.reshape(1),
                *(x[0, 0] for x in xs),
            )
            return jax.tree.map(lambda y: y[None, None], out)

        raw_args = [ranks, lanes, *arrays]
        dev_args = [jax.device_put(jnp.asarray(a), sh2d) for a in raw_args]
        fn = jax.jit(
            jax.shard_map(
                per_core,
                mesh=mesh,
                in_specs=(P(LANE_AXIS, AXIS),) * len(dev_args),
                out_specs=P(LANE_AXIS, AXIS),
                check_vma=False,
            )
        )
        pltpu.reset_tpu_interpret_mode_state()
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
            out = jax.tree.map(np.asarray, jax.block_until_ready(fn(*dev_args)))
        return out, bool(interpret_pallas_call.races.races_found)

    result: dict = {}

    # 1. small_all_reduce: oneshot (r=2) and twoshot (r=16, 32, 64).
    for form, rows in (
        ("oneshot", 2),
        ("twoshot", 16),
        ("twoshot", 32),
        ("twoshot", 64),
    ):
        x = rng.integers(-20, 21, (DP, TP, rows, HIDDEN)).astype(np.float32) * (2.0**-3)
        x[1] = x[1] * 3.0 + 0.5
        x_bf16 = x.astype(jnp.bfloat16)
        out, races = run_2d(
            lambda r, ln, blk, _f=form: ar.small_all_reduce(
                blk,
                num_cores=TP,
                axis=AXIS,
                rank=r,
                lane_axis=LANE_AXIS,
                lane=ln,
                form=_f,
            ),
            x_bf16,
        )
        want0 = _rank_order_sum(x_bf16[0])
        want1 = _rank_order_sum(x_bf16[1])
        result[f"{form}_r{rows}"] = dict(
            dp0_equal=all(same_bits(out[0, c], want0) for c in range(TP)),
            dp1_equal=all(same_bits(out[1, c], want1) for c in range(TP)),
            dp_distinct=not same_bits(want0, want1),
            races=races,
        )

    # 2. lax.axis_index mode (rank=None, lane=None) on 2-D mesh.
    x_ax = (rng.standard_normal((DP, TP, 16, HIDDEN), dtype=np.float32)).astype(
        jnp.bfloat16
    )
    out_ax, races_ax = run_2d(
        lambda _r, _ln, blk: ar.small_all_reduce(
            blk,
            num_cores=TP,
            axis=AXIS,
            rank=None,
            lane_axis=LANE_AXIS,
            lane=None,
            form="twoshot",
        ),
        x_ax,
    )
    want_ax0 = _rank_order_sum(x_ax[0])
    want_ax1 = _rank_order_sum(x_ax[1])
    result["axis_index_r16"] = dict(
        dp0_equal=all(same_bits(out_ax[0, c], want_ax0) for c in range(TP)),
        dp1_equal=all(same_bits(out_ax[1, c], want_ax1) for c in range(TP)),
        dp_distinct=not same_bits(want_ax0, want_ax1),
        races=races_ax,
    )

    # 3. Chip-pairs form: selftest blocks (opposite signs on DP0 vs DP1) and random.
    base_st = ar.selftest_blocks(TP, 64, HIDDEN)
    x_st = np.stack([base_st, -base_st], axis=0).astype(jnp.bfloat16)
    out_st, races_st = run_2d(
        lambda r, ln, blk: ar.small_all_reduce(
            blk,
            num_cores=TP,
            axis=AXIS,
            rank=r,
            lane_axis=LANE_AXIS,
            lane=ln,
            form="pairs",
        ),
        x_st,
    )
    result["pairs_selftest_r64"] = dict(
        dp0_equal=all(ar.selftest_ok(base_st, out_st[0, c]) for c in range(TP)),
        dp1_equal=all(ar.selftest_ok(-base_st, out_st[1, c]) for c in range(TP)),
        dp_distinct=not same_bits(out_st[0, 0], out_st[1, 0]),
        races=races_st,
    )

    for rows in (16, 64):
        xp = (rng.standard_normal((DP, TP, rows, HIDDEN), dtype=np.float32)).astype(
            jnp.bfloat16
        )
        out_p, races_p = run_2d(
            lambda r, ln, blk: ar.small_all_reduce(
                blk,
                num_cores=TP,
                axis=AXIS,
                rank=r,
                lane_axis=LANE_AXIS,
                lane=ln,
                form="pairs",
            ),
            xp,
        )
        wp0 = _pairs_sum(xp[0])
        wp1 = _pairs_sum(xp[1])
        result[f"pairs_random_r{rows}"] = dict(
            dp0_equal=all(same_bits(out_p[0, c], wp0) for c in range(TP)),
            dp1_equal=all(same_bits(out_p[1, c], wp1) for c in range(TP)),
            dp_distinct=not same_bits(wp0, wp1),
            races=races_p,
        )

    # 4. small_all_reduce_valid_rows with asymmetric valid counts across DP0 and DP1.
    _, fold_rows = ar.fold_geometry(16, HIDDEN, TP, TILE_ROWS)
    assert fold_rows == 2
    for rows, nv0, nv1, tag in (
        (16, 2, 12, "valid_rows_r16_nv2_vs_12"),
        (16, 1, 2, "valid_rows_r16_nv1_vs_2"),
        (32, 0, 32, "valid_rows_r32_nv0_vs_32"),
    ):
        xv = (rng.standard_normal((DP, TP, rows, HIDDEN), dtype=np.float32)).astype(
            jnp.bfloat16
        )
        nv_arr = np.array([[[nv0]] * TP, [[nv1]] * TP], dtype=np.int32)  # [DP, TP, 1]
        out_v, races_v = run_2d(
            lambda r, ln, nv, blk: ar.small_all_reduce_valid_rows(
                blk,
                nv,
                r,
                num_cores=TP,
                axis=AXIS,
                tile_rows=TILE_ROWS,
                lane_axis=LANE_AXIS,
                lane=ln,
            ),
            nv_arr,
            xv,
        )
        plain0 = _rank_order_sum(xv[0])
        plain1 = _rank_order_sum(xv[1])

        def check_lane(lane_out, plain_ref, nv):
            for c in range(TP):
                got_c = lane_out[c]
                if not same_bits(got_c[:nv], plain_ref[:nv]):
                    return False
                if nv <= fold_rows:
                    if got_c[nv:].view(np.uint16).any():
                        return False
                elif not same_bits(got_c, plain_ref):
                    return False
            return True

        result[tag] = dict(
            dp0_ok=check_lane(out_v[0], plain0, nv0),
            dp1_ok=check_lane(out_v[1], plain1, nv1),
            races=races_v,
        )

    # 5. Positive control: swapping rank 0 and rank 1 on DP0 corrupts DP0's sum.
    bad_ranks = ranks_2d.copy()
    bad_ranks[0, 0], bad_ranks[0, 1] = 1, 0
    x_ctrl = (rng.standard_normal((DP, TP, 16, HIDDEN), dtype=np.float32)).astype(
        jnp.bfloat16
    )
    # Use asymmetric column values so slot swap changes output bits.
    x_ctrl[0, 0, :, : HIDDEN // TP] = jnp.bfloat16(7.0)
    x_ctrl[0, 1, :, : HIDDEN // TP] = jnp.bfloat16(-3.0)
    pltpu.reset_tpu_interpret_mode_state()
    dev_bad = [
        jax.device_put(jnp.asarray(a), sh2d) for a in (bad_ranks, lanes_2d, x_ctrl)
    ]
    fn_bad = jax.jit(
        jax.shard_map(
            lambda r, ln, blk: ar.small_all_reduce(
                blk[0, 0],
                num_cores=TP,
                axis=AXIS,
                rank=r.reshape(1),
                lane_axis=LANE_AXIS,
                lane=ln.reshape(1),
                form="twoshot",
            )[None, None],
            mesh=mesh,
            in_specs=(P(LANE_AXIS, AXIS),) * 3,
            out_specs=P(LANE_AXIS, AXIS),
            check_vma=False,
        )
    )
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=False)):
        out_bad = np.asarray(jax.block_until_ready(fn_bad(*dev_bad)))
    want_ctrl0 = _rank_order_sum(x_ctrl[0])
    result["swapped_lanes_detected"] = not same_bits(out_bad[0, 0], want_ctrl0)

    # 6. fp8_matmul_all_reduce on (DP=2, TP=8): o_proj & down_proj.
    w_q = rng.integers(-2, 3, (DP, TP, K_OPROJ, HIDDEN)).astype(F8)
    w_s = rng.uniform(2.0**-8, 2.0**-6, (DP, TP, HIDDEN)).astype(np.float32)
    for m, waves, tag in (
        (16, True, "oproj_waves_m16"),
        (16, False, "oproj_nowaves_m16"),
        (64, True, "oproj_waves_m64"),
    ):
        xm = _exact_activations(rng, DP, TP, m, K_OPROJ)
        out_m, races_m = run_2d(
            lambda r, ln, a, b, c, _w=waves: oproj.fp8_matmul_all_reduce(
                a,
                b,
                c,
                r,
                num_cores=TP,
                axis=AXIS,
                lane_axis=LANE_AXIS,
                lane=ln,
                waves=_w,
                max_m=oproj.LIMIT_M,
            ),
            xm,
            w_q,
            w_s,
        )
        wm0 = _rank_order_sum(
            np.stack([_partial_fp8(xm[0, c], w_q[0, c], w_s[0, c]) for c in range(TP)])
        )
        wm1 = _rank_order_sum(
            np.stack([_partial_fp8(xm[1, c], w_q[1, c], w_s[1, c]) for c in range(TP)])
        )
        result[tag] = dict(
            dp0_equal=all(same_bits(out_m[0, c], wm0) for c in range(TP)),
            dp1_equal=all(same_bits(out_m[1, c], wm1) for c in range(TP)),
            dp_distinct=not same_bits(wm0, wm1),
            races=races_m,
        )

    w_qd = rng.integers(-2, 3, (DP, TP, K_DOWN, HIDDEN)).astype(F8)
    w_sd = rng.uniform(2.0**-8, 2.0**-6, (DP, TP, HIDDEN)).astype(np.float32)
    xd = _exact_activations(rng, DP, TP, 16, K_DOWN)
    out_d, races_d = run_2d(
        lambda r, ln, a, b, c: oproj.fp8_matmul_all_reduce(
            a,
            b,
            c,
            r,
            num_cores=TP,
            axis=AXIS,
            lane_axis=LANE_AXIS,
            lane=ln,
            waves=True,
            max_m=oproj.LIMIT_M,
        ),
        xd,
        w_qd,
        w_sd,
    )
    wd0 = _rank_order_sum(
        np.stack([_partial_fp8(xd[0, c], w_qd[0, c], w_sd[0, c]) for c in range(TP)])
    )
    wd1 = _rank_order_sum(
        np.stack([_partial_fp8(xd[1, c], w_qd[1, c], w_sd[1, c]) for c in range(TP)])
    )
    result["down_waves_m16"] = dict(
        dp0_equal=all(same_bits(out_d[0, c], wd0) for c in range(TP)),
        dp1_equal=all(same_bits(out_d[1, c], wd1) for c in range(TP)),
        dp_distinct=not same_bits(wd0, wd1),
        races=races_d,
    )

    # 7. fp8_uv_matmul_all_reduce on (DP=2, TP=8): bf16 & scaled fp8 (3D & 2D).
    w_uv_bf16 = (rng.integers(-3, 4, (DP, TP, HEADS, LATENT, VDIM)) * 2.0**-6).astype(
        jnp.bfloat16
    )
    for m in (16, 64):
        x_lat = rng.integers(-3, 4, (DP, TP, m, HEADS * LATENT)).astype(jnp.bfloat16)
        v_ref = (
            np.einsum(
                "dtnhc,dthcv->dtnhv",
                np.asarray(x_lat, np.float32).reshape(DP, TP, m, HEADS, LATENT),
                np.asarray(w_uv_bf16, np.float32),
            )
            .reshape(DP, TP, m, K_OPROJ)
            .astype(jnp.bfloat16)
        )
        (fused_u, plain_u), races_u = run_2d(
            lambda r, ln, xl, wuv, w, s, vr: (
                oproj.fp8_uv_matmul_all_reduce(
                    xl,
                    wuv,
                    w,
                    s,
                    r,
                    num_cores=TP,
                    axis=AXIS,
                    out_dtype=jnp.bfloat16,
                    lane_axis=LANE_AXIS,
                    lane=ln,
                    waves=True,
                    max_m=oproj.LIMIT_M,
                ),
                oproj.fp8_matmul_all_reduce(
                    vr,
                    w,
                    s,
                    r,
                    num_cores=TP,
                    axis=AXIS,
                    lane_axis=LANE_AXIS,
                    lane=ln,
                    waves=True,
                    max_m=oproj.LIMIT_M,
                ),
            ),
            x_lat,
            w_uv_bf16,
            w_q,
            w_s,
            v_ref,
        )
        result[f"uv_bf16_m{m}"] = dict(
            dp0_equal=same_bits(fused_u[0], plain_u[0]),
            dp1_equal=same_bits(fused_u[1], plain_u[1]),
            dp_distinct=not same_bits(fused_u[0, 0], fused_u[1, 0]),
            races=races_u,
        )

    w_uv_fp8 = rng.integers(-4, 5, (DP, TP, HEADS, LATENT, VDIM)).astype(F8)
    w_uv_s3 = (2.0 ** rng.integers(-7, -3, (DP, TP, HEADS, 1, VDIM))).astype(
        jnp.bfloat16
    )
    w_uv_s2 = w_uv_s3.reshape(DP, TP, HEADS, VDIM).astype(np.float32)
    for m, s_arr, tag in (
        (16, w_uv_s3, "uv_fp8_3d_m16"),
        (64, w_uv_s2, "uv_fp8_2d_m64"),
    ):
        x_lat = rng.integers(-3, 4, (DP, TP, m, HEADS * LATENT)).astype(jnp.bfloat16)
        v_f32 = np.einsum(
            "dtnhc,dthcv->dtnhv",
            np.asarray(x_lat, np.float32).reshape(DP, TP, m, HEADS, LATENT),
            np.asarray(w_uv_fp8, np.float32),
        ) * np.asarray(w_uv_s3, np.float32).transpose(0, 1, 3, 2, 4)
        v_ref = v_f32.reshape(DP, TP, m, K_OPROJ).astype(jnp.bfloat16)
        (fused_s, plain_s), races_s = run_2d(
            lambda r, ln, xl, wuv, wuvs, w, s, vr: (
                oproj.fp8_uv_matmul_all_reduce(
                    xl,
                    wuv,
                    w,
                    s,
                    r,
                    num_cores=TP,
                    axis=AXIS,
                    out_dtype=jnp.bfloat16,
                    lane_axis=LANE_AXIS,
                    lane=ln,
                    w_uv_scale=wuvs,
                    waves=True,
                    max_m=oproj.LIMIT_M,
                ),
                oproj.fp8_matmul_all_reduce(
                    vr,
                    w,
                    s,
                    r,
                    num_cores=TP,
                    axis=AXIS,
                    lane_axis=LANE_AXIS,
                    lane=ln,
                    waves=True,
                    max_m=oproj.LIMIT_M,
                ),
            ),
            x_lat,
            w_uv_fp8,
            s_arr,
            w_q,
            w_s,
            v_ref,
        )
        result[tag] = dict(
            dp0_equal=same_bits(fused_s[0], plain_s[0]),
            dp1_equal=same_bits(fused_s[1], plain_s[1]),
            dp_distinct=not same_bits(fused_s[0, 0], fused_s[1, 0]),
            races=races_s,
        )

    print("RESULT " + json.dumps(result), flush=True)


def _aot_worker() -> None:
    import re

    from jax._src import tpu_custom_call
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x2")
    assert len(topo.devices) == WORLD

    from vllm_torchtpu.layers.core.fused_moe_gmm import fused_moe_func

    probe_sh = NamedSharding(Mesh(topo.devices[:1], ("x",)), P())
    probe_fn = jax.jit(
        lambda x: pl.pallas_call(lambda src, dst: dst.set(src[...]), out_shape=x)(x)
    )
    try:
        probe_fn.trace(
            jax.ShapeDtypeStruct((8, 128), jnp.bfloat16, sharding=probe_sh)
        ).lower().compile()
    except jax.errors.JaxRuntimeError as exc:
        match = re.search(r"expected <= (\d+)", str(exc))
        if match is None:
            raise
        max_ver = int(match.group(1))
        tpu_custom_call.ir_version_override = lambda: max_ver

    tp_mesh = Mesh(np.asarray(topo.devices).reshape(DP, TP), (LANE_AXIS, AXIS))
    sh = NamedSharding(tp_mesh, P(AXIS))
    S = jax.ShapeDtypeStruct
    out: dict[str, bool] = {}

    for m, form, pair_rows in (
        (2, "oneshot", 0),
        (16, "twoshot", 0),
        (64, "pairs", 64),
    ):
        fn_ar = jax.jit(
            jax.shard_map(
                lambda blk, rk, ln, _f=form, _pr=pair_rows: ar.small_all_reduce(
                    blk,
                    num_cores=TP,
                    axis=AXIS,
                    rank=rk,
                    lane_axis=LANE_AXIS,
                    lane=ln,
                    form=_f,
                    pair_rows=_pr,
                ),
                mesh=tp_mesh,
                in_specs=(P(AXIS),) * 3,
                out_specs=P(AXIS),
                check_vma=False,
            )
        )
        hlo = (
            fn_ar.trace(
                S((TP * m, HIDDEN), jnp.bfloat16, sharding=sh),
                S((TP,), jnp.int32, sharding=sh),
                S((TP,), jnp.int32, sharding=sh),
            )
            .lower()
            .compile()
            .as_text()
        )
        out[f"small_ar_{form}_m{m}"] = "num_partitions=16" in hlo

    for m in (16, 32):
        fn_vr = jax.jit(
            jax.shard_map(
                lambda blk, nv, rk, ln: ar.small_all_reduce_valid_rows(
                    blk,
                    nv,
                    rk,
                    num_cores=TP,
                    axis=AXIS,
                    tile_rows=TILE_ROWS,
                    lane_axis=LANE_AXIS,
                    lane=ln,
                ),
                mesh=tp_mesh,
                in_specs=(P(AXIS),) * 4,
                out_specs=P(AXIS),
                check_vma=False,
            )
        )
        hlo = (
            fn_vr.trace(
                S((TP * m, HIDDEN), jnp.bfloat16, sharding=sh),
                S((TP,), jnp.int32, sharding=sh),
                S((TP,), jnp.int32, sharding=sh),
                S((TP,), jnp.int32, sharding=sh),
            )
            .lower()
            .compile()
            .as_text()
        )
        out[f"small_ar_valid_rows_m{m}"] = "num_partitions=16" in hlo

    fn_psum = jax.jit(
        jax.shard_map(
            lambda blk, _rk, _l: jax.lax.psum(blk, AXIS),
            mesh=tp_mesh,
            in_specs=(P(AXIS),) * 3,
            out_specs=P(AXIS),
            check_vma=False,
        )
    )
    hlo_psum = (
        fn_psum.trace(
            S((TP * 128, HIDDEN), jnp.bfloat16, sharding=sh),
            S((TP,), jnp.int32, sharding=sh),
            S((TP,), jnp.int32, sharding=sh),
        )
        .lower()
        .compile()
        .as_text()
    )
    out["psum_above_intra_dp"] = "num_partitions=16" in hlo_psum and (
        "{'d'}" in hlo_psum
        or "{{0,1,2,3,4,5,6,7},{8,9,10,11,12,13,14,15}}" in hlo_psum.replace(" ", "")
    )

    for k_dim in (K_OPROJ, K_DOWN):
        for m in (16, 64, 96):
            fn_mm = jax.jit(
                jax.shard_map(
                    lambda a, b, c, rk, ln: oproj.fp8_matmul_all_reduce(
                        a,
                        b,
                        c,
                        rk,
                        num_cores=TP,
                        axis=AXIS,
                        lane_axis=LANE_AXIS,
                        lane=ln,
                        waves=True,
                        max_m=96,
                        limit_m=96,
                    ),
                    mesh=tp_mesh,
                    in_specs=(P(AXIS),) * 5,
                    out_specs=P(AXIS),
                    check_vma=False,
                )
            )
            hlo = (
                fn_mm.trace(
                    S((TP * m, k_dim), jnp.bfloat16, sharding=sh),
                    S((TP * k_dim, HIDDEN), F8, sharding=sh),
                    S((TP * HIDDEN,), jnp.float32, sharding=sh),
                    S((TP,), jnp.int32, sharding=sh),
                    S((TP,), jnp.int32, sharding=sh),
                )
                .lower()
                .compile()
                .as_text()
            )
            out[f"fp8_mm_ar_k{k_dim}_m{m}"] = "num_partitions=16" in hlo

    for m in (16, 64, 96):
        fn_uv_u = jax.jit(
            jax.shard_map(
                lambda a, b, c, d, rk, ln: oproj.fp8_uv_matmul_all_reduce(
                    a,
                    b,
                    c,
                    d,
                    rk,
                    num_cores=TP,
                    axis=AXIS,
                    out_dtype=jnp.bfloat16,
                    lane_axis=LANE_AXIS,
                    lane=ln,
                    waves=True,
                    max_m=96,
                    limit_m=96,
                ),
                mesh=tp_mesh,
                in_specs=(P(AXIS),) * 6,
                out_specs=P(AXIS),
                check_vma=False,
            )
        )
        hlo_u = (
            fn_uv_u.trace(
                S((TP * m, HEADS * LATENT), jnp.bfloat16, sharding=sh),
                S((TP * HEADS, LATENT, VDIM), jnp.bfloat16, sharding=sh),
                S((TP * K_OPROJ, HIDDEN), F8, sharding=sh),
                S((TP * HIDDEN,), jnp.float32, sharding=sh),
                S((TP,), jnp.int32, sharding=sh),
                S((TP,), jnp.int32, sharding=sh),
            )
            .lower()
            .compile()
            .as_text()
        )
        out[f"fp8_uv_bf16_m{m}"] = "num_partitions=16" in hlo_u

        fn_uv_s = jax.jit(
            jax.shard_map(
                lambda a, b, bs, c, d, rk, ln: oproj.fp8_uv_matmul_all_reduce(
                    a,
                    b,
                    c,
                    d,
                    rk,
                    num_cores=TP,
                    axis=AXIS,
                    out_dtype=jnp.bfloat16,
                    lane_axis=LANE_AXIS,
                    lane=ln,
                    w_uv_scale=bs,
                    waves=True,
                    max_m=96,
                    limit_m=96,
                ),
                mesh=tp_mesh,
                in_specs=(P(AXIS),) * 7,
                out_specs=P(AXIS),
                check_vma=False,
            )
        )
        hlo_s = (
            fn_uv_s.trace(
                S((TP * m, HEADS * LATENT), jnp.bfloat16, sharding=sh),
                S((TP * HEADS, LATENT, VDIM), F8, sharding=sh),
                S((TP * HEADS, 1, VDIM), jnp.bfloat16, sharding=sh),
                S((TP * K_OPROJ, HIDDEN), F8, sharding=sh),
                S((TP * HIDDEN,), jnp.float32, sharding=sh),
                S((TP,), jnp.int32, sharding=sh),
                S((TP,), jnp.int32, sharding=sh),
            )
            .lower()
            .compile()
            .as_text()
        )
        out[f"fp8_uv_scaled_m{m}"] = "num_partitions=16" in hlo_s

    single_mesh = Mesh(np.asarray(topo.devices[:1]), ("x",))
    rep1 = NamedSharding(single_mesh, P())
    with jax.sharding.set_mesh(single_mesh):
        for m_gath in (32, 64, 128):
            hlo_moe = (
                jax.jit(
                    lambda x, w1, w2, s1, s2, tw, ti, e0: fused_moe_func(
                        x,
                        w1,
                        w2,
                        s1,
                        s2,
                        None,
                        None,
                        tw,
                        ti,
                        e0,
                        topk=8,
                        activation="silu",
                        use_ep=True,
                        use_sparse_core=True,
                        onehot_moe_permute_threshold=511,
                        rhs_quant_dtype=jnp.float4_e2m1fn,
                        skip_padded_tokens=True,
                    )
                )
                .trace(
                    S((m_gath, HIDDEN), jnp.bfloat16, sharding=rep1),
                    S((64, 3072, 1024), jnp.uint8, sharding=rep1),
                    S((64, 256, HIDDEN), jnp.uint8, sharding=rep1),
                    S((64, 12, 1, 1024), jnp.float32, sharding=rep1),
                    S((64, 1, 1, HIDDEN), jnp.float32, sharding=rep1),
                    S((m_gath, 8), jnp.bfloat16, sharding=rep1),
                    S((m_gath, 8), jnp.int32, sharding=rep1),
                    S((), jnp.int32, sharding=rep1),
                )
                .lower()
                .compile()
                .as_text()
            )
            out[f"ep4_tp4_gmm_v2_w4a8_m{m_gath}"] = "gmm_v2" in hlo_moe

    print("RESULT " + json.dumps(out), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["interpret_worker"]:
        _interpret_worker()
    elif sys.argv[1:] == ["aot_worker"]:
        _aot_worker()
