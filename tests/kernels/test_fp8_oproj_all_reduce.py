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
"""The fused row-parallel FP8 matmul + all-reduce: its static geometry, and the kernel
on 16 CPU devices in the Pallas TPU interpreter with the race detector at 16, 32 and 64
rows, bit for bit against a numpy oracle of fp8_skinny's partial summed in float32 in
rank order, and with W_UV first (uv mode) against the bf16 per-head bmm followed by the
plain kernel. The interpreter does not model VMEM, so whether 64 rows fit the scoped
limit is left to a chip."""

import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.quantized_matmul import fp8_oproj_all_reduce as k
from vllm_torchtpu.kernels.quantized_matmul import fp8_skinny

pytestmark = pytest.mark.cpu_test

N = 16
AXIS = "d"
K, N_OUT = 1024, 6144
HEADS, LATENT = 4, 512
ROWS = (16, 32, 64)
F8 = jnp.float8_e4m3fn


def test_tile_matches_fp8_skinny_o_proj_config():
    for shape in ((1024, 6144), (2048, 6144), (1536, 6144)):
        split, tile, nbuf = fp8_skinny.TUNED[shape]
        assert split == "n" and k.TUNED[shape] == (tile, nbuf)


@pytest.mark.parametrize(
    "m,kk,n,cores,ok",
    [
        (4, 1024, 6144, 16, True),
        (16, 1024, 6144, 16, True),
        (16, 1024, 6144, 8, True),
        (16, 2048, 6144, 8, True),
        (16, 1536, 6144, 8, True),
        (17, 1024, 6144, 16, False),  # above 16 rows
        (4, 2048, 16384, 16, False),  # unmeasured shape
        (4, 1024, 6144, 1, False),
        (4, 1024, 6144, 32, False),  # 192-lane chunks
    ],
)
def test_supports(m, kk, n, cores, ok):
    assert k.supports(m, kk, n, cores) is ok


@pytest.mark.parametrize(
    "m,max_m,ok",
    [
        (32, 32, True),
        (33, 32, False),
        (48, 64, True),
        (64, 64, True),
        (65, 64, False),
        (80, 96, True),
        (96, 96, True),
        (97, 96, False),
        (128, 128, False),  # above the kernel's VMEM limit
    ],
)
def test_supports_raised_row_cap(m, max_m, ok):
    assert k.supports(m, 1024, 6144, 16, max_m) is ok
    assert k.supports(m, 2048, 6144, 8, max_m) is ok
    assert k.supports(m, 1536, 6144, 8, max_m) is ok


def test_supports_extended_limit_m():
    assert k.EXTENDED_LIMIT_M == 256
    assert k.supports(128, 2048, 6144, 8, max_m=128, limit_m=k.EXTENDED_LIMIT_M)
    assert k.supports_uv(
        128, 8, 512, 2048, 6144, 8, max_m=128, limit_m=k.EXTENDED_LIMIT_M
    )
    assert k.supports(224, 1024, 6144, 16, max_m=224, limit_m=k.EXTENDED_LIMIT_M)
    assert k.supports(256, 1024, 6144, 16, max_m=256, limit_m=k.EXTENDED_LIMIT_M)
    assert not k.supports(257, 1024, 6144, 16, max_m=257, limit_m=k.EXTENDED_LIMIT_M)


def test_owner_waves_cover_every_owner_once_after_its_last_column():
    waves = k.owner_waves(16, 6144, 2048)
    assert waves == [list(range(0, 5)), list(range(5, 10)), list(range(10, 16))]
    own = 6144 // 16
    for tile, owners in enumerate(waves):
        for j in owners:
            assert ((j + 1) * own - 1) // 2048 == tile

    waves_tp8 = k.owner_waves(8, 6144, 1024)
    assert waves_tp8 == [[0], [1], [2, 3], [4], [5], [6, 7]]
    own8 = 6144 // 8
    for tile, owners in enumerate(waves_tp8):
        for j in owners:
            assert ((j + 1) * own8 - 1) // 1024 == tile


def _partial(x, w_q, w_s):
    """fp8_skinny's bf16 partial of one rank: x [m, k] quantized per row."""
    q_max = float(jnp.finfo(F8).max)
    xf = np.asarray(x, np.float32)
    scale = np.abs(xf).max(axis=1, keepdims=True) * np.float32(1.0 / q_max)
    scale = np.where(scale == 0, np.float32(1.0), scale)
    x_q = np.clip(xf * (np.float32(1.0) / scale), -q_max, q_max).astype(F8)
    y = (x_q.astype(np.float64) @ w_q.astype(np.float64)).astype(np.float32)
    return (y * scale * w_s).astype(jnp.bfloat16)


def _all_reduce(partials):
    """The kernel's sum: float32 over the ranks in rank order, rounded once."""
    acc = np.zeros(partials[0].shape, np.float32)
    for p in partials:
        acc = acc + p.astype(np.float32)
    return acc.astype(jnp.bfloat16)


def _exact_activations(rng, n_ranks, m, k_dim):
    """x [n_ranks, m, k_dim] bf16 whose quantization is exact: each row 2^e times
    integers, one of them +-448 (the fp8 max) and the rest in [-16, 16], so x_q is
    those integers and the float32 matmul is exact in any order."""
    v = rng.integers(-16, 17, (n_ranks, m, k_dim)).astype(np.float32)
    v[:, np.arange(m), rng.integers(0, k_dim, m)] = 448.0 * rng.choice([-1, 1], m)
    return (v * 2.0 ** rng.integers(-6, 3, (n_ranks, m, 1))).astype(jnp.bfloat16)


def _run_worker():
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={N}"
        " --xla_allow_excess_precision=false",
    )
    proc = subprocess.run(
        [sys.executable, __file__, "worker"],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.fixture(scope="module")
def on_16_devices():
    return _run_worker()


@pytest.mark.parametrize("m", ROWS)
def test_kernel_is_the_oracle_bit_for_bit(on_16_devices, m):
    """A chunk sent to the wrong owner or slot, a wrong quantization, rows past
    16 dropped, or a read before its DMA lands changes bits or trips the race
    detector."""
    got = on_16_devices[f"oracle_{m}"]
    assert got["equal"] and not got["races"], got


@pytest.mark.parametrize("m", ROWS)
def test_uv_mode_is_bmm_then_kernel_bit_for_bit(on_16_devices, m):
    """W_UV applied to the wrong head, latent slice or dtype, or the projected
    values read before W_UV lands, changes bits or trips the race detector."""
    got = on_16_devices[f"uv_{m}"]
    assert got["equal"] and not got["races"], got


@pytest.mark.parametrize("m", (16, 64, 96))
def test_tp8_oproj_and_scaled_uv_are_bit_for_bit_and_race_free(on_16_devices, m):
    """8-rank TP8 o_proj (2048, 6144) with waves=True, dense down_proj (1536, 6144),
    and scaled FP8 W_UV + W_UV_scale ([heads, 1, v] bf16 and [heads, v] f32) match
    the numpy/plain oracle bit-for-bit with zero races."""
    for key in (f"tp8_oracle_{m}", f"tp8_uv_scaled_3d_{m}", f"tp8_uv_scaled_2d_{m}"):
        got = on_16_devices[key]
        assert got["equal"] and not got["races"], (key, got)
    if m == 16:
        got_down = on_16_devices["tp8_down_16"]
        assert got_down["equal"] and not got_down["races"], got_down
    assert on_16_devices["tpu7x_export_ok"]


def _all_reduce_pairs(partials):
    """Two-stage chip-paired sum: each chip's two ranks sum in f32 and round to
    bf16, then the chip sums are summed in f32 in chip order and rounded once."""
    n = len(partials)
    chips = n // 2
    chip_sums = [
        (
            partials[2 * c].astype(np.float32) + partials[2 * c + 1].astype(np.float32)
        ).astype(jnp.bfloat16)
        for c in range(chips)
    ]
    acc = np.zeros(chip_sums[0].shape, np.float32)
    for cs in chip_sums:
        acc = acc + cs.astype(np.float32)
    return acc.astype(jnp.bfloat16)


def _all_reduce_pairs_quantized(partials, wire: str):
    """Exact numpy oracle for Stage-1 per-channel quantized (`int16` or `int8`)
    chip-pair reduce-scatter + Stage-2 chip-paired all-gather."""
    n = len(partials)
    chips = n // 2
    q_max = np.float32(32767.0 if wire == "int16" else 127.0)
    q_dtype = np.int16 if wire == "int16" else np.int8
    dequant_chips = []
    for c in range(chips):
        pair_f32 = partials[2 * c].astype(np.float32) + partials[2 * c + 1].astype(
            np.float32
        )
        amax = np.max(np.abs(pair_f32), axis=0, keepdims=True)
        s_c = np.where(amax == 0, np.float32(1.0), amax * (np.float32(1.0) / q_max))
        q_c = np.clip(
            np.rint(pair_f32 * (np.float32(1.0) / s_c)), -q_max, q_max
        ).astype(q_dtype)
        dequant_chips.append(q_c.astype(np.float32) * s_c)
    acc = dequant_chips[0]
    for dc in dequant_chips[1:]:
        acc = acc + dc
    return acc.astype(jnp.bfloat16)


def _all_reduce_fast_pairs(partials, wire: str):
    """Exact numpy oracle for `fast_pairs=True`: for chunk c_id = p*chips + k
    owned by chip k, own chip k stays in exact f32 (or bf16-rounded when
    wire=='bf16'), and remote chips s=0..chips-2 arrive from chip (k-1-s)%chips
    (quantized when wire != 'bf16') and accumulate in slot order."""
    n = len(partials)
    chips = n // 2
    own = partials[0].shape[1] // n
    pair_f32 = [
        partials[2 * c].astype(np.float32) + partials[2 * c + 1].astype(np.float32)
        for c in range(chips)
    ]
    if wire == "bf16":
        remote_chips = [pf.astype(jnp.bfloat16).astype(np.float32) for pf in pair_f32]
    else:
        q_max = np.float32(32767.0 if wire == "int16" else 127.0)
        q_dtype = np.int16 if wire == "int16" else np.int8
        remote_chips = []
        for pf in pair_f32:
            amax = np.max(np.abs(pf), axis=0, keepdims=True)
            s_c = np.where(amax == 0, np.float32(1.0), amax * (np.float32(1.0) / q_max))
            q_c = np.clip(np.rint(pf * (np.float32(1.0) / s_c)), -q_max, q_max).astype(
                q_dtype
            )
            remote_chips.append(q_c.astype(np.float32) * s_c)

    out_chunks = []
    for c_id in range(n):
        k_owner = c_id % chips
        sl = slice(c_id * own, (c_id + 1) * own)
        if wire == "bf16":
            acc = remote_chips[k_owner][:, sl].copy()
        else:
            acc = pair_f32[k_owner][:, sl].copy()
        for s_idx in range(chips - 1):
            src_chip = (k_owner - 1 - s_idx) % chips
            acc = acc + remote_chips[src_chip][:, sl]
        out_chunks.append(acc.astype(jnp.bfloat16))
    return np.concatenate(out_chunks, axis=1)


def test_wire_validation_and_env_choices(monkeypatch):
    from vllm_torchtpu import envs

    assert envs.TPU_FUSED_OPROJ_AR_WIRE == "bf16"
    assert envs.TPU_FUSED_OPROJ_AR_FAST_PAIRS is False
    monkeypatch.setenv("TPU_FUSED_OPROJ_AR_FAST_PAIRS", "1")
    assert envs.TPU_FUSED_OPROJ_AR_FAST_PAIRS is True
    monkeypatch.delenv("TPU_FUSED_OPROJ_AR_FAST_PAIRS", raising=False)
    for valid in ("bf16", "int16", "int8", "INT16", ""):
        monkeypatch.setenv("TPU_FUSED_OPROJ_AR_WIRE", valid)
        assert envs.TPU_FUSED_OPROJ_AR_WIRE.lower() == valid.lower()
    monkeypatch.setenv("TPU_FUSED_OPROJ_AR_WIRE", "fp4")
    with pytest.raises(ValueError):
        _ = envs.TPU_FUSED_OPROJ_AR_WIRE
    monkeypatch.delenv("TPU_FUSED_OPROJ_AR_WIRE", raising=False)
    with pytest.raises(ValueError, match="wire"):
        k._norm_wire("fp16")


def test_tpu7x_export_tp16_up_to_m256(on_16_devices):
    """TPU7x export verification for TP16 o_proj (1024, 6144) through m=256."""
    assert on_16_devices["tpu7x_export_tp16_m256_ok"]
    assert on_16_devices["tpu7x_export_pairs_ok"]
    assert on_16_devices["tpu7x_export_k2_modes_ok"]
    assert on_16_devices["tpu7x_export_fast_pairs_ok"]


@pytest.mark.parametrize("m", (32, 64, 96))
def test_chip_pairs_mode_is_bit_for_bit_and_race_free(on_16_devices, m):
    """Chip-paired two-stage exchange on 16 and 8 ranks (plain, waves, and UV)
    matches the two-stage chip-pair oracle bit-for-bit with zero races."""
    for key in (
        f"tp16_pairs_w_{m}",
        f"tp16_pairs_nowave_{m}",
        f"tp8_pairs_uv_{m}",
    ):
        got = on_16_devices[key]
        assert got["equal"] and not got["races"], (key, got)


@pytest.mark.parametrize("m", (32, 80, 96))
def test_ag_pairs_and_quantized_wires_are_accurate_and_race_free(on_16_devices, m):
    """`ag_pair_rows` matches full f32 rank-order all-reduce to 0 ULP with zero
    races; `wire='int16'` and `wire='int8'` agree bit-for-bit across all cores,
    match their quantized oracles to >= 99.9% exact 0-ULP (within 1-f32-ULP
    reciprocal ties), and `int16` cuts `bf16` chip-pair rounding error by > 2.5x."""
    ag = on_16_devices[f"tp8_agpairs_uv_{m}"]
    assert ag["equal_f32_ar"] and not ag["races"], ag

    q16 = on_16_devices[f"tp8_pairs_int16_uv_{m}"]
    assert q16["all_cores_equal"] and not q16["races"], q16
    assert q16["oracle_exact_frac"] >= 0.9995, q16
    assert q16["oracle_within_tie_tol"], q16
    assert q16["f32_rel_l2"] < 0.0012, q16
    assert q16["f32_rel_l2"] < 0.5 * q16["bf16_pairs_rel_l2"], q16

    q8 = on_16_devices[f"tp8_pairs_int8_uv_{m}"]
    assert q8["all_cores_equal"] and not q8["races"], q8
    assert q8["oracle_exact_frac"] >= 0.999, q8
    assert q8["oracle_within_tie_tol"], q8
    assert q8["f32_rel_l2"] < 0.01, q8


@pytest.mark.parametrize("m", (32, 48, 64, 80))
def test_fast_pairs_tp8_uv_is_accurate_and_race_free(on_16_devices, m):
    """`fast_pairs=True` on TP8 UV (`waves=True`) across bf16/int16/int8 wires
    has zero races, agrees bit-for-bit across all cores, matches its oracle,
    and preserves exact own-chip f32 accuracy."""
    bf = on_16_devices[f"tp8_fp_bf16_uv_{m}"]
    assert bf["equal"] and not bf["races"], bf

    q16 = on_16_devices[f"tp8_fp_int16_uv_{m}"]
    assert q16["all_cores_equal"] and not q16["races"], q16
    assert q16["oracle_exact_frac"] >= 0.9995, q16
    assert q16["oracle_within_tie_tol"], q16
    assert q16["f32_rel_l2"] < 0.0012, q16

    q8 = on_16_devices[f"tp8_fp_int8_uv_{m}"]
    assert q8["all_cores_equal"] and not q8["races"], q8
    assert q8["oracle_exact_frac"] >= 0.999, q8
    assert q8["oracle_within_tie_tol"], q8
    assert q8["f32_rel_l2"] < 0.01, q8


def test_fast_pairs_tp16_plain_is_accurate_and_race_free(on_16_devices):
    """`fast_pairs=True` on TP16 plain o_proj (both waves=True and waves=False,
    bf16 and int16) matches its oracle with zero races."""
    for key in ("tp16_fp_bf16_w_64", "tp16_fp_bf16_nowave_64"):
        got = on_16_devices[key]
        assert got["equal"] and not got["races"], (key, got)
    q16 = on_16_devices["tp16_fp_int16_w_64"]
    assert q16["all_cores_equal"] and not q16["races"], q16
    assert q16["oracle_exact_frac"] >= 0.9995, q16
    assert q16["oracle_within_tie_tol"], q16
    assert q16["f32_rel_l2"] < 0.0012, q16


def _worker():
    from jax._src.pallas.mosaic import tpu_info
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    assert len(devices) == N, devices
    mesh16 = Mesh(np.asarray(devices), (AXIS,))
    mesh8 = Mesh(np.asarray(devices[:8]), (AXIS,))
    rng = np.random.default_rng(0)

    def run_on(mesh_obj, n_ranks, body, *blocks):
        """body(rank [1], *this core's blocks) on every core in the interpreter:
        its outputs stacked by core, and whether the race detector fired."""
        sharding = NamedSharding(mesh_obj, P(AXIS))

        def per_core(rank, *xs):
            out = body(rank, *(x[0] for x in xs))
            return jax.tree.map(lambda y: y[None], out)

        args = [np.arange(n_ranks, dtype=np.int32), *blocks]
        args = [jax.device_put(jnp.asarray(a), sharding) for a in args]
        fn = jax.jit(
            jax.shard_map(
                per_core,
                mesh=mesh_obj,
                in_specs=(P(AXIS),) * len(args),
                out_specs=P(AXIS),
                check_vma=False,
            )
        )
        pltpu.reset_tpu_interpret_mode_state()
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
            out = jax.tree.map(np.asarray, jax.block_until_ready(fn(*args)))
        return out, bool(interpret_pallas_call.races.races_found)

    def same(a, b):
        return np.array_equal(a.view(np.uint16), np.asarray(b).view(np.uint16))

    def kernel16(r, x, w, s):
        return k.fp8_matmul_all_reduce(
            x, w, s, r, num_cores=N, axis=AXIS, max_m=k.LIMIT_M
        )

    def uv_and_plain16(r, x_lat, w_uv, w, s, v):
        fused = k.fp8_uv_matmul_all_reduce(
            x_lat,
            w_uv,
            w,
            s,
            r,
            num_cores=N,
            axis=AXIS,
            out_dtype=jnp.bfloat16,
            max_m=k.LIMIT_M,
        )
        return fused, kernel16(r, v, w, s)

    w_q = rng.integers(-2, 3, (N, K, N_OUT)).astype(F8)
    w_s = rng.uniform(2.0**-8, 2.0**-6, (N, N_OUT)).astype(np.float32)
    w_uv = rng.integers(-3, 4, (N, HEADS, LATENT, K // HEADS)) * 2.0**-6
    w_uv = w_uv.astype(jnp.bfloat16)
    result = {}
    for m in ROWS:
        x = _exact_activations(rng, N, m, K)
        out, races = run_on(mesh16, N, kernel16, x, w_q, w_s)
        partials = [_partial(x[r], w_q[r], w_s[r]) for r in range(N)]
        want = _all_reduce(partials)
        result[f"oracle_{m}"] = dict(equal=all(same(o, want) for o in out), races=races)

        x_lat = rng.integers(-3, 4, (N, m, HEADS * LATENT)).astype(jnp.bfloat16)
        v = np.einsum(
            "nmhc,nhcv->nmhv",
            np.asarray(x_lat, np.float32).reshape(N, m, HEADS, LATENT),
            np.asarray(w_uv, np.float32),
        )
        v = v.reshape(N, m, K).astype(jnp.bfloat16)
        (fused, plain), races = run_on(
            mesh16, N, uv_and_plain16, x_lat, w_uv, w_q, w_s, v
        )
        result[f"uv_{m}"] = dict(equal=same(fused, plain), races=races)

    # TP8 (8 ranks): o_proj (2048, 6144) with waves=True + scaled FP8 W_UV, and
    # dense down_proj (1536, 6144).
    n8 = 8
    k8 = 2048
    heads8 = 8
    v8 = k8 // heads8  # 256
    w_q8 = rng.integers(-2, 3, (n8, k8, N_OUT)).astype(F8)
    w_s8 = rng.uniform(2.0**-8, 2.0**-6, (n8, N_OUT)).astype(np.float32)
    w_uv_fp8 = rng.integers(-4, 5, (n8, heads8, LATENT, v8)).astype(F8)
    w_uv_s_3d = (2.0 ** rng.integers(-7, -3, (n8, heads8, 1, v8))).astype(jnp.bfloat16)
    w_uv_s_2d = w_uv_s_3d.reshape(n8, heads8, v8).astype(jnp.float32)

    def kernel8(r, x, w, s):
        return k.fp8_matmul_all_reduce(
            x, w, s, r, num_cores=n8, axis=AXIS, waves=True, max_m=k.LIMIT_M
        )

    def uv_scaled8(r, x_lat, w_uv_r, w_uv_sr, w, s, v):
        fused = k.fp8_uv_matmul_all_reduce(
            x_lat,
            w_uv_r,
            w,
            s,
            r,
            num_cores=n8,
            axis=AXIS,
            out_dtype=jnp.bfloat16,
            w_uv_scale=w_uv_sr,
            waves=True,
            max_m=k.LIMIT_M,
        )
        return fused, kernel8(r, v, w, s)

    for m in (16, 64, 96):
        x8 = _exact_activations(rng, n8, m, k8)
        out8, races8 = run_on(mesh8, n8, kernel8, x8, w_q8, w_s8)
        want8 = _all_reduce([_partial(x8[r], w_q8[r], w_s8[r]) for r in range(n8)])
        result[f"tp8_oracle_{m}"] = dict(
            equal=all(same(o, want8) for o in out8), races=races8
        )

        x_lat8 = rng.integers(-3, 4, (n8, m, heads8 * LATENT)).astype(jnp.bfloat16)
        v_f32 = np.einsum(
            "nmhc,nhcv->nmhv",
            np.asarray(x_lat8, np.float32).reshape(n8, m, heads8, LATENT),
            np.asarray(w_uv_fp8, np.float32),
        ) * np.asarray(w_uv_s_3d, np.float32).transpose(0, 2, 1, 3)
        v8_ref = v_f32.reshape(n8, m, k8).astype(jnp.bfloat16)
        (fused3, plain3), races_s3 = run_on(
            mesh8, n8, uv_scaled8, x_lat8, w_uv_fp8, w_uv_s_3d, w_q8, w_s8, v8_ref
        )
        result[f"tp8_uv_scaled_3d_{m}"] = dict(
            equal=same(fused3, plain3), races=races_s3
        )
        (fused2, plain2), races_s2 = run_on(
            mesh8, n8, uv_scaled8, x_lat8, w_uv_fp8, w_uv_s_2d, w_q8, w_s8, v8_ref
        )
        result[f"tp8_uv_scaled_2d_{m}"] = dict(
            equal=same(fused2, plain2), races=races_s2
        )

    # Chip-paired two-stage mode (`pair_rows`) on 16 and 8 ranks (with non-exact
    # float activations so chip-pair rounding order is exercised!).
    def kernel16_pairs_w(r, x, w, s):
        return k.fp8_matmul_all_reduce(
            x,
            w,
            s,
            r,
            num_cores=N,
            axis=AXIS,
            waves=True,
            pair_rows=32,
            max_m=k.LIMIT_M,
        )

    def kernel16_pairs_nowave(r, x, w, s):
        return k.fp8_matmul_all_reduce(
            x,
            w,
            s,
            r,
            num_cores=N,
            axis=AXIS,
            waves=False,
            pair_rows=32,
            max_m=k.LIMIT_M,
        )

    def uv_pairs8(r, x_lat, w_uv_r, w_uv_sr, w, s):
        return k.fp8_uv_matmul_all_reduce(
            x_lat,
            w_uv_r,
            w,
            s,
            r,
            num_cores=n8,
            axis=AXIS,
            out_dtype=jnp.bfloat16,
            w_uv_scale=w_uv_sr,
            waves=True,
            pair_rows=32,
            max_m=k.LIMIT_M,
        )

    for m in (32, 64, 96):
        xp = rng.standard_normal((N, m, K)).astype(jnp.bfloat16)
        want_p16 = _all_reduce_pairs(
            [_partial(xp[r], w_q[r], w_s[r]) for r in range(N)]
        )
        out_pw, races_pw = run_on(mesh16, N, kernel16_pairs_w, xp, w_q, w_s)
        result[f"tp16_pairs_w_{m}"] = dict(
            equal=all(same(o, want_p16) for o in out_pw), races=races_pw
        )
        out_pn, races_pn = run_on(mesh16, N, kernel16_pairs_nowave, xp, w_q, w_s)
        result[f"tp16_pairs_nowave_{m}"] = dict(
            equal=all(same(o, want_p16) for o in out_pn), races=races_pn
        )

        x_lat_p8 = rng.standard_normal((n8, m, heads8 * LATENT)).astype(jnp.bfloat16)
        v_p8 = (
            (
                np.einsum(
                    "nmhc,nhcv->nmhv",
                    np.asarray(x_lat_p8, np.float32).reshape(n8, m, heads8, LATENT),
                    np.asarray(w_uv_fp8, np.float32),
                )
                * np.asarray(w_uv_s_3d, np.float32).transpose(0, 2, 1, 3)
            )
            .reshape(n8, m, k8)
            .astype(jnp.bfloat16)
        )
        want_p8 = _all_reduce_pairs(
            [_partial(v_p8[r], w_q8[r], w_s8[r]) for r in range(n8)]
        )
        out_p8, races_p8 = run_on(
            mesh8, n8, uv_pairs8, x_lat_p8, w_uv_fp8, w_uv_s_3d, w_q8, w_s8
        )
        result[f"tp8_pairs_uv_{m}"] = dict(
            equal=all(same(o, want_p8) for o in out_p8), races=races_p8
        )

    def uv_agpairs8(r, x_lat, w_uv_r, w_uv_sr, w, s):
        return k.fp8_uv_matmul_all_reduce(
            x_lat,
            w_uv_r,
            w,
            s,
            r,
            num_cores=n8,
            axis=AXIS,
            out_dtype=jnp.bfloat16,
            w_uv_scale=w_uv_sr,
            waves=True,
            pair_rows=0,
            ag_pair_rows=16,
            max_m=k.LIMIT_M,
        )

    def uv_pairs8_wire(wire_mode):
        def _fn(r, x_lat, w_uv_r, w_uv_sr, w, s):
            return k.fp8_uv_matmul_all_reduce(
                x_lat,
                w_uv_r,
                w,
                s,
                r,
                num_cores=n8,
                axis=AXIS,
                out_dtype=jnp.bfloat16,
                w_uv_scale=w_uv_sr,
                waves=True,
                pair_rows=16,
                wire=wire_mode,
                max_m=k.LIMIT_M,
            )

        return _fn

    for m in (32, 80, 96):
        x_lat_k2 = rng.standard_normal((n8, m, heads8 * LATENT)).astype(jnp.bfloat16)
        v_k2 = (
            (
                np.einsum(
                    "nmhc,nhcv->nmhv",
                    np.asarray(x_lat_k2, np.float32).reshape(n8, m, heads8, LATENT),
                    np.asarray(w_uv_fp8, np.float32),
                )
                * np.asarray(w_uv_s_3d, np.float32).transpose(0, 2, 1, 3)
            )
            .reshape(n8, m, k8)
            .astype(jnp.bfloat16)
        )
        parts_k2 = [_partial(v_k2[r], w_q8[r], w_s8[r]) for r in range(n8)]
        want_f32_ar = _all_reduce(parts_k2)
        want_bf16_pairs = _all_reduce_pairs(parts_k2)
        f32_ar_np = np.asarray(want_f32_ar, np.float32)
        f32_norm = max(float(np.linalg.norm(f32_ar_np)), 1e-8)
        bf16_pairs_rel_l2 = float(
            np.linalg.norm(np.asarray(want_bf16_pairs, np.float32) - f32_ar_np)
            / f32_norm
        )

        out_agp, races_agp = run_on(
            mesh8, n8, uv_agpairs8, x_lat_k2, w_uv_fp8, w_uv_s_3d, w_q8, w_s8
        )
        result[f"tp8_agpairs_uv_{m}"] = dict(
            equal_f32_ar=all(same(o, want_f32_ar) for o in out_agp),
            races=races_agp,
        )

        def check_wire_metrics(
            out_w, want_w, q_max_val, f32_ar_np=f32_ar_np, f32_norm=f32_norm
        ):
            got0 = out_w[0].astype(np.float32)
            want_f = np.asarray(want_w, np.float32)
            exact_frac = float(
                np.mean(out_w[0].view(np.uint16) == np.asarray(want_w).view(np.uint16))
            )
            # 1 bf16 ULP (~2^-7 * |want|) + 4 * column_step from 1-f32-ULP
            # reciprocal ties
            col_max = np.max(np.abs(f32_ar_np), axis=0, keepdims=True) + 1e-4
            tol = np.maximum(np.abs(want_f) * (2.0**-6), col_max * (4.0 / q_max_val))
            within_tol = bool(np.all(np.abs(got0 - want_f) <= tol))
            rel_l2_val = float(np.linalg.norm(got0 - f32_ar_np) / f32_norm)
            return dict(
                all_cores_equal=all(same(o, out_w[0]) for o in out_w),
                oracle_exact_frac=exact_frac,
                oracle_within_tie_tol=within_tol,
                f32_rel_l2=rel_l2_val,
            )

        want_q16 = _all_reduce_pairs_quantized(parts_k2, "int16")
        out_q16, races_q16 = run_on(
            mesh8,
            n8,
            uv_pairs8_wire("int16"),
            x_lat_k2,
            w_uv_fp8,
            w_uv_s_3d,
            w_q8,
            w_s8,
        )
        result[f"tp8_pairs_int16_uv_{m}"] = dict(
            **check_wire_metrics(out_q16, want_q16, 32767.0),
            bf16_pairs_rel_l2=bf16_pairs_rel_l2,
            races=races_q16,
        )

        want_q8 = _all_reduce_pairs_quantized(parts_k2, "int8")
        out_q8, races_q8 = run_on(
            mesh8,
            n8,
            uv_pairs8_wire("int8"),
            x_lat_k2,
            w_uv_fp8,
            w_uv_s_3d,
            w_q8,
            w_s8,
        )
        result[f"tp8_pairs_int8_uv_{m}"] = dict(
            **check_wire_metrics(out_q8, want_q8, 127.0),
            races=races_q8,
        )

    def uv_fast_pairs8(wire_mode):
        def _fn(r, x_lat, w_uv_r, w_uv_sr, w, s):
            return k.fp8_uv_matmul_all_reduce(
                x_lat,
                w_uv_r,
                w,
                s,
                r,
                num_cores=n8,
                axis=AXIS,
                out_dtype=jnp.bfloat16,
                w_uv_scale=w_uv_sr,
                waves=True,
                pair_rows=16,
                wire=wire_mode,
                fast_pairs=True,
                max_m=k.LIMIT_M,
            )

        return _fn

    for m in (32, 48, 64, 80):
        x_lat_fp = rng.standard_normal((n8, m, heads8 * LATENT)).astype(jnp.bfloat16)
        v_fp = (
            (
                np.einsum(
                    "nmhc,nhcv->nmhv",
                    np.asarray(x_lat_fp, np.float32).reshape(n8, m, heads8, LATENT),
                    np.asarray(w_uv_fp8, np.float32),
                )
                * np.asarray(w_uv_s_3d, np.float32).transpose(0, 2, 1, 3)
            )
            .reshape(n8, m, k8)
            .astype(jnp.bfloat16)
        )
        parts_fp = [_partial(v_fp[r], w_q8[r], w_s8[r]) for r in range(n8)]
        want_f32_fp = np.asarray(_all_reduce(parts_fp), np.float32)
        norm_fp = max(float(np.linalg.norm(want_f32_fp)), 1e-8)

        def check_fp_wire(
            out_w, want_w, q_max_val, want_f32_fp=want_f32_fp, norm_fp=norm_fp
        ):
            got0 = out_w[0].astype(np.float32)
            want_f = np.asarray(want_w, np.float32)
            exact_frac = float(
                np.mean(out_w[0].view(np.uint16) == np.asarray(want_w).view(np.uint16))
            )
            col_max = np.max(np.abs(want_f32_fp), axis=0, keepdims=True) + 1e-4
            tol = np.maximum(np.abs(want_f) * (2.0**-6), col_max * (4.0 / q_max_val))
            within_tol = bool(np.all(np.abs(got0 - want_f) <= tol))
            rel_l2_val = float(np.linalg.norm(got0 - want_f32_fp) / norm_fp)
            return dict(
                all_cores_equal=all(same(o, out_w[0]) for o in out_w),
                oracle_exact_frac=exact_frac,
                oracle_within_tie_tol=within_tol,
                f32_rel_l2=rel_l2_val,
            )

        want_fp_bf = _all_reduce_fast_pairs(parts_fp, "bf16")
        out_fp_bf, races_fp_bf = run_on(
            mesh8,
            n8,
            uv_fast_pairs8("bf16"),
            x_lat_fp,
            w_uv_fp8,
            w_uv_s_3d,
            w_q8,
            w_s8,
        )
        result[f"tp8_fp_bf16_uv_{m}"] = dict(
            equal=all(same(o, want_fp_bf) for o in out_fp_bf), races=races_fp_bf
        )

        want_fp_q16 = _all_reduce_fast_pairs(parts_fp, "int16")
        out_fp_q16, races_fp_q16 = run_on(
            mesh8,
            n8,
            uv_fast_pairs8("int16"),
            x_lat_fp,
            w_uv_fp8,
            w_uv_s_3d,
            w_q8,
            w_s8,
        )
        result[f"tp8_fp_int16_uv_{m}"] = dict(
            **check_fp_wire(out_fp_q16, want_fp_q16, 32767.0),
            races=races_fp_q16,
        )

        want_fp_q8 = _all_reduce_fast_pairs(parts_fp, "int8")
        out_fp_q8, races_fp_q8 = run_on(
            mesh8,
            n8,
            uv_fast_pairs8("int8"),
            x_lat_fp,
            w_uv_fp8,
            w_uv_s_3d,
            w_q8,
            w_s8,
        )
        result[f"tp8_fp_int8_uv_{m}"] = dict(
            **check_fp_wire(out_fp_q8, want_fp_q8, 127.0),
            races=races_fp_q8,
        )

    def kernel16_fast_pairs(waves_flag, wire_mode):
        def _fn(r, x, w, s):
            return k.fp8_matmul_all_reduce(
                x,
                w,
                s,
                r,
                num_cores=N,
                axis=AXIS,
                waves=waves_flag,
                pair_rows=32,
                wire=wire_mode,
                fast_pairs=True,
                max_m=k.LIMIT_M,
            )

        return _fn

    xp16 = rng.standard_normal((N, 64, K)).astype(jnp.bfloat16)
    parts16_fp = [_partial(xp16[r], w_q[r], w_s[r]) for r in range(N)]
    want16_fp_bf = _all_reduce_fast_pairs(parts16_fp, "bf16")
    out16_fp_w, races16_fp_w = run_on(
        mesh16, N, kernel16_fast_pairs(True, "bf16"), xp16, w_q, w_s
    )
    result["tp16_fp_bf16_w_64"] = dict(
        equal=all(same(o, want16_fp_bf) for o in out16_fp_w), races=races16_fp_w
    )
    out16_fp_nw, races16_fp_nw = run_on(
        mesh16, N, kernel16_fast_pairs(False, "bf16"), xp16, w_q, w_s
    )
    result["tp16_fp_bf16_nowave_64"] = dict(
        equal=all(same(o, want16_fp_bf) for o in out16_fp_nw), races=races16_fp_nw
    )
    want16_fp_q16 = _all_reduce_fast_pairs(parts16_fp, "int16")
    want16_f32 = np.asarray(_all_reduce(parts16_fp), np.float32)
    norm16_f32 = max(float(np.linalg.norm(want16_f32)), 1e-8)
    out16_fp_q16, races16_fp_q16 = run_on(
        mesh16, N, kernel16_fast_pairs(True, "int16"), xp16, w_q, w_s
    )
    got16_0 = out16_fp_q16[0].astype(np.float32)
    want16_f = np.asarray(want16_fp_q16, np.float32)
    col_max16 = np.max(np.abs(want16_f32), axis=0, keepdims=True) + 1e-4
    tol16 = np.maximum(np.abs(want16_f) * (2.0**-6), col_max16 * (4.0 / 32767.0))
    result["tp16_fp_int16_w_64"] = dict(
        all_cores_equal=all(same(o, out16_fp_q16[0]) for o in out16_fp_q16),
        oracle_exact_frac=float(
            np.mean(
                out16_fp_q16[0].view(np.uint16)
                == np.asarray(want16_fp_q16).view(np.uint16)
            )
        ),
        oracle_within_tie_tol=bool(np.all(np.abs(got16_0 - want16_f) <= tol16)),
        f32_rel_l2=float(np.linalg.norm(got16_0 - want16_f32) / norm16_f32),
        races=races16_fp_q16,
    )

    # Dense down_proj (1536, 6144) on 8 ranks.
    k_down = 1536
    w_qd = rng.integers(-2, 3, (n8, k_down, N_OUT)).astype(F8)
    w_sd = rng.uniform(2.0**-8, 2.0**-6, (n8, N_OUT)).astype(np.float32)
    xd = _exact_activations(rng, n8, 16, k_down)
    out_d, races_d = run_on(mesh8, n8, kernel8, xd, w_qd, w_sd)
    want_d = _all_reduce([_partial(xd[r], w_qd[r], w_sd[r]) for r in range(n8)])
    result["tp8_down_16"] = dict(
        equal=all(same(o, want_d) for o in out_d), races=races_d
    )

    # TPU7x export verification for scaled FP8 W_UV + TP8 o_proj through m=128.
    jax.clear_caches()
    k._build.cache_clear()
    kind = devices[0].device_kind
    tpu_info.registry[kind] = lambda: tpu_info.get_tpu_info_for_chip(
        tpu_info.ChipVersion.TPU_7X, 1
    )
    tpu_info.get_tpu_info.cache_clear()
    sh8 = NamedSharding(mesh8, P(AXIS))
    S = jax.ShapeDtypeStruct
    for m_exp in (64, 96, 128):
        fn_exp = jax.jit(
            jax.shard_map(
                lambda xl, wuv, wuvs, w, s, r, _m=m_exp: k.fp8_uv_matmul_all_reduce(
                    xl,
                    wuv,
                    w,
                    s,
                    r,
                    num_cores=n8,
                    axis=AXIS,
                    out_dtype=jnp.bfloat16,
                    w_uv_scale=wuvs,
                    waves=True,
                    max_m=k.EXTENDED_LIMIT_M,
                    limit_m=k.EXTENDED_LIMIT_M,
                ),
                mesh=mesh8,
                in_specs=(P(AXIS),) * 6,
                out_specs=P(AXIS),
                check_vma=False,
            )
        )
        exported = jax.export.export(fn_exp, platforms=["tpu"])(
            S((n8 * m_exp, heads8 * LATENT), jnp.bfloat16, sharding=sh8),
            S((n8 * heads8, LATENT, v8), F8, sharding=sh8),
            S((n8 * heads8, 1, v8), jnp.bfloat16, sharding=sh8),
            S((n8 * k8, N_OUT), F8, sharding=sh8),
            S((n8 * N_OUT,), jnp.float32, sharding=sh8),
            S((n8,), jnp.int32, sharding=sh8),
        )
        assert "custom_call" in exported.mlir_module()
    result["tpu7x_export_ok"] = True

    k2_export_ok = True
    for m_exp in (80, 96):
        for p_rows, ag_rows, w_mode, expect_tag in (
            (0, 64, "bf16", "agpairs"),
            (64, 64, "int16", "pairs_int16"),
            (64, 64, "int8", "pairs_int8"),
        ):
            fn_k2 = jax.jit(
                jax.shard_map(
                    lambda xl, wuv, wuvs, w, s, r, _p=p_rows, _ag=ag_rows, _w=w_mode: (
                        k.fp8_uv_matmul_all_reduce(
                            xl,
                            wuv,
                            w,
                            s,
                            r,
                            num_cores=n8,
                            axis=AXIS,
                            out_dtype=jnp.bfloat16,
                            w_uv_scale=wuvs,
                            waves=True,
                            pair_rows=_p,
                            ag_pair_rows=_ag,
                            wire=_w,
                            max_m=k.EXTENDED_LIMIT_M,
                            limit_m=k.EXTENDED_LIMIT_M,
                        )
                    ),
                    mesh=mesh8,
                    in_specs=(P(AXIS),) * 6,
                    out_specs=P(AXIS),
                    check_vma=False,
                )
            )
            exp_k2 = jax.export.export(fn_k2, platforms=["tpu"])(
                S((n8 * m_exp, heads8 * LATENT), jnp.bfloat16, sharding=sh8),
                S((n8 * heads8, LATENT, v8), F8, sharding=sh8),
                S((n8 * heads8, 1, v8), jnp.bfloat16, sharding=sh8),
                S((n8 * k8, N_OUT), F8, sharding=sh8),
                S((n8 * N_OUT,), jnp.float32, sharding=sh8),
                S((n8,), jnp.int32, sharding=sh8),
            )
            mlir_k2 = exp_k2.mlir_module()
            k2_export_ok = k2_export_ok and (
                f"fp8_uvs_oproj_all_reduce_{expect_tag}_w_m{m_exp}_k2048_n6144"
                in mlir_k2
            )
    result["tpu7x_export_k2_modes_ok"] = k2_export_ok

    fast_pairs_export_ok = True
    for m_exp in (48, 64, 80, 96):
        for w_mode, expect_tag in (
            ("bf16", "pairs_fp"),
            ("int16", "pairs_int16_fp"),
            ("int8", "pairs_int8_fp"),
        ):
            fn_fp = jax.jit(
                jax.shard_map(
                    lambda xl, wuv, wuvs, w, s, r, _w=w_mode: (
                        k.fp8_uv_matmul_all_reduce(
                            xl,
                            wuv,
                            w,
                            s,
                            r,
                            num_cores=n8,
                            axis=AXIS,
                            out_dtype=jnp.bfloat16,
                            w_uv_scale=wuvs,
                            waves=True,
                            pair_rows=16,
                            wire=_w,
                            fast_pairs=True,
                            max_m=k.EXTENDED_LIMIT_M,
                            limit_m=k.EXTENDED_LIMIT_M,
                        )
                    ),
                    mesh=mesh8,
                    in_specs=(P(AXIS),) * 6,
                    out_specs=P(AXIS),
                    check_vma=False,
                )
            )
            exp_fp = jax.export.export(fn_fp, platforms=["tpu"])(
                S((n8 * m_exp, heads8 * LATENT), jnp.bfloat16, sharding=sh8),
                S((n8 * heads8, LATENT, v8), F8, sharding=sh8),
                S((n8 * heads8, 1, v8), jnp.bfloat16, sharding=sh8),
                S((n8 * k8, N_OUT), F8, sharding=sh8),
                S((n8 * N_OUT,), jnp.float32, sharding=sh8),
                S((n8,), jnp.int32, sharding=sh8),
            )
            mlir_fp = exp_fp.mlir_module()
            fast_pairs_export_ok = fast_pairs_export_ok and (
                f"fp8_uvs_oproj_all_reduce_{expect_tag}_w_m{m_exp}_k2048_n6144"
                in mlir_fp
            )

    sh16 = NamedSharding(mesh16, P(AXIS))
    for w_mode, expect_tag in (("bf16", "pairs_fp"), ("int16", "pairs_int16_fp")):
        fn_tp16_fp = jax.jit(
            jax.shard_map(
                lambda x, w, s, r, _w=w_mode: k.fp8_matmul_all_reduce(
                    x,
                    w,
                    s,
                    r,
                    num_cores=N,
                    axis=AXIS,
                    waves=True,
                    pair_rows=64,
                    wire=_w,
                    fast_pairs=True,
                    max_m=256,
                    limit_m=k.EXTENDED_LIMIT_M,
                ),
                mesh=mesh16,
                in_specs=(P(AXIS),) * 4,
                out_specs=P(AXIS),
                check_vma=False,
            )
        )
        exp_tp16_fp = jax.export.export(fn_tp16_fp, platforms=["tpu"])(
            S((N * 192, K), jnp.bfloat16, sharding=sh16),
            S((N * K, N_OUT), F8, sharding=sh16),
            S((N * N_OUT,), jnp.float32, sharding=sh16),
            S((N,), jnp.int32, sharding=sh16),
        )
        mlir_tp16_fp = exp_tp16_fp.mlir_module()
        fast_pairs_export_ok = fast_pairs_export_ok and (
            "@tpu_custom_call" in mlir_tp16_fp
            and f"fp8_oproj_all_reduce_{expect_tag}_w_m192_k1024_n6144" in mlir_tp16_fp
        )
    result["tpu7x_export_fast_pairs_ok"] = fast_pairs_export_ok

    m224_seen = False
    for m_exp in (192, 224, 256):
        fn_tp16 = jax.jit(
            jax.shard_map(
                lambda x, w, s, r, _m=m_exp: k.fp8_matmul_all_reduce(
                    x,
                    w,
                    s,
                    r,
                    num_cores=N,
                    axis=AXIS,
                    waves=True,
                    max_m=256,
                    limit_m=k.EXTENDED_LIMIT_M,
                ),
                mesh=mesh16,
                in_specs=(P(AXIS),) * 4,
                out_specs=P(AXIS),
                check_vma=False,
            )
        )
        exported_tp16 = jax.export.export(fn_tp16, platforms=["tpu"])(
            S((N * m_exp, K), jnp.bfloat16, sharding=sh16),
            S((N * K, N_OUT), F8, sharding=sh16),
            S((N * N_OUT,), jnp.float32, sharding=sh16),
            S((N,), jnp.int32, sharding=sh16),
        )
        mlir = exported_tp16.mlir_module()
        assert (
            "@tpu_custom_call" in mlir
            and f"fp8_oproj_all_reduce_w_m{m_exp}_k1024_n6144" in mlir
        )
        if m_exp == 224:
            m224_seen = True
    result["tpu7x_export_tp16_m256_ok"] = m224_seen

    pairs_seen = True
    for m_exp in (192, 224):
        fn_tp16_pairs = jax.jit(
            jax.shard_map(
                lambda x, w, s, r, _m=m_exp: k.fp8_matmul_all_reduce(
                    x,
                    w,
                    s,
                    r,
                    num_cores=N,
                    axis=AXIS,
                    waves=True,
                    pair_rows=64,
                    max_m=256,
                    limit_m=k.EXTENDED_LIMIT_M,
                ),
                mesh=mesh16,
                in_specs=(P(AXIS),) * 4,
                out_specs=P(AXIS),
                check_vma=False,
            )
        )
        exported_pairs = jax.export.export(fn_tp16_pairs, platforms=["tpu"])(
            S((N * m_exp, K), jnp.bfloat16, sharding=sh16),
            S((N * K, N_OUT), F8, sharding=sh16),
            S((N * N_OUT,), jnp.float32, sharding=sh16),
            S((N,), jnp.int32, sharding=sh16),
        )
        mlir_p = exported_pairs.mlir_module()
        pairs_seen = pairs_seen and (
            "@tpu_custom_call" in mlir_p
            and f"fp8_oproj_all_reduce_pairs_w_m{m_exp}_k1024_n6144" in mlir_p
        )
    result["tpu7x_export_pairs_ok"] = pairs_seen
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__" and sys.argv[1:] == ["worker"]:
    _worker()
