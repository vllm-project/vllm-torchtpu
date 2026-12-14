# SPDX-License-Identifier: Apache-2.0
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


def _all_reduce_oneshot_pairs(partials):
    """Exact numpy oracle for the one-shot chip-pair form: each chip's two partials
    summed in float32 and rounded to bf16, then the chip sums summed in float32 in
    ascending chip order and rounded once."""
    chips = len(partials) // 2
    acc = np.zeros(partials[0].shape, np.float32)
    for c in range(chips):
        pair = partials[2 * c].astype(np.float32)
        pair = pair + partials[2 * c + 1].astype(np.float32)
        acc = acc + pair.astype(jnp.bfloat16).astype(np.float32)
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
def test_tp8_oproj_is_bit_for_bit_and_race_free(on_16_devices, m):
    """8-rank TP8 o_proj (2048, 6144) with waves=True and dense down_proj
    (1536, 6144) match the numpy oracle bit-for-bit with zero races."""
    got = on_16_devices[f"tp8_oracle_{m}"]
    assert got["equal"] and not got["races"], got
    if m == 16:
        got_down = on_16_devices["tp8_down_16"]
        assert got_down["equal"] and not got_down["races"], got_down
    assert on_16_devices["tpu7x_export_ok"]


def _all_reduce_fast_pairs(partials):
    """Exact numpy oracle for `fast_pairs=True`: for chunk c_id = p*chips + k
    owned by chip k, the chip-pair sums are rounded to bf16, and remote chips
    s=0..chips-2 arrive from chip (k-1-s)%chips and accumulate in slot order."""
    n = len(partials)
    chips = n // 2
    own = partials[0].shape[1] // n
    pair_f32 = [
        partials[2 * c].astype(np.float32) + partials[2 * c + 1].astype(np.float32)
        for c in range(chips)
    ]
    remote_chips = [pf.astype(jnp.bfloat16).astype(np.float32) for pf in pair_f32]

    out_chunks = []
    for c_id in range(n):
        k_owner = c_id % chips
        sl = slice(c_id * own, (c_id + 1) * own)
        acc = remote_chips[k_owner][:, sl].copy()
        for s_idx in range(chips - 1):
            src_chip = (k_owner - 1 - s_idx) % chips
            acc = acc + remote_chips[src_chip][:, sl]
        out_chunks.append(acc.astype(jnp.bfloat16))
    return np.concatenate(out_chunks, axis=1)


def test_fast_pairs_env_choice(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_FUSED_OPROJ_AR_FAST_PAIRS", raising=False)
    assert envs.TPU_FUSED_OPROJ_AR_FAST_PAIRS is False
    monkeypatch.setenv("TPU_FUSED_OPROJ_AR_FAST_PAIRS", "1")
    assert envs.TPU_FUSED_OPROJ_AR_FAST_PAIRS is True


def test_tpu7x_export_tp16_up_to_m256(on_16_devices):
    """TPU7x export verification for TP16 o_proj (1024, 6144) through m=256."""
    assert on_16_devices["tpu7x_export_tp16_m256_ok"]
    assert on_16_devices["tpu7x_export_fast_pairs_ok"]


@pytest.mark.parametrize("m", (32, 48, 64, 80))
def test_fast_pairs_tp8_is_accurate_and_race_free(on_16_devices, m):
    """`fast_pairs=True` on TP8 (`waves=True`) matches its oracle with zero races,
    and the UV form equals the plain kernel on the bf16 per-head bmm."""
    for key in (f"tp8_fp_bf16_{m}", f"tp8_fp_bf16_uv_{m}"):
        got = on_16_devices[key]
        assert got["equal"] and not got["races"], (key, got)


def test_fast_pairs_tp16_plain_is_accurate_and_race_free(on_16_devices):
    """`fast_pairs=True` on TP16 plain o_proj (waves=True and waves=False)
    matches its oracle with zero races."""
    for key in ("tp16_fp_bf16_w_64", "tp16_fp_bf16_nowave_64"):
        got = on_16_devices[key]
        assert got["equal"] and not got["races"], (key, got)


@pytest.mark.parametrize("m", (1, 4, 16))
def test_oneshot_pairs_tp8_is_accurate_and_race_free(on_16_devices, m):
    """The one-shot chip-pair form on TP8 (`oneshot_pairs_max_m`) matches its oracle
    on every rank with zero races, and the UV form equals the plain kernel on the
    bf16 per-head bmm, with W_UV and W_o streamed or as VMEM operands
    (`vmem_weights`): a chip sum sent to the wrong slot or rank, a chunk of the
    other half missed, or a read before its DMA lands changes bits or races."""
    for key in (f"tp8_os_{m}", f"tp8_os_uv_{m}", f"tp8_os_uv_vw_{m}"):
        got = on_16_devices[key]
        assert got["equal"] and not got["races"], (key, got)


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

    # TP8 (8 ranks): o_proj (2048, 6144) with waves=True, and dense down_proj
    # (1536, 6144).
    n8 = 8
    k8 = 2048
    heads8 = 8
    v8 = k8 // heads8  # 256
    w_q8 = rng.integers(-2, 3, (n8, k8, N_OUT)).astype(F8)
    w_s8 = rng.uniform(2.0**-8, 2.0**-6, (n8, N_OUT)).astype(np.float32)
    w_uv8 = rng.integers(-3, 4, (n8, heads8, LATENT, v8)) * 2.0**-6
    w_uv8 = w_uv8.astype(jnp.bfloat16)

    def kernel8(r, x, w, s):
        return k.fp8_matmul_all_reduce(
            x, w, s, r, num_cores=n8, axis=AXIS, waves=True, max_m=k.LIMIT_M
        )

    for m in (16, 64, 96):
        x8 = _exact_activations(rng, n8, m, k8)
        out8, races8 = run_on(mesh8, n8, kernel8, x8, w_q8, w_s8)
        want8 = _all_reduce([_partial(x8[r], w_q8[r], w_s8[r]) for r in range(n8)])
        result[f"tp8_oracle_{m}"] = dict(
            equal=all(same(o, want8) for o in out8), races=races8
        )

    # Chip-paired fast exchange (`fast_pairs`) on 8 ranks (with non-exact float
    # activations so chip-pair rounding order is exercised).
    def kernel8_fast_pairs(r, x, w, s):
        return k.fp8_matmul_all_reduce(
            x,
            w,
            s,
            r,
            num_cores=n8,
            axis=AXIS,
            waves=True,
            pair_rows=16,
            fast_pairs=True,
            max_m=k.LIMIT_M,
        )

    def uv_and_plain_fast_pairs8(r, x_lat, w_uv_r, w, s, v):
        fused = k.fp8_uv_matmul_all_reduce(
            x_lat,
            w_uv_r,
            w,
            s,
            r,
            num_cores=n8,
            axis=AXIS,
            out_dtype=jnp.bfloat16,
            waves=True,
            pair_rows=16,
            fast_pairs=True,
            max_m=k.LIMIT_M,
        )
        return fused, kernel8_fast_pairs(r, v, w, s)

    for m in (32, 48, 64, 80):
        x_fp = rng.standard_normal((n8, m, k8)).astype(jnp.bfloat16)
        want_fp = _all_reduce_fast_pairs(
            [_partial(x_fp[r], w_q8[r], w_s8[r]) for r in range(n8)]
        )
        out_fp, races_fp = run_on(mesh8, n8, kernel8_fast_pairs, x_fp, w_q8, w_s8)
        result[f"tp8_fp_bf16_{m}"] = dict(
            equal=all(same(o, want_fp) for o in out_fp), races=races_fp
        )

        x_lat8 = rng.integers(-3, 4, (n8, m, heads8 * LATENT)).astype(jnp.bfloat16)
        v8_ref = np.einsum(
            "nmhc,nhcv->nmhv",
            np.asarray(x_lat8, np.float32).reshape(n8, m, heads8, LATENT),
            np.asarray(w_uv8, np.float32),
        )
        v8_ref = v8_ref.reshape(n8, m, k8).astype(jnp.bfloat16)
        (fused8, plain8), races_uv8 = run_on(
            mesh8, n8, uv_and_plain_fast_pairs8, x_lat8, w_uv8, w_q8, w_s8, v8_ref
        )
        result[f"tp8_fp_bf16_uv_{m}"] = dict(
            equal=same(fused8, plain8), races=races_uv8
        )

    def kernel8_oneshot(r, x, w, s):
        return k.fp8_matmul_all_reduce(
            x,
            w,
            s,
            r,
            num_cores=n8,
            axis=AXIS,
            waves=True,
            pair_rows=32,
            fast_pairs=True,
            oneshot_pairs_max_m=16,
            max_m=k.LIMIT_M,
        )

    def uv_and_plain_oneshot8(r, x_lat, w_uv_r, w, s, v):
        fused = k.fp8_uv_matmul_all_reduce(
            x_lat,
            w_uv_r,
            w,
            s,
            r,
            num_cores=n8,
            axis=AXIS,
            out_dtype=jnp.bfloat16,
            waves=True,
            pair_rows=32,
            fast_pairs=True,
            oneshot_pairs_max_m=16,
            max_m=k.LIMIT_M,
        )
        return fused, kernel8_oneshot(r, v, w, s)

    def uv_vmem_and_plain_oneshot8(r, x_lat, w_uv_r, w, s, v):
        fused = k.fp8_uv_matmul_all_reduce(
            x_lat,
            w_uv_r,
            w,
            s,
            r,
            num_cores=n8,
            axis=AXIS,
            out_dtype=jnp.bfloat16,
            waves=True,
            pair_rows=32,
            fast_pairs=True,
            oneshot_pairs_max_m=16,
            max_m=k.LIMIT_M,
            vmem_weights=True,
        )
        return fused, kernel8_oneshot(r, v, w, s)

    for m in (1, 4, 16):
        x_os = rng.standard_normal((n8, m, k8)).astype(jnp.bfloat16)
        want_os = _all_reduce_oneshot_pairs(
            [_partial(x_os[r], w_q8[r], w_s8[r]) for r in range(n8)]
        )
        out_os, races_os = run_on(mesh8, n8, kernel8_oneshot, x_os, w_q8, w_s8)
        result[f"tp8_os_{m}"] = dict(
            equal=all(same(o, want_os) for o in out_os), races=races_os
        )
        x_lat_os = rng.integers(-3, 4, (n8, m, heads8 * LATENT)).astype(jnp.bfloat16)
        v_os = np.einsum(
            "nmhc,nhcv->nmhv",
            np.asarray(x_lat_os, np.float32).reshape(n8, m, heads8, LATENT),
            np.asarray(w_uv8, np.float32),
        )
        v_os = v_os.reshape(n8, m, k8).astype(jnp.bfloat16)
        (fused_os, plain_os), races_uv_os = run_on(
            mesh8, n8, uv_and_plain_oneshot8, x_lat_os, w_uv8, w_q8, w_s8, v_os
        )
        result[f"tp8_os_uv_{m}"] = dict(
            equal=same(fused_os, plain_os), races=races_uv_os
        )
        (fused_vw, plain_vw), races_vw = run_on(
            mesh8, n8, uv_vmem_and_plain_oneshot8, x_lat_os, w_uv8, w_q8, w_s8, v_os
        )
        result[f"tp8_os_uv_vw_{m}"] = dict(
            equal=same(fused_vw, plain_vw), races=races_vw
        )

    def kernel16_fast_pairs(waves_flag):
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
                fast_pairs=True,
                max_m=k.LIMIT_M,
            )

        return _fn

    xp16 = rng.standard_normal((N, 64, K)).astype(jnp.bfloat16)
    parts16_fp = [_partial(xp16[r], w_q[r], w_s[r]) for r in range(N)]
    want16_fp_bf = _all_reduce_fast_pairs(parts16_fp)
    out16_fp_w, races16_fp_w = run_on(
        mesh16, N, kernel16_fast_pairs(True), xp16, w_q, w_s
    )
    result["tp16_fp_bf16_w_64"] = dict(
        equal=all(same(o, want16_fp_bf) for o in out16_fp_w), races=races16_fp_w
    )
    out16_fp_nw, races16_fp_nw = run_on(
        mesh16, N, kernel16_fast_pairs(False), xp16, w_q, w_s
    )
    result["tp16_fp_bf16_nowave_64"] = dict(
        equal=all(same(o, want16_fp_bf) for o in out16_fp_nw), races=races16_fp_nw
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

    # TPU7x export verification for the bf16 W_UV + TP8 o_proj through m=128.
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
                lambda xl, wuv, w, s, r, _m=m_exp: k.fp8_uv_matmul_all_reduce(
                    xl,
                    wuv,
                    w,
                    s,
                    r,
                    num_cores=n8,
                    axis=AXIS,
                    out_dtype=jnp.bfloat16,
                    waves=True,
                    max_m=k.EXTENDED_LIMIT_M,
                    limit_m=k.EXTENDED_LIMIT_M,
                ),
                mesh=mesh8,
                in_specs=(P(AXIS),) * 5,
                out_specs=P(AXIS),
                check_vma=False,
            )
        )
        exported = jax.export.export(fn_exp, platforms=["tpu"])(
            S((n8 * m_exp, heads8 * LATENT), jnp.bfloat16, sharding=sh8),
            S((n8 * heads8, LATENT, v8), jnp.bfloat16, sharding=sh8),
            S((n8 * k8, N_OUT), F8, sharding=sh8),
            S((n8 * N_OUT,), jnp.float32, sharding=sh8),
            S((n8,), jnp.int32, sharding=sh8),
        )
        assert "custom_call" in exported.mlir_module()
    result["tpu7x_export_ok"] = True

    fast_pairs_export_ok = True
    for m_exp in (48, 64, 80, 96):
        fn_fp = jax.jit(
            jax.shard_map(
                lambda xl, wuv, w, s, r: k.fp8_uv_matmul_all_reduce(
                    xl,
                    wuv,
                    w,
                    s,
                    r,
                    num_cores=n8,
                    axis=AXIS,
                    out_dtype=jnp.bfloat16,
                    waves=True,
                    pair_rows=16,
                    fast_pairs=True,
                    max_m=k.EXTENDED_LIMIT_M,
                    limit_m=k.EXTENDED_LIMIT_M,
                ),
                mesh=mesh8,
                in_specs=(P(AXIS),) * 5,
                out_specs=P(AXIS),
                check_vma=False,
            )
        )
        exp_fp = jax.export.export(fn_fp, platforms=["tpu"])(
            S((n8 * m_exp, heads8 * LATENT), jnp.bfloat16, sharding=sh8),
            S((n8 * heads8, LATENT, v8), jnp.bfloat16, sharding=sh8),
            S((n8 * k8, N_OUT), F8, sharding=sh8),
            S((n8 * N_OUT,), jnp.float32, sharding=sh8),
            S((n8,), jnp.int32, sharding=sh8),
        )
        mlir_fp = exp_fp.mlir_module()
        fast_pairs_export_ok = fast_pairs_export_ok and (
            f"fp8_uv_oproj_all_reduce_pairs_fp_w_m{m_exp}_k2048_n6144" in mlir_fp
        )

    sh16 = NamedSharding(mesh16, P(AXIS))
    fn_tp16_fp = jax.jit(
        jax.shard_map(
            lambda x, w, s, r: k.fp8_matmul_all_reduce(
                x,
                w,
                s,
                r,
                num_cores=N,
                axis=AXIS,
                waves=True,
                pair_rows=64,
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
        and "fp8_oproj_all_reduce_pairs_fp_w_m192_k1024_n6144" in mlir_tp16_fp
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
        assert "@tpu_custom_call" in mlir
        assert f"fp8_oproj_all_reduce_w_m{m_exp}_k1024_n6144" in mlir
        if m_exp == 224:
            m224_seen = True
    result["tpu7x_export_tp16_m256_ok"] = m224_seen
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__" and sys.argv[1:] == ["worker"]:
    _worker()
