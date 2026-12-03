# SPDX-License-Identifier: Apache-2.0
"""The fused row-parallel FP8 matmul + all-reduce: static geometry, TPU7x Mosaic
lowering (TP8 halves and TP16 fallback at M=48/64), and 16- and 8-device Pallas
TPU interpret-mode tests with race detection covering the default two-shot path,
W_UV mode, pure bf16 fast-pairs waves=True/False, and two-half overlap. The
interpreter does not model VMEM, so whether 64 rows fit the scoped limit is left
to a chip."""

import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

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
    split, tile, nbuf = fp8_skinny.TUNED[(1024, 6144)]
    assert split == "n" and k.TUNED[(1024, 6144)] == (tile, nbuf)


@pytest.mark.parametrize(
    "m,kk,n,cores,ok",
    [
        (4, 1024, 6144, 16, True),
        (16, 1024, 6144, 16, True),
        (16, 1024, 6144, 8, True),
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
        (128, 128, False),  # above the kernel's VMEM limit
    ],
)
def test_supports_raised_row_cap(m, max_m, ok):
    assert k.supports(m, 1024, 6144, 16, max_m) is ok


def test_owner_waves_cover_every_owner_once_after_its_last_column():
    waves = k.owner_waves(16, 6144, 2048)
    assert waves == [list(range(0, 5)), list(range(5, 10)), list(range(10, 16))]
    own = 6144 // 16
    for tile, owners in enumerate(waves):
        for j in owners:
            assert ((j + 1) * own - 1) // 2048 == tile


def test_resolve_fast_pairs_and_halves_fallback_warning(monkeypatch):
    warnings: list[tuple] = []
    monkeypatch.setattr(k.logger, "warning_once", lambda *a: warnings.append(a))
    # Below pair_rows cutoff or disabled -> (False, False), no warning.
    assert k._resolve_fast_pairs(16, N_OUT, 8, 32, True, True) == (False, False)
    assert k._resolve_fast_pairs(64, N_OUT, 8, 32, False, True) == (False, False)
    assert warnings == []
    # TP8 (own=768, 768 % 256 == 0): halves active, no warning.
    assert k._resolve_fast_pairs(64, N_OUT, 8, 32, True, True) == (True, True)
    assert warnings == []
    # TP16 (own=384, 384 % 256 != 0): halves disabled with warning_once.
    assert k._resolve_fast_pairs(64, N_OUT, 16, 32, True, True) == (True, False)
    assert len(warnings) == 1 and warnings[0][1] == 384


@pytest.mark.parametrize("m", [48, 64])
@pytest.mark.parametrize(
    "n_cores,halves",
    [(8, False), (8, True), (16, True)],
)
def test_deviceless_tpu7x_fast_pairs_export(m, n_cores, halves):
    """Verify TPU7x Mosaic lowering for reachable (1024, 6144) on TP8 (halves
    on/off) and TP16 (halves fallback) at M=48/64."""
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    dev = AbstractDevice(device_kind="TPU7x", num_cores=2, platform="tpu")
    mesh = AbstractMesh((n_cores,), (AXIS,), abstract_device=dev)
    sh = NamedSharding(mesh, P(AXIS))

    def fn(x, w, ws, rank):
        return jax.shard_map(
            lambda x_, w_, ws_, r_: k.fp8_matmul_all_reduce(
                x_,
                w_,
                ws_,
                r_,
                num_cores=n_cores,
                axis=AXIS,
                waves=True,
                max_m=k.LIMIT_M,
                pair_rows=32,
                fast_pairs=True,
                fast_pairs_halves=halves,
            ),
            mesh=mesh,
            in_specs=(P(AXIS),) * 4,
            out_specs=P(AXIS),
            check_vma=False,
        )(x, w, ws, rank)

    with jax.sharding.use_abstract_mesh(mesh):
        hlo = (
            jax.jit(fn)
            .lower(
                jax.ShapeDtypeStruct((n_cores * m, K), jnp.bfloat16, sharding=sh),
                jax.ShapeDtypeStruct((n_cores * K, N_OUT), F8, sharding=sh),
                jax.ShapeDtypeStruct((n_cores * N_OUT,), jnp.float32, sharding=sh),
                jax.ShapeDtypeStruct((n_cores,), jnp.int32, sharding=sh),
            )
            .as_text()
        )
    tag = (
        "_pairs_fp_h2"
        if (halves and (N_OUT // n_cores) % (2 * k.LANES) == 0)
        else "_pairs_fp"
    )
    assert f"{tag}_w_m" in hlo, f"missing {tag}_w_m in TPU7x HLO for n={n_cores} m={m}"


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


def _fast_pairs_oracle(partials):
    """Chip-paired bf16 fast_pairs sum matching the kernel's per-chip order."""
    n = len(partials)
    chips = n // 2
    own = partials[0].shape[1] // n
    p_arr = jnp.stack([jnp.asarray(p) for p in partials], axis=0)

    @jax.jit
    def compute(arr):
        chunks = []
        for p in range(2):
            for owner_chip in range(chips):
                c_id = p * chips + owner_chip
                cols = slice(c_id * own, (c_id + 1) * own)
                pair_own = arr[2 * owner_chip, :, cols].astype(jnp.float32) + arr[
                    2 * owner_chip + 1, :, cols
                ].astype(jnp.float32)
                acc = pair_own.astype(jnp.bfloat16).astype(jnp.float32)
                for c_idx in range(chips - 1):
                    sender = (owner_chip - (c_idx + 1)) % chips
                    pair_s = arr[2 * sender, :, cols].astype(jnp.float32) + arr[
                        2 * sender + 1, :, cols
                    ].astype(jnp.float32)
                    acc = acc + pair_s.astype(jnp.bfloat16).astype(jnp.float32)
                chunks.append(acc.astype(jnp.bfloat16))
        return jnp.concatenate(chunks, axis=1)

    return np.asarray(compute(p_arr))


def _exact_activations(rng, m, n_cores=N, k_dim=K):
    """x [n_cores, m, k_dim] bf16 whose quantization is exact: each row 2^e times
    integers, one +-448 (fp8 max) and the rest in [-16, 16], so x_q is exact."""
    v = rng.integers(-16, 17, (n_cores, m, k_dim)).astype(np.float32)
    v[:, np.arange(m), rng.integers(0, k_dim, m)] = 448.0 * rng.choice([-1, 1], m)
    return (v * 2.0 ** rng.integers(-6, 3, (n_cores, m, 1))).astype(jnp.bfloat16)


def _run_worker(mode: str, n_cores: int):
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={n_cores}"
        " --xla_allow_excess_precision=false",
    )
    proc = subprocess.run(
        [sys.executable, __file__, mode],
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
    return _run_worker("worker", N)


@pytest.fixture(scope="module")
def on_8_devices():
    return _run_worker("worker8", 8)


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


@pytest.mark.parametrize("m", (32, 64))
def test_fast_pairs_16_devices_waves(on_16_devices, m):
    """Pure bf16 fast-pairs on 16 devices matches the chip-pair oracle
    bit-for-bit at M=32/64 with waves=True and zero races."""
    got = on_16_devices[f"fp16_{m}_w1"]
    assert got["equal"] and not got["races"] and got["close"], got


def test_fast_pairs_16_devices_no_waves(on_16_devices):
    got = on_16_devices["fp16_32_w0"]
    assert got["equal"] and not got["races"] and got["close"], got


def test_fast_pairs_uv_16_devices(on_16_devices):
    got = on_16_devices["fp16_uv_32"]
    assert got["equal"] and not got["races"], got


def test_fast_pairs_halves_8_devices_bit_identical(on_8_devices):
    """On TP8 reachable (1024, 6144) (own=768, even lane groups), halves=True is
    race-free and bitwise identical to halves=False."""
    got = on_8_devices["fp8_halves_w1"]
    assert got["oracle_h1"] and got["halves_equal"] and not got["races"], got


def test_fast_pairs_halves_8_devices_no_waves(on_8_devices):
    """waves=False with halves=True flushes half-1 RS after the tile loop and is
    race-free and bitwise identical to halves=False."""
    got = on_8_devices["fp8_halves_w0"]
    assert got["oracle_h1"] and got["halves_equal"] and not got["races"], got


@pytest.mark.tpu_test
@pytest.mark.multichip
def test_fp8_oproj_fast_pairs_on_tpu():
    """Verify plain and UV fp8_oproj_all_reduce fast_pairs (halves=False/True)
    against the standard (fast_pairs=False) kernel on an 8-chip/8-device TPU."""
    try:
        devices = sorted(jax.devices("tpu"), key=lambda d: d.id)
    except RuntimeError:
        pytest.skip("TPU backend unavailable")
    if len(devices) < 8:
        pytest.skip("requires at least 8 TPU devices for fast_pairs_halves")

    n_cores, m = 8, 48
    mesh = Mesh(np.asarray(devices[:n_cores]), (AXIS,))
    sh = NamedSharding(mesh, P(AXIS))
    rng = np.random.default_rng(13)

    def put(arr, dtype=None):
        a = jnp.asarray(arr, dtype=dtype) if dtype is not None else jnp.asarray(arr)
        return jax.device_put(a, sh)

    rank = put(np.arange(n_cores, dtype=np.int32))
    x = put(_exact_activations(rng, m, n_cores=n_cores, k_dim=K))
    w_q = put(rng.integers(-2, 3, (n_cores, K, N_OUT)).astype(F8))
    w_s = put(rng.uniform(2.0**-8, 2.0**-6, (n_cores, N_OUT)).astype(np.float32))
    x_lat = put(rng.integers(-3, 4, (n_cores, m, HEADS * LATENT)), jnp.bfloat16)
    w_uv = put(
        rng.integers(-3, 4, (n_cores, HEADS, LATENT, K // HEADS)) * 2.0**-6,
        jnp.bfloat16,
    )

    def run_plain(*, fast_pairs: bool, halves: bool):
        fn = jax.jit(
            jax.shard_map(
                lambda r_, x_, w_, s_: k.fp8_matmul_all_reduce(
                    x_[0],
                    w_[0],
                    s_[0],
                    r_,
                    num_cores=n_cores,
                    axis=AXIS,
                    waves=True,
                    max_m=k.LIMIT_M,
                    pair_rows=32,
                    fast_pairs=fast_pairs,
                    fast_pairs_halves=halves,
                )[None],
                mesh=mesh,
                in_specs=(P(AXIS),) * 4,
                out_specs=P(AXIS),
                check_vma=False,
            )
        )
        return np.asarray(jax.block_until_ready(fn(rank, x, w_q, w_s)))

    def run_uv(*, fast_pairs: bool, halves: bool):
        fn = jax.jit(
            jax.shard_map(
                lambda r_, xl_, wuv_, w_, s_: k.fp8_uv_matmul_all_reduce(
                    xl_[0],
                    wuv_[0],
                    w_[0],
                    s_[0],
                    r_,
                    num_cores=n_cores,
                    axis=AXIS,
                    out_dtype=jnp.bfloat16,
                    waves=True,
                    max_m=k.LIMIT_M,
                    pair_rows=32,
                    fast_pairs=fast_pairs,
                    fast_pairs_halves=halves,
                )[None],
                mesh=mesh,
                in_specs=(P(AXIS),) * 5,
                out_specs=P(AXIS),
                check_vma=False,
            )
        )
        return np.asarray(jax.block_until_ready(fn(rank, x_lat, w_uv, w_q, w_s)))

    for runner in (run_plain, run_uv):
        out_ref = runner(fast_pairs=False, halves=False)
        out_fp = runner(fast_pairs=True, halves=False)
        out_h2 = runner(fast_pairs=True, halves=True)
        assert _same(out_fp, out_h2)
        assert all(_same(out_h2[r], out_h2[0]) for r in range(n_cores))
        np.testing.assert_allclose(
            out_fp.astype(np.float32),
            out_ref.astype(np.float32),
            rtol=2e-2,
            atol=2e-2,
        )
        np.testing.assert_allclose(
            out_h2.astype(np.float32),
            out_ref.astype(np.float32),
            rtol=2e-2,
            atol=2e-2,
        )


def _make_runner(n_cores: int):
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    assert len(devices) == n_cores, devices
    mesh = Mesh(np.asarray(devices), (AXIS,))
    sharding = NamedSharding(mesh, P(AXIS))

    def run(body, *blocks):
        def per_core(rank, *xs):
            out = body(rank, *(x[0] for x in xs))
            return jax.tree.map(lambda y: y[None], out)

        args = [np.arange(n_cores, dtype=np.int32), *blocks]
        args = [jax.device_put(jnp.asarray(a), sharding) for a in args]
        fn = jax.jit(
            jax.shard_map(
                per_core,
                mesh=mesh,
                in_specs=(P(AXIS),) * len(args),
                out_specs=P(AXIS),
                check_vma=False,
            )
        )
        pltpu.reset_tpu_interpret_mode_state()
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
            out = jax.tree.map(np.asarray, jax.block_until_ready(fn(*args)))
        return out, bool(interpret_pallas_call.races.races_found)

    return run


def _same(a, b):
    return np.array_equal(a.view(np.uint16), np.asarray(b).view(np.uint16))


def _worker():
    run = _make_runner(N)
    rng = np.random.default_rng(0)

    def kernel(r, x, w, s):
        return k.fp8_matmul_all_reduce(
            x, w, s, r, num_cores=N, axis=AXIS, max_m=k.LIMIT_M
        )

    def uv_and_plain(r, x_lat, w_uv, w, s, v):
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
        return fused, kernel(r, v, w, s)

    w_q = rng.integers(-2, 3, (N, K, N_OUT)).astype(F8)
    w_s = rng.uniform(2.0**-8, 2.0**-6, (N, N_OUT)).astype(np.float32)
    w_uv = (rng.integers(-3, 4, (N, HEADS, LATENT, K // HEADS)) * 2.0**-6).astype(
        jnp.bfloat16
    )
    result = {}
    for m in ROWS:
        x = _exact_activations(rng, m)
        out, races = run(kernel, x, w_q, w_s)
        partials = [_partial(x[r], w_q[r], w_s[r]) for r in range(N)]
        want = _all_reduce(partials)
        result[f"oracle_{m}"] = dict(
            equal=all(_same(o, want) for o in out), races=races
        )

        x_lat = rng.integers(-3, 4, (N, m, HEADS * LATENT)).astype(jnp.bfloat16)
        v = (
            np.einsum(
                "nmhc,nhcv->nmhv",
                np.asarray(x_lat, np.float32).reshape(N, m, HEADS, LATENT),
                np.asarray(w_uv, np.float32),
            )
            .reshape(N, m, K)
            .astype(jnp.bfloat16)
        )
        (fused, plain), races = run(uv_and_plain, x_lat, w_uv, w_q, w_s, v)
        result[f"uv_{m}"] = dict(equal=_same(fused, plain), races=races)
        print(m, result[f"oracle_{m}"], result[f"uv_{m}"], file=sys.stderr, flush=True)

    # Pure bf16 fast-pairs at M=32/64 (waves=True) and M=32 (waves=False).
    xs_by_m = {}
    for m, waves in ((32, True), (64, True), (32, False)):
        if m not in xs_by_m:
            x = _exact_activations(rng, m)
            partials = [_partial(x[r], w_q[r], w_s[r]) for r in range(N)]
            xs_by_m[m] = (x, partials, sum(p.astype(np.float32) for p in partials))
        x, partials, ref_f32 = xs_by_m[m]
        fp_kw = dict(
            num_cores=N,
            axis=AXIS,
            waves=waves,
            max_m=k.LIMIT_M,
            pair_rows=32,
            fast_pairs=True,
        )
        out, races = run(
            lambda r, xx, ww, ss, kw=fp_kw: k.fp8_matmul_all_reduce(
                xx, ww, ss, r, **kw
            ),
            x,
            w_q,
            w_s,
        )
        want = _fast_pairs_oracle(partials)
        max_rel = float(
            np.max(np.abs(out[0].astype(np.float32) - ref_f32))
            / (np.max(np.abs(ref_f32)) + 1e-6)
        )
        result[f"fp16_{m}_w{int(waves)}"] = dict(
            equal=all(_same(o, want) for o in out),
            races=races,
            close=max_rel < 0.015,
            max_rel=max_rel,
        )

    # UV + fast_pairs bit-identical to bmm + plain fast_pairs.
    x_lat = rng.integers(-3, 4, (N, 32, HEADS * LATENT)).astype(jnp.bfloat16)
    v = (
        np.einsum(
            "nmhc,nhcv->nmhv",
            np.asarray(x_lat, np.float32).reshape(N, 32, HEADS, LATENT),
            np.asarray(w_uv, np.float32),
        )
        .reshape(N, 32, K)
        .astype(jnp.bfloat16)
    )
    fp_kw = dict(
        num_cores=N,
        axis=AXIS,
        waves=True,
        max_m=k.LIMIT_M,
        pair_rows=32,
        fast_pairs=True,
    )
    (fused_fp, plain_fp), races = run(
        lambda r, xl, wuv, ww, ss, vv: (
            k.fp8_uv_matmul_all_reduce(
                xl, wuv, ww, ss, r, out_dtype=jnp.bfloat16, **fp_kw
            ),
            k.fp8_matmul_all_reduce(vv, ww, ss, r, **fp_kw),
        ),
        x_lat,
        w_uv,
        w_q,
        w_s,
        v,
    )
    result["fp16_uv_32"] = dict(equal=_same(fused_fp, plain_fp), races=races)
    print("RESULT " + json.dumps(result), flush=True)


def _worker8():
    """8-device TP8 on reachable (1024, 6144) (own=768) verifying pure bf16
    fast_pairs_halves with waves=True and waves=False."""
    n8, m = 8, 48
    run = _make_runner(n8)
    rng = np.random.default_rng(7)
    x = _exact_activations(rng, m, n_cores=n8, k_dim=K)
    w_q = rng.integers(-2, 3, (n8, K, N_OUT)).astype(F8)
    w_s = rng.uniform(2.0**-8, 2.0**-6, (n8, N_OUT)).astype(np.float32)
    partials = [_partial(x[r], w_q[r], w_s[r]) for r in range(n8)]
    want = _fast_pairs_oracle(partials)
    result = {}
    for waves in (True, False):
        base_kw = dict(
            num_cores=n8,
            axis=AXIS,
            waves=waves,
            max_m=k.LIMIT_M,
            pair_rows=32,
            fast_pairs=True,
        )
        out_h1, r1 = run(
            lambda r, xx, ww, ss, kw=base_kw: k.fp8_matmul_all_reduce(
                xx, ww, ss, r, fast_pairs_halves=False, **kw
            ),
            x,
            w_q,
            w_s,
        )
        out_h2, r2 = run(
            lambda r, xx, ww, ss, kw=base_kw: k.fp8_matmul_all_reduce(
                xx, ww, ss, r, fast_pairs_halves=True, **kw
            ),
            x,
            w_q,
            w_s,
        )
        result[f"fp8_halves_w{int(waves)}"] = dict(
            oracle_h1=all(_same(o, want) for o in out_h1),
            halves_equal=_same(out_h1, out_h2),
            races=r1 or r2,
        )
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        _worker()
    elif sys.argv[1:] == ["worker8"]:
        _worker8()
