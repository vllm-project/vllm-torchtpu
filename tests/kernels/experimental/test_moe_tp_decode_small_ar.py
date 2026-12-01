# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""moe_tp_decode's in-kernel all-reduce small one-shot (TPU_MOE_TP_DECODE_SMALL_AR):
the 16-row bucket's 3-4 valid rows exchanged on their own, bit for bit the
module's rank-order sum.

The 8-device checks run this file as a script in a subprocess (the host
device count must be set before JAX starts), in TPU interpret mode with the
race detector: they check the DMA and semaphore protocol and the arithmetic,
not Mosaic lowering or timing.
"""

import contextlib
import io
import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce

N, M, H = 8, 16, 6144
BF16 = jnp.bfloat16


def _tpu7x():
    return pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


def _constructed(rows=M, h=H):
    """Per-rank partials (1, 2^-8, 2^-24, 2^-24, 0, ...) in every element: the
    rank-order f32 sum rounds to bf16 1.0; any order that adds the two 2^-24
    first gives 1.0078125, so a sum out of rank order shows here."""
    vals = np.array([1.0, 2**-8, 2**-24, 2**-24, 0, 0, 0, 0], np.float32)
    return np.broadcast_to(vals[:, None, None], (N, rows, h)).astype(BF16)


def test_spec_names_and_buckets(monkeypatch):
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    base = all_reduce.make_spec(N, M, H)
    small = all_reduce.make_spec(N, M, H, small_ar=True)
    assert (base.small_rows, small.small_rows, small.fold_rows) == (0, 4, 2)
    assert all_reduce.selftest_row_counts(small) == [16, 2, 4, 0]
    assert all_reduce.selftest_row_counts(base) == [16, 2, 0]
    # Where the fold already covers 4 rows (16 ranks at hidden 6144: fold_rows
    # 5) the flag does nothing.
    assert all_reduce.make_spec(16, M, H, small_ar=True).small_rows == 0
    assert all_reduce.kernel_name(base) == "moe_tp_decode_all_reduce-m_16-h_6144-n_8"
    assert (
        all_reduce.kernel_name(small)
        == "moe_tp_decode_all_reduce-m_16-h_6144-n_8-small_4"
    )
    # Larger buckets never hold <= 4 valid rows: no small path, no scratch.
    for m in (32, 64, 128):
        assert all_reduce.make_spec(N, m, H, small_ar=True).small_rows == 0
    assert all_reduce._scratch_names(base) == (
        "recv",
        "red",
        "q",
        "rs_send",
        "rs_recv",
        "ag_send",
        "ag_recv",
        "loc",
    )
    assert all_reduce._scratch_names(small)[-1] == "small"
    assert len(all_reduce.scratch_shapes(small)) == len(
        all_reduce._scratch_names(small)
    )
    info = _tpu7x()
    assert all_reduce.vmem_bytes(small, info) > all_reduce.vmem_bytes(base, info)


def test_small_ar_is_keyword_only_and_off_by_default(monkeypatch):
    """small_ar is keyword-only in make_spec and the adapter's self-test, so a
    future positional spec argument cannot bind to it by mistake. With the
    switch off the spec, kernel name and scratch are what they were before the
    switch existed."""
    import inspect

    from vllm_torchtpu.kernels.experimental.moe_tp_decode import nvfp4
    from vllm_torchtpu.layers.adapter import moe_tp_decode as adapter

    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    for fn in (all_reduce.make_spec, adapter._selftest):
        param = inspect.signature(fn).parameters["small_ar"]
        assert param.kind is inspect.Parameter.KEYWORD_ONLY, fn
        assert param.default is False, fn
    with pytest.raises(TypeError):
        all_reduce.make_spec(N, M, H, 0, 0, True)
    assert all_reduce.make_spec(N, M, H, small_ar=True).small_rows == 4
    off = all_reduce.make_spec(N, M, H, small_ar=False)
    assert off == all_reduce.make_spec(N, M, H)
    assert off.small_rows == 0
    assert all_reduce.kernel_name(off) == "moe_tp_decode_all_reduce-m_16-h_6144-n_8"
    assert "small" not in all_reduce._scratch_names(off)
    assert "-small_" not in nvfp4.kernel_name(8, M, H, 512, 512, N)
    kname = inspect.signature(nvfp4.kernel_name).parameters["small_rows"]
    assert kname.kind is inspect.Parameter.KEYWORD_ONLY


def test_nvfp4_name_and_admission(monkeypatch):
    monkeypatch.syspath_prepend(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    import test_moe_tp_decode_nvfp4 as t  # noqa: E402

    from vllm_torchtpu.kernels.experimental.moe_tp_decode import nvfp4

    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    base = nvfp4.kernel_name(128, 16, 6144, 512, 256, N, 256, fast=True)
    want = "moe_tp_decode_nvfp4-e_128-m_16-h_6144-i_512-g_1-fs_256-nb_4-n_8"
    assert base == want + "-sm-ne_256-fast"
    assert nvfp4.kernel_name(
        128, 16, 6144, 512, 256, N, 256, fast=True, small_rows=4
    ) == (base + "-small_4")
    for rows in (16, 32, 64):
        shps = t._shapes(rows, t.GLM52_EP2TP4)
        assert nvfp4.can_use_moe_tp_decode_nvfp4(
            *shps, topk=8, n_ranks=N, small_ar=True
        )
    # The flag-on 16-row plan grows by exactly the small path's scratch and
    # temporaries (small_ar=True vs False: 31,350,784 vs 29,384,704 B); 32 rows do not.
    cfg, info = t.GLM52_EP2TP4, _tpu7x()
    g = nvfp4.group_size(cfg["i"], cfg["e"] // cfg["ep"])

    def plan(rows, small_ar):
        spec = all_reduce.make_spec(N, rows, cfg["h"], small_ar=small_ar)
        b13, b2 = cfg["h"] // cfg["b13"], cfg["i"] // cfg["b2"]
        return nvfp4._vmem_plan(
            rows, cfg["h"], cfg["i"], b13, b2, g, cfg["e"], cfg["fs"], info, spec
        )

    assert plan(16, True)[0] - plan(16, False)[0] == 31_350_784 - 29_384_704
    assert plan(32, True) == plan(32, False)


def test_nvfp4_kernel_lowers_for_tpu7x_with_the_small_path(monkeypatch):
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    monkeypatch.syspath_prepend(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    import test_moe_tp_decode_nvfp4 as t  # noqa: E402

    from vllm_torchtpu.kernels.experimental.moe_tp_decode import nvfp4

    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    cfg = t.GLM52_EP2TP4
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("d",))
    sds = jax.ShapeDtypeStruct
    shps = t._shapes(16, cfg)
    args = (
        shps[0],
        shps[1],
        shps[2],
        sds((1,), jnp.int32),
        sds((1, 1), jnp.int32),
        sds((1, 1), jnp.int32),
        *shps[3:],
    )
    specs = (P("d"), P("d"), P(), P(), P("d"), P("d")) + (P("d"),) * 8

    def body(x_s, s_s, b_s, nv_s, r_s, e0_s, *ws_s):
        return nvfp4.moe_tp_decode_nvfp4(
            x_s,
            s_s,
            b_s,
            nv_s[0],
            r_s.reshape(()),
            *ws_s,
            e0_s.reshape(()),
            routed_scale=2.5,
            topk=cfg["topk"],
            n_ranks=N,
            hbm_operands=True,
            fast=True,
            small_ar=True,
        )

    fn = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=specs, out_specs=P("d"), check_vma=False
        )
    )
    text = fn.trace(*args).lower(lowering_platforms=("tpu",)).as_text()
    assert "tpu_custom_call" in text and "-small_4" in text


def test_admission_plans_the_small_scratch(monkeypatch):
    """small_ar reaches the VMEM plan: with a VMEM capacity between the 16-row
    plans without and with the small one-shot's scratch, admission takes the
    16-row bucket with the switch off and refuses it with the switch on."""
    import dataclasses

    monkeypatch.syspath_prepend(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    import test_moe_tp_decode_nvfp4 as t  # noqa: E402

    from vllm_torchtpu.kernels.experimental.moe_tp_decode import nvfp4

    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    cfg, info = t.GLM52_EP2TP4, _tpu7x()
    g = nvfp4.group_size(cfg["i"], cfg["e"] // cfg["ep"])

    def need(small_ar):
        spec = all_reduce.make_spec(N, 16, cfg["h"], small_ar=small_ar)
        b13, b2 = cfg["h"] // cfg["b13"], cfg["i"] // cfg["b2"]
        plan = nvfp4._vmem_plan(
            16, cfg["h"], cfg["i"], b13, b2, g, cfg["e"], cfg["fs"], info, spec
        )
        return plan[0]

    lo, hi = need(False), need(True)
    assert lo < hi
    cap = int((lo + hi) / 2 * nvfp4.VMEM_HEADROOM / nvfp4.VMEM_FRACTION)
    tight = dataclasses.replace(info, vmem_capacity_bytes=cap)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: tight)
    shps = t._shapes(16, cfg)
    assert nvfp4.can_use_moe_tp_decode_nvfp4(*shps, topk=8, n_ranks=N)
    assert not nvfp4.can_use_moe_tp_decode_nvfp4(
        *shps, topk=8, n_ranks=N, small_ar=True
    )


@pytest.mark.tpu_test
@pytest.mark.multichip
def test_one_shot_runs_on_tpu_for_three_and_four_valid_rows(monkeypatch):
    """On hardware, with the one-shot's sum order reversed while it traces, the
    constructed column (1, 2^-8, 2^-24, 2^-24, 0, ...) sums to 1.0078125 for
    3 and 4 valid rows (so the one-shot ran) and stays 1.0 for 1 and 2 valid
    rows (the fold owns them) and for 4 rows without the reversal."""
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    if jax.default_backend() != "tpu" or len(jax.devices("tpu")) < N:
        pytest.skip(f"needs a TPU host with >= {N} cores")
    mesh = Mesh(np.asarray(jax.devices("tpu")[:N]), ("d",))
    small = all_reduce.make_spec(N, M, H, small_ar=True)
    assert small.small_rows == 4 and small.fold_rows == 2
    ranks = jnp.arange(N, dtype=jnp.int32).reshape(N, 1)

    def corner(nv):
        call = all_reduce.standalone(small)

        def one(x, rank, n_valid):
            return call(jnp.stack([n_valid.reshape(()), rank.reshape(())]), x)

        fn = jax.jit(
            jax.shard_map(
                one,
                mesh=mesh,
                in_specs=(P("d"), P("d"), P()),
                out_specs=P("d"),
                check_vma=False,
            )
        )
        x = jnp.asarray(_constructed(), BF16).reshape(N * M, H)
        out = np.asarray(fn(x, ranks, jnp.asarray([nv], jnp.int32)), np.float32)
        return out.reshape(N, M, H)[:, 0, 0]

    assert set(corner(4)) == {1.0}
    real_sum, real_small = all_reduce._sum_slots, all_reduce._small_one_shot

    def reversed_sum(load, count):
        return real_sum(lambda q: load(count - 1 - q), count)

    def small_reversed(*args):
        all_reduce._sum_slots = reversed_sum
        try:
            return real_small(*args)
        finally:
            all_reduce._sum_slots = real_sum

    monkeypatch.setattr(all_reduce, "_small_one_shot", small_reversed)
    for nv in (3, 4):
        assert set(corner(nv)) == {1.0078125}, nv
    for nv in (1, 2):
        assert set(corner(nv)) == {1.0}, nv


# --- 8 CPU devices (interpret mode, race detector) ---------------------------


def _run_worker():
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={N}"
        " --xla_allow_excess_precision=false",
    )
    proc = subprocess.run(
        [sys.executable, __file__],
        env=env,
        capture_output=True,
        text=True,
        timeout=540,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.fixture(scope="module")
def on_8_devices():
    return _run_worker()


def test_exact_sums_at_every_row_count(on_8_devices):
    assert on_8_devices["exact"] == {str(nv): True for nv in (0, 1, 2, 3, 4, 5, 16)}
    assert not on_8_devices["races"]


def test_small_path_is_the_full_paths_bits(on_8_devices):
    """On random draws (one with per-rank scales 2^-12 .. 2^12) and on the
    constructed column, at n_valid 3 and 4: the same bits as the module."""
    assert on_8_devices["bits_vs_base"] == {"3": True, "4": True}
    assert on_8_devices["constructed"] == 1.0


def test_other_row_counts_keep_their_paths(on_8_devices):
    """n_valid 0-2 (zero, fold) and 5 / 16 (full) keep today's bits, and with
    the small path's sum reversed (which shows at n_valid 4) n_valid 1 / 2 do
    not change: the fold still owns them."""
    assert on_8_devices["old_paths_bitwise"] == {
        str(nv): True for nv in (0, 1, 2, 5, 16)
    }
    assert on_8_devices["ownership"] == {"1": 1.0, "2": 1.0, "4_control": 1.0078125}


def test_two_calls_in_one_program(on_8_devices):
    assert on_8_devices["two_calls"] is True


@pytest.mark.parametrize("fault", ["slot", "order", "flip"])
def test_faults_are_caught(on_8_devices, fault):
    """A wrong destination slot, a sum out of rank order (on the constructed
    column) and a sign flip of element (0, 0) of every rank's partial each
    change the output."""
    assert on_8_devices["faults"][fault] is True


def _interpret(fn, *args):
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call

    pltpu.reset_tpu_interpret_mode_state()
    with contextlib.redirect_stdout(io.StringIO()):
        out = np.asarray(jax.block_until_ready(fn(*args)))
    return out, bool(interpret_pallas_call.races.races_found)


def _worker():
    from jax import lax
    from jax._src.pallas.mosaic import tpu_info
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    pltpu.get_tpu_info = _tpu7x
    tpu_info.get_tpu_info = _tpu7x
    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    mesh = Mesh(np.asarray(devices), ("d",))
    ranks = jnp.arange(N, dtype=jnp.int32).reshape(N, 1)
    base = all_reduce.make_spec(N, M, H)
    small = all_reduce.make_spec(N, M, H, small_ar=True)

    def run(spec, p, nv, calls=1):
        call = all_reduce.standalone(spec)

        def one(x, rank, n_valid):
            meta = jnp.stack([n_valid.reshape(()), rank.reshape(())])
            y = call(meta, x)
            for _ in range(calls - 1):
                y = call(meta, (y.astype(jnp.float32) * 0.125).astype(BF16))
            return y

        fn = jax.jit(
            jax.shard_map(
                one,
                mesh=mesh,
                in_specs=(P("d"), P("d"), P()),
                out_specs=P("d"),
                check_vma=False,
            )
        )
        out, races = _interpret(
            fn,
            jnp.asarray(p, BF16).reshape(N * M, H),
            ranks,
            jnp.asarray([nv], jnp.int32),
        )
        return out.reshape(N, M, H), races

    def bits(a, b):
        return bool(
            np.array_equal(np.asarray(a).view(np.uint16), np.asarray(b).view(np.uint16))
        )

    exact_in = all_reduce.selftest_inputs(base)
    noise = [
        np.asarray(jax.random.normal(k, (N, M, H)), np.float32).astype(BF16)
        for k in jax.random.split(jax.random.key(7), 2)
    ]
    scales = np.array([2.0**e for e in (-12, -8, -4, 0, 4, 8, 12, 0)], np.float32)
    noise.append(
        (np.asarray(noise[0], np.float32) * scales[:, None, None]).astype(BF16)
    )
    r = {
        "exact": {},
        "races": False,
        "old_paths_bitwise": {},
        "bits_vs_base": {},
        "ownership": {},
        "faults": {},
    }
    for nv in (0, 1, 2, 3, 4, 5, 16):
        got, races = run(small, exact_in, nv)
        r["races"] |= races
        r["exact"][str(nv)] = all(
            all_reduce.selftest_ok(base, exact_in, got[k], nv) for k in range(N)
        )
        if nv not in (3, 4):
            r["old_paths_bitwise"][str(nv)] = bits(
                run(small, noise[0], nv)[0], run(base, noise[0], nv)[0]
            )
    for nv in (3, 4):
        ok = True
        for p in noise + [_constructed()]:
            got, races = run(small, p, nv)
            r["races"] |= races
            ok &= bits(got, run(base, p, nv)[0])
        r["bits_vs_base"][str(nv)] = ok
    r["constructed"] = float(
        np.asarray(run(small, _constructed(), 4)[0][0, 0, 0], np.float32)
    )
    two, races = run(small, exact_in, 4, calls=2)
    r["two_calls"] = bits(two, run(base, exact_in, 4, calls=2)[0]) and not races

    real_sum, real_send, real_masked = (
        all_reduce._sum_slots,
        all_reduce._send_all,
        all_reduce._masked,
    )

    real_small = all_reduce._small_one_shot

    def reversed_sum(load, count):
        return real_sum(lambda q: load(count - 1 - q), count)

    def small_reversed(*args):
        # The reversal applies while the small path traces only: the fold and
        # the full path keep the rank-order sum.
        all_reduce._sum_slots = reversed_sum
        try:
            return real_small(*args)
        finally:
            all_reduce._sum_slots = real_sum

    # With the small path's sum reversed, n_valid 4 shows it (the small path
    # runs there) and n_valid 1 / 2 must not (the fold owns them).
    try:
        all_reduce._small_one_shot = small_reversed
        for nv in (1, 2):
            got, _ = run(small, _constructed(), nv)
            r["ownership"][str(nv)] = float(np.asarray(got[0, 0, 0], np.float32))
        got, _ = run(small, _constructed(), 4)
        r["ownership"]["4_control"] = float(np.asarray(got[0, 0, 0], np.float32))
        r["faults"]["order"] = r["ownership"]["4_control"] != 1.0
    finally:
        all_reduce._small_one_shot = real_small

    def wrong_slot(spec, me, src_of, dst_of, send_sem, recv_sem):
        return real_send(
            spec,
            me,
            src_of,
            lambda q: dst_of(lax.rem(q + 1, spec.n)),
            send_sem,
            recv_sem,
        )

    def flipped(partial, nv, rows, dtype):
        v = real_masked(partial, nv, rows, dtype)
        hit = (lax.broadcasted_iota(jnp.int32, v.shape, 0) == 0) & (
            lax.broadcasted_iota(jnp.int32, v.shape, 1) == 0
        )
        return jnp.where(hit, -v.astype(jnp.float32), v.astype(jnp.float32)).astype(
            v.dtype
        )

    for name, attr, fake in (
        ("slot", "_send_all", wrong_slot),
        ("flip", "_masked", flipped),
    ):
        real = getattr(all_reduce, attr)
        try:
            setattr(all_reduce, attr, fake)
            got, _ = run(small, noise[0], 4)
        finally:
            setattr(all_reduce, attr, real)
        r["faults"][name] = not bits(got, run(base, noise[0], 4)[0])
    print("RESULT " + json.dumps(r))


if __name__ == "__main__":
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        _worker()
