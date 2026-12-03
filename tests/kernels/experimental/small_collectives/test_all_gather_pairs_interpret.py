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
"""CPU Pallas TPU interpreter + race detector and TPU7x export tests for
2-stage chip-paired ``small_all_gather(..., mode="pairs")``."""

import importlib
import inspect
import json
import os
import subprocess
import sys

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractMesh, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental.small_collectives import all_gather as ag

N = 8
AXIS = "d"
LANE = "lane"


def test_pairs_mode_validation_and_env(monkeypatch):
    assert envs.TPU_SMALL_ALL_GATHER_CHIP_PAIRS is False
    monkeypatch.setenv("TPU_SMALL_ALL_GATHER_CHIP_PAIRS", "1")
    assert envs.TPU_SMALL_ALL_GATHER_CHIP_PAIRS is True

    x = jnp.zeros((2048,), jnp.int32)
    with pytest.raises(ValueError, match="mode"):
        ag.small_all_gather(x, num_cores=8, axis=AXIS, mode="ring")
    with pytest.raises(ValueError, match="even num_cores >= 4"):
        ag.small_all_gather(x, num_cores=2, axis=AXIS, mode="pairs")
    with pytest.raises(ValueError, match="even num_cores >= 4"):
        ag.small_all_gather(x, num_cores=3, axis=AXIS, mode="pairs")
    with pytest.raises(ValueError, match="even num_cores >= 4"):
        ag.small_all_gather(x, num_cores=5, axis=AXIS, mode="pairs")


def test_mla_attention_op_resolve_small_ag_mode_and_warning(monkeypatch):
    """Op builder reads TPU_SMALL_ALL_GATHER_CHIP_PAIRS and warns once when
    dcp_size cannot run chip-paired mode."""
    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op as mla_op

    warnings: list[str] = []
    monkeypatch.setattr(
        mla_op.logger,
        "warning_once",
        lambda fmt, *args: warnings.append(fmt % args if args else fmt),
    )

    monkeypatch.delenv("TPU_SMALL_ALL_GATHER_CHIP_PAIRS", raising=False)
    assert mla_op._resolve_indexer_small_ag_mode(True, 8) == "oneshot"
    assert warnings == []

    monkeypatch.setenv("TPU_SMALL_ALL_GATHER_CHIP_PAIRS", "1")
    assert mla_op._resolve_indexer_small_ag_mode(False, 8) == "oneshot"
    assert mla_op._resolve_indexer_small_ag_mode(True, 8) == "pairs"
    assert mla_op._resolve_indexer_small_ag_mode(True, 4) == "pairs"
    assert warnings == []

    assert mla_op._resolve_indexer_small_ag_mode(True, 2) == "oneshot"
    assert mla_op._resolve_indexer_small_ag_mode(True, 3) == "oneshot"
    assert len(warnings) == 2
    assert "dcp_size=2" in warnings[0]
    assert "dcp_size=3" in warnings[1]


def test_streamindex_topk_dcp_small_ag_mode_static_and_warning(monkeypatch):
    """streamindex_topk_dcp takes static small_ag_mode (no kernel env read),
    rejects invalid modes, and warns once when falling back on unsupported
    dcp_size."""
    st_mod = importlib.import_module(
        "vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streamindex_topk"
    )
    fn_raw = inspect.unwrap(st_mod.streamindex_topk_dcp)
    sig = inspect.signature(fn_raw)
    assert sig.parameters["small_ag_mode"].default == "oneshot"
    src = inspect.getsource(fn_raw)
    assert "TPU_SMALL_ALL_GATHER_CHIP_PAIRS" not in src

    mesh2 = AbstractMesh((2,), ("dcp",))
    q = jax.ShapeDtypeStruct((8, 64, 128), jnp.float8_e4m3fn)
    w = jax.ShapeDtypeStruct((8, 64), jnp.float32)
    kv = jax.ShapeDtypeStruct((2, 16, 128), jnp.uint8)
    sl = jax.ShapeDtypeStruct((4,), jnp.int32)
    pi = jax.ShapeDtypeStruct((16,), jnp.int32)
    cu = jax.ShapeDtypeStruct((5,), jnp.int32)
    dist = jax.ShapeDtypeStruct((3,), jnp.int32)

    with pytest.raises(ValueError, match="small_ag_mode"):
        jax.eval_shape(
            lambda *args: st_mod.streamindex_topk_dcp(
                *args,
                mesh=mesh2,
                k=2048,
                compression_ratio=1,
                dcp_size=2,
                interleave_size=128,
                flat_merge=True,
                small_all_gather=True,
                small_ag_mode="ring",
            ),
            q,
            w,
            kv,
            sl,
            pi,
            cu,
            dist,
        )

    warnings: list[str] = []
    monkeypatch.setattr(
        st_mod.logger,
        "warning_once",
        lambda fmt, *args: warnings.append(fmt % args if args else fmt),
        raising=False,
    )
    monkeypatch.setattr(
        st_mod.logger,
        "warning",
        lambda fmt, *args: warnings.append(fmt % args if args else fmt),
    )

    captured_modes: list[str] = []

    class _StopAfterCheck(Exception):
        pass

    def _capture(fn, *_a, **_kw):
        captured_modes.append(inspect.getclosurevars(fn).nonlocals["small_ag_mode"])
        raise _StopAfterCheck

    monkeypatch.setattr(st_mod.jax, "shard_map", _capture)

    # 1) Unsupported dcp_size=2 warns once and falls back to "oneshot".
    with pytest.raises(_StopAfterCheck):
        jax.eval_shape(
            lambda *args: st_mod.streamindex_topk_dcp(
                *args,
                mesh=mesh2,
                k=2048,
                compression_ratio=1,
                dcp_size=2,
                interleave_size=128,
                flat_merge=True,
                small_all_gather=True,
                small_ag_mode="pairs",
            ),
            q,
            w,
            kv,
            sl,
            pi,
            cu,
            dist,
        )
    assert captured_modes == ["oneshot"]
    assert len(warnings) == 1
    assert "dcp_size=2" in warnings[0]

    # 2) Supported dcp_size=4 threads "pairs" without warning.
    captured_modes.clear()
    warnings.clear()
    mesh4 = AbstractMesh((4,), ("dcp",))
    kv4 = jax.ShapeDtypeStruct((4, 16, 128), jnp.uint8)
    with pytest.raises(_StopAfterCheck):
        jax.eval_shape(
            lambda *args: st_mod.streamindex_topk_dcp(
                *args,
                mesh=mesh4,
                k=2048,
                compression_ratio=1,
                dcp_size=4,
                interleave_size=128,
                flat_merge=True,
                small_all_gather=True,
                small_ag_mode="pairs",
            ),
            q,
            w,
            kv4,
            sl,
            pi,
            cu,
            dist,
        )
    assert captured_modes == ["pairs"]
    assert warnings == []

    # 3) Kernel does not read TPU_SMALL_ALL_GATHER_CHIP_PAIRS from env directly.
    captured_modes.clear()
    monkeypatch.setenv("TPU_SMALL_ALL_GATHER_CHIP_PAIRS", "1")
    with pytest.raises(_StopAfterCheck):
        jax.eval_shape(
            lambda *args: st_mod.streamindex_topk_dcp(
                *args,
                mesh=mesh4,
                k=2048,
                compression_ratio=1,
                dcp_size=4,
                interleave_size=128,
                flat_merge=True,
                small_all_gather=True,
            ),
            q,
            w,
            kv4,
            sl,
            pi,
            cu,
            dist,
        )
    assert captured_modes == ["oneshot"]


def test_build_streamidx_dcp_op_threads_small_ag_mode():
    """Verify _build_streamidx_dcp_op resolves and passes small_ag_mode."""
    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op as mla_op

    src = inspect.getsource(mla_op.VllmTPUSparseAttnIndexer._build_streamidx_dcp_op)
    assert "_resolve_indexer_small_ag_mode(" in src
    assert "small_ag_mode=small_ag_mode" in src


@pytest.mark.tpu_test
@pytest.mark.multichip
def test_small_all_gather_pairs_on_tpu():
    """Verify small_all_gather(mode='pairs') matches mode='oneshot' and
    lax.all_gather(tiled=True) bit-for-bit on a real >= 4-device TPU mesh."""
    try:
        devices = sorted(jax.devices("tpu"), key=lambda d: d.id)
    except RuntimeError:
        pytest.skip("TPU backend unavailable")
    n = min(8, len(devices) - (len(devices) % 2))
    if n < 4:
        pytest.skip("requires at least 4 TPU devices for chip-paired all-gather")

    mesh = Mesh(np.asarray(devices[:n]), (AXIS,))
    sh = NamedSharding(mesh, P(AXIS))
    size = 16384
    rng = np.random.default_rng(29)
    blocks = rng.integers(-(2**31), 2**31 - 1, size=(n, size), dtype=np.int64).astype(
        np.int32
    )
    x_dev = jax.device_put(jnp.asarray(blocks.reshape(-1)), sh)
    r_dev = jax.device_put(jnp.arange(n, dtype=jnp.int32), sh)

    def body(x_s, r_s):
        out_pairs = ag.small_all_gather(
            x_s, num_cores=n, axis=AXIS, rank=r_s, hbm_operand=True, mode="pairs"
        )
        out_oneshot = ag.small_all_gather(
            x_s, num_cores=n, axis=AXIS, rank=r_s, hbm_operand=True, mode="oneshot"
        )
        out_xla = lax.all_gather(x_s, AXIS, axis=0, tiled=True)
        return out_pairs, out_oneshot, out_xla

    fn = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P(AXIS), P(AXIS)),
            out_specs=P(AXIS),
            check_vma=False,
        )
    )
    got_pairs, got_oneshot, got_xla = jax.tree.map(
        lambda a: np.asarray(a).reshape(n, -1),
        jax.block_until_ready(fn(x_dev, r_dev)),
    )
    assert np.array_equal(got_pairs, got_oneshot)
    assert np.array_equal(got_pairs, got_xla)


def test_pairs_mode_interpret_race_free_and_tpu7x_export():
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={N}",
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
            assert val["equal"] and not val["races"], (key, val)
        else:
            assert val is True, (key, val)


def _worker():
    from jax._src.pallas.mosaic import tpu_info
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    assert len(devices) == N, devices
    mesh8 = Mesh(np.asarray(devices), (AXIS,))
    mesh2x4 = Mesh(np.asarray(devices).reshape(2, 4), (LANE, AXIS))
    rng = np.random.default_rng(17)
    result = {}

    def make_blocks(n, size, seed):
        r = np.random.default_rng(seed)
        x = r.integers(-(2**31), 2**31 - 1, size=(n, size), dtype=np.int64).astype(
            np.int32
        )
        x[:, ::7] = np.int32(np.array(-np.inf, np.float32).view(np.int32))
        return x

    def run_1d(size, rank_data, hbm_op):
        blocks = make_blocks(N, size, seed=size + int(rank_data) * 3 + int(hbm_op))
        sh = NamedSharding(mesh8, P(AXIS))
        x_dev = jax.device_put(jnp.asarray(blocks.reshape(-1)), sh)
        r_dev = jax.device_put(jnp.arange(N, dtype=jnp.int32), sh)

        def body(x_s, r_s):
            return ag.small_all_gather(
                x_s,
                num_cores=N,
                axis=AXIS,
                rank=r_s if rank_data else None,
                hbm_operand=hbm_op,
                mode="pairs",
            )

        fn = jax.jit(
            jax.shard_map(
                body,
                mesh=mesh8,
                in_specs=(P(AXIS), P(AXIS)),
                out_specs=P(AXIS),
                check_vma=False,
            )
        )
        pltpu.reset_tpu_interpret_mode_state()
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
            got = np.asarray(jax.block_until_ready(fn(x_dev, r_dev))).reshape(N, -1)
        races = bool(interpret_pallas_call.races.races_found)
        want = ag.reference(blocks)
        equal = all(np.array_equal(got[c], want) for c in range(N))
        return dict(equal=equal, races=races)

    # Test T=64 (l=16384), T=80 (l=20480), T=96 (l=24576), and back-to-back calls
    for sz in (2048, 16384, 20480, 24576):
        result[f"pairs_n8_l{sz}_data"] = run_1d(sz, rank_data=True, hbm_op=False)
    result["pairs_n8_l20480_axis"] = run_1d(20480, rank_data=False, hbm_op=True)

    # Back-to-back calls sharing barrier semaphore
    blocks_btb = make_blocks(N, 4096, seed=99)
    sh8 = NamedSharding(mesh8, P(AXIS))
    x_btb = jax.device_put(jnp.asarray(blocks_btb.reshape(-1)), sh8)
    r_btb = jax.device_put(jnp.arange(N, dtype=jnp.int32), sh8)

    def btb_body(x_s, r_s):
        a = ag.small_all_gather(x_s, num_cores=N, axis=AXIS, rank=r_s, mode="pairs")
        b = ag.small_all_gather(x_s + 3, num_cores=N, axis=AXIS, rank=r_s, mode="pairs")
        return jnp.concatenate([a, b])

    fn_btb = jax.jit(
        jax.shard_map(
            btb_body,
            mesh=mesh8,
            in_specs=(P(AXIS), P(AXIS)),
            out_specs=P(AXIS),
            check_vma=False,
        )
    )
    pltpu.reset_tpu_interpret_mode_state()
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        got_btb = np.asarray(jax.block_until_ready(fn_btb(x_btb, r_btb))).reshape(N, -1)
    races_btb = bool(interpret_pallas_call.races.races_found)
    want_btb = np.concatenate([blocks_btb.reshape(-1), (blocks_btb + 3).reshape(-1)])
    result["pairs_btb"] = dict(
        equal=all(np.array_equal(got_btb[c], want_btb) for c in range(N)),
        races=races_btb,
    )

    # 2x4 lane mesh test (2 lanes x 4 cores = 2 chips per lane)
    blocks_lane = rng.integers(-100000, 100000, size=(N, 4096), dtype=np.int32)
    spec2 = P((LANE, AXIS))
    sh2 = NamedSharding(mesh2x4, spec2)
    x_l = jax.device_put(jnp.asarray(blocks_lane.reshape(-1)), sh2)
    r_l = jax.device_put(jnp.tile(jnp.arange(4, dtype=jnp.int32), 2), sh2)
    ln_l = jax.device_put(jnp.repeat(jnp.arange(2, dtype=jnp.int32), 4), sh2)

    def lane_body(x_s, r_s, ln_s):
        return ag.small_all_gather(
            x_s,
            num_cores=4,
            axis=AXIS,
            rank=r_s,
            lane_axis=LANE,
            lane=ln_s,
            mode="pairs",
        )

    fn_lane = jax.jit(
        jax.shard_map(
            lane_body,
            mesh=mesh2x4,
            in_specs=(spec2, spec2, spec2),
            out_specs=spec2,
            check_vma=False,
        )
    )
    pltpu.reset_tpu_interpret_mode_state()
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        got_lane = np.asarray(jax.block_until_ready(fn_lane(x_l, r_l, ln_l))).reshape(
            N, -1
        )
    races_lane = bool(interpret_pallas_call.races.races_found)
    eq_lane = all(
        np.array_equal(
            got_lane[c], blocks_lane[(c // 4) * 4 : (c // 4 + 1) * 4].reshape(-1)
        )
        for c in range(N)
    )
    result["pairs_lane_2x4"] = dict(equal=eq_lane, races=races_lane)

    # TPU7x export verification for T=64 (l=16384), T=80 (l=20480), T=96 (l=24576)
    jax.clear_caches()
    kind = devices[0].device_kind
    tpu_info.registry[kind] = lambda: tpu_info.get_tpu_info_for_chip(
        tpu_info.ChipVersion.TPU_7X, 1
    )
    tpu_info.get_tpu_info.cache_clear()
    S = jax.ShapeDtypeStruct
    for sz in (16384, 20480, 24576):
        fn_exp = jax.jit(
            jax.shard_map(
                lambda x_s, r_s: ag.small_all_gather(
                    x_s,
                    num_cores=N,
                    axis=AXIS,
                    rank=r_s,
                    hbm_operand=True,
                    mode="pairs",
                ),
                mesh=mesh8,
                in_specs=(P(AXIS), P(AXIS)),
                out_specs=P(AXIS),
                check_vma=False,
            )
        )
        exported = jax.export.export(fn_exp, platforms=["tpu"])(
            S((N * sz,), jnp.int32, sharding=sh8),
            S((N,), jnp.int32, sharding=sh8),
        )
        mlir = exported.mlir_module()
        assert f"small_all_gather_pairs_n8_l{sz}" in mlir
    result["tpu7x_export_ok"] = True
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__" and sys.argv[1:] == ["worker"]:
    _worker()
