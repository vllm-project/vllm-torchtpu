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
        got_btb = np.asarray(jax.block_until_ready(fn_btb(x_btb, r_btb))).reshape(
            N, -1
        )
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
