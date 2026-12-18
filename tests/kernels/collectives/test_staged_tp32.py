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
"""Tests for kernels/collectives/staged_tp32.py.

The kernel runs in Pallas TPU interpret mode on 32 CPU devices, in a child
process (the device count is fixed when JAX starts).
"""

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from vllm_torchtpu.kernels.collectives import staged_tp32

_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"
_CHILD_TIMEOUT_S = 900
_STAGES = {
    "default": staged_tp32.DEFAULT_STAGES,
    "mesh_order": (("core",), ("x",), ("y",), ("z",)),
    "grouped": (("z",), ("x", "y"), ("core",)),
}


def _slice_devices(order: list[int]) -> list[SimpleNamespace]:
    """32 fake devices of a 2x2x4 slice; device i is physical core order[i]."""
    devices = []
    for p in order:
        chip = p // 2
        coords = (chip % 2, (chip // 2) % 2, chip // 4)
        devices.append(SimpleNamespace(coords=coords, core_on_chip=p % 2))
    return devices


def _orders() -> dict[str, list[int]]:
    return {
        "ascending": list(range(32)),
        "scrambled": [int(i) for i in np.random.default_rng(7).permutation(32)],
    }


def test_unsupported_reason():
    assert staged_tp32.unsupported_reason(_slice_devices(list(range(32)))) is None
    assert "16 devices" in staged_tp32.unsupported_reason(
        _slice_devices(list(range(16)))
    )
    flat = [
        SimpleNamespace(coords=(i // 2, 0, 0), core_on_chip=i % 2) for i in range(32)
    ]
    assert "2x2x4" in staged_tp32.unsupported_reason(flat)


def test_all_gather_fits_the_decode_buckets_only():
    ascending = tuple(range(32))
    permuted = tuple(reversed(ascending))
    assert staged_tp32.all_gather_fits((2, 8192), np.dtype("bfloat16"), permuted)
    assert staged_tp32.all_gather_fits((8, 8192), np.dtype("bfloat16"), permuted)
    assert not staged_tp32.all_gather_fits((48, 8192), np.dtype("bfloat16"), permuted)
    assert staged_tp32.all_gather_fits((48, 8192), np.dtype("bfloat16"), ascending)


@pytest.mark.parametrize("stages", list(_STAGES))
@pytest.mark.parametrize("order", list(_orders()))
def test_layout_peers_and_q(stages, order):
    """Each stage's peers share every other axis, together they cover the
    group, and the q values are a permutation."""
    st = _STAGES[stages]
    coords = staged_tp32.device_coords(_slice_devices(_orders()[order]))
    table, qs = staged_tp32.layout(coords, st)
    assert sorted(qs) == list(range(32))
    npeer = sum(staged_tp32._size(s) - 1 for s in st)
    for m, c in enumerate(coords):
        assert table[m, 0] == qs[m]
        col = 1
        for stage in st:
            g = staged_tp32._size(stage)
            peers = [int(p) for p in table[m, col : col + g - 1]]
            assert len(set(peers + [m])) == g
            for p in peers:
                assert all(coords[p][a] == c[a] for a in c if a not in stage)
                assert table[m, npeer + col + peers.index(p)] == qs[p]
            col += g - 1


def _spawn(tag: str) -> None:
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_COUNT_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}=32"]),
    )
    out = subprocess.run(
        [sys.executable or "python3", __file__, tag],
        env=env,
        capture_output=True,
        text=True,
        timeout=_CHILD_TIMEOUT_S,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
    assert "STAGED_OK" in out.stdout, out.stdout[-2000:]


def test_all_gather_interpret():
    _spawn("all_gather")


def _gather(devices, stages, x, *, table=None):
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    mesh = Mesh(np.array(jax.devices()), ("x",))
    layout_table, qs = staged_tp32.layout(staged_tp32.device_coords(devices), stages)
    table = layout_table if table is None else table
    rows = x.shape[0] // 32

    def local(t, idx, v):
        out = staged_tp32.all_gather(v, t[idx[0]], qs, stages=stages)
        return out.reshape(32 * rows, -1)

    f = jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(), P("x"), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    with pltpu.force_tpu_interpret_mode():
        out = f(jnp.asarray(table), jnp.arange(32, dtype=jnp.int32), x)
    return np.asarray(out).reshape(32, 32 * rows, -1)


def _check_all_gather_in_process() -> None:
    import jax.numpy as jnp
    import ml_dtypes

    rng = np.random.default_rng(3)
    for order in _orders().values():
        devices = _slice_devices(order)
        for stages in _STAGES.values():
            for rows in (1, 2):
                x = jnp.asarray(
                    rng.standard_normal((32 * rows, 256)), dtype=jnp.bfloat16
                )
                out = _gather(devices, stages, x)
                want = np.asarray(x)
                for m in range(32):
                    np.testing.assert_array_equal(
                        out[m].view(ml_dtypes.bfloat16), want, err_msg=f"{stages} {m}"
                    )
    # Fault: a table that sends the z stage to the wrong ring peer must not
    # reproduce the gather.
    devices = _slice_devices(list(range(32)))
    stages = staged_tp32.DEFAULT_STAGES
    table, _ = staged_tp32.layout(staged_tp32.device_coords(devices), stages)
    bad = table.copy()
    bad[:, 0] = table[:, 0][np.roll(np.arange(32), 1)]
    x = jnp.asarray(rng.standard_normal((64, 256)), dtype=jnp.bfloat16)
    out = _gather(devices, stages, x, table=bad)
    assert not np.array_equal(out[0], np.asarray(x)), "the fault was not caught"
    print("STAGED_OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["all_gather"]:
        _check_all_gather_in_process()
