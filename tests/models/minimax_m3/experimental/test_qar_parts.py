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
"""qar_all_reduce v2 row parts (TPU_TP_QAR_PARTS): part selection, and the
fused call in Pallas TPU interpret mode on 8 CPU devices — 4 parts must match the default 2 parts bit for bit, agree across ranks
and stay within the int8 payload error of the exact sum."""

import os
import subprocess
import sys
import textwrap
import types

import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental.kernels.collectives import (
    qar_all_reduce as qar,
)


@pytest.mark.parametrize(
    "rows,parts,want",
    [
        (8192, 4, 4),
        (8192, 8, 8),
        (4096, 8, 8),
        (2048, 8, 4),
        (2048, 4, 4),
        (1024, 4, 2),
        (1024, 8, 2),
        (3072, 8, 4),
        (8192, 2, 2),
    ],
)
def test_parts_for(rows, parts, want):
    assert qar.parts_for(rows, parts) == want


@pytest.mark.parametrize(
    "rows,min_rows,want",
    [
        (8192, 4096, 8),
        (4096, 4096, 8),
        (3072, 4096, 2),
        (2048, 4096, 2),
        (1024, 4096, 2),
        (2048, 0, 4),
        (3072, 0, 4),
    ],
)
def test_parts_for_rows_min_rows(monkeypatch, rows, min_rows, want):
    monkeypatch.setattr(qar, "_PARTS", 8)
    monkeypatch.setattr(qar, "_PARTS_MIN_ROWS", min_rows)
    assert qar.parts_for_rows(rows) == want
    assert qar.parts_for_rows(rows, 2) == 2


def test_qar_table_only_on_four_chips_of_two_cores():
    """TPU_TP_QAR_MIN_TOKENS arms on a 4 chips x 2 cores mesh and is unused
    on any other TP mesh, which keeps the other all-reduce paths."""
    par = pytest.importorskip(
        "vllm_torchtpu.models.minimax_m3.experimental.collectives.pallas_all_reduce"
    )

    def mesh(devices):
        return types.SimpleNamespace(devices=np.array(devices, dtype=object))

    four_by_two = [
        types.SimpleNamespace(
            id=i, coords=((i // 2) % 2, i // 4, 0), core_on_chip=i % 2
        )
        for i in range(8)
    ]
    eight_chips = [
        types.SimpleNamespace(id=i, coords=(i % 4, i // 4, 0), core_on_chip=0)
        for i in range(8)
    ]
    assert par._qar_table(mesh(four_by_two), 8) is not None
    assert par._qar_table(mesh(eight_chips), 8) is None
    assert par._qar_table(mesh(four_by_two[:4]), 4) is None


_SCRIPT = textwrap.dedent("""
    import types, numpy as np, jax, jax.numpy as jnp
    from jax.sharding import Mesh, PartitionSpec as P, NamedSharding
    from jax.experimental.pallas import tpu as pltpu
    from vllm_torchtpu.models.minimax_m3.experimental.kernels.collectives import qar_all_reduce as qar
    from jax._src import tpu_info
    tpu_info.registry["cpu"] = lambda: tpu_info._get_tpu_info_impl(tpu_info.ChipVersion.TPU_7X, 2)
    qar._INTERPRET = pltpu.InterpretParams()
    devs = jax.devices()
    assert len(devs) == 8, devs
    # tpu7x 2x2x1 layout: device i = chip i // 2, core i % 2, chips x-major.
    fake = [types.SimpleNamespace(coords=((i // 2) % 2, (i // 2) // 2, 0), core_on_chip=i % 2) for i in range(8)]
    tab = qar.layout_table(fake)
    mesh = Mesh(np.array(devs), ("x",))
    sh = NamedSharding(mesh, P("x"))
    T, H = 2048, 2048
    rng = np.random.default_rng(0)
    xs = jnp.asarray(rng.standard_normal((8, T, H)) * 0.5, jnp.bfloat16)
    exact = np.asarray(xs.astype(jnp.float32), np.float64).sum(0)
    x = jax.device_put(xs.reshape(8 * T, H), sh)
    rank = jax.device_put(jnp.arange(8, dtype=jnp.int32).reshape(8, 1), sh)
    def run(nh):
        f = lambda a, r: qar.all_reduce_v2(a, r, tab, parts=nh)
        g = jax.jit(jax.shard_map(f, mesh=mesh, in_specs=(P("x"), P("x")), out_specs=P("x"), check_vma=False))
        return np.asarray(g(x, rank).astype(jnp.float32)).reshape(8, T, H)
    base = run(2)
    rel = np.linalg.norm(base[0] - exact) / np.linalg.norm(exact)
    assert rel < 0.012, rel
    assert all(np.array_equal(base[0], base[i]) for i in range(8))
    o = run(4)
    assert np.array_equal(o, base), np.abs(o - base).max()
    print("QAR_PARTS_OK rel", rel)
""")


@pytest.mark.nightly
def test_fused_parts_interpret():
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=8",
    )
    r = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=3000,
    )
    assert "QAR_PARTS_OK" in r.stdout, (r.stdout[-2000:], r.stderr[-4000:])
