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
"""The fused Pallas unpack of XLA-layout staging rows, on CPU (interpret).

1. Plan: the served D geometry (60 x (16, 4, 1024) uint8, 60 x (17, 4, 128)
   uint8, 60 x (8, 128) float32, 5 x (128, 2, 4, 128) fp8 per rank) has a
   fused form; DMA layouts and unsupported pages do not.
2. Exactness: the fused unpack leaves every KV array byte-identical to the
   XLA unpack, for 1..8 pairs, exact and padded (`pad_pairs`), and every
   landed page equals its staging row's bytes (a NumPy byte oracle that
   does not use either program). Untouched blocks keep their bytes.
3. Fault controls: a broken byte transpose, a broken lane transpose and a
   shifted destination block are each caught.
"""

import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from vllm_torchtpu.kernels import staging_unpack as su
from vllm_torchtpu.offload import raiden_staging as rs

NB = 9
ROWS = 8


def _geoms(nb: int, layers: int) -> list[tuple[tuple[int, ...], str]]:
    out = []
    for _ in range(layers):
        out += [
            ((nb, 16, 4, 1024), "uint8"),
            ((nb, 17, 4, 128), "uint8"),
            ((nb, 8, 128), "float32"),
        ]
    out.append(((nb, 8, 2, 4, 128), "float8_e4m3fn"))
    return out


def _layout(geoms, nb=NB, rows=ROWS, dma=False):
    pools = tuple(
        rs.PoolGeometry(shape=s, dtype=d, itemsize=jnp.dtype(d).itemsize)
        for s, d in geoms
    )
    return rs.StagingLayout(num_blocks=nb, rows=rows, pools=pools, dma=dma)


def _valid_pools(geoms, seed):
    """Values a model holds: any byte in uint8, normal floats in f32 / fp8
    (an XLA program may flush subnormals or canonicalize NaNs)."""
    rng = np.random.default_rng(seed)
    out = []
    for shape, dtype in geoms:
        if dtype == "uint8":
            out.append(jnp.asarray(rng.integers(0, 256, shape, dtype=np.uint8)))
            continue
        x = rng.standard_normal(shape).astype(np.float32)
        x = np.sign(x + 1e-9) * np.clip(np.abs(x), 0.02, 400.0)
        if dtype == "float8_e4m3fn":
            x = x.astype(ml_dtypes.float8_e4m3fn)
        out.append(jnp.asarray(x.astype(np.float32) if dtype == "float32" else x))
    return out


def _staging(layout, geoms, seed):
    src = _valid_pools(geoms, seed)
    stg = jnp.zeros(layout.staging_shape, jnp.int8)
    rows = jnp.arange(layout.rows, dtype=jnp.int32)
    blocks = (rows * 5 + 2) % layout.num_blocks
    return rs.make_pack_fn(layout)(stg, src, blocks, rows)


def _host_bytes(x) -> np.ndarray:
    return np.asarray(x).view(np.uint8).reshape(-1)


def _same(a, b) -> list[int]:
    return [
        i
        for i, (x, y) in enumerate(zip(a, b))
        if not np.array_equal(_host_bytes(x), _host_bytes(y))
    ]


@pytest.fixture(scope="module")
def setup():
    geoms = _geoms(NB, 2)
    layout = _layout(geoms)
    return geoms, layout, _staging(layout, geoms, 1)


def test_plan_served_geometry():
    geoms = []
    for _ in range(60):
        geoms += [
            ((64, 16, 4, 1024), "uint8"),
            ((64, 17, 4, 128), "uint8"),
            ((64, 8, 128), "float32"),
        ]
    geoms += [((64, 128, 2, 4, 128), "float8_e4m3fn")] * 5
    layout = _layout(geoms, nb=64, rows=1024)
    assert layout.row_bytes == 5357568
    plan = su.plan_fused_unpack(layout)
    assert plan is not None
    kinds = [p.kind for p in plan]
    assert kinds.count("word") == 65
    assert kinds.count("xpose") == 60
    assert kinds.count("lane") == 60
    assert all(
        p.word * su.WORD_ROW_BYTES == off for p, off in zip(plan, layout.offsets)
    )


def test_plan_rejects():
    ok = _geoms(NB, 1)
    assert su.plan_fused_unpack(_layout(ok, dma=True)) is None
    # A bf16 page and a 1-byte page of 4 x 256 lanes have no fused form.
    assert su.plan_fused_unpack(_layout(ok + [((NB, 8, 128), "bfloat16")])) is None
    assert su.plan_fused_unpack(_layout(ok + [((NB, 2, 4, 256), "uint8")])) is None
    # A page that does not start on a 512-byte word row.
    assert su.plan_fused_unpack(_layout([((NB, 1, 128), "uint8")] + ok)) is None


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("padded", [False, True])
def test_fused_matches_xla_and_bytes(setup, n, padded):
    geoms, layout, staging = setup
    rng = np.random.default_rng(100 + n)
    rows = [int(r) for r in rng.permutation(ROWS)[:n]]
    blocks = [int(b) for b in rng.permutation(NB)[:n]]
    if padded:
        rows, blocks = rs.pad_pairs(rows, blocks)
    r, b = jnp.asarray(rows, jnp.int32), jnp.asarray(blocks, jnp.int32)
    dst = _valid_pools(geoms, 7)
    want = rs.make_unpack_fn(layout)(dst, staging, r, b)
    got = su.make_fused_unpack(layout, interpret=True)(dst, staging, r, b)
    assert _same(want, got) == []
    # Byte oracle: page `blocks[i]` of every array == its row's bytes.
    stg = _host_bytes(staging).reshape(ROWS, layout.row_bytes)
    for pool, off, page in zip(got, layout.offsets, layout.page_bytes):
        host = _host_bytes(pool).reshape(NB, page)
        for row, blk in zip(rows, blocks):
            assert np.array_equal(host[blk], stg[row, off : off + page])
    # Untouched blocks keep their bytes.
    keep = sorted(set(range(NB)) - set(blocks))
    for before, after, page in zip(dst, got, layout.page_bytes):
        assert np.array_equal(
            _host_bytes(before).reshape(NB, page)[keep],
            _host_bytes(after).reshape(NB, page)[keep],
        )


def _run_fused(layout, staging, dst, rows, blocks):
    r, b = jnp.asarray(rows, jnp.int32), jnp.asarray(blocks, jnp.int32)
    return su.make_fused_unpack(layout, interpret=True)(dst, staging, r, b)


def test_fault_byte_transpose_caught(setup, monkeypatch):
    geoms, layout, staging = setup
    rows, blocks = [3, 0, 6], [4, 8, 1]
    dst = _valid_pools(geoms, 7)
    want = rs.make_unpack_fn(layout)(
        dst, staging, jnp.asarray(rows), jnp.asarray(blocks)
    )
    good = su._byte_transpose4
    monkeypatch.setattr(su, "_byte_transpose4", lambda x: good(x) ^ (x & jnp.uint32(1)))
    got = _run_fused(layout, staging, dst, rows, blocks)
    bad = _same(want, got)
    assert bad and all(layout.pools[i].shape[-1] == 1024 for i in bad)


def test_fault_lane_transpose_caught(setup, monkeypatch):
    geoms, layout, staging = setup
    rows, blocks = [2, 5], [0, 7]
    dst = _valid_pools(geoms, 7)
    want = rs.make_unpack_fn(layout)(
        dst, staging, jnp.asarray(rows), jnp.asarray(blocks)
    )
    # Swap two byte planes of the lane transpose: 32-bit pages come out wrong.
    real = su.make_fused_unpack

    def broken(layout, interpret=False):
        orig = jnp.concatenate

        def swapped(parts, axis=0):
            if len(parts) == 4:
                parts = [parts[1], parts[0], parts[2], parts[3]]
            return orig(parts, axis=axis)

        fn = real(layout, interpret=interpret)

        def call(*a):
            monkeypatch.setattr(jnp, "concatenate", swapped)
            try:
                return fn(*a)
            finally:
                monkeypatch.setattr(jnp, "concatenate", orig)

        return call

    got = broken(layout, interpret=True)(
        dst, staging, jnp.asarray(rows, jnp.int32), jnp.asarray(blocks, jnp.int32)
    )
    bad = _same(want, got)
    assert bad and all(layout.pools[i].dtype == "float32" for i in bad)


def test_fault_shifted_block_caught(setup):
    geoms, layout, staging = setup
    rows, blocks = [1, 4], [2, 5]
    dst = _valid_pools(geoms, 7)
    want = rs.make_unpack_fn(layout)(
        dst, staging, jnp.asarray(rows), jnp.asarray(blocks)
    )
    got = _run_fused(layout, staging, dst, rows, [2, 6])
    assert len(_same(want, got)) == len(geoms)


def test_knob_default_off(monkeypatch):
    monkeypatch.setattr(rs, "_STAGING_FUSED_UNPACK", False)
    layout = _layout(_geoms(NB, 1))
    assert rs.staging_fused_unpack() is False
    assert rs._fused_unpack_fn(layout) is None
    rs.set_staging_fused_unpack(True)
    assert rs._fused_unpack_fn(layout) is not None
    assert rs._fused_unpack_fn(_layout(_geoms(NB, 1), dma=True)) is None
