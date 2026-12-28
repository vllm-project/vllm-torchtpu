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
"""The fused Pallas pack of XLA-layout staging rows, on CPU (interpret).

1. Plan: the served PP8 P geometry (8 x (16, 4, 1024) uint8, 8 x (17, 4, 128)
   uint8, 8 x (8, 128) float32 per stage, no pad) has a fused form; a row
   with pad words, DMA layouts and 16-lane-tile pages do not need to.
2. Exactness: the fused pack leaves the staging buffer byte-identical to the
   XLA pack, for 1..8 pairs, exact and padded (`pad_pairs`), with and
   without row pad; untouched rows keep their bytes; `make_fused_unpack`
   of the packed rows gives the pages back.
3. Fault controls: a dropped interleave, a broken lane transpose and a
   skipped row pad are each caught.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import staging_pack as sp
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
    return out


def _layout(geoms, nb=NB, rows=ROWS, dma=False):
    pools = tuple(
        rs.PoolGeometry(shape=s, dtype=d, itemsize=jnp.dtype(d).itemsize)
        for s, d in geoms
    )
    return rs.StagingLayout(num_blocks=nb, rows=rows, pools=pools, dma=dma)


def _pools(geoms, seed):
    """Any byte in uint8, normal floats in f32 (as a model holds them)."""
    rng = np.random.default_rng(seed)
    out = []
    for shape, dtype in geoms:
        if dtype == "uint8":
            out.append(jnp.asarray(rng.integers(0, 256, shape, dtype=np.uint8)))
            continue
        x = rng.standard_normal(shape).astype(np.float32)
        out.append(jnp.asarray(np.sign(x + 1e-9) * np.clip(np.abs(x), 0.02, 400.0)))
    return out


def _staging(layout, seed):
    """Random bytes, so a row or pad the pack must not touch (or must zero)
    shows."""
    rng = np.random.default_rng(seed)
    return jnp.asarray(rng.integers(-128, 128, layout.staging_shape, dtype=np.int8))


def _bytes(x) -> np.ndarray:
    return np.asarray(x).view(np.uint8)


def _pack(layout, staging, pools, rows, blocks, fused=True):
    r, b = jnp.asarray(rows, jnp.int32), jnp.asarray(blocks, jnp.int32)
    if fused:
        return sp.make_fused_pack(layout, interpret=True)(staging, pools, b, r)
    return rs.make_pack_fn(layout)(staging, pools, b, r)


@pytest.fixture(scope="module", params=[8, 2], ids=["served-no-pad", "pad"])
def setup(request):
    geoms = _geoms(NB, request.param)
    layout = _layout(geoms)
    return geoms, layout, _pools(geoms, 1), _staging(layout, 2)


def test_plan_served_geometry():
    layout = _layout(_geoms(64, 8), nb=64, rows=8192)
    assert layout.row_bytes == layout.payload_bytes == 626688
    plan = sp.plan_fused_pack(layout)
    assert plan is not None
    assert [p.kind for p in plan] == ["xpose", "word", "lane"] * 8


def test_plan_rejects():
    ok = _geoms(NB, 1)
    assert sp.plan_fused_pack(_layout(ok, dma=True)) is None
    assert sp.plan_fused_pack(_layout(ok + [((NB, 1, 4, 2048), "uint8")])) is None


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("padded", [False, True])
def test_fused_matches_xla(setup, n, padded):
    geoms, layout, pools, staging = setup
    rng = np.random.default_rng(100 + n)
    rows = [int(r) for r in rng.permutation(ROWS)[:n]]
    blocks = [int(b) for b in rng.permutation(NB)[:n]]
    if padded:
        rows, blocks = rs.pad_pairs(rows, blocks)
    want = _pack(layout, staging, pools, rows, blocks, fused=False)
    got = _pack(layout, staging, pools, rows, blocks)
    assert np.array_equal(_bytes(want), _bytes(got))
    keep = sorted(set(range(ROWS)) - set(rows))
    assert np.array_equal(_bytes(got)[keep], _bytes(staging)[keep])
    # The fused unpack of the packed rows gives every page back.
    dst = _pools(geoms, 7)
    back = su.make_fused_unpack(layout, interpret=True)(
        dst, got, jnp.asarray(rows, jnp.int32), jnp.asarray(blocks, jnp.int32)
    )
    for src, out in zip(pools, back):
        assert np.array_equal(_bytes(src)[blocks], _bytes(out)[blocks])


def _bad(setup, rows=(3, 0, 6), blocks=(4, 8, 1)):
    """The staging bytes where the fused pack differs from the XLA pack."""
    geoms, layout, pools, staging = setup
    want = _pack(layout, staging, pools, list(rows), list(blocks), fused=False)
    got = _pack(layout, staging, pools, list(rows), list(blocks))
    return _bytes(want) != _bytes(got)


def test_fault_interleave_caught(setup, monkeypatch):
    monkeypatch.setattr(sp, "_interleave_xk8", lambda x, *masks: x)
    assert _bad(setup).any()


def test_fault_lane_transpose_caught(setup, monkeypatch):
    # Bytes 0 and 1 of each staging word swapped: 32-bit pages come out wrong.
    good = sp._lane_plane
    monkeypatch.setattr(sp, "_lane_plane", lambda t, j: good(t, j ^ (j < 2)))
    assert _bad(setup).any()


def test_fault_row_pad_skipped_caught(monkeypatch):
    geoms = _geoms(NB, 2)
    layout = _layout(geoms)
    assert layout.row_bytes > layout.payload_bytes
    setup = (geoms, layout, _pools(geoms, 1), _staging(layout, 2))
    first, _ = sp._pad_words(layout, sp.plan_fused_pack(layout))
    monkeypatch.setattr(sp, "_pad_words", lambda layout, plan: (first, 0))
    assert _bad(setup).any()


def test_knob_default_off(monkeypatch):
    monkeypatch.setattr(rs, "_STAGING_FUSED_PACK", False)
    layout = _layout(_geoms(NB, 1))
    assert rs._fused_pack_fn(layout) is None
    rs.set_staging_fused_pack(True)
    assert rs._fused_pack_fn(layout) is not None
    assert rs._fused_pack_fn(_layout(_geoms(NB, 1), dma=True)) is None
