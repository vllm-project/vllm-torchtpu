# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill attention phases: the host plan of the window rows and the
record ids on CPU; on a TPU host the phases against the stock kernels on the
same inputs (``qa_rope``, ``qb_rope``, ``csa2``, the fused output
projection, ``shifted_post_pre_rms``)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_attn as pa
from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_core as pc
from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_gather as pg
from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_swa as ps

from . import prefill_cases as cases


@pytest.fixture
def tpu():
    if jax.devices()[0].platform != "tpu":
        pytest.skip("the stock oracles are TPU kernels")


def _pieces(rows, kind, prefix=8192):
    return cases.sublayer_pieces(rows, prefix, kind)


@pytest.mark.cpu_test
@pytest.mark.parametrize("rows", [64, 128, 256])
@pytest.mark.parametrize("kind", ["single", "replay", "packed"])
def test_plan_places_every_visible_key(rows, kind):
    """Every own row, halo row and pool row lands at its position's region
    row inside the buffer; every tile's anchor row is a whole row tile and
    its window stays inside the buffer; each piece's visible rows are written
    by exactly the rank holding its last row."""
    pieces = _pieces(rows, kind)
    spec = ps.SwaSpec(rows)
    writers = {}
    for rank in range(8):
        meta, tiles, layout = ps.plan(pieces, rank, rows)
        kvw_row = meta[:rows]
        halo = meta[rows : rows + ps.HALO]
        segs = meta[rows + ps.HALO : rows + ps.HALO + ps.SEGMENTS * ps.SEG_FIELDS]
        o0 = rows + ps.HALO + ps.SEGMENTS * ps.SEG_FIELDS
        outs = meta[o0 : o0 + ps.PIECES * ps.OUT_FIELDS].reshape(-1, 4)
        assert meta[-2] == len(pieces) and meta[-1] == (outs[:, 0] >= 0).sum()
        positions, piece = layout["positions"], layout["piece"]
        assert (kvw_row[piece < 0] == -1).all()
        for t in np.nonzero(piece >= 0)[0]:
            region = kvw_row[t] - positions[t]
            assert region % 8 == 0
            assert 0 <= kvw_row[t] < spec.kvw_rows
        assert ((halo == -1) | ((halo >= 0) & (halo < spec.kvw_rows))).all()
        if rank == 0:
            assert (halo == -1).all()
        tiles = tiles.reshape(-1, pc.TILE_FIELDS)
        for k, (row, anchor, left, right, p0, *_) in enumerate(tiles):
            assert row % 8 == 0 and anchor % 64 == 0
            assert row >= 0 and row + pc.SPAN <= spec.kvw_rows
            if right > left:
                assert left >= anchor and right <= anchor + pc.SPAN
        segs = segs.reshape(ps.SEGMENTS, ps.SEG_FIELDS)
        for lo, hi, first, *_ in segs:
            if hi > lo:
                assert first % 64 == 0 and first <= lo and hi - first <= 3 * 64
        for k, start, lo, end in outs:
            if k >= 0:
                assert k not in writers
                writers[k] = rank
                assert end - lo <= 127
    assert sorted(writers) == list(range(len(pieces)))


@pytest.mark.cpu_test
def test_physical_ids_two_sources():
    page = 128
    sel = np.full((3, 512), -1, np.int32)
    sel[0, :5] = [0, 1, 129, 300, 301]
    sel[1, :2] = [7, 300]
    count = np.array([5, 2, 0], np.int32)
    split = np.array([3, 1, 0], np.int32)
    piece = np.array([0, 0, -1], np.int32)
    tables = np.array([[4, 9, 2]], np.int32)
    shift = np.array([290], np.int32)
    ids = np.asarray(
        pg.physical_ids(
            jnp.asarray(sel),
            jnp.asarray(count),
            jnp.asarray(split),
            jnp.asarray(piece),
            jnp.asarray(tables),
            jnp.asarray(shift),
            page=page,
            pool_records=1000,
        )
    )
    assert ids[0, :5].tolist() == [4 * 128, 4 * 128 + 1, 9 * 128 + 1, 1010, 1011]
    assert (ids[0, 5:] == -1).all()
    assert ids[1, :2].tolist() == [4 * 128 + 7, 1010]
    assert (ids[2] == -1).all()


@pytest.mark.parametrize("has_main", [True, False])
@pytest.mark.parametrize("kind", ["single", "replay", "multi"])
def test_core_matches_stock_csa2(tpu, has_main, kind):
    rows = 64
    case = cases.core_case(rows, 8192, kind)
    kvw, tiles = cases.core_kvw(case)
    f = pc.core_call(pc.CoreSpec(rows=rows, has_main=has_main))
    out = f(
        jnp.array([1, 0], jnp.int32),
        tiles,
        jnp.asarray(case["counts"]),
        case["q"],
        case["words"],
        case["scales"][:, None, :],
        kvw,
        case["rope"],
        case["sink"][:, None],
    )
    got = np.asarray(out.astype(jnp.float32))
    want = cases.core_stock(case, has_main)
    assert np.abs(want).max() > 0
    np.testing.assert_array_equal(got, want)


@pytest.mark.cpu_test
def test_physical_ids_random_tables():
    """The compare-select page lookup against direct numpy indexing."""
    rng = np.random.default_rng(0)
    rows, pieces, columns, page, pool_records = 48, 3, 40, 128, 50_000
    tables = rng.integers(1, 300, (pieces, columns)).astype(np.int32)
    piece = rng.integers(-1, pieces, rows).astype(np.int32)
    shift = rng.integers(0, 2000, pieces).astype(np.int32)
    count = rng.integers(0, 513, rows).astype(np.int32)
    split = np.minimum(rng.integers(0, 513, rows), count).astype(np.int32)
    sel = np.sort(rng.integers(0, columns * page, (rows, 512)), axis=1).astype(np.int32)
    sel = np.where(np.arange(512)[None, :] < count[:, None], sel, -1)
    ids = np.asarray(
        pg.physical_ids(
            jnp.asarray(sel),
            jnp.asarray(count),
            jnp.asarray(split),
            jnp.asarray(piece),
            jnp.asarray(tables),
            jnp.asarray(shift),
            page=page,
            pool_records=pool_records,
        )
    )
    for t in range(rows):
        for j in range(512):
            if piece[t] < 0 or j >= count[t]:
                want = -1
            elif j < split[t]:
                i = sel[t, j]
                want = tables[piece[t], i // page] * page + i % page
            else:
                want = pool_records + sel[t, j] - shift[piece[t]]
            assert ids[t, j] == want, (t, j)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "bq,kind",
    [(b, k) for b in (6, 8) for k in ("single", "replay", "packed")]
    + [(b, k) for b in (6, 16) for k in ("one", "decoder")],
)
def test_tiles_are_the_stock_tiles(bq, kind):
    """Every row of every stripe (or of a decoder block) is written by exactly
    one tile; a tile's own rows lie in one stock tile (``bq`` rows from the
    piece's first row) and carry that tile's window anchor; a whole tile's
    rows are all its own."""
    if kind in ("one", "decoder"):
        rows, ranks = 512, 1
        pieces = cases.decoder_pieces(rows, 8192, "one" if kind == "one" else "packed")
    else:
        rows, ranks = 64, 8
        pieces = _pieces(rows, kind)
    for rank in range(ranks):
        _, tiles, layout = ps.plan(pieces, rank, rows, bq)
        tiles = tiles.reshape(-1, pc.TILE_FIELDS)
        assert tiles.shape[0] == pc.tile_count(rows, bq)
        writer = np.full((rows,), -1)
        positions, piece_of = layout["positions"], layout["piece"]
        for k, fields in enumerate(tiles):
            _, anchor, left, right, p_read, read, first, last, whole = fields
            if 16 % bq == 0:  # fixed tiles k * bq
                read, first, last = k * bq, 0, bq
            assert 0 <= read <= rows - bq
            own = range(read + first, read + last)
            for t in own:
                assert writer[t] < 0
                writer[t] = k
            if whole:
                assert (first, last) == (0, bq)
            active = [t for t in own if piece_of[t] >= 0]
            if not active:
                continue
            k_ = {int(piece_of[t]) for t in active}
            assert len(k_) == 1
            pc_ = pieces[k_.pop()]
            stock = {(int(positions[t]) - pc_.first) // bq for t in active}
            assert len(stock) == 1
            p_tile = pc_.first + stock.pop() * bq
            assert anchor == max(0, p_tile - 127) // 64 * 64
            assert p_read + (active[0] - read) == positions[active[0]]
            assert right == positions[active[-1]] + 1
        assert (writer >= 0).all()


@pytest.mark.cpu_test
@pytest.mark.parametrize("rows", [64, 128, 256, 512, 1024])
@pytest.mark.parametrize("tile", [128, 256])
def test_qa_runs_in_two_or_more_tiles(rows, tile):
    """The norms of a tile read the product an earlier loop step stored."""
    spec = pa.ProjSpec(rows=rows, tile=tile)
    assert spec.qa_tiles >= 2
    assert spec.qa_tiles * spec.qa_rows == rows


@pytest.mark.cpu_test
def test_qa_rejects_a_single_tile():
    with pytest.raises(ValueError, match="two or more"):
        pa.ProjSpec(rows=32)


@pytest.mark.parametrize("rows", [64, 128, 256])
def test_qa_stripe_matches_the_stock_window(tpu, rows):
    """The Q-A|KV rows of every stripe size against one stock call over the
    whole window (a stripe in one tile differs in a few rows of thousands)."""
    from jax import lax

    from vllm_torchtpu.kernels.attention_preprocessing.qa_rope import (
        fused_qa_kv_norm_rope,
    )

    window = 8192
    keys = jax.random.split(jax.random.PRNGKey(5), 4)
    x = (jax.random.normal(keys[0], (window, 5120)) * 3).astype(jnp.bfloat16)
    weight = jax.random.normal(keys[1], (5120, 1792)) * 24
    weight = weight.astype(jnp.float8_e4m3fn)
    scale = jax.random.uniform(keys[2], (1792,), minval=2.0**-10, maxval=2.0**-9)
    gamma = jax.random.uniform(keys[3], (1792,), minval=0.5, maxval=1.5)
    gamma = gamma.astype(jnp.bfloat16)
    rope = jnp.zeros((window, 64), jnp.float32).at[:, :32].set(1.0)
    packed = pa.pack_qa(*map(np.asarray, (weight, scale, gamma[:1280], gamma[1280:])))
    qa = {k: jnp.asarray(v)[None] for k, v in packed.items()}
    call = pa.qa_call(pa.ProjSpec(rows=rows, tile=128), 1)
    parts = [
        call(
            jnp.array([1, 0], jnp.int32),
            x[i : i + rows],
            rope[i : i + rows],
            qa["qa_w"],
            qa["qa_s"],
            qa["qa_g"],
        )[:2]
        for i in range(0, window, rows)
    ]
    want = fused_qa_kv_norm_rope(
        x, weight, scale, gamma[:1280], gamma[1280:], rope, eps=1e-20
    )

    def bits(a):
        return np.asarray(lax.bitcast_convert_type(a.astype(jnp.bfloat16), jnp.uint16))

    for k in range(2):
        got = np.concatenate([bits(p[k]) for p in parts])
        assert not (got != bits(want[k])).any(axis=1).sum()
