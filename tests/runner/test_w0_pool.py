# SPDX-License-Identifier: Apache-2.0
"""q38 W0: the pool kernels of the shadow steps and the read-back
(kernels/q38_w0_pool.py), in interpret mode on a small int32 pool."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import q38_w0_pool as kp

PAGES, ROWS, WIDTH = 12, 16, 128


def _pool(seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(
        -(2**31), 2**31, size=(PAGES, ROWS, WIDTH), dtype=np.int64
    ).astype(np.int32)


def _f32_pool(seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((PAGES, ROWS, WIDTH), dtype=np.float32).view(np.int32)


def _i32(x):
    return jnp.asarray(np.asarray(x, dtype=np.int32))


def test_gather_copies_used_spans_and_keeps_the_rest():
    pool = _pool()
    pages, rows = [3, -1, 7, 0], [0, 0, 4, 8]
    buf0 = np.full((4, 8, WIDTH), 77, np.int32)
    out = np.asarray(
        kp.gather_spans_local(
            jnp.asarray(pool),
            jnp.asarray(buf0),
            _i32(pages),
            _i32(rows),
            span_rows=8,
            interpret=True,
        )
    )
    assert np.array_equal(out[0], pool[3, 0:8])
    assert np.all(out[1] == 77)
    assert np.array_equal(out[2], pool[7, 4:12])
    assert np.array_equal(out[3], pool[0, 8:16])


def test_swap_restores_the_pool_and_keeps_the_program_bytes():
    saved = _pool(1)
    pages, rows = np.array([2, 5, -1, 9]), np.zeros(4, np.int32)
    buf = np.zeros((4, ROWS, WIDTH), np.int32)
    buf = np.asarray(
        kp.gather_spans_local(
            jnp.asarray(saved),
            jnp.asarray(buf),
            _i32(pages),
            _i32(rows),
            span_rows=ROWS,
            interpret=True,
        )
    )
    written = saved.copy()
    for p in (2, 5, 9):
        written[p] = _pool(10 + p)[p]
    pool2, buf2 = kp.swap_spans_local(
        jnp.asarray(written),
        jnp.asarray(buf),
        _i32(pages),
        _i32(rows),
        span_rows=ROWS,
        interpret=True,
    )
    assert np.array_equal(np.asarray(pool2), saved)
    for i, p in enumerate(pages):
        if p >= 0:
            assert np.array_equal(np.asarray(buf2)[i], written[p])


def test_compare_counts_regions_and_catches_a_planted_word():
    a = _f32_pool(2)
    pages, rows = np.array([1, 4, -1]), np.zeros(3, np.int32)
    buf = np.stack([a[1], a[4], a[0]])
    regions = ((0, 8), (8, 12), (12, 16))
    clean = np.asarray(
        kp.compare_spans_local(
            jnp.asarray(a),
            jnp.asarray(buf),
            _i32(pages),
            _i32(rows),
            span_rows=ROWS,
            regions=regions,
            interpret=True,
        )
    )
    assert clean.shape == (8, kp.STAT_LANES)
    for i in range(2):
        for r in range(3):
            assert clean[i, 4 * r] == 0.0 and clean[i, 4 * r + 2] == 0.0
            assert clean[i, 4 * r + 1] > 0.0
    assert not clean[2:].any()
    bad = buf.copy()
    bad[1, 9, 5] = np.float32(bad[1, 9, 5].view(np.float32) + 1.0).view(np.int32)
    out = np.asarray(
        kp.compare_spans_local(
            jnp.asarray(a),
            jnp.asarray(bad),
            _i32(pages),
            _i32(rows),
            span_rows=ROWS,
            regions=regions,
            interpret=True,
        )
    )
    assert out[1, 4 * 1 + 2] == 1.0 and out[1, 4 * 1] == pytest.approx(1.0, rel=1e-5)
    assert out[1, 2] == 0.0 and out[1, 10] == 0.0 and out[0, 6] == 0.0
    want = kp.region_stats_np(a[4, 8:12], bad[1, 8:12])
    got = (out[1, 4], out[1, 5], out[1, 6])
    assert (
        np.isclose(want[0], got[0])
        and np.isclose(want[1], got[1])
        and want[2] == got[2]
    )


def test_compare_nan_is_unequal_and_infinite():
    a = _f32_pool(3)
    buf = a[[2]].copy()
    buf[0, 0, 0] = np.float32(np.nan).view(np.int32)
    out = np.asarray(
        kp.compare_spans_local(
            jnp.asarray(a),
            jnp.asarray(buf),
            _i32([2]),
            _i32([0]),
            span_rows=ROWS,
            regions=((0, ROWS),),
            interpret=True,
        )
    )
    assert np.isinf(out[0, 0]) and np.isinf(out[0, 1]) and out[0, 2] == 1.0


def test_checksums_match_the_host_reference_and_see_one_bit():
    pool = _pool(4)
    pages, rows = np.array([0, 6, -1]), np.array([0, 4, 0])
    out = np.asarray(
        kp.checksum_spans_local(
            jnp.asarray(pool),
            _i32(pages),
            _i32(rows),
            span_rows=8,
            width=WIDTH,
            interpret=True,
        )
    )
    assert tuple(out[0, :2]) == kp.checksum_np(pool[0, 0:8])
    assert tuple(out[1, :2]) == kp.checksum_np(pool[6, 4:12])
    assert not out[2].any()
    flipped = pool.copy()
    flipped[6, 5, 3] ^= 1
    out2 = np.asarray(
        kp.checksum_spans_local(
            jnp.asarray(flipped),
            _i32(pages),
            _i32(rows),
            span_rows=8,
            width=WIDTH,
            interpret=True,
        )
    )
    assert tuple(out2[0, :2]) == tuple(out[0, :2])
    assert tuple(out2[1, :2]) != tuple(out[1, :2])


def test_checksum_sees_two_words_swapped():
    pool = _pool(5)
    out = kp.checksum_np(pool[3, 0:2])
    sw = pool[3, 0:2].copy()
    sw[0, 0], sw[0, 1] = sw[0, 1], sw[0, 0]
    if sw[0, 0] != sw[0, 1]:
        assert kp.checksum_np(sw)[1] != out[1]
        assert kp.checksum_np(sw)[0] == out[0]


def test_compare_refuses_a_region_outside_the_span():
    with pytest.raises(ValueError):
        kp.compare_spans_local(
            jnp.zeros((2, 8, WIDTH), jnp.int32),
            jnp.zeros((1, 8, WIDTH), jnp.int32),
            _i32([0]),
            _i32([0]),
            span_rows=8,
            regions=((4, 9),),
            interpret=True,
        )


def test_copy_spans_copies_one_span_over_another():
    pool = _pool(6)
    out = np.asarray(
        kp.copy_spans_local(
            jnp.asarray(pool),
            _i32([4, -1, 2]),
            _i32([9, 3, -1]),
            span_rows=ROWS,
            width=WIDTH,
            interpret=True,
        )
    )
    want = pool.copy()
    want[9] = pool[4]
    assert np.array_equal(out, want)


def test_compare_regions_need_no_tile_alignment():
    """Regions that start and end off the 8-row tile (Compare's GDN page:
    state, conv, log, log conv inputs, rows past them not compared): a
    planted word counts in its own region only, and a change past the last
    region counts nowhere."""
    a = _f32_pool(4)
    regions = ((0, 5), (5, 11), (11, 13), (13, 15))
    bad = a[[6]].copy()
    bad[0, 12, 3] = np.float32(bad[0, 12, 3].view(np.float32) + 2.0).view(np.int32)
    bad[0, 15, 0] = np.float32(bad[0, 15, 0].view(np.float32) + 9.0).view(np.int32)
    out = np.asarray(
        kp.compare_spans_local(
            jnp.asarray(a),
            jnp.asarray(bad),
            _i32([6]),
            _i32([0]),
            span_rows=ROWS,
            regions=regions,
            interpret=True,
        )
    )
    unequal = [out[0, 4 * r + 2] for r in range(4)]
    assert unequal == [0.0, 0.0, 1.0, 0.0]
    assert out[0, 8] == pytest.approx(2.0, rel=1e-5)
    for r, (lo, hi) in enumerate(regions):
        want = kp.region_stats_np(a[6, lo:hi], bad[0, lo:hi])
        assert np.isclose(out[0, 4 * r], want[0]) and np.isclose(
            out[0, 4 * r + 1], want[1]
        )
