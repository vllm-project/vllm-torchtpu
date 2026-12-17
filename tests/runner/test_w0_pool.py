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


def _bytes_pool(seed=0, pages=PAGES, rows=ROWS):
    """A pool of e4m3fn codes without NaN (low seven bits below 0x7F)."""
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, size=(pages, rows, WIDTH, 4), dtype=np.int64)
    b = np.where((b & 0x7F) == 0x7F, b - 1, b)
    words = b[..., 0] | b[..., 1] << 8 | b[..., 2] << 16 | b[..., 3] << 24
    return ((words + 2**31) % 2**32 - 2**31).astype(np.int32)


def _set_byte(words, idx, plane, value):
    w = int(words[idx]) & 0xFFFFFFFF
    w = (w & ~(0xFF << (8 * plane))) | (value << (8 * plane))
    words[idx] = np.int32(w - 2**32 if w >= 2**31 else w)


def test_compare_planes_counts_code_steps_per_byte_plane():
    """One-row spans of paired KV rows: a byte three codes off in plane 2
    (the odd ordinal's K), a byte of opposite sign in plane 1, a NaN byte in
    plane 3; plane 0 untouched. Each counts in its own plane only."""
    a = _bytes_pool(5)
    pages, rows = np.array([2, 9, -1]), np.array([3, 15, 0])
    buf = np.stack([a[2, 3:4], a[9, 15:16], a[0, 0:1]]).copy()
    b = buf.copy()
    old = (int(b[0, 0, 7]) >> 16) & 0xFF
    new = (old & 0x80) | (
        ((old & 0x7F) + 3) % 0x7F if (old & 0x7F) < 0x7C else (old & 0x7F) - 3
    )
    _set_byte(b, (0, 0, 7), 2, new)
    _set_byte(a, (9, 15, 1), 1, 0x05)
    _set_byte(b, (1, 0, 1), 1, 0x83)
    _set_byte(b, (1, 0, 9), 3, 0x7F)
    out = np.asarray(
        kp.compare_planes_local(
            jnp.asarray(a),
            jnp.asarray(b),
            _i32(pages),
            _i32(rows),
            span_rows=1,
            planes=(0, 1, 2, 3),
            interpret=True,
        )
    )
    assert out.shape == (8, kp.STAT_LANES)
    assert out[0, 8:12].tolist() == [3.0, 1.0, 0.0, 0.0]
    assert out[0, 0:4].tolist() == [0.0] * 4 and out[0, 4:8].tolist() == [0.0] * 4
    assert out[1, 4:8].tolist() == [8.0, 1.0, 0.0, 0.0]  # 0x05 against 0x83: 5 + 3
    assert out[1, 12:16].tolist() == [kp.NAN_STEPS, 1.0, 1.0, 0.0]
    assert not out[2:].any()
    for i, (pg, r) in enumerate(((2, 3), (9, 15))):
        for k in range(4):
            want = kp.plane_stats_np(a[pg, r : r + 1], b[i], k)
            assert tuple(out[i, 4 * k : 4 * k + 4].astype(int)) == want


def test_compare_planes_counts_bytes_one_code_apart():
    a = _bytes_pool(6)
    b = a[[4], 0:1].copy()
    for lane in (0, 3, 9):
        old = (int(b[0, 0, lane]) >> 8) & 0xFF
        mag = old & 0x7F
        _set_byte(
            b, (0, 0, lane), 1, (old & 0x80) | (mag + 1 if mag < 0x7E else mag - 1)
        )
    out = np.asarray(
        kp.compare_planes_local(
            jnp.asarray(a),
            jnp.asarray(b),
            _i32([4]),
            _i32([0]),
            span_rows=1,
            planes=(1,),
            interpret=True,
        )
    )
    assert out[0, 0:4].tolist() == [1.0, 3.0, 0.0, 3.0]


def _bf16_words(x):
    """int32 words of bf16 values [rows, 2 * words] (pairs low, high)."""
    b = (np.asarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint32)
    b = b.reshape(b.shape[0], -1, 2)
    return (b[..., 0] | (b[..., 1] << 16)).view(np.int32)


def test_compare_rows_bounds_a_wrong_owner_and_a_shifted_ring_not_rounding():
    """Ruling 141 L672's unit controls: a key block of another owner and a ring
    one row off read a row-norm ratio near 1.4 and fail the 1/8 bound;
    one-step bf16 rounding reads under 0.01 and passes; the stats equal the
    host reference."""
    from vllm_torchtpu.runner import w0_check

    rng = np.random.default_rng(3)
    keys = (rng.standard_normal((2, 8, 256)) * 0.3).astype(np.float32)
    ring = (rng.standard_normal((3, 512)) * 0.5).astype(np.float32)
    stock = np.zeros((4, 16, 256), np.int32)
    stock[0, :8, :128] = _bf16_words(keys[0])
    stock[1, :2] = _bf16_words(ring[:2])
    stock[1, 2, :16] = np.arange(16)
    key_spec = (("bf16", 128),) * 8
    ring_spec = (("bf16", 256), ("bf16", 256), ("int", 256))

    def check(w0, page, row_spec, kinds):
        n = len(row_spec)
        buf = w0[page : page + 1, :n].copy()
        out = kp.compare_rows_local(
            jnp.asarray(stock),
            jnp.asarray(buf),
            jnp.asarray(np.array([page], np.int32)),
            jnp.asarray(np.array([0], np.int32)),
            span_rows=n,
            row_spec=row_spec,
            interpret=True,
        )
        st = np.asarray(out)
        for r, (k, w) in enumerate(row_spec):
            want = kp.row_stats_np(stock[page, r], buf[0, r], k, w)
            assert st[0, 4 * r : 4 * r + 4] == pytest.approx(want, rel=1e-5)
        return w0_check.row_norm_errors(st, np.array([0]), 1, kinds)

    # Rounding: every element one bf16 step off.
    w0 = stock.copy()
    w0[0, :8, :128] += 1
    planes, fails = check(w0, 0, key_spec, ("bf16",) * 8)
    assert not fails and 0 < planes["0.bf16"]["max"] < 0.01
    # A key block of another owner (other keys).
    w0 = stock.copy()
    w0[0, :8, :128] = _bf16_words(keys[1])
    planes, fails = check(w0, 0, key_spec, ("bf16",) * 8)
    assert planes["0.bf16"]["max"] > 1.0 and any("row norm ratio" in f for f in fails)
    # A ring one row off: rows 0-1 hold rows 1-2 of the keys.
    w0 = stock.copy()
    w0[1, :2] = _bf16_words(ring[1:3])
    planes, fails = check(w0, 1, ring_spec, ("bf16", "bf16", "int"))
    assert planes["0.bf16"]["max"] > 1.0 and any("0.bf16: row norm" in f for f in fails)
    assert planes["0.int"] == {"rows": 1, "bit_equal": 1}
    # A tag off and a NaN key.
    w0 = stock.copy()
    w0[1, 2, 3] += 1
    _, fails = check(w0, 1, ring_spec, ("bf16", "bf16", "int"))
    assert fails == ["0.int: 1 unequal words, exact"]
    w0 = stock.copy()
    w0[0, 0, 0] = (w0[0, 0, 0] & ~0xFFFF) | 0x7FC0
    _, fails = check(w0, 0, key_spec, ("bf16",) * 8)
    assert fails == ["0.bf16: 1 non-finite elements"]


@pytest.mark.parametrize("n_out", [1, 2])
def test_sharded_ops_carry_the_signature_jax_op_reads(n_out):
    """torch_tpu's jax_op builds the op's schema from the function's
    annotations and refuses ``*args`` ("Missing argument type annotation",
    resource gate B a TPU run): the pool programs take ``n_in`` annotated
    arrays and return one array or a tuple of ``n_out``."""
    import inspect

    import jax
    from jax.sharding import Mesh

    def local(a, b, c, *, k):
        return (a + b + c) * k if n_out == 1 else (a + k, b + c)

    mesh = Mesh(np.array(jax.devices()[:1]), ("ep",))
    fn = kp.sharded(local, mesh, "ep", 3, n_out, k=2)
    sig = inspect.signature(fn)
    assert [p.annotation for p in sig.parameters.values()] == [jax.Array] * 3
    want = jax.Array if n_out == 1 else tuple[(jax.Array,) * n_out]
    assert sig.return_annotation == want
    pallas = pytest.importorskip("torch_tpu._internal.pallas.pallas")
    pallas._verify_signature(sig)
    x = jnp.arange(4, dtype=jnp.float32)
    got = fn(x, x, x)
    ref = local(x, x, x, k=2)
    for g, r in zip(got if n_out > 1 else [got], ref if n_out > 1 else [ref]):
        np.testing.assert_array_equal(np.asarray(g), np.asarray(r))


def test_pool_ops_donate_the_operands_their_kernels_write():
    """Each pool kernel's in-place operands (its input_output_aliases: the
    gather's buffer, the swap's pool and buffer, the copy's pool) are donated
    by the op w0_step builds over it; a read-only kernel donates nothing
    (resource gate B a TPU run: the swap copied the 54 GiB pool, HBM
    temporaries 110.19G of 94.74G)."""
    import inspect

    from vllm_torchtpu.runner import w0_step

    assert w0_step.pool_op_donates(kp.gather_spans_local) == (1,)
    assert w0_step.pool_op_donates(kp.swap_spans_local) == (0, 1)
    assert w0_step.pool_op_donates(kp.copy_spans_local) == (0,)
    for fn in (
        kp.compare_spans_local,
        kp.compare_planes_local,
        kp.checksum_spans_local,
    ):
        assert w0_step.pool_op_donates(fn) is None
    # Every kernel that aliases an operand is in the table.
    for name, fn in vars(kp).items():
        if name.endswith("_local") and callable(fn):
            aliases = "input_output_aliases" in inspect.getsource(fn)
            assert aliases == (w0_step.pool_op_donates(fn) is not None), name
