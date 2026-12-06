# SPDX-License-Identifier: Apache-2.0
"""q38 W0: the shadow step's compare and its planted failure, the read-back
on a small pool, and the executable hash (runner/w0_check.py with the pool
kernels of kernels/q38_w0_pool.py in interpret mode)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import q38_w0_pool as kp
from vllm_torchtpu.runner import w0_check as wc

PAGES, ROWS, WIDTH = 16, 16, 128
REGIONS = ((0, 8), (8, 10), (10, 16))
BOUNDS = (1.85e-4, 3.13e-3, 3.13e-3)


def _i32(x):
    return jnp.asarray(np.asarray(x, dtype=np.int32))


def _state_pool(seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((PAGES, ROWS, WIDTH)).astype(np.float32).view(np.int32)


def _shadow_written(stock_noise=0.0, plant=False, seed=0):
    """The written-bytes path of a shadow step on a small pool: save the
    write set, the program writes its pages, swap (program bytes out, pool
    restored), the stock program writes the same pages, compare."""
    rng = np.random.default_rng(seed)
    pool = _state_pool(seed)
    spans = np.array([3, 7, 11, -1, -1], np.int32)
    rows = np.zeros_like(spans)
    used = spans[spans >= 0]
    buf = np.zeros((len(spans), ROWS, WIDTH), np.int32)
    buf = np.asarray(
        kp.gather_spans_local(
            jnp.asarray(pool),
            jnp.asarray(buf),
            _i32(spans),
            _i32(rows),
            span_rows=ROWS,
            interpret=True,
        )
    )
    saved = pool.copy()
    stock_bytes = {
        int(p): rng.standard_normal((ROWS, WIDTH)).astype(np.float32) for p in used
    }
    program = pool.copy()
    for p in used:
        vals = stock_bytes[int(p)] * (1 + stock_noise)
        program[p] = vals.view(np.int32)
    if plant:
        bad = program[7].view(np.float32).copy()
        bad[2, 5] += 1.0
        program[7] = bad.view(np.int32)
    pool2, buf2 = kp.swap_spans_local(
        jnp.asarray(program),
        jnp.asarray(buf),
        _i32(spans),
        _i32(rows),
        span_rows=ROWS,
        interpret=True,
    )
    assert np.array_equal(np.asarray(pool2), saved)
    after_stock = np.asarray(pool2).copy()
    for p in used:
        after_stock[p] = stock_bytes[int(p)].view(np.int32)
    stats = np.asarray(
        kp.compare_spans_local(
            jnp.asarray(after_stock),
            buf2,
            _i32(spans),
            _i32(rows),
            span_rows=ROWS,
            regions=REGIONS,
            interpret=True,
        )
    )
    return stats, int(used.size)


def _verdict(stats, used, planted_row=False):
    rng = np.random.default_rng(1)
    rows, live = 16, 12
    mixed = rng.standard_normal((rows, 8)).astype(np.float32)
    streams = rng.standard_normal((rows, 32)).astype(np.float32)
    mixed_w = mixed.copy()
    if planted_row:
        mixed_w[0] = -mixed_w[0]
    top = rng.integers(0, 100, rows)
    top_w = top.copy()
    if planted_row:
        top_w[0] += 1
    sink = np.sort(rng.integers(0, 500, (rows, 6)), axis=1)
    return wc.shadow_verdict(
        mixed=(mixed_w, mixed),
        streams=(streams, streams),
        top1=(top_w, top),
        sink=(sink, sink),
        written=[("gdn", stats, used, BOUNDS)],
        live_rows=live,
        ctx=[40_000] * 4 + [120_000] * 4 + [100] * 4,
    )


def test_shadow_passes_when_program_and_stock_agree():
    stats, used = _shadow_written()
    v = _verdict(stats, used)
    assert v.passed, v.reasons
    assert v.metrics["written_gdn"][0]["unequal_words"] == 0
    assert (
        v.metrics["ctx"]["above_32768"] == 8 and v.metrics["ctx"]["above_100000"] == 4
    )
    assert v.metrics["top1_agree"] == 1.0 and v.metrics["sink"]["rows_equal"] == 1.0


def test_shadow_fails_on_a_planted_written_word():
    stats, used = _shadow_written(plant=True)
    v = _verdict(stats, used)
    assert not v.passed
    assert any("written gdn region 0" in r for r in v.reasons)
    assert v.metrics["written_gdn"][0]["unequal_words"] == 1


def test_shadow_fails_on_a_planted_wrong_operand_row():
    stats, used = _shadow_written()
    v = _verdict(stats, used, planted_row=True)
    assert not v.passed
    assert any("mixed row_max_rel" in r for r in v.reasons)
    assert any("top-1" in r for r in v.reasons)


def test_shadow_tolerates_rounding_inside_the_bound():
    stats, used = _shadow_written(stock_noise=1e-6)
    v = _verdict(stats, used)
    assert v.passed, v.reasons
    assert v.metrics["written_gdn"][0]["unequal_words"] > 0


def test_row_max_rel_and_sink_overlap():
    a = np.ones((4, 3))
    b = np.ones((4, 3))
    assert wc.row_max_rel(a, b, 4) == 0.0
    a[3, 1] = np.nan
    assert wc.row_max_rel(a, b, 4) == float("inf")
    assert wc.row_max_rel(a, b, 3) == 0.0
    sa = np.array([[1, 2, 3, -1], [4, 5, 6, 7]])
    sb = np.array([[3, 2, 1, -1], [4, 5, 6, 8]])
    o = wc.sink_overlap(sa, sb, 2)
    assert o["rows_equal"] == 0.5 and o["rows_differ"] == 1
    assert o["mean_overlap"] == pytest.approx((1 + 0.75) / 2)


# Read-back -------------------------------------------------------------------


def test_readback_on_a_small_pool():
    rng = np.random.default_rng(3)
    pool = rng.integers(
        -(2**31), 2**31, size=(PAGES, ROWS, WIDTH), dtype=np.int64
    ).astype(np.int32)
    sample = np.array([0, 5, 9, -1], np.int32)
    zeros = np.zeros_like(sample)

    def sums(p):
        return np.asarray(
            kp.checksum_spans_local(
                jnp.asarray(p),
                _i32(sample),
                _i32(zeros),
                span_rows=ROWS,
                width=WIDTH,
                interpret=True,
            )
        )

    before = sums(pool)
    stepped = pool.copy()
    stepped[3] += 1  # a page the step writes, outside the sample
    ok, m = wc.readback_verdict(before, sums(stepped), sample.tolist())
    assert ok and m["untouched_pages"] == 3 and m["changed_pages"] == []
    stepped[0, 0, 0] ^= 1 << 7  # page 0 touched
    stepped[9, 15, 127] += 1
    ok, m = wc.readback_verdict(before, sums(stepped), sample.tolist())
    assert not ok and m["changed_pages"] == [0, 9]


def test_readback_written_spans_against_a_digest():
    rng = np.random.default_rng(4)
    pool = rng.integers(
        -(2**31), 2**31, size=(PAGES, ROWS, WIDTH), dtype=np.int64
    ).astype(np.int32)
    spans = np.array([2, 4], np.int32)
    written = np.asarray(
        kp.checksum_spans_local(
            jnp.asarray(pool),
            _i32(spans),
            _i32([0, 0]),
            span_rows=ROWS,
            width=WIDTH,
            interpret=True,
        )
    )[:2]
    digest = np.array([kp.checksum_np(pool[2]), kp.checksum_np(pool[4])], np.int64)
    same = np.zeros((1, 128), np.int32)
    ok, m = wc.readback_verdict(same, same, [0], written=written, digest=digest)
    assert ok and m["written_mismatch"] == 0
    digest[1, 0] += 1
    ok, m = wc.readback_verdict(same, same, [0], written=written, digest=digest)
    assert not ok and m["written_mismatch"] == 1


# Executable hash --------------------------------------------------------------


def _artifacts(root, rank, tag, payload):
    d = root / "abc123" / f"rank_{rank}_0" / tag / "sub"
    d.mkdir(parents=True)
    (d / "entry.bin").write_bytes(payload)


def test_artifact_hash_is_content_only(tmp_path):
    _artifacts(tmp_path, 0, "model_w0", b"exe")
    _artifacts(tmp_path, 1, "model_w0", b"exe")
    _artifacts(tmp_path, 2, "model_w0", b"other")
    h0, n0 = wc.artifact_hash(str(tmp_path), 0, "model_w0")
    h1, _ = wc.artifact_hash(str(tmp_path), 1, "model_w0")
    h2, _ = wc.artifact_hash(str(tmp_path), 2, "model_w0")
    assert n0 == 1 and h0 == h1 != h2
    assert wc.artifact_hash(str(tmp_path), 3, "model_w0") == ("none", 0)
    assert wc.artifact_hash(str(tmp_path), 0, "model_w0_stock") == ("none", 0)


def test_hash_verdict_and_logging_path(tmp_path):
    assert wc.hash_verdict(["a1"] * 8) == ("one", "a1")
    assert wc.hash_verdict(["none"] * 8) == ("unverified", "none")
    assert wc.hash_verdict(["a1"] * 7 + ["b2"])[0] == "differ"
    for r in range(8):
        _artifacts(tmp_path, r, "model_w0", b"exe")
    state, value, hashes, files = wc.executable_hash(
        str(tmp_path), 0, "model_w0", lambda v: [v] * 8
    )
    assert state == "one" and value == hashes[0] and files == 1
    state, _, _, _ = wc.executable_hash(
        str(tmp_path), 0, "model_w0", lambda v: [v] * 7 + ["deadbeef"]
    )
    assert state == "differ"


def test_one_executable_holds_the_program(tmp_path):
    names = []
    for i, body in enumerate(
        ["stock only", "custom_call_target=q38_w0_double_rows", "x"]
    ):
        p = tmp_path / f"module_{i}.txt"
        p.write_text(body)
        names.append(str(p))
    ok, hits = wc.one_executable(names, ["q38_w0_double_rows", "cmp_decode_step_p0"])
    assert ok and hits == [names[1]]
    (tmp_path / "module_3.txt").write_text("cmp_decode_step_p0")
    ok, hits = wc.one_executable(
        [*names, str(tmp_path / "module_3.txt")],
        ["q38_w0_double_rows", "cmp_decode_step_p0"],
    )
    assert not ok and len(hits) == 2


def test_program_times_skip_the_first_calls():
    t = wc.ProgramTimes()
    for ms in (90.0, 50.0, 40.0, 10.0, 12.0, 11.0):
        t.add("dry", ms)
    assert t.median("dry") == (11.0, 3)
    assert t.median("stock") == (None, 0)
