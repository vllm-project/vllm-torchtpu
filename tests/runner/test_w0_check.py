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
"""q38 W0: the shadow step's compare and its planted failure, the read-back
on a small pool, and the executable hash (runner/w0_check.py with the pool
kernels of kernels/q38_w0_pool.py in interpret mode)."""

from types import SimpleNamespace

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
    ctx = [40_000] * 4 + [120_000] * 4 + [100] * 4
    sink = _sink(ctx, rows, rng)
    return wc.shadow_verdict(
        mixed=(mixed_w, mixed),
        streams=(streams, streams),
        top1=(top_w, top),
        sink=(sink, sink),
        written=[("gdn", stats, used, BOUNDS)],
        live_rows=live,
        ctx=ctx,
        sink_lens=ctx,
        sink_ratio=RATIO,
    )


RATIO, TOPK = 4, 2048


def _sink_row(n, rng, groups=None):
    """A selection as qsa_rpa.selected_tokens makes it for a row of ``n``
    tokens: TOPK // RATIO groups of RATIO tokens (every group when fewer, else
    ``groups`` or a random choice), the partial group's tokens, -1 pads."""
    full = n // RATIO
    if groups is None:
        k = TOPK // RATIO
        groups = np.arange(full) if full <= k else rng.choice(full, k, replace=False)
    ids = (np.asarray(groups)[:, None] * RATIO + np.arange(RATIO)).reshape(-1).tolist()
    ids += list(range(full * RATIO, n))
    row = np.full(TOPK + RATIO - 1, -1, np.int32)
    row[: len(ids)] = ids
    return row


def _sink(ctx, rows, rng):
    out = np.full((rows, TOPK + RATIO - 1), -1, np.int32)
    for r, n in enumerate(ctx):
        out[r] = _sink_row(n, rng)
    return out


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


def test_row_max_rel():
    a = np.ones((4, 3))
    b = np.ones((4, 3))
    assert wc.row_max_rel(a, b, 4) == 0.0
    a[3, 1] = np.nan
    assert wc.row_max_rel(a, b, 4) == float("inf")
    assert wc.row_max_rel(a, b, 3) == 0.0


# The sink (Flash Ruling 148 L709) -------------------------------------------------

# Two requests a context bin, window 4: rows 0-7 short (1,000 tokens, 250
# groups), 8-15 at 40k, 16-23 at 120k; rows 24-31 the step's pad rows.
WIN = 4
SINK_CTX = [1_000] * 8 + [40_000] * 8 + [120_000] * 8
SINK_LIVE = len(SINK_CTX)


def _sinks(seed=3):
    """Stock's sink with each row as long as its position (row j of a
    request attends ``ctx - WIN + 1 + j`` tokens), and W0's equal to it."""
    rng = np.random.default_rng(seed)
    stock = _sink([_row_len(r) for r in range(SINK_LIVE)], SINK_LIVE, rng)
    w0 = np.full((SINK_LIVE + 8, stock.shape[1]), -1, np.int32)
    w0[:SINK_LIVE] = stock
    return w0, stock


def _row_len(r):
    return SINK_CTX[r] - WIN + 1 + r % WIN


def _check(w0, stock):
    return wc.sink_check(w0, stock, SINK_LIVE, SINK_CTX, RATIO)


def _swap_groups(row, r, k, rng):
    """Row ``r`` of ``row`` with ``k`` of its selected groups replaced by
    unselected ones."""
    n = _row_len(r)
    ids = row[row >= 0]
    full = n // RATIO
    groups = sorted(set((ids[ids < full * RATIO] // RATIO).tolist()))
    free = np.setdiff1d(np.arange(full), groups)
    keep = groups[k:]
    return _sink_row(
        n, rng, groups=np.concatenate([keep, rng.choice(free, k, replace=False)])
    )


def test_sink_check_passes_equal_sinks_and_logs_its_statistic():
    w0, stock = _sinks()
    m, fails = _check(w0, stock)
    assert fails == []
    assert m["rows_equal"] == 1.0 and (m["exact_rows"], m["overlap_rows"]) == (8, 16)
    assert m["mean_overlap"] == 1.0 and m["lowest"]["ctx"] in (40_000, 120_000)
    assert set(m["mean_by_ctx"]) == {"32768-100000", ">100000"}


def test_sink_check_takes_a_long_row_within_the_overlap_line():
    """Part 3: two groups of 512 swapped in one 40k row (2,048 group tokens
    and its row's 2 partial-group tokens) reads 2,042 / 2,050, inside both
    lines."""
    w0, stock = _sinks()
    rng = np.random.default_rng(5)
    w0[9] = _swap_groups(stock[9], 9, 2, rng)
    m, fails = _check(w0, stock)
    assert fails == [], fails
    assert m["lowest"] == {
        "overlap": pytest.approx(2042 / 2050),
        "row": 9,
        "ctx": 40_000,
    }
    assert m["rows_equal"] == pytest.approx(23 / 24)


@pytest.mark.parametrize(
    "plant, reason",
    [
        # The unit controls that must fail (L709): an unwritten sink, zeros
        # and -1 everywhere, and a valid sink rotated by one request.
        ("zeros", "live rows with a repeated id"),
        ("minus_one", "live rows with a count unlike stock's row"),
        ("rotated", "rows with at most 512 groups unlike stock's set"),
        ("pad", "pad rows not -1 (first row 24)"),
        ("outside", "an id outside the request's context (first row 2)"),
        ("repeat", "a repeated id (first row 1)"),
        (
            "short_swap",
            "1 of 8 rows with at most 512 groups unlike stock's set (first row 4",
        ),
        ("long_low", "sink: row 17 overlap"),
        ("long_mean", "sink: mean overlap"),
    ],
)
def test_sink_check_fails(plant, reason):
    w0, stock = _sinks()
    rng = np.random.default_rng(7)
    if plant == "zeros":
        w0[:] = 0
    elif plant == "minus_one":
        w0[:] = -1
    elif plant == "rotated":
        w0[:SINK_LIVE] = np.roll(stock, WIN, axis=0)
    elif plant == "pad":
        w0[SINK_LIVE, 0] = 0
    elif plant == "outside":
        w0[2, 0] = 1_000 + WIN
    elif plant == "repeat":
        w0[1, 1] = w0[1, 0]
    elif plant == "short_swap":
        # Row 4 attends 997 tokens: a token past them but inside the request's
        # context passes part 1 and fails part 2.
        w0[4, 0] = 998
    elif plant == "long_low":
        w0[17] = _swap_groups(stock[17], 17, 64, rng)  # 448 / 512
    elif plant == "long_mean":
        for r in range(8, SINK_LIVE):
            w0[r] = _swap_groups(stock[r], r, 8, rng)  # 504 / 512 each
    m, fails = _check(w0, stock)
    assert any(reason in f for f in fails), fails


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


def _artifacts(root, rank, tag, payload, fingerprint="fp0"):
    """One rank's artifact (a pickled handle: key, graph fingerprint and an
    entry whose bytes stand for the executable and its per-process fields)
    beside the files that carry the rank's path and records."""
    import pickle

    d = root / "abc123" / f"rank_{rank}_0" / tag
    d.mkdir(parents=True)
    handle = SimpleNamespace(
        key="artifact_compile_range_256_256_subgraph_0",
        fingerprint=fingerprint,
        entry=payload,
    )
    (d / "artifact_compile_range_256_256_subgraph_0").write_bytes(pickle.dumps(handle))
    (d / "artifact_compile_range_256_256_subgraph_0.q38qsaf.json").write_text(
        f'{{"rows": {rank}}}'
    )
    (d / "vllm_compile_cache.py").write_text(f"'/cache/rank_{rank}_0/{tag}'")


def test_artifact_hash_reads_each_artifact_key_and_graph_fingerprint(tmp_path):
    """Gate 5 compares each artifact's key and graph fingerprint across ranks,
    not file bytes: the artifact carries the compile's wall time and a
    process counter, its neighbours the rank's path and records (resource
    gate B a TPU run: the executable bytes equal on all eight ranks, every
    file differing); another graph differs."""
    _artifacts(tmp_path, 0, "model_w0", b"exe, 101 ns")
    _artifacts(tmp_path, 1, "model_w0", b"exe, 202 ns")
    _artifacts(tmp_path, 2, "model_w0", b"exe, 101 ns", fingerprint="fp1")
    h0, n0 = wc.artifact_hash(str(tmp_path), 0, "model_w0")
    h1, _ = wc.artifact_hash(str(tmp_path), 1, "model_w0")
    h2, _ = wc.artifact_hash(str(tmp_path), 2, "model_w0")
    assert n0 == 1 and h0 == h1 != h2
    assert wc.artifact_hash(str(tmp_path), 3, "model_w0") == ("none", 0)
    assert wc.artifact_hash(str(tmp_path), 0, "model_w0_stock") == ("none", 0)


def test_unfingerprinted_artifacts_read_unverified_and_replays_are_counted(tmp_path):
    """Artifacts saved without a graph fingerprint (peer replay off) cannot
    show the ranks traced one graph: gate 5 reads unverified, never ONE.
    Ranks linking one compiled file count no compile past the first."""
    for r in range(2):
        _artifacts(tmp_path, r, "model_w0", b"exe", fingerprint=None)
    hashes = [wc.artifact_hash(str(tmp_path), r, "model_w0")[0] for r in range(2)]
    assert hashes == [wc.UNFINGERPRINTED] * 2
    assert wc.hash_verdict(hashes) == ("unverified", wc.UNFINGERPRINTED)
    assert wc.hash_verdict([wc.UNFINGERPRINTED, "a1"])[0] == "differ"
    one = {"artifact_x": "1:7"}
    assert wc.replay_count([one] * 8) == (1, 0)
    assert wc.replay_count([one] * 7 + [{"artifact_x": "1:9"}]) == (1, 1)
    assert wc.percentiles([]) == "-"
    assert wc.percentiles([10.0] * 99 + [400.0]).endswith("/ 400.0")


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
