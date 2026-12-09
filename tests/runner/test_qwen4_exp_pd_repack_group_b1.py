# SPDX-License-Identifier: Apache-2.0
"""q38 w0repack: the staged landing's gather and fold writer with several tiles in
flight per grid step (VLLM_TPU_PD_REPACK_GROUP).

Run with Q38_FORM=b1 (the key exists only in _forms/b1); skipped otherwise. On CPU
the kernels run in Pallas TPU interpret mode and every byte is checked against
numpy; on a TPU device the same checks run compiled, and the grouped kernels are
timed against the one-tile-per-step ones.
"""

import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

from vllm_torchtpu.models.vllm.qwen4_exp import pd_staging as st

pytestmark = pytest.mark.skipif(
    not hasattr(st, "_tile_row_gather_grouped"),
    reason="needs Q38_FORM=b1 (q38 w0repack)",
)

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

TILE = st.REPACK_TILE
ROWS_PER_PAGE = 256


def _on_tpu() -> bool:
    try:
        return jax.default_backend() == "tpu"
    except RuntimeError:
        return False


def _flat(rng, n: int, stage_rows: int) -> np.ndarray:
    """Row indices shaped like a landing segment: page-local runs, a few scattered
    rows, a repeated row and null-page padding rows."""
    parts, have = [], 0
    while have < n:
        kind = rng.integers(0, 4)
        if kind == 0:  # a run of a staging page's rows, starting on a tile
            start = int(rng.integers(1, stage_rows // TILE - 4)) * TILE
            length = int(rng.integers(1, 5)) * TILE
            part = np.arange(start, start + length)
        elif kind == 1:  # a run starting inside a tile
            start = int(rng.integers(TILE, stage_rows - 3 * TILE))
            part = np.arange(start, start + int(rng.integers(1, 2 * TILE)))
        elif kind == 2:  # scattered rows
            part = rng.integers(0, stage_rows, size=int(rng.integers(1, TILE)))
        else:  # a repeated row, then null-page padding rows 0, 1, ... in turn
            part = np.concatenate(
                [
                    np.full(int(rng.integers(1, 9)), int(rng.integers(0, stage_rows))),
                    np.arange(int(rng.integers(1, 3)) * TILE) % ROWS_PER_PAGE,
                ]
            )
        parts.append(part)
        have += len(part)
    return np.concatenate(parts)[:n].astype(np.int64)


def _stage(rng, rows: int, dtype):
    raw = rng.integers(
        0, 256, size=(rows, st.ROW_SUBLANES, st.ROW_LANES), dtype=np.uint8
    )
    # Every byte value, NaN encodings of FP8 included, appears in the carrier.
    raw.reshape(-1)[:256] = np.arange(256, dtype=np.uint8)
    return raw, jax.lax.bitcast_convert_type(jnp.asarray(raw), dtype)


@pytest.mark.parametrize("group", [2, 8])
@pytest.mark.parametrize("n", [1, 64, 700, 2048])
@pytest.mark.parametrize("out_u8", [True, False])
def test_grouped_gather_is_byte_exact(group, n, out_u8):
    rng = np.random.default_rng(n * 31 + group)
    stage_rows = 2048
    raw, stage = _stage(rng, stage_rows, jnp.float8_e4m3fn)
    flat = _flat(rng, n, stage_rows)
    out = st.dma_row_gather(
        stage,
        jnp.asarray(flat),
        interpret=not _on_tpu(),
        bulk=True,
        group=group,
        out_dtype=jnp.uint8 if out_u8 else None,
    )
    assert out.shape == (n, st.ROW_SUBLANES, st.ROW_LANES)
    got = np.asarray(out if out_u8 else jax.lax.bitcast_convert_type(out, jnp.uint8))
    np.testing.assert_array_equal(got, raw[flat])


def _segment(rng, n: int, pages: int, rows_per_page: int):
    """Destination flat rows of a landing segment: whole page-local tiles, a run
    that crosses a page edge, single rows; all distinct except null-page rows
    (page 0), which repeat."""
    order = rng.permutation(np.arange(1, pages))
    dst, i = [], 0
    while sum(len(d) for d in dst) < n:
        page = int(order[i % len(order)])
        i += 1
        kind = rng.integers(0, 3)
        if kind == 0:
            dst.append(page * rows_per_page + np.arange(rows_per_page))
        elif kind == 1:
            off = int(rng.integers(1, rows_per_page - 1))
            dst.append(page * rows_per_page + np.arange(off, rows_per_page))
        else:
            dst.append(
                np.arange(int(rng.integers(1, TILE))) % rows_per_page
            )  # null-page rows
    flat = np.concatenate(dst)[:n]
    return flat.astype(np.int64)


@pytest.mark.parametrize("group", [2, 8])
@pytest.mark.parametrize("n", [64, 640, 2048])
def test_grouped_fold_writer_is_byte_exact(group, n):
    rng = np.random.default_rng(n * 17 + group)
    pages, rows_per_page = 48, 256
    pool_raw = rng.integers(
        0,
        256,
        size=(pages, rows_per_page, st.ROW_SUBLANES, st.ROW_LANES),
        dtype=np.uint8,
    )
    pool = jax.lax.bitcast_convert_type(jnp.asarray(pool_raw), jnp.float8_e4m3fn)
    dst = _segment(rng, n, pages, rows_per_page)
    rows = rng.integers(0, 256, size=(n, st.ROW_SUBLANES, st.ROW_LANES), dtype=np.uint8)
    rows.reshape(-1)[:256] = np.arange(256, dtype=np.uint8)
    # Null-page rows get identical (zero) bytes, as the landing's padding does.
    rows[dst < rows_per_page] = 0
    valid = rng.random(n) > 0.05
    span = group * TILE
    tail = -n % span
    rows_p = np.concatenate([rows, np.zeros((tail, *rows.shape[1:]), np.uint8)])
    dst_p = np.concatenate([dst, np.zeros(tail, np.int64)])
    valid_p = np.concatenate([valid, np.zeros(tail, bool)])
    out = st._write_u8_rows_grouped(
        pool,
        jnp.asarray(rows_p),
        jnp.asarray(dst_p // rows_per_page, dtype=jnp.int32),
        jnp.asarray(dst_p, dtype=jnp.int32),
        jnp.asarray(valid_p),
        tile=TILE,
        group=group,
        interpret=not _on_tpu(),
    )
    want = pool_raw.copy().reshape(-1, st.ROW_SUBLANES, st.ROW_LANES)
    want[dst[valid]] = rows[valid]
    got = np.asarray(jax.lax.bitcast_convert_type(out, jnp.uint8)).reshape(want.shape)
    np.testing.assert_array_equal(got, want)


def test_group_needs_the_bulk_gather_and_the_fold_writer():
    stage = jnp.zeros((256, st.ROW_SUBLANES, st.ROW_LANES), jnp.uint8)
    with pytest.raises(ValueError, match="bulk"):
        st.dma_row_gather(stage, jnp.arange(64), interpret=True, group=4)
    kwargs = dict(
        src_block=256,
        dst_block=256,
        src_gdn=None,
        dst_gdn=None,
        kv_head=0,
        v_head_start=0,
        channels=[0],
        gather=lambda s, f: s[f],
        group=4,
    )
    for bulk, fold in ((False, True), (True, False)):
        with pytest.raises(ValueError, match="VLLM_TPU_PD_REPACK_GROUP"):
            st.make_repack(gather_bulk=bulk, staging_fold=fold, **kwargs)
    st.make_repack(gather_bulk=True, staging_fold=True, **kwargs)


@pytest.mark.parametrize(
    "value, want", [(None, 1), ("", 1), ("1", 1), ("8", 8), ("64", 64)]
)
def test_repack_group_key(monkeypatch, value, want):
    if value is None:
        monkeypatch.delenv("VLLM_TPU_PD_REPACK_GROUP", raising=False)
    else:
        monkeypatch.setenv("VLLM_TPU_PD_REPACK_GROUP", value)
    assert st.repack_group() == want


@pytest.mark.parametrize("value", ["0", "65", "-2"])
def test_repack_group_key_refuses_out_of_range(monkeypatch, value):
    monkeypatch.setenv("VLLM_TPU_PD_REPACK_GROUP", value)
    with pytest.raises(ValueError, match="VLLM_TPU_PD_REPACK_GROUP"):
        st.repack_group()


def test_grouped_ops_carry_their_own_names(monkeypatch):
    names = []

    class _Op:
        def register_fake(self, fn):
            return fn

    import torch_tpu._internal.pallas as tpallas

    monkeypatch.setattr(
        tpallas, "jax_op", lambda name, fn, donate_argnums: names.append(name) or _Op()
    )
    import torch

    monkeypatch.setattr(torch, "compile", lambda **kw: (lambda fn: fn))
    c = object.__new__(st.StagedConsumer)
    c._gather_bulk, c._staging_fold = True, True
    for group in (1, 8):
        c._repack_group = group
        c._build_op(
            lambda *a: None, "pallas::qwen4_pd_staged_repack_packed", packed=(1,)
        )
    assert names == [
        "pallas::qwen4_pd_staged_repack_packed_gbulk_fold",
        "pallas::qwen4_pd_staged_repack_packed_gbulk_fold_g8",
    ]


def test_repackstat_counts_programs_per_load_on_rank0(caplog, monkeypatch):
    monkeypatch.setattr(st, "_REPACKSTAT_EVERY", 4)
    lines = []
    monkeypatch.setattr(st.logger, "info", lambda fmt, *args: lines.append(fmt % args))
    c = object.__new__(st.StagedConsumer)
    c.rank = SimpleNamespace(tp_rank=0)
    c._repack_group = 8
    for programs in (2, 2, 3, 40):
        c._count_programs(programs)
    assert lines == [
        "q38 REPACKSTAT rank0 loads=4 programs=47 max_programs=40 group=8 "
        "per_load_hist=1:0,2:2,3:1,4:0,8:0,16:0,32:0,>32:1"
    ]
    other = object.__new__(st.StagedConsumer)
    other.rank = SimpleNamespace(tp_rank=3)
    for _ in range(8):
        other._count_programs(2)
    assert len(lines) == 1 and "_repackstat" not in other.__dict__


def _device_seconds(fn, *args, reps: int = 5) -> float:
    jax.block_until_ready(fn(*args))
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        best = min(best, time.perf_counter() - t0)
    return best


def test_grouped_kernels_time_on_tpu():
    """Prints device time per call (a chain of ``calls`` calls in one program, best
    of 5) for the served shapes: the main-KV gather (16384 rows), a copied-rows
    gather and a fold write (8192 rows each)."""
    if (
        not _on_tpu()
    ):  # checked at run time: a backend touched at collection claims the device
        pytest.skip("times the compiled kernels on a TPU device")
    calls = 16
    rng = np.random.default_rng(0)
    stage_rows = 32768
    raw, stage = _stage(rng, stage_rows, jnp.float8_e4m3fn)
    pages, rows_per_page = 64, 512
    pool = jax.lax.bitcast_convert_type(
        jnp.asarray(
            rng.integers(0, 256, size=(pages, rows_per_page, 4, 256), dtype=np.uint8)
        ),
        jnp.float8_e4m3fn,
    )
    # Mostly page-local runs, as the routed landing's rows come.
    flats = [
        (np.arange(n) + int(rng.integers(0, stage_rows - n)) // TILE * TILE).astype(
            np.int64
        )
        for n in (16384, 8192)
        for _ in range(calls)
    ]
    dst = np.concatenate(
        [
            p * rows_per_page + np.arange(rows_per_page)
            for p in rng.permutation(np.arange(1, pages))[:16]
        ]
    ).astype(np.int32)
    rows = jnp.asarray(rng.integers(0, 256, size=(8192, 4, 256), dtype=np.uint8))
    report = []
    for group in [
        int(g) for g in os.environ.get("REPACK_GROUPS", "1,4,8,16,32").split(",")
    ]:

        def gather(stage, idx_list, n, group=group):
            outs = [
                st.dma_row_gather(stage, i, bulk=True, out_dtype=jnp.uint8, group=group)
                for i in idx_list
            ]
            return [o[:1] for o in outs]

        for n in (16384, 8192):
            idx = [jnp.asarray(f) for f in flats if len(f) == n]
            secs = _device_seconds(jax.jit(gather, static_argnums=2), stage, idx, n)
            got = st.dma_row_gather(
                stage, idx[0], bulk=True, out_dtype=jnp.uint8, group=group
            )
            np.testing.assert_array_equal(
                np.asarray(got), raw[flats[[len(f) for f in flats].index(n)]]
            )
            report.append(
                f"gather n={n} group={group}: {secs / calls * 1e6:.1f} us/call"
            )

        def write(pool, rows, dst, group=group):
            valid = jnp.ones(dst.shape, jnp.bool_)
            for _ in range(calls):
                if group > 1:
                    pool = st._write_u8_rows_grouped(
                        pool, rows, dst // rows_per_page, dst, valid, group=group
                    )
                else:
                    pool = st._write_u8_rows(
                        pool, rows, dst // rows_per_page, dst, valid
                    )
            return pool

        fn = jax.jit(
            write
        )  # the pool is not donated: one 32 MiB copy per call, then the in-place writes
        secs = _device_seconds(fn, pool, rows, jnp.asarray(dst))
        out = np.asarray(
            jax.lax.bitcast_convert_type(fn(pool, rows, jnp.asarray(dst)), jnp.uint8)
        )
        np.testing.assert_array_equal(out.reshape(-1, 4, 256)[dst], np.asarray(rows))
        report.append(
            f"fold write n=8192 group={group}: {secs / calls * 1e6:.1f} us/call"
        )
    print("\nq38 PDGROUP microbench\n" + "\n".join(report), flush=True)
