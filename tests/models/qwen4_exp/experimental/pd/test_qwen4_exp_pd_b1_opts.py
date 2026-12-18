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
"""Unit tests for the four P/D optimizations backfilled from _forms/b1:

- VLLM_TPU_PD_GATHER_BULK (contiguous tile DMA row gather)
- VLLM_TPU_PD_STAGING_FOLD (per-segment direct uint8->pool scatter)
- QWEN4_EXP_PD_LANDX_DEFER_REPACK (one-step hold + post-forward deferred repack)
- QWEN4_EXP_PD_EARLY_POLL (poll KV connector before previous-results wait)
"""

from __future__ import annotations

import functools
import pickle
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.compilation.tpu_compiler import _tpu_compile_env_factors
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    TPUConnector,
    TPUConnectorMetadata,
    TPURaidenConnector,
)
from vllm_torchtpu.models.qwen4_exp.experimental import envs, pd_connector, pd_staging
from vllm_torchtpu.models.qwen4_exp.experimental import plan as qwen_plan
from vllm_torchtpu.models.qwen4_exp.experimental.runner import runner as qr

# --- Env parsing & compile-key neutrality ------------------------------------


@pytest.mark.parametrize(
    "raw,want",
    [
        (None, False),
        ("", False),
        ("0", False),
        ("true", False),
        ("2", False),
        ("1", True),
    ],
)
def test_gather_bulk_and_staging_fold_require_literal_one(monkeypatch, raw, want):
    for key, fn in (
        ("VLLM_TPU_PD_GATHER_BULK", pd_staging.gather_bulk_enabled),
        ("VLLM_TPU_PD_STAGING_FOLD", pd_staging.staging_fold_enabled),
    ):
        if raw is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, raw)
        assert fn() is want


def test_b1_pd_flags_default_off_and_are_compile_key_neutral(monkeypatch):
    keys = (
        "QWEN4_EXP_PD_EARLY_POLL",
        "QWEN4_EXP_PD_LANDX_DEFER_REPACK",
        "VLLM_TPU_PD_GATHER_BULK",
        "VLLM_TPU_PD_STAGING_FOLD",
    )
    for key in keys:
        monkeypatch.delenv(key, raising=False)
        assert envs.environment_variables[key]() is False
    compile_factors = set(_tpu_compile_env_factors())
    plan_factors = set(qwen_plan.compile_key_factors()["model_plan_features"])
    for key in keys:
        assert key not in compile_factors
        assert key not in plan_factors


# --- VLLM_TPU_PD_GATHER_BULK -------------------------------------------------


def test_gather_bulk_tiles_identifies_contiguous_ascending_runs():
    # Tile 0: [10..17] contiguous -> True
    # Tile 1: [20, 21, 22, 23, 25, 26, 27, 28] gap at lane 4 -> False
    # Tile 2: [40..33] descending -> False
    # Tile 3: [0..7] contiguous -> True
    idx = jnp.asarray(
        list(range(10, 18))
        + [20, 21, 22, 23, 25, 26, 27, 28]
        + list(range(40, 32, -1))
        + list(range(0, 8)),
        dtype=jnp.int32,
    )
    got = np.asarray(pd_staging.gather_bulk_tiles(idx, tile=8))
    assert got.tolist() == [True, False, False, True]


@pytest.mark.parametrize(
    "indices",
    [
        # Full contiguous tiles
        list(range(16, 48)),
        # Mixed contiguous + scattered + partial tail (non-multiple of tile=8)
        list(range(8, 16)) + [3, 1, 29, 0, 50, 51, 52, 53] + [60, 61, 62],
        # Single row shorter than tile
        [17],
    ],
    ids=["contiguous", "mixed_with_tail", "single_row"],
)
def test_dma_row_gather_bulk_matches_per_row_bit_for_bit(indices):
    rng = np.random.default_rng(123)
    raw = rng.integers(0, 256, (64, 4, 256), dtype=np.uint8)
    # Seed explicit FP8 NaN bytes (0x7F / 0xFF) to prove bit-exactness.
    raw[0, 0, :8] = 0xFF
    raw[17, 2, :8] = 0x7F
    raw[61, 1, :8] = 0xFF
    stage = jnp.asarray(raw).view(jnp.float8_e4m3fn)
    idx = jnp.asarray(indices, dtype=jnp.int32)

    ref = np.asarray(
        pd_staging.dma_row_gather(
            stage, idx, tile=8, out_dtype=jnp.uint8, interpret=True, bulk=False
        )
    )
    got = np.asarray(
        pd_staging.dma_row_gather(
            stage, idx, tile=8, out_dtype=jnp.uint8, interpret=True, bulk=True
        )
    )
    assert got.dtype == np.uint8 and ref.dtype == np.uint8
    np.testing.assert_array_equal(got, raw[indices])
    np.testing.assert_array_equal(got, ref)


def test_gather_bulk_and_staging_fold_bind_lines_and_mismatch_guards():
    rank = pd_staging.RankSlice(tp_size=8, tp_rank=2, num_kv_heads=2, main_dcp=4)
    g_line = pd_staging.gather_bulk_bind_line(rank, True)
    assert "q38 PDGBULK bind" in g_line and "tp_rank=2" in g_line and "bulk=1" in g_line
    f_line = pd_staging.staging_fold_bind_line(rank, True)
    assert "q38 PDFOLD bind" in f_line and "tp_rank=2" in f_line and "fold=1" in f_line

    consumer = SimpleNamespace(rank=rank, _gather_bulk=True, _staging_fold=True)
    # Matching gather counts pass cleanly.
    before_g = pd_staging._gather_counts()
    pd_staging._count_gather(True)
    pd_staging.gather_bulk_mismatch(consumer, "op_ok", before_g)

    # Mismatched gather counts (bind=True, traced per-row) raise RuntimeError.
    before_g = pd_staging._gather_counts()
    pd_staging._count_gather(False)
    with pytest.raises(RuntimeError, match="PDGBULK MISMATCH"):
        pd_staging.gather_bulk_mismatch(consumer, "op_bad", before_g)

    # Matching fold counts pass cleanly.
    before_w = pd_staging._write_counts()
    pd_staging._count_write(True)
    pd_staging.staging_fold_mismatch(consumer, "op_ok", before_w)

    # Mismatched fold counts (bind=True, traced concat) raise RuntimeError.
    before_w = pd_staging._write_counts()
    pd_staging._count_write(False)
    with pytest.raises(RuntimeError, match="PDFOLD MISMATCH"):
        pd_staging.staging_fold_mismatch(consumer, "op_bad", before_w)


def test_build_op_appends_gbulk_and_fold_name_suffixes(monkeypatch):
    seen_names: list[str] = []

    def fake_build_op(name, fn, **kwargs):
        seen_names.append(name)
        return lambda *a, **k: None

    from vllm_torchtpu.models.qwen4_exp.experimental.ops import pd_staging_ops

    monkeypatch.setattr(pd_staging_ops, "build_pd_repack_op", fake_build_op)
    c = object.__new__(pd_staging.StagedConsumer)
    c.rank = pd_staging.RankSlice(tp_size=8, tp_rank=0, num_kv_heads=2, main_dcp=4)
    for gbulk, fold, suffix in (
        (False, False, ""),
        (True, False, "_gbulk"),
        (False, True, "_fold"),
        (True, True, "_gbulk_fold"),
    ):
        c._gather_bulk = gbulk
        c._staging_fold = fold
        seen_names.clear()
        c._build_op(lambda *a: None, "qwen4_exp_pd_repack")
        assert seen_names == [f"qwen4_exp_pd_repack{suffix}"]


# --- VLLM_TPU_PD_STAGING_FOLD ------------------------------------------------


def test_write_u8_rows_matches_scatter_including_edge_tiles_and_nan_bytes():
    rng = np.random.default_rng(456)
    num_pages, page_rows = 6, 16
    pool_raw = rng.integers(0, 256, (num_pages, page_rows, 1, 4, 256), dtype=np.uint8)
    pool_fp8 = jnp.asarray(pool_raw).view(jnp.float8_e4m3fn)

    # 2 tiles of 8 rows:
    # - Tile 0: contiguous within page 2, rows 0..7, all valid (bulk store)
    # - Tile 1: scattered across pages 1 and 4 with 3 invalid tail rows (edge store)
    dst_logical = np.array(
        [2 * page_rows + i for i in range(8)]
        + [1 * page_rows + 3, 4 * page_rows + 12, 1 * page_rows + 9, 4 * page_rows + 0]
        + [5 * page_rows + 15, 0, 0, 0],
        dtype=np.int32,
    )
    valid = np.array([True] * 13 + [False] * 3, dtype=np.bool_)
    rows_raw = rng.integers(0, 256, (16, 1, 4, 256), dtype=np.uint8)
    rows_raw[0, 0, 0, :8] = 0xFF  # NaN byte in bulk tile
    rows_raw[9, 0, 2, :8] = 0x7F  # NaN byte in edge tile

    got_fp8 = pd_staging._write_u8_rows(
        pool_fp8,
        jnp.asarray(rows_raw),
        jnp.asarray(dst_logical // page_rows),
        jnp.asarray(dst_logical),
        jnp.asarray(valid),
        tile=8,
        interpret=True,
    )
    got_raw = np.asarray(got_fp8.view(jnp.uint8))

    want_raw = pool_raw.copy()
    for i, (loc, v) in enumerate(zip(dst_logical, valid)):
        if v:
            want_raw[loc // page_rows, loc % page_rows] = rows_raw[i]
    np.testing.assert_array_equal(got_raw, want_raw)


def test_make_repack_staging_fold_and_gather_bulk_match_reference(monkeypatch):
    rng = np.random.default_rng(789)
    page_rows = pd_staging.REPACK_TILE
    staging_raw = rng.integers(0, 256, (3, page_rows, 1, 4, 256), dtype=np.uint8)
    staging_raw[1, 3, 0, 0, :8] = 0xFF
    pool_raw = rng.integers(0, 256, (4, page_rows, 1, 4, 256), dtype=np.uint8)

    stage_fp8 = jnp.asarray(staging_raw).view(jnp.float8_e4m3fn)
    pool_fp8 = jnp.asarray(pool_raw).view(jnp.float8_e4m3fn)

    main_src = jnp.asarray(list(range(page_rows, page_rows + 10)), dtype=jnp.int32)
    main_dst = jnp.asarray(
        list(range(2 * page_rows, 2 * page_rows + 10)), dtype=jnp.int32
    )
    copy_src = jnp.asarray(list(range(4, 13)), dtype=jnp.int32)
    copy_dst = jnp.asarray(
        list(range(page_rows, page_rows + 8)) + [3 * page_rows + 1], dtype=jnp.int32
    )
    gdn_src = jnp.zeros((0,), dtype=jnp.int32)
    gdn_dst = jnp.zeros((0,), dtype=jnp.int32)

    def cpu_write(pool, rows, page, logical, valid):
        out = np.asarray(pool.view(jnp.uint8)).copy()
        r = np.asarray(rows.view(jnp.uint8))
        for i, (p, loc, v) in enumerate(
            zip(np.asarray(page), np.asarray(logical), np.asarray(valid))
        ):
            if v:
                out[p, loc % pool.shape[1]] = r[i]
        return jnp.asarray(out).view(pool.dtype)

    ref_fn = pd_staging.make_repack(
        src_block=page_rows,
        dst_block=page_rows,
        src_gdn=None,
        dst_gdn=None,
        kv_head=1,
        v_head_start=0,
        channels=(),
        write=cpu_write,
        staging_fold=False,
    )
    want = np.asarray(
        ref_fn(
            pool_fp8,
            stage_fp8,
            main_src,
            main_dst,
            copy_src,
            copy_dst,
            gdn_src,
            gdn_dst,
        ).view(jnp.uint8)
    )

    # Exercise the real staging_fold (_write_u8_rows) + gather_bulk (dma_row_gather)
    # paths in interpret mode on CPU.
    real_write_u8 = pd_staging._write_u8_rows
    monkeypatch.setattr(
        pd_staging,
        "_write_u8_rows",
        functools.partial(real_write_u8, interpret=True),
    )
    bulk_gather = functools.partial(
        pd_staging.dma_row_gather,
        tile=8,
        out_dtype=jnp.uint8,
        interpret=True,
        bulk=True,
    )
    fold_fn = pd_staging.make_repack(
        src_block=page_rows,
        dst_block=page_rows,
        src_gdn=None,
        dst_gdn=None,
        kv_head=1,
        v_head_start=0,
        channels=(),
        gather=bulk_gather,
        gather_bulk=True,
        staging_fold=True,
    )
    got = np.asarray(
        fold_fn(
            pool_fp8,
            stage_fp8,
            main_src,
            main_dst,
            copy_src,
            copy_dst,
            gdn_src,
            gdn_dst,
        ).view(jnp.uint8)
    )
    np.testing.assert_array_equal(got, want)


# --- QWEN4_EXP_PD_LANDX_DEFER_REPACK -----------------------------------------


def test_landx_refusals_require_sync_repack():
    assert pd_connector.landx_refusals(sync_repack=True) == []
    why = pd_connector.landx_refusals(sync_repack=False)
    assert len(why) == 1 and "QWEN4_EXP_PD_SYNC_REPACK=1" in why[0]


def _landx_scheduler_connector():
    class FakeSched:
        def update_connector_output(self, out):
            pass

        def build_connector_meta(self, scheduler_output):
            return TPUConnectorMetadata()

    c = object.__new__(pd_connector.Qwen4ExpRaidenConnector)
    c.connector_scheduler = FakeSched()
    c.connector_worker = None
    c._sync_repack = True
    c._landx = True
    c._landed_on_all_ranks = []
    c._failed_on_some_rank = []
    return c


def test_landx_scheduler_holds_one_step_and_releases_on_next_output():
    c = _landx_scheduler_connector()
    # Step 1 output: req "a" landed on all ranks -> held out of finished_recving.
    out1 = SimpleNamespace(finished_recving={"a"}, failed_recving=set())
    c.update_connector_output(out1)
    assert out1.finished_recving is None
    assert c._landx_held == {"a"}

    # Step 2 meta: "a" moves into qwen_landx_repack_req_ids (not pre-forward list).
    meta2 = pickle.loads(pickle.dumps(c.build_connector_meta(None)))
    assert meta2.qwen_repack_req_ids == []
    assert meta2.qwen_landx_repack_req_ids == ["a"]
    assert meta2.qwen_drop_req_ids == []
    assert c._landx_held == set() and c._landx_named == ["a"]

    # Step 2 output: "a" is released back into finished_recving (while "b" is held).
    out2 = SimpleNamespace(finished_recving={"b"}, failed_recving=set())
    c.update_connector_output(out2)
    assert out2.finished_recving == {"a"}
    assert c._landx_held == {"b"} and c._landx_named == []


def test_landx_aborted_while_held_is_dropped_and_still_released():
    from vllm.v1.request import RequestStatus

    c = _landx_scheduler_connector()
    req = SimpleNamespace(
        request_id="a",
        status=RequestStatus.WAITING_FOR_REMOTE_KVS,
        is_finished=lambda: False,
    )
    c._loads()["a"] = req

    out1 = SimpleNamespace(finished_recving={"a"}, failed_recving=set())
    c.update_connector_output(out1)
    assert out1.finished_recving is None

    # Client aborts before build_connector_meta.
    req.is_finished = lambda: True
    meta2 = c.build_connector_meta(None)
    assert meta2.qwen_landx_repack_req_ids == []
    assert meta2.qwen_drop_req_ids == ["a"]
    assert c._landx_sched_counts()["dropped"] == 1

    # Next update_connector_output releases "a" so vLLM can free its blocks.
    out2 = SimpleNamespace(finished_recving=None, failed_recving=set())
    c.update_connector_output(out2)
    assert out2.finished_recving == {"a"}


def test_landx_worker_repacks_post_forward_before_deferred_submit_and_falls_back(
    monkeypatch,
):
    events: list[tuple[str, object]] = []
    worker = SimpleNamespace(
        tp_rank=0,
        _staging=SimpleNamespace(
            advance_quarantine=lambda: events.append(("adv", None))
        ),
        repack_landed=lambda names, drop=(): events.append(
            ("repack", (list(names), list(drop)))
        ),
    )
    c = object.__new__(pd_connector.Qwen4ExpRaidenConnector)
    c.connector_worker = worker
    c.connector_scheduler = None
    c._sync_repack = True
    c._landx = True
    c._defer_load_submit = True
    c._deferred_load_submit = None
    monkeypatch.setattr(
        TPURaidenConnector,
        "start_load_kv",
        lambda self, *a, **k: events.append(("submit", a)),
    )

    # Normal step: deferred names are parked in start_load_kv, then executed
    # inside submit_deferred_loads BEFORE the deferred load submit.
    c._connector_metadata = SimpleNamespace(
        qwen_repack_req_ids=[],
        qwen_landx_repack_req_ids=["r1"],
        qwen_drop_req_ids=["d1"],
    )
    c.start_load_kv("payload")
    assert events == [("adv", None), ("repack", ([], ["d1"]))]
    c.submit_deferred_loads()
    assert events == [
        ("adv", None),
        ("repack", ([], ["d1"])),
        ("repack", (["r1"], [])),
        ("submit", ("payload",)),
    ]
    # Second call in the same step is a no-op.
    c.submit_deferred_loads()
    assert len(events) == 4
    assert c._landx_stats()["post_loads"] == 1
    assert c._landx_stats()["fallback_loads"] == 0

    # Fallback: if submit_deferred_loads never ran, next start_load_kv flushes.
    events.clear()
    c._connector_metadata = SimpleNamespace(
        qwen_repack_req_ids=[],
        qwen_landx_repack_req_ids=["r2"],
        qwen_drop_req_ids=[],
    )
    c.start_load_kv("p2")
    events.clear()
    c._connector_metadata = SimpleNamespace(
        qwen_repack_req_ids=[],
        qwen_landx_repack_req_ids=[],
        qwen_drop_req_ids=[],
    )
    c.start_load_kv("p3")
    assert events[0] == ("adv", None)
    assert events[1] == ("repack", (["r2"], []))
    assert c._landx_stats()["fallback_loads"] == 1


# --- QWEN4_EXP_PD_EARLY_POLL -------------------------------------------------


def test_kv_early_poll_refusals_accepts_consumer_raiden_and_refuses_others():
    consumer_cfg = SimpleNamespace(is_kv_consumer=True, is_kv_producer=False)
    producer_cfg = SimpleNamespace(is_kv_consumer=False, is_kv_producer=True)
    both_cfg = SimpleNamespace(is_kv_consumer=True, is_kv_producer=True)

    raiden = object.__new__(pd_connector.Qwen4ExpRaidenConnector)
    assert qr.kv_early_poll_refusals(consumer_cfg, raiden) == []

    assert qr.kv_early_poll_refusals(None, raiden)
    assert qr.kv_early_poll_refusals(producer_cfg, raiden)
    assert qr.kv_early_poll_refusals(both_cfg, raiden)
    assert qr.kv_early_poll_refusals(consumer_cfg, object())

    class SavingRaiden(TPURaidenConnector):
        def wait_for_save(self):
            pass

    saving = object.__new__(SavingRaiden)
    why = qr.kv_early_poll_refusals(consumer_cfg, saving)
    assert len(why) == 1 and "wait_for_save" in why[0]
    assert (
        TPUConnector.wait_for_save is pd_connector.Qwen4ExpRaidenConnector.wait_for_save
    )


def test_kv_early_poll_defers_until_connector_exists_and_caches_result(monkeypatch):
    monkeypatch.setenv("QWEN4_EXP_PD_EARLY_POLL", "1")
    has_group = {"on": False}
    conn = object.__new__(pd_connector.Qwen4ExpRaidenConnector)
    monkeypatch.setattr(qr, "has_kv_transfer_group", lambda: has_group["on"])
    monkeypatch.setattr(qr, "get_kv_transfer_group", lambda: conn)

    runner = object.__new__(qr.Qwen38Runner)
    runner.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True, is_kv_producer=False)
    )

    # Memory-profiling dummy run before KV connector exists: returns False and
    # does NOT cache _kv_early_poll_on.
    assert runner._kv_early_poll() is False
    assert "_kv_early_poll_on" not in runner.__dict__

    # First real step with connector present engages and caches True.
    has_group["on"] = True
    assert runner._kv_early_poll() is True
    assert runner._kv_early_poll_on is True

    # Early poll runs wait_for_save + super().get_finished_kv_transfers once,
    # and the post-drafter get_finished_kv_transfers consumes the cached 7-tuple.
    calls: list[str] = []
    sentinel = ({"s1"}, {"r1"}, set(), None, set(), None, None)
    runner.maybe_wait_for_kv_save = lambda *a, **k: calls.append("wait")
    monkeypatch.setattr(
        qr.TPUModelRunner,
        "get_finished_kv_transfers",
        lambda self, so: calls.append("poll") or sentinel,
    )
    runner._early_poll_kv_connector(SimpleNamespace(finished_req_ids=set()))
    assert calls == ["wait", "poll"]
    assert runner.get_finished_kv_transfers(SimpleNamespace()) is sentinel
    assert calls == ["wait", "poll"]
    # Subsequent step polls normally again (cache was popped).
    assert runner.get_finished_kv_transfers(SimpleNamespace()) is sentinel
    assert calls == ["wait", "poll", "poll"]


def test_kv_early_poll_raises_when_refused(monkeypatch):
    monkeypatch.setenv("QWEN4_EXP_PD_EARLY_POLL", "1")
    monkeypatch.setattr(qr, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(
        qr,
        "get_kv_transfer_group",
        lambda: object.__new__(pd_connector.Qwen4ExpRaidenConnector),
    )
    runner = object.__new__(qr.Qwen38Runner)
    runner.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_consumer=False, is_kv_producer=True)
    )
    with pytest.raises(ValueError, match="QWEN4_EXP_PD_EARLY_POLL is refused"):
        runner._kv_early_poll()
