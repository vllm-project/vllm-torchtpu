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
"""CPU tests for dw1024v29 (Decode 25.2 ms/step host-bubble elimination):
1. Fused single-module packed draft landing unpack (1 H2D pairs tensor +
   1 compiled call across all 5 draft layers instead of 6 H2D + 11 launches)
   with exact bit-for-bit parity, one-shot fallback, and env kill-switch.
2. Coalesced `_stage3_finish_landings_batch` (1 copy + 1 flush + 1 fence
   across all completed draft parts in a step, crash-safe retire on error).
3. 1-RTT `int32` `all_reduce(MIN)` in `_stage3_sync_landings` with 60-bit
   blake2b key-set agreement, mismatch fallback, >128 overflow fallback, and
   env kill-switch.
4. Batched 1-RTT staging barrier in `_pump_stage3_owned_chunks` (1 collective
   for all k dispatched chunks instead of k sequential `all_gather_object`s).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.raiden import draft_packed, owned_packed
from vllm_torchtpu.kernels import partial_kv_update as pku


def _make_packed_draft_fixture(num_slots: int = 32, layers: int = 5):
    page_shape = (32, 4, 128)  # 2 pieces x 16 word rows x (4, 128)
    layout = draft_packed.packed_draft_layout(page_shape, layers=layers, pieces=2)
    rng = np.random.default_rng(20261225)
    buf = torch.from_numpy(
        rng.integers(0, 255, size=(num_slots, *layout.row_shape()), dtype=np.uint8)
    )
    views_fused = [
        torch.zeros((num_slots, *page_shape), dtype=torch.uint8)
        for _ in range(layers)
    ]
    views_ref = [v.clone() for v in views_fused]
    return buf, views_fused, views_ref, layout, page_shape


def test_packed_draft_fused_unpack_bit_exact_and_single_call(monkeypatch):
    buf, views_fused, views_ref, layout, page_shape = _make_packed_draft_fixture()
    src_rows = [3, 7, 1, 19, 12]
    dst_rows = [10, 2, 25, 0, 14]

    # Reference per-layer unpack_layer + index_copy_.
    src_t = torch.tensor(src_rows, dtype=torch.int64)
    dst_t = torch.tensor(dst_rows, dtype=torch.int64)
    gathered = buf.index_select(0, src_t)
    for l_idx, view in enumerate(views_ref):
        vals = draft_packed.unpack_layer(gathered, layout, l_idx, page_shape).contiguous()
        view.index_copy_(0, dst_t, vals)

    # Simulate fused unpack executing the exact reshaped scatter math on CPU.
    fused_calls = []

    def fake_fused_unpack(views, pbuf, pairs, playout):
        fused_calls.append((len(views), tuple(pairs.shape), pairs.dtype))
        src = pairs[0].to(torch.int64)
        dst = pairs[1].to(torch.int64)
        rows = pbuf.index_select(0, src)
        n = int(rows.shape[0])
        unpacked = rows.reshape(
            n, playout.pieces, playout.layers, playout.piece_rows, *playout.word_shape
        )
        for l_idx, view in enumerate(views):
            vals = unpacked[:, :, l_idx].reshape(n, *view.shape[1:]).contiguous()
            view.index_copy_(0, dst, vals)
        return list(views)

    monkeypatch.setattr(pku, "pallas_unpack_packed_draft_landing_", fake_fused_unpack)
    monkeypatch.delenv("TPU_RAIDEN_STAGE3_DRAFT_FUSED_UNPACK", raising=False)

    w = object.__new__(tc.TPURaidenConnectorWorker)
    w._stage3_draft_packed_buf = buf
    w._stage3_draft_packed_layout = layout
    w._stage3_draft_packed_layers = [(i, f"draft.{i}", i) for i in range(5)]
    ctx = {f"draft.{i}": SimpleNamespace(kv_cache=views_fused[i]) for i in range(5)}
    w.runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context=ctx)
        )
    )

    out = w._stage3_copy_packed_landing(src_rows, dst_rows)
    assert len(out) == 5
    # ONE fused call with ONE (2, 128) int32 pairs tensor!
    assert fused_calls == [(5, (2, tc._DRAFT_LANDING_COPY_ROWS), torch.int32)]
    for vf, vr in zip(views_fused, views_ref):
        assert torch.equal(vf, vr)


def test_packed_draft_fused_unpack_fallback_and_killswitch(monkeypatch):
    buf, views, views_ref, layout, page_shape = _make_packed_draft_fixture()
    src_rows = [2, 5]
    dst_rows = [8, 1]
    gathered = buf.index_select(0, torch.tensor(src_rows, dtype=torch.int64))
    for l_idx, view in enumerate(views_ref):
        vals = draft_packed.unpack_layer(gathered, layout, l_idx, page_shape).contiguous()
        view.index_copy_(0, torch.tensor(dst_rows, dtype=torch.int64), vals)

    # 1. Fused raises once -> falls back to per-layer pallas_index_copy_ (NOT eager).
    fused_attempts = 0
    per_layer_calls = 0

    def broken_fused(*_a, **_kw):
        nonlocal fused_attempts
        fused_attempts += 1
        raise RuntimeError("simulated fused failure")

    def fake_per_layer(view, dst, vals):
        nonlocal per_layer_calls
        per_layer_calls += 1
        view.index_copy_(0, dst.to(torch.int64), vals)
        return view

    monkeypatch.setattr(pku, "pallas_unpack_packed_draft_landing_", broken_fused)
    monkeypatch.setattr(pku, "pallas_index_copy_", fake_per_layer)

    w = object.__new__(tc.TPURaidenConnectorWorker)
    w._stage3_draft_packed_buf = buf
    w._stage3_draft_packed_layout = layout
    w._stage3_draft_packed_layers = [(i, f"draft.{i}", i) for i in range(5)]
    ctx = {f"draft.{i}": SimpleNamespace(kv_cache=views[i]) for i in range(5)}
    w.runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context=ctx)
        )
    )

    w._stage3_copy_packed_landing(src_rows, dst_rows)
    assert fused_attempts == 1
    assert per_layer_calls == 5
    assert w._stage3_packed_draft_fused_failed is True
    assert not getattr(w, "_stage3_landing_eager", False)
    for v, vr in zip(views, views_ref):
        assert torch.equal(v, vr)

    # Second call skips broken fused immediately.
    w._stage3_copy_packed_landing(src_rows, dst_rows)
    assert fused_attempts == 1
    assert per_layer_calls == 10

    # 2. Kill-switch TPU_RAIDEN_STAGE3_DRAFT_FUSED_UNPACK=0 bypasses fused completely.
    w._stage3_packed_draft_fused_failed = False
    monkeypatch.setenv("TPU_RAIDEN_STAGE3_DRAFT_FUSED_UNPACK", "0")
    w._stage3_copy_packed_landing(src_rows, dst_rows)
    assert fused_attempts == 1
    assert per_layer_calls == 15


def test_finish_landings_batch_coalesces_copy_flush_and_fence(monkeypatch):
    events = []
    monkeypatch.setattr(
        tc, "synchronize_tensors", lambda tensors, wait=False: events.append(("sync", len(tensors)))
    )
    fence_obj = object()
    monkeypatch.setattr(
        tc, "record_fence_event", lambda: (events.append(("fence", 1)), fence_obj)[1]
    )

    w = object.__new__(tc.TPURaidenConnectorWorker)
    w._stage3_draft_landing_rows = {
        "p0": ([1, 2], [10, 20]),
        "p1": ([3, 4, 5], [30, 40, 50]),
        "p2": ([6], [60]),
    }
    w._stage3_draft_landing_retired = {}
    w._stage3_draft_landing_fences = {}
    w._stage3_copy_landing = lambda lr, sr: (
        events.append(("copy", list(lr), list(sr))),
        ["v0", "v1"],
    )[1]

    w._stage3_finish_landings_batch(["p0", "p1", "missing", "p2"])

    assert events == [
        ("copy", [1, 2, 3, 4, 5, 6], [10, 20, 30, 40, 50, 60]),
        ("sync", 2),
        ("fence", 1),
    ]
    assert w._stage3_draft_landing_rows == {}
    assert w._stage3_draft_landing_retired == {"p0": [1, 2], "p1": [3, 4, 5], "p2": [6]}
    assert w._stage3_draft_landing_fences == {
        "p0": fence_obj,
        "p1": fence_obj,
        "p2": fence_obj,
    }

    # Crash-path: copy raises -> rows are STILL retired so zero rows leak.
    w._stage3_draft_landing_rows = {"p3": ([7, 8], [70, 80])}
    w._stage3_copy_landing = lambda lr, sr: (_ for _ in ()).throw(RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        w._stage3_finish_landings_batch(["p3"])
    assert w._stage3_draft_landing_retired["p3"] == [7, 8]


def _make_sync_worker(retired_flags, draft_rows, draft_retired, target_parts):
    w = object.__new__(tc.TPURaidenConnectorWorker)
    w._stage3_draft_landing = {"layer0": object()}
    w._stage3_draft_landing_free = [0, 1]
    w._stage3_draft_landing_rows = dict(draft_rows)
    w._stage3_draft_landing_retired = {k: list(v) for k, v in draft_retired.items()}
    w._stage3_draft_landing_fences = {k: f"{k}_f" for k in draft_retired}

    tl = owned_packed.TargetLanding(256)
    for pid, dp, is_retired in target_parts:
        tl.take(pid, [0, 1], draft_part=dp, owner=True)
        if is_retired:
            tl.finish(pid, None, fence=lambda p=pid: f"{p}_f")
    w._stage3_target_landing = tl
    return w, tl


def test_stage3_sync_landings_fast_all_reduce_match_and_fallbacks(monkeypatch):
    retired_flags = {
        "d1_f": True,
        "d2_f": False,
        "t1_f": True,
        "t2_f": True,
    }
    monkeypatch.setattr(tc, "event_is_retired", lambda ev: retired_flags.get(ev, True))
    monkeypatch.setattr(tc, "_can_use_fast_cpu_all_reduce", lambda _g: True)

    # 1. Positive: 2 ranks share exact same key universe; rank 1 has d1 & t1 ready,
    #    NOT t2. 1 all_reduce, 0 all_gather_object!
    w0, tl0 = _make_sync_worker(
        retired_flags,
        draft_rows={"d3": ([6], [6])},
        draft_retired={"d1": [2, 3], "d2": [4, 5]},
        target_parts=[("t1", "d1", True), ("t2", "d2", True), ("t3", "d3", False)],
    )
    ar_calls = 0
    ag_calls = 0

    def fake_all_reduce_match(tensor, op=None, group=None):
        nonlocal ar_calls
        ar_calls += 1
        # Simulate rank 1: identical header (0..7), d_all=[d1,d2,d3] -> [1,0,0],
        # t_all=[t1,t2,t3] -> [1,0,0] (t2 NOT ready on rank 1).
        r1 = tensor.clone()
        r1[8 + 3 + 1] = 0  # t2 not ready on rank 1
        tensor.copy_(torch.minimum(tensor, r1))

    def fail_if_called(*_a, **_kw):
        nonlocal ag_calls
        ag_calls += 1
        raise AssertionError("all_gather_object should not be called on hash match")

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce_match)
    monkeypatch.setattr(torch.distributed, "all_gather_object", fail_if_called)

    tp_group = SimpleNamespace(world_size=2, cpu_group="fake-pg")
    w0._stage3_sync_landings(tp_group)

    assert ar_calls == 1
    assert ag_calls == 0
    assert w0._stage3_draft_landing_free == [2, 3, 0, 1]
    assert "d1" not in w0._stage3_draft_landing_retired
    assert "d2" in w0._stage3_draft_landing_retired
    assert "t1" not in tl0.retired and "t2" in tl0.retired

    # 2. Negative control: rank 1 has different key universe -> hash disagrees ->
    #    cleanly falls back to all_gather_object.
    w1, tl1 = _make_sync_worker(
        retired_flags,
        draft_rows={},
        draft_retired={"d1": [2, 3]},
        target_parts=[("t1", "d1", True)],
    )
    ar_calls = 0
    ag_calls = 0

    def fake_all_reduce_mismatch(tensor, op=None, group=None):
        nonlocal ar_calls
        ar_calls += 1
        # Perturb hash word to simulate another rank having a different key set.
        r1 = tensor.clone()
        r1[4] = tensor[4] ^ 12345
        r1[5] = -r1[4]
        tensor.copy_(torch.minimum(tensor, r1))

    def fake_all_gather(out, obj, group=None):
        nonlocal ag_calls
        ag_calls += 1
        out[0] = obj
        out[1] = (["d1"], ["t1"])

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce_mismatch)
    monkeypatch.setattr(torch.distributed, "all_gather_object", fake_all_gather)

    w1._stage3_sync_landings(tp_group)
    assert ar_calls == 1
    assert ag_calls == 1
    assert w1._stage3_draft_landing_free == [2, 3, 0, 1]
    assert "t1" not in tl1.retired

    # 3. Negative control: > _FAST_SYNC_MAX_PARTS -> sentinel -1 -> falls back cleanly.
    w2, _ = _make_sync_worker(
        retired_flags,
        draft_rows={f"d{i}": ([i], [i]) for i in range(tc._FAST_SYNC_MAX_PARTS + 5)},
        draft_retired={"d_done": [99]},
        target_parts=[("t_done", "d_done", True)],
    )
    ar_calls = 0
    ag_calls = 0
    seen_sentinel = []

    def fake_all_reduce_overflow(tensor, op=None, group=None):
        nonlocal ar_calls
        ar_calls += 1
        seen_sentinel.append(int(tensor[0].item()))

    def fake_all_gather_overflow(out, obj, group=None):
        nonlocal ag_calls
        ag_calls += 1
        out[0] = obj
        out[1] = (["d_done"], ["t_done"])

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce_overflow)
    monkeypatch.setattr(torch.distributed, "all_gather_object", fake_all_gather_overflow)

    w2._stage3_sync_landings(tp_group)
    assert ar_calls == 1
    assert seen_sentinel == [-1]
    assert ag_calls == 1
    assert "d_done" not in w2._stage3_draft_landing_retired


def test_pump_stage3_owned_chunks_batches_staging_barrier_to_one_all_reduce(monkeypatch):
    monkeypatch.setattr(tc, "_can_use_fast_cpu_all_reduce", lambda _g: True)

    w = object.__new__(tc.TPURaidenConnectorWorker)
    w._stage3_pull_park_exempt = False
    w._stage3_draft_landing = None
    w._stage3_target_landing = None
    w._stage3_parked_status_probe = False
    w.tp_rank = 0
    w.tp_size = 2
    w._stage3_chunk_inflight = {}
    w._stage3_chunked = {}
    w._stage3_packed = None
    w._stage3_owned_pages_per_rank = 0
    w._stage3_submitted_loads = {}
    w._stage3_submitted_load_tokens = {}
    w._stage3_submitted_load_metas = {}
    w._stage3_load_start_times = {}
    w._load_block_ids = {}
    w._stage3_source_req_ids = {}
    w._stage3_destination_req_ids = {}
    w._raiden_work_unit = "u0"
    w._raiden_destination_work_units = lambda: ["u0", "u1"]
    w._stage3_sync_landings = lambda _g: None
    w._plan_stage3_owned_chunks = lambda now=0.0: (["c0", "c1", "c2", "c3"], [])
    w._stage3_fetch_watchdog_expired = lambda: []
    w._stage_stage3_submit_task = lambda pending, sync: SimpleNamespace(
        id=pending.destination_req_id
    )

    dispatched = []
    failed = []
    w._dispatch_stage3_load_submit = lambda pending, sync: dispatched.append(
        pending.destination_req_id
    )
    w._record_stage3_load_failure = lambda req_id, blocks: failed.append(req_id)

    ar_calls = []

    def fake_all_reduce(tensor, op=None, group=None):
        ar_calls.append(tensor.tolist())
        # Rank 1 fails staging on c2 only!
        r1 = torch.tensor([1, 1, 0, 1], dtype=torch.int32)
        tensor.copy_(torch.minimum(tensor, r1))

    def fail_ag(*_a, **_kw):
        raise AssertionError("all_gather_object should not run when fast all_reduce is on")

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(torch.distributed, "all_gather_object", fail_ag)

    fake_tp = SimpleNamespace(
        world_size=2,
        cpu_group="fake-pg",
        broadcast_object=lambda obj, src=0: obj,
    )
    w._stage3_owned_chunk_queue = [
        tc._Stage3QueuedChunk(
            f"c{i}",
            "parent",
            SimpleNamespace(
                uuid=100 + i,
                num_tokens=16384,
                source_req_id=f"src-{i}",
                local_block_ids=[i * 2, i * 2 + 1],
                src_controller_address="10.0.0.1:28000",
            ),
            "10.0.0.2:28000",
            fake_tp,
        )
        for i in range(4)
    ]

    w._pump_stage3_owned_chunks()
    # ONE 4-element int32 all_reduce instead of 4 sequential all_gather_objects!
    assert ar_calls == [[1, 1, 1, 1]]
    assert dispatched == ["c0", "c1", "c3"]
    assert failed == ["c2"]
    assert w._stage3_batch_stage_collect is None
