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
"""pp_stage3_pull_chunk_tokens: a packed pipeline producer registers a long
Stage-3 send as pull chunks (``f"{req_id}.c{k}"``, uuid + k), frees each
chunk at its own terminal, chains the chunks' TTLs, and reports the base
request's finished_sending exactly once."""

import threading
import types

import pytest

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    SendMeta,
    TPUConnectorMetadata,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
    lower_packed_pipeline_spans,
)

from .test_raiden_minimax_pipeline import (
    _needs_model_plan,
    _packed_env,
    _packed_worker,
    _plan_config,
    _pp8_stage_caches,
    _stage_pools,
)

CHUNK = 1024  # 128-token pages x destination DCP 8


def test_chunk_ranges_and_keys():
    assert tc._stage3_pull_chunks(5000, 0) == []
    assert tc._stage3_pull_chunks(1024, 1024) == []
    assert tc._stage3_pull_chunks(2500, 1024) == [(0, 1024), (1024, 2048), (2048, 2500)]
    assert tc._stage3_pull_chunks(2048, 1024) == [(0, 1024), (1024, 2048)]
    assert tc._stage3_pull_chunk_key("r", 41, 0) == ("r.c0", 41)
    assert tc._stage3_pull_chunk_key("r", 41, 3) == ("r.c3", 44)
    assert tc._stage3_pull_chunk_key("r", 2**63 - 1, 1) == ("r.c1", 0)


@_needs_model_plan
@pytest.mark.parametrize(
    ("profile", "pp", "packed", "expected"),
    (
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-chunk", 8, 8192, 4096),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18", 8, 8192, 4096),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18x6", 8, 8192, 4096),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18k", 8, 8192, 4096),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-chunk", 8, 0, 0),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-chunk", 1, 8192, 0),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv", 8, 8192, 0),
        (None, 8, 8192, 0),
    ),
)
def test_chunk_tokens_by_profile(profile, pp, packed, expected):
    cfg = _plan_config(profile=profile, pp=pp, packed_staging_rows=packed)
    assert tc._stage3_pull_chunk_tokens(cfg) == expected


class _CtlFacade:
    """Controller facade recording registrations and their lifecycle."""

    def __init__(self, inner, unclaimed=True):
        self._inner = inner
        self.request_blocks = inner.request_blocks
        self.completed = []
        self.cancelled = []
        self.released = []
        self.unclaimed = unclaimed

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def complete_request_blocks(self, *, req_id, uuid, unit):
        self.completed.append((req_id, uuid))

    def cancel_request_blocks_if_unclaimed(self, *, req_id, uuid):
        self.cancelled.append((req_id, uuid))
        return self.unclaimed

    def release_request_blocks(self, *, req_id, uuid):
        self.released.append((req_id, uuid))


def _last_stage(monkeypatch, chunk_tokens):
    full, stages = _pp8_stage_caches()
    _packed_env(monkeypatch, 7, [_stage_pools(c) for c in stages])
    monkeypatch.setattr(tc, "_stage3_pull_chunk_tokens", lambda _c: chunk_tokens)
    last, facade = _packed_worker(
        monkeypatch, producer=True, caches=stages[7], tp_size=1
    )
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging."
        "pack_blocks_chunked",
        lambda staging, blocks, rows, chunk_max: None,
    )
    last.runner = types.SimpleNamespace()
    last._flattened_kv_cache_tensors = lambda: []
    ctl = _CtlFacade(facade)
    last._require_stage3_controller = lambda: (ctl, "10.0.0.9:1")
    terminals = {"done": [], "failed": []}

    def _poll_stats():
        done, failed = terminals["done"], terminals["failed"]
        terminals["done"], terminals["failed"] = [], []
        return done, [], failed

    engine = types.SimpleNamespace(poll_stats=_poll_stats)
    monkeypatch.setattr(last, "_ensure_raiden_transfer_engine", lambda: engine)
    return last, ctl, terminals


def _send(num_tokens, *, uuid=11, first=100, ahead=False, expiration_time=4e9):
    pages = (num_tokens + 127) // 128
    return SendMeta(
        uuid=uuid,
        local_block_ids=list(range(first, first + pages)),
        expiration_time=expiration_time,
        num_tokens=num_tokens,
        registered_ahead=ahead,
    )


def _span_set(reg, row_base_by_tag):
    """(tag, src row, src off, dst off, size, unit) of one registration,
    destination offsets shifted to the request's row space."""
    out = set()
    for pool in reg["pool_spans"]:
        base = row_base_by_tag.get(pool.tag, 0)
        for span in pool.spans:
            out.add(
                (
                    pool.tag,
                    pool.block_ids[span.src_block_ordinal],
                    span.src_offset_bytes,
                    span.dst_offset_bytes + base,
                    span.size_bytes,
                    span.dst_unit_ordinal,
                )
            )
    return out


def test_long_send_registers_chunks_with_whole_request_spans(monkeypatch):
    last, ctl, _ = _last_stage(monkeypatch, CHUNK)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    regs = ctl.request_blocks
    assert [(r["req_id"], r["uuid"], len(r["block_ids"])) for r in regs] == [
        ("r0.c0", 11, 8),
        ("r0.c1", 12, 8),
        ("r0.c2", 13, 4),
    ]
    rows = [b for r in regs for b in r["block_ids"]]
    assert len(set(rows)) == 20
    packed = last._stage3_packed
    assert "r0" not in packed.send_rows
    assert {k: len(v) for k, v in packed.send_rows.items()} == {
        "r0.c0": 8,
        "r0.c1": 8,
        "r0.c2": 4,
    }
    assert set(last._stage3_registered_sends) == {"r0.c0", "r0.c1", "r0.c2"}
    assert last._stage3_chunked_sends["r0"].chunk_ids == ("r0.c0", "r0.c1", "r0.c2")
    # Chained TTL: only the lowest live chunk is armed.
    exp = [last._stage3_registered_sends[f"r0.c{k}"].expiration_time for k in range(3)]
    assert exp[0] < float("inf") and exp[1:] == [float("inf")] * 2

    # Per-chunk spans, rebased, equal the whole-request lowering exactly.
    lowering = last._stage3_packed_lowering
    whole = set()
    chunked = set()
    for layer in lowering["layers"]:
        kw = dict(
            page_tokens=128,
            dst_dcp_size=lowering["dst_dcp_size"],
            dst_row_bytes=layer.dst_live_bytes,
            segments=layer.segments,
            draft_pages=layer.draft_pages,
            draft_heads=lowering["draft_heads"],
            draft_head_ranks=lowering["draft_head_ranks"],
        )
        whole |= _span_set(
            {
                "pool_spans": [
                    lower_packed_pipeline_spans(
                        tag=layer.tag, num_tokens=2500, block_ids=rows, **kw
                    )
                ]
            },
            {},
        )
    row_bytes = {layer.tag: layer.dst_live_bytes for layer in lowering["layers"]}
    for k, reg in enumerate(regs):
        # A 1024-token chunk is one destination row.
        chunked |= _span_set(reg, {t: k * b for t, b in row_bytes.items()})
    assert chunked == whole


def test_short_send_and_knob_off_register_whole(monkeypatch):
    last, ctl, _ = _last_stage(monkeypatch, CHUNK)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(1024)}))
    assert [r["req_id"] for r in ctl.request_blocks] == ["r0"]
    assert not last._stage3_chunked_sends


def test_knob_off_is_unchanged(monkeypatch):
    last, ctl, _ = _last_stage(monkeypatch, 0)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    assert [(r["req_id"], r["uuid"]) for r in ctl.request_blocks] == [("r0", 11)]
    assert set(last._stage3_packed.send_rows) == {"r0"}


def test_misaligned_chunk_is_refused(monkeypatch):
    last, _, _ = _last_stage(monkeypatch, 512)
    with pytest.raises(ValueError, match="multiple of page_tokens x dst_dcp"):
        last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))


def test_finished_sending_once_after_every_chunk(monkeypatch):
    last, ctl, terminals = _last_stage(monkeypatch, CHUNK)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    packed = last._stage3_packed
    free0 = len(packed.rows._free) if hasattr(packed.rows, "_free") else None

    terminals["done"] = ["r0.c0"]
    done, _ = last.get_finished(set())
    assert "r0" not in done and "r0.c0" not in done
    assert ctl.completed == [("r0.c0", 11)]
    assert "r0.c0" not in packed.send_rows
    # The next chunk's TTL starts.
    assert last._stage3_registered_sends["r0.c1"].expiration_time < float("inf")

    # Out of order: c2 before c1.
    terminals["done"] = ["r0.c2"]
    done, _ = last.get_finished(set())
    assert "r0" not in done
    terminals["done"] = ["r0.c1"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    assert [c for c, _ in ctl.completed] == ["r0.c0", "r0.c2", "r0.c1"]
    assert not packed.send_rows
    assert not last._stage3_registered_sends
    assert not last._stage3_chunked_sends and not last._stage3_chunk_parent
    assert "r0" in last._stage3_terminal_sends
    if free0 is not None:
        assert len(packed.rows._free) == free0 + 20
    # Never again.
    terminals["done"] = ["r0.c1"]
    done, _ = last.get_finished(set())
    assert "r0" not in done and "r0.c1" not in done


def test_failed_chunk_still_one_report(monkeypatch):
    last, ctl, terminals = _last_stage(monkeypatch, CHUNK)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    terminals["failed"] = ["r0.c1"]
    terminals["done"] = ["r0.c0", "r0.c2"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}


def test_expired_chunk_cancels_later_unclaimed_chunks(monkeypatch):
    last, ctl, _ = _last_stage(monkeypatch, CHUNK)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(3500)}))
    reg = last._stage3_registered_sends["r0.c0"]
    last._stage3_registered_sends["r0.c0"] = tc.dataclasses.replace(
        reg, expiration_time=0.0
    )
    done, _ = last.get_finished(set())
    assert sorted(ctl.cancelled) == [
        ("r0.c0", 11),
        ("r0.c1", 12),
        ("r0.c2", 13),
        ("r0.c3", 14),
    ]
    assert done == {"r0"}
    assert ctl.completed == []  # cancelled: nothing to complete
    assert not last._stage3_packed.send_rows


def test_consumer_cancel_of_one_chunk_does_not_cascade(monkeypatch):
    """A chunk the consumer skipped (prefix hit) is cancelled alone; the
    request is reported only when the pulled chunks finish."""
    last, ctl, terminals = _last_stage(monkeypatch, CHUNK)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    last._stage3_send_outcomes["r0.c0"] = "cancelled"  # as the status probe
    done, _ = last.get_finished(set())
    assert "r0" not in done and ctl.cancelled == []
    assert last._stage3_registered_sends["r0.c1"].expiration_time < float("inf")
    terminals["done"] = ["r0.c1", "r0.c2"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}


def test_registered_ahead_chunks_arm_at_finish(monkeypatch):
    last, ctl, _ = _last_stage(monkeypatch, CHUNK)
    last.process_send_load(
        TPUConnectorMetadata(reqs_to_send={"r0": _send(2500, ahead=True)})
    )
    tc.TPUConnector.wait_for_save(types.SimpleNamespace(connector_worker=last))
    regs = last._stage3_registered_sends
    assert all(regs[f"r0.c{k}"].finish_pending for k in range(3))
    assert all(regs[f"r0.c{k}"].expiration_time == float("inf") for k in range(3))
    last.get_finished({"r0"})
    assert not any(regs[f"r0.c{k}"].finish_pending for k in range(3))
    assert regs["r0.c0"].expiration_time < float("inf")
    assert regs["r0.c1"].expiration_time == float("inf")


def test_replayed_send_of_chunked_request_is_ignored(monkeypatch):
    last, ctl, _ = _last_stage(monkeypatch, CHUNK)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    assert len(ctl.request_blocks) == 3
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        last.process_send_load(
            TPUConnectorMetadata(reqs_to_send={"r0": _send(2500, uuid=99)})
        )


def test_lease_hint_is_one_chunk(monkeypatch):
    monkeypatch.setenv("TPU_RAIDEN_POOL_STAGING_LEASES", "4")
    seen = {}
    from . import test_raiden_minimax_pipeline as mp

    def _register(self, pools, **kwargs):
        seen.update(kwargs)
        return {"admitted": True, "pools": len(pools)}

    monkeypatch.setattr(mp._Engine, "register_pools", _register)
    _last_stage(monkeypatch, 4096)
    hints = seen["staging_blocks_per_pool"]
    assert hints and all(h == 4096 // 128 for h in hints)


class _GatedCtlFacade(_CtlFacade):
    """Registration blocks until `gate` is set; `errors[req_id]` makes that
    registration raise instead."""

    def __init__(self, inner):
        super().__init__(inner)
        self.gate = threading.Event()
        self.started = threading.Event()
        self.threads = []
        self.errors = {}

    def register_request_blocks(self, **kwargs):
        self.threads.append(threading.current_thread().name)
        self.started.set()
        assert self.gate.wait(10)
        error = self.errors.get(kwargs["req_id"])
        if error is not None:
            raise error
        self._inner.register_request_blocks(**kwargs)


def _async_chunk_stage(monkeypatch):
    last, ctl, terminals = _last_stage(monkeypatch, CHUNK)
    gated = _GatedCtlFacade(ctl._inner)
    last._require_stage3_controller = lambda: (gated, "10.0.0.9:1")
    last._stage3_register_async = True
    return last, gated, terminals


def test_register_async_registers_chunks_in_order_on_worker(monkeypatch):
    """Chunk + register_async: every chunk lowers and registers on the
    worker, c0..cN-1 in order; the step returns while they block, a finish
    arriving meanwhile is applied at completion, and the registrations,
    rows and chained TTL equal the step-path ones."""
    last, gated, terminals = _async_chunk_stage(monkeypatch)
    packed = last._stage3_packed
    free_before = packed.rows.num_free
    last.process_send_load(
        TPUConnectorMetadata(reqs_to_send={"r0": _send(2500, ahead=True)})
    )
    tc.TPUConnector.wait_for_save(types.SimpleNamespace(connector_worker=last))
    assert gated.started.wait(10)
    assert "r0" in last._stage3_register_inflight
    assert not last._stage3_chunked_sends and not last._stage3_registered_sends
    assert set(packed.send_rows) == {"r0"}  # the base holds the rows meanwhile
    last.get_finished({"r0"})  # finish while still registering
    assert "r0" in last._stage3_packed_finished_ahead
    gated.gate.set()
    last._complete_stage3_async_registrations(wait_for=("r0",))
    assert gated.threads == ["stage3-register_0"] * 3
    async_regs = list(gated.request_blocks)
    assert [(r["req_id"], r["uuid"]) for r in async_regs] == [
        ("r0.c0", 11),
        ("r0.c1", 12),
        ("r0.c2", 13),
    ]
    assert not last._stage3_register_inflight
    assert "r0" not in last._stage3_packed_finished_ahead
    assert {k: len(v) for k, v in packed.send_rows.items()} == {
        "r0.c0": 8,
        "r0.c1": 8,
        "r0.c2": 4,
    }
    assert packed.rows.num_free == free_before - 20
    regs = last._stage3_registered_sends
    assert not any(regs[f"r0.c{k}"].finish_pending for k in range(3))
    assert regs["r0.c0"].expiration_time < float("inf")
    assert regs["r0.c1"].expiration_time == float("inf")

    sync, sync_ctl, _ = _last_stage(monkeypatch, CHUNK)
    sync.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    for a, s in zip(async_regs, sync_ctl.request_blocks, strict=True):
        assert (a["req_id"], a["uuid"]) == (s["req_id"], s["uuid"])
        assert a["block_ids"] == s["block_ids"]
        assert a["pool_spans"] == s["pool_spans"]

    # The chunks then finish as on the step path: one report.
    terminals["done"] = ["r0.c0", "r0.c1", "r0.c2"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    assert not packed.send_rows
    assert packed.rows.num_free == free_before


def test_register_async_chunk_cancel_and_error(monkeypatch):
    """A chunk the consumer already cancelled is tombstoned alone at
    completion; an error on the first chunk returns every row and raises on
    the step thread."""
    last, gated, terminals = _async_chunk_stage(monkeypatch)
    packed = last._stage3_packed
    free_before = packed.rows.num_free
    gated.errors["r0.c1"] = RuntimeError(tc._STAGE3_REGISTRATION_CANCELLED_ERROR)
    gated.gate.set()
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    last._complete_stage3_async_registrations(wait_for=("r0",))
    assert set(packed.send_rows) == {"r0.c0", "r0.c2"}
    assert set(last._stage3_registered_sends) == {"r0.c0", "r0.c2"}
    assert packed.rows.num_free == free_before - 12
    terminals["done"] = ["r0.c0", "r0.c2"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}

    last, gated, _ = _async_chunk_stage(monkeypatch)
    packed = last._stage3_packed
    free_before = packed.rows.num_free
    gated.errors["r1.c0"] = ValueError("boom")
    gated.gate.set()
    last.process_send_load(
        TPUConnectorMetadata(reqs_to_send={"r1": _send(2500, uuid=21)})
    )
    with pytest.raises(ValueError, match="boom"):
        last._complete_stage3_async_registrations(wait_for=("r1",))
    assert len(gated.request_blocks) == 0
    assert not packed.send_rows and not last._stage3_chunked_sends
    assert packed.rows.num_free == free_before


def test_pack_sync_deferred_chunks_register_only_after_the_fence(monkeypatch):
    """Chunk + register_async + pp_stage3_pack_sync_deferred: no blocking
    staging sync on the step thread; no chunk registers before the pack
    fence completes, then all of them, in order."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import packed_staging

    last, gated, _ = _async_chunk_stage(monkeypatch)
    last._stage3_pack_sync_deferred = True
    gated.gate.set()
    released = threading.Event()
    order: list[str] = []

    class Fence:
        def synchronize(self):
            assert released.wait(10)
            order.append("fence")

    waits: list[bool] = []
    monkeypatch.setattr(packed_staging, "record_fence_event", Fence)
    monkeypatch.setattr(
        packed_staging,
        "synchronize_tensors",
        lambda tensors, wait=True: waits.append(wait),
    )
    inner = gated.register_request_blocks

    def register(**kwargs):
        order.append(kwargs["req_id"])
        inner(**kwargs)

    gated.register_request_blocks = register
    last.process_send_load(
        TPUConnectorMetadata(reqs_to_send={"r0": _send(2500, ahead=True)})
    )
    tc.TPUConnector.wait_for_save(types.SimpleNamespace(connector_worker=last))
    assert waits == [False]
    assert "r0" in last._stage3_register_inflight
    assert not gated.started.is_set() and order == []
    released.set()
    last._complete_stage3_async_registrations(wait_for=("r0",))
    assert order == ["fence", "r0.c0", "r0.c1", "r0.c2"]
    assert not last._stage3_register_inflight


# pp_stage3_chunk_staging: staging rows taken, packed and registered per pull
# chunk, at most W chunks of a request packed but not terminal.


def _cs_stage(monkeypatch, window, *, free_rows=None, gate=True):
    last, gated, terminals = _async_chunk_stage(monkeypatch)
    last._stage3_chunk_staging = window
    if gate:
        gated.gate.set()
    packed = last._stage3_packed
    if free_rows is not None:
        packed.rows.take(packed.rows.num_free - free_rows)
    return last, gated, terminals, packed


def _settle(last):
    last._complete_stage3_async_registrations(
        wait_for=tuple(last._stage3_register_inflight)
    )


def _registered(gated):
    return [r["req_id"] for r in gated.request_blocks]


@pytest.mark.parametrize(
    ("profile", "pp", "expected"),
    (
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs", 8, 8),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16", 8, 16),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd", 8, 0),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs", 1, 0),
        ("agentx-disagg-prefill-pp", 8, 0),
    ),
)
def test_stage3_chunk_staging_by_profile(profile, pp, expected):
    cfg = _plan_config(profile=profile, pp=pp, packed_staging_rows=16384)
    assert tc._stage3_chunk_staging(cfg) == expected


def test_chunk_staging_off_takes_whole_request_rows(monkeypatch):
    """Knob off: a chunked send takes its whole request's rows at once and
    waits at the queue head while they do not fit."""
    last, gated, _ = _async_chunk_stage(monkeypatch)
    assert last._stage3_chunk_staging == 0
    gated.gate.set()
    packed = last._stage3_packed
    packed.rows.take(packed.rows.num_free - 13)
    taken = []
    take = packed.rows.take
    packed.rows.take = lambda n: taken.append(n) or take(n)
    last.process_send_load(
        TPUConnectorMetadata(
            reqs_to_send={
                "big": _send(2500),
                "s": _send(600, uuid=31, first=300),
            }
        )
    )
    _settle(last)
    assert taken == [20]  # the whole request; the small one waits behind
    assert _registered(gated) == [] and packed.num_pending_sends == 2


def test_chunk_staging_head_of_line(monkeypatch):
    """A big chunked send that does not fit whole no longer blocks the send
    behind it: it registers the chunks that fit, the small one registers in
    the same drain, and the rest follow as chunks reach terminal."""
    last, gated, terminals, packed = _cs_stage(monkeypatch, 8, free_rows=13)
    last.process_send_load(
        TPUConnectorMetadata(
            reqs_to_send={
                "big": _send(2500),
                "s": _send(600, uuid=31, first=300),
            }
        )
    )
    _settle(last)
    assert _registered(gated) == ["big.c0", "s"]
    assert packed.rows.num_free == 0
    assert packed.pending_chunk_next == {"big": 1}
    assert set(packed.send_rows) == {"big.c0", "s"}
    record = last._stage3_chunked_sends["big"]
    assert record.chunk_ids == ("big.c0", "big.c1", "big.c2")
    assert last._stage3_chunk_parent["big.c2"] == ("big", 2)

    terminals["done"] = ["big.c0"]
    done, _ = last.get_finished(set())
    _settle(last)
    assert "big" not in done
    assert _registered(gated) == ["big.c0", "s", "big.c1"]
    # The chained TTL reaches the chunk registered later.
    assert last._stage3_registered_sends["big.c1"].expiration_time < float("inf")
    terminals["done"] = ["s", "big.c1"]
    done, _ = last.get_finished(set())
    _settle(last)
    assert done == {"s"}
    assert _registered(gated)[-1] == "big.c2"
    assert not packed.pending_sends and not packed.pending_chunk_next
    terminals["done"] = ["big.c2"]
    done, _ = last.get_finished(set())
    assert done == {"big"}
    assert packed.rows.num_free == 13
    assert not packed.send_rows and not last._stage3_chunked_sends


def test_chunk_staging_window(monkeypatch):
    """W=2: a 5-chunk request registers c0, c1 only; each chunk terminal lets
    the next one pack; the base reports once, after every chunk."""
    last, gated, terminals, packed = _cs_stage(monkeypatch, 2)
    free_before = packed.rows.num_free
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(5120)}))
    _settle(last)
    assert _registered(gated) == ["r0.c0", "r0.c1"]
    assert packed.rows.num_free == free_before - 16
    reported = []
    for done_now, want in (
        (["r0.c0"], ["r0.c2"]),
        (["r0.c2"], ["r0.c3"]),  # out of order: c1 still live
        (["r0.c1"], ["r0.c4"]),
        (["r0.c3"], []),
    ):
        before = len(gated.request_blocks)
        terminals["done"] = done_now
        done, _ = last.get_finished(set())
        _settle(last)
        reported += sorted(done)
        assert _registered(gated)[before:] == want
    assert reported == []
    assert "r0" in last._stage3_chunked_sends  # HBM blocks still held
    terminals["done"] = ["r0.c4"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    assert packed.rows.num_free == free_before
    terminals["done"] = ["r0.c4"]
    done, _ = last.get_finished(set())
    assert "r0" not in done


def test_chunk_staging_registers_each_chunk_after_its_own_fence(monkeypatch):
    """Deferred pack sync: every drain's chunks register only after that
    drain's pack fence, in order."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import packed_staging

    last, gated, terminals, packed = _cs_stage(monkeypatch, 2)
    last._stage3_pack_sync_deferred = True
    order: list[str] = []
    fences = []

    class Fence:
        def __init__(self):
            self.done = threading.Event()
            fences.append(self)

        def synchronize(self):
            assert self.done.wait(10)
            order.append("fence")

    waits: list[bool] = []
    packs: list[list[int]] = []
    monkeypatch.setattr(packed_staging, "record_fence_event", Fence)
    monkeypatch.setattr(
        packed_staging,
        "synchronize_tensors",
        lambda tensors, wait=True: waits.append(wait),
    )
    monkeypatch.setattr(
        packed_staging,
        "pack_blocks_chunked",
        lambda staging, blocks, rows, chunk_max: packs.append(list(blocks)),
    )
    inner = gated.register_request_blocks

    def register(**kwargs):
        order.append(kwargs["req_id"])
        inner(**kwargs)

    gated.register_request_blocks = register
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    # One pack per chunk, over just that chunk's blocks.
    assert packs == [list(range(100, 108)), list(range(108, 116))]
    assert waits == [False] and len(fences) == 1 and order == []
    fences[0].done.set()
    _settle(last)
    assert order == ["fence", "r0.c0", "r0.c1"]

    terminals["done"] = ["r0.c0"]
    last.get_finished(set())
    assert packs[-1] == list(range(116, 120))
    assert len(fences) == 2 and waits == [False, False]
    assert order == ["fence", "r0.c0", "r0.c1"]
    assert "r0.c2" not in last._stage3_registered_sends
    fences[1].done.set()
    _settle(last)
    assert order == ["fence", "r0.c0", "r0.c1", "fence", "r0.c2"]


def test_chunk_staging_expiry_drops_unpacked_chunks(monkeypatch):
    """An unclaimed chunk expiring cancels the request: chunks still queued
    for rows are dropped and tombstoned, their (never taken) rows stay
    free, and the base reports exactly once."""
    last, gated, terminals, packed = _cs_stage(monkeypatch, 1)
    free_before = packed.rows.num_free
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    _settle(last)
    assert _registered(gated) == ["r0.c0"]
    reg = last._stage3_registered_sends["r0.c0"]
    last._stage3_registered_sends["r0.c0"] = tc.dataclasses.replace(
        reg, expiration_time=0.0
    )
    done, _ = last.get_finished(set())
    _settle(last)
    assert done == {"r0"}
    assert gated.cancelled == [("r0.c0", 11)]
    assert _registered(gated) == ["r0.c0"]
    assert not packed.pending_sends and not packed.pending_chunk_next
    assert {"r0.c1", "r0.c2", "r0"} <= set(last._stage3_terminal_sends)
    assert packed.rows.num_free == free_before
    assert not last._stage3_chunked_sends and not last._stage3_chunk_parent
    done, _ = last.get_finished(set())
    assert "r0" not in done


def test_chunk_staging_registration_cancel_is_per_chunk(monkeypatch):
    """A chunk the consumer cancelled at its registration (a prefix hit) is
    tombstoned alone and frees its window; the later chunks still pack."""
    last, gated, terminals, packed = _cs_stage(monkeypatch, 1)
    free_before = packed.rows.num_free
    gated.errors["r0.c0"] = RuntimeError(tc._STAGE3_REGISTRATION_CANCELLED_ERROR)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    _settle(last)
    assert "r0.c0" in last._stage3_terminal_sends
    assert packed.rows.num_free == free_before
    done, _ = last.get_finished(set())  # drains the freed window
    _settle(last)
    assert _registered(gated) == ["r0.c1"]
    terminals["done"] = ["r0.c1"]
    last.get_finished(set())
    _settle(last)
    terminals["done"] = ["r0.c2"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    assert packed.rows.num_free == free_before


def test_chunk_staging_release_drops_queue_and_chunks(monkeypatch):
    """A released (published ahead, not adopted) chunked send leaves the
    queue, its registered chunks are released with their rows returned, and
    nothing is reported."""
    last, gated, terminals, packed = _cs_stage(monkeypatch, 1)
    free_before = packed.rows.num_free
    last.process_send_load(
        TPUConnectorMetadata(reqs_to_send={"r0": _send(2500, ahead=True)})
    )
    tc.TPUConnector.wait_for_save(types.SimpleNamespace(connector_worker=last))
    _settle(last)
    assert _registered(gated) == ["r0.c0"]
    assert last._stage3_registered_sends["r0.c0"].finish_pending
    last.process_send_load(TPUConnectorMetadata(reqs_to_release={"r0": 11}))
    assert gated.released == [("r0.c0", 11)]
    assert not packed.pending_sends and not packed.send_rows
    assert not last._stage3_chunked_sends and not last._stage3_registered_sends
    assert packed.rows.num_free == free_before
    done, _ = last.get_finished(set())
    assert not done


def test_chunk_staging_first_chunk_error_raises_and_returns_rows(monkeypatch):
    last, gated, _, packed = _cs_stage(monkeypatch, 2)
    free_before = packed.rows.num_free
    gated.errors["r0.c0"] = ValueError("boom")
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    with pytest.raises(ValueError, match="boom"):
        _settle(last)
    assert not packed.pending_sends and not packed.send_rows
    assert not last._stage3_chunked_sends and not last._stage3_chunk_parent
    assert packed.rows.num_free == free_before


def test_chunk_staging_registered_ahead_later_chunks_after_finish(monkeypatch):
    """Published ahead: chunks wait for the finish; a chunk registered after
    the finish is live (no finish_pending) and armed once it is the lowest."""
    last, gated, terminals, packed = _cs_stage(monkeypatch, 1)
    last.process_send_load(
        TPUConnectorMetadata(reqs_to_send={"r0": _send(2500, ahead=True)})
    )
    tc.TPUConnector.wait_for_save(types.SimpleNamespace(connector_worker=last))
    _settle(last)
    regs = last._stage3_registered_sends
    assert regs["r0.c0"].finish_pending
    assert regs["r0.c0"].expiration_time == float("inf")
    last.get_finished({"r0"})
    assert not regs["r0.c0"].finish_pending
    assert regs["r0.c0"].expiration_time < float("inf")
    terminals["done"] = ["r0.c0"]
    last.get_finished(set())
    _settle(last)
    assert not regs["r0.c1"].finish_pending
    assert regs["r0.c1"].expiration_time < float("inf")


# pp_stage3_chunk_staging: a send past its publish deadline (its consumer gave
# up on this stage's registration) is dropped before it takes rows, and the
# first chunk armed expires at that deadline (no TTL restart at a late
# registration).


def _clock(monkeypatch):
    now = [1.7e9]
    monkeypatch.setattr(tc.time, "time", lambda: now[0])
    return now


def test_chunk_staging_drops_expired_queued_send_without_rows(monkeypatch):
    """A registered, B (5 rows) queued behind it for rows; 120 s later A
    finishes: B leaves the queue without taking rows or registering and is
    reported in that same pass, exactly once."""
    now = _clock(monkeypatch)
    last, gated, terminals, packed = _cs_stage(monkeypatch, 8, free_rows=8)
    last.process_send_load(
        TPUConnectorMetadata(
            reqs_to_send={
                "a": _send(900, uuid=21, expiration_time=now[0] + 60),
                "b": _send(600, uuid=31, first=300, expiration_time=now[0] + 60),
            }
        )
    )
    _settle(last)
    assert _registered(gated) == ["a"] and packed.num_pending_sends == 1
    now[0] += 120
    terminals["done"] = ["a"]
    done, _ = last.get_finished(set())
    _settle(last)
    assert done == {"a", "b"}
    assert _registered(gated) == ["a"]
    assert not packed.pending_sends and not packed.send_rows
    assert packed.rows.num_free == 8
    assert last._stage3_terminal_sends["b"].uuid == 31
    done, _ = last.get_finished(set())
    assert "b" not in done


def test_chunk_staging_keeps_a_partly_packed_send_past_its_deadline(monkeypatch):
    """A chunked send with chunks packed is being pulled: past its publish
    deadline it still packs its later chunks (chained TTL), and the base
    reports once. The first chunk expires at the deadline, later ones chain
    from progress."""
    now = _clock(monkeypatch)
    last, gated, terminals, packed = _cs_stage(monkeypatch, 1)
    free_before = packed.rows.num_free
    deadline = now[0] + 1
    last.process_send_load(
        TPUConnectorMetadata(reqs_to_send={"r0": _send(2500, expiration_time=deadline)})
    )
    _settle(last)
    regs = last._stage3_registered_sends
    assert _registered(gated) == ["r0.c0"]
    assert regs["r0.c0"].expiration_time == deadline
    now[0] += 0.5
    terminals["done"] = ["r0.c0"]
    last.get_finished(set())
    _settle(last)
    assert _registered(gated) == ["r0.c0", "r0.c1"]
    assert regs["r0.c1"].expiration_time > deadline
    now[0] = deadline + 0.5  # past the deadline, c1 still live
    terminals["done"] = ["r0.c1"]
    done, _ = last.get_finished(set())
    _settle(last)
    assert not done
    assert _registered(gated) == ["r0.c0", "r0.c1", "r0.c2"]
    terminals["done"] = ["r0.c2"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    assert packed.rows.num_free == free_before
    terminals["done"] = []
    done, _ = last.get_finished(set())
    assert "r0" not in done


def test_chunk_staging_late_registration_expires_at_the_deadline(monkeypatch):
    """A send that takes rows in time but whose registration completes after
    its deadline is not given a fresh TTL: its first chunk expires at the
    next check, the unpacked chunks drop, the base reports once."""
    now = _clock(monkeypatch)
    last, gated, terminals, packed = _cs_stage(monkeypatch, 1, gate=False)
    free_before = packed.rows.num_free
    deadline = now[0] + 1
    last.process_send_load(
        TPUConnectorMetadata(reqs_to_send={"r0": _send(2500, expiration_time=deadline)})
    )
    now[0] += 30
    gated.gate.set()
    _settle(last)
    assert last._stage3_registered_sends["r0.c0"].expiration_time == deadline
    done, _ = last.get_finished(set())
    _settle(last)
    assert done == {"r0"}
    assert gated.cancelled == [("r0.c0", 11)]
    assert _registered(gated) == ["r0.c0"]
    assert packed.rows.num_free == free_before
    assert not packed.pending_sends and not last._stage3_chunked_sends
    done, _ = last.get_finished(set())
    assert "r0" not in done


def test_chunk_staging_whole_send_no_ttl_restart(monkeypatch):
    """A one-registration send under chunk staging keeps its publish
    deadline as TTL."""
    now = _clock(monkeypatch)
    last, gated, _, _ = _cs_stage(monkeypatch, 8)
    deadline = now[0] + 1
    last.process_send_load(
        TPUConnectorMetadata(
            reqs_to_send={"s": _send(600, uuid=31, expiration_time=deadline)}
        )
    )
    now[0] += 0.5
    _settle(last)
    assert last._stage3_registered_sends["s"].expiration_time == deadline


def test_chunk_staging_never_drops_a_send_published_ahead(monkeypatch):
    """Published ahead: its deadline starts at the finish, so a queued one is
    never dropped for its publish-time deadline."""
    now = _clock(monkeypatch)
    last, gated, _, packed = _cs_stage(monkeypatch, 1)
    last.process_send_load(
        TPUConnectorMetadata(
            reqs_to_send={"r0": _send(2500, ahead=True, expiration_time=now[0] - 10)}
        )
    )
    tc.TPUConnector.wait_for_save(types.SimpleNamespace(connector_worker=last))
    _settle(last)
    assert _registered(gated) == ["r0.c0"]
    assert last._stage3_registered_sends["r0.c0"].finish_pending
    assert "r0" not in last._stage3_terminal_sends


def test_chunk_staging_tail_first(monkeypatch):
    """stage3_chunk_tail_first, W=2: a 5-chunk request packs and registers
    c4, c3 first, each over its own pages; terminals free the window in
    that order; the base reports once, after every chunk."""
    monkeypatch.setattr(tc, "_stage3_chunk_tail_first", lambda _cfg: True)
    last, gated, terminals, packed = _cs_stage(monkeypatch, 2)
    free_before = packed.rows.num_free
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(5120)}))
    _settle(last)
    assert _registered(gated) == ["r0.c4", "r0.c3"]
    by_id = {r["req_id"]: r for r in gated.request_blocks}
    assert len(by_id["r0.c4"]["block_ids"]) == 8  # its own 8 pages
    assert by_id["r0.c4"]["uuid"] == 11 + 4
    record = last._stage3_chunked_sends["r0"]
    assert record.chunk_ids == tuple(f"r0.c{k}" for k in (4, 3, 2, 1, 0))
    sends = last._stage3_registered_sends
    assert sends["r0.c4"].expiration_time < float("inf")
    assert sends["r0.c3"].expiration_time == float("inf")
    for done_now, want in (
        (["r0.c4"], ["r0.c2"]),
        (["r0.c2"], ["r0.c1"]),  # out of order: c3 still live
        (["r0.c3"], ["r0.c0"]),
        (["r0.c1"], []),
    ):
        before = len(gated.request_blocks)
        terminals["done"] = done_now
        done, _ = last.get_finished(set())
        _settle(last)
        assert not done
        assert _registered(gated)[before:] == want
    terminals["done"] = ["r0.c0"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    assert packed.rows.num_free == free_before


def _presignal(monkeypatch, value):
    orig = tc.raiden_connector_extra_config
    monkeypatch.setattr(
        tc,
        "raiden_connector_extra_config",
        lambda c: {**(orig(c) or {}), "stage3_presignal_window": value},
    )


def test_presignal_window_knob():
    def cfg(extra):
        return types.SimpleNamespace(
            kv_transfer_config=types.SimpleNamespace(
                kv_connector=tc._RAIDEN_CONNECTOR_NAME,
                kv_connector_extra_config=extra,
            )
        )

    assert tc._stage3_presignal_window(cfg({})) == 0
    assert tc._stage3_presignal_window(cfg({"stage3_presignal_window": 4})) == 4
    assert tc._stage3_presignal_window(cfg({"stage3_presignal_window": "2"})) == 2
    assert tc._stage3_presignal_window(cfg({"stage3_presignal_window": -1})) == 0
    assert tc._stage3_presignal_window(cfg({"stage3_presignal_window": "x"})) == 0


def test_presignal_window_holds_until_first_terminal(monkeypatch):
    """Presignal 2, W=4: a 5-chunk request packs c0, c1 only; the first
    terminal opens the full window (c2, c3, c4 pack at once)."""
    _presignal(monkeypatch, 2)
    last, gated, terminals, packed = _cs_stage(monkeypatch, 4)
    free_before = packed.rows.num_free
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(5120)}))
    _settle(last)
    assert _registered(gated) == ["r0.c0", "r0.c1"]
    last.get_finished(set())  # no signal yet: nothing more packs
    _settle(last)
    assert _registered(gated) == ["r0.c0", "r0.c1"]
    terminals["done"] = ["r0.c0"]
    done, _ = last.get_finished(set())
    _settle(last)
    assert not done
    assert _registered(gated) == ["r0.c0", "r0.c1", "r0.c2", "r0.c3", "r0.c4"]
    terminals["done"] = ["r0.c1", "r0.c2", "r0.c3", "r0.c4"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    assert packed.rows.num_free == free_before


def test_presignal_window_tail_first_skipped_head_never_packs(monkeypatch):
    """Tail first, presignal 1, W=2, skip-head drop: only c4 packs before the
    consumer's signal; c4 pulled opens the window (c3, c2); D skipped c0..c2,
    so the cancel of c2 drops c1, c0 unpacked."""
    _presignal(monkeypatch, 1)
    last, gated, terminals, packed, events = _skip_head_stage(monkeypatch)
    free_before = packed.rows.num_free
    gated.errors["r0.c2"] = RuntimeError(tc._STAGE3_REGISTRATION_CANCELLED_ERROR)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(5120)}))
    _settle(last)
    assert _registered(gated) == ["r0.c4"]
    terminals["done"] = ["r0.c4"]
    last.get_finished(set())
    _settle(last)
    assert _registered(gated) == ["r0.c4", "r0.c3"]
    assert [e["cancelled_chunk"] for e in events] == [2]
    assert not packed.pending_sends and not packed.pending_chunk_next
    terminals["done"] = ["r0.c3"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    assert packed.rows.num_free == free_before


def test_presignal_window_off_is_the_chunk_window(monkeypatch):
    _presignal(monkeypatch, 0)
    last, gated, terminals, packed = _cs_stage(monkeypatch, 2)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(5120)}))
    _settle(last)
    assert _registered(gated) == ["r0.c0", "r0.c1"]


def test_skip_head_drop_knob():
    def cfg(extra):
        return types.SimpleNamespace(
            kv_transfer_config=types.SimpleNamespace(
                kv_connector=tc._RAIDEN_CONNECTOR_NAME,
                kv_connector_extra_config=extra,
            )
        )

    both = {"stage3_chunk_tail_first": True, "stage3_skip_head_drop": True}
    assert tc._stage3_skip_head_drop(cfg(both))
    assert not tc._stage3_skip_head_drop(cfg({"stage3_chunk_tail_first": True}))
    assert not tc._stage3_skip_head_drop(cfg({"stage3_skip_head_drop": True}))
    assert not tc._stage3_skip_head_drop(cfg({}))


def _skip_head_stage(monkeypatch, *, knob=True, tail_first=True, window=2):
    """W=2 chunk staging stage; returns the skip-head events it logs."""
    if tail_first:
        monkeypatch.setattr(tc, "_stage3_chunk_tail_first", lambda _cfg: True)
    if knob:
        orig = tc.raiden_connector_extra_config
        monkeypatch.setattr(
            tc,
            "raiden_connector_extra_config",
            lambda c: {**(orig(c) or {}), "stage3_skip_head_drop": True},
        )
    last, gated, terminals, packed = _cs_stage(monkeypatch, window)
    events = []
    info = tc.logger.info

    def record(msg, *args, **kwargs):
        if args and isinstance(args[0], str) and "skip_head_drop" in args[0]:
            events.append(tc.json.loads(args[0]))
        return info(msg, *args, **kwargs)

    monkeypatch.setattr(tc.logger, "info", record)
    return last, gated, terminals, packed, events


def _cancel_c3_at_register(monkeypatch, **kwargs):
    last, gated, terminals, packed, events = _skip_head_stage(monkeypatch, **kwargs)
    free_before = packed.rows.num_free
    gated.errors["r0.c3"] = RuntimeError(tc._STAGE3_REGISTRATION_CANCELLED_ERROR)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(5120)}))
    _settle(last)
    return last, gated, terminals, packed, events, free_before


def test_skip_head_drop_knob_off_is_unchanged(monkeypatch):
    last, gated, terminals, packed, events, _ = _cancel_c3_at_register(
        monkeypatch, knob=False
    )
    assert _registered(gated) == ["r0.c4"]
    last.get_finished(set())  # c3's freed window packs c2
    _settle(last)
    assert _registered(gated) == ["r0.c4", "r0.c2"]
    assert events == []


def test_skip_head_drop_at_register_cancel(monkeypatch):
    """Tail-first, D skipped c0..c3: the register-time cancel of c3 drops the
    unpacked c2..c0 (no pack, no RPC); the base reports once c4 is done."""
    last, gated, terminals, packed, events, free_before = _cancel_c3_at_register(
        monkeypatch
    )
    assert events == [
        {
            "event": "raiden_stage3_skip_head_drop",
            "req_id": "r0",
            "cancelled_chunk": 3,
            "dropped": 3,
            "source": "register",
            "transfer_rank": events[0]["transfer_rank"],
        }
    ]
    assert not packed.pending_sends and not packed.pending_chunk_next
    assert {"r0.c0", "r0.c1", "r0.c2", "r0.c3"} <= set(last._stage3_terminal_sends)
    assert last._stage3_chunked_sends["r0"].terminal == {1, 2, 3, 4}
    done, _ = last.get_finished(set())
    _settle(last)
    assert not done and _registered(gated) == ["r0.c4"]
    terminals["done"] = ["r0.c4"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    assert packed.rows.num_free == free_before
    assert not last._stage3_chunked_sends and not last._stage3_chunk_parent


def test_skip_head_drop_at_probe_cancel(monkeypatch):
    last, gated, terminals, packed, events = _skip_head_stage(monkeypatch)
    free_before = packed.rows.num_free
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(5120)}))
    _settle(last)
    assert _registered(gated) == ["r0.c4", "r0.c3"]
    gated.get_request_block_status = lambda keys: [
        tc._STAGE3_REGISTRY_STATUS_CANCELLED if k == "r0.c3" else 2 for k, _ in keys
    ]
    monkeypatch.setattr(tc.dist_utils, "get_stage3_status_probe_s", lambda: 1e-9)
    last.get_finished(set())  # probe grace
    done, _ = last.get_finished(set())
    _settle(last)
    assert not done
    assert [(e["cancelled_chunk"], e["dropped"], e["source"]) for e in events] == [
        (3, 3, "probe")
    ]
    assert _registered(gated) == ["r0.c4", "r0.c3"]
    assert not packed.pending_sends
    terminals["done"] = ["r0.c4"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    assert packed.rows.num_free == free_before


def test_skip_head_drop_not_on_ttl_expiry(monkeypatch):
    last, gated, terminals, packed, events = _skip_head_stage(monkeypatch)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(5120)}))
    _settle(last)
    reg = last._stage3_registered_sends["r0.c4"]
    last._stage3_registered_sends["r0.c4"] = tc.dataclasses.replace(
        reg, expiration_time=0.0
    )
    done, _ = last.get_finished(set())
    assert done == {"r0"}  # the existing expiry drop
    assert events == []


def test_skip_head_drop_not_without_tail_first(monkeypatch):
    last, gated, terminals, packed, events = _skip_head_stage(
        monkeypatch, tail_first=False
    )
    gated.errors["r0.c0"] = RuntimeError(tc._STAGE3_REGISTRATION_CANCELLED_ERROR)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(5120)}))
    _settle(last)
    last.get_finished(set())
    _settle(last)
    assert _registered(gated) == ["r0.c1", "r0.c2"]
    assert events == []


def test_skip_head_drop_guard_and_mid_drain_defer(monkeypatch):
    """No drop when an unpacked chunk is not below the cancelled one; a
    cancel seen mid-drain is applied after the drain, not inside it."""
    last, gated, terminals, packed, events = _skip_head_stage(monkeypatch)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(5120)}))
    _settle(last)
    # Guard: claim position 1 (c3) is still unpacked.
    packed.pending_chunk_next["r0"] = 1
    last._stage3_skip_head_on_cancel("r0.c3", "register")
    assert events == [] and packed.pending_sends
    packed.pending_chunk_next["r0"] = 2
    last._stage3_chunk_draining = True
    last._stage3_skip_head_on_cancel("r0.c3", "probe")
    assert events == [] and packed.pending_sends
    last._stage3_chunk_draining = False
    last._drain_stage3_packed_pending_sends()
    assert [(e["cancelled_chunk"], e["dropped"]) for e in events] == [(3, 3)]
    assert not packed.pending_sends
    assert _registered(gated) == ["r0.c4", "r0.c3"]


# pp_stage3_free_after_pack: a chunk-staged send is reported (its source KV
# blocks freed) once every chunk of it is packed (pack complete), not after
# the consumer's pull; its staging rows stay held until each chunk's terminal
# and the later all-terminal report is deduplicated.


def _fap_stage(monkeypatch, window, **kwargs):
    last, gated, terminals, packed = _cs_stage(monkeypatch, window, **kwargs)
    last._stage3_free_after_pack = True
    return last, gated, terminals, packed


def test_free_after_pack_off_reports_only_after_every_terminal(monkeypatch):
    last, gated, terminals, packed = _cs_stage(monkeypatch, 8)
    assert last._stage3_free_after_pack is False
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    _settle(last)
    done, _ = last.get_finished(set())
    assert "r0" not in done
    terminals["done"] = ["r0.c0", "r0.c1"]
    done, _ = last.get_finished(set())
    assert "r0" not in done
    terminals["done"] = ["r0.c2"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}


def test_free_after_pack_reports_once_packed_then_terminals_release_rows(
    monkeypatch,
):
    last, gated, terminals, packed = _fap_stage(monkeypatch, 8)
    free_before = packed.rows.num_free
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    _settle(last)
    assert _registered(gated) == ["r0.c0", "r0.c1", "r0.c2"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    # The send itself is untouched: rows, registrations and record held.
    assert set(packed.send_rows) == {"r0.c0", "r0.c1", "r0.c2"}
    assert packed.rows.num_free == free_before - 20
    assert set(last._stage3_registered_sends) == {"r0.c0", "r0.c1", "r0.c2"}
    assert last._stage3_chunked_sends["r0"].freed_after_pack
    done, _ = last.get_finished(set())
    assert "r0" not in done
    terminals["done"] = ["r0.c0", "r0.c2"]
    done, _ = last.get_finished(set())
    assert "r0" not in done
    terminals["done"] = ["r0.c1"]
    done, _ = last.get_finished(set())
    assert "r0" not in done  # already reported
    assert not packed.send_rows and packed.rows.num_free == free_before
    assert not last._stage3_chunked_sends and not last._stage3_chunk_parent
    assert "r0" in last._stage3_terminal_sends
    terminals["done"] = ["r0.c1"]
    done, _ = last.get_finished(set())
    assert "r0" not in done


def test_free_after_pack_waits_for_the_last_chunk_pack(monkeypatch):
    """W=1: reported right after the last chunk's pack, before its terminal."""
    last, gated, terminals, packed = _fap_stage(monkeypatch, 1)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    _settle(last)
    reported = []
    for done_now in (["r0.c0"], ["r0.c1"]):
        done, _ = last.get_finished(set())
        reported += sorted(done)
        terminals["done"] = done_now
        done, _ = last.get_finished(set())  # drains the next chunk
        _settle(last)
        reported += sorted(done)
    assert reported == []
    assert _registered(gated) == ["r0.c0", "r0.c1", "r0.c2"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    assert "r0.c2" in last._stage3_registered_sends
    terminals["done"] = ["r0.c2"]
    done, _ = last.get_finished(set())
    assert "r0" not in done
    assert not packed.send_rows and not last._stage3_chunked_sends


def test_free_after_pack_waits_for_the_pack_fence(monkeypatch):
    """Deferred pack sync: nothing is reported before the pack fence
    completes (the pack is only enqueued until then)."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import packed_staging

    last, gated, terminals, packed = _fap_stage(monkeypatch, 8)
    last._stage3_pack_sync_deferred = True
    released = threading.Event()

    class Fence:
        def synchronize(self):
            assert released.wait(10)

    monkeypatch.setattr(packed_staging, "record_fence_event", Fence)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    done, _ = last.get_finished(set())
    assert "r0" not in done
    released.set()
    _settle(last)
    done, _ = last.get_finished(set())
    assert done == {"r0"}


def test_free_after_pack_published_ahead_waits_for_the_finish(monkeypatch):
    last, gated, terminals, packed = _fap_stage(monkeypatch, 8)
    last.process_send_load(
        TPUConnectorMetadata(reqs_to_send={"r0": _send(2500, ahead=True)})
    )
    tc.TPUConnector.wait_for_save(types.SimpleNamespace(connector_worker=last))
    _settle(last)
    done, _ = last.get_finished(set())
    assert "r0" not in done
    done, _ = last.get_finished({"r0"})
    assert done == {"r0"}
    terminals["done"] = ["r0.c0", "r0.c1", "r0.c2"]
    done, _ = last.get_finished(set())
    assert "r0" not in done
    assert not packed.send_rows


def test_free_after_pack_expiry_after_free_no_second_report(monkeypatch):
    last, gated, terminals, packed = _fap_stage(monkeypatch, 8)
    free_before = packed.rows.num_free
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    _settle(last)
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    reg = last._stage3_registered_sends["r0.c0"]
    last._stage3_registered_sends["r0.c0"] = tc.dataclasses.replace(
        reg, expiration_time=0.0
    )
    done, _ = last.get_finished(set())
    assert "r0" not in done
    assert [c for c, _ in gated.cancelled] == ["r0.c0", "r0.c1", "r0.c2"]
    assert not packed.send_rows and packed.rows.num_free == free_before
    assert not last._stage3_chunked_sends and not last._stage3_registered_sends
    done, _ = last.get_finished(set())
    assert "r0" not in done


def test_free_after_pack_cancel_and_failure_no_second_report(monkeypatch):
    """A chunk cancelled at its registration counts as packed (it reads
    nothing more); a native failure after the free is not reported again."""
    last, gated, terminals, packed = _fap_stage(monkeypatch, 8)
    free_before = packed.rows.num_free
    gated.errors["r0.c1"] = RuntimeError(tc._STAGE3_REGISTRATION_CANCELLED_ERROR)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    _settle(last)
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    terminals["failed"] = ["r0.c0"]
    terminals["done"] = ["r0.c2"]
    done, _ = last.get_finished(set())
    assert "r0" not in done
    assert not packed.send_rows and packed.rows.num_free == free_before
    assert not last._stage3_chunked_sends


def test_free_after_pack_first_chunk_error_unchanged(monkeypatch):
    last, gated, _, packed = _fap_stage(monkeypatch, 2)
    free_before = packed.rows.num_free
    gated.errors["r0.c0"] = ValueError("boom")
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    with pytest.raises(ValueError, match="boom"):
        _settle(last)
    assert not last._done_sending
    assert not last._stage3_chunked_sends
    assert packed.rows.num_free == free_before


def test_free_after_pack_whole_send(monkeypatch):
    """A one-registration send under chunk staging: reported at its
    registration (after its pack), or at the finish when published ahead;
    its terminal releases the rows without a second report."""
    last, gated, terminals, packed = _fap_stage(monkeypatch, 8)
    free_before = packed.rows.num_free
    last.process_send_load(
        TPUConnectorMetadata(
            reqs_to_send={
                "s": _send(600, uuid=31),
                "a": _send(600, uuid=41, first=300, ahead=True),
            }
        )
    )
    tc.TPUConnector.wait_for_save(types.SimpleNamespace(connector_worker=last))
    _settle(last)
    done, _ = last.get_finished(set())
    assert done == {"s"}
    assert set(packed.send_rows) == {"s", "a"}
    done, _ = last.get_finished({"a"})
    assert done == {"a"}
    terminals["done"] = ["s", "a"]
    done, _ = last.get_finished(set())
    assert not done
    assert not packed.send_rows and packed.rows.num_free == free_before


def test_free_after_pack_parse_and_init_validation(monkeypatch):
    from vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging import (
        parse_stage3_free_after_pack,
    )

    key = "pp_stage3_free_after_pack"
    assert parse_stage3_free_after_pack({}) is False
    for value in (True, "true", "1", 1, " True "):
        assert parse_stage3_free_after_pack({key: value}) is True
    for value in (False, "false", "0", 0, ""):
        assert parse_stage3_free_after_pack({key: value}) is False
    for value in ("yes", 2, 1.0):
        with pytest.raises(ValueError, match=key):
            parse_stage3_free_after_pack({key: value})

    from .raiden_test_utils import minimax_m3_vllm_config

    full, stages = _pp8_stage_caches()
    _packed_env(monkeypatch, 7, [_stage_pools(c) for c in stages])
    monkeypatch.setattr(f"{tc.__name__}.get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        f"{tc.__name__}.get_tensor_model_parallel_world_size", lambda: 1
    )

    def worker(rows):
        cfg = minimax_m3_vllm_config(
            is_producer=True, dcp_size=8, tp_size=1, packed_staging_rows=rows
        )
        cfg.parallel_config.pipeline_parallel_size = 8
        cfg.kv_transfer_config.kv_connector_extra_config[key] = True
        return tc.TPURaidenConnectorWorker(cfg)

    with pytest.raises(ValueError, match="requires packed_staging_rows"):
        worker(0)
    with pytest.raises(ValueError, match="requires pp_stage3_chunk_staging"):
        worker(512)
    monkeypatch.setattr(tc, "_stage3_register_async", lambda _c: True)
    monkeypatch.setattr(tc, "_stage3_chunk_staging", lambda _c: 8)
    with pytest.raises(ValueError, match="requires pp_stage3_chunk_staging"):
        worker(512)
    monkeypatch.setattr(tc, "_stage3_pull_chunk_tokens", lambda _c: CHUNK)
    assert worker(512)._stage3_free_after_pack is True
    cfg = minimax_m3_vllm_config(
        is_producer=True, dcp_size=8, tp_size=1, packed_staging_rows=512
    )
    cfg.parallel_config.pipeline_parallel_size = 8
    assert tc.TPURaidenConnectorWorker(cfg)._stage3_free_after_pack is False


def test_free_after_pack_skipped_head_cancelled_before_registration(monkeypatch):
    """A decode prefix hit skips c0, c1 (5 chunks, W=2) and cancels them
    before this stage registers them: they are still packed (the producer
    does not know the skip), their register job tombstones them after its
    pack fence and frees their window; the send reports right after c4's
    pack, before any pulled chunk's terminal."""
    last, gated, terminals, packed = _fap_stage(monkeypatch, 2)
    free_before = packed.rows.num_free
    for k in (0, 1):
        gated.errors[f"r0.c{k}"] = RuntimeError(
            tc._STAGE3_REGISTRATION_CANCELLED_ERROR
        )
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(5120)}))
    _settle(last)
    done, _ = last.get_finished(set())  # drains c2, c3 into the freed window
    _settle(last)
    assert {"r0.c0", "r0.c1"} <= set(last._stage3_terminal_sends)
    assert _registered(gated) == ["r0.c2", "r0.c3"]
    assert "r0" not in done
    terminals["done"] = ["r0.c2"]
    done, _ = last.get_finished(set())
    _settle(last)
    assert _registered(gated) == ["r0.c2", "r0.c3", "r0.c4"]
    done2, _ = last.get_finished(set())
    assert "r0" in done | done2  # every chunk packed or terminal
    assert last._stage3_chunked_sends["r0"].freed_after_pack
    terminals["done"] = ["r0.c3", "r0.c4"]
    done, _ = last.get_finished(set())
    assert "r0" not in done
    assert not packed.send_rows and packed.rows.num_free == free_before


def test_free_after_pack_skipped_head_cancelled_after_registration(monkeypatch):
    """The prefix-hit cancel reaches c0 after it registered: it stays live
    (its rows held) until the status probe (or TTL) sees the cancel, yet
    the send reports at its last pack; the probe's cancel adds no report."""
    last, gated, terminals, packed = _fap_stage(monkeypatch, 8)
    free_before = packed.rows.num_free
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    _settle(last)
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    assert "r0.c0" in last._stage3_registered_sends
    terminals["done"] = ["r0.c1", "r0.c2"]
    done, _ = last.get_finished(set())
    assert "r0" not in done and "r0.c0" in packed.send_rows
    last._stage3_send_outcomes["r0.c0"] = "cancelled"  # the probe's verdict
    done, _ = last.get_finished(set())
    assert "r0" not in done
    assert not packed.send_rows and packed.rows.num_free == free_before
    assert not last._stage3_chunked_sends


def test_free_after_pack_live_skipped_heads_hold_the_window(monkeypatch):
    """W=2, c0 and c1 skipped by the decode but cancelled only after they
    registered: they fill the window, so c2.. do not pack and the send is
    not reported until the probe turns the skipped heads terminal."""
    last, gated, terminals, packed = _fap_stage(monkeypatch, 2)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(5120)}))
    _settle(last)
    for _ in range(2):
        done, _ = last.get_finished(set())
        _settle(last)
        assert "r0" not in done
    assert _registered(gated) == ["r0.c0", "r0.c1"]
    last._stage3_send_outcomes["r0.c0"] = "cancelled"
    last._stage3_send_outcomes["r0.c1"] = "cancelled"
    done, _ = last.get_finished(set())
    _settle(last)
    assert _registered(gated) == ["r0.c0", "r0.c1", "r0.c2", "r0.c3"]
    terminals["done"] = ["r0.c2"]
    done, _ = last.get_finished(set())
    _settle(last)
    done2, _ = last.get_finished(set())
    assert "r0" in done | done2


def test_free_after_pack_counts_chunks_dropped_unpacked(monkeypatch):
    """A chunk made terminal without a pack (tombstoned and dropped from the
    queue, `_stage3_drop_unpacked_chunks`) counts like a packed one: the
    send reports once the rest are packed; the packed chunk's terminal
    releases its rows without a second report."""
    last, gated, terminals, packed = _fap_stage(monkeypatch, 1)
    free_before = packed.rows.num_free
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    _settle(last)
    assert _registered(gated) == ["r0.c0"]
    assert "r0" not in last._done_sending
    last._stage3_drop_unpacked_chunks("r0")
    record = last._stage3_chunked_sends["r0"]
    assert record.terminal == {1, 2} and record.packed == {0}
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    terminals["done"] = ["r0.c0"]
    done, _ = last.get_finished(set())
    assert "r0" not in done
    assert not packed.send_rows and packed.rows.num_free == free_before


def test_free_after_pack_tail_first(monkeypatch):
    """stage3_chunk_tail_first: packed positions follow the staging order
    (c2 first); the send reports once c0, last staged, is packed."""
    monkeypatch.setattr(tc, "_stage3_chunk_tail_first", lambda _cfg: True)
    last, gated, terminals, packed = _fap_stage(monkeypatch, 1)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    _settle(last)
    for done_now in (["r0.c2"], ["r0.c1"]):
        done, _ = last.get_finished(set())
        assert "r0" not in done
        terminals["done"] = done_now
        done, _ = last.get_finished(set())
        _settle(last)
        assert "r0" not in done
    assert _registered(gated) == ["r0.c2", "r0.c1", "r0.c0"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}


@pytest.mark.parametrize("source", ["register", "probe"])
def test_free_after_pack_with_skip_head_drop(monkeypatch, source):
    """pp_stage3_free_after_pack with stage3_skip_head_drop (tail-first,
    W=2, D skipped c0..c3): the consumer cancel of c3 (at its registration,
    or seen by the status probe) drops the unpacked c2..c0 as terminal;
    the send reports once c4 is packed, before c4's terminal, and once
    only."""
    last, gated, terminals, packed, events = _skip_head_stage(monkeypatch)
    last._stage3_free_after_pack = True
    free_before = packed.rows.num_free
    if source == "register":
        gated.errors["r0.c3"] = RuntimeError(tc._STAGE3_REGISTRATION_CANCELLED_ERROR)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(5120)}))
    _settle(last)
    if source == "probe":
        assert _registered(gated) == ["r0.c4", "r0.c3"]
        assert "r0" not in last._done_sending
        monkeypatch.setattr(tc.dist_utils, "get_stage3_status_probe_s", lambda: 1.0)
        ctl = last._require_stage3_controller()[0]
        statuses = {"r0.c3": tc._STAGE3_REGISTRY_STATUS_CANCELLED}
        ctl.get_request_block_status = lambda keys: [
            statuses.get(k, 2) for k, _ in keys
        ]
        last._probe_stage3_registrations(ctl, 0.0)  # arms the grace period
        last._probe_stage3_registrations(ctl, 10.0)
    assert [e["dropped"] for e in events] == [3]
    record = last._stage3_chunked_sends["r0"]
    assert {2, 3, 4} <= record.terminal  # positions of c2, c1, c0
    assert record.freed_after_pack
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    assert "r0.c4" in last._stage3_registered_sends  # still held, pullable
    terminals["done"] = ["r0.c4"]
    done, _ = last.get_finished(set())
    assert "r0" not in done
    assert not packed.send_rows and packed.rows.num_free == free_before
    assert not last._stage3_chunked_sends and not last._stage3_chunk_parent


def test_status_probe_knob(monkeypatch):
    def cfg(extra):
        return types.SimpleNamespace(
            kv_transfer_config=types.SimpleNamespace(
                kv_connector=tc._RAIDEN_CONNECTOR_NAME,
                kv_connector_extra_config=extra,
            )
        )

    monkeypatch.setattr(tc.dist_utils, "get_stage3_status_probe_s", lambda: 1.0)
    assert tc._stage3_status_probe_s(cfg({})) == 1.0
    assert tc._stage3_status_probe_s(cfg({"stage3_status_probe_s": 0.2})) == 0.2
    assert tc._stage3_status_probe_s(cfg({"stage3_status_probe_s": 0})) == 1.0
    assert tc._stage3_status_probe_s(cfg({"stage3_status_probe_s": "x"})) == 1.0
    assert tc._stage3_status_probe_s(None) == 1.0
