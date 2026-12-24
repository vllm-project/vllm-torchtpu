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
"""CPU unit tests for late non-output-rank RPC fan-in in TpuMultiprocExecutor."""

from __future__ import annotations

import collections
from types import SimpleNamespace

import pytest
from vllm.v1.executor.multiproc_executor import MultiprocExecutor, WorkerProc
from vllm.v1.outputs import KVConnectorOutput

from vllm_torchtpu.additional_config_flags import FANIN_LATE_KEY
from vllm_torchtpu.core import fanin_late, spin_wait
from vllm_torchtpu.executors.tpu_multiproc_executor import TpuMultiprocExecutor


class _FakeMQ:
    def __init__(self, items):
        self.items = collections.deque(items)
        self.reads = 0
        self.spin_calls = []

    def dequeue(self, timeout=None):
        self.reads += 1
        item = self.items.popleft()
        if isinstance(item, BaseException):
            raise item
        return item

    def readable(self):
        return bool(self.items)

    def spin_until_readable(self, pending, deadline):
        self.spin_calls.append((list(pending), deadline))
        return None


class _FakeBroadcast:
    def __init__(self):
        self.sent = []

    def enqueue(self, item):
        self.sent.append(item)


class _FakeAgg:
    def __init__(self):
        self.calls = []
        self.ft_deferred = []

    def aggregate(self, outputs, output_rank=0):
        self.calls.append((list(outputs), output_rank))
        return outputs[output_rank]

    def ft_defer_kv_connector_outputs(self, outputs):
        self.ft_deferred.append(list(outputs))


def _make_ex(
    mq_items_list,
    *,
    pp: int = 1,
    ft: bool = False,
    kv_agg=None,
    ec_agg=None,
    flag: bool = True,
):
    mqs = [_FakeMQ(items) for items in mq_items_list]
    ex = SimpleNamespace(
        rpc_broadcast_mq=_FakeBroadcast(),
        response_mqs=mqs,
        futures_queue=collections.deque(),
        is_failed=False,
        kv_output_aggregator=kv_agg,
        ec_output_aggregator=ec_agg,
        vllm_config=SimpleNamespace(
            additional_config={FANIN_LATE_KEY: flag},
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=pp, enable_fault_tolerance=ft
            ),
        ),
    )
    return ex, mqs


class TestFaninLate:
    def test_vllm_collective_rpc_sha256_matches(self):
        assert (
            spin_wait.source_sha256(MultiprocExecutor.collective_rpc)
            == fanin_late.SOURCE_SHA256
        )

    def test_engaged_gates_tp1_ec_only_and_pp(self):
        agg = _FakeAgg()
        ex_tp1, _ = _make_ex([[]], kv_agg=agg)
        assert "single worker" in fanin_late.engaged(ex_tp1)

        ex_ec, _ = _make_ex([[], []], kv_agg=agg, ec_agg=object())
        assert "EC output aggregator" in fanin_late.engaged(ex_ec)

        ex_no_kv, _ = _make_ex([[], []], kv_agg=None)
        assert "no KV connector aggregator" in fanin_late.engaged(ex_no_kv)

        ex_pp, _ = _make_ex([[], []], pp=2, kv_agg=agg)
        assert fanin_late.engaged(ex_pp) == "pipeline parallel size 2"

        ex_ok, _ = _make_ex([[], []], kv_agg=agg)
        assert fanin_late.engaged(ex_ok) == ""

    def test_sync_kv_load_forces_full_read_and_increments_full_stat(self, monkeypatch):
        monkeypatch.setattr(fanin_late, "stats", dict.fromkeys(fanin_late.stats, 0))
        ok = WorkerProc.ResponseStatus.SUCCESS
        agg = _FakeAgg()
        ex, (mq0, mq1) = _make_ex(
            [[(ok, None), (ok, "s0")], [(ok, None), (ok, "s1")]], kv_agg=agg
        )
        sched_out = SimpleNamespace(has_sync_kv_loads=True)
        res1 = fanin_late.collective_rpc_late(
            ex,
            "execute_model",
            args=(sched_out,),
            unique_reply_rank=0,
            kv_output_aggregator=agg,
        )
        assert res1 is None
        assert mq0.reads == 1 and mq1.reads == 1
        # Following sample_tokens for the same sync-KV-load step also reads full.
        res2 = fanin_late.collective_rpc_late(
            ex,
            "sample_tokens",
            unique_reply_rank=0,
            kv_output_aggregator=agg,
        )
        assert res2 == "s0"
        assert mq0.reads == 2 and mq1.reads == 2
        assert fanin_late.stats["full"] == 2
        assert fanin_late.stats["late"] == 0

    def test_drain_late_rank_failure_with_ft_salvage_and_timeout_preserves_pending(
        self, monkeypatch
    ):
        monkeypatch.setattr(fanin_late, "stats", dict.fromkeys(fanin_late.stats, 0))
        ok = WorkerProc.ResponseStatus.SUCCESS
        fail_kv = WorkerProc.ResponseStatus.FAILURE_WITH_KV_OUTPUT
        kv_out = KVConnectorOutput()
        agg = _FakeAgg()

        # 1. Late rank fails with FAILURE_WITH_KV_OUTPUT; next RPC is
        # take_draft_token_ids (kv_output_aggregator=None), yet FT salvage runs
        # via executor.kv_output_aggregator.
        ex, (mq0, mq1) = _make_ex(
            [[(ok, "r0-1"), (ok, "draft")], [(fail_kv, kv_out)]],
            ft=True,
            kv_agg=agg,
        )
        assert (
            fanin_late.collective_rpc_late(
                ex,
                "execute_model",
                args=(SimpleNamespace(has_sync_kv_loads=False),),
                unique_reply_rank=0,
                kv_output_aggregator=agg,
            )
            == "r0-1"
        )
        with pytest.raises(RuntimeError, match="One or more workers failed"):
            fanin_late.collective_rpc_late(
                ex, "take_draft_token_ids", unique_reply_rank=0
            )
        assert agg.ft_deferred == [[kv_out]]

        # 2. TimeoutError mid-drain preserves unread ranks AND partial replies
        # already read from earlier ranks in the same entry.
        ex_to, (m0, m1, m2) = _make_ex(
            [[(ok, "a0")], [(ok, "a1")], [TimeoutError("slow"), (ok, "a2")]],
            kv_agg=agg,
        )
        fanin_late.collective_rpc_late(
            ex_to,
            "execute_model",
            args=(SimpleNamespace(has_sync_kv_loads=False),),
            unique_reply_rank=0,
            kv_output_aggregator=agg,
        )
        with pytest.raises(TimeoutError, match="timed out"):
            fanin_late.drain_pending(ex_to, method="next")
        assert list(fanin_late._st(ex_to)["pending"][0][0]) == [2]
        # Retrying drain reads rank 2 and flushes both a1 and a2 into carry.
        fanin_late.drain_on_idle(SimpleNamespace(model_executor=ex_to))
        assert not fanin_late._st(ex_to)["pending"]
        assert fanin_late._st(ex_to)["carry"] == ["a1", "a2"]
        assert m1.reads == 1 and m2.reads == 2

        # 3. With FT enabled, a failure on rank 1 before rank 2 times out is
        # preserved on the pending entry and surfaces on retry with KV salvage.
        kv_ft_to = KVConnectorOutput()
        agg_ft = _FakeAgg()
        ex_ft_to, _ = _make_ex(
            [
                [(ok, "a0")],
                [(fail_kv, kv_ft_to)],
                [TimeoutError("slow"), (ok, "a2")],
            ],
            ft=True,
            kv_agg=agg_ft,
        )
        fanin_late.collective_rpc_late(
            ex_ft_to,
            "execute_model",
            args=(SimpleNamespace(has_sync_kv_loads=False),),
            unique_reply_rank=0,
            kv_output_aggregator=agg_ft,
        )
        with pytest.raises(TimeoutError, match="timed out"):
            fanin_late.drain_pending(ex_ft_to, method="next")
        with pytest.raises(RuntimeError, match="One or more workers failed"):
            fanin_late.drain_pending(ex_ft_to, method="retry")
        assert agg_ft.ft_deferred[-1] == [kv_ft_to]
        assert not fanin_late._st(ex_ft_to)["pending"]
        assert fanin_late._st(ex_ft_to)["carry"] == []

    def test_late_carry_merges_into_next_call_and_falsy_preserves_carry(
        self, monkeypatch
    ):
        monkeypatch.setattr(fanin_late, "stats", dict.fromkeys(fanin_late.stats, 0))
        ok = WorkerProc.ResponseStatus.SUCCESS
        agg = _FakeAgg()
        ex, (mq0, mq1) = _make_ex(
            [
                [(ok, "r0-1"), (ok, None), (ok, "r0-3")],
                [(ok, "r1-1"), (ok, None), (ok, "r1-3")],
            ],
            kv_agg=agg,
        )
        sched_out = SimpleNamespace(has_sync_kv_loads=False)
        out1 = fanin_late.collective_rpc_late(
            ex,
            "execute_model",
            args=(sched_out,),
            unique_reply_rank=0,
            kv_output_aggregator=agg,
        )
        assert out1 == "r0-1"
        assert mq0.reads == 1 and mq1.reads == 0
        assert agg.calls[-1] == (["r0-1"], 0)

        # Falsy step 2 drains r1-1 into carry and preserves it until truthy step 3.
        out2 = fanin_late.collective_rpc_late(
            ex, "sample_tokens", unique_reply_rank=0, kv_output_aggregator=agg
        )
        assert out2 is None
        assert fanin_late._st(ex)["carry"] == ["r1-1"]

        out3 = fanin_late.collective_rpc_late(
            ex,
            "execute_model",
            args=(sched_out,),
            unique_reply_rank=0,
            kv_output_aggregator=agg,
        )
        assert out3 == "r0-3"
        assert agg.calls[-1] == (["r0-3", "r1-1"], 0)
        assert fanin_late._st(ex)["carry"] == []

    def test_ft_no_double_carry_and_output_rank_failure_drains_peers(self, monkeypatch):
        monkeypatch.setattr(fanin_late, "stats", dict.fromkeys(fanin_late.stats, 0))
        ok = WorkerProc.ResponseStatus.SUCCESS
        fail_kv = WorkerProc.ResponseStatus.FAILURE_WITH_KV_OUTPUT
        kv1 = KVConnectorOutput()
        kv2 = KVConnectorOutput()
        agg = _FakeAgg()

        # 3 ranks: rank 1 succeeds with kv_connector_output, rank 2 fails.
        # Rank 1's output goes to ft_defer_kv_connector_outputs and NOT st["carry"].
        ex, _ = _make_ex(
            [
                [(ok, "r0-1"), (ok, "draft")],
                [(ok, SimpleNamespace(kv_connector_output=kv1))],
                [(fail_kv, kv2)],
            ],
            ft=True,
            kv_agg=agg,
        )
        fanin_late.collective_rpc_late(
            ex,
            "execute_model",
            args=(SimpleNamespace(has_sync_kv_loads=False),),
            unique_reply_rank=0,
            kv_output_aggregator=agg,
        )
        with pytest.raises(RuntimeError, match="One or more workers failed"):
            fanin_late.collective_rpc_late(
                ex, "take_draft_token_ids", unique_reply_rank=0
            )
        assert agg.ft_deferred == [[kv1, kv2]]
        assert fanin_late._st(ex)["carry"] == []

        # Output rank fails on late_ok with FT: peer rank is drained and salvaged.
        agg2 = _FakeAgg()
        kv0 = KVConnectorOutput()
        kv_peer = KVConnectorOutput()
        ex2, (p0, p1) = _make_ex(
            [[(fail_kv, kv0)], [(ok, SimpleNamespace(kv_connector_output=kv_peer))]],
            ft=True,
            kv_agg=agg2,
        )
        with pytest.raises(RuntimeError, match="One or more workers failed"):
            fanin_late.collective_rpc_late(
                ex2,
                "execute_model",
                args=(SimpleNamespace(has_sync_kv_loads=False),),
                unique_reply_rank=0,
                kv_output_aggregator=agg2,
            )
        assert p0.reads == 1 and p1.reads == 1
        assert agg2.ft_deferred == [[kv0, kv_peer]]

    def test_tpu_multiproc_executor_init_and_collective_rpc_forwarding(
        self, monkeypatch
    ):
        monkeypatch.setattr(spin_wait, "_IDLE_HOOKS", [])
        monkeypatch.setattr(MultiprocExecutor, "_init_executor", lambda self: None)
        monkeypatch.setattr(
            "vllm_torchtpu._patch_multiproc_worker_global_rank_env", lambda: None
        )
        agg = _FakeAgg()

        # Engaged path registers drain_on_idle and sets _fanin_late_active=True.
        ex_on = object.__new__(TpuMultiprocExecutor)
        ex_on.vllm_config = SimpleNamespace(
            additional_config={FANIN_LATE_KEY: True},
            parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        )
        ex_on.response_mqs = [object(), object()]
        ex_on.kv_output_aggregator = agg
        ex_on.ec_output_aggregator = None
        ex_on.output_rank = 0
        ex_on._init_executor()
        assert ex_on._fanin_late_active is True
        assert fanin_late.drain_on_idle in spin_wait._IDLE_HOOKS

        # Refused path (TP=1) leaves _fanin_late_active=False.
        ex_refused = object.__new__(TpuMultiprocExecutor)
        ex_refused.vllm_config = ex_on.vllm_config
        ex_refused.response_mqs = [object()]
        ex_refused.kv_output_aggregator = agg
        ex_refused.ec_output_aggregator = None
        ex_refused.output_rank = 0
        ex_refused._init_executor()
        assert ex_refused._fanin_late_active is False

        # Verify all collective_rpc parameters forward to super() / late path.
        calls: list[tuple[str, dict]] = []

        def _rec(tag):
            def fn(
                self,
                method,
                timeout=None,
                args=(),
                kwargs=None,
                non_block=False,
                unique_reply_rank=None,
                kv_output_aggregator=None,
                ec_output_aggregator=None,
            ):
                calls.append(
                    (
                        tag,
                        {
                            "method": method,
                            "timeout": timeout,
                            "args": args,
                            "kwargs": kwargs,
                            "non_block": non_block,
                            "unique_reply_rank": unique_reply_rank,
                            "kv_output_aggregator": kv_output_aggregator,
                            "ec_output_aggregator": ec_output_aggregator,
                        },
                    )
                )

            return fn

        monkeypatch.setattr(MultiprocExecutor, "collective_rpc", _rec("super"))
        monkeypatch.setattr(fanin_late, "collective_rpc_late", _rec("late"))
        kw = {
            "timeout": 12.5,
            "args": ("a",),
            "kwargs": {"k": 1},
            "non_block": True,
            "unique_reply_rank": 0,
            "kv_output_aggregator": agg,
            "ec_output_aggregator": None,
        }
        ex_refused.collective_rpc("execute_model", **kw)
        ex_on.collective_rpc("execute_model", **kw)
        expected = {"method": "execute_model", **kw}
        assert calls == [("super", expected), ("late", expected)]

    def test_non_block_wait_mqs_and_single_rank_and_non_ft_failures(self, monkeypatch):
        monkeypatch.setattr(fanin_late, "stats", dict.fromkeys(fanin_late.stats, 0))
        ok = WorkerProc.ResponseStatus.SUCCESS
        fail = WorkerProc.ResponseStatus.FAILURE
        fail_kv = WorkerProc.ResponseStatus.FAILURE_WITH_KV_OUTPUT
        agg = _FakeAgg()

        # 1. non_block=True on late_ok waits only on mq0 (ignores unread mq1).
        ex_nb, (mq0, mq1) = _make_ex([[(ok, "r0")], []], kv_agg=agg)
        fut = fanin_late.collective_rpc_late(
            ex_nb,
            "execute_model",
            args=(SimpleNamespace(has_sync_kv_loads=False),),
            non_block=True,
            unique_reply_rank=0,
            kv_output_aggregator=agg,
        )
        assert fut.response_ready() is True
        mq0.items.clear()
        assert fut.response_ready() is False
        fut.wait_for_response([], 1.0)
        assert mq0.spin_calls == [([], 1.0)]
        assert mq1.spin_calls == []

        # Full-read (sync KV load) waits on all ranks, spinning on mq1 when mq0 ready.
        ex_full, (fmq0, fmq1) = _make_ex([[(ok, "f0")], []], kv_agg=agg)
        fut_full = fanin_late.collective_rpc_late(
            ex_full,
            "execute_model",
            args=(SimpleNamespace(has_sync_kv_loads=True),),
            non_block=True,
            unique_reply_rank=0,
            kv_output_aggregator=agg,
        )
        assert fut_full.response_ready() is False
        fut_full.wait_for_response([], 2.0)
        assert fmq0.spin_calls == []
        assert fmq1.spin_calls == [([], 2.0)]

        # 2. output_rank is not None drains prior late replies into carry and
        # returns the single-rank reply unwrapped; failure raises RuntimeError.
        ex_single, (sq0, sq1) = _make_ex(
            [[(ok, "s0"), (ok, "draft-toks"), (fail, "boom")], [(ok, "s1")]],
            kv_agg=agg,
        )
        assert (
            fanin_late.collective_rpc_late(
                ex_single,
                "execute_model",
                args=(SimpleNamespace(has_sync_kv_loads=False),),
                unique_reply_rank=0,
                kv_output_aggregator=agg,
            )
            == "s0"
        )
        draft = fanin_late.collective_rpc_late(
            ex_single, "take_draft_token_ids", unique_reply_rank=0
        )
        assert draft == "draft-toks"
        assert fanin_late._st(ex_single)["carry"] == ["s1"]
        assert sq0.reads == 2 and sq1.reads == 1

        with pytest.raises(RuntimeError, match="boom"):
            fanin_late.collective_rpc_late(
                ex_single, "take_draft_token_ids", unique_reply_rank=0
            )

        # 3. Default ft=False raises immediately on both FAILURE and
        # FAILURE_WITH_KV_OUTPUT on a late rank without deferring KV outputs.
        for status, payload, match in (
            (fail, "worker-err", "worker-err"),
            (fail_kv, KVConnectorOutput(), "KV connector output"),
        ):
            agg_noft = _FakeAgg()
            ex_noft, _ = _make_ex(
                [[(ok, "ok0"), (ok, "ok1")], [(status, payload)]],
                ft=False,
                kv_agg=agg_noft,
            )
            fanin_late.collective_rpc_late(
                ex_noft,
                "execute_model",
                args=(SimpleNamespace(has_sync_kv_loads=False),),
                unique_reply_rank=0,
                kv_output_aggregator=agg_noft,
            )
            with pytest.raises(RuntimeError, match=match):
                fanin_late.collective_rpc_late(
                    ex_noft, "take_draft_token_ids", unique_reply_rank=0
                )
            assert agg_noft.ft_deferred == []
