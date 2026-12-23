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
"""L3-b prompt-tail records (VLLM_TPU_OFFLOAD_PROMPT_TAIL_UNIT), CPU unit tests.

Covers offload/prompt_tail.py, scheduler chunk splitting, state capture,
save/load round-trip, refusals, default-OFF identity, draft-tier tail rows,
index eviction/demotion, and SupersedeTracker integration.
"""

from __future__ import annotations

import inspect
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from tests.offload.test_raiden_store_offload import FakeKVCacheStore, make_manager

BS = 3200
U = 128
NB = 96
GID_S, GID_A, GID_D = 0, 1, 2
SALT = {GID_A: 0x5A5A, GID_D: 0x3C3C}
# N1 = 7,400: f = 6,400, t = 7,296, L = 896
P1 = [(7 * i + 3) % 50_000 + 10 for i in range(7_400)]
EXTRA = [(11 * i + 5) % 40_000 + 20 for i in range(4_000)]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in (
        "VLLM_TPU_OFFLOAD_TIER_CLASSES",
        "VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE",
        "VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED",
        "VLLM_TPU_PREFIX_LOOKUP_LOG",
        "QWEN4_EXP_PD_DRAFT_CACHE",
        "VLLM_TPU_OFFLOAD_DIVERGENT_HITS",
        "VLLM_TPU_OFFLOAD_PROMPT_TAIL_UNIT",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_TIER_POLICY", "victim")
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_TELEMETRY_S", "0")


def _step(state: int, token: int) -> int:
    return (state * 1_000_003 + int(token) + 1) % (1 << 61)


def _cold_rows(tokens: list[int]) -> list[int]:
    state, rows = 0, []
    for tok in tokens:
        state = _step(state, tok)
        rows.append(state)
    return rows


class _ByteStore(FakeKVCacheStore):
    """Saves copy the source page to host, loads copy it back; polls land all."""

    def __init__(self, pool: np.ndarray):
        super().__init__()
        self.pool = pool
        self.host: dict[bytes, np.ndarray] = {}

    def save(self, block_hashes, dst_raiden_id=None):
        ok = super().save(block_hashes, dst_raiden_id)
        if ok:
            for h in block_hashes:
                self.host[h] = self.pool[self.entries[h].device_block_id].copy()
        return ok

    def load(self, block_hashes, device_block_ids, slices=None):
        ok = super().load(block_hashes, device_block_ids, slices)
        if ok:
            for h, d in zip(block_hashes, device_block_ids):
                self.pool[d] = self.host[h].copy()
        return ok

    def poll_save_status(self):
        if self._saving:
            self.complete_save(list(self._saving))
        return super().poll_save_status()

    def poll_load_status(self):
        if self._loading:
            self.complete_load(list(self._loading))
        return super().poll_load_status()

    def evict(self, hashes):
        for h in hashes:
            self.entries.pop(h, None)
        self.simulate_evict(list(hashes))


def _kv_config(draft: bool = False):
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )

    attention = FullAttentionSpec(
        block_size=BS, num_kv_heads=1, head_size=8, dtype=torch.float32
    )
    state = MambaSpec(
        block_size=BS,
        shapes=((1, 8),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
        page_size_padded=attention.page_size_bytes,
    )
    groups = [
        KVCacheGroupSpec(["state"], state),
        KVCacheGroupSpec(["attention"], attention),
    ]
    if draft:
        groups.append(
            KVCacheGroupSpec(
                ["draft"],
                FullAttentionSpec(
                    block_size=BS, num_kv_heads=1, head_size=8, dtype=torch.float32
                ),
            )
        )
    return KVCacheConfig(
        num_blocks=NB,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=0,
    )


class _Harness:
    """KVCacheManager + connector scheduler + byte pool for two turns."""

    def __init__(self, monkeypatch, unit: int | None = U, draft: bool = False):
        from vllm.utils.hashing import sha256
        from vllm.v1.core.kv_cache_manager import KVCacheManager
        from vllm.v1.core.kv_cache_utils import init_none_hash
        from vllm.v1.core.sched.scheduler import Scheduler

        from vllm_torchtpu.offload import prompt_tail, victim
        from vllm_torchtpu.offload.raiden_connector import (
            TPURaidenOffloadingScheduler,
        )

        monkeypatch.setattr(
            Scheduler,
            "_mamba_block_aligned_split",
            Scheduler._mamba_block_aligned_split,
        )
        if unit:
            monkeypatch.setenv("VLLM_TPU_OFFLOAD_PROMPT_TAIL_UNIT", str(unit))
            prompt_tail.patch_prompt_tail_split()
        monkeypatch.setattr(victim, "_TAP", None)
        init_none_hash(sha256)
        self.kvc = _kv_config(draft)
        self.gids = list(range(len(self.kvc.kv_cache_groups)))
        self.kvm = KVCacheManager(
            self.kvc,
            max_model_len=32_000,
            scheduler_block_size=BS,
            hash_block_size=BS,
            enable_caching=True,
        )
        self.pool = np.zeros((NB, BS), dtype=np.int64)
        self.store = _ByteStore(self.pool)
        self.manager = make_manager(
            self.store, device_block_size_factor=1, num_blocks=64, world_size=1
        )
        spec = NS(
            config=NS(
                groups=[
                    NS(
                        group_id=g,
                        tokens_per_block=BS,
                        sliding_window_size_in_chunks=None,
                    )
                    for g in self.gids
                ]
            ),
            blocks_per_chunk=1,
            tokens_per_hash=BS,
            offload_prompt_only=False,
            kv_events_config=NS(
                enable_kv_cache_events=False, self_describing_kv_events=False
            ),
            get_manager=lambda: self.manager,
            tokens_per_block=[BS] * len(self.gids),
            bytes_per_block_all_ranks=1000,
            extra_config={},
        )
        vcfg = NS(
            cache_config=NS(
                prefix_cache_retention_interval=None, enable_prefix_caching=True
            ),
            speculative_config=None,
            parallel_config=NS(
                world_size=1, decode_context_parallel_size=1, pipeline_parallel_size=1
            ),
            num_hash_lookahead_tokens=0,
        )
        self.sched = TPURaidenOffloadingScheduler(spec, vcfg, self.kvc)
        self.tail = self.sched.__dict__.get("_tail")
        if self.tail is not None:
            self.tail.pool = self.kvm.block_pool
        self.state: dict[str, int] = {}

    def request(self, rid: str, tokens: list[int]):
        from vllm import SamplingParams
        from vllm.utils.hashing import sha256
        from vllm.v1.core.kv_cache_utils import get_request_block_hasher
        from vllm.v1.request import Request

        return Request(
            rid,
            list(tokens),
            SamplingParams(max_tokens=1),
            None,
            block_hasher=get_request_block_hasher(BS, sha256),
        )

    def track(self, req) -> None:
        rs = self.sched._req_status[req.request_id]
        rs.update_offload_keys()
        for i, gs in enumerate(rs.group_states):
            gs.block_ids = list(self.kvm.get_block_ids(req.request_id)[self.gids[i]])

    def ids(self, req, gid: int) -> list[int]:
        return self.kvm.get_block_ids(req.request_id)[gid]

    def forward(self, req, s: int, e: int, from_pool: bool = False) -> None:
        tokens = req.prompt_token_ids
        if s and from_pool:
            st = int(self.pool[self.ids(req, GID_S)[-(-s // BS) - 1], 0])
        else:
            st = self.state.get(req.request_id, 0)
        attn = [g for g in self.gids if g != GID_S]
        for p in range(s, e):
            st = _step(st, tokens[p])
            for g in attn:
                self.pool[self.ids(req, g)[p // BS], p % BS] = st ^ SALT[g]
        self.state[req.request_id] = st
        self.pool[self.ids(req, GID_S)[-(-e // BS) - 1], 0] = st

    def split_fn(self, patched: bool = True):
        from vllm.v1.core.sched.scheduler import Scheduler

        fn = Scheduler._mamba_block_aligned_split
        if not patched:
            fn = inspect.unwrap(fn)
        me = NS(
            cache_config=NS(block_size=BS),
            block_size=BS,
            use_eagle_block_drop=False,
            hash_block_size=BS,
            mamba_has_prefill_checkpoint_blocks=False,
            max_num_scheduled_tokens=16_384,
            scheduler_config=NS(long_prefill_token_threshold=0),
            mamba_partial_cache_hit=False,
            mamba_shared_prefix_checkpoint=False,
            mamba_prefill_checkpoint_alignment=None,
            num_prefill_lookahead=1,
            num_hash_lookahead_tokens=0,
            kv_cache_manager=self.kvm,
            connector=None,
        )
        return lambda req, n, local=0, ext=0: fn(me, req, n, local, ext)

    def prefill(
        self, req, start: int, from_pool: bool = False, capture: bool = True
    ) -> list[int]:
        split, ends, first = self.split_fn(), [], True
        while start < req.num_prompt_tokens:
            n = split(req, req.num_prompt_tokens - start)
            assert n > 0
            assert self.kvm.allocate_slots(req, n) is not None
            self.track(req)
            if capture and self.tail is not None:
                so = NS(
                    num_scheduled_tokens={req.request_id: n},
                    kv_cache_block_copies=None,
                )
                self.tail.plan_capture(self.sched, so)
                for c in so.kv_cache_block_copies or ():
                    self.pool[c.dst_block_id] = self.pool[c.src_block_id]
            self.forward(req, start, start + n, from_pool=from_pool and first)
            first = False
            start += n
            req.num_computed_tokens = start
            ends.append(start)
        return ends

    def turn1(self, tokens: list[int] = P1, rid: str = "r1"):
        from vllm.v1.request import RequestStatus

        req = self.request(rid, tokens)
        self.kvm.new_step_starts()
        self.sched.on_new_request(req)
        blocks, local = self.kvm.get_computed_blocks(req)[:2]
        ext, _ = self.sched.get_num_new_matched_tokens(req, local)
        assert local == 0 and ext == 0
        ends = self.prefill(req, local)
        req.status = RequestStatus.FINISHED_LENGTH_CAPPED
        self.sched.request_finished(req)
        self.kvm.free(req)
        return req, local, ext, ends

    def lookup(self, req):
        self.kvm.new_step_starts()
        self.sched.on_new_request(req)
        blocks, local = self.kvm.get_computed_blocks(req)[:2]
        ext, load = self.sched.get_num_new_matched_tokens(req, local)
        return blocks, local, ext, load

    def load(self, req, blocks, local: int, ext: int):
        assert (
            self.kvm.allocate_slots(
                req, 0, local, blocks, num_external_computed_tokens=ext
            )
            is not None
        )
        self.sched.update_state_after_alloc(
            req, self.kvm.get_blocks(req.request_id), ext
        )
        jobs = dict(self.sched._current_batch_load_jobs)
        self.sched._current_batch_load_jobs.clear()
        for job_id, job in jobs.items():
            self.manager.submit_load_job(
                job_id,
                job.src_spec.keys,
                job.dst_spec.block_ids.tolist(),
                job.req_id,
                pinned=job.src_spec.pinned,
            )
            done = self.manager.drain_jobs({job_id})
            assert any(f.job_id == job_id and f.success for f in done), done
        req.num_computed_tokens = local + ext
        return jobs


def _record_keys(h: _Harness, req):
    tail = h.tail
    assert tail is not None
    (record,) = [
        r
        for rs in tail.index.values()
        for r in rs
        if r.parent == bytes(req.block_hashes[1])
    ]
    return record, {g: tail.make_key(record.rec_hash, g) for g in h.gids}


def test_l3b_roundtrip_hit_and_full_prefill_equivalence(monkeypatch):
    h = _Harness(monkeypatch)
    r1, local1, ext1, ends1 = h.turn1()
    assert (local1, ext1, ends1) == (0, 0, [6400, 7296, 7400])
    assert h.tail.counts["tail_captures"] == 1
    assert h.tail.counts["tail_stored"] == 1

    record, keys = _record_keys(h, r1)
    assert (record.length, record.draft_rows) == (896, 0)
    expect = _cold_rows(P1)
    host_a = h.store.host[h.manager._sub_hashes(keys[GID_A])[0]]
    host_s = h.store.host[h.manager._sub_hashes(keys[GID_S])[0]]
    assert list(host_a[:896]) == [expect[p] ^ SALT[GID_A] for p in range(6400, 7296)]
    assert int(host_s[0]) == expect[7295]

    cached = {b.block_id for b in h.kvm.block_pool.blocks if b.block_hash is not None}
    for b in range(NB):
        if b not in cached:
            h.pool[b] = -1

    p2 = P1[:7296] + EXTRA
    r2 = h.request("r2", p2)
    blocks, local, ext, load = h.lookup(r2)
    assert (local, ext, load) == (6400, 896, True)
    assert h.tail.tail_tokens("r2") == 896

    jobs = h.load(r2, blocks, local, ext)
    (job,) = jobs.values()
    assert list(job.src_spec.keys) == [keys[g] for g in h.gids]
    assert job.dst_spec.block_ids.tolist() == [h.ids(r2, g)[2] for g in h.gids]
    assert h.tail.counts["tail_hits"] == 1
    assert h.tail.counts["tail_hit_tokens"] == 896

    got_a = list(h.pool[h.ids(r2, GID_A)[2], :896])
    assert got_a == [expect[p] ^ SALT[GID_A] for p in range(6400, 7296)]
    assert int(h.pool[h.ids(r2, GID_S)[2], 0]) == expect[7295]

    base_split = h.split_fn(patched=False)
    assert base_split(r2, len(p2) - 7296) == 9600 - 7296
    ends2 = h.prefill(r2, 7296, from_pool=True)
    t2 = len(p2) // U * U
    assert ends2 == [9600, t2, len(p2)]

    ref = _cold_rows(p2)
    ids_a = h.ids(r2, GID_A)
    assert len(ids_a) >= -(-len(p2) // BS)
    assert 0 not in ids_a[: -(-len(p2) // BS)]
    shipped = [int(h.pool[ids_a[p // BS], p % BS]) for p in range(len(p2))]
    assert shipped == [x ^ SALT[GID_A] for x in ref]


@pytest.mark.parametrize(
    "case", ["hash", "state_gone", "rows_gone", "bad_len", "too_long", "evicted"]
)
def test_l3b_refusals(monkeypatch, case):
    from vllm_torchtpu.offload import prompt_tail

    h = _Harness(monkeypatch)
    r1 = h.turn1()[0]
    record, keys = _record_keys(h, r1)
    p2 = P1[:7296] + EXTRA
    want = {
        "hash": "tail_refused_hash",
        "state_gone": "tail_refused_onesided",
        "rows_gone": "tail_refused_onesided",
        "bad_len": "tail_refused_len",
        "too_long": "tail_refused_len",
        "evicted": "tail_evicted",
    }[case]
    if case == "hash":
        p2 = list(p2)
        p2[6405] += 1
    elif case in ("state_gone", "rows_gone", "evicted"):
        gone = {
            "state_gone": [GID_S],
            "rows_gone": [GID_A],
            "evicted": [GID_S, GID_A],
        }[case]
        h.store.evict([s for g in gone for s in h.manager._sub_hashes(keys[g])])
    elif case == "bad_len":
        h.tail.drop(record)
        h.tail.register(record._replace(length=900))
    elif case == "too_long":
        p2 = P1[:7296]
    r2 = h.request("r2", p2)
    _, local, ext, _ = h.lookup(r2)
    assert (local, ext) == (6400, 0)
    assert h.tail.counts[want] == 1
    assert h.sched._req_status["r2"].partial_tail_boundary is None
    if case in ("state_gone", "rows_gone", "evicted", "bad_len"):
        assert h.tail.size == 0
    assert prompt_tail.UNITS == (128, 640)


def test_l3b_unset_is_complete_noop(monkeypatch):
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm_torchtpu.offload import lookup_log, prompt_tail

    prompt_tail.patch_prompt_tail_split()
    assert not getattr(
        Scheduler._mamba_block_aligned_split, prompt_tail._PATCH_FLAG, False
    )
    h = _Harness(monkeypatch, unit=None)
    assert "_tail" not in h.sched.__dict__
    assert "_lookup" not in h.sched.__dict__
    assert "_make_boundary_key" not in h.sched.__dict__

    h.turn1()
    p2 = P1[:7296] + EXTRA
    r2 = h.request("r2", p2)
    _, local, ext, _ = h.lookup(r2)
    assert (local, ext) == (6400, 0)
    assert "tail_" not in h.sched.telemetry_line()

    lines: list[str] = []
    monkeypatch.setattr(
        lookup_log, "logger", NS(info=lambda fmt, *a: lines.append(fmt % a))
    )
    monkeypatch.setattr(lookup_log, "enabled", lambda: True)
    r3 = h.request("r3", p2)
    h.lookup(r3)
    fields = sorted(json.loads(lines[0].split(" ", 1)[1])) if lines else []
    assert "tail_tokens" not in fields


def test_l3b_draft_rows(monkeypatch):
    from vllm.v1.request import RequestStatus

    from vllm_torchtpu.core import producer_draft_cache as pdc

    h = _Harness(monkeypatch, draft=True)
    h.sched.__dict__["_q38_draft_tier_cfg"] = (2,)
    h.sched.__dict__["_q38_draft_tier_tel"] = {
        "lookups": 0,
        "deferred": 0,
        "windows": 0,
        "window_tokens": 0,
        "loads": 0,
        "load_tokens": 0,
    }
    tail = h.tail
    tail.sync(h.sched)
    req = h.request("x", P1)
    req._q38_producer_draft_hit, req.num_cached_tokens = 0, 0
    assert tail.draft_valid(req, 6400, 7296)
    req._q38_producer_draft_hit, req.num_cached_tokens = 3200, 6900
    assert not tail.draft_valid(req, 6400, 7296)

    r1 = h.request("r1", P1)
    r1._q38_producer_draft_hit = 7400
    h.sched.on_new_request(r1)
    h.prefill(r1, 0)
    r1.status = RequestStatus.FINISHED_LENGTH_CAPPED
    h.sched.request_finished(r1)
    h.kvm.free(r1)
    record, keys = _record_keys(h, r1)
    assert record.draft_rows == 895
    assert h.manager.holds(keys[GID_D])

    r2 = h.request("r2", P1[:7296] + EXTRA)
    blocks, local, ext, _ = h.lookup(r2)
    assert (local, ext) == (6400, 896)
    rs = h.sched._req_status["r2"]
    assert tail.draft_end(h.sched, rs, 6400, 6400) == 7295
    assert tail.draft_end(h.sched, rs, 6400, 3200) == 3200
    setattr(r2, pdc.TIER_ATTR, (6400, 7295))
    assert (
        h.kvm.allocate_slots(r2, 0, local, blocks, num_external_computed_tokens=ext)
        is not None
    )
    pdc.update_state_after_alloc_e(h.sched, r2, h.kvm.get_blocks("r2"), ext)
    (job,) = h.sched._current_batch_load_jobs.values()
    assert list(job.src_spec.keys) == [keys[g] for g in h.gids]
    assert job.dst_spec.block_ids.tolist() == [h.ids(r2, g)[2] for g in h.gids]


def test_l3b_age_eviction_and_supersede_demotion(monkeypatch):
    from vllm.v1.request import RequestStatus

    from vllm_torchtpu.offload import prompt_tail

    h = _Harness(monkeypatch)
    r1 = h.turn1()[0]
    _, keys = _record_keys(h, r1)
    subs = {s for k in keys.values() for s in h.manager._sub_hashes(k)}
    assert not subs & set(h.store.pinned_hashes())

    r2 = h.request("r2", P1[:7296] + EXTRA)
    before = [c.name for c in h.store.calls]
    h.lookup(r2)
    new = [c.name for c in h.store.calls[len(before) :]]
    assert not {"touch", "insert", "save"} & set(new)

    h.store.evict(sorted(subs))
    r3 = h.request("r3", P1[:7296] + EXTRA)
    _, local, ext, _ = h.lookup(r3)
    assert (local, ext, h.tail.size, h.tail.counts["tail_evicted"]) == (6400, 0, 0, 1)

    tail = prompt_tail.PromptTail(
        U, BS, h.sched.config.kv_group_configs, [0], (), h.tail.make_key, b"s", 3, cap=3
    )
    recs = [
        prompt_tail.TailRecord(bytes([i]) * 32, b"t", 128, bytes([i + 100]) * 32, 0)
        for i in range(5)
    ]
    for r in recs:
        tail.register(r)
    assert list(tail.index) == [r.parent for r in recs[2:]]
    assert tail.size == 3

    demoted: list = []
    mapped: dict[bytes, bytes] = {}

    class _Sup:
        def supersede_by(self, parent, rec):
            mapped[parent] = rec
            return 1

        def on_finished(self, block_hashes):
            return 0, 0

    h2 = _Harness(monkeypatch)
    h2.sched.__dict__["_supersede"] = _Sup()
    h2.manager.demote = lambda ks: demoted.extend(ks) or len(ks)
    r1b = h2.turn1()[0]
    rec1, keys1 = _record_keys(h2, r1b)
    assert mapped == {bytes(r1b.block_hashes[1]): rec1.rec_hash}

    p2 = P1[:7296] + EXTRA
    r2b = h2.request("r2", p2)
    blocks, local, ext, _ = h2.lookup(r2b)
    h2.load(r2b, blocks, local, ext)
    h2.prefill(r2b, 7296, from_pool=True)
    r2b.status = RequestStatus.FINISHED_LENGTH_CAPPED
    h2.sched.request_finished(r2b)
    assert set(keys1.values()) <= set(demoted)


def test_l3b_supersede_checkpoint():
    from vllm_torchtpu.offload.supersede import SupersedeTracker

    held: set[bytes] = set()
    tracker = SupersedeTracker(
        [0],
        1,
        lambda h, g: h + g.to_bytes(4, "big"),
        lambda k: k in held,
        lambda ks: 0,
    )
    tracker.pool = NS(
        get_cached_block=lambda h, g: object() if h == b"F" * 32 else None
    )
    assert tracker.supersede_by(b"F" * 32, b"R" * 32) == 0
    victim_key = b"F" * 32 + (0).to_bytes(4, "big")
    held.add(b"R" * 32 + (0).to_bytes(4, "big"))
    assert tracker.filter_victims([(victim_key, 7)], lambda k: 0) == ([], 1)
    held.clear()
    assert tracker.filter_victims([(victim_key, 7)], lambda k: 0) == (
        [(victim_key, 7)],
        0,
    )


def test_l3b_split_stop_rules_and_validation(monkeypatch):
    from vllm_torchtpu.offload import prompt_tail

    assert prompt_tail.split_stop(7400, 128, BS) == 7296
    assert prompt_tail.split_stop(7400, 640, BS) == 7040
    assert prompt_tail.split_stop(6400, 128, BS) == 0
    assert prompt_tail.split_stop(6401, 128, BS) == 0
    assert prompt_tail.split_stop(7296, 128, BS) == 0
    assert prompt_tail.bounds(7400, 128, BS) == (6400, 7296)
    assert prompt_tail.unit() is None
    monkeypatch.setenv(prompt_tail.ENV, "100")
    with pytest.raises(ValueError, match="must be one of"):
        prompt_tail.unit()


def test_prompt_tail_f0_lora_salt_and_mm_isolation(monkeypatch):
    from vllm.v1.request import RequestStatus

    h = _Harness(monkeypatch, unit=128)
    tokens = list(range(1, 1001))  # f=0, t=896

    # Request A with LoRA "lora-a" and cache_salt "s1" saves a tail at f=0.
    ra = h.request("ra", tokens)
    ra.lora_request = NS(lora_name="lora-a")
    ra.cache_salt = "s1"
    h.kvm.new_step_starts()
    h.sched.on_new_request(ra)
    h.prefill(ra, 0)
    ra.status = RequestStatus.FINISHED_STOPPED
    h.sched.request_finished(ra)
    h.kvm.free(ra)
    assert h.tail.counts["tail_stored"] == 1

    # Request B with different LoRA / cache_salt must NOT match A's record.
    rb = h.request("rb", tokens)
    rb.lora_request = NS(lora_name="lora-b")
    rb.cache_salt = "s1"
    h.sched.on_new_request(rb)
    assert h.tail.extend(h.sched, h.sched._req_status["rb"], 0) == 0

    rc = h.request("rc", tokens)
    rc.lora_request = NS(lora_name="lora-a")
    rc.cache_salt = "s2"
    h.sched.on_new_request(rc)
    assert h.tail.extend(h.sched, h.sched._req_status["rc"], 0) == 0

    # Same LoRA + cache_salt matches, unless mm_features overlaps [0, 896).
    rd = h.request("rd", tokens)
    rd.lora_request = NS(lora_name="lora-a")
    rd.cache_salt = "s1"
    h.sched.on_new_request(rd)
    assert h.tail.extend(h.sched, h.sched._req_status["rd"], 0) == 896

    re_mm = h.request("re-mm", tokens)
    re_mm.lora_request = NS(lora_name="lora-a")
    re_mm.cache_salt = "s1"
    re_mm.mm_features = [NS(mm_position=NS(offset=100, length=16))]
    h.sched.on_new_request(re_mm)
    assert h.tail.extend(h.sched, h.sched._req_status["re-mm"], 0) == 0


@pytest.mark.parametrize("mode", ["store_fails", "aborted"])
def test_prompt_tail_failure_and_abort_return_free_blocks(monkeypatch, mode):
    from vllm.v1.request import RequestStatus

    h = _Harness(monkeypatch, unit=128)
    baseline_free = h.kvm.block_pool.get_num_free_blocks()
    tokens = list(range(1, 1001))  # f=0, t=896
    req = h.request(f"r-{mode}", tokens)
    h.kvm.new_step_starts()
    h.sched.on_new_request(req)
    h.prefill(req, 0)
    assert h.tail.counts["tail_captures"] == 1

    if mode == "store_fails":
        monkeypatch.setattr(h.sched, "_tail_store", lambda keys, blocks: False)
        req.status = RequestStatus.FINISHED_STOPPED
    else:
        req.status = RequestStatus.FINISHED_ABORTED

    h.sched.request_finished(req)
    h.kvm.free(req)
    if mode == "store_fails":
        assert h.tail.counts["tail_store_failed"] == 1
        assert len(h.tail.poisoned) == 1
    else:
        assert h.tail.counts["tail_capture_skipped"] == 1

    # Capture blocks are deferred for min_age ticks and returned to the pool.
    for _ in range(h.tail.min_age):
        h.tail.plan_capture(h.sched, NS(num_scheduled_tokens={}))
    assert h.kvm.block_pool.get_num_free_blocks() == baseline_free


def test_patch_prompt_tail_split_uses_scheduler_block_size_under_pcp(monkeypatch):
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm_torchtpu.offload import prompt_tail

    monkeypatch.setenv(prompt_tail.ENV, "128")
    monkeypatch.setattr(
        Scheduler,
        "_mamba_block_aligned_split",
        Scheduler._mamba_block_aligned_split,
    )
    prompt_tail.patch_prompt_tail_split()

    # Hybrid PCP (pcp=2): cache_config.block_size is rank-local physical 1600,
    # while self.block_size is logical 3200. For N=4850, split_stop(4850, 128, 3200)
    # is 4736, whereas split_stop(4850, 128, 1600) would wrongly be 0.
    me = NS(
        cache_config=NS(block_size=1600),
        block_size=3200,
        use_eagle_block_drop=False,
        hash_block_size=3200,
        mamba_has_prefill_checkpoint_blocks=False,
        max_num_scheduled_tokens=16_384,
        scheduler_config=NS(long_prefill_token_threshold=0),
        mamba_partial_cache_hit=False,
        mamba_shared_prefix_checkpoint=False,
        mamba_prefill_checkpoint_alignment=None,
        num_prefill_lookahead=1,
        num_hash_lookahead_tokens=0,
        connector=None,
    )
    req = NS(
        num_prompt_tokens=4850,
        num_computed_tokens=3200,
        num_tokens=4850,
        shared_prefix_boundary=0,
    )
    n = Scheduler._mamba_block_aligned_split(me, req, 1650, 0, 0)
    assert 3200 + n == 4736


def test_connector_bind_gpu_block_pool_forwards_to_prompt_tail(monkeypatch):
    """Outer TPURaidenOffloadingConnector.bind_gpu_block_pool must forward to
    connector_scheduler so PromptTail.pool is wired in production."""
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

    monkeypatch.setenv("VLLM_TPU_OFFLOAD_PROMPT_TAIL_UNIT", "128")
    h = _Harness(monkeypatch)
    assert h.tail is not None
    h.tail.pool = None

    conn = object.__new__(TPURaidenOffloadingConnector)
    conn.connector_scheduler = h.sched
    conn.bind_gpu_block_pool(h.kvm.block_pool)
    assert h.tail.pool is h.kvm.block_pool

    # Worker-only connector (connector_scheduler is None) must be a safe no-op.
    worker_conn = object.__new__(TPURaidenOffloadingConnector)
    worker_conn.connector_scheduler = None
    worker_conn.bind_gpu_block_pool(h.kvm.block_pool)
