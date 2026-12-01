# SPDX-License-Identifier: Apache-2.0
"""L3-b prompt-tail records (VLLM_TPU_OFFLOAD_PROMPT_TAIL_UNIT; offload/prompt_tail.py), Q38_FORM=b3, CPU only.

Design: B3B4-CLIMB-2 scratch/b3b4climb/design/gdn_promptend_ckpt_design_v1.md section 6.3; built by L3B-BUILD-1.

The harness is real code wherever it is cheap: vLLM v0.31.0's KVCacheManager on a hybrid config (a Mamba "align"
state group + a full-attention group, 3,200-token blocks), the real ``Scheduler._mamba_block_aligned_split``
function (a namespace stands in for the Scheduler object), the real TPURaidenOffloadingScheduler built by its own
``__init__`` (victim policy) over the real RaidenOffloadingManager, and a byte store (the repo's FakeKVCacheStore
plus a page copy at save / load). The model is a stand-in (I): one running state S_p = H(S_{p-1}, token_p); the
attention row p is S_p ^ salt; the state slot of a chunk ending at e is block cdiv(e, 3200) - 1 (vLLM's align
invariant). A wrong prefix, a wrong boundary or a wrong destination changes the bytes.

Rows (each prints 'L3B ROW <name> ...'):
- ROUNDTRIP (1): turn 1 records rows [f, t) and the state at t; HBM copies are scrambled; turn 2 loads them into
  its fresh block; rows and state equal turn 1's byte for byte.
- HIT (2): turn 2's lookup reports h + L (not block aligned); the KVCacheManager allocates it; the load reads the
  record keys into the request's own block h / 3200 of each group; the split continues from h + L to the next
  block boundary, then block ends and the new prompt's own tail stop (R2).
- PD (3): after turn 2's prefill, the block table covers [0, N) and every attention row equals a cold prefill's
  (what the producer ships, R3 in the model).
- REFUSE (4): hash mismatch, one-sided (state gone; rows gone), wrong length, too long for the prompt, all evicted:
  the hit stays at h and each is counted.
- UNSET (5): flag unset: nothing installed, same lookups, chunk ends and telemetry text, no tail field; prints
  'L3B UNSETDIGEST <sha>' (the kit compares base and head).
- DRAFT (6): fix E: draft rows [f, t - 1) stored when written, the draft window ends at h + L - 1 (R4), E's load
  reads the record's draft key into the draft block h / 3200; a draft hole drops them.
- AGE (7): a record is a plain tier entry (no pin after its store, lookups never refresh it), it leaves the index
  when evicted, the index drops its oldest parent first, a newer record demotes the one its request loaded, and
  with supersede the f checkpoint's victim store is skipped only while the record's state is resident.

L3B_MUT is unused here: the kit's mutants edit the tree.
"""

import hashlib
import importlib.util
import json
import os
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

BS = 3200
U = 128
NB = 96
GID_S, GID_A, GID_D = 0, 1, 2
SALT = {GID_A: 0x5A5A, GID_D: 0x3C3C}
P1 = [(7 * i + 3) % 50_000 + 10 for i in range(7_400)]      # N1 = 7,400: f = 6,400, t = 7,296, L = 896
EXTRA = [(11 * i + 5) % 40_000 + 20 for i in range(4_000)]


def out(msg):
    print(f"L3B {msg}")


def _pt():
    if importlib.util.find_spec("vllm_torchtpu.offload.prompt_tail") is None:
        pytest.fail("BASE: this tree has no L3-b (vllm_torchtpu.offload.prompt_tail)")
    from vllm_torchtpu.offload import prompt_tail

    assert "/_forms/b3/" in prompt_tail.__file__, prompt_tail.__file__
    return prompt_tail


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for k in ("VLLM_TPU_OFFLOAD_TIER_CLASSES", "VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE", "VLLM_TPU_OFFLOAD_TIER_X2",
              "VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED", "VLLM_TPU_PREFIX_LOOKUP_LOG", "QWEN4_EXP_PD_DRAFT_CACHE",
              "VLLM_TPU_OFFLOAD_DIVERGENT_HITS", "VLLM_TPU_OFFLOAD_PROMPT_TAIL_UNIT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("QWEN4_EXP_HOST_TIER_POLICY", "victim")
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_TELEMETRY_S", "0")


# -- the stand-in model and byte store ---------------------------------------------------------------------------

def step(state, token):
    return (state * 1_000_003 + int(token) + 1) % (1 << 61)


def cold_rows(tokens):
    s, rows = 0, []
    for tok in tokens:
        s = step(s, tok)
        rows.append(s)
    return rows


def _byte_store_cls():
    from test_raiden_store_offload import FakeKVCacheStore

    class ByteStore(FakeKVCacheStore):
        """Saves copy the source page to the host, loads copy it back; polls land everything in flight."""

        def __init__(self, pool):
            super().__init__()
            self.pool, self.host = pool, {}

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

    return ByteStore


def _kv_config(draft=False):
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec

    attention = FullAttentionSpec(block_size=BS, num_kv_heads=1, head_size=8, dtype=torch.float32)
    state = MambaSpec(block_size=BS, shapes=((1, 8),), dtypes=(torch.float32,), mamba_cache_mode="align",
                      page_size_padded=attention.page_size_bytes)
    groups = [KVCacheGroupSpec(["state"], state), KVCacheGroupSpec(["attention"], attention)]
    if draft:
        groups.append(KVCacheGroupSpec(["draft"], FullAttentionSpec(block_size=BS, num_kv_heads=1, head_size=8,
                                                                    dtype=torch.float32)))
    return KVCacheConfig(num_blocks=NB, kv_cache_tensors=[], kv_cache_groups=groups,
                         prefix_cache_retention_interval=0)


class Harness:
    """KVCacheManager + connector scheduler + byte pool for two turns."""

    def __init__(self, monkeypatch, unit=U, draft=False):
        from test_raiden_store_offload import make_manager
        from vllm.utils.hashing import sha256
        from vllm.v1.core.kv_cache_manager import KVCacheManager
        from vllm.v1.core.kv_cache_utils import init_none_hash

        from vllm_torchtpu.offload import victim
        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        from vllm.v1.core.sched.scheduler import Scheduler

        monkeypatch.setattr(Scheduler, "_mamba_block_aligned_split", Scheduler._mamba_block_aligned_split)
        if unit:
            monkeypatch.setenv("VLLM_TPU_OFFLOAD_PROMPT_TAIL_UNIT", str(unit))
            _pt().patch_prompt_tail_split()
        monkeypatch.setattr(victim, "_TAP", None)
        init_none_hash(sha256)
        self.kvc = _kv_config(draft)
        self.gids = list(range(len(self.kvc.kv_cache_groups)))
        self.kvm = KVCacheManager(self.kvc, max_model_len=32_000, scheduler_block_size=BS, hash_block_size=BS,
                                  enable_caching=True)
        self.pool = np.zeros((NB, BS), dtype=np.int64)
        self.store = _byte_store_cls()(self.pool)
        self.manager = make_manager(self.store, device_block_size_factor=1, num_blocks=64, world_size=1)
        spec = NS(config=NS(groups=[NS(group_id=g, tokens_per_block=BS) for g in self.gids]), blocks_per_chunk=1,
                  tokens_per_hash=BS, offload_prompt_only=False,
                  # vLLM v0.31.0 OffloadingConnectorScheduler builds OffloadingEventsTracker(spec.kv_events_config),
                  # which reads both flags at init; a real OffloadingSpec sets them (events off when the engine's are).
                  kv_events_config=NS(enable_kv_cache_events=False, self_describing_kv_events=False),
                  get_manager=lambda: self.manager, tokens_per_block=[BS] * len(self.gids),
                  bytes_per_block_all_ranks=1000)
        vcfg = NS(cache_config=NS(prefix_cache_retention_interval=None, enable_prefix_caching=True),
                  speculative_config=None,
                  parallel_config=NS(world_size=1, decode_context_parallel_size=1, pipeline_parallel_size=1))
        self.sched = TPURaidenOffloadingScheduler(spec, vcfg, self.kvc)
        self.tail = self.sched.__dict__.get("_tail")
        if self.tail is not None:
            self.tail.pool = self.kvm.block_pool
        self.state = {}

    def request(self, rid, tokens):
        from vllm import SamplingParams
        from vllm.utils.hashing import sha256
        from vllm.v1.core.kv_cache_utils import get_request_block_hasher
        from vllm.v1.request import Request

        return Request(rid, list(tokens), SamplingParams(max_tokens=1), None,
                       block_hasher=get_request_block_hasher(BS, sha256))

    def track(self, req):
        rs = self.sched._req_status[req.request_id]
        rs.update_offload_keys()
        for i, gs in enumerate(rs.group_states):
            gs.block_ids = list(self.kvm.get_block_ids(req.request_id)[self.gids[i]])

    def ids(self, req, gid):
        return self.kvm.get_block_ids(req.request_id)[gid]

    def forward(self, req, s, e, from_pool=False):
        """Writes rows [s, e) of every attention group and the state at e into its slot."""
        tokens = req.prompt_token_ids
        if s and from_pool:
            st = int(self.pool[self.ids(req, GID_S)[-(-s // BS) - 1], 0])
        else:
            st = self.state.get(req.request_id, 0)
        attn = [g for g in self.gids if g != GID_S]
        for p in range(s, e):
            st = step(st, tokens[p])
            for g in attn:
                self.pool[self.ids(req, g)[p // BS], p % BS] = st ^ SALT[g]
        self.state[req.request_id] = st
        self.pool[self.ids(req, GID_S)[-(-e // BS) - 1], 0] = st

    def split_fn(self, patched=True):
        from vllm.v1.core.sched.scheduler import Scheduler

        fn = Scheduler._mamba_block_aligned_split
        if not patched:
            import inspect

            fn = inspect.unwrap(fn)
        me = NS(cache_config=NS(block_size=BS), use_eagle_block_drop=False, hash_block_size=BS,
                mamba_has_prefill_checkpoint_blocks=False, max_num_scheduled_tokens=16_384,
                scheduler_config=NS(long_prefill_token_threshold=0), mamba_partial_cache_hit=False,
                mamba_shared_prefix_checkpoint=False, mamba_prefill_checkpoint_alignment=None,
                num_prefill_lookahead=1, kv_cache_manager=self.kvm, connector=None)
        return lambda req, n, local=0, ext=0: fn(me, req, n, local, ext)

    def prefill(self, req, start, from_pool=False, capture=True):
        """Prefill from ``start`` in the split's chunks; returns the chunk ends."""
        split, ends, first = self.split_fn(), [], True
        while start < req.num_prompt_tokens:
            n = split(req, req.num_prompt_tokens - start)
            assert n > 0
            assert self.kvm.allocate_slots(req, n) is not None
            self.track(req)
            if capture and self.tail is not None:
                so = NS(num_scheduled_tokens={req.request_id: n}, kv_cache_block_copies=None)
                self.tail.plan_capture(self.sched, so)
                for c in so.kv_cache_block_copies or ():
                    self.pool[c.dst_block_id] = self.pool[c.src_block_id]
            self.forward(req, start, start + n, from_pool=from_pool and first)
            first = False
            start += n
            req.num_computed_tokens = start
            ends.append(start)
        return ends

    def turn1(self, tokens=P1, rid="r1"):
        from vllm.v1.request import RequestStatus

        req = self.request(rid, tokens)
        self.kvm.new_step_starts()   # each turn is its own scheduler step (Scheduler.schedule calls this first)
        self.sched.on_new_request(req)
        blocks, local = self.kvm.get_computed_blocks(req)[:2]
        ext, _ = self.sched.get_num_new_matched_tokens(req, local)
        assert local == 0 and ext == 0, (local, ext)
        ends = self.prefill(req, local)
        req.status = RequestStatus.FINISHED_LENGTH_CAPPED
        self.sched.request_finished(req)
        self.kvm.free(req)
        return req, local, ext, ends

    def lookup(self, req):
        # A later turn is scheduled in a later step: without this, MambaManager.get_num_blocks_to_allocate returns
        # num_gpu_blocks + 1 for a hit whose last state block the previous turn cached "this step" (allocate_slots -> None).
        self.kvm.new_step_starts()
        self.sched.on_new_request(req)
        blocks, local = self.kvm.get_computed_blocks(req)[:2]
        ext, load = self.sched.get_num_new_matched_tokens(req, local)
        return blocks, local, ext, load

    def load(self, req, blocks, local, ext):
        assert self.kvm.allocate_slots(req, 0, local, blocks, num_external_computed_tokens=ext) is not None
        self.sched.update_state_after_alloc(req, self.kvm.get_blocks(req.request_id), ext)
        jobs = dict(self.sched._current_batch_load_jobs)
        self.sched._current_batch_load_jobs.clear()
        for job_id, job in jobs.items():
            self.manager.submit_load_job(job_id, job.src_spec.keys, job.dst_spec.block_ids.tolist(), job.req_id,
                                         pinned=job.src_spec.pinned)
            done = self.manager.drain_jobs({job_id})
            assert any(f.job_id == job_id and f.success for f in done), done
        req.num_computed_tokens = local + ext
        return jobs


def _record_keys(h, req):
    tail = h.tail
    (record,) = [r for rs in tail.index.values() for r in rs if r.parent == bytes(req.block_hashes[1])]
    return record, {g: tail.make_key(record.rec_hash, g) for g in h.gids}


# -- rows ---------------------------------------------------------------------------------------------------------

def test_l3b_roundtrip_hit_pd(monkeypatch):
    """Rows ROUNDTRIP (1), HIT (2) and PD (3) on one two-turn run."""
    _pt()
    h = Harness(monkeypatch)
    r1, local1, ext1, ends1 = h.turn1()
    assert (local1, ext1, ends1) == (0, 0, [6400, 7296, 7400]), (local1, ext1, ends1)
    assert h.tail.counts["tail_captures"] == 1 and h.tail.counts["tail_stored"] == 1, h.tail.counts
    record, keys = _record_keys(h, r1)
    assert (record.length, record.draft_rows) == (896, 0)
    expect = cold_rows(P1)
    host_a = h.store.host[h.manager._sub_hashes(keys[GID_A])[0]]
    host_s = h.store.host[h.manager._sub_hashes(keys[GID_S])[0]]
    assert list(host_a[: 896]) == [expect[p] ^ SALT[GID_A] for p in range(6400, 7296)]
    assert int(host_s[0]) == expect[7295], "the record's state is not the state at t"
    # Scramble every HBM page not in the prefix cache (the turn-1 tail block and the copies were freed).
    cached = {b.block_id for b in h.kvm.block_pool.blocks if b.block_hash is not None}
    for b in range(NB):
        if b not in cached:
            h.pool[b] = -1
    p2 = P1[:7296] + EXTRA
    r2 = h.request("r2", p2)
    blocks, local, ext, load = h.lookup(r2)
    out(f"ROW HIT lookup local {local} ext {ext} load {load} tail_tokens {h.tail.tail_tokens('r2')}")
    assert (local, ext, load) == (6400, 896, True), (local, ext, load)
    jobs = h.load(r2, blocks, local, ext)
    (job,) = jobs.values()
    dst = job.dst_spec.block_ids.tolist()
    assert list(job.src_spec.keys) == [keys[g] for g in h.gids], "the load must read the record keys"
    assert dst == [h.ids(r2, g)[2] for g in h.gids], (dst, [h.ids(r2, g) for g in h.gids])
    assert h.tail.counts["tail_hits"] == 1 and h.tail.counts["tail_hit_tokens"] == 896
    got_a = list(h.pool[h.ids(r2, GID_A)[2], :896])
    assert got_a == [expect[p] ^ SALT[GID_A] for p in range(6400, 7296)], "ROUNDTRIP rows differ"
    assert int(h.pool[h.ids(r2, GID_S)[2], 0]) == expect[7295], "ROUNDTRIP state differs"
    out("ROW ROUNDTRIP ok rows [6400, 7296) and the state at 7296 identical after save, scramble, load")
    base_split = h.split_fn(patched=False)
    assert base_split(r2, len(p2) - 7296) == 9600 - 7296, "R2: vLLM's own split must realign from h + L"
    ends2 = h.prefill(r2, 7296, from_pool=True)
    t2 = len(p2) // U * U
    out(f"ROW HIT chunk ends from h+L: {ends2} (N2 {len(p2)}, t2 {t2})")
    assert ends2 == [9600, t2, len(p2)], ends2
    out("ROW HIT ok external hit h+L = 7296 scheduled, loaded into block 2, chunks realign at 9600")
    ref = cold_rows(p2)
    ids_a = h.ids(r2, GID_A)
    assert len(ids_a) >= -(-len(p2) // BS) and 0 not in ids_a[: -(-len(p2) // BS)]
    shipped = [int(h.pool[ids_a[p // BS], p % BS]) for p in range(len(p2))]
    assert shipped == [x ^ SALT[GID_A] for x in ref], "PD: rows [0, N) differ from a cold prefill"
    out(f"ROW PD ok rows [0, {len(p2)}) of the block table equal a cold prefill (load block {ids_a[2]})")


@pytest.mark.parametrize("case", ["hash", "state_gone", "rows_gone", "bad_len", "too_long", "evicted"])
def test_l3b_refusals(monkeypatch, case):
    """Row REFUSE (4)."""
    pt = _pt()
    h = Harness(monkeypatch)
    r1 = h.turn1()[0]
    record, keys = _record_keys(h, r1)
    p2 = P1[:7296] + EXTRA
    want = {"hash": "tail_refused_hash", "state_gone": "tail_refused_onesided", "rows_gone": "tail_refused_onesided",
            "bad_len": "tail_refused_len", "too_long": "tail_refused_len", "evicted": "tail_evicted"}[case]
    if case == "hash":
        p2 = list(p2)
        p2[6405] += 1
    elif case in ("state_gone", "rows_gone", "evicted"):
        gone = {"state_gone": [GID_S], "rows_gone": [GID_A], "evicted": [GID_S, GID_A]}[case]
        h.store.evict([s for g in gone for s in h.manager._sub_hashes(keys[g])])
    elif case == "bad_len":
        h.tail.drop(record)
        h.tail.register(record._replace(length=900))
    elif case == "too_long":
        p2 = P1[:7296]                      # N2 - 1 < h + L
    r2 = h.request("r2", p2)
    _, local, ext, _ = h.lookup(r2)
    out(f"ROW REFUSE {case}: local {local} ext {ext} counts {h.tail.counts}")
    assert (local, ext) == (6400, 0), (case, local, ext)
    assert h.tail.counts[want] == 1, (case, h.tail.counts)
    assert h.sched._req_status["r2"].partial_tail_boundary is None
    if case in ("state_gone", "rows_gone", "evicted", "bad_len"):
        assert h.tail.size == 0, "a refused or evicted record must leave the index"
    out(f"ROW REFUSE ok {case} -> hit stays at h, {want} = 1")
    assert pt.UNITS == (128, 640)


def test_l3b_unset_identity(monkeypatch):
    """Row UNSET (5): runs on the base tree and the head tree; the kit compares the digests."""
    from vllm.v1.core.sched.scheduler import Scheduler

    tail_mod = importlib.util.find_spec("vllm_torchtpu.offload.prompt_tail")
    if tail_mod is not None:
        from vllm_torchtpu.offload import prompt_tail

        prompt_tail.patch_prompt_tail_split()
        assert not getattr(Scheduler._mamba_block_aligned_split, prompt_tail._PATCH_FLAG, False)
    h = Harness(monkeypatch, unit=None)
    assert "_tail" not in h.sched.__dict__ and "_lookup" not in h.sched.__dict__
    assert "_make_boundary_key" not in h.sched.__dict__
    r1, local1, ext1, ends1 = h.turn1()
    p2 = P1[:7296] + EXTRA
    r2 = h.request("r2", p2)
    blocks, local, ext, load = h.lookup(r2)
    assert (local, ext) == (6400, 0)
    line = h.sched.telemetry_line()
    assert "tail_" not in line, line
    from vllm_torchtpu.offload import lookup_log

    lines = []
    monkeypatch.setattr(lookup_log, "logger", NS(info=lambda fmt, *a: lines.append(fmt % a)))
    monkeypatch.setattr(lookup_log, "enabled", lambda: True)
    r3 = h.request("r3", p2)
    h.lookup(r3)
    fields = sorted(json.loads(lines[0].split(" ", 1)[1])) if lines else []
    assert "tail_tokens" not in fields
    stable = " ".join(x for x in line.split() if not x.startswith("mem_"))
    calls = [(c.name, len(c.args[0]) if c.args and isinstance(c.args[0], list) else 0) for c in h.store.calls]
    blob = json.dumps([ends1, local1, ext1, local, ext, load, stable, fields, calls, sorted(h.store.entries) == []],
                      default=str)
    out(f"UNSETDIGEST {hashlib.sha256(blob.encode()).hexdigest()[:16]} ends {ends1} lookup {local}+{ext}")
    out("ROW UNSET ok nothing installed, no tail field, same scheduling")


def test_l3b_draft_rows(monkeypatch):
    """Row DRAFT (6): fix E's draft groups (R4)."""
    _pt()
    from vllm_torchtpu.core import producer_draft_cache as pdc

    h = Harness(monkeypatch, draft=True)
    h.sched.__dict__["_q38_draft_tier_cfg"] = (2,)
    h.sched.__dict__["_q38_draft_tier_tel"] = dict(lookups=0, deferred=0, windows=0, window_tokens=0, loads=0,
                                                   load_tokens=0)
    tail = h.tail
    tail.sync(h.sched)   # fix E installs its draft groups after __init__; draft_valid's caller (_save) syncs first
    req = h.request("x", P1)
    req._q38_producer_draft_hit, req.num_cached_tokens = 0, 0
    assert tail.draft_valid(req, 6400, 7296)
    req._q38_producer_draft_hit, req.num_cached_tokens = 3200, 6900
    assert not tail.draft_valid(req, 6400, 7296), "a draft hole inside [f, t - 1) must drop the draft rows"
    from vllm.v1.request import RequestStatus

    r1 = h.request("r1", P1)
    r1._q38_producer_draft_hit = 7400
    h.sched.on_new_request(r1)
    h.prefill(r1, 0)
    r1.status = RequestStatus.FINISHED_LENGTH_CAPPED
    h.sched.request_finished(r1)
    h.kvm.free(r1)
    record, keys = _record_keys(h, r1)
    assert record.draft_rows == 895, record
    assert h.manager.holds(keys[GID_D]), "the draft rows must be stored"
    r2 = h.request("r2", P1[:7296] + EXTRA)
    blocks, local, ext, _ = h.lookup(r2)
    assert (local, ext) == (6400, 896)
    rs = h.sched._req_status["r2"]
    assert tail.draft_end(h.sched, rs, 6400, 6400) == 7295, "R4: the draft window ends at t - 1"
    assert tail.draft_end(h.sched, rs, 6400, 3200) == 3200
    setattr(r2, pdc.TIER_ATTR, (6400, 7295))
    assert h.kvm.allocate_slots(r2, 0, local, blocks, num_external_computed_tokens=ext) is not None
    pdc.update_state_after_alloc_e(h.sched, r2, h.kvm.get_blocks("r2"), ext)
    (job,) = h.sched._current_batch_load_jobs.values()
    assert list(job.src_spec.keys) == [keys[g] for g in h.gids], job.src_spec.keys
    assert job.dst_spec.block_ids.tolist() == [h.ids(r2, g)[2] for g in h.gids]
    out(f"ROW DRAFT ok draft rows {record.draft_rows} stored; window 6400 -> 7295; E load keys {len(job.src_spec.keys)}")


def test_l3b_age_order(monkeypatch):
    """Row AGE (7)."""
    pt = _pt()
    h = Harness(monkeypatch)
    r1 = h.turn1()[0]
    record, keys = _record_keys(h, r1)
    subs = {s for k in keys.values() for s in h.manager._sub_hashes(k)}
    assert not subs & set(h.store.pinned_hashes()), "a stored record must hold no pin"
    r2 = h.request("r2", P1[:7296] + EXTRA)
    before = [c.name for c in h.store.calls]
    h.lookup(r2)
    new = [c.name for c in h.store.calls[len(before):]]
    assert not {"touch", "insert", "save"} & set(new), new
    h.store.evict(sorted(subs))
    r3 = h.request("r3", P1[:7296] + EXTRA)
    _, local, ext, _ = h.lookup(r3)
    assert (local, ext, h.tail.size, h.tail.counts["tail_evicted"]) == (6400, 0, 0, 1)
    # Index FIFO: the oldest parent leaves first.
    tail = pt.PromptTail(U, BS, h.sched.config.kv_group_configs, [0], (), h.tail.make_key, b"s", 3, cap=3)
    recs = [pt.TailRecord(bytes([i]) * 32, b"t", 128, bytes([i + 100]) * 32, 0) for i in range(5)]
    for r in recs:
        tail.register(r)
    assert list(tail.index) == [r.parent for r in recs[2:]] and tail.size == 3
    # A newer record demotes the record its request loaded; supersede maps f to the record.
    demoted, mapped = [], {}

    class Sup:
        def supersede_by(self, parent, rec):
            mapped[parent] = rec
            return 1

        def on_finished(self, block_hashes):   # SupersedeTracker.on_finished -> (boundaries recorded, keys demoted)
            return 0, 0

    h2 = Harness(monkeypatch)
    h2.sched.__dict__["_supersede"] = Sup()
    h2.manager.demote = lambda ks: demoted.extend(ks) or len(ks)
    r1b = h2.turn1()[0]
    rec1, keys1 = _record_keys(h2, r1b)
    assert mapped == {bytes(r1b.block_hashes[1]): rec1.rec_hash}
    p2 = P1[:7296] + EXTRA
    r2b = h2.request("r2", p2)
    blocks, local, ext, _ = h2.lookup(r2b)
    h2.load(r2b, blocks, local, ext)
    from vllm.v1.request import RequestStatus

    h2.prefill(r2b, 7296, from_pool=True)
    r2b.status = RequestStatus.FINISHED_LENGTH_CAPPED
    h2.sched.request_finished(r2b)
    assert set(keys1.values()) <= set(demoted), "the record a request loaded must be demoted at its finish"
    out(f"ROW AGE ok no pin, no refresh, evicted leaves the index, FIFO cap, superseded record demoted "
        f"({len(demoted)} keys)")


def test_l3b_supersede_checkpoint(monkeypatch):
    """Row AGE (7, supersede): the f checkpoint's victim store is skipped only while the record's state is held."""
    _pt()
    from vllm_torchtpu.offload.supersede import SupersedeTracker

    held = set()
    tracker = SupersedeTracker([0], 1, lambda h, g: h + g.to_bytes(4, "big"), lambda k: k in held, lambda ks: 0)
    tracker.pool = NS(get_cached_block=lambda h, g: object() if h == b"F" * 32 else None)
    assert tracker.supersede_by(b"F" * 32, b"R" * 32) == 0
    victim_key = b"F" * 32 + (0).to_bytes(4, "big")
    held.add(b"R" * 32 + (0).to_bytes(4, "big"))
    assert tracker.filter_victims([(victim_key, 7)], lambda k: 0) == ([], 1)
    held.clear()
    assert tracker.filter_victims([(victim_key, 7)], lambda k: 0) == ([(victim_key, 7)], 0)
    out("ROW AGE ok supersede: f checkpoint skipped while the record's state is resident, stored after")


def test_l3b_split_stop_rules(monkeypatch):
    """Row HIT (2, split): the stop sits at floor(N / u) * u, only when f < t < N and the lookahead fits."""
    pt = _pt()
    assert pt.split_stop(7400, 128, BS) == 7296 and pt.split_stop(7400, 640, BS) == 7040
    assert pt.split_stop(6400, 128, BS) == 0 and pt.split_stop(6401, 128, BS) == 0
    assert pt.split_stop(7296, 128, BS) == 0, "t == N has no record"
    assert pt.bounds(7400, 128, BS) == (6400, 7296)
    monkeypatch.setenv(pt.ENV, "100")
    with pytest.raises(ValueError):
        pt.unit()
    out("ROW HIT ok split stop rules")
