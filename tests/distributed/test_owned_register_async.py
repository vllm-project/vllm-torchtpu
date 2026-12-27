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
"""Request-owned split of a pipeline stage without packed staging, lowered
and registered on the register worker (pp_stage3_register_async): the same
registrations and bookkeeping as the inline path, without holding the step
thread."""

import threading
import types

import pytest

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
    TAG_MM3_DRAFT,
    TAG_MM3_KV,
    layer_tag,
    owner_draft_tag,
)

from .test_request_owned_connector import (  # noqa: F401 (fixture)
    PAGE,
    _Facade,
    _pp_producer_config,
    _registration_dump,
    _with_draft,
    mm3_env,
)

KV = layer_tag(TAG_MM3_KV, 58)
DRAFTS = [owner_draft_tag(layer_tag(TAG_MM3_DRAFT, 60), o) for o in range(8)]
CHUNK = 4 * PAGE


def _stage(
    mm3_env, facade, *, async_on, chunk=CHUNK, draft=True, tail_first=None, **more
):
    mm3_env.setenv("TPU_RAIDEN_POOL_TAGS_PER_LAYER", "1")
    extra = {} if tail_first is None else {"stage3_chunk_tail_first": tail_first}
    extra.update(more)
    worker = tc.TPURaidenConnectorWorker(_with_draft(_pp_producer_config(**extra)))
    worker._stage3_owned_draft = tc._RequestOwnedDraft(2, 4, 512)
    worker._stage3_row_geometry = {
        KV: (65536, 65536),
        **({t: (65536, 65536) for t in DRAFTS} if draft else {}),
    }
    worker._stage3_pull_chunk_tokens = chunk
    worker._stage3_owned_register_async = async_on
    mm3_env.setattr(worker, "_require_stage3_controller", lambda: (facade, "x:1"))
    mm3_env.setattr(worker, "_local_raiden_transfer_rank", lambda: 7)
    mm3_env.setattr(worker, "_raiden_transfer_parallelism", lambda: 8)
    worker._raiden_work_unit = "s7"
    return worker


def _send(num_tokens, ahead=False, uuid=11):
    pages = -(-num_tokens // PAGE)
    meta = tc.TPUConnectorMetadata()
    meta.reqs_to_send["src"] = types.SimpleNamespace(
        uuid=uuid, local_block_ids=list(range(40, 40 + pages)),
        num_tokens=num_tokens, expiration_time=1e20, registered_ahead=ahead,
    )  # fmt: skip
    return meta


def _state(worker):
    return {
        k: (v.uuid, v.local_block_ids, v.num_tokens, v.finish_pending)
        for k, v in worker._stage3_registered_sends.items()
    }


@pytest.mark.parametrize(
    "num_tokens,chunk,draft",
    [
        (2 * CHUNK + 3 * PAGE + 1, CHUNK, True),  # 3 chunks
        (3 * PAGE, CHUNK, True),  # fits one chunk: whole split
        (2 * CHUNK + 1, CHUNK, False),  # stage without draft pages
    ],
)
def test_async_matches_inline(mm3_env, num_tokens, chunk, draft):
    inline_facade, async_facade = _Facade(), _Facade()
    inline = _stage(mm3_env, inline_facade, async_on=False, chunk=chunk, draft=draft)
    worker = _stage(mm3_env, async_facade, async_on=True, chunk=chunk, draft=draft)
    inline._register_stage3_request_row_spans(_send(num_tokens))
    worker._register_stage3_request_row_spans(_send(num_tokens))
    assert "src" in worker._stage3_register_inflight
    worker._complete_stage3_async_registrations(wait_for=("src",))
    assert not worker._stage3_register_inflight
    assert [_registration_dump(c) for c in async_facade.calls] == [
        _registration_dump(c) for c in inline_facade.calls
    ]
    assert _state(worker) == _state(inline)
    assert worker._stage3_send_outcomes == inline._stage3_send_outcomes
    a, b = worker._stage3_chunked_sends["src"], inline._stage3_chunked_sends["src"]
    assert a.chunk_ids == b.chunk_ids
    assert worker._stage3_chunk_parent == inline._stage3_chunk_parent
    ttl = lambda w: [  # noqa: E731
        w._stage3_registered_sends[k].expiration_time == float("inf")
        for k in a.chunk_ids
    ]
    assert ttl(worker) == ttl(inline)
    # A replay registers nothing new.
    worker._register_stage3_request_row_spans(_send(num_tokens))
    worker._complete_stage3_async_registrations(wait_for=("src",))
    assert len(async_facade.calls) == len(inline_facade.calls)


class _BlockingFacade(_Facade):
    def __init__(self):
        super().__init__()
        self.gate = threading.Event()

    def register_request_blocks(self, **kwargs):
        assert self.gate.wait(10)
        super().register_request_blocks(**kwargs)


def test_step_thread_not_held_and_finish_ahead_arms(mm3_env):
    facade = _BlockingFacade()
    worker = _stage(mm3_env, facade, async_on=True)
    worker._register_stage3_request_row_spans(_send(2 * CHUNK + 1, ahead=True))
    # Returned with the worker still blocked in its first registration.
    assert facade.calls == [] and "src" in worker._stage3_register_inflight
    assert worker._stage3_registered_sends == {}
    # The scheduler finishes the request while it registers.
    worker._stage3_chunked_sends["src"].finished = True
    facade.gate.set()
    worker._complete_stage3_async_registrations(wait_for=("src",))
    record = worker._stage3_chunked_sends["src"]
    assert len(facade.calls) == len(record.chunk_ids) == 6
    sends = worker._stage3_registered_sends
    assert not any(sends[k].finish_pending for k in record.chunk_ids)
    # Chained TTL: only the lowest part runs.
    assert sends[record.chunk_ids[0]].expiration_time < float("inf")
    assert all(sends[k].expiration_time == float("inf") for k in record.chunk_ids[1:])


def test_ahead_unfinished_parts_wait_for_the_finish(mm3_env):
    facade = _Facade()
    worker = _stage(mm3_env, facade, async_on=True)
    worker._register_stage3_request_row_spans(_send(2 * CHUNK + 1, ahead=True))
    worker._complete_stage3_async_registrations(wait_for=("src",))
    record = worker._stage3_chunked_sends["src"]
    sends = worker._stage3_registered_sends
    assert all(sends[k].finish_pending for k in record.chunk_ids)
    assert all(sends[k].expiration_time == float("inf") for k in record.chunk_ids)


def test_cancelled_part_tombstones_and_folds(mm3_env):
    class _Cancel(_Facade):
        def register_request_blocks(self, **kwargs):
            super().register_request_blocks(**kwargs)
            if kwargs["req_id"].startswith("src.c0."):
                raise RuntimeError(tc._STAGE3_REGISTRATION_CANCELLED_ERROR)

    facade = _Cancel()
    worker = _stage(mm3_env, facade, async_on=True)
    worker._register_stage3_request_row_spans(_send(CHUNK + 1))
    worker._complete_stage3_async_registrations(wait_for=("src",))
    record = worker._stage3_chunked_sends["src"]
    c0 = record.chunk_ids[:2]
    assert all(k in worker._stage3_terminal_sends for k in c0)
    assert all(k not in worker._stage3_registered_sends for k in c0)
    assert all(k in worker._stage3_registered_sends for k in record.chunk_ids[2:])
    assert worker._done_sending == set()


def test_gate(mm3_env):
    cfg = _with_draft(_pp_producer_config())
    mm3_env.setattr(
        "vllm_torchtpu.platforms.pp_validation.pp_stage3_register_async",
        lambda _cfg: True,
    )
    assert tc._stage3_owned_register_async(cfg)
    cfg.speculative_config = None
    assert not tc._stage3_owned_register_async(cfg)


@pytest.mark.parametrize("async_on", [False, True])
def test_tail_first_registers_last_chunk_first(mm3_env, async_on):
    """stage3_chunk_tail_first: chunks register last first (target then
    draft part within a chunk), the record follows that order, and the
    chained TTL runs on the last chunk first (the decode pulls it first)."""
    num_tokens = 2 * CHUNK + 3 * PAGE + 1  # 3 chunks
    base_facade, facade = _Facade(), _Facade()
    base = _stage(mm3_env, base_facade, async_on=False, tail_first=False)
    worker = _stage(mm3_env, facade, async_on=async_on, tail_first=True)
    base._register_stage3_request_row_spans(_send(num_tokens))
    worker._register_stage3_request_row_spans(_send(num_tokens))
    if async_on:
        worker._complete_stage3_async_registrations(wait_for=("src",))
    ids = [c["req_id"] for c in base_facade.calls]
    pairs = [ids[i : i + 2] for i in range(0, len(ids), 2)]
    expected = [x for pair in reversed(pairs) for x in pair]
    assert [c["req_id"] for c in facade.calls] == expected
    by_id = {c["req_id"]: _registration_dump(c) for c in base_facade.calls}
    assert [_registration_dump(c) for c in facade.calls] == [by_id[i] for i in expected]
    record = worker._stage3_chunked_sends["src"]
    assert record.chunk_ids == tuple(expected)
    sends = worker._stage3_registered_sends
    assert sends[expected[0]].expiration_time < float("inf")
    assert all(sends[k].expiration_time == float("inf") for k in expected[1:])
    # Terminals in the decode's order arm the next part in that order.
    worker._stage3_fold_chunk_terminals({expected[0]})
    assert sends[expected[1]].expiration_time < float("inf")


def test_tail_first_default_off(mm3_env):
    assert not tc._stage3_chunk_tail_first(_with_draft(_pp_producer_config()))
    assert tc._stage3_chunk_tail_first(
        _with_draft(_pp_producer_config(stage3_chunk_tail_first=True))
    )



def _named_send(name, num_tokens, uuid):
    meta = _send(num_tokens, uuid=uuid)
    meta.reqs_to_send[name] = meta.reqs_to_send.pop("src")
    return meta


@pytest.mark.parametrize("async_on", [False, True])
def test_whole_chunks_lower_once(mm3_env, async_on, monkeypatch):
    """A whole pull chunk lowers once per (tokens, tags); later chunks and
    requests reuse it over their own block ids, registering exactly what
    lowering each chunk afresh does."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import byte_spans

    num_tokens = 3 * CHUNK + 2 * PAGE + 5  # 3 whole chunks + a tail
    ref_facade, facade = _Facade(), _Facade()
    ref = _stage(mm3_env, ref_facade, async_on=False)
    ref.__dict__["_stage3_owned_lower_cache"] = _NoCache()
    ref._register_stage3_request_row_spans(_named_send("a", num_tokens, 11))
    ref._register_stage3_request_row_spans(_named_send("b", num_tokens, 50))
    worker = _stage(mm3_env, facade, async_on=async_on)
    orig = byte_spans.lower_request_owned_head_major_draft_spans
    calls = []

    def counting(**kw):
        calls.append(kw["num_tokens"])
        return orig(**kw)

    monkeypatch.setattr(
        byte_spans, "lower_request_owned_head_major_draft_spans", counting
    )
    for name, uuid in (("a", 11), ("b", 50)):
        worker._register_stage3_request_row_spans(_named_send(name, num_tokens, uuid))
    if async_on:
        worker._complete_stage3_async_registrations(wait_for=("a", "b"))
    # 8 draft tags, once each for the whole chunk; each tail's draft spans
    # are the whole chunk's first pages.
    # (The inline path keys its whole chunks on every tag, the slices on the
    # draft tags: one more whole-chunk lowering per worker.)
    assert set(calls) == {CHUNK}
    assert len(calls) == (1 if async_on else 2) * len(DRAFTS)
    assert [_registration_dump(c) for c in facade.calls] == [
        _registration_dump(c) for c in ref_facade.calls
    ]


def test_cached_chunk_checks_block_count(mm3_env):
    worker = _stage(mm3_env, _Facade(), async_on=False)
    worker._register_stage3_request_row_spans(_named_send("a", 2 * CHUNK, 11))
    for key, (n, regs) in list(worker._stage3_owned_lower_cache.items()):
        worker._stage3_owned_lower_cache[key] = (n + 1, regs)
    with pytest.raises(ValueError, match="block ids"):
        worker._register_stage3_request_row_spans(_named_send("b", 2 * CHUNK, 50))


@pytest.mark.parametrize("async_on", [False, True])
@pytest.mark.parametrize(
    "sizes", [(1, 3 * PAGE + 1, CHUNK - 1), (CHUNK + 1, 2 * CHUNK - PAGE)]
)
def test_short_chunks_slice_the_whole_chunk(mm3_env, async_on, sizes):
    """Short chunks (a request's tail, or a whole request under a chunk)
    register exactly what lowering them afresh does."""
    ref_facade, facade = _Facade(), _Facade()
    ref = _stage(mm3_env, ref_facade, async_on=False)
    ref.__dict__["_stage3_owned_lower_cache"] = _NoCache()
    worker = _stage(mm3_env, facade, async_on=async_on)
    names = [f"r{i}" for i in range(len(sizes))]
    for i, (name, n) in enumerate(zip(names, sizes)):
        ref._register_stage3_request_row_spans(_named_send(name, n, 11 + 100 * i))
        worker._register_stage3_request_row_spans(_named_send(name, n, 11 + 100 * i))
    if async_on:
        worker._complete_stage3_async_registrations(wait_for=tuple(names))
    assert [_registration_dump(c) for c in facade.calls] == [
        _registration_dump(c) for c in ref_facade.calls
    ]


class _NoCache(dict):
    def __setitem__(self, key, value):
        pass


@pytest.mark.parametrize("ahead", [False, True])
def test_free_after_pack_never_frees_an_owned_split_early(mm3_env, ahead):
    """pp_stage3_free_after_pack: an owned split's parts register the source
    blocks (nothing is packed), so neither the registration completion nor
    the finish reports it; it reports once, after every part's terminal,
    including a part the consumer cancelled at its registration."""

    class _Cancel(_Facade):
        def register_request_blocks(self, **kwargs):
            super().register_request_blocks(**kwargs)
            if kwargs["req_id"].startswith("src.c0."):
                raise RuntimeError(tc._STAGE3_REGISTRATION_CANCELLED_ERROR)

    facade = _Cancel()
    worker = _stage(mm3_env, facade, async_on=True)
    worker._stage3_free_after_pack = True
    checked = []
    check = worker._stage3_free_after_pack_check
    mm3_env.setattr(
        worker,
        "_stage3_free_after_pack_check",
        lambda req_id: (checked.append(req_id), check(req_id))[1],
    )
    worker._register_stage3_request_row_spans(_send(2 * CHUNK + 1, ahead=ahead))
    if ahead:
        worker._stage3_chunked_sends["src"].finished = True
    worker._complete_stage3_async_registrations(wait_for=("src",))
    # The hook ran at the registration completion, and reported nothing.
    assert "src" in checked
    record = worker._stage3_chunked_sends["src"]
    assert not record.packed and not record.freed_after_pack
    assert worker._done_sending == set()
    live = [k for k in record.chunk_ids if k in worker._stage3_registered_sends]
    assert len(live) == 4
    for k in live[:-1]:
        worker._done_sending.update(worker._stage3_fold_chunk_terminals({k}))
        assert worker._done_sending == set()
    worker._done_sending.update(worker._stage3_fold_chunk_terminals({live[-1]}))
    assert worker._done_sending == {"src"}
    assert "src" not in worker._stage3_chunked_sends


@pytest.mark.parametrize("async_on", [False, True])
def test_single_draft_tag_registers_owner_zero_only(mm3_env, async_on):
    """stage3_draft_single_tag: the draft part carries owner 0's slab tag
    only, with the spans the default registers under that tag (rotation by
    owner 0 is the identity); the target part is unchanged."""
    num_tokens = 2 * CHUNK + 3 * PAGE + 1
    base_facade, facade = _Facade(), _Facade()
    base = _stage(mm3_env, base_facade, async_on=False)
    worker = _stage(
        mm3_env, facade, async_on=async_on, stage3_draft_single_tag=True
    )
    base._register_stage3_request_row_spans(_send(num_tokens))
    worker._register_stage3_request_row_spans(_send(num_tokens))
    if async_on:
        worker._complete_stage3_async_registrations(wait_for=("src",))
    assert [c["req_id"] for c in facade.calls] == [
        c["req_id"] for c in base_facade.calls
    ]
    for got, want in zip(facade.calls, base_facade.calls):
        g, w = _registration_dump(got), _registration_dump(want)
        w["pool_spans"] = [
            p for p in w["pool_spans"] if p["tag"] not in DRAFTS[1:]
        ]
        assert g == w
    tags = {r.tag for c in facade.calls for r in c["pool_spans"]}
    assert DRAFTS[0] in tags and not tags & set(DRAFTS[1:])


def test_single_draft_tag_default_off(mm3_env):
    assert not tc._stage3_draft_single_tag(_with_draft(_pp_producer_config()))
    assert tc._stage3_draft_single_tag(
        _with_draft(_pp_producer_config(stage3_draft_single_tag=True))
    )
