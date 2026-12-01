# SPDX-License-Identifier: Apache-2.0
"""TPU_COMPACT_SCHED_OUTPUT: a request the previous step did not schedule
sends only its output-token tail in CachedRequestData.all_token_ids. Off,
nothing is patched; on, the worker's read of that field
(`all_token_ids[req_id][-num_output_tokens:]`, GPUModelRunner._update_states)
returns the same tokens after the scheduler-output pickle round trip.
"""

import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_torchtpu import envs
from vllm_torchtpu.core import compact_sched_output as cso


@pytest.fixture
def restore_scheduler(monkeypatch):
    saved = Scheduler.__dict__["_make_cached_request_data"]
    monkeypatch.setattr(cso, "_logged", False)
    yield
    Scheduler._make_cached_request_data = saved
    if "_tpu_compact_sched_output" in Scheduler.__dict__:
        delattr(Scheduler, "_tpu_compact_sched_output")


class _Blocks:
    def __init__(self, ids):
        self._ids = ids

    def get_block_ids(self, allow_none=False):
        return self._ids


def _req(req_id, n_prompt, n_out, placeholders=0, seed=0):
    rng = np.random.default_rng(seed)
    toks = rng.integers(0, 200_064, size=n_prompt + n_out).tolist()
    return SimpleNamespace(
        request_id=req_id,
        all_token_ids=toks,
        num_computed_tokens=n_prompt - 8192 if n_out == 0 else n_prompt + n_out - 1,
        num_output_tokens=n_out,
        num_output_placeholders=placeholders,
    )


def _sched(prev, v2=False):
    return SimpleNamespace(
        use_pp=False,
        use_v2_model_runner=v2,
        scheduler_config=SimpleNamespace(async_scheduling=True),
        prev_step_scheduled_req_ids=set(prev),
    )


def _call(sched, running, resumed):
    reqs = running + resumed
    return Scheduler._make_cached_request_data(
        sched,
        running,
        resumed,
        {r.request_id: 8 for r in reqs},
        {},
        {r.request_id: _Blocks(([len(r.all_token_ids)],)) for r in reqs},
    )


def _worker_view(data):
    """What GPUModelRunner._update_states reads from all_token_ids."""
    view = {}
    for i, req_id in enumerate(data.req_ids):
        n = data.num_output_tokens[i]
        if req_id in data.all_token_ids and n > 0:
            view[req_id] = data.all_token_ids[req_id][-n:]
    return view


def _batch():
    running = [
        _req("prefill", 184_000, 0, seed=1),  # spaced prefill chunk
        _req("dec-scheduled", 90_000, 300, seed=2),
        _req("dec-skipped", 50_000, 700, placeholders=7, seed=3),
        _req("tiny", 2, 20, placeholders=4, seed=4),  # 24 > 22 tokens
    ]
    resumed = [_req("resumed", 30_000, 41, seed=5)]
    return running, resumed


def test_off_patches_nothing(monkeypatch, restore_scheduler):
    monkeypatch.setattr(envs, "TPU_COMPACT_SCHED_OUTPUT", False, raising=False)
    before = Scheduler.__dict__["_make_cached_request_data"]
    cso.install_compact_sched_output()
    assert Scheduler.__dict__["_make_cached_request_data"] is before
    running, resumed = _batch()
    data = _call(_sched({"dec-scheduled"}), running, resumed)
    assert len(data.all_token_ids["prefill"]) == 184_000


def test_on_worker_sees_same_tokens(monkeypatch, restore_scheduler):
    running, resumed = _batch()
    prev = {"dec-scheduled"}
    ref = _call(_sched(prev), running, resumed)
    ref_view = _worker_view(pickle.loads(pickle.dumps(ref, protocol=5)))

    monkeypatch.setattr(envs, "TPU_COMPACT_SCHED_OUTPUT", True, raising=False)
    cso.install_compact_sched_output()
    cso.install_compact_sched_output()  # idempotent
    sched = _sched(prev)
    data = _call(sched, running, resumed)
    # The scheduler's bookkeeping set is restored exactly.
    assert sched.prev_step_scheduled_req_ids == prev
    # Everything but all_token_ids is identical.
    for field in (
        "req_ids",
        "resumed_req_ids",
        "new_token_ids",
        "new_block_ids",
        "num_computed_tokens",
        "num_output_tokens",
    ):
        assert getattr(data, field) == getattr(ref, field), field
    assert list(data.all_token_ids) == list(ref.all_token_ids)
    assert data.all_token_ids["prefill"] == []
    assert len(data.all_token_ids["dec-skipped"]) == 707
    # n > len: the whole list, as all_token_ids[-n:] gives.
    assert data.all_token_ids["tiny"] == ref.all_token_ids["tiny"]
    got = pickle.loads(pickle.dumps(data, protocol=5))
    assert _worker_view(got) == ref_view
    assert ref_view["dec-skipped"] == running[2].all_token_ids[-707:]
    assert len(pickle.dumps(data, protocol=5)) * 20 < len(pickle.dumps(ref, protocol=5))
    # The scheduler's own requests keep their full token lists.
    assert len(running[0].all_token_ids) == 184_000


def test_on_no_missing_and_v2_unchanged(monkeypatch, restore_scheduler):
    monkeypatch.setattr(envs, "TPU_COMPACT_SCHED_OUTPUT", True, raising=False)
    cso.install_compact_sched_output()
    running, _ = _batch()
    ids = {r.request_id for r in running}
    data = _call(_sched(ids), running, [])
    assert data.all_token_ids == {}
    # Model runner v2 never fills all_token_ids; the wrapper passes through.
    data = _call(_sched(set(), v2=True), running, [])
    assert data.all_token_ids == {}


def test_output_tail():
    toks = list(range(10))
    assert cso.output_tail(toks, 0) == []
    assert cso.output_tail(toks, 3) == [7, 8, 9]
    assert cso.output_tail(toks, 30) == toks
    for n in range(1, 15):
        assert cso.output_tail(toks, n)[-n:] == toks[-n:]
