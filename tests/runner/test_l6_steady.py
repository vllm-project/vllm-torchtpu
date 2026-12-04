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
"""q38 L6-STEADY remainder (RBPAR port, runner/l6_steady.py): reorder +
chunk-count reuse and the no-op upstream reorder skip."""

from __future__ import annotations

import inspect
import random
from types import SimpleNamespace

import numpy as np
import pytest

from vllm_torchtpu.runner import l6_steady
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.vllm_v1.utils import (
    reorder_batch_to_split_decodes_and_prefills,
)


class _Batch:
    def __init__(self, req_ids, computed, prompt):
        self.req_ids = list(req_ids)
        self.num_computed_tokens_cpu = np.array(computed, dtype=np.int64)
        self.num_prompt_tokens = np.array(prompt, dtype=np.int64)
        self.swaps = 0

    @property
    def num_reqs(self):
        return len(self.req_ids)

    def swap_states(self, i, j):
        self.swaps += 1
        r = self.req_ids
        r[i], r[j] = r[j], r[i]
        for a in (self.num_computed_tokens_cpu, self.num_prompt_tokens):
            a[i], a[j] = a[j], a[i]


class _Runner:
    """The fields the two runner methods and l6_steady read; the real
    TPUModelRunner methods are bound onto it."""

    def __init__(self, batch, most_model_len=None, most=None, maxr=8):
        self.input_batch = batch
        self.most_model_len = most_model_len
        self.num_reqs_most_model_len = most
        self.num_reqs_max_model_len = maxr
        self.pcp_manager = None
        self.reorder_batch_threshold = 4
        self.full_calls = 0

    def _reorder_batch_for_rpa(self, so):
        self.full_calls += 1
        return TPUModelRunner._reorder_batch_for_rpa(self, so)

    def _count_input_chunks(self, so):
        return TPUModelRunner._count_input_chunks(self, so)


def _so(sched, spec=(), new=(), finished=(), resumed=(), preempted=None):
    return SimpleNamespace(
        num_scheduled_tokens=dict(sched),
        total_num_scheduled_tokens=sum(sched.values()),
        scheduled_spec_decode_tokens={r: [0, 0, 0] for r in spec},
        scheduled_new_reqs=list(new),
        finished_req_ids=set(finished),
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set(resumed)),
        preempted_req_ids=preempted,
    )


@pytest.fixture
def steady(monkeypatch):
    monkeypatch.setattr(l6_steady, "ENABLED", True)
    monkeypatch.setattr(l6_steady, "CHECK_EVERY", 0)
    l6_steady._reset_for_tests()
    yield
    l6_steady._reset_for_tests()


def _decode_runner(n=6):
    ids = [f"r{i}" for i in range(n)]
    batch = _Batch(ids, [100 + i for i in range(n)], [50] * n)
    runner = _Runner(batch)
    # a verify batch: every request has 3 drafts (4 scheduled tokens)
    return runner, {r: 4 for r in ids}, ids


def test_unchanged_verify_batch_reuses_the_result(steady):
    runner, sched, ids = _decode_runner()
    full = l6_steady.reorder_and_count(runner, _so(sched, spec=ids))
    assert runner.full_calls == 1
    again = l6_steady.reorder_and_count(runner, _so(sched, spec=ids))
    assert again == full
    assert runner.full_calls == 1, "the second step must not redo the reorder"
    assert l6_steady._COUNTS["ro_full"] == 1 and l6_steady._COUNTS["ro_fast"] == 1


@pytest.mark.parametrize(
    "change",
    ["new", "finished", "resumed", "preempted", "sched", "spec", "order", "pcp",
     "cfg", "batch_obj"],
)
def test_any_change_runs_the_full_path(steady, change):
    runner, sched, ids = _decode_runner()
    l6_steady.reorder_and_count(runner, _so(sched, spec=ids))
    kw = {}
    s, spec = dict(sched), list(ids)
    if change == "new":
        kw["new"] = [object()]
    elif change == "finished":
        kw["finished"] = ["gone"]
    elif change == "resumed":
        kw["resumed"] = ["r1"]
    elif change == "preempted":
        kw["preempted"] = {"r2"}
    elif change == "sched":
        s["r0"] = 3
    elif change == "spec":
        spec = ids[1:]
        s["r0"] = 1
    elif change == "order":
        runner.input_batch.swap_states(0, 1)
    elif change == "pcp":
        runner.pcp_manager = object()
    elif change == "cfg":
        runner.num_reqs_max_model_len = 4
    elif change == "batch_obj":
        b = runner.input_batch
        runner.input_batch = _Batch(b.req_ids, b.num_computed_tokens_cpu, b.num_prompt_tokens)
    if change == "pcp":
        runner._count_input_chunks = lambda so: (1, len(ids))
    l6_steady.reorder_and_count(runner, _so(s, spec=spec, **kw))
    assert runner.full_calls == 2, change
    assert l6_steady._COUNTS["ro_fast"] == 0


def test_mixed_batch_is_never_cached(steady):
    ids = ["p", "d1", "d2"]
    batch = _Batch(ids, [0, 100, 100], [64, 50, 50])
    runner = _Runner(batch)
    sched = {"p": 64, "d1": 4, "d2": 4}
    l6_steady.reorder_and_count(runner, _so(sched, spec=["d1", "d2"]))
    l6_steady.reorder_and_count(runner, _so(sched, spec=["d1", "d2"]))
    assert runner.full_calls == 2
    assert "_l6_steady_ro" not in runner.__dict__


def test_cached_result_equals_the_full_path_on_random_steady_batches(steady):
    """The claim the reuse rests on: on a batch the last full reorder left, a
    second full reorder swaps nothing and returns the same counts."""
    rng = random.Random(1234)
    for trial in range(200):
        n = rng.randint(1, 24)
        ids = [f"q{trial}_{i}" for i in range(n)]
        sched = {r: rng.choice([1, 2, 3, 4]) for r in ids}
        spec = [r for r in ids if sched[r] > 1]
        batch = _Batch(ids, [rng.randint(60, 900) for _ in ids], [50] * n)
        rng.shuffle(batch.req_ids)
        runner = _Runner(batch, most_model_len=rng.choice([None, 2, 3]),
                         most=rng.choice([None, 16, 32]), maxr=rng.choice([4, 8, 16]))
        if runner.most_model_len is not None and runner.num_reqs_most_model_len is None:
            runner.num_reqs_most_model_len = 16
        so = _so(sched, spec=spec)
        first = (
            *TPUModelRunner._reorder_batch_for_rpa(runner, so),
            *TPUModelRunner._count_input_chunks(runner, so),
        )
        swaps = batch.swaps
        second = (
            *TPUModelRunner._reorder_batch_for_rpa(runner, so),
            *TPUModelRunner._count_input_chunks(runner, so),
        )
        assert second == first and batch.swaps == swaps, trial


def test_check_mode_compares_and_disables_on_mismatch(steady, monkeypatch):
    monkeypatch.setattr(l6_steady, "CHECK_EVERY", 1)
    runner, sched, ids = _decode_runner()
    l6_steady.reorder_and_count(runner, _so(sched, spec=ids))
    l6_steady.reorder_and_count(runner, _so(sched, spec=ids))  # check, agrees
    assert runner.full_calls == 2 and l6_steady._COUNTS["check"] == 1
    assert l6_steady.on(runner)
    runner._count_input_chunks = lambda so: (99, 99)  # the full path now differs
    l6_steady.reorder_and_count(runner, _so(sched, spec=ids))
    assert l6_steady._COUNTS["mismatch"] == 1
    assert not l6_steady.on(runner)


def _upstream(computed, prompt, sched, threshold=4):
    ids = [f"u{i}" for i in range(len(computed))]
    runner = _Runner(_Batch(ids, computed, prompt))
    runner.reorder_batch_threshold = threshold
    return runner, _so(dict(zip(ids, sched)))


@pytest.mark.parametrize(
    "computed, prompt, sched, threshold, noop",
    [
        ([100, 120], [50, 50], [4, 1], 4, True),
        ([100, 120], [50, 50], [5, 1], 4, False),  # above the threshold
        ([0, 120], [50, 50], [4, 1], 4, False),  # no context yet
        ([40, 120], [50, 50], [4, 1], 4, False),  # still prefilling
        ([100, 120], [50, 50], [4, 1], None, False),  # no reorder configured
    ],
)
def test_upstream_noop_predicate(computed, prompt, sched, threshold, noop):
    runner, so = _upstream(computed, prompt, sched, threshold)
    assert l6_steady.upstream_reorder_noop(runner, so) is noop
    if noop:
        # Whatever the predicate calls a no-op, vLLM's reorder must not swap.
        before = list(runner.input_batch.req_ids)
        assert not reorder_batch_to_split_decodes_and_prefills(
            runner.input_batch, so, decode_threshold=threshold
        )
        assert runner.input_batch.req_ids == before


def test_upstream_skip_runs_nothing_when_noop_and_full_otherwise(steady):
    runner, so = _upstream([100, 120], [50, 50], [4, 1])
    calls = []
    assert l6_steady.upstream_skip(runner, so, lambda: calls.append(1))
    assert calls == [] and l6_steady._COUNTS["up_skip"] == 1
    runner, so = _upstream([0, 120], [50, 50], [4, 1])
    assert not l6_steady.upstream_skip(runner, so, lambda: calls.append(1))
    assert calls == [] and l6_steady._COUNTS["up_run"] == 1


def test_upstream_check_disables_on_a_swap(steady, monkeypatch):
    monkeypatch.setattr(l6_steady, "CHECK_EVERY", 1)
    runner, so = _upstream([100, 120], [50, 50], [4, 1])
    assert l6_steady.upstream_skip(runner, so, lambda: runner.input_batch.swap_states(0, 1))
    assert l6_steady._COUNTS["mismatch"] == 1 and not l6_steady.on(runner)


def test_both_runners_carry_the_hooks():
    from vllm_torchtpu.models.qwen4_exp.experimental.runner.runner import (
        Qwen38Runner,
    )

    for cls in (TPUModelRunner, Qwen38Runner):
        src = inspect.getsource(cls.execute_model)
        assert "_l6_steady.reorder_and_count(self, scheduler_output)" in src, cls
    assert "_l6_steady.upstream_skip(" in inspect.getsource(
        TPUModelRunner._may_reorder_batch
    )


def test_key_is_off_by_default_and_compile_ignored(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation.tpu_compiler import _TPU_COMPILE_ENV_IGNORED

    monkeypatch.delenv("VLLM_TPU_L6_STEADY_STEP", raising=False)
    assert envs.VLLM_TPU_L6_STEADY_STEP is False
    assert envs.VLLM_TPU_L6_STEADY_STEP_CHECK == 0
    assert "VLLM_TPU_L6_STEADY_STEP" in _TPU_COMPILE_ENV_IGNORED
    assert "VLLM_TPU_L6_STEADY_STEP_CHECK" in _TPU_COMPILE_ENV_IGNORED
