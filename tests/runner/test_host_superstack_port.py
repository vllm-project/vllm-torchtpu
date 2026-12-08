# Copyright 2025 Google LLC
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
"""Host-side levers behind default-off flags: TPU_HOST_ASYNC_PARSE_ONCE (one
parse of the sampled ids per step), TPU_HOST_PIECEWISE_SHAPE_CACHE (cached
piecewise dispatch, never to a deferred placeholder) and
TPU_HOST_DFLASH_CACHES (drafter bucket cache + bisect)."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from vllm.v1.outputs import ModelRunnerOutput

import vllm_torchtpu
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncTPUCopyState,
    AsyncTPUModelRunnerOutput,
)

X = INVALID_TOKEN_ID


def _state(rows) -> AsyncTPUCopyState:
    return AsyncTPUCopyState(
        chunks_cpu=[torch.tensor(rows, dtype=torch.int32)],
        chunk_real_lens=[len(rows)],
        copy_ready_event=None,
        completed=True,
    )


def _output(rows, discard, monkeypatch, parse_once: bool):
    monkeypatch.setenv("TPU_HOST_ASYNC_PARSE_ONCE", "1" if parse_once else "0")
    out = AsyncTPUModelRunnerOutput(
        model_runner_output=ModelRunnerOutput(
            req_ids=[str(i) for i in range(len(rows))],
            req_id_to_index={str(i): i for i in range(len(rows))},
            sampled_token_ids=[],
            logprobs=None,
        ),
        copy_state=_state(rows),
        discard_sampled_tokens_req_indices=discard,
    )
    return out.get_output().sampled_token_ids


_CASES = [
    ([[5], [6], [7]], [1]),  # one-wide (non-spec)
    ([[11, 12, X], [21, X, X], [31, 32, 33]], [1]),  # verify rows
    ([[1, X, 3, X]], []),  # INVALID in the middle is dropped in order
    ([[X, X], [X, X]], [0]),  # nothing accepted
]


@pytest.mark.parametrize(("rows", "discard"), _CASES)
def test_parse_once_matches_torch_path(rows, discard, monkeypatch):
    assert _output(rows, discard, monkeypatch, True) == _output(
        rows, discard, monkeypatch, False
    )


def test_parse_once_one_tolist_shared_and_fresh_lists():
    state = _state([[11, 12, X], [21, X, X]])
    calls = []
    real = torch.Tensor.tolist

    def counting(self):
        calls.append(tuple(self.shape))
        return real(self)

    with mock.patch.object(torch.Tensor, "tolist", counting):
        rows, lens = state.parse_valid_token_ids()
        rows[0].clear()  # a caller clearing a discarded row
        again, _ = state.parse_valid_token_ids(limit=1)
    assert calls == [(2, 3)]
    assert lens == [2, 1]
    assert again == [[11, 12]]


def test_parse_once_handles_1d_and_empty():
    assert _state([4, 5]).parse_valid_token_ids() == ([[4], [5]], [1, 1])
    empty = AsyncTPUCopyState(
        chunks_cpu=[torch.empty((0, 3), dtype=torch.int32)],
        chunk_real_lens=[0],
        copy_ready_event=None,
        completed=True,
    )
    assert empty.parse_valid_token_ids() == ([], [])


# ---- TPU_HOST_PIECEWISE_SHAPE_CACHE


class _Entry:
    def __init__(self, name, deferred=None):
        self.compiled = True
        self.compile_range = name
        self.runnable = lambda *a, name=name: name
        if deferred:
            self._tpu_deferred = deferred


class _Backend:
    def __init__(self, entries, sym=True):
        self.range_entries = entries
        self.sym_shape_indices = [0] if sym else []
        self.compile_sizes = list(entries)
        self.compile_ranges = list(entries)
        self.lookups = 0

    def _find_range_for_shape(self, n):
        self.lookups += 1
        return next((e for k, e in self.range_entries.items() if n <= k), None)


def test_shape_cache_hits_skip_the_range_scan():
    call = vllm_torchtpu._piecewise_cached_call(torch)
    backend = _Backend({16: _Entry("b16"), 64: _Entry("b64")})
    assert [call(backend, n) for n in (8, 8, 40, 8, 40)] == [
        "b16",
        "b16",
        "b64",
        "b16",
        "b64",
    ]
    assert backend.lookups == 2


def test_shape_cache_first_tensor_dispatch():
    call = vllm_torchtpu._piecewise_cached_call(torch)
    backend = _Backend({16: _Entry("b16"), 64: _Entry("b64")}, sym=False)
    assert call(backend, "x", torch.zeros(10, 2)) == "b16"
    assert call(backend, "x", torch.zeros(50, 2)) == "b64"
    assert backend._tpu_first_tensor_arg_idx == 1


def test_shape_cache_never_keeps_a_deferred_or_reset_entry():
    call = vllm_torchtpu._piecewise_cached_call(torch)
    entry = _Entry("placeholder", deferred="compile")
    backend = _Backend({16: entry})
    call(backend, 8)
    call(backend, 8)
    assert backend.lookups == 2  # deferred: looked up every call, never cached
    # compile_deferred: the deferral ends and the entry gets its real program.
    del entry._tpu_deferred
    entry.runnable = lambda *a: "real"
    assert call(backend, 8) == "real"
    # A cached entry whose program was reset is not served from the cache.
    entry.runnable = None
    entry.compiled = False
    with pytest.raises(AssertionError, match="compiled or loaded up front"):
        call(backend, 8)


def test_clear_dispatch_cache():
    call = vllm_torchtpu._piecewise_cached_call(torch)
    backend = _Backend({16: _Entry("b16")})
    call(backend, 8)
    assert backend._tpu_shape_cache
    vllm_torchtpu._clear_piecewise_dispatch_cache(backend)
    assert "_tpu_shape_cache" not in backend.__dict__
    call(backend, 8)
    assert backend.lookups == 2


def _placeholder(size=4):
    gm = torch.fx.symbolic_trace(lambda x: x * 2)
    out = next(n for n in gm.graph.nodes if n.op == "output").args[0]
    out.meta["val"] = torch.empty(size, 3)
    return shape_variants._placeholder_runnable(gm, [])(size)


@pytest.mark.parametrize("flag", ["0", "1"])
def test_placeholder_outside_a_trace(flag, monkeypatch):
    """A stale placeholder reached after deferred compilation returns zeros
    today; with TPU_HOST_PIECEWISE_SHAPE_CACHE it raises instead."""
    monkeypatch.setenv("TPU_HOST_PIECEWISE_SHAPE_CACHE", flag)
    run = _placeholder()
    assert not shape_variants.deferring()
    if flag == "1":
        with pytest.raises(shape_variants.ShapeSpecializationError, match="stale"):
            run(torch.ones(4, 3))
    else:
        assert run(torch.ones(4, 3)).abs().sum() == 0


def test_placeholder_inside_a_trace_still_runs(monkeypatch):
    monkeypatch.setenv("TPU_HOST_PIECEWISE_SHAPE_CACHE", "1")
    run = _placeholder()
    with mock.patch.object(shape_variants, "deferring", return_value=True):
        assert run(torch.ones(4, 3)).shape == (4, 3)


# ---- TPU_HOST_DFLASH_CACHES


def _proposer(paddings, max_reqs):
    from vllm_torchtpu.spec_decode.dflash import DFlashProposer

    p = DFlashProposer.__new__(DFlashProposer)
    p.speculative_config = SimpleNamespace(num_speculative_tokens=7)
    p.runner = SimpleNamespace(
        num_tokens_paddings=list(paddings),
        num_reqs_max_model_len=max_reqs,
        num_reqs_most_model_len=None,
    )
    return p


@pytest.mark.parametrize("step", ["0", "16"])
def test_dflash_caches_same_buckets_and_padded_lens(step, monkeypatch):
    monkeypatch.setenv("TPU_DRAFT_BUCKET_STEP", step)
    lens = range(1, 257)
    monkeypatch.setenv("TPU_HOST_DFLASH_CACHES", "0")
    ref = _proposer([16, 32, 64], 32)
    want = (ref._draft_token_paddings(), [ref._get_padded_len(n) for n in lens])
    monkeypatch.setenv("TPU_HOST_DFLASH_CACHES", "1")
    got = _proposer([16, 32, 64], 32)
    assert (got._draft_token_paddings(), [got._get_padded_len(n) for n in lens]) == want
    with pytest.raises(RuntimeError, match="exceeds the largest draft bucket"):
        got._get_padded_len(want[0][-1] + 1)


def test_dflash_bucket_cache_follows_runner_buckets(monkeypatch):
    monkeypatch.setenv("TPU_HOST_DFLASH_CACHES", "1")
    monkeypatch.setenv("TPU_DRAFT_BUCKET_STEP", "0")
    p = _proposer([16, 32, 64], 4)
    first = p._draft_token_paddings()
    assert p._draft_token_paddings() is first  # cached
    p.runner.num_tokens_paddings = [16, 128]
    assert p._draft_token_paddings() == [16, 128]
