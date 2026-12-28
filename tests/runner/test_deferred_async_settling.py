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
"""Settling a step's sampled tokens one step late (TPU_ASYNC_EXTRA_STEPS)."""

from types import SimpleNamespace

import numpy as np
import torch

from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncPreResults

PROMPT = 10


def _runner(req_ids):
    runner = SimpleNamespace(
        requests={
            rid: SimpleNamespace(req_id=rid, output_token_ids=[]) for rid in req_ids
        },
        input_batch=SimpleNamespace(
            req_id_to_index={rid: i for i, rid in enumerate(req_ids)},
            num_tokens_no_spec=np.full(len(req_ids), PROMPT, dtype=np.int32),
            token_ids_cpu=np.zeros((len(req_ids), 32), dtype=np.int32),
        ),
        _pre_async_results=None,
    )
    for fn in (
        TPUModelRunner._settle_deferred_async_results,
        TPUModelRunner._settle_deferred_if_read,
        TPUModelRunner._modify_prev_results,
        TPUModelRunner._update_placeholder,
    ):
        setattr(runner, fn.__name__, fn.__get__(runner))
    return runner


def _step(runner, sampled: dict[str, int], deferred=None) -> AsyncPreResults:
    """One greedy step of `sampled`'s requests: its placeholders and results."""
    rows = runner.input_batch.req_id_to_index
    records = [(rows[r], runner.requests[r], 0, r) for r in sampled]
    mapping = runner._update_placeholder(
        [], records, {rows[r]: rows[r] for r in sampled}
    )
    tokens = torch.zeros((len(rows), 1), dtype=torch.int32)
    for r, token in sampled.items():
        tokens[rows[r], 0] = token
    return AsyncPreResults(
        req_ids=list(rows),
        next_tokens_tpu=tokens.view(-1),
        request_seq_lens=records,
        discard_sampled_tokens_req_indices=[],
        req_id_to_index_copy=mapping,
        copy_state=SimpleNamespace(wait=lambda: None, sampled_token_ids_cpu=tokens),
        deferred=deferred,
    )


def _history(runner):
    return {
        rid: (state.output_token_ids, int(runner.input_batch.num_tokens_no_spec[i]))
        for i, (rid, state) in enumerate(runner.requests.items())
    }


def test_a_deferred_step_settles_under_the_next_steps_placeholders():
    runner = _runner(["A", "B"])
    first = _step(runner, {"A": 100, "B": 200})
    # B is not scheduled in the second step, so only A's placeholder follows.
    runner._pre_async_results = _step(runner, {"A": 101}, deferred=first)
    assert _history(runner) == {"A": ([0, 0], 12), "B": ([0], 11)}

    runner._settle_deferred_async_results()
    assert runner._pre_async_results.deferred is None
    assert _history(runner) == {"A": ([100, 0], 12), "B": ([200], 11)}
    runner._modify_prev_results()
    assert _history(runner) == {"A": ([100, 101], 12), "B": ([200], 11)}
    tokens = runner.input_batch.token_ids_cpu
    assert tokens[0, PROMPT : PROMPT + 2].tolist() == [100, 101]
    assert tokens[1, PROMPT : PROMPT + 1].tolist() == [200]


def test_a_returning_request_reads_its_deferred_token_from_the_host():
    runner = _runner(["A", "B"])
    first = _step(runner, {"A": 100, "B": 200})
    runner._pre_async_results = _step(runner, {"A": 101}, deferred=first)
    # A continues from the previous step: its input comes from the device.
    runner._settle_deferred_if_read(SimpleNamespace(num_scheduled_tokens={"A": 1}))
    assert runner._pre_async_results.deferred is first
    # B returns: its input is the deferred step's token, read on the host.
    runner._settle_deferred_if_read(
        SimpleNamespace(num_scheduled_tokens={"A": 1, "B": 1})
    )
    assert runner._pre_async_results.deferred is None
    assert runner.input_batch.token_ids_cpu[1, PROMPT] == 200
