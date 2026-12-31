# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Device decode end to end, through the runner's execute_model and
sample_tokens: a step samples the same tokens and logprobs on the device path
as on the stock path, does the same bookkeeping once they are sampled, and
leaves the same host state, whatever ran before."""

import inspect

import numpy as np
import pytest
from device_decode_test_utils import SimEngine
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)

from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUModelRunnerOutput


def assert_same_host_state(a: SimEngine, b: SimEngine) -> None:
    """The runners' request states and persistent batches agree."""
    assert a.runner.requests.keys() == b.runner.requests.keys()
    for req_id, state in a.runner.requests.items():
        other = b.runner.requests[req_id]
        assert state.output_token_ids == other.output_token_ids, req_id
        assert state.num_computed_tokens == other.num_computed_tokens, req_id
    batch, other = a.runner.input_batch, b.runner.input_batch
    assert batch.req_ids == other.req_ids
    num_reqs = batch.num_reqs
    ends = batch.num_tokens_no_spec[:num_reqs]
    assert np.array_equal(ends, other.num_tokens_no_spec[:num_reqs])
    for row, end in enumerate(ends):
        assert np.array_equal(
            batch.token_ids_cpu[row, :end], other.token_ids_cpu[row, :end]
        ), batch.req_ids[row]


class Lockstep:
    """Engines given the same requests and stepped together, their host
    states compared after every step."""

    def __init__(self, *engines: SimEngine):
        self.engines = engines

    def add(self, req_id: str, prompt_len: int, **params) -> None:
        for engine in self.engines:
            engine.add(req_id, prompt_len, **params)

    def abort(self, req_id: str) -> None:
        for engine in self.engines:
            engine.sched.abort(req_id)

    def preempt(self, req_id: str) -> None:
        for engine in self.engines:
            engine.sched.preempt(req_id)

    def run(self, steps: int) -> None:
        for _ in range(steps):
            for engine in self.engines:
                engine.step()
            first, *rest = self.engines
            for engine in rest:
                assert_same_host_state(first, engine)

    def run_until_done(self, max_steps: int = 60) -> None:
        for _ in range(max_steps):
            if not any(engine.sched.reqs for engine in self.engines):
                return
            self.run(1)
        raise AssertionError("requests left after max_steps")


@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_device_steps_sample_what_the_stock_path_samples(monkeypatch, async_scheduling):
    device = SimEngine(monkeypatch, async_scheduling=async_scheduling, device=True)
    stock = SimEngine(monkeypatch, async_scheduling=async_scheduling, device=True)
    # The reference takes the stock path every step, with the keyed noise.
    # Both engines draw that same noise, so a wrong draw would not show
    # here; test_device_decode_rng.py checks the draws against vLLM MRV2's.
    monkeypatch.setattr(stock.controller, "try_execute", lambda *_args: False)
    engines = Lockstep(device, stock)
    # Prefill, decode; a request joins (a mixed step); a request is aborted
    # and resubmitted under its id; one is preempted and resumes.
    engines.add("a", 5, temperature=0.8, max_tokens=14)
    engines.add("b", 9, temperature=0.0, max_tokens=14)
    engines.add("c", 20, temperature=0.8, top_k=5, top_p=0.9, logprobs=0)
    engines.run(4)
    engines.add("d", 30, temperature=1.0, logprobs=3, max_tokens=10)
    engines.run(3)
    engines.abort("a")
    engines.add("a", 7, temperature=0.7, max_tokens=8)
    engines.run(3)
    engines.preempt("c")
    engines.run_until_done()

    assert device.tokens == stock.tokens
    assert device.logprobs == stock.logprobs
    assert [len(tokens) for tokens in device.tokens["b"]] == [14]
    assert [len(tokens) for tokens in device.tokens["c"]] == [12]
    assert [len(rows) for rows in device.logprobs["d"]] == [10]
    # Both paths ran, and stock steps followed device steps and vice versa.
    counters = device.controller.counters()
    assert counters["device_steps"] >= 8, counters
    assert counters["not_pure_decode"] >= 3, counters
    assert device.controller.enabled
    slots = device.controller.slots
    null = slots.config.null_slot
    assert int(slots.num_computed[null]) == 0 and int(slots.last_token[null]) == 0


@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_greedy_tokens_equal_the_default_path(monkeypatch, async_scheduling):
    """Greedy sampling uses no noise: flag on and flag off agree."""
    on = SimEngine(monkeypatch, async_scheduling=async_scheduling, device=True)
    off = SimEngine(monkeypatch, async_scheduling=async_scheduling, device=False)
    engines = Lockstep(on, off)
    engines.add("a", 5, temperature=0.0, logprobs=2)
    engines.add("b", 13, temperature=0.0)
    engines.run(3)
    engines.add("c", 21, temperature=0.0, max_tokens=6)
    engines.run_until_done()
    assert on.tokens == off.tokens
    assert on.logprobs == off.logprobs
    assert on.controller.counters()["device_steps"] > 0


class RecordingConnector:
    """Stands in for a KV connector: logs each save, poll and clear, and
    reports one finished send and one finished receive per poll."""

    def __init__(self, log: list) -> None:
        self.log = log

    def wait_for_save(self) -> None:
        self.log.append("save")

    def get_transfer_results(self, _finished_req_ids) -> KVConnectorTransferResults:
        self.log.append("poll")
        return KVConnectorTransferResults(
            finished_sending={"sent"}, finished_recving={"loaded"}
        )

    def get_block_ids_with_load_errors(self) -> set[int]:
        return set()

    def build_connector_worker_meta(self) -> None:
        return None

    def get_kv_connector_stats(self) -> None:
        return None

    def clear_connector_metadata(self) -> None:
        self.log.append("clear")


def _kv_report(output) -> tuple | None:
    if output is None:
        return None
    return sorted(output.finished_sending or ()), sorted(output.finished_recving or ())


def _rows(request_seq_lens) -> list[tuple]:
    return [(row, req_id, seq_len) for row, _state, seq_len, req_id in request_seq_lens]


def log_bookkeeping(monkeypatch, runner: TPUModelRunner, log: list) -> None:
    """Logs, in call order, what `runner` does with a step's sampled tokens:
    the previous step's tokens applied, the KV connector save and its
    report, and the async placeholders with their arguments."""

    def spy(name, before=None, after=None):
        method = getattr(runner, name)
        signature = inspect.signature(method)

        def call(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            values = bound.arguments
            if before is not None:
                log.append((name, *before(values)))
            result = method(*args, **kwargs)
            if after is not None:
                log.append((name, *after(values, result)))
            return result

        monkeypatch.setattr(runner, name, call)

    spy("_modify_prev_results", before=lambda _args: ())
    spy("maybe_wait_for_kv_save", before=lambda args: (args["nan_check"],))
    spy(
        "_build_kv_connector_output",
        after=lambda _args, result: (_kv_report(result),),
    )
    spy(
        "_update_placeholder",
        after=lambda args, result: (
            list(args["discard_sampled_tokens_req_indices"]),
            _rows(args["request_seq_lens"]),
            dict(args["next_token_indices"]),
            args["num_draft_per_req"],
            dict(result),
        ),
    )


def log_outputs(monkeypatch, logs: dict[int, list]) -> None:
    """Logs, per runner, the output each sample_tokens call returns and the
    async results it parks for the next step."""
    sample_tokens = TPUModelRunner.sample_tokens

    def call(runner, grammar_output):
        output = sample_tokens(runner, grammar_output)
        log = logs.get(id(runner))
        if log is None or output is None:
            return output
        is_async = isinstance(output, AsyncTPUModelRunnerOutput)
        result = output._model_runner_output if is_async else output
        entry = {
            "async": is_async,
            "req_ids": list(result.req_ids),
            "kv": _kv_report(result.kv_connector_output),
            "prompt_logprobs": result.prompt_logprobs_dict,
            "pooler_output": result.pooler_output,
            "other_rank_decoding": result.other_rank_decoding,
        }
        if is_async:
            parked = runner._pre_async_results
            assert parked is not None and parked.copy_state is output.copy_state
            tokens = parked.next_tokens_tpu
            entry.update(
                discard=output.discard_sampled_tokens_req_indices,
                routed_experts=output.routed_experts,
                parked_req_ids=list(parked.req_ids),
                parked_rows=_rows(parked.request_seq_lens),
                parked_discard=parked.discard_sampled_tokens_req_indices,
                parked_index=parked.req_id_to_index_copy,
                parked_tokens=(tokens.dtype, tuple(tokens.shape)),
                parked_live_tokens=tokens.flatten()[: len(parked.req_ids)].tolist(),
                parked_rejected=parked.spec_decode_num_rejected_tokens,
                parked_num_drafts=parked.num_draft_per_req,
            )
        else:
            entry.update(
                sampled=result.sampled_token_ids, no_logprobs=result.logprobs is None
            )
        log.append(("output", entry))
        return output

    monkeypatch.setattr(TPUModelRunner, "sample_tokens", call)


@pytest.mark.parametrize("connector", [False, True], ids=["no_kv", "kv"])
@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_a_device_step_finishes_as_a_stock_step_does(
    monkeypatch, async_scheduling, connector
):
    """After sampling, a device step does what a stock step does, in the same
    order and with the same arguments: under async scheduling it applies the
    previous step's tokens and parks its own placeholders and tokens; the KV
    connector saves and reports; the output matches; with synchronous
    scheduling the tokens reach the persistent batch (compared after every
    step). With `connector`, a KV connector is present but no step carries
    connector metadata, so device steps stay on; execute_model's connector
    setup, which needs metadata, is skipped."""
    device = SimEngine(monkeypatch, async_scheduling=async_scheduling, device=True)
    stock = SimEngine(monkeypatch, async_scheduling=async_scheduling, device=True)
    monkeypatch.setattr(stock.controller, "try_execute", lambda *_args: False)
    logs: dict[int, list] = {id(device.runner): [], id(stock.runner): []}
    log_outputs(monkeypatch, logs)
    stepping: list[SimEngine] = []
    for engine in (device, stock):
        log = logs[id(engine.runner)]
        log_bookkeeping(monkeypatch, engine.runner, log)
        step = engine.step

        def logged_step(step=step, engine=engine, log=log):
            stepping[:] = [engine]
            log.append("step")
            return step()

        monkeypatch.setattr(engine, "step", logged_step)
        if connector:
            monkeypatch.setattr(
                engine.runner, "maybe_setup_kv_connector", lambda *_a, **_k: None
            )
    if connector:
        connectors = {
            id(engine): RecordingConnector(logs[id(engine.runner)])
            for engine in (device, stock)
        }
        monkeypatch.setattr(tpu_runner, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(
            tpu_runner, "get_kv_transfer_group", lambda: connectors[id(stepping[0])]
        )
    engines = Lockstep(device, stock)
    engines.add("a", 5, temperature=0.8, max_tokens=10)
    engines.add("b", 9, temperature=0.0, logprobs=2, max_tokens=10)
    engines.run(3)
    engines.add("c", 20, temperature=0.8, top_k=5, top_p=0.9, max_tokens=8)
    engines.run_until_done()

    assert device.tokens == stock.tokens
    assert device.logprobs == stock.logprobs
    assert logs[id(device.runner)] == logs[id(stock.runner)]
    assert device.controller.counters()["device_steps"] >= 6
    # Each step, in order: the previous step's tokens applied (async), the
    # save and its report, the placeholders (async), then the output.
    steps: list[list[str]] = []
    for entry in logs[id(device.runner)]:
        if entry == "step":
            steps.append([])
        else:
            steps[-1].append(entry if isinstance(entry, str) else entry[0])
    kv = ["save", "poll", "clear"] if connector else []
    if async_scheduling:
        per_step = ["_modify_prev_results", "maybe_wait_for_kv_save", *kv]
        per_step += ["_build_kv_connector_output", "_update_placeholder", "output"]
    else:
        per_step = ["maybe_wait_for_kv_save", *kv, "_build_kv_connector_output"]
        per_step += ["output"]
    assert steps and all(step == per_step for step in steps), steps
    report = (["sent"], ["loaded"]) if connector else None
    outputs = [e[1] for e in logs[id(device.runner)] if e[0] == "output"]
    assert all(output["kv"] == report for output in outputs)
