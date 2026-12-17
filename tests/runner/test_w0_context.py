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
"""q38 W0: a shadow step's host builder reads the device's contexts (Flash
Ruling 211 L974 (A); runner/w0_step.py ``_true_context``).

Under async scheduling with MTP drafts, the host's computed tokens for step
N count every draft of step N-1 as accepted, and the runner subtracts each
request's rejected drafts on the device only (tpu_runner.py,
``subtract_num_rejected_tokens``, keyed by ``req_id_to_index_copy``). A
shadow step waits for those counts and gives Compare's host builder the
device's context, the wait timed apart in the SHADOW TIMES line. The shadow
step runs on CPU through test_w0_shadow.py's fixture."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.runner.test_w0_shadow import PAGES_OK, REQS, Fixture, W, _run, _w0
from vllm_torchtpu.runner import w0_step
from vllm_torchtpu.runner.tpu_runner_async_output import (
    AsyncPreResults,
    subtract_num_rejected_tokens,
)
from vllm_torchtpu.runner.w0_check import Schedule

LIVE = 4
CTX = 50
# Step N-1's requests in its own order, and each one's rejected drafts: r1 3,
# r2 2, r0 1; r3 is new at step N (no entry, no correction).
PREV_INDEX = {"r1": 0, "r2": 2, "r0": 3}
PREV_REJECTED = [3, 0, 2, 1]


@pytest.fixture
def cpu(monkeypatch):
    """test_w0_shadow.py's ``cpu``: no device sync, tight region bounds."""
    import vllm.forward_context as fc

    import vllm_torchtpu.utils as vu

    monkeypatch.setattr(vu, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(
        w0_step.w0_check, "region_bounds", lambda regions: (1e-6,) * len(regions)
    )
    return fc


@pytest.fixture
def named(monkeypatch):
    real = w0_step.Pending

    def pending(*a, **k):
        p = real(*a, **k)
        p.req_ids = tuple(f"r{j}" for j in range(p.num_reqs))
        return p

    monkeypatch.setattr(w0_step, "Pending", pending)


def _device_context(ctx, req_ids, index, rejected):
    """The contexts the device holds after the runner's correction: the
    optimistic sequence lengths (context plus the step's window) less each
    request's rejected drafts by ``subtract_num_rejected_tokens``, less the
    window."""
    seq_idx = torch.tensor([index.get(r, -1) for r in req_ids], dtype=torch.int32)
    pos_idx = seq_idx.repeat_interleave(W)
    seq_lens = torch.tensor(ctx, dtype=torch.int32) + W
    positions = torch.arange(len(ctx) * W, dtype=torch.int32)
    seq_lens, _ = subtract_num_rejected_tokens(
        seq_lens, positions, torch.tensor(rejected, dtype=torch.int32), seq_idx, pos_idx
    )
    return (seq_lens - W).tolist()


def _builder_w0(f, monkeypatch, pre, async_spec=True):
    """The shadow W0 with a host builder that records the HostStep it reads,
    and the runner's previous async results ``pre``."""
    w = _w0(f, Schedule())
    built = []
    w.async_spec = async_spec
    w._runner = SimpleNamespace(device=torch.device("cpu"), _pre_async_results=pre)
    w.tp = SimpleNamespace(rank_in_group=0, world_size=1)
    w.entry_ns = []
    zeros = np.zeros((1, REQS, 1), np.int32)
    w.owners = SimpleNamespace(
        read=lambda md: {
            "pair_tables": zeros,
            "key_tables": zeros,
            "ring_tables": zeros,
        }
    )
    w.kv_scales, w.rope_rows = (1.0, 1.0), None
    w.program = SimpleNamespace(host_step=lambda step: built.append(step) or {})
    w.host_pack = SimpleNamespace(pack=lambda arrays: np.zeros(4, np.int32))
    times = []
    info = w0_step.logger.info

    def spy(fmt, *a):
        if fmt.startswith("q38 W0 SHADOW TIMES"):
            times.append(fmt % a)
        return info(fmt, *a)

    monkeypatch.setattr(w0_step.logger, "info", spy)
    return w, built, times


def _pre():
    return AsyncPreResults(
        req_ids=["r1", "x", "r2", "r0"],
        next_tokens_tpu=None,
        request_seq_lens=[],
        discard_sampled_tokens_req_indices=[],
        req_id_to_index_copy=dict(PREV_INDEX),
        spec_decode_num_rejected_tokens=torch.tensor(PREV_REJECTED, dtype=torch.int32),
    )


def test_builder_reads_the_device_context_after_rejected_drafts(
    monkeypatch, cpu, named
):
    """Step N-1 rejected 1, 2 and 3 drafts on r0, r2 and r1, and r3 is new:
    the builder's per-request context equals the device's corrected one
    (49, 47, 48, 50 from the optimistic 50), the step's verdict passes, and
    the SHADOW TIMES line names the wait and the correction. Control: the
    path before L974 hands the builder the optimistic contexts, unlike the
    device's."""
    req_ids = [f"r{j}" for j in range(LIVE)]
    device = _device_context([CTX] * LIVE, req_ids, PREV_INDEX, PREV_REJECTED)
    assert device == [49, 47, 48, 50]

    f = Fixture(PAGES_OK, live=LIVE)
    w, built, times = _builder_w0(f, monkeypatch, _pre())
    _run(f, w, monkeypatch, cpu)
    (step,) = built
    assert list(step.ctx) == device and step.num_reqs == LIVE
    assert w.verdicts == [(1, True, None)]
    (line,) = times
    assert (
        "live 4, mean ctx 48 (3 requests' contexts lowered by 6 rejected drafts of "
        "the step before); wait for the previous step's rejected-draft counts (the "
        "builder's true context; Flash Ruling 211 L974) "
    ) in line

    # Control: the optimistic contexts, as the builder read them before.
    f = Fixture(PAGES_OK, live=LIVE)
    w, built, times = _builder_w0(f, monkeypatch, _pre(), async_spec=False)
    _run(f, w, monkeypatch, cpu)
    (step,) = built
    assert list(step.ctx) == [CTX] * LIVE != device
    assert "no rejected-draft counts read" in times[0]
    assert "rejected-draft counts (the builder" not in times[0]


def test_no_previous_results_or_no_rejection_counts_leave_the_context(
    monkeypatch, cpu, named
):
    """No previous async results (the first step, or one flushed as disjoint)
    or no rejection counts: the device corrects nothing, so neither does the
    shadow step, and nothing is waited for."""
    for pre in (
        None,
        AsyncPreResults(["r0"], None, [], [], {"r0": 0}, None),
        AsyncPreResults(["r0"], None, [], [], {}, torch.tensor([2])),
    ):
        f = Fixture(PAGES_OK, live=LIVE)
        w, built, times = _builder_w0(f, monkeypatch, pre)
        _run(f, w, monkeypatch, cpu)
        assert list(built[0].ctx) == [CTX] * LIVE
        assert "no rejected-draft counts read" in times[0]
