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
"""CPU unit tests for PPWave launch protocol, padding, and helper-thread errors."""

import threading
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.distributed import pp_wave

MAX_ROWS = 16
WIDTH = 8
TEMPLATE = {
    "hidden_states": ((WIDTH,), torch.float32),
    "residual": ((WIDTH,), torch.float32),
}


class _FakePermuteFabric:
    """Pairs launch ``p`` across all stage threads and shifts stage ``r`` ->
    ``(r + 1) % stages``."""

    def __init__(self, stages: int):
        self.stages = stages
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._round = 0
        self._inputs: dict[int, tuple[torch.Tensor, ...]] = {}
        self._outputs: dict[int, tuple[torch.Tensor, ...]] = {}

    def make_op(self, rank: int):
        def op(*carried: torch.Tensor):
            with self._cond:
                my_round = self._round
                self._inputs[rank] = tuple(t.clone() for t in carried)
                if len(self._inputs) == self.stages:
                    for r in range(self.stages):
                        src = (r - 1) % self.stages
                        self._outputs[r] = self._inputs[src]
                    self._inputs = {}
                    self._round += 1
                    self._cond.notify_all()
                else:
                    self._cond.wait_for(lambda: self._round > my_round)
                out = self._outputs[rank]
            return out[0] if len(out) == 1 else out

        return op


def _build_waves(monkeypatch, stages: int, *, chips: int = 1):
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import pcp

    fabric = _FakePermuteFabric(stages)
    monkeypatch.setattr(pp_wave, "get_or_create_pp_mesh", lambda: object())
    monkeypatch.setattr(pp_wave, "stage_chips", lambda: chips)
    monkeypatch.setattr(pcp, "get_pcp_rank", lambda: 0)
    monkeypatch.setattr(pcp, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(pp_wave, "_flush", lambda _tensors: None)
    monkeypatch.setattr(
        pp_wave, "_fence", lambda: SimpleNamespace(synchronize=lambda: None)
    )
    monkeypatch.setattr(
        pp_wave,
        "_launch_now",
        lambda op, carried: (
            lambda out: (out,) if isinstance(out, torch.Tensor) else tuple(out)
        )(op(*carried)),
    )
    waves = []
    for rank in range(stages):
        monkeypatch.setattr(
            parallel_state,
            "get_pp_group",
            lambda r=rank: SimpleNamespace(rank_in_group=r, world_size=stages),
        )
        monkeypatch.setattr(
            pp_wave,
            "pp_permute_op",
            lambda _mesh, num_tensors=1, r=rank: fabric.make_op(r),
        )
        waves.append(pp_wave.PPWave(torch.device("cpu"), MAX_ROWS, TEMPLATE))
    return waves


@pytest.mark.parametrize("stages", [2, 3, 4])
def test_wave_delivers_forwards_across_bursts_with_pushes_and_settle(
    monkeypatch, stages
):
    waves = _build_waves(monkeypatch, stages)
    forwards_rows = [6, 16, 9]
    received_at_last: list[torch.Tensor] = []
    errors: list[BaseException] = []

    def run_stage(rank: int):
        w = waves[rank]
        try:
            w.warmup()
            for burst in range(2):
                for step_idx, rows in enumerate(forwards_rows):
                    val = float(burst * 10 + step_idx + 1)
                    inc = w.start_forward(rows)
                    if rank == 0:
                        assert inc is None
                        h = torch.full((rows, WIDTH), val)
                        r = torch.zeros_like(h)
                        w.end_forward({"hidden_states": h, "residual": r}, rows)
                    elif rank == stages - 1:
                        assert inc is not None
                        received_at_last.append(inc["hidden_states"].clone())
                        w.end_forward(None, rows)
                    else:
                        assert inc is not None
                        h = inc["hidden_states"] + 100.0
                        r = inc["residual"]
                        w.end_forward({"hidden_states": h, "residual": r}, rows)
                if stages > 2:
                    w.push()
                w.settle()
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=run_stage, args=(r,), daemon=True)
        for r in range(stages)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert not any(t.is_alive() for t in threads)
    assert not errors
    assert len(received_at_last) == 2 * len(forwards_rows)
    middle_add = 100.0 * (stages - 2)
    idx = 0
    for burst in range(2):
        for step_idx, rows in enumerate(forwards_rows):
            got = received_at_last[idx]
            idx += 1
            assert got.shape == (rows, WIDTH)
            expected = float(burst * 10 + step_idx + 1) + middle_add
            assert torch.allclose(got, torch.full((rows, WIDTH), expected))


def test_wave_stage0_helper_drain_failure_raises_on_next_settle(monkeypatch):
    waves = _build_waves(monkeypatch, stages=2, chips=2)
    stage0 = waves[0]
    assert stage0.async_handoff is True
    assert stage0.drain_before_handoff is True
    # Single-stage test: avoid waiting on a peer thread in _FakePermuteFabric.
    stage0.op = lambda *carried: carried[0]

    def fail_drain(fence=None, group=None):
        raise ValueError("simulated drain failure")

    # Open the burst cleanly before injecting the helper-thread drain error.
    monkeypatch.setattr(pp_wave, "_drain_slice", lambda fence=None, group=None: None)
    stage0._open_burst()
    monkeypatch.setattr(pp_wave, "_drain_slice", fail_drain)
    with stage0.step():
        h = torch.ones((4, WIDTH))
        r = torch.zeros_like(h)
        stage0.end_forward({"hidden_states": h, "residual": r}, 4)

    with pytest.raises(RuntimeError, match="the hand-off thread failed"):
        stage0.settle()


def test_wave_hbm_reserve_bytes():
    expected = 3 * MAX_ROWS * WIDTH * torch.float32.itemsize
    assert pp_wave.hbm_reserve_bytes(MAX_ROWS, TEMPLATE) == expected
