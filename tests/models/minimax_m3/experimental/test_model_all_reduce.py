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
"""MiniMax M3 supplies the Pallas TP all-reduce through SupportsModelAllReduce."""

from types import SimpleNamespace

import torch

from vllm_torchtpu.distributed.tpu_communicator import SupportsModelAllReduce
from vllm_torchtpu.models.minimax_m3.experimental import all_reduce, settings
from vllm_torchtpu.models.minimax_m3.experimental.model import (
    MiniMaxM3SparseForCausalLM,
)


def test_off_by_default(monkeypatch):
    monkeypatch.delitem(
        settings.ACTIVE, "TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES", raising=False
    )
    assert all_reduce.model_all_reduce() is None


def test_on_with_max_bytes(monkeypatch):
    monkeypatch.setitem(settings.ACTIVE, "TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES", "589824")
    assert isinstance(all_reduce.model_all_reduce(), all_reduce.MiniMaxPallasAllReduce)


def test_model_class_supplies_it(monkeypatch):
    assert issubclass(MiniMaxM3SparseForCausalLM, SupportsModelAllReduce)
    model = MiniMaxM3SparseForCausalLM.__new__(MiniMaxM3SparseForCausalLM)
    monkeypatch.setitem(settings.ACTIVE, "TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES", "589824")
    assert isinstance(model.get_model_all_reduce(), all_reduce.MiniMaxPallasAllReduce)
    monkeypatch.setitem(settings.ACTIVE, "TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES", "0")
    assert model.get_model_all_reduce() is None


def test_setup_returns_tp_ranks_only_when_armed(monkeypatch):
    armed = []

    def arm(hidden, device):
        armed.append((hidden, device))
        return armed_ok

    monkeypatch.setattr(all_reduce.pallas_all_reduce, "arm", arm)
    monkeypatch.setattr(
        all_reduce.parallel_state,
        "get_tp_group",
        lambda: SimpleNamespace(ranks=[0, 1, 2, 3]),
    )
    config = SimpleNamespace(model_config=SimpleNamespace(get_hidden_size=lambda: 6144))
    impl = all_reduce.MiniMaxPallasAllReduce()
    armed_ok = True
    assert impl.setup(None, config, "dev") == (0, 1, 2, 3)
    armed_ok = False
    assert impl.setup(None, config, "dev") is None
    assert armed == [(6144, "dev"), (6144, "dev")]


def test_all_reduce_forwards_to_the_kernel(monkeypatch):
    calls = []
    monkeypatch.setattr(
        all_reduce.pallas_all_reduce,
        "all_reduce",
        lambda ranks, x: calls.append((ranks, x)) or "out",
    )
    x = torch.ones(2)
    assert all_reduce.MiniMaxPallasAllReduce().all_reduce((0, 1), x) == "out"
    assert calls == [((0, 1), x)]
