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


def test_model_class_supplies_it():
    assert issubclass(MiniMaxM3SparseForCausalLM, SupportsModelAllReduce)
