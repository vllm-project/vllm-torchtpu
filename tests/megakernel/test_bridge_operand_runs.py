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
"""The list arguments of a grouped op: runs of one partition spec and donation."""

import pytest
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel import bridge

pytestmark = pytest.mark.cpu_test


def test_operand_runs_split_on_spec_and_donation():
    specs = (P("tp"), P("tp"), P("tp"), P("tp"), P(), P(), P("tp"), P())
    assert bridge.operand_runs(specs, (2, 3)) == [
        (0, 2),
        (2, 4),
        (4, 6),
        (6, 7),
        (7, 8),
    ]
    assert bridge.operand_runs(specs) == [(0, 4), (4, 6), (6, 7), (7, 8)]
    assert bridge.operand_runs(()) == []


def test_grouped_op_passes_runs_as_lists(monkeypatch):
    """register_grouped_global_op: one list argument a run with the run's spec,
    the donated runs donated by index, and the operands flat to ``fn``."""
    registered = {}

    def sharded_jax_op(name, op, **kwargs):
        registered.update(kwargs, op=op)
        return lambda *groups: op(*groups)

    monkeypatch.setattr(bridge, "sharded_jax_op", sharded_jax_op)
    specs = (P("tp"), P("tp"), P(), P("tp"))
    grouped = bridge.register_grouped_global_op(
        "t::grouped", None, lambda *xs: (sum(xs),), specs, (P(),), (2,)
    )
    assert registered["input_partition_specs"] == (P("tp"), P(), P("tp"))
    assert registered["donate_argnums"] == (1,)
    assert grouped(1, 2, 3, 4) == (10,)
    with pytest.raises(ValueError, match="3 operands for 4 specs"):
        grouped(1, 2, 3)
