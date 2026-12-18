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
"""Shared setup for the tests of the expert ids fused_ep_moe_v2 returns."""

from vllm_torchtpu.kernels.fused_moe.v2 import layer

# An order of the eight-device mesh that differs from the EP-rank order.
REORDERED_MESH = (0, 1, 6, 7, 2, 3, 4, 5)

# The routing exchanges the layer can run. `use_route_kernel` asks for the
# route-plan kernel; `pin_routing_exchange` turns the run copy on or off.
ROUTING_EXCHANGES = ("default", "route_kernel", "run_copy")

# The kernel each exchange adds to the program. The default payload adds none.
_EXCHANGE_KERNELS = {
    "route_kernel": "fused_ep_moe_v2_route_plan",
    "run_copy": "fused_ep_moe_v2_slab_runs",
}


def pin_routing_exchange(monkeypatch, routing_exchange):
    """Turns the run copy on for `routing_exchange == "run_copy"` and off
    otherwise. The layer would otherwise pick it from the chip and the step
    size, so a test of another exchange could run the run copy."""
    run_copy = routing_exchange == "run_copy"
    if run_copy:
        monkeypatch.setattr(layer, "slab_tables_on_tensorcore", lambda: True)
    monkeypatch.setattr(layer, "slab_run_copy_pays", lambda *_a, **_k: run_copy)


def assert_program_runs(program, routing_exchange):
    """Asserts that the lowered `program` runs `routing_exchange` and no other
    exchange, so a test cannot pass on a fallback."""
    for name, kernel in _EXCHANGE_KERNELS.items():
        assert (kernel in program) == (name == routing_exchange), name
