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
"""bridge.PreparedOp makes the kernel call the op itself makes."""

import jax
import numpy as np
import pytest
import torch
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel import bridge

pytestmark = pytest.mark.cpu_test


class _Kernels:
    """torch_tpu's kernel registry and call, recording each call."""

    def __init__(self):
        self.registered: set[tuple[str, str]] = set()
        self.calls: list[tuple] = []

    def lookup_custom_kernel(self, name, fingerprint):
        return (name, fingerprint) in self.registered

    def register_custom_kernel(self, name, fingerprint, **_):
        self.registered.add((name, fingerprint))

    def call_custom_kernel(
        self,
        name,
        fingerprint,
        inputs,
        output_shapes,
        donate_argnums,
        device_assignment,
    ):
        self.calls.append(
            (
                name,
                fingerprint,
                [id(t) for t in inputs],
                [id(o) for o in output_shapes],
                list(donate_argnums),
                list(device_assignment),
            )
        )
        return [torch.empty(o.shape) for o in output_shapes]


def test_prepared_call_is_the_stock_call(monkeypatch):
    from torch_tpu._internal.pallas import pallas as pallas_impl

    kernels = _Kernels()
    monkeypatch.setattr(pallas_impl, "tpu_torch_pallas", kernels)
    monkeypatch.setattr(
        pallas_impl,
        "torch_placeholder",
        lambda aval, mesh=None, partition_spec=None: torch.empty(aval.shape),
    )
    mesh = Mesh(np.asarray(jax.devices()[:1]), axis_names=("prepared",))
    operands = 6
    op = bridge.register_global_op(
        "test_prepared::op",
        mesh,
        lambda *args: (args[0] + 1, args[1] * 2),
        (P(),) * operands,
        (P(), P()),
        donate_argnums=(0, 2),
    )
    args = [torch.zeros((1, 8 + i)) for i in range(operands)]
    prepared = bridge.PreparedOp(op)

    first = prepared(*args)  # through the op
    second = prepared(*args)  # prepared
    stock = op(*args)

    assert len(kernels.calls) == 3
    assert kernels.calls[1] == kernels.calls[2] == kernels.calls[0]
    assert kernels.calls[1][4] == [0, 2]
    assert [t.shape for t in second] == [t.shape for t in stock]
    assert type(second) is type(stock) is type(first)

    # Another signature goes through the op again.
    prepared(*[torch.zeros((1, 16)) for _ in range(operands)])
    assert kernels.calls[3][2] != kernels.calls[0][2]
