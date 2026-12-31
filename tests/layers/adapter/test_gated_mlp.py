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
"""The shared gated MLP and its SITU activation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size

from vllm_torchtpu.layers.adapter import gated_mlp
from vllm_torchtpu.layers.adapter.gated_mlp import GatedMLP, SituAndMul

pytestmark = pytest.mark.usefixtures("cpu_model_tests")


@pytest.mark.parametrize("linear_beta", [None, 25.0])
def test_situ_and_mul(linear_beta: float | None) -> None:
    activation = SituAndMul(beta=4.0, linear_beta=linear_beta)
    inputs = torch.tensor([[-3.0, 0.5, 7.0, -30.0, 2.0, 40.0]])
    gate, up = inputs.chunk(2, dim=-1)
    expected_gate = 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)
    expected_up = (
        up if linear_beta is None else linear_beta * torch.tanh(up / linear_beta)
    )

    torch.testing.assert_close(activation(inputs), expected_gate * expected_up)


class _Linear(nn.Module):
    """A dense stand-in for vLLM's TP linear layers (TP size 1)."""

    def __init__(self, input_size, output_size, *args, **kwargs) -> None:
        super().__init__()
        del args, kwargs
        output_size = sum(output_size) if isinstance(output_size, list) else output_size
        self.weight = nn.Parameter(torch.randn(output_size, input_size))
        self.quant_method = SimpleNamespace(
            apply=lambda layer, x, bias: x @ layer.weight.T
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return x @ self.weight.T, None


@pytest.fixture
def dense_linears(monkeypatch: pytest.MonkeyPatch):
    """Dense linears, and the current vLLM config the activation op reads."""
    monkeypatch.setattr(gated_mlp, "MergedColumnParallelLinear", _Linear)
    monkeypatch.setattr(gated_mlp, "RowParallelLinear", _Linear)
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield


@pytest.mark.usefixtures("dense_linears")
def test_sequence_parallel_call_uses_the_given_token_collectives() -> None:
    """The caller's collectives gather the token shards before the MLP and
    reduce-scatter its output; a plain call does neither."""
    torch.manual_seed(0)
    calls = []

    class Collectives:
        def all_gather(self, x, dim):
            calls.append(("gather", dim))
            return torch.cat((x, x), dim=dim)

        def reduce_scatter(self, x, dim):
            calls.append(("scatter", dim))
            return x.chunk(2, dim=dim)[0] * 2

    mlp = GatedMLP(4, 6, "silu", sp_group=Collectives())
    x = torch.randn(3, 4)
    gate, up = (x @ mlp.gate_up_proj.weight.T).chunk(2, dim=-1)
    reference = (torch.nn.functional.silu(gate) * up) @ mlp.down_proj.weight.T

    torch.testing.assert_close(mlp(x), reference)
    assert calls == []
    torch.testing.assert_close(mlp(x, sequence_parallel=True), 2 * reference)
    assert calls == [("gather", 0), ("scatter", 0)]


@pytest.mark.usefixtures("dense_linears")
def test_unsupported_activation_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported gated MLP activation 'gelu'"):
        GatedMLP(4, 6, "gelu")


def test_tp_group_shards_vllm_linears_by_the_group_rank(monkeypatch, request) -> None:
    """With `tp_group`, vLLM's merged-column and row-parallel linears take
    their rank and size from that group, not the (single-rank) TP group:
    rank 1 of 2 holds half of each projection and its weight loaders keep
    rank 1's slice. Outside construction vLLM's TP rank is unchanged."""
    from vllm.platforms import current_platform

    # CPU CI has no TPU device registered with PyTorch; keep the Gloo group
    # on CPU (as tests/models/vllm/test_dsv4_model.py does). Without this the
    # world group fails half-built and breaks later tests in the session.
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")
    tp_group = SimpleNamespace(rank_in_group=1, world_size=2)
    hidden, intermediate = 4, 6
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        mlp = GatedMLP(hidden, intermediate, "silu", tp_group=tp_group)

    gate_up, down = mlp.gate_up_proj, mlp.down_proj
    assert (gate_up.tp_rank, gate_up.tp_size) == (1, 2)
    assert gate_up.output_partition_sizes == [3, 3]
    assert gate_up.weight.shape == (6, hidden)
    assert (down.tp_rank, down.tp_size) == (1, 2)
    assert down.input_size_per_partition == 3
    assert down.weight.shape == (hidden, 3)
    assert get_tensor_model_parallel_world_size() == 1

    gate = torch.arange(intermediate * hidden, dtype=torch.float32)
    gate = gate.view(intermediate, hidden)
    up = gate + 100
    gate_up.weight.weight_loader(gate_up.weight, gate, 0)
    gate_up.weight.weight_loader(gate_up.weight, up, 1)
    torch.testing.assert_close(gate_up.weight.data, torch.cat((gate[3:], up[3:])))
    down_weight = torch.arange(hidden * intermediate, dtype=torch.float32)
    down_weight = down_weight.view(hidden, intermediate)
    down.weight.weight_loader(down.weight, down_weight)
    torch.testing.assert_close(down.weight.data, down_weight[:, 3:])
