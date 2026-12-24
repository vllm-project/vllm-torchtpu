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
"""Tests for the fence that keeps the shared-expert down projection out of
the fusion after the MoE reduce-scatter."""

import re
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import pytest
import torch
from jax.experimental import pallas as pl
from jax.experimental import topologies
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    Mesh,
    NamedSharding,
    use_abstract_mesh,
)
from jax.sharding import PartitionSpec as P

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.experimental.adaptive_fused_moe import (
    vllm_adapter as adaptive_moe,
)
from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2.wrapper import (
    ragged_gather_reduce_v2,
)
from vllm_torchtpu.layers.adapter import moe_tp_decode
from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner
from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
    optimization_barrier_op,
)
from vllm_torchtpu.layers.adapter.fused_moe_ep import FUSED_MOE_EP_OP_ATTR
from vllm_torchtpu.layers.adapter.routing_moe import ROUTING_MOE_OP_ATTR


def _runner(*, shared: bool = True, use_ep: bool = True, armed_attr=None):
    quant_method = SimpleNamespace()
    if armed_attr is not None:
        setattr(quant_method, armed_attr, "op")
    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)
    runner.routed_experts = SimpleNamespace(quant_method=quant_method)
    runner._shared_experts = SimpleNamespace() if shared else None
    runner.moe_config = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(use_ep=use_ep),
        is_sequence_parallel=False,
    )
    return runner


@pytest.mark.parametrize(
    ("kwargs", "sparse_core", "expected"),
    [
        ({}, True, True),
        ({}, False, False),
        ({"shared": False}, True, False),
        ({"use_ep": False}, True, False),
        ({"armed_attr": FUSED_MOE_EP_OP_ATTR}, True, False),
        ({"armed_attr": adaptive_moe.FUSED_MOE_EP_OP_ATTR}, True, False),
        ({"armed_attr": ROUTING_MOE_OP_ATTR}, True, False),
        ({"armed_attr": moe_tp_decode._OP_ATTR}, True, False),
    ],
)
def test_fences_only_the_sparse_core_ep_path(kwargs, sparse_core, expected):
    runner = _runner(**kwargs)
    with patch.object(envs, "USE_MOE_SPARSE_CORE", sparse_core):
        assert runner._fences_shared_output is expected


@pytest.mark.parametrize("use_ep", [False, True])
def test_shared_output_hook_applies_the_fence(use_ep):
    calls: list[torch.Tensor] = []
    runner = _runner(use_ep=use_ep)
    runner._shared_output_fence = lambda x: (calls.append(x), x * 2)[1]
    x = torch.ones(4, 8)
    with patch.object(envs, "USE_MOE_SPARSE_CORE", True):
        out = runner._maybe_reduce_shared_expert_output(x, False)
        assert runner._maybe_reduce_shared_expert_output(None, False) is None
    assert len(calls) == int(use_ep)
    torch.testing.assert_close(out, x * 2 if use_ep else x)


def test_fenced_hook_traces_through_the_real_op():
    runner = _runner()
    runner._shared_output_fence = optimization_barrier_op()
    with patch.object(envs, "USE_MOE_SPARSE_CORE", True):
        torch._dynamo.reset()
        compiled = torch.compile(
            lambda x: runner._maybe_reduce_shared_expert_output(x, False),
            backend="eager",
            fullgraph=True,
        )
        out = compiled(torch.empty((64, 256), dtype=torch.bfloat16, device="meta"))
    assert out.shape == (64, 256) and out.dtype == torch.bfloat16


def _down_matmul_position_in_tpu_hlo(fenced: bool, tokens: int) -> tuple[int, ...]:
    """Schedule positions of (combine done, reduce-scatter, down matmul) in a
    deviceless tpu7x compile of the MoE layer tail."""
    ep, topk, hidden, inter = 16, 8, 6144, 2048
    rows = tokens * ep * topk
    topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
    rep = NamedSharding(Mesh(topo.devices[:1], ("x",)), P())

    def spec(shape, dtype):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=rep)

    def rs_kernel(x_ref, o_ref):
        o_ref[...] = jnp.sum(x_ref[...].astype(jnp.float32), axis=0).astype(o_ref.dtype)

    # A Pallas TensorCore kernel stands in for the reduce-scatter.
    reduce_scatter = pl.pallas_call(
        rs_kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, hidden), jnp.bfloat16),
        grid=(tokens // 32,),
        in_specs=[pl.BlockSpec((ep, 32, hidden), lambda i: (0, i, 0))],
        out_specs=pl.BlockSpec((32, hidden), lambda i: (i, 0)),
        name="reduce_scatter_stand_in",
    )

    def layer_tail(expert_rows, idx, weights, mask, x, residual, w13, s13, w2, s2):
        routed = ragged_gather_reduce_v2(
            expert_rows, idx, weights, mask, reduce_group_size=topk
        )
        gate_up = xla_quantized_matmul(x, w13, s13)
        shared = xla_quantized_matmul(
            jax.nn.silu(gate_up[:, :inter]) * gate_up[:, inter:], w2, s2
        )
        if fenced:
            # The body of the `pallas::optimization_barrier` op.
            shared = jax.lax.optimization_barrier(shared)
        h = reduce_scatter(routed.reshape(ep, tokens, hidden)) + shared + residual
        return h, jnp.sum(h.astype(jnp.float32) ** 2, axis=-1)

    args = (
        spec((rows, hidden), jnp.bfloat16),
        spec((rows,), jnp.int32),
        spec((rows,), jnp.float32),
        spec((rows,), jnp.bool_),
        spec((tokens, hidden), jnp.bfloat16),
        spec((tokens, hidden), jnp.bfloat16),
        spec((hidden, 2 * inter), jnp.float8_e4m3fn),
        spec((2 * inter,), jnp.float32),
        spec((inter, hidden), jnp.float8_e4m3fn),
        spec((hidden,), jnp.float32),
    )
    tpu7x = AbstractMesh((), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(tpu7x):
        traced = jax.jit(layer_tail).trace(*args)
    hlo = traced.lower().compile().as_text()

    computations = {
        m.group(1): m.group(0) for m in re.finditer(r"^%(\S+) .*?^\}", hlo, re.M | re.S)
    }
    down_weight = f"f8e4m3fn[{inter},{hidden}]"
    entry = hlo[hlo.index("\nENTRY") :].splitlines()[1:]
    done = rs = down = None
    for i, line in enumerate(entry):
        if "sc_ragged_gather_reduce_v2.call-done =" in line:
            done = i
        elif "reduce_scatter_stand_in" in line and "custom-call(" in line:
            rs = i
        elif (called := re.search(r"calls=%([\w.\-]+)", line)) and (
            down_weight in computations.get(called.group(1), "")
            and re.search(r" (convolution|dot)\(", computations[called.group(1)])
        ):
            down = i
    assert None not in (done, rs, down), (done, rs, down)
    return done, rs, down


@pytest.mark.parametrize("tokens", [64, 1024])
def test_fence_moves_the_down_matmul_into_the_combine_window_in_tpu_hlo(tokens):
    done, rs, down = _down_matmul_position_in_tpu_hlo(fenced=False, tokens=tokens)
    # Unfenced, the matmul is fused into the add after the reduce-scatter.
    assert done < rs < down
    done, rs, down = _down_matmul_position_in_tpu_hlo(fenced=True, tokens=tokens)
    assert down < done < rs
