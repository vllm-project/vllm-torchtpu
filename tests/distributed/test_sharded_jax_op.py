# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``sharded_jax_op`` sizes each output from its partition spec (a sharded
output is this rank's shard, not the global array ``jax.export`` reports),
and hands its ``JaxCallable`` to ``configure_callable`` before registering
the op."""

import functools

import jax
import numpy as np
import pytest
import torch
from jax.sharding import PartitionSpec as P
from torch_tpu._internal.pallas import pallas

from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op

pytestmark = pytest.mark.cpu_test


def _mesh():
    # The abstract Pallas devices do not require a TPU runtime.
    devices = [
        pallas._PallasDevice(id=i, process_index=i, device_kind="TPU v7")
        for i in range(2)
    ]
    return jax.sharding.Mesh(np.array(devices), ("tp",))


def _pair(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
    return a * 2, b


def test_the_callable_carries_the_output_specs_and_is_configured():
    configured = []
    sharded_jax_op(
        "test_sharded_jax_op::pair",
        _pair,
        mesh=_mesh(),
        input_partition_specs=(P("tp"), P()),
        output_partition_specs=(P("tp"), P()),
        configure_callable=configured.append,
    )
    (callable_,) = configured
    assert isinstance(callable_, pallas.JaxCallable)
    assert list(callable_.output_partition_specs) == [P("tp"), P()]


def test_a_sharded_output_is_sized_as_this_ranks_shard(monkeypatch):
    # Placeholders on the meta device: no TPU runtime.
    monkeypatch.setattr(
        pallas,
        "torch_placeholder",
        functools.partial(pallas.torch_placeholder, device="meta"),
    )
    op = sharded_jax_op(
        "test_sharded_jax_op::sharded_pair",
        _pair,
        mesh=_mesh(),
        input_partition_specs=(P("tp"), P()),
        output_partition_specs=(P("tp"), P()),
    )
    # Each rank's shard of the [6, 4] output is [3, 4]; the replicated one is whole.
    a, b = op(torch.empty((3, 4), device="meta"), torch.empty((5,), device="meta"))
    assert tuple(a.shape) == (3, 4)
    assert tuple(b.shape) == (5,)
