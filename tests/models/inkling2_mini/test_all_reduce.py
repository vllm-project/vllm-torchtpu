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
"""The direct all-reduce kernel (interpreted on 8 CPU devices) and the
model's all-reduce hook."""

from __future__ import annotations

import functools
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from vllm_torchtpu.distributed.tpu_communicator import SupportsModelAllReduce
from vllm_torchtpu.models.inkling2_mini.model import (
    Inkling2LoopForConditionalGeneration,
)
from vllm_torchtpu.models.inkling2_mini.ops import all_reduce

_NUM_DEVICES = 8
_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"
_CHILD_TIMEOUT_S = 600
# Calls chained in one program: a call reuses the barrier semaphore and the
# landing slots of the one before it.
_CHAIN = 3


def _oracle(parts: np.ndarray) -> np.ndarray:
    """The kernel's arithmetic: chip sums (device 2c + b is core b of chip c)
    rounded to bf16, added in fp32 in chip order, rounded to bf16."""
    import jax.numpy as jnp

    parts = parts.astype(np.float32)
    chip_sums = [
        (parts[c] + parts[c + 1]).astype(jnp.bfloat16).astype(np.float32)
        for c in range(0, len(parts), 2)
    ]
    return np.asarray(functools.reduce(np.add, chip_sums).astype(jnp.bfloat16))


def _check(rows: int, hidden: int) -> None:
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.models.inkling2_mini.kernels import direct_all_reduce

    devices = jax.devices("cpu")[:_NUM_DEVICES]
    mesh = Mesh(np.asarray(devices), ("x",))
    rng = np.random.default_rng(rows + hidden)
    x = rng.standard_normal((_NUM_DEVICES * rows, hidden), np.float32)
    x = np.asarray(x.astype(jnp.bfloat16))
    reduce = functools.partial(
        direct_all_reduce.direct_all_reduce_local,
        axis_name="x",
        num_devices=_NUM_DEVICES,
        interpret=pltpu.InterpretParams(detect_races=True),
    )

    def chain(part):
        outs = []
        for _ in range(_CHAIN):
            part = reduce(part)
            outs.append(part)
            # Keeps the next call's input distinct per device.
            part = part * (1.0 + jax.lax.axis_index("x")).astype(part.dtype)
        return outs

    fn = jax.jit(
        jax.shard_map(
            chain,
            mesh=mesh,
            in_specs=P("x"),
            out_specs=[P("x")] * _CHAIN,
            check_vma=False,
        )
    )
    outs = fn(jax.device_put(x, NamedSharding(mesh, P("x"))))
    parts = x.reshape(_NUM_DEVICES, rows, hidden)
    scale = (1.0 + np.arange(_NUM_DEVICES)).astype(jnp.bfloat16)[:, None, None]
    for out in outs:
        got = np.asarray(out).reshape(_NUM_DEVICES, rows, hidden)
        want = _oracle(parts)
        for device in range(_NUM_DEVICES):
            np.testing.assert_array_equal(
                got[device].view(np.uint16), want.view(np.uint16)
            )
        parts = np.asarray((got.astype(jnp.bfloat16) * scale).astype(jnp.bfloat16))


@pytest.mark.parametrize("rows,hidden", [(16, 256), (32, 2304), (128, 2304)])
def test_direct_all_reduce_matches_ordered_sum(rows: int, hidden: int) -> None:
    """Every device gets the kernel's chip-ordered sum, bit for bit, over
    chained calls (interpreted, with race detection)."""
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_COUNT_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}={_NUM_DEVICES}"]),
    )
    # The CPU device count is fixed when JAX starts, so the case runs in a
    # fresh process.
    proc = subprocess.run(
        [sys.executable, __file__, str(rows), str(hidden)],
        env=env,
        capture_output=True,
        text=True,
        timeout=_CHILD_TIMEOUT_S,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-5000:]


@pytest.mark.parametrize(
    "shape,dtype,served",
    [
        ((16, 2304), torch.bfloat16, True),
        ((32, 2304), torch.bfloat16, True),
        ((64, 2304), torch.bfloat16, False),
        ((128, 2304), torch.bfloat16, False),
        ((8192, 2304), torch.bfloat16, False),
        ((32, 2304), torch.float32, False),
        ((8, 2304), torch.bfloat16, False),
        ((32, 200), torch.bfloat16, False),
        ((32, 128), torch.bfloat16, False),
        ((32,), torch.bfloat16, False),
    ],
)
def test_eligible(shape, dtype, served: bool) -> None:
    assert all_reduce.eligible(torch.empty(shape, dtype=dtype)) is served


def test_model_supplies_its_all_reduce() -> None:
    assert issubclass(Inkling2LoopForConditionalGeneration, SupportsModelAllReduce)
    model = object.__new__(Inkling2LoopForConditionalGeneration)
    assert isinstance(model.get_model_all_reduce(), all_reduce.Inkling2AllReduce)


if __name__ == "__main__":
    _check(int(sys.argv[1]), int(sys.argv[2]))
