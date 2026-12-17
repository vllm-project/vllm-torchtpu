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
"""The direct all-reduce kernel (interpreted on CPU devices) and the
Inkling-2-Small all-reduce hook."""

from __future__ import annotations

import functools
import os
import subprocess
import sys

import numpy as np
import pytest

_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"
_CHILD_TIMEOUT_S = 900
# Calls chained in one program: a call reuses the barrier semaphore and the
# landing slots of the one before it.
_CHAIN = 3


def _oracle(parts: np.ndarray) -> np.ndarray:
    """The kernel's arithmetic: the two cores' sum per chip rounded to bf16,
    then a left-to-right fp32 sum over chips, rounded once."""
    import jax.numpy as jnp

    parts = parts.astype(np.float32)
    chip_sums = [
        (parts[c] + parts[c + 1]).astype(jnp.bfloat16).astype(np.float32)
        for c in range(0, len(parts), 2)
    ]
    return np.asarray(functools.reduce(np.add, chip_sums).astype(jnp.bfloat16))


def _check(devices: int, rows: int, hidden: int, races: bool) -> None:
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.models.inkling2_mini.kernels import direct_all_reduce

    mesh = Mesh(np.asarray(jax.devices("cpu")[:devices]), ("x",))
    rng = np.random.default_rng(rows + hidden)
    x = rng.standard_normal((devices * rows, hidden), np.float32)
    x = np.asarray(x.astype(jnp.bfloat16))
    reduce = functools.partial(
        direct_all_reduce.direct_all_reduce_local,
        axis_name="x",
        num_devices=devices,
        interpret=pltpu.InterpretParams(detect_races=races),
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
    parts = x.reshape(devices, rows, hidden)
    scale = (1.0 + np.arange(devices)).astype(jnp.bfloat16)[:, None, None]
    for out in outs:
        got = np.asarray(out).reshape(devices, rows, hidden)
        want = _oracle(parts)
        for device in range(devices):
            np.testing.assert_array_equal(
                got[device].view(np.uint16), want.view(np.uint16)
            )
        parts = np.asarray((got.astype(jnp.bfloat16) * scale).astype(jnp.bfloat16))


def _run(devices: int, rows: int, hidden: int, races: bool) -> None:
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_COUNT_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}={devices}"]),
    )
    # The CPU device count is fixed when JAX starts, so each case runs in a
    # fresh process.
    args = [devices, rows, hidden, int(races)]
    proc = subprocess.run(
        [sys.executable, __file__, *map(str, args)],
        env=env,
        capture_output=True,
        text=True,
        timeout=_CHILD_TIMEOUT_S,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-5000:]


@pytest.mark.parametrize(
    "devices,rows,hidden", [(16, 16, 4608), (16, 32, 4608), (8, 32, 2304)]
)
def test_matches_ordered_sum(devices, rows, hidden) -> None:
    """Every device gets the kernel's ordered sum, bit for bit, over chained
    calls. The served widths leave overlapping pieces, whose owners write the
    same bits into the same columns, so these cases run without the race
    detector."""
    _run(devices, rows, hidden, races=False)


def test_no_races_with_whole_pieces() -> None:
    """At a width the pieces tile exactly, the race detector sees every
    landing slot and output column written once per call."""
    _run(16, 16, 16 * 3 * 128, races=True)


@pytest.mark.parametrize(
    "devices,hidden,ok",
    [
        (16, 4608, True),
        (8, 2304, True),
        (16, 2048, True),
        (16, 1920, False),
        (16, 1792, False),
        (16, 4600, False),
        (15, 4608, False),
        (2, 2048, False),
    ],
)
def test_supports(devices, hidden, ok) -> None:
    from vllm_torchtpu.models.inkling2_mini.kernels import direct_all_reduce

    assert direct_all_reduce.supports(devices, 32, hidden) is ok


@pytest.mark.parametrize(
    "shape,dtype,served",
    [
        ((16, 4608), "bfloat16", True),
        ((32, 4608), "bfloat16", True),
        ((64, 4608), "bfloat16", False),
        ((8192, 4608), "bfloat16", False),
        ((32, 4608), "float32", False),
        ((8, 4608), "bfloat16", False),
        ((32, 4600), "bfloat16", False),
        ((32,), "bfloat16", False),
    ],
)
def test_eligible(shape, dtype, served: bool) -> None:
    import torch

    from vllm_torchtpu.models.inkling2_mini.ops import all_reduce

    x = torch.empty(shape, dtype=getattr(torch, dtype))
    assert all_reduce.eligible(x, num_devices=16) is served


def test_small_model_supplies_its_all_reduce() -> None:
    from vllm_torchtpu.distributed.tpu_communicator import SupportsModelAllReduce
    from vllm_torchtpu.models.inkling2_mini.ops import all_reduce
    from vllm_torchtpu.models.inkling_2_small.model import (
        Inkling2ForConditionalGeneration,
    )

    assert issubclass(Inkling2ForConditionalGeneration, SupportsModelAllReduce)
    model = object.__new__(Inkling2ForConditionalGeneration)
    assert isinstance(model.get_model_all_reduce(), all_reduce.Inkling2AllReduce)


if __name__ == "__main__":
    d, r, h, races = map(int, sys.argv[1:])
    _check(d, r, h, bool(races))
