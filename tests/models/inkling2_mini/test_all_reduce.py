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


_ROUTES = 256
_SLOTS = 12


def _check_combine(devices: int, rows: int, hidden: int, residual: int) -> None:
    """The all-reduce whose prologue makes its input from the one-hot
    combine's operands gives, bit for bit, ``ring_replica_onehot_combine``
    followed by the all-reduce: with no epilogue (``residual`` -1) or the
    piece conv with ``residual`` terms. Each device has its own prefix of
    computed rows (none and all of them included), NaN past it; a prologue
    that read past the prefix, or the wrong column half, would differ."""
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.kernels import moe_ring_placement
    from vllm_torchtpu.models.inkling2_mini.kernels import (
        direct_all_reduce,
        piece_conv,
    )

    rng = np.random.default_rng(rows + hidden + residual)
    routes, k = _ROUTES, 4
    valid = rng.integers(1, routes, devices)
    valid[0], valid[-1] = 0, routes
    route = np.arange(routes)
    computed = (route[None, :] < valid[:, None]).astype(np.int32)
    combine = rng.standard_normal((devices, rows, routes)) * computed[:, None, :]
    combine = np.asarray(jnp.asarray(combine.reshape(-1, routes), jnp.bfloat16))
    gmm_rows = rng.standard_normal((devices, routes, hidden), np.float32)
    gmm_rows[route[None, :] >= valid[:, None]] = np.nan
    gmm_rows = np.asarray(jnp.asarray(gmm_rows.reshape(-1, hidden), jnp.bfloat16))
    computed = computed.reshape(-1)
    interpret = pltpu.InterpretParams()
    epilogue = None if residual < 0 else piece_conv.PieceConv(k, _SLOTS, residual)
    taps = np.asarray(rng.standard_normal((k, hidden)), np.float32)
    width = direct_all_reduce.piece_width(devices, hidden)
    carried = np.asarray(
        jnp.asarray(
            rng.standard_normal((devices * (k - 1), _SLOTS, width)), jnp.bfloat16
        )
    )
    terms = [
        np.asarray(
            jnp.asarray(rng.standard_normal((devices * rows, hidden)), jnp.bfloat16)
        )
        for _ in range(max(residual, 0))
    ]
    slots = np.arange(rows, dtype=np.int32) % _SLOTS
    metadata = piece_conv.metadata_rows(
        jnp.asarray(slots),
        jnp.arange(rows + 1, dtype=jnp.int32),
        jnp.asarray([0, 0, rows], jnp.int32),
        jnp.full((rows,), 9, jnp.int32),
    )
    prologue = moe_ring_placement.OnehotCombinePrologue(
        rows, routes, hidden, devices // 2, jnp.bfloat16
    )

    def local(combine, computed, gmm_rows, carried, taps, *terms):
        operands = () if epilogue is None else (taps, carried, *metadata, *terms)
        x = moe_ring_placement.ring_replica_onehot_combine(
            combine, computed, gmm_rows, num_groups=devices // 2, interpret=interpret
        )
        common = dict(axis_name="x", num_devices=devices, interpret=interpret)
        if epilogue is None:
            want = (direct_all_reduce.direct_all_reduce_local(x, **common),)
        else:
            want = direct_all_reduce.direct_all_reduce_epilogue(
                x, epilogue, *operands, **common
            )
        got = direct_all_reduce.direct_all_reduce_prologue_epilogue(
            prologue,
            prologue.operands(combine, computed, gmm_rows),
            epilogue,
            *operands,
            **common,
        )
        return tuple(want), tuple(got)

    outs = 1 if epilogue is None else 2
    fn = jax.jit(
        jax.shard_map(
            local,
            mesh=Mesh(np.asarray(jax.devices("cpu")[:devices]), ("x",)),
            in_specs=(P("x"),) * 4 + (P(),) + (P("x"),) * len(terms),
            out_specs=((P("x"),) * outs,) * 2,
            check_vma=False,
        )
    )
    want, got = fn(combine, computed, gmm_rows, carried, taps, *terms)
    for name, w, g in zip(["result", "carried rows"], want, got, strict=False):
        assert np.all(np.isfinite(np.asarray(w, np.float32))), name
        np.testing.assert_array_equal(
            np.asarray(g).view(np.uint16), np.asarray(w).view(np.uint16), err_msg=name
        )


def _run(devices: int, rows: int, hidden: int, races: bool, *extra: str) -> None:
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
    args = [devices, rows, hidden, int(races), *extra]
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
    "devices,rows,residual", [(16, 32, 2), (16, 16, 1), (8, 32, -1), (8, 16, 0)]
)
def test_combine_prologue_matches_combine_then_all_reduce(
    devices, rows, residual
) -> None:
    """At the served width (16 devices, 32 rows, two residual terms) and with
    the other epilogues; overlapping pieces, so no race detector."""
    _run(devices, rows, 4608, False, "combine", str(residual))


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
    d, r, h, races = map(int, sys.argv[1:5])
    if sys.argv[5:6] == ["combine"]:
        _check_combine(d, r, h, int(sys.argv[6]))
    else:
        _check(d, r, h, bool(races))
