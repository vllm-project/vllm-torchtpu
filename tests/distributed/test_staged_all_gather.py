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
"""Tests for arming and dispatching the staged TP all-gather.

The kernel runs in tests/kernels/collectives/test_staged_tp32.py.
"""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed import ep_mesh, hier_reduce_scatter
from vllm_torchtpu.distributed import staged_all_gather as sag
from vllm_torchtpu.distributed import staged_all_reduce as sar

N = 32
RANKS = tuple(range(N))


class _Op:
    """Stands in for the op: every rank's block is this one plus its rank."""

    def __init__(self):
        self.calls = 0

    def __call__(self, x, rank):
        self.calls += 1
        return torch.stack([x + r for r in range(N)])


@pytest.fixture
def armed(monkeypatch):
    op = _Op()
    monkeypatch.setattr(
        sag, "_ARMED", sag._Armed(op=op, ranks=RANKS, rank=torch.zeros(1))
    )
    return op


def test_not_armed_declines(monkeypatch):
    monkeypatch.setattr(sag, "_ARMED", None)
    assert sag.staged_all_gather(RANKS, torch.zeros(64, 256), -1) is None


@pytest.mark.parametrize("dim", [0, 1, -1, -2])
@pytest.mark.parametrize(
    "shape, dtype",
    [((64, 256), torch.bfloat16), ((64, 2), torch.float32), ((16, 3), torch.int32)],
)
def test_armed_matches_the_concat_all_gather(armed, dim, shape, dtype):
    x = torch.arange(shape[0] * shape[1]).reshape(shape).to(dtype)
    want = torch.cat([x + r for r in range(N)], dim=dim)
    got = sag.staged_all_gather(RANKS, x, dim)
    assert got is not None and torch.equal(got, want)
    assert armed.calls == 1


@pytest.mark.parametrize(
    "ranks, x",
    [
        pytest.param(RANKS, torch.zeros(64, 8192, dtype=torch.bfloat16), id="wide"),
        pytest.param(RANKS, torch.zeros(64, 512, dtype=torch.bfloat16), id="1KiB"),
        pytest.param(RANKS, torch.zeros(64, 2, 2), id="not_2d"),
        pytest.param(RANKS, torch.zeros(64, 2, dtype=torch.float16), id="dtype"),
        pytest.param(tuple(range(8)), torch.zeros(64, 2), id="other_group"),
    ],
)
def test_ineligible_calls_decline(armed, ranks, x):
    assert sag.staged_all_gather(ranks, x, -1) is None
    assert armed.calls == 0


@pytest.mark.parametrize(
    "num_bytes, tile",
    [
        (64 * 256 * 2, (2, 8192)),  # a column-parallel decode output
        (64 * 2 * 4, (2, 128)),  # argmax pairs of 64 rows
        (128 * 256 * 2, None),  # past MAX_BLOCK_BYTES
        (8 * 2 * 4, None),  # under one 128-lane tile row pair
        (3 * 2 * 4 * 128 + 8, None),
        (0, None),  # no rows
    ],
)
def test_staged_tile(num_bytes, tile):
    assert sag.staged_tile(num_bytes) == tile


@pytest.mark.parametrize(
    "shape, dtype",
    [
        ((64, 256), "bfloat16"),
        ((64, 2), "float32"),
        ((64, 2), "int32"),
        ((8, 2), "float32"),  # XLA's all-gather
        ((128, 256), "bfloat16"),  # XLA's all-gather
    ],
)
def test_gather_local_moves_every_block_bit_for_bit(monkeypatch, shape, dtype):
    """The body bitcasts a block to the kernel's bf16 tile and back; with the
    kernel replaced by XLA's all-gather of that tile, every rank gets every
    block as XLA's all-gather of the block would give it, NaN bit patterns
    included."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax import lax

    from vllm_torchtpu.kernels.collectives import staged_tp32

    calls = []

    def fake_kernel(block, row, qs):
        calls.append(block.shape)
        assert block.dtype == jnp.bfloat16
        return lax.all_gather(block, "ep")

    monkeypatch.setattr(staged_tp32, "all_gather", fake_kernel)
    qs = tuple(range(N))
    local = sag.gather_local("ep", np.zeros((N, 64), np.int32), qs)
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2**16 if dtype == "bfloat16" else 2**32, (N, *shape))
    as_uint = np.uint16 if dtype == "bfloat16" else np.uint32
    xs = lax.bitcast_convert_type(jnp.asarray(bits.astype(as_uint)), jnp.dtype(dtype))
    ranks = jnp.arange(N, dtype=jnp.int32)[:, None]

    got = jax.vmap(local, axis_name="ep")(xs, ranks)
    want = jax.vmap(lambda x: lax.all_gather(x, "ep"), axis_name="ep")(xs)

    staged = sag.staged_tile(int(np.prod(shape)) * jnp.dtype(dtype).itemsize)
    assert bool(calls) == (staged is not None)
    assert got.shape == want.shape == (N, N, *shape)
    assert np.array_equal(
        np.asarray(lax.bitcast_convert_type(got, as_uint)),
        np.asarray(lax.bitcast_convert_type(want, as_uint)),
    )


def _slice_devices():
    return [
        SimpleNamespace(
            id=i, coords=((i // 2) % 2, (i // 4) % 2, i // 8), core_on_chip=i % 2
        )
        for i in range(N)
    ]


def _arm(*, flag=True, world_reason=None, devices=None, index=3, selftest=True):
    """prebuild_staged_all_gather with the groups, the mesh and the op stubbed;
    returns (armed, ops built)."""
    built = []
    mesh = SimpleNamespace(size=N)
    tp = SimpleNamespace(ranks=list(RANKS), rank_in_group=3)
    with (
        patch.object(sag, "_DONE", False),
        patch.object(sag, "_ARMED", None),
        patch.object(envs, "TPU_STAGED_TP32_COLLECTIVES", flag),
        patch.object(sar, "_unsupported_world_reason", return_value=world_reason),
        patch.object(hier_reduce_scatter, "_agreed_reason", side_effect=lambda r: r),
        patch.object(hier_reduce_scatter, "_gather_reasons", side_effect=lambda r: [r]),
        patch.object(ep_mesh, "build_ep_mesh", return_value=mesh),
        patch.object(ep_mesh, "ep_mesh_index", return_value=index),
        patch.object(
            ep_mesh,
            "mesh_device_attributes",
            return_value=_slice_devices() if devices is None else devices,
        ),
        patch.object(sag, "_build_op", side_effect=lambda *a: built.append(a) or "op"),
        patch.object(sag, "_selftest", return_value=selftest),
        patch("vllm.distributed.parallel_state.get_tp_group", return_value=tp),
    ):
        return sag.prebuild_staged_all_gather(torch.device("cpu")), built


def test_arms_on_a_2x2x4_slice_in_rank_order():
    armed, built = _arm()
    assert armed and len(built) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param(dict(flag=False), id="flag_off"),
        pytest.param(dict(world_reason="the EP ranks differ"), id="world"),
        pytest.param(dict(devices=_slice_devices()[:16]), id="not_2x2x4"),
        pytest.param(dict(index=5), id="mesh_not_in_rank_order"),
    ],
)
def test_declines(kwargs):
    armed, built = _arm(**kwargs)
    assert not armed and not built


def test_a_failed_selftest_raises():
    with pytest.raises(RuntimeError, match="self-test failed"):
        _arm(selftest=False)
