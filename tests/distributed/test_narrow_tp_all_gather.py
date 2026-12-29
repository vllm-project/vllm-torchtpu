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
"""Tests for arming and dispatching narrow TP all-gathers on axis_all_gather."""

import functools
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.distributed import narrow_tp_all_gather as ntag

N = 8
RANKS = tuple(range(N))

BITWISE_CASES = (
    ((64, 256), "bfloat16"),
    ((64, 2), "float32"),
    ((128, 2), "float32"),
    ((64, 2), "int32"),
    ((128, 2), "int32"),
    ((8, 2), "float32"),  # XLA's all-gather fallback
    ((128, 256), "bfloat16"),  # XLA's all-gather fallback
)

UINT16_CASES = (
    ((64, 256), "bfloat16"),
    ((64, 2), "float32"),
    ((128, 2), "float32"),
    ((64, 2), "int32"),
    ((128, 2), "int32"),
)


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
        ntag, "_ARMED", ntag._Armed(op=op, ranks=RANKS, rank=torch.zeros(1))
    )
    return op


def test_not_armed_declines(monkeypatch):
    monkeypatch.setattr(ntag, "_ARMED", None)
    assert ntag.narrow_tp_all_gather(RANKS, torch.zeros(64, 256), -1) is None


def test_collective_id():
    assert ntag.COLLECTIVE_ID == 26


@pytest.mark.parametrize("dim", [0, 1, -1, -2])
@pytest.mark.parametrize(
    "shape, dtype",
    [((64, 256), torch.bfloat16), ((64, 2), torch.float32), ((16, 3), torch.int32)],
)
def test_armed_matches_the_concat_all_gather(armed, dim, shape, dtype):
    x = torch.arange(shape[0] * shape[1]).reshape(shape).to(dtype)
    want = torch.cat([x + r for r in range(N)], dim=dim)
    got = ntag.narrow_tp_all_gather(RANKS, x, dim)
    assert got is not None and torch.equal(got, want)
    assert armed.calls == 1


@pytest.mark.parametrize(
    "ranks, x",
    [
        pytest.param(RANKS, torch.zeros(64, 8192, dtype=torch.bfloat16), id="wide"),
        pytest.param(RANKS, torch.zeros(64, 512, dtype=torch.bfloat16), id="1KiB"),
        pytest.param(RANKS, torch.zeros(64, 2, 2), id="not_2d"),
        pytest.param(RANKS, torch.zeros(64, 2, dtype=torch.float16), id="dtype"),
        pytest.param(tuple(range(4)), torch.zeros(64, 2), id="other_group"),
    ],
)
def test_ineligible_calls_decline(armed, ranks, x):
    assert ntag.narrow_tp_all_gather(ranks, x, -1) is None
    assert armed.calls == 0


@pytest.mark.parametrize(
    "num_bytes, tile",
    [
        (64 * 256 * 2, (2, 8192)),  # column-parallel decode output
        (64 * 2 * 4, (2, 128)),  # argmax pairs of 64 rows
        (128 * 256 * 2, None),  # past MAX_BLOCK_BYTES
        (8 * 2 * 4, None),  # under 512 bytes
        (3 * 2 * 4 * 128 + 8, None),  # unaligned
        (0, None),  # empty
    ],
)
def test_staged_tile(num_bytes, tile):
    assert ntag.staged_tile(num_bytes) == tile


def _interpret_worker() -> dict[str, dict[str, bool]]:
    """Runs all 8-device CPU interpret checks in this process (XLA_FLAGS must
    already be set to 8 host CPU devices before JAX initializes)."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = jax.devices("cpu")
    assert len(devices) >= N, f"expected >= {N} CPU devices, got {len(devices)}"
    mesh = Mesh(np.asarray(devices[:N]), ("d",))

    def _run_bitwise(shape: tuple[int, int], dtype: str) -> bool:
        torch_dtype = getattr(torch, dtype)
        raw_bits = ntag._selftest_bits(N, shape[0], shape[1], torch_dtype)
        if dtype == "bfloat16":
            data = raw_bits.view(np.int16)
            view_dt = np.uint16
            in_jax = jnp.asarray(data, jnp.int16).view(jnp.bfloat16)
        elif dtype == "int32":
            data = raw_bits.view(np.int32)
            view_dt = np.uint32
            in_jax = jnp.asarray(data, jnp.int32)
        else:
            data = raw_bits.view(np.float32)
            view_dt = np.uint32
            in_jax = jnp.asarray(data, jnp.float32)

        x = jax.device_put(
            in_jax.reshape(N * shape[0], shape[1]),
            NamedSharding(mesh, P("d")),
        )
        ranks = jax.device_put(
            jnp.arange(N, dtype=jnp.int32), NamedSharding(mesh, P("d"))
        )
        local = ntag.gather_local("d", interpret=True)
        got_fn = jax.jit(
            jax.shard_map(
                local,
                mesh=mesh,
                in_specs=(P("d"), P("d")),
                out_specs=P("d"),
                check_vma=False,
            )
        )
        want_fn = jax.jit(
            jax.shard_map(
                lambda a: lax.all_gather(a, "d"),
                mesh=mesh,
                in_specs=P("d"),
                out_specs=P("d"),
                check_vma=False,
            )
        )
        got = np.asarray(got_fn(x, ranks)).reshape(N, N, *shape)
        want = np.asarray(want_fn(x)).reshape(N, N, *shape)
        if got.shape != (N, N, *shape):
            return False
        return all(
            np.array_equal(got[r].view(view_dt), want[r].view(view_dt))
            for r in range(N)
        )

    def _check_uint16_staging(shape: tuple[int, int], dtype: str) -> bool:
        jnp_dtype = getattr(jnp, dtype)
        x = jax.device_put(
            jnp.zeros((N * shape[0], shape[1]), jnp_dtype), NamedSharding(mesh, P("d"))
        )
        ranks = jax.device_put(
            jnp.arange(N, dtype=jnp.int32), NamedSharding(mesh, P("d"))
        )
        local = ntag.gather_local("d", interpret=True)
        jaxpr = jax.make_jaxpr(
            jax.shard_map(
                local,
                mesh=mesh,
                in_specs=(P("d"), P("d")),
                out_specs=P("d"),
                check_vma=False,
            )
        )(x, ranks)
        text = str(jaxpr)
        return (
            "bitcast_convert_type" in text
            and "new_dtype=uint16" in text
            and ("new_dtype=bfloat16" not in text or dtype == "bfloat16")
            and "u16[2," in text
            and "out_avals=(ShapedArray(uint16<hbm>[8,2," in text
        )

    bitwise: dict[str, bool] = {}
    uint16: dict[str, bool] = {}
    with pltpu.force_tpu_interpret_mode(
        pltpu.InterpretParams(detect_races=True, on_race="warn")
    ):
        for shape, dtype in BITWISE_CASES:
            bitwise[f"{shape}:{dtype}"] = _run_bitwise(shape, dtype)
        for shape, dtype in UINT16_CASES:
            uint16[f"{shape}:{dtype}"] = _check_uint16_staging(shape, dtype)
    return {"bitwise": bitwise, "uint16": uint16}


@functools.cache
def _interpret_results() -> dict[str, dict[str, bool]]:
    """Run all 8-device interpret cases once in an isolated CPU subprocess."""
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={N}"
    proc = subprocess.run(
        [sys.executable, __file__],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line.removeprefix("RESULT "))
    raise AssertionError(
        f"worker produced no RESULT line:\n{proc.stdout}\n{proc.stderr}"
    )


@pytest.mark.parametrize("shape, dtype", BITWISE_CASES)
def test_gather_local_interpret_matches_lax_all_gather_bitwise(shape, dtype):
    """Bit-exact check on 8 virtual CPU devices using _selftest_bits patterns."""
    pytest.importorskip("jax")
    assert _interpret_results()["bitwise"][f"{shape}:{dtype}"]


@pytest.mark.parametrize("shape, dtype", UINT16_CASES)
def test_gather_local_stages_through_uint16_never_bfloat16(shape, dtype):
    pytest.importorskip("jax")
    assert _interpret_results()["uint16"][f"{shape}:{dtype}"]


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "shape, dtype",
    [
        ((64, 2), "int32"),
        ((128, 2), "int32"),
        ((64, 2), "float32"),
        ((128, 2), "float32"),
        ((64, 256), "bfloat16"),
        ((128, 256), "bfloat16"),
    ],
)
def test_gather_local_tpu_matches_lax_all_gather_bitwise(shape, dtype):
    """Run axis_all_gather with interpret=False on 2 TPU devices bit-for-bit."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = jax.devices("tpu")
    if len(devices) < 2:
        pytest.skip("need 2 TPU devices")
    n = 2
    mesh = Mesh(np.asarray(devices[:n]), ("d",))
    torch_dtype = getattr(torch, dtype)
    raw_bits = ntag._selftest_bits(n, shape[0], shape[1], torch_dtype)
    if dtype == "bfloat16":
        in_jax = jnp.asarray(raw_bits.view(np.int16), jnp.int16).view(jnp.bfloat16)
        view_dt = np.uint16
    elif dtype == "int32":
        in_jax = jnp.asarray(raw_bits.view(np.int32), jnp.int32)
        view_dt = np.uint32
    else:
        in_jax = jnp.asarray(raw_bits.view(np.float32), jnp.float32)
        view_dt = np.uint32

    x = jax.device_put(
        in_jax.reshape(n * shape[0], shape[1]), NamedSharding(mesh, P("d"))
    )
    ranks = jax.device_put(jnp.arange(n, dtype=jnp.int32), NamedSharding(mesh, P("d")))
    local = ntag.gather_local("d", interpret=False)
    got_fn = jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P("d"), P("d")),
            out_specs=P("d"),
            check_vma=False,
        )
    )
    want_fn = jax.jit(
        jax.shard_map(
            lambda a: lax.all_gather(a, "d"),
            mesh=mesh,
            in_specs=P("d"),
            out_specs=P("d"),
            check_vma=False,
        )
    )
    got = np.asarray(got_fn(x, ranks)).reshape(n, n, *shape)
    want = np.asarray(want_fn(x)).reshape(n, n, *shape)
    for r in range(n):
        np.testing.assert_array_equal(
            got[r].view(view_dt), want[r].view(view_dt), err_msg=f"rank {r}"
        )


def test_selftest_covers_subnormals_specials_and_dim_neg1():
    """Verify _selftest checks rows=64/128, subnormals, specials, and dim=-1."""
    assert (64, 2, torch.int32) in ntag._SELFTEST_CASES
    assert (128, 2, torch.int32) in ntag._SELFTEST_CASES
    assert (64, 2, torch.float32) in ntag._SELFTEST_CASES
    assert (128, 2, torch.float32) in ntag._SELFTEST_CASES

    i32_bits = ntag._selftest_bits(N, 64, 2, torch.int32)
    assert np.any((i32_bits >= 1) & (i32_bits <= 127))
    assert np.any((i32_bits >= 0x00010001) & (i32_bits <= 0x0003C9FF))
    assert np.any(i32_bits == 0x80010001)

    f32_bits = ntag._selftest_bits(N, 64, 2, torch.float32)
    for sentinel in (0x80000000, 0xFF800000, 0x7F800000, 0x00000001, 0x80000001):
        assert np.any(f32_bits == sentinel), f"missing {sentinel:#x}"
    assert np.any(
        ((f32_bits & 0x7FC00000) == 0x7FC00000) & ((f32_bits & 0x003FFFFF) != 0)
    )

    class _ExactOp:
        def __call__(self, x, rank):
            rows, cols = x.shape
            want = ntag._selftest_bits(N, rows, cols, x.dtype)
            np_in_dt = (
                np.int16
                if x.dtype == torch.bfloat16
                else (np.int32 if x.dtype == torch.int32 else np.float32)
            )
            return torch.from_numpy(want.view(np_in_dt).copy()).view(x.dtype)

    assert ntag._selftest(_ExactOp(), torch.zeros(1, dtype=torch.int32), N, 0)

    class _FlushingOp(_ExactOp):
        def __call__(self, x, rank):
            out = super().__call__(x, rank)
            if x.dtype == torch.int32:
                # Simulate bf16 subnormal FTZ on the low 16 bits.
                bits = out.view(torch.int32).numpy().view(np.uint32).copy()
                lo = bits & 0xFFFF
                bits = np.where((lo >= 1) & (lo <= 0x7F), bits & 0xFFFF0000, bits)
                return torch.from_numpy(bits.view(np.int32)).view(torch.int32)
            return out

    assert not ntag._selftest(_FlushingOp(), torch.zeros(1, dtype=torch.int32), N, 0)


@pytest.fixture
def arming(monkeypatch):
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import ep_mesh, hier_reduce_scatter

    ntag.reset()
    state = SimpleNamespace(
        tp=SimpleNamespace(world_size=N, ranks=list(RANKS), rank_in_group=0),
        ep=SimpleNamespace(world_size=N, ranks=list(RANKS)),
        mesh_index=0,
        mesh=SimpleNamespace(size=N),
        peers=[None] * N,
        selftest_ok=True,
        builds=[],
    )
    monkeypatch.setattr(ntag.envs, "TPU_PALLAS_NARROW_TP_AG", True)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: state.tp)
    monkeypatch.setattr(ep_mesh, "get_ep_group", lambda: state.ep)
    monkeypatch.setattr(ep_mesh, "ep_mesh_index", lambda: state.mesh_index)
    monkeypatch.setattr(ep_mesh, "build_ep_mesh", lambda axis_name: state.mesh)
    monkeypatch.setattr(
        hier_reduce_scatter,
        "agreed_refusal_reason",
        lambda reason: reason,
    )
    monkeypatch.setattr(
        hier_reduce_scatter,
        "_gather_reasons",
        lambda reason: list(state.peers)
        if reason is None
        else [reason] + state.peers[1:],
    )
    monkeypatch.setattr(
        ntag,
        "_build_op",
        lambda mesh, axis: state.builds.append((mesh, axis)) or _Op(),
    )
    monkeypatch.setattr(
        ntag,
        "_selftest",
        lambda op, rank, n, index: state.selftest_ok,
    )
    yield state
    ntag.reset()


def test_prebuild_refuses_when_mesh_index_differs_from_tp_rank(arming):
    arming.mesh_index = 1
    assert ntag.prebuild_narrow_tp_all_gather(torch.device("cpu")) is False
    assert ntag._ARMED is None and not arming.builds


def test_prebuild_raises_when_any_rank_fails_selftest(arming):
    arming.peers = [None] * (N - 1) + ["mesh index 7 got a wrong block"]
    with pytest.raises(RuntimeError, match="self-test failed"):
        ntag.prebuild_narrow_tp_all_gather(torch.device("cpu"))
    assert ntag._ARMED is None


def test_prebuild_arms_with_tp_ranks(arming):
    assert ntag.prebuild_narrow_tp_all_gather(torch.device("cpu")) is True
    assert ntag._ARMED is not None and ntag._ARMED.ranks == RANKS
    assert len(arming.builds) == 1
    # Cached once per process until reset().
    assert ntag.prebuild_narrow_tp_all_gather(torch.device("cpu")) is True
    assert len(arming.builds) == 1


def test_tpu_communicator_all_gather_and_destroy(monkeypatch):
    from vllm.distributed.device_communicators.base_device_communicator import (
        DeviceCommunicatorBase,
    )

    from vllm_torchtpu.distributed import tpu_communicator

    op = _Op()
    ntag.reset()
    monkeypatch.setattr(
        ntag, "_ARMED", ntag._Armed(op=op, ranks=RANKS, rank=torch.zeros(1))
    )
    monkeypatch.setattr(ntag, "_DONE", True)

    fallback_calls = []
    destroy_calls = []
    monkeypatch.setattr(
        DeviceCommunicatorBase,
        "all_gather",
        lambda self, input_, dim=-1: (
            fallback_calls.append((tuple(input_.shape), dim)) or input_
        ),
    )
    monkeypatch.setattr(
        DeviceCommunicatorBase,
        "destroy",
        lambda self: destroy_calls.append(True),
    )

    comm = object.__new__(tpu_communicator.TpuDeviceCommunicator)
    comm.ranks = list(RANKS)

    x_narrow = torch.ones(64, 256, dtype=torch.bfloat16)
    got_narrow = comm.all_gather(x_narrow, dim=-1)
    assert op.calls == 1 and not fallback_calls
    assert got_narrow.shape == (64, 256 * N)

    x_wide = torch.ones(64, 512, dtype=torch.bfloat16)
    got_wide = comm.all_gather(x_wide, dim=-1)
    assert op.calls == 1 and fallback_calls == [((64, 512), -1)]
    assert got_wide is x_wide

    comm.destroy()
    assert destroy_calls == [True]
    assert ntag._ARMED is None and ntag._DONE is False


def test_runtime_hash_includes_narrow_tp_all_gather():
    from vllm_torchtpu.compilation.tpu_compiler import _RUNTIME_CACHE_KEY_PATHS

    assert (
        "vllm_torchtpu/distributed/narrow_tp_all_gather.py" in _RUNTIME_CACHE_KEY_PATHS
    )


if __name__ == "__main__":
    print("RESULT " + json.dumps(_interpret_results_direct := _interpret_worker()))
