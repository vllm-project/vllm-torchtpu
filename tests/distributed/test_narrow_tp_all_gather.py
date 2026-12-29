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

import numpy as np
import pytest
import torch

from vllm_torchtpu.distributed import narrow_tp_all_gather as ntag

N = 8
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
        ntag, "_ARMED", ntag._Armed(op=op, ranks=RANKS, rank=torch.zeros(1))
    )
    return op


def test_not_armed_declines(monkeypatch):
    monkeypatch.setattr(ntag, "_ARMED", None)
    assert ntag.narrow_tp_all_gather(RANKS, torch.zeros(64, 256), -1) is None


def test_collective_id_isolated_from_dcp_merge():
    from vllm_torchtpu.kernels.collectives import axis_all_gather

    assert ntag.COLLECTIVE_ID != axis_all_gather.COLLECTIVE_ID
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


@pytest.mark.parametrize(
    "shape, dtype",
    [
        ((64, 256), "bfloat16"),
        ((64, 2), "float32"),
        ((128, 2), "float32"),
        ((64, 2), "int32"),
        ((128, 2), "int32"),
        ((8, 2), "float32"),  # XLA's all-gather fallback
        ((128, 256), "bfloat16"),  # XLA's all-gather fallback
    ],
)
def test_gather_local_interpret_matches_lax_all_gather_bitwise(shape, dtype):
    """Bit-exact check on 8 virtual CPU devices using _selftest_bits patterns."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = jax.devices("cpu")
    if len(devices) < N:
        pytest.skip(
            f"need {N} CPU devices "
            f"(set XLA_FLAGS=--xla_force_host_platform_device_count={N})"
        )
    mesh = Mesh(np.asarray(devices[:N]), ("d",))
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
    ranks = jax.device_put(jnp.arange(N, dtype=jnp.int32), NamedSharding(mesh, P("d")))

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
    assert got.shape == (N, N, *shape)
    for r in range(N):
        np.testing.assert_array_equal(
            got[r].view(view_dt), want[r].view(view_dt), err_msg=f"rank {r}"
        )


@pytest.mark.parametrize(
    "shape, dtype",
    [
        ((64, 256), "bfloat16"),
        ((64, 2), "float32"),
        ((128, 2), "float32"),
        ((64, 2), "int32"),
        ((128, 2), "int32"),
    ],
)
def test_gather_local_stages_through_uint16_never_bfloat16(shape, dtype):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = jax.devices("cpu")
    if len(devices) < N:
        pytest.skip(f"need {N} CPU devices")
    mesh = Mesh(np.asarray(devices[:N]), ("d",))
    jnp_dtype = getattr(jnp, dtype)
    x = jax.device_put(
        jnp.zeros((N * shape[0], shape[1]), jnp_dtype), NamedSharding(mesh, P("d"))
    )
    ranks = jax.device_put(jnp.arange(N, dtype=jnp.int32), NamedSharding(mesh, P("d")))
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
    assert "bitcast_convert_type" in text
    assert "new_dtype=uint16" in text
    assert "new_dtype=bfloat16" not in text or dtype == "bfloat16"
    # The pallas_call input tile and output HBM buffer must always be uint16.
    assert "u16[2," in text
    assert "out_avals=(ShapedArray(uint16<hbm>[8,2," in text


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
    assert np.any((f32_bits & 0x7F800000) == 0x7F800000)  # includes qNaN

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


def test_runtime_hash_includes_narrow_tp_all_gather():
    from vllm_torchtpu.compilation.tpu_compiler import _RUNTIME_CACHE_KEY_PATHS

    assert (
        "vllm_torchtpu/distributed/narrow_tp_all_gather.py" in _RUNTIME_CACHE_KEY_PATHS
    )
