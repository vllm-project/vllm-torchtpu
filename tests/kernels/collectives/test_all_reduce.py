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
"""The Pallas collectives: their checks (`collective_checks.py`) on 8
interpreted CPU devices and on 8 TPU chips, their split helpers, VMEM
admission and cost estimates.
"""

import functools
import os
import pathlib
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from tests.kernels.collectives import collective_checks
from tests.utils.cost_estimates import kernel_cost_estimates
from vllm_torchtpu.kernels import dense_matmul
from vllm_torchtpu.kernels.collectives import all_reduce

_CHECKS = pathlib.Path(__file__).with_name("collective_checks.py")


def _run_on_cpu_devices(check: str) -> None:
    """`collective_checks.py CHECK` on 8 interpreted CPU devices, in a
    subprocess: the CPU device count is fixed when JAX starts, and the rest
    of the session expects one CPU device."""
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=8",
    }
    result = subprocess.run(
        [sys.executable, str(_CHECKS), check, "--interpret"],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stderr[-4000:]


@pytest.mark.timeout(900)
@pytest.mark.parametrize("check", sorted(collective_checks.CHECKS))
def test_collectives_match_the_sum_on_cpu_devices(check):
    """The one- and two-shot all-reduce and the fused matmul bit for bit;
    the ring all-reduce, reduce-scatter, all-gather with riders,
    `take_ring_rows` and the producing reduce-scatter
    (`collective_checks.check_rows`)."""
    _run_on_cpu_devices(check)


@pytest.mark.multichip
@pytest.mark.parametrize("check", sorted(collective_checks.CHECKS))
def test_collectives_match_the_sum_on_tpu_chips(check):
    """The same checks compiled, on 8 TPU chips: real DMAs and semaphores."""
    devices = jax.devices()
    if len(devices) < 8 or devices[0].platform != "tpu":
        pytest.skip("needs 8 TPU chips")
    mesh = Mesh(np.array(devices[:8]), ("x",))
    collective_checks.CHECKS[check](mesh, interpret=False)


@pytest.mark.parametrize("n", [3, 5, 6, 7, 8])
def test_splits_cover_every_device(n):
    """A two-shot grid has `n` blocks and a ring layout `2n`, each tile
    aligned, for device counts that are not powers of two too."""
    for rows in (16, 32, 48, 64, 96, 112, 224, 256):
        for cols in (128, 256, 384, 640, 768, 896, 1024):
            split = all_reduce.two_shot_split(rows, cols, n)
            if split is not None:
                row_splits, col_splits = split
                assert row_splits * col_splits == n
                assert rows % (row_splits * 16) == 0
                assert cols % (col_splits * 128) == 0
            layout = all_reduce.ring_layout(rows, cols, n)
            if layout is not None:
                row_splits, col_splits, *_ = layout
                assert row_splits * col_splits == 2 * n
                assert rows % (row_splits * 16) == 0
                assert cols % (col_splits * 128) == 0
    # Before: (2, 2) for 5 devices, and (4, 3) for 7 devices' 14 blocks.
    assert all_reduce.two_shot_split(32, 256, 5) is None
    assert all_reduce.ring_layout(64, 384, 7) is None


def test_ring_reduce_scatter_refuses_what_its_vmem_cannot_hold():
    """[4096, 3072] bf16 on 8 devices needs 66 MiB with its receive and sum
    buffers, over a v6e's 48 MiB ring budget."""
    if jax.default_backend() == "tpu":
        pytest.skip("plans with a v6e's VMEM off a TPU")
    x = jax.ShapeDtypeStruct((4096, 3072), jnp.bfloat16)
    with pytest.raises(ValueError, match="needs 66.0 MiB of VMEM"):
        all_reduce.reduce_scatter_ring_shard(
            x, "x", 8, ring=collective_checks.RING, collective_id=0, interpret=True
        )


@pytest.mark.parametrize(
    "rider, match",
    [
        # 16-row blocks of int8: half a tile (it halted a v6e core).
        (jax.ShapeDtypeStruct((32, 128), jnp.int8), "whole tiles of 32 rows"),
        (jax.ShapeDtypeStruct((32, 128, 1), jnp.int32), r"\[rows, C\]"),
        (jax.ShapeDtypeStruct((32, 96), jnp.int32), "not lane aligned"),
    ],
)
def test_ring_gather_refuses_riders_it_cannot_move(rider, match):
    x = jax.ShapeDtypeStruct((32, 384), jnp.bfloat16)
    with pytest.raises(ValueError, match=match):
        all_reduce.all_gather_ring_shard(
            x, "x", 8, ring=collective_checks.RING, collective_id=0, rider=rider
        )


def test_hy4_gated_output_scatter_fits_half_a_v6e_vmem():
    """Hy4-Flash's gated output producing the ring reduce-scatter at 2,048
    tokens, 8 heads per device: 26 MiB of weights, 8 MiB of scratch and
    24 MiB of ring and production buffers, within the kernel's 64 MiB limit
    on a v6e and over a v7x's 32 MiB."""
    tokens, heads, latent, v_dim, hidden, rows = 2048, 8, 512, 256, 3072, 256

    def a(*shape):
        return jax.ShapeDtypeStruct(shape, jnp.bfloat16)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    operands = (
        a(tokens, heads, latent),
        a(tokens, hidden),
        a(heads, latent, v_dim),
        a(heads * v_dim, hidden),
        a(hidden, heads * v_dim),
    )
    scratch = [
        pltpu.VMEM((rows, heads, latent), jnp.bfloat16),
        pltpu.VMEM((rows, heads, latent), jnp.bfloat16),
        pltpu.VMEM((rows, hidden), jnp.bfloat16),
        pltpu.VMEM((rows, hidden), jnp.bfloat16),
        pltpu.VMEM((rows, heads * v_dim), jnp.bfloat16),
        pltpu.SemaphoreType.DMA((2, 2, 2)),
    ]
    need = all_reduce.produce_scatter_vmem_bytes(
        operands, (hbm, hbm, vmem, vmem, vmem), a(tokens, hidden), 8, 1, scratch
    )
    assert need == (26 + 8 + 24) * 2**20
    assert 32 * 2**20 < need <= 64 * 2**20


@pytest.mark.parametrize(
    "device_kind, expected",
    [("TPU v6 lite", 48 * 1024 * 1024), ("TPU7x", 24 * 1024 * 1024)],
)
def test_ring_vmem_budget_follows_the_chip(device_kind, expected):
    """3/8 of the chip's VMEM: 48 MiB of a v6e's 128 MiB, 24 MiB of a 7x's
    64 MiB. A host with no TPU plans with a v6e's VMEM."""
    tpu = AbstractDevice(device_kind, 1, "tpu")
    mesh = AbstractMesh((), (), (), abstract_device=tpu)
    with jax.sharding.use_abstract_mesh(mesh):
        assert all_reduce.ring_vmem_budget() == expected
        # The default budget is the chip's: [1024, 15360] bf16 on 8 devices
        # needs 82.5 MiB of buffers unsplit.
        assert all_reduce.ring_chunks(1024, 15360, 8, 2) == all_reduce.ring_chunks(
            1024, 15360, 8, 2, expected
        )
    if jax.default_backend() != "tpu":
        assert all_reduce.ring_vmem_budget() == 48 * 1024 * 1024


@pytest.mark.parametrize(
    ("kernel", "name", "sends", "summed", "reads"),
    [
        # The whole tensor to each of the 7 others, all of it summed.
        (dict(oneshot=True), "all_reduce_oneshot", 7, 1, 8),
        # 7/8 of it out to scatter and again to gather, 1/8 of it summed.
        (dict(oneshot=False), "all_reduce_twoshot", 7 / 4, 1 / 8, 1),
        (dict(ring=(0, 2, 4, 6, 7, 5, 3, 1)), "all_reduce_ring", 7 / 4, 1 / 8, 1),
    ],
)
def test_all_reduce_estimates_its_sends(kernel, name, sends, summed, reads):
    """Lowered for 8 TPU chips on any backend: an abstract mesh."""
    n, rows, cols = 8, 16, 2048
    fn = all_reduce.all_reduce_shard if "oneshot" in kernel else None
    fn = functools.partial(
        fn or all_reduce.all_reduce_ring_shard,
        axis_name="x",
        num_devices=n,
        collective_id=0,
        **kernel,
    )
    tpu = AbstractDevice("TPU v6 lite", n, "tpu")
    mesh = AbstractMesh((n,), ("x",), abstract_device=tpu)
    x = jax.ShapeDtypeStruct(
        (n * rows, cols), jnp.bfloat16, sharding=NamedSharding(mesh, P("x"))
    )
    run = jax.shard_map(
        fn, mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False
    )
    got = kernel_cost_estimates(run, x, mesh=mesh)[name]
    size = rows * cols  # one device's tensor
    assert got["flops"] == round((n - 1) * summed * size)
    assert got["remote_bytes_transferred"] == round(sends * 2 * size)
    assert got["bytes_accessed"] == (reads + 1) * 2 * size


def test_matmul_all_reduce_estimates_its_matmul_and_sends():
    """Lowered for 8 TPU chips on any backend: an abstract mesh."""
    n, rows, k, cols = 8, 16, 256, 2048
    tpu = AbstractDevice("TPU v6 lite", n, "tpu")
    mesh = AbstractMesh((n,), ("x",), abstract_device=tpu)

    def operand(shape, spec):
        return jax.ShapeDtypeStruct(
            shape, jnp.bfloat16, sharding=NamedSharding(mesh, spec)
        )

    run = jax.shard_map(
        functools.partial(
            all_reduce.matmul_all_reduce_shard,
            axis_name="x",
            num_devices=n,
            collective_id=0,
        ),
        mesh=mesh,
        in_specs=(P("x"), P(), P("x")),
        out_specs=P("x"),
        check_vma=False,
    )
    args = (
        operand((n * rows, k), P("x")),
        operand((cols, k), P()),
        operand((n * rows, cols), P("x")),
    )
    got = kernel_cost_estimates(run, *args, mesh=mesh)["matmul_all_reduce_twoshot"]
    size = rows * cols  # one device's product
    # The matmul and the addend, then 1/8 of the product summed 8 ways.
    assert got["flops"] == 2 * rows * k * cols + size + (n - 1) * size // n
    assert got["remote_bytes_transferred"] == 2 * (n - 1) * 2 * size // n
    assert got["bytes_accessed"] == 2 * (rows * k + cols * k + 2 * size)


@pytest.mark.multichip
@pytest.mark.parametrize("rows", [16, 128])
def test_matmul_all_reduce_matches_the_matmul_then_the_all_reduce(rows):
    """On 8 TPU chips, bit for bit what `dense_matmul` with the addend and
    then `all_reduce_shard` give."""
    devices = jax.devices()
    if len(devices) < 8 or devices[0].platform != "tpu":
        pytest.skip("needs 8 TPU chips")
    n, k, cols = 8, 1536, 3072
    mesh = Mesh(np.array(devices[:n]), ("x",))
    keys = jax.random.split(jax.random.key(0), 3)
    x = jax.random.normal(keys[0], (n * rows, k), jnp.bfloat16)
    w = jax.random.normal(keys[1], (cols, k), jnp.bfloat16) / 32
    addend = jax.random.normal(keys[2], (n * rows, cols), jnp.bfloat16)
    common = dict(axis_name="x", num_devices=n, collective_id=0)

    def separate(x, w, addend):
        product = dense_matmul.dense_matmul(x, w, addend)
        return all_reduce.all_reduce_shard(product, oneshot=False, **common)

    def fused(x, w, addend):
        return all_reduce.matmul_all_reduce_shard(x, w, addend, **common)

    def run(fn):
        mapped = jax.shard_map(
            fn,
            mesh=mesh,
            in_specs=(P("x"), P(), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
        return np.asarray(jax.jit(mapped)(x, w, addend).astype(jnp.float32))

    want = run(separate)
    np.testing.assert_array_equal(run(fused), want)
