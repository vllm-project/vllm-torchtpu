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
"""TPU test of the fused gated MLA output against the unfused math.

The reference is the PyTorch path's sequence of XLA ops on the same weight
layouts. Only the matmuls' accumulation order differs, so the output may
differ from it by the bf16 rounding of an intermediate.
"""

import os
import pathlib
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from tests.utils.cost_estimates import kernel_cost_estimates
from tests.utils.interpret import v6e_device, v6e_mesh
from vllm_torchtpu.kernels.collectives import all_reduce
from vllm_torchtpu.kernels.mla import gated_output

HIDDEN, LATENT, V_DIM = 3072, 512, 256


def _over_a_quarter_of_vmem(heads: int) -> bool:
    """Whether `heads` heads' weights exceed the quarter of the chip's VMEM
    the kernels keep them in: 8 heads (26 MiB) on a v7x's 64 MiB."""
    weights = 2 * heads * V_DIM * (LATENT + 2 * HIDDEN)
    return weights > pltpu.get_tpu_info().vmem_capacity_bytes // 4


@jax.jit
def _reference(attn, x, w_uv, w_gate, w_o):
    v = jnp.einsum("thl,hlv->thv", attn, w_uv, preferred_element_type=jnp.float32)
    v = v.astype(jnp.bfloat16).reshape(attn.shape[0], -1)
    gate = jnp.dot(x, w_gate.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    y = v.astype(jnp.float32) * jax.nn.sigmoid(gate.astype(jnp.float32))
    out = jnp.dot(y.astype(jnp.bfloat16), w_o.T, preferred_element_type=jnp.float32)
    return out.astype(jnp.bfloat16)


@pytest.mark.parametrize(
    "num_tokens, heads",
    [
        (8, 4),  # the fewest tokens
        (16, 8),  # decode, sliding-window layer heads
        (16, 4),  # decode, DSA layer heads
        (600, 4),  # a partial last token block
        (512, 8),  # two whole token blocks
    ],
)
@pytest.mark.tpu_test
def test_mla_gated_output_matches_unfused_math(num_tokens, heads):
    rng = np.random.default_rng(num_tokens + heads)

    def array(*shape, scale=1.0):
        return jnp.asarray(rng.standard_normal(shape) * scale, jnp.bfloat16)

    args = (
        array(num_tokens, heads, LATENT),
        array(num_tokens, HIDDEN),
        array(heads, LATENT, V_DIM, scale=LATENT**-0.5),
        array(heads * V_DIM, HIDDEN, scale=HIDDEN**-0.5),
        array(HIDDEN, heads * V_DIM, scale=(heads * V_DIM) ** -0.5),
    )
    if _over_a_quarter_of_vmem(heads):
        with pytest.raises(NotImplementedError, match="keeps its weights in VMEM"):
            gated_output.mla_gated_output(*args)
        return
    got = np.asarray(gated_output.mla_gated_output(*args), np.float32)
    want = np.asarray(_reference(*args), np.float32)
    assert got.shape == want.shape
    # Two to four bf16 ulps of the largest value: an intermediate rounded the
    # other way, carried through o_proj.
    tol = 2.0**-6 * np.abs(want).max()
    np.testing.assert_allclose(got, want, rtol=0, atol=tol)
    assert np.mean(got == want) > 0.3, "too few bit-exact values"


def test_mla_gated_output_rejects_ragged_token_counts():
    # `_check` raises before any chip query.
    args = (
        jnp.zeros((12, 4, LATENT), jnp.bfloat16),
        jnp.zeros((12, HIDDEN), jnp.bfloat16),
        jnp.zeros((4, LATENT, V_DIM), jnp.bfloat16),
        jnp.zeros((4 * V_DIM, HIDDEN), jnp.bfloat16),
        jnp.zeros((HIDDEN, 4 * V_DIM), jnp.bfloat16),
    )
    with pytest.raises(NotImplementedError, match="multiple of 8 tokens"):
        gated_output.mla_gated_output(*args)


def test_mla_gated_output_estimates_w_uv_twice_per_head_pair():
    """Lowered for a v6e on any host."""
    heads, tokens = 8, 16
    width = heads * V_DIM
    args = (
        jax.ShapeDtypeStruct((tokens, heads, LATENT), jnp.bfloat16),
        jax.ShapeDtypeStruct((tokens, HIDDEN), jnp.bfloat16),
        jax.ShapeDtypeStruct((heads, LATENT, V_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct((width, HIDDEN), jnp.bfloat16),
        jax.ShapeDtypeStruct((HIDDEN, width), jnp.bfloat16),
    )
    with v6e_device():
        got = kernel_cost_estimates(
            gated_output.mla_gated_output, *args, mesh=v6e_mesh()
        )
    values = tokens * width
    assert got["mla_gated_output"] == {
        "flops": 2 * 2 * values * LATENT + 2 * 2 * values * HIDDEN + values,
        "transcendentals": values,
        "bytes_accessed": 2
        * (tokens * heads * LATENT + 2 * tokens * HIDDEN + heads * LATENT * V_DIM)
        + 2 * 2 * width * HIDDEN,
        "remote_bytes_transferred": 0,
    }


def _stacked_args(n, num_tokens, heads, seed):
    """Each of `n` chips' arguments, stacked along their first dimension."""
    rng = np.random.default_rng(seed)

    def array(*shape, scale=1.0):
        return jnp.asarray(rng.standard_normal(shape) * scale, jnp.bfloat16)

    width = heads * V_DIM
    return (
        array(n * num_tokens, heads, LATENT),
        array(n * num_tokens, HIDDEN),
        array(n * heads, LATENT, V_DIM, scale=LATENT**-0.5),
        array(n * width, HIDDEN, scale=HIDDEN**-0.5),
        array(n * HIDDEN, width, scale=width**-0.5),
    )


@pytest.mark.multichip
@pytest.mark.parametrize(
    "num_tokens, heads",
    [
        (16, 8),  # decode, sliding-window layer heads
        (16, 4),  # decode, DSA layer heads
        (128, 8),  # the most tokens the two-shot reduces
    ],
)
def test_all_reduced_output_matches_the_output_then_the_all_reduce(num_tokens, heads):
    """On 8 chips, bit for bit what `mla_gated_output` and then the
    two-shot `all_reduce_shard` give."""
    n = 8
    devices = jax.devices()
    if len(devices) < n:
        pytest.skip(f"needs {n} chips, have {len(devices)}")
    if _over_a_quarter_of_vmem(heads):
        pytest.skip(f"{heads} heads' weights don't fit this chip's VMEM")
    mesh = Mesh(np.array(devices[:n]), ("x",))
    common = dict(axis_name="x", num_devices=n, collective_id=0)

    def separate(*args):
        out = gated_output.mla_gated_output(*args)
        return all_reduce.all_reduce_shard(out, oneshot=False, **common)

    def fused(*args):
        return gated_output.mla_gated_output_all_reduce_shard(*args, **common)

    args = _stacked_args(n, num_tokens, heads, seed=num_tokens + heads)

    def run(fn):
        mapped = jax.shard_map(
            fn, mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False
        )
        return np.asarray(jax.jit(mapped)(*args), np.float32)

    np.testing.assert_array_equal(run(fused), run(separate))


@pytest.mark.multichip
@pytest.mark.parametrize(
    "num_tokens, heads, group",
    [
        (512, 8, None),  # 32-row blocks, four ring steps' rows at a time
        (1024, 8, None),  # sliding-window layer heads, two steps at a time
        (1024, 4, None),  # DSA layer heads
        (1024, 8, 1),  # one step's rows at a time
    ],
)
def test_reduce_scattered_output_matches_the_output_then_the_ring(
    num_tokens, heads, group
):
    """On 8 chips, bit for bit what `mla_gated_output` and then the ring
    `reduce_scatter_ring_shard` give."""
    n = 8
    devices = jax.devices()
    if len(devices) < n:
        pytest.skip(f"needs {n} chips, have {len(devices)}")
    if _over_a_quarter_of_vmem(heads):
        pytest.skip(f"{heads} heads' weights don't fit this chip's VMEM")
    mesh = Mesh(np.array(devices[:n]), ("x",))
    common = dict(axis_name="x", num_devices=n, ring=(0, 2, 4, 6, 7, 5, 3, 1))

    def separate(*args):
        out = gated_output.mla_gated_output(*args)
        return all_reduce.reduce_scatter_ring_shard(out, collective_id=0, **common)

    def fused(*args):
        return gated_output.mla_gated_output_reduce_scatter_shard(
            *args, collective_id=1, group=group, **common
        )

    args = _stacked_args(n, num_tokens, heads, seed=num_tokens * heads)

    def run(fn):
        mapped = jax.shard_map(
            fn, mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False
        )
        return np.asarray(jax.jit(mapped)(*args), np.float32)

    np.testing.assert_array_equal(run(fused), run(separate))


def test_all_reduced_output_estimates_the_output_and_its_sends():
    """Lowered for an abstract mesh of 8 chips."""
    n, heads, tokens = 8, 8, 16
    tpu = AbstractDevice("TPU v6 lite", n, "tpu")
    mesh = AbstractMesh((n,), ("x",), abstract_device=tpu)
    args = tuple(
        jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=NamedSharding(mesh, P("x")))
        for a in _stacked_args(n, tokens, heads, seed=0)
    )
    run = jax.shard_map(
        lambda *a: gated_output.mla_gated_output_all_reduce_shard(
            *a, axis_name="x", num_devices=n, collective_id=0
        ),
        mesh=mesh,
        in_specs=P("x"),
        out_specs=P("x"),
        check_vma=False,
    )
    got = kernel_cost_estimates(run, *args, mesh=mesh)
    width = heads * V_DIM
    values = tokens * width
    size = tokens * HIDDEN  # one chip's output
    assert got["mla_gated_output_all_reduce_twoshot"] == {
        # The output, then 1/8 of it summed 8 ways.
        "flops": 2 * 2 * values * LATENT
        + 2 * 2 * values * HIDDEN
        + values
        + (n - 1) * size // n,
        "transcendentals": values,
        "bytes_accessed": 2
        * (tokens * heads * LATENT + 2 * tokens * HIDDEN + heads * LATENT * V_DIM)
        + 2 * 2 * width * HIDDEN,
        # 7/8 of it out to scatter and again to gather.
        "remote_bytes_transferred": 2 * (n - 1) * 2 * size // n,
    }


def _shapes(num_tokens, heads):
    width = heads * V_DIM
    return (
        jax.ShapeDtypeStruct((num_tokens, heads, LATENT), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_tokens, HIDDEN), jnp.bfloat16),
        jax.ShapeDtypeStruct((heads, LATENT, V_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct((width, HIDDEN), jnp.bfloat16),
        jax.ShapeDtypeStruct((HIDDEN, width), jnp.bfloat16),
    )


def test_mla_gated_output_rejects_weights_over_a_quarter_of_vmem():
    """16 heads' weights take 52 MiB, over a quarter of a v6e's VMEM."""
    with (
        v6e_device(),
        pytest.raises(NotImplementedError, match="keeps its weights in VMEM"),
    ):
        jax.eval_shape(gated_output.mla_gated_output, *_shapes(16, 16))


def test_mla_gated_output_halves_its_block_until_it_fits():
    """Hy4-Flash's 8 heads keep 256-token blocks on a v6e; 4 heads take 128
    on a v7x, whose 24 MiB limit holds 13 MiB of weights and 25.5 MiB with
    256-token blocks."""

    def block(heads, vmem_mib):
        return gated_output.output_block(
            2048,
            heads,
            LATENT,
            HIDDEN,
            V_DIM,
            block_tokens=256,
            vmem_capacity=vmem_mib * 2**20,
        )

    assert block(8, 128) == 256
    assert block(4, 64) == 128
    assert block(4, 48) == 64


def test_all_reduced_output_rejects_steps_its_vmem_cannot_hold():
    """2,048 tokens of 8 heads need 127.5 MiB in one block, over 3/8 of a
    v6e's VMEM; the 128 the two-shot reduces in Hy4-Flash take 32.3 MiB."""
    with v6e_device(), pytest.raises(NotImplementedError, match="127.5 MiB"):
        gated_output.mla_gated_output_all_reduce_shard(
            *_shapes(2048, 8), axis_name="x", num_devices=8, collective_id=0
        )


def test_reduce_scattered_output_rejects_unsplittable_and_oversized_steps():
    """128 tokens don't split into 16 tile-aligned ring blocks; 4,096 tokens
    of 8 heads need more than half a v6e's VMEM even one ring step's rows
    at a time."""
    common = dict(
        axis_name="x", num_devices=8, ring=(0, 2, 4, 6, 7, 5, 3, 1), collective_id=0
    )
    with v6e_device():
        with pytest.raises(ValueError, match="cannot split 128 rows"):
            gated_output.mla_gated_output_reduce_scatter_shard(
                *_shapes(128, 8), **common
            )
        with pytest.raises(NotImplementedError, match="over half the chip"):
            gated_output.mla_gated_output_reduce_scatter_shard(
                *_shapes(4096, 8), **common
            )
        with pytest.raises(ValueError, match="group must divide the ring's 8"):
            gated_output.mla_gated_output_reduce_scatter_shard(
                *_shapes(1024, 8), group=3, **common
            )


def test_ring_group_stays_a_divisor_of_the_ring():
    """Fewer ring steps at a time keep dividing the ring: 5 devices that fit
    2 steps take 1, 6 devices that fit 4 take 3."""

    def fits_up_to(limit):
        return lambda group: group <= limit

    assert gated_output._ring_group(5, 5, fits_up_to(2)) == 1
    assert gated_output._ring_group(6, 4, fits_up_to(4)) == 3
    assert gated_output._ring_group(8, 4, fits_up_to(2)) == 2
    assert gated_output._ring_group(8, 16, fits_up_to(8)) == 8


@pytest.mark.timeout(900)
def test_reduce_scattered_output_matches_the_sum_on_cpu_devices():
    """The ring variant in the Pallas interpreter on 8 CPU devices, at small
    shapes, against the float32 sum of every device's unfused output
    (`gated_output_checks.py`, in a subprocess: the CPU device count is
    fixed when JAX starts)."""
    script = pathlib.Path(__file__).with_name("gated_output_checks.py")
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=8",
    }
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stderr[-4000:]
