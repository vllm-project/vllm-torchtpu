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
"""Hy4-Flash's TP all-reduce: which Pallas kernel takes each shape, and
the ring order it derives from the chips' coordinates."""

import itertools
import os
import subprocess
import sys

import pytest
import torch

# The chip coordinates of a v6e-8 (a 2 x 4 grid) by device id.
V6E_8 = {
    0: (0, 0, 0),
    1: (1, 0, 0),
    2: (0, 1, 0),
    3: (1, 1, 0),
    4: (0, 2, 0),
    5: (1, 2, 0),
    6: (0, 3, 0),
    7: (1, 3, 0),
}


@pytest.mark.parametrize(
    "rows, cols, kind",
    [
        # Decode: the attention output and the MoE's latent output.
        (16, 3072, "two-shot"),
        (16, 1536, "one-shot"),
        (64, 1536, "two-shot"),
        # Up to 768 KiB the two-shot beats the ring on a v6e-8.
        (128, 3072, "two-shot"),
        (256, 1536, "two-shot"),
        (256, 3072, "ring"),
        (512, 1536, "ring"),
        (1024, 3072, "ring"),
        # In ring passes of row chunks (the Engram projection at 1,024
        # tokens), more chunks than the ring takes, and a split no kernel
        # takes.
        (1024, 15360, "ring"),
        (65536, 3072, None),
        (24, 3072, None),
    ],
)
def test_kernel_for_each_shape(rows, cols, kind):
    from vllm_torchtpu.models.hy_v4_flash.all_reduce import kernel_for

    assert kernel_for(rows, cols, 8) == kind


def test_kernel_for_takes_the_ring_budget_read_at_load(monkeypatch):
    """The all-reduce runs under Dynamo, which can't trace the chip query, so
    with a budget the picker doesn't query the chip."""
    from vllm_torchtpu.kernels.collectives import all_reduce as all_reduce_kernel
    from vllm_torchtpu.models.hy_v4_flash.all_reduce import kernel_for

    budget = all_reduce_kernel.ring_vmem_budget()

    def query():
        raise AssertionError("the chip was queried")

    monkeypatch.setattr(all_reduce_kernel, "ring_vmem_budget", query)
    assert kernel_for(1024, 3072, 8, budget) == "ring"
    assert kernel_for(65536, 3072, 8, budget) is None
    # A budget too small for any chunk count leaves the tensor to vLLM.
    assert kernel_for(1024, 3072, 8, 1 << 20) is None


def _assert_ring_of_neighbours(order, coords):
    assert sorted(order) == list(range(len(coords)))
    for a, b in itertools.pairwise(order + order[:1]):
        hops = sum(abs(p - q) for p, q in zip(coords[a], coords[b], strict=True))
        assert hops == 1, (order, a, b)


@pytest.mark.parametrize(
    "mesh_devices",
    [
        tuple(range(8)),
        # The EP mesh's order on a v6e-8.
        (1, 3, 2, 0, 4, 7, 5, 6),
    ],
)
def test_ring_order_follows_the_v6e_8_links(mesh_devices):
    from vllm_torchtpu.models.hy_v4_flash.all_reduce import ring_order

    coords = [V6E_8[d] for d in mesh_devices]
    _assert_ring_of_neighbours(ring_order(coords), coords)


@pytest.mark.parametrize("shape", [(4, 2), (2, 2), (4, 4), (3, 4), (4, 3)])
def test_ring_order_on_other_grids(shape):
    from vllm_torchtpu.models.hy_v4_flash.all_reduce import ring_order

    coords = [(x, y, 0) for y in range(shape[1]) for x in range(shape[0])]
    coords = coords[1:] + coords[:1]
    _assert_ring_of_neighbours(ring_order(coords), coords)


@pytest.mark.parametrize(
    "coords",
    [
        [(0, 0, 0), (1, 0, 0), None, (1, 1, 0)],
        # A line, an odd grid and a grid with a hole have no ring of
        # neighbours; two cores of one chip share their coordinates; the
        # ring does not follow a third dimension.
        [(x, 0, 0) for x in range(4)],
        [(x, y, 0) for y in range(3) for x in range(3)],
        [(0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 1, 0)],
        [(0, 0, 0), (0, 0, 0), (1, 0, 0), (1, 0, 0)],
        [(0, 0, 0), (1, 0, 0), (0, 1, 1), (1, 1, 1)],
    ],
)
def test_ring_order_falls_back_to_mesh_order(coords):
    from vllm_torchtpu.models.hy_v4_flash.all_reduce import ring_order

    assert ring_order(coords) == tuple(range(len(coords)))


def test_all_reduce_runs_the_picked_kernel(monkeypatch):
    from vllm_torchtpu.compilation import shape_variants
    from vllm_torchtpu.models.hy_v4_flash.all_reduce import PallasAllReduce

    impl = PallasAllReduce()
    impl.size = 8
    impl._ops = {
        kind: (lambda x, kind=kind: kind) for kind in ("two-shot", "ring", "one-shot")
    }
    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: True)
    bf16 = torch.bfloat16
    assert impl.all_reduce((), torch.empty(16, 3072, dtype=bf16)) == "two-shot"
    assert impl.all_reduce((), torch.empty(16, 1536, dtype=bf16)) == "one-shot"
    assert impl.all_reduce((), torch.empty(1024, 1536, dtype=bf16)) == "ring"
    assert impl.all_reduce((), torch.empty(24, 3072, dtype=bf16)) is None
    assert impl.all_reduce((), torch.empty(16, 3072)) is None
    assert impl.all_reduce((), torch.empty(2, 16, 3072, dtype=bf16)) is None
    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: False)
    assert impl.all_reduce((), torch.empty(16, 3072, dtype=bf16)) is None


def test_matmul_all_reduce_runs_where_the_two_shot_would(monkeypatch):
    from vllm_torchtpu.compilation import shape_variants
    from vllm_torchtpu.models.hy_v4_flash.all_reduce import PallasAllReduce

    impl = PallasAllReduce()
    impl.size = 8
    impl._ops = {"matmul-two-shot": lambda x, w, addend: (x, w, addend)}
    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: True)
    bf16 = torch.bfloat16
    w = torch.empty(3072, 1536, dtype=bf16)

    def run(rows, cols=3072, dtype=bf16):
        x = torch.empty(rows, w.shape[1], dtype=dtype)
        return x, impl.matmul_all_reduce(x, w, torch.empty(rows, cols, dtype=bf16))

    x, got = run(16)
    assert got is not None and got[0] is x and got[1] is w
    assert run(128)[1] is not None
    # The ring's and the one-shot's sizes, a split no kernel takes, f32.
    assert run(256)[1] is None
    assert run(16, cols=1536)[1] is None
    assert run(24)[1] is None
    assert run(16, dtype=torch.float32)[1] is None
    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: False)
    assert run(16)[1] is None


def test_gated_output_all_reduce_runs_where_the_two_shot_would(monkeypatch):
    from vllm_torchtpu.compilation import shape_variants
    from vllm_torchtpu.models.hy_v4_flash.all_reduce import PallasAllReduce

    impl = PallasAllReduce()
    impl.size = 8
    impl._ops = {"gated-output-two-shot": lambda *args: args}
    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: True)
    bf16 = torch.bfloat16
    heads, latent, v_dim = 8, 512, 256
    weights = (
        torch.empty(heads, latent, v_dim, dtype=bf16),
        torch.empty(heads * v_dim, 3072, dtype=bf16),
        torch.empty(3072, heads * v_dim, dtype=bf16),
    )

    def run(tokens, dtype=bf16):
        attn = torch.empty(tokens, heads, latent, dtype=dtype)
        x = torch.empty(tokens, 3072, dtype=bf16)
        return impl.gated_output_all_reduce(attn, x, *weights)

    got = run(16)
    assert got is not None and got[2:] == weights
    assert run(128) is not None
    # The ring's sizes, a split no kernel takes, f32 attention.
    assert run(256) is None
    assert run(24) is None
    assert run(16, dtype=torch.float32) is None
    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: False)
    assert run(16) is None


def test_gated_output_reduce_scatter_runs_from_1024_tokens():
    from vllm_torchtpu.models.hy_v4_flash.all_reduce import PallasAllReduce

    impl = PallasAllReduce()
    impl.size = 8
    impl._ops = {"gated-output-ring-scatter": lambda *args: "scattered"}
    bf16 = torch.bfloat16
    weights = (torch.empty(8, 512, 256, dtype=bf16),) * 3

    def run(tokens):
        attn = torch.empty(tokens, 8, 512, dtype=bf16)
        x = torch.empty(tokens, 3072, dtype=bf16)
        return impl.gated_output_reduce_scatter(attn, x, *weights)

    # At 512 tokens on a v6e-8 the output kernel and then the ring are as fast.
    assert run(512) is None
    assert run(1024) == "scattered"
    assert run(2048) == "scattered"


def test_fused_all_reduces_need_the_pallas_all_reduce_installed(monkeypatch):
    from vllm_torchtpu.models.hy_v4_flash import all_reduce

    impl = all_reduce.PallasAllReduce()
    monkeypatch.setattr(impl, "matmul_all_reduce", lambda *args: "matmul")
    monkeypatch.setattr(impl, "gated_output_all_reduce", lambda *args: "output")
    matmul_args = (torch.empty(16, 1536),) * 3
    output_args = (torch.empty(16, 8, 512),) * 5
    monkeypatch.setattr(all_reduce, "model_all_reduce_impl", lambda: impl)
    assert all_reduce.matmul_all_reduce(*matmul_args) == "matmul"
    assert all_reduce.gated_output_all_reduce(*output_args) == "output"
    for other in (None, object()):
        monkeypatch.setattr(
            all_reduce, "model_all_reduce_impl", lambda other=other: other
        )
        assert all_reduce.matmul_all_reduce(*matmul_args) is None
        assert all_reduce.gated_output_all_reduce(*output_args) is None


_CHECK_OWN_ROWS = """
import functools
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, PartitionSpec as P

from vllm_torchtpu.models.hy_v4_flash.ops import all_reduce

n, rows, cols = 8, 256, 256
mesh = Mesh(np.array(jax.devices()[:n]), ("x",))
ring = (0, 2, 4, 6, 7, 5, 3, 1)
fn = functools.partial(
    all_reduce.gather_own_rows_shard,
    axis_name="x",
    num_devices=n,
    ring=ring,
    collective_id=0,
    interpret=True,
)
run = jax.jit(
    jax.shard_map(
        fn, mesh=mesh, in_specs=(P("x"), P("x")), out_specs=P("x"), check_vma=False
    )
)
# Every bit pattern, as the IndexPool's int32 words.
bits = np.random.default_rng(0).integers(0, 2**32, (n * rows, cols), dtype=np.uint32)
x = jnp.asarray(bits.view(np.int32))
height = rows // (2 * n)
want = np.empty((rows, cols), np.uint32)
for d in range(n):
    pos = ring.index(d)
    for block in ((pos + 1) % n, n + (pos - 1) % n):
        rows_of = slice(block * height, (block + 1) * height)
        want[rows_of] = bits[d * rows : (d + 1) * rows][rows_of]
for flag, expected in ((1, np.tile(want, (n, 1))), (0, bits)):
    out = run(x, jnp.full((n,), flag, jnp.int32))
    got = np.asarray(out).view(np.uint32)
    assert (got == expected).all(), flag
    # The IndexPool's `[T, 1, W]` words gather the same rows.
    out = run(x[:, None, :], jnp.full((n,), flag, jnp.int32))
    assert out.shape == (n * rows, 1, cols), out.shape
    got = np.asarray(out).view(np.uint32)[:, 0, :]
    assert (got == expected).all(), flag
"""


@pytest.mark.timeout(900)
def test_own_rows_gather_runs_the_ring_only_under_its_flag():
    """On 8 CPU devices: with the flag, every device gets each device's own
    rows (`take_ring_rows`) in place, bit for bit; without it, its own
    tensor."""
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=8",
    }
    result = subprocess.run(
        [sys.executable, "-c", _CHECK_OWN_ROWS],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stderr[-4000:]
