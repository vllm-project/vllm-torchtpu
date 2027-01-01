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
"""The ragged SparseCore activation gather against lax.all_gather, and the
fused EP MoE layer with it against the layer without it.

Needs the eight TensorCores of a 2 x 2 x 1 TPU7x slice. Only the rows the
gather writes are compared: every other shard's first `count` rows.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.fused_moe.v2 import WeightFormat, fused_ep_moe_v2
from vllm_torchtpu.kernels.fused_moe.v2.preprocessing import topology_for_coordinates
from vllm_torchtpu.kernels.fused_moe.v2.topology_all_gather import ragged_all_gather

pytestmark = pytest.mark.multichip

T = 1024


@pytest.fixture(scope="module")
def mesh_and_masks():
    devices = jax.local_devices()
    if len(devices) != 8 or devices[0].device_kind != "TPU7x":
        pytest.skip("requires the eight TensorCores of a 2x2x1 TPU7x slice")
    topology = topology_for_coordinates(
        tuple((*tuple(d.coords), int(d.core_on_chip)) for d in devices)
    )
    assert topology is not None
    return Mesh(np.asarray(devices), ("d",)), topology


@pytest.mark.parametrize(
    "counts",
    [
        # one prefill shard, the rest at the minimum
        [1024, 8, 8, 8, 8, 8, 8, 8],
        [16, 16, 16, 1024, 16, 16, 16, 16],
        # two prefill shards on one chip, and on two chips
        [1024, 1024, 16, 16, 16, 16, 16, 16],
        [1024, 16, 1024, 16, 16, 16, 16, 16],
        [1024] * 8,
        # counts that leave half B empty or shorter than a block
        [8, 9, 24, 136, 8, 520, 1000, 1023],
    ],
)
def test_written_rows_match_all_gather(mesh_and_masks, counts):
    mesh, topology = mesh_and_masks
    masks = topology.masks
    rows = jax.device_put(
        jax.random.normal(jax.random.key(0), (8 * T, 40, 128)).astype(
            jnp.float8_e4m3fn
        ),
        NamedSharding(mesh, P("d")),
    )
    count = jnp.asarray(counts, jnp.int32).reshape(8, 1)

    def body(x, n):
        return ragged_all_gather(x, n[0], "d", masks), lax.all_gather(
            x, "d", axis=0, tiled=True
        )

    got, want = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("d"), P("d")),
            out_specs=(P("d"), P("d")),
            check_vma=False,
        )
    )(rows, jax.device_put(count, NamedSharding(mesh, P("d"))))
    got = np.asarray(got.astype(jnp.float32)).reshape(8, 8, T, 40, 128)
    want = np.asarray(want.astype(jnp.float32)).reshape(8, 8, T, 40, 128)
    for dest in range(8):
        for src, n in enumerate(counts):
            if src != dest:
                np.testing.assert_array_equal(
                    got[dest, src, :n], want[dest, src, :n], err_msg=f"{src}->{dest}"
                )


def test_layer_output_is_unchanged_on_a_padded_lockstep_batch(mesh_and_masks):
    """A DP lockstep batch: every shard holds 256 rows, of which only the
    first live[s] are real; padding rows carry -inf router logits."""
    mesh, topology = mesh_and_masks
    rows, hidden, inter, experts = 256, 1024, 512, 16
    live = jnp.asarray([256, 8, 0, 40, 256, 16, 100, 3], jnp.int32)
    k = jax.random.split(jax.random.key(7), 5)
    x = (jax.random.normal(k[0], (8 * rows, hidden)) * 0.2).astype(jnp.bfloat16)
    real = jnp.arange(rows)[None, :] < live[:, None]
    gating = jnp.where(
        real.reshape(-1, 1), jax.random.normal(k[1], (8 * rows, experts)), -jnp.inf
    )

    def weights(key, k_dim, n_dim):
        raw = jax.random.normal(key, (experts, k_dim, n_dim)) / jnp.sqrt(k_dim)
        scale = jnp.max(jnp.abs(raw), axis=1) / float(jnp.finfo(jnp.float8_e4m3fn).max)
        return (raw / scale[:, None, :]).astype(jnp.float8_e4m3fn), scale

    w1, s1 = weights(k[2], hidden, 2 * inter)
    w2, s2 = weights(k[3], inter, hidden)

    def run(gather_topology):
        return fused_ep_moe_v2(
            x,
            w1,
            w2,
            s1,
            s2,
            gating,
            topk=4,
            renormalize=True,
            mesh=mesh,
            capacity=128,
            weight_format=WeightFormat.FP8,
            sharded_plan=True,
            gather_topology=gather_topology,
        )

    want = np.asarray(jax.block_until_ready(run(None)).astype(jnp.float32))
    got = np.asarray(jax.block_until_ready(run(topology)).astype(jnp.float32))
    assert np.isfinite(want).all() and np.linalg.norm(want) > 1e-6
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("rows", [256, 1024])
def test_layer_adds_the_addend_on_the_chunked_plan_path(
    mesh_and_masks, monkeypatch, rows
):
    """The ragged dispatch's chunked routing plan hands the combine the addend:
    the layer returns addend + routed * scale bit for bit as a caller adding
    the routed output to it, and not the routed output alone."""
    monkeypatch.setenv("MOE_FUSED_EP_V2_PLAN_KERNEL", "1")
    mesh, topology = mesh_and_masks
    # 128 experts: the smallest expert count chunked_plan_fits takes on 8 ranks.
    hidden, inter, experts, scale = 1024, 512, 128, 1.5
    k = jax.random.split(jax.random.key(11), 5)
    x = (jax.random.normal(k[0], (8 * rows, hidden)) * 0.2).astype(jnp.bfloat16)
    gating = jax.random.normal(k[1], (8 * rows, experts))
    # Padding rows route nowhere: their unwritten arrival rows must not leak.
    gating = gating.at[rows - 8 : rows].set(-jnp.inf)
    addend = jax.random.normal(k[4], (8 * rows, hidden)).astype(jnp.bfloat16)

    def weights(key, k_dim, n_dim):
        raw = jax.random.normal(key, (experts, k_dim, n_dim)) / jnp.sqrt(k_dim)
        s = jnp.max(jnp.abs(raw), axis=1) / float(jnp.finfo(jnp.float8_e4m3fn).max)
        return (raw / s[:, None, :]).astype(jnp.float8_e4m3fn), s

    w1, s1 = weights(k[2], hidden, 2 * inter)
    w2, s2 = weights(k[3], inter, hidden)

    def run(**kw):
        return fused_ep_moe_v2(
            x,
            w1,
            w2,
            s1,
            s2,
            gating,
            topk=4,
            renormalize=True,
            mesh=mesh,
            capacity=128,
            weight_format=WeightFormat.FP8,
            sharded_plan=True,
            gather_topology=topology,
            **kw,
        )

    routed = run()
    want = np.asarray(addend + routed * jnp.asarray(scale, routed.dtype))
    got = np.asarray(run(addend=addend, addend_scale=scale))
    assert np.isfinite(got.astype(np.float32)).all()
    np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))
    assert not np.array_equal(got, np.asarray(routed))
