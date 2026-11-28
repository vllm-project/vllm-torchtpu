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
"""gmm_v2_mlp_scatter: the fused expert kernel whose output rows go to their
owners as they are computed, against gmm_v2_mlp's rows."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.megablox.gmm_v2 import gmm_v2_mlp, gmm_v2_mlp_scatter
from vllm_torchtpu.layers.core.fused_moe_gmm import quantize_to_native_fp4_kmajor

HIDDEN = 2048
INTER = 512
DP_AXIS, TP_AXIS = "dp", "tp"


def _require_eight_tpu_devices():
    devices = jax.devices()
    if devices[0].platform != "tpu" or len(devices) < 8:
        pytest.skip("needs 8 TPU devices")
    return devices[:8]


@pytest.mark.multichip
@pytest.mark.parametrize("stage_slots", [2, 3])
@pytest.mark.parametrize("rows_per_expert", [3, 40, 70])
def test_mlp_scatter_rows_match_gmm_v2_mlp(rows_per_expert, stage_slots):
    """Every routed row lands bitwise at its destination row, local rows
    included; each member's buffer holds what the others sent it. With 2
    and 3 row stage slots."""
    devices = _require_eight_tpu_devices()
    n = 8
    mesh = Mesh(np.asarray(devices).reshape(n, 1), (DP_AXIS, TP_AXIS))
    groups = 8
    size_m = groups * rows_per_expert + 5  # 5 rows past the routed rows
    k1, k2, kx = jax.random.split(jax.random.key(rows_per_expert), 3)
    w1 = jax.random.normal(k1, (groups, HIDDEN, 2 * INTER)) / 8
    w2 = jax.random.normal(k2, (groups, INTER, HIDDEN)) / 8
    w1, s1 = quantize_to_native_fp4_kmajor(w1, 256, pack=False)
    w2, s2 = quantize_to_native_fp4_kmajor(w2, 256, pack=False)
    lhs = (jax.random.normal(kx, (n, size_m, HIDDEN)) / 4).astype(jnp.bfloat16)
    sizes = np.full((groups,), rows_per_expert, np.int32)
    sizes[3] = 0  # an expert without rows
    sizes[4] = 2 * rows_per_expert
    routed = int(sizes.sum())
    rng = np.random.default_rng(rows_per_expert)
    # Member m sends its routed row j to member dest[m, j] at row slot[m, j];
    # each member's receive rows are a permutation of what it gets.
    dest = rng.integers(0, n, size=(n, size_m)).astype(np.int32)
    dest[:, routed:] = 0
    slot = np.zeros((n, size_m), np.int32)
    expected = np.zeros((n,), np.int32)
    num_recv = n * size_m
    for d in range(n):
        senders = [(m, j) for m in range(n) for j in range(routed) if dest[m, j] == d]
        perm = rng.permutation(num_recv)[: len(senders)]
        for (m, j), r in zip(senders, perm):
            slot[m, j] = r
        expected[d] = sum(1 for m, _ in senders if m != d)

    def body(lhs, dest, slot, me, expected):
        recv = gmm_v2_mlp_scatter(
            lhs[0, 0],
            w1,
            w2,
            jnp.asarray(sizes),
            s1,
            s2,
            jnp.zeros((1,), jnp.int32),
            dest[0, 0],
            slot[0, 0],
            me[0, 0],
            expected[0, 0],
            num_recv_rows=num_recv,
            axis=DP_AXIS,
            num_members=n,
            collective_id=0,
            fuse_act="silu",
            maybe_quantize_lhs=False,
            stage_slots=stage_slots,
        )
        ref = gmm_v2_mlp(
            lhs[0, 0],
            w1,
            w2,
            jnp.asarray(sizes),
            s1,
            s2,
            fuse_act="silu",
            maybe_quantize_lhs=False,
        )
        return recv.reshape(num_recv, HIDDEN)[None, None], ref[None, None]

    spec = P(DP_AXIS, TP_AXIS)

    def per_member(a):
        return jnp.asarray(a).reshape(n, 1, *a.shape[1:])

    recv, ref = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(spec,) * 5,
            out_specs=(spec, spec),
            check_vma=False,
        )
    )(
        lhs.reshape(n, 1, size_m, HIDDEN),
        per_member(dest),
        per_member(slot),
        per_member(np.arange(n, dtype=np.int32)[:, None]),
        per_member(expected[:, None]),
    )
    recv = np.asarray(recv).view(np.uint16)[:, 0]
    ref = np.asarray(ref).view(np.uint16)[:, 0]
    for m in range(n):
        for j in range(routed):
            np.testing.assert_array_equal(recv[dest[m, j], slot[m, j]], ref[m, j])
