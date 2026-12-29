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
"""The decode combine kernel against the XLA combine, on CPU (interpret).

It reads the routing plan kernel's own pair table, so the table comes from the
plan kernel on a real routing. Rows that route nowhere read arrival rows that
hold NaN and must come back zero; every other row is the XLA combine's sum.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.fused_moe.v2 import layer
from vllm_torchtpu.kernels.fused_moe.v2.decode_combine import (
    decode_combine,
    decode_combine_fits,
)
from vllm_torchtpu.kernels.fused_moe.v2.host import (
    ROWBLK,
    align_up,
    pair_block_hist,
    ragged_stride_bound,
    routing_block,
)
from vllm_torchtpu.kernels.fused_moe.v2.plan_kernel import (
    PAIR_NOWHERE,
    PlanShape,
    plan_kernel_fits,
    routing_plan,
)

EP = 8
TILE_M = 128
TOPK = 6
E_TOTAL = 384
LANE_BLOCKS = 40


def _plan(kind, t_local, me, rng):
    T = EP * t_local
    block = routing_block(t_local, TOPK)
    layout = layer._exchange_layout(t_local, TOPK, E_TOTAL, True)
    shape = PlanShape(
        ep=EP,
        e_total=E_TOTAL,
        topk=TOPK,
        t_local=t_local,
        block=block,
        tile_m=TILE_M,
        shard_stride=ragged_stride_bound(T, TOPK, E_TOTAL, TILE_M),
        scale_at=layout[0],
        count_at=layout[1],
        width=layout[2],
    )
    assert plan_kernel_fits(shape)
    ids = np.stack([rng.choice(E_TOTAL, TOPK, replace=False) for _ in range(T)])
    if kind == "nowhere":
        ids[rng.random(T) < 0.3] = E_TOTAL
        ids[me * t_local] = E_TOTAL  # this shard has at least one such row
    ids = ids.astype(np.int32)
    rows = []
    for src in range(EP):
        local = jnp.asarray(ids[src * t_local : (src + 1) * t_local]).reshape(-1, block)
        bits = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.uniform(0.01, 4.0, t_local).astype(np.float32)), jnp.int32
        )
        hist = pair_block_hist(local, E_TOTAL)
        rows.append(
            layer._pack_routing_exchange(local.reshape(-1), bits, hist.sum(0), layout)
        )
    plan = routing_plan(
        jnp.stack(rows), jnp.full((1, 1), me, jnp.int32), shape, interpret=True
    )
    routes = (ids[me * t_local : (me + 1) * t_local] != E_TOTAL).any(-1, keepdims=True)
    return plan, routes


@pytest.mark.parametrize("kind", ["uniform", "nowhere"])
@pytest.mark.parametrize("t_local,me", [(16, 0), (16, 5), (32, 3)])
def test_decode_combine_matches_the_xla_combine(kind, t_local, me):
    rng = np.random.default_rng(t_local * 7 + me)
    plan, routes = _plan(kind, t_local, me, rng)
    np.testing.assert_array_equal(
        np.asarray(plan.pair_table)[PAIR_NOWHERE, : t_local * TOPK].reshape(
            t_local, TOPK
        ),
        np.broadcast_to(~routes, (t_local, TOPK)).astype(np.int32),
    )
    recv_rows = align_up(t_local * TOPK + (ROWBLK - 1) * E_TOTAL, ROWBLK)
    arrivals = jnp.asarray(
        rng.normal(size=(recv_rows, LANE_BLOCKS, 128)).astype(np.float32)
    ).astype(jnp.float8_e4m3fn)
    # A pair routed nowhere reads a row no routed pair arrives on: unwritten.
    pos = np.asarray(plan.pos)
    unwritten = np.setdiff1d(pos[~routes[:, 0]], pos[routes[:, 0]])
    arrivals = arrivals.at[jnp.asarray(unwritten)].set(jnp.nan)
    sublanes = int(np.asarray(plan.mirror_pos).max()) // TILE_M + 2
    scales = rng.uniform(1.0, 2.0, (sublanes, TILE_M)) * 2.0 ** rng.integers(
        -12, 2, (sublanes, TILE_M)
    )
    scales = jnp.asarray(scales.astype(np.float32)).at[-1].set(jnp.nan)
    weights = jnp.asarray(
        np.where(routes, rng.uniform(0.0, 1.0, (t_local, TOPK)), 0.0).astype(np.float32)
    )

    want = layer._combine_arrivals(
        arrivals, scales, plan.pos, plan.mirror_pos, weights, jnp.bfloat16
    )
    want = np.asarray(jnp.where(jnp.asarray(routes), want, 0).astype(jnp.float32))
    got = decode_combine(
        plan.pair_table,
        weights,
        arrivals,
        scales,
        out_dtype=jnp.bfloat16,
        interpret=True,
    )
    got = np.asarray(got.astype(jnp.float32))
    assert np.isfinite(got).all()
    np.testing.assert_array_equal(got[~routes[:, 0]], 0)
    # Bit-exact on TPU (same terms, same order); the CPU interpreter may fuse a
    # product into the running sum, so allow one bf16 rounding here.
    np.testing.assert_allclose(got, want, rtol=2**-7, atol=0)


@pytest.mark.parametrize("t_local", [1, 4, 8, 24, 40])
def test_plan_shapes_the_kernel_is_not_built_for_keep_the_xla_combine(t_local):
    """The plan kernel fits these; the layer keeps pos/mirror_pos for them."""
    rng = np.random.default_rng(t_local)
    if t_local >= 8:
        plan, _ = _plan("uniform", t_local, 0, rng)
        assert plan.pos.shape == plan.mirror_pos.shape == (t_local, TOPK)
    assert not decode_combine_fits(t_local)
    assert decode_combine_fits(16) and decode_combine_fits(32)
