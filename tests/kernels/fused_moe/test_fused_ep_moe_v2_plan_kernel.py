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
"""The routing plan kernel against the sharded XLA plan, on CPU (interpret).

Every table the expert kernel and the combine read must hold the same
integers as the XLA plan's, on every shard, for skewed routings and for rows
routed nowhere. Only the scale slab's elements past the slab's last row may
differ; nothing reads them.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.fused_moe.v2 import layer
from vllm_torchtpu.kernels.fused_moe.v2.host import (
    GatheredPairs,
    act_scale_slab_rows,
    build_routing_tables_sharded,
    expert_visit_list,
    local_slab_rows,
    pair_block_hist,
    ragged_stride_bound,
    routing_block,
    shard_count_vector,
    shard_expert_slabs,
    shard_push_tables_in_rows,
    shard_token_gather,
    shard_transport_tables_in_blocks,
    token_gather_window_rows,
)
from vllm_torchtpu.kernels.fused_moe.v2.plan_kernel import (
    PACKED_BASE_LANE,
    PACKED_ROWS_LANE,
    PACKED_VISIT_LANE,
    PlanShape,
    chunked_plan_fits,
    chunked_routing_plan,
    plan_kernel_fits,
    routing_plan,
)

EP = 8
TILE_M = 128


def _routing(kind, t_local, topk, e_total, seed):
    rng = np.random.default_rng(seed)
    T = EP * t_local
    if kind == "uniform":
        ids = np.stack([rng.choice(e_total, topk, replace=False) for _ in range(T)])
    elif kind == "skewed":
        # Most pairs on the first shard's first experts.
        hot = np.arange(topk)
        ids = np.stack(
            [
                hot if rng.random() < 0.7 else rng.choice(e_total, topk, replace=False)
                for _ in range(T)
            ]
        )
    elif kind == "one_shard":
        # A mixed step: one shard holds a prefill chunk, the others padding
        # rows that route nowhere, and the chunk's own tail is padding too.
        ids = np.full((T, topk), e_total)
        live = t_local - t_local // 16
        ids[:live] = np.stack(
            [rng.choice(e_total, topk, replace=False) for _ in range(live)]
        )
    else:
        ids = np.stack([rng.choice(e_total, topk, replace=False) for _ in range(T)])
        # Rows that route nowhere carry e_total in every slot.
        ids[rng.random(T) < 0.3] = e_total
    return ids.astype(np.int32)


def _xla_plan(exchange, me, ids, layout, t_local, topk, e_total, block, stride):
    T = EP * t_local
    pairs_g, scale_bits_g, rows_by_dest = layer._unpack_routing_exchange(
        exchange, layout, t_local, topk, e_total
    )
    local_blocks = jnp.asarray(ids[me * t_local : (me + 1) * t_local]).reshape(
        t_local * topk // block, block
    )
    gathered = GatheredPairs(
        expert_blocks=pairs_g.reshape(T * topk // block, block),
        local_blocks=local_blocks,
        block_hist=pair_block_hist(local_blocks, e_total),
        rows_by_dest=rows_by_dest,
        n_tokens=T,
        topk=topk,
    )
    routing = build_routing_tables_sharded(
        None,
        me,
        gathered=gathered,
        e_total=e_total,
        ep=EP,
        t_local=t_local,
        block=block,
        tile_m=TILE_M,
        shard_stride=stride,
    )
    block_tables = shard_transport_tables_in_blocks(routing, me, e_total=e_total, ep=EP)
    row_tables = shard_push_tables_in_rows(routing, me, e_total=e_total, ep=EP)
    slab_row = local_slab_rows(routing, me, shard_stride=stride)
    token_gather = shard_token_gather(routing, me, shard_stride=stride, rows=slab_row)
    token_gather = jnp.pad(token_gather, (0, token_gather_window_rows(TILE_M)))
    scale_bits = jnp.repeat(scale_bits_g, topk)
    scale_slab = (
        jnp.zeros((act_scale_slab_rows(stride) * 128,), jnp.int32)
        .at[slab_row]
        .add(scale_bits, mode="drop")
    )
    expert_rows, slab_base = shard_expert_slabs(routing, me, e_total=e_total, ep=EP)
    visit, _ = expert_visit_list(expert_rows, e_total // EP)
    counts = shard_count_vector(routing, expert_rows, me, e_total=e_total, ep=EP)
    return dict(
        slab_row=slab_row,
        kernel_tables=(*block_tables[:3], block_tables[5], row_tables[0]),
        token_gather=token_gather,
        scale_slab=scale_slab,
        expert_rows=expert_rows,
        slab_base=slab_base,
        visit=visit,
        counts=counts,
        pos=routing.pos,
        mirror_pos=routing.mirror_pos,
    )


def _plan_shape(t_local, topk, e_total):
    T = EP * t_local
    layout = layer._exchange_layout(t_local, topk, e_total, True)
    return PlanShape(
        ep=EP,
        e_total=e_total,
        topk=topk,
        t_local=t_local,
        block=routing_block(t_local, topk),
        tile_m=TILE_M,
        shard_stride=ragged_stride_bound(T, topk, e_total, TILE_M),
        scale_at=layout[0],
        count_at=layout[1],
        width=layout[2],
    )


def _exchange(ids, shape):
    t_local, topk, e_total, block = (
        shape.t_local,
        shape.topk,
        shape.e_total,
        shape.block,
    )
    T = EP * t_local
    layout = (shape.scale_at, shape.count_at, shape.width)
    rng = np.random.default_rng(7)
    scales = rng.uniform(0.01, 4.0, size=T).astype(np.float32)
    rows = []
    for src in range(EP):
        local = jnp.asarray(ids[src * t_local : (src + 1) * t_local]).reshape(
            t_local * topk // block, block
        )
        hist = pair_block_hist(local, e_total)
        bits = jax.lax.bitcast_convert_type(
            jnp.asarray(scales[src * t_local : (src + 1) * t_local]), jnp.int32
        )
        rows.append(
            layer._pack_routing_exchange(local.reshape(-1), bits, hist.sum(0), layout)
        )
    return jnp.stack(rows)


@pytest.mark.parametrize("kind", ["uniform", "skewed", "nowhere"])
@pytest.mark.parametrize(
    "t_local,topk,e_total",
    [(8, 6, 384), (16, 6, 384), (32, 6, 384), (40, 6, 384), (16, 3, 128), (16, 6, 320)],
)
def test_plan_kernel_matches_the_sharded_xla_plan(kind, t_local, topk, e_total):
    shape = _plan_shape(t_local, topk, e_total)
    assert plan_kernel_fits(shape)
    block, stride = shape.block, shape.shard_stride
    layout = (shape.scale_at, shape.count_at, shape.width)
    ids = _routing(kind, t_local, topk, e_total, seed=t_local * 31 + topk)
    exchange = _exchange(ids, shape)

    for me in range(EP):
        want = _xla_plan(
            exchange, me, ids, layout, t_local, topk, e_total, block, stride
        )
        got = routing_plan(
            exchange, jnp.full((1, 1), me, jnp.int32), shape, interpret=True
        )
        for k, (g, w) in enumerate(zip(got.kernel_tables, want["kernel_tables"])):
            np.testing.assert_array_equal(g, w, err_msg=f"shard {me} table {k}")
        np.testing.assert_array_equal(got.expert_rows, want["expert_rows"])
        np.testing.assert_array_equal(got.slab_base, want["slab_base"])
        np.testing.assert_array_equal(got.visit, want["visit"])
        np.testing.assert_array_equal(got.counts, want["counts"])
        np.testing.assert_array_equal(got.pos, want["pos"])
        np.testing.assert_array_equal(got.mirror_pos, want["mirror_pos"])
        np.testing.assert_array_equal(got.token_gather, want["token_gather"])
        np.testing.assert_array_equal(
            jax.lax.bitcast_convert_type(got.scale_slab, jnp.int32).reshape(-1)[
                :stride
            ],
            want["scale_slab"][:stride],
        )


@pytest.mark.parametrize("kind", ["one_shard", "uniform", "skewed", "nowhere"])
@pytest.mark.parametrize(
    "t_local,topk,e_total",
    [(2048, 6, 384), (1024, 6, 384), (256, 6, 384), (192, 4, 256)],
)
def test_chunked_plan_kernel_matches_the_sharded_xla_plan(kind, t_local, topk, e_total):
    shape = _plan_shape(t_local, topk, e_total)
    assert chunked_plan_fits(shape) and not plan_kernel_fits(shape)
    block, stride = shape.block, shape.shard_stride
    layout = (shape.scale_at, shape.count_at, shape.width)
    ids = _routing(kind, t_local, topk, e_total, seed=t_local * 31 + topk)
    exchange = _exchange(ids, shape)

    for me in range(EP):
        want = _xla_plan(
            exchange, me, ids, layout, t_local, topk, e_total, block, stride
        )
        got = chunked_routing_plan(
            exchange, jnp.full((1, 1), me, jnp.int32), shape, interpret=True
        )
        packed = np.asarray(got.packed)
        for k, w in enumerate(want["kernel_tables"]):
            np.testing.assert_array_equal(
                packed[:, k * EP : (k + 1) * EP], w, err_msg=f"shard {me} table {k}"
            )
        np.testing.assert_array_equal(packed[:, PACKED_ROWS_LANE], want["expert_rows"])
        np.testing.assert_array_equal(packed[:, PACKED_BASE_LANE], want["slab_base"])
        np.testing.assert_array_equal(packed[:, PACKED_VISIT_LANE], want["visit"])
        np.testing.assert_array_equal(got.count_lanes[:, :EP], want["counts"])
        np.testing.assert_array_equal(got.pos, want["pos"], err_msg=f"shard {me}")
        np.testing.assert_array_equal(got.mirror_pos, want["mirror_pos"])
        np.testing.assert_array_equal(
            got.slab_row, want["slab_row"], err_msg=f"shard {me}"
        )
        scale_slab = (
            jnp.zeros_like(want["scale_slab"])
            .at[got.slab_row]
            .add(got.pair_scale_bits, mode="drop")
        )
        np.testing.assert_array_equal(scale_slab, want["scale_slab"])
