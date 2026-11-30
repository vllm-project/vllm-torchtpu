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
"""The routed MoE with hot-expert replicas on 8 interpreted ranks, one EP group each:
the router, moe()'s write of the hot routes, each rank's stream and the BF16 sum give
the output without replicas up to roundings; dropping a moved visit fails its row.
At the B24x4 verify (96 rows) the stream also runs narrow passes."""

import functools
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

pytestmark = pytest.mark.cpu_test

GROUPS = 8  # EP groups, one rank each (the router's expert_tensor_parallel 1)
HOME = 112  # own experts a group
NARROW = (96,)  # the B24x4 verify's rows: also keyed with routed_expert_narrow_shapes


@functools.cache
def _expert(e):
    """Expert ``e`` in the repacked layout: (gate|up, down)."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_layout as rel

    rng = np.random.default_rng([5, e])
    gu = rng.integers(0, 2**32, (1, 1, 448, 1536), np.uint32)
    gus = rng.integers(116, 122, (1, 1, 112, 1536), np.uint8)
    dn = rng.integers(0, 2**32, (1, 1, 96, 3584), np.uint32)
    dns = rng.integers(117, 123, (1, 1, 24, 3584), np.uint8)
    return rel.repack_gate_up(gu, gus)[0, 0], rel.repack_down(dn, dns)[0, 0]


def _route(hidden, weight, bias, live, replicas, lane_order=False):
    """Per rank: the router's scores as moe() leaves them and its four route arrays
    (``lane_order``: the picks of ``_pick_routes_by_lane_order``)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    m = len(live)

    def kernel(live_ref, hidden_ref, projection, bias_ref, scores, *refs):
        *routes, sends, receives = refs
        alive = jnp.stack([live_ref[b] for b in range(m)]) != 0
        selected, probabilities, counts, totals, *hot = dm._route_hidden_states(
            hidden_ref[...], projection, bias_ref, scores, sends.at[0], receives.at[0],
            selected_expert_count=16, local_expert_count=HOME, expert_tensor_parallel=1,
            on_local_selection=lambda *args: None, after_selection=lambda s: None,
            live_rows=alive, lane_picks=m <= dm.LANE_PICK_MAX_ROWS, replicas=replicas,
            lane_order_picks=lane_order,
        )  # fmt: skip
        for ref, value in zip(routes, (selected, probabilities, counts, totals)):
            ref[...] = value.reshape(ref.shape)
        if hot:  # moe()'s write
            scores[:, 896:] = hot[0]

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    widths = [(1024, jnp.float32), (16, jnp.int32), (16, jnp.float32)]
    widths += [(1, jnp.int32), (1, jnp.float32)]
    call = pl.pallas_call(
        kernel,
        out_shape=[jax.ShapeDtypeStruct((m, n), dtype) for n, dtype in widths],
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM), vmem, vmem, vmem],
        out_specs=[vmem] * 5,
        scratch_shapes=[pltpu.SemaphoreType.DMA((1,))] * 2,
        interpret=pltpu.InterpretParams(),
    )
    halves = [weight[:, :512], weight[:, 512:]] * (GROUPS // 2)  # rank r: half r % 2
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:GROUPS]), ("tp",))
    specs = dict(in_specs=(P(), P(), P("tp"), P()), out_specs=(P("tp"),) * 5)
    projection = jnp.asarray(np.stack(halves), jnp.bfloat16)
    outs = jax.shard_map(call, mesh=mesh, check_vma=False, **specs)(
        live, jnp.asarray(hidden, jnp.bfloat16), projection, bias
    )
    return [[np.array(o)[r * m : r * m + m] for o in outs] for r in range(GROUPS)]


@functools.cache
def _stream_call(m, replicas):
    """The stream with moe()'s DP2 B16x4-B32x4 options: the rows it hands over."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_layout as rel
    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_stream as stream

    def kernel(*refs):  # router_scores: the stream borrows the input's buffer
        latent, sel, prob, counts, totals, scores, gu_hbm, dn_hbm = refs[:8]
        sent, out, gate_up, down, sems = refs[8:]

        def copy_expert(e, slot):
            gu = pltpu.make_async_copy(gu_hbm.at[e], gate_up.at[slot], sems.at[0, slot])
            dn = pltpu.make_async_copy(dn_hbm.at[e], down.at[slot], sems.at[1, slot])
            return SimpleNamespace(gate_up=gu, down=dn)

        def hand_over(g, rows):
            sent[pl.ds(g * 4, 4), : rel.K] = rows

        stream.run_routed_expert_stream(
            latent, sel[...], prob[...], counts[...][:, 0], totals[...][:, 0], gate_up,
            None, down, None, out, *(None,) * 5, copy_expert, router_scores=scores,
            expert_input_size=rel.K, expert_output_size=rel.K, hot_routes=replicas,
            expert_width=rel.NSL * rel.WS, sixteen_row_passes=True, early_setup=True,
            final_groups=(4, hand_over),
            narrow_rows=stream.NARROW_ROWS if m in NARROW else 0,
        )  # fmt: skip

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    rings = ((rel.NSL, rel.GU_ROWS, 2 * rel.WS), (rel.DN_ROWS, rel.K))
    rings = [pltpu.VMEM((stream.SLOTS, *shape), jnp.uint32) for shape in rings]
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m, 4096), jnp.float32),
        in_specs=[vmem] * 6 + [pl.BlockSpec(memory_space=pl.ANY)] * 2,
        out_specs=vmem,
        scratch_shapes=[pltpu.VMEM((m, 4096), jnp.float32), *rings]
        + [pltpu.SemaphoreType.DMA((2, stream.SLOTS))],
        interpret=pltpu.InterpretParams(),
    )
    return jax.jit(call)


def _reduce(routes, latent, replicas):
    """Each rank's stream over its 128 local experts (replica slots as rank_loader
    copies them; unused ones a decoy), then the BF16 sum: output and rounding bound."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import expert_replicas as er

    partials = []
    for rank, (scores, selected, probs, counts, totals) in enumerate(routes):
        local = [rank * HOME + e for e in range(HOME)]
        sources = [er.source(rank, slot, er.SLOTS, 1) for slot in range(er.SLOTS)]
        local += [source * HOME + e for source, e in sources]
        hot = set(range(HOME - er.SLOTS, HOME + er.SLOTS))
        used = hot | set(selected[np.arange(16) < counts].tolist())
        bank = [_expert(local[e] if e in used else 895 - rank) for e in range(128)]
        gate_up, down = (np.stack(arrays) for arrays in zip(*bank))
        call = _stream_call(len(counts), replicas)
        sent = call(latent, selected, probs, counts, totals, scores, gate_up, down)
        partials.append(np.asarray(sent)[:, :3584])
    wire = np.stack(partials).astype(ml_dtypes.bfloat16).astype(float)
    out = wire.sum(0).astype(ml_dtypes.bfloat16).astype(float)
    return out, 2.0**-8 * (np.abs(wire).sum(0) + np.abs(out))


def _inputs(m):
    """Hidden rows, router weight and bias, live rows and latent of these tests."""
    rng = np.random.default_rng(11)
    hidden = rng.standard_normal((m, 512))
    weight = np.pad(rng.standard_normal((512, 896)) / 8, ((0, 0), (0, 128)))
    pool = []  # every pick among each group's 16 hot experts and 1-4 others
    for g in range(GROUPS):
        others = rng.choice(HOME - 16, 1 + g % 4, replace=False)
        pool += [g * HOME + e for e in [*others, *range(HOME - 16, HOME)]]
    bias = np.zeros((1, 896), np.float32)
    bias[0, pool] = 2 + rng.uniform(0, 0.3, len(pool)) + np.array(pool) // HOME % 3 / 8
    bias[0, [3 * HOME + 101, 6 * HOME + 108]] += 1.5  # two hot experts most rows pick
    live = np.ones(m, np.int32)
    live[12:16] = 0  # a padded request
    latent = np.zeros((m, 4096), ml_dtypes.bfloat16)
    latent[:, :3584] = rng.standard_normal((m, 3584)) * 3
    return hidden, weight, bias, live, latent


def test_lane_order_picks_give_the_same_hot_routes():
    """The B32x4 verify's lane-order picks leave the scores unmasked; its hot routes
    and route arrays are the argmax path's."""
    hidden, weight, bias, live, _ = _inputs(128)
    argmax = _route(hidden, weight, bias, live, 16)
    lane_order = _route(hidden, weight, bias, live, 16, lane_order=True)
    for a, b in zip(argmax, lane_order, strict=True):
        np.testing.assert_array_equal(a[0][:, 896:], b[0][:, 896:])
        for x, y in zip(a[1:], b[1:], strict=True):
            np.testing.assert_array_equal(x, y)
    assert (np.stack([route[0][:, 896:] for route in argmax]) >= 0).any()


@pytest.mark.parametrize("m", [64, 96, 128], ids=["b16x4", "b24x4", "b32x4"])
def test_routed_moe_with_expert_replicas(monkeypatch, m):
    from jax.experimental import pallas as pl

    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_stream as stream

    def ds(start, size=None, stride=None):  # the interpreter has no stride-0 loads
        return pl.ds(start, 1) if stride == 0 else pl.ds(start, size, stride)

    monkeypatch.setattr(stream, "pl", SimpleNamespace(**{**vars(pl), "ds": ds}))
    monkeypatch.setattr(stream, "REPACKED", True)  # the conftest installs Kimi's loop
    hidden, weight, bias, live, latent = _inputs(m)

    off, off_bound = _reduce(_route(hidden, weight, bias, live, 0), latent, 0)
    routes = _route(hidden, weight, bias, live, 16)
    on, on_bound = _reduce(routes, latent, 16)
    tolerance = off_bound + on_bound + 1e-5 * np.abs(off).max(1, keepdims=True)

    def changed(out):  # rows further from the output without replicas than roundings
        return sorted(set(np.nonzero(np.abs(out - off) > tolerance)[0].tolist()))

    assert changed(on) == []
    # The control: drop a moved hot visit (a replica slot's route) on its copy group.
    moved = np.stack([route[0][:, 896 + HOME :] for route in routes]) >= 0
    rank, row, lane = np.argwhere(moved)[0]
    routes[rank][0][row, 896 + HOME + lane] = -1.0
    assert changed(_reduce(routes, latent, 16)[0]) == [row]
