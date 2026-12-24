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
"""SparseCore dispatch of the fp8 token rows on a DP x TP mesh of 8 devices.

Each member plans its sends from its own routing (`sc_local_send_plan`) into
its region of every receiver's buffer. Read in `local_route_plan` order
through the route plan's run table, a receiver's sum(group_sizes) route rows
must be bitwise the rows the capacity exchange delivers: route j's row is the
source rows (`copy_send_rows_fp8`'s words) of the token at its receive row
``token_sorted[j]``. A TensorCore kernel waits each wave's rows (and the
sentinel rows) on its semaphore, so every semaphore ends balanced, and then
copies the receive buffer out. The drain balances the send semaphore, and it
is kept (and the source rows with it) as the MoE layer keeps it: by
`after_drain` on the receiver's result.

A broken protocol hangs rather than fails: run with a timeout. The support
checks run on the CPU, each refusing a shape one bound past what it takes, as
does the stage check; the local send plan runs on one TPU.
"""

import functools
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.models.qwen3_5.experimental.kernels.route_plan import (
    RUN_SLOTS,
    local_route_plan,
)
from vllm_torchtpu.models.qwen3_5.experimental.kernels.row_copy import (
    copy_send_rows_fp8,
    fp8_source_rows,
)
from vllm_torchtpu.models.qwen3_5.experimental.kernels.sc_dispatch import (
    _DST_SHIFT,
    _SRC_SHIFT,
    _WAVE_SHIFT,
    TABLE_HEADER,
    TUNED_STAGES,
    StageLayout,
    after_drain,
    sc_dispatch,
    sc_dispatch_supported,
    sc_drain,
    sc_local_send_plan,
    sc_local_send_plan_supported,
    sender_region_rows,
    tuned_stages,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops.ragged_a2a_core import (
    DP_AXIS,
    TP_AXIS,
    _fp8_scales,
)

N_DEV = 8
TOPK = 10
LOCAL = 12
COLLECTIVE_ID = 7
# The flag the remote copies need, which users pass; the other compiler
# settings as serving leaves them.
_FLAGS = dict(xla_mosaic_unsafe_allow_multicore_remote_dma=True)


def _mesh(dp):
    devices = jax.devices()
    if devices[0].platform != "tpu" or len(devices) < N_DEV:
        pytest.skip(f"needs {N_DEV} TPU devices")
    if pltpu.get_tpu_info().sparse_core is None:
        pytest.skip("needs SparseCore")
    return Mesh(
        np.asarray(devices[:N_DEV]).reshape(dp, N_DEV // dp), (DP_AXIS, TP_AXIS)
    )


def _routing(rng, dp, tp, kind, tokens):
    """Packed routing [D, K, S = tokens]: bf16 weights in the low half (a fifth zero,
    some subnormal or NaN). ``skewed``: most routes on the first ranks;
    ``hot_rank``: rank 0's experts first in every token; ``padded``: the last
    tokens' ids -1 with weight 0; ``repeated``: some tokens name one expert
    three times; ``hot_expert``: every route on one expert of rank 1;
    ``hot_bin``: every route of the other tokens on that expert (local
    expert 3), the last token's on rank 1's higher local experts, whose
    bins follow it in the send order."""
    slots = dp * tp * LOCAL
    count = dp * tokens
    if kind == "skewed":
        p = np.exp(-np.arange(slots) / (slots / 6))
        ids = np.stack(
            [
                rng.choice(slots, TOPK, replace=False, p=p / p.sum())
                for _ in range(count)
            ]
        )
    elif kind == "hot_rank":
        ids = np.stack([
            np.r_[rng.permutation(LOCAL)[:TOPK],
                  rng.permutation(np.arange(LOCAL, slots))[:TOPK - min(TOPK, LOCAL)]]
            for _ in range(count)
        ])  # fmt: skip
    elif kind == "hot_expert":
        ids = np.full((count, TOPK), LOCAL + 3)
    elif kind == "hot_bin":
        ids = np.full((dp, tokens, TOPK), LOCAL + 3)
        ids[:, -1] = LOCAL + 4 + np.arange(TOPK) % (LOCAL - 4)
    else:
        ids = np.stack([rng.permutation(slots)[:TOPK] for _ in range(count)])
    ids = ids.reshape(dp, tokens, TOPK)
    weights = rng.integers(0x3000, 0x3F80, ids.shape)
    weights = np.where(rng.random(ids.shape) < 0.2, 0, weights)
    weights = np.where(rng.random(ids.shape) < 0.03, 0x0011, weights)
    weights = np.where(rng.random(ids.shape) < 0.03, 0x7FC0, weights)
    if kind == "padded":
        ids[:, -tokens // 6 :] = -1
        weights[:, -tokens // 6 :] = 0
    if kind == "repeated":
        again = rng.random(ids.shape[:2]) < 0.3
        for k in (2, 5):
            ids[..., k] = np.where(again, ids[..., 0], ids[..., k])
    words = (ids.astype(np.int64) << 16) | weights
    return np.swapaxes(words, 1, 2).astype(np.int32)


def _tokens(rng, dp, hidden, tokens):
    rows = dp * tokens
    x = rng.standard_normal((rows, hidden)) * rng.uniform(0.01, 30, (rows, 1))
    x[3, 7] = np.inf
    x[5] = 0
    return x


def _tc_receive(counts, recv, sems, after=None):
    """Waits counts[e] rows on sems[e] for every semaphore, then copies the
    receive buffer out. ``after``: an operand it takes unread, so that it runs
    after the op making it."""
    tc_mesh = pltpu.create_tensorcore_mesh("tc", num_cores=1)
    sem_ref = jax.new_ref(sems, memory_space=pltpu.SEMAPHORE @ tc_mesh)
    # The kernel reads the rows where the copies land, once they have: XLA
    # must not stage the buffer in VMEM earlier.
    recv = pltpu.with_memory_space_constraint(recv, pltpu.HBM)
    num_sems = sems.shape[0]
    unread = () if after is None else (after,)

    def body(cnt_hbm, buf_ref, sem_r, *refs):
        out_ref, cnt_s = refs[-2:]
        pltpu.sync_copy(cnt_hbm, cnt_s)
        for e in range(num_sems):

            def wait(b, e=e):
                rows = buf_ref.at[pl.ds(0, b)]
                pltpu.make_async_copy(rows, rows, sem_r.at[e]).wait()

            n = cnt_s[e]

            @pl.loop(0, n // 64)
            def _(i):
                wait(64)

            b = 32
            while b:
                pl.when((n & b) != 0)(functools.partial(wait, b))
                b //= 2
        pltpu.sync_copy(buf_ref, out_ref)

    return pl.kernel(
        body,
        out_type=jax.ShapeDtypeStruct(recv.shape, recv.dtype),
        mesh=tc_mesh,
        scratch_types=[pltpu.SMEM(counts.shape, jnp.int32)],
        name="tc_wave_receive",
    )(counts, recv, sem_ref, *unread)


def _overwrite(rows, after):
    """Flips every bit of ``rows`` in place once ``after`` exists: XLA hands
    the rows' buffer to such an op as soon as the ops reading them exit."""

    def body(after_ref, rows_ref, out_ref, buf):
        del after_ref
        pltpu.sync_copy(rows_ref, buf)
        buf[...] = ~buf[...]
        pltpu.sync_copy(buf, out_ref)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    # In place where the copies read the rows: XLA must not stage them in VMEM.
    rows = pltpu.with_memory_space_constraint(rows, pltpu.HBM)
    return pl.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct(rows.shape, rows.dtype),
        in_specs=[pl.BlockSpec(memory_space=pl.ANY), hbm],
        out_specs=hbm,
        scratch_shapes=[pltpu.VMEM(rows.shape, rows.dtype)],
        input_output_aliases={1: 0},
        name="overwrite_rows",
    )(after, rows)


def _skew(x, me, i, dp):
    """Delays this member's dispatch by 0..(dp - 1) * 4 small matmuls,
    varying by call."""
    steps = lax.rem(me * 5 + i * 3, dp) * 4
    y = jnp.full((1024, 1024), 0.5, jnp.bfloat16)
    y = lax.fori_loop(
        0, steps, lambda _, y: jnp.dot(y, y, preferred_element_type=jnp.bfloat16), y
    )
    return lax.optimization_barrier((x, y))[0]


def _run(
    mesh,
    x,
    words,
    fits,
    *,
    skew,
    stages=(),
    overwrite=False,
):
    """Runs one dispatch into sender regions per call (leading axis of ``x``
    [calls, D * S, H], ``words`` [calls, D, K, S] and ``fits`` [calls, 1],
    all ones: `sc_local_send_plan` plans steps that fit) back to back in one
    jit. Returns per device [N_DEV, calls, ...]: received buffers, source
    rows, send rows, the route plan's group sizes, sentinels and
    token_sorted, the send table's header and the route plan's run table.
    ``overwrite``: each call overwrites its source rows in place as soon as
    XLA lets it, from right after its dispatch on, before the receive."""
    assert (np.asarray(fits) != 0).all(), "sc_local_send_plan plans no overflow"
    dp, tp = mesh.devices.shape
    tokens = words.shape[-1]
    assert sc_local_send_plan_supported(
        num_members=dp,
        num_tokens=tokens,
        topk=TOPK,
        local_num_experts=LOCAL,
        tp_size=tp,
    )
    recv_rows = dp * sender_region_rows(tokens, TOPK)

    def per_device(x, words, fits):
        me = lax.axis_index(DP_AXIS)
        ep = (me * tp + lax.axis_index(TP_AXIS))[None]

        def step(_, inputs):
            i, x, words, fits = inputs
            if skew:
                x = _skew(x, me, i, dp)
            rp = local_route_plan(
                words,
                ep,
                fits,
                local_num_experts=LOCAL,
                tp_size=tp,
                owner=True,
                rows=dp * tokens,
                routes=dp * tokens * TOPK,
                sender_regions=True,
            )
            # From this member's routing alone (every step fits).
            table = sc_local_send_plan(
                words[me],
                ep,
                num_members=dp,
                local_num_experts=LOCAL,
                tp_size=tp,
            )
            _, inv = _fp8_scales(x)
            # As the MoE layer passes them.
            src = jax.new_ref(fp8_source_rows(x, inv))
            sent = copy_send_rows_fp8(
                x,
                inv,
                jnp.arange(tokens, dtype=jnp.int32),
                jnp.full((1,), tokens, jnp.int32),
                tokens,
            )
            recv, sems, send_sem = sc_dispatch(
                src,
                table,
                axis=DP_AXIS,
                num_members=dp,
                num_waves=LOCAL,
                recv_rows=recv_rows,
                collective_id=COLLECTIVE_ID,
                stages=stages,
            )
            src = src[...]
            drained = sc_drain(send_sem, src, table, axis=DP_AXIS)
            after = None
            if overwrite:
                after = _overwrite(src, recv)
                src = ~after  # The source rows again, for the checks.
            counts = jnp.zeros((max(TABLE_HEADER, LOCAL + 1),), jnp.int32)
            counts = counts.at[:LOCAL].set(rp.group_sizes)
            counts = counts.at[LOCAL].set(rp.sentinels[0])
            out = after_drain(_tc_receive(counts, recv, sems, after=after), drained)
            outs = (
                out,
                src,
                sent,
                rp.group_sizes,
                rp.sentinels,
                rp.token_sorted,
                table[:1],
                rp.runs,
            )
            return None, outs

        calls = jnp.arange(x.shape[0], dtype=jnp.int32)
        outs = lax.scan(step, None, (calls, x, words, fits))[1]
        return tuple(o[None] for o in outs)

    f = jax.jit(
        jax.shard_map(
            per_device,
            mesh=mesh,
            in_specs=(P(None, DP_AXIS), P(), P()),
            out_specs=P((DP_AXIS, TP_AXIS)),
            check_vma=False,
        ),
        compiler_options=_FLAGS,
    )
    outs = f(
        jnp.asarray(x, jnp.bfloat16),
        jnp.asarray(words, jnp.int32),
        jnp.asarray(fits, jnp.int32),
    )
    return [np.asarray(o) for o in jax.block_until_ready(outs)]


def _expected(words, ep, fits):
    """Receiver ``ep``'s computed routes as (source member, token) in route
    order, and its group sizes."""
    ids = words >> 16
    local = ids - ep * LOCAL
    computed = (local >= 0) & (local < LOCAL) & bool(fits)
    s, k, t = np.nonzero(computed)
    e = local[s, k, t]
    order = np.lexsort((k, t, s, e))
    return s[order], t[order], np.bincount(e, minlength=LOCAL), computed


def _in_row(words, ep):
    """The capacity exchange's receive row of each (member, token) reaching
    ``ep``."""
    local = (words >> 16) - ep * LOCAL
    reach = ((local >= 0) & (local < LOCAL)).any(axis=1)
    return (np.cumsum(reach.reshape(-1)) - 1).reshape(reach.shape)


def _route_order(recv, runs, n):
    """The first ``n`` route-order rows of a receive buffer landed in sender
    regions, by the route plan's run table."""
    block = RUN_SLOTS * RUN_SLOTS
    start, length, land = runs[: 3 * block].reshape(3, block)
    rows = np.zeros((n, *recv.shape[1:]), recv.dtype)
    covered = np.zeros((n,), int)
    for i in np.flatnonzero(length):
        rows[start[i] : start[i] + length[i]] = recv[land[i] : land[i] + length[i]]
        covered[start[i] : start[i] + length[i]] += 1
    np.testing.assert_array_equal(covered, 1, err_msg="runs cover the routes once")
    return rows


def _check(mesh, words, fits, outs):
    dp, tp = mesh.devices.shape
    recv, src, sent, gs, sentinels, token_sorted, header, runs = outs
    np.testing.assert_array_equal(src, sent, err_msg="source rows")
    for dev in range(N_DEV):
        me, t = divmod(dev, tp)
        ep = me * tp + t
        for c in range(words.shape[0]):
            s_ord, t_ord, sizes, computed = _expected(words[c], ep, fits[c, 0])
            where = f"device {dev}, call {c}"
            np.testing.assert_array_equal(gs[dev, c], sizes, err_msg=where)
            n = len(s_ord)
            in_row = _in_row(words[c], ep)
            np.testing.assert_array_equal(
                token_sorted[dev, c, :n], in_row[s_ord, t_ord], err_msg=where
            )
            # Member s's source rows, as its device on this TP rank built them.
            rows = src[s_ord * tp + t, c, t_ord]
            got = _route_order(recv[dev, c], runs[dev, c], n)
            np.testing.assert_array_equal(got, rows, err_msg=where)
            hits = np.zeros((dp,), bool)
            for r in range(dp):
                hits[r] = _expected(words[c], r * tp + t, fits[c, 0])[3][me].any()
            senders = np.array(
                [_expected(words[c], ep, fits[c, 0])[3][s].any() for s in range(dp)]
            )
            assert sentinels[dev, c, 0] == np.sum(~senders), where
            sends = sum(
                _expected(words[c], r * tp + t, fits[c, 0])[3][me].sum()
                for r in range(dp)
            )
            assert header[dev, c, 0] == sends + np.sum(~hits), where


# (members, kind, tokens per member): the decode buckets of 48 and 128 tokens,
# a few of 32 and 12, and 2 members of 72 tokens.
REGION_CASES = [
    (dp, kind, tokens)
    for tokens in (48, 128)
    for dp in (4, 8)
    for kind in ("uniform", "skewed", "padded", "repeated", "hot_expert", "hot_bin")
] + [
    (2, "hot_rank", 72),
    (8, "uniform", 32),
    (4, "padded", 32),
    (8, "uniform", 12),
    (4, "skewed", 12),
]


@pytest.mark.multichip
@pytest.mark.timeout(900, method="thread")
@pytest.mark.parametrize(
    "dp, tokens, stages",
    [
        (4, 48, ((1, 4000),)),
        (8, 128, ((2, 8000),)),
        (8, 48, ((1, 2000), (3, 2000))),
        (8, 128, ((1, 4000),)),
    ],
)
def test_sc_dispatch_staged_back_to_back(dp, tokens, stages):
    """With members pausing before their later waves (one stage or two), the
    same rows land and waves, sentinels and the drain balance over
    back-to-back skewed calls (one with every route on one expert: the
    sentinel rows, past every wave, wait out the stages)."""
    mesh = _mesh(dp)
    tp = N_DEV // dp
    rng = np.random.default_rng(dp * 5 + tokens + len(stages))
    kinds = ["skewed", "uniform", "hot_expert", "repeated"]
    words = np.stack([_routing(rng, dp, tp, k, tokens) for k in kinds])
    fits = np.ones((len(kinds), 1), np.int32)
    x = np.stack([_tokens(rng, dp, 4096, tokens) for _ in kinds])
    outs = _run(mesh, x, words, fits, skew=True, stages=stages)
    _check(mesh, words, fits, outs)


@pytest.mark.parametrize(
    "stages",
    [
        ((0, 1000),),
        ((LOCAL + 1, 1000),),
        ((2, 1000), (1, 1000)),
        ((1, 1000), (1, 2000)),
        ((1, 0),),
    ],
)
def test_sc_dispatch_rejects_bad_stages(stages):
    """A stage before wave 1 or past the last wave, out of order, at the
    first wave of another stage, or without a delay is refused before
    tracing."""
    src = jnp.zeros((48, 8, 256), jnp.uint32)
    table = jnp.zeros((TABLE_HEADER + 512,), jnp.int32)
    with pytest.raises(ValueError, match="stages"):
        sc_dispatch(
            src,
            table,
            axis=DP_AXIS,
            num_members=4,
            num_waves=LOCAL,
            recv_rows=4 * 48 * TOPK,
            collective_id=COLLECTIVE_ID,
            stages=stages,
        )


@pytest.mark.multichip
@pytest.mark.timeout(900, method="thread")
@pytest.mark.parametrize("dp", [4, 8])
def test_sc_dispatch_reads_no_source_row_after_exit(dp):
    """The source rows overwritten in place as soon as XLA lets an op take
    their buffer, from right after the dispatch exits on: with every route
    on one expert, its receiver's links keep most rows in flight long after
    the copies are issued, yet every row lands as it was sent (the drain
    holds the rows until their copies are done)."""
    mesh = _mesh(dp)
    tp = N_DEV // dp
    rng = np.random.default_rng(dp * 11)
    words = _routing(rng, dp, tp, "hot_expert", 128)[None]
    fits = np.ones((1, 1), np.int32)
    x = _tokens(rng, dp, 8192, 128)[None]
    outs = _run(mesh, x, words, fits, skew=False, overwrite=True)
    _check(mesh, words, fits, outs)


@pytest.mark.multichip
@pytest.mark.timeout(900, method="thread")
@pytest.mark.parametrize("kind", ["uniform", "hot_expert"])
def test_sc_dispatch_reads_no_source_row_after_exit_staged(kind):
    """The overwrite above in the production regime: 8 members of 128
    tokens, rows of hidden 8192 and the waves from 2 on staged behind a
    12 us pause, as the 32-chip decode runs it."""
    mesh = _mesh(8)
    rng = np.random.default_rng(len(kind) * 13)
    words = _routing(rng, 8, 1, kind, 128)[None]
    fits = np.ones((1, 1), np.int32)
    x = _tokens(rng, 8, 8192, 128)[None]
    outs = _run(
        mesh,
        x,
        words,
        fits,
        skew=False,
        stages=((2, 12000),),
        overwrite=True,
    )
    _check(mesh, words, fits, outs)


@pytest.mark.multichip
@pytest.mark.timeout(900, method="thread")
@pytest.mark.parametrize("dp, kind, tokens", REGION_CASES)
def test_sc_dispatch_lands_rows_in_sender_regions(dp, kind, tokens):
    """One dispatch planned from each member's own routing: each receiver
    gets every computed route's row where the route plan's run table maps
    its route-plan position; waves and sentinels balance."""
    mesh = _mesh(dp)
    tp = N_DEV // dp
    rng = np.random.default_rng(dp * 11 + len(kind) + tokens)
    words = _routing(rng, dp, tp, kind, tokens)[None]
    fits = np.ones((1, 1), np.int32)
    x = _tokens(rng, dp, 8192, tokens)[None]
    _check(mesh, words, fits, _run(mesh, x, words, fits, skew=False))


@pytest.mark.multichip
@pytest.mark.timeout(900, method="thread")
@pytest.mark.parametrize(
    "dp, kind, tokens",
    [(8, "hot_expert", 48), (8, "uniform", 128), (4, "skewed", 48), (2, "padded", 128)],
)
def test_sc_dispatch_lands_rows_of_sixteen_local_experts(monkeypatch, dp, kind, tokens):
    """16 local experts per rank (512 experts on 16 chips), the most the
    route plan's run table holds: the sentinel wave is 16, past four bits.
    Every receiver gets every computed route's row where the run table maps
    it; waves and sentinels balance."""
    monkeypatch.setattr(sys.modules[__name__], "LOCAL", 16)
    mesh = _mesh(dp)
    tp = N_DEV // dp
    rng = np.random.default_rng(dp * 13 + len(kind) + tokens)
    words = _routing(rng, dp, tp, kind, tokens)[None]
    fits = np.ones((1, 1), np.int32)
    x = _tokens(rng, dp, 8192, tokens)[None]
    _check(mesh, words, fits, _run(mesh, x, words, fits, skew=False))


@pytest.mark.multichip
@pytest.mark.timeout(900, method="thread")
@pytest.mark.parametrize(
    "dp, tokens, stages",
    [(4, 48, ()), (8, 48, ()), (8, 128, ()), (2, 128, ()), (8, 128, ((2, 8000),))],
)
def test_sc_dispatch_sender_regions_back_to_back_skewed(dp, tokens, stages):
    """Six dispatches into sender regions in one jit, routing and tokens
    varying by call, members entering at different times (and, with
    ``stages``, pausing before their later waves): the barrier and the wave
    semaphores are reused by every call."""
    mesh = _mesh(dp)
    tp = N_DEV // dp
    rng = np.random.default_rng(dp * 5 + tokens)
    kinds = ["skewed", "uniform", "padded", "hot_expert", "repeated", "hot_rank"]
    words = np.stack([_routing(rng, dp, tp, k, tokens) for k in kinds])
    fits = np.ones((len(kinds), 1), np.int32)
    x = np.stack([_tokens(rng, dp, 4096, tokens) for _ in kinds])
    outs = _run(mesh, x, words, fits, skew=True, stages=stages)
    _check(mesh, words, fits, outs)


KINDS = ["uniform", "skewed", "hot_rank", "padded", "repeated", "hot_expert", "hot_bin"]


def _want_local_sends(words, ep, tp):
    """Rank ``ep``'s sends into sender regions in table order as (wave,
    destination - this member mod members, token, landing row): its routes to
    each destination at its region's rows in (local expert, token, k) order,
    a sentinel row for a destination it sends nothing."""
    dp, topk, tokens = words.shape
    me, my_tp = divmod(ep, tp)
    region = sender_region_rows(tokens, topk)
    ids = words[me] >> 16
    rank = np.where(ids >= 0, ids // LOCAL, -1)
    computed = (ids >= 0) & (rank < dp * tp) & (rank % tp == my_tp)
    sends = []
    for d in range(dp):
        k, t = np.nonzero(computed & (rank // tp == d))
        e = ids[k, t] % LOCAL
        rot = (d - me) % dp
        for i, j in enumerate(np.lexsort((k, t, e))):
            sends.append((e[j], rot, t[j], me * region + i))
        if not len(k):
            sends.append((LOCAL, rot, 0, dp * region + me))
    return sorted(sends)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "dp, tp, tokens, local",
    [
        (16, 4, 48, LOCAL),
        (16, 4, 128, LOCAL),
        (16, 4, 32, LOCAL),
        (16, 4, 12, LOCAL),
        (16, 4, 64, LOCAL),
        (16, 4, 100, LOCAL),
        (8, 1, 128, LOCAL),
        (4, 2, 48, LOCAL),
        (2, 4, 72, LOCAL),
        (8, 1, 128, 11),
        (4, 2, 48, 13),
    ],
)
@pytest.mark.parametrize("kind", KINDS)
def test_local_send_plan_lands_in_sender_regions(
    monkeypatch, dp, tp, tokens, local, kind
):
    """On one TPU: each send of the local plan names its landing row in its
    region of the destination's buffer, in wave, destination and token
    order, from the member's own routing only. Up to 64 tokens two k share a
    lane row, and at 64 the float32-packed landing row and slot come closest
    to 2^24; 12 and 100 tokens leave padding rows in each region.
    ``hot_expert`` lands 1280 routes in one bin at 128 tokens, ``hot_bin``
    1270 in one bin before the routes of higher bins (their send order
    counts past one byte). With up to 8 members a local expert has 8 bins,
    so 11 and 13 local experts (88 and 104 bins) pad the bins to whole
    16-row groups."""
    if jax.default_backend() != "tpu":
        pytest.skip("needs a TPU")
    monkeypatch.setattr(sys.modules[__name__], "LOCAL", local)
    rng = np.random.default_rng(dp * 10 + tp + len(kind) + tokens)
    words = _routing(rng, dp, tp, kind, tokens)
    ranks = dp * tp
    for ep in sorted({0, 1, tp, ranks - 1, *rng.integers(ranks, size=3).tolist()}):
        table = np.asarray(
            sc_local_send_plan(
                jnp.asarray(words[ep // tp]),
                jnp.array([ep], jnp.int32),
                num_members=dp,
                local_num_experts=LOCAL,
                tp_size=tp,
            )
        )
        where = f"rank {ep}"
        got = table[TABLE_HEADER : TABLE_HEADER + table[0]]
        got = np.stack(
            [
                got >> _WAVE_SHIFT,
                (got >> _DST_SHIFT) & ((1 << (_WAVE_SHIFT - _DST_SHIFT)) - 1),
                (got >> _SRC_SHIFT) & ((1 << (_DST_SHIFT - _SRC_SHIFT)) - 1),
                got & ((1 << _SRC_SHIFT) - 1),
            ],
            axis=1,
        )
        want = np.asarray(_want_local_sends(words, ep, tp))
        np.testing.assert_array_equal(got, want.reshape(got.shape), where)
        assert not table[TABLE_HEADER + table[0] :].any(), where


# Each send field at its largest value (the other fields as in the shape
# below): 4-bit destination members, 7-bit source tokens, 5-bit waves (the
# local experts and the sentinel wave), 15-bit landing rows (the route rows
# and one sentinel row per member).
_SEND_FIELD_LIMITS = {
    "num_members": 16,
    "num_tokens": 128,
    "local_num_experts": 31,
    "recv_rows": (1 << 15) - 8,
}
_SEND_SHAPE = dict(num_members=8, num_tokens=24, local_num_experts=8, recv_rows=1920)


@pytest.mark.parametrize("field", sorted(_SEND_FIELD_LIMITS))
def test_sc_dispatch_supported_refuses_a_send_past_its_field(field):
    """A send packs into one word up to each field's largest value, and not
    one past it."""
    limit = _SEND_FIELD_LIMITS[field]
    assert sc_dispatch_supported(**dict(_SEND_SHAPE, **{field: limit}))
    assert not sc_dispatch_supported(**dict(_SEND_SHAPE, **{field: limit + 1}))


# 8 members of 24 tokens, top-10, 8 local experts, TP 1: taken. Each case
# misses one requirement: the 4-bit destination field, a lane row of tokens
# (and the 7-bit source field), top-k at most 15, the 5-bit wave field with
# the sentinel wave, an exact multiply-shift division of the expert ids by
# the local experts (31 local experts on 16 x 128 ranks) and of the ranks by
# the TP size (TP 6144 on 16 x 6144 ranks).
_SEND_PLAN_SHAPE = dict(
    num_members=8, num_tokens=24, topk=10, local_num_experts=8, tp_size=1
)
_SEND_PLAN_REFUSALS = {
    "num_members": dict(num_members=17),
    "num_tokens": dict(num_tokens=129),
    "topk": dict(topk=16),
    "local_num_experts": dict(local_num_experts=32),
    "local_expert_divider": dict(num_members=16, tp_size=128, local_num_experts=31),
    "tp_divider": dict(num_members=16, tp_size=6144),
}


@pytest.mark.parametrize("case", sorted(_SEND_PLAN_REFUSALS))
def test_local_send_plan_refuses_each_unsupported_shape(case):
    """`sc_local_send_plan_supported` is False for a shape that misses one
    requirement, and `sc_local_send_plan` raises on it before building its
    kernel."""
    assert sc_local_send_plan_supported(**_SEND_PLAN_SHAPE)
    shape = dict(_SEND_PLAN_SHAPE, **_SEND_PLAN_REFUSALS[case])
    assert not sc_local_send_plan_supported(**shape)
    routes = jnp.zeros((shape["topk"], shape["num_tokens"]), jnp.int32)
    with pytest.raises(ValueError, match="sc_local_send_plan does not take"):
        sc_local_send_plan(
            routes,
            jnp.zeros((1,), jnp.int32),
            num_members=shape["num_members"],
            local_num_experts=shape["local_num_experts"],
            tp_size=shape["tp_size"],
        )


# The 16-chip decode benchmark's exchange (Qwen3.8-2.4T, DP8 x TP4, EP32).
_DECODE_LAYOUT = dict(
    num_members=8, tp_size=4, local_num_experts=16, hidden=8192, topk=10
)


def _tuned_stages(monkeypatch, chip, **changes):
    monkeypatch.setattr(
        pltpu, "get_tpu_info", lambda: pltpu.get_tpu_info_for_chip(chip, 1)
    )
    return tuned_stages(**dict(_DECODE_LAYOUT, **changes))


def test_tuned_stages_of_the_decode_benchmark(monkeypatch):
    """On TPU v7x the 16-chip decode benchmark's layout pauses 12,000 ns
    before each member's first row of wave 2 (its third local expert) or
    later."""
    stages = _tuned_stages(monkeypatch, pltpu.ChipVersion.TPU_7X)
    assert stages == ((2, 12000),)


@pytest.mark.parametrize(
    "chip, changes",
    [
        (pltpu.ChipVersion.TPU_V6E, {}),
        (pltpu.ChipVersion.TPU_8I, {}),
        # The 32-chip layout: DP 16, 8 local experts.
        (pltpu.ChipVersion.TPU_7X, dict(num_members=16, local_num_experts=8)),
        (pltpu.ChipVersion.TPU_7X, dict(tp_size=2)),
        (pltpu.ChipVersion.TPU_7X, dict(hidden=4096)),
        (pltpu.ChipVersion.TPU_7X, dict(topk=8)),
    ],
)
def test_tuned_stages_leave_other_layouts_unpaused(monkeypatch, chip, changes):
    """Another chip, or one field of the layout changed: no stages."""
    assert _tuned_stages(monkeypatch, chip, **changes) == ()


def test_tuned_stages_warn_once_of_a_layout_they_do_not_list(monkeypatch):
    """A layout TUNED_STAGES does not list logs one warning that names it,
    however often its stages are asked for; a listed layout logs none."""
    import logging

    import vllm.logger as vllm_logger

    from tests.log_capture import captured_records
    from vllm_torchtpu.models.qwen3_5.experimental.kernels.sc_dispatch import logger

    chip = pltpu.ChipVersion.TPU_7X
    unlisted = StageLayout(chip, **dict(_DECODE_LAYOUT, topk=8))
    vllm_logger._print_warning_once.cache_clear()
    with captured_records(logger) as records:
        assert _tuned_stages(monkeypatch, chip) == ((2, 12000),)
        for _ in range(2):
            assert _tuned_stages(monkeypatch, chip, topk=8) == ()
    assert [r.levelno for r in records] == [logging.WARNING]
    assert str(unlisted) in records[0].getMessage()


def test_tuned_stages_pass_the_dispatch_stage_check():
    """Every entry's stages are what `sc_dispatch` takes for the layout's
    waves (its local experts): increasing first waves in [1, waves] and
    positive pauses."""
    for layout, stages in TUNED_STAGES.items():
        firsts = [first for first, _ in stages]
        assert firsts == sorted(set(firsts)), layout
        assert all(
            0 < first <= layout.local_num_experts and nanos > 0
            for first, nanos in stages
        ), layout
