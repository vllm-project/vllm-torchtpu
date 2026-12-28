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
"""Host tables of the push-dispatch fused EP MoE, checked on CPU.

The push build moves rows by the segment table and reads them back by v2's
routing plan, so the two must agree on every row: a segment's destination
row is where v2's slab places that (expert, source) run, and its source row
is where the local sort put the run. The plan builder itself must also stay
value-identical to v2's.
"""

import itertools

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from vllm_torchtpu.kernels.experimental.push_fused_moe import (  # noqa: E402
    host as push_host,
)
from vllm_torchtpu.kernels.fused_moe.v2 import host  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_backend():
    """Keep every array in this file off the accelerator."""
    with jax.default_device(jax.devices("cpu")[0]):
        yield


# Decode-sized, prefill-sized (the windowed rank pass) and a small geometry.
GEOMETRIES = [
    pytest.param(8, 64, 64, 10, id="decode_t64_ep8_g64"),
    pytest.param(8, 512, 64, 10, id="prefill_t512_ep8_g64"),
    pytest.param(4, 128, 32, 8, id="ep4_g32_topk8"),
]


def _routing(ep, t_local, g_local, topk, *, skew, seed):
    """Global top-k ids [T, topk] (some rows routed nowhere) and plan kwargs."""
    e_total = g_local * ep
    T = t_local * ep
    rng = np.random.default_rng(seed)
    if skew:
        # Low concurrency: few experts selected at all, most runs empty. A
        # token still selects an expert at most once, as top-k does.
        hot = rng.choice(e_total, size=max(topk, e_total // 12), replace=False)
        idx = np.stack([rng.choice(hot, size=topk, replace=False) for _ in range(T)])
    else:
        idx = np.stack([rng.permutation(e_total)[:topk] for _ in range(T)])
    idx[rng.random(T) < 0.05] = e_total  # rows that route nowhere
    capacity = 128
    kwargs = dict(
        e_total=e_total,
        ep=ep,
        t_local=t_local,
        block=host.routing_block(t_local, topk),
        tile_m=capacity,
        shard_stride=host.ragged_stride_bound(T, topk, e_total, capacity),
    )
    return idx.astype(np.int32), kwargs


def _counts(idx, ep, t_local, e_total):
    """rows_by_dest [ep, e_total]: each source shard's pairs per expert."""
    return np.stack(
        [
            np.bincount(
                idx[s * t_local : (s + 1) * t_local].reshape(-1),
                minlength=e_total + 1,
            )[:e_total]
            for s in range(ep)
        ]
    ).astype(np.int32)


def _gathered(idx, me, kw):
    ep, t_local, block, e_total = kw["ep"], kw["t_local"], kw["block"], kw["e_total"]
    topk = idx.shape[1]
    blocks = jnp.asarray(idx.reshape(-1, block))
    per_dest = t_local * topk // block
    local = blocks[me * per_dest : (me + 1) * per_dest]
    return host.GatheredPairs(
        expert_blocks=blocks,
        local_blocks=local,
        block_hist=host.pair_block_hist(local, e_total),
        rows_by_dest=jnp.asarray(_counts(idx, ep, t_local, e_total)),
        n_tokens=ep * t_local,
        topk=topk,
    )


@pytest.mark.parametrize("ep,t_local,g_local,topk", GEOMETRIES)
@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
def test_sharded_plan_matches_v2(ep, t_local, g_local, topk, skew):
    idx, kw = _routing(ep, t_local, g_local, topk, skew=skew, seed=0)
    for me in (0, ep - 1):
        gathered = _gathered(idx, me, kw)
        want = host.build_routing_tables_sharded(
            None, jnp.int32(me), gathered=gathered, **kw
        )
        got = push_host.build_routing_tables_sharded(
            jnp.int32(me),
            gathered,
            push_host.run_tables(gathered.rows_by_dest),
            **kw,
        )
        for field in want._fields:
            np.testing.assert_array_equal(
                np.asarray(getattr(got, field)),
                np.asarray(getattr(want, field)),
                err_msg=f"shard {me}, {field}",
            )


@pytest.mark.parametrize("ep,t_local,g_local,topk", GEOMETRIES)
def test_local_sort_activations(ep, t_local, g_local, topk):
    idx, kw = _routing(ep, t_local, g_local, topk, skew=True, seed=1)
    e_total = kw["e_total"]
    mine = idx[:t_local]
    counts = np.bincount(mine.reshape(-1), minlength=e_total + 1)[:e_total]
    rows = np.arange(t_local, dtype=np.float32)[:, None, None] * np.ones((1, 2, 128))
    q_sorted, seg_start = push_host.local_sort_activations(
        jnp.asarray(mine.reshape(-1)),
        jnp.asarray(counts),
        jnp.asarray(rows),
        e_total=e_total,
        topk=topk,
    )
    want_tokens = [t for e in range(e_total) for t in range(t_local) if e in mine[t]]
    n = len(want_tokens)
    np.testing.assert_array_equal(np.asarray(q_sorted)[:n, 0, 0], want_tokens)
    np.testing.assert_array_equal(np.asarray(seg_start), np.cumsum(counts) - counts)


@pytest.mark.parametrize("ep,t_local,g_local,topk", GEOMETRIES)
@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
def test_segments_land_on_the_plans_slab_rows(ep, t_local, g_local, topk, skew):
    idx, kw = _routing(ep, t_local, g_local, topk, skew=skew, seed=2)
    e_total = kw["e_total"]
    rows_by_dest = _counts(idx, ep, t_local, e_total)
    runs = push_host.run_tables(jnp.asarray(rows_by_dest))
    plan = host.build_routing_tables(jnp.asarray(idx), **kw)
    expert_base = np.asarray(plan.expert_base)
    run_start = np.asarray(plan.run_start_aligned)
    visit = np.stack(
        [
            np.asarray(
                host.expert_visit_list(
                    np.asarray(runs[3]).reshape(ep, g_local)[d], g_local
                )[0]
            )
            for d in range(ep)
        ]
    )
    for me in (0, ep - 1):
        counts = rows_by_dest[me]
        seg_start = np.cumsum(counts) - counts
        seg, meta, visit_all = push_host.push_dispatch_segments(
            runs[3],
            runs[2],
            jnp.asarray(rows_by_dest),
            jnp.int32(me),
            jnp.asarray(seg_start),
            e_total=e_total,
            ep=ep,
        )
        seg, meta = np.asarray(seg), np.asarray(meta)
        np.testing.assert_array_equal(np.asarray(visit_all), visit)
        S = ep * g_local
        sent = remote = 0
        for v in range(g_local):
            for d in range(ep):
                p = v * ep + d
                a = int(seg[p])
                assert a >> 24 == d
                n = a & 65535
                e = visit[d, v]
                if e < 0 or n == 0:
                    continue
                ge = d * g_local + e
                assert (a >> 16) & 255 == e
                assert n == counts[ge]
                assert seg[S + p] == seg_start[ge]
                # The run's first row in d's own slab, as v2's plan has it.
                assert seg[2 * S + p] == (
                    expert_base[ge] - d * kw["shard_stride"] + run_start[ge, me]
                )
                sent += n
                remote += n * (d != me)
        recv = rows_by_dest[:, me * g_local : (me + 1) * g_local].sum(axis=0)
        np.testing.assert_array_equal(meta[g_local + 1 : 2 * g_local + 1], recv)
        assert meta[2 * g_local + 1] == remote
        assert meta[2 * g_local + 2] == sent == counts.sum()
        # The dispatch loops stop at meta[0]: no segment at or past it has rows.
        rows_sh = np.asarray(runs[3]).reshape(ep, g_local)
        assert meta[0] == (rows_sh > 0).sum(axis=1).max()
        assert not (seg[meta[0] * ep : S] & 65535).any()


def test_to_slots_splits_rows_over_replicas():
    from vllm_torchtpu.kernels.experimental.push_fused_moe.layer import _to_slots

    # Expert 0 has two copies (slots 3, 7); experts 1 and 2 one each.
    table = np.array([[3, 7], [5, -1], [0, -1]], np.int32)
    ids = np.array([[0, 1], [0, 2], [2, 0]], np.int32)
    got = np.asarray(_to_slots(jnp.asarray(ids), jnp.asarray(table), jnp.int32(4)))
    # Row r takes replica (4 + r) mod (copies of its expert).
    np.testing.assert_array_equal(got, [[3, 5], [7, 0], [0, 3]])


@pytest.mark.parametrize("replicas", [1, 2, 10])
def test_to_slots_forms_agree(replicas):
    """Both forms return exactly the table entry the definition names, at
    the served sizes (288 rows, top-6, 384 experts over 400 slots), for
    every row base parity and an out-of-range id."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.layer import _to_slots

    rng = np.random.default_rng(replicas)
    experts, rows, topk = 384, 288, 6
    n_rep = np.ones(experts, np.int32)
    n_rep[rng.choice(experts, 16, replace=False)] = rng.integers(1, replicas + 1, 16)
    perm = rng.permutation(experts + 16 * replicas)
    table = np.full((experts, replicas), -1, np.int32)
    k = 0
    for e in range(experts):
        table[e, : n_rep[e]] = perm[k : k + n_rep[e]]
        k += n_rep[e]
    ids = np.stack([rng.choice(experts, topk, replace=False) for _ in range(rows)])
    ids[3, 2] = experts  # a row's no-route sentinel
    for row_base, onehot in itertools.product((0, 5, 4 * rows), (False, True)):
        got = np.asarray(
            _to_slots(
                jnp.asarray(ids, jnp.int32),
                jnp.asarray(table),
                row_base,
                onehot=onehot,
            )
        )
        e = np.clip(ids, 0, experts - 1)
        token = row_base + np.arange(rows)[:, None]
        want = table[e, token % n_rep[e]]
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize(
    "t_local,e_total,topk",
    [
        pytest.param(64, 32, 4, id="t64_e32_k4"),
        pytest.param(288, 384, 6, id="t288_e384_k6"),
        pytest.param(513, 416, 6, id="t513_e416_k6"),
        pytest.param(1024, 384, 8, id="t1024_e384_k8"),
        pytest.param(2048, 416, 6, id="t2048_e416_k6"),
    ],
)
@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
def test_local_sort_paths_agree(monkeypatch, t_local, e_total, topk, skew):
    """The prefill argsort path and the decode count path give the same
    q_sorted (every row, padding included) and seg_start."""
    rng = np.random.default_rng(t_local + e_total + topk + skew)
    if skew:
        hot = rng.choice(e_total, size=max(topk, e_total // 12), replace=False)
        mine = np.stack(
            [rng.choice(hot, size=topk, replace=False) for _ in range(t_local)]
        )
    else:
        mine = np.stack([rng.permutation(e_total)[:topk] for _ in range(t_local)])
    mine[rng.random(t_local) < 0.05] = e_total  # rows that route nowhere
    counts = np.bincount(mine.reshape(-1), minlength=e_total + 1)[:e_total]
    rows = np.arange(t_local, dtype=np.float32)[:, None, None] * np.ones((1, 1, 128))
    args = (jnp.asarray(mine.reshape(-1)), jnp.asarray(counts), jnp.asarray(rows))
    results = []
    # count path, its bf16-count form, then the argsort path
    for threshold, bf16 in ((t_local, False), (t_local, True), (t_local - 1, False)):
        monkeypatch.setattr(push_host, "ARGSORT_MIN_TOKENS", threshold)
        results.append(
            push_host.local_sort_activations(
                *args, e_total=e_total, topk=topk, bf16_counts=bf16
            )
        )
    (q_count, s_count), (q_bf16, s_bf16), (q_sort, s_sort) = results
    np.testing.assert_array_equal(np.asarray(q_sort), np.asarray(q_count))
    np.testing.assert_array_equal(np.asarray(s_sort), np.asarray(s_count))
    np.testing.assert_array_equal(np.asarray(q_bf16), np.asarray(q_count))
    np.testing.assert_array_equal(np.asarray(s_bf16), np.asarray(s_count))
    want = [t for e in range(e_total) for t in range(t_local) if e in mine[t]]
    np.testing.assert_array_equal(np.asarray(q_sort)[: len(want), 0, 0], want)


@pytest.mark.parametrize("n", [1, 7, 384])
def test_cumsum_small_equals_jnp_cumsum(n):
    """local_sort_tokens' masked-sum segment ends equal jnp.cumsum."""
    counts = jnp.asarray(np.random.default_rng(n).integers(0, 97, n), jnp.int32)
    got = push_host._cumsum_small(counts)
    assert got.dtype == jnp.int32
    np.testing.assert_array_equal(np.asarray(got), np.asarray(jnp.cumsum(counts)))


@pytest.mark.parametrize("n,repeats", [(4608, 6), (3840, 3), (2304, 6), (200, 6)])
def test_repeat_bits_equals_jnp_repeat(n, repeats):
    """Every i32 bit pattern (negatives, NaN and inf f32 patterns among them)
    comes back exactly, at the served scale-slab sizes and a ragged one."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.layer import _repeat_bits

    rng = np.random.default_rng(n)
    bits = rng.integers(-(2**31), 2**31, n, dtype=np.int64).astype(np.int32)
    bits[:4] = np.array([np.nan, np.inf, -np.inf, -0.0], np.float32).view(np.int32)
    got = np.asarray(_repeat_bits(jnp.asarray(bits), repeats))
    np.testing.assert_array_equal(got, np.repeat(bits, repeats))


@pytest.mark.parametrize("n,scale_rows", [(768, 11), (3072, 11), (4096, 21)])
def test_scale_slab_onehot_equals_the_scatter(n, scale_rows):
    """The one-hot scale slab is the drop-mode scatter-add bit for bit when
    every routed pair has a slab row of its own: any bit pattern, rows left
    unwritten, and off-slab sentinels dropped."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.layer import (
        _scale_slab_onehot,
    )

    rng = np.random.default_rng(n)
    cells = scale_rows * 128
    rows = rng.permutation(cells)[: min(n, cells - 7)]
    slab_row = np.full(n, cells + 5, np.int32)  # off-slab: dropped
    slab_row[rng.permutation(n)[: rows.size]] = rows
    bits = rng.integers(-(2**31), 2**31, n, dtype=np.int64).astype(np.int32)
    bits[:4] = np.array([np.nan, np.inf, -np.inf, -0.0], np.float32).view(np.int32)
    want = (
        jnp.zeros((cells,), jnp.int32)
        .at[jnp.asarray(slab_row)]
        .add(jnp.asarray(bits), mode="drop")
    )
    got = _scale_slab_onehot(jnp.asarray(slab_row), jnp.asarray(bits), scale_rows)
    np.testing.assert_array_equal(
        np.asarray(got).view(np.int32).reshape(-1), np.asarray(want)
    )


@pytest.mark.parametrize("n_pre", [1, 2, 3, 25])
@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
def test_dispatch_tables_match_the_decoded_segments(n_pre, skew):
    """push_dispatch_tables' extra outputs equal what the layer decodes out
    of push_dispatch_segments' tables, at the DP16 geometry (ep 16, 25 slots,
    288 rows, top-6) for every rank parity."""
    ep, t_local, g_local, topk = 16, 288, 25, 6
    idx, kw = _routing(ep, t_local, g_local, topk, skew=skew, seed=5)
    e_total = kw["e_total"]
    n_pre = min(n_pre, g_local)
    rows_by_dest = jnp.asarray(_counts(idx, ep, t_local, e_total))
    runs = push_host.run_tables(rows_by_dest)
    for me in (0, 1, ep - 1):
        counts = np.asarray(rows_by_dest)[me]
        seg_start = jnp.asarray(np.cumsum(counts) - counts)
        args = (runs[3], runs[2], rows_by_dest, jnp.int32(me), seg_start)
        seg0, meta0, visit0 = (
            np.asarray(a)
            for a in push_host.push_dispatch_segments(*args, e_total=e_total, ep=ep)
        )
        seg, meta, visit_all, my_visit, counts_sc = (
            np.asarray(a)
            for a in push_host.push_dispatch_tables(
                *args, e_total=e_total, ep=ep, n_pre=n_pre
            )
        )
        np.testing.assert_array_equal(seg, seg0)
        np.testing.assert_array_equal(visit_all, visit0)
        np.testing.assert_array_equal(my_visit, visit0[me])
        S = ep * g_local
        seg_n = (seg0[:S] & 65535).reshape(g_local, ep)
        remote = seg_n * (np.arange(ep)[None, :] != me)
        want_meta = meta0.copy()
        want_meta[2 * g_local + 1] = remote[n_pre:].sum()
        np.testing.assert_array_equal(meta, want_meta)
        recv = meta0[g_local + 1 : 2 * g_local + 1]
        rows_at_v = recv[visit0[me][:n_pre]]
        want_sc = [
            rows_at_v[0::2].sum(),
            rows_at_v[1::2].sum(),
            remote[0:n_pre:2].sum(),
            remote[1:n_pre:2].sum(),
            0,
            0,
            0,
            0,
        ]
        np.testing.assert_array_equal(counts_sc, want_sc)


@pytest.mark.parametrize("n_pre", [1, 2, 25])
@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
def test_table_kernel_matches_the_xla_tables(n_pre, skew):
    """plan_kernel.build_push_tables (interpret mode) gives exactly the XLA
    dispatch and shard tables at the DP16 geometry, for several ranks."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.plan_kernel import (
        build_push_tables,
    )

    ep, t_local, g_local, topk = 16, 288, 25, 6
    idx, kw = _routing(ep, t_local, g_local, topk, skew=skew, seed=11)
    e_total = kw["e_total"]
    rows_by_dest = jnp.asarray(_counts(idx, ep, t_local, e_total))
    runs = push_host.run_tables(rows_by_dest)
    plan = host.build_routing_tables(jnp.asarray(idx), **kw)
    for me in (0, 3, ep - 1):
        counts = np.asarray(rows_by_dest)[me]
        seg_start = jnp.asarray(np.cumsum(counts) - counts)
        want_seg, want_meta, _, want_visit, want_sc = push_host.push_dispatch_tables(
            runs[3], runs[2], rows_by_dest, jnp.int32(me), seg_start,
            e_total=e_total, ep=ep, n_pre=n_pre,
        )  # fmt: skip
        blocks = host.shard_transport_tables_in_blocks(plan, me, e_total=e_total, ep=ep)
        rows_t = host.shard_push_tables_in_rows(plan, me, e_total=e_total, ep=ep)
        want_er, want_sb = host.shard_expert_slabs(plan, me, e_total=e_total, ep=ep)
        want_counts = host.shard_count_vector(plan, want_er, me, e_total=e_total, ep=ep)
        got = build_push_tables(
            rows_by_dest, seg_start, jnp.int32(me), ep=ep, n_pre=n_pre,
            tile_m=kw["tile_m"], interpret=True,
        )  # fmt: skip
        seg, meta, visit, sc, kt, er, sb, cnt, _ = (
            jax.tree.map(np.asarray, x) for x in got
        )
        np.testing.assert_array_equal(seg, np.asarray(want_seg))
        np.testing.assert_array_equal(meta, np.asarray(want_meta))
        np.testing.assert_array_equal(visit, np.asarray(want_visit))
        np.testing.assert_array_equal(sc, np.asarray(want_sc))
        # The table kernel builds the expert kernel's [ep, g_local] layout.
        for k, want in enumerate((*blocks[:3], blocks[5], rows_t[0])):
            np.testing.assert_array_equal(kt[k], np.asarray(want).T, err_msg=str(k))
        np.testing.assert_array_equal(er, np.asarray(want_er))
        np.testing.assert_array_equal(sb, np.asarray(want_sb))
        np.testing.assert_array_equal(cnt, np.asarray(want_counts))


@pytest.mark.parametrize("mode", [1, 2])
@pytest.mark.parametrize("n_pre", [1, 2, 3])
@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
def test_light_prepush_only_reorders_the_visits(mode, n_pre, skew):
    """With light_prepush the table kernel visits the n_pre lightest experts
    first (lightest at 0), then the rest most rows first (1) or rising to
    the heaviest and falling back (2); the shard tables
    the expert kernel reads per expert are unchanged, and the pre-push
    counts follow the new first positions."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.plan_kernel import (
        build_push_tables,
    )

    ep, t_local, g_local, topk = 16, 288, 25, 6
    idx, kw = _routing(ep, t_local, g_local, topk, skew=skew, seed=13)
    e_total = kw["e_total"]
    rows_by_dest = jnp.asarray(_counts(idx, ep, t_local, e_total))
    for me in (0, 3, ep - 1):
        counts = np.asarray(rows_by_dest)[me]
        seg_start = jnp.asarray(np.cumsum(counts) - counts)
        base, light = (
            [
                jax.tree.map(np.asarray, x)
                for x in build_push_tables(
                    rows_by_dest,
                    seg_start,
                    jnp.int32(me),
                    ep=ep,
                    n_pre=n_pre,
                    tile_m=kw["tile_m"],
                    interpret=True,
                    light_prepush=lp,
                )  # fmt: skip
            ]
            for lp in (0, mode)
        )
        for k in (4, 5, 6, 7, 8):
            jax.tree.map(np.testing.assert_array_equal, light[k], base[k])
        recv = np.asarray(rows_by_dest)[:, me * g_local : (me + 1) * g_local].sum(0)
        n_live = int((recv > 0).sum())
        lp = min(n_pre, n_live)
        order = list(base[2][:n_live])
        rest = order[: n_live - lp]
        if mode == 2:
            rest = rest[1::2][::-1] + rest[0::2]
        want = order[n_live - lp :][::-1] + rest
        np.testing.assert_array_equal(light[2][:n_live], want)
        assert light[3][0] + light[3][1] == recv[want[:lp]].sum()


@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
def test_plan_from_kernel_tables_matches_the_sharded_plan(skew):
    """routing_pairs_from_tables, fed the table kernel's plan tables
    (interpret mode), gives the sharded plan's pos, mirror_pos and
    local_slab_rows exactly, at the DP16 geometry."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.plan_kernel import (
        build_push_tables,
    )

    ep, t_local, g_local, topk = 16, 288, 25, 6
    idx, kw = _routing(ep, t_local, g_local, topk, skew=skew, seed=13)
    for me in (0, 7, ep - 1):
        gathered = _gathered(idx, me, kw)
        rows_by_dest = gathered.rows_by_dest
        want = push_host.build_routing_tables_sharded(
            jnp.int32(me), gathered, push_host.run_tables(rows_by_dest), **kw
        )
        want_slab = host.local_slab_rows(want, me, shard_stride=kw["shard_stride"])
        counts = np.asarray(rows_by_dest)[me]
        seg_start = jnp.asarray(np.cumsum(counts) - counts)
        tables = build_push_tables(
            rows_by_dest, seg_start, jnp.int32(me), ep=ep, n_pre=2,
            tile_m=kw["tile_m"], interpret=True,
        )[8]  # fmt: skip
        pos, mirror_pos, slab_row = push_host.routing_pairs_from_tables(
            jnp.int32(me),
            gathered,
            *tables,
            e_total=kw["e_total"],
            ep=ep,
            t_local=t_local,
            block=kw["block"],
            shard_stride=kw["shard_stride"],
        )
        np.testing.assert_array_equal(np.asarray(pos), np.asarray(want.pos))
        np.testing.assert_array_equal(
            np.asarray(mirror_pos), np.asarray(want.mirror_pos)
        )
        np.testing.assert_array_equal(np.asarray(slab_row), np.asarray(want_slab))


@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
@pytest.mark.parametrize(
    "t_local,topk", [(16, 6), (16, 8), (8, 6), (32, 6), (32, 8), (64, 6)]
)
def test_pair_tables_kernel_matches_the_xla_plan(t_local, topk, skew):
    """plan_kernel.build_pair_tables (interpret mode), fed the exchanged
    payload and the table kernel's plan tables, gives routing_pairs_from_tables'
    pos and mirror_pos and the drop-mode scale-slab scatter exactly, at the
    served decode geometry (ep 8, 48 slots), rows routed nowhere included."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.layer import (
        _exchange_layout,
        _pack_routing_exchange,
    )
    from vllm_torchtpu.kernels.experimental.push_fused_moe.plan_kernel import (
        build_pair_tables,
        build_push_tables,
        pair_tables_apply,
    )

    ep, g_local = 8, 48
    idx, kw = _routing(ep, t_local, g_local, topk, skew=skew, seed=17 + topk)
    e_total = kw["e_total"]
    layout = _exchange_layout(t_local, topk, e_total, True)
    scale_rows = host.act_scale_slab_rows(kw["shard_stride"])
    assert pair_tables_apply(t_local, topk, layout[0], scale_rows)
    rng = np.random.default_rng(t_local + topk)
    bits = rng.integers(-(2**31), 2**31, (ep, t_local), dtype=np.int64)
    bits = jnp.asarray(bits.astype(np.int32))
    blocks = idx.reshape(ep, t_local * topk // kw["block"], kw["block"])
    counts = _counts(idx, ep, t_local, e_total)
    payload = jnp.stack(
        [
            _pack_routing_exchange(
                jnp.asarray(blocks[s].reshape(-1)), bits[s], counts[s], layout
            )
            for s in range(ep)
        ]
    )
    rows = -(-layout[2] // 128)
    out = jnp.pad(payload, ((0, 0), (0, rows * 128 - layout[2]))).reshape(ep, rows, 128)
    for me in (0, 5, ep - 1):
        gathered = _gathered(idx, me, kw)
        seg_start = jnp.asarray(np.cumsum(counts[me]) - counts[me])
        tables = build_push_tables(
            gathered.rows_by_dest, seg_start, jnp.int32(me), ep=ep, n_pre=2,
            tile_m=kw["tile_m"], interpret=True,
        )[8]  # fmt: skip
        want_pos, want_mir, slab_row = push_host.routing_pairs_from_tables(
            jnp.int32(me),
            gathered,
            *tables,
            e_total=e_total,
            ep=ep,
            t_local=t_local,
            block=kw["block"],
            shard_stride=kw["shard_stride"],
        )
        want_slab = (
            jnp.zeros((scale_rows * 128,), jnp.int32)
            .at[slab_row]
            .add(jnp.repeat(bits.reshape(-1), topk), mode="drop")
        )
        pos, mir, slab = build_pair_tables(
            out, *tables, jnp.int32(me), ep=ep, t_local=t_local, topk=topk,
            block=kw["block"], e_total=e_total, scale_rows=scale_rows,
            interpret=True,
        )  # fmt: skip
        np.testing.assert_array_equal(np.asarray(pos), np.asarray(want_pos))
        np.testing.assert_array_equal(np.asarray(mir), np.asarray(want_mir))
        np.testing.assert_array_equal(
            np.asarray(slab).view(np.int32).reshape(-1), np.asarray(want_slab)
        )


@pytest.mark.parametrize("replicas", [0, 4])
@pytest.mark.parametrize("t_local", [32, 64])
def test_scale_slab_on_lanes_matches_the_column_build(t_local, replicas, monkeypatch):
    """pair_tables_values' scale slab with each source's pairs on lanes is
    bit-identical to the column build, on hot-skewed payloads of primary
    slots from idle to all-busy sources, with replica moves, at 2 and 3 pair
    rows (where pair_tables_values takes it)."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe import plan_kernel

    ep, g, topk, block = 8, 48 + replicas, 6, 32
    e_total, n_rows = ep * g, plan_kernel.pair_payload_rows(t_local, topk)
    scale_rows = -(-t_local * topk * ep // 128) + 2
    rng = np.random.default_rng(t_local + replicas)

    def primary(k):
        return rng.integers(0, ep, k) * g + rng.integers(0, g - replicas, k)

    for trial in range(12):
        pay = np.full((ep, n_rows + 1, 128), e_total, np.int32)
        for s in np.flatnonzero(rng.random(ep) < (trial + 1) / 12):
            n = int(rng.integers(1, t_local + 1)) * topk
            hot = primary(8)
            pairs = np.where(rng.random(n) < 0.5, rng.choice(hot, n), primary(n))
            pay[s, :n_rows].reshape(-1)[:n] = pairs
        pay[:, n_rows] = rng.integers(-(2**31), 2**31, (ep, 128), dtype=np.int64)
        run = rng.integers(0, scale_rows * 128 - t_local * topk, (ep, 128))
        rb = jnp.asarray(rng.integers(0, 4096, (1, 512)).astype(np.int32))
        moved = jnp.asarray((rng.random((1, 128)) < 0.3).astype(np.int32))
        slabs = []
        for lanes in (False, True):
            monkeypatch.setattr(plan_kernel, "SLAB_PAIRS_ON_LANES", lanes)
            *_, slab = plan_kernel.pair_tables_values(
                jnp.int32(trial % ep), jnp.asarray(pay), rb, rb,
                jnp.asarray(run.astype(np.int32)), moved if replicas else None,
                ep=ep, g=g, t_local=t_local, topk=topk, block=block,
                e_total=e_total, scale_rows=scale_rows, replicas=replicas,
                parts=("slab",),
            )  # fmt: skip
            slabs.append(np.asarray(slab).view(np.int32))
        np.testing.assert_array_equal(slabs[1], slabs[0])


@pytest.mark.parametrize("count_at", [2176, 2000, 300])
def test_relane_counts_matches_the_reshape(count_at):
    """The exchange-tables kernel's re-laning of the exchanged count words
    (interpret mode) equals reshaping them to [s, d, g] at ep 16, g 25, for
    lane-aligned and unaligned count offsets."""
    from jax.experimental import pallas as pl

    from vllm_torchtpu.kernels.experimental.push_fused_moe.plan_kernel import (
        LANES,
        _relane_counts,
    )

    ep, g = 16, 25
    r_lo = count_at // LANES
    n_cnt = (count_at + ep * g - 1) // LANES - r_lo + 1
    rng = np.random.default_rng(count_at)
    words = rng.integers(0, 1000, (ep, (r_lo + n_cnt) * LANES)).astype(np.int32)
    cnt = words.reshape(ep, r_lo + n_cnt, LANES)[:, r_lo:]

    def kernel(c_ref, o_ref):
        _relane_counts(c_ref[...], o_ref, count_at=count_at - r_lo * LANES, g=g)

    got = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((ep, ep, LANES), jnp.int32),
        interpret=True,
    )(jnp.asarray(cnt))
    want = words[:, count_at : count_at + ep * g].reshape(ep, ep, g)
    np.testing.assert_array_equal(np.asarray(got)[:, :, :g], want)
    np.testing.assert_array_equal(np.asarray(got)[:, :, g:], 0)


def _replica_routing(ep, primaries, replicas, t_local, topk, busy, seed):
    """Top-k ids [ep * t_local, topk] on primary slots only of a layout with
    `replicas` spare slots per rank (plan_kernel.replica_layout), `busy`
    ranks with 6 real rows each and the rest routed nowhere; picks favour
    the hot slots so that copies get chosen."""
    g = primaries + replicas
    e_total = ep * g
    rng = np.random.default_rng(seed)
    hot = [d * g + primaries - replicas + k for d in range(ep) for k in range(replicas)]
    cold = [d * g + j for d in range(ep) for j in range(primaries - replicas)]
    idx = np.full((ep * t_local, topk), e_total, np.int32)
    for r in rng.choice(ep, busy, replace=False):
        for i in range(6):
            n_hot = int(rng.integers(1, topk))
            picks = list(rng.choice(hot, n_hot, replace=False))
            picks += list(rng.choice(cold, topk - n_hot, replace=False))
            idx[r * t_local + i] = rng.permutation(picks)
    return idx, e_total


def _copy_choice_reference(counts, ep, g, replicas):
    """The rounds of plan_kernel._copy_choice in numpy: moved [ep, replicas]."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.plan_kernel import (
        COPY_CHOICE_PASSES,
        replica_layout,
    )

    hot0, _ = replica_layout(g, replicas)
    vis = counts.sum(0).reshape(ep, g) > 0
    c = vis.sum(1)
    moved = np.zeros((ep, replicas), bool)
    for _ in range(COPY_CHOICE_PASSES):
        for k in range(replicas):
            host_c = np.roll(c, -(1 + k))
            mv = vis[:, hot0 + k] & ~moved[:, k] & (host_c + 1 < c)
            c = c - mv + np.roll(mv, 1 + k)
            moved[:, k] |= mv
    return moved


def _chosen_slots(moved, ep, g, replicas):
    """Flat chosen slot of every slot under the reference's moved flags."""
    hot0, rep0 = g - 2 * replicas, g - replicas
    slot = np.arange(ep * g)
    for d, k in zip(*np.nonzero(moved)):
        slot[d * g + hot0 + k] = ((d + 1 + k) % ep) * g + rep0 + k
    return slot


@pytest.mark.parametrize("replicas", [1, 2, 4])
@pytest.mark.parametrize("busy", [1, 2, 4, 8])
def test_copy_choice_moves_whole_experts(replicas, busy):
    """plan_kernel._copy_choice (interpret mode) moves exactly the reference
    rounds' experts: every source's run of a moved hot slot onto the copy's
    slot, this shard's run start with it; `_moved_flags` reports them and
    `_pull_moved` gives each primary slot the value of the slot it moved to."""
    from jax.experimental import pallas as pl

    from vllm_torchtpu.kernels.experimental.push_fused_moe.plan_kernel import (
        LANES,
        _copy_choice,
        _moved_flags,
        _pull_moved,
        _seg3,
    )

    ep, primaries, t_local, topk = 8, 48, 16, 6
    g = primaries + replicas
    idx, e_total = _replica_routing(
        ep, primaries, replicas, t_local, topk, busy, seed=7 * busy + replicas
    )
    counts = _counts(idx, ep, t_local, e_total)
    r3 = np.zeros((ep, ep, LANES), np.int32)
    r3[:, :, :g] = counts.reshape(ep, ep, g)
    me = 3
    seg_start = np.cumsum(counts[me]) - counts[me]
    probe = np.zeros((ep, LANES), np.int32)
    probe[:, :g] = np.arange(e_total).reshape(ep, g) * 7 + 1

    def kernel(r3_ref, seg_ref, probe_ref, r3_o, seg_o, flags_o, pulled_o):
        rows, seg, moved = _copy_choice(
            [r3_ref[s] for s in range(ep)], seg_ref[...], ep=ep, g=g,
            replicas=replicas,
        )  # fmt: skip
        for s, x in enumerate(rows):
            r3_o[s] = x
        seg_o[...] = seg
        flags_o[...] = _moved_flags(moved, ep=ep, replicas=replicas)
        pulled_o[...] = _pull_moved(
            probe_ref[...], moved, ep=ep, g=g, replicas=replicas
        )

    tile = jax.ShapeDtypeStruct((ep, LANES), jnp.int32)
    got_r3, got_seg, got_flags, got_pulled = (
        np.asarray(x)
        for x in pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((ep, ep, LANES), jnp.int32),
                tile,
                jax.ShapeDtypeStruct((1, LANES), jnp.int32),
                tile,
            ),
            interpret=True,
        )(jnp.asarray(r3), _seg3(jnp.asarray(seg_start), ep, g), jnp.asarray(probe))
    )
    moved = _copy_choice_reference(counts, ep, g, replicas)
    np.testing.assert_array_equal(got_flags[0, : ep * replicas], moved.reshape(-1))
    np.testing.assert_array_equal(got_flags[0, ep * replicas :], 0)
    slot = _chosen_slots(moved, ep, g, replicas)
    routed = idx < e_total
    moved_idx = np.where(routed, slot[np.minimum(idx, e_total - 1)], idx)
    want_counts = _counts(moved_idx, ep, t_local, e_total)
    np.testing.assert_array_equal(got_r3[:, :, :g].reshape(ep, e_total), want_counts)
    np.testing.assert_array_equal(got_r3[:, :, g:], 0)
    want_seg = seg_start.copy()
    want_seg[slot[slot != np.arange(e_total)]] = seg_start[slot != np.arange(e_total)]
    np.testing.assert_array_equal(got_seg[:, :g].reshape(-1), want_seg)
    flat_probe = probe[:, :g].reshape(-1)
    np.testing.assert_array_equal(got_pulled[:, :g].reshape(-1), flat_probe[slot])
    if busy == 1 and replicas == 4:
        assert moved.any(), "the skewed one-requester step should move a copy"


@pytest.mark.parametrize("replicas", [0, 4])
@pytest.mark.parametrize("busy", [1, 3, 8])
def test_kernel_tables_equal_the_exchange_tables(replicas, busy):
    """plan_kernel.store_kernel_tables (interpret mode), the tables an expert
    kernel that is the exchange's done call builds for itself, holds exactly
    what the done call outputs (`_store_tables`, the layout the expert kernel
    scalar-prefetched): the same words, the lanes past each table's length
    aside, from one exchanged payload, with and without the copy choice, with
    the run starts taken from the shard's own counts rather than the local
    sort's."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.kernels.experimental.push_fused_moe.plan_kernel import (
        LANES,
        _seg3,
        _store_tables,
        _table_out_shapes,
        count_rows,
        exchange_tables_values,
        kernel_table_shapes,
        store_kernel_tables,
    )

    ep, primaries, t_local, topk = 8, 48, 16, 6
    g = primaries + replicas
    idx, e_total = _replica_routing(
        ep, primaries, replicas or 4, t_local, topk, busy, seed=5 * busy + replicas
    )
    if not replicas:  # the same picks on a layout with no spare slots
        idx = np.where(
            idx < e_total, idx // (primaries + 4) * g + idx % (primaries + 4), ep * g
        )
        e_total = ep * g
    counts = _counts(idx, ep, t_local, e_total)
    count_at = 2 * LANES
    r_lo, n_cnt = count_rows(count_at, ep, g)
    payload = np.zeros((ep, r_lo + n_cnt, LANES), np.int32)
    payload.reshape(ep, -1)[:, count_at : count_at + e_total] = counts
    me = 5
    seg3 = _seg3(jnp.asarray(np.cumsum(counts[me]) - counts[me]), ep, g)
    first, rest = kernel_table_shapes(ep, g)
    done_shapes = _table_out_shapes(ep, g, padded_plan=True)
    flag_shape = (jax.ShapeDtypeStruct((1, LANES), jnp.int32),) * bool(replicas)
    kw = dict(count_at=count_at - r_lo * LANES, ep=ep, g=g, n_pre=0, tile_m=128,
              replicas=replicas)  # fmt: skip

    def kernel(pay_ref, seg_ref, *refs):
        r3_vm = refs[-1]
        cnt = pay_ref[:, pl.ds(r_lo, n_cnt), :]
        done_o = refs[: len(done_shapes)]
        refs = refs[len(done_shapes) :]
        done_flags = refs[0] if replicas else None
        refs = refs[bool(replicas) :]
        first_o, rest_o = refs[: len(first)], refs[len(first) : len(first) + len(rest)]
        refs = refs[len(first) + len(rest) :]
        plan_o, flags_o = refs[:3], (refs[3] if replicas else None)
        t, flags = exchange_tables_values(me, cnt, seg_ref, r3_vm, **kw)
        _store_tables(t, done_o, ep=ep, g=g, padded_plan=True)
        if replicas:
            done_flags[...] = flags
        # The kernel's own run starts, from this shard's count section.
        t, flags = exchange_tables_values(me, cnt, None, r3_vm, **kw)
        store_kernel_tables(t, first_o, rest_o, plan_o, flags_o, flags, ep=ep, g=g)

    outs = pl.pallas_call(
        kernel,
        out_shape=done_shapes
        + flag_shape
        + first
        + rest
        + done_shapes[-3:]
        + flag_shape,
        scratch_shapes=(pltpu.VMEM((ep, ep, LANES), jnp.int32),),
        interpret=True,
    )(jnp.asarray(payload), seg3)
    outs = [np.asarray(o) for o in outs]
    n_done = len(done_shapes) + bool(replicas)
    done, mine = outs[:n_done], outs[n_done:]
    seg, meta, visit, _, rows, base, *kt = done[:11]
    cnt, plan = done[11], done[12:15]
    got_visit, got_cnt, *got_kt = mine[:7]
    got_rows, got_base, got_seg, got_meta = mine[7:11]
    np.testing.assert_array_equal(got_visit[:g], visit)
    np.testing.assert_array_equal(got_cnt[:, :ep], cnt)
    for k, want in enumerate(kt):
        np.testing.assert_array_equal(got_kt[k][:, :g], want, err_msg=str(k))
    np.testing.assert_array_equal(got_rows[:g], rows)
    np.testing.assert_array_equal(got_base[:g], base)
    np.testing.assert_array_equal(got_seg[: seg.size], seg)
    np.testing.assert_array_equal(got_meta[: meta.size], meta)
    for k, want in enumerate(plan):
        np.testing.assert_array_equal(mine[11 + k], want, err_msg=f"plan {k}")
    if replicas:
        np.testing.assert_array_equal(mine[14], done[15])
    assert visit[0] >= 0 and meta[0] > 0, "the step should visit experts here"


@pytest.mark.parametrize("t_local", [16, 32, 64])
@pytest.mark.parametrize("replicas", [2, 4])
@pytest.mark.parametrize("busy", [1, 3, 8])
def test_pair_tables_follow_the_copy_choice(replicas, busy, t_local):
    """build_pair_tables fed the primary-slot payload, the moved flags and the
    per-primary plan bases gives exactly what it gives fed a payload already
    on the chosen slots with the table kernel's plan tables of the moved
    counts."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.layer import (
        _exchange_layout,
        _pack_routing_exchange,
    )
    from vllm_torchtpu.kernels.experimental.push_fused_moe.plan_kernel import (
        build_pair_tables,
        build_push_tables,
    )

    ep, primaries, topk = 8, 48, 6
    g = primaries + replicas
    idx, e_total = _replica_routing(
        ep, primaries, replicas, t_local, topk, busy, seed=11 * busy + replicas
    )
    counts = _counts(idx, ep, t_local, e_total)
    moved = _copy_choice_reference(counts, ep, g, replicas)
    slot = _chosen_slots(moved, ep, g, replicas)
    flags = np.zeros((1, 128), np.int32)
    flags[0, : ep * replicas] = moved.reshape(-1)
    moved_idx = np.where(idx < e_total, slot[np.minimum(idx, e_total - 1)], idx)
    moved_counts = _counts(moved_idx, ep, t_local, e_total)
    block = host.routing_block(t_local, topk)
    stride = host.ragged_stride_bound(ep * t_local, topk, e_total, 128)
    layout = _exchange_layout(t_local, topk, e_total, True)
    scale_rows = host.act_scale_slab_rows(stride)
    bits = np.random.default_rng(busy).integers(-(2**31), 2**31, (ep, t_local))
    bits = jnp.asarray(bits.astype(np.int64).astype(np.int32))
    rows = -(-layout[2] // 128)

    def payload(ids, cnt):
        flat = jnp.stack(
            [
                _pack_routing_exchange(
                    jnp.asarray(ids[s * t_local : (s + 1) * t_local].reshape(-1)),
                    bits[s],
                    cnt[s],
                    layout,
                )
                for s in range(ep)
            ]
        )
        return jnp.pad(flat, ((0, 0), (0, rows * 128 - layout[2]))).reshape(
            ep, rows, 128
        )

    kw = dict(ep=ep, t_local=t_local, topk=topk, block=block, e_total=e_total,
              scale_rows=scale_rows, interpret=True)  # fmt: skip
    for me in (0, 5):
        seg = jnp.asarray(np.cumsum(moved_counts[me]) - moved_counts[me])
        rb, mb, run = build_push_tables(
            jnp.asarray(moved_counts), seg, jnp.int32(me), ep=ep, n_pre=2,
            tile_m=128, interpret=True,
        )[8]  # fmt: skip
        want = build_pair_tables(
            payload(moved_idx, moved_counts), rb, mb, run, jnp.int32(me), **kw
        )
        pulled = [jnp.asarray(np.asarray(t)[slot]) for t in (rb, mb)]
        got = build_pair_tables(
            payload(idx, counts), *pulled, run, jnp.int32(me),
            replicas=replicas, moved=jnp.asarray(flags), **kw,
        )  # fmt: skip
        for a, b in zip(got, want):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("t_local", [32, 64, 128, 256])
@pytest.mark.parametrize("busy", [1, 3, 8])
def test_plan_pairs_follow_the_copy_choice(t_local, busy):
    """Above the pair kernel's 128 pairs, routing_pairs_from_tables fed the
    per-primary plan bases and chosen_slots' pair ids gives exactly what it
    gives for a routing already on the chosen slots."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.plan_kernel import (
        build_push_tables,
        chosen_slots,
    )

    ep, primaries, topk, replicas = 8, 48, 6, 4
    g = primaries + replicas
    idx, e_total = _replica_routing(
        ep, primaries, replicas, t_local, topk, busy, seed=13 * busy + t_local
    )
    # More rows on one rank than the 16-row bucket holds.
    extra, _ = _replica_routing(ep, primaries, replicas, t_local, topk, 1, seed=busy)
    r = int(np.nonzero(extra[:, 0] < e_total)[0][0] // t_local)
    idx[r * t_local + 6 : r * t_local + 12] = extra[r * t_local : r * t_local + 6]
    counts = _counts(idx, ep, t_local, e_total)
    moved = _copy_choice_reference(counts, ep, g, replicas)
    slot = _chosen_slots(moved, ep, g, replicas)
    flags = np.zeros((1, 128), np.int32)
    flags[0, : ep * replicas] = moved.reshape(-1)
    moved_idx = np.where(idx < e_total, slot[np.minimum(idx, e_total - 1)], idx)
    np.testing.assert_array_equal(
        np.asarray(chosen_slots(jnp.asarray(idx), jnp.asarray(flags), ep=ep, g=g,
                                replicas=replicas)),
        moved_idx,
    )  # fmt: skip
    block = host.routing_block(t_local, topk)
    kw = dict(
        e_total=e_total, ep=ep, t_local=t_local, block=block,
        shard_stride=host.ragged_stride_bound(ep * t_local, topk, e_total, 128),
    )  # fmt: skip
    for me in (0, r):
        moved_counts = _counts(moved_idx, ep, t_local, e_total)
        seg = jnp.asarray(np.cumsum(moved_counts[me]) - moved_counts[me])
        rb, mb, run = build_push_tables(
            jnp.asarray(moved_counts), seg, jnp.int32(me), ep=ep, n_pre=2,
            tile_m=128, interpret=True,
        )[8]  # fmt: skip
        want = push_host.routing_pairs_from_tables(
            jnp.int32(me), _gathered(moved_idx, me, kw), rb, mb, run, **kw
        )
        primary = _gathered(idx, me, kw)
        got_gathered = primary._replace(
            expert_blocks=chosen_slots(
                primary.expert_blocks, jnp.asarray(flags), ep=ep, g=g, replicas=replicas
            )
        )
        pulled = [jnp.asarray(np.asarray(t)[slot]) for t in (rb, mb)]
        got = push_host.routing_pairs_from_tables(
            jnp.int32(me), got_gathered, *pulled, run, **kw
        )
        for a, b in zip(got, want):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# Prefill-sized steps: the served mixed step (t_local 1024), a step whose
# routing block is one 128-pair chunk, and an unaligned expert count.
WIDE_GEOMETRIES = [
    pytest.param(8, 1024, 48, 6, 256, id="ep8_t1024_g48"),
    pytest.param(8, 512, 48, 4, 128, id="ep8_t512_g48_topk4_block128"),
    pytest.param(4, 128, 50, 8, 256, id="ep4_t128_g50_topk8"),
]
WIDE_MODES = ["uniform", "skewed", "one_expert", "mostly_nowhere"]


def _wide_routing(ep, t_local, g_local, topk, block, mode, seed):
    """_routing's ids and kwargs (with routing block `block`), plus
    degenerate routings: every pair on one expert, or most rows routed
    nowhere."""
    idx, kw = _routing(ep, t_local, g_local, topk, skew=mode == "skewed", seed=seed)
    kw["block"] = block
    rng = np.random.default_rng(seed + 1)
    if mode == "one_expert":
        idx[:] = rng.integers(0, kw["e_total"])
        idx[rng.random(idx.shape[0]) < 0.05] = kw["e_total"]
    elif mode == "mostly_nowhere":
        idx[rng.random(idx.shape[0]) < 0.8] = kw["e_total"]
    return idx, kw


@pytest.mark.parametrize("ep,t_local,g_local,topk,block", WIDE_GEOMETRIES)
@pytest.mark.parametrize("mode", WIDE_MODES)
def test_local_ranks_kernel_matches_the_local_sort(
    ep, t_local, g_local, topk, block, mode
):
    """plan_kernel.build_local_ranks (interpret mode): its counts are
    pair_block_hist's, its segment starts and row map give exactly
    local_sort_tokens' (tok, seg_start), rows routed nowhere included, and
    the argsort path's tokens when every pair is on one expert."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.plan_kernel import (
        build_local_ranks,
        wide_pair_tables_apply,
    )

    idx, kw = _wide_routing(
        ep, t_local, g_local, topk, block, mode, seed=t_local + topk
    )
    e_total = kw["e_total"]
    assert wide_pair_tables_apply(t_local, topk, block)
    n = t_local * topk
    for me in (0, ep - 1):
        local = jnp.asarray(idx[me * t_local : (me + 1) * t_local].reshape(-1))
        want_counts = host.pair_block_hist(local.reshape(-1, block), e_total).sum(0)
        want_tok, want_seg = push_host.local_sort_tokens(
            local, want_counts, e_total=e_total, topk=topk
        )
        if mode == "one_expert":
            # A token selecting one expert topk times breaks the count path's
            # premise (top-k ids are distinct); the argsort path takes it.
            want_tok = push_host._sorted_tokens_by_argsort(
                local, jnp.cumsum(want_counts), t_local=t_local, topk=topk
            )
        counts, seg, row_map, words = build_local_ranks(
            local, e_total=e_total, topk=topk, block=block, interpret=True
        )
        np.testing.assert_array_equal(np.asarray(counts), np.asarray(want_counts))
        np.testing.assert_array_equal(np.asarray(seg), np.asarray(want_seg))
        np.testing.assert_array_equal(np.asarray(words) & 0xFFFF, np.asarray(local))
        row_map = np.asarray(row_map)
        dest, src = row_map & 0xFFFF, row_map >> 16
        np.testing.assert_array_equal(np.sort(dest), np.arange(n))
        tok = np.empty(n, np.int32)
        tok[dest] = src
        np.testing.assert_array_equal(tok, np.asarray(want_tok))


@pytest.mark.parametrize("ep,t_local,g_local,topk,block", WIDE_GEOMETRIES)
@pytest.mark.parametrize("mode", WIDE_MODES)
def test_pair_rows_kernel_matches_the_xla_plan(ep, t_local, g_local, topk, block, mode):
    """plan_kernel.build_pair_rows (interpret mode), fed a payload carrying
    every source's build_local_ranks words and the table kernel's plan
    tables, gives routing_pairs_from_tables' pos, mirror_pos and slab_row
    exactly, rows routed nowhere included."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.layer import (
        _exchange_layout,
        _pack_routing_exchange,
    )
    from vllm_torchtpu.kernels.experimental.push_fused_moe.plan_kernel import (
        build_local_ranks,
        build_pair_rows,
        build_push_tables,
    )

    idx, kw = _wide_routing(ep, t_local, g_local, topk, block, mode, seed=3 * t_local)
    e_total = kw["e_total"]
    layout = _exchange_layout(t_local, topk, e_total, True)
    blocks = idx.reshape(ep, -1)
    bits = jnp.zeros((t_local,), jnp.int32)
    payload = []
    for s in range(ep):
        counts, _, _, words = build_local_ranks(
            jnp.asarray(blocks[s]), e_total=e_total, topk=topk, block=block,
            interpret=True,
        )  # fmt: skip
        payload.append(_pack_routing_exchange(words, bits, counts, layout))
    rows = -(-layout[2] // 1024) * 8
    out = jnp.pad(jnp.stack(payload), ((0, 0), (0, rows * 128 - layout[2])))
    out = out.reshape(ep, rows, 128)
    counts = _counts(idx, ep, t_local, e_total)
    for me in (0, ep - 1):
        gathered = _gathered(idx, me, kw)
        seg_start = jnp.asarray(np.cumsum(counts[me]) - counts[me])
        tables = build_push_tables(
            gathered.rows_by_dest, seg_start, jnp.int32(me), ep=ep, n_pre=2,
            tile_m=kw["tile_m"], interpret=True,
        )[8]  # fmt: skip
        want = push_host.routing_pairs_from_tables(
            jnp.int32(me),
            gathered,
            *tables,
            e_total=e_total,
            ep=ep,
            t_local=t_local,
            block=block,
            shard_stride=kw["shard_stride"],
        )
        got = build_pair_rows(
            out, *tables, jnp.int32(me), ep=ep, t_local=t_local, topk=topk,
            e_total=e_total, shard_stride=kw["shard_stride"], interpret=True,
        )  # fmt: skip
        for g_arr, w_arr in zip(got, want):
            np.testing.assert_array_equal(np.asarray(g_arr), np.asarray(w_arr))


def test_wide_pair_tables_admit_only_their_sizes():
    """The wide kernels take prefill-sized steps whose sorted rows, ranks and
    source tokens fit their 16-bit word fields; others keep the XLA path."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.plan_kernel import (
        WIDE_PAIRS_MAX,
        wide_pair_tables_apply,
    )

    assert wide_pair_tables_apply(1024, 6, 256)
    assert not wide_pair_tables_apply(16, 6, 32)  # decode: build_pair_tables
    assert not wide_pair_tables_apply(288, 6, 64)  # not whole [8, 128] tiles
    assert not wide_pair_tables_apply(16384, 6, 256)  # rows overflow 16 bits
    assert WIDE_PAIRS_MAX < 1 << 15


def test_tile_height_ladders():
    """An int override is an equally spaced ladder; a tuple is taken as the
    heights themselves, which must rise to the tile height in whole blocks."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.kernel import (
        DECODE_HEIGHT_RUNGS,
        tile_height_rungs,
    )

    assert tile_height_rungs(128) == (64, 128)
    assert tile_height_rungs(128, 4) == (32, 64, 96, 128)
    assert tile_height_rungs(128, DECODE_HEIGHT_RUNGS) == DECODE_HEIGHT_RUNGS
    for bad in ((64, 16, 128), (16, 64), (16, 16, 128), (15, 128), (0, 128)):
        with pytest.raises(ValueError):
            tile_height_rungs(128, bad)


def _visit_units_reference(r):
    """plan_kernel._visit_units in numpy."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe import plan_kernel as pk

    r = np.asarray(r, np.int64)
    n_full = np.maximum(r - 1, 0) // 128
    last = r - n_full * 128
    rung = np.full_like(r, pk._FULL_TILE_UNITS)
    for h, u in reversed(pk._RUNG_UNITS):
        rung = np.where(last <= h, u, rung)
    units = n_full * pk._FULL_TILE_UNITS + rung + pk._VISIT_ISSUE_UNITS
    return np.where(r > 0, units, 0)


def _cost_choice_reference(counts, ep, g, replicas):
    """The rounds of plan_kernel._cost_rounds in numpy: moved [ep, replicas]."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe import plan_kernel as pk

    hot0, rep0 = pk.replica_layout(g, replicas)
    total = counts.sum(0).reshape(ep, g).astype(np.int64)
    units = _visit_units_reference
    chunk = counts.sum(1) >= pk._CHUNK_PAIRS
    visits = (total > 0).sum(1)
    c = units(total).sum(1) + np.where(
        chunk, pk._CHUNK_UNITS + pk._CHUNK_VISIT_UNITS * visits, 0
    )
    moved = np.zeros((ep, replicas), bool)
    for _ in range(pk.COPY_CHOICE_PASSES):
        for k in range(replicas):
            p_rows = total[:, hot0 + k].copy()
            q_rows = np.roll(total[:, rep0 + k], -(1 + k))
            dq = units(q_rows + p_rows) - units(q_rows)
            host_c = np.roll(c, -(1 + k))
            mv = (p_rows > 0) & (q_rows == 0) & ~moved[:, k] & (host_c + dq < c)
            c = c - np.where(mv, units(p_rows), 0) + np.roll(np.where(mv, dq, 0), 1 + k)
            total[:, hot0 + k] = np.where(mv, 0, total[:, hot0 + k])
            total[:, rep0 + k] += np.roll(np.where(mv, p_rows, 0), 1 + k)
            moved[:, k] |= mv
    return moved


def _prefill_replica_counts(ep, primaries, replicas, busy, seed):
    """rows_by_dest [ep, e_total] of a prefill-sized step: `busy` shards with
    1020 rows of 6 skewed picks over the primaries, the rest 6 rows each; the
    busy shards split their heavy hot experts onto the copies as
    large_step_copy_slots does (odd rows), so some copy slots are taken."""
    g = primaries + replicas
    e_total = ep * g
    hot0, rep0 = g - 2 * replicas, g - replicas
    rng = np.random.default_rng(seed)
    # The hot slots take the heaviest picks, as a replica layout places them.
    prim = np.array(
        [d * g + hot0 + k for k in range(replicas) for d in range(ep)]
        + [d * g + j for d in range(ep) for j in range(hot0)]
    )
    pop = 1.0 / np.arange(1, prim.size + 1) ** 0.9
    counts = np.zeros((ep, e_total), np.int64)
    for s in range(ep):
        rows = 1020 if s < busy else 6
        for _ in range(rows):
            counts[s, rng.choice(prim, 6, replace=False, p=pop / pop.sum())] += 1
        for d in range(ep):
            for k in range(replicas):
                h = d * g + hot0 + k
                if counts[s, h] >= 64:
                    c = ((d + 1 + k) % ep) * g + rep0 + k
                    counts[s, c] += counts[s, h] // 2
                    counts[s, h] -= counts[s, h] // 2
    return counts.astype(np.int32), e_total


@pytest.mark.parametrize("busy", [1, 2, 3, 8])
@pytest.mark.parametrize("seed", [0, 1])
def test_copy_choice_by_cost_moves_onto_empty_copies(busy, seed):
    """plan_kernel._copy_choice with `cost` (interpret mode) moves exactly the
    numpy rounds' hot experts, each only onto a copy slot no source routes
    to, every source's run with it; the flags report them."""
    from jax.experimental import pallas as pl

    from vllm_torchtpu.kernels.experimental.push_fused_moe.plan_kernel import (
        LANES,
        _copy_choice,
        _moved_flags,
        _seg3,
    )

    ep, primaries, replicas = 8, 48, 4
    g = primaries + replicas
    counts, e_total = _prefill_replica_counts(ep, primaries, replicas, busy, seed)
    r3 = np.zeros((ep, ep, LANES), np.int32)
    r3[:, :, :g] = counts.reshape(ep, ep, g)
    me = 0
    seg_start = np.cumsum(counts[me]) - counts[me]

    def kernel(r3_ref, seg_ref, r3_o, seg_o, flags_o):
        rows, seg, moved = _copy_choice(
            [r3_ref[s] for s in range(ep)], seg_ref[...], ep=ep, g=g,
            replicas=replicas, cost=True,
        )  # fmt: skip
        for s, x in enumerate(rows):
            r3_o[s] = x
        seg_o[...] = seg
        flags_o[...] = _moved_flags(moved, ep=ep, replicas=replicas)

    got_r3, got_seg, got_flags = (
        np.asarray(x)
        for x in pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((ep, ep, LANES), jnp.int32),
                jax.ShapeDtypeStruct((ep, LANES), jnp.int32),
                jax.ShapeDtypeStruct((1, LANES), jnp.int32),
            ),
            interpret=True,
        )(jnp.asarray(r3), _seg3(jnp.asarray(seg_start), ep, g))
    )
    moved = _cost_choice_reference(counts, ep, g, replicas)
    assert moved.any(), "the routing should move some hot experts"
    np.testing.assert_array_equal(got_flags[0, : ep * replicas], moved.reshape(-1))
    slot = _chosen_slots(moved, ep, g, replicas)
    total = counts.sum(0)
    for p in np.nonzero(slot != np.arange(e_total))[0]:
        assert total[slot[p]] == 0, "a hot expert moved onto a taken copy slot"
    want = np.zeros_like(counts)
    for e in range(e_total):
        want[:, slot[e]] += counts[:, e]
    np.testing.assert_array_equal(got_r3[:, :, :g].reshape(ep, e_total), want)
    want_seg = seg_start.copy()
    moved_from = np.nonzero(slot != np.arange(e_total))[0]
    want_seg[slot[moved_from]] = seg_start[moved_from]
    np.testing.assert_array_equal(np.asarray(got_seg)[:, :g].reshape(-1), want_seg)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pair_rows_kernel_follows_the_copy_choice(seed):
    """plan_kernel.build_pair_rows with the copy choice's flags, on payload
    words naming primary slots and plan tables whose bases are per payload
    slot (_pull_moved), equals the plain kernel on words naming the chosen
    slots: the slab rows land on the copies' owners."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.layer import (
        _exchange_layout,
        _pack_routing_exchange,
    )
    from vllm_torchtpu.kernels.experimental.push_fused_moe.plan_kernel import (
        LANES,
        build_local_ranks,
        build_pair_rows,
        build_push_tables,
    )

    ep, primaries, replicas, t_local, topk, block = 8, 48, 4, 1024, 6, 256
    g = primaries + replicas
    e_total = ep * g
    rng = np.random.default_rng(seed)
    prim = np.array([d * g + j for d in range(ep) for j in range(primaries)])
    idx = np.full((ep * t_local, topk), e_total, np.int32)
    for s in range(ep):
        rows = 1020 if s == 2 else 6
        for i in range(rows):
            idx[s * t_local + i] = rng.choice(prim, topk, replace=False)
    moved = rng.random((ep, replicas)) < 0.5
    slot = _chosen_slots(moved, ep, g, replicas)
    routed = idx < e_total
    chosen_idx = np.where(routed, slot[np.minimum(idx, e_total - 1)], idx)
    flags = np.zeros((1, LANES), np.int32)
    flags[0, : ep * replicas] = moved.reshape(-1)
    layout = _exchange_layout(t_local, topk, e_total, True)
    bits = jnp.zeros((t_local,), jnp.int32)

    def payload(ids):
        out = []
        for s in range(ep):
            counts, _, _, words = build_local_ranks(
                jnp.asarray(ids.reshape(ep, -1)[s]), e_total=e_total, topk=topk,
                block=block, interpret=True,
            )  # fmt: skip
            out.append(_pack_routing_exchange(words, bits, counts, layout))
        rows = -(-layout[2] // 1024) * 8
        out = jnp.pad(jnp.stack(out), ((0, 0), (0, rows * 128 - layout[2])))
        return out.reshape(ep, rows, 128)

    kw = dict(ep=ep, t_local=t_local, block=block, e_total=e_total, tile_m=128)
    counts = _counts(chosen_idx, ep, t_local, e_total)
    for me in (0, 3, (2 + 1 + 1) % ep):
        seg_start = jnp.asarray(np.cumsum(counts[me]) - counts[me])
        rb, mb, run = build_push_tables(
            _gathered(chosen_idx, me, kw).rows_by_dest, seg_start, jnp.int32(me),
            ep=ep, n_pre=2, tile_m=128, interpret=True,
        )[8]  # fmt: skip
        pull = np.arange(e_total)
        pull[slot != np.arange(e_total)] = slot[slot != np.arange(e_total)]
        stride = host.ragged_stride_bound(ep * t_local, topk, e_total, 128)
        common = dict(
            ep=ep, t_local=t_local, topk=topk, e_total=e_total, shard_stride=stride,
            interpret=True,
        )  # fmt: skip
        me_ = jnp.int32(me)
        want = build_pair_rows(payload(chosen_idx), rb, mb, run, me_, **common)
        rb_p, mb_p = (jnp.asarray(np.asarray(b)[pull]) for b in (rb, mb))
        got = build_pair_rows(
            payload(idx), rb_p, mb_p, run, me_, replicas=replicas,
            moved=jnp.asarray(flags), **common,
        )  # fmt: skip
        for g_arr, w_arr in zip(got, want):
            np.testing.assert_array_equal(np.asarray(g_arr), np.asarray(w_arr))


def _large_step_copy_reference(ids, ep, g, replicas, split_rows, me=None):
    """large_step_copy_slots in numpy: the odd rows of a hot expert this
    shard routes at least split_rows rows to go to the expert's copy; with
    `me`, all of them for a hot expert rank `me` owns."""
    hot0, rep0 = g - 2 * replicas, g - replicas
    out = ids.copy()
    counts = np.bincount(ids[ids < ep * g], minlength=ep * g)
    for (r, j), slot in np.ndenumerate(ids):
        d, k = divmod(int(slot), g)
        k -= hot0
        if slot >= ep * g or not 0 <= k < replicas or (r % 2 == 0 and d != me):
            continue
        if counts[slot] >= split_rows:
            out[r, j] = ((d + 1 + k) % ep) * g + rep0 + k
    return out


@pytest.mark.parametrize("me", [None, 0, 3])
@pytest.mark.parametrize("replicas", [1, 4])
@pytest.mark.parametrize("split_rows", [1, 64, 10**6])
def test_large_step_copy_slots_splits_hot_rows(replicas, split_rows, me):
    """plan_kernel.large_step_copy_slots moves exactly the reference's pairs,
    each onto its expert's copy, and leaves unrouted pairs alone."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.plan_kernel import (
        large_step_copy_slots,
    )

    ep, primaries, t_local, topk = 8, 48, 512, 6
    g = primaries + replicas
    rng = np.random.default_rng(replicas + split_rows % 97)
    router = np.stack(
        [rng.choice(ep * primaries, topk, replace=False) for _ in range(t_local)]
    )
    # Every other row's first pick is one of rank 0's hot experts.
    hot = np.arange(primaries - replicas, primaries)
    router[::2, 0] = rng.choice(hot, t_local // 2)
    ids = router + replicas * (router // primaries)
    ids[-7:] = ep * g
    got = np.asarray(
        large_step_copy_slots(
            jnp.asarray(ids, jnp.int32),
            ep=ep,
            g=g,
            replicas=replicas,
            split_rows=split_rows,
            me=None if me is None else jnp.int32(me),
        )
    )
    np.testing.assert_array_equal(
        got, _large_step_copy_reference(ids, ep, g, replicas, split_rows, me)
    )
    assert (got != ids).any() == (split_rows <= 64)


@pytest.mark.parametrize(
    "t_local,topk,e_total,quantized",
    [
        (16, 6, 416, True),
        (16, 6, 416, False),
        (32, 6, 384, True),
        (64, 8, 256, True),
        (16, 3, 128, True),
    ],
)
def test_local_route_kernel_matches_the_xla_payload_and_sort(
    t_local, topk, e_total, quantized
):
    """plan_kernel.build_local_route (interpret mode) gives the payload
    layer._pack_routing_exchange packs and host.local_sort_tokens' row order,
    with rows routed nowhere and hot experts shared by many rows."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.layer import (
        _exchange_layout,
        _pack_routing_exchange,
    )
    from vllm_torchtpu.kernels.experimental.push_fused_moe.plan_kernel import (
        build_local_route,
        local_route_applies,
    )

    layout = _exchange_layout(t_local, topk, e_total, quantized)
    assert local_route_applies(t_local, topk, layout)
    rng = np.random.default_rng(t_local * topk)
    for rows in (0, 1, t_local // 3, t_local):
        ids = np.full((t_local, topk), e_total, np.int32)
        for t in range(rows):
            pool = e_total if t % 2 else min(e_total, 2 * topk)
            ids[t] = rng.choice(pool, topk, replace=False)
        pairs = jnp.asarray(ids.reshape(-1))
        bits = (
            jnp.asarray(rng.integers(-(2**31), 2**31 - 1, t_local), jnp.int32)
            if quantized
            else None
        )
        counts = jnp.sum(pairs[:, None] == jnp.arange(e_total)[None, :], axis=0)
        want_packed = _pack_routing_exchange(pairs, bits, counts, layout)
        want_tok, want_seg = push_host.local_sort_tokens(
            pairs, counts, e_total=e_total, topk=topk
        )
        packed, tok, seg = build_local_route(
            pairs, bits, topk=topk, e_total=e_total, layout=layout, interpret=True
        )
        np.testing.assert_array_equal(np.asarray(packed), np.asarray(want_packed))
        np.testing.assert_array_equal(np.asarray(tok), np.asarray(want_tok))
        np.testing.assert_array_equal(np.asarray(seg), np.asarray(want_seg))


def test_decode_step_rows_pads_draft_rows_to_a_decode_bucket():
    """A DSpark draft step's rows run at the next power-of-two decode bucket
    of at least 16; decode buckets, larger steps, replicated token groups
    and builds without the decode combine keep their rows."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.layer import (
        decode_step_rows,
    )

    def rows(n, singleton=True, decode_combine=True):
        return decode_step_rows(n, singleton=singleton, decode_combine=decode_combine)

    assert [rows(n) for n in (5, 10, 15, 20, 40, 60)] == [16, 16, 16, 32, 64, 64]
    assert [rows(n) for n in (16, 32, 48, 64, 80, 128, 144)] == [
        16, 32, 48, 64, 80, 128, 144,
    ]  # fmt: skip
    assert rows(10, singleton=False) == 10
    assert rows(10, decode_combine=False) == 10


@pytest.mark.parametrize("ep,replicas", [(8, 4), (8, 1), (4, 4), (16, 4)])
def test_chosen_slots_bit_lookup_matches_one_hot(monkeypatch, ep, replicas):
    """chosen_slots reads the moved flags from one word of bits when they fit
    in it; the slots equal the [pairs, 128] one-hot lookup's, for hot, cold,
    out-of-range and negative ids alike (16 x 4 flags take the one-hot)."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe import plan_kernel

    g = 48 + replicas
    rng = np.random.default_rng(ep * 10 + replicas)
    ids = rng.integers(-3, ep * g + 5, (144, 6)).astype(np.int32)
    flags = np.zeros((1, 128), np.int32)
    flags[0, : ep * replicas] = rng.integers(0, 2, ep * replicas)

    def slots():
        return np.asarray(
            plan_kernel.chosen_slots(
                jnp.asarray(ids), jnp.asarray(flags), ep=ep, g=g, replicas=replicas
            )
        )

    bits = slots()
    monkeypatch.setattr(plan_kernel, "_MOVED_BITS", 0)  # every lookup one-hot
    np.testing.assert_array_equal(bits, slots())
