# SPDX-License-Identifier: Apache-2.0
"""q38 PREFQSA2 class walk (VLLM_TPU_QSA_PREFILL_UNION_CLASS_WALK): the gathered fos=2
union walk with the union in sub-group class order and one dot pair per KV head over the
rows of the sub-groups a tile touches.

Run with Q38_FORM=b1 (the key exists only in _forms/b1); skipped otherwise. Off TPU the
Pallas kernels run in interpret mode with the XLA reference list and gather.

Checks: ``subgroup_plan``'s class bitsets (Gray order), coded tail ranks and tile touch
codes against numpy; the class-order list against numpy; the class walk (2 and 4
sub-groups, with and without the walk ring, gathered and compact pools) against the plain
fos=2 walk (the same products summed in another order; see ``_within`` for the CPU dot's
precision) and both against float64 exact selected-key attention (the 2x rule); a planted
wrong touch mapping fails that check; a step whose fos=2 guard fires returns the plain
walk's exact re-run bit for bit; the E4 flat output; the dispatch passes the key.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels.qwen4_exp import block_sparse_gqa_prefill as bsp
from vllm_torchtpu.kernels.qwen4_exp import qsa_union_dense as ud
from vllm_torchtpu.kernels.qwen4_exp.qsa_union_plan import union_bits_plan

pytestmark = pytest.mark.skipif(
    not hasattr(ud, "subgroup_classes"), reason="needs Q38_FORM=b1 (q38 PREFQSA2)"
)

RATIO, TOPK, PAGE, GROUP, SUB, KV_TILE, CAP = 4, 512, 3200, 64, 16, 512, 4096
NSUB = GROUP // SUB
FOS = dict(
    gathered="reference",
    listed="reference",
    in_place=True,
    gathered_lean=True,
    bf16_softmax=True,
    fos=2,
    lean_tile=True,
    mask_view=True,
    vguard_lean=True,
    gather_chunks=2,
)


@pytest.fixture
def kernels(monkeypatch):
    if jax.default_backend() != "tpu":
        try:
            from jax._src import tpu_info

            monkeypatch.setitem(
                tpu_info.registry,
                jax.devices()[0].device_kind,
                lambda: tpu_info._get_tpu_info_impl(tpu_info.ChipVersion.TPU_7X, 1),
            )
        except (
            ImportError
        ):  # a jax without the registry: the chip version is all the tile tables read
            from types import SimpleNamespace

            from jax.experimental.pallas import tpu as pltpu

            info = SimpleNamespace(
                chip_version=pltpu.ChipVersion.TPU_7X,
                generation=7,
                num_lanes=128,
                num_sublanes=8,
                mxu_column_size=256,
                vmem_capacity_bytes=64 * 1024 * 1024,
            )
            monkeypatch.setattr(pltpu, "get_tpu_info", lambda *a, **k: info)
        original = pl.pallas_call

        def interpreted(*args, **kwargs):
            kwargs["interpret"] = True
            return original(*args, **kwargs)

        monkeypatch.setattr(bsp.pl, "pallas_call", interpreted)
    for name in (
        "VLLM_TPU_QSA_QCHAIN",
        "VLLM_TPU_QSA_QCHAIN_EDITS",
        "VLLM_TPU_QSA_PREFILL_EPI_FOLD",
    ):
        monkeypatch.delenv(name, raising=False)
    yield
    jax.clear_caches()


def _step(seed, rows, cached, tokens=1024, scale=0.5, nsub=NSUB):
    """A packed step; each row selects 32 local groups, then groups from the part of its
    context (1 / nsub of it) that matches the sub-group of its 64-row query group it sits
    in (so most classes are non-empty), then random groups."""
    rng = np.random.default_rng(seed)
    pages_per_seq = max(-(-(c + n) // PAGE) for n, c in zip(rows, cached))
    pool_pages = pages_per_seq * len(rows)
    starts = np.concatenate([[0], np.cumsum(rows)]).astype(np.int32)
    owner = rng.permutation(pool_pages)
    lengths = np.zeros(tokens, np.int32)
    blocks = np.full((tokens, TOPK), -1, np.int32)
    table = np.zeros((tokens, pages_per_seq), np.int32)
    for r, (n, ctx) in enumerate(zip(rows, cached)):
        table[starts[r] : starts[r + 1]] = owner[
            r * pages_per_seq : (r + 1) * pages_per_seq
        ]
        for i in range(n):
            t = starts[r] + i
            length = ctx + i + 1
            lengths[t] = length
            complete = length // RATIO
            local = np.arange(max(0, complete - 32), complete)
            far = max(complete - 32, 0)
            part = (i // (GROUP // nsub)) % nsub
            cut = far * part // nsub, far * (part + 1) // nsub
            own = np.arange(*cut)
            other = np.setdiff1d(np.arange(far), own)
            take = min(len(own), (TOPK - len(local)) * 7 // 8)
            pick = np.concatenate([local, rng.choice(own, take, replace=False)])
            spare = np.setdiff1d(np.concatenate([own, other]), pick)
            pick = np.concatenate(
                [
                    pick,
                    rng.choice(spare, min(len(spare), TOPK - len(pick)), replace=False),
                ]
            )
            blocks[t, : len(pick)] = rng.permutation(pick)
    q = jnp.asarray(rng.normal(0, scale, (tokens, 24, 256)), jnp.bfloat16)
    gate = jnp.asarray(rng.uniform(-3, 3, (tokens, 24, 256)), jnp.bfloat16)
    raw = rng.integers(0, 0x40, size=(pool_pages, PAGE, 1, 4, 256), dtype=np.uint8)
    raw |= rng.integers(0, 2, size=raw.shape, dtype=np.uint8) << 7
    pool = jax.lax.bitcast_convert_type(jnp.asarray(raw), jnp.float8_e4m3fn)
    return (
        q,
        gate,
        jnp.asarray(blocks),
        jnp.asarray(lengths),
        jnp.asarray(table),
        pool,
        jnp.asarray(starts),
    )


def _walk(step, **options):
    q, gate, blocks, lengths, table, pool, starts = step
    params = dict(
        group=GROUP, kv_tile=KV_TILE, union_cap=CAP, min_context=0, lean=True, **FOS
    )
    params.update(options)
    out, _ = ud.union_walk_prefill(
        q, gate, blocks, lengths, table, pool, starts, kv_heads=2, ratio=RATIO, **params
    )
    return np.asarray(out).reshape(len(q), 24, 256)


def _f64_reference(step, rows_sel):
    q, gate, blocks, lengths, table, pool, _ = step
    q64, g64 = np.asarray(q, np.float64), np.asarray(gate, np.float64).reshape(len(q), 24, 256)
    flat = np.asarray(pool.reshape(-1, 4, 256)).astype(np.float64)
    table, blocks, lengths = np.asarray(table), np.asarray(blocks), np.asarray(lengths)
    out = np.zeros((len(rows_sel), 24, 256))
    for n, row in enumerate(rows_sel):
        length = int(lengths[row])
        groups = {int(g) for g in blocks[row] if g >= 0}
        if length % RATIO:
            groups.add(length // RATIO)
        toks = np.asarray(
            sorted(
                t
                for g in groups
                for t in range(g * RATIO, g * RATIO + RATIO)
                if t < length
            )
        )
        kv = flat[table[row][toks // PAGE] * PAGE + toks % PAGE]
        for h in range(24):
            k, v = kv[:, 2 * (h // 12)], kv[:, 2 * (h // 12) + 1]
            s = k @ q64[row, h] / 16.0
            p = np.exp(s - s.max())
            out[n, h] = (p / p.sum()) @ v
    return out / (1.0 + np.exp(-g64[rows_sel]))


def _row_groups(blocks, lengths):
    """Each row's groups as the plan sets them: its selection plus its partial tail."""
    out = []
    for b, n in zip(np.asarray(blocks), np.asarray(lengths)):
        g = {int(x) for x in b if x >= 0} if n > 0 else set()
        if n > 0 and n % RATIO:
            g.add(int(n) // RATIO)
        out.append(g)
    return out


def _class_order(per_row, g, sub):
    """numpy: query group g's union in class order (Gray order of the sub-group sets)."""
    nsub = GROUP // sub
    sets = [set().union(*per_row[g * GROUP + s * sub : g * GROUP + (s + 1) * sub]) for s in range(nsub)]
    union = sorted(set().union(*sets))
    cls = {x: sum(1 << s for s in range(nsub) if x in sets[s]) for x in union}
    return [[x for x in union if cls[x] == mask] for mask in ud.subgroup_classes(nsub)]


@pytest.mark.parametrize("sub", [16, 32])
def test_subgroup_plan_matches_numpy(kernels, sub):
    nsub = GROUP // sub
    step = _step(1, (640, 384), (2000, 5000), nsub=nsub)
    _, _, blocks, lengths, table, _, _ = step
    groups_cap = table.shape[1] * PAGE // RATIO
    bits, ubits, usize, vlengths = union_bits_plan(
        blocks, lengths, group=GROUP, union_cap=CAP, groups_cap=groups_cap, ratio=RATIO
    )
    ubits_cls, coded, touch = ud.subgroup_plan(
        bits,
        lengths,
        group=GROUP,
        subgroups=sub,
        ratio=RATIO,
        union_cap=CAP,
        groups_cap=groups_cap,
        kv_tile=KV_TILE,
    )
    order = ud.subgroup_classes(nsub)
    assert order == ([1, 3, 2] if nsub == 2 else [1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8])
    words = bits.shape[1]
    per_row = _row_groups(blocks, lengths)
    cls_bits = np.asarray(ubits_cls).view(np.uint32).reshape(-1, len(order), words)
    lens = np.asarray(lengths)
    gpt = KV_TILE // RATIO
    nonempty = np.zeros(len(order), int)
    for g in range(len(per_row) // GROUP):
        want = _class_order(per_row, g, sub)
        got = [
            [
                w * 32 + k
                for w in range(words)
                for k in range(32)
                if (int(cls_bits[g, c, w]) >> k) & 1
            ]
            for c in range(len(order))
        ]
        assert got == want, g
        nonempty += [bool(w) for w in want]
        flat = [x for c in want for x in c]
        assert int(usize[g]) == len(flat)
        cls_of = [mask for mask, c in zip(order, want) for _ in c]
        for t in range(np.asarray(touch).shape[1]):
            mask = 0
            for m in cls_of[t * gpt : (t + 1) * gpt]:
                mask |= m
            subs = [s for s in range(nsub) if mask >> s & 1]
            code = len(subs) | sum(s << (4 * (j + 1)) for j, s in enumerate(subs))
            assert int(touch[g, t]) == code, (g, t)
        for t in range(g * GROUP, (g + 1) * GROUP):
            n = int(lens[t])
            if n == 0:
                assert int(coded[t]) == 0
            elif n % RATIO == 0:
                assert int(coded[t]) == ud._NO_TAIL * RATIO
            else:
                assert int(coded[t]) == flat.index(n // RATIO) * RATIO + n % RATIO, t
    assert nonempty.sum() >= len(order) - 1, nonempty  # the step exercises the classes


def test_subgroup_list_is_class_order(kernels):
    step = _step(2, (512,), (3000,), tokens=512)
    _, _, blocks, lengths, table, _, _ = step
    groups_cap = table.shape[1] * PAGE // RATIO
    bits, ubits, usize, _ = union_bits_plan(
        blocks, lengths, group=GROUP, union_cap=CAP, groups_cap=groups_cap, ratio=RATIO
    )
    ubits_cls, _, _ = ud.subgroup_plan(
        bits,
        lengths,
        group=GROUP,
        subgroups=SUB,
        ratio=RATIO,
        union_cap=CAP,
        groups_cap=groups_cap,
        kv_tile=KV_TILE,
    )
    page_rows = np.asarray(table).reshape(-1, GROUP, table.shape[1])[:, 0]
    rows, ids = ud.subgroup_list(
        ubits_cls,
        usize,
        jnp.asarray(page_rows),
        listed="reference",
        ratio=RATIO,
        page_size=PAGE,
        union_cap=CAP,
        kv_tile=KV_TILE,
        classes=len(ud.subgroup_classes(NSUB)),
    )
    per_row = _row_groups(blocks, lengths)
    for g in range(len(per_row) // GROUP):
        order = [x for c in _class_order(per_row, g, SUB) for x in c]
        got = np.asarray(ids[g])
        np.testing.assert_array_equal(got[: len(order)], order)
        assert (got[len(order) :] == -1).all()
        tok = np.asarray(order) * RATIO
        want_rows = page_rows[g][tok // PAGE] * PAGE + tok % PAGE
        np.testing.assert_array_equal(np.asarray(rows[g])[: len(order)], want_rows)


def _compare(step, plain, cw):
    """(fraction of live outputs moved, max drift over max(|out|, RMS), float64 errors (max, p99) of plain and cw)."""
    starts = np.asarray(step[-1])
    live = np.asarray(step[3]) > 0
    a, b = cw[live].astype(np.float32), plain[live].astype(np.float32)
    assert np.isfinite(a).all() and np.abs(a).max() > 0
    assert not cw[~live].astype(np.float32).any()
    rms = np.sqrt(np.mean(b.astype(np.float64) ** 2, axis=-1, keepdims=True)) + 1e-30
    moved = a != b
    drift = np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), rms)
    rows_sel = np.concatenate(
        [
            np.linspace(starts[r], starts[r + 1] - 1, 6).astype(int)
            for r in range(len(starts) - 1)
        ]
    )
    ref = _f64_reference(step, rows_sel)
    rref = np.sqrt(np.mean(ref**2, axis=-1, keepdims=True)) + 1e-30

    def err(x):
        e = np.abs(x[rows_sel].astype(np.float32).astype(np.float64) - ref) / rref
        return e.max(), np.quantile(e, 0.99)

    return moved.mean(), drift.max(), err(plain), err(cw)


def _within(moved, drift, plain_err, cw_err):
    """The float64 rule (the class walk's error at most 2x the plain walk's) and a drift bound against the plain walk.

    Off TPU, XLA's CPU dot of BF16 probabilities and FP8 values accumulates a lone operand with BF16 rounding but a
    concatenated one in f32, so the class walk (one P.V over concatenated sub-group rows) is the more exact of the two
    there and moves many outputs by about a BF16 unit; the drift bound is set by the plain walk's own CPU error. The
    MXU accumulates both forms in f32 (the TPU microbench measures the moved share on real selections)."""
    (p_max, p_p99), (c_max, c_p99) = plain_err, cw_err
    return drift <= 2.0**-5 and p_max < 0.1 and c_max <= 2 * p_max and c_p99 <= 2 * p_p99


@pytest.mark.parametrize(
    "sub,compact,ring",
    [(16, 0, 0), (16, 4, 0), (16, 0, 3), (32, 0, 0), (32, 4, 3)],
    ids=["s16", "s16-compact", "s16-ring3", "s32", "s32-compact-ring3"],
)
def test_class_walk_matches_the_plain_walk(kernels, sub, compact, ring):
    step = _step(3, (640, 300), (2000, 5000), nsub=GROUP // sub)
    extra = {"walk_ring": ring} if ring else {}
    plain = _walk(step, compact_reqs=compact, **extra)
    jax.clear_caches()
    cw = _walk(step, compact_reqs=compact, subgroups=sub, **extra)
    moved, drift, perr, cerr = _compare(step, plain, cw)
    print(
        f"class walk S{sub} vs plain fos=2 walk: {moved:.2e} of outputs moved, "
        f"max {drift:.2e} of max(|out|, RMS); f64 error plain {perr}, class walk {cerr}"
    )
    assert _within(moved, drift, perr, cerr), (moved, drift, perr, cerr)


def test_wrong_touch_mapping_fails(kernels, monkeypatch):
    # Planted control on the walk kernel alone (no fos=2 guard, which would re-run rows
    # that lose all their keys): touch codes that name the next sub-group instead of the
    # touched one attend rows to keys they never selected and skip keys they did.
    step = _step(3, (640,), (5000,), tokens=640)
    q, _, blocks, lengths, table, pool, _ = step
    groups_cap = table.shape[1] * PAGE // RATIO
    bits, ubits, usize, vlengths = union_bits_plan(
        blocks, lengths, group=GROUP, union_cap=CAP, groups_cap=groups_cap, ratio=RATIO
    )
    page_rows = jnp.asarray(np.asarray(table).reshape(-1, GROUP, table.shape[1])[:, 0])
    common = dict(group=GROUP, union_cap=CAP, kv_tile=KV_TILE, ratio=RATIO, lean=True, fast_walk=True,
                  line_matmul=True, lean_gathered=True, mask_view=True, vguard_lean=True, bf16_softmax=True,
                  fos=2, lean_tile=True)
    rows_i, ids_i = ud.union_gather_list_reference(ubits, usize, page_rows, ratio=RATIO, page_size=PAGE,
                                                   union_cap=CAP, kv_tile=KV_TILE)
    tiles_i = ud.union_gather_reference(pool, bits, rows_i, ids_i, ratio=RATIO, line_matmul=True)
    plain = np.asarray(ud.union_walk_kernel(q, None, None, usize, vlengths, pool, None, gathered=tiles_i, **common))

    def class_walk():
        ubits_cls, coded, touch = ud.subgroup_plan(bits, lengths, group=GROUP, subgroups=SUB, ratio=RATIO,
                                                   union_cap=CAP, groups_cap=groups_cap, kv_tile=KV_TILE)
        rows_c, ids_c = ud.subgroup_list(ubits_cls, usize, page_rows, listed="reference", ratio=RATIO,
                                         page_size=PAGE, union_cap=CAP, kv_tile=KV_TILE,
                                         classes=len(ud.subgroup_classes(NSUB)))
        tiles_c = ud.union_gather_reference(pool, bits, rows_c, ids_c, ratio=RATIO, line_matmul=True)
        return np.asarray(ud.union_walk_kernel(q, None, None, usize, coded, pool, None, gathered=tiles_c,
                                               subgroups=SUB, subgroup_touch=touch, **common))

    good = class_walk()
    original = ud._touch_codes

    def shifted(nsub):
        codes = original(nsub).copy()
        for mask in range(1, 1 << nsub):
            rot = ((mask << 1) | (mask >> (nsub - 1))) & ((1 << nsub) - 1)
            codes[mask] = original(nsub)[rot]
        return codes

    monkeypatch.setattr(ud, "_touch_codes", shifted)
    bad = class_walk()
    live = np.asarray(lengths) > 0
    a, b, c = (x[live].astype(np.float32) for x in (good, bad, plain))
    rms = np.sqrt(np.mean(c.astype(np.float64) ** 2, axis=-1, keepdims=True)) + 1e-30

    def drift(x):
        return float((np.abs(x - c) / np.maximum(np.maximum(np.abs(x), np.abs(c)), rms)).max())

    print(f"kernel alone: class walk drift {drift(a):.2e}, planted wrong touch codes drift {drift(b):.2e}")
    assert drift(a) <= 2.0**-5
    assert not np.isfinite(b).all() or drift(b) > 0.25


def test_guard_rerun_is_the_plain_rerun(kernels):
    # Scores past the exp range make the fos=2 guard fire: both walks return the exact
    # walk on the id-order list.
    step = _step(4, (512,), (4000,), tokens=512, scale=40.0)
    plain = _walk(step)
    jax.clear_caches()
    cw = _walk(step, subgroups=SUB)
    assert ud._FOS_GUARD_TRACED
    np.testing.assert_array_equal(cw.view(np.uint16), plain.view(np.uint16))


def test_flat_output(kernels, monkeypatch):
    monkeypatch.setenv("VLLM_TPU_QSA_QCHAIN", "1")
    monkeypatch.setenv("VLLM_TPU_QSA_QCHAIN_EDITS", "4")
    q, gate, blocks, lengths, table, pool, starts = _step(
        5, (512,), (3000,), tokens=512
    )
    gate2 = gate.reshape(len(q), -1)
    flat_step = (q, gate2, blocks, lengths, table, pool, starts)
    plain = _walk(flat_step, walk_ring=3)
    jax.clear_caches()
    cw = _walk(flat_step, subgroups=SUB, walk_ring=3)
    moved, drift, perr, cerr = _compare(flat_step, plain, cw)
    assert _within(moved, drift, perr, cerr), (moved, drift, perr, cerr)


def test_dispatch_passes_the_key(kernels, monkeypatch):
    from vllm_torchtpu.kernels.qwen4_exp import qsa_rpa

    seen = {}
    original = ud.union_walk_prefill

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(ud, "union_walk_prefill", spy)
    for k, v in {
        "VLLM_TPU_QSA_PREFILL_UNION_WALK": "64",
        "VLLM_TPU_QSA_PREFILL_UNION_MIN_CONTEXT": "0",
        "VLLM_TPU_QSA_PREFILL_UNION_CAP": str(CAP),
        "VLLM_TPU_QSA_PREFILL_UNION_KV_TILE": str(KV_TILE),
        "VLLM_TPU_QSA_PREFILL_LEAN": "1",
        "VLLM_TPU_QSA_PREFILL_UNION_LISTED": "reference",
        "VLLM_TPU_QSA_PREFILL_UNION_GATHERED": "reference",
        "VLLM_TPU_QSA_PREFILL_UNION_IN_PLACE": "1",
        "VLLM_TPU_QSA_PREFILL_UNION_GATHERED_LEAN": "1",
        "VLLM_TPU_QSA_PREFILL_UNION_BF16_SOFTMAX": "1",
        "VLLM_TPU_QSA_PREFILL_UNION_FOS": "2",
        "VLLM_TPU_QSA_PREFILL_UNION_LEAN_TILE": "1",
        "VLLM_TPU_QSA_PREFILL_UNION_CLASS_WALK": str(SUB),
    }.items():
        monkeypatch.setenv(k, v)
    q, gate, blocks, lengths, table, pool, starts = _step(6, (1024,), (3000,))
    qsa_rpa._prefill_attention(
        q, gate, blocks, lengths, table, pool, starts, kv_heads=2, ratio=RATIO
    )
    assert seen.get("subgroups") == SUB
