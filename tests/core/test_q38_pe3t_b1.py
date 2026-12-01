# SPDX-License-Identifier: Apache-2.0
"""P-E3t (B1-CLIMB-3, fix E on b1): b1's staged decode leaves every TARGET destination row byte-identical with E off
and E on, on the same landing; only draft rows of tokens in [skip, Dp) change (zero-filled with E off, landed from the
producer's staging with E on). Main's ruling 2026-12-01: the "E does not touch target KV / outputs" claim rests on
the CPU proof (a greedy output check is void under synthetic acceptance), so this row asserts it directly.

T1, for both decode paths h0 runs (QWEN4_EXP_PD_FAST_ADMIT _routed_indices_shared_rows, and the reference
_routed_indices), the SMALL and SERVED routed geometries, ranks 0 and tp-1, and P-E3 D2's loads: three plans of ONE
reservation and ONE set of destination tables,
  FULL = indices(Hp=0)          (no draft gap: every row lands; the reference for every row's source),
  OFF  = indices(Hp, Dp=0)      (E off: today's one-bound gap),
  ON   = indices(Hp, Dp)        (E on), with skip < Dp < Hp and Dp = Hp.
Each plan becomes one table destination row -> (array, source row, paired source row) (tile padding collapses; a row
written twice with two sources fails). The repack is a pure gather/scatter of those rows, so equal tables mean equal
bytes for a given staging (C). A row is a DRAFT row iff FULL's source row lies in a staging page reserved for an
mtp.* owner (the reservation's own per-owner pages; page = row // stage_rows, pd_route._flat), so the classification
does not come from the gap code under test. Asserted:
  - the gdn state rows and the destination row set are the same in all three plans;
  - every non-draft row has FULL's source in OFF and in ON (target KV byte-identical, E off vs on);
  - every draft row where OFF and ON differ is zero-filled in OFF (copy from staging row 0) and lands FULL's source in
    ON; their count == the one-bound zero count up to Dp (P-E3 D2's zd) > 0; the other draft rows are equal (both
    zero-filled, or both land FULL's source), the zero-filled ones == z1 - zd.
Mutants (PE3T_MUT, must turn T1 red): tgtcut (_DraftGap.split cuts a target owner's rows like a draft owner's),
wrongsrc (with a draft end, the landed draft rows read a shifted staging row).
Helpers _st / _geo / _owners / _consumer are byte copies of tests/core/test_q38_pe3_b1.py's (B1-CLIMB-2, 1b6b0c88c5);
_dst_tables / _loads are too except that their local `import numpy as np` is the module's. So this file runs on its own.
"""

import os
from types import SimpleNamespace as NS

import numpy as np
import pytest

MUT = os.environ.get("PE3T_MUT", "")


def out(msg):
    print(f"PE3T {msg}")


def _st():
    from vllm_torchtpu.models.vllm.qwen4_exp import pd_staging as st

    return st


@pytest.fixture(autouse=True)
def mutant(monkeypatch):
    """The kit's code mutants (PE3T_MUT); none by default."""
    if not MUT:
        return
    st = _st()
    orig = st._DraftGap.split
    if MUT == "tgtcut":  # the gap split cuts target owners' rows as if they were draft rows

        def split(self, name, s, d, tokens):
            return orig(self, name if name.startswith("mtp.") else "mtp." + name, s, d, tokens)

    elif MUT == "wrongsrc":  # with a draft end, the landed draft rows read a shifted staging row

        def split(self, name, s, d, tokens):
            s2, d2 = orig(self, name, s, d, tokens)
            if name.startswith("mtp.") and self.start > 0:
                s2 = s2 + 1
            return s2, d2

    else:
        raise AssertionError(f"unknown PE3T_MUT {MUT!r}")
    monkeypatch.setattr(st._DraftGap, "split", split)
    out(f"mutant PE3T_MUT={MUT}")


def _geo(name):
    """The fast-admit test's SMALL and SERVED routed geometries (tests/runner/test_qwen4_exp_pd_fast_admit)."""
    rt = _st().pd_route
    if name == "small":
        return dict(geo=rt.RouteGeometry(tp=4, dcp=2, dst_block=128, src_block=320, ratio=4, ssm_rows_src=8,
                                         conv_rows_src=8, ssm_rows_dst=2, stage_rows=2),
                    fa=[1, 3], layers=5, kv_heads=2, slots=2, pages=1 << 15, shape=(256, 256, 4), state_entries=2,
                    big=2049)
    return dict(geo=rt.RouteGeometry(tp=8, dcp=4, dst_block=512, src_block=3200, ratio=4, ssm_rows_src=3072,
                                     conv_rows_src=128, ssm_rows_dst=384),
                fa=[3 + 4 * i for i in range(12)], layers=48, kv_heads=2, slots=4, pages=65536,
                shape=(16384, 16384, 36), state_entries=4, big=95_000)


def _owners(spec):
    names = []
    for i in range(spec["layers"]):
        if i in spec["fa"]:
            p = f"model.layers.{i}.self_attn"
            names += [p, p + ".compressed_k", p + ".raw_ring"]
        else:
            names.append(f"model.layers.{i}.linear_attn")
    names.append("model.ple")
    p = "mtp.layers.0.self_attn"
    return names + [p, p + ".compressed_k", p + ".raw_ring"]


def _consumer(spec, fast, rank=0):
    """b1's StagedConsumer at a routed geometry with the MTP draft's owners: the fast-admit test's assembly
    (tests/runner/test_qwen4_exp_pd_fast_admit.consumer, mtp=True), on the b1 module, draft KV on."""
    import torch

    st = _st()
    g = spec["geo"]
    c = object.__new__(st.StagedConsumer)
    c._fast_admit = fast
    c.route, c.ratio, c.dst_block, c.src_block = g, g.ratio, g.dst_block, g.src_block
    c.rank = st.RankSlice(tp_size=g.tp, tp_rank=rank, num_kv_heads=spec["kv_heads"], main_dcp=g.dcp)
    names = _owners(spec)
    c.src_groups = [
        NS(page_count=lambda n, k=st.owner_kind(name): (
            0 if n == 0 else -(-n // g.src_block) if k in ("main", "compressed") else 1))
        for name in names
    ]
    c._src_owner = {n: i for i, n in enumerate(names)}
    c.manifest = NS(pools=[NS(layer_name=n, tag=f"t{i}") for i, n in enumerate(names)])
    c.shared = None
    c.landing = None
    free = torch.ones(spec["pages"], dtype=torch.int32)
    free[0] = 0
    c.free = free
    c.reservations, c.skips, c.tokens = {}, {}, {}
    dst_owner, dst_compressed, gi = {}, {}, 0
    for n in names:
        if st.owner_kind(n) != "compressed":
            dst_owner[n] = gi
            gi += 1
    owner_gi = 0
    for j, n in enumerate(x for x in names if st.owner_kind(x) == "compressed"):
        if j % spec["slots"] == 0:
            owner_gi = gi
            gi += 1
        dst_compressed[n] = (owner_gi, (j % spec["slots"]) * (g.dst_block // (2 * g.ratio)))
    c._dst_owner, c._dst_compressed = dst_owner, dst_compressed
    c._gdn_names = [n for n in dst_owner if st.owner_kind(n) == "gdn"]
    c._state_entry = 0
    c._repack_shape = spec["shape"]
    c._split_gdn = 0 < len(c._gdn_names) <= c._repack_shape[2]
    c._zero_draft = {}
    c.n_dst_groups = gi
    c.draft_kv = True
    return c


def _dst_tables(c, spec, num_tokens, seed=0):
    st = _st()
    g = spec["geo"]
    kinds = {gi: st.owner_kind(n) for n, gi in c._dst_owner.items()}
    ids = np.random.default_rng(seed).permutation(np.arange(1, 1_000_000))
    out_, cur = [], 0
    for gi in range(c.n_dst_groups):
        kind = kinds.get(gi, "compressed")
        if kind == "compressed":
            k = -(-num_tokens // g.dst_block)
        elif kind == "main":
            k = -(-num_tokens // (g.dcp * g.dst_block))
        else:
            k = spec["state_entries"]
        out_.append([int(x) for x in ids[cur:cur + k]])
        cur += k
    return out_


def _loads(spec):
    """(tokens, prefix) cases (the fast-admit test's loads): full, prefix-aware, short."""
    g = spec["geo"]
    q = int(np.lcm.reduce([g.dcp * g.dst_block, 2 * g.ratio * g.stage_rows, g.dcp * g.stage_rows]))
    big = spec["big"]
    return [(big, 0), (big, (big // q - 1) * q), (big // 2 + 1, q), (3 * q + 7, 2 * q)]


# -- the landing tables --------------------------------------------------------------------------------------------


def _table(arrs):
    """One plan as (rows [n, 4] = destination row, array (1 main / 0 copy), source row, paired source row) sorted by
    destination with tile padding collapsed, and the gdn state rows [m, 1 + k] = (entry, source pages...)."""
    main_s, main_d, copy_s, copy_d, gdn_s, gdn_d = (np.asarray(a, dtype=np.int64) for a in arrs)
    md, cd = main_d.reshape(-1), copy_d.reshape(-1)
    ms = main_s.reshape(len(md), -1) if len(md) else np.zeros((0, 1), dtype=np.int64)
    s1 = ms[:, 1] if ms.shape[1] > 1 else np.zeros(len(md), dtype=np.int64)
    rows = np.stack([
        np.concatenate([md, cd]),
        np.concatenate([np.ones(len(md), dtype=np.int64), np.zeros(len(cd), dtype=np.int64)]),
        np.concatenate([ms[:, 0], copy_s.reshape(-1)]),
        np.concatenate([s1, np.zeros(len(cd), dtype=np.int64)]),
    ], axis=1)
    rows = np.unique(rows, axis=0)
    dsts, counts = np.unique(rows[:, 0], return_counts=True)
    twice = dsts[counts > 1]
    assert not len(twice), f"destination rows written twice with different sources: {twice[:5].tolist()}"
    gd = gdn_d.reshape(-1)
    gdn = (np.unique(np.concatenate([gd.reshape(-1, 1), gdn_s.reshape(len(gd), -1)], axis=1), axis=0)
           if len(gd) else np.zeros((0, 1), dtype=np.int64))
    return rows, gdn


def _compare(full, off, on, draft_page, owned_page, stage, tag):
    (rf, gf), (ro, go), (rn, gn) = full, off, on
    assert np.array_equal(gf, go) and np.array_equal(gf, gn), f"{tag}: gdn state rows differ"
    assert np.array_equal(rf[:, 0], ro[:, 0]) and np.array_equal(rf[:, 0], rn[:, 0]), (
        f"{tag}: destination row sets differ (full {len(rf)} off {len(ro)} on {len(rn)})")
    assert int(rf[:, 2].max(initial=0)) // stage < len(draft_page), f"{tag}: a source page beyond the reservation map"
    assert np.all(owned_page[rf[:, 2] // stage]), f"{tag}: a FULL source row outside every owner's staging pages"
    draft = draft_page[rf[:, 2] // stage]
    same_off = np.all(ro == rf, axis=1)
    same_on = np.all(rn == rf, axis=1)
    bad = ~draft & ~(same_off & same_on)
    assert not bad.any(), (
        f"{tag}: {int(bad.sum())} TARGET rows differ; first full {rf[bad][:3].tolist()} off {ro[bad][:3].tolist()} "
        f"on {rn[bad][:3].tolist()}")
    zero_off = (ro[:, 1] == 0) & (ro[:, 2] == 0) & (ro[:, 3] == 0)
    diff = draft & ~np.all(ro == rn, axis=1)
    assert np.all(zero_off[diff]) and np.all(same_on[diff]), (
        f"{tag}: draft rows that differ are not (off zero-filled, on == full): "
        f"full {rf[diff & ~(zero_off & same_on)][:3].tolist()} off {ro[diff & ~(zero_off & same_on)][:3].tolist()} "
        f"on {rn[diff & ~(zero_off & same_on)][:3].tolist()}")
    eq = draft & ~diff
    assert np.all(zero_off[eq] | same_off[eq]), f"{tag}: equal draft rows neither zero-filled nor full's source"
    return int((~draft).sum()), int(draft.sum()), int(diff.sum()), int((eq & zero_off).sum())


# -- T1 ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("geo", ["small", "served"])
def test_pe3t_t1_target_rows_identical_e_off_vs_on(geo, monkeypatch):
    st = _st()
    monkeypatch.setattr(st, "quarantine_steps", lambda: 0)
    spec = _geo(geo)
    g = spec["geo"]
    span = 2 * g.ratio
    checked = 0
    for fast in (True, False):
        for rank in (0, g.tp - 1):
            c = _consumer(spec, fast, rank)
            for k, (n, skip) in enumerate(_loads(spec)):
                tables = _dst_tables(c, spec, n, seed=k)
                assert c.reserve(7, n, skip_tokens=skip)
                assert not c._shared_load(n)
                pages = c.reservations[7]
                own = np.full(spec["pages"], -1, dtype=np.int64)
                draft_page = np.zeros(spec["pages"], dtype=bool)
                for i, (name, ps) in enumerate(pages.items()):
                    ps = np.asarray(ps, dtype=np.int64)
                    assert np.all(own[ps] == -1), f"staging pages shared between owners ({name})"
                    own[ps] = i
                    if name.startswith("mtp."):
                        draft_page[ps] = True
                assert draft_page.any() and not draft_page[0]

                def plan(hp, dp):
                    arrs = c.indices(pages, tables, n, skip, draft_zero_until=hp, draft_cached_until=dp)
                    return _table(arrs), c.last_draft_rows, int(getattr(c, "last_draft_cached", 0))

                full, (lf, zf), _ = plan(0, 0)
                assert zf == 0
                for hp in (n, skip + max(span, (n - skip) // 2 // span * span)):
                    if hp <= skip + 2 * span or hp > n:
                        continue
                    off, (l1, z1), c1 = plan(hp, 0)
                    assert c1 == 0 and z1 > 0
                    mid = skip + max(span, (hp - skip) // 2 // span * span)
                    for dp in sorted({mid, hp}):
                        if not skip < dp <= hp:
                            continue
                        zd = plan(dp, 0)[1][1] if dp < hp else z1
                        on, (ln, zn), cn = plan(hp, dp)
                        tag = f"{geo} fast={fast} rank={rank} n={n} skip={skip} Hp={hp} Dp={dp}"
                        tgt, dr, diff, zero_both = _compare(full, off, on, draft_page, own >= 0, g.stage_rows, tag)
                        out(f"T1 {tag}: target rows {tgt} identical in full/off/on; draft rows {dr}: off->on changed "
                            f"{diff} (zd {zd}), zero-filled in both {zero_both} (z1 - zd {z1 - zd}); on counters "
                            f"landed {ln} zeroed {zn} cached {cn}")
                        assert tgt > 0 and dr > 0
                        assert diff == zd > 0 and zero_both == z1 - zd and cn == zd and zn == z1 - zd
                        checked += 1
                c.release(7)
    out(f"T1 {geo}: {checked} (load, Hp, Dp) cases checked")
    assert checked >= 4, checked
