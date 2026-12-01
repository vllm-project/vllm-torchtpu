# SPDX-License-Identifier: Apache-2.0
"""P-E1b (B3B4PE1B-1 for B3B4-CLIMB-2; fix E's DECODE half on b3, Q38_FORM=b3, CPU).

Fix E = QWEN4_EXP_PD_DRAFT_CACHE=1: the b3 F2 producer keeps its MTP draft KV in its prefix cache and publishes the end
of its valid draft rows Dp (qwen_producer_draft_hit_tokens) beside its prefix hit Hp. The b3 staged decode now lands the
producer's draft rows of tokens in [Hd, Dp) and zero-fills only [max(Hd, Dp), Hp) (Hd = the decode-local prefix). The
decode env of record (C1 / the c216-sup render, decode section) selects the paths under test: QWEN4_EXP_PD_ROUTED_DST
8:4:512 + QWEN4_EXP_PD_FAST_ADMIT (indices -> _routed_indices -> _routed_indices_shared_rows),
QWEN4_EXP_PD_BATCHED_ADMISSION (stage3_admission.BatchedAdmission.reserve -> _stage3_reserve_destination_reduced),
QWEN4_EXP_PD_SYNC_REPACK (_stage3_finish_destination keeps the load, repack_landed in the named step),
QWEN4_EXP_PD_LANDX_DEFER_REPACK (the post-forward repack in submit_deferred_loads, and its fallback), with
QWEN4_EXP_PACK_MAIN_KV (paired main KV), VLLM_TPU_QSA_COMPRESSED_DCP + QWEN4_EXP_PD_DRAFT_KV_SPLIT_KEYS (split keys, the
draft's included) and QWEN4_EXP_PD_REPACK_SHAPE 8192:8192:36. Every staged repack plans in StagedConsumer.plan_repack.

Rows (consumers assembled as tests/runner/test_qwen4_exp_pd_fast_admit.consumer does, credited; B1-CLIMB-2's b1 rows
tests/core/test_q38_pe3_b1.py D1-D5 / G1 / G2 and the q38f kit_s2 P8 / P9 / P13 rows ported, credited):
- D1  _DraftGap two-bound split; start 0 is the one-bound split byte for byte.
- D2  routed indices, both builders (reference and FAST_ADMIT shared rows), small and served geometry, plain and C1
      layouts: Dp <= Hd = one-bound arrays; Dp >= Hp zero-fills nothing; Hd < Dp < Hp zero-fills exactly one-bound(Hp)
      minus one-bound(Dp); every landed row reads the staging row a full landing reads.
- D3  the broadcast indices builder (no ROUTED_DST; not C1's path, ported for completeness): the same rules.
- T1  flag off: indices, plans and counters byte-identical to the BASE tree's pd_staging (f3541203bb, PE1B_BASE).
- T2  flag on: the staged MTP decode is admitted, the producer's draft rows are carried, reserved and planned, and the
      plan writes the producer's own draft KV rows (no zero-fill) below Dp; draft cache counter rows_cached > 0.
- T3  identity: both legs on (or off) agree; a one-sided flag fails the peers' handshake both ways.
- T4  each C1 path carries the draft end: a scheduler carry + grouped replay; b batched admission + snapshot; c per-load
      reserve; d SYNC_REPACK repack_landed; e LANDX deferred + fallback; f the landing without SYNC_REPACK.
- T5  target-KV identity: the same payload and admission, flag off vs on: every TARGET group's landed bytes (main KV,
      compressed keys, GDN state pages incl. conv, ring, PLE) identical; only the draft groups differ.
- G1  the producer patches install nothing on a decode-leg KV cache config; a producer that cannot cache still refuses.
- G2  VLLM_TPU_KV_DECODE_FAST_PATH=1 (the decode): the producer patch leaves KVCacheManager unwrapped, so the KV decode
      fast path (kv_decode_fast_path.patch_kv_decode_fast_path) can still install.
- G3  the decode checks its rebuilt producer plan with option (a)'s rule (no spurious warning with the flag on).
- R1  the D2 reader (f0_rows.py, PE1B_KIT) parses the option (a) line unchanged and its share falls with E on.

PE1B_FORCE_FLAG_OFF=1: the kit's FLAGOFF mutant. PE1B_MUT=<name>: the kit's code mutants (see ``mutant``).
"""

import dataclasses
import hashlib
import importlib.util
import inspect
import os
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

ENV_SET = {
    "TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL": "1", "QWEN4_EXP_PACK_COMPRESSED_K": "0", "QWEN4_EXP_PACK_MAIN_KV": "0",
    "TPU_KV_RESHARD_TRANSPORT": "raiden", "TPU_RAIDEN_POOL_TAGS_PER_LAYER": "1", "TPU_RAIDEN_QWEN35_ADMISSION": "0",
    "TPU_RAIDEN_KIMIK3_ADMISSION": "0", "TPU_RAIDEN_GLM_ADMISSION": "0", "TPU_RAIDEN_DSV4_ADMISSION": "0",
    "QWEN4_EXP_PD_DRAFT_KV": "1", "VLLM_TPU_MAMBA_CHECKPOINT_RETENTION": "1", "VLLM_TPU_MAMBA_DECODE_CHECKPOINT": "1",
}
ENV_DEL = ("QWEN4_EXP_PD_DRAFT_CACHE", "QWEN4_EXP_PD_ZERO_DRAFT_KV", "QWEN4_EXP_PD_DRAFT_KV_FORCE_GAP",
           "QWEN4_EXP_PD_DRAFT_HOLD", "VLLM_TPU_KV_DECODE_FAST_PATH", "VLLM_TPU_QSA_MAIN_KV_DCP",
           "VLLM_TPU_QSA_MTP_KV_DCP", "QWEN4_EXP_PD_SYNC_REPACK", "QWEN4_EXP_PD_SYNC_REPACK_AB_S",
           "QWEN4_EXP_PD_ROUTED_DST", "QWEN4_EXP_PD_FAST_ADMIT", "QWEN4_EXP_PD_BATCHED_ADMISSION",
           "QWEN4_EXP_PD_LANDX_DEFER_REPACK", "QWEN4_EXP_PD_DEFER_LOAD_SUBMIT", "QWEN4_EXP_PD_DIVERGENT_HITS",
           "QWEN4_EXP_PD_SHARED_COMPRESSED", "QWEN4_EXP_PD_VERIFY_SPLIT_KEYS", "QWEN4_EXP_PD_STAGING_QUARANTINE_STEPS",
           "VLLM_TPU_OFFLOAD_TIER_X2")
KVM = ("__init__", "get_computed_blocks", "get_computed_blocks_for_connector", "allocate_slots", "free",
       "pop_blocks_for_free")
MTP = "mtp.layers.0.self_attn"
FLAG_ON = os.environ.get("PE1B_FORCE_FLAG_OFF", "") != "1"
MUT = os.environ.get("PE1B_MUT", "")
# The served C1-like load (served geometry): a prefix-aware load, Hd = one decode entry (DCP 4 x 512 tokens),
# Hp = 8 producer pages, Dp = 4 producer pages (Hd < Dp < Hp: a two-bound gap).
C1_LOAD = dict(n=47_501, skip=2048, hp=25_600, dp=12_800)


def out(msg):
    print(f"PE1B {msg}")


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for k in ENV_DEL:
        monkeypatch.delenv(k, raising=False)
    for k, v in ENV_SET.items():
        monkeypatch.setenv(k, v)


@pytest.fixture
def flag(monkeypatch):
    if FLAG_ON:
        monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_CACHE", "1")
    else:
        monkeypatch.delenv("QWEN4_EXP_PD_DRAFT_CACHE", raising=False)
    out(f"flag QWEN4_EXP_PD_DRAFT_CACHE={'1' if FLAG_ON else 'unset (FLAGOFF mutant)'}")


def _st():
    from vllm_torchtpu.models.vllm.qwen4_exp import pd_staging as st

    assert "/_forms/b3/" in st.__file__, st.__file__
    return st


_BASE = {}


def _base():
    """The BASE tree's b3 pd_staging (f3541203bb), loaded by path from PE1B_BASE (its own pd_route beside it)."""
    if "m" not in _BASE:
        path = os.path.join(os.environ["PE1B_BASE"],
                            "src/vllm_torchtpu/_forms/b3/vllm_torchtpu/models/vllm/qwen4_exp/pd_staging.py")
        spec = importlib.util.spec_from_file_location("pd_staging_pe1b_base", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _BASE["m"] = mod
    return _BASE["m"]


# -- the kit's code mutants ------------------------------------------------------------------------------------------


def _draft_dst_pages(self, dst_tables):
    """Destination pages of the draft (mtp.) owners, for the T5 mutants."""
    pages = set()
    for name, gi in self._dst_owner.items():
        if name.startswith("mtp."):
            pages.update(int(p) for p in dst_tables[gi])
    for name, (gi, _) in self._dst_compressed.items():
        if name.startswith("mtp."):
            pages.update(int(p) for p in dst_tables[gi])
    return sorted(pages)


@pytest.fixture(autouse=True)
def mutant(monkeypatch, env):
    """PE1B_MUT: each mutant breaks one site; the kit names the rows that must turn red."""
    if not MUT:
        return
    from vllm_torchtpu.core import producer_draft_cache as pdc
    from vllm_torchtpu.models.vllm.qwen4_exp import pd_connector as pc

    st = _st()
    cls, wcls = st.StagedConsumer, pc.Qwen4ExpRaidenWorker
    if MUT == "zerofill":  # flag on, the decode still zero-fills [Hd, Hp): the gap ignores Dp
        orig_init = st._DraftGap.__init__
        monkeypatch.setattr(st._DraftGap, "__init__", lambda self, end, start=0: orig_init(self, end, 0))
    elif MUT == "routed":  # the reference routed builder drops Dp
        orig_r = cls._routed_indices

        def routed(self, src_pages, dst_tables, num_tokens, skip_tokens, draft_zero_until=0, draft_cached_until=0):
            if not self._fast():
                draft_cached_until = 0
            return orig_r(self, src_pages, dst_tables, num_tokens, skip_tokens, draft_zero_until, draft_cached_until)

        monkeypatch.setattr(cls, "_routed_indices", routed)
    elif MUT == "fastrows":  # the FAST_ADMIT shared-rows builder (C1's) drops Dp
        orig_f = cls._routed_indices_shared_rows

        def fastrows(self, src_pages, dst_tables, num_tokens, skip_tokens, draft_zero_until=0, draft_cached_until=0):
            return orig_f(self, src_pages, dst_tables, num_tokens, skip_tokens, draft_zero_until, 0)

        monkeypatch.setattr(cls, "_routed_indices_shared_rows", fastrows)
    elif MUT == "bcast":  # the broadcast builder drops Dp
        orig_i = cls.indices

        def bcast(self, src_pages, dst_tables, num_tokens, skip_tokens=0, first=None, draft_zero_until=0,
                  draft_cached_until=0):
            if self.route is None:
                draft_cached_until = 0
            return orig_i(self, src_pages, dst_tables, num_tokens, skip_tokens, first, draft_zero_until,
                          draft_cached_until)

        monkeypatch.setattr(cls, "indices", bcast)
    elif MUT == "plan":  # the reservation's Dp never reaches plan_repack (SYNC_REPACK, LANDX, the landing step)
        monkeypatch.setattr(cls, "draft_cached_start", lambda self, uuid: 0)
    elif MUT in ("batched", "perload"):  # an admission reserve site drops src_draft_tokens
        name = "_stage3_reserve_destination_reduced" if MUT == "batched" else "_stage3_reserve_destination"
        orig_w = getattr(wcls, name)

        def strip(meta):
            if dataclasses.is_dataclass(meta):
                return dataclasses.replace(meta, src_draft_tokens=0)
            return NS(**{**vars(meta), "src_draft_tokens": 0})

        if MUT == "batched":
            monkeypatch.setattr(wcls, name, lambda self, req_meta, reduced_free: orig_w(self, strip(req_meta),
                                                                                        reduced_free))
        else:
            monkeypatch.setattr(wcls, name, lambda self, dest, req_meta, tp_group: orig_w(self, dest, strip(req_meta),
                                                                                          tp_group))
    elif MUT == "snapshot":  # the batched admission's snapshot forgets draft_cached
        orig_s = wcls._stage3_admission_snapshot

        def snap(self):
            saved = orig_s(self)
            return saved if saved is None else saved[:5]

        monkeypatch.setattr(wcls, "_stage3_admission_snapshot", snap)
    elif MUT == "carry":  # the scheduler carry drops the producer's draft end
        orig_c = pc.Qwen4ExpRaidenConnector._carry_producer_hit

        def carry(self, request):
            orig_c(self, request)
            meta = getattr(getattr(self, "connector_scheduler", None), "reqs_to_load", {}).get(request.request_id)
            if meta is not None and hasattr(meta, "src_draft_tokens"):
                meta.src_draft_tokens = 0

        monkeypatch.setattr(pc.Qwen4ExpRaidenConnector, "_carry_producer_hit", carry)
    elif MUT == "onesided":  # the identity loses the flag: a one-sided pair would pass the handshake
        orig_id = wcls._collect_pd_semantics

        def collect(self, runner):
            sem = orig_id(self, runner)
            for r in sem.get("ranks", ()):
                r.get("state_flags", {}).pop("mtp_draft_cache", None)
            return sem

        monkeypatch.setattr(wcls, "_collect_pd_semantics", collect)
    elif MUT == "nogate":  # the producer patches install on a decode-leg config
        monkeypatch.setattr(pdc, "producer_config", lambda kv_cache_config: True)
    elif MUT == "nofpgate":  # the producer patch wraps KVCacheManager on a fast-path decode
        monkeypatch.setattr(pdc, "_decode_fast_path_leg", lambda: False)
    elif MUT in ("t5a", "t5b", "t5c"):  # flag on (a Dp reaches the planner): corrupt a TARGET group's landing
        orig_t = cls.indices

        def corrupt(self, src_pages, dst_tables, num_tokens, skip_tokens=0, first=None, draft_zero_until=0,
                    draft_cached_until=0):
            arrs = list(orig_t(self, src_pages, dst_tables, num_tokens, skip_tokens, first, draft_zero_until,
                               draft_cached_until))
            if draft_cached_until <= 0:
                return tuple(arrs)
            draft_pages = _draft_dst_pages(self, dst_tables)
            B = self.dst_block
            ms, md, cs, cd = arrs[:4]
            tmain = ~np.isin(md // B, draft_pages)
            if MUT == "t5a":  # (a) a draft row into a target group's slot
                sel = np.isin(cd // B, draft_pages) & (cs != 0)
                if sel.any():
                    draft_src = int(cs[sel][0])
                else:
                    draft_src = int(np.asarray(ms).reshape(len(md), -1)[~tmain][0, 0])
                arrs[2] = np.concatenate([cs, [draft_src]]).astype(np.int64)
                arrs[3] = np.concatenate([cd, [int(md[tmain][0])]]).astype(np.int64)
            elif MUT == "t5b":  # (b) the target main landing shifted by the draft gap
                md = md.copy()
                md[tmain] += max(1, draft_cached_until - skip_tokens)
                arrs[1] = md
            else:  # (c) one target group's copies skipped (the first target compressed-key owner group)
                gi0 = next(gi for n, (gi, _) in self._dst_compressed.items() if not n.startswith("mtp."))
                keep = ~np.isin(cd // B, [int(p) for p in dst_tables[gi0]])
                arrs[2], arrs[3] = cs[keep], cd[keep]
            return tuple(arrs)

        monkeypatch.setattr(cls, "indices", corrupt)
    else:
        raise AssertionError(f"unknown PE1B_MUT {MUT!r}")
    out(f"mutant PE1B_MUT={MUT}")


# -- consumers (tests/runner/test_qwen4_exp_pd_fast_admit.consumer, with the MTP draft's owners) --------------------


def _geo(st, name):
    rt = st.pd_route
    if name == "small":
        return dict(geo=rt.RouteGeometry(tp=4, dcp=2, dst_block=128, src_block=320, ratio=4, ssm_rows_src=8,
                                         conv_rows_src=8, ssm_rows_dst=2, stage_rows=2),
                    fa=[1, 3], layers=5, kv_heads=2, slots=2, pages=1 << 15, shape=(256, 256, 4), state_entries=2,
                    big=2049, paired=2)
    # The served geometry at C1's decode keys: ROUTED_DST 8:4:512, 3,200-token producer pages, REPACK_SHAPE
    # 8192:8192:36; 12 full-attention layers (10 of them paired under PACK_MAIN_KV), 36 GDN layers, one PLE owner.
    return dict(geo=rt.RouteGeometry(tp=8, dcp=4, dst_block=512, src_block=3200, ratio=4, ssm_rows_src=3072,
                                     conv_rows_src=128, ssm_rows_dst=384),
                fa=[3 + 4 * i for i in range(12)], layers=48, kv_heads=2, slots=4, pages=65536,
                shape=(8192, 8192, 36), state_entries=4, big=95_000, paired=10)


def _owners(spec):
    names = []
    for i in range(spec["layers"]):
        if i in spec["fa"]:
            p = f"model.layers.{i}.self_attn"
            names += [p, p + ".compressed_k", p + ".raw_ring"]
        else:
            names.append(f"model.layers.{i}.linear_attn")
    names.append("model.ple")
    return names + [MTP, MTP + ".compressed_k", MTP + ".raw_ring"]


def _consumer(st, spec, fast, rank=0, c1=False):
    """``c1``: C1's decode layout: paired main KV (QWEN4_EXP_PACK_MAIN_KV), every compressed owner DCP-split (the
    draft's too: QWEN4_EXP_PD_DRAFT_KV_SPLIT_KEYS) and spread chunk padding."""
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
    dst_owner, dst_compressed, gi, owner_gi = {}, {}, 0, 0
    for n in names:
        if st.owner_kind(n) != "compressed":
            dst_owner[n] = gi
            gi += 1
    for j, n in enumerate(x for x in names if st.owner_kind(x) == "compressed"):
        if j % spec["slots"] == 0:
            owner_gi = gi
            gi += 1
        dst_compressed[n] = (owner_gi, (j % spec["slots"]) * (g.dst_block // (2 * g.ratio)))
    if c1:
        fa = [f"model.layers.{i}.self_attn" for i in spec["fa"]]
        pairs = {fa[k]: (fa[k], fa[k + 1]) for k in range(0, spec["paired"], 2)}
        away = {m for members in pairs.values() for m in members[1:]}
        dst_owner = {n: x for n, x in dst_owner.items() if n not in away}
        c._main_pairs = pairs
        c._dcp_owners = frozenset(dst_compressed)
        c._null_rows = (g.stage_rows, g.dst_block)
    c._dst_owner, c._dst_compressed = dst_owner, dst_compressed
    c._gdn_names = [n for n in dst_owner if st.owner_kind(n) == "gdn"]
    c._state_entry = 0
    c._repack_shape = spec["shape"]
    c._split_gdn = 0 < len(c._gdn_names) <= c._repack_shape[2]
    c._zero_draft = {}
    c.n_dst_groups = gi
    c.draft_kv = True
    return c


def _dst_tables(st, c, spec, num_tokens, seed=0):
    g = spec["geo"]
    kinds = {gi: st.owner_kind(n) for n, gi in c._dst_owner.items()}
    ids = np.random.default_rng(seed).permutation(np.arange(1, 1_000_000))
    tables, cur = [], 0
    for gi in range(c.n_dst_groups):
        kind = kinds.get(gi, "compressed")
        if kind == "compressed":
            k = -(-num_tokens // g.dst_block)
        elif kind == "main":
            k = -(-num_tokens // (g.dcp * g.dst_block))
        else:
            k = spec["state_entries"]
        tables.append([int(x) for x in ids[cur:cur + k]])
        cur += k
    return tables


def _quantum(g):
    return int(np.lcm.reduce([g.dcp * g.dst_block, 2 * g.ratio * g.stage_rows, g.dcp * g.stage_rows]))


def _loads(spec):
    """(tokens, Hd) cases: full, prefix-aware (one quantum short of the end), short, tiny."""
    q = _quantum(spec["geo"])
    big = spec["big"]
    return [(big, 0), (big, (big // q - 1) * q), (big // 2 + 1, q), (3 * q + 7, 2 * q)]


def _zero_set(arrs):
    """Destination rows the plan zero-fills: copy rows from staging row 0 (the never-reserved null page)."""
    cs, cd = np.asarray(arrs[2]), np.asarray(arrs[3])
    return set(cd[cs == 0].tolist())


def _written(arrs):
    """dst row -> staging row(s) the plan writes it from (main sources, then copy rows)."""
    ms, md, cs, cd = (np.asarray(a) for a in arrs[:4])
    ms = ms.reshape(len(md), -1) if len(md) else ms.reshape(0, 1)
    w = {int(d): tuple(int(x) for x in s) for d, s in zip(md.tolist(), ms.tolist())}
    w.update({int(d): (int(s),) for d, s in zip(cd.tolist(), cs.tolist())})
    return w


def _same(a, b, what):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), what


def _deep_same(a, b, what):
    if a is None or b is None:
        assert a is None and b is None, what
    elif isinstance(a, (tuple, list)):
        assert isinstance(b, (tuple, list)) and len(a) == len(b), what
        for x, y in zip(a, b):
            _deep_same(x, y, what)
    elif isinstance(a, (int, float, str)):
        assert a == b, what
    else:
        _same(a, b, what)


# -- D1 --------------------------------------------------------------------------------------------------------------


def test_pe1b_d1_draft_gap_two_bound():
    st = _st()
    t = np.arange(0, 64, dtype=np.int64)
    s = np.arange(1000, 1064, dtype=np.int64)
    d = np.arange(5000, 5064, dtype=np.int64)
    for end, start in ((40, 0), (40, 16), (40, 40), (40, 60), (0, 16)):
        one, two = st._DraftGap(end), st._DraftGap(end, start)
        s1, d1 = one.split(MTP, s, d, lambda: t)
        s2, d2 = two.split(MTP, s, d, lambda: t)
        zero = (t >= start) & (t < end) if end > 0 else np.zeros(len(t), bool)
        z2 = np.concatenate(two.zero_rows) if two.zero_rows else np.zeros(0, np.int64)
        out(f"D1 end {end} start {start}: zeroed {two.zeroed} cached {two.cached} landed {two.landed}")
        assert np.array_equal(z2, d[zero]) and np.array_equal(d2, d[~zero]) and np.array_equal(s2, s[~zero])
        assert two.zeroed == int(zero.sum()) and two.landed == len(d) - int(zero.sum())
        assert two.cached == (int((t < min(start, end)).sum()) if end > 0 else 0)
        if start == 0:
            z1 = np.concatenate(one.zero_rows) if one.zero_rows else np.zeros(0, np.int64)
            assert np.array_equal(z1, z2) and np.array_equal(d1, d2) and np.array_equal(s1, s2)
            assert (one.landed, one.zeroed, two.cached) == (two.landed, two.zeroed, 0)
    target = st._DraftGap(40, 16)
    s3, d3 = target.split("model.layers.3.self_attn", s, d, lambda: t)
    assert s3 is s and d3 is d and (target.zeroed, target.cached, target.landed) == (0, 0, 0)


# -- D2 --------------------------------------------------------------------------------------------------------------


D2_CASES = [pytest.param("small", False, id="small-plain"), pytest.param("small", True, id="small-c1"),
            pytest.param("served", True, id="served-c1")]


@pytest.mark.parametrize("geo,c1", D2_CASES)
def test_pe1b_d2_routed_two_bound(geo, c1, monkeypatch):
    st = _st()
    monkeypatch.setattr(st, "quarantine_steps", lambda: 0)
    spec = _geo(st, geo)
    g = spec["geo"]
    span = 2 * g.ratio
    checked = 0
    for rank in (0, g.tp - 1):
        ref, fast = _consumer(st, spec, False, rank, c1), _consumer(st, spec, True, rank, c1)
        for k, (n, skip) in enumerate(_loads(spec)):
            tables = _dst_tables(st, ref, spec, n, seed=k)
            assert ref.reserve(7, n, skip_tokens=skip) and fast.reserve(7, n, skip_tokens=skip)
            assert ref.reservations[7] == fast.reservations[7]
            pages = ref.reservations[7]

            def plan(hp, dp):
                got = []
                for c in (ref, fast):
                    arrs = c.indices(pages, tables, n, skip, draft_zero_until=hp, draft_cached_until=dp)
                    got.append((arrs, c.last_draft_rows, int(getattr(c, "last_draft_cached", -1))))
                (ra, rr, rc), (fa, fr, fc) = got
                for a, b in zip(ra, fa):
                    _same(b, a, f"D2 {geo} rank {rank} n {n} skip {skip} Hp {hp} Dp {dp}: builders differ")
                assert rr == fr and rc == fc, (rr, fr, rc, fc)
                return ra, rr, rc

            full = _written(plan(0, 0)[0])
            for hp in (n, skip + max(span, (n - skip) // 2 // span * span)):
                if hp <= skip + 2 * span or hp > n:
                    continue
                base, (l1, z1), c1_ = plan(hp, 0)
                zset1 = _zero_set(base)
                # z1 may be 0 on a rank whose DCP slice owns no draft token of [Hd, Hp) (split keys, main DCP).
                assert c1_ == 0 and len(zset1) == z1
                for dp in sorted({max(0, skip - span), skip}):  # Dp <= Hd: the one-bound split byte for byte
                    arrs, rows, cached = plan(hp, dp)
                    for a, b in zip(base, arrs):
                        _same(b, a, f"D2 Dp {dp} <= Hd {skip} differs from the one-bound split")
                    assert rows == (l1, z1) and cached == 0
                for dp in (hp, n):  # Dp >= Hp: nothing zero-filled; the draft rows of [Hd, Hp) land, counted cached
                    arrs, rows, cached = plan(hp, dp)
                    assert not _zero_set(arrs) and rows == (l1 + z1, 0) and cached == z1, (rows, cached)
                    assert _written(arrs) == full, "Dp >= Hp must be the full landing"
                dp = skip + max(span, (hp - skip) // 2 // span * span)
                if skip < dp < hp:  # the two-bound gap
                    dbase, (ld, zd), _ = plan(dp, 0)
                    arrs, rows, cached = plan(hp, dp)
                    zset = _zero_set(arrs)
                    out(f"D2 {geo} c1 {c1} rank {rank} n {n} Hd {skip} Hp {hp} Dp {dp}: one-bound zeroed {z1} "
                        f"two-bound zeroed {rows[1]} cached {cached}")
                    assert zset == zset1 - _zero_set(dbase)
                    assert rows == (l1 + zd, z1 - zd) and cached == zd
                    w = _written(arrs)
                    assert set(w) == set(full)
                    assert all(w[d] == full[d] for d in w if d not in zset), "a landed row reads another source"
                    checked += int(0 < zd < z1)
            ref.release(7)
            fast.release(7)
    assert checked >= 2, checked


# -- D3 (broadcast builder) ------------------------------------------------------------------------------------------


def _bcast(st, rank):
    spec = dict(fa=[1, 3], layers=5, slots=2)
    c = object.__new__(st.StagedConsumer)
    c.route, c.ratio, c.dst_block, c.src_block = None, 4, 128, 320
    c.rank = st.RankSlice(tp_size=4, tp_rank=rank, num_kv_heads=2, main_dcp=2)
    names = _owners(spec)
    c.src_groups = [None] * len(names)
    c._src_owner = {n: i for i, n in enumerate(names)}
    dst_owner, dst_compressed, gi, owner_gi = {}, {}, 0, 0
    for n in names:
        if st.owner_kind(n) != "compressed":
            dst_owner[n] = gi
            gi += 1
    for j, n in enumerate(x for x in names if st.owner_kind(x) == "compressed"):
        if j % spec["slots"] == 0:
            owner_gi = gi
            gi += 1
        dst_compressed[n] = (owner_gi, (j % spec["slots"]) * (128 // 8))
    c._dst_owner, c._dst_compressed = dst_owner, dst_compressed
    c._gdn_names = [n for n in dst_owner if st.owner_kind(n) == "gdn"]
    c._state_entry, c._zero_draft, c.draft_kv = 0, {}, True
    return c, names, gi


def test_pe1b_d3_broadcast_two_bound():
    st = _st()
    checked = 0
    for rank in (0, 3):
        for n, skip in ((2049, 0), (3000, 1280)):
            c, names, groups = _bcast(st, rank)
            rng = np.random.default_rng(n + rank)
            ids = iter(rng.permutation(np.arange(1, 100_000)).tolist())
            src = {name: [next(ids) for _ in range(-(-n // 320) if st.owner_kind(name) in ("main", "compressed")
                                                   else 1)] for name in names}
            kinds = {gi: st.owner_kind(x) for x, gi in c._dst_owner.items()}
            tables = []
            for gi in range(groups):
                kind = kinds.get(gi, "compressed")
                k = -(-n // 128) if kind == "compressed" else -(-n // 256) if kind == "main" else 2
                tables.append([next(ids) for _ in range(k)])

            def plan(hp, dp):
                arrs = c.indices(src, tables, n, skip, None, draft_zero_until=hp, draft_cached_until=dp)
                return arrs, c.last_draft_rows, int(getattr(c, "last_draft_cached", -1))

            full = _written(plan(0, 0)[0])
            hp = skip + (n - skip) // 2 // 8 * 8
            dp = skip + (hp - skip) // 2 // 8 * 8
            base, (l1, z1), _ = plan(hp, 0)
            dbase, (ld, zd), _ = plan(dp, 0)
            arrs, rows, cached = plan(hp, dp)
            zset = _zero_set(arrs)
            out(f"D3 rank {rank} n {n} Hd {skip} Hp {hp} Dp {dp}: one-bound zeroed {z1} two-bound zeroed {rows[1]} "
                f"cached {cached}")
            assert z1 > zd > 0 and zset == _zero_set(base) - _zero_set(dbase)
            assert rows == (l1 + zd, z1 - zd) and cached == zd
            w = _written(arrs)
            assert set(w) == set(full) and all(w[d] == full[d] for d in w if d not in zset)
            for a, b in zip(plan(hp, 0)[0], plan(hp, skip)[0]):
                _same(b, a, "D3 Dp = Hd must be the one-bound split")
            checked += 1
    assert checked == 4


# -- T1: flag off, byte-identical to the BASE tree --------------------------------------------------------------------


T1_CASES = [pytest.param("small", False, False, id="small-plain-ref"),
            pytest.param("small", False, True, id="small-plain-fast"),
            pytest.param("small", True, True, id="small-c1-fast"),
            pytest.param("served", True, True, id="served-c1-fast")]


@pytest.mark.parametrize("geo,c1,fast", T1_CASES)
def test_pe1b_t1_flag_off_identity_vs_base(geo, c1, fast, monkeypatch):
    from vllm_torchtpu.models.vllm.qwen4_exp import pd_connector as pc

    monkeypatch.delenv("QWEN4_EXP_PD_DRAFT_CACHE", raising=False)
    st, bst = _st(), _base()
    for m in (st, bst):
        monkeypatch.setattr(m, "quarantine_steps", lambda: 0)
    sh, sb = _geo(st, geo), _geo(bst, geo)
    g = sh["geo"]
    span = 2 * g.ratio
    compared = 0
    for rank in (0, g.tp - 1):
        h, b = _consumer(st, sh, fast, rank, c1), _consumer(bst, sb, fast, rank, c1)
        uuid = 100
        for k, (n, skip) in enumerate(_loads(sh)):
            tables = _dst_tables(st, h, sh, n, seed=k)
            for hp in sorted({0, skip, skip + (n - skip) // 2 // span * span, n}):
                uuid += 1
                assert h.reserve(uuid, n, skip_tokens=skip, draft_zero_until=hp)
                assert b.reserve(uuid, n, skip_tokens=skip, draft_zero_until=hp)
                assert h.reservations[uuid] == b.reservations[uuid]
                ze = h.draft_zero_end(uuid, n)
                assert ze == b.draft_zero_end(uuid, n)
                hi = h.indices(h.reservations[uuid], tables, n, skip, draft_zero_until=ze)
                bi = b.indices(b.reservations[uuid], tables, n, skip, draft_zero_until=ze)
                for x, y in zip(hi, bi):
                    _same(x, y, f"T1 {geo} rank {rank} n {n} Hd {skip} Hp {hp}: indices differ from BASE")
                assert h.last_draft_rows == b.last_draft_rows
                _deep_same(h.plan_repack(uuid, tables, n).chunks, b.plan_repack(uuid, tables, n).chunks,
                           f"T1 {geo} rank {rank} n {n} Hd {skip} Hp {hp}: plan chunks differ from BASE")
                h.release(uuid)
                b.release(uuid)
                compared += 1
        assert h.draft_stats() == b.draft_stats()
        assert getattr(h, "draft_cache_stats", lambda: {})() == {}
        assert not h.__dict__.get("draft_cached")
        assert bool(h.free.equal(b.free))
    # The scheduler carry with the flag off: the producer's draft end is never carried.
    params = {st.PRODUCER_HIT_PARAM: 9600, st.PRODUCER_DRAFT_HIT_PARAM: 6400}
    meta = NS(src_cached_tokens=0, src_draft_tokens=0)
    conn = object.__new__(pc.Qwen4ExpRaidenConnector)
    conn.connector_scheduler = NS(reqs_to_load={"r1": meta})
    conn._carry_producer_hit(NS(request_id="r1", kv_transfer_params=params))
    assert (meta.src_cached_tokens, meta.src_draft_tokens) == (9600, 0)
    if hasattr(st, "published_draft_tokens"):
        assert st.published_draft_tokens(params) == 0
    out(f"T1 {geo} c1 {c1} fast {fast}: {compared} loads byte-identical to BASE (flag off)")


# -- shared C1 helpers for T2 / T4 / T5 --------------------------------------------------------------------------------


def _carried(st, n, skip, hp, dp, tables, uuid=7, rid="r1"):
    """The scheduler half: a real _Stage3LoadMeta, the producer's published (Hp, Dp) carried onto it
    (update_state_after_alloc -> _carry_producer_hit), then the grouped replay's dataclasses.replace."""
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import _Stage3LoadMeta
    from vllm_torchtpu.models.vllm.qwen4_exp import pd_connector as pc

    meta = _Stage3LoadMeta(uuid=uuid, source_req_id=rid, local_block_ids=[1, 2, 3], num_tokens=n,
                           src_controller_address="ctl:0", src_job_name="prefill", src_engine_id="prefill-engine",
                           src_data_replica_idx=0, src_parallelism=8, group_block_ids=[list(t) for t in tables],
                           skip_tokens=skip)
    conn = object.__new__(pc.Qwen4ExpRaidenConnector)
    conn.connector_scheduler = NS(reqs_to_load={rid: meta})
    params = {st.PRODUCER_HIT_PARAM: hp, st.PRODUCER_DRAFT_HIT_PARAM: dp}
    conn._carry_producer_hit(NS(request_id=rid, kv_transfer_params=params))
    # tpu_connector's grouped replay copy (``dataclasses.replace(req_meta, ...)``, every b3 decode load)
    return meta, dataclasses.replace(
        meta, local_block_ids=list(meta.local_block_ids),
        group_block_ids=[list(p) for p in meta.group_block_ids])


def _worker(c, sync=True):
    from vllm_torchtpu.models.vllm.qwen4_exp.pd_connector import Qwen4ExpRaidenWorker

    w = object.__new__(Qwen4ExpRaidenWorker)
    w._staging = c
    w._sync_repack = sync
    w._sync_on = lambda now=None: True
    w._pending_repacks = {}
    w._stage3_submitted_load_metas = {}
    w.tp_rank = 0
    return w


def _record_runs(c):
    """No device work on CPU: the repack's plan is recorded instead of run."""
    plans = []
    c.run_repack = plans.append
    return plans


def _expected(st, spec, rank, c1, tables, n, skip, hp, dp, fast=True):
    """The two-bound landing computed directly on a twin consumer (explicit Hp, Dp), and the one-bound counts."""
    t = _consumer(st, spec, fast, rank, c1)
    assert t.reserve(99, n, skip_tokens=skip)
    t.indices(t.reservations[99], tables, n, skip, draft_zero_until=hp)
    one = t.last_draft_rows
    t.indices(t.reservations[99], tables, n, skip, draft_zero_until=hp, draft_cached_until=dp)
    return dict(rows=t.last_draft_rows, cached=t.last_draft_cached, one=one)


def _full_writes(st, spec, rank, c1, tables, n, skip, uuid, fast=True):
    """Every row a full landing (no gap) of the same reservation writes, from its repack plan."""
    t = _consumer(st, spec, fast, rank, c1)
    assert t.reserve(uuid, n, skip_tokens=skip)
    pages = t.reservations[uuid]
    plans = _record_runs(t)
    t.repack(uuid, tables, n)
    return pages, _plan_writes(st, plans[-1])


def _plan_writes(st, plan):
    """dst row -> staging row(s) over every chunk of a recorded repack plan (what the device programs receive)."""
    w = {}
    for ch in plan.chunks:
        ms, md, cs, cd = (np.asarray(a) for a in st.unpacked_chunk(ch)[:4])
        ms = ms.reshape(len(md), -1)
        w.update({int(d): tuple(int(x) for x in s) for d, s in zip(md.tolist(), ms.tolist())})
        w.update({int(d): (int(s),) for d, s in zip(cd.tolist(), cs.tolist())})
    return w


def _check_draft_rows(st, c, writes, full, tables, n, skip, hp, dp, what):
    """The MTP draft's main KV and compressed keys on this rank: tokens below Dp read the producer's own staging row
    (the full landing's), tokens in [Dp, Hp) read the null page (zero-fill), tokens from Hp on land as before."""
    rank, B = c.rank, c.dst_block
    t_main = st.main_tokens_np(n, B, rank, skip)
    d_main = st.main_dst_np(n, tables[c._dst_owner[MTP]], B, rank, skip)
    gi, offset = c._dst_compressed[MTP + ".compressed_k"]
    split = c._split_rank(MTP + ".compressed_k")
    t_keys = st.pair_tokens_np(n, c.ratio, skip, B, split)
    d_keys = st.compressed_dst_np(n, c.ratio, tables[gi], B, skip, offset, rank=split)
    real = zero = 0
    for kind, ts, ds in (("main", t_main, d_main), ("keys", t_keys, d_keys)):
        for t, d in zip(ts.tolist(), ds.tolist()):
            assert d in writes and d in full, f"{what}: draft {kind} row of token {t} not written"
            if t < dp:
                assert writes[d][0] != 0 and writes[d] == full[d], f"{what}: draft {kind} token {t} < Dp {dp} not landed"
                real += 1
            elif t < hp:
                assert writes[d] == (0,), f"{what}: draft {kind} token {t} in [Dp, Hp) not zero-filled"
                zero += 1
            else:
                assert writes[d] == full[d] and writes[d][0] != 0, f"{what}: draft {kind} token {t} >= Hp changed"
    return real, zero


# -- T2 --------------------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("flag")
def test_pe1b_t2_decode_admits_and_lands_the_producer_draft_kv(monkeypatch):
    from tests.distributed.test_qwen4_exp_pd_draft_kv import build_connector, connector_config, peer_fingerprint, \
        semantics

    # (a) the synthetic PD handshake with the flag on both legs, and the decode's admission
    p_on = peer_fingerprint(semantics(monkeypatch, True, tp_size=1))
    d_on = peer_fingerprint(semantics(monkeypatch, True, tp_size=8))
    assert p_on == d_on, "both legs on must agree"
    build_connector(connector_config(k=3, tp=8, pp=1, producer=False))  # b3's staged MTP decode (C1's decode)
    build_connector(connector_config())  # the F2 producer: PP8 TP1, MTP K=1
    cfg = connector_config()
    cfg.speculative_config = None  # a PP producer without MTP: neither leg
    with pytest.raises(ValueError, match="neither the F2 producer") as ei:
        build_connector(cfg)
    out(f"T2 neither: {str(ei.value)[:160]}")
    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_KV_FORCE_GAP", "0.25")
    with pytest.raises(ValueError, match="refuses QWEN4_EXP_PD_DRAFT_KV_FORCE_GAP"):
        build_connector(connector_config(k=3, tp=8, pp=1, producer=False))
    monkeypatch.delenv("QWEN4_EXP_PD_DRAFT_KV_FORCE_GAP")
    # (b) carry -> reserve -> plan on the served C1 layout: the producer's own draft rows land below Dp
    st = _st()
    monkeypatch.setattr(st, "quarantine_steps", lambda: 0)
    spec = _geo(st, "served")
    n, skip, hp, dp = (C1_LOAD[k] for k in ("n", "skip", "hp", "dp"))
    for rank, fast in ((0, True), (5, True), (0, False)):
        c = _consumer(st, spec, fast, rank, c1=True)
        tables = _dst_tables(st, c, spec, n, seed=rank)
        meta0, meta = _carried(st, n, skip, hp, dp, tables)
        assert (meta0.src_cached_tokens, meta0.src_draft_tokens) == (hp, dp)
        w = _worker(c)
        assert w._stage3_reserve_destination("r1", meta, None)
        assert c.draft_zero_end(7, n) == hp and c.draft_cached_start(7) == dp
        pages, full = _full_writes(st, spec, rank, True, tables, n, skip, 7, fast)
        assert c.reservations[7] == pages
        plans = _record_runs(c)
        c.repack(7, tables, n)
        real, zero = _check_draft_rows(st, c, _plan_writes(st, plans[-1]), full, tables, n, skip, hp, dp,
                                       f"T2 rank {rank} fast {fast}")
        stats = c.draft_cache_stats()
        out(f"T2 rank {rank} fast {fast}: draft rows landed from the producer {real}, zero-filled {zero}; "
            f"option (a) {c.draft_stats()} draft cache {stats}")
        assert real > 0 and zero > 0 and stats["rows_cached"] == real and stats["cached_loads"] == 1
        assert c.draft_stats()["rows_zeroed"] == zero


# -- T3 --------------------------------------------------------------------------------------------------------------


def _fps(monkeypatch, cache_on, tp_size):
    from tests.distributed.test_qwen4_exp_pd_draft_kv import peer_fingerprint, semantics

    if cache_on:
        monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_CACHE", "1")
    else:
        monkeypatch.delenv("QWEN4_EXP_PD_DRAFT_CACHE", raising=False)
    sem = semantics(monkeypatch, True, tp_size=tp_size)  # QWEN4_EXP_PD_DRAFT_KV on both legs
    return sem, peer_fingerprint(sem)


def test_pe1b_t3_one_sided_flag_fails_the_handshake(monkeypatch):
    ps_on, p_on = _fps(monkeypatch, True, 1)  # a TP1 producer stage
    ps_off, p_off = _fps(monkeypatch, False, 1)
    ds_on, d_on = _fps(monkeypatch, True, 8)  # one rank of the TP8 staged decode
    ds_off, d_off = _fps(monkeypatch, False, 8)
    assert ds_on["ranks"][0]["state_flags"].get("mtp_draft_cache") is True
    assert "mtp_draft_cache" not in ds_off["ranks"][0]["state_flags"]
    assert p_on == d_on and p_off == d_off, "both on (or both off) must agree"
    assert p_on != d_off, "producer on, decode off: the handshake must fail"
    assert p_off != d_on, "producer off, decode on: the handshake must fail"
    out("T3 both-on agree, both-off agree, producer-on/decode-off differ, producer-off/decode-on differ")


# -- T4: each C1 path carries the draft end -----------------------------------------------------------------------------


def _c1_load(monkeypatch, rank=0, fast=True):
    st = _st()
    monkeypatch.setattr(st, "quarantine_steps", lambda: 0)
    spec = _geo(st, "served")
    c = _consumer(st, spec, fast, rank, c1=True)
    n, skip, hp, dp = (C1_LOAD[k] for k in ("n", "skip", "hp", "dp"))
    tables = _dst_tables(st, c, spec, n, seed=11 + rank)
    return st, spec, c, tables, n, skip, hp, dp


@pytest.mark.usefixtures("flag")
def test_pe1b_t4a_scheduler_carry_and_grouped_replay(monkeypatch):
    st, spec, c, tables, n, skip, hp, dp = _c1_load(monkeypatch)
    meta0, meta = _carried(st, n, skip, hp, dp, tables)
    out(f"T4a carried src_cached_tokens {meta0.src_cached_tokens} src_draft_tokens {meta0.src_draft_tokens}; "
        f"after replay {meta.src_draft_tokens}")
    assert (meta0.src_cached_tokens, meta0.src_draft_tokens) == (hp, dp)
    assert meta.src_draft_tokens == dp and meta == meta0  # the replay keeps it (a field) and compares equal
    _, low = _carried(st, n, skip, 3200, dp, tables)  # Dp > Hp published: clipped to Hp
    assert low.src_draft_tokens == 3200


@pytest.mark.usefixtures("flag")
def test_pe1b_t4b_batched_admission_and_snapshot(monkeypatch):
    from vllm_torchtpu.distributed.kv_transfer import stage3_admission

    st, spec, c, tables, n, skip, hp, dp = _c1_load(monkeypatch)
    _, meta = _carried(st, n, skip, hp, dp, tables, uuid=7, rid="r1")
    _, meta2 = _carried(st, n, skip, hp, 6400, tables, uuid=8, rid="r2")
    w = _worker(c)
    adm = stage3_admission.prepare([("r1", meta), ("r2", meta2)], c.free, {}, 60.0, 0.0, None)
    assert adm.reserve("r1", meta, w._stage3_reserve_destination_reduced, w._stage3_destination_pages_needed)
    out(f"T4b after r1: draft_zero {c.__dict__.get('draft_zero')} draft_cached {c.__dict__.get('draft_cached')}")
    assert c.__dict__.get("draft_cached") == {7: dp} and c.__dict__.get("draft_zero") == {7: hp}
    saved = w._stage3_admission_snapshot()
    assert adm.reserve("r2", meta2, w._stage3_reserve_destination_reduced, w._stage3_destination_pages_needed)
    assert c.__dict__["draft_cached"] == {7: dp, 8: 6400}
    w._stage3_admission_restore(saved)  # the pass rolls back r2
    assert c.__dict__["draft_cached"] == {7: dp} and c.__dict__["draft_zero"] == {7: hp}
    assert set(c.reservations) == {7}


@pytest.mark.usefixtures("flag")
def test_pe1b_t4c_per_load_reserve(monkeypatch):
    st, spec, c, tables, n, skip, hp, dp = _c1_load(monkeypatch)
    _, meta = _carried(st, n, skip, hp, dp, tables)
    w = _worker(c)
    assert w._stage3_reserve_destination("r1", meta, None)
    assert c.__dict__.get("draft_cached") == {7: dp} and c.draft_cached_start(7) == dp
    c.release(7)
    assert 7 not in c.__dict__.get("draft_cached", {}) and c.draft_cached_start(7) == 0


def _landed_and_check(st, spec, c, w, tables, n, skip, hp, dp, run, what, rank=0, fast=True):
    """Admit through the batched admission (C1), finish the landing, run ``run`` (the path), check the plan."""
    from vllm_torchtpu.distributed.kv_transfer import stage3_admission

    _, meta = _carried(st, n, skip, hp, dp, tables)
    adm = stage3_admission.prepare([("r1", meta)], c.free, {}, 60.0, 0.0, None)
    assert adm.reserve("r1", meta, w._stage3_reserve_destination_reduced, w._stage3_destination_pages_needed)
    pages, full = _full_writes(st, spec, rank, True, tables, n, skip, 7, fast)
    assert c.reservations[7] == pages
    w._stage3_submitted_load_metas["r1"] = meta
    plans = _record_runs(c)
    run()
    assert len(plans) == 1, f"{what}: {len(plans)} repacks ran"
    exp = _expected(st, spec, rank, True, tables, n, skip, hp, dp, fast)
    real, zero = _check_draft_rows(st, c, _plan_writes(st, plans[0]), full, tables, n, skip, hp, dp, what)
    stats = c.draft_cache_stats()
    out(f"{what}: rows {c.last_draft_rows} cached {c.last_draft_cached} (want {exp['rows']} / {exp['cached']}; "
        f"one-bound {exp['one']}) draft cache {stats}")
    assert c.last_draft_rows == exp["rows"] and c.last_draft_cached == exp["cached"] == real > 0
    assert exp["rows"][1] < exp["one"][1] and stats["rows_cached"] == real and stats["cached_loads"] == 1
    assert 7 not in c.reservations and 7 not in c.__dict__.get("draft_cached", {})  # released with the load


@pytest.mark.usefixtures("flag")
def test_pe1b_t4d_sync_repack_lands_the_draft_rows(monkeypatch):
    st, spec, c, tables, n, skip, hp, dp = _c1_load(monkeypatch)
    w = _worker(c, sync=True)

    def run():
        w._stage3_finish_destination("r1", True)  # landed on this rank: kept for the named step
        assert "r1" in w._pending_repacks and not c.draft_cache_stats()
        w.repack_landed(["r1"])  # the step the scheduler names it in

    _landed_and_check(st, spec, c, w, tables, n, skip, hp, dp, run, "T4d SYNC_REPACK")


@pytest.mark.usefixtures("flag")
def test_pe1b_t4e_landx_deferred_and_fallback_land_the_draft_rows(monkeypatch):
    from vllm_torchtpu.models.vllm.qwen4_exp import pd_connector as pc

    for mode in ("deferred", "fallback"):
        st, spec, c, tables, n, skip, hp, dp = _c1_load(monkeypatch, rank=0)
        w = _worker(c, sync=True)
        conn = object.__new__(pc.Qwen4ExpRaidenConnector)
        conn.connector_worker = w
        conn._deferred_load_submit = None
        conn._sync_repack = True
        conn._landx = True

        def run(conn=conn, w=w, c=c, mode=mode):
            w._stage3_finish_destination("r1", True)
            if mode == "deferred":
                conn._connector_metadata = NS(qwen_landx_repack_req_ids=["r1"], qwen_repack_req_ids=[])
                conn._landx_take(w)  # start_load_kv: kept for after the forward
                assert not c.draft_cache_stats()
                conn.submit_deferred_loads()  # the post-forward point
                assert conn._landx_stats()["post_loads"] == 1
            else:
                conn.__dict__["_landx_pending"] = ["r1"]  # an earlier step's post-forward point never ran
                conn._connector_metadata = NS(qwen_landx_repack_req_ids=[], qwen_repack_req_ids=[])
                conn._landx_take(w)
                assert conn._landx_stats()["fallback_loads"] == 1

        _landed_and_check(st, spec, c, w, tables, n, skip, hp, dp, run, f"T4e LANDX {mode}")


@pytest.mark.usefixtures("flag")
def test_pe1b_t4f_landing_without_sync_repack(monkeypatch):
    st, spec, c, tables, n, skip, hp, dp = _c1_load(monkeypatch)
    w = _worker(c, sync=False)
    _, meta = _carried(st, n, skip, hp, dp, tables)
    assert w._stage3_reserve_destination("r1", meta, None)
    pages, full = _full_writes(st, spec, 0, True, tables, n, skip, 7)
    assert c.reservations[7] == pages
    w._stage3_submitted_load_metas["r1"] = meta
    plans = _record_runs(c)
    w._stage3_finish_destination("r1", True)  # repacked on landing
    assert len(plans) == 1
    real, zero = _check_draft_rows(st, c, _plan_writes(st, plans[0]), full, tables, n, skip, hp, dp, "T4f")
    out(f"T4f landing step: draft rows landed {real} zero-filled {zero} draft cache {c.draft_cache_stats()}")
    assert real > 0 and c.draft_cache_stats()["rows_cached"] == real


# -- T5: target-KV identity, flag off vs on ----------------------------------------------------------------------------


def _payload(row):
    """The synthetic producer payload of staging row ``row`` (the same bytes in both runs)."""
    return hashlib.blake2b(int(row).to_bytes(8, "little", signed=True), digest_size=16).digest()


def _group_bytes(st, c, plan, tables):
    """Per destination group: the set of (pool row, landed bytes) every chunk writes (main rows carry both paired
    members' bytes), and per GDN state page the bytes of its staging pages (SSM + conv: the page is the unit)."""
    page_group = {int(p): gi for gi, t in enumerate(tables) for p in t}
    B = c.dst_block
    groups: dict = {}
    for ch in plan.chunks:
        ms, md, cs, cd, gs, gd = st.unpacked_chunk(ch)
        ms, md, cs, cd = (np.asarray(a) for a in (ms, md, cs, cd))
        ms = ms.reshape(len(md), -1)
        for d, s in zip(md.tolist(), ms.tolist()):
            gi = page_group.get(int(d) // B)
            if gi is not None:
                groups.setdefault(gi, set()).add((int(d), "main", b"".join(_payload(x) for x in s)))
        for d, s in zip(cd.tolist(), cs.tolist()):
            gi = page_group.get(int(d) // B)
            if gi is not None:
                groups.setdefault(gi, set()).add((int(d), "copy", _payload(s)))
        if gs is not None:
            gd = np.asarray(gd).reshape(-1)
            gs = np.asarray(gs).reshape(len(gd), -1)
            for d, s in zip(gd.tolist(), gs.tolist()):
                gi = page_group.get(int(d))
                if gi is not None:
                    groups.setdefault(gi, set()).add((int(d), "gdn", b"".join(_payload(x) for x in s)))
    return {gi: hashlib.sha256(repr(sorted(v)).encode()).hexdigest() for gi, v in groups.items()}


def _group_names(st, c):
    names: dict = {}
    for n, gi in c._dst_owner.items():
        names.setdefault(gi, []).append(n)
    for n, (gi, _) in c._dst_compressed.items():
        names.setdefault(gi, []).append(n)
    return names


T5_CASES = [pytest.param(0, True, id="rank0-fast"), pytest.param(5, True, id="rank5-fast"),
            pytest.param(0, False, id="rank0-ref")]


@pytest.mark.usefixtures("flag")
@pytest.mark.parametrize("rank,fast", T5_CASES)
def test_pe1b_t5_target_kv_identical_flag_off_vs_on(rank, fast, monkeypatch):
    st = _st()
    monkeypatch.setattr(st, "quarantine_steps", lambda: 0)
    spec = _geo(st, "served")
    n, skip, hp, dp = (C1_LOAD[k] for k in ("n", "skip", "hp", "dp"))
    flag_value = os.environ.get("QWEN4_EXP_PD_DRAFT_CACHE")
    plans, cons, admitted = {}, {}, {}
    for leg in ("off", "on"):
        if leg == "off":
            monkeypatch.delenv("QWEN4_EXP_PD_DRAFT_CACHE", raising=False)
        elif flag_value is not None:
            monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_CACHE", flag_value)
        c = _consumer(st, spec, fast, rank, c1=True)
        tables = _dst_tables(st, c, spec, n, seed=23 + rank)
        _, meta = _carried(st, n, skip, hp, dp, tables)  # the same producer (Hp, Dp) published to both legs
        assert _worker(c)._stage3_reserve_destination_reduced(meta, reduced_free=None)
        admitted[leg] = (dict(c.reservations[7]), c.draft_cached_start(7))
        rec = _record_runs(c)
        c.repack(7, tables, n)
        plans[leg], cons[leg] = rec[0], (c, tables)
    (c_off, t_off), (c_on, t_on) = cons["off"], cons["on"]
    assert t_off == t_on and admitted["off"][0] == admitted["on"][0], "not the same admission"
    out(f"T5 rank {rank} fast {fast}: Dp reserved flag off {admitted['off'][1]} on {admitted['on'][1]}")
    names = _group_names(st, c_on)
    draft = {gi for gi, ns in names.items() if all(x.startswith("mtp.") for x in ns)}
    mixed = [gi for gi, ns in names.items() if gi not in draft and any(x.startswith("mtp.") for x in ns)]
    assert not mixed, f"a destination group mixes draft and target owners: {mixed}"
    g_off, g_on = _group_bytes(st, c_off, plans["off"], t_off), _group_bytes(st, c_on, plans["on"], t_on)
    target = sorted(gi for gi in names if gi not in draft and (gi in g_off or gi in g_on))
    kinds: dict = {}
    for gi in target:
        assert g_off.get(gi) == g_on.get(gi), f"T5 target group {gi} {names[gi]} differs flag off vs on"
        kind = st.owner_kind(names[gi][0])
        kinds[kind] = kinds.get(kind, 0) + 1
    changed = sorted(names[gi][0] for gi in draft if g_off.get(gi) != g_on.get(gi))
    out(f"T5 rank {rank} fast {fast}: target groups identical flag off vs on {len(target)} "
        f"({', '.join(f'{k} {v}' for k, v in sorted(kinds.items()))}); draft groups changed {changed}")
    assert set(kinds) >= {"main", "compressed", "gdn", "ring", "ple"}, kinds
    assert MTP in changed and MTP + ".compressed_k" in changed, "flag on must change the draft groups' landing"


# -- G1 / G2 / G3 ---------------------------------------------------------------------------------------------------


def _unwrap_kvm(monkeypatch):
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    from tests.platforms.test_mamba_checkpoint_retention import _unpatch

    _unpatch(monkeypatch)
    for name in KVM:
        if hasattr(KVCacheManager, name):
            monkeypatch.setattr(KVCacheManager, name, inspect.unwrap(getattr(KVCacheManager, name)))


def _patched_kvm(monkeypatch):
    """The served producer's KVCacheManager patches: checkpoint retention, divergent hits, then E (stage 1)."""
    from vllm_torchtpu.core import divergent_hybrid_hits as dh
    from vllm_torchtpu.core import mamba_checkpoint_retention as mcr
    from vllm_torchtpu.core import producer_draft_cache as pdc

    _unwrap_kvm(monkeypatch)
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_DIVERGENT_HITS", "1")
    monkeypatch.setenv("VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP", "1")
    mcr.patch_mamba_checkpoint_retention()
    dh.patch_divergent_hybrid_hits()
    pdc.patch_producer_draft_cache()
    return pdc


def _lines(monkeypatch, mod):
    got = []

    def info(fmt, *args, **kwargs):
        got.append(str(fmt) % args if args else str(fmt))

    monkeypatch.setattr(mod.logger, "info", info)
    return got


def _small_manager(draft):
    """tests/core/test_q38_dkve_b1_failclosed._manager's producer-shaped hybrid manager; ``draft`` = the mtp groups'
    spec: 'plain' (a decode's own MTP specs: no F2 bucket) or 'noncache' (the bucketed non-prefix-cacheable type: a
    producer whose draft cannot be cached)."""
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec

    from vllm_torchtpu.models.vllm.qwen4_exp import config as qc

    init_none_hash(sha256)
    b = 16
    main = FullAttentionSpec(block_size=b, num_kv_heads=1, head_size=64, dtype=torch.float32)
    keys = FullAttentionSpec(block_size=b, num_kv_heads=1, head_size=32, dtype=torch.float32)
    state = MambaSpec(block_size=b, shapes=((1, 64),), dtypes=(torch.float32,), mamba_cache_mode="align",
                      page_size_padded=main.page_size_bytes)
    wrap = {"noncache": qc.non_prefix_cacheable, "plain": lambda s: s}[draft]
    groups = [
        KVCacheGroupSpec(["model.layers.0.linear_attn"], state),
        KVCacheGroupSpec(["model.layers.3.self_attn"], main),
        KVCacheGroupSpec(["model.layers.3.self_attn.compressed_k"], keys),
        KVCacheGroupSpec(["mtp.layers.48.self_attn"], wrap(main)),
        KVCacheGroupSpec(["mtp.layers.48.self_attn.compressed_k"], wrap(keys)),
    ]
    config = KVCacheConfig(num_blocks=96, kv_cache_tensors=[], kv_cache_groups=groups,
                           prefix_cache_retention_interval=0)
    return KVCacheManager(config, max_model_len=4096, scheduler_block_size=b, hash_block_size=b, enable_caching=True)


@pytest.mark.usefixtures("flag")
def test_pe1b_g1_decode_leg_installs_nothing_producer_still_refuses(monkeypatch):
    pdc = _patched_kvm(monkeypatch)
    lines = _lines(monkeypatch, pdc)
    m = _small_manager("plain")
    stub = NS(config=NS(kv_group_configs=()), _lookup_groups=(0, 1))
    pdc._install_tier(stub, m.kv_cache_config)
    out(f"G1 decode leg: state {pdc.state_of(m)} tier {pdc.draft_tier_config_indices(stub)} lines {lines}")
    assert pdc.state_of(m) is None and pdc.draft_tier_config_indices(stub) == ()
    assert stub._lookup_groups == (0, 1)
    assert any("no F2 draft bucket" in x and "decode leg" in x for x in lines), lines
    assert any("stage 2: no F2 draft bucket" in x for x in lines), lines
    with pytest.raises(ValueError, match="no cached draft groups") as ei:
        _small_manager("noncache")
    out(f"G1 producer without a cacheable draft: {str(ei.value)[:240]}")


@pytest.mark.usefixtures("flag")
def test_pe1b_g2_fast_path_decode_keeps_kv_cache_manager_unwrapped(monkeypatch):
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    from vllm_torchtpu.core import producer_draft_cache as pdc

    _unwrap_kvm(monkeypatch)
    lines = _lines(monkeypatch, pdc)
    monkeypatch.setenv("VLLM_TPU_KV_DECODE_FAST_PATH", "1")  # C1's decode env
    before = {n: KVCacheManager.__dict__.get(n) for n in KVM}
    pdc.patch_producer_draft_cache()
    after = {n: KVCacheManager.__dict__.get(n) for n in KVM}
    changed = [n for n in KVM if after[n] is not before[n]]
    wrapped = [n for n in ("allocate_slots", "free", "pop_blocks_for_free")
               if hasattr(KVCacheManager.__dict__.get(n), "__wrapped__")]
    out(f"G2 fast-path decode: KVCacheManager entries changed {changed}, wrapped {wrapped}, lines {lines}")
    assert not changed and not wrapped, "the KV decode fast path would refuse a wrapped KVCacheManager"
    assert any("VLLM_TPU_KV_DECODE_FAST_PATH=1 (a decode leg)" in x for x in lines), lines
    monkeypatch.delenv("VLLM_TPU_KV_DECODE_FAST_PATH")
    pdc.patch_producer_draft_cache()  # without the fast path the same call wraps (the check is not vacuous)
    assert getattr(KVCacheManager.allocate_slots, pdc._PATCH_FLAG, False)


@pytest.mark.usefixtures("flag")
def test_pe1b_g3_decode_checks_the_option_a_rule(monkeypatch):
    st = _st()
    warned = []
    monkeypatch.setattr(st.logger, "warning", lambda fmt, *a, **k: warned.append(str(fmt) % a if a else str(fmt)))
    groups = [NS(layer_names=["model.layers.3.self_attn"], kv_cache_spec=NS(prefix_cacheable=True)),
              NS(layer_names=[MTP, MTP + ".compressed_k"], kv_cache_spec=NS(prefix_cacheable=False))]
    assert st.draft_group_problems(groups, cached=False) == []
    assert st.draft_group_problems(groups) != []  # the flag's producer rule (bucketed) on option (a)'s specs
    st.warn_draft_groups(groups, "decode", cached=False)
    assert not warned, warned
    src = inspect.getsource(st.StagedConsumer.__init__)
    assert 'warn_draft_groups(src_kv_groups, "decode", cached=False)' in src


# -- R1: the D2 reader on the decode's lines ------------------------------------------------------------------------


@pytest.mark.usefixtures("flag")
def test_pe1b_r1_d2_reader_share_falls_with_e(tmp_path, monkeypatch):
    st = _st()
    monkeypatch.setattr(st, "quarantine_steps", lambda: 0)
    spec = importlib.util.spec_from_file_location("f0_rows_pe1b", os.path.join(os.environ["PE1B_KIT"], "f0_rows.py"))
    f0 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f0)
    flag_value = os.environ.get("QWEN4_EXP_PD_DRAFT_CACHE")
    geo = _geo(st, "small")
    loads = [(2049, 0, 1600, 800), (2049, 256, 1792, 1024), (3000, 512, 2048, 2048), (1025, 0, 1024, 0)]
    shares, lines = {}, {}
    for leg in ("off", "on"):
        if leg == "off":
            monkeypatch.delenv("QWEN4_EXP_PD_DRAFT_CACHE", raising=False)
        elif flag_value is not None:
            monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_CACHE", flag_value)
        log = tmp_path / f"decode_{leg}.log"
        got = []

        def info(fmt, *args, got=got, **kwargs):
            got.append("INFO " + (str(fmt) % args if args else str(fmt)))

        monkeypatch.setattr(st.logger, "info", info)
        c = _consumer(st, geo, True, 0, c1=True)
        landed = zeroed = 0
        for uuid, (n, skip, hp, dp) in enumerate(loads, start=1):
            tables = _dst_tables(st, c, geo, n, seed=uuid)
            _, meta = _carried(st, n, skip, hp, dp, tables, uuid=uuid, rid=f"r{uuid}")
            assert _worker(c)._stage3_reserve_destination("r", meta, None)
            c._draft_logged = c._draft_cache_logged = -1e9  # every load logs (the 60-s throttle)
            _record_runs(c)
            c.repack(uuid, tables, n)
            landed += c.last_draft_rows[0]
            zeroed += c.last_draft_rows[1]
        log.write_text("\n".join(got) + "\n")
        shares[leg] = f0.decode_rows("d0", str(log))
        lines[leg] = sum("Qwen PD F2 draft cache rank0:" in x for x in got)
        out(f"R1 {leg}: f0_rows share {shares[leg]} hand {zeroed / max(1, landed):.5f} (landed {landed} zeroed "
            f"{zeroed}); 'draft cache rank0' lines {lines[leg]}")
        assert shares[leg] == zeroed / max(1, landed)
    assert lines == {"off": 0, "on": len(loads)}
    assert shares["on"] < shares["off"], shares
