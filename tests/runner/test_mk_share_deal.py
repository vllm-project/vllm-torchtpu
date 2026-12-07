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
"""Decode megakernel adapter: the share deal against the builder's.

The adapter's deal of a step's requests over the index shares is
runner/share_order.py, serving-roofline's bottomup/compose/share_order.py
kept byte for byte. These tests run the deal on the captures' contexts
(cmp-dcp4share data/share-table.md: the 8-live d127pd8 step, the 16-live
duocap16k step and its 12 longest requests) against the deals recorded there,
and, with a serving-roofline tree (MK_SERVING_ROOFLINE), against the
builder's own module on the same live sets. CPU only, stdlib and numpy.
"""

import importlib.util
import os
import random

import pytest

from vllm_torchtpu.runner import mk_tables as MT
from vllm_torchtpu.runner import share_deal_fast as SDF
from vllm_torchtpu.runner import share_order as SO

SR_ROOT = os.environ.get("MK_SERVING_ROOFLINE") or os.environ.get("TPU_MK_PROGRAM_ROOT")
SR_FILE = os.path.join(SR_ROOT or "", "bottomup", "compose", "share_order.py")

# The DCP4 b64 key's index split: kg, DCP group, interleave, requests a share,
# shares.
KW = {"kg": 2048, "world": 4, "il": 4, "ireq": 4, "shares": 4}
T = 4
C8 = [763708, 144499, 140633, 138508, 123989, 105107, 89284, 78783]
C16 = [763708, 364147, 284129, 275734, 257286, 160011, 144499, 140633,
       138508, 131015, 123989, 105107, 89284, 78783, 74608, 36763]  # fmt: skip
CAPTURES = {"8": C8, "12": C16[:12], "16": C16}
# (live, rule) -> (order, bounds), as cmp-dcp4share data/share-deal-expected.json
# records them; the same for the cached keys and the cached keys plus T.
RECORDED = {
    ("8", "scan_tiles"): ([0, 5, 6, 7, 1, 2, 3, 4], [0, 4, 8, 8, 8]),
    ("8", "group_extent"): ([0, 1, 4, 2, 3, 5, 6, 7], [0, 1, 3, 5, 8]),
    ("12", "scan_tiles"): (
        [0, 8, 9, 11, 1, 4, 6, 10, 2, 3, 5, 7],
        [0, 4, 8, 12, 12],
    ),
    ("12", "group_extent"): (
        [0, 1, 4, 11, 2, 6, 7, 9, 3, 5, 8, 10],
        [0, 1, 4, 8, 12],
    ),
    ("16", "scan_tiles"): (
        [0, 13, 14, 15, 1, 6, 8, 11, 2, 5, 7, 9, 3, 4, 10, 12],
        [0, 4, 8, 12, 16],
    ),
    ("16", "group_extent"): (
        [0, 13, 14, 15, 1, 8, 9, 11, 2, 5, 6, 7, 3, 4, 10, 12],
        [0, 4, 8, 12, 16],
    ),
}


@pytest.fixture(scope="module")
def compiled():
    """The compiled deal (share_deal_fast.warm, a few seconds once)."""
    assert SDF.warm() and SDF.compiled()


def _builder():
    """The builder's share_order module, loaded from its own file."""
    spec = importlib.util.spec_from_file_location("sr_share_order_deal", SR_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _live_sets():
    """Per-step live sets: each capture, every batch prefix of the 8- and
    16-live captures (requests finishing from the back), the 16-live
    capture less each one request (a finish anywhere), and served-like steps
    of 1 to 16 requests (lognormal contexts around 150k, one in eight with a
    request near 1M)."""
    out = [list(c) for c in CAPTURES.values()]
    out += [C8[:n] for n in range(1, 8)] + [C16[:n] for n in range(1, 16)]
    out += [C16[:k] + C16[k + 1 :] for k in range(16)]
    rng = random.Random(513)
    for _ in range(600):
        n = rng.randint(1, 16)
        ctx = [int(min(1048000, rng.lognormvariate(11.9, 0.7))) for _ in range(n)]
        if rng.random() < 0.125:
            ctx[rng.randrange(n)] = rng.randint(700000, 1048000)
        out.append(ctx)
    return out


@pytest.mark.parametrize("plus", [0, T])
@pytest.mark.parametrize("rule", ["scan_tiles", "group_extent"])
def test_the_deal_is_the_recorded_one_on_the_captures(rule, plus):
    """On the captures' contexts (the cached keys, and the keys with the
    step's rows) the adapter's deal gives the order and bounds
    cmp-dcp4share recorded from the builder."""
    for live, ctx in CAPTURES.items():
        got = SO.deal(rule, [c + plus for c in ctx], **KW)
        assert got == RECORDED[(live, rule)], (live, rule, plus)


@pytest.mark.skipif(
    not SR_ROOT or not os.path.isfile(SR_FILE),
    reason="no serving-roofline tree with share_order (MK_SERVING_ROOFLINE)",
)
def test_the_builders_module_and_the_adapters_deal_equally():
    """Ruling 513.3 (c): the builder's share_deal and deal, run from the
    builder's own file, and the adapter's give equal (order, bounds) on every
    per-step live set (the captures, their partial steps, served-like steps),
    under both rules, at 4 shares of 4 requests and at 2 shares of 8."""
    B = _builder()
    assert B is not SO and B.RULES == SO.RULES
    kws = [KW, dict(KW, ireq=8, shares=2)]
    n = 0
    for ctx in _live_sets():
        for kw in kws:
            if len(ctx) > kw["ireq"] * kw["shares"]:
                continue
            for plus in (0, T):
                keys = [c + plus for c in ctx]
                for rule in SO.RULES:
                    assert SO.deal(rule, keys, **kw) == B.deal(rule, keys, **kw)
                owned = [SO.owned_keys(k, kw["world"], kw["il"]) for k in keys]
                assert SO.share_deal(owned, kw["ireq"], kw["shares"]) == B.share_deal(
                    owned, kw["ireq"], kw["shares"]
                )
                n += 1
    assert n > 1000


@pytest.mark.skipif(
    not SR_ROOT or not os.path.isfile(SR_FILE),
    reason="no serving-roofline tree with share_order (MK_SERVING_ROOFLINE)",
)
def test_the_builders_module_and_the_compiled_deal_deal_equally(compiled):
    """Ruling 521.2: the compiled deal (share_deal_fast) and the builder's
    share_deal and deal, run from the builder's own file, give equal (order,
    bounds) on every per-step live set, under 4 shares of 4 and 2 of 8."""
    B = _builder()
    n = 0
    for ctx in _live_sets():
        for kw in [KW, dict(KW, ireq=8, shares=2)]:
            if len(ctx) > kw["ireq"] * kw["shares"]:
                continue
            for plus in (0, T):
                keys = [c + plus for c in ctx]
                owned = [B.owned_keys(k, kw["world"], kw["il"]) for k in keys]
                want = B.share_deal(owned, kw["ireq"], kw["shares"])
                assert SDF.share_deal(owned, kw["ireq"], kw["shares"]) == want
                assert (
                    SDF.deal_keys(keys, kw["world"], kw["il"], kw["ireq"], kw["shares"])
                    == B.deal("group_extent", keys, **kw)
                    == want
                )
                n += 1
    assert n > 1000


def test_the_compiled_deal_is_share_order_s(compiled):
    """The compiled deal gives share_order.share_deal's (order, bounds) on
    random live sets of 0 to 16 requests (served-like contexts, a request
    near 1M, equal and zero keys) at shares of 4x4, 2x8, 8x2, 6x3, 16x1 and
    3x5, and on the captures; empty steps and steps past the shares go to
    share_order itself (its result, its refusal)."""
    rng = random.Random(521)
    n = 0
    for ctx in _live_sets():
        for _ in range(2):
            if ctx and rng.random() < 0.3:
                ctx = [rng.choice([84000, 86000, 120000, 0]) for _ in ctx]
            owned = [SO.owned_keys(c, 4, 4) for c in ctx]
            for ireq, S in ((4, 4), (8, 2), (2, 8), (3, 6), (1, 16), (5, 3)):
                if len(owned) > ireq * S:
                    continue
                assert SDF.share_deal(owned, ireq, S) == SO.share_deal(owned, ireq, S)
                n += 1
    assert n > 5000
    assert SDF.share_deal([], 4, 4) == ([], [0] * 5)
    with pytest.raises(ValueError, match="17 live requests over 4 shares of 4"):
        SDF.share_deal([1] * 17, 4, 4)
    for live, ctx in CAPTURES.items():
        assert SDF.deal_keys(ctx, 4, 4, 4, 4) == RECORDED[(live, "group_extent")]


@pytest.mark.parametrize("own_scan", [True, False])
def test_the_adapters_keys_are_the_builders(own_scan, compiled):
    """ShareScan.deal takes each request's scanned keys as the builder's
    decode_mla.share_deal does: the cached length where the index is written
    at the cuts (own_scan), else the sequence with the step's rows; the
    engine hands it the scheduler's sequences (cached + T). Compiled (the
    fixture) and through share_order alike."""
    sc = MT.ShareScan(4, 2048, own_scan, T, 4, 4, "group_extent", 4)
    for live, ctx in CAPTURES.items():
        seqs = [c + T for c in ctx]
        keys = ctx if own_scan else seqs
        assert sc.deal(seqs) == SO.deal("group_extent", keys, **KW)
        assert sc.deal(seqs) == RECORDED[(live, "group_extent")]


def test_every_deal_holds_the_live_prefix_in_shares_of_ireq():
    """Each deal of a live set is a permutation of its requests with
    bounds from 0 to the live count, at most ireq a share; the busiest
    share's group work is no more than the live-prefix shares' (the deal's
    aim)."""
    for ctx in _live_sets():
        order, bounds = SO.deal("group_extent", ctx, **KW)
        assert sorted(order) == list(range(len(ctx)))
        assert bounds[0] == 0 and bounds[-1] == len(ctx) and len(bounds) == 5
        steps = [b - a for a, b in zip(bounds, bounds[1:])]
        assert all(0 <= s <= KW["ireq"] for s in steps)
        owned = [SO.owned_keys(c, 4, 4) for c in ctx]
        work = max(w for _n, w, _k in SO.deal_works(owned, order, bounds))
        o0, b0 = SO.deal("scan_tiles", ctx, **KW)
        base = max(w for _n, w, _k in SO.deal_works(owned, list(range(len(ctx))), b0))
        assert work <= base
