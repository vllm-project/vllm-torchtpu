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
"""The pools' zero page (mk_tables.NULL_PAGE): no page writer targets block 0,
and the warmup's zero and check of it. On the captured d127 step of
test_mk_engine (TP16 DCP4, 32 requests x 4 verify rows). CPU only."""

import os

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner import mk_alternate as MA
from vllm_torchtpu.runner import mk_tables as MT

DATA = os.path.join(os.path.dirname(__file__), "data", "mk_d127_128tok_c1s0.npz")


@pytest.fixture(scope="module")
def cap():
    return dict(np.load(DATA))


def geometry(cap, member):
    return MT.TableGeometry.for_cap(
        ctx_cap=131072,
        num_pages=int(cap["num_pages"]),
        page=int(cap["page"]),
        dcp=int(cap["dcp"]),
        interleave=int(cap["interleave"]),
        member=member,
    )


def writes(cap, bt, member):
    """(the page write's rows from fill_tables, the engine writer's rows)."""
    t = torch.from_numpy
    g = geometry(cap, member)
    seq, qsl = t(cap["seq_lens"]), t(cap["query_start_loc"])
    tb = MT.fill_tables(seq, qsl, t(bt), 128, g)
    er = MT.engine_write_rows(seq, qsl, t(bt), 128, g)
    nl = tb["nlrow"].reshape(-1)
    return sorted(int(r) for r in nl[nl >= 0]), sorted(int(r) for r in er[er >= 0])


@pytest.mark.parametrize("member", [0, 3])
def test_a_request_on_the_null_block_writes_nothing(cap, member):
    """A request whose block table names block 0 (as a dummy run's does)
    writes no row of page 0, in the page write and the engine writer alike,
    and the other requests' rows are as before."""
    page = int(cap["page"])
    bt = cap["block_tables"].reshape(cap["seq_lens"].shape[0], -1).copy()
    before, _ = writes(cap, bt.reshape(-1), member)
    bt[5] = 0
    got, eng = writes(cap, bt.reshape(-1), member)
    assert got == eng
    assert not [r for r in got if r < page]
    assert set(got) <= set(before) and len(got) < len(before)


def test_zero_block_tables_write_nothing(cap):
    """A dummy run's step (every block table entry 0) writes no row."""
    bt = np.zeros_like(cap["block_tables"])
    for member in range(int(cap["dcp"])):
        got, eng = writes(cap, bt, member)
        assert got == [] and eng == []


def test_assert_off_null_page():
    MT.assert_off_null_page([1, 7, 4095], "a fill")
    MT.assert_off_null_page(np.array([3, 9], dtype=np.int32), "a fill")
    with pytest.raises(AssertionError, match="a fill writes block 0"):
        MT.assert_off_null_page([3, 0, 5], "a fill")


def test_the_allocators_null_block_is_block_zero():
    assert MT.null_block_id() == MT.NULL_PAGE


def test_an_admitted_steps_written_blocks_are_held_off_the_null_block():
    """The admitted step's host assert reads each request's block table
    entries for its written positions (from the scheduler's computed count,
    else the batch's, over DCP-wide pages, mod the pool's pages) and refuses
    one on block 0 by request; entries past the written ones are not read."""
    from types import SimpleNamespace

    from vllm_torchtpu.runner import mk_engine

    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.geometry = MT.TableGeometry.for_cap(
        ctx_cap=8192, num_pages=4096, page=256, dcp=4, interleave=4, member=0
    )
    bt = torch.full((2, 8), 9, dtype=torch.int32)
    ib = SimpleNamespace(
        req_id_to_index={"a": 0, "b": 1},
        num_computed_tokens_cpu=np.array([0, 2048]),
        block_table=[SimpleNamespace(get_cpu_tensor=lambda: bt)],
    )
    runner = SimpleNamespace(input_batch=ib)
    # a: positions 1022..1025 (pages 0 and 1 of 1,024 tokens); b: 2048..2051
    so = SimpleNamespace(
        num_scheduled_tokens={"a": 4, "b": 4},
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["a"], num_computed_tokens=[1022]
        ),
    )
    eng._writes_off_null_page(runner, so)
    bt[0, 2] = 0
    bt[1, 1] = 0
    eng._writes_off_null_page(runner, so)
    bt[0, 1] = 0
    with pytest.raises(AssertionError, match=r"\(request a\) writes block 0"):
        eng._writes_off_null_page(runner, so)
    bt[0, 1] = 9
    bt[1, 2] = 4096
    with pytest.raises(AssertionError, match=r"\(request b\) writes block 0"):
        eng._writes_off_null_page(runner, so)


def pools(n_layers=3, pages=4):
    """Non-zero pools in the engine's stored forms; the layers past 0 select,
    so they carry an index pool too."""
    out = []
    for li in range(n_layers):
        nope = torch.randint(1, 2**31, (pages, 256, 128), dtype=torch.int64).to(
            torch.uint32
        )
        rope = torch.full((pages, 32, 128), 0x11, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        p = {"nope": nope, "rope": rope}
        if li:
            p["index"] = torch.full((pages, 2, 4, 256), 0x22, dtype=torch.uint8)
        out.append(MA.LayerPools(li, p))
    return out


def test_zero_null_page_and_its_check():
    """The warmup's last act zeroes block 0 of every pool (nope, rope, index)
    and nothing else, and the check refuses by name until it reads zero."""
    lp = pools()
    keep = [{k: v[1:].clone() for k, v in p.pools.items()} for p in lp]
    why = MT.null_page_refusal(lp)
    assert why is not None and "layer 0's nope pool" in why
    assert MT.zero_null_page(lp) == 8
    assert MT.null_page_refusal(lp) is None
    for p, k in zip(lp, keep):
        for what, t in p.pools.items():
            assert not torch.count_nonzero(t[0].view(torch.uint8))
            assert torch.equal(t[1:].view(torch.uint8), k[what].view(torch.uint8))
    lp[2].pools["rope"][0, 3, 7] = 1.0
    why = MT.null_page_refusal(lp)
    assert why is not None and "layer 2's rope pool" in why
    MT.zero_null_page(lp)
    lp[1].pools["index"][0, 1, 2, 3] = 5
    why = MT.null_page_refusal(lp)
    assert why is not None and "layer 1's index pool holds 1 non-zero" in why


def test_stage2_reads_the_page_the_warmup_zeroes():
    """Row quarantine stage 2's page 0 check (MkEngine.page0_nonzero) reads
    the pools the warmup's zero and check covers: both refuse the dirty pools,
    both read zero after zero_null_page, and both name one index word."""
    from vllm_torchtpu.runner import mk_engine

    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.layer_pools = pools()
    assert len(eng.page0_nonzero()) == len(MT.null_page_words(eng.layer_pools)) == 8
    MT.zero_null_page(eng.layer_pools)
    assert eng.page0_nonzero() == {}
    assert MT.null_page_refusal(eng.layer_pools) is None
    eng.layer_pools[2].pools["index"][0, 0, 1, 9] = 7
    assert eng.page0_nonzero() == {"2.index": 1}
    why = MT.null_page_refusal(eng.layer_pools)
    assert why is not None and "layer 2's index pool" in why
