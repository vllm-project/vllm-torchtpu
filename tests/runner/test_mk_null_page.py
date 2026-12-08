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


def _warm_engine(monkeypatch):
    """An engine whose warmup binds and builds nothing and whose dummy run
    writes one byte into block 0 of every pool, as a dummy run over zero
    block tables does; the rows of each dummy run."""
    from vllm_torchtpu.runner import mk_engine

    monkeypatch.setattr(mk_engine, "_all_ranks", lambda ok: ok)
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.rows, eng.steps, eng.warm, eng.caches, eng.scratch = [64], {}, {}, [], []
    eng.unbound, eng.rank = None, 0
    eng.check_acc = torch.zeros(1)
    eng.counts, eng.by_reqs, eng.decisions = {}, {}, 0
    eng.layer_pools = pools()
    eng._bind = lambda runner: None
    eng._build = lambda runner, rows: None
    eng._log_identity = lambda runner: None
    eng._unique_ops = lambda: []
    runs = []

    def dummy(runner, rows):
        runs.append(rows)
        eng._forwards += 1
        for lp in eng.layer_pools:
            for t in lp.pools.values():
                t[0].view(torch.uint8).view(-1)[5] = 3

    eng._dummy = dummy
    return eng, runs


def test_warmup_lays_the_zero_page_after_its_dummy_runs(monkeypatch):
    """Warmup zeroes block 0 of every pool after both rounds of dummy runs,
    reads it zero, counts the pools in its stats and holds the forward count
    for the first served step."""
    eng, runs = _warm_engine(monkeypatch)
    assert MT.null_page_refusal(eng.layer_pools) is not None
    eng.warmup(None)
    assert runs == [64, 64] and eng.unbound is None
    assert MT.null_page_refusal(eng.layer_pools) is None
    assert eng.warm["null_page_pools"] == 8
    assert eng._zeroed_at == eng._forwards == 2


def test_the_first_served_step_refuses_a_forward_after_the_zero_page(monkeypatch):
    """A forward between warmup's zero page and the first served step (a
    dummy run that writes block 0) leaves the adapter refused, saying how
    many ran; with none the first step leaves it bound."""
    from types import SimpleNamespace

    so = SimpleNamespace(num_scheduled_tokens={})
    for extra in (0, 1):
        eng, _ = _warm_engine(monkeypatch)
        eng.warmup(None)
        eng.enabled, eng.log_every = False, 0
        eng._forwards += extra
        eng.begin_step(None, so, 1)
        assert eng._zeroed_at is None
        if extra:
            assert eng.unbound is not None
            assert eng.unbound.startswith("1 forwards ran after warmup laid block 0")
        else:
            assert eng.unbound is None


def test_warmup_refuses_a_zero_page_that_reads_back_non_zero(monkeypatch):
    """A pool whose block 0 does not read back zero leaves the adapter
    unbound, naming the pool."""
    eng, _ = _warm_engine(monkeypatch)
    monkeypatch.setattr(MT, "zero_null_page", lambda layer_pools: 0)
    eng.warmup(None)
    assert eng.unbound is not None and "layer 0's nope pool" in eng.unbound
    assert eng._zeroed_at is None


class _PoolWrites(torch.utils._python_dispatch.TorchDispatchMode):
    """Records every aten write into the storage of `pools`, as whole (the
    destination spans its storage from offset 0) or partial (a view of
    part of it), and the largest output of an op that is not a view."""

    def __init__(self, pools):
        super().__init__()
        self.sizes = {
            t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in pools
        }
        self.whole, self.partial, self.largest = [], [], 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        for i, a in enumerate(func._schema.arguments):
            if a.alias_info is None or not a.alias_info.is_write:
                continue
            t = args[i] if i < len(args) else kwargs.get(a.name)
            if not isinstance(t, torch.Tensor):
                continue
            key = t.untyped_storage().data_ptr()
            if key in self.sizes:
                whole = (
                    t.storage_offset() == 0
                    and t.numel() * t.element_size() == self.sizes[key]
                )
                (self.whole if whole else self.partial).append(key)
        out = func(*args, **kwargs)
        if isinstance(out, torch.Tensor) and not func.is_view:
            self.largest = max(self.largest, out.numel() * out.element_size())
        return out


def _big_pools(pages):
    """One layer's pools in the d84 decode's stored forms (uint32 nope and
    rope, uint8 lane-major index) at `pages` pages, page 0 holding the one
    token a stock dummy run writes there and every other page non-zero."""
    nope = torch.full((pages, 256, 128), 7, dtype=torch.uint32)
    rope = torch.full((pages, 32, 128), 9, dtype=torch.uint32)
    index = torch.full((pages, 33, 4, 256), 3, dtype=torch.uint8)
    for t in (nope, rope, index):
        t[0] = 0
    nope[0, 0] = 1
    rope[0, 0, :16] = 1
    index[0, :, :, 0] = 1
    return [MA.LayerPools(0, {"index": index, "nope": nope, "rope": rope})]


def test_null_page_read_takes_one_page_a_pool_and_one_host_read(monkeypatch):
    """The check counts each pool's block 0 over that page alone (no op
    output larger than a page of the widest form, at any pool size) and
    reads every count with one host copy; it names the stock dummy run's
    one token on each pool."""
    lp = _big_pools(1024)
    page_bytes = max(t[0].numel() * t.element_size() for t in lp[0].pools.values())
    reads = []
    cpu = torch.Tensor.cpu

    def counted(self, *a, **k):
        reads.append(tuple(self.shape))
        return cpu(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "cpu", counted)
    rec = _PoolWrites([t for p in lp for t in p.pools.values()])
    with rec:
        got = MT.null_page_words(lp)
    assert got == [(0, "index", 33 * 4), (0, "nope", 128), (0, "rope", 16)]
    assert len(reads) == 1 and reads[0] == (3,)
    assert rec.largest <= page_bytes and not rec.whole and not rec.partial


def test_zero_null_page_writes_each_pool_whole_and_keeps_its_buffer():
    """zero_null_page writes every pool exactly once and whole (from its
    kernel's result, the donated pool on the device), never through a page
    view, which torch_tpu would write back as a new buffer of the whole pool
    off the one Raiden registered; each pool keeps its storage, block 0
    reads zero and every other page is unchanged. Its control, the
    page-view write, is a partial write of every pool."""
    lp = _big_pools(64) + pools()
    flat = [t for p in lp for t in p.pools.values()]
    ptrs = [t.untyped_storage().data_ptr() for t in flat]
    keep = [t[1:].clone() for t in flat]
    assert MT.null_page_refusal(lp) is not None
    rec = _PoolWrites(flat)
    with rec:
        assert MT.zero_null_page(lp) == len(flat)
    assert not rec.partial
    assert sorted(rec.whole) == sorted(ptrs)
    assert [t.untyped_storage().data_ptr() for t in flat] == ptrs
    assert MT.null_page_refusal(lp) is None
    for t, k in zip(flat, keep):
        assert torch.equal(t[1:].view(torch.uint8), k.view(torch.uint8))

    ctl = _big_pools(64)
    flat = [t for p in ctl for t in p.pools.values()]
    rec = _PoolWrites(flat)
    with rec:
        for t in flat:
            t[MT.NULL_PAGE].copy_(torch.zeros(t.shape[1:], dtype=t.dtype))
    assert len(rec.partial) == len(flat) and not rec.whole


@pytest.mark.parametrize(
    "page,dtype",
    [((256, 128), "uint32"), ((32, 128), "uint32"), ((33, 4, 256), "uint8")],
)
def test_the_device_kernel_writes_the_page_in_place(page, dtype):
    """The kernel the device op runs, lowered for the TPU at each d84 pool
    form: the pool is donated to the result (tf.aliasing_output), and its
    one Mosaic call takes the pool as the operand its output aliases, so
    the step allocates no pool."""
    import re

    import jax
    import jax.numpy as jnp

    dt = getattr(jnp, dtype)
    p = jax.ShapeDtypeStruct((2904, *page), dt)
    z = jax.ShapeDtypeStruct((1, *page), dt)
    exp = jax.export.export(
        jax.jit(MT.null_page_jax, donate_argnums=(0,)), platforms=["tpu"]
    )(p, z)
    txt = exp.mlir_module()
    main = next(line for line in txt.splitlines() if "func.func public @main" in line)
    ty = "x".join(map(str, (2904, *page))) + ("xui32" if dtype == "uint32" else "xui8")
    assert f"%arg0: tensor<{ty}> {{tf.aliasing_output = 0" in main
    calls = re.findall(r"stablehlo\.custom_call @(\w+)\(([^)]*)\)", txt)
    assert [c[0] for c in calls] == ["tpu_custom_call"]
    assert calls[0][1].split(", ") == ["%arg1", "%arg0"]
    assert re.findall(r"output_operand_alias<[^>]*operand_index = (\d+)", txt) == ["1"]


def test_the_device_program_writes_pools_only_whole():
    """The device program's graph (its body over the device ops, traced on
    fake pools): each pool feeds its null-page op and is the destination of
    one whole copy_ of that op's result; nothing slices a pool."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    forms = [MT.PageForm((256, 128), "uint32"), MT.PageForm((33, 4, 256), "uint8")]
    ops = [MT._null_page_op(f, False) for f in forms]
    run = MT.null_page_run(ops, (0, 1, 0))
    with FakeTensorMode():
        pools = [
            torch.empty((64, 256, 128), dtype=torch.uint32),
            torch.empty((64, 33, 4, 256), dtype=torch.uint8),
            torch.empty((64, 256, 128), dtype=torch.uint32),
        ]
        zeros = [torch.empty((1, 256, 128), dtype=torch.uint32)]
        zeros.append(torch.empty((1, 33, 4, 256), dtype=torch.uint8))
        g = make_fx(run, tracing_mode="fake")(pools, zeros)
    places = [n for n in g.graph.nodes if n.op == "placeholder"]
    for pool in places[:3]:
        users = sorted(str(u.target) for u in pool.users)
        assert len(users) == 2 and users[0] == "aten.copy_.default", users
        assert users[1].startswith("pallas.mk_null_page_"), users
        dst = next(u for u in pool.users if str(u.target) == "aten.copy_.default")
        assert str(dst.args[1].target).startswith("pallas.mk_null_page_")


@pytest.mark.parametrize("rows", [32, 64])
def test_the_warm_up_dummy_writes_no_page_zero_on_any_member(rows):
    """The megakernel warm-up step's page writes (its tables from WarmStep's
    metadata, mk_alternate.warm_metadata) name no row of block 0 on any
    DCP member, in the step's tables and the engine writer alike; the stock
    dummy run's metadata (zero block tables, one token at position 0 a
    request) writes nothing through them either. Block 0's one token after
    the warm-up is the stock dummy runs' (position 0, DCP member 0), which
    the check names and zero_null_page clears."""
    S, W, pages = 48, 64, 2904
    seq, qsl, bt = MA.warm_metadata(
        torch.zeros(S, dtype=torch.int32),
        torch.zeros(S + 1, dtype=torch.int32),
        torch.zeros(S * W, dtype=torch.int32),
        rows,
        pages,
    )
    stock_seq = torch.ones(S, dtype=torch.int32)
    stock_qsl = torch.arange(S + 1, dtype=torch.int32).clamp(max=rows // 4 * 4)
    stock_bt = torch.zeros(S * W, dtype=torch.int32)
    for member in range(4):
        g = MT.TableGeometry.for_cap(
            ctx_cap=1048576,
            num_pages=pages,
            page=256,
            dcp=4,
            interleave=4,
            member=member,
        )
        tb = MT.fill_tables(seq, qsl, bt, rows, g)
        er = MT.engine_write_rows(seq, qsl, bt, rows, g)
        nl = tb["nlrow"].reshape(-1)
        got = sorted(int(r) for r in nl[nl >= 0])
        assert got == sorted(int(r) for r in er[er >= 0])
        assert all(r >= 256 for r in got)
        assert bool((got != []) == (member == 0))
        tb = MT.fill_tables(stock_seq, stock_qsl, stock_bt, rows, g)
        er = MT.engine_write_rows(stock_seq, stock_qsl, stock_bt, rows, g)
        assert not bool((tb["nlrow"] >= 0).any()) and not bool((er >= 0).any())
    lp = _big_pools(8)
    why = MT.null_page_refusal(lp)
    assert why is not None and "layer 0's index pool holds 132 non-zero" in why
    MT.zero_null_page(lp)
    assert MT.null_page_refusal(lp) is None


def test_the_device_program_builds():
    """The device program (the donating ops and the compiled wrapper around
    their body) builds on the host without running."""
    forms = (MT.PageForm((256, 128), "uint32"), MT.PageForm((33, 4, 256), "uint8"))
    assert callable(MT.null_page_program(forms))
