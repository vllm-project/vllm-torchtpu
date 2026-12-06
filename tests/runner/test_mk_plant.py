# SPDX-License-Identifier: Apache-2.0
"""The served plant of the row quarantine's rehearsals (TPU_MK_PLANT).

At one served step counted from the bind, one request by batch index gets its
entry rows non-finite (its tokens taken as a token no other row holds, whose
embedding row carries the value for that forward only) or NaN bytes in one of
its blocks' pages in the named pools. CPU only, with fakes for the runner,
the backbone and its pools.
"""

import math
import types

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner import mk_capture
from vllm_torchtpu.runner import mk_plant as MP
from vllm_torchtpu.runner import mk_tables as MT

PAGE, PAGES, DCP, HIDDEN, VOCAB = 16, 12, 4, 8, 64
PER = PAGE * DCP  # tokens a block table entry holds


# ---------------------------------------------------------------- the grammar


def test_the_env_reads_both_forms_and_their_defaults():
    assert MP.parse("") is None and MP.parse("  ") is None
    e = MP.parse("step=7,req=3,form=entry")
    assert e == MP.PlantSpec(step=7, req=3, form="entry")
    assert e.value == "nan"
    e = MP.parse("form=entry, req=0, step=0, value=-inf")
    assert (e.step, e.req, e.value) == (0, 0, "-inf")
    p = MP.parse("step=12,req=5,form=pool")
    assert p.pools == ("latent", "index") and p.block == "full"
    assert p.layers is None and p.members is None
    p = MP.parse("step=1,req=2,form=pool,pools=index,block=-1,layers=3-40,members=0+5")
    assert p.pools == ("index",) and p.block == -1
    assert p.layers == (3, 40) and p.members == (0, 5)
    assert MP.parse("step=1,req=2,form=pool,layers=9,block=4").layers == (9, 9)
    for v in ("nan", "+inf", "-inf", "big"):
        assert MP.parse(f"step=1,req=1,form=entry,value={v}").value == v


@pytest.mark.parametrize(
    "text, key",
    [
        ("req=1,form=entry", "step"),
        ("step=1,form=entry", "req"),
        ("step=1,req=1", "form"),
        ("step=-1,req=1,form=entry", "step"),
        ("step=1,req=x,form=entry", "req"),
        ("step=1,req=1,form=resid", "form"),
        ("step=1,req=1,form=entry,value=inf", "value"),
        ("step=1,req=1,form=entry,value=1e30", "value"),
        ("step=1,req=1,form=entry,pools=latent", "pools"),
        ("step=1,req=1,form=pool,value=nan", "value"),
        ("step=1,req=1,form=pool,pools=latent+rope", "pools"),
        ("step=1,req=1,form=pool,pools=index+index", "pools"),
        ("step=1,req=1,form=pool,block=last", "block"),
        ("step=1,req=1,form=pool,layers=9-3", "layers"),
        ("step=1,req=1,form=pool,layers=a-3", "layers"),
        ("step=1,req=1,form=pool,members=0+0", "members"),
        ("step=1,req=1,form=pool,members=-1", "members"),
        ("step=1,req=1,form=pool,colour=red", "colour"),
        ("step=1,step=2,req=1,form=pool", "step"),
        ("step=1,req=1,form=pool,block", "block"),
    ],
)
def test_a_bad_value_is_refused_by_its_key(text, key):
    with pytest.raises(ValueError, match=key):
        MP.parse(text)


def test_unset_creates_nothing_and_the_gate_reads_the_switch(monkeypatch):
    monkeypatch.delenv("TPU_MK_PLANT", raising=False)
    assert MP.maybe_create() is None and not MP.plant_env_set()
    monkeypatch.setenv("TPU_MK_PLANT", "step=3,req=1,form=pool")
    assert MP.plant_env_set()
    plant = MP.maybe_create()
    assert plant is not None and plant.spec.step == 3 and not plant.bound
    monkeypatch.setenv("TPU_MK_PLANT", "step=3,req=1,form=pool,block=x")
    with pytest.raises(ValueError, match="block"):
        MP.maybe_create()


# ---------------------------------------------------------------- the fakes


class Attn(torch.nn.Module):
    def __init__(self, kv, name):
        super().__init__()
        self.kv_cache = kv
        self.layer_name = name


class Layer(torch.nn.Module):
    """A decoder layer with an MLA module (nope, rope) and an indexer."""

    def __init__(self, li, gen):
        super().__init__()

        def u32(*shape):
            return torch.randint(0, 1 << 30, shape, generator=gen).to(torch.uint32)

        self.self_attn = Attn([u32(PAGES, PAGE, 8), u32(PAGES, PAGE // 8, 8)], f"l{li}")
        idx = torch.randint(0, 255, (PAGES, 3, 4, PAGE), generator=gen)
        self.self_attn.indexer = Attn([idx.to(torch.uint8)], f"l{li}.indexer")


class Embed(torch.nn.Module):
    """A vocabulary shard [lo, hi) of a VocabParallelEmbedding."""

    def __init__(self, lo, hi, gen):
        super().__init__()
        self.org_vocab_size = VOCAB
        self.shard_indices = types.SimpleNamespace(
            org_vocab_start_index=lo, org_vocab_end_index=hi
        )
        w = torch.randn((hi - lo, HIDDEN), generator=gen).to(torch.bfloat16)
        self.weight = torch.nn.Parameter(w, requires_grad=False)

    def forward(self, ids):
        """The shard's rows of `ids`, zero for an id outside it (the
        all-reduce's term from this rank)."""
        lo = self.shard_indices.org_vocab_start_index
        hi = self.shard_indices.org_vocab_end_index
        inside = (ids >= lo) & (ids < hi)
        rows = self.weight[torch.where(inside, ids - lo, 0)]
        return torch.where(inside[:, None], rows, torch.zeros_like(rows))


class Backbone(torch.nn.Module):
    def __init__(self, layers=4, start=0, shard=(0, VOCAB), tied=False, seed=0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.layers = torch.nn.ModuleList(Layer(i, gen) for i in range(layers))
        self.start_layer, self.end_layer = start, layers
        self.embed_tokens = Embed(*shard, gen)
        self.config = types.SimpleNamespace(tie_word_embeddings=tied)


def fake_runner(bb, computed, blocks, tokens):
    """A runner over `bb` whose batch holds requests with `computed` tokens,
    `blocks` block ids each, and `tokens` scheduled tokens each."""
    n = len(computed)
    width = max(len(b) for b in blocks)
    table = np.zeros((n + 2, width), np.int32)
    for i, b in enumerate(blocks):
        table[i, : len(b)] = b
    bt = types.SimpleNamespace(
        block_size=PAGE,
        dcp_world_size=DCP,
        pcp_world_size=1,
        num_blocks_per_row=np.array([len(b) for b in blocks] + [0, 0], np.int32),
        get_numpy_array=lambda: table,
    )
    ids = [f"req-{i}" for i in range(n)]
    ib = types.SimpleNamespace(
        num_reqs=n,
        req_ids=ids,
        num_computed_tokens_cpu=np.array(computed, np.int64),
        block_table=[bt],
    )
    qsl = np.concatenate([[0], np.cumsum(tokens)]).astype(np.int32)
    return types.SimpleNamespace(
        model=types.SimpleNamespace(model=bb),
        input_batch=ib,
        query_start_loc_np=qsl,
        _profiler_rank=0,
    )


def sched(runner, skip=()):
    ib = runner.input_batch
    qsl = runner.query_start_loc_np
    return types.SimpleNamespace(
        num_scheduled_tokens={
            r: int(qsl[i + 1] - qsl[i])
            for i, r in enumerate(ib.req_ids)
            if r not in skip
        }
    )


def pool_bytes(t):
    """uint8 [pages, bytes a page] of pool `t`."""
    from vllm_torchtpu.runner import mk_alternate as MA

    return MA.storage(t).numpy().view(np.uint8).reshape(t.shape[0], -1).copy()


def pools_now(bb):
    return [
        {name: pool_bytes(t) for name, t in lp.pools.items()}
        for lp in MP.layer_pools(bb)
    ]


def unchanged(before, after):
    return all(np.array_equal(b[n], a[n]) for b, a in zip(before, after) for n in a)


def bound(text, runner, monkeypatch, member=0):
    monkeypatch.setattr(mk_capture, "_dcp", lambda: (member, DCP))
    plant = MP.ServedPlant(MP.parse(text))
    plant.bind(runner)
    return plant


# Request 0: 150 tokens (2 full blocks of 64, on blocks 3, 7, 9); request 1:
# 70 tokens on blocks 2, 5; request 2: 20 tokens on block 11.
COMPUTED = [150, 70, 20]
BLOCKS = [[3, 7, 9], [2, 5], [11]]
TOKENS = [4, 4, 4]


# ---------------------------------------------------------------- pool form


def test_the_pool_plant_writes_its_pages_at_its_step_only(monkeypatch):
    """Steps 0 and 1 change nothing; step 2 sets every byte of request 0's
    last full block (its second, block 7) to 0xFF in every pool of every
    layer, and nothing else; step 3 changes nothing."""
    bb = Backbone()
    runner = fake_runner(bb, COMPUTED, BLOCKS, TOKENS)
    plant = bound("step=2,req=0,form=pool", runner, monkeypatch)
    for step in range(4):
        before = pools_now(bb)
        plant.begin_step(runner, sched(runner), 1)
        after = pools_now(bb)
        for b, a in zip(before, after):
            assert set(a) == {"nope", "rope", "index"}
            for name in a:
                x, y = b[name], a[name]
                if step != 2:
                    assert np.array_equal(x, y), (step, name)
                    continue
                assert (y[7] == 0xFF).all(), name
                keep = [p for p in range(PAGES) if p != 7]
                assert np.array_equal(x[keep], y[keep]), name
    assert plant.fired["block"] == 1 and plant.fired["block_id"] == 7
    assert plant.fired["pools_written"] == 4 * 3
    assert not plant.entry_due()


def test_0xff_is_nan_in_every_float_form_of_the_pools():
    b = torch.full((4,), 0xFF, dtype=torch.uint8)
    assert torch.isnan(b.view(torch.float8_e4m3fn).float()).all()
    assert torch.isnan(b.view(torch.float8_e5m2).float()).all()
    assert torch.isnan(b.view(torch.bfloat16).float()).all()
    assert torch.isnan(b.view(torch.float32)).all()
    # (the index keys' UE8M0 scale: 0xFF is its NaN code)
    assert torch.isnan(b.view(torch.float8_e8m0fnu).float()).all()


@pytest.mark.parametrize(
    "extra, req, block_id, layers, kinds",
    [
        (",block=-1", 0, 9, range(4), ("nope", "rope", "index")),
        (",block=0", 1, 2, range(4), ("nope", "rope", "index")),
        (",pools=index", 0, 7, range(4), ("index",)),
        (",pools=latent,layers=1-2", 0, 7, (1, 2), ("nope", "rope")),
    ],
)
def test_the_pool_plant_takes_the_named_block_pools_and_layers(
    monkeypatch, extra, req, block_id, layers, kinds
):
    bb = Backbone()
    runner = fake_runner(bb, COMPUTED, BLOCKS, TOKENS)
    plant = bound(f"step=0,req={req},form=pool{extra}", runner, monkeypatch)
    before = pools_now(bb)
    plant.begin_step(runner, sched(runner), 1)
    after = pools_now(bb)
    for li, (b, a) in enumerate(zip(before, after)):
        for name in a:
            x, y = b[name], a[name]
            if li in layers and name in kinds:
                assert (y[block_id] == 0xFF).all(), (li, name)
                x[block_id] = 0xFF
            assert np.array_equal(x, y), (li, name)
    assert plant.fired["block_id"] == block_id


def test_the_pool_plant_writes_only_on_the_named_members(monkeypatch):
    text = "step=0,req=0,form=pool,members=1+3"
    for member, written in ((0, False), (1, True), (3, True)):
        bb = Backbone()
        runner = fake_runner(bb, COMPUTED, BLOCKS, TOKENS)
        plant = bound(text, runner, monkeypatch, member=member)
        before = pools_now(bb)
        plant.begin_step(runner, sched(runner), 1)
        assert unchanged(before, pools_now(bb)) != written, member
        assert plant.fired["pools_written"] == (12 if written else 0)


@pytest.mark.parametrize(
    "text, why",
    [
        ("step=0,req=2,form=pool", "fill 0"),  # 20 tokens: no full block
        ("step=0,req=0,form=pool,block=3", "touch 3"),
        ("step=0,req=0,form=pool,block=-4", "touch 3"),
        ("step=0,req=5,form=pool", "past"),
        ("step=0,req=1,form=pool", "not scheduled"),
    ],
)
def test_a_plant_it_cannot_place_is_skipped_and_logged(monkeypatch, text, why):
    bb = Backbone()
    runner = fake_runner(bb, COMPUTED, BLOCKS, TOKENS)
    plant = bound(text, runner, monkeypatch)
    before = pools_now(bb)
    plant.begin_step(runner, sched(runner, skip=("req-1",)), 1)
    assert why in plant.fired["skipped"]
    assert unchanged(before, pools_now(bb))


def test_a_block_another_request_holds_is_not_planted(monkeypatch):
    bb = Backbone()
    runner = fake_runner(bb, COMPUTED, [[3, 7, 9], [3, 7], [11]], TOKENS)
    plant = bound("step=0,req=0,form=pool", runner, monkeypatch)
    before = pools_now(bb)
    plant.begin_step(runner, sched(runner), 1)
    assert "shared with ['req-1']" in plant.fired["skipped"]
    assert unchanged(before, pools_now(bb))


def test_the_bind_refuses_layers_outside_the_backbone(monkeypatch):
    bb = Backbone(layers=4, start=1)
    runner = fake_runner(bb, COMPUTED, BLOCKS, TOKENS)
    with pytest.raises(ValueError, match="layers"):
        bound("step=0,req=0,form=pool,layers=0-2", runner, monkeypatch)
    plant = bound("step=0,req=0,form=pool,layers=1-3", runner, monkeypatch)
    assert [lp.layer for lp in plant.layers] == [1, 2, 3]


def test_a_plant_counts_from_its_bind(monkeypatch):
    bb = Backbone()
    runner = fake_runner(bb, COMPUTED, BLOCKS, TOKENS)
    plant = MP.ServedPlant(MP.parse("step=0,req=0,form=pool"))
    before = pools_now(bb)
    plant.begin_step(runner, sched(runner), 1)
    assert plant.fired is None and plant.steps == 0
    monkeypatch.setattr(mk_capture, "_dcp", lambda: (0, DCP))
    plant.bind(runner)
    assert unchanged(before, pools_now(bb))
    plant.begin_step(runner, sched(runner), 1)
    assert plant.fired["block_id"] == 7


# ---------------------------------------------------------------- entry form


def entry_step(plant, runner, ids):
    """One step's forward as the runner's forward_model runs it: the rows the
    step lays (the embedding of its ids) and the ids it took."""
    emb = plant.embed
    if not plant.entry_due():
        return emb(ids), ids
    got, put_back = plant.entry(runner, ids)
    try:
        return emb(got), got
    finally:
        put_back()


@pytest.mark.parametrize("value", ["nan", "+inf", "-inf", "big"])
def test_the_entry_plant_lays_its_requests_rows_non_finite_at_its_step_only(
    monkeypatch, value
):
    """At step 1, request 1's four rows are laid as the value, so the entry
    test zeroes them and names request 1 only; the other rows are laid as
    without the plant, the embedding table is back after the forward, and
    steps 0 and 2 lay every row as embedded."""
    bb = Backbone()
    runner = fake_runner(bb, COMPUTED, BLOCKS, TOKENS)
    plant = bound(f"step=1,req=1,form=entry,value={value}", runner, monkeypatch)
    table = bb.embed_tokens.weight.clone()
    # (request 0 holds the vocabulary's last id, so the plant takes the one
    # below it)
    ids = torch.tensor([VOCAB - 1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
    clean = bb.embed_tokens(ids)
    row_req = torch.tensor([0] * 4 + [1] * 4 + [2] * 4, dtype=torch.int32)
    for step in range(3):
        plant.begin_step(runner, sched(runner), 1)
        rows, took = entry_step(plant, runner, ids)
        assert torch.equal(bb.embed_tokens.weight, table)
        if step != 1:
            assert torch.equal(rows, clean) and took is ids
            continue
        assert took[4:8].tolist() == [VOCAB - 2] * 4
        assert torch.equal(took[:4], ids[:4]) and torch.equal(took[8:], ids[8:])
        want = MP.VALUES[value]
        if math.isnan(want):
            assert torch.isnan(rows[4:8]).all()
        else:
            assert (rows[4:8].float() == want).all()
        assert torch.equal(rows[:4], clean[:4]) and torch.equal(rows[8:], clean[8:])
        h, mask = MT.entry_quarantine(rows.float(), row_req)
        assert mask.tolist() == [0] * 4 + [1] * 4 + [0] * 4
        assert torch.equal(h[:4], clean[:4].float())
        assert plant.fired["token"] == VOCAB - 2 and plant.fired["row_owner"]
        assert plant.fired["token_rows"] == [4, 8]


def test_a_rank_without_the_tokens_row_writes_nothing(monkeypatch):
    """The token falls in another rank's vocabulary shard: this rank's table
    is untouched and its rows of the token are zero (the all-reduce takes the
    owner's value)."""
    bb = Backbone(shard=(0, VOCAB // 2))
    runner = fake_runner(bb, COMPUTED, BLOCKS, TOKENS)
    plant = bound("step=0,req=0,form=entry", runner, monkeypatch)
    table = bb.embed_tokens.weight.clone()
    plant.begin_step(runner, sched(runner), 1)
    ids = torch.arange(12)
    rows, took = entry_step(plant, runner, ids)
    assert took[:4].tolist() == [VOCAB - 1] * 4
    assert int(rows[:4].float().abs().sum()) == 0
    assert torch.equal(bb.embed_tokens.weight, table)
    assert plant.fired["row_owner"] is False


def test_the_entry_plant_skips_a_chunked_step_and_refuses_a_tied_embedding(
    monkeypatch,
):
    bb = Backbone()
    runner = fake_runner(bb, COMPUTED, BLOCKS, TOKENS)
    plant = bound("step=0,req=0,form=entry", runner, monkeypatch)
    plant.begin_step(runner, sched(runner), 2)
    assert not plant.entry_due() and "2 forward chunks" in plant.fired["skipped"]
    tied = fake_runner(Backbone(tied=True), COMPUTED, BLOCKS, TOKENS)
    with pytest.raises(ValueError, match="tied"):
        bound("step=0,req=0,form=entry", tied, monkeypatch)


def test_free_token_is_the_largest_id_no_row_holds():
    assert MP.free_token(torch.tensor([3, 63, 62, 70, -1]), 64) == 61
    assert MP.free_token(torch.tensor([], dtype=torch.long), 64) == 63
    with pytest.raises(RuntimeError):
        MP.free_token(torch.arange(4), 4)


# ---------------------------------------------------------------- the runner


def test_the_runners_forward_takes_the_plant_only_when_it_is_due(monkeypatch):
    """forward_model hands the model the step's own ids when no plant is set
    or none is due, and at the entry plant's step the planted ids, with the
    embedding row set during the forward and put back after it."""
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    bb = Backbone()
    runner = fake_runner(bb, COMPUTED, BLOCKS, TOKENS)
    seen = []

    def model(input_ids, positions, inputs_embeds):
        seen.append((input_ids, bb.embed_tokens(input_ids)))
        return input_ids.float()

    runner.model = types.SimpleNamespace(model=bb)
    fake = types.SimpleNamespace(_mk_engine=None, _mk_plant=None, model=model)
    fake._forward_model = types.MethodType(TPUModelRunner._forward_model, fake)
    ids = torch.arange(12)
    out, aux = TPUModelRunner.forward_model(fake, ids, torch.arange(12))
    assert seen[-1][0] is ids and aux is None

    fake._mk_plant = bound("step=1,req=2,form=entry", runner, monkeypatch)
    fake.query_start_loc_np = runner.query_start_loc_np
    fake.input_batch = runner.input_batch
    table = bb.embed_tokens.weight.clone()
    for step in range(3):
        fake._mk_plant.begin_step(runner, sched(runner), 1)
        TPUModelRunner.forward_model(fake, ids, torch.arange(12))
        took, rows = seen[-1]
        assert torch.equal(bb.embed_tokens.weight, table)
        if step != 1:
            assert took is ids
            continue
        assert took[8:].tolist() == [VOCAB - 1] * 4
        assert torch.isnan(rows[8:]).all() and not torch.isnan(rows[:8]).any()


# ---------------------------------------------------------------- several plants


def test_several_plants_join_by_semicolon_each_at_its_own_step():
    one = MP.parse_all("step=4,req=1,form=pool")
    assert one == [MP.parse("step=4,req=1,form=pool")]
    two = MP.parse_all(
        "step=6,req=2,form=entry,value=big; step=5,req=1,form=pool,block=-1"
    )
    assert [(sp.step, sp.req, sp.form) for sp in two] == [
        (5, 1, "pool"),
        (6, 2, "entry"),
    ]
    assert MP.parse_all("") == [] and MP.parse_all("  ") == []
    with pytest.raises(ValueError, match="one step"):
        MP.parse_all("step=5,req=1,form=pool;step=5,req=2,form=pool")
    with pytest.raises(ValueError, match="empty plant"):
        MP.parse_all("step=5,req=1,form=pool;")
    with pytest.raises(ValueError, match="colour"):
        MP.parse_all("step=5,req=1,form=pool;step=6,req=1,form=pool,colour=red")


def test_maybe_create_makes_a_set_for_several(monkeypatch):
    monkeypatch.setenv("TPU_MK_PLANT", "step=3,req=1,form=pool")
    assert isinstance(MP.maybe_create(), MP.ServedPlant)
    monkeypatch.setenv("TPU_MK_PLANT", "step=3,req=1,form=pool;step=4,req=0,form=pool")
    ps = MP.maybe_create()
    assert isinstance(ps, MP.PlantSet) and [p.spec.step for p in ps.plants] == [3, 4]
    assert MP.plant_env_set()


def test_two_plants_fire_at_steps_n_and_n_plus_1(monkeypatch):
    """Request 0's last full block at step 1, request 1's first block at step
    2; nothing at steps 0 and 3."""
    bb = Backbone()
    runner = fake_runner(bb, COMPUTED, BLOCKS, TOKENS)
    monkeypatch.setattr(mk_capture, "_dcp", lambda: (0, DCP))
    ps = MP.PlantSet(
        [MP.ServedPlant(sp) for sp in MP.parse_all(
            "step=1,req=0,form=pool;step=2,req=1,form=pool,block=0"
        )]
    )  # fmt: skip
    ps.bind(runner)
    written = {1: 7, 2: 2}
    for step in range(4):
        before = pools_now(bb)
        ps.begin_step(runner, sched(runner), 1)
        after = pools_now(bb)
        for b, a in zip(before, after):
            for name in a:
                x, y = b[name], a[name]
                if step in written:
                    assert (y[written[step]] == 0xFF).all(), (step, name)
                    x[written[step]] = 0xFF
                assert np.array_equal(x, y), (step, name)
        assert not ps.entry_due()
    assert [f["block_id"] for f in ps.fired] == [7, 2]
    assert [f["step"] for f in ps.fired] == [1, 2]


def test_an_entry_plant_and_a_pool_plant_in_one_set(monkeypatch):
    bb = Backbone()
    runner = fake_runner(bb, COMPUTED, BLOCKS, TOKENS)
    monkeypatch.setattr(mk_capture, "_dcp", lambda: (0, DCP))
    ps = MP.PlantSet(
        [MP.ServedPlant(sp) for sp in MP.parse_all(
            "step=0,req=2,form=entry;step=1,req=0,form=pool"
        )]
    )  # fmt: skip
    ps.bind(runner)
    table = bb.embed_tokens.weight.clone()
    ids = torch.arange(12)
    ps.begin_step(runner, sched(runner), 1)
    assert ps.entry_due()
    got, put_back = ps.entry(runner, ids)
    assert torch.isnan(bb.embed_tokens(got)[8:]).all()
    put_back()
    assert torch.equal(bb.embed_tokens.weight, table)
    before = pools_now(bb)
    ps.begin_step(runner, sched(runner), 1)
    assert not ps.entry_due() and not unchanged(before, pools_now(bb))
    assert ps.fired[0]["form"] == "entry" and ps.fired[1]["block_id"] == 7
