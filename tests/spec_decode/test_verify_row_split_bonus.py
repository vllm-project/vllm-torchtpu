# SPDX-License-Identifier: Apache-2.0
"""TPU_SPEC_VERIFY_ROW_SPLIT_BONUS: the bonus rows of a split-head keyed
verify split over the TP ranks too. The head sends each rank its block of
the bonus rows in the target rows' all-to-all, and the keyed program samples
the block on its rows' keys and all-gathers the tokens. On 8 simulated TP
ranks the tokens equal the unsplit keyed verify's bit for bit."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs

from .test_keyed_row_split import _batch, _served_batch

TP = 8


def _gather_stubs():
    """Two-pass all-gather emulation for programs with several gathers per
    rank: pass "record" stores each rank's i-th gathered tensor, pass
    "gather" hands every rank the rank-ordered concatenation of the i-th."""
    words = {}
    state = {"rank": 0, "call": 0, "mode": "record"}

    def stub(x, dim=0):
        key = (state["rank"], state["call"])
        state["call"] += 1
        if state["mode"] == "record":
            words[key] = x.clone()
            return torch.cat([x] * TP, dim=dim)
        return torch.cat([words[(r, key[1])] for r in range(TP)], dim=dim)

    return state, stub


def _bonus_split_run(batch, fault=None, presplit_target=True):
    """Every rank's (tokens, counter) with the bonus rows (and the target
    rows) delivered as that rank's block."""
    state, stub = _gather_stubs()
    outs = []
    for mode in ("record", "gather"):
        state["mode"] = mode
        outs = []
        with mock.patch.object(pallas_all_reduce, "tp_all_gather", stub):
            for r in range(TP):
                state["rank"], state["call"] = r, 0
                args = dict(batch)
                per_t = batch["target_logits"].shape[0] // TP
                per_b = batch["bonus_logits"].shape[0] // TP
                bonus_block = (r + 1) % TP if fault == "bonus-block" else r
                if presplit_target:
                    args["target_logits"] = batch["target_logits"][
                        r * per_t : (r + 1) * per_t
                    ]
                args["bonus_logits"] = batch["bonus_logits"][
                    bonus_block * per_b : (bonus_block + 1) * per_b
                ]
                outs.append(
                    rs._random_rejection_sample_keyed_impl(
                        **args,
                        row_split_rank=torch.tensor([r], dtype=torch.int32),
                        row_split_tp=TP,
                    )
                )
    return outs


def _padded_served_batch(rows, reqs, vocab=256, seed=0):
    """`_served_batch` with the bonus rows and per-request params padded to
    ``reqs`` padded requests (serving's padded_num_reqs), padding rows
    neutral (temperature 1, top-p 1)."""
    b = _served_batch(rows, vocab=vocab, seed=seed)
    n = b["bonus_logits"].shape[0]
    pad = reqs - n
    g = torch.Generator().manual_seed(seed + 99)
    b["bonus_logits"] = torch.cat(
        [b["bonus_logits"], (torch.randn(pad, vocab, generator=g) * 3).to(torch.bfloat16)]
    )
    b["req_temperatures"] = torch.cat(
        [b["req_temperatures"], torch.ones(pad, 1).to(torch.bfloat16)]
    )
    b["req_top_k"] = torch.cat([b["req_top_k"], torch.zeros(pad, 1, dtype=torch.int32)])
    b["req_top_p"] = torch.cat([b["req_top_p"], torch.ones(pad, 1)])
    b["num_draft_tokens"] = torch.cat(
        [b["num_draft_tokens"], torch.zeros(pad, dtype=torch.int32)]
    )
    return b


@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "real"])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_bonus_split_matches_unsplit(monkeypatch, synthetic, seed):
    """Mixed sampling params (greedy, top-k, top-p, temperatures): one bonus
    row per rank at tp 8."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _batch(seed, synthetic)
    expected, counter = rs._random_rejection_sample_keyed_impl(**batch)
    for out, c in _bonus_split_run(batch):
        assert torch.equal(out, expected)
        assert torch.equal(c, counter)


@pytest.mark.parametrize(
    "rows,reqs", [(256, 32), (288, 64), (320, 40)], ids=["T256", "T288", "T320"]
)
def test_bonus_split_served_shapes(rows, reqs):
    """c64 buckets: T256 (32 requests, 4 bonus rows per rank), T288 (36
    requests padded to 64, 8 per rank), T320; served sampling."""
    batch = _padded_served_batch(rows, reqs)
    expected, counter = rs._random_rejection_sample_keyed_impl(**batch)
    for out, c in _bonus_split_run(batch):
        assert torch.equal(out, expected)
        assert torch.equal(c, counter)


def test_bonus_split_with_gathered_target():
    """The bonus block also works next to an unsplit-delivered target (the
    sampler slices its own target block)."""
    batch = _padded_served_batch(256, 32, seed=3)
    expected, _ = rs._random_rejection_sample_keyed_impl(**batch)
    for out, _ in _bonus_split_run(batch, presplit_target=False):
        assert torch.equal(out, expected)


@pytest.mark.parametrize("rows,reqs", [(32, 8), (256, 32)], ids=["T32", "T256"])
def test_bonus_split_gathers_once(rows, reqs):
    """The bonus block's tokens and the verify rows' words share one
    all-gather per rank (one row of int32 words), with the tokens unchanged."""
    batch = _padded_served_batch(rows, reqs, seed=5)
    expected, _ = rs._random_rejection_sample_keyed_impl(**batch)
    state, stub = _gather_stubs()
    shapes = []

    def counted(x, dim=0):
        shapes.append((state["mode"], tuple(x.shape), x.dtype))
        return stub(x, dim)

    for mode in ("record", "gather"):
        state["mode"] = mode
        with mock.patch.object(pallas_all_reduce, "tp_all_gather", counted):
            for r in range(TP):
                state["rank"], state["call"] = r, 0
                t, b = rows // TP, reqs // TP
                out, _ = rs._random_rejection_sample_keyed_impl(
                    **dict(
                        batch,
                        target_logits=batch["target_logits"][r * t : (r + 1) * t],
                        bonus_logits=batch["bonus_logits"][r * b : (r + 1) * b],
                    ),
                    row_split_rank=torch.tensor([r], dtype=torch.int32),
                    row_split_tp=TP,
                )
                if mode == "gather":
                    assert torch.equal(out, expected), r
    words = (rows // TP) * 3 + reqs // TP
    one_row = (1, words), torch.int32
    assert shapes == [(m, *one_row) for m in ("record", "gather") for _ in range(TP)]


def test_bonus_block_keys_are_the_full_draw_rows():
    """A rank's bonus uniforms are rows of the full keyed bonus draw."""
    vocab, reqs = 4096, 32
    counter = torch.tensor(777, dtype=torch.int32)
    full = rs.keyed_uniform(rs.stream_keys(counter, reqs, rs.STREAM_BONUS), vocab)
    per = reqs // TP
    for r in range(TP):
        rank = torch.tensor([r], dtype=torch.int32)
        own = rs.keyed_uniform(
            rs.stream_keys(counter, per, rs.STREAM_BONUS, rank * per), vocab
        )
        assert torch.equal(own.view(torch.int32), full[r * per : (r + 1) * per].view(torch.int32))


def test_bonus_split_fault_is_caught(monkeypatch):
    """A rank sampling the wrong bonus block changes the tokens (synthetic
    acceptance, so requests reach their bonus slot)."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    caught = False
    for seed in range(4):
        batch = _batch(seed, True)
        expected, _ = rs._random_rejection_sample_keyed_impl(**batch)
        outs = _bonus_split_run(batch, fault="bonus-block")
        caught |= any(not torch.equal(o, expected) for o, _ in outs)
    assert caught


def test_bonus_block_without_split_raises():
    """A bonus block that is not one rank's share of the bonus rows (no
    row split, or reqs not dividing over the ranks) is refused."""
    batch = _padded_served_batch(256, 32)
    args = dict(batch, bonus_logits=batch["bonus_logits"][:4])
    with pytest.raises(ValueError, match="bonus"):
        rs._random_rejection_sample_keyed_impl(**args)
    with pytest.raises(ValueError, match="bonus"):
        rs._random_rejection_sample_keyed_impl(
            **dict(batch, bonus_logits=batch["bonus_logits"][:5]),
            row_split_rank=torch.tensor([0], dtype=torch.int32),
            row_split_tp=TP,
        )


def test_bonus_split_dynamo_fullgraph():
    """The keyed program with a bonus block traces in one Dynamo graph."""
    batch = _padded_served_batch(64, 8, vocab=64, seed=1)
    expected, _ = rs._random_rejection_sample_keyed_impl(**batch)
    state, stub = _gather_stubs()
    with mock.patch.object(pallas_all_reduce, "tp_all_gather", stub):
        for r in range(TP):
            state["rank"], state["call"] = r, 0
            rs._random_rejection_sample_keyed_impl(
                **dict(
                    batch,
                    target_logits=batch["target_logits"][r * 8 : (r + 1) * 8],
                    bonus_logits=batch["bonus_logits"][r : r + 1],
                ),
                row_split_rank=torch.tensor([r], dtype=torch.int32),
                row_split_tp=TP,
            )
    state["mode"] = "gather"
    torch._dynamo.reset()
    with mock.patch.object(pallas_all_reduce, "tp_all_gather", stub):
        fn = torch.compile(
            rs._random_rejection_sample_keyed_impl, backend="eager", fullgraph=True
        )
        state["rank"], state["call"] = 2, 0
        out, _ = fn(
            **dict(
                batch,
                target_logits=batch["target_logits"][16:24],
                bonus_logits=batch["bonus_logits"][2:3],
            ),
            row_split_rank=torch.tensor([2], dtype=torch.int32),
            row_split_tp=TP,
        )
    torch._dynamo.reset()
    assert torch.equal(out, expected)


def _head(tp, rows, num_reqs, split_bonus, hidden=16, vocab=40, fault=None):
    """compute_verify_logits_split's body on CPU for every rank, the
    all-to-all emulated in two passes over the ranks' real send tensors;
    returns each rank's outputs and the gathered head's target / bonus rows."""
    from vllm_torchtpu.runner import tpu_runner

    g = torch.Generator().manual_seed(rows + num_reqs)
    shard_vocab = -(-vocab // tp)
    weight = torch.randn(tp * shard_vocab, hidden, generator=g).to(torch.bfloat16)
    states = torch.randn(rows + 5, hidden, generator=g).to(torch.bfloat16)
    final_idx = torch.randperm(rows + 5, generator=g)[:rows].to(torch.int32)
    target_idx = torch.randint(0, rows, (rows,), generator=g, dtype=torch.int32)
    bonus_idx = torch.randint(0, rows, (num_reqs,), generator=g, dtype=torch.int32)

    def shard_of(r, x):
        return x @ weight[r * shard_vocab : (r + 1) * shard_vocab].T

    selected = states[final_idx.long()]
    full = (selected @ weight.T)[:, :vocab]
    fn = tpu_runner.TPUModelRunner.compute_verify_logits_split
    fn = getattr(fn, "_torchdynamo_orig_callable", fn)
    group = SimpleNamespace(world_size=tp, device_group=None)
    sends = {}
    results = []
    for mode in ("record", "deliver"):
        results = []
        for r in range(tp):
            model = SimpleNamespace(
                compute_logits_shard=lambda x, r=r: shard_of(r, x),
                logits_processor=SimpleNamespace(org_vocab_size=vocab),
            )

            def a2a(x, out_split, in_split, grp, r=r):
                if mode == "record":
                    sends[r] = x.clone()
                    return torch.zeros_like(x)
                order = list(range(tp))
                if fault == "a2a":
                    order = order[::-1]
                return torch.stack([sends[src][r] for src in order])

            def gather(x, dim):
                return torch.cat(
                    [shard_of(src, selected)[bonus_idx.long()] for src in range(tp)],
                    dim=dim,
                )

            with mock.patch(
                "torch.distributed._functional_collectives.all_to_all_single", a2a
            ), mock.patch("vllm.distributed.get_tp_group", lambda: group), mock.patch(
                "vllm.distributed.tensor_model_parallel_all_gather", gather
            ):
                results.append(
                    fn(
                        SimpleNamespace(model=model),
                        states,
                        final_idx,
                        bonus_idx,
                        target_idx,
                        split_bonus,
                    )
                )
    return results, full[target_idx.long()], full[bonus_idx.long()]


@pytest.mark.parametrize(
    "tp,rows,num_reqs", [(2, 8, 2), (4, 16, 4), (4, 32, 8), (8, 64, 16), (8, 72, 16)]
)
def test_split_bonus_head_matches_gathered_head(tp, rows, num_reqs):
    """Each rank's target block and bonus block equal the gathered head's
    rows bit for bit; split_bonus=False keeps every bonus row."""
    on, target, bonus = _head(tp, rows, num_reqs, True)
    off, _, _ = _head(tp, rows, num_reqs, False)
    per, per_b = rows // tp, num_reqs // tp
    for r in range(tp):
        b, block = on[r]
        assert torch.equal(block, target[r * per : (r + 1) * per])
        assert torch.equal(b, bonus[r * per_b : (r + 1) * per_b])
        b_off, block_off = off[r]
        assert torch.equal(b_off, bonus)
        assert torch.equal(block_off, block)


def test_split_bonus_head_fault_is_caught():
    on, _, bonus = _head(4, 16, 4, True, fault="a2a")
    assert not all(torch.equal(b, bonus[r : r + 1]) for r, (b, _) in enumerate(on))


def _gate_runner(monkeypatch, env, split):
    from vllm_torchtpu.runner import tpu_runner

    for k in (
        "TPU_SPEC_VERIFY_ROW_SPLIT_BONUS",
        "TPU_SAMPLER_KEYED_RNG",
        "TPU_SAMPLER_KEYED_ROW_SPLIT",
    ):
        monkeypatch.setenv(k, "1" if k in env else "0")
    runner = object.__new__(tpu_runner.TPUModelRunner)
    runner.rejection_sampler = rs.RejectionSampler.__new__(rs.RejectionSampler)
    runner.rejection_sampler.verify_row_split = split
    return runner


ALL = (
    "TPU_SPEC_VERIFY_ROW_SPLIT_BONUS",
    "TPU_SAMPLER_KEYED_RNG",
    "TPU_SAMPLER_KEYED_ROW_SPLIT",
)


@pytest.mark.parametrize(
    "env,reqs,expected",
    [
        (ALL, 32, True),
        (ALL, 64, True),
        (ALL, 36, False),  # does not divide over 8 ranks
        (ALL[1:], 32, False),  # flag off
        (ALL[:1] + ALL[2:], 32, False),  # eager (non-keyed) bonus draw
        (ALL[:2], 32, False),  # keyed program unsplit
    ],
)
def test_bonus_split_gate(monkeypatch, env, reqs, expected):
    runner = _gate_runner(monkeypatch, env, (torch.tensor([0]), TP))
    assert runner._verify_bonus_split(reqs) is expected


def test_bonus_split_gate_needs_row_split(monkeypatch):
    runner = _gate_runner(monkeypatch, ALL, None)
    assert runner._verify_bonus_split(32) is False


def test_bonus_split_keeps_placeholders(monkeypatch):
    """Where the bonus split does not apply (flag off or reqs not dividing
    over the ranks) the keyed program's inputs are unchanged."""
    from tests.utils.placeholder_signature import assert_flag_keeps_placeholders

    runner = _gate_runner(monkeypatch, ALL[1:], (torch.tensor([1], dtype=torch.int32), TP))
    vocab, n_req = 64, 6  # 6 requests do not divide over 8 ranks

    def make_args(t):
        b = _served_batch(t, vocab=vocab, seed=t)
        return (
            b["draft_token_ids"], b["target_logits"], b["segment_ids"],
            b["group_indices"], b["rng_counter"],
        )

    def fn(draft, logits, seg, grp, counter):
        bonus = torch.zeros(n_req, vocab)
        if runner._verify_bonus_split(n_req):
            bonus = bonus[: n_req // TP]
        return rs._random_rejection_sample_keyed_impl(
            draft, logits, bonus, torch.full((n_req,), 8, dtype=torch.int32),
            seg, grp, 8, torch.ones(n_req, 1),
            torch.zeros(n_req, 1, dtype=torch.int32), torch.full((n_req, 1), 0.95),
            counter, None, False,
        )

    assert_flag_keeps_placeholders(
        fn, make_args, flag="TPU_SPEC_VERIFY_ROW_SPLIT_BONUS",
        monkeypatch=monkeypatch, num_tokens=(40, 48),
    )


@pytest.mark.parametrize("reqs", [32, 64], ids=["T256", "T288"])
def test_bonus_block_tokens_equal_unsplit_bonus(reqs):
    """The bonus tokens themselves (served sampling, c64 padded requests):
    every rank's gathered block tokens equal the unsplit keyed bonus sample;
    a wrong block start is caught."""
    vocab = 4096
    g = torch.Generator().manual_seed(reqs)
    logits = (torch.randn(reqs, vocab, generator=g) * 3).to(torch.bfloat16)
    temps = torch.ones(reqs, 1).to(torch.bfloat16)
    top_k = torch.zeros(reqs, 1, dtype=torch.int32)
    top_p = torch.full((reqs, 1), 0.95)
    counter = torch.tensor(4242, dtype=torch.int32)
    u = rs.keyed_uniform(rs.stream_keys(counter, reqs, rs.STREAM_BONUS), vocab)
    expected = rs.sample_bonus(logits, temps, u, top_k, top_p).view(-1)
    per = reqs // TP
    for wrong in (False, True):
        state, stub = _gather_stubs()
        outs = []
        for mode in ("record", "gather"):
            state["mode"] = mode
            outs = []
            with mock.patch.object(pallas_all_reduce, "tp_all_gather", stub):
                for r in range(TP):
                    state["rank"], state["call"] = r, 0
                    b = (r + 1) % TP if wrong else r
                    outs.append(
                        rs._sample_bonus_block(
                            logits[b * per : (b + 1) * per], temps, top_k, top_p,
                            counter, torch.tensor([r], dtype=torch.int32), TP,
                            0, True, True,
                        )
                    )
        same = all(torch.equal(o, expected) for o in outs)
        assert same is (not wrong)
