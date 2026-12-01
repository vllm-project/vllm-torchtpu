# SPDX-License-Identifier: Apache-2.0
"""q38 VLLM_TPU_FUSED_DRAFT_ALL_STEPS on the b3 form (SHAGARW-5 port of Shubham
Agarwal's za16 key): CPU proof rows. Run with Q38_FORM=b3.

T1 the env helper; T2 the builder's forward / dims per row kind; T3 token identity
of the all-steps program against the stock composition (step 0 at draft rows, the
token, the carries, then the REAL stock _MtpFusedLoop under step-1 metadata) on a
deterministic fake MTP whose output depends on every metadata input; T4 the
proposer builds nothing when the key is unset (keys-off identity) or ineligible,
and both programs when set; T5 _run_mtp_fused_all_steps routing; T6 the
MTP_DRAFT_CHECK 'fused' pair is counted only for all-steps chunks and leaves the
stock pairs unchanged.
"""

import contextlib
import types

import pytest
import torch

import vllm_torchtpu
from vllm_torchtpu.spec_decode import eagle3, mtp_fused_loop

ENV = "VLLM_TPU_FUSED_DRAFT_ALL_STEPS"
# A b3-form test: under any other form (Q38_FORM unset included) the module is
# skipped whole, so suites of other forms never collect a failure from it.
_B3 = vllm_torchtpu.__path__[0].rstrip("/").endswith("/_forms/b3/vllm_torchtpu")
pytestmark = pytest.mark.skipif(not _B3, reason="b3-form test: run with Q38_FORM=b3")


def test_t0_runs_the_b3_form():
    assert _B3, vllm_torchtpu.__path__


@pytest.mark.parametrize("value,want", [(None, False), ("", False), ("0", False), ("1", True), ("true", True)])
def test_t1_env_helper(monkeypatch, value, want):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    assert mtp_fused_loop.fused_draft_all_steps_requested() is want


def _fake_compile(seen):
    def fake_support_torch_compile(*, dynamic_arg_dims):
        seen["dims"] = dict(dynamic_arg_dims)

        def wrap(cls):
            seen["forward"] = cls.forward.__qualname__
            return lambda **kwargs: cls(**kwargs)

        return wrap

    return fake_support_torch_compile


DRAFT_DIMS = {"input_ids": 0, "positions": 0, "hidden_states": 0, "intermediate_tensors": 0}


@pytest.mark.parametrize("tpr,name,rows_dim", [(4, "_MtpFusedAllStepsDecodeRows.forward", True),
                                              (0, "_MtpFusedAllStepsCapacityRows.forward", False)])
def test_t2_builder_forward_and_dims(monkeypatch, tpr, name, rows_dim):
    seen = {}
    monkeypatch.setattr(mtp_fused_loop, "support_torch_compile", _fake_compile(seen))
    prog = mtp_fused_loop.build_mtp_fused_all_steps(
        vllm_config=None, prefix="p", mtp=None, num_steps=3, dynamic_arg_dims=DRAFT_DIMS,
        tokens_per_request=tpr, top_tokens=False,
    )
    want = {"input_ids": 0, "positions": 0, "hidden_states": 0}
    if rows_dim:
        want["draft_rows"] = 0
    assert seen["forward"] == name
    assert seen["dims"] == want
    assert prog.num_steps == 3 and prog.tokens_per_request == tpr


# ---------------------------------------------------------------- T3 token identity
CTX = {}


class FakeMtp(torch.nn.Module):
    """Deterministic stand-in for Qwen4ExpMTP: the output depends on the tokens, the
    hidden carry, the positions, the step index and the per-request context
    (seq_lens - query lengths), read from the 'forward context' (CTX) unless the
    explicit step metadata is passed, as Qwen4ExpMultiTokenPredictor.forward does."""

    def __init__(self, H=8, V=97):
        super().__init__()
        g = torch.Generator().manual_seed(1234)
        self.emb = torch.randn(V, H, generator=g)
        self.w = torch.randn(H, H, generator=g) * 0.6
        self.v = torch.randn(H, V, generator=g)
        self.a_pos = torch.randn(H, generator=g)
        self.a_ctx = torch.randn(H, generator=g)

    def forward(self, input_ids, positions, hidden_states, intermediate_tensors=None,
                inputs_embeds=None, spec_step_idx=0, draft_rows=None,
                query_start_loc=None, seq_lens=None):
        starts = CTX["qsl"] if query_start_loc is None else query_start_loc
        sl = CTX["seq_lens"] if seq_lens is None else seq_lens
        context = (sl - (starts[1:] - starts[:-1])).to(torch.float32)
        T = input_ids.shape[0]
        req = torch.searchsorted(starts[1:].to(torch.int64).contiguous(), torch.arange(T, dtype=torch.int64),
                                 right=True).clamp_max(context.shape[0] - 1)
        # sin() keeps every input bounded yet sensitive to a change of 1 (a position or
        # a context length off by one moves the hidden, hence the argmax).
        x = torch.tanh(hidden_states @ self.w + self.emb[input_ids.long()]
                       + torch.sin(0.7 * positions.to(torch.float32))[:, None] * self.a_pos
                       + torch.sin(1.3 * context[req])[:, None] * self.a_ctx + 0.11 * spec_step_idx)
        if draft_rows is not None:
            x = x[draft_rows.clamp_min(0)]
        return x, x

    def compute_logits(self, h):
        return h @ self.v


def _case(n=5, knr=8, k=3, seed=0, mode="capacity"):
    """A decode chunk: n requests of k+1 verify tokens, request capacity knr."""
    g = torch.Generator().manual_seed(seed)
    T = n * (k + 1)
    qsl0 = torch.tensor([min(i, n) * (k + 1) for i in range(knr + 1)], dtype=torch.int32)
    ctx_lens = torch.randint(50, 400, (knr,), generator=g, dtype=torch.int32)
    seq0 = ctx_lens + (qsl0[1:] - qsl0[:-1])
    rej = torch.zeros(knr, dtype=torch.int32)
    rej[:n] = torch.randint(0, k + 1, (n,), generator=g, dtype=torch.int32)
    last = torch.tensor([(i + 1) * (k + 1) - 1 - int(rej[i]) for i in range(n)], dtype=torch.int64)
    rows_len = knr if mode == "capacity" else T
    rows = torch.full((rows_len,), -1, dtype=torch.int64)
    rows[:n] = last
    ids = torch.randint(0, 97, (T,), generator=g, dtype=torch.int32)
    pos = (torch.arange(T) + 1000).to(torch.int64)
    hid = torch.randn(T, 8, generator=g)
    loop_qsl = torch.tensor([min(i, n) for i in range(knr + 1)], dtype=torch.int32)
    return dict(n=n, knr=knr, k=k, ids=ids, pos=pos, hid=hid, rows=rows, qsl0=qsl0, seq0=seq0, rej=rej, loop_qsl=loop_qsl)


def _stock_tokens(mtp, c, R, top=False):
    """Stock b3: step 0 at the draft rows (MtpStep0RowsModel._step0's call) under step-0
    metadata, the token (_draft_propose_token's op), the position carry, then the
    REAL stock fused loop under step-1 metadata (seq_lens = step 0's + 1 - rejected,
    bumped in place by the loop)."""
    rows = c["rows"][:R]
    CTX.update(qsl=c["qsl0"], seq_lens=c["seq0"])
    last_hidden, hidden = type(mtp).forward(mtp, c["ids"], c["pos"], c["hid"], None, None, 0, rows)
    tok0 = mtp.compute_logits(last_hidden).argmax(dim=-1).to(torch.int32)
    pos_carry = torch.index_select(c["pos"], 0, rows.clamp_min(0))
    seq1 = c["seq0"] + 1 - c["rej"]
    CTX.update(qsl=c["loop_qsl"], seq_lens=seq1)
    loop = mtp_fused_loop._MtpFusedLoop(vllm_config=None, prefix="", mtp=mtp, num_steps=c["k"] - 1, top_tokens=top)
    rest = loop.forward(tok0, pos_carry + 1, hidden, seq1)
    return torch.stack([tok0, *rest], dim=1)


def _all_steps_tokens(mtp, c, mode):
    CTX.update(qsl=c["qsl0"], seq_lens=c["seq0"])
    seq0_before = c["seq0"].clone()
    if mode == "capacity":
        prog = mtp_fused_loop._MtpFusedAllStepsCapacityRows(vllm_config=None, mtp=mtp, num_steps=c["k"], tokens_per_request=0)
    else:
        prog = mtp_fused_loop._MtpFusedAllStepsDecodeRows(vllm_config=None, mtp=mtp, num_steps=c["k"], tokens_per_request=c["k"] + 1)
    (out,) = prog.forward(c["ids"], c["pos"], c["hid"], c["rows"], c["seq0"], c["rej"], c["loop_qsl"])
    assert torch.equal(c["seq0"], seq0_before), "the all-steps program must not mutate step 0's seq_lens"
    return out


@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_t3_capacity_rows_token_identity(k, seed):
    mtp = FakeMtp()
    c = _case(n=5, knr=8, k=k, seed=seed, mode="capacity")
    a = _all_steps_tokens(mtp, c, "capacity")
    s = _stock_tokens(mtp, c, R=c["knr"])
    assert a.dtype == torch.int32 and a.shape == (c["knr"], k)
    assert torch.equal(a[: c["n"]], s[: c["n"]]), (a, s)


def test_t3_decode_rows_token_identity():
    from vllm_torchtpu.spec_decode.mtp_loop_model import decode_rows_count

    mtp = FakeMtp()
    c = _case(n=12, knr=16, k=3, seed=5, mode="decode")
    R = decode_rows_count(c["ids"].shape[0], 4)
    a = _all_steps_tokens(mtp, c, "decode")
    assert a.shape == (R, 3)
    # The stock loop runs at the capacity rows; the real rows are the same requests.
    s = _stock_tokens(mtp, c, R=R)
    assert torch.equal(a[: c["n"]], s[: c["n"]]), (a, s)


def test_t3_detects_a_wrong_transition():
    """The fake is sensitive: dropping the rejected-token subtraction changes tokens."""
    mtp = FakeMtp()
    c = _case(n=5, knr=8, k=3, seed=0)
    assert int(c["rej"].sum()) > 0
    s = _stock_tokens(mtp, c, R=c["knr"])
    c2 = dict(c, rej=torch.zeros_like(c["rej"]))
    a = _all_steps_tokens(mtp, c2, "capacity")
    assert not torch.equal(a[: c["n"]], s[: c["n"]])


# ---------------------------------------------------------------- T4 / T5 proposer
def _null(*a, **k):
    return contextlib.nullcontext()


def _proposer(monkeypatch, *, draft_rows=True, explicit=True, decode=True, share=False, k=3):
    for name in ("set_model_tag", "set_vllm_model_wrapper_context", "set_current_vllm_config"):
        monkeypatch.setattr(eagle3, name, _null)
    seen = []

    def fake_build(**kw):
        seen.append(kw)
        return types.SimpleNamespace(kind=kw["tokens_per_request"], calls=[])

    monkeypatch.setattr(mtp_fused_loop, "build_mtp_fused_all_steps", fake_build)
    p = eagle3.Eagle3Proposer.__new__(eagle3.Eagle3Proposer)
    p.draft_model = types.SimpleNamespace(_dynamic_arg_dims=DRAFT_DIMS, supports_explicit_step_metadata=explicit)
    p.speculative_config = types.SimpleNamespace(method="mtp", num_speculative_tokens=k)
    p._share_mtp_indices = share
    p._draft_kv_shared = False
    p._draft_rows = draft_rows
    p._draft_head_owner = None
    p.runner = types.SimpleNamespace(mesh=None, num_reqs_max_model_len=16, num_reqs_most_model_len=None)
    p.draft_vllm_config = None
    p._mtp_fused_all_steps_decode = None
    p._mtp_fused_all_steps_capacity = None
    monkeypatch.setattr(eagle3.envs, "VLLM_TPU_MTP_DRAFT_DECODE_ROWS", decode, raising=False)
    return p, seen


def test_t4_unset_builds_nothing(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    p, seen = _proposer(monkeypatch)
    p._build_mtp_fused_all_steps()
    assert seen == [] and p._mtp_fused_all_steps_decode is None and p._mtp_fused_all_steps_capacity is None


@pytest.mark.parametrize("kw", [dict(draft_rows=False), dict(explicit=False), dict(share=True), dict(k=1)])
def test_t4_ineligible_builds_nothing(monkeypatch, kw):
    monkeypatch.setenv(ENV, "1")
    p, seen = _proposer(monkeypatch, **kw)
    p._build_mtp_fused_all_steps()
    assert seen == [] and p._mtp_fused_all_steps_capacity is None


@pytest.mark.parametrize("decode", [True, False])
def test_t4_set_builds_programs(monkeypatch, decode):
    monkeypatch.setenv(ENV, "1")
    p, seen = _proposer(monkeypatch, decode=decode)
    p._build_mtp_fused_all_steps()
    kinds = [kw["tokens_per_request"] for kw in seen]
    assert kinds == ([4, 0] if decode else [0])
    assert all(kw["num_steps"] == 3 for kw in seen)
    assert p._mtp_fused_all_steps_capacity is not None
    assert (p._mtp_fused_all_steps_decode is not None) is decode


def _run_stub(monkeypatch, *, capacity=16, decode_prog=True, layout_default=True, knr=None):
    p = eagle3.Eagle3Proposer.__new__(eagle3.Eagle3Proposer)
    calls = []

    class Prog:
        def __init__(self, kind):
            self.kind = kind

        def __call__(self, *args):
            calls.append((self.kind, args[3].shape[0]))
            return (torch.zeros(args[3].shape[0], 3, dtype=torch.int32),)

    p._mtp_fused_all_steps_decode = Prog("decode") if decode_prog else None
    p._mtp_fused_all_steps_capacity = Prog("capacity")
    p._mtp_fused_all_steps_decode_warm = True
    p._mtp_fused_all_steps_capacity_warm = True
    p._mtp_fused_all_steps_decode_knr = knr
    p._mtp_fused_all_steps_capacity_knr = knr
    p._check_left = 0
    p.speculative_config = types.SimpleNamespace(num_speculative_tokens=3)
    p.runner = types.SimpleNamespace(num_reqs_max_model_len=capacity, num_reqs_most_model_len=capacity,
                                     mesh=None, _dp_num_tokens_across_dp=lambda t: None)
    p.draft_vllm_config = None
    p._draft_rows_len = lambda chunk: capacity
    seq = torch.zeros(capacity, dtype=torch.int32)
    p._build_draft_attn_metadata = lambda **kw: {"a": types.SimpleNamespace(seq_lens=seq), "b": types.SimpleNamespace(seq_lens=seq)}
    p._loop_inputs = lambda chunk, nr, is_async: (None, torch.zeros(capacity + 1, dtype=torch.int32), None)
    p._device_constant = lambda key, build: build()
    p._draft_md_cache = {}
    p._mark_draft_padding = lambda a, b: None
    p._draft_moe_ctx = contextlib.nullcontext
    for name in ("set_model_tag", "set_vllm_model_wrapper_context", "set_forward_context"):
        monkeypatch.setattr(eagle3, name, _null)
    chunk = types.SimpleNamespace(
        num_reqs=12,
        sequence_layout_plan=types.SimpleNamespace(
            descriptor=eagle3.DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR if layout_default else object()),
    )
    return p, chunk, calls


def _run(p, chunk, tokens):
    return p._run_mtp_fused_all_steps(
        chunk=chunk, input_ids=torch.zeros(tokens, dtype=torch.int32), positions=torch.zeros(tokens),
        target_hidden_states=torch.zeros(tokens, 4), last_token_indices=torch.arange(16),
        num_rejected=None, num_rejected_np=None, is_async=False)


def test_t5_routing(monkeypatch):
    # capacity 64: decode rows (16 at T=64) serve; capacity 16: the capacity program.
    p, chunk, calls = _run_stub(monkeypatch, capacity=64)
    out = _run(p, chunk, 64)
    assert calls == [("decode", 64)] and out.shape == (64, 3)
    p, chunk, calls = _run_stub(monkeypatch, capacity=16)
    _run(p, chunk, 64)
    assert calls == [("capacity", 16)]
    p, chunk, calls = _run_stub(monkeypatch, capacity=16, layout_default=False)
    assert _run(p, chunk, 64) is None and calls == []
    p, chunk, calls = _run_stub(monkeypatch, capacity=16, knr=8)
    assert _run(p, chunk, 64) is None and calls == []
    # more requests than the decode rows: decode refuses, nothing runs
    p, chunk, calls = _run_stub(monkeypatch, capacity=64)
    chunk.num_reqs = 17
    assert _run(p, chunk, 64) is None and calls == []


# ---------------------------------------------------------------- T6 check pairs
def _check_stub(k=3):
    p = eagle3.Eagle3Proposer.__new__(eagle3.Eagle3Proposer)
    p.speculative_config = types.SimpleNamespace(num_speculative_tokens=k)
    p.runner = types.SimpleNamespace(device="cpu")
    p._check_mismatch = None
    p._check_rows = 0
    p._check_calls = 0
    p._check_left = 1000
    p._check_decode_calls = 0
    p._check_fused_mismatch = None
    p._check_fused_rows = 0
    p._check_fused_calls = 0
    return p


def test_t6_fused_pair(monkeypatch):
    a = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
    b = torch.tensor([[1, 2, 3], [4, 9, 6]], dtype=torch.int32)
    chunk = types.SimpleNamespace(num_reqs=2)
    # stock call (no flags): 2-tuple references, fused pair untouched
    p = _check_stub()
    p._check_draft_tokens([(a, a)], [b], [chunk])
    assert p._check_fused_mismatch is None
    stock_counts = p._check_mismatch.tolist()
    # all-steps chunk with the "auto" reference: fused pair counts position 1 + any
    q = _check_stub()
    q._check_draft_tokens([(a, a, a)], [b], [chunk], [True])
    assert q._check_fused_mismatch.tolist() == [0, 1, 0, 1]
    assert q._check_mismatch.tolist() == stock_counts
    # a 3-tuple but the chunk ran stock: no fused count
    r = _check_stub()
    r._check_draft_tokens([(a, a, a)], [b], [chunk], [False])
    assert r._check_fused_mismatch is None
