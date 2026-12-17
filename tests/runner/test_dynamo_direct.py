# SPDX-License-Identifier: Apache-2.0
"""TPU_HOST_DYNAMO_DIRECT (runner/dynamo_direct.py) on CPU: a compiled method
called through the cached entry's code gives Dynamo's results, skips Dynamo's
frame evaluation, and falls back to Dynamo when the entry's guards fail."""

import pytest
import torch

from vllm_torchtpu.runner import dynamo_direct as D

COMPILES = []


def _backend(gm, example_inputs):
    COMPILES.append(gm)
    return gm.forward


SCALE = 3.0  # a global the compiled body reads (guarded by Dynamo)


class _Prop(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(8, 8)
        self.cache = torch.zeros(4, 16, 8)

    @torch.compile(backend=_backend, fullgraph=True, dynamic=False)
    def step(self, x: torch.Tensor, rows: torch.Tensor, n: int, pair: tuple):
        y = self.lin(x) * SCALE + n
        # In-place write of a module-attribute cache (input mutation).
        self.cache[0, : x.shape[0]].copy_(y)
        return y + pair[0].sum() + rows.float().sum(), pair[1] * 2


def _args(t, n=1, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(t, 8, generator=g, dtype=dtype)
    rows = torch.arange(t, dtype=torch.int32)
    pair = (torch.randn(2, generator=g), torch.randn(t, generator=g))
    return x, rows, n, pair


@pytest.fixture(autouse=True)
def _reset():
    torch._dynamo.reset()
    COMPILES.clear()
    for k in D.COUNTS:
        D.COUNTS[k] = 0
    global SCALE
    SCALE = 3.0
    yield
    torch._dynamo.reset()


def _ref(p, args):
    with torch.no_grad():
        out = p.step(*args)
    return out, p.cache.clone()


def _direct(p, args, verify_every=1):
    dc = D.direct_method(p, "step", verify_every)
    with torch.no_grad():
        out = dc(p, *args)
    return out, p.cache.clone()


def _eq(a, b):
    (oa, ca), (ob, cb) = a, b
    return all(torch.equal(x, y) for x, y in zip(oa, ob)) and torch.equal(ca, cb)


def test_direct_equals_dynamo_and_skips_frame_eval():
    torch.manual_seed(0)
    p, q = _Prop(), _Prop()
    q.load_state_dict(p.state_dict())
    for t in (2, 4, 8):  # warm: one Dynamo compile per shape on each instance
        _ref(p, _args(t))
        _direct(q, _args(t))
    compiles = len(COMPILES)
    for k in D.COUNTS:
        D.COUNTS[k] = 0
    for rep in range(3):
        for t in (8, 2, 4):
            assert _eq(_ref(p, _args(t, seed=rep)), _direct(q, _args(t, seed=rep)))
    assert len(COMPILES) == compiles  # no recompiles
    assert D.COUNTS["direct"] == 9 and D.COUNTS["dynamo"] == 0
    # Direct calls never enter the compiled wrapper (Dynamo's frame path).
    dc = D.direct_method(q, "step")
    calls = []
    inner = dc.compiled
    dc.compiled = lambda *a: calls.append(1) or inner(*a)
    _direct(q, _args(4))
    assert calls == []


def test_first_call_resolves_after_compile():
    p = _Prop()
    _direct(p, _args(4))
    assert D.COUNTS == {"direct": 0, "dynamo": 1, "guard_fail": 0}
    assert len(D.direct_method(p, "step").entries) == 1
    _direct(p, _args(4))
    assert D.COUNTS["direct"] == 1


def test_guard_failure_falls_back_to_dynamo():
    torch.manual_seed(1)
    p, q = _Prop(), _Prop()
    q.load_state_dict(p.state_dict())
    _ref(p, _args(4))
    _direct(q, _args(4))
    _direct(q, _args(4))
    assert D.COUNTS["direct"] == 1
    dc = D.direct_method(q, "step")
    stale_fn = dc.entries[D.arg_key((q, *_args(4)))][0]
    # Same key, but a global the guards read changed: the cached entry must
    # not run (it would use SCALE = 3.0 as a constant).
    global SCALE
    SCALE = 5.0
    assert _eq(_ref(p, _args(4, seed=2)), _direct(q, _args(4, seed=2)))
    assert D.COUNTS["guard_fail"] == 1
    assert len(D._cache_entries(dc.code)) == 2  # Dynamo recompiled
    # Fault control: the stale entry's code does give a different result.
    with torch.no_grad():
        stale = stale_fn(q, *_args(4, seed=2))
    assert not torch.equal(stale[0], _ref(p, _args(4, seed=2))[0][0])


def test_scalar_and_dtype_are_part_of_the_key():
    p = _Prop()
    _direct(p, _args(4, n=1))
    _direct(p, _args(4, n=2))
    dc = D.direct_method(p, "step")
    assert len(dc.entries) == 2
    assert D.arg_key((p, *_args(4, n=1))) != D.arg_key((p, *_args(4, n=2)))


def test_verify_every_n_skips_guard_checks():
    p = _Prop()
    _direct(p, _args(4), verify_every=4)
    dc = D.direct_method(p, "step")
    checks = []
    fn, guards = dc.entries[D.arg_key((p, *_args(4)))]

    class _G:
        def check(self, f_locals):
            checks.append(1)
            return guards.check(f_locals)

    dc.entries[D.arg_key((p, *_args(4)))] = (fn, _G())
    for _ in range(8):
        _direct(p, _args(4))
    assert len(checks) == 2


def test_ambiguous_key_stays_on_dynamo(monkeypatch):
    p = _Prop()
    _direct(p, _args(4))
    dc = D.direct_method(p, "step")
    dc.entries.clear()
    real = D._cache_entries
    monkeypatch.setattr(D, "_cache_entries", lambda code: real(code) * 2)
    for _ in range(4):
        _direct(p, _args(4))
    assert not dc.entries
    assert D.COUNTS["direct"] == 0 and D.COUNTS["dynamo"] == 5


def test_rejects_non_compiled_and_kwargs():
    with pytest.raises(TypeError):
        D.DirectCall(lambda x: x)
    p = _Prop()
    dc = D.direct_method(p, "step")
    with pytest.raises(TypeError):
        dc(p, torch.zeros(2, 8))


# --- DFlashProposer call sites ---------------------------------------------------

from types import SimpleNamespace  # noqa: E402
from unittest import mock  # noqa: E402

from vllm_torchtpu.spec_decode import dflash as dflash_mod  # noqa: E402
from vllm_torchtpu.spec_decode.dflash import DFlashProposer  # noqa: E402


class _Kv(DFlashProposer):
    """Stand-in with the context-KV program's signature, compiled for CPU
    (aot_eager: AOTAutograd's input-mutation write-back, like the TPU backend)."""

    @torch.compile(backend="aot_eager", fullgraph=True, dynamic=False)
    def _tpu_precompute_and_update_kv_cache(self, hidden_states, positions, draft_md_tuple):
        h = hidden_states[0] if isinstance(hidden_states, (list, tuple)) else hidden_states
        kv = h * positions.unsqueeze(-1).float()
        self.kv_cache[: h.shape[0]].copy_(kv)
        return kv.sum(-1)


def _kv_proposer():
    p = object.__new__(_Kv)
    p.kv_cache = torch.zeros(32, 8)
    p.runner = SimpleNamespace(mesh=None)
    p.vllm_config = None
    return p


@pytest.mark.parametrize("flag", ["0", "1"])
def test_context_kv_site_routes_by_flag(monkeypatch, flag):
    monkeypatch.setenv("TPU_HOST_DYNAMO_DIRECT", flag)
    monkeypatch.setattr(dflash_mod, "set_vllm_model_wrapper_context", lambda **kw: mock.MagicMock())
    p, ref = _kv_proposer(), _kv_proposer()
    for t in (4, 8, 4, 8, 8):
        h = (torch.randn(t, 8),)
        pos = torch.arange(t, dtype=torch.int32)
        p.fused_context_kv_args = lambda chunk, a=(h, pos, ()): a
        with torch.no_grad():
            p._update_draft_kv_cache_from_target(None)
            ref._tpu_precompute_and_update_kv_cache(h, pos, ())
        assert torch.equal(p.kv_cache, ref.kv_cache)
    if flag == "1":
        assert D.COUNTS["direct"] == 3 and D.COUNTS["dynamo"] == 2
        assert "_tpu_precompute_and_update_kv_cache" in p._dynamo_direct_calls
    else:
        assert sum(D.COUNTS.values()) == 0 and "_dynamo_direct_calls" not in p.__dict__


def test_folded_site_passes_every_argument_positionally():
    # DirectCall needs all arguments positionally: the folded call site must
    # pass the program's full signature.
    code = DFlashProposer._dflash_folded_forward_and_sample._torchdynamo_orig_callable.__code__
    seen = []
    p = object.__new__(DFlashProposer)
    p._compiled_call = lambda name, *a: seen.append((name, len(a))) or (None, None)
    p.fused_draft_host_prep = lambda chunk, bs: (16, torch.zeros(2), {})
    p.fold_contexts = lambda md, pl: mock.MagicMock()
    p.mask_token_id = 7
    ctx = SimpleNamespace(query_start_loc=1, seq_lens=2, request_distribution=3)
    DFlashProposer._folded_draft_step(p, SimpleNamespace(attn_ctx=ctx), 0, 0, 8)
    assert seen == [("_dflash_folded_forward_and_sample", code.co_argcount - 1)]


def test_uncompiled_method_falls_back_to_a_plain_call(monkeypatch):
    monkeypatch.setenv("TPU_HOST_DYNAMO_DIRECT", "1")
    calls = []

    class _Plain(DFlashProposer):
        def _tpu_precompute_and_update_kv_cache(self, h, pos, md):
            calls.append(h)
            return h

    p = object.__new__(_Plain)
    for _ in range(2):
        assert p._compiled_call("_tpu_precompute_and_update_kv_cache", 1, 2, ()) == 1
    assert calls == [1, 1]
    assert p._dynamo_direct_skip == {"_tpu_precompute_and_update_kv_cache"}
    assert sum(D.COUNTS.values()) == 0


def test_instance_override_is_called(monkeypatch):
    monkeypatch.setenv("TPU_HOST_DYNAMO_DIRECT", "1")
    p = _kv_proposer()
    p._tpu_precompute_and_update_kv_cache = lambda h, pos, md: ("override", h)
    assert p._compiled_call("_tpu_precompute_and_update_kv_cache", 1, 2, ()) == ("override", 1)
    assert "_dynamo_direct_calls" not in p.__dict__
