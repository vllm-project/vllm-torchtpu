# SPDX-License-Identifier: Apache-2.0
"""runner/aot_fast_path.py: the three host cuts give the same outputs and cache
writes as torch's path; each has a negative control that a broken variant fails."""

import operator
from unittest import mock

import pytest
import torch
from functorch.compile import make_boxed_func
from torch._dynamo.backends.common import aot_autograd
from torch._functorch._aot_autograd import runtime_wrappers as rw

import vllm_torchtpu.runner.aot_fast_path as fp


@torch.library.custom_op("aot_fast_path_test::cache_write", mutates_args=())
def _cache_write(q: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    new = cache.index_copy(0, slots, q)
    return new, (new.sum(0, keepdim=True) * q).tanh()


@_cache_write.register_fake
def _(q, cache, slots):
    return torch.empty_like(cache), torch.empty_like(q)


class _Layers(torch.nn.Module):
    """`n` layers that each write a kv and an index cache the way msa.py does
    (functional op, then `cache.copy_(new)`), with a weight and a buffer."""

    def __init__(self, n=4, slots=16, d=8):
        super().__init__()
        self.n = n
        self.w = torch.nn.Parameter(torch.randn(d, d), requires_grad=False)
        self.register_buffer("b", torch.randn(d))

    def forward(self, x, slots, kv, idx):
        for i in range(self.n):
            new_kv, x = _cache_write(x @ self.w, kv[i], slots)
            kv[i].copy_(new_kv)
            new_idx, y = _cache_write(x * 0.5 + self.b, idx[i], slots)
            idx[i].copy_(new_idx)
            x = x + y
        return x


def _backend(graphs):
    def fw(gm, _inputs):
        graphs.append(gm)
        return make_boxed_func(gm.forward)

    return aot_autograd(fw_compiler=fw)


def _inputs(seed, n=4):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(4, 8, generator=g)
    slots = torch.randperm(16, generator=g)[:4]
    kv = [torch.randn(16, 8, generator=g) for _ in range(n)]
    idx = [torch.randn(16, 8, generator=g) for _ in range(n)]
    return x, slots, kv, idx


def _steps(model, fn, steps=4):
    """Run `steps` calls through `fn` and eager on cloned inputs; return
    whether every output and every cache matched."""
    ok = True
    for s in range(steps):
        x, slots, kv, idx = _inputs(s)
        kv_r, idx_r = [t.clone() for t in kv], [t.clone() for t in idx]
        with torch.no_grad():
            ref = model(x, slots, kv_r, idx_r)
            out = fn(x, slots, kv, idx)
        ok &= torch.equal(out, ref)
        ok &= all(torch.equal(a, b) for a, b in zip(kv, kv_r))
        ok &= all(torch.equal(a, b) for a, b in zip(idx, idx_r))
    return bool(ok)


@pytest.fixture
def lean(monkeypatch):
    monkeypatch.setattr(rw, "_create_runtime_wrapper", rw._create_runtime_wrapper)
    monkeypatch.setitem(fp._LEAN_COUNTS, "lean", 0)
    monkeypatch.setitem(fp._LEAN_COUNTS, "torch", 0)
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


_COUNTS = {"copy_": 0, "foreach": 0}


@pytest.fixture
def counted(monkeypatch):
    """Count Tensor.copy_ and torch._foreach_copy_ (installed before compile,
    since the lean wrapper binds _foreach_copy_ when it is built)."""
    orig_copy, orig_fe = torch.Tensor.copy_, torch._foreach_copy_

    def copy_(self, *a, **k):
        _COUNTS["copy_"] += 1
        return orig_copy(self, *a, **k)

    def foreach(*a, **k):
        _COUNTS["foreach"] += 1
        return orig_fe(*a, **k)

    monkeypatch.setattr(torch, "_foreach_copy_", foreach)
    yield copy_


def _count_copies(fn, model, copy_):
    """Tensor.copy_ and torch._foreach_copy_ calls during one steady call."""
    x, slots, kv, idx = _inputs(9)
    with torch.no_grad():
        fn(x, slots, [t.clone() for t in kv], [t.clone() for t in idx])  # first call
        _COUNTS.update(copy_=0, foreach=0)
        with mock.patch.object(torch.Tensor, "copy_", copy_):
            fn(x, slots, kv, idx)
    return dict(_COUNTS)


@pytest.mark.parametrize("mode", [1, 2])
def test_lean_epilogue_same_outputs_and_caches(lean, counted, mode):
    """Mode 1 writes the 8 caches back with one _foreach_copy_, mode 2 with 8
    copy_; outputs and caches equal eager on every call."""
    fp.install_lean_epilogue(mode)
    assert getattr(rw._create_runtime_wrapper, "_tpu_lean_epilogue", False)
    model = _Layers()
    fn = torch.compile(model, backend=_backend([]), fullgraph=True, dynamic=False)
    assert _steps(model, fn)
    assert fp._LEAN_COUNTS == {"lean": 1, "torch": 0}
    counts = _count_copies(fn, model, counted)
    assert counts == ({"copy_": 0, "foreach": 1} if mode == 1 else {"copy_": 8, "foreach": 0})


def test_lean_epilogue_off_keeps_torch_wrapper(lean, counted):
    original = rw._create_runtime_wrapper
    fp.install_lean_epilogue(0)
    assert rw._create_runtime_wrapper is original
    model = _Layers()
    fn = torch.compile(model, backend=_backend([]), fullgraph=True, dynamic=False)
    assert _steps(model, fn)
    assert _count_copies(fn, model, counted) == {"copy_": 8, "foreach": 0}


def test_lean_epilogue_broken_plan_is_caught(lean, monkeypatch):
    """Negative control: a plan that drops one write-back leaves a stale cache."""
    real = fp.lean_copy_plan

    def drop_last(*a):
        plan = real(*a)
        return None if plan is None else (plan[0], plan[1][:-1])

    monkeypatch.setattr(fp, "lean_copy_plan", drop_last)
    fp.install_lean_epilogue(1)
    model = _Layers()
    fn = torch.compile(model, backend=_backend([]), fullgraph=True, dynamic=False)
    assert not _steps(model, fn)


def test_lean_epilogue_output_alias_keeps_torch_wrapper(lean):
    """A graph returning a view of an input is ineligible: torch's wrapper."""
    fp.install_lean_epilogue(1)

    def f(x, cache):
        cache.add_(x)
        return cache[:2], x * 2

    fn = torch.compile(f, backend=_backend([]), fullgraph=True, dynamic=False)
    for s in range(3):
        x, c = torch.randn(4, 8), torch.randn(4, 8)
        c_ref = c.clone()
        with torch.no_grad():
            a, b = fn(x, c)
            ar, br = f(x, c_ref)
        assert torch.equal(a, ar) and torch.equal(b, br) and torch.equal(c, c_ref)
    assert fp._LEAN_COUNTS == {"lean": 0, "torch": 1}


def test_lean_epilogue_proof_line(lean, monkeypatch):
    log = mock.MagicMock()
    monkeypatch.setattr(fp, "logger", log)
    fp.install_lean_epilogue(1)
    assert log.warning.call_args.args[:2] == (log.warning.call_args.args[0], 1)
    assert log.warning.call_args.args[0].startswith("TPU_HOST_AOT_LEAN_EPILOGUE=%d on")
    model = _Layers()
    fn = torch.compile(model, backend=_backend([]), fullgraph=True, dynamic=False)
    _steps(model, fn, 1)
    msg = log.info.call_args.args
    assert msg[0].startswith("TPU_HOST_AOT_LEAN_EPILOGUE=%d") and msg[3] == 8


# --- split direct call -------------------------------------------------------


def _split_exec(two_partitions=False, recompile=None):
    """A torch_tpu _SplitCompiledExecutable over a hand-built split graph:
    placeholders -> _WrapperModule(submod) -> getitems (+ a placeholder pass-through)."""
    from torch_tpu._internal.compile import split_compiler as sc

    calls = []

    def submod(a, b):
        calls.append(1)
        return (a - b, a * b)

    root = torch.nn.Module()
    root.submod_0 = sc._WrapperModule(submod, unwrap_singleton_tuple=False)
    g = torch.fx.Graph()
    a, b, c = g.placeholder("a"), g.placeholder("b"), g.placeholder("c")
    call = g.call_module("submod_0", (b, a))
    outs = [g.call_function(operator.getitem, (call, 0)), g.call_function(operator.getitem, (call, 1)), c]
    if two_partitions:
        root.submod_1 = sc._WrapperModule(submod, unwrap_singleton_tuple=False)
        call2 = g.call_module("submod_1", (a, c))
        outs.append(g.call_function(operator.getitem, (call2, 0)))
    g.output(tuple(outs))
    gm = torch.fx.GraphModule(root, g)
    return sc._SplitCompiledExecutable(gm, recompile_fn=recompile), calls


@pytest.fixture
def split(monkeypatch):
    from torch_tpu._internal.compile import split_compiler as sc

    monkeypatch.setattr(sc._SplitCompiledExecutable, "__call__", sc._SplitCompiledExecutable.__call__)
    yield sc


def test_split_direct_call_same_outputs(split, monkeypatch):
    ex, _ = _split_exec()
    args = [torch.randn(3), torch.randn(3), torch.randn(3)]
    ref = ex(args)
    fp.install_split_direct_call(True)
    assert getattr(split._SplitCompiledExecutable.__call__, "_tpu_split_direct", False)
    ran_fx = []
    monkeypatch.setattr(type(ex._split_gm), "forward", lambda *a: ran_fx.append(1))
    got = ex(args)
    assert not ran_fx  # the FX forward was skipped
    assert type(got) is type(ref) and all(torch.equal(x, y) for x, y in zip(got, ref))
    assert ex.__dict__["_tpu_direct_plan"][1] == (1, 0)


def test_split_direct_call_two_partitions_keeps_fx(split):
    """Negative control: a collective split (two submodules) gets no plan and
    still runs the FX forward, with the same outputs."""
    ex, calls = _split_exec(two_partitions=True)
    args = [torch.randn(3), torch.randn(3), torch.randn(3)]
    ref = ex(args)
    fp.install_split_direct_call(True)
    got = ex(args)
    assert ex.__dict__["_tpu_direct_plan"] is None
    assert all(torch.equal(x, y) for x, y in zip(got, ref)) and len(calls) == 4


def test_split_direct_call_wrong_plan_is_caught(split, monkeypatch):
    """Negative control: a plan with swapped inputs gives different outputs."""
    ex, _ = _split_exec()
    args = [torch.randn(3), torch.randn(3), torch.randn(3)]
    ref = ex(args)
    real = fp.split_direct_plan
    monkeypatch.setattr(fp, "split_direct_plan", lambda gm: (lambda p: (p[0], (0, 1), *p[2:]))(real(gm)))
    fp.install_split_direct_call(True)
    got = ex(args)
    assert not all(torch.equal(x, y) for x, y in zip(got, ref))


def test_split_direct_call_with_recompile_fn_keeps_torch_tpu(split, monkeypatch):
    ex, _ = _split_exec(recompile=lambda: None)
    fp.install_split_direct_call(True)
    seen = []
    monkeypatch.setattr(split._SplitCompiledExecutable, "_maybe_handshake_and_recompile", lambda self: seen.append(1))
    ex([torch.randn(3)] * 3)
    assert seen == [1]


def test_split_direct_call_off(split):
    original = split._SplitCompiledExecutable.__call__
    fp.install_split_direct_call(False)
    assert split._SplitCompiledExecutable.__call__ is original


# --- params as graph attributes ---------------------------------------------


_GLOBAL_STACK = torch.randn(3, 8)


class _WithGlobal(_Layers):
    def forward(self, x, slots, kv, idx):
        return super().forward(x, slots, kv, idx) + _GLOBAL_STACK[1]


@pytest.fixture
def attrs(monkeypatch):
    import torch._dynamo.config as dc
    from torch._dynamo.variables import builder

    for name in ("is_from_global_source", "is_from_nonlocal_source", "is_from_unspecialized_nn_module_source"):
        monkeypatch.setattr(builder, name, getattr(builder, name))
    monkeypatch.setattr(builder, "_tpu_params_as_graph_attrs", False, raising=False)
    saved = dc.install_free_tensors
    torch._dynamo.reset()
    yield
    dc.install_free_tensors = saved
    torch._dynamo.reset()


def _dynamo_placeholders(model):
    seen = []

    def backend(gm, ex):
        seen.append(gm)
        return _backend([])(gm, ex)

    fn = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    return fn, seen


@pytest.mark.parametrize("on", [False, True])
def test_params_as_graph_attrs_lifts_module_tensors(attrs, on):
    """On: the weight and buffer become get_attr nodes (2 fewer graph inputs);
    the module-global stack and the caches stay inputs. Same outputs/caches."""
    fp.install_params_as_graph_attrs(on)
    model = _WithGlobal()
    fn, seen = _dynamo_placeholders(model)
    assert _steps(model, fn)
    (gm,) = seen
    ph = [n for n in gm.graph.nodes if n.op == "placeholder"]
    attrs_ = [n for n in gm.graph.nodes if n.op == "get_attr"]
    # x, slots, 4 kv, 4 idx, global stack (+ w, b when off)
    assert len(ph) == (11 if on else 13)
    assert len(attrs_) == (2 if on else 0)


def test_params_as_graph_attrs_same_inputs_across_shapes(attrs):
    """Every bucket (static shape) gets the same placeholder list shape-wise."""
    fp.install_params_as_graph_attrs(True)
    model = _Layers()
    fn, seen = _dynamo_placeholders(model)
    for t in (4, 8):
        x = torch.randn(t, 8)
        slots = torch.randperm(16)[:t]
        with torch.no_grad():
            fn(x, slots, [torch.randn(16, 8) for _ in range(4)], [torch.randn(16, 8) for _ in range(4)])
    counts = {len([n for n in gm.graph.nodes if n.op == "placeholder"]) for gm in seen}
    assert len(seen) == 2 and counts == {10}


def test_params_as_graph_attrs_rebound_param_not_noticed(attrs):
    """Documents the contract (negative control of the guard): a parameter
    object rebound after compile is not seen; an in-place update is."""
    fp.install_params_as_graph_attrs(True)
    model = _Layers()
    fn, _ = _dynamo_placeholders(model)
    x, slots, kv, idx = _inputs(0)
    with torch.no_grad():
        fn(x, slots, [t.clone() for t in kv], [t.clone() for t in idx])
        model.w.mul_(2)  # in place: seen
        assert _steps(model, fn, 1)
        model.w = torch.nn.Parameter(model.w * 3, requires_grad=False)  # rebound: stale
        assert not _steps(model, fn, 1)


# --- deferred_writeback (TPU_HOST_DFLASH_DEFER_KV_WRITEBACK) ---------------------


@pytest.mark.parametrize("mode", [1, 2])
def test_deferred_writeback_holds_then_flushes_the_same_caches(lean, mode):
    fp.install_lean_epilogue(mode)
    model = _Layers()
    fn = torch.compile(model, backend=_backend([]), fullgraph=True, dynamic=False)
    x, slots, kv, idx = _inputs(0)
    with torch.no_grad():
        fn(x, slots, [t.clone() for t in kv], [t.clone() for t in idx])  # first call
        for seed in (1, 2):
            x, slots, kv, idx = _inputs(seed)
            kv_r, idx_r = [t.clone() for t in kv], [t.clone() for t in idx]
            before = [t.clone() for t in kv + idx]
            ref = model(x, slots, kv_r, idx_r)
            with fp.deferred_writeback() as pending:
                out = fn(x, slots, kv, idx)
            assert torch.equal(out, ref)
            assert len(pending) == 1 and len(pending[0][0]) == 8
            # Not written yet (fault control for the flush below).
            assert all(torch.equal(a, b) for a, b in zip(kv + idx, before))
            assert not all(torch.equal(a, b) for a, b in zip(kv + idx, kv_r + idx_r))
            fp.flush_writeback(pending)
            assert pending == []
            assert all(torch.equal(a, b) for a, b in zip(kv + idx, kv_r + idx_r))
        # Outside the context the write-back runs at once again.
        x, slots, kv, idx = _inputs(3)
        kv_r, idx_r = [t.clone() for t in kv], [t.clone() for t in idx]
        model(x, slots, kv_r, idx_r)
        fn(x, slots, kv, idx)
        assert all(torch.equal(a, b) for a, b in zip(kv + idx, kv_r + idx_r))


def test_deferred_writeback_skips_torch_wrapper_first_call(lean):
    fp.install_lean_epilogue(1)
    model = _Layers()
    fn = torch.compile(model, backend=_backend([]), fullgraph=True, dynamic=False)
    x, slots, kv, idx = _inputs(0)
    kv_r, idx_r = [t.clone() for t in kv], [t.clone() for t in idx]
    with torch.no_grad():
        model(x, slots, kv_r, idx_r)
        with fp.deferred_writeback() as pending:
            fn(x, slots, kv, idx)  # first call: torch's wrapper, written at once
    assert pending == []
    assert all(torch.equal(a, b) for a, b in zip(kv + idx, kv_r + idx_r))
    fp.flush_writeback(None)
    fp.flush_writeback([])
