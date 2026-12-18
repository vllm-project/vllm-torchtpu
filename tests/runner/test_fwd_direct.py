# SPDX-License-Identifier: Apache-2.0
"""runner/fwd_direct.py (TPU_HOST_FWD_DIRECT): the direct replay of the compiled
backbone executable gives bitwise the outputs and cache writes of the normal
Dynamo + AOTAutograd path, falls back on new shapes and unmatched varying
inputs, and a broken plan (one write-back dropped) is caught."""

import copy
import dataclasses
import operator
from unittest import mock

import pytest
import torch
from functorch.compile import make_boxed_func
from torch._dynamo.backends.common import aot_autograd
from torch._functorch._aot_autograd import runtime_wrappers as rw

import vllm_torchtpu.runner.aot_fast_path as fp
import vllm_torchtpu.runner.fwd_direct as fd

L, P, D, SLOTS, VOCAB = 3, 2, 8, 32, 50


@dataclasses.dataclass
class Meta:
    slots: torch.Tensor
    seq_lens: torch.Tensor
    version: int = 1


class _Ctx:
    md = None


CTX = _Ctx()  # stands in for vLLM's forward context


class _Extra:
    t = torch.zeros(D)


EXTRA = _Extra()  # a module-global tensor outside the forward inputs / metadata


class _Flags:
    k = 1


FLAGS = _Flags()  # module-global Python state the forward branches on (guarded)


class Backbone(torch.nn.Module):
    """L layers; each reads P params and its layer's metadata and writes a kv
    and an index cache (2L mutated inputs), like the MiniMax decode backbone."""

    def __init__(self, extra=False):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.extra = extra
        self.k = 1  # an int module attribute: Dynamo specializes and guards it
        self.emb = torch.nn.Parameter(
            torch.randn(VOCAB, D, generator=g), requires_grad=False
        )
        self.ws = torch.nn.ParameterList(
            [
                torch.nn.Parameter(
                    torch.randn(D, generator=g) * 0.1, requires_grad=False
                )
                for _ in range(L * P)
            ]
        )
        self.kv = [torch.zeros(SLOTS, D) for _ in range(L)]
        self.idx = [torch.zeros(SLOTS, D) for _ in range(L)]

    def forward(self, input_ids, positions, inputs_embeds=None):
        md = CTX.md
        x = self.emb[input_ids] if inputs_embeds is None else inputs_embeds
        x = x + positions.unsqueeze(-1).to(x.dtype) * 0.01
        if FLAGS.k != 1:
            x = x * FLAGS.k
        if self.k != 1:
            x = x * self.k
        if self.extra:
            x = x + EXTRA.t
        for i in range(L):
            m = md[f"layer.{i}"]
            for j in range(P):
                x = x + self.ws[i * P + j]
            self.kv[i].copy_(self.kv[i].index_copy(0, m.slots, x))
            self.idx[i].copy_(self.idx[i].index_copy(0, m.slots, x * 0.5))
            x = (
                x + self.kv[i][m.slots] * 0.1 + m.seq_lens.to(x.dtype).mean() * 1e-3
            ).tanh()
        return x


class FakeExe:
    """Stands in for torch_tpu's TorchTpuCompiledExecutable."""

    calls = 0

    def __init__(self, gm):
        self.gm = gm

    def __call__(self, *args):
        type(self).calls += 1
        return tuple(self.gm(*args))


class FastExe(FakeExe):
    fast_calls = 0

    def __init__(self, gm):
        super().__init__(gm)
        self._fast_runner = self._run

    def _run(self, args):
        type(self).fast_calls += 1
        return tuple(self.gm(*args))


def _backend(exe_cls=FakeExe, split=False):
    def fw(gm, _inputs):
        exe = exe_cls(gm)
        if not split:
            return make_boxed_func(lambda *a: exe(*a))
        from torch_tpu._internal.compile import split_compiler as sc

        n_in = sum(1 for n in gm.graph.nodes if n.op == "placeholder")
        n_out = len(next(n for n in gm.graph.nodes if n.op == "output").args[0])
        root, g = torch.nn.Module(), torch.fx.Graph()
        phs = [g.placeholder(f"a{i}") for i in range(n_in)]
        root.submod_0 = sc._WrapperModule(exe, unwrap_singleton_tuple=False)
        call = g.call_module("submod_0", tuple(phs))
        g.output(
            tuple(g.call_function(operator.getitem, (call, k)) for k in range(n_out))
        )
        return sc._SplitCompiledExecutable(torch.fx.GraphModule(root, g))

    return aot_autograd(fw_compiler=fw)


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(rw, "_create_runtime_wrapper", rw._create_runtime_wrapper)
    for cls in (FakeExe, FastExe):
        fd.register_executable_class(cls)
    from torch._dynamo.aot_compile import AOTCompiledFunction

    fd.register_aot_class(AOTCompiledFunction)
    FakeExe.calls = FastExe.fast_calls = 0
    torch._dynamo.reset()
    yield
    CTX.md = None
    EXTRA.t = torch.zeros(D)
    FLAGS.k = 1
    torch._dynamo.reset()


def _pair(exe_cls=FakeExe, extra=False, split=False):
    """(model, reference): two compiled copies with their own caches."""
    m = Backbone(extra)
    r = copy.deepcopy(m)
    be = _backend(exe_cls, split)
    return (
        torch.compile(m, backend=be, fullgraph=True, dynamic=False),
        torch.compile(r, backend=be, fullgraph=True, dynamic=False),
        m,
        r,
    )


_POS = torch.arange(64)


def _step_inputs(s, t=4, n_seq=4):
    g = torch.Generator().manual_seed(100 + s)
    ids = torch.randint(0, VOCAB, (t,), generator=g)
    pos = _POS[s : s + t]  # a new view of a persistent buffer each step
    meta = Meta(
        torch.randperm(SLOTS, generator=g)[:t],
        torch.randint(1, 99, (n_seq,), generator=g),
    )
    md = {f"layer.{i}": meta for i in range(L)}  # layers share one metadata object
    return {"input_ids": ids, "positions": pos, "inputs_embeds": None}, md


def _run(direct, f, ref, m, r, steps, shapes=None):
    """Run each step through `direct(f, ...)` and `ref(...)`; return per-step
    whether the output and all caches matched bitwise."""
    ok = []
    for s in range(steps):
        t, n = shapes(s) if shapes else (4, 4)
        kw, md = _step_inputs(s, t, n)
        CTX.md = md
        with torch.no_grad():
            out = direct(f, **kw)
            want = ref(**kw)
        same = torch.equal(out, want)
        same &= all(torch.equal(a, b) for a, b in zip(m.kv + m.idx, r.kv + r.idx))
        ok.append(bool(same))
    return ok


def _fd(mode=1, recheck=256):
    return fd.FwdDirect(mode, recheck, attn_metadata_fn=lambda: CTX.md)


@pytest.mark.parametrize("mode", [1, 2])
def test_direct_bitwise_over_steps(env, mode):
    fd.install_runtime_wrapper_recorder()
    f, ref, m, r = _pair()
    direct = _fd(mode)
    with mock.patch.object(fd, "logger") as log:
        ok = _run(direct, f, ref, m, r, 20)
    assert all(ok)
    warm = 2 if mode == 1 else 10
    assert direct.stats["capture"] == warm and direct.stats["direct"] == 20 - warm
    (e,) = direct.entries.values()
    p = e.plan
    # params and caches invariant; ids, positions, slots, seq_lens from sources
    assert p.n_varying == 4 and len(p.dsts) == 2 * L
    assert sum(1 for k, _ in p.dsts if k == 1) == 0  # caches are invariant
    proofs = [c for c in log.info.call_args_list if "first direct call" in c.args[0]]
    assert len(proofs) == 1
    assert proofs[0].args[4:7] == (len(p.args), 4, 2 * L)


def test_direct_skips_dynamo_and_aot(env):
    """Direct calls reach the executable without the compiled module's frame or
    AOT's runtime wrapper."""
    fd.install_runtime_wrapper_recorder()
    f, ref, m, r = _pair()
    direct = _fd()
    _run(direct, f, ref, m, r, 3)
    calls = FakeExe.calls
    kw, md = _step_inputs(3)
    CTX.md = md
    with (
        mock.patch.object(type(f), "__call__", side_effect=AssertionError("dynamo")),
        torch.no_grad(),
    ):
        direct(f, **kw)
    assert FakeExe.calls == calls + 1 and direct.stats["direct"] == 2


def test_direct_uses_fast_runner(env):
    fd.install_runtime_wrapper_recorder()
    f, ref, m, r = _pair(FastExe)
    direct = _fd()
    assert all(_run(direct, f, ref, m, r, 8))
    assert FastExe.fast_calls == 6 and direct.stats["direct"] == 6


def test_direct_with_lean_epilogue(env, monkeypatch):
    monkeypatch.setitem(fp._LEAN_COUNTS, "lean", 0)
    monkeypatch.setitem(fp._LEAN_COUNTS, "torch", 0)
    fp.install_lean_epilogue(1)
    fd.install_runtime_wrapper_recorder()
    f, ref, m, r = _pair()
    direct = _fd()
    assert all(_run(direct, f, ref, m, r, 10))
    assert direct.stats["direct"] == 8 and fp._LEAN_COUNTS["lean"] >= 1


@pytest.mark.parametrize("split_direct", [False, True])
def test_direct_through_split_executable(env, monkeypatch, split_direct):
    """torch_tpu's _SplitCompiledExecutable between AOT and the executable (with
    and without TPU_HOST_SPLIT_DIRECT_CALL)."""
    sc = pytest.importorskip("torch_tpu._internal.compile.split_compiler")
    monkeypatch.setattr(
        sc._SplitCompiledExecutable, "__call__", sc._SplitCompiledExecutable.__call__
    )
    if split_direct:
        fp.install_split_direct_call(True)
    fd.install_runtime_wrapper_recorder()
    f, ref, m, r = _pair(split=True)
    direct = _fd()
    assert all(_run(direct, f, ref, m, r, 10))
    assert direct.stats["direct"] == 8


def test_shape_change_falls_back_then_recaptures(env):
    fd.install_runtime_wrapper_recorder()
    f, ref, m, r = _pair()
    direct = _fd()
    # T=4 x6, T=6 x6 (new key: captures), T=4 x4 (old key: direct at once),
    # then seq_lens length 5 (metadata shape: new key).
    plan = [(4, 4)] * 6 + [(6, 4)] * 6 + [(4, 4)] * 4 + [(4, 5)] * 3
    seen = []

    def shapes(s):
        seen.append(dict(direct.stats))
        return plan[s]

    assert all(_run(direct, f, ref, m, r, len(plan), shapes))
    assert len(direct.entries) == 3
    assert seen[7]["capture"] == seen[6]["capture"] + 1  # first T=6 step captured
    assert seen[13]["direct"] == seen[12]["direct"] + 1  # back to T=4: direct
    assert direct.stats["capture"] == 2 + 2 + 2


def test_unmatched_varying_input_stays_on_torch(env):
    """A tensor the forward reads from outside its inputs and the metadata,
    replaced every step, has no source: the key never goes direct."""
    fd.install_runtime_wrapper_recorder()
    f, ref, m, r = _pair(extra=True)
    direct = _fd()
    ok = []
    for s in range(8):
        EXTRA.t = torch.full((D,), 0.01 * s)
        ok += _run(direct, f, ref, m, r, 1)
    assert all(ok)
    (e,) = direct.entries.values()
    assert e.state == fd._TORCH and "another object" in e.why
    assert direct.stats["direct"] == 0 and direct.stats["torch"] == 6


def test_registered_global_root_goes_direct(env, monkeypatch):
    """The same per-step tensor under a registered module-global root (_GLOBAL_ROOTS, e.g. the token padding mask)
    has a source: the key goes direct and every step stays bitwise."""
    monkeypatch.setattr(fd, "_GLOBAL_ROOTS", ((__name__, "EXTRA"),))
    fd.install_runtime_wrapper_recorder()
    f, ref, m, r = _pair(extra=True)
    direct = _fd()
    ok = []
    for s in range(8):
        EXTRA.t = torch.full((D,), 0.01 * s)
        ok += _run(direct, f, ref, m, r, 1)
    assert all(ok)
    (e,) = direct.entries.values()
    assert e.state == fd._DIRECT, e.why
    assert direct.stats["direct"] == 6


def test_recheck_turns_off_rebound_invariant(env):
    """An invariant tensor rebound after going direct is caught by the next
    recheck; the key then stays on the torch path (bitwise again)."""
    fd.install_runtime_wrapper_recorder()
    f, ref, m, r = _pair(extra=True)
    direct = _fd(recheck=3)
    ok = []
    for s in range(14):
        if s == 6:
            EXTRA.t = torch.full((D,), 0.5)
        ok += _run(direct, f, ref, m, r, 1)
    (e,) = direct.entries.values()
    assert e.state == fd._TORCH and "another object" in e.why
    assert all(ok[:6]) and all(ok[-5:])
    assert not all(ok)  # the window between rebinding and the recheck is wrong


def test_dropped_write_back_is_caught(env, monkeypatch):
    """Negative control: a plan missing one write-back leaves a cache stale."""
    fd.install_runtime_wrapper_recorder()
    real = fd.build_plan

    def drop_last(*a):
        p = real(*a)
        return dataclasses.replace(p, dsts=p.dsts[:-1], src_idx=p.src_idx[:-1])

    monkeypatch.setattr(fd, "build_plan", drop_last)
    f, ref, m, r = _pair()
    direct = _fd()
    ok = _run(direct, f, ref, m, r, 6)
    assert direct.stats["direct"] == 4
    assert all(ok[:2]) and not any(ok[2:])


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("TPU_HOST_FWD_DIRECT", raising=False)
    monkeypatch.setattr(fd, "ACTIVE", None)
    before = rw._create_runtime_wrapper
    fd.install_fwd_direct()
    assert fd.ACTIVE is None and rw._create_runtime_wrapper is before


def test_install_on(monkeypatch):
    monkeypatch.setattr(rw, "_create_runtime_wrapper", rw._create_runtime_wrapper)
    monkeypatch.setattr(fd, "ACTIVE", None)
    monkeypatch.setenv("TPU_HOST_FWD_DIRECT", "2")
    monkeypatch.setenv("TPU_HOST_FWD_DIRECT_RECHECK", "64")
    fd.install_fwd_direct()
    assert fd.ACTIVE is not None and fd.ACTIVE.mode == 2 and fd.ACTIVE.recheck == 64
    assert getattr(rw._create_runtime_wrapper, "_tpu_fwd_direct", False)


def test_recheck_default_32(monkeypatch):
    monkeypatch.delenv("TPU_HOST_FWD_DIRECT_RECHECK", raising=False)
    from vllm_torchtpu import envs

    assert envs.TPU_HOST_FWD_DIRECT_RECHECK == 32 and fd.FwdDirect().recheck == 32


# --- served safety: Python state Dynamo guards on -----------------------------


def _flag_steps(direct, f, ref, m, r, flip):
    ok = []
    for s in range(16):
        FLAGS.k = 3 if s in flip else 1
        ok += _run(direct, f, ref, m, r, 1)
    return ok


def test_changed_guarded_flag_takes_torch_path(env):
    """A module-global flag the forward branches on changes for a few steps:
    the reduced guard set fails, those steps run the normal path (Dynamo
    recompiles), outputs stay bitwise; direct resumes when the flag is back."""
    fd.install_runtime_wrapper_recorder()
    f, ref, m, r = _pair()
    direct = _fd()
    ok = _flag_steps(direct, f, ref, m, r, flip={8, 9, 10})
    assert all(ok)
    assert direct.stats["guard_miss"] == 3 and direct.stats["direct"] == 11
    (e,) = direct.entries.values()
    assert e.state == fd._DIRECT and 0 < e.plan.guards.kept < e.plan.guards.total


def test_dropping_python_guards_is_caught(env, monkeypatch):
    """Negative control: without the EQUALS_MATCH guards the stale executable
    is replayed after the flag changes and the outputs differ."""
    monkeypatch.setattr(fd, "_DROPPED_GUARDS", fd._DROPPED_GUARDS | {"EQUALS_MATCH"})
    monkeypatch.setattr(fd, "_REDUCED", {})
    fd.install_runtime_wrapper_recorder()
    f, ref, m, r = _pair()
    direct = _fd()
    ok = _flag_steps(direct, f, ref, m, r, flip={8, 9, 10})
    assert direct.stats["guard_miss"] == 0
    assert all(ok[:8]) and not any(ok[8:11]) and all(ok[11:])


def _aot_pair():
    """Served-like: vLLM's aot_compiled_fn(self, ...) (Dynamo aot_compile)."""
    m = Backbone()
    r = copy.deepcopy(m)
    kw, md = _step_inputs(0)
    CTX.md = md
    fns = []
    for mod in (m, r):
        c = torch.compile(Backbone.forward, backend=_backend(), fullgraph=True)
        with torch.no_grad():
            fn = c.aot_compile(((mod,), dict(kw)))
        fns.append(lambda _fn=fn, _m=mod, **k: _fn(_m, **k))
    return fns[0], fns[1], m, r


def test_aot_compiled_fn_direct_and_guarded_module_attr(env):
    fd.install_runtime_wrapper_recorder()
    f, ref, m, r = _aot_pair()
    direct = _fd()
    assert all(_run(direct, f, ref, m, r, 8))
    assert direct.stats["direct"] == 6
    (e,) = direct.entries.values()
    assert e.plan.guards.owner.__class__.__name__ == "AOTCompiledFunction"
    # The specialized module int changes: the normal path's guard check raises,
    # and the direct path goes to the normal path instead of replaying.
    m.k = 2
    kw, md = _step_inputs(9)
    CTX.md = md
    with (
        torch.no_grad(),
        pytest.raises(RuntimeError, match="GuardManager check failed"),
    ):
        direct(f, **kw)
    assert direct.stats["guard_miss"] == 1


def test_aot_compiled_fn_without_python_guards_replays_stale(env, monkeypatch):
    """Negative control for the aot path: with EQUALS_MATCH dropped the changed
    module attribute is not noticed (no raise: the stale graph is replayed)."""
    monkeypatch.setattr(fd, "_DROPPED_GUARDS", fd._DROPPED_GUARDS | {"EQUALS_MATCH"})
    monkeypatch.setattr(fd, "_REDUCED", {})
    fd.install_runtime_wrapper_recorder()
    f, ref, m, r = _aot_pair()
    direct = _fd()
    _run(direct, f, ref, m, r, 4)
    m.k = 2
    kw, md = _step_inputs(9)
    CTX.md = md
    with torch.no_grad():
        direct(f, **kw)
    assert direct.stats["guard_miss"] == 0 and direct.stats["direct"] == 3
