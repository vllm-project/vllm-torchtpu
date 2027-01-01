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
"""Unit tests for opt-in bitwise-exact host dispatch paths."""

from __future__ import annotations

import dataclasses
import operator
from types import SimpleNamespace

import pytest
import torch
from torch._functorch._aot_autograd import runtime_wrappers as aot_rw
from torch._functorch.aot_autograd import aot_function
from torch_tpu._internal.compile import split_compiler as sc

from vllm_torchtpu import envs, patch_registry
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.runner import aot_fast_path, dynamo_direct, fwd_direct


def test_host_dispatch_envs_patch_registry_and_cache_key():
    """All 5 host-dispatch envs default off, stay out of compile cache keys,
    and all 3 hooks are active in patch_registry."""
    assert envs.TPU_HOST_AOT_LEAN_EPILOGUE == 0
    assert envs.TPU_HOST_SPLIT_DIRECT_CALL is False
    assert envs.TPU_HOST_FWD_DIRECT == 0
    assert envs.TPU_HOST_FWD_DIRECT_RECHECK == 32
    assert envs.TPU_HOST_DYNAMO_DIRECT is False

    for name in (
        "TPU_HOST_AOT_LEAN_EPILOGUE",
        "TPU_HOST_SPLIT_DIRECT_CALL",
        "TPU_HOST_FWD_DIRECT",
        "TPU_HOST_FWD_DIRECT_RECHECK",
        "TPU_HOST_DYNAMO_DIRECT",
    ):
        assert name in tpu_compiler._TPU_COMPILE_ENV_IGNORED

    active_targets = {p.target for p in patch_registry.PATCHES}
    for target in (
        "vllm_torchtpu.runner.aot_fast_path:install_lean_epilogue",
        "vllm_torchtpu.runner.aot_fast_path:install_split_direct_call",
        "vllm_torchtpu.runner.fwd_direct:install_fwd_direct",
    ):
        assert target in active_targets


def _make_valid_aot_md():
    inp_info = [
        SimpleNamespace(
            mutates_metadata=False,
            mutates_storage_metadata=False,
            mutates_data=False,
        ),
        SimpleNamespace(
            mutates_metadata=False,
            mutates_storage_metadata=False,
            mutates_data=True,
        ),
    ]
    return SimpleNamespace(
        num_outputs_aliased=0,
        num_intermediate_bases=0,
        dynamic_outputs=False,
        grad_enabled_mutation=None,
        tokens={},
        mutated_inp_stream_indices=None,
        mutated_inp_runtime_indices=[1],
        num_mutated_inp_runtime_indices=1,
        input_info=inp_info,
        num_outputs=1,
    )


def test_aot_lean_copy_plan_accepts_and_rejects_ineligible():
    """`lean_copy_plan` admits plain data mutations and rejects every unsafe
    AOTAutograd metadata condition."""
    md = _make_valid_aot_md()
    assert aot_fast_path.lean_copy_plan(md, False, False) == (1, ((0, 1),))

    assert aot_fast_path.lean_copy_plan(md, True, False) is None
    assert aot_fast_path.lean_copy_plan(md, False, True) is None

    for field, bad_val in (
        ("num_outputs_aliased", 1),
        ("num_intermediate_bases", 1),
        ("dynamic_outputs", True),
        ("grad_enabled_mutation", True),
        ("tokens", {"tok": 0}),
        ("mutated_inp_stream_indices", [0]),
    ):
        bad = _make_valid_aot_md()
        setattr(bad, field, bad_val)
        assert aot_fast_path.lean_copy_plan(bad, False, False) is None, field

    for info_field in ("mutates_metadata", "mutates_storage_metadata"):
        bad = _make_valid_aot_md()
        setattr(bad.input_info[1], info_field, True)
        assert aot_fast_path.lean_copy_plan(bad, False, False) is None, info_field


@pytest.mark.parametrize("mode", [1, 2])
def test_install_lean_epilogue_end_to_end_aot_autograd(mode: int):
    """Production `install_lean_epilogue` wraps real AOTAutograd runtime
    wrappers and preserves exact mutated-input write-backs across calls."""
    orig_rw = aot_rw._create_runtime_wrapper
    before_lean = aot_fast_path._LEAN_COUNTS["lean"]
    try:
        aot_fast_path.install_lean_epilogue(mode=mode)
        assert aot_rw._create_runtime_wrapper.__dict__.get("_tpu_lean_epilogue") is True

        def fn(x, cache):
            cache.add_(x)
            return x * 2.0 + cache

        compiled = aot_function(
            fn,
            fw_compiler=lambda gm, ex: gm,
            keep_inference_input_mutations=False,
        )
        x = torch.tensor([1.0, 2.0, 3.0])
        cache = torch.zeros(3)
        with torch.no_grad():
            y1 = compiled(x, cache)  # first call: torch fallback
            assert torch.equal(cache, x)
            assert torch.equal(y1, x * 3.0)
            y2 = compiled(x, cache)  # second call: lean wrapper
            assert torch.equal(cache, x * 2.0)
            assert torch.equal(y2, x * 4.0)
        assert aot_fast_path._LEAN_COUNTS["lean"] > before_lean
    finally:
        aot_rw._create_runtime_wrapper = orig_rw


@pytest.mark.parametrize("use_foreach", [True, False])
def test_aot_make_lean_wrapper_arity_and_grad_restore(use_foreach: bool):
    """Lean wrapper enforces output arity and restores grad mode on error."""

    def fallback(args):
        args[1].add_(10.0)
        return [args[0] * 3.0]

    def bad_compiled(args):
        return [args[0]]

    bad_compiled._boxed_call = True
    plan = (1, ((0, 1),))
    bad_w = aot_fast_path.make_lean_wrapper(
        bad_compiled,
        fallback,
        plan,
        expected_outs=2,
        disable_amp=False,
        use_foreach=use_foreach,
    )
    x = torch.tensor([1.0, 2.0, 3.0])
    buf = torch.zeros(3)
    bad_w([x, buf])  # consume first call through fallback
    with torch.enable_grad():
        with pytest.raises(AssertionError, match="expected 2 outputs, got 1"):
            bad_w([x, buf])
        assert torch.is_grad_enabled()


def test_split_direct_call_plan_install_and_negative_controls():
    """Real `_WrapperModule` + `install_split_direct_call` bypasses FX forward
    when eligible and falls back on `recompile_fn`, `kwargs`, hooks, or 2 calls."""

    def submod(a, b):
        return (a + b, a - b)

    # 1) Reordered inputs + passthrough placeholder + None
    g = torch.fx.Graph()
    p0 = g.placeholder("p0")
    p1 = g.placeholder("p1")
    call = g.call_module("sub_0", (p1, p0))
    g0 = g.call_function(operator.getitem, (call, 0))
    g1 = g.call_function(operator.getitem, (call, 1))
    g.output((g1, p0, None, g0))
    root = torch.nn.Module()
    root.sub_0 = sc._WrapperModule(submod, unwrap_singleton_tuple=False)
    gm = torch.fx.GraphModule(root, g)

    plan = aot_fast_path.split_direct_plan(gm)
    assert plan is not None and plan[1] == (1, 0)
    a = torch.tensor([10.0, 20.0])
    b = torch.tensor([3.0, 4.0])
    ref = gm(a, b)
    got = aot_fast_path._direct_call(plan, (a, b))
    assert type(got) is tuple and got[2] is None
    for idx in (0, 1, 3):
        assert torch.equal(got[idx], ref[idx])

    # 2) Simple ordered 0..n-1 outputs -> compact int out_plan + production install
    g_ord = torch.fx.Graph()
    q0 = g_ord.placeholder("q0")
    q1 = g_ord.placeholder("q1")
    c_ord = g_ord.call_module("sub_0", (q0, q1))
    o0 = g_ord.call_function(operator.getitem, (c_ord, 0))
    o1 = g_ord.call_function(operator.getitem, (c_ord, 1))
    g_ord.output((o0, o1))
    root_ord = torch.nn.Module()
    root_ord.sub_0 = sc._WrapperModule(submod, unwrap_singleton_tuple=False)
    gm_ord = torch.fx.GraphModule(root_ord, g_ord)
    plan_ord = aot_fast_path.split_direct_plan(gm_ord)
    assert plan_ord is not None and plan_ord[1] is None and plan_ord[3] == 2

    orig_call = sc._SplitCompiledExecutable.__call__
    try:
        aot_fast_path.install_split_direct_call(enabled=True)
        assert sc._SplitCompiledExecutable.__call__.__dict__.get("_tpu_split_direct")

        # Build a real _SplitCompiledExecutable instance without TPU compilation.
        exe = object.__new__(sc._SplitCompiledExecutable)
        exe._split_gm = gm_ord
        exe.recompile_fn = None

        # Verify direct path skips _split_gm.forward when recompile_fn is None.
        fx_calls = [0]
        orig_fwd = gm_ord.forward

        def spy_fwd(*f_args, **f_kw):
            fx_calls[0] += 1
            return orig_fwd(*f_args, **f_kw)

        gm_ord.forward = spy_fwd
        out_direct = exe(a, b)
        assert fx_calls[0] == 0
        assert torch.equal(out_direct[0], a + b) and torch.equal(out_direct[1], a - b)

        # Negative control A: recompile_fn is not None MUST fall back to original!
        orig_hits = [0]

        def fake_orig(self, *f_args, **f_kw):
            orig_hits[0] += 1
            return (f_args[0] * 0.0, f_args[1] * 0.0) if f_args else ()

        # Re-install over fake_orig so we can verify original() is invoked on guard.
        sc._SplitCompiledExecutable.__call__ = fake_orig
        aot_fast_path.install_split_direct_call(enabled=True)
        exe.recompile_fn = lambda *_: None
        exe(a, b)
        assert orig_hits[0] == 1

        # Negative control B: non-empty kwargs MUST fall back to original!
        exe.recompile_fn = None
        exe(a, b, extra=1)
        assert orig_hits[0] == 2
    finally:
        sc._SplitCompiledExecutable.__call__ = orig_call

    # 3) Negative control C: hook on wrapper module rejects direct plan.
    root_ord.sub_0.register_forward_hook(lambda m, i, o: o)
    assert aot_fast_path.split_direct_plan(gm_ord) is None

    # 4) Negative control D: two call_module nodes reject direct plan even when
    # output returns only the second call.
    g2 = torch.fx.Graph()
    r0 = g2.placeholder("r0")
    r1 = g2.placeholder("r1")
    g2.call_module("sub_0", (r0, r1))
    c2 = g2.call_module("sub_1", (r0, r1))
    g2.output((c2,))
    root2 = torch.nn.Module()
    root2.sub_0 = sc._WrapperModule(submod, unwrap_singleton_tuple=False)
    root2.sub_1 = sc._WrapperModule(submod, unwrap_singleton_tuple=False)
    assert aot_fast_path.split_direct_plan(torch.fx.GraphModule(root2, g2)) is None


def test_fwd_direct_install_recorder_handshake_and_invariants():
    """Tests production `install_fwd_direct` / `install_runtime_wrapper_recorder`
    (incl. handshake exclusion), guard locals check, shape mismatch, invariant
    tensor rebind in `predicts`, and missing-AOT ineligibility."""
    orig_rw = aot_rw._create_runtime_wrapper
    orig_active = fwd_direct.ACTIVE
    try:
        # 1) Production install_fwd_direct arms recorder + ACTIVE cleanly.
        fwd_direct.ACTIVE = None
        fwd_direct.install_fwd_direct(mode=1, recheck=4)
        assert fwd_direct.ACTIVE is not None
        assert aot_rw._create_runtime_wrapper.__dict__.get("_tpu_fwd_direct") is True

        # 2) Recorder MUST exclude _SplitCompiledExecutable with recompile_fn.
        aot_rw._create_runtime_wrapper = lambda fn, *, runtime_metadata, **kw: fn
        fwd_direct.install_runtime_wrapper_recorder()
        split_with_handshake = object.__new__(sc._SplitCompiledExecutable)
        split_with_handshake.recompile_fn = lambda *_: None
        md_valid = _make_valid_aot_md()
        captured_info = []
        orig_wrap = fwd_direct._wrap_compiled_fn

        def spy_wrap(fn, info):
            captured_info.append(info)
            return orig_wrap(fn, info)

        fwd_direct._wrap_compiled_fn = spy_wrap
        try:
            aot_rw._create_runtime_wrapper(
                split_with_handshake,
                runtime_metadata=md_valid,
                trace_joint=False,
                keep_input_mutations=False,
                disable_amp=False,
            )
            assert captured_info[-1][0] is None  # handshake forces plan=None

            split_no_handshake = object.__new__(sc._SplitCompiledExecutable)
            split_no_handshake.recompile_fn = None
            aot_rw._create_runtime_wrapper(
                split_no_handshake,
                runtime_metadata=md_valid,
                trace_joint=False,
                keep_input_mutations=False,
                disable_amp=False,
            )
            assert captured_info[-1][0] == (1, ((0, 1),))
        finally:
            fwd_direct._wrap_compiled_fn = orig_wrap
    finally:
        aot_rw._create_runtime_wrapper = orig_rw
        fwd_direct.ACTIVE = orig_active

    # 3) Full FwdDirect lifecycle with real AOT mutated-first output layout,
    # guard reading real f_locals, shape miss, and invariant-tensor rebind.
    class FakeExe:
        def __init__(self, scale: float):
            self.scale = scale
            self.direct_calls = 0

        def _fast_runner(self, args):
            self.direct_calls += 1
            x, cache = args
            return (cache + 1.0, x * self.scale)

        def __call__(self, x, cache):
            return (cache + 1.0, x * self.scale)

    class FakeGuard:
        def __init__(self, expected_flag):
            self.expected_flag = expected_flag
            self.seen_locals: list[dict] = []

        def check(self, f_locals):
            self.seen_locals.append(f_locals)
            # Inspect actual resolved input tensor from f_locals!
            args = f_locals.get("args", ())
            if not args or not isinstance(args[0], torch.Tensor):
                return False
            return bool(self.expected_flag[0])

        def get_leaf_guards(self):
            return [object()]

        def get_child_managers(self):
            return []

        def get_source(self):
            return "L['self']"

    class FakeGMW:
        def __init__(self, expected_flag):
            self.root = FakeGuard(expected_flag)

        def clone_with_chosen_sources(self, chosen):
            return self.root

    class FakeAOT:
        def __init__(self, exe, cache_box, expected_flag):
            self.exe = exe
            self.cache_box = cache_box
            self._artifacts = SimpleNamespace(guard_manager=FakeGMW(expected_flag))

            def compiled_fw(args):
                x_in, cache_in = args
                # Mirror AOTAutograd boxed call: consume args list in place!
                args.clear()
                return list(self.exe(x_in, cache_in))

            compiled_fw._boxed_call = True
            # Exercise production _wrap_compiled_fn recorder directly (real
            # AOTAutograd mutated-first layout: out[0] writes back to inp[1]).
            self.rw = fwd_direct._wrap_compiled_fn(compiled_fw, ((1, ((0, 1),)), False))

        def prepare_f_locals(self, *args, **kwargs):
            return {"args": args, "kwargs": kwargs}

        def __call__(self, x):
            cache = self.cache_box[0]
            new_cache, out = self.rw([x, cache])
            cache.copy_(new_cache)
            return out

    fwd_direct.register_executable_class(FakeExe)
    fwd_direct.register_aot_class(FakeAOT)

    cache1 = torch.zeros(4)
    cache2 = torch.zeros(4)
    cache_box = [cache1]
    exe_a = FakeExe(2.0)
    guard_ok = [True]
    aot = FakeAOT(exe_a, cache_box, guard_ok)

    @dataclasses.dataclass
    class FakeMD:
        step_tag: int
        seq_lens: torch.Tensor

    md = FakeMD(step_tag=1, seq_lens=torch.tensor([4], dtype=torch.int32))
    fd = fwd_direct.FwdDirect(mode=1, recheck=3, attn_metadata_fn=lambda: md)

    def model(input_ids):
        return aot(input_ids)

    x1 = torch.tensor([1.0, 2.0, 3.0, 4.0])
    # Call 1 & 2: capture + confirming capture -> promotes to _DIRECT
    y1 = fd(model, input_ids=x1)
    assert torch.equal(y1, x1 * 2.0) and torch.equal(cache1, torch.ones(4))
    y2 = fd(model, input_ids=x1 + 1.0)
    assert torch.equal(y2, (x1 + 1.0) * 2.0) and torch.equal(
        cache1, torch.full((4,), 2.0)
    )
    assert fd.stats["capture"] == 2 and fd.stats["direct"] == 0

    # Call 3 (direct call 1): replays via _fast_runner and passes resolved
    # f_locals to guard.
    x3 = x1 + 2.0
    y3 = fd(model, input_ids=x3)
    assert torch.equal(y3, x3 * 2.0) and torch.equal(cache1, torch.full((4,), 3.0))
    assert fd.stats["direct"] == 1 and exe_a.direct_calls == 1
    assert aot._artifacts.guard_manager.root.seen_locals[-1]["args"][0] is x3

    # Shape mismatch directly on _Compiled.run MUST return _MISS!
    compiled_entry = next(iter(fd.entries.values())).compiled
    assert compiled_entry is not None
    assert compiled_entry.run({"input_ids": torch.zeros(5)}, md) is fwd_direct._MISS

    # Call 4 (direct call 2): guard fails -> falls back to model()
    guard_ok[0] = False
    y4 = fd(model, input_ids=x1 + 3.0)
    assert torch.equal(y4, (x1 + 3.0) * 2.0)
    assert fd.stats["guard_miss"] == 1 and exe_a.direct_calls == 1

    # Call 5 (direct call 3 == recheck): SAME executable, but invariant cache
    # tensor is rebound to cache2 -> `predicts` identity check MUST turn key off!
    guard_ok[0] = True
    cache_box[0] = cache2
    y5 = fd(model, input_ids=x1 + 4.0)
    assert torch.equal(y5, (x1 + 4.0) * 2.0)
    assert torch.equal(cache2, torch.ones(4))
    assert fd.stats["off"] == 1 and exe_a.direct_calls == 1
    # Next call stays on _TORCH path.
    y6 = fd(model, input_ids=x1 + 5.0)
    assert torch.equal(y6, (x1 + 5.0) * 2.0)
    assert fd.stats["torch"] == 1 and exe_a.direct_calls == 1

    # Missing AOT call -> ineligible directly in _guard_plan (and in FwdDirect).
    with pytest.raises(fwd_direct._Ineligible, match="0 aot_compiled_fn calls"):
        fwd_direct._guard_plan(fwd_direct._Recording(), {})
    rec_two = fwd_direct._Recording()
    rec_two.aot_calls.extend([(aot, (), {}), (aot, (), {})])
    with pytest.raises(fwd_direct._Ineligible, match="2 aot_compiled_fn calls"):
        fwd_direct._guard_plan(rec_two, {})
    fd_no_aot = fwd_direct.FwdDirect(mode=1, recheck=4, attn_metadata_fn=lambda: md)
    fd_no_aot(lambda input_ids: exe_a(input_ids, cache1)[1], input_ids=x1)
    assert fd_no_aot.stats["off"] == 1


def test_dynamo_direct_distinct_bytecode_multi_entry_and_real_compile(monkeypatch):
    """`DirectCall` runs the cached entry's bytecode (not orig), fills trailing
    defaults, rejects ambiguous multi-entry matches & kwonly signatures, and
    matches real `torch.compile(backend='eager', fullgraph=True, dynamic=False)`."""

    # 1) Distinct bytecode + guard fail + multi-entry rejection
    def orig_fn(self, x, split_head=False, block_mode=False):
        return x + (10 if split_head else 0) + (100 if block_mode else 0)

    def compiled_code_body(self, x, split_head=False, block_mode=False):
        # Distinct marker (+1000) proves e.code ran instead of orig_fn.__code__.
        return x + 1000 + (10 if split_head else 0) + (100 if block_mode else 0)

    fallback_calls = [0]

    def compiled(self, x, split_head=False, block_mode=False):
        fallback_calls[0] += 1
        return orig_fn(self, x, split_head, block_mode)

    compiled._torchdynamo_orig_callable = orig_fn

    guard_state = [True]
    seen_locals: list[dict] = []
    entry1 = SimpleNamespace(
        code=compiled_code_body.__code__,
        guard_manager=SimpleNamespace(
            check=lambda f_locals: (
                seen_locals.append(dict(f_locals)) or bool(guard_state[0])
            )
        ),
    )
    entry2 = SimpleNamespace(
        code=compiled_code_body.__code__,
        guard_manager=SimpleNamespace(check=lambda f_locals: True),
    )
    entries_box = [[entry1]]
    monkeypatch.setattr(dynamo_direct, "_cache_entries", lambda code: entries_box[0])

    dc = dynamo_direct.DirectCall(compiled)
    x = torch.tensor([1, 2])
    # First call resolves entry1, fills trailing block_mode=False, runs e.code (+1010).
    assert torch.equal(dc(None, x, True), x + 1010)
    assert seen_locals[-1]["block_mode"] is False
    assert fallback_calls[0] == 0

    # Second call hits direct cache with e.code.
    assert torch.equal(dc(None, x, True), x + 1010)
    assert fallback_calls[0] == 0

    # Guard failure invalidates cache and runs fallback (orig_fn -> +10).
    guard_state[0] = False
    assert torch.equal(dc(None, x, True), x + 10)
    assert fallback_calls[0] == 1

    # Negative control: >1 passing cache entries MUST refuse direct resolution!
    guard_state[0] = True
    entries_box[0] = [entry1, entry2]
    dc_ambig = dynamo_direct.DirectCall(compiled)
    assert torch.equal(dc_ambig(None, x, True), x + 10)
    assert not dc_ambig.entries

    # Negative control: missing required arg raises TypeError.
    with pytest.raises(TypeError, match="DirectCall takes all 4 arguments"):
        dc(None)

    # Negative control: keyword-only parameter rejected at init.
    def kwonly_orig(a, *, flag=False):
        return a

    def kwonly_compiled(a, *, flag=False):
        return a

    kwonly_compiled._torchdynamo_orig_callable = kwonly_orig
    with pytest.raises(TypeError, match="fixed positional signature"):
        dynamo_direct.DirectCall(kwonly_compiled)

    # 2) End-to-end real torch.compile(backend="eager", fullgraph=True, dynamic=False)
    monkeypatch.undo()
    torch._dynamo.reset()
    global_bias = [1.0]

    @torch.compile(backend="eager", fullgraph=True, dynamic=False)
    def real_compiled_fn(t, scale=2.0):
        return t * scale + global_bias[0]

    df = dynamo_direct.direct_function(real_compiled_fn)
    t = torch.tensor([2.0, 3.0])
    # First call compiles & resolves cached Dynamo entry.
    assert torch.equal(df(t), t * 2.0 + 1.0)
    assert len(df.entries) == 1
    # Second call runs cached Dynamo entry directly with trailing default scale=2.0.
    assert torch.equal(df(t), t * 2.0 + 1.0)
    # Flip guarded Python state -> guard detects change and recompiles cleanly.
    global_bias[0] = 5.0
    assert torch.equal(df(t), t * 2.0 + 5.0)
