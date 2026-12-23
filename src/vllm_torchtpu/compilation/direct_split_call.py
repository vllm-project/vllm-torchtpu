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
"""Direct call of single-partition torch_tpu split executables.

torch_tpu runs every compiled program through
``_SplitCompiledExecutable.__call__``, which calls its split fx GraphModule
(``nn.Module.__call__``), whose generated forward calls a ``_WrapperModule``
(``nn.Module.__call__`` again), which calls
``TorchTpuCompiledExecutable.__call__``, which calls ``_fast_runner(args)``.
Each step re-packs the arguments; the decode forward of Qwen3.5-35B-A3B has
882 of them. When the split graph holds exactly one partition and nothing
else (placeholders, one call of a ``_WrapperModule`` without CPU arguments
whose arguments are placeholders, ``getitem``s of its result, and an output
tuple of those), :func:`install`'s ``__call__`` passes the partition's
``_fast_runner`` the same argument tuple and rebuilds the same output tuple
from the same objects. Anything else (a recompile function, keyword
arguments, module hooks, a released executable, another graph shape) takes
torch_tpu's own path. The plan is derived once per executable from its
graph, and its first direct call is checked against torch_tpu's own path,
by identity, before the direct path is used; a difference raises.

The direct path mirrors the bodies of the four torch_tpu functions in
``_SOURCES``. :func:`install` raises when their sources differ from the
hashes pinned here, so a torch_tpu upgrade must re-check them: the bodies as
on torch_tpu 0.2.0.
"""

from __future__ import annotations

import hashlib
import inspect
import operator
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# sha256[:16] of inspect.getsource of the functions the direct path mirrors.
_SOURCES = {
    "_SplitCompiledExecutable.__call__": "2d850e8963a2789e",
    "_SplitCompiledExecutable._maybe_handshake_and_recompile": "47b74dfd6cc57f98",
    "_WrapperModule.forward": "f25c9f603ec86f23",
    "TorchTpuCompiledExecutable.__call__": "060cb304d3b45824",
}
# Attribute of a _SplitCompiledExecutable holding its _Plan, or a str saying
# why it keeps torch_tpu's path.
_PLAN_ATTR = "_tpu_direct_call_plan"


class _Plan:
    __slots__ = (
        "exe",
        "gm",
        "name",
        "wrapper",
        "num_args",
        "arg_idx",
        "unwrap",
        "outs",
        "checked",
    )

    def __init__(self, exe, gm, name, wrapper, num_args, arg_idx, unwrap, outs):
        self.exe = exe  # the partition's TorchTpuCompiledExecutable
        self.gm = gm  # the split GraphModule
        self.name = name  # the partition's submodule name in gm
        self.wrapper = wrapper  # the partition's _WrapperModule
        self.num_args = num_args  # placeholders of the split graph
        # Placeholder index per partition argument; None when they are the
        # placeholders in order.
        self.arg_idx = arg_idx
        self.unwrap = unwrap  # _WrapperModule.unwrap_singleton_tuple
        # Per output: ("r", i) is result[i], ("x", None) the result, ("a", j)
        # argument j. A bare entry (not a tuple of entries) is a single output.
        self.outs = outs
        # The first direct call is checked against torch_tpu's own path.
        self.checked = False


def _source_hashes() -> dict[str, str]:
    from torch_tpu._internal.compile import split_compiler as sc
    from torch_tpu._internal.compile.torch_tpu_compiled_executable import (
        TorchTpuCompiledExecutable,
    )

    functions = {
        "_SplitCompiledExecutable.__call__": sc._SplitCompiledExecutable.__call__,
        "_SplitCompiledExecutable._maybe_handshake_and_recompile": (
            sc._SplitCompiledExecutable._maybe_handshake_and_recompile
        ),
        "_WrapperModule.forward": sc._WrapperModule.forward,
        "TorchTpuCompiledExecutable.__call__": TorchTpuCompiledExecutable.__call__,
    }
    out = {}
    for name, fn in functions.items():
        fn = getattr(fn, "__wrapped__", fn) if getattr(fn, "_tpu_direct", 0) else fn
        out[name] = hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()[:16]
    return out


def _plan(split_exe: Any) -> _Plan | str:
    """The direct-call plan of a single-partition split executable, or why
    it has none."""
    import torch
    from torch.fx.graph_module import _WrappedCall
    from torch_tpu._internal.compile import split_compiler as sc
    from torch_tpu._internal.compile.torch_tpu_compiled_executable import (
        TorchTpuCompiledExecutable,
    )

    gm = split_exe.__dict__.get("_split_gm")
    if not isinstance(gm, torch.fx.GraphModule):
        return "no split GraphModule"
    # split_module builds a lazy GraphModule whose call machinery exists only
    # after its first recompile, which its first call would run anyway.
    real_recompile = getattr(gm, "real_recompile", None)
    if real_recompile is not None:
        real_recompile()
    # fx gives each GraphModule its own class, whose __call__ goes through a
    # class-level _WrappedCall; with no cls_call that is nn.Module.__call__ to
    # the generated forward.
    wrapped_call = type(gm).__dict__.get("_wrapped_call")
    if (
        type(wrapped_call) is not _WrappedCall
        or wrapped_call.cls_call is not None
        or "forward" in gm.__dict__
    ):
        return "split module call or forward overridden"
    if type(gm.graph._codegen) is not torch.fx.graph.CodeGen:
        return "non-default fx codegen"
    if gm.graph.python_code(root_module="self").src != gm.code:
        return "generated forward differs from the graph"
    placeholders, calls, getitems, output = [], [], set(), None
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            if node.args or node.kwargs or str(node.target).startswith("*"):
                return "placeholder with a default or varargs"
            placeholders.append(node)
        elif node.op == "call_module":
            calls.append(node)
        elif node.op == "call_function" and node.target is operator.getitem:
            getitems.add(node)
        elif node.op == "output":
            output = node
        else:
            return f"node {node.op}:{node.target}"
    if len(calls) != 1 or output is None:
        return f"{len(calls)} partitions"
    call = calls[0]
    wrapper = gm.get_submodule(str(call.target))
    if type(wrapper) is not sc._WrapperModule or "forward" in wrapper.__dict__:
        return f"partition is {type(wrapper).__name__}"
    exe = wrapper.__dict__["submod"]
    if type(exe) is not TorchTpuCompiledExecutable:
        return f"partition runs {type(exe).__name__}"
    if call.kwargs:
        return "call kwargs"
    position = {node: i for i, node in enumerate(placeholders)}
    arg_idx = []
    for arg in call.args:
        if not isinstance(arg, torch.fx.Node) or arg not in position:
            return "partition argument is not a placeholder"
        arg_idx.append(position[arg])
    for node in getitems:
        if (
            len(node.args) != 2
            or node.args[0] is not call
            or type(node.args[1]) is not int
            or node.kwargs
        ):
            return "getitem not on the partition result"
    result = output.args[0] if output.args else None
    single = not isinstance(result, (tuple, list))
    if not single and type(result) is not tuple:
        return "output is a list"
    if output.kwargs:
        return "output kwargs"
    if not single and not result:
        return "no outputs"
    outs = []
    for node in (result,) if single else result:
        if not isinstance(node, torch.fx.Node):
            return "constant output"
        if node in getitems:
            outs.append(("r", node.args[1]))
        elif node is call:
            outs.append(("x", None))
        elif node in position:
            outs.append(("a", position[node]))
        else:
            return f"output from {node.op}"
    identity = arg_idx == list(range(len(placeholders)))
    return _Plan(
        exe,
        gm,
        str(call.target),
        wrapper,
        len(placeholders),
        None if identity else tuple(arg_idx),
        bool(wrapper.unwrap_singleton_tuple),
        outs[0] if single else tuple(outs),
    )


def _output(plan: _Plan, args: Any, result: Any) -> Any:
    """The split graph's output, from the partition's (unwrapped) result."""

    def entry(kind: str, i: Any) -> Any:
        if kind == "r":
            return result[i]
        return result if kind == "x" else args[i]

    if type(plan.outs[0]) is str:
        return entry(*plan.outs)
    return tuple(entry(kind, i) for kind, i in plan.outs)


def _hooked(module_mod: Any, *modules: Any) -> bool:
    """Whether nn.Module.__call__ would run anything but forward for one of
    `modules` (hooks or a compiled call). `module_mod` is
    torch.nn.modules.module, which holds the global hooks."""
    if (
        module_mod._global_forward_hooks
        or module_mod._global_forward_pre_hooks
        or module_mod._global_backward_hooks
        or module_mod._global_backward_pre_hooks
    ):
        return True
    return any(
        m._forward_hooks
        or m._forward_pre_hooks
        or m._backward_hooks
        or m._backward_pre_hooks
        or m.__dict__.get("_compiled_call_impl") is not None
        for m in modules
    )


def _check(
    orig_call: Any, split_exe: Any, plan: _Plan, args: Any, call_args: tuple
) -> tuple[Any, str | None]:
    """Run torch_tpu's own path once with the partition's runner observed
    (compiled programs run on the worker's main thread only).
    Returns its output and, when the direct path would have passed other
    arguments or built other outputs, why."""
    exe = plan.exe
    runner = exe._fast_runner
    seen: list = []

    def observed(runner_args):
        result = runner(runner_args)
        seen.append((runner_args, result))
        return result

    exe._fast_runner = observed
    try:
        out = orig_call(split_exe, *call_args)
    finally:
        exe._fast_runner = runner
    want = tuple(args) if plan.arg_idx is None else tuple(args[i] for i in plan.arg_idx)
    if len(seen) != 1:
        return out, f"runner called {len(seen)} times"
    got, result = seen[0]
    if len(got) != len(want) or any(g is not w for g, w in zip(got, want)):
        return out, "runner arguments differ"
    if plan.unwrap and isinstance(result, (tuple, list)):
        result = result[0]
    direct = _output(plan, args, result)
    same = (
        direct is out
        if type(plan.outs[0]) is str
        else (
            type(out) is tuple
            and len(out) == len(direct)
            and all(p is q for p, q in zip(out, direct))
        )
    )
    return out, None if same else "outputs differ"


def _unbox(args: tuple) -> Any:
    """The arguments as ``_SplitCompiledExecutable.__call__`` passes them on."""
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        return args[0]
    return args


_INSTALLED = [False]


def install_if_enabled(vllm_config: Any) -> bool:
    """The patch registry's entry: :func:`install` when the engine's
    ``tpu_compile.direct_split_call`` is on; False (not applied) otherwise."""
    from vllm_torchtpu.compilation import compile_options

    if vllm_config is None or not compile_options.get(vllm_config).direct_split_call:
        return False
    install()
    return True


def install() -> None:
    """Patch ``_SplitCompiledExecutable.__call__`` (idempotent). Raises when
    torch_tpu's sources are not the ones the direct path mirrors."""
    if _INSTALLED[0]:
        return
    import torch.nn.modules.module as module_mod
    from torch_tpu._internal.compile import split_compiler as sc

    got = _source_hashes()
    differ = {k: v for k, v in got.items() if _SOURCES[k] != v}
    if differ:
        raise RuntimeError(
            "tpu_compile.direct_split_call mirrors torch_tpu functions whose "
            f"sources differ on this install: {differ}. Re-check "
            "vllm_torchtpu/compilation/direct_split_call.py against them, or "
            "set tpu_compile.direct_split_call to false."
        )
    cls = sc._SplitCompiledExecutable
    orig = cls.__call__

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        d = self.__dict__
        plan = d.get(_PLAN_ATTR)
        if plan is None:
            plan = _plan(self)
            d[_PLAN_ATTR] = plan
            if type(plan) is str:
                logger.info(
                    "direct split call: an executable keeps its path (%s)", plan
                )
        if kwargs or type(plan) is str or d.get("recompile_fn") is not None:
            return orig(self, *args, **kwargs)
        a = _unbox(args)
        runner = plan.exe._fast_runner
        if (
            runner is None
            or len(a) != plan.num_args
            or d.get("_split_gm") is not plan.gm
            or plan.gm._modules.get(plan.name) is not plan.wrapper
            or plan.wrapper.__dict__.get("submod", plan.exe) is not plan.exe
            or _hooked(module_mod, plan.gm, plan.wrapper)
        ):
            return orig(self, *args)
        if not plan.checked:
            out, mismatch = _check(orig, self, plan, a, args)
            if mismatch is not None:
                raise RuntimeError(
                    "tpu_compile.direct_split_call: the direct call of an "
                    f"executable would differ from torch_tpu's ({mismatch})"
                )
            plan.checked = True
            return out
        result = runner(
            tuple(a) if plan.arg_idx is None else tuple(a[i] for i in plan.arg_idx)
        )
        if plan.unwrap and isinstance(result, (tuple, list)):
            result = result[0]
        return _output(plan, a, result)

    __call__._tpu_direct = 1  # type: ignore[attr-defined]
    __call__.__wrapped__ = orig  # type: ignore[attr-defined]
    cls.__call__ = __call__
    _INSTALLED[0] = True
    logger.info("direct split call: installed on %s", cls.__qualname__)
