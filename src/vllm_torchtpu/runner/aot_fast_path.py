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
"""Host-side cuts on the per-call path of Dynamo + AOTAutograd + torch_tpu graphs.

Each cut patches a private torch / torch_tpu internal and is off by default.
Both run the same device programs on the same tensors (bitwise).

TPU_HOST_AOT_LEAN_EPILOGUE (1 = one ``torch._foreach_copy_``, 2 = a ``copy_`` loop)
  torch_tpu's TpuBackend runs AOTAutograd with
  keep_inference_input_mutations=False, so a compiled forward returns the new
  value of each mutated cache buffer and AOT's runtime epilogue copies them
  back one ``copy_`` at a time, after building its per-call input bookkeeping.
  For graphs whose only input mutations are plain data mutations (no metadata
  or storage mutations, no outputs aliasing inputs, no intermediate bases, no
  effect tokens, no stream-tagged mutations) the wrapper below calls the
  compiled function and writes the mutated inputs back in one call. Every
  graph's first call, and every ineligible graph, keeps torch's wrapper.
  (TPU_HOST_KEEP_INPUT_MUTATIONS, the in-graph alternative, loses the writes on
  the pinned torch_tpu.)

TPU_HOST_SPLIT_DIRECT_CALL
  torch_tpu wraps every compiled graph in a _SplitCompiledExecutable whose call
  runs the split FX GraphModule's Python forward. When the split graph is only
  placeholders -> one compiled submodule -> getitems (no collective split), the
  call goes to the submodule's executable directly. Executables with a
  recompile/handshake function keep torch_tpu's call.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from typing import Any

import torch

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_LEAN_COUNTS = {"lean": 0, "torch": 0}


# --- TPU_HOST_AOT_LEAN_EPILOGUE ---------------------------------------------


def lean_copy_plan(md: Any, trace_joint: bool, keep_input_mutations: bool):
    """(num_mutated_runtime_outputs, ((out_slot, input_index), ...)) when the
    graph's epilogue is plain data copies, else None (keep torch's wrapper)."""
    if trace_joint or keep_input_mutations:
        return None
    if md.num_outputs_aliased or md.num_intermediate_bases:
        return None
    if md.dynamic_outputs or md.grad_enabled_mutation is not None:
        return None
    if md.tokens:
        return None
    streams = md.mutated_inp_stream_indices
    if streams is not None and any(s is not None for s in streams):
        return None
    copies = []
    for slot, inp in enumerate(md.mutated_inp_runtime_indices):
        info = md.input_info[inp]
        if info.mutates_metadata or info.mutates_storage_metadata:
            return None
        if info.mutates_data:
            copies.append((slot, inp))
    return md.num_mutated_inp_runtime_indices, tuple(copies)


def make_lean_wrapper(
    compiled_fn: Callable[..., Any],
    fallback: Callable[..., Any],
    plan: tuple[int, tuple[tuple[int, int], ...]],
    expected_outs: int,
    disable_amp: bool,
    use_foreach: bool,
) -> Callable[..., Any]:
    """A boxed runtime wrapper: first call through `fallback` (torch's), then
    compiled_fn + one write-back of the mutated inputs."""
    from torch._functorch._aot_autograd.utils import make_boxed_func, simple_wraps

    try:
        boxed = bool(compiled_fn._boxed_call)  # type: ignore[attr-defined]
    except AttributeError:
        boxed = False
    if not boxed:
        compiled_fn = make_boxed_func(compiled_fn)
    num_mutated, copies = plan
    out_slots = [s for s, _ in copies]
    inp_slots = [i for _, i in copies]
    first = [True]
    set_grad = torch._C._set_grad_enabled
    foreach_copy = torch._foreach_copy_

    @simple_wraps(compiled_fn)
    def runtime_wrapper(args: list[Any]) -> Any:
        if first[0]:
            first[0] = False
            return fallback(args)
        dsts = [args[i] for i in inp_slots]
        grad = torch.is_grad_enabled()
        try:
            if grad:
                set_grad(False)
            if disable_amp:
                with torch._C._DisableAutocast():
                    outs = compiled_fn(args)
            else:
                outs = compiled_fn(args)
            if not isinstance(outs, list):
                outs = list(outs) if isinstance(outs, tuple) else [outs]
            if len(outs) != expected_outs:
                raise AssertionError(
                    f"expected {expected_outs} outputs, got {len(outs)}"
                )
            if dsts:
                srcs = [outs[s] for s in out_slots]
                if use_foreach:
                    foreach_copy(dsts, srcs)
                else:
                    for d, s in zip(dsts, srcs):
                        d.copy_(s)
        finally:
            if grad:
                set_grad(True)
        del args
        return outs[num_mutated:] if num_mutated else outs

    runtime_wrapper._tpu_lean_epilogue = True
    return runtime_wrapper


def install_lean_epilogue(mode: int | None = None) -> None:
    if mode is None:
        from vllm_torchtpu import envs

        mode = int(envs.TPU_HOST_AOT_LEAN_EPILOGUE)
    if mode <= 0:
        return
    import torch._functorch.aot_autograd  # noqa: F401  (import order)
    from torch._functorch._aot_autograd import runtime_wrappers as rw

    if rw._create_runtime_wrapper.__dict__.get("_tpu_lean_epilogue", False):
        return
    original = rw._create_runtime_wrapper
    use_foreach = mode == 1

    def _create_runtime_wrapper(compiled_fn, *, runtime_metadata, **kwargs):
        fallback = original(compiled_fn, runtime_metadata=runtime_metadata, **kwargs)
        plan = lean_copy_plan(
            runtime_metadata, kwargs["trace_joint"], kwargs["keep_input_mutations"]
        )
        if plan is None:
            _LEAN_COUNTS["torch"] += 1
            return fallback
        _LEAN_COUNTS["lean"] += 1
        md = runtime_metadata
        logger.info(
            "TPU_HOST_AOT_LEAN_EPILOGUE=%d: %d graph inputs, %d mutated inputs "
            "written back with %s (%d lean / %d torch wrappers).",
            mode,
            len(md.input_info),
            len(plan[1]),
            "_foreach_copy_" if use_foreach else "copy_",
            _LEAN_COUNTS["lean"],
            _LEAN_COUNTS["torch"],
        )
        return make_lean_wrapper(
            compiled_fn,
            fallback,
            plan,
            plan[0] + md.num_outputs + md.num_intermediate_bases,
            kwargs["disable_amp"],
            use_foreach,
        )

    _create_runtime_wrapper.__dict__["_tpu_lean_epilogue"] = True
    _create_runtime_wrapper.__dict__["_tpu_original"] = original
    rw._create_runtime_wrapper = _create_runtime_wrapper
    logger.warning(
        "TPU_HOST_AOT_LEAN_EPILOGUE=%d on: AOT input mutations written back with "
        "one %s per call after each graph's first call.",
        mode,
        "_foreach_copy_" if use_foreach else "copy_ loop",
    )


# --- TPU_HOST_SPLIT_DIRECT_CALL ---------------------------------------------


def split_direct_plan(split_gm: torch.fx.GraphModule):
    """(executable, input_index or None, unwrap, output_plan, output_type) for a
    split graph that is placeholders -> one compiled submodule -> getitems, else
    None. output_plan is an int n for "getitem 0..n-1 in order", else a tuple of
    (kind, value): 0 None, 1 a placeholder, 2 an output of the submodule, 3 the
    submodule's whole result."""
    from torch_tpu._internal.compile import split_compiler as sc

    placeholders: dict[Any, int] = {}
    call = output = None
    for node in split_gm.graph.nodes:
        if node.op == "placeholder":
            placeholders[node] = len(placeholders)
        elif node.op == "call_module":
            if call is not None:
                return None
            call = node
        elif node.op == "call_function":
            if not (
                node.target is operator.getitem
                and len(node.args) == 2
                and node.args[0] is call
                and isinstance(node.args[1], int)
                and not node.kwargs
            ):
                return None
        elif node.op == "output":
            output = node
        else:
            return None
    if call is None or output is None or call.kwargs:
        return None
    if not all(a in placeholders for a in call.args):
        return None
    sub: Any = split_gm._modules.get(call.target)
    if (
        sub is None
        or not isinstance(sub, sc._WrapperModule)
        or sub._forward_hooks
        or sub._forward_pre_hooks
    ):
        return None
    outs = output.args[0]
    out_type = type(outs)
    if out_type not in (tuple, list):
        return None
    plan: list[tuple[int, int | None]] = []
    for o in outs:
        if o is None:
            plan.append((0, None))
        elif o in placeholders:
            plan.append((1, placeholders[o]))
        elif o is call:
            plan.append((3, None))
        elif isinstance(o, torch.fx.Node) and o.op == "call_function":
            plan.append((2, o.args[1]))
        else:
            return None
    in_idx = tuple(placeholders[a] for a in call.args)
    if in_idx == tuple(range(len(placeholders))):
        in_idx = None
    out_plan: Any = tuple(plan)
    if out_plan == tuple((2, k) for k in range(len(plan))):
        out_plan = len(plan)
    return sub.submod, in_idx, sub.unwrap_singleton_tuple, out_plan, out_type


def _direct_call(plan, args):
    fn, in_idx, unwrap, out_plan, out_type = plan
    res = fn(*args) if in_idx is None else fn(*[args[i] for i in in_idx])
    if unwrap and isinstance(res, (tuple, list)):
        res = res[0]
    if type(out_plan) is int:
        res = res if len(res) == out_plan else res[:out_plan]
        return list(res) if out_type is list else tuple(res)
    outs = [
        res[v] if k == 2 else args[v] if k == 1 else res if k == 3 else None
        for k, v in out_plan
    ]
    return outs if out_type is list else tuple(outs)


def install_split_direct_call(enabled: bool | None = None) -> None:
    if enabled is None:
        from vllm_torchtpu import envs

        enabled = bool(envs.TPU_HOST_SPLIT_DIRECT_CALL)
    if not enabled:
        return
    from torch_tpu._internal.compile import split_compiler as sc

    cls = sc._SplitCompiledExecutable
    if cls.__call__.__dict__.get("_tpu_split_direct", False):
        return
    original = cls.__call__
    seen = [0]

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        plan = self.__dict__.get("_tpu_direct_plan", False)
        if plan is False:
            plan = split_direct_plan(self._split_gm)
            self.__dict__["_tpu_direct_plan"] = plan
            if plan is not None:
                seen[0] += 1
                logger.info(
                    "TPU_HOST_SPLIT_DIRECT_CALL: direct call #%d of a one-partition "
                    "split executable (%s inputs, outputs %s).",
                    seen[0],
                    "all" if plan[1] is None else len(plan[1]),
                    plan[3] if type(plan[3]) is int else len(plan[3]),
                )
        if plan is None or kwargs or self.recompile_fn is not None:
            return original(self, *args, **kwargs)
        call_args: Any = (
            args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else args
        )
        return _direct_call(plan, call_args)

    __call__.__dict__["_tpu_split_direct"] = True
    __call__.__dict__["_tpu_original"] = original
    cls.__call__ = __call__
    logger.warning(
        "TPU_HOST_SPLIT_DIRECT_CALL=1 on: one-partition split executables are "
        "called without their FX forward."
    )
