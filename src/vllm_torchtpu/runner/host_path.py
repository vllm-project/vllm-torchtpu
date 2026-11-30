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
"""Host critical-path helpers for the serving decode loop."""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


_SKIP_GUARD_RECOMPILE_MSG = "Recompilation triggered with skip_guard_eval_unsafe"
# Calls that cache-missed under the stance and were retried without it.
recompile_fallbacks = 0


def _missed_at_own_frame(exc: BaseException, wrapper_code) -> bool:
    """True if the cache miss was raised entering the wrapped function's own frame.

    Dynamo raises the stance error from the frame-evaluation hook before the
    frame runs, so when the missing frame is the compiled function itself the
    traceback ends in `compile_wrapper` and nothing has executed: the call can
    be retried. A miss in a nested frame (a resume frame after a graph break)
    ends deeper, after part of the function already ran, and is re-raised.
    """
    tb = exc.__traceback__
    last = None
    while tb is not None:
        last = tb
        tb = tb.tb_next
    return last is not None and last.tb_frame.f_code is wrapper_code


def install_skip_guard_recompile_fallback() -> None:
    """Retry a stance cache miss once without the stance instead of raising.

    `skip_guard_eval_unsafe` makes any later recompile raise. A served run
    that meets a shape after arming (j-b0c46c2a: `_substitute_placeholder_token`
    at a token bucket not seen in the first 2000 steps) then dies. This wraps
    every `torch.compile`d callable created after the call: when the wrapped
    function's own frame cache-misses under the stance, it runs that one call
    with the stance off (Dynamo compiles the new entry) and keeps the stance
    for the rest. Must run before the decorated modules are imported.
    """
    import functools

    from torch._dynamo import eval_frame

    ctx_cls = eval_frame._TorchDynamoContext
    if getattr(ctx_cls, "_tpu_skip_guard_fallback", False):
        return
    orig_call = ctx_cls.__call__

    def __call__(self, fn):
        wrapped = orig_call(self, fn)
        if isinstance(wrapped, torch.nn.Module) or not callable(wrapped):
            return wrapped
        code = getattr(wrapped, "__code__", None)
        if code is None:
            return wrapped

        @functools.wraps(wrapped)
        def fallback(*args, **kwargs):
            global recompile_fallbacks
            try:
                return wrapped(*args, **kwargs)
            except RuntimeError as exc:
                if _SKIP_GUARD_RECOMPILE_MSG not in str(exc) or not (
                    _missed_at_own_frame(exc, code)
                ):
                    raise
            with torch.compiler.set_stance("default", skip_guard_eval_unsafe=False):
                result = wrapped(*args, **kwargs)
            recompile_fallbacks += 1
            logger.warning(
                "TPU_HOST_SKIP_GUARD_EVAL_AFTER_STEPS: %s cache-missed under "
                "skip_guard_eval_unsafe; compiled it with the stance off "
                "(fallback #%d).",
                getattr(fn, "__qualname__", fn),
                recompile_fallbacks,
            )
            return result

        return fallback

    ctx_cls.__call__ = __call__
    ctx_cls._tpu_skip_guard_fallback = True


def _dynamo_graph_count() -> int:
    from torch._dynamo.utils import counters

    return int(counters["stats"]["unique_graphs"])


class GuardEvalSkipper:
    """Arms Dynamo's `skip_guard_eval_unsafe` stance once the runner is warm.

    Every `torch.compile`d call in a decode cycle (sampler, verify, drafter
    inputs, glue) first runs Dynamo's cache lookup, which evaluates the
    entry's full guard set. Under the stance Dynamo runs only the guards that
    ever told its cache entries apart. That is only correct when no new
    specialization appears afterwards, so the stance is armed after
    `quiet_steps` consecutive steps without a new Dynamo graph. A recompile
    after arming raises in Dynamo rather than compiling.
    """

    def __init__(self, quiet_steps: int):
        self.quiet_steps = int(quiet_steps)
        self.armed = False
        self._graphs = -1
        self._quiet = 0

    @property
    def pending(self) -> bool:
        return self.quiet_steps > 0 and not self.armed

    def step(self) -> bool:
        """Count one runner step; returns True on the step that arms."""
        if not self.pending:
            return False
        graphs = _dynamo_graph_count()
        if graphs != self._graphs:
            self._graphs = graphs
            self._quiet = 0
            return False
        self._quiet += 1
        if self._quiet < self.quiet_steps:
            return False
        torch.compiler.set_stance("default", skip_guard_eval_unsafe=True)
        self.armed = True
        logger.info(
            "TPU_HOST_SKIP_GUARD_EVAL_AFTER_STEPS=%d: no new Dynamo graph for "
            "%d steps (%d graphs); skip_guard_eval_unsafe stance armed.",
            self.quiet_steps,
            self._quiet,
            graphs,
        )
        return True

    def disarm(self) -> None:
        if self.armed:
            torch.compiler.set_stance("default", skip_guard_eval_unsafe=False)
            self.armed = False
            self._quiet = 0


# --- TPU_HOST_KEEP_INPUT_MUTATIONS ------------------------------------------
#
# torch_tpu's backend runs AOTAutograd with keep_inference_input_mutations=False:
# a compiled graph returns the new value of every input it writes (the MiniMax
# forward writes 60 kv caches + 60 index caches), and AOT's runtime epilogue
# then runs one eager `inp.copy_(new)` per written input on the host after the
# executable returns (120 host copy_ dispatches per decode forward). With 1 the
# copies stay in the graph as `aten.copy_(placeholder, new)`. With 2 those
# placeholders are also passed to torch_tpu's StaticCompiler as donated inputs
# (its make_fx in-place path), so the executable may update them in place.


def mutated_placeholder_indices(gm: torch.fx.GraphModule) -> list[int]:
    """Placeholder positions that the graph overwrites with `aten.copy_`."""
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    index = {n: i for i, n in enumerate(placeholders)}
    out = set()
    for node in gm.graph.nodes:
        if (
            node.op == "call_function"
            and node.target is torch.ops.aten.copy_.default
            and node.args[0] in index
        ):
            out.add(index[node.args[0]])
    return sorted(out)


def keep_input_mutations_aot_autograd(aot_autograd_fn):
    """Wraps `aot_autograd(**kwargs)` to keep inference input mutations."""

    def aot_autograd_keep(**kwargs):
        kwargs["keep_inference_input_mutations"] = True
        return aot_autograd_fn(**kwargs)

    aot_autograd_keep._tpu_keep_input_mutations = True
    return aot_autograd_keep


def install_keep_input_mutations(mode: int | None = None) -> None:
    """Patch torch_tpu's TpuBackend per TPU_HOST_KEEP_INPUT_MUTATIONS."""
    if mode is None:
        from vllm_torchtpu import envs

        mode = int(envs.TPU_HOST_KEEP_INPUT_MUTATIONS)
    if mode <= 0:
        return
    from torch_tpu._internal.compile import _backend, compiler

    if not getattr(_backend.aot_autograd, "_tpu_keep_input_mutations", False):
        _backend.aot_autograd = keep_input_mutations_aot_autograd(
            _backend.aot_autograd
        )
    if mode >= 2 and not getattr(
        compiler.StaticCompiler.__call__, "_tpu_donate_mutated", False
    ):
        original_call = compiler.StaticCompiler.__call__

        def call_donating(self, graph_module, example_inputs, *args, **kwargs):
            if kwargs.get("donated_inputs") is None and len(args) < 5:
                donated = mutated_placeholder_indices(graph_module)
                if donated:
                    kwargs["donated_inputs"] = donated
            return original_call(self, graph_module, example_inputs, *args, **kwargs)

        call_donating._tpu_donate_mutated = True
        compiler.StaticCompiler.__call__ = call_donating
    logger.warning(
        "TPU_HOST_KEEP_INPUT_MUTATIONS=%d: TpuBackend patched. On the pinned "
        "torch_tpu the in-graph cache writes are lost (exos j-d93796de); "
        "outputs will be wrong.",
        mode,
    )
