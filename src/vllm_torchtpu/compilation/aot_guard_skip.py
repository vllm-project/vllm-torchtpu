# SPDX-License-Identifier: Apache-2.0
"""Skip the per-call Dynamo guard check of a freshly AOT-compiled model when
vLLM does not evaluate guards (VLLM_TPU_AOT_SKIP_GUARD_CHECK).

vLLM already disables it for an AOT artifact loaded from the cache
(`decorators._try_load_aot_compiled_fn`, when
`dynamic_shapes_config.evaluate_guards` is off), but not for the one it has
just compiled, which then binds the forward's arguments with
`inspect.Signature.bind` and runs the guard manager on every call: ~60 us of
host time per backbone launch on the serving critical path. Guards are not
evaluated for the cached artifact either, so skipping them here changes
nothing but that cost, and allows `DirectExec` (compilation/direct_exec.py)
to skip the decorator and enter bytecode-free snapshots even on cold compiles.
"""

from __future__ import annotations

import functools
import os

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def _rank() -> int:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_rank())
    except Exception:
        pass
    return int(os.environ.get("RANK", "-1") or -1)


def _check_state(fn) -> str:
    return str(getattr(fn, "_guard_check_enabled", "unknown"))


def patch_aot_guard_skip() -> None:
    if not (envs.VLLM_TPU_AOT_SKIP_GUARD_CHECK or getattr(envs, "VLLM_TPU_DIRECT_EXEC_AOT_FIX", False)):
        return
    from vllm.compilation import decorators
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper

    if not getattr(TorchCompileWithNoGuardsWrapper.aot_compile, "_tpu_guard_skip", False):
        original = TorchCompileWithNoGuardsWrapper.aot_compile

        @functools.wraps(original)
        def aot_compile(self, *args, **kwargs):
            compiled = original(self, *args, **kwargs)
            config = getattr(self, "compilation_config", None)
            evaluate = getattr(
                getattr(config, "dynamic_shapes_config", None), "evaluate_guards", True
            )
            if not evaluate and hasattr(compiled, "disable_guard_check"):
                compiled.disable_guard_check()
                state = _check_state(compiled)
                if state == "False":
                    logger.info(
                        "AOT_GUARD_SKIP engaged: rank=%d cls=%s guard_check_enabled=%s",
                        _rank(),
                        type(self).__name__,
                        state,
                    )
                else:
                    logger.info(
                        "AOT_GUARD_SKIP not engaged: rank=%d cls=%s (disable_guard_check "
                        "left guard_check_enabled=%s)",
                        _rank(),
                        type(self).__name__,
                        state,
                    )
            else:
                logger.info(
                    "AOT_GUARD_SKIP not engaged: rank=%d cls=%s (evaluate_guards=%s, "
                    "disable_guard_check=%s)",
                    _rank(),
                    type(self).__name__,
                    evaluate,
                    hasattr(compiled, "disable_guard_check"),
                )
            return compiled

        aot_compile._tpu_guard_skip = True
        TorchCompileWithNoGuardsWrapper.aot_compile = aot_compile

    load = getattr(decorators, "_try_load_aot_compiled_fn", None)
    if load is not None and not getattr(load, "_tpu_guard_skip", False):

        @functools.wraps(load)
        def _try_load_aot_compiled_fn(model, *args, **kwargs):
            loaded = load(model, *args, **kwargs)
            if loaded is not None:
                config = getattr(model, "compilation_config", None)
                evaluate = getattr(
                    getattr(config, "dynamic_shapes_config", None), "evaluate_guards", True
                )
                if (
                    getattr(envs, "VLLM_TPU_DIRECT_EXEC_AOT_FIX", False)
                    and not evaluate
                    and _check_state(loaded) == "True"
                    and hasattr(loaded, "disable_guard_check")
                ):
                    loaded.disable_guard_check()
                logger.info(
                    "AOT_GUARD_SKIP cache-loaded: rank=%d cls=%s guard_check_enabled=%s",
                    _rank(),
                    type(model).__name__,
                    _check_state(loaded),
                )
            return loaded

        _try_load_aot_compiled_fn._tpu_guard_skip = True
        decorators._try_load_aot_compiled_fn = _try_load_aot_compiled_fn
    logger.info("AOT-compiled models skip the per-call guard check")
