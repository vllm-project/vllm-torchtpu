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
"""Skip the per-call Dynamo guard check of a freshly AOT-compiled model when
vLLM does not evaluate guards.

vLLM already disables it for an AOT artifact loaded from the cache
(`decorators._try_load_aot_compiled_fn`, when
`dynamic_shapes_config.evaluate_guards` is off), but not for the one it has
just compiled, which then binds the forward's arguments with
`inspect.Signature.bind` and runs the guard manager on every call (host
work per backbone launch). Guards are not evaluated for the cached artifact
either, so skipping them here changes nothing but that work. An end-to-end
A/B (Qwen3.8-Flash c32, cold compile cache) showed no measurable difference
in warmup time or served throughput.
"""

import functools
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def patch_aot_guard_skip() -> None:
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper

    if getattr(TorchCompileWithNoGuardsWrapper.aot_compile, "_tpu_guard_skip", False):
        return
    original = TorchCompileWithNoGuardsWrapper.aot_compile

    @functools.wraps(original)
    def aot_compile(self, *args, **kwargs):
        compiled = original(self, *args, **kwargs)
        # The same check vLLM applies to a cached artifact
        # (`decorators._try_load_aot_compiled_fn`).
        if not self.compilation_config.dynamic_shapes_config.evaluate_guards:
            compiled.disable_guard_check()
        return compiled

    aot_compile.__dict__["_tpu_guard_skip"] = True
    TorchCompileWithNoGuardsWrapper.aot_compile = aot_compile
    logger.info("AOT-compiled models skip the per-call guard check")


# TPU_AOT_SKIP_GUARD_CHECK: the runner's own switch. It also switches off the
# functions compiled before install() and records them in FNS.

FNS: list[Any] = []
_installed = False


def guards_dropped(compilation_config: Any) -> bool:
    """Whether vLLM compiled with every guard filtered out."""
    from vllm.config import CompilationMode

    return not compilation_config.dynamic_shapes_config.evaluate_guards and (
        compilation_config.mode != CompilationMode.STOCK_TORCH_COMPILE
    )


def disable(fn: Any) -> bool:
    if fn is None or not hasattr(fn, "disable_guard_check"):
        return False
    fn.disable_guard_check()
    if all(f is not fn for f in FNS):
        FNS.append(fn)
    return True


def install() -> bool:
    """Idempotent. True if the wrapper is patched."""
    global _installed
    if _installed:
        return True
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper as W

    original = W.aot_compile

    def aot_compile(self, *args: Any, **kwargs: Any) -> Any:
        fn = original(self, *args, **kwargs)
        if guards_dropped(self.vllm_config.compilation_config) and disable(fn):
            logger.info(
                "TPU_AOT_SKIP_GUARD_CHECK: guard check off for %s",
                type(self).__name__,
            )
        return fn

    aot_compile._h5b_original = original  # type: ignore[attr-defined]
    W.aot_compile = aot_compile
    _installed = True
    return True
