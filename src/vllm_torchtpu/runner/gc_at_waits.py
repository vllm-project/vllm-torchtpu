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
"""Run due young-generation GC passes while the main thread waits.

Opt in with ``--additional-config '{"tpu_gc_at_waits": true}'``.
Runs generation 0 (or generation 1 when its count is one short of its
threshold) on the main thread during ``SpinCondition.wait``,
``FutureWrapper.wait_briefly``, and pending ``AsyncTPUCopyState.wait``.
"""

import gc
import threading
from typing import TYPE_CHECKING, Any, cast

from vllm_torchtpu import additional_config_flags
from vllm_torchtpu.core import spin_wait
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

ENABLED = False
_PATCH_FLAG = "_tpu_gc_at_waits_patch"
_MAIN = threading.main_thread()
# Collections run here, by generation.
counts = [0, 0, 0]


def _due_generation() -> int | None:
    """Returns the young generation due for collection on the main thread, or None."""
    if not gc.isenabled() or threading.current_thread() is not _MAIN:
        return None
    c0, c1, c2 = gc.get_count()
    t0, t1, t2 = gc.get_threshold()
    if t0 == 0 or c0 < t0 // 2:
        return None
    if c1 + 1 >= t1:
        # Yield once per gen-1 cycle (c1 + 1 == max(t1, 1)) when gen-2 is also
        # due so CPython's next gen-0 overflow evaluates its native gen-2
        # heuristic, while keeping gen-1 passes at waits if CPython defers
        # gen-2 (e.g. after freeze_gc_heap()).
        if c2 + 1 >= t2 and c1 + 1 == max(t1, 1):
            return None
        return 1
    return 0


def collect_due() -> None:
    """Runs the next due young-generation collection on the main thread."""
    generation = _due_generation()
    if generation is None:
        return
    gc.collect(generation)
    counts[generation] += 1


def event_pending(event) -> bool:
    """Whether a torch.tpu.Event has not completed."""
    return not event.query()


def collect_if_pending(event) -> None:
    """Runs a due young collection on the main thread if ``event`` is pending."""
    if not ENABLED or _due_generation() is None:
        return
    if event_pending(event):
        collect_due()


def _wrap_method(cls: type, attr: str, wrapper_fn) -> bool:
    orig = getattr(cls, attr)
    if getattr(orig, _PATCH_FLAG, False):
        return False
    wrapped = wrapper_fn(orig)
    setattr(wrapped, _PATCH_FLAG, True)
    cast(Any, wrapped).__wrapped__ = orig
    setattr(cls, attr, wrapped)
    return True


def _on_spin_wait(_cond: Any) -> None:
    if ENABLED:
        collect_due()


def patch_gc_at_waits(vllm_config: "VllmConfig | None" = None) -> bool:
    """Installs wait-boundary young-GC hooks when ``tpu_gc_at_waits`` is enabled.

    Returns ``False`` so ``patch_registry.apply`` re-evaluates the flag for
    subsequent ``VllmConfig`` instances in the same or forked process.
    """
    global ENABLED
    if vllm_config is not None:
        ENABLED = additional_config_flags.gc_at_waits_enabled(vllm_config)
    if not ENABLED:
        return False

    from vllm.v1.executor.multiproc_executor import FutureWrapper

    def _make_wait_briefly(orig_wait_briefly):
        def wait_briefly(self, pending, deadline):
            if ENABLED:
                collect_due()
            return orig_wait_briefly(self, pending, deadline)

        return wait_briefly

    was_registered = _on_spin_wait in spin_wait._WAIT_HOOKS
    spin_wait.register_wait_hooks(on_wait=_on_spin_wait, spin_until_readable=False)
    spin_installed = spin_wait.ensure_spin_condition_installed()
    patched_future = _wrap_method(FutureWrapper, "wait_briefly", _make_wait_briefly)
    if (not was_registered and spin_installed) or patched_future:
        logger.info(
            "tpu_gc_at_waits=True: due young-generation collections run at "
            "wait boundaries"
        )
    return False
