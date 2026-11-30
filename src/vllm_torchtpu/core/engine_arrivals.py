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
"""Keeps request arrivals from holding the decode engine core's step loop.

The engine core's input thread builds every arriving request (``Request``
construction and prefix block hashing, ~40 us per 512-token block under the
GIL) while the main thread waits for a step's output. That wait reads every
worker's response and releases the GIL on each read; while the input thread
hashes, each re-acquire costs a whole switch interval (5 ms), so a long prompt
holds the next step's launch for about its whole preprocessing.

Two switches, both off by default, applied in decode and aggregate engine cores
when the core is built:

* ``K3_ENGINE_SWITCH_INTERVAL_US``: the engine-core process's
  ``sys.setswitchinterval``, in microseconds.
* ``K3_PREPROCESS_YIELD_BLOCKS``: any thread but the step loop's sleeps
  ``YIELD_S`` before every N-th block hash, which frees the GIL for the step
  loop. The hashes are unchanged.
"""

import functools
import itertools
import os
import sys
import threading
import time
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

YIELD_S = 1e-4


def _count(name: str) -> int:
    value = os.environ.get(name, "")
    try:
        count = int(value or 0)
    except ValueError:
        logger.warning("%s=%r is not an integer; ignored", name, value)
        return 0
    return max(count, 0)


SWITCH_INTERVAL_US = _count("K3_ENGINE_SWITCH_INTERVAL_US")
YIELD_BLOCKS = _count("K3_PREPROCESS_YIELD_BLOCKS")


def install() -> None:
    """Engine patch (every process; see ``patch_registry``): with a switch set,
    an engine core built afterwards applies it. Off: nothing is patched."""
    if not (SWITCH_INTERVAL_US or YIELD_BLOCKS):
        return
    from vllm.v1.engine.core import EngineCore

    original = EngineCore.__init__
    if getattr(original, "_k3_arrivals_patch", False):
        return

    @functools.wraps(original)
    def __init__(self, vllm_config, *args, **kwargs):
        original(self, vllm_config, *args, **kwargs)
        apply(vllm_config)

    __init__._k3_arrivals_patch = True  # type: ignore[attr-defined]
    EngineCore.__init__ = __init__


def apply(vllm_config: Any) -> None:
    """Applies the set switches in this process if it is a decode or aggregate
    engine core; the calling thread is the step loop's."""
    from vllm_torchtpu.megakernel import backend

    role = backend.role(vllm_config)
    if role not in ("decode", "aggregate"):
        return
    if SWITCH_INTERVAL_US:
        # CPython truncates to whole microseconds: 200 * 1e-6 would read 199.
        sys.setswitchinterval((SWITCH_INTERVAL_US + 0.5) * 1e-6)
    if YIELD_BLOCKS:
        yield_between_block_hashes(YIELD_BLOCKS)
    logger.info(
        "K3 arrivals: %s engine core, switch interval %.0f us, input thread "
        "yields every %s block hashes",
        role,
        sys.getswitchinterval() * 1e6,
        YIELD_BLOCKS or "-",
    )


def yield_between_block_hashes(every: int) -> None:
    """Off the calling thread, sleeps ``YIELD_S`` before every ``every``-th
    ``hash_block_tokens`` call (the block hasher looks it up per block)."""
    from vllm.v1.core import kv_cache_utils

    original = kv_cache_utils.hash_block_tokens
    if getattr(original, "_k3_yield_every", None):
        return
    step_loop = threading.current_thread()
    calls = itertools.count(1)

    @functools.wraps(original)
    def hash_block_tokens(*args, **kwargs):
        if threading.current_thread() is not step_loop and next(calls) % every == 0:
            time.sleep(YIELD_S)
        return original(*args, **kwargs)

    hash_block_tokens._k3_yield_every = every  # type: ignore[attr-defined]
    kv_cache_utils.hash_block_tokens = hash_block_tokens
