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
"""Host-side trims for batch-1 decode.

At decode batch 1 the worker does per-step Python work between device
programs. The trims below remove some of it; that shortens a step only where
the step waits on that work. None changes what the device computes.

**One runtime rule** turns them on: the engine decodes (it is not a pure KV
producer) and its ``max_num_seqs`` is 1 (:func:`rule`). The worker applies it
with :func:`configure` when the runner is built:

* the cached forward context (``runner.fast_forward_context``);
* the KV connector's stats polled every :data:`CONN_STATS_EVERY_ON` steps
  instead of every step, and on every step that finishes a transfer or a
  request;
* after warm-up, ``vllm_torchtpu.envs``' own cache (``enable_envs_cache``), so
  the KV connector's per-step transport checks, and every other read of an
  ``envs`` variable, reuse the value read then (:func:`after_warm_up`).

**Process-wide settings** are separate, because they change the interpreter
for every thread of the process. They come from
``additional_config["tpu_runner"]`` (``runner.runner_options``), both off by
default, and are a documented trade-off:

* ``switch_interval_us``: ``sys.setswitchinterval`` in microseconds instead of
  Python's 5 ms, so a background thread (output, connector or submit thread)
  cannot hold the GIL for long while the step loop waits on it;
* ``gc_gen0_threshold``: Python's generation-0 garbage-collection threshold
  instead of its default, so cyclic GC runs rarely in the decode loop.
  Objects created after warm-up are collected less often.

The worker applies them once, after warm-up (:func:`after_warm_up`, which
``TPUWorker.compile_or_warm_up_model`` calls right after vLLM's
``freeze_gc_heap()``), so they apply in the worker's process only: when the
workers run in their own processes (TP > 1), the engine-core process keeps
Python's defaults.
"""

from __future__ import annotations

import gc
import os
import sys
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import fast_forward_context, runner_options

logger = init_logger(__name__)

CONN_STATS_EVERY_ON = 16
"""Under the rule, the KV connector's stats are polled every this many decode
steps, and on each step that finishes a transfer or a request."""

# Set by configure(); off until a runner applies the rule.
ENABLED = False
"""Whether the batch-1 rule holds for this process's engine."""
CONN_STATS_EVERY = 1


def rule(vllm_config: Any) -> bool:
    """Whether the batch-1 host trims apply to this engine: it decodes (it is
    not a pure KV producer) and its ``max_num_seqs`` is 1."""
    if vllm_config.scheduler_config.max_num_seqs != 1:
        return False
    kv = vllm_config.kv_transfer_config
    if kv is None:
        return True
    return not (kv.is_kv_producer and not kv.is_kv_consumer)


def configure(vllm_config: Any) -> None:
    """Apply the batch-1 rule to this process. Called when the runner is
    built, before any step runs."""
    global ENABLED, CONN_STATS_EVERY
    enabled = rule(vllm_config)
    ENABLED = enabled
    CONN_STATS_EVERY = CONN_STATS_EVERY_ON if enabled else 1
    fast_forward_context.set_enabled(enabled)
    logger.info(
        "Batch-1 host trims: %s (max_num_seqs=%s)",
        "on" if enabled else "off",
        vllm_config.scheduler_config.max_num_seqs,
    )


def apply_process_settings(vllm_config: Any) -> None:
    """Apply the process-wide ``tpu_runner`` settings to this process, and
    nothing else: ``switch_interval_us`` and ``gc_gen0_threshold``, each left
    at Python's own value when 0."""
    options = runner_options.get(vllm_config)
    if options.switch_interval_us > 0:
        sys.setswitchinterval(options.switch_interval_us / 1e6)
    if options.gc_gen0_threshold > 0:
        _, gen1, gen2 = gc.get_threshold()
        gc.set_threshold(options.gc_gen0_threshold, gen1, gen2)
    if options.switch_interval_us > 0 or options.gc_gen0_threshold > 0:
        logger.info(
            "tpu_runner process settings: switch_interval_us=%d "
            "gc_gen0_threshold=%d (pid %d)",
            options.switch_interval_us,
            options.gc_gen0_threshold,
            os.getpid(),
        )


def after_warm_up(vllm_config: Any) -> None:
    """The worker's call once warm-up is done, right after vLLM's
    ``freeze_gc_heap()`` (``TPUWorker.compile_or_warm_up_model``): applies
    the process-wide settings and, under the batch-1 rule, turns on
    ``vllm_torchtpu.envs``' cache. vLLM caches its own ``envs`` at the same
    point of start-up, on the same assumption: no environment variable
    changes after it."""
    apply_process_settings(vllm_config)
    if rule(vllm_config) and not hasattr(envs.__getattr__, "cache_info"):
        # enable_envs_cache() wraps the module's __getattr__ in
        # functools.cache (once is enough for the process), then reads every
        # variable. A malformed value of one this engine never reads must not
        # stop it here: the wrapper is already in place, and that variable
        # still raises when it is read, as it did before.
        try:
            envs.enable_envs_cache()
        except ValueError as e:
            logger.warning(
                "Batch-1 host trims: vllm_torchtpu.envs cache on, but a "
                "variable did not parse at warm-up (it raises when read): %s",
                e,
            )
        else:
            logger.info("Batch-1 host trims: vllm_torchtpu.envs values cached")
