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
"""Options of the TPU model runner, from ``additional_config["tpu_runner"]``.

    --additional-config '{"tpu_runner": {"stage_timing": false}}'

The options only steer the host (telemetry and process-wide interpreter
settings) and never change a compiled program, so the section stays out of
the compile-cache key
(``HASH_IGNORED_ADDITIONAL_CONFIG_KEYS``). Parse once at init with :func:`get`.
Each worker applies the process-wide settings once, after warm-up, with
:func:`apply_process_settings`.
"""

import gc
import os
import sys
from dataclasses import dataclass
from typing import Any

from vllm_torchtpu import config_section
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

SECTION = "tpu_runner"

GC_THRESHOLD_MAX = 2**31 - 1
"""The largest ``gc_gen0_threshold``: ``gc.set_threshold`` takes a C ``int``
and raises ``OverflowError`` above it, which would stop each worker after
warm-up instead of at startup."""

SWITCH_INTERVAL_US_MAX = 2**63 - 1536
"""The largest ``switch_interval_us`` (about 292,000 years).
``sys.setswitchinterval`` stores ``1e6 * seconds`` as a C ``unsigned long``,
and the GIL's timed wait reads that count of microseconds as a signed 64-bit
one, so from 2**63 on the wait ends at once: the interval is in effect zero
(from 2**64 on it also reads back as 0). This is the largest whole number of
microseconds whose ``us / 1e6`` is stored below 2**63."""


@dataclass(frozen=True)
class RunnerOptions:
    stage_timing: bool = True
    """Record each step's per-stage device and host timings
    (``RunnerStageTiming``) for the KV connector's transfer statistics. It takes
    effect only when the KV connector has a ``TpuKVConnectorStats`` sink
    (``TPUConnector`` or ``TPURaidenConnector``, alone or inside a
    multi-connector), because nothing else reads the timings. On by default, so
    those connectors' statistics are unchanged; set it to false to save the
    per-stage event records, which cost about 0.4-0.5 ms per decode step at
    batch 1-2 under P/D."""

    gc_gen0_threshold: int = 0
    """Python's generation-0 garbage-collection threshold
    (``gc.set_threshold``), set in each worker after warm-up, right after
    vLLM's ``freeze_gc_heap()`` has frozen the warmed heap, so the cyclic GC
    runs rarely in the decode loop (:func:`apply_process_settings`). 0 keeps
    Python's default; at most :data:`GC_THRESHOLD_MAX`. A trade-off for
    small-batch decode, off by default: it applies to every thread of the
    process, and objects created after warm-up are collected less often."""

    switch_interval_us: int = 0
    """Python's thread switch interval (``sys.setswitchinterval``) in
    microseconds, so a background thread (output, connector or submit thread)
    cannot hold the GIL for long while the step loop waits on it. 0 keeps
    Python's 5 ms default; at most :data:`SWITCH_INTERVAL_US_MAX`. A
    trade-off for small-batch decode: it applies to every thread of the
    process, and a shorter interval adds switching overhead to busy
    threads."""

    def __post_init__(self) -> None:
        # Here, not in parse(): get() builds the options through
        # config_section without calling parse().
        for name in ("gc_gen0_threshold", "switch_interval_us"):
            value = getattr(self, name)
            if value < 0:
                raise ValueError(
                    f"additional_config.{SECTION}.{name} must be >= 0, got {value}"
                )
        if self.gc_gen0_threshold > GC_THRESHOLD_MAX:
            raise ValueError(
                f"additional_config.{SECTION}.gc_gen0_threshold must be <= "
                f"{GC_THRESHOLD_MAX} (gc.set_threshold takes a C int), got "
                f"{self.gc_gen0_threshold}"
            )
        if self.switch_interval_us > SWITCH_INTERVAL_US_MAX:
            raise ValueError(
                f"additional_config.{SECTION}.switch_interval_us must be <= "
                f"{SWITCH_INTERVAL_US_MAX} (sys.setswitchinterval makes a "
                f"larger value a zero interval), got {self.switch_interval_us}"
            )


def parse(raw: Any) -> RunnerOptions:
    """The ``tpu_runner`` section as options; None gives the defaults.

    Strict: an unknown key, or a value whose type is not exactly the field's
    (``1`` for a bool, say), raises ``ValueError`` (``config_section.parse``).
    """
    return config_section.parse(RunnerOptions, SECTION, raw)


def get(vllm_config: Any) -> RunnerOptions:
    """The engine's runner options."""
    return config_section.get(RunnerOptions, SECTION, vllm_config)


def apply_process_settings(vllm_config: Any) -> None:
    """Apply the process-wide settings, ``switch_interval_us`` and
    ``gc_gen0_threshold``, to this process, and nothing else; each stays at
    Python's own value when 0.

    The worker calls this once warm-up is done, right after vLLM's
    ``freeze_gc_heap()`` (``TPUWorker.compile_or_warm_up_model``), so the
    settings apply in the worker's process only: when the workers run in
    their own processes (TP > 1), the engine-core process keeps Python's
    defaults.
    """
    options = get(vllm_config)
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
