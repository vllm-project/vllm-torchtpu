# SPDX-License-Identifier: Apache-2.0
"""Profile a window of serving steps without an API call (TPU_AUTO_PROFILE_*).

The standard trace starts and stops through the server's /start_profile and
/stop_profile endpoints, which a benchmark harness has to call at the right
moment. A disaggregated run often has no hook for that. With
TPU_AUTO_PROFILE_START_STEP=N (N > 0) each worker starts the same trace
itself just before its N-th non-empty step and stops it before step
N + TPU_AUTO_PROFILE_NUM_STEPS, once per process. Workers of one engine run
the same steps in lockstep, so their windows line up without coordination.

Traces go to the profiler directory the server was configured with, or to
TPU_AUTO_PROFILE_DIR (environment variables in it are expanded, so
"${CDK_OUTPUT_DIR}/xprof" works from a launch script that passes it
literally). A failure to start or stop logs a warning and turns the window
off; it never fails the step.
"""

from __future__ import annotations

from collections.abc import Callable

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


class AutoProfileWindow:
    """Counts non-empty steps and starts / stops a trace around a window."""

    def __init__(
        self,
        start_step: int,
        num_steps: int,
        start: Callable[[], None],
        stop: Callable[[], None],
    ) -> None:
        if start_step <= 0 or num_steps <= 0:
            raise ValueError(
                f"start_step ({start_step}) and num_steps ({num_steps}) must be > 0"
            )
        self.start_step = start_step
        self.stop_step = start_step + num_steps
        self._start = start
        self._stop = stop
        self.steps = 0
        self.active = False
        self.done = False

    def before_step(self, num_scheduled_tokens: int) -> None:
        """Call before running a step that schedules `num_scheduled_tokens`."""
        if self.done or num_scheduled_tokens <= 0:
            return
        self.steps += 1
        try:
            if not self.active and self.steps == self.start_step:
                logger.info(
                    "Auto profile: starting a trace before step %d (%d steps)",
                    self.steps,
                    self.stop_step - self.start_step,
                )
                self._start()
                self.active = True
            elif self.active and self.steps == self.stop_step:
                self.active = False
                self.done = True
                self._stop()
                logger.info(
                    "Auto profile: stopped the trace before step %d", self.steps
                )
        except Exception as e:  # profiling only: never fail the step
            self.active = False
            self.done = True
            logger.warning("Auto profile: disabled after an error (%s)", e)
