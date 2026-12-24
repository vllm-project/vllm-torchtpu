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
"""Observe full MTP5 verification steps without changing scheduling decisions."""

import os
import sys

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class VerifyScheduler(AsyncScheduler):
    _full_steps = 0

    def update_from_output(self, scheduler_output, model_runner_output):
        rows = scheduler_output.num_scheduled_tokens
        drafts = scheduler_output.scheduled_spec_decode_tokens
        full = (
            len(rows) == 8
            and all(n == 6 for n in rows.values())
            and all(len(drafts.get(key, ())) == 5 for key in rows)
        )
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        if full:
            counts = [
                len(item.new_token_ids)
                for batch in outputs.values()
                for item in batch.outputs
                if item.request_id in rows and item.new_token_ids
            ]
            self._full_steps += 1
            # Standalone script loggers can inherit WARNING in engine workers.
            # Sample long runs so diagnostics do not dominate the step time.
            if self._full_steps == 1 or self._full_steps % 100 == 0:
                sys.stdout.write(
                    f"GLM Loop verify rows=48 pid={os.getpid()} "
                    f"full_steps={self._full_steps} returned={counts}\n"
                )
                sys.stdout.flush()
        return outputs
