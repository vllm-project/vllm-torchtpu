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
"""Record unprofiled output steps from the normal asynchronous decode scheduler."""

import json
import os
import time
from pathlib import Path

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class RecordingScheduler(AsyncScheduler):
    def update_from_output(self, scheduler_output, model_runner_output):
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        timestamp = time.time_ns()
        rows = {
            item.request_id: len(item.new_token_ids)
            for batch in outputs.values()
            for item in batch.outputs
            if item.new_token_ids and "glm52-90k-c128-measure-" in item.request_id
        }
        if rows:
            host = Path(os.environ["RESULT_DIR"]) / f"host-{os.environ['HOST_RANK']}"
            with (host / f"steps-{os.getpid()}.jsonl").open("a") as stream:
                print(
                    json.dumps(
                        [timestamp, rows, scheduler_output.total_num_scheduled_tokens]
                    ),
                    file=stream,
                )
        return outputs
