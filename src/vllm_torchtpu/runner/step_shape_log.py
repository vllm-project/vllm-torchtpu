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
"""Per-step batch shapes and start times, written by one rank to a TSV file.

Enabled by TPU_STEP_SHAPE_LOG=<directory>. Each execute_model call with
scheduled tokens appends one row: the host monotonic and wall-clock times at
the call, the request count, scheduled, speculative and prompt tokens, the
number of requests still in their prompt, and the context lengths (tokens
computed before the step) as min/p50/max/sum plus a bucket histogram. The step time
is the start-to-start interval of consecutive rows.
"""

from __future__ import annotations

import os
import time

import numpy as np

from vllm_torchtpu import envs

# Context-length bucket upper bounds (tokens); the last bucket is open.
_CTX_EDGES = (2048, 4096, 8192, 16384, 32768, 65536)

_HEADER = (
    "t_mono\tt_wall\tstep\treqs\ttokens\tspec_tokens\tprompt_tokens\tprompt_reqs"
    "\tctx_min\tctx_p50\tctx_max\tctx_sum\tctx_hist\n"
)


class StepShapeLog:
    """Append one row per model step on the logging rank."""

    # Every row reaches the file at once, so the rows before a hang survive
    # the worker being killed.
    FLUSH_EVERY = 1

    def __init__(self, rank: int) -> None:
        directory = envs.TPU_STEP_SHAPE_LOG
        log_rank = envs.TPU_STEP_SHAPE_LOG_RANK
        self._file = None
        self._rows = 0
        if not directory or rank != log_rank:
            return
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"step_shapes_rank{rank}_{os.getpid()}.tsv")
        self._file = open(path, "w", buffering=1 << 20)  # noqa: SIM115
        self._file.write(_HEADER)

    @property
    def enabled(self) -> bool:
        return self._file is not None

    def record(self, scheduler_output, input_batch) -> None:
        if self._file is None:
            return
        t = time.monotonic()
        t_wall = time.time()
        spec = scheduler_output.scheduled_spec_decode_tokens
        req_to_index = input_batch.req_id_to_index
        num_computed = input_batch.num_computed_tokens_cpu
        num_prompt = input_batch.num_prompt_tokens
        ctx = []
        spec_tokens = 0
        prompt_tokens = 0
        prompt_reqs = 0
        for req_id, n in scheduler_output.num_scheduled_tokens.items():
            idx = req_to_index[req_id]
            c = int(num_computed[idx])
            p = int(num_prompt[idx])
            ctx.append(c)
            spec_tokens += len(spec.get(req_id, ()))
            if c < p:
                prompt_reqs += 1
                prompt_tokens += min(n, p - c)
        arr = np.asarray(ctx, dtype=np.int64)
        hist = np.bincount(
            np.searchsorted(_CTX_EDGES, arr, side="right"),
            minlength=len(_CTX_EDGES) + 1,
        )
        self._file.write(
            f"{t:.6f}\t{t_wall:.3f}\t{self._rows}\t{len(ctx)}"
            f"\t{scheduler_output.total_num_scheduled_tokens}\t{spec_tokens}"
            f"\t{prompt_tokens}\t{prompt_reqs}\t{int(arr.min())}"
            f"\t{int(np.median(arr))}\t{int(arr.max())}\t{int(arr.sum())}"
            f"\t{','.join(str(int(h)) for h in hist)}\n"
        )
        self._rows += 1
        if self._rows % self.FLUSH_EVERY == 0:
            self._file.flush()
