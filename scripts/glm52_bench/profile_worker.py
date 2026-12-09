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
"""Arm a bounded steady-state XPlane capture via vLLM's worker extension."""

import json
import os
from pathlib import Path

import torch.distributed as dist
from vllm.distributed import get_dp_group, get_pp_group, get_tp_group

from vllm_torchtpu.utils import synchronize_device


class ProfileWorker:
    def arm_glm_profile(self, case: str):
        settings = {
            "prefill-c16": (8, 4),
            "prefill-c32": (8, 4),
            "decode-90k-c128": (0, 6),
        }
        warmup, capture = settings[case]
        if getattr(self, "_glm_armed", False):
            raise RuntimeError("Previous capture still armed")
        self._glm_armed = True
        self._glm_capture_ok = False
        decode = case == "decode-90k-c128"
        groups = [get_dp_group().cpu_group]
        if decode:
            groups.append(get_tp_group().cpu_group)
        runner = self.model_runner
        original = runner._dp_coordinated_step
        rows = []
        streak = ticks = 0

        def barrier():
            for group in groups:
                dist.barrier(group=group)

        def boundary(*args, **kwargs):
            nonlocal streak, ticks
            result = original(*args, **kwargs)
            if len(rows) == capture:
                synchronize_device()
                barrier()
                self.profile(is_start=False)
                barrier()
                runner._dp_coordinated_step = original
                self._glm_armed = False
                self._glm_capture_ok = all(row["ready"] for row in rows)
                rank = self.profile_rank
                host = (
                    Path(os.environ["RESULT_DIR"]) / f"host-{os.environ['HOST_RANK']}"
                )
                meta = dict(
                    rank=rank,
                    dp=self.vllm_config.parallel_config.data_parallel_rank,
                    pp=get_pp_group().rank_in_group,
                    rows=rows,
                )
                (host / f"{case}-rank{rank}.json").write_text(json.dumps(meta))
                return result
            tokens = (
                args[0]
                if args
                else kwargs.get("local_num_tokens", kwargs.get("num_tokens", 0))
            )
            count = runner.input_batch.num_reqs
            ready = tokens == 1024 and count > 0
            if decode:
                contexts = runner.input_batch.num_computed_tokens_cpu[:count]
                ready = tokens == 48 and count == 8 and min(contexts) >= 90044
            if not rows:
                for group in groups:
                    votes = [None] * dist.get_world_size(group)
                    dist.all_gather_object(votes, bool(ready), group=group)
                    ready = all(votes)
                ticks += 1
                streak = streak + 1 if ready else 0
                if ticks > 500:
                    runner._dp_coordinated_step = original
                    self._glm_armed = False
                    raise RuntimeError(f"No common steady window for {case}")
                if streak <= warmup:
                    return result
                synchronize_device()
                barrier()
                self.profile(
                    is_start=True,
                    profile_prefix=case,
                    profiler_kwargs=dict(
                        host_tracer_level=1,
                        python_tracer_level=0,
                        device_tracer_level=1,
                    ),
                )
                barrier()
            rows.append(dict(tokens=int(tokens), ready=bool(ready)))
            return result

        runner._dp_coordinated_step = boundary

    def check_glm_profile(self):
        group = get_dp_group().cpu_group
        states = [None] * dist.get_world_size(group)
        dist.all_gather_object(states, self._glm_capture_ok, group=group)
        if not all(states):
            raise RuntimeError(
                "Profile did not capture a complete steady window on every DP"
            )
        return True
