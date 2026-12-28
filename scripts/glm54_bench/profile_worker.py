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
"""Record sampling, unpadded verification lengths and memory on each worker."""

import json
import os
import re
import time
from pathlib import Path

import torch
import torch.distributed as dist
from vllm.distributed import get_dp_group, get_pp_group, get_tp_group

from vllm_torchtpu.utils import synchronize_device

_SAMPLING_FLAGS = (
    "TPU_DP_VOCAB_PARALLEL",
    "TPU_DP_VOCAB_PARALLEL_LM_HEAD_ONLY",
    "TPU_GREEDY_TOP_TOKENS",
)


def _packed_rows(owner):
    processor = getattr(owner, "logits_processor", None)
    rows = getattr(processor, "_glm_loop_packed_rows", None)
    return rows if type(rows) is int else None


def _sampling_snapshot(worker, phase):
    from vllm_torchtpu import envs
    from vllm_torchtpu.runner.distributed_sampling import (
        get_vocab_parallel_sampling_config,
    )

    if phase not in ("init", "prefill-c16", "prefill-c32", "decode-90k-c128"):
        raise ValueError("unknown capture")
    config = worker.vllm_config
    host = int(os.environ["HOST_RANK"])
    rank = int(worker.profile_rank)
    spec = config.speculative_config
    report = {
        "host": host,
        "rank": rank,
        "phase": phase,
        "switches": {name: getattr(envs, name) for name in _SAMPLING_FLAGS},
        "explicit": {name: name in os.environ for name in _SAMPLING_FLAGS},
        "tpu_vocab_parallel_sampling": get_vocab_parallel_sampling_config(config).value,
        "speculative_tokens": int(spec.num_speculative_tokens)
        if spec is not None
        else 0,
        "configured_adaptive": bool(spec and spec.enable_adaptive_verification),
    }
    if phase != "init":
        # These owners are resolved only after loading the model.
        runner = worker.model_runner
        report["resolved"] = {
            "dp_vocab_logits": bool(runner._dp_vocab_logits),
            "dp_vocab_sample_owner": getattr(runner, "_dp_vocab_sample_owner", None)
            is not None,
            "greedy_head_owner": runner._greedy_head_owner is not None,
            "distributed_sampling_owner": runner._distributed_sampling_owner
            is not None,
            "adaptive_verification": runner._adaptive_verification is not None,
        }
        # GLM Loop MTP uses the inner predictor's processor in draft_top_tokens.
        # These are configured row guards, not proof of a packed kernel launch.
        drafter = getattr(runner, "drafter", None)
        # Read once before arming. EP-DP padding can also warm the fused loop.
        report["fused_draft_loop"] = envs.VLLM_TPU_FUSED_DRAFT_LOOP
        report["fused_draft_active"] = (
            getattr(drafter, "_mtp_fused_loop", None) is not None
        )
        report["fused_draft_warm"] = (
            getattr(drafter, "_mtp_fused_loop_warm", False) is True
        )
        draft = getattr(drafter, "draft_model", None)
        report["packed_rows"] = {
            "target": _packed_rows(runner._greedy_head_owner),
            "draft": _packed_rows(getattr(draft, "model", None)),
        }
    line = json.dumps(report, sort_keys=True)
    output = (
        Path(os.environ["RESULT_DIR"])
        / f"host-{host}"
        / f"sampling-{phase}-rank{rank}.json"
    )
    output.write_text(line + "\n")
    print("GLM54_SAMPLING", line, flush=True)


def _snapshot(worker, phase):
    # An unavailable diagnostic must not strand the other ranks inside a collective.
    try:
        _sampling_snapshot(worker, phase)
    except (OSError, AttributeError, TypeError, ValueError, ImportError) as exc:
        print("GLM54_SAMPLING_UNAVAILABLE", phase, type(exc).__name__, flush=True)


def _runner_step(runner, scheduled, start, inputs):
    """Read #5126 _prepare_inputs host data only. Never materialize a TPU tensor."""
    count, _, dst, src, spec = inputs[3:8]
    keys = runner.input_batch.req_ids[start : start + count]
    matches = [re.search(r"glm54-profile-([0-9a-f]{32})-(\d+)\b", key) for key in keys]
    trials = {m[1] for m in matches if m}
    previous = runner._pre_async_results
    substituted = 0
    # Validate unique host indices before the runner substitutes device tokens.
    if (
        previous is not None
        and previous.next_tokens_tpu is not None
        and len(dst) > 0
        and len(dst) == len(src) == len(set(dst)) == len(set(src))
        and min(dst) >= 0
        and min(src) >= 0
    ):
        substituted = len(dst)
    # _dp_coordinated_step already made this step's CPU decision. Missing
    # evidence must not be mistaken for a disabled path or synchronize a device.
    vocab = getattr(runner, "_dp_vocab_logits", None)
    greedy = getattr(runner, "_dp_step_all_top_tokens", None)
    sample = getattr(runner, "_dp_step_all_dp_vocab_sample", None)
    return dict(
        timestamp_ns=time.time_ns(),
        dp_vocab_logits=vocab if type(vocab) is bool else None,
        dp_step_all_dp_vocab_sample=sample if type(sample) is bool else None,
        dp_step_all_top_tokens=greedy if type(greedy) is bool else None,
        trial=next(iter(trials)) if len(trials) == 1 and all(matches) else None,
        indices=[int(m[2]) for m in matches if m],
        query_lengths=[int(scheduled.num_scheduled_tokens[key]) for key in keys],
        draft_lengths=spec.draft_lengths_cpu.tolist() if spec is not None else [],
        substituted=substituted,
    )


class ProfileWorker:
    def glm_sample_stream(self, seeds: list[int]) -> list[dict]:
        """Reset each TP pair to the same seed between evaluation datasets."""
        dp = get_dp_group()
        rank = dp.rank_in_group
        generator = self.model_runner._get_sampling_generator()
        generator.manual_seed(seeds[rank])
        record = dict(
            dp=rank, tp=get_tp_group().rank_in_group, seed=generator.initial_seed()
        )
        # The API exposes the leader DP's TP responses only.
        records: list[dict] = [{} for _ in range(dist.get_world_size(dp.cpu_group))]
        dist.all_gather_object(records, record, group=dp.cpu_group)
        return records

    def init_worker_extension(self):
        _snapshot(self, "init")

    def arm_glm_profile(self, case: str):
        _snapshot(self, case)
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
        if decode:
            self._record_verify_steps(runner)

        def restore():
            runner._dp_coordinated_step = original
            if decode:
                runner._prepare_inputs = self._glm_original_inputs
                self._glm_original_inputs = None
            self._glm_armed = False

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
                restore()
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
                if decode:
                    meta["runner_steps"] = self._glm_steps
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
                    restore()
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

    def _record_verify_steps(self, runner):
        original = runner._prepare_inputs
        self._glm_original_inputs = original
        self._glm_steps = []

        def prepare(scheduler_output, start_index, *args, **kwargs):
            inputs = original(scheduler_output, start_index, *args, **kwargs)
            if self.profile_context is not None:
                try:
                    row = _runner_step(runner, scheduler_output, start_index, inputs)
                except (
                    AttributeError,
                    TypeError,
                    ValueError,
                    IndexError,
                    KeyError,
                ) as exc:
                    row = {"error": type(exc).__name__}
                self._glm_steps.append(row)
            return inputs

        runner._prepare_inputs = prepare

    def glm_memory_snapshot(self) -> list[dict]:
        """Read HBM after all engines drain. Call on the entire service."""
        devices = []
        for device in self.devices:
            if isinstance(device, torch.device):
                # Same allocator query as utils.compute_hbm_budget. This API
                # returns a point-in-time measurement and exposes no peak.
                free, limit = torch.accelerator.get_memory_info(device)
                used, peak = limit - free, None
            else:
                stats = device.memory_stats()
                used = stats["bytes_in_use"]
                limit = stats["bytes_limit"]
                peak = stats.get("peak_bytes_in_use")
            devices.append(
                dict(
                    device=str(device),
                    bytes_in_use=used,
                    bytes_limit=limit,
                    peak_bytes_in_use=peak,
                )
            )
        record = dict(
            timestamp_ns=time.time_ns(),
            host_rank=int(os.environ["HOST_RANK"]),
            profile_rank=self.profile_rank,
            dp=get_dp_group().rank_in_group,
            pp=get_pp_group().rank_in_group,
            tp=get_tp_group().rank_in_group,
            devices=devices,
            num_gpu_blocks=self.cache_config.num_gpu_blocks,
            block_size=self.cache_config.block_size,
        )
        # The DP client broadcasts RPCs but forwards only engine 0's replies.
        group = get_dp_group().cpu_group
        records = [None] * dist.get_world_size(group)
        dist.all_gather_object(records, record, group=group)
        return records
