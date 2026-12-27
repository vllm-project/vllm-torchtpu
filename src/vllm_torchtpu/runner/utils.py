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
"""Utility functions and classes for TPU runners."""

import datetime
import gc
import json
import os
from collections.abc import Iterator
from enum import Enum
from typing import Any, cast

import torch
import torch.profiler
from torch_tpu._internal.profiler import TpuProfilerConfig
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbeddingBase
from vllm.v1.core.sched.output import SchedulerOutput as VllmSchedulerOutput

from vllm_torchtpu import envs, profiler_trace
from vllm_torchtpu.additional_config_flags import DEFER_KV_CONNECTOR_INIT_KEY
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.model_loader_patches import TPU_AUTO_RUNAI_MEMORY_LIMIT_KEY
from vllm_torchtpu.weight_sync.raiden_worker_sync import (
    RAIDEN_RL_AUTO_H2D_KEY,
    RAIDEN_RL_BIND_IP_KEY,
    RAIDEN_RL_PARALLELISM_KEY,
    RAIDEN_RL_VERIFY_WEIGHTS_KEY,
)
from vllm_torchtpu.worker import cpu_pinning

logger = init_logger(__name__)

MIN_NUM_SEQS = 8

PREFILL_HEAVY_RATIO_THRESHOLD = 0.9
DECODE_HEAVY_RATIO_THRESHOLD = 0.2
BALANCED_RATIO_THRESHOLD = (0.4, 0.6)
PHASED_PROFILER_NUM_STEPS_TO_PROFILE_FOR = 15
PHASED_PROFILER_NUM_DECODE_STEPS_TO_SKIP = 0
PHASED_PROFILER_DECODE_ONLY_KV_LEN_THRESHOLD = -1
PHASED_PROFILER_PREFILL_ONLY_KV_LEN_THRESHOLD = -1

# Tuning knobs with no `profiler_config` equivalent, so they stay in
# `additional_config`.
PHASED_PROFILER_DECODE_ONLY_KV_LEN_THRESHOLD_KEY = (
    "phased_profiler_decode_only_kv_len_threshold"
)
PHASED_PROFILER_PREFILL_ONLY_KV_LEN_THRESHOLD_KEY = (
    "phased_profiler_prefill_only_kv_len_threshold"
)
HELPER_COMPILE_CACHE_KEY = "helper_compile_cache"
PEER_REPLAY_SCHEDULER_KEY = "peer_replay_scheduler"
PEER_REPLAY_RUN_ID_KEY = "_peer_replay_run_id"
RAIDEN_TELEMETRY_BACKENDS_CONFIG_KEY = "raiden_telemetry_backends"
# Sampling-only setting: changes standalone sampling subgraphs outside the
# backbone forward graph, so toggling it keeps the backbone compile cache.
VOCAB_PARALLEL_SAMPLING_KEY = "tpu_vocab_parallel_sampling"
# Where compiled buckets are looked up (the TPU artifact store, see
# TpuCompilerAdaptor._store_path), not what is compiled.
TPU_ARTIFACT_STORE_KEY = "tpu_artifact_store"

# Keys that steer profiling, caching, scheduling, telemetry, host CPU pinning,
# standalone sampling subgraphs, startup host-side loading, or RL weight-sync
# runtime options and do not directly change the compiled backbone graph (any
# downstream KV block-count shift is hashed through cache_config.num_gpu_blocks),
# so `_patch_vllm_config_hash_ignore_diagnostics` keeps them out of the TPU
# compile cache key.
HASH_IGNORED_ADDITIONAL_CONFIG_KEYS = frozenset(
    {
        PHASED_PROFILER_DECODE_ONLY_KV_LEN_THRESHOLD_KEY,
        PHASED_PROFILER_PREFILL_ONLY_KV_LEN_THRESHOLD_KEY,
        HELPER_COMPILE_CACHE_KEY,
        PEER_REPLAY_SCHEDULER_KEY,
        PEER_REPLAY_RUN_ID_KEY,
        RAIDEN_TELEMETRY_BACKENDS_CONFIG_KEY,
        TPU_AUTO_RUNAI_MEMORY_LIMIT_KEY,
        VOCAB_PARALLEL_SAMPLING_KEY,
        TPU_ARTIFACT_STORE_KEY,
        DEFER_KV_CONNECTOR_INIT_KEY,
        cpu_pinning.KEY,
        RAIDEN_RL_AUTO_H2D_KEY,
        RAIDEN_RL_PARALLELISM_KEY,
        RAIDEN_RL_BIND_IP_KEY,
        RAIDEN_RL_VERIFY_WEIGHTS_KEY,
    }
)


def _additional_config(vllm_config: Any) -> dict[str, Any] | None:
    extra = vllm_config.additional_config if vllm_config is not None else None
    return extra if isinstance(extra, dict) else None


def peer_replay_scheduler(vllm_config: Any) -> str:
    """Return the validated `additional_config` peer-replay scheduler."""
    extra = _additional_config(vllm_config)
    if extra is None or PEER_REPLAY_SCHEDULER_KEY not in extra:
        return "static"
    scheduler = extra[PEER_REPLAY_SCHEDULER_KEY]
    if scheduler is None:
        return "static"
    if scheduler not in ("static", "claims"):
        raise ValueError(
            f"additional_config.{PEER_REPLAY_SCHEDULER_KEY} must be 'static' or "
            f"'claims', got {scheduler!r}"
        )
    if not (envs.TPU_PARALLEL_PRECOMPILE and envs.TPU_PRECOMPILE_PEER_REPLAY):
        raise ValueError(
            f"additional_config.{PEER_REPLAY_SCHEDULER_KEY}={scheduler!r} "
            "requires TPU_PARALLEL_PRECOMPILE=1 and TPU_PRECOMPILE_PEER_REPLAY=1."
        )
    return scheduler


def get_peer_replay_run_id(vllm_config: Any) -> str | None:
    """Return the per-run token for claim-based peer replay, or None if unset."""
    extra = _additional_config(vllm_config)
    if extra is None:
        return None
    run_id = extra.get(PEER_REPLAY_RUN_ID_KEY)
    return run_id if isinstance(run_id, str) and run_id else None


class InferencePhase(Enum):
    PREFILL_HEAVY = 0
    DECODE_HEAVY = 1
    BALANCED = 2
    AMBIGUOUS = 3
    PREFILL_ONLY = 4
    DECODE_ONLY = 5


def determine_phase_from_batch_composition_stats(
    batch_composition_stats: dict[str, Any],
) -> InferencePhase:
    """Determines the inference phase based on the batch composition stats."""
    num_prefill_tokens = batch_composition_stats["num_prefill_tokens"]
    total_num_scheduled_tokens = batch_composition_stats["total_num_scheduled_tokens"]
    prefill_ratio_for_batch = num_prefill_tokens / total_num_scheduled_tokens
    if prefill_ratio_for_batch == 1.0:
        return InferencePhase.PREFILL_ONLY
    if prefill_ratio_for_batch == 0.0:
        return InferencePhase.DECODE_ONLY
    if prefill_ratio_for_batch >= PREFILL_HEAVY_RATIO_THRESHOLD:
        return InferencePhase.PREFILL_HEAVY
    if prefill_ratio_for_batch <= DECODE_HEAVY_RATIO_THRESHOLD:
        return InferencePhase.DECODE_HEAVY
    if (
        prefill_ratio_for_batch >= BALANCED_RATIO_THRESHOLD[0]
        and prefill_ratio_for_batch <= BALANCED_RATIO_THRESHOLD[1]
    ):
        return InferencePhase.BALANCED

    return InferencePhase.AMBIGUOUS


def get_batch_composition_stats(
    batch_id: int,
    input_batch: Any,  # Use Any to avoid circular dependency or import issues for now
    total_num_scheduled_tokens: int,
    num_reqs: int,
    padded_total_num_scheduled_tokens: int,
    scheduler_output: "VllmSchedulerOutput",
) -> dict:
    """Logs batch composition stats and returns them as a dict."""
    num_prefill_tokens = 0
    num_decode_tokens = 0

    # Get the number of scheduled tokens for each request.
    num_scheduled_tokens_per_req_list = []
    # Get the number of tokens already processed for each request.
    num_computed_tokens_per_req = input_batch.num_computed_tokens_cpu[:num_reqs]

    scheduled_spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens
    min_kv_len = float("inf") if num_reqs > 0 else 0
    for i, req_id in enumerate(input_batch.req_ids[:num_reqs]):
        assert req_id is not None

        # This is the number of tokens to process in the current step for this request
        num_scheduled_for_req = scheduler_output.num_scheduled_tokens[req_id]
        num_scheduled_tokens_per_req_list.append(num_scheduled_for_req)

        # This is the number of tokens already processed for this request
        # (before this step)
        num_already_computed = int(num_computed_tokens_per_req[i])  # Cast from np.int32
        min_kv_len = min(min_kv_len, num_already_computed)

        # When speculative decoding is enabled for this request, the extra
        # tokens are draft tokens being verified, not chunked prefill tokens.
        num_spec_tokens = len(scheduled_spec_decode_tokens.get(req_id, ()))

        if num_already_computed == 0:
            # Prefill
            num_prefill_tokens += num_scheduled_for_req
        # This means the request is ongoing
        else:
            if num_spec_tokens > 0:
                # Verifying draft tokens for an ongoing request — count the
                # target token plus the draft tokens as decode.
                num_decode_tokens += num_scheduled_for_req
            elif num_scheduled_for_req > 1:
                # It's a multi-token request, so it's chunked prefill
                num_prefill_tokens += num_scheduled_for_req
            else:
                # It's a single token for an ongoing request, so it's decode
                num_decode_tokens += 1

    stats: dict[str, Any] = {
        "batch_id": batch_id,
        "total_num_scheduled_tokens": total_num_scheduled_tokens,
        "num_prefill_tokens": num_prefill_tokens,
        "num_decode_tokens": num_decode_tokens,
        "padded_total_num_scheduled_tokens": padded_total_num_scheduled_tokens,
        "num_reqs": num_reqs,
        "min_kv_len": min_kv_len if min_kv_len != float("inf") else 0,
    }
    stats["phase"] = determine_phase_from_batch_composition_stats(stats).name
    return stats


class PhaseBasedProfiler:
    """Implements a phase-based profiler for PyTorch/XLA, profiling different
    inference phases.
    """

    def __init__(
        self,
        profile_dir: str,
        worker_rank: int = 0,
        world_size: int = 1,
        num_steps_to_profile_for: int = PHASED_PROFILER_NUM_STEPS_TO_PROFILE_FOR,
        num_decode_steps_to_skip: int = PHASED_PROFILER_NUM_DECODE_STEPS_TO_SKIP,
        decode_kv_len_threshold: int = PHASED_PROFILER_DECODE_ONLY_KV_LEN_THRESHOLD,
        prefill_kv_len_threshold: int = PHASED_PROFILER_PREFILL_ONLY_KV_LEN_THRESHOLD,
        standard_opts: dict[str, Any] | None = None,
        advanced_opts: dict[str, Any] | None = None,
    ):
        self.profiling_n_steps_left: int = 0
        self.profile_dir_with_phase_suffix: str | None = None
        self.num_steps_to_profile_for: int = num_steps_to_profile_for
        # Skip initial decode steps to avoid profiling XLA compilation
        # and warmup overhead
        self.num_decode_steps_to_skip: int = num_decode_steps_to_skip
        self.decode_steps_skipped: int = 0
        # Wait for KV cache to reach a certain length before profiling decode-only phase
        # to ensure we capture traces of longer, steady-state context lengths.
        self.decode_kv_len_threshold: int = decode_kv_len_threshold
        # Same idea for chunked prefill: without this the capture always lands
        # on batch 1, where the sequence is one chunk long.
        self.prefill_kv_len_threshold: int = prefill_kv_len_threshold
        self.standard_opts = standard_opts or {}
        self.advanced_opts = advanced_opts or {}
        self.profile_dir: str = profile_dir
        self.inference_phase_seen: dict[InferencePhase, bool] = {
            InferencePhase.PREFILL_ONLY: False,
            InferencePhase.PREFILL_HEAVY: False,
            InferencePhase.DECODE_ONLY: False,
            InferencePhase.DECODE_HEAVY: False,
            InferencePhase.BALANCED: False,
        }
        self.current_phase: str = ""
        self.worker_rank = worker_rank
        self.world_size = world_size
        self.profile_context: Any | None = None
        self._canonical_dst_ts: str | None = None

        logger.info(
            "Phase-based profiler enabled. Traces will be saved to: %s",
            self.profile_dir,
        )
        if self.num_decode_steps_to_skip > 0:
            logger.info(
                "Will skip %d decode-heavy steps before profiling decode_heavy phase.",
                self.num_decode_steps_to_skip,
            )
        if self.decode_kv_len_threshold >= 0:
            logger.info(
                "Will skip decode-only steps until min KV len >= %d.",
                self.decode_kv_len_threshold,
            )
        if self.prefill_kv_len_threshold >= 0:
            logger.info(
                "Will skip prefill-only steps until min KV len >= %d.",
                self.prefill_kv_len_threshold,
            )

    def _write_batch_composition_stats_to_file_helper(
        self, batch_composition_stats: dict
    ) -> None:
        """Writes the batch composition stats to a file."""
        if not self.profile_dir_with_phase_suffix:
            return
        now = datetime.datetime.now()
        date_string_in_profiler_format = now.strftime("%Y_%m_%d_%H_%M_%S_%f")

        stats_file = os.path.join(
            self.profile_dir_with_phase_suffix,
            f"batch_composition_stats_{date_string_in_profiler_format}.json",
        )
        try:
            with open(stats_file, "w") as f:
                f.write(json.dumps(batch_composition_stats) + "\n")
        except Exception as e:
            logger.warning("Failed to write batch composition stats: %s", e)

    def _resolve_canonical_dst_ts(self, phase_dir: str) -> str:
        """Resolve the canonical destination timestamp for this phase."""
        return profiler_trace.resolve_canonical_dst_ts(phase_dir, self.worker_rank)

    def _start_profiling(self, batch_composition_stats: dict) -> None:
        """Starts profiling if the current phase is unseen."""
        current_determined_phase = determine_phase_from_batch_composition_stats(
            batch_composition_stats
        )
        for phase, has_been_seen in self.inference_phase_seen.items():
            if has_been_seen or phase != current_determined_phase:
                continue

            if (
                phase == InferencePhase.DECODE_HEAVY
                and self.decode_steps_skipped < self.num_decode_steps_to_skip
            ):
                self.decode_steps_skipped += 1
                logger.debug(
                    "Skipping decode-heavy step %d/%d before profiling.",
                    self.decode_steps_skipped,
                    self.num_decode_steps_to_skip,
                )
                break

            # `min_kv_len` is a batch minimum, so this only makes sense for the
            # single-composition phases. PREFILL_HEAVY always carries a
            # freshly-admitted request at kv len 0 and would never arm.
            kv_len_threshold = -1
            if phase == InferencePhase.DECODE_ONLY:
                kv_len_threshold = self.decode_kv_len_threshold
            elif phase == InferencePhase.PREFILL_ONLY:
                kv_len_threshold = self.prefill_kv_len_threshold
            if kv_len_threshold >= 0:
                min_kv_len = batch_composition_stats.get("min_kv_len", 0)
                if min_kv_len < kv_len_threshold:
                    logger.debug(
                        "Skipping %s step as min KV len %d < threshold %d.",
                        phase.name.lower(),
                        min_kv_len,
                        kv_len_threshold,
                    )
                    break

            self.inference_phase_seen[phase] = True
            self.profiling_n_steps_left = self.num_steps_to_profile_for
            self.current_phase = phase.name.lower()

            logger.info("Starting profiling for %s phase", self.current_phase)
            logger.info("Batch composition stats: %s", batch_composition_stats)
            phase_dir = os.path.join(self.profile_dir, self.current_phase)
            os.makedirs(phase_dir, exist_ok=True)

            self._canonical_dst_ts = self._resolve_canonical_dst_ts(phase_dir)
            self.profile_dir_with_phase_suffix = profiler_trace.rank_capture_dir(
                phase_dir, self.worker_rank
            )
            os.makedirs(self.profile_dir_with_phase_suffix, exist_ok=True)

            self._write_batch_composition_stats_to_file_helper(batch_composition_stats)

            # Start PyTorch/XLA profiler
            handler = torch.profiler.tensorboard_trace_handler(
                dir_name=self.profile_dir_with_phase_suffix, use_gzip=True
            )

            config = TpuProfilerConfig(
                run_dir=self.profile_dir_with_phase_suffix,
                host_tracer_level=self.standard_opts["host_tracer_level"],
                device_tracer_level=self.standard_opts["device_tracer_level"],
                python_tracer_level=self.standard_opts["python_tracer_level"],
                experimental_options=self.advanced_opts,
            )
            self.profile_context = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.PrivateUse1,
                ],
                on_trace_ready=handler,
                experimental_config=config,
            )
            try:
                self.profile_context.__enter__()
            except Exception as e:
                logger.error("Failed to start PyTorch profiler: %s", e)
                self.profile_context = None
                self.current_phase = ""
                self.profiling_n_steps_left = 0
            break

    def _step_or_stop_profiling(self, batch_composition_stats: dict) -> None:
        """Steps or stops the profiler."""
        if self.current_phase != "":
            self._write_batch_composition_stats_to_file_helper(batch_composition_stats)
            self.profiling_n_steps_left -= 1
            if self.profiling_n_steps_left <= 0:
                self._finish_current_phase()

    def _finish_current_phase(self) -> None:
        """Closes out the phase capture in progress, if any."""
        if self.profile_context:
            try:
                self.profile_context.__exit__(None, None, None)
                logger.info("Stopped PyTorch profiler trace.")
            except Exception as e:
                logger.error("Failed to stop PyTorch profiler: %s", e)
            self.profile_context = None

        self._merge_profile_directories()
        logger.info("Profiling for %s phase finished", self.current_phase)
        self.current_phase = ""
        self.profiling_n_steps_left = 0
        # Some of the capture's results are left in reference cycles, which
        # only the cyclic collector frees, and on a serving worker its next
        # full pass can be far off. Collect now so the phase does not keep
        # that host memory until then.
        gc.collect()

    def finish(self) -> None:
        """Force-stops a phase capture in progress.

        Called when profiling is disarmed (worker.profile(is_start=False))
        before the current phase's step budget ran out.
        """
        if self.current_phase:
            self._finish_current_phase()

    def _merge_profile_directories(self) -> None:
        """Consolidates phase trace artifacts."""
        if not self.profile_dir_with_phase_suffix or not self._canonical_dst_ts:
            return
        phase_dir = os.path.dirname(self.profile_dir_with_phase_suffix)
        profiler_trace.merge_rank_capture(
            self.profile_dir_with_phase_suffix,
            phase_dir,
            self._canonical_dst_ts,
            self.worker_rank,
            world_size=self.world_size,
        )
        if self.worker_rank == 0:
            # The phase is merged, so nothing will read this marker again.
            # Dropping it keeps a later run against the same profile_dir from
            # finding it; slower ranks have long since timed out, since a
            # phase spans num_steps_to_profile_for steps and the poll window
            # is CANONICAL_TS_POLL_TIMEOUT_S.
            profiler_trace.clear_canonical_ts_marker(phase_dir)

    def step(self, batch_composition_stats: dict) -> None:
        """Steps the profiler and logs batch composition stats."""
        have_seen_all_phases = all(self.inference_phase_seen.values())
        # A batch with no work has no phase -- the classifier divides by
        # total_num_scheduled_tokens. execute_model already returns before
        # calling us in that case, so this only keeps the invariant local.
        #
        # The threshold must stay at 0, not 1. One request in decode schedules
        # exactly one token, so `> 1` skipped every steady-state step of a
        # batch-size-1 run: decode_only could never be captured, and because
        # this guard also covers _step_or_stop_profiling, the phase already
        # capturing never counted down. That left the capture open until
        # /stop_profile, ignoring max_iterations and filing every later step
        # under the phase that opened it.
        has_scheduled_work = batch_composition_stats["total_num_scheduled_tokens"] > 0
        if has_scheduled_work and (
            not have_seen_all_phases or self.current_phase != ""
        ):
            if self.profiling_n_steps_left <= 0:
                self._start_profiling(batch_composition_stats)
            else:
                self._step_or_stop_profiling(batch_composition_stats)


# (dtype, shape) -> minor_to_major, for buffers whose device layout is not
# XLA's default-for-shape and so must be pinned on the compiled entry too.
_PINNED_ENTRY_LAYOUTS: dict[tuple[torch.dtype, tuple[int, ...]], list[int]] = {}
_entry_pin_installed = False


def _to_row_major(tensor: torch.Tensor) -> torch.Tensor:
    """Return `tensor` re-materialized on its device with a `{1,0}` layout.

    `LayoutContext` hooks host->device transfers only -- a device-side
    allocation inside the context still gets the default layout -- so the
    tensor makes one round trip through the host. Shape and values are
    unchanged; only the physical layout differs.
    """
    from torch_tpu._internal.compile import tpu_torch_compile as ttc
    from torch_tpu._internal.device_utils.annotations import LayoutContext, TpuLayout

    # Keep the dtype's own tiling; only the dimension order changes.
    _, tiles, elem_bits = ttc.get_default_layout(tensor.dtype, tensor.shape)
    row_major = TpuLayout(
        minor_to_major=[1, 0], tiles=tiles, element_size_in_bits=elem_bits
    )
    host = tensor.cpu()
    with LayoutContext(row_major):
        device_tensor = host.to(tensor.device)
    _PINNED_ENTRY_LAYOUTS[(tensor.dtype, tuple(tensor.shape))] = [1, 0]
    return device_tensor


def _row_major_by_default(dtype: torch.dtype, shape: tuple[int, ...]) -> bool:
    """Whether a TPU buffer of `dtype` and `shape` gets a `{1,0}` layout by
    default (on upload and as a compiled program's entry)."""
    from torch_tpu._internal.compile import tpu_torch_compile as ttc

    minor_to_major, _, _ = ttc.get_default_layout(dtype, list(shape))
    return list(minor_to_major) == [1, 0]


def relayout_rope_caches(model: torch.nn.Module):
    """Re-materialize every rope cache with a row-major device layout."""
    # Share one relayouted device tensor across modules that share a buffer.
    relayouted_by_id: dict[int, torch.Tensor] = {}
    num_changed = 0
    for name, module in model.named_modules():
        if not isinstance(module, RotaryEmbeddingBase):
            continue
        # The buffers on a rotary module that are indexed by position.
        caches: list[tuple[str, Any]] = [
            (buf_name, getattr(module, buf_name, None))
            for buf_name in ("cos_sin_cache", "cos_sin_cache_bf16")
        ]
        caches = [(n, b) for n, b in caches if isinstance(b, torch.Tensor)]
        if not caches:
            continue
        if any(b.ndim != 2 for _, b in caches):
            continue
        for buf_name, buf in caches:
            buf_id = id(buf)
            relayouted = relayouted_by_id.get(buf_id)
            if relayouted is None:
                relayouted = _to_row_major(buf)
                relayouted_by_id[buf_id] = relayouted
            setattr(module, buf_name, relayouted)
        num_changed += 1
        logger.info(
            "Relayouted rope cache %s to {1,0} (shape %s)",
            name,
            tuple(caches[0][1].shape),
        )

    if num_changed:
        _install_entry_layout_pin()
    logger.info("Row-major relayouted %d rope caches", num_changed)


def relayout_hash_tables(model: torch.nn.Module):
    """Re-materialize every MOE hash-routing table row-major."""
    seen: set[int] = set()
    num_changed = 0
    for name, module in model.named_modules():
        # The attributes under which one hash-routing table is reachable;
        # the same tensor object is bound to all of them.
        for attr in ("tid2eid", "hash_indices_table"):
            table: torch.Tensor | None = getattr(module, attr, None)
            if not isinstance(table, torch.Tensor) or id(table) in seen:
                continue
            seen.add(id(table))
            if table.ndim != 2:
                continue
            table.data = _to_row_major(table.data)
            num_changed += 1
            logger.info(
                "Relayouted hash table %s.%s to {1,0} (shape %s)",
                name,
                attr,
                tuple(table.shape),
            )

    if num_changed:
        _install_entry_layout_pin()
    logger.info("Row-major relayouted %d hash tables", num_changed)


def relayout_lm_heads(
    *models: torch.nn.Module | None,
    draft_model: torch.nn.Module | None = None,
    draft_top1_rows: int = 0,
) -> int:
    """Store every untied, unquantized vocab-parallel LM head of ``models``
    hidden-major, ``[hidden, shard rounded up to 128]`` with zero columns past
    the shard, projected by ``HiddenMajorLMHeadMethod``. ``draft_model``
    (one of ``models``) runs its head at up to ``draft_top1_rows`` rows; its
    heads take the fused top-1 kernel at every such row count when the
    kernel takes that many rows of the shard.

    A weight shared by several heads (a draft sharing the target's head) is
    transposed once and every head gets the new Parameter; a weight that any
    other module also holds (a tied embedding) is kept. The transpose runs on
    a host copy and the old device buffer is freed before the upload, so HBM
    never holds two copies. Returns the number of weights changed.
    """
    # Deferred: runner.utils is imported at platform setup, before the model
    # layers can load.
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    from vllm_torchtpu.kernels import lm_head_top1 as kernel
    from vllm_torchtpu.kernels.lm_head_top1 import padded_width
    from vllm_torchtpu.layers.adapter import lm_head_top1

    live = [m for m in models if m is not None]
    draft_heads = (
        {id(m) for m in draft_model.modules()} if draft_model is not None else set()
    )
    # weight id -> (weight, head modules holding it, their owners' processors)
    groups: dict[int, tuple[torch.Tensor, list[Any], list[Any]]] = {}
    head_paths: dict[int, int] = {}
    for model in live:
        for _, module in model.named_modules(remove_duplicate=False):
            head = getattr(module, "lm_head", None)
            if isinstance(head, ParallelLMHead):
                weight = cast(torch.Tensor, head.weight)
                _, heads, processors = groups.setdefault(id(weight), (weight, [], []))
                if all(h is not head for h in heads):
                    heads.append(head)
                processors.append(getattr(module, "logits_processor", None))
        for _, sub in model.named_modules(remove_duplicate=False):
            if isinstance(sub, ParallelLMHead):
                key = id(sub.weight)
                head_paths[key] = head_paths.get(key, 0) + 1
    holders = {
        key: sum(
            p is weight
            for model in live
            for _, p in model.named_parameters(remove_duplicate=False)
        )
        for key, (weight, _, _) in groups.items()
    }
    changed = 0
    for key in list(groups):
        # Popped, so `del weight` below drops the last host-side reference.
        weight, heads, processors = groups.pop(key)
        reason = None
        if any(type(h.quant_method) is not UnquantizedEmbeddingMethod for h in heads):
            reason = "a head is quantized or already relayouted"
        elif weight.ndim != 2:
            reason = f"the weight has {weight.ndim} dimensions"
        elif any(weight.shape[0] != h.num_embeddings_per_partition for h in heads):
            # The projection cuts its output to the head's partition width,
            # which a head filled with another shape (a replicated draft head
            # holding the full vocabulary) does not match.
            reason = "the weight's rows are not the head's partition width"
        elif holders[key] != head_paths.get(key, 0):
            reason = "the weight is tied to a module that is not an LM head"
        elif not all(
            lm_head_top1.is_plain_projection(p, weight.dtype) for p in processors
        ):
            reason = "a logits processor is not a plain projection"
        elif weight.device.type == "tpu" and not _row_major_by_default(
            weight.dtype, (weight.shape[1], padded_width(weight.shape[0]))
        ):
            # The kernel and the compiled programs read the stored [hidden,
            # n_pad] as row-major; another default layout would be copied.
            reason = "[hidden, n_pad] is not row-major in its default layout"
        if reason is not None:
            logger.warning("LM head kept [shard, hidden]: %s", reason)
            continue
        shard, hidden = weight.shape
        host = torch.zeros((hidden, padded_width(shard)), dtype=weight.dtype)
        host[:, :shard] = weight.data.cpu().t()
        device = weight.device
        for head in heads:
            head.register_parameter("weight", None)
        del weight
        new = torch.nn.Parameter(host.to(device), requires_grad=False)
        top1_rows = (
            draft_top1_rows
            if any(id(h) in draft_heads for h in heads)
            and kernel.supports(draft_top1_rows, hidden, shard, with_logits=False)
            else 0
        )
        for head in heads:
            head.weight = new
            head.quant_method = lm_head_top1.HiddenMajorLMHeadMethod(top1_rows)
        changed += 1
        logger.info(
            "LM head stored hidden-major %s (%d head modules)",
            tuple(host.shape),
            len(heads),
        )
    return changed


def _install_entry_layout_pin() -> None:
    """Make the compiler pin entry layouts for buffers in the registry."""
    global _entry_pin_installed
    if _entry_pin_installed:
        return
    from torch_tpu._internal.compile import compiler as tt_compiler

    original_call = tt_compiler.StaticCompiler.__call__

    def _call_with_pinned_layouts(self, graph_module, example_inputs, *args, **kwargs):
        # `argument_layouts` is the 5th positional parameter; len(args) < 3
        # means the caller did not pass it positionally.
        if (
            _PINNED_ENTRY_LAYOUTS
            and len(args) < 3
            and kwargs.get("argument_layouts") is None
        ):
            # One entry per *tensor* argument: `fx_to_mlir` filters the
            # non-tensors (generators, symints) out before length-checking.
            layouts: list[list[int]] = []
            pinned_any = False
            for val in example_inputs:
                if not isinstance(val, torch.Tensor):
                    continue
                pin = _PINNED_ENTRY_LAYOUTS.get((val.dtype, tuple(val.shape)))
                layouts.append(list(pin) if pin is not None else [])
                pinned_any = pinned_any or pin is not None
            if pinned_any:
                kwargs["argument_layouts"] = layouts
                logger.info(
                    "Pinned %d of %d entry layouts for this graph",
                    sum(1 for entry in layouts if entry),
                    len(layouts),
                )
        return original_call(self, graph_module, example_inputs, *args, **kwargs)

    tt_compiler.StaticCompiler.__call__ = _call_with_pinned_layouts
    _entry_pin_installed = True


def iter_unique_modules(
    *models: torch.nn.Module,
) -> Iterator[tuple[str, torch.nn.Module]]:
    """Yields `named_modules()` across `models`, visiting shared modules once."""
    seen: set[int] = set()
    for model in models:
        for name, module in model.named_modules():
            mod_id = id(module)
            if mod_id in seen:
                continue
            seen.add(mod_id)
            yield name, module
