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
"""TPU compiler adaptor for vLLM's VLLM_COMPILE mode.

This module implements the CompilerInterface for TPU, enabling
PiecewiseBackend to compile FX graphs via TorchTPU's FX->MLIR->PjRt
pipeline. Each shape bucket gets its own compiled executable.
"""

import contextlib
import copy
import dataclasses
import gc
import glob
import hashlib
import importlib.util
import json
import os
import pickle
import re
import shutil
import socket
import threading
import time
import uuid
from collections.abc import Callable
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import torch
import torch._guards
import torch.fx as fx
import vllm.envs as vllm_envs
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch_tpu._internal.compile._backend import TpuBackend
from vllm.compilation.compiler_interface import CompilerInterface
from vllm.config import VllmConfig
from vllm.config.utils import CompileFactors, Range, hash_config

from vllm_torchtpu import envs, utils
from vllm_torchtpu.compilation import executable_reload, shape_variants
from vllm_torchtpu.compilation.graph_fingerprint import (
    _graph_fingerprint,
    graph_is_rank_dependent,
)
from vllm_torchtpu.distributed.ep_mesh import ep_device_placement_key
from vllm_torchtpu.gdn_pool_layout import prefill_checkpoint_enabled
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


@dataclasses.dataclass
class TpuCompilationHandle:
    """Metadata handle saved to vLLM's compilation cache directory.

    `entry` is torch's bundled AOTAutograd cache entry: the aot_autograd
    wrapper metadata and the compiled PjRt executable as a single serializable
    object. Keeping them together is the point -- a wrapper rebuilt from a
    fresh trace and an executable fetched separately can disagree, and the
    disagreement is only observable once the program runs.

    `signature` pins the graph the entry was built from, so a replay against a
    structurally different graph is refused instead of silently executing.

    `fingerprint` pins the whole graph, body included (see
    `_graph_fingerprint`). Another rank's artifact is only replayed if it
    matches, since vLLM's key names a (bucket, subgraph) and nothing else.

    Defaults are deliberately "unusable": an older pickle restored into this
    class keeps its own __dict__ and picks up these class defaults for the
    fields it lacks, so it fails the version check rather than being replayed.
    """

    key: str
    entry: Any | None = None
    signature: tuple | None = None
    was_wrapped: bool = False
    fingerprint: str | None = None


_tpu_backend = TpuBackend()

# How often a rank looks for the artifact of the rank of its host that compiles
# a bucket. How long it waits is TPU_PRECOMPILE_PEER_WAIT_S (default 600 s):
# an owner that compiles a bucket but cannot save it leaves a marker (below),
# so the wait only runs out for an owner that died, does not exist, or could
# not write the marker either; the rank then compiles the bucket itself, so a
# timeout costs one redundant compile rather than a stalled start.
_PEER_POLL_S = 0.5
# Suffix of the marker a rank leaves next to an artifact it compiled but could
# not save (save failed, nothing serializable), so the ranks waiting for that
# artifact stop waiting at once instead of after TPU_PRECOMPILE_PEER_WAIT_S.
# It holds the graph fingerprint, so only a waiter tracing the same graph
# stops. Markers older than this process are left over from an earlier run and
# are ignored; one written this run is minutes newer than the process start,
# so clock skew between the host and a shared cache filesystem does not matter.
_FAILED_SUFFIX = ".failed"
_FP_SUFFIX = ".fp"
_PROCESS_START = time.time()

_peer_wait = threading.local()
_KEYED_RUNNABLES: dict[tuple[str | None, str], Callable[..., Any]] = {}


@contextlib.contextmanager
def wait_for_peer_artifact(timeout_s: float, allowed_dirs: set[str] | None = None):
    """Within this block, `compile` waits up to `timeout_s` for another rank
    of this host to save the bucket, and replays it, before compiling it.

    If `allowed_dirs` is given (e.g. `{"rank_0_1"}`), only artifacts from those
    rank directories are considered. Outside this block, `compile` still
    replays an artifact a peer has already saved, but does not wait for one.
    """
    prev_timeout = getattr(_peer_wait, "timeout_s", 0.0)
    prev_allowed = getattr(_peer_wait, "allowed_dirs", None)
    _peer_wait.timeout_s = timeout_s
    _peer_wait.allowed_dirs = allowed_dirs
    try:
        yield
    finally:
        _peer_wait.timeout_s = prev_timeout
        _peer_wait.allowed_dirs = prev_allowed


# Model tags whose failed compile the compiling rank publishes next to the
# artifact, so a rank waiting for that artifact stops at once instead of
# waiting out TPU_PRECOMPILE_PEER_WAIT_S (q38 W0, runner/w0_step.py). The value
# is the message a planted failure raises on this rank in place of the backend
# (a test switch), or None. Every other tag waits as it always has.
_PUBLISHED_FAILURES: dict[str, str | None] = {}
# The failure marker sits at the artifact's own path plus this suffix.
FAILED_SUFFIX = ".compile_failed"
_FAILURE_CHARS = 4000
# The failed compile of a published tag this process met last, by tag.
_compile_failures: dict[str, "CompileFailure"] = {}
_ignored_markers: set[str] = set()


def _this_rank() -> int:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("LOCAL_RANK", "-1"))


@dataclasses.dataclass(frozen=True)
class CompileFailure:
    """A failed compile of an artifact of a published tag: this rank's own, or
    the one the compiling rank published (``peer``), with its class and
    error. ``path`` is the marker ("" where none was written)."""

    prefix: str
    key: str
    rank: int
    cls: str
    error: str
    path: str
    peer: bool


class PeerCompileFailed(RuntimeError):
    """The rank compiling this artifact published that its compile failed."""

    def __init__(self, failure: CompileFailure):
        super().__init__(
            f"rank {failure.rank}'s compile of {failure.prefix} ({failure.key}) "
            f"failed, published at {failure.path}: {failure.error}"
        )
        self.failure = failure


def publish_compile_failures(prefix: str, plant: str | None = None) -> None:
    """Has a failed compile of model tag ``prefix`` published by the rank that
    ran it, so the ranks waiting for that artifact stop at once with its
    reason. ``plant``: this rank's compiles of the tag raise it in place of
    the backend (a test switch)."""
    _PUBLISHED_FAILURES[prefix] = plant


def take_compile_failure(prefixes) -> CompileFailure | None:
    """The failed compile of one of ``prefixes`` this process met last (its
    own, or the one a peer published), cleared."""
    for prefix in prefixes:
        failure = _compile_failures.pop(prefix, None)
        if failure is not None:
            return failure
    return None


def replay_peer_group(
    graph: fx.GraphModule,
    rank_dir: str | None = None,
) -> list[tuple[int, int, str | None]] | None:
    """Return ``(global_rank, host_slot, rank_dir)`` for peers on this host
    whose ``graph`` matches this rank's fingerprint, in host-slot order.

    Uses an ``all_gather_object`` over the world CPU group, so every rank must
    call it for the same subgraph; returns ``None`` if distributed grouping is
    unavailable or the graph cannot be fingerprinted.
    """
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return None
    try:
        from vllm.distributed.parallel_state import get_world_group

        group = get_world_group().cpu_group
        try:
            fingerprint = _graph_fingerprint(graph)
        except Exception:  # noqa: BLE001 - still join collective with None fp
            fingerprint = None
        slot = int(os.environ.get("LOCAL_RANK", "0")) - envs.TPU_LOCAL_RANK_OFFSET
        host = os.uname().nodename
        mine = (dist.get_rank(), slot, host, fingerprint, rank_dir)
        gathered: list[Any] = [None] * dist.get_world_size(group)
        dist.all_gather_object(gathered, mine, group=group)
    except Exception as e:  # noqa: BLE001 - grouping is an optimization only
        logger.warning("[TpuCompilerAdaptor] peer grouping unavailable: %s", e)
        return None
    if fingerprint is None:
        return None
    peers = [
        (int(r), int(lr), rd)
        for item in gathered
        if item is not None
        for r, lr, h, fp, rd in (item,)
        if fp is not None and h == host and fp == fingerprint
    ]
    peers.sort(key=lambda pair: pair[1])
    return peers or None


def _deserialize_entry(entry: Any) -> Callable[..., Any]:
    """Rebuild a runnable from a bundled AOTAutograd entry.

    Restores the aot_autograd wrapper *and* the executable from the one entry,
    and returns a varargs callable over the graph's placeholders -- the same
    calling convention TpuBackend hands back, so `compile` and `load` produce
    interchangeable runnables.

    Module-level, and paired with `_tpu_backend`: a test that swaps the backend
    for a fake has to swap this too, since the fake's "entry" never came from
    torch and cannot go back through it.
    """
    from torch._functorch._aot_autograd.aot_autograd_result import (
        deserialize_bundled_cache_entry,
    )

    # `deserialize_bundled_cache_entry` deep-copies `entry` so the runnable can
    # be serialized again. `CompiledArtifact` has no `__deepcopy__`, so the copy
    # goes through `__reduce__` and loads a second PJRT executable per graph.
    # vllm-torchtpu never re-serializes a replayed runnable, so return `entry`
    # itself from `__deepcopy__` and reuse the loaded executable.
    with contextlib.suppress(AttributeError, TypeError):
        entry.__deepcopy__ = lambda _memo: entry
    return deserialize_bundled_cache_entry(entry)


_TPU_COMPILE_ENV_IGNORED = {
    # Startup, diagnostics, and orchestration only; these do not affect the
    # compiled model or custom-kernel lowering.
    "DP_SCHED_ENABLED",
    "VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS",
    "VLLM_TPU_SRPT_ATTN_WORK_CAP",
    "VLLM_TPU_SRPT_ATTN_TILE_TOKENS",
    # Rust native runtime launcher and binary path; intercepted at CLI startup
    # before runtime and compilation.
    "VLLM_TPU_EXPERIMENTAL_USE_RUST",
    "VLLM_TPU_EXPERIMENTAL_RVLLM_BINARY",
    "PYTHON_TRACER_LEVEL",
    "RAY_USAGE_STATS_ENABLED",
    "TPU_NAME",
    "USE_PHASED_PROFILER",
    # Raiden KV-transfer orchestration/identity only; consumed at serving time
    # by the KV connector and never affect the compiled graph.
    "TPU_RAIDEN_CONTROLLER_ADDRESS",
    "TPU_RAIDEN_ENGINE_ID",
    "TPU_RAIDEN_JOB_NAME",
    "TPU_RAIDEN_TRANSFER_PARALLELISM",
    "TPU_RAIDEN_TRANSFER_STREAMS",
    # Store-mode reshard/dispatch service addresses only. The advertised host
    # is the per-pod IP, so it must stay out of a key shared across pods.
    "TPU_RAIDEN_ADVERTISE_HOST",
    "TPU_RAIDEN_RESHARD_PORT_BASE",
    "TPU_RAIDEN_STORE_DISPATCH_PORT_BASE",
    "TPU_WORKER_ID",
    # Host VFIO device node selection; does not change the compiled XLA program.
    "TPU_VISIBLE_DEVICE_PATHS",
    # Pod/host orchestration identity under Kubernetes LeaderWorkerSet; varies
    # across hosts and deployments without changing the compiled XLA program.
    "LWS_WORKER_INDEX",
    "LWS_LEADER_ADDRESS",
    "VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE",
    "VLLM_XLA_CHECK_RECOMPILATION",
    "TPU_PARALLEL_PRECOMPILE",
    "TPU_PRECOMPILE_BIGGEST_FIRST",
    "TPU_PRECOMPILE_PEER_REPLAY",
    "TPU_PRECOMPILE_PEER_WAIT_S",
    "TPU_PRECOMPILE_TRACE_FIRST",
    # q38 W0 (runner/w0_step.py): host routing, external program selection
    # (already encoded in the W0 custom-op closure name), dry-run wall bound,
    # serve-mode markers, fault/failure test switches, and unwalked override.
    # None of these change any stock compiled executable.
    "VLLM_TPU_W0",
    "VLLM_TPU_W0_PROGRAM",
    "TPU_MK_PROGRAM_ROOT",
    "VLLM_TPU_W0_DRY_BOUND_MS",
    "VLLM_TPU_W0_PLANT_COMPILE_FAILURE",
    "VLLM_TPU_W0_MARKER_DIR",
    "VLLM_TPU_W0_PLANT_FAULT",
    "VLLM_TPU_W0_MIN_LIVE",
    "VLLM_TPU_W0_SERVE_UNWALKED",
    # The second program and its fewest live requests; the 32-slot program
    # enters only its own step model, under its own model tags.
    "VLLM_TPU_W0_PROGRAM_32",
    "VLLM_TPU_W0_MIN_LIVE_32",
    # KV-transfer wiring: transport selector, ports, staging leases, and
    # Stage-3 timeouts/probes. Same reasoning as the Raiden group above.
    # Every registry entry not named here joins the cache key, so omitting
    # these would recompile the world whenever an operator retuned a port.
    "TPU_KV_RESHARD_TRANSPORT",
    "TPU_KV_TRANSFER_PORT",
    "TPU_P2P_WAIT_PULL_TIMEOUT",
    "TPU_RAIDEN_INLINE_LOAD",
    "TPU_RAIDEN_POOL_STAGING_LEASES",
    "TPU_RAIDEN_STAGE3_DEFERRED_SUBMIT",
    "TPU_RAIDEN_STAGE3_REGISTRATION_WAIT_S",
    "TPU_RAIDEN_STAGE3_STATUS_PROBE_S",
    "TPU_RAIDEN_TEST_REGISTRATION_DELAY_S",
    # Host-only parked Stage-3 send registration on pipeline producers
    # (distributed/kv_transfer/stage3_send_park.py).
    "VLLM_TPU_STAGE3_PARK_SEND_REGISTRATION",
    # Run:AI streamer host buffer cap; changes CPU streaming buffers during
    # weight load. Any downstream shift in post-load HBM fragmentation and
    # KV block count is already hashed through cache_config.num_gpu_blocks below.
    "RUNAI_STREAMER_MEMORY_LIMIT",
    # Pipeline chunk sizing: scheduling and the extra token buckets, which
    # are keyed by shape inside the same cache.
    "TPU_PP_LONE_PROMPT_CHUNKS",
    "TPU_PP_EQUAL_COST_CHUNKS",
    "TPU_PP_CHUNK_SLACK",
    # The depth and transport of the hand-off between pipeline stages: it runs
    # outside the compiled forwards, which take the same inputs at any depth.
    "TPU_PP_HANDOFF_DEPTH",
    # Producer handoff prompt alignment runs in the scheduler before forward;
    # compiled graphs see the same bucketed inputs regardless of its value.
    "TPU_RAIDEN_HANDOFF_ALIGN_TOKENS",
    # Scheduler Mamba prefix-cache checkpoint retention (host-only).
    "VLLM_TPU_MAMBA_CHECKPOINT_RETENTION",
    "VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT",
    "TPU_PP_HANDOFF",
    "TPU_PP_RING_DEPTH",
    "TPU_PP_EXTRA_STEPS_IN_FLIGHT",
    # The chunk scheduler's waiting order (engine side): it changes which
    # requests/buckets a step carries, not the compiled programs.
    "TPU_PP_WARM_FIRST",
    "TPU_PP_WARM_FIRST_AGING",
    "TPU_PP_WARM_FIRST_TIER",
    "TPU_PP_WARM_FIRST_WINDOW",
    # Last pipeline stage replies from the output thread (host only;
    # runner/pp_last_async_output.py).
    "VLLM_TPU_PP_LAST_ASYNC_OUTPUT",
    # Last pipeline stage async output with a prefill-only MTP drafter (host
    # only: the drafter's graph is unchanged; runner/pp_last_async_drafter.py).
    "VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER",
    # Host-only CPU barriers during startup warmup (runner/tpu_runner.py
    # _pp_warmup_barrier); they change no compiled program.
    "TPU_PP_WARMUP_BARRIER",
    "TPU_PP_MTP_WARMUP_BARRIER",
    # Scheduler remote KV load pacing (host-only).
    "VLLM_TPU_KV_LOAD_STARTS_PER_STEP",
    # Scheduler steady-state decode KV bookkeeping fast path (host-only).
    "VLLM_TPU_KV_DECODE_FAST_PATH",
    # Packed H2D upload for mamba seed-copy index tensors (host-only; values
    # and compiled programs are unchanged).
    "VLLM_TPU_GDN_SEED_COPY_PACKED",
    "VLLM_TPU_GDN_SEED_COPY_PACKED_CHECK",
    # Array build of a crossing step's GDN seed-copy plan: host only, the same
    # uploads and programs (models/qwen4_exp/experimental/runner/inbuild_seed.py).
    # Host PLE rows gathered before dispatch and their id check
    # (ple_prefetch.py): the PLE layer reads the same rows.
    "VLLM_TPU_PLE_HOST_PREFETCH",
    "VLLM_TPU_PLE_HOST_PREFETCH_CHECK",
    "VLLM_TPU_INBUILD",
    "VLLM_TPU_INBUILD_CHECK",
    # Scheduler arrival prefix-cache LRU refresh and waiting prefix pinning (host-only).
    "VLLM_TPU_ARRIVAL_TOUCH",
    "VLLM_TPU_PIN_WAITING_PREFIX",
    "VLLM_TPU_PIN_WAITING_MAX_FRAC",
    "VLLM_TPU_PIN_WAITING_RESERVE_FRAC",
    # Host-only worker CPU pinning / probe / IRQ dump and stage timing disable.
    "VLLM_TPU_CPU_PIN",
    "VLLM_TPU_CPU_PIN_RESERVE",
    "VLLM_TPU_CPU_PIN_ENGINE",
    "VLLM_TPU_CPU_PIN_MIGRATE",
    "VLLM_TPU_CPU_PIN_SKIP_CPUS",
    "VLLM_TPU_CPU_IRQ_DUMP_S",
    "VLLM_TPU_CPU_PROBE_S",
    # Placement hook: process and thread CPU affinity only, read solely by
    # worker/cpu_pinning.py (affinity_config). MAIN is applied at worker
    # creation, before anything compiles, but a mask decides where threads run,
    # never what is compiled.
    "VLLM_TPU_AFFINITY_MAIN",
    "VLLM_TPU_AFFINITY_STEP",
    "VLLM_TPU_AFFINITY_RAIDEN",
    "VLLM_TPU_AFFINITY_ENGINE",
    "VLLM_TPU_AFFINITY_API",
    "VLLM_TPU_AFFINITY_TOPOLOGY",
    "VLLM_TPU_AFFINITY_POOL_WIDTH",
    "VLLM_TPU_STAGE_TIMING_OFF",
    "VLLM_TPU_SERIALIZE_COPY_WAIT",
    "VLLM_TPU_KVL_INWAIT",
    "VLLM_TPU_KVL_OFFTHREAD",
    "QWEN4_EXP_PD_LOCAL_ADMISSION",
    "VLLM_TPU_STAGE3_EARLY_TERMINAL_HOLD_S",
    "VLLM_TPU_BLOCK_TABLE_STAGE_INC",
    "VLLM_TPU_BLOCK_TABLE_STAGE_INC_CHECK",
    "VLLM_TPU_KV_TWIN_GROUPS",
    "VLLM_TPU_SAMPLING_COPY_FULL",
    "VLLM_TPU_L6_FENCE_SKIP",
    "VLLM_TPU_L6_STEADY_STEP",
    "VLLM_TPU_L6_STEADY_STEP_CHECK",
    "VLLM_TPU_L6_DECODE_CARRY",
    "VLLM_TPU_L6_DECODE_CARRY_CHECK",
    "VLLM_TPU_L6_CARRY_LEAN",
    "VLLM_TPU_L6_CARRY_LEAN_CHECK",
    "VLLM_TPU_L6_PREP_SHORT",
    "VLLM_TPU_L6_PREP_SHORT_CHECK",
    "VLLM_TPU_L6_TOKEN_LISTS",
    "VLLM_TPU_L6_TOKEN_LISTS_CHECK",
    "VLLM_TPU_L6_ADAPT_CARRY",
    "VLLM_TPU_L6_ADAPT_CARRY_CHECK",
    "VLLM_TPU_L6_ENGINE_ALLOC_FAST",
    "VLLM_TPU_L6_ENGINE_ALLOC_FAST_CHECK",
    "VLLM_TPU_L6_MK_CTX",
    "VLLM_TPU_L6_MK_CTX_CHECK",
    "VLLM_TPU_L6_MK_THIN_TT",
    "VLLM_TPU_L6_MK_THIN_TT_CHECK",
    "VLLM_TPU_L6_AOT_SKIP",
    "VLLM_TPU_L6_AOT_SKIP_CHECK",
    "VLLM_TPU_S3_SUBMARKS",
    "VLLM_TPU_S3_REGISTER_AHEAD_CLIP",
    # q38 L6-HOST lever harness (core/l6_ab.py): host-only windows and CHECK
    # bound, read per step, never at trace time.
    "VLLM_TPU_L6_AB_PERIOD_MS",
    "VLLM_TPU_L6_AB_CLASSES",
    "VLLM_TPU_L6_AB_STEPS",
    "VLLM_TPU_L6_AB_CONFIRM",
    "VLLM_TPU_L6_AB_DIR",
    "VLLM_TPU_L6_CHECK_STEPS",
    # Startup and host-side knobs: ports, two raiden startup checks, the
    # raiden offload storage tier, offload retry and drain limits, a
    # weight-load sync cadence, a debug log switch, and the local-rank
    # offsets, which move a worker to a different chip. The device each EP
    # rank runs on, which EP mesh programs compile in, is hashed on its own
    # (`ep_device_placement`).
    "DEBUG_TPU_LOCAL_RANK_OFFSET",
    "EXPERIMENTAL_RAIDEN_STORAGE_SKIP_PARALLELISM_CHECK",
    "RAIDEN_DISABLE_SINGLETON_WORKER",
    "RAIDEN_SHM_KEY",
    "RAIDEN_STORAGE_CAPACITY_GB",
    "RAIDEN_STORAGE_PATH",
    "RAIDEN_STORAGE_PROPERTIES",
    "RAIDEN_STORAGE_TYPE",
    # Compiles the same spec-decode artifacts, just eagerly at startup.
    "SPEC_WARMUP",
    "TORCH_TPU_BASE_PORT",
    "TORCH_TPU_MP_RENDEZVOUS_PORT",
    "TPU_LOCAL_RANK_OFFSET",
    "TPU_SHARDED_LOAD_SYNC_EVERY",
    "VLLM_TPU_DEBUG_PCP_LAYOUT",
    "VLLM_TPU_OFFLOAD_SAVE_RETRIES",
    "VLLM_TPU_OFFLOAD_TELEMETRY_S",
    "VLLM_TPU_OFFLOAD_WAIT_TIMEOUT_S",
    "VLLM_TPU_PREFIX_LOOKUP_LOG",
    # Host-tier offload eviction, victim, and hybrid-hit knobs are graph-neutral.
    # Host-tier offload classes, eviction, victim, and hybrid-hit knobs are
    # graph-neutral.
    "VLLM_TPU_OFFLOAD_TIER_CLASSES",
    "VLLM_TPU_OFFLOAD_TIER_CLASS_RATIO",
    "VLLM_TPU_OFFLOAD_TIER_KEY_ROWS",
    "VLLM_TPU_OFFLOAD_TIER_EVICT_POLICY",
    "VLLM_TPU_OFFLOAD_TIER_SLRU_PROBATION_FRAC",
    "VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED",
    "VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED",
    "VLLM_TPU_OFFLOAD_PROMPT_TAIL_UNIT",
    "VLLM_TPU_OFFLOAD_DIVERGENT_HITS",
    "VLLM_TPU_OFFLOAD_TIER_POLICY",
    "VLLM_TPU_OFFLOAD_VICTIM_ASYNC",
    "VLLM_TPU_OFFLOAD_YOUNG_GUARD",
    "VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE",
    "VLLM_TPU_OFFLOAD_LOAD_FENCE",
    # Affects only scheduler prefix-cache hit length and runtime GDN checkpoint
    # offsets.
    "VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP",
    # Scheduler block accounting for GDN/KDA groups only: block-table shapes and
    # num_gpu_blocks are the same either way, only the block ids differ.
    "TPU_SKIP_MAMBA_SCHEDULER_BLOCKS",
    # Host thread scheduling only.
    "VLLM_TPU_GIL_SWITCH_INTERVAL_US",
    # Logging only.
    "VLLM_TPU_LOG_POST_WARMUP_COMPILES",
    # Post-load / post-warmup host memory release telemetry and cache file drop.
    "VLLM_TPU_WARMUP_HOST_RELEASE",
    "VLLM_TPU_WARMUP_DROP_FILES",
    # Host-side call path into the same compiled graphs.
    "VLLM_TPU_SPLIT_DIRECT_CALL",
    # q38 SVGAP-3 LAND-PACE (which step names a held landed load; scheduler only)
    # and VERIFY-ASYNC (when the landing verify's read-back is waited for and
    # compared; the same read program): host only, every program is the same.
    "VLLM_TPU_LAND_PACE",
    "VLLM_TPU_VERIFY_ASYNC",
    # Picks between two nearly equal KV budgets; the KV block count it yields
    # is hashed on its own.
    "VLLM_TPU_KV_BUDGET_PIN_TOLERANCE",
    "TORCH_TPU_TIER2_COMPILATION_CACHE",
    "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT",
    # Reloads newly compiled executables from their serialized artifact to drop
    # compile-only host metadata without changing the artifact bytes.
    "VLLM_TPU_RELOAD_COMPILED_EXECUTABLE",
    # MFC-AR (models/qwen4_exp/experimental/collectives/moe_ar_h8.py): keyed
    # conditionally in _tpu_compile_env_factors() only when set, so unset
    # leaves compile-cache keys unchanged.
    "VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS",
    "VLLM_TPU_MOE_DECODE_AR_REDUCE",
    # Keyed only when on, through _TPU_COMPILE_ENV_KEYED_WHEN_ON.
    "VLLM_TPU_PADDING_STATE_BEFORE_ARM",
    "VLLM_TPU_DIRECT_DISPATCH",
    "VLLM_TPU_FP4_DECODE_EXPERTS",
    "VLLM_TPU_OFFLOAD_TIER_FIRST_TURN_PROBATION",
    "VLLM_TPU_VPS_GATHER_ONE",
    "VLLM_TPU_VFY_FOLD_STATE",
    "VLLM_TPU_MK_L47_SINK_OFF",
    "FUSED_MOE_DECODE_COMPACT_PREQUANT",
    "FUSED_MOE_DECODE_COMPACT_SMALL_ROWS",
    "FUSED_MOE_DECODE_FAST_BLOCK_TABLE",
    "FUSED_MOE_DECODE_FP8_PACKED_GATHER",
    "FUSED_MOE_DECODE_FP8_PACKED_SCALES",
    "FUSED_MOE_DECODE_KERNEL_ROUTED_PIPELINE",
    "FUSED_MOE_DECODE_RING10_FIT",
    "FUSED_MOE_DECODE_ROUTED_TILE_ROWS",
    "FUSED_MOE_DECODE_WEIGHT_RING_BUFFERS",
    "QWEN4_EXP_MOE_FP4",
    "QWEN4_EXP_PACK_COMPRESSED_K_128",
    "QWEN4_EXP_POOL_SIZING",
    "QWEN4_EXP_STATIC_POOL_FILL",
    "TPU_MOE_COMBINE_PRESORTED",
    "TPU_MOE_NONEP_COMBINE_PACKED",
    "TPU_MOE_NONEP_COMPACT_PREFILL",
    "TPU_MOE_NONEP_DISPATCH_CHUNKS",
    "TPU_MOE_NONEP_FAST_FP8_PACK",
    "TPU_MOE_NONEP_FP4_W4A8",
    "TPU_MOE_NONEP_FUSED_MLP",
    "TPU_MOE_NONEP_GATHER",
    "TPU_MOE_NONEP_GMM_BUCKET",
    "TPU_MOE_NONEP_GMM_EXPERTS_PER_VISIT",
    "TPU_MOE_NONEP_PERMUTE",
    "TPU_MOE_NONEP_RFORM_PORT",
    "TPU_MOE_NONEP_SORTED_COUNTS",
    "TPU_PP_PROFILE_AUTO_ROBUST",
    "TPU_PP_PROFILE_ROBUST_SLOPE",
    "TPU_QWEN4_HC_PREFILL_DOWN_ASM",
    "TPU_QWEN4_HC_PREFILL_FOLD",
    "TPU_QWEN4_HC_PREFILL_FUSED_MIX",
    "TPU_QWEN4_HC_PREFILL_NORM",
    "TPU_QWEN4_HC_PREFILL_ODD_TILES",
    "TPU_QWEN4_HC_PREFILL_PARTIAL_TILE",
    "TPU_SC_COMBINE_DENSE",
    "TPU_STREAMIDX_SC2_OVERLAP",
    "VLLM_TPU_B128_HC_DECODE_SAFE",
    "VLLM_TPU_C128_FAST_COLLECTIVES",
    "VLLM_TPU_C128_ROW53_FAST",
    "VLLM_TPU_C128_STEADY_STEP",
    "VLLM_TPU_DECODE_TP_AR",
    "VLLM_TPU_DECODE_TP_AR_MAX_ROWS",
    "VLLM_TPU_DECODE_TP_AR_PAD16",
    "VLLM_TPU_DECODE_TP_AR_VMEM",
    "VLLM_TPU_FP8_LINEAR_FAST_QUANT",
    "VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC",
    "VLLM_TPU_GDN_DIRECT_SOLVE",
    "VLLM_TPU_GDN_G1_BODY",
    "VLLM_TPU_GDN_G1_FAST_VMEM",
    "VLLM_TPU_GDN_LOG_TILE8_G1",
    "VLLM_TPU_GDN_META_NO_REPEAT",
    "VLLM_TPU_GDN_PACK_KB3_DMA",
    "VLLM_TPU_GDN_PAIR_VMEM_SAFE",
    "VLLM_TPU_GDN_PREFILL_BF16_QKV_2D",
    "VLLM_TPU_GDN_PREFILL_NO_ZERO_INIT",
    "VLLM_TPU_GDN_PREFILL_QKV_FROM_PROJ",
    "VLLM_TPU_GDN_PREFILL_VHEAD_TILE",
    "VLLM_TPU_GDN_SCATTER_FREE_META",
    "VLLM_TPU_GDN_SKIP_EMPTY_PER_SEQ",
    "VLLM_TPU_GDN_STEP_KERNEL_METADATA",
    "VLLM_TPU_GDN_V3_SINGLE_LAUNCH",
    "VLLM_TPU_HC_CMP_BLOCK_DMA",
    "VLLM_TPU_HC_CMP_SINGLE_PASS_VREG",
    "VLLM_TPU_HC_DECODE_PREFER_FUSED",
    "VLLM_TPU_HC_RESPECT_CONFIG_TILE",
    "VLLM_TPU_L6_ENVS_CACHE",
    "VLLM_TPU_L6_ENVS_CACHE_CHECK",
    "VLLM_TPU_L6_ENVS_CENSUS",
    "VLLM_TPU_L6_PREP_TRIMS",
    "VLLM_TPU_L6_PREP_TRIMS_CHECK",
    "VLLM_TPU_L6_SETUP_FREE",
    "VLLM_TPU_L6_SETUP_FREE_CHECK",
    "VLLM_TPU_LMH_FP8_DRAFT",
    "VLLM_TPU_LMH_FUSED_TOP_TOKENS",
    "VLLM_TPU_MK_GDN_VEC_SMALL",
    "VLLM_TPU_MK_HC_MIXER_FUSED",
    "VLLM_TPU_MK_MOE_EP_OVERLAP",
    "VLLM_TPU_MK_QSA_SELECT_OPT",
    "VLLM_TPU_MK_QSA_SMALL_BATCH",
    "VLLM_TPU_MK_QSA_TWIN_CHUNKS",
    "VLLM_TPU_MK_ROW52_HC_SEG_SCATTER",
    "VLLM_TPU_MK_ROW52_MOE",
    "VLLM_TPU_MK_ROW52_UNION_ATTN",
    "VLLM_TPU_MK_ROW52_WRITE_ALL",
    "VLLM_TPU_MK_ROW53_BATCHED8",
    "VLLM_TPU_MK_SCATTER_BF16_TRIM",
    "VLLM_TPU_MK_SCATTER_DUAL_CORE",
    "VLLM_TPU_MK_SMALL_AR_ONESHOT_MAX_B",
    "VLLM_TPU_MK_SMALL_BATCH_MB8",
    "VLLM_TPU_MK_SMALL_BATCH_SPARSE_MOE",
    "VLLM_TPU_MK_WHOLESTEP_B96_FAST",
    "VLLM_TPU_MK_WHOLESTEP_BS4_FAST",
    "VLLM_TPU_MK_WHOLESTEP_ROW52B_FAST",
    "VLLM_TPU_MK_WHOLESTEP_ROW52_FAST",
    "VLLM_TPU_MK_WHOLESTEP_ROW53_FAST",
    "VLLM_TPU_MK_WHOLESTEP_ROW54_FAST",
    "VLLM_TPU_MK_XLAYER_PREFETCH",
    "VLLM_TPU_MTP_DRAFT_FAST_QSA",
    "VLLM_TPU_MTP_DRAFT_NO_PREPICK",
    "VLLM_TPU_MTP_FAST_STEP",
    "VLLM_TPU_MTP_FUSED_INPUT_FP8",
    "VLLM_TPU_MTP_LOAD_FP8",
    "VLLM_TPU_MTP_PURE_W8A8_DECODE",
    "VLLM_TPU_PLE_FAST_DMA_PREFETCH",
    "VLLM_TPU_PLE_FUSED",
    "VLLM_TPU_PLE_FUSED_PRECISION",
    "VLLM_TPU_PLE_FUSED_TAP_MODE",
    "VLLM_TPU_PLE_FUSED_TILE",
    "VLLM_TPU_PLE_OWNED_GATHER_PCT",
    "VLLM_TPU_PLE_SPEC_RING_FOLD",
    "VLLM_TPU_PLE_WINDOW_RING",
    "VLLM_TPU_PLE_WINDOW_WRITE",
    "VLLM_TPU_PREFILL_2048_FAST",
    "VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8",
    "VLLM_TPU_Q38_DLF",
    "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE",
    "VLLM_TPU_QSA_DCP_FAST_VMEM",
    "VLLM_TPU_QSA_DCP_FUSED_GLOBAL_SORT",
    "VLLM_TPU_QSA_DCP_MERGE_TC_THRESHOLD",
    "VLLM_TPU_QSA_DRAFT_FUSED_DIRECT",
    "VLLM_TPU_QSA_FAST_DCP_STEP",
    "VLLM_TPU_QSA_INDEXER_KEY_LANES",
    "VLLM_TPU_QSA_INDEXER_TAIL_SKIP",
    "VLLM_TPU_QSA_INDEX_ROPE_DERIVED",
    "VLLM_TPU_QSA_LOAD_FP8",
    "VLLM_TPU_QSA_MAIN_KV_DMA_BATCH",
    "VLLM_TPU_QSA_MAIN_SORTFREE_COMPACT",
    "VLLM_TPU_QSA_PREFILL_ALIGN_DMA",
    "VLLM_TPU_QSA_PREFILL_EPI_FOLD",
    "VLLM_TPU_QSA_PREFILL_INDEXER_AUTO_KEY_LANES",
    "VLLM_TPU_QSA_PREFILL_INDEXER_BF16_REDUCE",
    "VLLM_TPU_QSA_PREFILL_INDEXER_BKV",
    "VLLM_TPU_QSA_PREFILL_INDEXER_CHUNK",
    "VLLM_TPU_QSA_PREFILL_INDEXER_DMA_OPTS",
    "VLLM_TPU_QSA_PREFILL_INDEXER_NO_COND",
    "VLLM_TPU_QSA_PREFILL_INDEXER_SHORT_BQ",
    "VLLM_TPU_QSA_PREFILL_INDEXER_STRIDED_128",
    "VLLM_TPU_QSA_PREFILL_LEAN",
    "VLLM_TPU_QSA_PREFILL_PAGE_ALIGN_QB",
    "VLLM_TPU_QSA_PREFILL_Q128_FALLBACK",
    "VLLM_TPU_QSA_PREFILL_QPREP_FUSED",
    "VLLM_TPU_QSA_PREFILL_QPROJ_FILL",
    "VLLM_TPU_QSA_PREFILL_QUERY_TILE",
    "VLLM_TPU_QSA_PREFILL_RING_PRODUCER",
    "VLLM_TPU_QSA_PREFILL_SC_BOUNDED_COPY",
    "VLLM_TPU_QSA_PREFILL_UNION_ALIGN_GATHER",
    "VLLM_TPU_QSA_PREFILL_UNION_ALPHA",
    "VLLM_TPU_QSA_PREFILL_UNION_BF16_SOFTMAX",
    "VLLM_TPU_QSA_PREFILL_UNION_CAP",
    "VLLM_TPU_QSA_PREFILL_UNION_COMPACT_REQS",
    "VLLM_TPU_QSA_PREFILL_UNION_COUNT",
    "VLLM_TPU_QSA_PREFILL_UNION_DOT16",
    "VLLM_TPU_QSA_PREFILL_UNION_FOS",
    "VLLM_TPU_QSA_PREFILL_UNION_GATHERED",
    "VLLM_TPU_QSA_PREFILL_UNION_GATHERED_LEAN",
    "VLLM_TPU_QSA_PREFILL_UNION_GATHER_CHUNKS",
    "VLLM_TPU_QSA_PREFILL_UNION_IN_PLACE",
    "VLLM_TPU_QSA_PREFILL_UNION_KV_TILE",
    "VLLM_TPU_QSA_PREFILL_UNION_LAZY_SHARE",
    "VLLM_TPU_QSA_PREFILL_UNION_LEAN_TILE",
    "VLLM_TPU_QSA_PREFILL_UNION_LISTED",
    "VLLM_TPU_QSA_PREFILL_UNION_MASK_VIEW",
    "VLLM_TPU_QSA_PREFILL_UNION_MIN_CONTEXT",
    "VLLM_TPU_QSA_PREFILL_UNION_SC_BITSET",
    "VLLM_TPU_QSA_PREFILL_UNION_SC_BITS_PLAN",
    "VLLM_TPU_QSA_PREFILL_UNION_SHARE_BITS",
    "VLLM_TPU_QSA_PREFILL_UNION_VGUARD_LEAN",
    "VLLM_TPU_QSA_PREFILL_UNION_VGUARD_NONE",
    "VLLM_TPU_QSA_PREFILL_UNION_WALK",
    "VLLM_TPU_QSA_PREFILL_UNION_WALK_PIPE",
    "VLLM_TPU_QSA_PREFILL_UNION_WALK_RING",
    "VLLM_TPU_QSA_QCHAIN",
    "VLLM_TPU_QSA_QCHAIN_EDITS",
    "VLLM_TPU_QSA_SCATTER_FREE_META",
    "VLLM_TPU_QSA_SC_GATHER_VMEM_FIT",
    "VLLM_TPU_QSA_TOKEN_SHARD_IQ_SLICE",
    "VLLM_TPU_QSA_UNION_BURST_ZERO",
    "VLLM_TPU_QSA_UNION_FAST_ISSUE",
    "VLLM_TPU_QSA_UNION_LOCAL_TAKE",
    "VLLM_TPU_QSA_ZERO_PREFIX_FAST",
    "VLLM_TPU_ROUTER_TOPK_FAST",
    "VLLM_TPU_OFFLOAD_HOST_HEADROOM_BYTES",
    "QWEN4_EXP_HOST_TIER_POLICY",
    "QWEN4_EXP_PD_DRAFT_CACHE",
    "VLLM_TPU_OFFLOAD_MOONCAKE",
    "VLLM_TPU_OFFLOAD_MOONCAKE_BATCH",
    "VLLM_TPU_OFFLOAD_MOONCAKE_BUFFER_MB",
    "VLLM_TPU_OFFLOAD_MOONCAKE_COPY",
    "VLLM_TPU_OFFLOAD_MOONCAKE_DEVICE",
    "VLLM_TPU_OFFLOAD_MOONCAKE_GET_TIMEOUT_S",
    "VLLM_TPU_OFFLOAD_MOONCAKE_GROUPS",
    "VLLM_TPU_OFFLOAD_MOONCAKE_KEY_PREFIX",
    "VLLM_TPU_OFFLOAD_MOONCAKE_LEAD",
    "VLLM_TPU_OFFLOAD_MOONCAKE_LOCAL_HOST",
    "VLLM_TPU_OFFLOAD_MOONCAKE_LOW",
    "VLLM_TPU_OFFLOAD_MOONCAKE_MASTER",
    "VLLM_TPU_OFFLOAD_MOONCAKE_MAX_OPS",
    "VLLM_TPU_OFFLOAD_MOONCAKE_METADATA",
    "VLLM_TPU_OFFLOAD_MOONCAKE_METADATA_PORT",
    "VLLM_TPU_OFFLOAD_MOONCAKE_PATH",
    "VLLM_TPU_OFFLOAD_MOONCAKE_POOL_GB",
    "VLLM_TPU_OFFLOAD_MOONCAKE_PROTOCOL",
    "VLLM_TPU_OFFLOAD_MOONCAKE_PUT_TIMEOUT_S",
    "VLLM_TPU_OFFLOAD_MOONCAKE_READ",
    "VLLM_TPU_OFFLOAD_MOONCAKE_SEGMENT_MB",
    "VLLM_TPU_OFFLOAD_MOONCAKE_STAGING",
    "VLLM_TPU_OFFLOAD_MOONCAKE_THREADS",
    "VLLM_TPU_OFFLOAD_POOL_DEMOTE",
    "VLLM_TPU_OFFLOAD_POOL_DEMOTE_BATCH",
    "VLLM_TPU_OFFLOAD_POOL_DEMOTE_LOW",
    "VLLM_TPU_OFFLOAD_POOL_DEMOTE_SERIAL",
    "VLLM_TPU_OFFLOAD_POOL_REGISTRY",
    "VLLM_TPU_OFFLOAD_POOL_WAIT_S",
    # Only changes LIBTPU_INIT_ARGS, which is hashed on its own.
    "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES",
    # A static expert placement permutes expert weights and router tables at
    # load (layers/adapter/expert_placement.py); every program is the unplaced
    # model's, so a placed server reuses its compile cache.
    "TPU_EXPERT_PLACEMENT",
    # Pooling: the static pooler is a separate backend="tpu" helper outside the
    # backbone graph, and the KV cap reaches the hash through num_gpu_blocks.
    "VLLM_TPU_STATIC_POOLER",
    "VLLM_TPU_POOLING_KV_CACHE_TOKENS",
    # `import torch_tpu` (via libtpu.configure_library_path()) sets this to
    # <site-packages>/libtpu/libtpu.so, so the raw path would change the key
    # with the venv prefix or mount path. get_libtpu_cache_key() already
    # identifies the loaded build without its path.
    "TPU_LIBRARY_PATH",
    # Host-only GC scheduling knobs: never affect compiled model graphs.
    "VLLM_TPU_GC_AT_WAITS",
    "VLLM_TPU_GC_FREEZE",
    "VLLM_TPU_GC_UNTRACK_TOKEN_LISTS",
    "VLLM_TPU_GC_GEN2_THRESHOLD",
    "VLLM_TPU_GC_GEN2_PERIOD_S",
    "VLLM_TPU_GC_CENSUS",
    # Host-only weight-load knob: never affects compiled model graphs.
    "VLLM_TPU_DRAFT_LOAD_INDEXED_SHARDS",
    # Host-only spec-decode staging knob: never affects compiled model graphs.
    "VLLM_TPU_PROPOSE_DEVICE_CONSTANTS",
    # Host-only VPS runtime, precompile-bound, PD prompt-tail, and prefix-cache
    # eviction knobs; none of them alter compiled XLA program semantics.
    "VLLM_TPU_VPS_WARM_DRAWS",
    "VLLM_TPU_VPS_STATS_EVERY",
    # Seeded sampling (runner/seedfix.py): admission of seeded requests and an
    # eager overlay of their rows on shared uniform draws; no traced code reads it.
    "VLLM_TPU_SEEDED_SAMPLING",
    "VLLM_TPU_VFY_WARM_ALIAS",
    "VLLM_TPU_L4_SAMP_FB_ORDER",
    "VLLM_TPU_L4_SAMP_SNAP",
    "VLLM_TPU_L4_VPS_STATS_ASYNC",
    "VLLM_TPU_SPEC_VERIFY_PRECOMPILE_SERVED_ONLY",
    "VLLM_TPU_SPEC_VERIFY_PRECOMPILE_MAX_SEQS",
    "VLLM_TPU_SPEC_VERIFY_PRECOMPILE_FULL_DRAFT_MAX_SEQS",
    "VLLM_TPU_PD_PROMPT_TAIL",
    "VLLM_TPU_PREFIX_DEMOTE_STALE_CHECKPOINT",
    # Host-only decode scheduler, engine-core, runner, GC, and precompile
    # orchestration knobs; none of these affect the compiled device program.
    "VLLM_TPU_ADMIT_OFF",
    "VLLM_TPU_ADMIT_OFF_DEFER",
    "VLLM_TPU_FAST_COMPILED_CALL",
    "VLLM_TPU_FAST_CALL_GUARD_MEMO",
    "VLLM_TPU_FAST_CALL_DROP_GLOBAL_STATE",
    "VLLM_TPU_FAST_CALL_LOG_EVERY",
    "VLLM_TPU_FAST_CALL_HELPERS",
    "VLLM_TPU_DEFER_FIN",
    "VLLM_TPU_FANIN_LATE",
    "VLLM_TPU_PREPROC_IN_WAIT",
    "VLLM_TPU_REASONING_COUNT_FAST",
    "VLLM_TPU_PROMPT_TOKEN_ARRAY",
    "VLLM_TPU_NEWREQ_BLKARR",
    "VLLM_TPU_NEWREQ_REFRESH_SKIP",
    "VLLM_TPU_LOG_STEP_BUCKETS",
    "VLLM_TPU_PAM_INCR",
    "VLLM_TPU_GC_WORKER",
    "VLLM_TPU_GC_WORKER_LOG",
    "VLLM_TPU_HD_REQVEC",
    "VLLM_TPU_HD_STAGE_CPU",
    "VLLM_TPU_L6_SEED_SPEC",
    # Async spec integer glue fold (runner/glue_fold.py): selects between the
    # four folded helper programs and stock ops; no model program changes.
    "VLLM_TPU_GLUE_FOLD",
    "VLLM_TPU_GLUE_FOLD_CHECK",
    "VLLM_TPU_PEER_REPLAY_CLAIMS",
    "VLLM_TPU_PEER_REPLAY_GROUPS",
    "VLLM_TPU_STAGE_TIMING_ONLY_WITH_SINK",
    "VLLM_TPU_PINNED_TOKEN_COPY",
    "VLLM_TPU_SAMPLING_PARAMS_REUSE",
    "VLLM_TPU_DEFER_PREV_RESULTS_WAIT",
    "VLLM_TPU_PD_CONSUMER_DEFER",
    # Warm-up only: more request counts of the same draft seed program.
    "VLLM_TPU_DRAFT_SEED_WARM_ALL",
    "VLLM_TPU_STAGE_ENTRIES_CACHE",
    "VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE",
    # Host-only: reuses an identical mamba slot-index upload (runner).
    "VLLM_TPU_MAMBA_INDICES_REUSE",
    "VLLM_TPU_STAGED_WALK_CLASS_GATHER",
    # Draft ASM host-only check/window switches (VLLM_TPU_DRAFT_ASM_FOLD,
    # _CARRY_LOOP, _ONE, and _CAP alter compiled programs and remain hashed).
    "VLLM_TPU_DRAFT_ASM_CHECK_STEPS",
    "VLLM_TPU_DRAFT_ASM_AB",
    "VLLM_TPU_DRAFT_ASM_CARRY_LOOP_AB",
    "VLLM_TPU_DRAFT_ASM_ONE_AB",
}

_NATIVE_TPU_COMPILE_ENV_VARS = (
    "LIBTPU_INIT_ARGS",
    "TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS",
    "TORCH_TPU_INTERNAL_XLA_OPTIONS",
    "XLA_FLAGS",
)

_VLLM_TPU_COMPILE_ENV_VARS = ("VLLM_KV_CACHE_LAYOUT",)

_RUNTIME_CACHE_KEY_PATHS = (
    # Pallas implementations execute behind torch custom-op boundaries, so
    # Dynamo's traced-file validation cannot see their source changes.
    "vllm_torchtpu/kernels",
    "vllm_torchtpu/megakernel/adapter/jax_bridge.py",
    "vllm_torchtpu/layers/core",
    "vllm_torchtpu/layers/adapter/attention.py",
    "vllm_torchtpu/layers/adapter/cp_attention.py",
    "vllm_torchtpu/layers/adapter/pcp_kv_gather.py",
    "vllm_torchtpu/layers/adapter/custom_ops",
    "vllm_torchtpu/layers/adapter/fused_moe.py",
    # The fused EP MoE op and the helper that registers it. Both sit behind a
    # torch custom-op boundary Dynamo cannot see through, and the kernel they
    # export is chosen from their source, so an edit here has to invalidate
    # the compiled executables like any other kernel change.
    "vllm_torchtpu/layers/adapter/fused_moe_ep.py",
    # Same for the TP decode MoE op, whose body this module builds.
    "vllm_torchtpu/layers/adapter/moe_tp_decode.py",
    # And the fused MoE decode op (`pallas::fused_moe_decode`), whose kernel
    # body this module builds with `jax_op`.
    "vllm_torchtpu/layers/adapter/fused_moe_decode.py",
    # And the mesh they export with: `build_ep_mesh` decides the axis, the
    # shape and the device order (the DeviceAssignment) the kernel runs on.
    "vllm_torchtpu/distributed/ep_mesh.py",
    "vllm_torchtpu/distributed/pcp.py",
    # Same reason: dcp.py owns the DCP kernels' mesh shape and device order.
    "vllm_torchtpu/distributed/dcp.py",
    "vllm_torchtpu/distributed/pallas_shapes.py",
    # Builds the hierrs_tc reduce-scatter op for the EP MoE combine.
    "vllm_torchtpu/distributed/hier_reduce_scatter.py",
    # Builds the vllm_torchtpu::pp_permute custom op for PP wave hand-off.
    "vllm_torchtpu/distributed/pp_shift.py",
    # Inlined only in Trace 2 of Qwen3.5 overlap warmup while Trace 1 pins cache_dir.
    "vllm_torchtpu/distributed/collectives.py",
    "vllm_torchtpu/layers/adapter/dense_sequence_parallel.py",
    "vllm_torchtpu/models/vllm/qwen3_next_patch.py",
    # `prefill_checkpoint_enabled` decides whether the GDN op traces with
    # prefill checkpoint operands or with constant None inputs.
    "vllm_torchtpu/gdn_pool_layout.py",
    # `resolve_subpage_packing_block_size` decides whether the RPA op is built
    # with a `subpage_split`, which scales its block tables. The packed and
    # padded layouts can share pool and block-table shapes.
    "vllm_torchtpu/kv_cache_spec_normalizer.py",
    "vllm_torchtpu/layers/adapter/linear_common.py",
    "vllm_torchtpu/layers/adapter/router_topk.py",
    "vllm_torchtpu/layers/adapter/quantization",
    "vllm_torchtpu/layers/adapter/vision_attention.py",
    "vllm_torchtpu/models/vllm/deepseek_v4/attention.py",
    # Builds the chip-pair wo_a o-fetch Pallas op.
    "vllm_torchtpu/models/vllm/deepseek_v4/attn_intra_chip.py",
    # `get_pallas_op_mesh` decides whether the DSv4 Pallas ops are built with
    # the wrapper mesh or with none, like `build_ep_mesh` above.
    "vllm_torchtpu/models/vllm/vllm_model_wrapper_context.py",
    # K3 custom-op registration, sharding, and Attention Residual bridges.
    "vllm_torchtpu/models/vllm/kimi_k3/collective_ops.py",
    "vllm_torchtpu/models/vllm/kimi_k3/layers.py",
    # The megakernel's torch bridge registers its step with torch_tpu's `jax_op`.
    "vllm_torchtpu/megakernel/adapter/jax_bridge.py",
)

# vLLM-Omni diffusion code, dropped from the hashed set above. Diffusion
# workers never compile through TpuCompilerAdaptor (OmniTpuPlatform does not
# support torch inductor and vLLM-Omni skips torch.compile), and nothing
# outside these paths imports their kernels, so they cannot change a cached
# executable; hashing them would only invalidate LLM compile caches.
_RUNTIME_CACHE_KEY_EXCLUDED_PATHS = (
    "vllm_torchtpu/kernels/diffusion_attention",
    "vllm_torchtpu/omni/attention.py",
    "vllm_torchtpu/omni/rope.py",
)

# Model directories may hold copy-on-write specializations of the reference
# kernels (`kernels/`) and the custom-op bridges that call them (`ops/` or
# `adapter/`), e.g. `models/<model>/kernels/` or `models/<model>/adapter/`.
# All sit behind the same custom-op boundaries as `vllm_torchtpu/kernels`, so
# they are hashed the same way. They are discovered rather than listed, so a
# model that adds one is covered without editing this file. Only directories
# with one of these names are discovered: a custom-op wrapper anywhere else in
# a model directory is hashed only if it is listed in _RUNTIME_CACHE_KEY_PATHS
# or registered by the model directory with `register_compile_cache_key`
# (below), which also adds the model's own settings.
_MODEL_KERNELS_ROOT = "vllm_torchtpu/models"
_MODEL_CACHE_KEY_DIRNAMES = ("kernels", "ops", "adapter", "sample")


def _model_cache_key_relpaths(repo_root: Path) -> list[str]:
    """Repo-relative `kernels/`, `ops/`, and `adapter/` dirs under models."""
    # TODO: (1) Hash only the served model's directories once a vllm_config ->
    # model-directory mapping exists; today every model's dirs share one key.
    # (2) Keep megakernel folders (e.g. `models/kimi_k3/megakernel/kernels/`,
    # planned in #2595) out of the key: megakernel steps compile with
    # `serializable=False` outside this cache, so hashing them only forces
    # recompiles.
    models_root = repo_root / _MODEL_KERNELS_ROOT
    return [
        path.relative_to(repo_root).as_posix()
        for dirname in _MODEL_CACHE_KEY_DIRNAMES
        for path in models_root.rglob(dirname)
        # A plain file named `ops` or `kernels` is not a package directory.
        if path.is_dir()
    ]


# Sources and settings that model directories add to the compile cache key
# (`register_compile_cache_key`) beyond the discovered `kernels/`, `ops/` and
# `adapter/` dirs: other files their graphs depend on, and their own settings, which are
# not in envs.py.
_MODEL_CACHE_KEY_PATHS: dict[str, tuple[str, ...]] = {}
# Per-owner callables that derive, from the VllmConfig, the model settings that
# can change a compiled graph; their results land under `model:<owner>` in the
# env factors.
_MODEL_ENV_FACTORS: dict[str, Callable[[VllmConfig], dict[str, Any]]] = {}
# Set once this process computed the compile hash; later registry changes raise.
_COMPILE_HASH_COMPUTED = False


def _source_root() -> Path:
    """The directory that holds the `vllm_torchtpu` package.

    Cache key paths (`_RUNTIME_CACHE_KEY_PATHS`, registered paths) are
    relative to it, e.g. `vllm_torchtpu/models/<model>/pool_layout.py`.
    """
    return Path(__file__).resolve().parents[2]


def register_compile_cache_key(
    owner: str,
    *,
    paths: tuple[str, ...] = (),
    env_factors: Callable[[VllmConfig], dict[str, Any]] | None = None,
) -> None:
    """Add a model directory's sources and settings to the compile cache key.

    `paths` are files or directories relative to the directory that holds
    the `vllm_torchtpu` package (`vllm_torchtpu/...`, not `src/...`), hashed
    like `_RUNTIME_CACHE_KEY_PATHS`; a path that is not an existing file or
    directory there raises. `env_factors(vllm_config)` derives from the config
    every setting the model's graphs, kernels and ops read that can change a
    compiled graph; its values must be JSON-serializable.

    The registry is per process: call this from runner-side code that runs
    in every process that compiles (worker included) before the first
    compile, such as the runner's `__init__`. Do not call it from the model
    directory's `register()`: this module imports torch, `torch_tpu` and vLLM,
    which `register()` must not import (docs/developers_guide/
    model_directories.md, "Imports"). Registering an owner again with the same paths and
    callable is a no-op; with different ones it raises, so two directories
    cannot share an owner name and silently drop one entry. A new owner
    registered after this process computed the compile hash raises too,
    since the AOT and piecewise keys already in use would not include it.
    """
    paths = tuple(paths)
    if owner in _MODEL_CACHE_KEY_PATHS:
        if (
            _MODEL_CACHE_KEY_PATHS[owner] != paths
            or _MODEL_ENV_FACTORS.get(owner) is not env_factors
        ):
            raise RuntimeError(
                f"register_compile_cache_key({owner!r}): the owner is already "
                "registered with different paths or env_factors"
            )
        return
    if _COMPILE_HASH_COMPUTED:
        raise RuntimeError(
            f"register_compile_cache_key({owner!r}) called after the compile "
            "hash was computed; register from runner-side code that runs before "
            "the first compile, such as the runner's __init__, not from register()"
        )
    root = _source_root()
    for rel_path in paths:
        path = root / rel_path
        if not (path.is_file() or path.is_dir()):
            raise ValueError(
                f"register_compile_cache_key({owner!r}): {rel_path!r} is not a "
                f"file or directory under {root}"
            )
    _MODEL_CACHE_KEY_PATHS[owner] = paths
    if env_factors is not None:
        _MODEL_ENV_FACTORS[owner] = env_factors


def _registered_cache_key_paths() -> tuple[str, ...]:
    return tuple(p for _, ps in sorted(_MODEL_CACHE_KEY_PATHS.items()) for p in ps)


def _iter_runtime_cache_key_files(repo_root: Path) -> list[Path]:
    """Return runtime source files that affect TPU custom-op lowering."""
    files_by_relpath: dict[str, Path] = {}

    for rel_path in (
        *_RUNTIME_CACHE_KEY_PATHS,
        *_model_cache_key_relpaths(repo_root),
        *_registered_cache_key_paths(),
    ):
        path = repo_root / rel_path
        if path.is_file():
            files_by_relpath[rel_path] = path
            continue
        if path.is_dir():
            for child in sorted(path.rglob("*.py")):
                child_relpath = child.relative_to(repo_root).as_posix()
                files_by_relpath[child_relpath] = child
            continue
        logger.warning("[TpuCompilerAdaptor] Cache key source path missing: %s", path)

    excluded_files = set(_RUNTIME_CACHE_KEY_EXCLUDED_PATHS)
    excluded_dirs = tuple(
        f"{rel_path}/" for rel_path in _RUNTIME_CACHE_KEY_EXCLUDED_PATHS
    )
    for relpath in [
        key
        for key in files_by_relpath
        if key in excluded_files or key.startswith(excluded_dirs)
    ]:
        del files_by_relpath[relpath]

    if envs.TPU_KERNEL_ITER_MODE:
        for relpath in _reloadable_kernel_relpaths(repo_root):
            files_by_relpath.pop(relpath, None)

    return [files_by_relpath[key] for key in sorted(files_by_relpath)]


def _reloadable_kernel_relpaths(repo_root: Path) -> list[str]:
    """Repo-relative paths of the hot-reloadable kernel modules.

    In kernel-iteration mode these execute eagerly outside the compiled
    pieces (splitting_ops in tpu_platform.py) and are re-lowered from source
    per process / per reload, so their bytes no longer affect the cached
    executables and are dropped from the cache key. Everything else in
    _RUNTIME_CACHE_KEY_PATHS and in the discovered `models/**/kernels/` and
    `models/**/ops/` directories (_model_cache_key_relpaths) stays hashed.
    """
    from vllm_torchtpu.compilation import kernel_reload

    relpaths = []
    for mod_name in kernel_reload.default_reload_modules():
        spec = importlib.util.find_spec(mod_name)
        origin = spec.origin if spec else None
        if not origin:
            logger.warning(
                "[TpuCompilerAdaptor] Cannot resolve reload module %s; its "
                "file stays in the cache key.",
                mod_name,
            )
            continue
        try:
            relpaths.append(Path(origin).resolve().relative_to(repo_root).as_posix())
        except ValueError:
            # Outside the repo root: never part of the hashed set anyway.
            continue
    return relpaths


# Knobs that change compiled programs, each with the values that leave its
# programs unchanged. A knob joins the compile factors only when set to another
# value (compared stripped and lower-cased), so an unset or off knob leaves every
# key unchanged. Most are not registered in envs.py and are read at trace or
# arming time by the qwen4_exp experimental code; a registered one is also in
# _TPU_COMPILE_ENV_IGNORED, so the registry loop never keys its default.
_TPU_COMPILE_ENV_KEYED_WHEN_ON: dict[str, tuple[str, ...]] = {
    # models/qwen4_exp/experimental/kernels/batched_rpa/flash_attention.py
    "VLLM_TPU_DECODE_ROW_ISOLATION": ("", "0"),
    # models/qwen4_exp/experimental/kernels/qsa_fused_union_keys.py
    "VLLM_TPU_QSA_DECODE_FUSED_UNION_THREADS": ("", "1"),
    # models/qwen4_exp/experimental/gdn_batched_only.py
    "VLLM_TPU_GDN_DECODE_BATCHED_ONLY": ("", "0"),
    # models/qwen4_exp/experimental/ops/gdn_attention_op.py
    "VLLM_TPU_GDN_NORM_WEIGHT_F32": ("", "0"),
    # models/qwen4_exp/experimental/moe_decode.py
    "FUSED_MOE_DECODE_KERNEL_AR2D_CHECK": ("", "0"),
    # models/qwen4_exp/experimental/kernels/gdn_v3/wrapper.py
    "VLLM_TPU_DECODE_ROWS_GLUE": ("", "0"),
    # Registered. runner/tpu_runner.py load_model: the padding state exists
    # when the fused MoE decode kernel arms, so its padding mask can arm.
    "VLLM_TPU_PADDING_STATE_BEFORE_ARM": ("", "0", "false", "no", "off"),
    "VLLM_TPU_FP4_DECODE_EXPERTS": ("", "0", "false", "no", "off"),
    "VLLM_TPU_VPS_GATHER_ONE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_VFY_FOLD_STATE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_L47_SINK_OFF": ("", "0", "false", "no", "off"),
    "FUSED_MOE_DECODE_COMPACT_PREQUANT": ("", "0", "false", "no", "off"),
    "FUSED_MOE_DECODE_COMPACT_SMALL_ROWS": ("", "0"),
    "FUSED_MOE_DECODE_FAST_BLOCK_TABLE": ("", "0", "false", "no", "off"),
    "FUSED_MOE_DECODE_FP8_PACKED_GATHER": ("", "0", "false", "no", "off"),
    "FUSED_MOE_DECODE_FP8_PACKED_SCALES": ("", "0", "false", "no", "off"),
    "FUSED_MOE_DECODE_KERNEL_ROUTED_PIPELINE": ("", "0", "false", "no", "off"),
    "FUSED_MOE_DECODE_RING10_FIT": ("", "0", "false", "no", "off"),
    "FUSED_MOE_DECODE_ROUTED_TILE_ROWS": ("", "0"),
    "FUSED_MOE_DECODE_WEIGHT_RING_BUFFERS": ("", "0"),
    "QWEN4_EXP_MOE_FP4": ("", "0", "false", "no", "off"),
    "QWEN4_EXP_PACK_COMPRESSED_K_128": ("", "0", "false", "no", "off"),
    "QWEN4_EXP_POOL_SIZING": ("", "hbm"),
    "QWEN4_EXP_STATIC_POOL_FILL": ("", "0"),
    "TPU_MOE_COMBINE_PRESORTED": ("", "0", "false", "no", "off"),
    "TPU_MOE_NONEP_COMBINE_PACKED": ("", "0", "false", "no", "off"),
    "TPU_MOE_NONEP_COMPACT_PREFILL": ("", "0", "false", "no", "off"),
    "TPU_MOE_NONEP_DISPATCH_CHUNKS": ("", "1"),
    "TPU_MOE_NONEP_FAST_FP8_PACK": ("", "0", "false", "no", "off"),
    "TPU_MOE_NONEP_FP4_W4A8": ("", "0", "false", "no", "off"),
    "TPU_MOE_NONEP_FUSED_MLP": ("", "0", "false", "no", "off"),
    "TPU_MOE_NONEP_GATHER": ("", "xla"),
    "TPU_MOE_NONEP_GMM_BUCKET": ("", "0"),
    "TPU_MOE_NONEP_GMM_EXPERTS_PER_VISIT": ("", "1"),
    "TPU_MOE_NONEP_PERMUTE": ("", "sorts"),
    "TPU_MOE_NONEP_RFORM_PORT": ("", "0", "false", "no", "off"),
    "TPU_MOE_NONEP_SORTED_COUNTS": ("", "0", "false", "no", "off"),
    "TPU_QWEN4_HC_PREFILL_DOWN_ASM": ("", "0", "false", "no", "off"),
    "TPU_QWEN4_HC_PREFILL_FOLD": ("", "0", "false", "no", "off"),
    "TPU_QWEN4_HC_PREFILL_FUSED_MIX": ("", "0", "false", "no", "off"),
    "TPU_QWEN4_HC_PREFILL_NORM": ("", "vpu"),
    "TPU_QWEN4_HC_PREFILL_ODD_TILES": ("", "0", "false", "no", "off"),
    "TPU_QWEN4_HC_PREFILL_PARTIAL_TILE": ("", "0", "false", "no", "off"),
    "TPU_SC_COMBINE_DENSE": ("",),
    "TPU_STREAMIDX_SC2_OVERLAP": ("", "0", "false", "no", "off"),
    "VLLM_TPU_B128_HC_DECODE_SAFE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_C128_FAST_COLLECTIVES": ("", "0", "false", "no", "off"),
    "VLLM_TPU_C128_ROW53_FAST": ("", "0", "false", "no", "off"),
    "VLLM_TPU_DECODE_TP_AR": ("",),
    "VLLM_TPU_DECODE_TP_AR_MAX_ROWS": ("",),
    "VLLM_TPU_DECODE_TP_AR_PAD16": ("",),
    "VLLM_TPU_DECODE_TP_AR_VMEM": ("", "0", "false", "no", "off"),
    "VLLM_TPU_FP8_LINEAR_FAST_QUANT": ("", "0", "false", "no", "off"),
    "VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC": ("", "0", "false", "no", "off"),
    "VLLM_TPU_GDN_DIRECT_SOLVE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_GDN_G1_BODY": ("", "0", "false", "no", "off"),
    "VLLM_TPU_GDN_G1_FAST_VMEM": ("", "0", "false", "no", "off"),
    "VLLM_TPU_GDN_LOG_TILE8_G1": ("", "0", "false", "no", "off"),
    "VLLM_TPU_GDN_META_NO_REPEAT": ("", "0", "false", "no", "off"),
    "VLLM_TPU_GDN_PACK_KB3_DMA": ("", "0", "false", "no", "off"),
    "VLLM_TPU_GDN_PAIR_VMEM_SAFE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_GDN_PREFILL_BF16_QKV_2D": ("", "0", "false", "no", "off"),
    "VLLM_TPU_GDN_PREFILL_NO_ZERO_INIT": ("", "0", "false", "no", "off"),
    "VLLM_TPU_GDN_PREFILL_QKV_FROM_PROJ": ("", "0", "false", "no", "off"),
    "VLLM_TPU_GDN_PREFILL_VHEAD_TILE": ("", "0"),
    "VLLM_TPU_GDN_SCATTER_FREE_META": ("", "0", "false", "no", "off"),
    "VLLM_TPU_GDN_SKIP_EMPTY_PER_SEQ": ("", "0", "false", "no", "off"),
    "VLLM_TPU_GDN_STEP_KERNEL_METADATA": ("", "0", "false", "no", "off"),
    "VLLM_TPU_GDN_V3_SINGLE_LAUNCH": ("", "0", "false", "no", "off"),
    "VLLM_TPU_HC_CMP_BLOCK_DMA": ("", "0", "false", "no", "off"),
    "VLLM_TPU_HC_CMP_SINGLE_PASS_VREG": ("", "0", "false", "no", "off"),
    "VLLM_TPU_HC_DECODE_PREFER_FUSED": ("", "0", "false", "no", "off"),
    "VLLM_TPU_HC_RESPECT_CONFIG_TILE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_LMH_FP8_DRAFT": ("", "0", "false", "no", "off"),
    "VLLM_TPU_LMH_FUSED_TOP_TOKENS": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_GDN_VEC_SMALL": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_HC_MIXER_FUSED": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_MOE_EP_OVERLAP": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_QSA_SELECT_OPT": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_QSA_SMALL_BATCH": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_QSA_TWIN_CHUNKS": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_ROW52_HC_SEG_SCATTER": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_ROW52_MOE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_ROW52_UNION_ATTN": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_ROW52_WRITE_ALL": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_ROW53_BATCHED8": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_SCATTER_BF16_TRIM": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_SCATTER_DUAL_CORE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_SMALL_AR_ONESHOT_MAX_B": ("", "0"),
    "VLLM_TPU_MK_SMALL_BATCH_MB8": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_SMALL_BATCH_SPARSE_MOE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_WHOLESTEP_B96_FAST": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_WHOLESTEP_BS4_FAST": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_WHOLESTEP_ROW52B_FAST": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_WHOLESTEP_ROW52_FAST": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_WHOLESTEP_ROW53_FAST": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_WHOLESTEP_ROW54_FAST": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MK_XLAYER_PREFETCH": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MTP_DRAFT_FAST_QSA": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MTP_DRAFT_NO_PREPICK": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MTP_FAST_STEP": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MTP_FUSED_INPUT_FP8": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MTP_LOAD_FP8": ("", "0", "false", "no", "off"),
    "VLLM_TPU_MTP_PURE_W8A8_DECODE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_PLE_FAST_DMA_PREFETCH": ("", "0", "false", "no", "off"),
    "VLLM_TPU_PLE_FUSED": ("", "0", "false", "no", "off"),
    "VLLM_TPU_PLE_FUSED_PRECISION": ("", "torch"),
    "VLLM_TPU_PLE_FUSED_TAP_MODE": ("", "slice"),
    "VLLM_TPU_PLE_FUSED_TILE": ("", "128"),
    "VLLM_TPU_PLE_OWNED_GATHER_PCT": ("", "0"),
    "VLLM_TPU_PLE_SPEC_RING_FOLD": ("", "0", "false", "no", "off"),
    "VLLM_TPU_PLE_WINDOW_RING": ("", "0", "false", "no", "off"),
    "VLLM_TPU_PLE_WINDOW_WRITE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_PREFILL_2048_FAST": ("", "0", "false", "no", "off"),
    "VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE": ("", "1", "true", "yes", "on"),
    "VLLM_TPU_QSA_DCP_FAST_VMEM": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_DCP_FUSED_GLOBAL_SORT": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_DCP_MERGE_TC_THRESHOLD": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_DRAFT_FUSED_DIRECT": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_FAST_DCP_STEP": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_INDEXER_KEY_LANES": ("", "0"),
    "VLLM_TPU_QSA_INDEXER_TAIL_SKIP": ("", "0"),
    "VLLM_TPU_QSA_INDEX_ROPE_DERIVED": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_LOAD_FP8": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_MAIN_KV_DMA_BATCH": ("", "0"),
    "VLLM_TPU_QSA_MAIN_SORTFREE_COMPACT": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_ALIGN_DMA": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_EPI_FOLD": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_INDEXER_AUTO_KEY_LANES": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_INDEXER_BF16_REDUCE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_INDEXER_BKV": ("", "256"),
    "VLLM_TPU_QSA_PREFILL_INDEXER_CHUNK": ("", "0"),
    "VLLM_TPU_QSA_PREFILL_INDEXER_DMA_OPTS": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_INDEXER_NO_COND": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_INDEXER_SHORT_BQ": ("", "0"),
    "VLLM_TPU_QSA_PREFILL_INDEXER_STRIDED_128": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_LEAN": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_PAGE_ALIGN_QB": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_Q128_FALLBACK": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_QPREP_FUSED": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_QPROJ_FILL": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_QUERY_TILE": ("", "0"),
    "VLLM_TPU_QSA_PREFILL_RING_PRODUCER": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_SC_BOUNDED_COPY": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_UNION_ALIGN_GATHER": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_UNION_ALPHA": ("", "0", "0.0"),
    "VLLM_TPU_QSA_PREFILL_UNION_BF16_SOFTMAX": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_UNION_CAP": ("", "12288"),
    "VLLM_TPU_QSA_PREFILL_UNION_COMPACT_REQS": ("", "0"),
    "VLLM_TPU_QSA_PREFILL_UNION_COUNT": ("", "0"),
    "VLLM_TPU_QSA_PREFILL_UNION_DOT16": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_UNION_FOS": ("", "0"),
    "VLLM_TPU_QSA_PREFILL_UNION_GATHERED": ("",),
    "VLLM_TPU_QSA_PREFILL_UNION_GATHERED_LEAN": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_UNION_GATHER_CHUNKS": ("", "4"),
    "VLLM_TPU_QSA_PREFILL_UNION_IN_PLACE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_UNION_KV_TILE": ("", "1024"),
    "VLLM_TPU_QSA_PREFILL_UNION_LAZY_SHARE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_UNION_LEAN_TILE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_UNION_LISTED": ("",),
    "VLLM_TPU_QSA_PREFILL_UNION_MASK_VIEW": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_UNION_MIN_CONTEXT": ("", "32768"),
    "VLLM_TPU_QSA_PREFILL_UNION_SC_BITSET": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_UNION_SC_BITS_PLAN": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_UNION_SHARE_BITS": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_UNION_VGUARD_LEAN": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_UNION_VGUARD_NONE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_PREFILL_UNION_WALK": ("", "0"),
    "VLLM_TPU_QSA_PREFILL_UNION_WALK_PIPE": ("", "0"),
    "VLLM_TPU_QSA_PREFILL_UNION_WALK_RING": ("", "0"),
    "VLLM_TPU_QSA_QCHAIN": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_QCHAIN_EDITS": ("", "1234"),
    "VLLM_TPU_QSA_SCATTER_FREE_META": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_SC_GATHER_VMEM_FIT": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_TOKEN_SHARD_IQ_SLICE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_UNION_BURST_ZERO": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_UNION_FAST_ISSUE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_UNION_LOCAL_TAKE": ("", "0", "false", "no", "off"),
    "VLLM_TPU_QSA_ZERO_PREFIX_FAST": ("", "0", "false", "no", "off"),
    "VLLM_TPU_ROUTER_TOPK_FAST": ("", "0", "false", "no", "off"),
}


def _tpu_compile_env_factors() -> dict[str, Any]:
    """Return TorchTPU plugin env values that can affect compilation."""
    factors = {}
    for name, getter in envs.environment_variables.items():
        if name in _TPU_COMPILE_ENV_IGNORED:
            continue
        try:
            val = getter()
            if name == "VLLM_TPU_MEGAKERNEL" and isinstance(val, str):
                val = val.replace(";", ",")
            factors[name] = val
        except Exception as exc:
            logger.warning(
                "Skipping TPU compile environment variable %s: %s", name, exc
            )
    # VLLM_TPU_FP4_DECODE_EXPERTS is registered in envs.py and keyed via
    # _TPU_COMPILE_ENV_KEYED_WHEN_ON so unset/off leaves factors unchanged.
    pe = os.environ.get("FUSED_MOE_DECODE_KERNEL_PRIME_EARLY", "").strip()
    if pe:
        factors["FUSED_MOE_DECODE_KERNEL_PRIME_EARLY"] = pe
    for name, off in _TPU_COMPILE_ENV_KEYED_WHEN_ON.items():
        val = os.environ.get(name, "").strip()
        if val.lower() not in off:
            factors[name] = val
    if envs.VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS:
        from vllm_torchtpu.models.qwen4_exp.experimental.collectives import moe_ar_h8

        factors.update(moe_ar_h8.compile_factors())
    for name in (
        "VLLM_TPU_QSA_STEP_PLAN",
        "VLLM_TPU_QSA_UNION_META_FIRST",
        "VLLM_TPU_QSA_SELECTED_SELECTS",
    ):
        val = os.environ.get(name, "").strip()
        if val:
            factors[name] = val
    return factors


def _model_env_factors(vllm_config: VllmConfig) -> dict[str, Any]:
    """Settings that registered model directories derive from `vllm_config`,
    keyed `model:<owner>` (empty when no directory registered)."""
    return {
        f"model:{owner}": model_factors(vllm_config)
        for owner, model_factors in sorted(_MODEL_ENV_FACTORS.items())
    }


def compute_tpu_compilation_hash(
    vllm_config: VllmConfig, *, include_kv: bool = True
) -> str:
    """Hash TPU-specific factors used by both AOT and piecewise caches."""
    global _COMPILE_HASH_COMPUTED
    _COMPILE_HASH_COMPUTED = True
    # Deferred: tpu_info imports Pallas, which this module otherwise avoids.
    from vllm_torchtpu.tpu_info import get_libtpu_cache_key

    cache_config = vllm_config.cache_config
    scheduler_config = vllm_config.scheduler_config
    spec = vllm_config.speculative_config
    factors: dict[str, Any] = {
        "torch": torch.__version__,
        "torch_tpu": importlib_metadata.version("torch-tpu"),
        "jax": importlib_metadata.version("jax"),
        "jaxlib": importlib_metadata.version("jaxlib"),
        "libtpu": get_libtpu_cache_key(),
        "env": {**_tpu_compile_env_factors(), **_model_env_factors(vllm_config)},
        "native_env": {name: os.getenv(name) for name in _NATIVE_TPU_COMPILE_ENV_VARS},
        # vLLM env vars that pick a different TPU program without changing
        # vLLM's config hash. The pooled GDN op compares the raw
        # VLLM_KV_CACHE_LAYOUT with "HND" (`_is_seq_along_lane_pool`), while
        # vLLM resolves HND and LBHNC to one layout.
        "vllm_env": {name: os.getenv(name) for name in _VLLM_TPU_COMPILE_ENV_VARS},
        "parallel": {
            "effective_data_parallel_size": utils.get_dp_size(
                vllm_config.parallel_config
            ),
        },
        "ep_device_placement": ep_device_placement_key(),
        # The GDN op traces with prefill checkpoint operands or with constant
        # None inputs depending on this gate. Its inputs (prefix_match_unit,
        # mamba_cache_mode, the PCP and DCP sizes, TPU_GDN_PREFILL_CHECKPOINT)
        # are hashed only through the outcome, so changing one of them without
        # flipping the gate keeps the cache.
        "gdn_prefill_checkpoint": prefill_checkpoint_enabled(vllm_config),
        "scheduler": {
            "max_model_len": vllm_config.model_config.max_model_len,
            "max_num_batched_tokens": scheduler_config.max_num_batched_tokens,
            "max_num_seqs": scheduler_config.max_num_seqs,
        },
        "speculative": {
            "model": spec.model if spec is not None else None,
            "draft_tensor_parallel_size": spec.draft_tensor_parallel_size
            if spec is not None
            else None,
            "num_speculative_tokens": spec.num_speculative_tokens
            if spec is not None
            else None,
        },
    }
    if include_kv:
        # TPU AOT graphs embed the KV tensor extent as a literal. Hash the
        # resolved block count, which every rank shares via kv_cache_config.
        # The raw per-worker num_gpu_blocks_override is a pre-alignment HBM
        # measurement that diverges by a few blocks across ranks (the executor
        # aligns the value actually used to min()); hashing it would split
        # ranks into separate cache dirs and force asymmetric recompiles.
        factors["kv_cache"] = {
            "gpu_memory_utilization": cache_config.resolved_gpu_memory_utilization,
            "num_gpu_blocks": cache_config.num_gpu_blocks,
        }

    repo_root = _source_root()
    hash_obj = hashlib.sha256(
        json.dumps(factors, sort_keys=True, separators=(",", ":")).encode()
    )
    for path in _iter_runtime_cache_key_files(repo_root):
        relpath = path.relative_to(repo_root).as_posix()
        hash_obj.update(relpath.encode())
        try:
            hash_obj.update(path.read_bytes())
        except OSError as exc:
            logger.warning(
                "[TpuCompilerAdaptor] Failed to read cache key source %s: %s",
                path,
                exc,
            )

    return hash_obj.hexdigest()[:10]


# TODO(geyuhao): Switch this cache-key hashing to upstream vllm.ir.util.hash_source
# once our local vLLM checkout exposes that helper.
def _ensure_tuple_output(graph: fx.GraphModule) -> tuple[fx.GraphModule, bool]:
    """Wrap a graph module to return a tuple if it returns a single tensor.

    aot_autograd requires graph outputs to be tuples. PiecewiseBackend
    sub-graphs may return a single tensor.

    Returns (wrapped_graph, was_wrapped).
    """
    output_node = None
    for node in graph.graph.nodes:
        if node.op == "output":
            output_node = node
            break

    if output_node is None:
        return graph, False

    output_args = output_node.args[0]
    if isinstance(output_args, (tuple, list)):
        return graph, False

    # Single return value — wrap in a tuple
    with graph.graph.inserting_before(output_node):
        output_node.args = ((output_args,),)
    graph.graph.lint()
    graph.recompile()
    return graph, True


def _single_size(compile_range: Range) -> int | None:
    """The token bucket a compile range pins, or None for a size range."""
    return compile_range.start if compile_range.is_single_size() else None


def artifact_store_enabled(vllm_config: VllmConfig) -> bool:
    """Whether `additional_config["tpu_artifact_store"]` turns the store on.

    Off by default (see TpuCompilerAdaptor._store_path and
    https://github.com/vllm-project/vllm-torchtpu/issues/3924 for what
    turning it on by default needs). Read from vllm_config, not an env var, so
    it reaches every engine process, including Ray DP engine actors.
    """
    from vllm_torchtpu.runner.utils import TPU_ARTIFACT_STORE_KEY

    config = getattr(vllm_config, "additional_config", None)
    if not isinstance(config, dict) or TPU_ARTIFACT_STORE_KEY not in config:
        return False
    enabled = config[TPU_ARTIFACT_STORE_KEY]
    if not isinstance(enabled, bool):
        raise ValueError(f"additional_config.{TPU_ARTIFACT_STORE_KEY} must be a bool")
    return enabled


def code_layout_overrides(size: int | None) -> dict[str, str]:
    """Return per-bucket XLA code-layout options for ``size``.

    Disables XLA deduplicated call outlining when the static token bucket is at
    most ``TPU_NO_CODE_FUNCTIONS_MAX_TOKENS`` tokens.
    """
    limit = envs.TPU_NO_CODE_FUNCTIONS_MAX_TOKENS
    if size is None or limit <= 0 or size > limit:
        return {}
    return {"xla_tpu_enable_deduplicated_calls": "DISABLED"}


def code_layout_options(size: int | None):
    """Context manager applying ``code_layout_overrides(size)`` during compile."""
    overrides = code_layout_overrides(size)
    if not overrides:
        return contextlib.nullcontext()
    from torch_tpu._internal.compiler_options import custom_compiler_options

    logger.info(
        "[TpuCompilerAdaptor] Compiling the %d-token program with %s",
        size,
        overrides,
    )
    return custom_compiler_options(overrides)


class TpuCompilerAdaptor(CompilerInterface):
    """CompilerInterface implementation for TPU.

    Delegates to TpuBackend which handles aot_autograd decomposition
    and FX->MLIR->PjRt compilation. Supports per-shape disk caching
    via pickle serialization of compiled executables.
    """

    name = "tpu"

    def __init__(self):
        self.cache_dir: str | None = None
        self._disable_cache = False
        self.prefix = ""
        # compute_tpu_compilation_hash of this run, set by compile_factors, which
        # vLLM calls before compiling. Part of the artifact store key.
        self._tpu_hash: str | None = None
        # vLLM's config hash of this run (hash of VllmConfig.compile_factors), set
        # by compile_factors. Part of the artifact store key: custom ops close
        # over config values the graph cannot show (e.g. the RPA kernel's
        # sm_scale, soft cap, sliding window and q/k/v scales behind an opaque
        # op name), and it covers the parallel layout, which the TPU hash
        # does not beyond the DP size.
        self._config_hash: str | None = None
        # additional_config["tpu_artifact_store"], also read in compile_factors.
        self._store_enabled = False

    def initialize_cache(
        self, cache_dir: str, disable_cache: bool = False, prefix: str = ""
    ) -> None:
        self.cache_dir = cache_dir
        self._disable_cache = disable_cache
        self.prefix = prefix

    def compile_factors(self, vllm_config: VllmConfig) -> CompileFactors:
        """Hash TPU runtime sources that sit behind custom-op boundaries."""
        self._tpu_hash = compute_tpu_compilation_hash(vllm_config)
        self._store_enabled = artifact_store_enabled(vllm_config)
        # vLLM's own hash of the config's compile factors (what its cache dir
        # folds in as "config"), needed only for the artifact store's key.
        self._config_hash = hash_config(vllm_config) if self._store_enabled else None
        return {"tpu": self._tpu_hash}

    def _rank_cache_dir(self) -> tuple[str, str] | None:
        """`(rank_dir, prefix)` of vLLM's per-rank cache dir, or None.

        vLLM gives each rank `<hash>/rank_<rank>_<dp_rank>/<prefix>`; any
        other layout (no cache dir, or a caller's own) yields None.
        """
        if self.cache_dir is None:
            return None
        rank_dir, prefix = os.path.split(os.path.normpath(self.cache_dir))
        if re.fullmatch(r"rank_\d+_\d+", os.path.basename(rank_dir)) is None:
            return None
        return rank_dir, prefix

    def _store_path(
        self,
        key: str,
        example_inputs: list[Any],
        was_wrapped: bool,
        fingerprint: str | None,
    ) -> str | None:
        """Where the artifact store keeps this bucket, or None if it is off.

        The store (`additional_config["tpu_artifact_store"]`) keys an artifact
        by what decides the compiled program -- this run's TPU compilation
        hash (kernel sources behind custom ops, compiler versions and flags,
        TPU env), vLLM's config hash (model, cache, parallel, compilation and
        the other configs: values custom ops bake into the program without
        showing them in the graph), the graph fingerprint, the concrete inputs
        and vLLM's per-(bucket, subgraph) key. vLLM's cache directory hash
        covers all of that plus vLLM's compile-relevant env vars and the
        contents of the files Dynamo traced; when only those change, vLLM's
        directory misses but the store still holds the artifact, and the
        bucket is replayed instead of traced, lowered and compiled again. An
        edit to a traced file that changes a value baked into a custom op
        without changing the graph is therefore not caught -- one reason the
        store is opt-in.

        The store is `<VLLM_CACHE_ROOT>/tpu_artifact_store`, next to vLLM's
        `torch_compile_cache`, so it is archived and restored with it. Only
        buckets compiled under `<VLLM_CACHE_ROOT>/torch_compile_cache` use it:
        not the profile run's `profile_cache`, kept off persistent storage so
        the free-HBM probe runs fresh, nor a cache dir set elsewhere.
        """
        # compile_factors sets the switch together with both hashes, so the
        # store is on only once they are known.
        if not self._store_enabled:
            return None
        assert self._tpu_hash is not None and self._config_hash is not None
        if fingerprint is None:
            return None
        rank = self._rank_cache_dir()
        root = os.path.abspath(vllm_envs.VLLM_CACHE_ROOT)
        compile_root = os.path.dirname(os.path.dirname(rank[0])) if rank else None
        if compile_root is None or os.path.abspath(compile_root) != os.path.join(
            root, "torch_compile_cache"
        ):
            # The profile run is expected here; anything else is a cache dir
            # the store does not cover.
            if compile_root is None or os.path.abspath(compile_root) != (
                os.path.join(root, "profile_cache")
            ):
                logger.warning_once(
                    "[TpuCompilerAdaptor] tpu_artifact_store is on, but the "
                    "compile cache dir %s is not under %s; the store is not "
                    "used for it.",
                    self.cache_dir,
                    os.path.join(root, "torch_compile_cache"),
                )
            return None
        store_root = os.path.join(root, "tpu_artifact_store")

        # A dynamic-shape graph's inputs carry symbolic sizes: int() on them
        # would fail or specialize, and the key would not describe one
        # program. Such graphs do not use the store.
        symbolic = (torch.SymInt, torch.SymFloat, torch.SymBool)

        def is_symbolic(value: Any) -> bool:
            if isinstance(value, torch.Tensor):
                return any(
                    isinstance(d, symbolic)
                    for d in (*value.shape, *value.stride(), value.storage_offset())
                )
            return isinstance(value, symbolic)

        if any(is_symbolic(value) for value in example_inputs):
            return None

        def meta(value: Any) -> Any:
            if isinstance(value, torch.Tensor):
                return (
                    str(value.dtype),
                    tuple(int(d) for d in value.shape),
                    tuple(int(d) for d in value.stride()),
                    int(value.storage_offset()),
                )
            if isinstance(value, (bool, int, float, str)):
                return value
            return type(value).__name__

        factors = json.dumps(
            [
                self._tpu_hash,
                self._config_hash,
                key,
                fingerprint,
                [meta(value) for value in example_inputs],
                was_wrapped,
            ],
            default=str,
        )
        return os.path.join(store_root, hashlib.sha256(factors.encode()).hexdigest())

    @staticmethod
    def _unwrap_compiled_fn(compiled_fn):
        inner_fn = compiled_fn

        def unwrap_fn(*args, **kwargs):
            result = inner_fn(*args, **kwargs)
            if isinstance(result, (tuple, list)) and len(result) == 1:
                return result[0]
            return result

        return unwrap_fn

    def _run_backend(
        self,
        graph: fx.GraphModule,
        example_inputs: list[Any],
        size: int | None = None,
    ) -> tuple[Callable[..., Any], Any | None]:
        """Compile `graph` with TpuBackend, and grab its serializable entry.

        Shared by `compile` and by `load`'s fallback, so a cache miss and a
        cold start reach the backend by exactly the same route.

        Returns (runnable, entry). The runnable still returns a tuple -- the
        caller applies the `_ensure_tuple_output` unwrap. `entry` is None when
        the backend attached no `serialize`, which it skips for dynamic-symint
        graphs and in debug mode (see TpuBackend.__call__).
        """
        # `_tpu_backend` calls detect_fake_mode(), which asserts a single
        # FakeTensorMode. The Dynamo tracing context's mode differs from the
        # example inputs' mode, so run under a context built from the example
        # inputs' own fake mode (consistent for detect_fake_mode). We also ensure
        # that mode has a ShapeEnv: with enable_serialization the bundled
        # AOTAutogradCache key computation (FxGraphCache._check_can_cache)
        # bypasses with "No shape env" when the tracing context has none, which
        # is fatal for these static graphs. An (empty) ShapeEnv yields empty
        # guards -- correct for static shapes -- and lets the artifact cache work.
        from torch._subclasses.fake_tensor import FakeTensor

        fake_mode = next(
            (t.fake_mode for t in example_inputs if isinstance(t, FakeTensor)), None
        )
        if fake_mode is not None and fake_mode.shape_env is None:
            fake_mode.shape_env = ShapeEnv()
        tracing_ctx = (
            torch._guards.TracingContext(fake_mode) if fake_mode is not None else None
        )
        # Each call builds one program. Kernels number their scheduling groups
        # from 1 within it, so the HLO, and with it torch_tpu's cache key, does
        # not depend on what this process compiled before: every rank then
        # builds the same key for a bucket and can hit an executable another
        # rank already put in the Tier-2 cache. Every kernel, reference or
        # per-model copy, takes its ids from the one process-wide counter.
        from vllm_torchtpu.kernels import scheduling_groups

        scheduling_groups.reset_scheduling_group_ids()
        # q38 W0 (runner/w0_step.py): name W0 HLO modules by model tag so XLA
        # dumps can match them with --xla_dump_hlo_module_re=model_w0.
        backend_kwargs: dict[str, Any] = {}
        if self.prefix.startswith("model_w0"):
            backend_kwargs["options"] = {"custom_module_name": self.prefix}
        with torch._guards.tracing(tracing_ctx), code_layout_options(size):
            compiled_fn = _tpu_backend(graph, example_inputs, **backend_kwargs)

        # Read `serialize` off the object TpuBackend returned, before any
        # wrapping: the unwrap below replaces it with a plain closure that does
        # not carry attributes, and the entry would be unreachable after that.
        entry = None
        serialize = getattr(compiled_fn, "serialize", None)
        if serialize is not None:
            try:
                entry = serialize()
            except Exception as e:
                logger.warning(
                    "[TpuCompilerAdaptor] serialize() failed, this graph will "
                    "not be cached: %s",
                    e,
                )
        return compiled_fn, entry

    def _reload_compiled(
        self,
        *,
        save_path: str | None,
        graph: fx.GraphModule,
        was_wrapped: bool,
        fingerprint: str | None,
        serialized: bytes | None,
    ) -> Callable[..., Any] | None:
        """Load the slim deserialized executable after its original was released.

        Short-term workaround until torch_tpu or libtpu stops retaining
        compile-only C++ metadata (see `executable_reload`). Evicts the Tier-1
        cache and loads the replacement from `save_path`, which `_save_handle`
        has already written, or from `serialized` when nothing was saved.

        Returns None if that load fails: the original executable is already
        released, so the caller has to recompile.
        """
        executable_reload.clear_tpu_tier1_cache()

        if serialized is None:
            assert save_path is not None
            reloaded_fn = self._replay(save_path, graph, was_wrapped, fingerprint)
            if reloaded_fn is None:
                logger.warning(
                    "[TpuCompilerAdaptor] Reload replay from %s failed after "
                    "release, recompiling.",
                    save_path,
                )
                return None
            logger.info(
                "[TpuCompilerAdaptor] Reloaded compiled executable from saved "
                "artifact %s",
                save_path,
            )
            return reloaded_fn

        try:
            reloaded_fn = _deserialize_entry(pickle.loads(serialized))
        except Exception as e:
            logger.warning(
                "[TpuCompilerAdaptor] Reload deserialization failed after "
                "release, recompiling: %s",
                e,
            )
            return None
        logger.info(
            "[TpuCompilerAdaptor] Reloaded compiled executable from serialized bytes"
        )
        return reloaded_fn

    def _compile_and_persist(
        self,
        *,
        key: str | None,
        save_path: str | None,
        graph: fx.GraphModule,
        orig_graph: fx.GraphModule,
        example_inputs: list[Any],
        was_wrapped: bool,
        fingerprint: str | None,
        size: int | None = None,
    ) -> tuple[Callable[..., Any], bool]:
        """Compile `graph`, save its entry to `save_path`, and rebuild its runnable.

        Returns `(runnable, saved)`. Runs the backend itself rather than taking
        its runnable, so no caller frame keeps the CompileAndLoad executable
        alive while `_reload_compiled` (or `_replay`) loads the replacement.
        `orig_graph` is the caller's untouched graph, copied again only if a
        fallback recompile is needed.
        """
        if self.prefix in _PUBLISHED_FAILURES:
            try:
                plant = _PUBLISHED_FAILURES[self.prefix]
                if plant is not None:
                    raise RuntimeError(plant)
                with executable_reload.track_compilation() as compile_tracker:
                    compiled_fn, entry = self._run_backend(
                        graph, example_inputs, size=size
                    )
            except Exception as e:
                self._publish_failure(key, fingerprint, e)
                raise
        else:
            with executable_reload.track_compilation() as compile_tracker:
                compiled_fn, entry = self._run_backend(graph, example_inputs, size=size)

        def save(target_entry: Any | None, target_graph: fx.GraphModule) -> bool:
            assert key is not None and save_path is not None
            return self._save_handle(
                key,
                save_path,
                target_entry,
                target_graph,
                was_wrapped,
                fingerprint,
            )

        # Saving *before* `_reload_compiled` serializes the executable once,
        # and reload replays that file instead of serializing it again.
        saved = save_path is not None and save(entry, graph)
        if entry is None or not compile_tracker.compiled_now:
            entry = None
            if saved:
                # Run the artifact just saved, not the in-process compile
                # result: the latter keeps device tensors alive once it has
                # run, which a runnable rebuilt from the artifact does not.
                # That HBM would otherwise count against the KV budget measured
                # after the profile run, so a rank that compiled the profile
                # bucket sizes a smaller KV cache than one that replayed or
                # loaded it -- across the ranks of one start under peer replay,
                # and between a cold start and the warm start after it, whose
                # different block counts then give the backbone a different
                # compile-cache key. The rebuilt runnable is what replaying
                # ranks and warm starts run.
                assert save_path is not None
                reloaded = self._replay(save_path, graph, was_wrapped, fingerprint)
                if reloaded is not None:
                    compiled_fn = reloaded
                    # The in-process result holds reference cycles.
                    gc.collect()
            return compiled_fn, saved

        serialized = None
        if not saved:
            try:
                serialized = pickle.dumps(entry, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception as e:
                logger.warning(
                    "[TpuCompilerAdaptor] Failed to serialize entry for reload, "
                    "keeping CompileAndLoad executable: %s",
                    e,
                )
                return compiled_fn, False

        try:
            executable_reload.release_entry_executables(entry)
        except TypeError as e:
            logger.warning_once(
                "[TpuCompilerAdaptor] Keeping CompileAndLoad executable because "
                "reload does not support this CompiledArtifact (%s). Unset "
                "VLLM_TPU_RELOAD_COMPILED_EXECUTABLE to silence this warning.",
                str(e),
            )
            return compiled_fn, saved

        # `entry` now lives on disk or in `serialized`, and its leaf executables
        # are cleared: drop the entry and runnable (and break reference cycles)
        # so nothing outside Tier-1 holds the executable while
        # `_reload_compiled` evicts Tier-1 and loads the copy.
        entry = None
        del compiled_fn
        gc.collect()
        reloaded_fn = self._reload_compiled(
            save_path=save_path,
            graph=graph,
            was_wrapped=was_wrapped,
            fingerprint=fingerprint,
            serialized=serialized,
        )
        if reloaded_fn is not None:
            return reloaded_fn, saved

        # Recompile from the caller's graph: TpuBackend mutates the graph it
        # compiles, so `graph` is no longer a pristine input.
        fallback_graph, _ = _ensure_tuple_output(copy.deepcopy(orig_graph))
        compiled_fn, entry = self._run_backend(
            fallback_graph, example_inputs, size=size
        )
        if saved:
            assert save_path is not None
            saved = save(entry, fallback_graph)
            if not saved:
                with contextlib.suppress(OSError):
                    os.remove(save_path)
        return compiled_fn, saved

    def _save_handle(
        self,
        key: str,
        path: str,
        entry: Any | None,
        graph: fx.GraphModule,
        was_wrapped: bool,
        fingerprint: str | None,
    ) -> bool:
        """Write the bundled entry for `graph` to `path`. True if it landed.

        With no entry, logs and returns `False`. `fingerprint` is
        `_graph_fingerprint(graph)` taken before the backend ran, as a peer
        replaying this artifact computes it.
        """
        if entry is None:
            logger.info(
                "[TpuCompilerAdaptor] No serializable artifact for %s; it "
                "will be recompiled on the next start",
                path,
            )
            return False
        tmp_path = f"{path}.{uuid.uuid4().hex}.tmp"
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            payload = TpuCompilationHandle(
                key=key,
                entry=entry,
                signature=shape_variants.graph_signature(graph),
                was_wrapped=was_wrapped,
                fingerprint=fingerprint,
            )
            if fingerprint is not None:
                fp_tmp = f"{path}{_FP_SUFFIX}.{os.getpid()}.tmp"
                try:
                    with open(fp_tmp, "w") as f:
                        f.write(fingerprint)
                    os.replace(fp_tmp, path + _FP_SUFFIX)
                except OSError:
                    with contextlib.suppress(OSError):
                        os.remove(fp_tmp)
            else:
                with contextlib.suppress(OSError):
                    os.remove(path + _FP_SUFFIX)
            # Write-then-rename: a crash or a full disk partway through
            # pickling a 400 MB entry would otherwise leave a truncated file
            # that the next run reads back as a corrupt artifact.
            # Write the .fp sidecar before moving `path` into place so any
            # peer discovering `path` already sees its sidecar.
            # The temp name is unique per attempt, like _link_artifact's: two
            # writers of the same path (e.g. pods sharing a cache root, which
            # can share a PID) must not interleave into one temp file.
            with open(tmp_path, "wb") as f:
                pickle.dump(payload, f)
            os.replace(tmp_path, path)
            logger.info("[TpuCompilerAdaptor] Saved compiled artifact to %s", path)
            return True
        except Exception as e:
            # Non-fatal by design: a failed save costs a recompile next run,
            # which is strictly better than persisting something unloadable.
            logger.warning("[TpuCompilerAdaptor] Failed to save artifact: %s", e)
            with contextlib.suppress(OSError):
                os.remove(tmp_path)
            return False

    def _replay(
        self,
        path: str,
        graph: fx.GraphModule,
        was_wrapped: bool,
        fingerprint: str | None = None,
    ) -> Callable[..., Any] | None:
        """Rebuild the runnable saved at `path`, or None to recompile.

        Every rejection here costs one recompile and nothing else, so this is
        deliberately strict: an artifact is replayed only if it is the current
        format and was built from a graph with this one's input signature.
        With `fingerprint` (another rank's artifact), it must also have been
        built from exactly this graph.
        """
        try:
            with open(path, "rb") as f:
                payload = pickle.load(f)
        except Exception as e:
            logger.warning("[TpuCompilerAdaptor] Unreadable artifact %s: %s", path, e)
            return None

        reason = None
        if not isinstance(payload, TpuCompilationHandle):
            reason = f"unexpected payload type {type(payload).__name__}"
        elif payload.entry is None:
            reason = "no bundled entry"
        elif payload.signature != shape_variants.graph_signature(graph):
            # Not what makes the bundled entry safe -- that comes from wrapper
            # and executable being one object, with no lookup left to drift.
            # This is the same check BucketExecutables.get already applies to
            # the in-memory hand-over, extended across processes, and it earns
            # its place because nothing else validates the entry against the
            # graph: torch_tpu injects a synthetic cache_info and stubs out
            # generate_guards_expression, and replaying a pickle we wrote
            # ourselves never goes through AOTAutogradCache.try_load.
            # Placeholders only, so a changed graph *body* still passes -- that
            # is compute_tpu_compilation_hash's job, not this one.
            reason = (
                f"graph signature changed ({payload.signature} vs "
                f"{shape_variants.graph_signature(graph)})"
            )
        elif payload.was_wrapped != was_wrapped:
            reason = "output-tuple wrapping differs from the saved graph"
        elif fingerprint is not None and payload.fingerprint != fingerprint:
            reason = (
                f"built from a different graph ({payload.fingerprint} vs {fingerprint})"
            )
        if reason is not None:
            logger.warning(
                "[TpuCompilerAdaptor] Ignoring artifact %s: %s", path, reason
            )
            return None

        try:
            return _deserialize_entry(payload.entry)
        except Exception as e:
            logger.warning(
                "[TpuCompilerAdaptor] Could not replay artifact %s, recompiling: %s",
                path,
                e,
            )
            return None

    @staticmethod
    def parse_cache_dir(cache_dir: str | None) -> tuple[str, str, str] | None:
        """Return `(cache_hash_dir, rank_dir, prefix)` for a `rank_<r>_<dp>` dir."""
        if not cache_dir:
            return None
        own = os.path.normpath(cache_dir)
        rank_path, prefix = os.path.split(own)
        rank_dir = os.path.basename(rank_path)
        if re.fullmatch(r"rank_\d+_\d+", rank_dir) is None:
            return None
        return os.path.dirname(rank_path), rank_dir, prefix

    def _peer_paths(self, key: str, allowed_dirs: set[str] | None = None) -> list[str]:
        """Where the other ranks have saved their artifact for `key`.

        vLLM gives each rank its own `<hash>/rank_<rank>_<dp_rank>/<prefix>`
        cache dir, so another rank's artifact for the same bucket sits at the
        same relative path under its `rank_*` dir. Any DP rank counts: the
        owner of a bucket can be in another DP group of the host, and the
        fingerprint check decides whether its artifact fits. Only dirs on this
        host's disk are seen unless the cache root is shared.
        """
        parsed = self.parse_cache_dir(self.cache_dir)
        if parsed is None:
            return []
        cache_hash_dir, _, prefix = parsed
        assert self.cache_dir is not None
        mine = os.path.join(os.path.normpath(self.cache_dir), key)
        if allowed_dirs is not None:
            return sorted(
                p
                for rank_dir in allowed_dirs
                for p in (os.path.join(cache_hash_dir, rank_dir, prefix, key),)
                if p != mine and os.path.exists(p)
            )
        pattern = os.path.join(
            glob.escape(cache_hash_dir),
            "rank_*_*",
            glob.escape(prefix),
            glob.escape(key),
        )
        return sorted(p for p in glob.glob(pattern) if p != mine)

    def _mark_failed(self, key: str, fingerprint: str) -> None:
        """Tell this host's waiting ranks that this rank will not save `key`.

        The marker holds `fingerprint`, so only ranks tracing the same graph
        stop waiting. Writing it (not just opening it) also refreshes the mtime
        of a marker left by an earlier run.
        """
        assert self.cache_dir is not None
        marker = os.path.join(self.cache_dir, key + _FAILED_SUFFIX)
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            with open(marker, "w") as f:
                f.write(fingerprint)
        except OSError as e:
            logger.warning(
                "[TpuCompilerAdaptor] Could not write %s; ranks waiting for this "
                "range will wait out TPU_PRECOMPILE_PEER_WAIT_S: %s",
                marker,
                e,
            )

    def _clear_failed(self, key: str) -> None:
        """Drop a marker an earlier run left for `key`, now that it is saved."""
        assert self.cache_dir is not None
        with contextlib.suppress(OSError):
            os.remove(os.path.join(self.cache_dir, key + _FAILED_SUFFIX))

    def _peer_failed(
        self,
        key: str,
        fingerprint: str,
        allowed_dirs: set[str] | None = None,
    ) -> str | None:
        """A marker another rank tracing this graph left this run for `key`."""
        for path in self._peer_paths(key + _FAILED_SUFFIX, allowed_dirs=allowed_dirs):
            with contextlib.suppress(OSError):
                if os.path.getmtime(path) < _PROCESS_START:
                    continue
                with open(path) as f:
                    if f.read() == fingerprint:
                        return path
        return None

    @staticmethod
    def _peer_fingerprint_matches(path: str, fingerprint: str) -> bool:
        """Check `<path>.fp` before unpickling to skip mismatched graphs."""
        fp_path = path + _FP_SUFFIX
        try:
            with open(fp_path) as f:
                peer_fp = f.read().strip()
        except OSError:
            return False
        if peer_fp == fingerprint:
            return True
        logger.warning(
            "[TpuCompilerAdaptor] Ignoring artifact %s: "
            "built from a different graph (%s vs %s)",
            path,
            peer_fp,
            fingerprint,
        )
        return False

    def _replay_from_peer(
        self,
        key: str,
        graph: fx.GraphModule,
        was_wrapped: bool,
        fingerprint: str,
    ) -> tuple[Callable[..., Any], str] | None:
        """Replay the artifact another rank saved for this bucket.

        Waits for one to appear inside `wait_for_peer_artifact`. Returns the
        runnable and the peer's path, or None to compile: nothing appeared in
        time, a rank compiling this graph left a marker saying it will not save
        it, or what appeared was built from a different graph -- then the ranks
        do not trace the same program and waiting on would not help.
        """
        deadline = time.monotonic() + getattr(_peer_wait, "timeout_s", 0.0)
        allowed = getattr(_peer_wait, "allowed_dirs", None)

        paths = self._peer_paths(key, allowed_dirs=allowed)
        while not paths and time.monotonic() < deadline:
            if self.prefix in _PUBLISHED_FAILURES:
                self._raise_if_published(key, fingerprint, allowed_dirs=allowed)
            failed = self._peer_failed(key, fingerprint, allowed_dirs=allowed)
            if failed is not None:
                logger.info(
                    "[TpuCompilerAdaptor] %s: its owner could not save it; "
                    "compiling it here instead of waiting",
                    failed,
                )
                return None
            time.sleep(_PEER_POLL_S)
            paths = self._peer_paths(key, allowed_dirs=allowed)
        # Try each peer's artifact, not just the first: with peers in other
        # process groups, the first path can be one this rank must refuse.
        seen_inodes: set[tuple[int, int]] = set()
        for path in paths:
            if not self._peer_fingerprint_matches(path, fingerprint):
                continue
            try:
                st = os.stat(path)
                inode = (st.st_dev, st.st_ino)
            except OSError:
                continue
            if inode in seen_inodes:
                continue
            compiled_fn = self._replay(path, graph, was_wrapped, fingerprint)
            if compiled_fn is not None:
                return compiled_fn, path
            seen_inodes.add(inode)
        return None

    def _publish_failure(
        self, key: str | None, fingerprint: str | None, e: Exception
    ) -> None:
        """Record this rank's failed compile of a published tag and write a
        peer-visible JSON marker at ``<artifact>.compile_failed`` when caching
        with a graph fingerprint."""
        error = f"{type(e).__name__}: {e}"[:_FAILURE_CHARS]
        rank = _this_rank()
        path = ""
        if fingerprint is not None and key is not None and self.cache_dir is not None:
            path = os.path.join(self.cache_dir, key + FAILED_SUFFIX)
            marker = {
                "prefix": self.prefix,
                "key": key,
                "class": "compile",
                "error": error,
                "fingerprint": fingerprint,
                "rank": rank,
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "process_start": _PROCESS_START,
                "written": time.time(),
            }
            tmp = f"{path}.{os.getpid()}.tmp"
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(tmp, "w") as f:
                    json.dump(marker, f)
                os.replace(tmp, path)
                logger.error(
                    "[TpuCompilerAdaptor] Compile of %s (%s) failed on rank %d; "
                    "published to the ranks waiting for it at %s: %s",
                    self.prefix,
                    key,
                    rank,
                    path,
                    error,
                )
            except Exception as w:
                logger.warning(
                    "[TpuCompilerAdaptor] Could not publish the failed compile of "
                    "%s (%s) at %s, its peers wait up to %.0f s: %s",
                    self.prefix,
                    key,
                    path,
                    envs.TPU_PRECOMPILE_PEER_WAIT_S,
                    w,
                )
                with contextlib.suppress(OSError):
                    os.remove(tmp)
                path = ""
        _compile_failures[self.prefix] = CompileFailure(
            prefix=self.prefix,
            key=key or "",
            rank=rank,
            cls="compile",
            error=error,
            path=path,
            peer=False,
        )

    def _raise_if_published(
        self,
        key: str,
        fingerprint: str,
        allowed_dirs: set[str] | None = None,
    ) -> None:
        """Raise ``PeerCompileFailed`` if another rank on this host published a
        matching compile-failure marker for ``key`` during this process."""
        for path in self._peer_paths(key + FAILED_SUFFIX, allowed_dirs=allowed_dirs):
            try:
                with open(path) as f:
                    m = json.load(f)
                written, host, fp = float(m["written"]), m["host"], m["fingerprint"]
            except Exception:
                continue  # being replaced, or not a marker: read again next poll
            why = None
            if written < _PROCESS_START:
                why = (
                    f"written at {written:.0f}, before this process started "
                    f"({_PROCESS_START:.0f})"
                )
            elif host != socket.gethostname():
                why = f"written on host {host}"
            elif fp != fingerprint:
                why = f"for another graph ({fp} vs {fingerprint})"
            if why is not None:
                if path not in _ignored_markers:
                    _ignored_markers.add(path)
                    logger.warning(
                        "[TpuCompilerAdaptor] Ignoring failure marker %s: %s",
                        path,
                        why,
                    )
                continue
            failure = CompileFailure(
                prefix=self.prefix,
                key=key,
                rank=int(m["rank"]),
                cls=str(m["class"]),
                error=str(m["error"]),
                path=path,
                peer=True,
            )
            _compile_failures[self.prefix] = failure
            logger.error(
                "[TpuCompilerAdaptor] Rank %d published its failed compile of %s "
                "(%s); not waiting for the artifact: %s",
                failure.rank,
                self.prefix,
                key,
                failure.error,
            )
            raise PeerCompileFailed(failure)

    @staticmethod
    def _link_artifact(src: str, dst: str) -> bool:
        """Make `dst` the same file as `src`: a hard link, a copy if `src`
        is on another filesystem. True if `dst` now exists."""
        # Unique per attempt: ranks on hosts sharing a cache root can share a
        # PID, and a shared name could make the copy fallback write through
        # another rank's hard link.
        tmp = f"{dst}.{uuid.uuid4().hex}.tmp"
        try:
            # Already linked (e.g. a bucket replayed from the store): rename
            # onto a link of the same file is a no-op that would leave `tmp`.
            with contextlib.suppress(OSError):
                if os.path.samefile(src, dst):
                    return True
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            src_fp = src + _FP_SUFFIX
            if os.path.exists(src_fp):
                dst_fp = dst + _FP_SUFFIX
                fp_tmp = f"{dst_fp}.{os.getpid()}.tmp"
                try:
                    try:
                        os.link(src_fp, fp_tmp)
                    except OSError:
                        shutil.copyfile(src_fp, fp_tmp)
                    os.replace(fp_tmp, dst_fp)
                except OSError:
                    with contextlib.suppress(OSError):
                        os.remove(fp_tmp)
            try:
                os.link(src, tmp)
            except OSError:
                shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
            # rename(2) leaves both names when they are one file already.
            with contextlib.suppress(OSError):
                os.remove(tmp)
            return True
        except Exception as e:
            logger.warning(
                "[TpuCompilerAdaptor] Could not link %s to %s: %s", src, dst, e
            )
            with contextlib.suppress(OSError):
                os.remove(tmp)
            return False

    def compile(
        self,
        graph: fx.GraphModule,
        example_inputs: list[Any],
        compiler_config: dict[str, Any],
        compile_range: Range,
        key: str | None = None,
    ) -> tuple[Callable[..., Any] | None, Any | None]:
        """Compile a Dynamo-level FX graph to a TPU PjRt executable.

        Delegates to TpuBackend which handles aot_autograd + fx_to_mlir
        + compile_mlir internally.

        Called once per (subgraph, token bucket). vLLM keeps the returned
        callable for this process and writes the returned handle into its
        compilation cache directory, where a later process reads it back and
        passes it to `load`. The handle is therefore an on-disk format.

        Returning `(fn, None)` means "usable now, but nothing was persisted" --
        vLLM will call `compile` again next run.
        """
        # A bucket this graph cannot serve, or one an earlier trace of the same
        # model already built, is not compiled here (see shape_variants).
        size = _single_size(compile_range)
        if key is not None and size is not None:
            elsewhere = shape_variants.runnable_for(self.cache_dir, key, graph, size)
            if elsewhere is not None:
                return elsewhere, None

        logger.info(
            "[TpuCompilerAdaptor] Compiling FX graph for range %s",
            compile_range,
        )

        save_path = (
            os.path.join(self.cache_dir, key)
            if key is not None
            and self.cache_dir is not None
            and not self._disable_cache
            else None
        )
        if self._store_enabled and self._disable_cache:
            # VLLM_DISABLE_COMPILE_CACHE=1 is rejected at startup; this covers
            # vLLM turning its compile cache off for any other reason (e.g.
            # force_disable_caches), as compile_ranges does for peer replay.
            logger.warning_once(
                "[TpuCompilerAdaptor] tpu_artifact_store has no effect while "
                "vLLM's compile cache is disabled: the store keeps and replays "
                "that cache's artifacts. Every bucket compiles; enable the "
                "compile cache to use the store."
            )

        compiled_fn, handle = self._compile_or_replay(
            graph,
            example_inputs,
            save_path,
            key,
            label=f"range {compile_range}",
            size=size,
        )

        # Offer this bucket to later traces of the same model, so a graph that
        # refuses it reuses this runnable instead of building a second
        # executable for it (see shape_variants.BucketExecutables).
        if key is not None and size is not None:
            shape_variants.remember(self.cache_dir, key, graph, compiled_fn)
        return compiled_fn, handle

    def _compile_or_replay(
        self,
        graph: fx.GraphModule,
        example_inputs: list[Any],
        save_path: str | None,
        key: str | None,
        *,
        label: str,
        try_local: bool = False,
        size: int | None = None,
    ) -> tuple[Callable[..., Any], tuple[str, str, bool] | None]:
        """Compile `graph` or replay a local/peer artifact when `save_path` is set."""
        # aot_autograd (inside TpuBackend) requires tuple outputs. Deep-copied
        # first because _ensure_tuple_output rewrites the output node in place
        # and vLLM keeps its own reference to `graph`. Only the output node
        # moves, so the placeholder signature is unaffected.
        orig_graph = graph
        graph = copy.deepcopy(orig_graph)
        graph, was_wrapped = _ensure_tuple_output(graph)

        compiled_fn: Callable[..., Any] | None = None
        handle: tuple[str, str, bool] | None = None
        if try_local and save_path is not None and os.path.exists(save_path):
            logger.info(
                "[TpuCompilerAdaptor] Loading compiled artifact from %s", save_path
            )
            compiled_fn = self._replay(save_path, graph, was_wrapped)
            if compiled_fn is not None and key is not None:
                handle = (key, save_path, was_wrapped)

        # Another rank of this host compiled, or is compiling, this bucket:
        # replay its artifact instead of tracing, lowering and compiling it
        # again. The artifact is the one vLLM's compile cache already holds for
        # that rank; this rank's cache entry becomes a hard link to it.
        # Peer replay and the artifact store both replay an artifact another
        # rank (or another vLLM cache dir) saved, so with either on the
        # artifact records the graph fingerprint, and replay checks it. With
        # the store on and peer replay off, a rank can therefore still replay
        # a bucket another rank compiled, through the store. With both off,
        # nothing replays another rank's artifact and none records a
        # fingerprint: `load` replays a rank's own artifact without one, and a
        # peer with replay on refuses it.
        # A rank-dependent graph always records its rank-salted fingerprint:
        # `load` checks it (see there).
        caching = save_path is not None
        rank_dependent = caching and graph_is_rank_dependent(graph)
        fingerprint = (
            _graph_fingerprint(graph)
            if compiled_fn is None
            and save_path is not None
            and (
                envs.TPU_PRECOMPILE_PEER_REPLAY or self._store_enabled or rank_dependent
            )
            else None
        )
        store_path = (
            self._store_path(key, example_inputs, was_wrapped, fingerprint)
            if compiled_fn is None and save_path is not None and key is not None
            else None
        )
        if compiled_fn is None and save_path is not None:
            assert key is not None
            peer = None
            # The artifact store first: a hit needs no waiting and no compile.
            if store_path is not None and os.path.exists(store_path):
                stored = self._replay(store_path, graph, was_wrapped, fingerprint)
                if stored is not None:
                    peer = (stored, store_path)
            if (
                peer is None
                and fingerprint is not None
                and envs.TPU_PRECOMPILE_PEER_REPLAY
            ):
                peer = self._replay_from_peer(key, graph, was_wrapped, fingerprint)
            if peer is not None:
                compiled_fn, peer_path = peer
                logger.info(
                    "[TpuCompilerAdaptor] Replayed %s from %s",
                    label,
                    peer_path,
                )
                handle = (
                    (key, save_path, was_wrapped)
                    if self._link_artifact(peer_path, save_path)
                    else None
                )
                if store_path is not None and peer_path != store_path:
                    self._link_artifact(peer_path, store_path)

        if compiled_fn is None:
            # Persist torch's bundled AOTAutograd entry -- the aot_autograd wrapper
            # metadata and the compiled executable as one object. It has to be one
            # object: `load` cannot rebuild a wrapper from a fresh trace and pair
            # it with a separately-fetched executable, because nothing at that
            # point can check the two describe the same program, and a mismatch is
            # only observable once the program runs -- as e0102
            # RuntimeProgramInputMismatch if the padded input buffers differ in
            # size, and as a silently wrong result if they happen not to.
            #
            # When the Tier-3 C++ persistent cache is active torch_tpu also keeps
            # the PJRT binary itself (torch_tpu_tier3/*.bin); that covers the
            # recompile path in `load`, not this one.
            compiled_fn, saved = self._compile_and_persist(
                key=key,
                save_path=save_path,
                graph=graph,
                orig_graph=orig_graph,
                example_inputs=example_inputs,
                was_wrapped=was_wrapped,
                fingerprint=fingerprint,
                size=size,
            )
            handle = (
                (key, save_path, was_wrapped)
                if saved and key is not None and save_path is not None
                else None
            )
            if saved and store_path is not None:
                assert save_path is not None
                self._link_artifact(save_path, store_path)

            # Under peer replay, other ranks of the host may be waiting for this
            # artifact: say so when it will not come, so they compile it now.
            if fingerprint is not None and envs.TPU_PRECOMPILE_PEER_REPLAY:
                assert key is not None
                if handle is None:
                    self._mark_failed(key, fingerprint)
                else:
                    self._clear_failed(key)

        if was_wrapped:
            # Undo _ensure_tuple_output on the result side, so callers see the
            # single tensor the original graph returned.
            compiled_fn = self._unwrap_compiled_fn(compiled_fn)
        return compiled_fn, handle

    def load(
        self,
        handle: Any,
        graph: fx.GraphModule,
        example_inputs: list[Any],
        graph_index: int,
        compile_range: Range,
    ) -> Callable[..., Any]:
        """Rebuild a compiled runnable from the artifact `compile` saved.

        This is the warm-start path, and the reason a warm start is minutes
        rather than tens of minutes: FX->MLIR lowering and XLA compilation are
        both skipped. Replaying torch's bundled AOTAutograd entry restores the
        wrapper and the executable together, so there is no point at which a
        freshly traced wrapper could be paired with the wrong program.

        Falls back to a real compile whenever the artifact is missing, stale,
        or built from a different graph. That is never wrong, only slower --
        and with the Tier-3 C++ cache active it is not even much slower, since
        torch_tpu serves the PJRT binary natively.
        """
        assert isinstance(handle, tuple) and len(handle) == 3
        key, path, _saved_was_wrapped = handle
        size = _single_size(compile_range)
        # Screened on the load path too, and for a second reason beyond
        # "unsupported bucket": vLLM's key is (subgraph, bucket) with no graph
        # identity, so without this a re-traced variant would adopt an artifact
        # another trace compiled (see shape_variants.runnable_for).
        elsewhere = shape_variants.runnable_for(self.cache_dir, key, graph, size)
        if elsewhere is not None:
            return elsewhere

        logger.info("[TpuCompilerAdaptor] Loading compiled artifact from %s", path)

        # Same deepcopy + output-tuple rewrite as `compile`, so the graph the
        # artifact is checked against is shaped the way it was when saved.
        orig_graph = graph
        graph = copy.deepcopy(orig_graph)
        graph, was_wrapped = _ensure_tuple_output(graph)

        # A rank-dependent graph's artifact must carry this rank's salted
        # fingerprint. Caches written before the salt existed may hold a
        # peer's artifact hard-linked into this rank's dir (an earlier peer
        # replay), which would compute the peer's shard: such an artifact, or
        # one with no fingerprint, is recompiled once and overwritten below.
        rank_fingerprint = None
        rank_dependent = graph_is_rank_dependent(graph)
        if rank_dependent:
            rank_fingerprint = _graph_fingerprint(graph)
        compiled_fn = (
            None
            if rank_dependent and rank_fingerprint is None
            else self._replay(path, graph, was_wrapped, rank_fingerprint)
        )
        if compiled_fn is None:
            fingerprint = (
                rank_fingerprint
                if rank_dependent
                else (
                    _graph_fingerprint(graph)
                    if envs.TPU_PRECOMPILE_PEER_REPLAY or self._store_enabled
                    else None
                )
            )
            # Self-heal: overwrite the artifact vLLM will hand us again next
            # run. Without this a single stale entry recompiles forever.
            can_save = self.cache_dir is not None and not self._disable_cache
            compiled_fn, saved = self._compile_and_persist(
                key=key,
                save_path=path if can_save else None,
                graph=graph,
                orig_graph=orig_graph,
                example_inputs=example_inputs,
                was_wrapped=was_wrapped,
                fingerprint=fingerprint,
                size=size,
            )
            # The save replaced `path` with a new file, so a store entry that
            # was a link to the stale one would still hand out the stale
            # artifact on the next miss: point it at the new file.
            store_path = self._store_path(key, example_inputs, was_wrapped, fingerprint)
            if saved and store_path is not None:
                self._link_artifact(path, store_path)

        if was_wrapped:
            compiled_fn = self._unwrap_compiled_fn(compiled_fn)

        # A loaded bucket is offered to later traces exactly like a compiled
        # one, so a graph that refuses this bucket reuses this runnable instead
        # of replaying the artifact into a second HBM program region.
        if size is not None:
            shape_variants.remember(self.cache_dir, key, graph, compiled_fn)
        return compiled_fn

    def compile_keyed(
        self,
        graph: fx.GraphModule,
        example_inputs: list[Any],
        key: str,
    ) -> Callable[..., Any]:
        """Compile or replay a graph keyed by `key` (without shape_variants)."""
        cache_key = (self.cache_dir, key)
        cached = _KEYED_RUNNABLES.get(cache_key)
        if cached is not None:
            return cached

        save_path = (
            os.path.join(self.cache_dir, key)
            if self.cache_dir is not None and not self._disable_cache
            else None
        )
        compiled_fn, _ = self._compile_or_replay(
            graph,
            example_inputs,
            save_path,
            key,
            label=key,
            try_local=True,
        )
        _KEYED_RUNNABLES[cache_key] = compiled_fn
        return compiled_fn


def tpu_compilation_cache_subdir(
    vllm_config: VllmConfig,
    kind: str,
    *,
    include_kv: bool = True,
) -> str:
    """Return `<base>/<kind>/<10-char digest>` for profile or helper cache."""
    import inspect

    import vllm.envs as vllm_envs
    from vllm.compilation import caching

    base_dir = vllm_config.compilation_config.cache_dir or vllm_envs.VLLM_CACHE_ROOT
    upstream_factors = inspect.unwrap(caching.aot_compile_hash_factors)
    factors: list[Any] = [
        *upstream_factors(vllm_config),
        compute_tpu_compilation_hash(vllm_config, include_kv=include_kv),
    ]
    digest = hashlib.sha256(str(factors).encode()).hexdigest()[:10]
    return os.path.join(base_dir, kind, digest)


def agree_all_ranks(ok: bool) -> bool:
    """True only if every rank passes `ok` (a MIN all-reduce on the world CPU
    group). Lets the ranks fail a rank-dependent compile together."""
    import torch.distributed as dist

    if (
        not (dist.is_available() and dist.is_initialized())
        or dist.get_world_size() == 1
    ):
        return ok
    group = None
    with contextlib.suppress(Exception):
        from vllm.distributed.parallel_state import get_world_group

        group = get_world_group().cpu_group
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())
