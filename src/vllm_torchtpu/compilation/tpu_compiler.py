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
import threading
import time
from collections.abc import Callable
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import torch
import torch._guards
import torch.fx as fx
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch_tpu._internal.compile._backend import TpuBackend
from vllm.compilation.compiler_interface import CompilerInterface
from vllm.config import VllmConfig
from vllm.config.utils import CompileFactors, Range

from vllm_torchtpu import envs, utils
from vllm_torchtpu.compilation import executable_reload, shape_variants
from vllm_torchtpu.compilation.graph_fingerprint import (  # noqa: F401 (re-export)
    _RANK_DEPENDENT_OPS,
    _graph_fingerprint,
    _rank_salt,
    mark_rank_dependent,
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
_PROCESS_START = time.time()

_peer_wait = threading.local()

def graph_is_rank_dependent(graph: fx.GraphModule) -> bool:
    """Whether `graph` (or a submodule) calls a rank-dependent op: its artifacts are salted
    with the rank, so no peer ever replays them and waiting for a peer's is pointless."""
    try:
        return any(
            _rank_salt(module.code)
            for _, module in graph.named_modules()
            if isinstance(module, fx.GraphModule)
        )
    except Exception:
        return False


def agree_all_ranks(ok: bool) -> bool:
    """True only if every rank passes `ok` (a MIN all-reduce on the world CPU group).

    Lets the ranks fail a rank-dependent compile together: a rank that failed alone would leave
    its peers running an SPMD program it never joins, or waiting on an artifact it never saves
    (w04 j-05391f11: one rank's VMEM OOM left the other seven idle ~62 min).
    """
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return ok
    group = None
    try:
        from vllm.distributed.parallel_state import get_world_group

        group = get_world_group().cpu_group
    except Exception:
        pass
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


@contextlib.contextmanager
def wait_for_peer_artifact(timeout_s: float):
    """Within this block, `compile` waits up to `timeout_s` for another rank
    of this host to save the bucket, and replays it, before compiling it.

    Outside it, `compile` still replays an artifact a peer has already saved,
    but does not wait for one.
    """
    _peer_wait.timeout_s = timeout_s
    try:
        yield
    finally:
        _peer_wait.timeout_s = 0.0


def replay_peer_group(graph: fx.GraphModule) -> list[tuple[int, int]] | None:
    """The (global rank, local rank) pairs of this host whose `graph` has this
    rank's fingerprint, in local-rank order: the ranks that can replay each
    other's artifacts. A collective over the world CPU group, so every rank
    must call it for the same subgraph; None if that is not possible.

    Ranks in different process groups trace different code even with
    rank-agnostic inputs, since a collective names its group in the graph
    (a DCP4 decode under TP8 has two DCP groups, so two fingerprints). Dealing
    ranges over all ranks of the host then makes about half the owners the
    wrong group's, whose artifacts never match; dealing them within the group
    makes every owner's artifact replayable.
    """
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return None
    try:
        from vllm.distributed.parallel_state import get_world_group

        group = get_world_group().cpu_group
        fingerprint = _graph_fingerprint(graph)
        if fingerprint is None:
            return None
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        host = os.uname().nodename
        mine = (dist.get_rank(), local_rank, host, fingerprint)
        gathered: list[Any] = [None] * dist.get_world_size(group)
        dist.all_gather_object(gathered, mine, group=group)
    except Exception as e:  # noqa: BLE001 - grouping is an optimization only
        logger.warning("[TpuCompilerAdaptor] peer grouping unavailable: %s", e)
        return None
    peers = sorted(
        (r, lr) for r, lr, h, fp in gathered if h == host and fp == fingerprint
    )
    return sorted(peers, key=lambda p: p[1])


@contextlib.contextmanager
def replay_only_from(global_ranks: set[int] | None):
    """Within this block, `compile` replays only artifacts saved by these ranks."""
    _peer_wait.peer_ranks = global_ranks
    try:
        yield
    finally:
        _peer_wait.peer_ranks = None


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
    # TPU_RAIDEN_ADVERTISE_HOST is the pod IP in the P/D recipes, so hashing it
    # gives every pod its own cache directory and no archive ever loads.
    "TPU_RAIDEN_ADVERTISE_HOST",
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
    "VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE",
    "VLLM_XLA_CHECK_RECOMPILATION",
    "TPU_PARALLEL_PRECOMPILE",
    "TPU_PRECOMPILE_BIGGEST_FIRST",
    "TPU_PRECOMPILE_PEER_REPLAY",
    "TPU_PRECOMPILE_PEER_WAIT_S",
    "TPU_PRECOMPILE_TRACE_FIRST",
    # KV-transfer wiring: transport selector, ports, staging leases, and
    # Stage-3 timeouts/probes. Same reasoning as the Raiden group above.
    # Every registry entry not named here joins the cache key, so omitting
    # these would recompile the world whenever an operator retuned a port.
    "TPU_KV_RESHARD_TRANSPORT",
    "TPU_KV_TRANSFER_PORT",
    "TPU_P2P_WAIT_PULL_TIMEOUT",
    "TPU_RAIDEN_INLINE_LOAD",
    "TPU_RAIDEN_POOL_STAGING_LEASES",
    # Host staging arena size on a Qwen PD producer (host memory only).
    "QWEN4_EXP_PD_STAGING_LEASES",
    # Which host buffer an unfenced upload copies from, and the staged
    # block-table readback check: host-side only.
    "VLLM_TPU_UNFENCED_UPLOAD_PRIVATE",
    "VLLM_TPU_BLOCK_TABLE_STAGE_CHECK",
    "VLLM_TPU_TOKEN_STORE_UPLOAD_COPY",
    "VLLM_TPU_TOKEN_STORE_CHECK",
    # When a staged Qwen PD decode runs its (unchanged) repack program.
    "QWEN4_EXP_PD_SYNC_REPACK",
    "QWEN4_EXP_PD_SYNC_REPACK_AB_S",
    # When a staged decode's released staging pages may be reused (host-only).
    "QWEN4_EXP_PD_STAGING_QUARANTINE_STEPS",
    # Whether a TP1 pipeline producer ships its MTP draft's KV and the staged
    # decode lands it (q38 F2): admission and host-side staging indices only;
    # the producer's draft itself is keyed by its speculative config.
    "QWEN4_EXP_PD_DRAFT_KV",
    # How much of each load's draft KV a staged decode zero-fills (q38 F2-3's
    # forced-gap arm): host-side repack indices only.
    "QWEN4_EXP_PD_DRAFT_KV_FORCE_GAP",
    # Whether a staged decode admits F2's draft KV with split compressed keys
    # (q38 BLSTACK-R): admission only, the staging plan's rows are the same.
    "QWEN4_EXP_PD_DRAFT_KV_SPLIT_KEYS",
    # Where a staged decode's compressed keys land (once per host, then a
    # landing all-gather): adds shape-keyed landing programs, changes none.
    "QWEN4_EXP_PD_SHARED_COMPRESSED",
    # A staged decode's read-back check of split compressed keys: adds one
    # shape-keyed read program, changes none.
    "QWEN4_EXP_PD_VERIFY_SPLIT_KEYS",
    # Host-side Stage-3 admission collectives (same decisions; q38 D-MK).
    "QWEN4_EXP_PD_BATCHED_ADMISSION",
    "QWEN4_EXP_PD_BATCHED_ADMISSION_AB_PASSES",
    "QWEN4_EXP_PD_BATCHED_ADMISSION_CHECK",
    # Host-side staged admission and repack indices (same pages and rows);
    # its one-upload repack programs are keyed by their own graphs.
    "QWEN4_EXP_PD_FAST_ADMIT",
    # Stage-3 load submit after the forward dispatch (same submits).
    "QWEN4_EXP_PD_DEFER_LOAD_SUBMIT",
    # Per-step host phase logging (runner/host_phases.py).
    "VLLM_TPU_HOST_PHASES",
    # Last pipeline stage replies from the output thread (host only;
    # runner/pp_last_async_output.py).
    "VLLM_TPU_PP_LAST_ASYNC_OUTPUT",
    # Engine-core KV cache bookkeeping shortcut (core/kv_decode_fast_path.py).
    "VLLM_TPU_KV_DECODE_FAST_PATH",
    # q38 SEED-SPEC (runner/l6_seedspec.py): whether the block-edge GDN seed
    # waits for the previous step's copy; the seed rows, their programs and
    # every model program are the same.
    "VLLM_TPU_L6_SEED_SPEC",
    # Engine-core cap on remote KV loads started a pass (core/kv_load_pacing.py).
    "VLLM_TPU_KV_LOAD_STARTS_PER_STEP",
    # New-request prompt arrays (core/prompt_token_array.py).
    "VLLM_TPU_PROMPT_TOKEN_ARRAY",
    # Garbage collections at waits (runner/gc_at_waits.py).
    "VLLM_TPU_GC_AT_WAITS",
    # API-server reasoning-token count (reasoning_count.py).
    "VLLM_TPU_REASONING_COUNT_FAST",
    # Engine-core gen2 collection policy (runner/gc_at_waits.py).
    "VLLM_TPU_GC_FREEZE",
    "VLLM_TPU_GC_UNTRACK_TOKEN_LISTS",
    "VLLM_TPU_GC_GEN2_THRESHOLD",
    "VLLM_TPU_GC_GEN2_PERIOD_S",
    "VLLM_TPU_GC_CENSUS",
    # Host NUMA page migration after warmup (worker/cpu_pinning.py).
    "VLLM_TPU_CPU_PIN_MIGRATE",
    # Host timeline and py-spy windows (runner/host_admit_probe.py).
    "VLLM_TPU_HOSTADMIT_PROBE",
    "VLLM_TPU_HOSTADMIT_PYSPY",
    "VLLM_TPU_HOSTADMIT_PYSPY_RANKS",
    "VLLM_TPU_HOSTADMIT_EVENTS",
    # Per-step token-bucket counts (runner/step_buckets.py).
    "VLLM_TPU_LOG_STEP_BUCKETS",
    "TPU_RAIDEN_STAGE3_DEFERRED_SUBMIT",
    "TPU_RAIDEN_STAGE3_REGISTRATION_WAIT_S",
    "TPU_RAIDEN_STAGE3_STATUS_PROBE_S",
    "TPU_RAIDEN_TEST_REGISTRATION_DELAY_S",
    # Pipeline chunk sizing: scheduling and the extra token buckets, which
    # are keyed by shape inside the same cache.
    "TPU_PP_LONE_PROMPT_CHUNKS",
    "TPU_PP_EQUAL_COST_CHUNKS",
    "TPU_PP_CHUNK_SLACK",
    # The depth of the hand-off between pipeline stages: it runs outside the
    # compiled forwards, which take the same inputs at any depth.
    "TPU_PP_HANDOFF_DEPTH",
    # Engine-side timing of the pipeline pushes; the workers' programs are
    # the same either way.
    "TPU_PP_LAZY_PUSH",
    # The hand-off between pipeline stages and its depth: it runs outside
    # the compiled forwards, which take the same inputs either way.
    "TPU_PP_HANDOFF",
    "TPU_PP_RING_DEPTH",
    # Engine-side queue depth and the ring's host-side byte check: the
    # compiled forwards are the same either way.
    "TPU_PP_EXTRA_STEPS_IN_FLIGHT",
    "TPU_PP_RING_VERIFY",
    "TPU_PP_RING_VERIFY_MUTANT",
    # Startup-only host barrier before the hand-off warmup: the compiled
    # forwards are the same either way.
    "TPU_PP_WARMUP_BARRIER",
    # The same barrier before each prompt length of the MTP prefill warmup.
    "TPU_PP_MTP_WARMUP_BARRIER",
    # The chunk scheduler's spread (engine side): it changes which buckets
    # steps use, not the compiled programs.
    "TPU_PP_SPREAD_MAX_PREFIX",
    # The chunk scheduler's waiting order (engine side): it changes which
    # requests a step carries, not the compiled programs.
    "TPU_PP_WARM_FIRST",
    "TPU_PP_WARM_FIRST_AGING",
    "TPU_PP_WARM_FIRST_TIER",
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
    # Draft safetensors index shard filter: weight-load time only.
    "VLLM_TPU_DRAFT_LOAD_INDEXED_SHARDS",
    "VLLM_TPU_DEBUG_PCP_LAYOUT",
    "VLLM_TPU_OFFLOAD_SAVE_RETRIES",
    "VLLM_TPU_OFFLOAD_WAIT_TIMEOUT_S",
    "VLLM_TPU_OFFLOAD_TIER_CLASSES",
    "VLLM_TPU_OFFLOAD_TIER_CLASS_RATIO",
    "VLLM_TPU_OFFLOAD_TIER_CHECK",
    "VLLM_TPU_OFFLOAD_TIER_KEY_ROWS",
    "VLLM_TPU_OFFLOAD_FP4",
    "VLLM_TPU_OFFLOAD_FP4_SLOTS",
    "VLLM_TPU_OFFLOAD_FP4_GDN",
    "VLLM_TPU_OFFLOAD_FP4_GDN_SLOTS",
    "VLLM_TPU_OFFLOAD_DIVERGENT_HITS",
    "VLLM_TPU_OFFLOAD_TIER_EVICT_POLICY",
    "VLLM_TPU_OFFLOAD_TIER_SLRU_PROBATION_FRAC",
    "VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED",
    "VLLM_TPU_ARRIVAL_TOUCH",
    "TPU_PP_WARM_FIRST_WINDOW",
    # Affects only scheduler prefix-cache hit length and runtime GDN checkpoint
    # offsets.
    "VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP",
    # Scheduler block accounting for GDN/KDA groups only: block-table shapes and
    # num_gpu_blocks are the same either way, only the block ids differ.
    "TPU_SKIP_MAMBA_SCHEDULER_BLOCKS",
    "TORCH_TPU_TIER2_COMPILATION_CACHE",
    # Scheduler prefix-cache block lifetime only.
    "VLLM_TPU_MAMBA_CHECKPOINT_RETENTION",
    "VLLM_TPU_MAMBA_DECODE_CHECKPOINT",
    "VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT",
    # Scheduler-side lookup log only.
    "VLLM_TPU_PREFIX_LOOKUP_LOG",
    "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT",
    # Reloads newly compiled executables from their serialized artifact to drop
    # compile-only host metadata without changing the artifact bytes.
    "VLLM_TPU_RELOAD_COMPILED_EXECUTABLE",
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
}

_NATIVE_TPU_COMPILE_ENV_VARS = (
    "LIBTPU_INIT_ARGS",
    "TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS",
    "TORCH_TPU_INTERNAL_XLA_OPTIONS",
    "XLA_FLAGS",
)

_RUNTIME_CACHE_KEY_PATHS = (
    # Pallas implementations execute behind torch custom-op boundaries, so
    # Dynamo's traced-file validation cannot see their source changes.
    "vllm_torchtpu/kernels",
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
    # And the mesh they export with: `build_ep_mesh` decides the axis, the
    # shape and the device order (the DeviceAssignment) the kernel runs on.
    "vllm_torchtpu/distributed/ep_mesh.py",
    "vllm_torchtpu/distributed/pcp.py",
    # Same reason: dcp.py owns the DCP kernels' mesh shape and device order.
    "vllm_torchtpu/distributed/dcp.py",
    "vllm_torchtpu/distributed/pallas_shapes.py",
    # Builds the hierrs_tc reduce-scatter op for the EP MoE combine.
    "vllm_torchtpu/distributed/hier_reduce_scatter.py",
    # Inlined only in Trace 2 of Qwen3.5 overlap warmup while Trace 1 pins cache_dir.
    "vllm_torchtpu/distributed/collectives.py",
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
    # Qwen4Exp PLE state and QSA custom ops.
    "vllm_torchtpu/models/qwen4_exp/ops",
    # Model-owned pooled cache geometry changes graph argument extents.
    "vllm_torchtpu/models/qwen4_exp/pool_layout.py",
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
    # q38 oxpd form (Q38_OXPD_FORM=1, see vllm_torchtpu/__init__.py): a second
    # copy of the package that this form never imports. No hashed path above
    # contains it, so listing it changes no hash; it keeps the importer scans
    # (test_runtime_hash_excluded_kernels_stay_omni_only) off that copy.
    "vllm_torchtpu/_forms",
)

# Model directories may hold copy-on-write specializations of the reference
# kernels (`kernels/`) and the custom-op bridges that call them (`ops/`), e.g.
# `models/<model>/kernels/` or `models/vllm/<model>/ops/`. Both sit behind the
# same custom-op boundaries as `vllm_torchtpu/kernels`, so they are hashed the
# same way. They are discovered rather than listed, so a model that adds one is
# covered without editing this file. Only directories with one of these names
# are discovered: a custom-op wrapper anywhere else in a model directory is
# hashed only if it is listed in _RUNTIME_CACHE_KEY_PATHS.
_MODEL_KERNELS_ROOT = "vllm_torchtpu/models"
_MODEL_CACHE_KEY_DIRNAMES = ("kernels", "ops")


def _model_cache_key_relpaths(repo_root: Path) -> list[str]:
    """Repo-relative paths of every `kernels/` and `ops/` dir under models."""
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


def _iter_runtime_cache_key_files(repo_root: Path) -> list[Path]:
    """Return runtime source files that affect TPU custom-op lowering."""
    files_by_relpath: dict[str, Path] = {}

    for rel_path in (*_RUNTIME_CACHE_KEY_PATHS, *_model_cache_key_relpaths(repo_root)):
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


def _tpu_compile_env_factors() -> dict[str, Any]:
    """Return TorchTPU plugin env values that can affect compilation."""
    factors = {}
    for name, getter in envs.environment_variables.items():
        if name in _TPU_COMPILE_ENV_IGNORED:
            continue
        try:
            factors[name] = getter()
        except Exception as exc:
            logger.warning(
                "Skipping TPU compile environment variable %s: %s", name, exc
            )
    # q38 AR-FIX decode TP all-reduce kernel (models/qwen4_exp/exp/layers/adapter/tp_ar_decode.py; BLSTACK-H8 port onto Benliang Wang's
    # d523c2ce0): not registered in envs.py, so the loop above never sees it; it keys the cache only when set. Import
    # only when the flag is set (q38 INT-4, ffd6a8c81): compile_factors() is {} whenever it is empty, so unset leaves
    # the factors unchanged and imports nothing.
    if os.environ.get("VLLM_TPU_DECODE_TP_AR", "").strip():
        from vllm_torchtpu.models.qwen4_exp.exp.kernels.collectives import (
            tp8_ar_decode_fn,
        )

        factors.update(tp8_ar_decode_fn.compile_factors())
    return factors


def compute_tpu_compilation_hash(vllm_config: VllmConfig) -> str:
    """Hash TPU-specific factors used by both AOT and piecewise caches."""
    # Deferred: tpu_info imports Pallas, which this module otherwise avoids.
    from vllm_torchtpu.tpu_info import get_libtpu_cache_key

    cache_config = vllm_config.cache_config
    scheduler_config = vllm_config.scheduler_config
    spec = vllm_config.speculative_config
    factors = {
        "torch": torch.__version__,
        "torch_tpu": importlib_metadata.version("torch-tpu"),
        "jax": importlib_metadata.version("jax"),
        "jaxlib": importlib_metadata.version("jaxlib"),
        "libtpu": get_libtpu_cache_key(),
        "env": _tpu_compile_env_factors(),
        "native_env": {name: os.getenv(name) for name in _NATIVE_TPU_COMPILE_ENV_VARS},
        "parallel": {
            "effective_data_parallel_size": utils.get_dp_size(
                vllm_config.parallel_config
            ),
        },
        "ep_device_placement": ep_device_placement_key(),
        # TPU AOT graphs embed the KV tensor extent as a literal. Hash the
        # resolved block count, which every rank shares via kv_cache_config.
        # The raw per-worker num_gpu_blocks_override is a pre-alignment HBM
        # measurement that diverges by a few blocks across ranks (the executor
        # aligns the value actually used to min()); hashing it would split
        # ranks into separate cache dirs and force asymmetric recompiles.
        "kv_cache": {
            "gpu_memory_utilization": cache_config.resolved_gpu_memory_utilization,
            "num_gpu_blocks": cache_config.num_gpu_blocks,
            "enable_prefix_caching": cache_config.enable_prefix_caching,
            "mamba_cache_mode": cache_config.mamba_cache_mode,
        },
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

    repo_root = Path(__file__).resolve().parents[2]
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


def code_layout_overrides(size: int | None) -> dict[str, str]:
    """The XLA options of one bucket's program: without shared code functions
    when the bucket is at most TPU_NO_CODE_FUNCTIONS_MAX_TOKENS tokens."""
    limit = envs.TPU_NO_CODE_FUNCTIONS_MAX_TOKENS
    if size is None or limit <= 0 or size > limit:
        return {}
    return {"xla_tpu_enable_deduplicated_calls": "DISABLED"}


def code_layout_options(size: int | None):
    """A context that compiles one bucket's program with its code layout
    options (code_layout_overrides); an empty context when it has none."""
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


def _single_size(compile_range: Range) -> int | None:
    """The token bucket a compile range pins, or None for a size range."""
    return compile_range.start if compile_range.is_single_size() else None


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

    def initialize_cache(
        self, cache_dir: str, disable_cache: bool = False, prefix: str = ""
    ) -> None:
        self.cache_dir = cache_dir
        self._disable_cache = disable_cache

    def compile_factors(self, vllm_config: VllmConfig) -> CompileFactors:
        """Hash TPU runtime sources that sit behind custom-op boundaries."""
        return {"tpu": compute_tpu_compilation_hash(vllm_config)}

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
        # The Qwen3.8 streamindex fork keeps its own scheduling-group counter.
        from vllm_torchtpu.models.qwen4_exp.exp.kernels.streamindex_topk import (
            config as q38_streamindex_config,
        )

        q38_streamindex_config.reset_scheduling_group_ids()
        # The adaptor caches its own artifacts: bypass the shared backend cache.
        _backend_bypass.on = True
        try:
            with torch._guards.tracing(tracing_ctx), code_layout_options(size):
                compiled_fn = _tpu_backend(graph, example_inputs)
        finally:
            _backend_bypass.on = False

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
        with executable_reload.track_compilation() as compile_tracker:
            compiled_fn, entry = self._run_backend(graph, example_inputs, size)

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
        compiled_fn, entry = self._run_backend(fallback_graph, example_inputs, size)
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
        tmp_path = f"{path}.{os.getpid()}.tmp"
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            payload = TpuCompilationHandle(
                key=key,
                entry=entry,
                signature=shape_variants.graph_signature(graph),
                was_wrapped=was_wrapped,
                fingerprint=fingerprint,
            )
            # Write-then-rename: a crash or a full disk partway through
            # pickling a 400 MB entry would otherwise leave a truncated file
            # that the next run reads back as a corrupt artifact.
            # The temp name is PID-unique, like _link_artifact's: two writers
            # of the same path must not interleave into one temp file.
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

    def _peer_paths(self, key: str) -> list[str]:
        """Where the other ranks have saved their artifact for `key`.

        vLLM gives each rank its own `<hash>/rank_<rank>_<dp_rank>/<prefix>`
        cache dir, so another rank's artifact for the same bucket sits at the
        same relative path under its `rank_*` dir. Any DP rank counts: the
        owner of a bucket can be in another DP group of the host, and the
        fingerprint check decides whether its artifact fits. Only dirs on this
        host's disk are seen unless the cache root is shared.
        """
        assert self.cache_dir is not None
        own = os.path.normpath(self.cache_dir)
        rank_dir, prefix = os.path.split(own)
        if re.fullmatch(r"rank_\d+_\d+", os.path.basename(rank_dir)) is None:
            return []
        pattern = os.path.join(
            glob.escape(os.path.dirname(rank_dir)),
            "rank_*_*",
            glob.escape(prefix),
            glob.escape(key),
        )
        mine = os.path.join(own, key)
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

    def _peer_failed(self, key: str, fingerprint: str) -> str | None:
        """A marker another rank tracing this graph left this run for `key`."""
        for path in self._peer_paths(key + _FAILED_SUFFIX):
            with contextlib.suppress(OSError):
                if os.path.getmtime(path) < _PROCESS_START:
                    continue
                with open(path) as f:
                    if f.read() == fingerprint:
                        return path
        return None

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
        allowed = getattr(_peer_wait, "peer_ranks", None)

        def candidates() -> list[str]:
            paths = self._peer_paths(key)
            if allowed is None:
                return paths
            # replay_only_from: only ranks known to trace this rank's graph,
            # so no other process group's artifact is unpickled and refused.
            out = []
            for p in paths:
                m = re.search(r"rank_(\d+)_\d+", p)
                if m is not None and int(m.group(1)) in allowed:
                    out.append(p)
            return out

        paths = candidates()
        while not paths and time.monotonic() < deadline:
            failed = self._peer_failed(key, fingerprint)
            if failed is not None:
                logger.info(
                    "[TpuCompilerAdaptor] %s: its owner could not save it; "
                    "compiling it here instead of waiting",
                    failed,
                )
                return None
            time.sleep(_PEER_POLL_S)
            paths = candidates()
        # Try each peer's artifact, not just the first: with peers in other
        # process groups, the first path can be one this rank must refuse.
        for path in paths:
            compiled_fn = self._replay(path, graph, was_wrapped, fingerprint)
            if compiled_fn is not None:
                return compiled_fn, path
        return None

    @staticmethod
    def _link_artifact(src: str, dst: str) -> bool:
        """Make `dst` the same file as `src`: a hard link, a copy if `src`
        is on another filesystem. True if `dst` now exists."""
        tmp = f"{dst}.{os.getpid()}.tmp"
        try:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            try:
                os.link(src, tmp)
            except OSError:
                shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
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

        # aot_autograd (inside TpuBackend) requires tuple outputs. Deep-copied
        # first because _ensure_tuple_output rewrites the output node in place
        # and vLLM keeps its own reference to `graph`. Only the output node
        # moves, so the placeholder signature is unaffected.
        orig_graph = graph
        graph = copy.deepcopy(orig_graph)
        graph, was_wrapped = _ensure_tuple_output(graph)

        save_path = (
            os.path.join(self.cache_dir, key)
            if key is not None
            and self.cache_dir is not None
            and not self._disable_cache
            else None
        )

        # Another rank of this host compiled, or is compiling, this bucket:
        # replay its artifact instead of tracing, lowering and compiling it
        # again. The artifact is the one vLLM's compile cache already holds for
        # that rank; this rank's cache entry becomes a hard link to it.
        # With peer replay off, nothing replays another rank's artifact, so
        # none records a fingerprint either: `load` replays a rank's own
        # artifact without one, and a peer with replay on refuses it.
        peer = None
        fingerprint = (
            _graph_fingerprint(graph)
            if save_path is not None and envs.TPU_PRECOMPILE_PEER_REPLAY
            else None
        )
        if fingerprint is not None:
            assert key is not None
            peer = self._replay_from_peer(key, graph, was_wrapped, fingerprint)
        if peer is not None:
            assert key is not None and save_path is not None
            compiled_fn, peer_path = peer
            logger.info(
                "[TpuCompilerAdaptor] Replayed range %s from %s",
                compile_range,
                peer_path,
            )
            handle = (
                (key, save_path, was_wrapped)
                if self._link_artifact(peer_path, save_path)
                else None
            )
            if was_wrapped:
                compiled_fn = self._unwrap_compiled_fn(compiled_fn)
            if size is not None:
                shape_variants.remember(self.cache_dir, key, graph, compiled_fn)
            return compiled_fn, handle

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
        handle = (key, save_path, was_wrapped) if saved else None

        # Under peer replay, other ranks of the host may be waiting for this
        # artifact: say so when it will not come, so they compile it now.
        if fingerprint is not None:
            assert key is not None
            if handle is None:
                self._mark_failed(key, fingerprint)
            else:
                self._clear_failed(key)

        if was_wrapped:
            # Undo _ensure_tuple_output on the result side, so callers see the
            # single tensor the original graph returned.
            compiled_fn = self._unwrap_compiled_fn(compiled_fn)

        # Offer this bucket to later traces of the same model, so a graph that
        # refuses it reuses this runnable instead of building a second
        # executable for it (see shape_variants.BucketExecutables).
        if key is not None and size is not None:
            shape_variants.remember(self.cache_dir, key, graph, compiled_fn)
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

        compiled_fn = self._replay(path, graph, was_wrapped)
        if compiled_fn is None:
            fingerprint = (
                _graph_fingerprint(graph) if envs.TPU_PRECOMPILE_PEER_REPLAY else None
            )
            # Self-heal: overwrite the artifact vLLM will hand us again next
            # run. Without this a single stale entry recompiles forever.
            can_save = self.cache_dir is not None and not self._disable_cache
            compiled_fn, _ = self._compile_and_persist(
                key=key,
                save_path=path if can_save else None,
                graph=graph,
                orig_graph=orig_graph,
                example_inputs=example_inputs,
                was_wrapped=was_wrapped,
                fingerprint=fingerprint,
                size=_single_size(compile_range),
            )

        if was_wrapped:
            compiled_fn = self._unwrap_compiled_fn(compiled_fn)

        # A loaded bucket is offered to later traces exactly like a compiled
        # one, so a graph that refuses this bucket reuses this runnable instead
        # of replaying the artifact into a second HBM program region.
        if size is not None:
            shape_variants.remember(self.cache_dir, key, graph, compiled_fn)
        return compiled_fn


# --- Host-shared artifacts for plain backend="tpu" compiles -------------------

_backend_bypass = threading.local()


def install_shared_backend_cache() -> None:
    """VLLM_TPU_SHARED_BACKEND_CACHE=<dir>: share plain `torch.compile(backend="tpu")`
    compiles (the sampler / rejection-sampler / verify warmups) across the ranks
    of a host, as peer replay shares the piecewise backbone's.

    Those graphs reach TpuBackend directly, not through TpuCompilerAdaptor, so
    every rank lowered and compiled every one of them (~19 s per rejection
    sampler bucket on each of 8 ranks, in any order, j-a822771a-613e-4e8d-a790).
    Here each compile is keyed by the graph's fingerprint, its example inputs'
    shapes/dtypes/strides and the compile environment; the first rank to compile
    a key saves TpuBackend's bundled entry under <dir>, and any rank meeting the
    key later rebuilds the runnable from it instead of lowering and compiling.
    With the sweep rotated per rank (VLLM_TPU_PRECOMPILE_ROTATE_SPEC_VERIFY) the
    ranks then compile different buckets first and load the rest.

    The scheduling-group counter is reset per compile, as `_run_backend` does
    for the backbone, so a graph's program (and key) does not depend on what
    the process compiled before. Rank-dependent graphs fingerprint per rank and
    are never shared. Compiles that go through TpuCompilerAdaptor bypass this.
    """
    root = os.environ.get("VLLM_TPU_SHARED_BACKEND_CACHE", "")
    if not root or getattr(TpuBackend, "_vllm_shared_cache", False):
        return
    root = os.path.expandvars(root)
    try:
        os.makedirs(root, exist_ok=True)
    except OSError as e:
        logger.warning("[shared-backend-cache] disabled, cannot create %s: %s", root, e)
        return
    try:
        base = json.dumps(
            {
                "torch": torch.__version__,
                "torch_tpu": importlib_metadata.version("torch-tpu"),
                "libtpu": importlib_metadata.version("libtpu"),
                "env": _tpu_compile_env_factors(),
            },
            sort_keys=True,
            default=str,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("[shared-backend-cache] disabled: %s", e)
        return
    original = TpuBackend.__call__

    def key_for(gm, example_inputs) -> str | None:
        fingerprint = _graph_fingerprint(gm)
        if fingerprint is None:
            return None
        sig = []
        for t in example_inputs:
            if isinstance(t, torch.Tensor):
                sig.append((tuple(int(d) for d in t.shape), str(t.dtype), tuple(int(s) for s in t.stride())))
            else:
                sig.append(repr(t))
        return hashlib.sha256(f"{base}|{fingerprint}|{sig}".encode()).hexdigest()[:40]

    def call(self, gm, example_inputs, *args, **kwargs):
        if getattr(_backend_bypass, "on", False):
            return original(self, gm, example_inputs, *args, **kwargs)
        try:
            key = key_for(gm, example_inputs)
        except Exception:  # noqa: BLE001 - sharing is an optimization only
            key = None
        path = os.path.join(root, f"{key}.pkl") if key else None
        if path and os.path.exists(path):
            try:
                with open(path, "rb") as f:
                    entry = pickle.load(f)
                fn = _deserialize_entry(entry)
                logger.debug("[shared-backend-cache] loaded %s", key)
                return fn
            except Exception as e:  # noqa: BLE001
                logger.warning("[shared-backend-cache] could not load %s: %s", path, e)
        from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import config

        config.reset_scheduling_group_ids()
        out = original(self, gm, example_inputs, *args, **kwargs)
        serialize = getattr(out, "serialize", None)
        if path and serialize is not None and not os.path.exists(path):
            try:
                entry = serialize()
                tmp = f"{path}.{os.getpid()}.tmp"
                with open(tmp, "wb") as f:
                    pickle.dump(entry, f)
                os.replace(tmp, path)
            except Exception as e:  # noqa: BLE001
                logger.warning("[shared-backend-cache] could not save %s: %s", key, e)
        return out

    TpuBackend.__call__ = call
    TpuBackend._vllm_shared_cache = True
    logger.info("[shared-backend-cache] plain backend='tpu' compiles shared via %s", root)
