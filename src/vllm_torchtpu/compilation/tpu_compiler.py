# SPDX-License-Identifier: Apache-2.0
"""TPU compiler adaptor for vLLM's VLLM_COMPILE mode.

This module implements the CompilerInterface for TPU, enabling
PiecewiseBackend to compile FX graphs via TorchTPU's FX->MLIR->PjRt
pipeline. Each shape bucket gets its own compiled executable.
"""

import contextlib
import copy
import dataclasses
import glob
import hashlib
import importlib.util
import json
import operator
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
from vllm.config.utils import Range

from vllm_torchtpu import envs, mk_envs, utils
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_multihost_topology_tag: str = ""


def format_multihost_topology_tag(entries: list[Any] | tuple[Any, ...]) -> str:
    """Format a deterministic short tag for a multi-host rank->device topology.

    Each entry is ``(rank, device_id, coords, core_on_chip)`` (or a prefix).
    Sorting by ``rank`` makes the tag invariant to gather order and identical
    across every rank of the pod, while separating ``z=0``-first vs ``z=1``-first
    multi-host slices whose PjRt ``DeviceAssignment`` differs under identical
    ``TPU_CHIPS_PER_HOST_BOUNDS``.
    """
    if not entries:
        return ""
    canonical = []
    for item in entries:
        rank = int(item[0])
        dev_id = int(item[1])
        coords = [int(c) for c in (item[2] if len(item) > 2 else ())]
        core = int(item[3]) if len(item) > 3 else 0
        canonical.append([rank, dev_id, coords, core])
    canonical.sort(key=lambda x: x[0])
    digest = hashlib.sha256(
        json.dumps(canonical, separators=(",", ":")).encode()
    ).hexdigest()[:8]
    return f"mh_{digest}"


def set_multihost_topology_tag(tag: str) -> None:
    """Record the active pod's multi-host rank->device topology tag (or ``""``)."""
    global _multihost_topology_tag
    _multihost_topology_tag = str(tag or "")


def get_multihost_topology_tag() -> str:
    """Return the active pod's multi-host rank->device topology tag (or ``""``)."""
    return _multihost_topology_tag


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
    device_topology: str = ""


_tpu_backend = TpuBackend()

# How long a rank waits for the rank of its host that compiles a bucket, and
# how often it looks. The wait is bounded only for a peer that never saves the
# artifact (its serialize() failed); the rank then compiles the bucket itself.
PEER_WAIT_S = 3600.0
_PEER_POLL_S = 5.0
# get_attr tensors up to this size are hashed by value; bigger ones, which are
# weights rather than constants, by dtype and shape.
_FINGERPRINT_MAX_NUMEL = 1 << 16

_peer_wait = threading.local()

# Every artifact this process compiled, replayed or loaded, by (cache dir, vLLM
# key), on a start that arms the decode megakernel or the capture
# (mk_envs.armed()): how it came (`compiled`, `replayed` from a peer, `loaded`
# from this rank's own artifact, `recompiled` after a refused load,
# `handed_over` from another trace's runnable, shape_variants) and the
# `_graph_fingerprint` of the graph its executable was built from (the saved
# one for a loaded artifact; None where peer replay is off, which computes
# none). The megakernel's identity line reads its step's pieces here.
ARTIFACTS: dict[tuple[str, str], dict[str, Any]] = {}


def _note_artifact(
    cache_dir: str | None,
    key: str | None,
    how: str,
    fingerprint: str | None,
    graph: fx.GraphModule,
) -> None:
    if not mk_envs.armed():
        return
    if cache_dir is not None and key is not None:
        sig = repr(shape_variants.graph_signature(graph)).encode()
        ARTIFACTS[(cache_dir, key)] = {
            "how": how,
            "graph_fp": fingerprint,
            # (the graph's input shapes and dtypes, which its code may not spell)
            "signature_fp": hashlib.sha256(sig).hexdigest()[:16],
        }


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


# Nodes the fingerprint may drop when nothing reads them: views and copies
# with no side effect. Everything else -- custom ops above all, which can write
# a cache in place without saying so in their schema -- is kept even when dead.
_DEAD_VIEW_FUNCTIONS = frozenset({operator.getitem})
_DEAD_VIEW_METHODS = frozenset({"contiguous", "view", "reshape", "float", "to"})


def _keep_if_dead(node: fx.Node) -> bool:
    if node.op == "call_function":
        return node.target not in _DEAD_VIEW_FUNCTIONS
    if node.op == "call_method":
        return node.target not in _DEAD_VIEW_METHODS
    return node.op != "get_attr"


def _without_dead_views(graph: fx.GraphModule) -> fx.GraphModule:
    """A copy of `graph` without the dead views `_keep_if_dead` allows to go.

    A dead node is not in the program, but it is in the code, and it can carry
    a rank: with VLLM_DCP_Q_REPLICATE vLLM's column-parallel `_local_view`
    slices this rank's heads (`out[..., start : start + n, :]`, start from the
    TP rank) and the MLA path never reads the slice. Left in, it gives every
    rank its own fingerprint and nothing is ever replayed. Only side-effect-free
    views are dropped, so a dead op that could still write something keeps its
    rank in the hash. The graph the backend compiles is not touched.
    """
    try:
        live = copy.deepcopy(graph)
        for module in live.modules():
            if isinstance(module, fx.GraphModule):
                module.graph.eliminate_dead_code(is_impure_node=_keep_if_dead)
                module.recompile()
        return live
    except Exception as e:
        logger.warning(
            "[TpuCompilerAdaptor] Fingerprinting the graph with its dead views: %s", e
        )
        return graph


def _graph_fingerprint(graph: fx.GraphModule) -> str | None:
    """Hash of the code of `graph` and its submodules and of their constants.

    Two ranks with the same fingerprint traced the same program, so either can
    replay the other's artifact. A rank-dependent value baked into the graph,
    e.g. a Python int from `rank_in_group`, changes the code and so the hash --
    unless it only feeds a dead view (`_without_dead_views`), which is not in
    the program. None if the graph cannot be hashed; its artifact is then only
    replayed by the rank that saved it.
    """
    try:
        graph = _without_dead_views(graph)
        h = hashlib.sha256()
        for name, module in graph.named_modules():
            if not isinstance(module, fx.GraphModule):
                continue
            h.update(f"{name}\n{module.code}".encode())
            for node in module.graph.nodes:
                if node.op != "get_attr":
                    continue
                value = module
                for atom in str(node.target).split("."):
                    value = getattr(value, atom)
                h.update(str(node.target).encode())
                if not isinstance(value, torch.Tensor):
                    h.update(type(value).__qualname__.encode())
                    continue
                h.update(f"{value.dtype}{tuple(value.shape)}".encode())
                if value.numel() <= _FINGERPRINT_MAX_NUMEL:
                    flat = value.detach().to("cpu").contiguous().reshape(-1)
                    h.update(flat.view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
    except Exception as e:
        logger.warning("[TpuCompilerAdaptor] Could not fingerprint graph: %s", e)
        return None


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

    return deserialize_bundled_cache_entry(entry)


_TPU_COMPILE_ENV_IGNORED = {
    # Startup, diagnostics, and orchestration only; these do not affect the
    # compiled model or custom-kernel lowering.
    "DP_SCHED_ENABLED",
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
    "TPU_WORKER_ID",
    "VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE",
    "VLLM_XLA_CHECK_RECOMPILATION",
    "TPU_PARALLEL_PRECOMPILE",
    "TPU_PRECOMPILE_BIGGEST_FIRST",
    "TPU_PRECOMPILE_PEER_REPLAY",
    "TPU_PRECOMPILE_TRACE_FIRST",
    # KV-transfer wiring: ports, socket paths, staging pool, pool sizes,
    # timeouts. Same reasoning as the Raiden group above. Every registry
    # entry not named here joins the cache key, so omitting these would
    # recompile the world whenever an operator retuned a port.
    "TPU_IPC_SOCKET_DIR",
    "TPU_KV_CHANNEL_EXECUTOR_MAX_WORKERS",
    "TPU_KV_COORD_EXECUTOR_MAX_WORKERS",
    "TPU_KV_LATENCY_LOG_INTERVAL",
    "TPU_KV_PIN_SHM",
    "TPU_KV_SHM_POOL_GB",
    "TPU_KV_STAGE_WAITER_POOL_SIZE",
    "TPU_KV_STAGE_WAIT_TIMEOUT_SECS",
    "TPU_KV_TRANSFER_CHANNEL_NUMBER",
    "TPU_KV_TRANSFER_NAMESPACE",
    "TPU_KV_TRANSFER_PORT",
    # Compiles the same artifacts, just eagerly at startup.
    "TPU_KV_WARMUP_ENABLED",
    "TPU_NODE_ID",
    "TPU_P2P_WAIT_PULL_TIMEOUT",
    "TPU_RAIDEN_INLINE_LOAD",
    "TPU_RAIDEN_POOL_STAGING_LEASES",
    "TPU_RAIDEN_STAGE3_DEFERRED_SUBMIT",
    # Stage-3 load submit after the forward dispatch (same submits).
    "TPU_RAIDEN_STAGE3_SUBMIT_AFTER_DISPATCH",
    "TPU_RAIDEN_STAGE3_REGISTRATION_WAIT_S",
    # New-request prompt arrays (core/prompt_token_array.py).
    "VLLM_TPU_PROMPT_TOKEN_ARRAY",
    # Garbage collections at waits (runner/gc_at_waits.py).
    "VLLM_TPU_GC_AT_WAITS",
    "TPU_RAIDEN_STAGE3_STATUS_PROBE_S",
    "TPU_RAIDEN_TEST_REGISTRATION_DELAY_S",
    "TPU_RAIDEN_TRANSFER_NUM_SLOTS",
    "TPU_SIDE_CHANNEL_PORT",
    # The HBM reserve that feeds block-count sizing comes from
    # kv_transfer_config, not from this variable.
    "TPU_USE_RAIDEN_CONNECTOR",
    # Pipeline chunk sizing: scheduling and the extra token buckets, which
    # are keyed by shape inside the same cache.
    "TPU_PP_DYNAMIC_CHUNKS",
    "TPU_PP_CHUNK_SLACK",
    # Engine-side timing of the pipeline pushes; the workers' programs are
    # the same either way.
    "TPU_PP_LAZY_PUSH",
    # Startup and host-side knobs: ports, an IPC secret, two raiden startup
    # checks, the raiden offload storage tier, offload retry and drain
    # limits, a weight-load sync cadence, a debug log switch, and the
    # local-rank offsets, which move a worker to a different chip without
    # changing the executable it runs.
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
    "TPU_PRECOMPILE_SPEC_MIXED",
    "TORCH_TPU_BASE_PORT",
    "TORCH_TPU_MP_RENDEZVOUS_PORT",
    "TPU_LOCAL_RANK_OFFSET",
    "TPU_SHARDED_LOAD_SYNC_EVERY",
    # A host memory log line every N seconds from a side thread.
    "TPU_HOST_MEMORY_LOG_S",
    # A profiler window over serving steps; the programs are the same.
    "TPU_AUTO_PROFILE_START_STEP",
    "TPU_AUTO_PROFILE_NUM_STEPS",
    "TPU_AUTO_PROFILE_DIR",
    "VLLM_TORCHTPU_IPC_KEY",
    "VLLM_TPU_DEBUG_PCP_LAYOUT",
    "VLLM_TPU_OFFLOAD_SAVE_RETRIES",
    "VLLM_TPU_OFFLOAD_WAIT_TIMEOUT_S",
    # Scheduler prefix-cache hit length only.
    "VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP",
    # Offloading tier entries and hit length only.
    "VLLM_TPU_OFFLOAD_STORE_PARTIAL_BLOCKS",
    # Offloading tier LRU order only.
    "TPU_OFFLOAD_REFRESH_RESIDENT_ON_STORE",
    "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT",
    # Only changes LIBTPU_INIT_ARGS, which is hashed on its own.
    "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES",
    # Pooling: the static pooler is a separate backend="tpu" helper outside the
    # backbone graph, and the KV cap reaches the hash through num_gpu_blocks.
    "VLLM_TPU_STATIC_POOLER",
    "VLLM_TPU_POOLING_KV_CACHE_TOKENS",
    # Host-side prompt path only: API-server tokenization and prompt checks,
    # and the prompt ids and block hashes the engine core receives.
    "VLLM_TPU_BLOCK_HASH_REUSE_PROMPTS",
    "VLLM_TPU_SEGMENT_TOKENIZE_FASTOKENS",
    "VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS",
    "VLLM_TPU_SEGMENT_TOKENIZE_SHARED_DIR",
    "VLLM_TPU_SEND_NEW_PROMPT_IDS",
    "VLLM_TPU_SKIP_TOKENIZER_ID_RANGE_CHECK",
    # Engine-core step timing and scheduling order only; every step keeps a
    # compiled step size.
    "TPU_DEFER_STEP",
    "TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX",
    "TPU_PREFIX_AWARE_SHORT_PROMPTS",
    "VLLM_TPU_FOLLOW_SHARED_PREFIX",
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
    "vllm_torchtpu/layers/adapter/cp_mla_attention.py",
    "vllm_torchtpu/layers/adapter/turboquant_attention.py",
    "vllm_torchtpu/layers/adapter/custom_ops",
    "vllm_torchtpu/layers/adapter/fused_moe.py",
    # The fused EP MoE op and the helper that registers it. Both sit behind a
    # torch custom-op boundary Dynamo cannot see through, and the kernel they
    # export is chosen from their source, so an edit here has to invalidate
    # the compiled executables like any other kernel change.
    "vllm_torchtpu/layers/adapter/fused_moe_ep.py",
    # Same for the TP decode MoE op, whose body this module builds.
    "vllm_torchtpu/layers/adapter/moe_tp_decode.py",
    "vllm_torchtpu/layers/adapter/moe_tp_decode_nvfp4.py",
    # The HBM-streaming LM head op.
    "vllm_torchtpu/layers/adapter/lm_head_hbm.py",
    # The V-space DCP merge operand op (TPU_DCP_MERGE_VSPACE_FUSED).
    "vllm_torchtpu/layers/adapter/dcp_vspace.py",
    # The small collectives and the fused o_proj all-reduce ops, and the
    # prefill token split's rotated collectives and fused projection ops.
    "vllm_torchtpu/layers/adapter/small_all_reduce_op.py",
    "vllm_torchtpu/layers/adapter/prefill_token_split.py",
    # Still listed: on this base `pp_shift.py` is a second caller, so the
    # module stays even though the fused EP op no longer needs it.
    "vllm_torchtpu/distributed/sharded_jax_op.py",
    # And the mesh they export with: `build_ep_mesh` decides the axis, the
    # shape and the device order (the DeviceAssignment) the kernel runs on.
    "vllm_torchtpu/distributed/ep_mesh.py",
    "vllm_torchtpu/distributed/pcp.py",
    # Same reason: dcp.py owns the DCP kernels' mesh shape and device order.
    "vllm_torchtpu/distributed/dcp.py",
    # The DCP merge registers its lse rescale kernel here.
    "vllm_torchtpu/distributed/dcp_comm.py",
    "vllm_torchtpu/distributed/pallas_shapes.py",
    "vllm_torchtpu/layers/adapter/linear_common.py",
    "vllm_torchtpu/layers/adapter/router_topk.py",
    "vllm_torchtpu/layers/adapter/rmsnorm.py",
    "vllm_torchtpu/kernels/fused_add_rmsnorm.py",
    "vllm_torchtpu/layers/adapter/quantization",
    "vllm_torchtpu/layers/adapter/vision_attention.py",
    "vllm_torchtpu/models/vllm/deepseek_v4/attention.py",
    # `get_pallas_op_mesh` decides whether the DSv4 Pallas ops are built with
    # the wrapper mesh or with none, like `build_ep_mesh` above.
    "vllm_torchtpu/models/vllm/vllm_model_wrapper_context.py",
    # K3 custom-op registration, sharding, and Attention Residual bridges.
    "vllm_torchtpu/models/vllm/kimi_k3/collective_ops.py",
    "vllm_torchtpu/models/vllm/kimi_k3/layers.py",
    # The MTP KV-only pass registers its cache-write op here.
    "vllm_torchtpu/spec_decode/mtp_kv_only.py",
)

# The decode megakernel's sources behind custom-op boundaries: the
# decode-step capture's donating row op (TPU_MK_CAPTURE), and the megakernel
# program module and the HBM read meter it calls, both Pallas custom ops.
# Hashed only on a start that arms the megakernel or the capture
# (mk_envs.armed()). On any other start no compiled graph reaches them, and
# the meter, which sits under vllm_torchtpu/kernels, leaves that folder's set,
# so the key is the one of the tree without them.
_MK_RUNTIME_CACHE_KEY_PATHS = (
    "vllm_torchtpu/runner/mk_capture.py",
    "vllm_torchtpu/runner/mk_program.py",
    "vllm_torchtpu/kernels/experimental/stream_meter.py",
)

# Megakernel switches (mk_envs) no compiled graph reads; the key leaves them
# out on an armed start too.
_MK_COMPILE_ENV_IGNORED = {
    # Output folders of the job's pod (CDK_OUTPUT_DIR, set per pod by the
    # job launcher) and the decode-step capture's fallback folder, which
    # defaults to it: file destinations only.
    "CDK_OUTPUT_DIR",
    "TPU_MK_CAPTURE_FALLBACK_DIR",
    # The cut op's module looped alone after a served call and profiled from
    # the op's host code: no compiled graph reads them.
    "TPU_MK_CUT_OPLOOP",
    "TPU_MK_CUT_OPLOOP_CALLS",
    "TPU_MK_CUT_OPLOOP_REARM_CALLS",
    "TPU_MK_CUT_OPLOOP_PROFILE_CALLS",
    "TPU_MK_CUT_OPLOOP_PROFILE_RANKS",
    "TPU_MK_CUT_OPLOOP_HOLD",
    "TPU_MK_CUT_FLAGS_LOG",
    # The cut op's read-back puts the step's pages back before its stock step
    # and reads the slots each step changed, from host code.
    "TPU_MK_READBACK_PLACEMENT",
    "TPU_MK_READBACK_SENTINEL",
    # The executable cache evicted once the weights are loaded, from host code.
    "TPU_EVICT_PROGRAMS_AFTER_LOAD",
    # The cut op's digests of the operands it only reads, at bind and in the
    # adapter's status.
    "TPU_MK_RO_DIGEST",
    # The cut op's checks of the engine tensors it takes in place, at bind,
    # after its first call and in the adapter's status.
    "TPU_MK_ENGINE_CHECK",
    # The served plant (runner/mk_plant.py): host-side writes into the pools
    # and the embedding table around one step's forward.
    "TPU_MK_PLANT",
    # Stage 2 of the row quarantine (core/row_quarantine.py): host code in
    # the engine core, the flags check and the step's output.
    "TPU_MK_QUAR_STAGE2",
    # The megakernel step program's share order: the program's own graph,
    # whose compile-cache folder carries it in its name (MkEngine._build).
    "TPU_MK_CUT_SHARE_ORDER",
    # Per-step records (runner/step_record.py) and per-step host phase
    # logging (runner/host_phases.py), from host code.
    "VLLM_TPU_STEP_RECORD",
    "VLLM_TPU_HOST_PHASES",
    # The HBM account's allocator and tensor logs at load, KV allocation and
    # engine ready (worker/hbm_account.py), from host code.
    "TPU_HBM_ACCOUNT",
    "TPU_HBM_ACCOUNT_DETAIL_RANKS",
}

# Megakernel switches no compiled graph reads that an armed start's key holds
# at the value given here, whatever the env sets, so turning one moves no key.
_MK_COMPILE_ENV_FIXED = {
    # The cut op's bind digests (CutOp._digests): host code at bind.
    "TPU_MK_CUT_DIGESTS": True,
    # The cut op's read-back: which admitted steps get one, and which ranks
    # read the rows (MkEngine._mk_step, CutOp's read-back), from host code.
    "TPU_MK_CUT_READBACK": 0,
    "TPU_MK_CUT_READBACK_AT": [],
    "TPU_MK_READBACK_ROWS_ALL": True,
}


def _iter_runtime_cache_key_files(repo_root: Path) -> list[Path]:
    """Return runtime source files that affect TPU custom-op lowering."""
    files_by_relpath: dict[str, Path] = {}

    for rel_path in _RUNTIME_CACHE_KEY_PATHS:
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

    armed = mk_envs.armed()
    for rel_path in _MK_RUNTIME_CACHE_KEY_PATHS:
        if armed:
            files_by_relpath[rel_path] = repo_root / rel_path
        else:
            files_by_relpath.pop(rel_path, None)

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
    _RUNTIME_CACHE_KEY_PATHS stays hashed.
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
    return factors


def _mk_compile_env_factors() -> dict[str, Any]:
    """Return the megakernel switches an armed start's compile key takes."""
    factors = {}
    for name, getter in mk_envs.environment_variables.items():
        if name in _MK_COMPILE_ENV_IGNORED:
            continue
        if name in _MK_COMPILE_ENV_FIXED:
            factors[name] = _MK_COMPILE_ENV_FIXED[name]
            continue
        try:
            factors[name] = getter()
        except Exception as exc:
            logger.warning(
                "Skipping megakernel compile environment variable %s: %s", name, exc
            )
    return factors


def compute_tpu_compilation_hash(vllm_config: VllmConfig) -> str:
    """Hash TPU-specific factors used by both AOT and piecewise caches."""
    cache_config = vllm_config.cache_config
    scheduler_config = vllm_config.scheduler_config
    spec = vllm_config.speculative_config
    factors = {
        "torch": torch.__version__,
        "torch_tpu": importlib_metadata.version("torch-tpu"),
        "jax": importlib_metadata.version("jax"),
        "jaxlib": importlib_metadata.version("jaxlib"),
        "libtpu": importlib_metadata.version("libtpu"),
        "env": _tpu_compile_env_factors(),
        "native_env": {name: os.getenv(name) for name in _NATIVE_TPU_COMPILE_ENV_VARS},
        "parallel": {
            "effective_data_parallel_size": utils.get_dp_size(
                vllm_config.parallel_config
            ),
        },
        # TPU AOT graphs embed the KV tensor extent as a literal. Hash the
        # resolved block count, which every rank shares via kv_cache_config.
        # The raw per-worker num_gpu_blocks_override is a pre-alignment HBM
        # measurement that diverges by a few blocks across ranks (the executor
        # aligns the value actually used to min()); hashing it would split
        # ranks into separate cache dirs and force asymmetric recompiles.
        "kv_cache": {
            "gpu_memory_utilization": cache_config.gpu_memory_utilization,
            "num_gpu_blocks": cache_config.num_gpu_blocks,
        },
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
    if topo_tag := get_multihost_topology_tag():
        factors["multihost_device_topology"] = topo_tag
    if mk_envs.armed():
        factors["mk_env"] = _mk_compile_env_factors()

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
        # The saved graph fingerprint of the artifact `_replay` last rebuilt.
        self.replayed_fingerprint: str | None = None

    def initialize_cache(
        self, cache_dir: str, disable_cache: bool = False, prefix: str = ""
    ) -> None:
        self.cache_dir = cache_dir
        self._disable_cache = disable_cache

    def compute_hash(self, vllm_config: VllmConfig) -> str:
        """Hash TPU runtime sources that sit behind custom-op boundaries."""
        return compute_tpu_compilation_hash(vllm_config)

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
        # rank already put in the Tier-2 cache.
        from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import config

        config.reset_scheduling_group_ids()
        with torch._guards.tracing(tracing_ctx), code_layout_options(size):
            compiled_fn = _tpu_backend(graph, example_inputs)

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

    def _save_handle(
        self,
        key: str,
        path: str,
        entry: Any,
        graph: fx.GraphModule,
        was_wrapped: bool,
        fingerprint: str | None,
    ) -> bool:
        """Write the bundled entry for `graph` to `path`. True if it landed.

        `fingerprint` is `_graph_fingerprint(graph)` taken before the backend
        ran, as a peer replaying this artifact computes it.
        """
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            payload = TpuCompilationHandle(
                key=key,
                entry=entry,
                signature=shape_variants.graph_signature(graph),
                was_wrapped=was_wrapped,
                fingerprint=fingerprint,
                device_topology=get_multihost_topology_tag(),
            )
            # Write-then-rename: a crash or a full disk partway through
            # pickling a 400 MB entry would otherwise leave a truncated file
            # that the next run reads back as a corrupt artifact.
            tmp_path = f"{path}.tmp"
            with open(tmp_path, "wb") as f:
                pickle.dump(payload, f)
            os.replace(tmp_path, path)
            logger.info("[TpuCompilerAdaptor] Saved compiled artifact to %s", path)
            return True
        except Exception as e:
            # Non-fatal by design: a failed save costs a recompile next run,
            # which is strictly better than persisting something unloadable.
            logger.warning("[TpuCompilerAdaptor] Failed to save artifact: %s", e)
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
        elif getattr(payload, "device_topology", "") != get_multihost_topology_tag():
            reason = (
                "multi-host device topology differs from the saved graph "
                f"({getattr(payload, 'device_topology', '')!r} vs "
                f"{get_multihost_topology_tag()!r})"
            )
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
            compiled_fn = _deserialize_entry(payload.entry)
            self.replayed_fingerprint = payload.fingerprint
            return compiled_fn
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
        time, or what appeared was built from a different graph -- then the
        ranks do not trace the same program and waiting on would not help.
        """
        deadline = time.monotonic() + getattr(_peer_wait, "timeout_s", 0.0)
        paths = self._peer_paths(key)
        while not paths and time.monotonic() < deadline:
            time.sleep(_PEER_POLL_S)
            paths = self._peer_paths(key)
        if not paths:
            return None
        compiled_fn = self._replay(paths[0], graph, was_wrapped, fingerprint)
        return None if compiled_fn is None else (compiled_fn, paths[0])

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
                _note_artifact(self.cache_dir, key, "handed_over", None, graph)
                return elsewhere, None

        logger.info(
            "[TpuCompilerAdaptor] Compiling FX graph for range %s",
            compile_range,
        )

        # aot_autograd (inside TpuBackend) requires tuple outputs. Deep-copied
        # first because _ensure_tuple_output rewrites the output node in place
        # and vLLM keeps its own reference to `graph`. Only the output node
        # moves, so the placeholder signature is unaffected.
        graph = copy.deepcopy(graph)
        graph, was_wrapped = _ensure_tuple_output(graph)

        caching = (
            key is not None and self.cache_dir is not None and not self._disable_cache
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
            if caching and envs.TPU_PRECOMPILE_PEER_REPLAY
            else None
        )
        if fingerprint is not None:
            assert key is not None
            peer = self._replay_from_peer(key, graph, was_wrapped, fingerprint)
        if peer is not None:
            assert key is not None and self.cache_dir is not None
            compiled_fn, peer_path = peer
            logger.info(
                "[TpuCompilerAdaptor] Replayed range %s from %s",
                compile_range,
                peer_path,
            )
            save_path = os.path.join(self.cache_dir, key)
            handle = (
                (key, save_path, was_wrapped)
                if self._link_artifact(peer_path, save_path)
                else None
            )
            if was_wrapped:
                compiled_fn = self._unwrap_compiled_fn(compiled_fn)
            if size is not None:
                shape_variants.remember(self.cache_dir, key, graph, compiled_fn)
            _note_artifact(self.cache_dir, key, "replayed", fingerprint, graph)
            return compiled_fn, handle

        compiled_fn, entry = self._run_backend(graph, example_inputs, size)
        _note_artifact(self.cache_dir, key, "compiled", fingerprint, graph)

        if was_wrapped:
            # Undo _ensure_tuple_output on the result side, so callers see the
            # single tensor the original graph returned.
            compiled_fn = self._unwrap_compiled_fn(compiled_fn)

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
        handle = None
        if caching and entry is not None:
            save_path = os.path.join(self.cache_dir, key)
            if self._save_handle(
                key, save_path, entry, graph, was_wrapped, fingerprint
            ):
                handle = (key, save_path, was_wrapped)
        elif caching:
            logger.info(
                "[TpuCompilerAdaptor] No serializable artifact for range %s; "
                "it will be recompiled on the next start",
                compile_range,
            )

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
            _note_artifact(self.cache_dir, key, "handed_over", None, graph)
            return elsewhere

        logger.info("[TpuCompilerAdaptor] Loading compiled artifact from %s", path)

        # Same deepcopy + output-tuple rewrite as `compile`, so the graph the
        # artifact is checked against is shaped the way it was when saved.
        graph = copy.deepcopy(graph)
        graph, was_wrapped = _ensure_tuple_output(graph)

        compiled_fn = self._replay(path, graph, was_wrapped)
        if compiled_fn is not None:
            _note_artifact(
                self.cache_dir, key, "loaded", self.replayed_fingerprint, graph
            )
        else:
            fingerprint = (
                _graph_fingerprint(graph) if envs.TPU_PRECOMPILE_PEER_REPLAY else None
            )
            compiled_fn, entry = self._run_backend(graph, example_inputs, size)
            _note_artifact(self.cache_dir, key, "recompiled", fingerprint, graph)
            # Self-heal: overwrite the artifact vLLM will hand us again next
            # run. Without this a single stale entry recompiles forever.
            if (
                entry is not None
                and self.cache_dir is not None
                and not self._disable_cache
            ):
                self._save_handle(key, path, entry, graph, was_wrapped, fingerprint)

        if was_wrapped:
            compiled_fn = self._unwrap_compiled_fn(compiled_fn)

        # A loaded bucket is offered to later traces exactly like a compiled
        # one, so a graph that refuses this bucket reuses this runnable instead
        # of replaying the artifact into a second HBM program region.
        if size is not None:
            shape_variants.remember(self.cache_dir, key, graph, compiled_fn)
        return compiled_fn
