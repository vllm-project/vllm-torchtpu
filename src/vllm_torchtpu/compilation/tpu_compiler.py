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
import functools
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
from torch_tpu._internal.compiler_options import custom_compiler_options
from vllm.compilation.compiler_interface import CompilerInterface
from vllm.config import VllmConfig
from vllm.config.utils import Range

from vllm_torchtpu import envs, utils
from vllm_torchtpu.compilation import shape_variants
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
# get_attr tensors up to this size are hashed by value; bigger ones, which are
# weights rather than constants, by dtype and shape.
_FINGERPRINT_MAX_NUMEL = 1 << 16

_peer_wait = threading.local()

# In-process cache of runnables compiled through `TpuCompilerAdaptor.compile_keyed`.
_KEYED_RUNNABLES: dict[tuple[str | None, str], Callable[..., Any]] = {}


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


def _graph_fingerprint(graph: fx.GraphModule) -> str | None:
    """Hash of the code of `graph` and its submodules and of their constants.

    Two ranks with the same fingerprint traced the same program, so either can
    replay the other's artifact. A rank-dependent value baked into the graph,
    e.g. a Python int from `rank_in_group`, changes the code and so the hash.
    None if the graph cannot be hashed; its artifact is then only replayed by
    the rank that saved it.
    """
    try:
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
    "VLLM_TPU_PREFILL_SRPT",
    "VLLM_TPU_PREFILL_SRPT_AGING_TOKENS_PER_S",
    "VLLM_TPU_PREFILL_DECODE_CADENCE",
    "VLLM_TPU_PREFILL_CADENCE_MAX_WAIT_S",
    "VLLM_TPU_PREFILL_COALESCE_TOKENS",
    "VLLM_TPU_PREFILL_COALESCE_MAX_WAIT_S",
    "VLLM_TPU_SIBLING_HOLD",
    "VLLM_TPU_SIBLING_HOLD_MAX_S",
    "VLLM_TPU_KV_LOAD_STARTS_PER_STEP",
    "VLLM_TPU_STEP_MIX_FILE",
    "VLLM_TPU_STEP_MIX_LOG",
    "VLLM_TPU_STEP_MIX_TAIL_TOKENS",
    "PYTHON_TRACER_LEVEL",
    # Decode-loop host switches (runner bookkeeping and Dynamo stance only;
    # TPU_HOST_KEEP_INPUT_MUTATIONS and TPU_HOST_PACK_PREP_UPLOAD /
    # TPU_HOST_PARAMS_AS_GRAPH_ATTRS do change the graphs and stay keyed).
    "TPU_HOST_STAGE_TIMING_HOST_ONLY",
    "TPU_HOST_TOKEN_PADDING_REUSE",
    "TPU_HOST_SAMPLING_PARAMS_REUSE",
    "TPU_HOST_SKIP_GUARD_EVAL_AFTER_STEPS",
    "TPU_HOST_AOT_LEAN_EPILOGUE",
    "TPU_HOST_SPLIT_DIRECT_CALL",
    "TPU_HOST_FWD_DIRECT",
    "TPU_HOST_FWD_DIRECT_RECHECK",
    "TPU_HOST_DYNAMO_DIRECT",
    "TPU_HOST_PREP_REUSE",
    "TPU_HOST_PREP_REUSE_VERSION",
    "TPU_HOST_DEFER_PREV_RESULTS",
    "TPU_HOST_ASYNC_PARSE_ONCE",
    "TPU_HOST_ENVS_FREEZE",
    "TPU_HOST_PIECEWISE_SHAPE_CACHE",
    # Engine-core host knobs (GIL switch interval, request intake gate).
    "VLLM_TPU_ENGINE_SWITCH_INTERVAL_US",
    "VLLM_TPU_ENGINE_INTAKE_GATE",
    "RAY_USAGE_STATS_ENABLED",
    "TPU_NAME",
    "USE_PHASED_PROFILER",
    # Raiden KV-transfer orchestration/identity only; consumed at serving time
    # by the KV connector and never affect the compiled graph.
    # The pod IP (set per pod by the recipe): keyed, it made every new pod
    # miss the compile cache. The port bases are wiring like the ports below.
    "TPU_RAIDEN_ADVERTISE_HOST",
    "TPU_RAIDEN_RESHARD_PORT_BASE",
    "TPU_RAIDEN_STORE_DISPATCH_PORT_BASE",
    "TPU_RAIDEN_CONTROLLER_ADDRESS",
    "TPU_RAIDEN_ENGINE_ID",
    "TPU_RAIDEN_JOB_NAME",
    "TPU_RAIDEN_RESHARD_PORT_BASE",
    "TPU_RAIDEN_STORE_DISPATCH_PORT_BASE",
    "TPU_RAIDEN_TRANSFER_PARALLELISM",
    "TPU_WORKER_ID",
    "VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE",
    "VLLM_XLA_CHECK_RECOMPILATION",
    "TPU_PARALLEL_PRECOMPILE",
    "TPU_PRECOMPILE_BIGGEST_FIRST",
    "TPU_PRECOMPILE_PEER_REPLAY",
    "TPU_PRECOMPILE_PEER_WAIT_S",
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
    "TPU_KV_RESHARD_TRANSPORT",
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
    "TPU_RAIDEN_FLUSH_REAL_REUSE",
    "TPU_RAIDEN_INLINE_LOAD",
    "TPU_RAIDEN_LOSS_TRACE",
    "TPU_RAIDEN_LRU_REFRESH",
    "TPU_RAIDEN_OFFLOAD_STATS",
    "TPU_ASYNC_DRAFT_BEFORE_CONNECTOR_DRAIN",
    "TPU_REUSE_UNCHANGED_BLOCK_TABLES",
    "TPU_SKIP_DEVICE_SAMPLING_METADATA",
    "TPU_RAIDEN_POOL_STAGING_LEASES",
    "TPU_RAIDEN_STAGE3_CHUNK_MAX_INFLIGHT",
    "TPU_RAIDEN_STAGE3_DEFERRED_SUBMIT",
    "TPU_RAIDEN_STAGE3_FAST_LANE_MAX_BYPASS",
    "TPU_RAIDEN_STAGE3_OVERLAP_LOAD_DRAIN",
    "TPU_RAIDEN_STAGE3_PULL_INFLIGHT_MIB",
    "TPU_RAIDEN_STAGE3_REGISTRATION_WAIT_S",
    "TPU_RAIDEN_STAGE3_SHORT_TAIL_FAST_LANE_MIB",
    "TPU_RAIDEN_STAGE3_STATUS_PROBE_S",
    "TPU_RAIDEN_STAGE3_WIRE_DMA",
    "TPU_RAIDEN_STAGED_RESCUE",
    "TPU_RAIDEN_STAGED_RESCUE_SPLIT",
    "TPU_RAIDEN_STAGING_DMA",
    "TPU_RAIDEN_STAGING_STORE_RESERVE",
    "TPU_RAIDEN_STAGING_WIDE_PAGE_DMA",
    "TPU_RAIDEN_TEST_REGISTRATION_DELAY_S",
    "TPU_RAIDEN_TRANSFER_NUM_SLOTS",
    "TPU_RAIDEN_WB_DROP_COVERED",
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
    # The hand-off between pipeline stages and its depth: it runs outside
    # the compiled forwards, which take the same inputs either way.
    "TPU_PP_HANDOFF",
    "TPU_PP_RING_DEPTH",
    # API-server prompt tokenization and detokenization: they act in the
    # front end, never in the compiled model.
    "VLLM_TPU_SEGMENT_TOKENIZE",
    "VLLM_TPU_SEGMENT_TOKENIZE_CACHE_TOKENS",
    "VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS",
    "VLLM_TPU_DETOK_PRIME_SUFFIX",
    # Host-only eviction / offload pacing knobs (never change compiled TPU graphs).
    "VLLM_TPU_EVICT_DECODE_FIRST",
    "VLLM_TPU_EVICT_DLF_PROMOTE_HITS",
    "VLLM_TPU_EVICT_DLF_PROMOTE_WINDOW_S",
    "VLLM_TPU_EVICT_DRAM_LOADED_COHERENT",
    "VLLM_TPU_EVICT_DRAM_LOADED_FIRST",
    "VLLM_TPU_EVICT_PROTECTED_FRAC",
    "VLLM_TPU_EVICT_PROTECT_HITS",
    "VLLM_TPU_KV_MAX_INFLIGHT_LOADS",
    "VLLM_TPU_SELECTIVE_EXCLUSIVE_RESTORE",
    "VLLM_TPU_STAGED_URGENT_PARTIAL_HEAD_FIRST",
    "VLLM_TPU_WB_STAGING_MIN_STORE_ROWS",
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
    "TORCH_TPU_BASE_PORT",
    "TORCH_TPU_MP_RENDEZVOUS_PORT",
    "TPU_LOCAL_RANK_OFFSET",
    "TPU_SHARDED_LOAD_SYNC_EVERY",
    "TPU_HOST_HEAP_REPORT",
    "VLLM_TPU_CPU_PIN",
    "VLLM_TPU_TOKEN_COPY_HANDOFF",
    "TPU_RELEASE_JAX_CACHES",
    "TPU_HOST_HEAP_USAGE_AFTER_S",
    "TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY",
    "TPU_SPEC_WARMUP_FULL_GRID",
    "TPU_SPEC_PRECOMPILE_REAL_VERIFY_VARIANTS",
    "VLLM_TORCHTPU_IPC_KEY",
    "VLLM_TPU_DEBUG_PCP_LAYOUT",
    "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_MIB",
    "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_RUNS",
    "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_STORE_MIB",
    "VLLM_TPU_OFFLOAD_SAVE_RETRIES",
    "VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH",
    "VLLM_TPU_OFFLOAD_WAIT_TIMEOUT_S",
    # Scheduler prefix-cache hit length only.
    "VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP",
    "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT",
    # Only changes LIBTPU_INIT_ARGS, which is hashed on its own.
    "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES",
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
    "vllm_torchtpu/layers/adapter/custom_ops",
    "vllm_torchtpu/layers/adapter/fused_moe.py",
    # Adapter modules that build or select Pallas ops: the DSpark draft
    # attention kernel, the streaming LM head and the fused Markov op.
    "vllm_torchtpu/layers/adapter/cp_draft_attention.py",
    "vllm_torchtpu/layers/adapter/lm_head_stream.py",
    "vllm_torchtpu/spec_decode/markov_kernel_op.py",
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
    # And the fused decode MoE routing op (statics bound in this module).
    "vllm_torchtpu/layers/adapter/moe_route_select.py",
    # Still listed: on this base `pp_shift.py` is a second caller, so the
    # module stays even though the fused EP op no longer needs it.
    "vllm_torchtpu/distributed/sharded_jax_op.py",
    # Pipeline-stage shift op (`jax_op`).
    "vllm_torchtpu/distributed/pp_shift.py",
    # And the mesh they export with: `build_ep_mesh` decides the axis, the
    # shape and the device order (the DeviceAssignment) the kernel runs on.
    "vllm_torchtpu/distributed/ep_mesh.py",
    "vllm_torchtpu/distributed/pcp.py",
    # Same reason: dcp.py owns the DCP kernels' mesh shape and device order.
    "vllm_torchtpu/distributed/dcp.py",
    "vllm_torchtpu/distributed/pallas_all_reduce.py",
    "vllm_torchtpu/distributed/pallas_shapes.py",
    # `prefill_checkpoint_enabled` decides whether the GDN op traces with
    # prefill checkpoint operands or with constant None inputs.
    "vllm_torchtpu/gdn_pool_layout.py",
    # `resolve_subpage_packing_block_size` decides whether the RPA op is built
    # with a `subpage_split`, which scales its block tables.
    "vllm_torchtpu/kv_cache_spec_normalizer.py",
    "vllm_torchtpu/layers/adapter/dense_fp4_dual.py",
    "vllm_torchtpu/layers/adapter/linear_common.py",
    "vllm_torchtpu/layers/adapter/lm_head_e4m3.py",
    "vllm_torchtpu/layers/adapter/moe_redundant.py",
    "vllm_torchtpu/layers/adapter/moe_tp_dense.py",
    "vllm_torchtpu/layers/adapter/router_topk.py",
    "vllm_torchtpu/layers/adapter/sample",
    "vllm_torchtpu/layers/adapter/quantization",
    "vllm_torchtpu/layers/adapter/vision_attention.py",
    "vllm_torchtpu/models/vllm/qwen3_next_patch.py",
    "vllm_torchtpu/models/vllm/deepseek_v4/attention.py",
    # Builds the chip-pair wo_a o-fetch Pallas op.
    "vllm_torchtpu/models/vllm/deepseek_v4/attn_intra_chip.py",
    # `get_pallas_op_mesh` decides whether the DSv4 Pallas ops are built with
    # the wrapper mesh or with none, like `build_ep_mesh` above.
    "vllm_torchtpu/models/vllm/vllm_model_wrapper_context.py",
    # K3 custom-op registration, sharding, and Attention Residual bridges.
    "vllm_torchtpu/models/vllm/kimi_k3/collective_ops.py",
    "vllm_torchtpu/models/vllm/kimi_k3/layers.py",
    # MiniMax-M3 MSA kernels and their custom-op wrappers, whose JAX bodies
    # Dynamo never traces (models/minimax_m3/experimental/ops: msa.py,
    # qk_norm_rope.py, sp_norm.py), plus the SP o_proj and qkv JAX bodies.
    "vllm_torchtpu/models/minimax_m3/experimental/kernels",
    "vllm_torchtpu/models/minimax_m3/experimental/ops",
    "vllm_torchtpu/models/minimax_m3/experimental/sp_ag_qkv.py",
    "vllm_torchtpu/models/minimax_m3/experimental/sp_o_proj.py",
    # The RH all-reduce + norm ops' JAX bodies (kernel or fallback by static
    # rows) and the widening ops' bodies they share.
    "vllm_torchtpu/models/minimax_m3/experimental/ar_norm.py",
    "vllm_torchtpu/models/minimax_m3/experimental/fp8_split.py",
    "vllm_torchtpu/models/minimax_m3/experimental/mega_moe.py",
    "vllm_torchtpu/models/minimax_m3/experimental/nvfp4_dense.py",
    "vllm_torchtpu/models/minimax_m3/experimental/quant.py",
    "vllm_torchtpu/models/minimax_m3/experimental/residual_ar.py",
    # The DSpark draft all-reduce + norm + MLP and + qkv ops' routing and XLA
    # bodies, and the DSpark context fc's RH gather op and its row gate.
    "vllm_torchtpu/models/minimax_m3/experimental/dspark_ar_mlp.py",
    "vllm_torchtpu/models/minimax_m3/experimental/dspark_context_gather.py",
    # MiniMax-M3 model plan: knob defaults and profile values select kernel
    # paths at trace time (the profile name is in additional_config).
    "vllm_torchtpu/models/minimax_m3/experimental/profiles.py",
    "vllm_torchtpu/models/minimax_m3/experimental/variants.py",
    # Staged KV offload pack/unpack custom ops (`TPU_RAIDEN_STAGING_DMA`).
    "vllm_torchtpu/offload/raiden_staging.py",
    # Gathered draft KV gather/place/take custom ops (partitioned offload).
    "vllm_torchtpu/offload/gathered_draft.py",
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


def compute_tpu_compilation_hash(
    vllm_config: VllmConfig, *, include_kv: bool = True
) -> str:
    """Hash TPU-specific factors used by both AOT and piecewise caches."""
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
        "env": _tpu_compile_env_factors(),
        "native_env": {name: os.getenv(name) for name in _NATIVE_TPU_COMPILE_ENV_VARS},
        "parallel": {
            "effective_data_parallel_size": utils.get_dp_size(
                vllm_config.parallel_config
            ),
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
    if include_kv:
        # TPU AOT graphs embed the KV tensor extent as a literal. Hash the
        # resolved block count, which every rank shares via kv_cache_config.
        # The raw per-worker num_gpu_blocks_override is a pre-alignment HBM
        # measurement that diverges by a few blocks across ranks (the executor
        # aligns the value actually used to min()); hashing it would split
        # ranks into separate cache dirs and force asymmetric recompiles.
        # gpu_memory_utilization only matters through that block count, so it
        # is hashed only while the count is unresolved: two utilizations that
        # resolve to the same pool share one cache.
        factors["kv_cache"] = {
            "num_gpu_blocks": cache_config.num_gpu_blocks,
            **(
                {"gpu_memory_utilization": cache_config.gpu_memory_utilization}
                if cache_config.num_gpu_blocks is None
                else {}
            ),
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


def _single_size(compile_range: Range) -> int | None:
    """The token bucket a compile range pins, or None for a size range."""
    return compile_range.start if compile_range.is_single_size() else None


@functools.cache
def _bucket_table(
    env_name: str, spec: str, value_re: str
) -> tuple[tuple[int, int, str], ...]:
    """(lo, hi, value) entries of a per-bucket spec: `LO-HI:VALUE` or
    `S:VALUE` entries joined by ';', each VALUE matching `value_re`."""
    table = []
    for entry in spec.split(";"):
        m = re.fullmatch(rf"\s*(\d+)(?:-(\d+))?:({value_re})\s*", entry)
        if m is None:
            raise ValueError(
                f"{env_name}: want LO-HI:VALUE or S:VALUE entries joined"
                f" by ';', got {entry!r} in {spec!r}"
            )
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        if lo > hi:
            raise ValueError(f"{env_name}: LO > HI in {entry!r}")
        if any(lo <= t_hi and t_lo <= hi for t_lo, t_hi, _ in table):
            raise ValueError(f"{env_name}: {entry!r} overlaps")
        table.append((lo, hi, m.group(3)))
    return tuple(table)


def _bucket_value(env_name: str, spec: str, value_re: str, size: int) -> str | None:
    """The value a per-bucket spec gives bucket `size`; None for an unset
    spec or a bucket no entry names."""
    if not spec.strip():
        return None
    for lo, hi, value in _bucket_table(env_name, spec.strip(), value_re):
        if lo <= size <= hi:
            return value
    return None


# One XLA option `name=value`; options joined by '+' (',' separates the
# entries of the recipes' *_EXTRA_SERVER_ENV lists).
_XLA_OPTION_RE = r"[a-z][a-z0-9_]*=[^;+=\s]+"


# Model opt-in (`set_bucket_options`): per-bucket specs that take the place of
# TPU_XLA_DEDUP_MIN_BUNDLES / TPU_XLA_BUCKET_OPTIONS; "" leaves the env var.
_DEDUP_MIN_BUNDLES = ""
_BUCKET_OPTIONS = ""


def set_bucket_options(dedup_min_bundles: str = "", bucket_options: str = "") -> None:
    """Model opt-in (call before the first compile): the per-bucket specs of
    TPU_XLA_DEDUP_MIN_BUNDLES and TPU_XLA_BUCKET_OPTIONS, same syntax; an
    empty value leaves that env var in effect."""
    global _DEDUP_MIN_BUNDLES, _BUCKET_OPTIONS
    if dedup_min_bundles.strip():
        _bucket_table("xla_dedup_min_bundles", dedup_min_bundles.strip(), r"\d+")
    if bucket_options.strip():
        _bucket_table(
            "xla_bucket_options",
            bucket_options.strip(),
            rf"{_XLA_OPTION_RE}(?:\+{_XLA_OPTION_RE})*",
        )
    _DEDUP_MIN_BUNDLES = dedup_min_bundles.strip()
    _BUCKET_OPTIONS = bucket_options.strip()


def xla_compile_options(size: int | None) -> dict[str, str]:
    """XLA compiler options for the program of token bucket `size`
    (TPU_XLA_DEDUP_MIN_BUNDLES, TPU_XLA_BUCKET_OPTIONS); {} keeps the
    compiler's defaults.

    An HLO that appears more than once becomes one shared copy whose code
    each call loads on entry. In decode profiles that load is exposed when
    the call before it is short (the epilogue fusion ahead of each
    all-reduce); inlining small HLOs removes those calls at the price of more
    inline code, and the threshold that pays differs per bucket. Each bucket
    is its own program, so the other code-placement options are per bucket
    too."""
    if size is None:
        return {}
    options = {}
    bundles = _bucket_value(
        "TPU_XLA_DEDUP_MIN_BUNDLES",
        _DEDUP_MIN_BUNDLES or envs.TPU_XLA_DEDUP_MIN_BUNDLES,
        r"\d+",
        size,
    )
    if bundles is not None:
        options["xla_tpu_deduplicated_hlo_min_bundle_count"] = str(int(bundles))
    extra = _bucket_value(
        "TPU_XLA_BUCKET_OPTIONS",
        _BUCKET_OPTIONS or envs.TPU_XLA_BUCKET_OPTIONS,
        rf"{_XLA_OPTION_RE}(?:\+{_XLA_OPTION_RE})*",
        size,
    )
    for option in extra.split("+") if extra is not None else ():
        name, value = option.split("=")
        if name in options:
            raise ValueError(
                f"TPU_XLA_BUCKET_OPTIONS: {name} for bucket {size} is set twice"
            )
        options[name] = value
    return options


def _add_bucket_options(
    env_name: str, spec: str, size: int, options: dict[str, str]
) -> None:
    """Add the `name=value+...` options `spec` gives bucket `size` to
    `options`; an option set twice for one bucket is refused."""
    extra = _bucket_value(
        env_name, spec, rf"{_XLA_OPTION_RE}(?:\+{_XLA_OPTION_RE})*", size
    )
    for option in extra.split("+") if extra is not None else ():
        name, value = option.split("=")
        if name in options:
            raise ValueError(f"{env_name}: {name} for bucket {size} is set twice")
        options[name] = value


def fused_post_xla_options(tokens: int) -> dict[str, str]:
    """XLA compiler options for the fused post-backbone program of a decode
    step of `tokens` tokens (TPU_SPEC_FUSED_POST_XLA_OPTIONS); {} keeps the
    compiler's defaults."""
    options: dict[str, str] = {}
    _add_bucket_options(
        "TPU_SPEC_FUSED_POST_XLA_OPTIONS",
        envs.TPU_SPEC_FUSED_POST_XLA_OPTIONS,
        tokens,
        options,
    )
    return options


def xla_options_context(options: dict[str, str]):
    """The context that compiles the programs built inside it with the XLA
    `options`; a no-op for {}."""
    if not options:
        return contextlib.nullcontext()
    return _custom_compiler_options(options)


def _custom_compiler_options(options: dict[str, str]):
    """torch_tpu's context for XLA options on the compiles inside it; imported
    only when a bucket has options, so an unset env needs nothing new."""
    from torch_tpu._internal.compiler_options import custom_compiler_options

    return custom_compiler_options(options)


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
        options = xla_compile_options(size)
        options_ctx = contextlib.nullcontext()
        if options:
            logger.info(
                "[TpuCompilerAdaptor] XLA options for bucket %d: %s", size, options
            )
            options_ctx = custom_compiler_options(options)
        with torch._guards.tracing(tracing_ctx), options_ctx:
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
        paths = self._peer_paths(key)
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

    def _compile_and_save(
        self,
        *,
        key: str | None,
        save_path: str | None,
        graph: fx.GraphModule,
        example_inputs: list[Any],
        was_wrapped: bool,
        fingerprint: str | None,
        reload_after_save: bool = True,
        size: int | None = None,
    ) -> tuple[Callable[..., Any], bool, bool]:
        """Compile `graph`, persist its bundled entry, and optionally replay.

        Runs the backend inside this helper so no caller frame keeps the
        in-process CompileAndLoad result alive when `reload_after_save` replays
        the saved artifact from disk. Returns `(compiled_fn, saved, had_entry)`.
        """
        compiled_fn, entry = self._run_backend(graph, example_inputs, size)
        had_entry = entry is not None
        saved = False
        if save_path is not None and entry is not None:
            assert key is not None
            saved = self._save_handle(
                key, save_path, entry, graph, was_wrapped, fingerprint
            )
        entry = None
        if saved and reload_after_save:
            # Run the artifact just saved, not the in-process compile result:
            # the latter keeps device tensors alive once it has run, which a
            # runnable rebuilt from the artifact does not. That HBM would
            # otherwise count against the KV budget measured after the profile
            # run, so a rank that compiled the profile bucket sizes a smaller
            # KV cache than one that replayed or loaded it -- across the ranks
            # of one start under peer replay, and between a cold start and the
            # warm start after it, whose different block counts then give the
            # backbone a different compile-cache key. The rebuilt runnable is
            # what replaying ranks and warm starts run.
            assert save_path is not None
            reloaded = self._replay(save_path, graph, was_wrapped, fingerprint)
            if reloaded is not None:
                compiled_fn = reloaded
                # The in-process result holds reference cycles.
                gc.collect()
        return compiled_fn, saved, had_entry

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
        # TPU_SHAPE_VARIANTS_STRICT_KEY: a second variant of a bucket another
        # trace built from different inputs; None otherwise.
        variant = (
            shape_variants.variant_tag(self.cache_dir, key, graph)
            if key is not None and size is not None
            else None
        )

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
            if caching and envs.TPU_PRECOMPILE_PEER_REPLAY and variant is None
            else None
        )
        if variant is not None and caching:
            # Its own artifact, saved next to the first variant's: a warm start
            # that comes through compile rather than load replays it here.
            assert key is not None and self.cache_dir is not None
            variant_path = os.path.join(self.cache_dir, f"{key}.{variant}")
            if os.path.exists(variant_path):
                compiled_fn = self._replay(variant_path, graph, was_wrapped)
                if compiled_fn is not None:
                    if was_wrapped:
                        compiled_fn = self._unwrap_compiled_fn(compiled_fn)
                    shape_variants.remember(self.cache_dir, key, graph, compiled_fn)
                    return compiled_fn, (key, variant_path, was_wrapped)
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
        save_path: str | None = None
        if caching:
            assert self.cache_dir is not None and key is not None
            save_path = os.path.join(
                self.cache_dir, key if variant is None else f"{key}.{variant}"
            )
        compiled_fn, saved, had_entry = self._compile_and_save(
            key=key,
            save_path=save_path,
            graph=graph,
            example_inputs=example_inputs,
            was_wrapped=was_wrapped,
            fingerprint=fingerprint,
            size=size,
        )
        if was_wrapped:
            # Undo _ensure_tuple_output on the result side, so callers see the
            # single tensor the original graph returned.
            compiled_fn = self._unwrap_compiled_fn(compiled_fn)

        handle = None
        if saved:
            assert key is not None and save_path is not None
            handle = (key, save_path, was_wrapped)
        elif caching and not had_entry:
            logger.info(
                "[TpuCompilerAdaptor] No serializable artifact for range %s; "
                "it will be recompiled on the next start",
                compile_range,
            )
        # Under peer replay, other ranks of the host may be waiting for this
        # artifact: say so when it will not come, so they compile it now.
        if fingerprint is not None:
            assert key is not None
            if handle is None:
                self._mark_failed(key, fingerprint)
            else:
                self._clear_failed(key)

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
        if (
            size is not None
            and self.cache_dir is not None
            and shape_variants.strict_enabled()
            and shape_variants._session is not None
        ):
            # TPU_SHAPE_VARIANTS_STRICT_KEY: vLLM's index holds whichever
            # trace's handle was written last, so read this variant's own file
            # (vLLM's path for the first variant, the tagged one otherwise).
            variant = shape_variants.variant_tag(self.cache_dir, key, graph)
            path = os.path.join(
                self.cache_dir, key if variant is None else f"{key}.{variant}"
            )

        logger.info("[TpuCompilerAdaptor] Loading compiled artifact from %s", path)

        # Same deepcopy + output-tuple rewrite as `compile`, so the graph the
        # artifact is checked against is shaped the way it was when saved.
        graph = copy.deepcopy(graph)
        graph, was_wrapped = _ensure_tuple_output(graph)

        compiled_fn = self._replay(path, graph, was_wrapped)
        if compiled_fn is None:
            fingerprint = (
                _graph_fingerprint(graph) if envs.TPU_PRECOMPILE_PEER_REPLAY else None
            )
            # Self-heal: overwrite the artifact vLLM will hand us again next
            # run. Without this a single stale entry recompiles forever.
            save_path = (
                path if self.cache_dir is not None and not self._disable_cache else None
            )
            compiled_fn, _, _ = self._compile_and_save(
                key=key,
                save_path=save_path,
                graph=graph,
                example_inputs=example_inputs,
                was_wrapped=was_wrapped,
                fingerprint=fingerprint,
                size=size,
            )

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
        """Compile or replay a graph keyed by `key` (without shape_variants).

        Assumes callers only invoke this path after KV cache sizing is
        finalized, so cold compiles persist to disk without reloading.
        """
        cache_key = (self.cache_dir, key)
        cached = _KEYED_RUNNABLES.get(cache_key)
        if cached is not None:
            return cached

        graph = copy.deepcopy(graph)
        graph, was_wrapped = _ensure_tuple_output(graph)

        save_path = (
            os.path.join(self.cache_dir, key)
            if self.cache_dir is not None and not self._disable_cache
            else None
        )
        if save_path is not None and os.path.exists(save_path):
            compiled_fn = self._replay(save_path, graph, was_wrapped)
            if compiled_fn is not None:
                if was_wrapped:
                    compiled_fn = self._unwrap_compiled_fn(compiled_fn)
                _KEYED_RUNNABLES[cache_key] = compiled_fn
                return compiled_fn

        fingerprint = (
            _graph_fingerprint(graph)
            if save_path is not None and envs.TPU_PRECOMPILE_PEER_REPLAY
            else None
        )
        if fingerprint is not None:
            peer = self._replay_from_peer(key, graph, was_wrapped, fingerprint)
            if peer is not None:
                compiled_fn, peer_path = peer
                logger.info("[TpuCompilerAdaptor] Replayed %s from %s", key, peer_path)
                if save_path is not None:
                    self._link_artifact(peer_path, save_path)
                if was_wrapped:
                    compiled_fn = self._unwrap_compiled_fn(compiled_fn)
                _KEYED_RUNNABLES[cache_key] = compiled_fn
                return compiled_fn

        # Keyed helper graphs compile after KV cache sizing is locked, so
        # reloading from disk brings no HBM-sizing benefit and would otherwise
        # keep duplicate Tier-1 and deserialized host copies plus repeated
        # gc.collect() cycles across hundreds of helper graphs per rank.
        compiled_fn, saved, _ = self._compile_and_save(
            key=key,
            save_path=save_path,
            graph=graph,
            example_inputs=example_inputs,
            was_wrapped=was_wrapped,
            fingerprint=fingerprint,
            reload_after_save=False,
        )
        if was_wrapped:
            compiled_fn = self._unwrap_compiled_fn(compiled_fn)

        if fingerprint is not None:
            if saved:
                self._clear_failed(key)
            else:
                self._mark_failed(key, fingerprint)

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
