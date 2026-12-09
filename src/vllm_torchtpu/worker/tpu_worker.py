# Copyright 2025 Google LLC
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

# Ensure environment overrides are applied before any other imports,
# especially torch_tpu which might read them at import time.
import vllm_torchtpu.env_override  # noqa: F401  # isort: skip

import ctypes
import gc
import os
import time
import types
from typing import Any, cast
from urllib.parse import urlparse

import torch
import torch.profiler
import torch_tpu  # noqa: F401
from torch._dynamo.utils import counters as dynamo_counters
from torch.compiler._cache import CacheArtifactManager
from torch_tpu._internal.profiler import TpuProfilerConfig
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.kv_transfer import (
    ensure_kv_transfer_initialized,
    get_kv_transfer_group,
    has_kv_transfer_group,
)
from vllm.distributed.parallel_state import (
    ensure_model_parallel_initialized,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_world_group,
    init_distributed_environment,
    model_parallel_is_initialized,
)
from vllm.lora.request import LoRARequest
from vllm.utils.gc_utils import freeze_gc_heap, maybe_attach_gc_debug_callback
from vllm.utils.torch_utils import set_torch_threads_for_runtime
from vllm.v1 import utils as vllm_utils
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

from vllm_torchtpu import envs, mk_envs, profiler_trace, utils
from vllm_torchtpu.compilation import compile_options, helper_cache
from vllm_torchtpu.distributed.pcp_rank_order import pcp_topology_order
from vllm_torchtpu.layers.adapter.attention import TPU_STR_DTYPE_TO_TORCH_DTYPE
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.tpu_pooling import compute_pooling_kv_cache_cap_bytes
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.worker import auto_profile, hbm_account, host_memory
from vllm_torchtpu.worker.runai_repull import ensure_runai_aux_files
from vllm_torchtpu.worker.tpu_rank_binding import get_tpu_worker_binding

logger = init_logger(__name__)


def _get_kv_connector_handshake_metadata_key(metadata=None) -> tuple[int, int]:
    transfer_rank = getattr(metadata, "transfer_rank", None)
    rank = (
        int(transfer_rank)
        if transfer_rank is not None
        else int(get_tensor_model_parallel_rank())
    )
    return get_pp_group().rank_in_group, rank


def _configure_tpu_process_env(
    rank: int, local_rank: int, world_size: int, local_world_size: int
) -> None:
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["LOCAL_WORLD_SIZE"] = str(local_world_size)
    if world_size > 1:
        os.environ["WORLD_SIZE"] = str(world_size)
    else:
        os.environ.pop("WORLD_SIZE", None)
    if rank == 0 and mk_envs.TPU_MK_CUT_XLA_DUMP:
        # The decode megakernel's compiled program as XLA lays it, on one
        # rank: the flags go in before the device's first compile reads them.
        flags = [
            os.environ.get("XLA_FLAGS", ""),
            f"--xla_dump_to={mk_envs.TPU_MK_CUT_XLA_DUMP}",
            "--xla_dump_hlo_as_text",
            f"--xla_dump_hlo_module_re={mk_envs.TPU_MK_CUT_XLA_DUMP_RE}",
        ]
        os.environ["XLA_FLAGS"] = " ".join(f for f in flags if f)
        logger.info("Decode megakernel XLA dump on rank 0: %s", os.environ["XLA_FLAGS"])


def _reconcile_tpu_visible_device_paths(local_world_size: int) -> None:
    """Clear an inherited ``TPU_VISIBLE_DEVICE_PATHS`` when per-rank binding applies.

    ``libtpu`` prioritizes ``TPU_VISIBLE_DEVICE_PATHS`` over ``TPU_VISIBLE_CHIPS``
    and opens every listed path inside each process, so a pod-wide list breaks
    per-rank device binding, device-order overrides, and rank offsets. Clear the
    list when multiple ranks share the host, when more than one path is listed,
    or when ``VLLM_TPU_DEVICE_ORDER``, ``TPU_LOCAL_RANK_OFFSET``, or
    ``DEBUG_TPU_LOCAL_RANK_OFFSET`` is set so ``TPU_VISIBLE_CHIPS`` selects the
    device.
    """
    raw_paths = envs.TPU_VISIBLE_DEVICE_PATHS
    if not raw_paths:
        return
    paths = [p.strip() for p in raw_paths.split(",") if p.strip()]
    reasons: list[str] = []
    if local_world_size > 1:
        reasons.append(f"local_world_size={local_world_size}")
    if len(paths) > 1:
        reasons.append(f"multiple device paths ({len(paths)})")
    if envs.VLLM_TPU_DEVICE_ORDER:
        reasons.append(f"VLLM_TPU_DEVICE_ORDER={envs.VLLM_TPU_DEVICE_ORDER!r}")
    if envs.TPU_LOCAL_RANK_OFFSET:
        reasons.append(f"TPU_LOCAL_RANK_OFFSET={envs.TPU_LOCAL_RANK_OFFSET}")
    if envs.DEBUG_TPU_LOCAL_RANK_OFFSET:
        reasons.append(
            f"DEBUG_TPU_LOCAL_RANK_OFFSET={envs.DEBUG_TPU_LOCAL_RANK_OFFSET}"
        )
    if not reasons:
        return
    os.environ.pop("TPU_VISIBLE_DEVICE_PATHS", None)
    logger.warning_once(
        "TPUWorker | Clearing TPU_VISIBLE_DEVICE_PATHS=%r (%s); each rank "
        "binds its device through TPU_VISIBLE_CHIPS, which needs every TPU "
        "device node of the host to be visible to this process.",
        raw_paths,
        ", ".join(reasons),
    )


def _release_free_host_heap() -> None:
    """Return free allocator pages from model loading and compilation to the OS."""
    process = ctypes.CDLL(None)
    if hasattr(process, "MallocExtension_ReleaseFreeMemory"):
        process.MallocExtension_ReleaseFreeMemory()
        logger.info("Released free host heap via tcmalloc.")
    elif hasattr(process, "malloc_trim"):
        process.malloc_trim(0)
        logger.info("Released free host heap via glibc malloc_trim.")


def _rss_gib() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / (1 << 20)
    return 0.0


def _host_mem_available_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1 << 20)
    return 0.0


def release_compile_host_memory(where: str) -> None:
    """Frees the host memory the warm-up's compiles hold before a long host-only phase.

    The decode megakernel composes its step programs on the host for up to two
    hours after the warm-up, inside capture_model, before
    compile_or_warm_up_model's own release runs. On a tpu7x Exos host a TPU
    halts with a UserFatal once the host's memory runs low (MemAvailable at
    33-58 GiB in every such halt). Most of what this returns is the free heap
    the allocator keeps after the warm-up's compiles: about 11 GiB a worker,
    eight workers a host, on GLM-5.2's gw4 decode.
    """
    before = _rss_gib()
    CacheArtifactManager.clear()
    _drop_traced_module_refs()
    gc.collect()
    _release_free_host_heap()
    logger.info(
        "Released compile-time host memory %s: RSS %.1f GiB -> %.1f GiB, "
        "host MemAvailable %.1f GiB.",
        where,
        before,
        _rss_gib(),
        _host_mem_available_gib(),
    )


# TODO(https://github.com/pytorch/pytorch/issues/206390): Remove this constant,
# _drop_traced_module_refs(), and its call in compile_or_warm_up_model() once
# torch's aot_module_simplified stops attaching the traced module's zero_grad,
# named_parameters and named_buffers to the forward it returns; the
# graph-liveness check in test_drop_traced_module_refs_frees_compile_time_graphs
# then fails.
_AOT_TRACED_MODULE_ATTRS = ("zero_grad", "named_parameters", "named_buffers")


def _drop_traced_module_refs() -> None:
    """Drop the traced modules that aot_autograd leaves on compiled forwards.

    `aot_module_simplified` hangs the traced GraphModule's `zero_grad`,
    `named_parameters` and `named_buffers` on the forward it returns, and
    Dynamo's `disable()` wrapper copies them along with the forward's
    `__qualname__`. Inference never calls them, but they keep every
    compile-time graph, with its fake tensors and stack traces, in host memory
    for the life of the worker.
    """
    # Every compile path that reaches `aot_module_simplified` increments
    # `counters["aot_autograd"]["ok"]` in `AotAutograd.__call__`, while cached
    # artifact replays (`deserialize_bundled_cache_entry`) do not. Skip the
    # full-heap scan when no fresh AOTAutograd compiles ran in this worker
    # (including profile_run).
    if not dynamo_counters["aot_autograd"]["ok"]:
        return
    dropped = 0
    for obj in gc.get_objects():
        # type(), not isinstance(): isinstance() reads __class__, which some
        # deprecated torch objects turn into a warning.
        if type(obj) is not types.FunctionType or not obj.__qualname__.endswith(
            "aot_module_simplified.<locals>.forward"
        ):
            continue
        attrs = obj.__dict__
        for name in _AOT_TRACED_MODULE_ATTRS:
            if name in attrs:
                del attrs[name]
                dropped += 1
    logger.info("Dropped %d traced-module references from compiled forwards.", dropped)


class TPUWorker(WorkerBase):
    # Runner class to build in init_device(); Omni workers override it with a
    # runner that adds the stage-specific hooks.
    model_runner_cls: type[TPUModelRunner] = TPUModelRunner
    # Set in __init__ when TPU_AUTO_PROFILE_START_STEP is on; the class default
    # keeps execute_model working on workers built without __init__.
    _auto_profile: auto_profile.AutoProfileWindow | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
        devices=None,
        ip: str = "localhost",
    ):
        # Arm this process's tpu_compile functions (tpu_compile options, all
        # off by default) before any compiled function can run.
        compile_options.apply(vllm_config)

        from vllm_torchtpu import patch_registry

        patch_registry.apply("worker_init")
        # This process creates the worker's reply ring to the engine.
        from vllm_torchtpu.distributed.pp_engine import widen_message_rings

        widen_message_rings(vllm_config)

        super().__init__(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=is_driver_worker,
        )
        # One worker per host logs the container's memory every
        # TPU_HOST_MEMORY_LOG_S seconds (off by default): a host OOM during
        # compile otherwise kills a worker without an error line.
        host_memory.maybe_start(envs.TPU_HOST_MEMORY_LOG_S)

        # Multi-host object-storage serve: ranks on hosts other than the API
        # server's receive a model_config.model rewritten to a local aux-file
        # dir that only exists on the head host — recreate it here before
        # anything re-parses the config/tokenizer (see runai_repull).
        ensure_runai_aux_files(self.model_config)
        # WorkerBase initializes self.device=None which makes vLLM's
        # MultiprocExecutor.async_output_busy_loop call
        # current_platform.set_device(None) → TPU has no torch device-switching
        # API (pinning is via TPU_VISIBLE_CHIPS env var). Drop the attribute
        # so hasattr(self.worker, "device") returns False and the call skips.
        if hasattr(self, "device"):
            del self.device

        # TPU compilation requires static shapes, so clear dynamic compile
        # ranges vLLM might have added.
        self.compilation_config.compile_ranges_endpoints = []

        # TPU-specific extras not in WorkerBase.
        self.devices = devices if devices is not None else []
        self.device_ranks = set(device.id for device in self.devices)

        if self.cache_config.cache_dtype == "auto":
            model_dtype = self.model_config.dtype
            self.kv_cache_dtype = (
                TPU_STR_DTYPE_TO_TORCH_DTYPE[model_dtype]
                if isinstance(model_dtype, str)
                else model_dtype
            )
        else:
            self.kv_cache_dtype = TPU_STR_DTYPE_TO_TORCH_DTYPE[
                self.cache_config.cache_dtype
            ]

        # TPU profiler: every worker captures the chips it owns into its own
        # sandbox, and the captures are merged into one run directory on stop
        # (see profiler_trace). A worker can only trace its own chips, so
        # capturing on rank 0 alone would miss the rest of the slice.
        self.profile_dir: str | None = None
        self.profile_context = None
        self.profile_run_dir: str | None = None
        self.profile_capture_dir: str | None = None
        self.profile_canonical_ts: str | None = None
        self.profile_session_key: str | None = None
        self.profile_session_index = 0
        # Rank/world used to label and merge traces. init_device() upgrades
        # these to the slice-global TPU rank, which — unlike parallel_config's
        # TPxPP-scoped rank — is unique across DP replicas too.
        self.profile_rank = self.rank
        self.profile_world_size = self.parallel_config.world_size
        torch_profiler_dir = self.vllm_config.profiler_config.torch_profiler_dir
        if torch_profiler_dir:
            self.profile_dir = torch_profiler_dir
            logger.info(
                "Profiling enabled. Traces will be saved to: %s", self.profile_dir
            )
        # TPU_AUTO_PROFILE_START_STEP: trace a window of steps without a
        # /start_profile call (worker/auto_profile.py).
        if envs.TPU_AUTO_PROFILE_START_STEP > 0:
            auto_dir = os.path.expandvars(envs.TPU_AUTO_PROFILE_DIR)
            if self.profile_dir is None and auto_dir:
                self.profile_dir = auto_dir
            if self.profile_dir is None or envs.USE_PHASED_PROFILER:
                logger.warning(
                    "TPU_AUTO_PROFILE_START_STEP is set but %s; no auto profile.",
                    "there is no trace directory (TPU_AUTO_PROFILE_DIR or "
                    "--profiler-config.torch_profiler_dir)"
                    if self.profile_dir is None
                    else "USE_PHASED_PROFILER drives the profiler",
                )
            else:
                self._auto_profile = auto_profile.AutoProfileWindow(
                    envs.TPU_AUTO_PROFILE_START_STEP,
                    envs.TPU_AUTO_PROFILE_NUM_STEPS,
                    start=lambda: self.profile(is_start=True),
                    stop=lambda: self.profile(is_start=False),
                )

    def set_kv_cache_layout(
        self, kv_cache_layout: str, cp_kv_cache_interleave_size: int
    ) -> None:
        # TPU resolves before model load because layout determines its page
        # geometry. Check the actual loaded backends when engine core publishes
        # that choice; its pre-resolved-config path does not validate them.
        supported = self.get_supported_kv_cache_layouts()
        if kv_cache_layout not in supported:
            raise ValueError(
                f"TPU KV cache layout {kv_cache_layout} is incompatible with "
                f"the loaded attention backends; supported layouts: {supported}"
            )
        super().set_kv_cache_layout(kv_cache_layout, cp_kv_cache_interleave_size)

    def initialize_cache(self, num_gpu_blocks: int, num_cpu_blocks: int) -> None:
        self.cache_config.num_gpu_blocks = num_gpu_blocks
        self.cache_config.num_cpu_blocks = num_cpu_blocks

    def init_device(self):
        # vLLM's MultiprocExecutor passes per-engine rank/local_rank as
        # constructor args. Native vLLM DP keeps those values local to the DP
        # engine and lets init_distributed_environment() derive the global
        # distributed rank from ParallelConfig.data_parallel_rank.
        #
        # TorchTPU currently also reads torchrun-style env vars for physical
        # chip/PjRt binding. Keep that as a compatibility shim only: env rank
        # values describe the unified TPU slice, while the vLLM distributed
        # init below still receives upstream-shaped local rank/world args.
        # TORCH_TPU_SLICEBUILDER_ADDRESSES and TORCH_TPU_TOPOLOGY are
        # already inherited from the parent process (set by
        # prepare_tpu_environment() in tpu_platform.py).
        pc = self.parallel_config
        dp_size = utils.get_dp_size(pc)
        pcp_size = pc.prefill_context_parallel_size
        binding = get_tpu_worker_binding(
            pc,
            self.rank,
            self.local_rank,
            env=os.environ,
            use_spawned_pcp_local_rank=True,
        )
        # Slice-global rank: unique per worker process across DP replicas and
        # TP/PP ranks, which is what trace filenames must be keyed on. Set
        # before TPUModelRunner is built below, since the phased profiler
        # takes these at construction time.
        self.profile_rank = binding.rank
        self.profile_world_size = binding.world_size
        if dp_size > 1:
            per_engine_world = pc.world_size
            dp_rank = binding.dp_rank

            # TorchTPU uses independent per-engine tpu_dist worlds unless EP
            # needs a unified DP*TP world for expert collectives.
            if pc.enable_expert_parallel:
                pc.data_parallel_size = dp_size
                pc.data_parallel_rank = dp_rank
                if pc.data_parallel_rank_local is None:
                    pc.data_parallel_rank_local = dp_rank
            else:
                pc.data_parallel_size = 1
                # ParallelConfig's own validator requires
                # data_parallel_size_local <= data_parallel_size. vLLM core's
                # own analogous single-engine collapse (run_engine_core's
                # non-MoE DP path) sets both fields together for the same
                # reason: https://github.com/vllm-project/vllm/blob/main/vllm/config/parallel.py#L1044
                pc.data_parallel_size_local = 1
                pc.data_parallel_rank = 0
                pc.data_parallel_rank_local = 0

            master_addr = os.environ.get("TORCH_TPU_DP_MASTER_ADDR", "localhost")
            master_port = os.environ["TORCH_TPU_DP_MASTER_PORT"]
            os.environ.update(binding.as_env())
            os.environ["MASTER_ADDR"] = str(master_addr)
            os.environ["MASTER_PORT"] = str(master_port)

            if pc.enable_expert_parallel:
                # Setting data_parallel_size above puts
                # init_distributed_environment() on its DP path, where it
                # discards the rank and the init method it was handed and
                # recomputes both: rank becomes
                # `data_parallel_rank * world_size + rank`, and the rendezvous
                # becomes data_parallel_master_ip plus a port popped from the
                # DP port list. Both predate this worker having an
                # executor-assigned slice placement, and both are wrong here.
                #
                # The address is wrong outright: data_parallel_master_ip
                # defaults to 127.0.0.1, so each host's workers rendezvous on
                # their own loopback and the two halves of the slice never
                # meet -- init_process_group then blocks until the engine
                # start timeout. Point it at the host holding slice rank 0,
                # which every worker derived identically in Step 7 of the
                # executor. The port needs no such fixup: it is popped from a
                # list built once on the driver and carried unchanged into
                # every worker, so all of them already agree on it. Leave
                # data_parallel_master_port alone -- MASTER_PORT below is
                # torch_tpu's own slice rendezvous, and forcing it here would
                # collide with that.
                pc.data_parallel_master_ip = master_addr
                # Ray hands each engine whichever chips were free, so slice
                # ranks do not run dp-rank-major and binding.rank is not
                # `dp_rank * per_engine_world + self.rank`. Pre-subtract the
                # offset the rewrite is about to add, so it lands back on the
                # slice rank this worker is actually bound to. The subtraction
                # can go negative for an engine placed early in the slice;
                # that value is consumed by the rewrite before torch sees it.
                init_rank = binding.rank - dp_rank * per_engine_world
                init_world = binding.init_world_size
                dist_init_method = self.distributed_init_method
            else:
                # Dense DP has no cross-rank collective, so each replica
                # should bootstrap its own isolated torch_tpu slice instead
                # of sharing check_and_update_config's full DP*TP-wide one
                # (RANK/WORLD_SIZE above are already replica-local via
                # binding.as_env()). Narrow the inherited full-slice
                # TORCH_TPU_SLICEBUILDER_ADDRESSES down to just this
                # replica's own per_engine_world workers -- narrowing
                # (rather than each worker picking fresh ports
                # independently) keeps the address list agreed upon by
                # every worker in this replica, since it's sliced
                # deterministically out of the same parent-established list
                # every sibling worker also inherited.
                full_sb_addresses = os.environ.get(
                    "TORCH_TPU_SLICEBUILDER_ADDRESSES", ""
                )
                sb_addresses = full_sb_addresses.split(",") if full_sb_addresses else []
                start = dp_rank * per_engine_world
                my_sb_addresses = sb_addresses[start : start + per_engine_world]
                if len(my_sb_addresses) == per_engine_world:
                    os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] = ",".join(
                        my_sb_addresses
                    )
                else:
                    logger.warning(
                        "Expected %d slicebuilder addresses for dp_rank=%d "
                        "at offset %d, found %d in inherited list %r; "
                        "leaving TORCH_TPU_SLICEBUILDER_ADDRESSES as-is.",
                        per_engine_world,
                        dp_rank,
                        start,
                        len(my_sb_addresses),
                        full_sb_addresses,
                    )
                from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

                os.environ["TORCH_TPU_TOPOLOGY"] = TpuPlatform._get_tpu_topology(
                    per_engine_world
                )
                # Request this worker's own physical chip explicitly,
                # instead of relying on the flattened-rank chip binding EP
                # uses, so independent replicas don't contend for the same
                # chips. Both TPU_VISIBLE_CHIPS and TPU_VISIBLE_DEVICES must
                # be set -- TorchTPU only honors the chip pin under the
                # RANK/WORLD_SIZE distributed bootstrap when both agree.
                os.environ["TPU_VISIBLE_CHIPS"] = str(binding.native_local_rank)
                os.environ["TPU_VISIBLE_DEVICES"] = str(binding.native_local_rank)
                os.environ["ALLOW_MULTIPLE_LIBTPU_LOAD"] = "1"
                init_rank = binding.init_rank
                init_world = binding.init_world_size
                dist_init_method = self.distributed_init_method
            tpu_device_local_world = binding.slice_local_world_size
            local_rank_for_init = binding.init_local_rank
            dist_world_size = binding.world_size
            logger.info(
                "TPU DP worker: dp_size=%d dp_rank=%d per_engine_world=%d "
                "self.rank=%d self.local_rank=%d -> tpu_rank=%d "
                "tpu_local_rank=%d global_world=%d "
                "init_local_rank=%d "
                "(vllm_init_rank=%d vllm_init_world=%d)",
                dp_size,
                dp_rank,
                per_engine_world,
                self.rank,
                self.local_rank,
                binding.rank,
                binding.local_rank,
                binding.world_size,
                binding.init_local_rank,
                init_rank,
                init_world,
            )
        else:
            dist_init_method = self.distributed_init_method
            parsed = urlparse(dist_init_method)
            if parsed.scheme == "tcp" and parsed.hostname and parsed.port:
                os.environ.setdefault("MASTER_ADDR", parsed.hostname)
                os.environ.setdefault("MASTER_PORT", str(parsed.port))
            elif parsed.scheme == "file" and parsed.path:
                # vLLM 0.29's local executors rendezvous through FileStore.
                # Keep that store for torch.distributed. Multi-rank PjRt also
                # requires MASTER_PORT, chosen once by the parent's shared
                # slice preparation and inherited by all local workers.
                os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            else:
                raise ValueError(
                    "Expected tcp://<host>:<port> or file://<path> "
                    f"distributed_init_method, got: {dist_init_method!r}"
                )
            if pcp_size > 1:
                logger.info(
                    "PCP native-rank TPU binding | rank=%d "
                    "native_local_rank=%d local_rank_env=%d "
                    "tpu_local_rank_env=%d local_world=%s "
                    "tpu_local_world=%d",
                    self.rank,
                    self.local_rank,
                    binding.init_local_rank,
                    binding.local_rank,
                    binding.world_size,
                    binding.local_world_size,
                )
                init_rank = binding.init_rank
                init_world = binding.init_world_size
                local_rank_for_init = binding.init_local_rank
                dist_world_size = binding.world_size
                os.environ.update(binding.as_env())
                tpu_device_local_world = binding.local_world_size
            else:
                local_world = os.environ.get("LOCAL_WORLD_SIZE") or pc.world_size
                local_rank_for_init = int(self.local_rank)
                debug_local_rank_offset = envs.DEBUG_TPU_LOCAL_RANK_OFFSET
                tpu_local_rank_env = local_rank_for_init + debug_local_rank_offset
                tpu_local_world = int(local_world)
                if debug_local_rank_offset:
                    tpu_local_world = max(
                        tpu_local_world, debug_local_rank_offset + pc.world_size
                    )
                    logger.info(
                        "DEBUG TPU local rank offset applied: rank=%d "
                        "local_rank=%d DEBUG_TPU_LOCAL_RANK_OFFSET=%d -> "
                        "tpu_local_rank=%d tpu_local_world=%d",
                        self.rank,
                        self.local_rank,
                        debug_local_rank_offset,
                        tpu_local_rank_env,
                        tpu_local_world,
                    )
                init_rank = self.rank
                init_world = pc.world_size
                dist_world_size = pc.world_size
                _configure_tpu_process_env(
                    self.rank, tpu_local_rank_env, pc.world_size, tpu_local_world
                )
                tpu_device_local_world = tpu_local_world
            if envs.TPU_LOCAL_RANK_OFFSET:
                logger.info(
                    "TPU local-rank offset binding | rank=%d local_rank=%d "
                    "offset=%d -> tpu_local_rank=%d tpu_local_world=%d",
                    self.rank,
                    self.local_rank,
                    envs.TPU_LOCAL_RANK_OFFSET,
                    binding.local_rank,
                    binding.local_world_size,
                )

        _reconcile_tpu_visible_device_paths(tpu_device_local_world)

        if not self.devices:
            self.devices = [torch.device("tpu")]

        from vllm.platforms import current_platform

        from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

        tpu_platform = cast(TpuPlatform, current_platform)
        dist_backend = tpu_platform.get_worker_distributed_backend(dist_world_size)

        with set_current_vllm_config(self.vllm_config):
            init_distributed_environment(
                world_size=init_world,
                rank=init_rank,
                local_rank=local_rank_for_init,
                distributed_init_method=dist_init_method,
                backend=dist_backend,
            )
        # The PCP group keeps its natural rank order. Reordering it used to be
        # how the ring was chosen, on the understanding that the ring followed
        # the group's own rank order. google-pytorch/torch_tpu#3522 binds
        # partition index p to PyTorch rank p, so the ring follows the global
        # rank order and a permuted group no longer reaches it. What a permuted
        # group would still do is make rank_in_group differ from the rank the
        # kernels index by, while the host splits tokens by rank_in_group --
        # the mismatch this path exists to avoid. The ring stays good because
        # the rank -> chip binding is already a Hamiltonian cycle: libtpu opens
        # devices in ascending PCI order, and consecutive ranks land on
        # ICI-adjacent chips.
        with (
            set_current_vllm_config(self.vllm_config),
            pcp_topology_order(
                None,
                preserve_dcp_order=(
                    pcp_size > 1
                    and self.parallel_config.decode_context_parallel_size > 1
                ),
            ),
        ):
            ensure_model_parallel_initialized(
                tensor_model_parallel_size=self.parallel_config.tensor_parallel_size,
                pipeline_model_parallel_size=self.parallel_config.pipeline_parallel_size,
                prefill_context_model_parallel_size=pcp_size,
                decode_context_model_parallel_size=self.parallel_config.decode_context_parallel_size,
            )

        pp_group = get_pp_group()
        is_first_rank = pp_group.is_first_rank
        is_last_rank = pp_group.is_last_rank

        # TODO: Fix device assignment
        # WorkerBase declares `nn.Module | None`; this worker always holds a
        # TPUModelRunner from here on.
        # pyrefly: ignore[bad-override-mutable-attribute]
        self.model_runner: TPUModelRunner = self.model_runner_cls(
            self.vllm_config,
            self.devices[0],
            profiler_rank=self.profile_rank,
            profiler_world_size=self.profile_world_size,
        )
        logger.info(
            "Init worker | "
            "rank=%s | "
            "is_first_rank=%s | "
            "is_last_rank=%s | "
            "is_driver_worker=%s | ",
            self.rank,
            is_first_rank,
            is_last_rank,
            self.is_driver_worker,
        )
        # f"hbm={utils.hbm_usage_gb(self.devices)}GiB")
        vllm_utils.report_usage_stats(self.vllm_config)

    def _kv_cache_size_pinned(self) -> bool:
        """Whether every rank's KV block count is already fixed by
        `num_gpu_blocks_override`, set by the user or by the runner's uniform
        hybrid sizing in get_kv_cache_spec, which vLLM calls before
        determine_available_memory. Compact-mamba sizing does not set it until
        after the profile run (KVCacheManager.size_compact_mamba_kv_cache).

        Agreed (MIN) across the world group, which is exactly the ranks that
        share the profile run's collectives: this engine's TP x PCP x PP ranks,
        plus the other DP engines only when EP couples them -- dense DP engines
        each get their own tpu_dist world (see init_device).
        """
        pinned = int(self.cache_config.num_gpu_blocks_override is not None)
        dist = torch.distributed
        if (
            dist.is_available()
            and dist.is_initialized()
            and model_parallel_is_initialized()
        ):
            world = get_world_group()
            if world.world_size > 1:
                pinned = utils.min_over_group(pinned, world.cpu_group)
        return bool(pinned)

    def determine_available_memory(self) -> int:
        # To determine a reasonable kv_cache_memory_bytes for a specific vllm
        # setup, users can run vllm without this flag, and collect the
        # total_hbm_avail_gb value logged later in this function -- only from
        # a run whose log says profile_run=ran. With profile_run=skipped (the
        # KV size was pinned first, by --num-gpu-blocks-override or the uniform
        # hybrid sizing) that value was measured before any activation memory
        # was allocated, so it over-sizes the KV cache: pin
        # --num-gpu-blocks-override from the "TPU KV cache size" line instead.
        if kv_cache_memory_bytes := self.cache_config.kv_cache_memory_bytes:
            msg = (
                "kv_cache_memory_bytes in cache_config is specified."
                "This does not respect the gpu_memory_utilization config. "
                "Only use kv_cache_memory_bytes config "
                "when you want manual control of KV cache memory size. "
                "If OOM'ed, check the difference of initial free "
                "memory between the current run and the previous run "
                "where kv_cache_memory_bytes is suggested and update it "
                "correspondingly."
            )
            logger.info(msg)
            self.model_runner.kv_cache_manager.size_compact_mamba_kv_cache(
                kv_cache_memory_bytes
            )
            return kv_cache_memory_bytes

        profile_skipped = self._kv_cache_size_pinned()
        if profile_skipped:
            # The KV cache size is already fixed: vLLM replaces the block count
            # derived from the budget below with num_gpu_blocks_override, so
            # profiling it would only cost a throwaway compile of the largest
            # token bucket. The kernel pre-warm it also does already ran in
            # load_model (_initialize_pallas_kernels), and its sampling
            # precompiles run again in capture_model. The budget below then
            # sees the HBM in use after load_model, without the profile
            # compile's activation slab and program reservation.
            logger.info(
                "Skipping the profile run: the KV cache size is pinned "
                "(num_gpu_blocks_override=%d) before memory profiling.",
                self.cache_config.num_gpu_blocks_override,
            )
        else:
            self.model_runner.profile_run(self.model_runner.max_num_tokens)

        # VLLM directive of the percentage of HBM memory the model executor can use.
        # gpu_memory_utilization is None when unset; the resolved value applies
        # its default.
        gpu_memory_utilization = self.cache_config.resolved_gpu_memory_utilization
        budget = utils.compute_hbm_budget(self.devices, gpu_memory_utilization)

        # Some KV connectors allocate HBM AFTER profile_run completes — e.g.,
        # an offload spec with a host<->device transfer staging buffer, or a
        # P/D disagg connector with NCCL receive buffers. An adapter swap
        # holds HBM only while it runs, and the buffered pipeline hand-off
        # allocates its buffers after profile_run too. vLLM's normal
        # accounting misses those bytes, so subtract them from the KV-cache
        # budget.
        reserves = self.model_runner.post_profile_hbm_reserves()
        available = utils.min_across_ep_dp(
            self.parallel_config, budget.available - sum(reserves)
        )

        total_hbm_limit_gb = round(budget.total_limit / utils.GBYTES, 2)
        total_hbm_limit_cap_gb = round(budget.cap / utils.GBYTES, 2)
        total_hbm_used_gb = round(budget.total_used / utils.GBYTES, 2)
        kv_connector_hbm_reserve_gb = round(reserves.kv_connector / utils.GBYTES, 2)
        lora_slot_write_hbm_gb = round(reserves.lora_slot_write / utils.GBYTES, 2)
        pp_handoff_hbm_reserve_gb = round(reserves.pp_handoff / utils.GBYTES, 2)
        routed_experts_hbm_reserve_gb = round(reserves.routed_experts / utils.GBYTES, 2)
        total_hbm_avail_gb = round(available / utils.GBYTES, 2)
        logger.info(
            "Memory statistics | "
            "total_hbm_limit_gb=%rGiB | "
            "total_hbm_limit_cap_gb=%rGiB | "
            "total_hbm_used_gb=%rGiB | "
            "kv_connector_hbm_reserve_gb=%rGiB | "
            "lora_slot_write_hbm_gb=%rGiB | "
            "pp_handoff_hbm_reserve_gb=%rGiB | "
            "routed_experts_hbm_reserve_gb=%rGiB | "
            "total_hbm_avail_gb=%rGiB | "
            "profile_run=%s",
            total_hbm_limit_gb,
            total_hbm_limit_cap_gb,
            total_hbm_used_gb,
            kv_connector_hbm_reserve_gb,
            lora_slot_write_hbm_gb,
            pp_handoff_hbm_reserve_gb,
            routed_experts_hbm_reserve_gb,
            total_hbm_avail_gb,
            "skipped" if profile_skipped else "ran",
        )

        if available <= 0:
            fix = (
                f"increasing --gpu-memory-utilization from "
                f"{gpu_memory_utilization} to a larger value"
            )
            if reserves.lora_slot_write > 0:
                fix += ", or lowering --max-loras or --max-lora-rank"
            if reserves.routed_experts > 0:
                fix += (
                    ", or lowering --max-num-batched-tokens or --max-num-seqs, "
                    "or dropping compile_sizes above --max-num-batched-tokens"
                )
            raise ValueError(
                f"{total_hbm_used_gb=}GiB plus the HBM reserved after the "
                f"memory profile ({kv_connector_hbm_reserve_gb=}GiB, "
                f"{lora_slot_write_hbm_gb=}GiB, "
                f"{pp_handoff_hbm_reserve_gb=}GiB, "
                f"{routed_experts_hbm_reserve_gb=}GiB) exceeds "
                f"{total_hbm_limit_cap_gb=}GiB by "
                f"{-total_hbm_avail_gb}GiB. Please consider {fix}."
            )

        # From the post-profile budget, so the pool leaves room for activations.
        self.model_runner.kv_cache_manager.size_compact_mamba_kv_cache(available)

        cap = self._pooling_kv_cache_cap_bytes()
        if cap is not None and cap < available:
            logger.info(
                "Pooling KV cache cap: %.2f GiB of %.2f GiB available; "
                "%.2f GiB reclaimed (consider raising --max-num-batched-tokens; "
                "set VLLM_TPU_POOLING_KV_CACHE_TOKENS=0 to disable).",
                cap / utils.GBYTES,
                available / utils.GBYTES,
                (available - cap) / utils.GBYTES,
            )
            available = cap
        return available

    def _pooling_kv_cache_cap_bytes(self) -> int | None:
        """Deterministic KV budget for pure pooling models, or None.

        Pooling requests are prefill-only, so KV only has to hold the in-flight
        steps plus the earlier chunks of requests still in chunked prefill.
        The cap is derived from the config alone, so num_gpu_blocks (and thus
        the backbone compile hash) is identical across restarts and ranks.
        """
        runner = getattr(self, "model_runner", None)
        setting = envs.VLLM_TPU_POOLING_KV_CACHE_TOKENS
        if (
            runner is None
            or not getattr(runner, "is_pooling_model", False)
            or setting == 0
            or self.cache_config.num_gpu_blocks_override is not None
            or self.parallel_config.pipeline_parallel_size > 1
            or self.vllm_config.kv_transfer_config is not None
            or getattr(self.model_config, "is_hybrid", False)
        ):
            return None
        sc = self.scheduler_config
        return compute_pooling_kv_cache_cap_bytes(
            runner.get_kv_cache_spec(),
            max_model_len=self.model_config.max_model_len,
            max_num_batched_tokens=sc.max_num_batched_tokens,
            max_num_seqs=sc.max_num_seqs,
            async_scheduling=bool(sc.async_scheduling),
            long_prefill_token_threshold=sc.long_prefill_token_threshold,
            override_tokens=setting if setting > 0 else None,
        )

    def execute_model(self, scheduler_output):
        if self._auto_profile is not None:
            self._auto_profile.before_step(scheduler_output.total_num_scheduled_tokens)
        return self.model_runner.execute_model(scheduler_output)

    def sample_tokens(self, grammar_output):
        return self.model_runner.sample_tokens(grammar_output)

    def profile_pipeline_chunks(self) -> dict:
        return self.model_runner.profile_pipeline_chunks()

    def pipeline_chunk_limits(self) -> dict:
        return self.model_runner.pipeline_chunk_limits()

    def take_draft_token_ids(self):
        return self.model_runner.take_draft_token_ids()

    def mk_quar_stage2(self, on: bool, why: str | None = None) -> dict:
        """Stage 2 of the row quarantine on this rank, as the engine core's
        RPC asks (core/row_quarantine.py); the rank's state."""
        engine = self.model_runner._mk_engine
        if engine is None:
            return {"rank": self.rank, "on": False, "why": "no megakernel adapter"}
        return engine.set_quar_stage2(on, why)

    def mk_page0_report(self) -> dict:
        """The backbone pools whose page 0 holds non-zero elements on this
        rank, with their counts (MkEngine.page0_nonzero): form A's contract
        is that none does."""
        engine = self.model_runner._mk_engine
        if engine is None:
            return {"rank": self.rank, "page0_nonzero": None}
        return {"rank": self.rank, "page0_nonzero": engine.page0_nonzero()}

    @torch.no_grad()
    def execute_dummy_batch(self) -> None:
        """Run an idle DP step with the same collective pattern as active DP."""
        runner = self.model_runner
        bucket, target_num_chunks = runner._dp_coordinated_step(0, 0)
        if bucket is None:
            # TPU compiles exact token buckets, so the idle-engine dummy must
            # use one of the precompiled model-forward shapes.
            dummy_tokens = runner.num_tokens_paddings[0]
            runner._dummy_run(
                dummy_tokens,
                runner.num_reqs_max_model_len,
                runner.max_num_blocks_per_req,
                use_max_model_len=True,
            )
            return
        # Single DP-EP pairing entry: all target dummy forwards, then all draft
        # dummy forwards, in the runner that owns the state.
        runner._run_dp_idle_pairing(bucket, target_num_chunks)

    def profile(
        self,
        is_start: bool = True,
        profile_prefix: str | None = None,
        profiler_kwargs: dict[str, Any] | None = None,
    ):
        if envs.USE_PHASED_PROFILER:
            # A phased run captures one trace per inference phase rather than
            # a single continuous one, driven from TPUModelRunner since phase
            # detection needs per-step batch composition. profile() still owns
            # arming/disarming it, so both profilers share one trigger.
            if is_start:
                self.model_runner.start_phased_profiling(
                    profile_prefix, profiler_kwargs=profiler_kwargs
                )
            else:
                self.model_runner.stop_phased_profiling()
            return

        if self.profile_dir is None:
            logger.warning("Profile directory is not set. Skipping profiling.")
            return

        if is_start:
            if self.profile_context is not None:
                logger.warning("Profiler is already running. Ignoring start request.")
                return
            from vllm_torchtpu.tracing.options import resolve_profile_dir_and_opts

            profile_dir, standard_opts, advanced_opts = resolve_profile_dir_and_opts(
                self.profile_dir, profile_prefix, profiler_kwargs=profiler_kwargs
            )
            os.makedirs(profile_dir, exist_ok=True)
            # All ranks capture concurrently, so each writes into its own
            # sandbox under a run directory they agree on; stop merges them.
            self.profile_run_dir = profile_dir
            self.profile_session_key = self._next_profile_session_key()
            self.profile_canonical_ts = profiler_trace.resolve_canonical_dst_ts(
                profile_dir, self.profile_rank, session_key=self.profile_session_key
            )
            self.profile_capture_dir = profiler_trace.rank_capture_dir(
                profile_dir, self.profile_rank
            )
            os.makedirs(self.profile_capture_dir, exist_ok=True)

            logger.info(
                "Starting TorchTPU profiler trace at %s...", self.profile_capture_dir
            )
            handler = torch.profiler.tensorboard_trace_handler(
                dir_name=self.profile_capture_dir, use_gzip=True
            )
            config = TpuProfilerConfig(
                run_dir=self.profile_capture_dir,
                host_tracer_level=standard_opts["host_tracer_level"],
                device_tracer_level=standard_opts["device_tracer_level"],
                python_tracer_level=standard_opts["python_tracer_level"],
                experimental_options=advanced_opts,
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
            except Exception:
                self.profile_context = None
                raise
        else:
            if self.profile_context is None:
                logger.warning("Profiler context is not set. Cannot stop profiler.")
                return
            logger.info("Stopping TorchTPU profiler trace...")
            try:
                # The trace is written by the on_trace_ready handler during
                # __exit__, so it is on disk once this returns.
                self.profile_context.__exit__(None, None, None)
            finally:
                self.profile_context = None
            # Merge into the run directory this capture was started under,
            # which is what the sandbox path is relative to, rather than
            # re-deriving it from the stop call's prefix.
            profile_dir = self.profile_run_dir
            if self.profile_capture_dir and self.profile_canonical_ts:
                assert profile_dir is not None
                profiler_trace.merge_rank_capture(
                    self.profile_capture_dir,
                    profile_dir,
                    self.profile_canonical_ts,
                    self.profile_rank,
                    world_size=self.profile_world_size,
                )
                if self.profile_rank == 0:
                    profiler_trace.clear_canonical_ts_marker(
                        profile_dir, self.profile_session_key
                    )
            logger.info("Profiler trace saved to %s", profile_dir)
            self.profile_run_dir = None
            self.profile_capture_dir = None
            self.profile_canonical_ts = None
            self.profile_session_key = None
            # Some of the capture's results are left in reference cycles, which
            # only the cyclic collector frees, and on a serving worker its next
            # full pass can be far off. Collect now so the capture does not
            # keep several GiB of host memory on a rank until then.
            gc.collect()

    def _next_profile_session_key(self) -> str:
        """Marker key for the start/stop cycle that is beginning.

        Every worker sees the same sequence of profile RPCs, so the index
        keeps back-to-back runs into the same directory from reusing an
        earlier run's marker.
        """
        key = f"{profiler_trace.profile_session_id()}_{self.profile_session_index}"
        self.profile_session_index += 1
        return key

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        from vllm_torchtpu import patch_registry

        patch_registry.apply(
            "model_load",
            model_config=self.model_config,
            vllm_config=self.vllm_config,
        )
        if hbm_account.enabled():
            hbm_account.snapshot(self, "load_pre", reset_peak=True)
        self.model_runner.load_model()
        # The host buffers the weights were staged in are freed, but the
        # allocator keeps their pages. Return them before initialize_from_config,
        # where a KV connector may allocate its host store.
        _release_free_host_heap()
        # Switch to the serving thread count right after weight loading so
        # profile_run(), initialize_kv_cache(), and capture_model() all trace
        # under the runtime GLOBAL_STATE guard.
        set_torch_threads_for_runtime()
        if hbm_account.enabled():
            hbm_account.snapshot(
                self, "load_post", tensors=True, programs=True, reset_peak=True
            )
        if mk_envs.TPU_EVICT_PROGRAMS_AFTER_LOAD:
            hbm_account.clear_program_cache()
            if hbm_account.enabled():
                hbm_account.snapshot(
                    self, "load_evicted", programs=True, reset_peak=True
                )

    def compile_or_warm_up_model(self) -> CompilationTimes:
        start = time.perf_counter()
        self.model_runner.capture_model()
        if has_kv_transfer_group():
            # Only the TPU connectors have post-warm-up work (the GLM DCP
            # fold's lane programs); other connector classes have no hook.
            after_warm_up = getattr(get_kv_transfer_group(), "after_warm_up", None)
            if after_warm_up is not None:
                after_warm_up()
        compilation_time = time.perf_counter() - start
        if hbm_account.enabled():
            # Before freeze_gc_heap, which hides objects from gc.get_objects.
            hbm_account.snapshot(
                self, "ready", tensors=True, scan=True, programs=True, reset_peak=True
            )
        self.compilation_config.compilation_time = compilation_time
        # torch records every compile artifact for save_cache_artifacts(), which
        # vLLM never calls; drop the record so its memory can be freed.
        CacheArtifactManager.clear()
        # Before freeze_gc_heap(), whose collection then frees the graphs.
        _drop_traced_module_refs()
        # The warmed worker holds a large static heap (model, compiled
        # executables, KV bookkeeping); freezing it keeps a gen-2 collection
        # from scanning those objects mid-step.
        freeze_gc_heap()
        maybe_attach_gc_debug_callback()
        _release_free_host_heap()
        return CompilationTimes(language_model=compilation_time, encoder=0.0)

    def reload_kernels(self, modules: list[str] | None = None) -> dict:
        """Kernel-iteration hot-reload: re-import the reloadable kernel
        sources and swap the live callables behind the registered custom ops.

        Invoked on every worker via collective_rpc from the /reload_kernel
        dev endpoint. Requires TPU_KERNEL_ITER_MODE=1: the ops execute
        eagerly outside the cached compiled pieces, so swapping them cannot
        leave stale compiled graphs. No eager rewarm is performed — the
        serving path builds the device program around the swapped kernel
        with its own identity, so a pre-warm compiles a program serving
        would not reuse; the first request after the swap pays the single
        kernel compile instead.
        """
        if not envs.TPU_KERNEL_ITER_MODE:
            raise RuntimeError("reload_kernels requires TPU_KERNEL_ITER_MODE=1")
        from vllm_torchtpu.compilation import kernel_reload

        start = time.perf_counter()
        stats = kernel_reload.reload_kernels(modules)
        stats["rank"] = self.rank
        stats["total_s"] = round(time.perf_counter() - start, 3)
        logger.info("Kernel hot-reload done: %s", stats)
        return stats

    def get_model(self):
        return self.model_runner.get_model()

    def get_supported_tasks(self):
        return self.model_runner.get_supported_tasks()

    def get_kv_cache_spec(self):
        return self.model_runner.get_kv_cache_spec()

    def reset_encoder_cache(self) -> None:
        self.model_runner.reset_encoder_cache()

    def add_lora(self, lora_request: LoRARequest) -> bool:
        return self.model_runner.add_lora(lora_request)

    def remove_lora(self, lora_id: int) -> bool:
        return self.model_runner.remove_lora(lora_id)

    def pin_lora(self, lora_id: int) -> bool:
        return self.model_runner.pin_lora(lora_id)

    def list_loras(self) -> set[int]:
        return self.model_runner.list_loras()

    def get_num_gpu_blocks_override(self) -> int | None:
        return self.vllm_config.cache_config.num_gpu_blocks_override

    def get_kv_prewarm_shapes(self) -> list[int]:
        return self.model_runner.get_kv_prewarm_shapes()

    def prewarm_kv_offload_shape(self, p: int) -> None:
        self.model_runner.prewarm_kv_offload_shape(p)

    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        # Configure helper cache after profile_run so unpinned-KV startup
        # keeps profile_run's helper sweep on the plain backend; pinned-KV runs
        # skip profile_run and cache all helper compiles in capture_model.
        helper_cache.configure_if_enabled(self.vllm_config)
        self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks
        ensure_kv_transfer_initialized(self.vllm_config, kv_cache_config)
        if hbm_account.enabled():
            hbm_account.snapshot(self, "kv_pre", reset_peak=True)
        self.model_runner.initialize_kv_cache(kv_cache_config)
        if hbm_account.enabled():
            hbm_account.snapshot(
                self, "kv_post", tensors=True, programs=True, reset_peak=True
            )

    def sync_weights(
        self,
        updated_weights,
        mappings: dict[str, tuple[str, tuple[str]]],
        transpose_keys: dict[str, tuple[int]],
        reshard_fn=None,
    ) -> None:
        return self.model_runner._sync_weights(
            updated_weights=updated_weights,
            mappings=mappings,
            transpose_keys=transpose_keys,
            reshard_fn=reshard_fn,
        )

    def get_kv_connector_handshake_metadata(self) -> dict | None:
        if not has_kv_transfer_group():
            return None
        connector = get_kv_transfer_group()
        metadata = connector.get_handshake_metadata()
        if metadata is None:
            return None
        return {_get_kv_connector_handshake_metadata_key(metadata): metadata}

    def shutdown(self) -> None:
        # None until init_device builds it.
        if self.model_runner is not None:
            self.model_runner.close_routed_experts()
        super().shutdown()
