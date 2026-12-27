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

import vllm_torchtpu.distributed.utils as dist_utils
from vllm_torchtpu import envs, profiler_trace, utils
from vllm_torchtpu.compilation import helper_cache
from vllm_torchtpu.distributed.pcp_rank_order import pcp_topology_order
from vllm_torchtpu.layers.adapter.attention import TPU_STR_DTYPE_TO_TORCH_DTYPE
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.tpu_pooling import compute_pooling_kv_cache_cap_bytes
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.worker import cpu_pinning
from vllm_torchtpu.worker.runai_repull import ensure_runai_aux_files
from vllm_torchtpu.worker.tpu_rank_binding import get_tpu_worker_binding

logger = init_logger(__name__)


def _world_cpu_group() -> Any:
    """Return the world CPU process group when multi-rank groups are ready."""
    dist = torch.distributed
    if (
        dist.is_available()
        and dist.is_initialized()
        and model_parallel_is_initialized()
    ):
        world = get_world_group()
        if world.world_size > 1:
            return world.cpu_group
    return None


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


def _release_free_host_heap() -> None:
    """Return free allocator pages from model loading and compilation to the OS."""
    process = ctypes.CDLL(None)
    if hasattr(process, "MallocExtension_ReleaseFreeMemory"):
        process.MallocExtension_ReleaseFreeMemory()
        logger.info("Released free host heap via tcmalloc.")
    elif hasattr(process, "malloc_trim"):
        process.malloc_trim(0)
        logger.info("Released free host heap via glibc malloc_trim.")


def _release_jax_caches() -> None:
    """Drop JAX's trace and lowering caches after warm-up (TPU_RELEASE_JAX_CACHES).

    Every bucket is compiled by now and the Pallas kernels live inside those
    programs, so the cached jaxprs are only needed if a kernel is traced again,
    which then re-traces it once.
    """
    import jax

    jax.clear_caches()
    logger.info_once(
        "TPU_RELEASE_JAX_CACHES=1: dropped JAX trace/lowering caches after warm-up."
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
        from vllm_torchtpu import patch_registry

        patch_registry.apply("worker_init")
        # No-op unless additional_config["host_trace"] selects this rank.
        from vllm_torchtpu.tracing.host_trace_hooks import install_worker

        install_worker(vllm_config, rank)
        # This process creates the worker's reply ring to the engine.
        from vllm_torchtpu.distributed.pp_push import widen_message_rings

        widen_message_rings(vllm_config)

        super().__init__(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=is_driver_worker,
        )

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

    def set_kv_cache_layout(self, kv_cache_layout: str) -> None:
        # TPU resolves before model load because layout determines its page
        # geometry. Check the actual loaded backends when engine core publishes
        # that choice; its pre-resolved-config path does not validate them.
        supported = self.get_supported_kv_cache_layouts()
        if kv_cache_layout not in supported:
            raise ValueError(
                f"TPU KV cache layout {kv_cache_layout} is incompatible with "
                f"the loaded attention backends; supported layouts: {supported}"
            )
        super().set_kv_cache_layout(kv_cache_layout)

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
        self.model_runner: TPUModelRunner = TPUModelRunner(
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
            "node_id=%s | "
            "is_driver_worker=%s | ",
            self.rank,
            is_first_rank,
            is_last_rank,
            dist_utils.get_node_id(),
            self.is_driver_worker,
        )
        # f"hbm={utils.hbm_usage_gb(self.devices)}GiB")
        vllm_utils.report_usage_stats(self.vllm_config)

    def _kv_cache_size_pinned(self) -> bool:
        """Whether every rank's KV block count is already fixed by
        `num_gpu_blocks_override` (set by the user or hybrid sizing in
        `get_kv_cache_spec`), agreed (MIN) across the world group."""
        pinned = int(self.cache_config.num_gpu_blocks_override is not None)
        if (cpu_group := _world_cpu_group()) is not None:
            pinned = utils.min_over_group(pinned, cpu_group)
        return bool(pinned)

    def determine_available_memory(self) -> int:
        # To determine a reasonable kv_cache_memory_bytes for a specific vllm
        # setup, users can run vllm without this flag, and collect the
        # total_hbm_avail_gb value logged later in this function -- only from
        # a run whose log says profile_run=ran. With profile_run=skipped (the
        # KV size was pinned first, by --num-gpu-blocks-override) that value
        # was measured before any activation memory was allocated, so it
        # over-sizes the KV cache: pin --num-gpu-blocks-override from the
        # "TPU KV cache size" line instead.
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
            # Per-rank bytes: kv_rank_partitions scales them to the engine's.
            return self._kv_rank_budget(kv_cache_memory_bytes)

        profile_skipped = self._kv_cache_size_pinned()
        if profile_skipped:
            logger.info(
                "Skipping the profile run: the KV cache size is pinned "
                "(num_gpu_blocks_override=%d) before memory profiling.",
                self.cache_config.num_gpu_blocks_override,
            )
        else:
            # VLLM directive of the percentage of HBM memory the model executor can use
            self.model_runner.profile_run(self.model_runner.max_num_tokens)

        gpu_memory_utilization = self.cache_config.gpu_memory_utilization
        budget = utils.compute_hbm_budget(self.devices, gpu_memory_utilization)

        # Some KV connectors allocate HBM AFTER profile_run completes — e.g.,
        # an offload spec with a host<->device transfer staging buffer, or a
        # P/D disagg connector with NCCL receive buffers. An adapter swap
        # holds HBM only while it runs, and the pipeline ring hand-off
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
        total_hbm_avail_gb = round(available / utils.GBYTES, 2)
        logger.info(
            "Memory statistics | "
            "total_hbm_limit_gb=%rGiB | "
            "total_hbm_limit_cap_gb=%rGiB | "
            "total_hbm_used_gb=%rGiB | "
            "kv_connector_hbm_reserve_gb=%rGiB | "
            "lora_slot_write_hbm_gb=%rGiB | "
            "pp_handoff_hbm_reserve_gb=%rGiB | "
            "total_hbm_avail_gb=%rGiB | "
            "profile_run=%s",
            total_hbm_limit_gb,
            total_hbm_limit_cap_gb,
            total_hbm_used_gb,
            kv_connector_hbm_reserve_gb,
            lora_slot_write_hbm_gb,
            pp_handoff_hbm_reserve_gb,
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
            raise ValueError(
                f"{total_hbm_used_gb=}GiB plus the HBM reserved after the "
                f"memory profile ({kv_connector_hbm_reserve_gb=}GiB, "
                f"{lora_slot_write_hbm_gb=}GiB, "
                f"{pp_handoff_hbm_reserve_gb=}GiB) exceeds "
                f"{total_hbm_limit_cap_gb=}GiB by "
                f"{-total_hbm_avail_gb}GiB. Please consider {fix}."
            )

        available = self._draft_window_available(available)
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
        return self._kv_rank_budget(available)

    def _kv_rank_budget(self, available: int) -> int:
        """The engine's KV budget for ``available`` bytes of this rank.

        Request-owned KV (kv_rank_partitions): each rank holds 1/P of the
        engine's blocks, so the engine budgets P times this rank's memory
        (`initialize_from_config` allocates the rank's share). The draft
        model's layers keep the engine's whole block range on every rank
        (TP-sharded heads, not request-owned; see `_kv_rank_full_layers`), so
        the budget covers them P times."""
        parts = _kv_rank_partitions(self.vllm_config)
        if parts <= 1:
            return available
        main, draft = _page_bytes_split(
            self.model_runner.get_kv_cache_spec(), self._kv_rank_full_layers()
        )
        scale = parts * (main + draft) / max(1, main + parts * draft)
        logger.info(
            "kv_rank_partitions=%d: engine KV budget x%.3f (draft %d of %d "
            "bytes per block)",
            parts,
            scale,
            draft,
            main + draft,
        )
        return int(available * scale)

    def _draft_window_available(self, available: int) -> int:
        """pp_draft_kv_window on the draft stage: the budget that makes
        vLLM's per-block count cover the main layers only, after the draft
        layers' side caches (`draft_window.scaled_available`)."""
        from vllm_torchtpu.core import draft_window

        found = draft_window.runner_geometry(self.model_runner)
        if found is None:
            return available
        geom, names = found
        specs = self.model_runner.get_kv_cache_spec()
        names &= set(specs)
        if not names:
            return available
        scaled = draft_window.scaled_available(available, specs, names, geom)
        logger.info(
            "pp_draft_kv_window: KV budget %.2f GiB reported as %.2f GiB "
            "(%d draft layers in %d-page side caches, not per block)",
            available / utils.GBYTES,
            scaled / utils.GBYTES,
            len(names),
            geom.num_pages,
        )
        return scaled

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
        return self.model_runner.execute_model(scheduler_output)

    def sample_tokens(self, grammar_output):
        return self.model_runner.sample_tokens(grammar_output)

    def pp_push(self):
        return self.model_runner.pp_push()

    def pp_settle(self):
        return self.model_runner.pp_settle()

    def pp_drains_before_handoff(self) -> bool:
        """Whether this worker's stage drains the slice before each hand-off
        launch."""
        wave = self.model_runner._pp_wave
        return bool(getattr(wave, "drain_before_handoff", False))

    def profile_pipeline_chunks(self) -> dict:
        return self.model_runner.profile_pipeline_chunks()

    def take_draft_token_ids(self):
        return self.model_runner.take_draft_token_ids()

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

        patch_registry.apply("model_load", model_config=self.model_config)
        self.model_runner.load_model()
        # The host buffers the weights were staged in are freed, but the
        # allocator keeps their pages. Return them before initialize_from_config,
        # where a KV connector may allocate its host store.
        _release_free_host_heap()
        if envs.TPU_HOST_HEAP_REPORT:
            from vllm_torchtpu.worker import host_heap_report

            logger.info(
                "TPU_HOST_HEAP_REPORT=%d: host heap diagnostics on",
                envs.TPU_HOST_HEAP_REPORT,
            )
            host_heap_report.report("loaded", self.rank)
            if envs.TPU_HOST_HEAP_REPORT >= 4:
                host_heap_report.install_exec_tracker(self.rank)
                host_heap_report.phase_end("loaded", self.rank)
                host_heap_report.set_phase("profile_run")

    def compile_or_warm_up_model(self) -> CompilationTimes:
        start = time.perf_counter()
        if envs.TPU_HOST_HEAP_REPORT >= 4:
            from vllm_torchtpu.worker import host_heap_report

            host_heap_report.phase_end("profile_run", self.rank)
            host_heap_report.set_phase("capture")
        if getattr(self, "speculative_config", None) is not None:
            # Record the warm-up traces under the serving thread count. Other
            # models keep upstream's warm-up at the startup count.
            set_torch_threads_for_runtime()
        self.model_runner.capture_model()
        compilation_time = time.perf_counter() - start
        self.compilation_config.compilation_time = compilation_time
        set_torch_threads_for_runtime()
        heap_report = envs.TPU_HOST_HEAP_REPORT
        if heap_report:
            from vllm_torchtpu.worker import host_heap_report

            host_heap_report.report("captured", self.rank)
        # torch records every compile artifact for save_cache_artifacts(), which
        # vLLM never calls; drop the record so its memory can be freed.
        CacheArtifactManager.clear()
        if heap_report:
            host_heap_report.report("artifacts-cleared", self.rank)
            # Diagnostics must never stop the engine from starting.
            try:
                if heap_report >= 2 and self.rank in (0, 1):
                    host_heap_report.census("warm", self.rank)
                if heap_report >= 3:
                    host_heap_report.experiments(self.rank, _release_free_host_heap)
            except Exception as e:  # noqa: BLE001
                logger.warning("TPU_HOST_HEAP_REPORT diagnostics failed: %r", e)
        if envs.TPU_HOST_ENVS_FREEZE:
            envs.freeze_envs()
        if envs.TPU_RELEASE_JAX_CACHES:
            _release_jax_caches()
        # Before freeze_gc_heap(), whose collection then frees the graphs.
        _drop_traced_module_refs()
        # The warmed worker holds a large static heap (model, compiled
        # executables, KV bookkeeping); freezing it keeps a gen-2 collection
        # from scanning those objects mid-step.
        freeze_gc_heap()
        maybe_attach_gc_debug_callback()
        _release_free_host_heap()
        if getattr(self.parallel_config, "numa_bind", False):
            # --numa-bind already placed the worker; keep that.
            logger.info("VLLM_TPU_CPU_PIN skipped: --numa-bind is set")
        else:
            cpu_pinning.apply(envs.VLLM_TPU_CPU_PIN, self.rank)
        if heap_report:
            host_heap_report.report("released", self.rank)
            if heap_report >= 4:
                host_heap_report.phase_end("released", self.rank)
                host_heap_report.usage_report("warm", self.rank)
                host_heap_report.mark_warm()
                host_heap_report.start_usage_timer(
                    self.rank, float(envs.TPU_HOST_HEAP_USAGE_AFTER_S), 600.0
                )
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
        parts = _kv_rank_partitions(self.vllm_config)
        if parts > 1:
            full = kv_cache_config.num_blocks // parts * parts
            self.model_runner.kv_rank_full_blocks = dict.fromkeys(
                self._kv_rank_full_layers(), full
            )
        self.model_runner.initialize_kv_cache(_rank_share(kv_cache_config, parts))

    def _kv_rank_full_layers(self) -> set[str]:
        """Layers outside the request-owned KV (kv_rank_partitions): the
        draft model's attention, which runs tensor parallel over every
        request, so each rank holds all block ids of its head shard (whole
        tokens, or its share of each block's tokens with the default
        `dflash.draft_kv_tp_split`)."""
        drafter = getattr(self.model_runner, "drafter", None)
        return set(getattr(drafter, "_draft_attn_layer_names", None) or ())

    def get_node_kv_ip_port(self) -> tuple[int, str, int]:
        node_id = dist_utils.get_node_id()
        ip = dist_utils.get_host_ip()
        tp_size = self.parallel_config.tensor_parallel_size
        n_cfg = dist_utils.get_transfer_channel_number()
        n_channels = tp_size if n_cfg <= 0 else min(n_cfg, tp_size)
        n_channels = max(1, n_channels)
        base_port = int(dist_utils.get_kv_transfer_port()) + node_id * n_channels
        return (node_id, ip, base_port)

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


def _kv_rank_partitions(vllm_config) -> int:
    """``additional_config["kv_rank_partitions"]`` (request-owned KV, e.g.
    MiniMax-M3 decode_dp_attention): block ``b`` lives on rank ``b //
    (num_blocks / P)``. 0 / 1 = off."""
    extra = getattr(vllm_config, "additional_config", None) or {}
    return int(extra.get("kv_rank_partitions", 0) or 0) if isinstance(extra, dict) else 0


def _page_bytes_split(specs: dict, full_layers: set[str]) -> tuple[int, int]:
    """Per-block page bytes of the request-owned layers and of
    `full_layers` (an upper bound on the engine's bytes per block)."""
    main = draft = 0
    for name, spec in specs.items():
        nbytes = int(getattr(spec, "page_size_bytes", 0) or 0)
        if name in full_layers:
            draft += nbytes
        else:
            main += nbytes
    return main, draft


def _rank_share(kv_cache_config: KVCacheConfig, parts: int) -> KVCacheConfig:
    """This rank's share of a request-owned KV config: 1/P of the blocks and
    of every tensor (the engine's block ids span all P ranks)."""
    if parts <= 1:
        return kv_cache_config
    import copy

    share = copy.deepcopy(kv_cache_config)
    total = kv_cache_config.num_blocks
    # Ids at or past P * (total // P) stay unused (the partitioned pool never
    # hands them out).
    share.num_blocks = total // parts
    for t in share.kv_cache_tensors:
        t.size = t.size // total * share.num_blocks
    return share
