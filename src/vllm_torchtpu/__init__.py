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
# The environment variables override should be imported before any other
# modules to ensure that the environment variables are set before any
# other modules are imported.
import vllm_torchtpu.env_override  # noqa: F401
from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def _patch_vllm_compact_mamba_streaming_input() -> None:
    """Reject input sessions whose retained state can exceed the compact pool."""
    import inspect
    from functools import wraps

    from vllm.v1.engine.input_processor import InputProcessor

    from vllm_torchtpu.platforms.tpu_block_size_utils import unified_kv_layout_enabled

    original = InputProcessor.process_inputs
    marker = "_tpu_compact_mamba_input_patch"
    if original.__dict__.get(marker, False):
        return
    signature = inspect.signature(original)

    @wraps(original)
    def process_inputs(self, *args, **kwargs):
        config = self.vllm_config
        transfer = config.kv_transfer_config
        uses_slots = transfer is None or transfer.kv_connector == "DecodeBenchConnector"
        if (
            uses_slots
            and config.model_config.is_hybrid
            and not unified_kv_layout_enabled(config)
            and signature.bind(self, *args, **kwargs).arguments.get("resumable", False)
        ):
            raise ValueError(
                "resumable input is unsupported with the compact Mamba state pool: "
                "waiting sessions retain state beyond the running-request limit. "
                "Use the unified KV pool on a supported architecture, or submit "
                "complete inputs. Streaming output remains supported."
            )
        return original(self, *args, **kwargs)

    process_inputs.__dict__[marker] = True
    InputProcessor.process_inputs = process_inputs


def _patch_vllm_hybrid_kv_load_failure_recovery() -> None:
    """Backport hybrid KV cache load failure recovery from vLLM #50388.

    In vLLM <= 0.29.0 (prior to vLLM #50388),
    ``Scheduler._update_requests_with_invalid_blocks`` unpacks
    ``(req_block_ids,) = self.kv_cache_manager.get_block_ids(req_id)``, which
    raises ``ValueError: too many values to unpack (expected 1)`` whenever a
    hybrid model (multiple KV cache groups) encounters a failed KV load.
    """
    from functools import wraps

    from vllm.v1.core.sched.scheduler import Scheduler

    if Scheduler.__dict__.get("_tpu_hybrid_kv_load_failure_patch", False):
        return

    original_update = getattr(Scheduler, "_update_requests_with_invalid_blocks", None)
    if original_update is None:
        return

    @wraps(original_update)
    def _hybrid_update_requests_with_invalid_blocks(
        self,
        requests,
        invalid_block_ids: set[int],
        num_scheduled_tokens: dict[str, int],
        evict_blocks: bool = True,
    ) -> tuple[set[str], int, set[int]]:
        if len(self.kv_cache_config.kv_cache_groups) <= 1:
            return original_update(
                self,
                requests,
                invalid_block_ids,
                num_scheduled_tokens,
                evict_blocks=evict_blocks,
            )

        affected_req_ids: set[str] = set()
        total_affected_tokens = 0
        blocks_to_evict: set[int] = set()
        marked_invalid_block_ids: set[int] = set()
        null_block_id = self.kv_cache_manager.block_pool.null_block.block_id
        for request in requests:
            req_id = request.request_id
            req_block_ids_per_group = self.kv_cache_manager.get_block_ids(req_id)
            req_num_computed_tokens = (
                request.num_computed_tokens - num_scheduled_tokens.get(req_id, 0)
            )
            request_invalid_block_ids = {
                block_id
                for req_block_ids in req_block_ids_per_group
                for block_id in req_block_ids
                if block_id != null_block_id and block_id in invalid_block_ids
            }
            if request_invalid_block_ids:
                marked_invalid_block_ids |= request_invalid_block_ids
                total_affected_tokens += req_num_computed_tokens
                request.num_computed_tokens = 0
                if evict_blocks:
                    for req_block_ids in req_block_ids_per_group:
                        blocks_to_evict.update(
                            block_id
                            for block_id in req_block_ids
                            if block_id != null_block_id
                        )
                affected_req_ids.add(req_id)
        return affected_req_ids, total_affected_tokens, blocks_to_evict

    Scheduler._update_requests_with_invalid_blocks = (
        _hybrid_update_requests_with_invalid_blocks
    )
    Scheduler._tpu_hybrid_kv_load_failure_patch = True
    logger.info(
        "Applied TPU patch: hybrid KV cache load failure recovery (vLLM #50388)."
    )


def _patch_vllm_mamba_split_scheduler_block_size() -> None:
    """Align Mamba prefill splits to the scheduler block size.

    vLLM 0.27.0 uses the rank-local physical ``CacheConfig.block_size`` in
    ``Scheduler._mamba_block_aligned_split``.  Under hybrid PCP, prefix hashes
    and reusable Mamba states instead advance at ``Scheduler.block_size``, the
    logical block spanning all PCP ranks.  Calling the upstream method with a
    scheduler-local cache-config view backports the corresponding one-line fix
    without mutating the shared ``VllmConfig.cache_config`` or copying the
    scheduling algorithm into this plugin.
    """
    import copy
    from functools import wraps

    from vllm.v1.core.sched.scheduler import Scheduler

    original_split = Scheduler._mamba_block_aligned_split
    if getattr(original_split, "_tpu_scheduler_block_size_patch", False):
        return

    @wraps(original_split)
    def split_with_scheduler_block_size(self, *args, **kwargs):
        physical_cache_config = self.cache_config
        if physical_cache_config.block_size == self.block_size:
            return original_split(self, *args, **kwargs)

        scheduler_cache_config = copy.copy(physical_cache_config)
        scheduler_cache_config.block_size = self.block_size
        # schedule() calls this method synchronously on the EngineCore thread,
        # and the upstream implementation contains no callback or await point.
        self.cache_config = scheduler_cache_config
        try:
            return original_split(self, *args, **kwargs)
        finally:
            self.cache_config = physical_cache_config

    split_with_scheduler_block_size._tpu_scheduler_block_size_patch = True
    Scheduler._mamba_block_aligned_split = split_with_scheduler_block_size
    logger.info("Applied TPU patch: align Mamba prefill splits to scheduler blocks.")


def _patch_vllm_aot_compile_cache_key() -> None:
    """Include the TPU compiler hash, and the trace ordinal, in vLLM's outer
    AOT cache key."""
    from vllm.compilation import caching

    original = caching.aot_compile_hash_factors
    if getattr(original, "_tpu_compiler_hash_patch", False):
        return

    def tpu_aot_compile_hash_factors(vllm_config):
        from vllm_torchtpu.compilation import shape_variants
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        return [
            *original(vllm_config),
            compute_tpu_compilation_hash(vllm_config),
            *filter(None, [shape_variants.aot_cache_tag()]),
        ]

    tpu_aot_compile_hash_factors._tpu_compiler_hash_patch = True
    caching.aot_compile_hash_factors = tpu_aot_compile_hash_factors
    logger.info("Applied TPU patch: include compiler hash in AOT cache key.")


def _patch_vllm_config_hash_ignore_diagnostics() -> None:
    """Keep diagnostics-only ``additional_config`` keys out of cache keys.

    ``VllmConfig.compile_factors()`` folds a dict ``additional_config`` in
    whole, and the hash of those factors feeds both the AOT compile cache key
    (``caching.aot_compile_hash_factors``) and the piecewise cache dir
    (``backends.py``). The phased profiler is configured through
    ``additional_config``, so a per-run trace directory would force a full
    recompile on every server start. Upstream takes the same care in
    ``ProfilerConfig.compile_factors()`` ("This config does not affect the
    compiled graph"); this is the equivalent carve-out for the plugin-owned
    keys, mirroring ``_TPU_COMPILE_ENV_IGNORED`` for env vars.
    """
    from vllm.config import VllmConfig

    from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS

    if getattr(VllmConfig, "_tpu_additional_config_hash_patch", False):
        return

    original = VllmConfig.compile_factors

    def compile_factors(self, *args, **kwargs):
        factors = original(self, *args, **kwargs)
        if not isinstance(self.additional_config, dict):
            return factors
        filtered = {
            key: value
            for key, value in self.additional_config.items()
            if key not in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
        }
        # Replace the entry rather than editing the dict, which is the live
        # config's additional_config. Upstream leaves an empty one out.
        if filtered:
            factors["additional"] = filtered
        else:
            factors.pop("additional", None)
        return factors

    VllmConfig._tpu_upstream_compile_factors = original
    VllmConfig.compile_factors = compile_factors
    VllmConfig._tpu_additional_config_hash_patch = True
    logger.info(
        "Applied TPU patch: exclude diagnostics-only additional_config keys "
        "%s from the compile cache key.",
        sorted(HASH_IGNORED_ADDITIONAL_CONFIG_KEYS),
    )


def _patch_moe_explicit_pcp_collectives() -> None:
    """Keep PCP dispatch/combine explicit unless MoE chunk pipelining owns it.

    vLLM treats PCP+EP as an all-to-all-kernel configuration and therefore
    skips the explicit PCP all-gather/reduce-scatter in ``MoERunner``.  The
    TorchTPU monolithic MoE kernels only compute local expert contributions;
    they only implement internal PCP dispatch/combine when MoE collective
    chunking is enabled.  Otherwise keep dispatch/combine explicit.

    Chunk pipelining is a process-wide configuration, so it can select the
    contract through ``FusedMoEParallelConfig.use_all2all_kernels``.  The fused
    EP kernel is armed per layer instead; ``VllmMoERunner`` handles that case.
    """
    from vllm.model_executor.layers.fused_moe import FusedMoEParallelConfig

    if not getattr(
        FusedMoEParallelConfig, "_tpu_explicit_pcp_collectives_patch", False
    ):
        upstream_property = FusedMoEParallelConfig.use_all2all_kernels
        upstream_getter = upstream_property.fget
        assert upstream_getter is not None

        def use_all2all_kernels(self):
            if (
                self.use_ep
                and self.pcp_size > 1
                and self.dp_size == 1
                and not self.is_sequence_parallel
                and envs.TPU_MOE_COLLECTION_CHUNK_SIZE <= 0
            ):
                return False
            return upstream_getter(self)

        FusedMoEParallelConfig.use_all2all_kernels = property(
            use_all2all_kernels, doc=upstream_property.__doc__
        )
        FusedMoEParallelConfig._tpu_explicit_pcp_collectives_patch = True

    logger.info(
        "Applied TPU patch: use explicit PCP collectives unless MoE "
        "chunk pipelining owns them."
    )


def _patch_expert_map_host_lookup() -> None:
    """Build the expert map on the host and serve host readers from a copy.

    ``ExpertMapManager`` builds its maps under the model-init device context,
    so every op of ``determine_expert_map`` is a device op, and host readers
    then read the map back:

    - ``map_global_to_local`` reads it with ``.item()`` once per (expert,
      shard) tensor during MoE weight loading (~200k per worker on
      Qwen3.5-397B).
    - ``get_compressed_map_string`` calls ``.item()`` on every element for
      the per-layer EP log line; the ``info_once`` argument is evaluated for
      every MoE layer, and each element index compiled its own slice module
      (128 compiles, ~5.4 min serialized, at EP8).

    On TPU every read is a blocking sync that flushes the deferred graph.
    Build the maps on CPU, keep the host copy, move the tensors to the
    device once, and index the host copy in Python. The cache follows
    reassignment and in-place rebalance via the tensor's version counter.
    """
    import torch
    from vllm.model_executor.layers.fused_moe import expert_map_manager as _em

    cls = _em.ExpertMapManager
    if getattr(cls, "_tpu_host_expert_map_patch", False):
        return

    def _calculate_expert_maps(self) -> None:
        device = torch.get_default_device()
        with torch.device("cpu"):
            local_num_experts, expert_map, expert_mask = _em.determine_expert_map(
                ep_size=self.ep_size,
                ep_rank=self.ep_rank,
                global_num_experts=self.global_num_experts,
                expert_placement_strategy=self._placement_strategy,
                num_fused_shared_experts=self.num_fused_shared_experts,
                return_expert_mask=self.rocm_aiter_enabled,
            )
        self._local_num_experts = local_num_experts + self.num_fused_shared_experts
        self._expert_map = None if expert_map is None else expert_map.to(device)
        self._expert_mask = None if expert_mask is None else expert_mask.to(device)
        # The device map as built; a fresh tensor starts at version 0.
        self._tpu_expert_map_source = self._expert_map
        self._tpu_expert_map_version = (
            None if self._expert_map is None else self._expert_map._version
        )
        self._tpu_expert_map_host = None if expert_map is None else expert_map.tolist()

    def _host_expert_map(self) -> list[int]:
        expert_map = self._expert_map
        if (
            self._tpu_expert_map_source is not expert_map
            or self._tpu_expert_map_version != expert_map._version
        ):
            self._tpu_expert_map_source = expert_map
            self._tpu_expert_map_version = expert_map._version
            self._tpu_expert_map_host = expert_map.tolist()
        return self._tpu_expert_map_host

    def map_global_to_local(self, global_id: int) -> int:
        if self._expert_map is None:
            return global_id
        return _host_expert_map(self)[global_id]

    def get_compressed_map_string(self) -> str:
        if self._expert_map is None:
            return f"[0..{self.global_num_experts - 1}]"
        return ", ".join(
            f"{local_index}->{global_index}"
            for global_index, local_index in enumerate(_host_expert_map(self))
            if local_index != -1
        )

    cls._calculate_expert_maps = _calculate_expert_maps
    cls.map_global_to_local = map_global_to_local
    cls.get_compressed_map_string = get_compressed_map_string
    cls._tpu_expert_map_source = None
    cls._tpu_expert_map_version = None
    cls._tpu_expert_map_host = None
    cls._tpu_host_expert_map_patch = True
    logger.info("Applied TPU patch: host-built expert map with host-side reads.")


def _patch_vllm_disable_compile_ranges() -> None:
    """Force TPU to compile only fixed bucketed sizes, never dynamic ranges.

    ``VllmConfig._set_compile_ranges()`` always appends
    ``scheduler_config.max_num_batched_tokens`` to ``compile_ranges_endpoints``,
    so ``PiecewiseBackend`` builds a dynamic ``Range(1, max)`` and compiles it
    with backed ``SymInt`` shapes. The torch_tpu backend rejects SymInts ("does
    not support dynamic shape" / "No shape env"). The TPU runner pads every shape
    to an exact ``compile_size``, so dynamic ranges are never needed.

    Patch the consumption point: ``CompilationConfig.get_compile_ranges() -> []``.
    Clearing the field (e.g. in the worker) does not stick --
    ``_set_compile_ranges`` rewrites it on every config reconstruction
    (Qwen3-VL ``with_hf_config`` -> ``replace``), and the compile-time
    compilation_config is not the instance a platform/worker hook can reach --
    so a class-level override is the robust fix.
    """
    from vllm.config.compilation import CompilationConfig

    def get_compile_ranges(self):
        return []

    CompilationConfig.get_compile_ranges = get_compile_ranges
    logger.info(
        "Applied TPU patch: disable dynamic compile_ranges (static compile_sizes only)."
    )


def _patch_vllm_compile_all_ranges() -> None:
    """Patch vllm compile all ranges so the ranks of a host split the ranges.

    With TPU_PRECOMPILE_PEER_REPLAY=1, each range is compiled by one rank of
    the host, its owner; every other rank replays the artifact the owner saves
    to vLLM's compile cache instead of tracing and compiling the range again
    (see TpuCompilerAdaptor.compile). Startup then takes about as long as the
    slowest single range instead of the sum over ranges. Peer replay needs
    vLLM's compile cache: VLLM_DISABLE_COMPILE_CACHE=1 with the flag on fails
    at startup (TpuPlatform.check_and_update_config), and a cache disabled any
    other way makes the flag fall back here with a warning.

    Off, the default, each rank compiles every range itself, starting on a
    different one, and the ranks share only through the Tier-2 cache.
    """
    import os
    from collections import deque

    from vllm.compilation.piecewise_backend import (
        PiecewiseBackend,
        get_fake_args_from_graph,
    )

    from vllm_torchtpu.compilation import shape_variants

    def host_slot() -> tuple[int, int] | None:
        """(ranks splitting the ranges on this host, this rank's slot among
        them), or None to opt out: compile every range here, waiting on no one.

        With DP > 1 (or several nodes) vLLM's world group spans every DP rank
        (world_size_across_dp), so world_size // nodes counts all the ranks of
        the host, whatever the TP size; dense DP replicas and elastic EP keep a
        world group per engine and so split only within it. The slot is the
        host-local rank, LOCAL_RANK less the TPU_LOCAL_RANK_OFFSET the worker
        binding adds to it. Owners are dealt to slots 0..count-1 and a rank
        waits for every owner, so a slot outside that range opts out rather
        than leave a range owned by a slot no process holds.
        """
        try:
            from vllm.distributed.parallel_state import (
                get_node_count,
                get_world_group,
            )

            world_size = get_world_group().world_size
            nodes = get_node_count()
            slot = int(os.environ["LOCAL_RANK"]) - envs.TPU_LOCAL_RANK_OFFSET
        except Exception:
            return None
        if nodes <= 0 or world_size % nodes:
            return None
        count = world_size // nodes
        if count <= 1 or not 0 <= slot < count:
            return None
        return count, slot

    def compile_entry(self, range_entry) -> None:
        self._log_compile_start(range_entry.compile_range)

        if range_entry.compile_range.is_single_size():
            args_list = shape_variants.create_concrete_args(
                self.graph, range_entry.compile_range.start
            )
        else:
            args_list = get_fake_args_from_graph(self.graph)

        range_entry.runnable = self.vllm_backend.compiler_manager.compile(
            self.graph,
            args_list,
            self.vllm_backend.inductor_config,
            self.compilation_config,
            compile_range=range_entry.compile_range,
            graph_index=self.piecewise_compile_index,
            num_graphs=self.total_piecewise_compiles,
            is_encoder=self.vllm_backend.is_encoder,
        )

        range_entry.compiled = True

    def compile_rotated(pairs, local_rank: int) -> None:
        """Compile every range here, each local rank starting on a different
        one: the order without peer replay."""
        if envs.TPU_PRECOMPILE_BIGGEST_FIRST:
            # Biggest first: local rank 0 starts on the biggest range, which
            # takes far longer than the others and so bounds startup, instead
            # of reaching it only after the smallest one.
            pairs = sorted(pairs, key=lambda p: p[1].compile_range.end, reverse=True)

        range_entry_len = len(pairs)

        expanded_indexes = list(range((range_entry_len + 7) // 8 * 8))
        d = deque(sorted(expanded_indexes, key=lambda x: (x % 8, x)))
        d.rotate(-local_rank * (len(d) // 8))
        indexes = list(d)

        for i in indexes:
            if i >= range_entry_len:
                continue

            backend, range_entry = pairs[i]

            if range_entry.compiled:
                continue

            compile_entry(backend, range_entry)

    def compile_ranges(pairs) -> None:
        local_rank = int(os.environ["LOCAL_RANK"])
        if not envs.TPU_PRECOMPILE_PEER_REPLAY:
            compile_rotated(pairs, local_rank)
            return
        # Peers hand a compiled range over through vLLM's compile cache
        # (TpuCompilerAdaptor saves and replays the cache artifact), so with
        # the cache disabled there is nothing to replay: an owner/waiter split
        # would only order the work. VLLM_DISABLE_COMPILE_CACHE=1 is already
        # rejected at startup; this covers the cache being off for any other
        # reason (e.g. vLLM disabling it for a feature it cannot cache).
        if any(
            getattr(b.vllm_backend.compiler_manager, "disable_cache", False)
            for b, _ in pairs
        ):
            logger.warning_once(
                "TPU_PRECOMPILE_PEER_REPLAY=1 has no effect while vLLM's "
                "compile cache is disabled (e.g. VLLM_DISABLE_COMPILE_CACHE=1): "
                "ranks share compiled ranges through that cache. Every rank "
                "compiles every range itself; enable the compile cache to "
                "use peer replay."
            )
            compile_rotated(pairs, local_rank)
            return

        from vllm_torchtpu.compilation.tpu_compiler import wait_for_peer_artifact

        host = host_slot()
        if host is None:
            # Layout not recognized: never wait on an owner that may not
            # exist; every range is compiled here, ranks still staggered.
            compile_rotated(pairs, local_rank)
            return
        ranks, slot = host

        # Biggest first, dealt out in a snake: local rank 0 starts on the
        # biggest range, which takes far longer than the others and so bounds
        # startup, and a rank whose first range is small gets the next one.
        # TPU_PRECOMPILE_BIGGEST_FIRST=0 deals them in vLLM's order instead.
        entries = [(b, e) for b, e in pairs if not e.compiled]
        if envs.TPU_PRECOMPILE_BIGGEST_FIRST:
            entries.sort(key=lambda p: p[1].compile_range.end, reverse=True)
        mine, others = [], []
        for i, (backend, range_entry) in enumerate(entries):
            turn, position = divmod(i, ranks)
            owner = position if turn % 2 == 0 else ranks - 1 - position
            if owner == slot:
                mine.append((backend, range_entry))
            else:
                # In the order the owners finish them: by turn, small first.
                others.append(
                    (turn, range_entry.compile_range.end, backend, range_entry)
                )

        for backend, range_entry in mine:
            compile_entry(backend, range_entry)
        with wait_for_peer_artifact(envs.TPU_PRECOMPILE_PEER_WAIT_S):
            for _, _, backend, range_entry in sorted(others, key=lambda o: o[:2]):
                compile_entry(backend, range_entry)

    def compile_all_ranges(self) -> None:
        """Compile all range entries for this piecewise subgraph up front."""
        assert self.graph is not None, (
            "Cannot compile without a graph. "
            "When loading from cache/AOT artifacts, "
            "compile_all_ranges should not be called."
        )
        from vllm_torchtpu.compilation import shape_variants

        if shape_variants.deferring():
            # TPU_PRECOMPILE_TRACE_FIRST: compiled with every other trace's
            # buckets in compile_deferred, once the ladder has traced them all.
            shape_variants.defer(self)
            return

        compile_ranges([(self, e) for e in self.range_entries.values()])

    def compile_deferred(backends) -> None:
        """Compile every bucket of every deferred trace in one pass.

        The same deal as compile_all_ranges, over the buckets of all traces at
        once rather than one trace's: biggest first, one owner per bucket per
        host, the others replay. Buckets a trace refused are handed over from
        the trace that built them last, once every trace has compiled.
        """
        from vllm_torchtpu.compilation import shape_variants

        to_compile, to_hand_over = [], []
        for backend in backends:
            for range_entry in backend.range_entries.values():
                mode = getattr(range_entry, "_tpu_deferred", None)
                if mode is None:
                    continue
                del range_entry._tpu_deferred
                range_entry.compiled = False
                range_entry.runnable = None
                if mode == "compile":
                    to_compile.append((backend, range_entry))
                else:
                    to_hand_over.append((backend, range_entry))
        num_traces = len({getattr(b, "_tpu_trace", i) for i, b in enumerate(backends)})
        logger.info(
            "Deferred precompile: %d traces, %d buckets to compile, %d to hand over",
            num_traces,
            len(to_compile),
            len(to_hand_over),
        )
        if to_compile:
            compile_ranges(to_compile)

        # Only the last trace stays live (shape_variants.retrace replaced the
        # earlier ones), so only its refused buckets are handed over; an
        # earlier trace's would be checked against a graph that never runs.
        live = max((getattr(b, "_tpu_trace", 0) for b in backends), default=0)
        for backend, range_entry in to_hand_over:
            if getattr(backend, "_tpu_trace", 0) == live:
                compile_entry(backend, range_entry)
            else:
                range_entry.runnable = shape_variants.refusing_runnable(
                    str(range_entry.compile_range)
                )
                range_entry.compiled = True

    if envs.TPU_PARALLEL_PRECOMPILE:
        from vllm_torchtpu.compilation import shape_variants

        shape_variants.register_deferred_compiler(compile_deferred)
        PiecewiseBackend.compile_all_ranges = compile_all_ranges
        logger.info("Applied TPU patch: compile_all_ranges.")


def _patch_sequence_parallel_moe_admission() -> None:
    """Gate vLLM's sequence-parallel MoE on TPU.

    Off by default. With TPU_MOE_SEQUENCE_PARALLEL=1, admit it at DP1
    when EP is on and TP > 1. The GPU all2all-backend and DP > 1 conjuncts do
    not apply on TPU. EP is required: without it the row-parallel expert sum
    is never reduced.
    """
    from vllm.config.parallel import ParallelConfig

    if getattr(ParallelConfig, "_tpu_no_sp_moe_patch", False):
        return

    if envs.TPU_MOE_SEQUENCE_PARALLEL:
        ParallelConfig.use_sequence_parallel_moe = property(
            lambda self: self.enable_expert_parallel
            and self.tensor_parallel_size > 1
            and self.data_parallel_size == 1
        )
    else:
        ParallelConfig.use_sequence_parallel_moe = property(lambda self: False)
    ParallelConfig._tpu_no_sp_moe_patch = True
    logger.info(
        "Applied TPU patch: sequence-parallel MoE %s.",
        "admitted" if envs.TPU_MOE_SEQUENCE_PARALLEL else "disabled",
    )


def _patch_multiproc_worker_global_rank_env() -> None:
    """Set TorchTPU binding env on spawned workers before torch_tpu import.

    Native vLLM DP passes per-engine rank/local_rank to workers and computes
    global torch.distributed rank later from ParallelConfig. TorchTPU currently
    reads RANK/LOCAL_RANK/WORLD_SIZE earlier for physical chip/PjRt binding, so
    this shim exposes the unified single-host DP*TP slice to TorchTPU without
    changing the worker rank arguments passed through vLLM.
    """
    import contextlib
    import os as _os

    from vllm.utils.system_utils import set_env_var
    from vllm.v1.executor.multiproc_executor import WorkerProc

    from vllm_torchtpu.executors.worker_spawn import exclusive_spawn
    from vllm_torchtpu.worker.tpu_rank_binding import get_tpu_worker_binding

    if getattr(WorkerProc, "_tpu_global_rank_env_patch", False):
        return
    _orig = WorkerProc.make_worker_process

    def _wrapped(vllm_config, local_rank, rank, *args, **kwargs):
        pc = vllm_config.parallel_config
        # The binding goes through the parent's os.environ, so a spawn's env
        # writes and process start must not overlap another's, whichever
        # thread MultiprocExecutor starts it from. Large pipes let the start
        # return before the child has imported.
        with exclusive_spawn(pc.local_world_size):
            binding = get_tpu_worker_binding(pc, rank, local_rank, env=_os.environ)
            env = binding.as_env()
            # VLLM_TPU_DEVICE_ORDER lists a physical device per local rank,
            # so consecutive ranks (a two-device pipeline stage) can sit on
            # different chips; TorchTPU reads TPU_VISIBLE_DEVICES at import,
            # hence set here.
            order = envs.VLLM_TPU_DEVICE_ORDER
            if order:
                device = [int(x) for x in order.split(",")][binding.local_rank]
                env["TPU_VISIBLE_CHIPS"] = str(device)
                env["TPU_VISIBLE_DEVICES"] = str(device)
                logger.info(
                    "Applied TPU patch: worker spawn env local rank %d -> device %d "
                    "(VLLM_TPU_DEVICE_ORDER=%s)",
                    binding.local_rank,
                    device,
                    order,
                )
            logger.info(
                "Applied TPU patch: worker spawn env RANK=%d LOCAL_RANK=%d "
                "WORLD_SIZE=%d LOCAL_WORLD_SIZE=%d "
                "(rank=%d local_rank=%d dp_rank=%d dp_size=%d offset=%d "
                "init_local_rank=%d)",
                binding.rank,
                binding.local_rank,
                binding.world_size,
                binding.local_world_size,
                rank,
                local_rank,
                binding.dp_rank,
                binding.dp_size,
                binding.local_rank_offset,
                binding.init_local_rank,
            )
            # The child copies os.environ when it starts; restore the parent's
            # afterwards so this binding does not leak into the next spawn.
            with contextlib.ExitStack() as stack:
                for name, value in env.items():
                    stack.enter_context(set_env_var(name, value))
                return _orig(vllm_config, local_rank, rank, *args, **kwargs)

    WorkerProc.make_worker_process = staticmethod(_wrapped)
    WorkerProc._tpu_global_rank_env_patch = True
    logger.info("Applied TPU patch: MultiprocExecutor worker binding env.")


def _run_engine_core_with_tpu_patches(*args, **kwargs):
    from vllm_torchtpu import patch_registry

    patch_registry.apply("engine_core")
    from vllm_torchtpu.core.pp_chunk_scheduler import patch_engine_core_for_pp_chunks
    from vllm_torchtpu.distributed.pp_engine import patch_executor_for_pp_buffered

    patch_executor_for_pp_buffered(kwargs.get("vllm_config"))
    patch_engine_core_for_pp_chunks(kwargs.get("vllm_config"))

    from vllm.v1.engine.core import EngineCoreProc

    original_run = EngineCoreProc._tpu_original_run_engine_core
    return original_run(*args, **kwargs)


def _patch_vllm_offloading_config_build() -> None:
    """Adapt vLLM's OffloadingConfig construction to TPU PCP.

    ``build_offloading_config`` scales each group's ``tokens_per_block`` by
    DCP only (it records ``pcp_size`` in the parallel config but never
    folds PCP into block spans). TorchTPU PCP scheduler blocks
    span all PCP ranks (see ``_patch_vllm_hybrid_pcp_block_sizes``), so
    ``tokens_per_block`` must scale by PCP as well and ``tokens_per_hash``
    must come from the runtime (PCP-patched) resolve; otherwise the
    offloading manager would track sub-scheduler-block chunks, and on PCP
    hybrid configs ``build_offloading_config`` trips its own
    ``tokens_per_block % tokens_per_hash`` assert (the PCP-patched resolve
    returns logical hash sizes while the group sizes stay rank-local).
    Each group's ``sliding_window_size_in_chunks`` is recomputed against the
    logical chunk span for the same reason.
    """
    import sys
    from dataclasses import replace

    from vllm.distributed.kv_transfer.kv_connector.v1.offloading import (
        config as offloading_config_module,
    )
    from vllm.v1.kv_cache_interface import iter_layer_specs

    if getattr(offloading_config_module, "_tpu_offloading_config_patch", False):
        return

    original_build = offloading_config_module.build_offloading_config

    def build_offloading_config_tpu(vllm_config, kv_cache_config):
        pcp = vllm_config.parallel_config.prefill_context_parallel_size
        if pcp <= 1:
            return original_build(vllm_config, kv_cache_config)

        # Run the original against rank-local block sizes (the
        # unpatched resolve, so its tokens_per_block % tokens_per_hash
        # assert compares rank-local to rank-local), then scale each
        # group's tokens_per_block to the logical all-PCP-rank span.
        from vllm.v1.core import kv_cache_utils

        unpatched_resolve = getattr(
            kv_cache_utils,
            "_tpu_original_resolve_kv_cache_block_sizes",
            kv_cache_utils.resolve_kv_cache_block_sizes,
        )
        saved_resolve = offloading_config_module.resolve_kv_cache_block_sizes
        offloading_config_module.resolve_kv_cache_block_sizes = unpatched_resolve
        try:
            config = original_build(vllm_config, kv_cache_config)
        finally:
            offloading_config_module.resolve_kv_cache_block_sizes = saved_resolve
        # tokens_per_hash must match the granularity the scheduler
        # actually hashes Request.block_hashes at -- the runtime
        # (PCP-patched) resolve: logical under hybrid PCP, rank-local
        # otherwise.
        _, tokens_per_hash = kv_cache_utils.resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        blocks_per_chunk = config.cache.blocks_per_chunk

        def logical_group(group):
            tokens_per_block = group.tokens_per_block * pcp
            group_spec = kv_cache_config.kv_cache_groups[group.group_id].kv_cache_spec
            layer_spec = next(iter(iter_layer_specs(group_spec)))
            return replace(
                group,
                tokens_per_block=tokens_per_block,
                sliding_window_size_in_chunks=(
                    offloading_config_module.get_sliding_window_size_in_chunks(
                        layer_spec, tokens_per_block * blocks_per_chunk
                    )
                ),
            )

        config = replace(
            config,
            groups=tuple(logical_group(group) for group in config.groups),
            cache=replace(config.cache, tokens_per_hash=tokens_per_hash),
        )
        for group in config.groups:
            assert group.tokens_per_block % tokens_per_hash == 0, (
                f"tokens_per_block={group.tokens_per_block} not "
                f"divisible by tokens_per_hash={tokens_per_hash} after "
                f"PCP scaling (pcp={pcp})"
            )
        return config

    offloading_config_module.build_offloading_config = build_offloading_config_tpu
    offloading_config_module._tpu_offloading_config_patch = True

    # OffloadingConnector imports the function directly; rebind if the
    # module is already loaded.
    connector_module = sys.modules.get(
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector"
    )
    if connector_module is not None:
        connector_module.build_offloading_config = build_offloading_config_tpu

    logger.info("Applied TPU patch: PCP-aware OffloadingConfig build.")


def _patch_vllm_offload_all_ranks_kv_bytes() -> None:
    """Record every worker's KV bytes per block where the per-worker configs
    pass by.

    The engine core turns the per-worker KV cache configs into the scheduler's
    config and keeps only that one; each worker is handed the whole list and
    keeps its own entry. The Raiden offloading spec sizes the host capacity
    from the bytes behind one block on all ranks, which under pipeline
    parallelism differ between stages, so both places record the sum first.
    They also record the per-layer KV cache specs, which the scheduler's
    config folds to one spec per group, so both decide alike whether the KV
    cache has arrays of several shapes (`has_multi_shapes_kv_caches`).
    """
    from vllm.v1.engine import core as engine_core_module
    from vllm.v1.worker.worker_base import WorkerWrapperBase

    from vllm_torchtpu.offload.raiden_store import (
        record_all_ranks_kv_bytes_per_block,
        record_all_ranks_leaf_kv_cache_specs,
    )

    marker = "_tpu_all_ranks_kv_bytes_patch"
    original_generate = engine_core_module.generate_scheduler_kv_cache_config
    if not original_generate.__dict__.get(marker, False):

        def generate_scheduler_kv_cache_config_tpu(kv_cache_configs):
            record_all_ranks_kv_bytes_per_block(kv_cache_configs)
            record_all_ranks_leaf_kv_cache_specs(kv_cache_configs)
            return original_generate(kv_cache_configs)

        generate_scheduler_kv_cache_config_tpu.__dict__[marker] = True
        engine_core_module.generate_scheduler_kv_cache_config = (
            generate_scheduler_kv_cache_config_tpu
        )

    original_initialize = WorkerWrapperBase.initialize_from_config
    if not original_initialize.__dict__.get(marker, False):

        def initialize_from_config_tpu(self, kv_cache_configs):
            record_all_ranks_kv_bytes_per_block(kv_cache_configs)
            record_all_ranks_leaf_kv_cache_specs(kv_cache_configs)
            return original_initialize(self, kv_cache_configs)

        initialize_from_config_tpu.__dict__[marker] = True
        WorkerWrapperBase.initialize_from_config = initialize_from_config_tpu

    logger.info("Applied TPU patch: all-ranks KV bytes per block for offloading.")


def _patch_vllm_kimi_kda_layer_counts() -> None:
    """Patch ModelConfig.get_num_layers_by_block_type to report accurate counts
    for Kimi models with KDA using linear_attn_config (e.g. Kimi-K3).
    """
    from typing import Literal

    from vllm.config.model import ModelConfig

    if getattr(ModelConfig, "_tpu_kimi_kda_layer_counts_patched", False):
        return

    original_get_num_layers = ModelConfig.get_num_layers_by_block_type

    def patched_get_num_layers_by_block_type(
        self,
        parallel_config,
        block_type: Literal["attention", "linear_attention", "mamba"] = "attention",
    ) -> int:
        try:
            return original_get_num_layers(self, parallel_config, block_type)
        except ValueError:
            pass

        start, end = self.get_layers_start_end_indices(parallel_config)
        linear_attn_config = getattr(self.hf_text_config, "linear_attn_config", None)
        if linear_attn_config is not None and block_type == "attention":
            kda_layers = set(linear_attn_config.get("kda_layers", []))
            return sum((idx + 1) not in kda_layers for idx in range(start, end))

        return original_get_num_layers(self, parallel_config, block_type)

    ModelConfig.get_num_layers_by_block_type = patched_get_num_layers_by_block_type
    ModelConfig._tpu_kimi_kda_layer_counts_patched = True
    logger.info(
        "Applied TPU patch: accurate layer counts for Kimi-K3 / KDA hybrid models."
    )


def _patch_vllm_hybrid_pcp_block_sizes() -> None:
    """Resolve full-attention + Mamba block sizes under TPU PCP.

    Upstream vLLM rejects all multi-group KV cache configs when
    ``pcp_world_size > 1`` because it cannot infer the scheduler block size for
    mixed cache types. TorchTPU's Qwen3.5 path has a narrower, well-defined
    layout: each physical cache page is rank-local, while the scheduler and
    cache coordinator operate on logical pages spanning all PCP ranks. Present
    those logical page sizes to the generic hybrid coordinator instead of
    rejecting the config.
    """
    import math
    import sys
    from dataclasses import replace

    from vllm.utils.math_utils import cdiv
    from vllm.v1.core import kv_cache_coordinator, kv_cache_planning, kv_cache_utils
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        FullAttentionSpec,
        KVCacheSpec,
        MambaSpec,
        UniformTypeKVCacheSpecs,
    )

    def full_attention_max_memory_usage_bytes(self, vllm_config):
        # Specs describe physical, rank-local pages. Capacity admission and
        # auto-fit run before the coordinator converts them to logical PCP
        # pages, so account for context sharding here as well as for DCP.
        parallel = vllm_config.parallel_config
        cp_size = max(
            parallel.prefill_context_parallel_size,
            parallel.decode_context_parallel_size,
        )
        num_pages = cdiv(
            vllm_config.model_config.max_model_len, self.block_size * cp_size
        )
        return num_pages * self.page_size_bytes

    FullAttentionSpec.max_memory_usage_bytes = full_attention_max_memory_usage_bytes

    already_patched = getattr(
        kv_cache_utils, "_tpu_hybrid_pcp_block_sizes_patch", False
    )
    original_resolve = getattr(
        kv_cache_utils,
        "_tpu_original_resolve_kv_cache_block_sizes",
        kv_cache_utils.resolve_kv_cache_block_sizes,
    )

    def _iter_leaf_specs(spec: KVCacheSpec):
        if isinstance(spec, UniformTypeKVCacheSpecs):
            yield from spec.kv_cache_specs.values()
        else:
            yield spec

    def _has_spec_type(spec: KVCacheSpec, spec_type: type) -> bool:
        return any(isinstance(leaf, spec_type) for leaf in _iter_leaf_specs(spec))

    def _is_attention_mamba_hybrid(groups) -> bool:
        return any(
            _has_spec_type(group.kv_cache_spec, MambaSpec) for group in groups
        ) and any(
            _has_spec_type(group.kv_cache_spec, AttentionSpec) for group in groups
        )

    def _with_effective_block_size(
        spec: KVCacheSpec, pcp: int, dcp: int = 1
    ) -> KVCacheSpec:
        """Restate a rank-local spec in the logical (all-ranks) page size."""
        assert not (pcp > 1 and dcp > 1), (
            f"Concurrent PCP and DCP are not supported: got pcp={pcp}, dcp={dcp}."
        )
        if isinstance(spec, UniformTypeKVCacheSpecs):
            effective_specs = {
                name: _with_effective_block_size(leaf, pcp, dcp)
                for name, leaf in spec.kv_cache_specs.items()
            }
            effective_block_size = math.lcm(
                *(leaf.block_size for leaf in effective_specs.values())
            )
            return replace(
                spec, block_size=effective_block_size, kv_cache_specs=effective_specs
            )
        if isinstance(spec, AttentionSpec):
            # Attention KV cache is partitioned along the 1D Context Parallel (CP)
            # axis during prefill (PCP) or decode (DCP). Because PCP and DCP share
            # the same physical axis (rather than forming a 2D grid), the effective
            # sharding factor is max(pcp, dcp).
            cp_world_size = max(pcp, dcp)
            return replace(spec, block_size=spec.block_size * cp_world_size)
        if isinstance(spec, MambaSpec):
            # Mamba/GDN recurrent state has a fixed per-sequence footprint that
            # is partitioned across ranks during prefill (PCP), but maintains
            # full per-rank state during decode and is not sharded by DCP.
            return replace(spec, block_size=spec.block_size * pcp)
        return spec

    def _effective_block_size(spec: KVCacheSpec, pcp: int, dcp: int = 1) -> int:
        return _with_effective_block_size(spec, pcp, dcp).block_size

    def resolve_kv_cache_block_sizes(kv_cache_config, vllm_config):
        cache_config = vllm_config.cache_config
        parallel_config = vllm_config.parallel_config
        dcp = parallel_config.decode_context_parallel_size
        pcp = parallel_config.prefill_context_parallel_size
        groups = kv_cache_config.kv_cache_groups

        if len(groups) <= 1 or dcp != 1 or pcp == 1:
            return original_resolve(kv_cache_config, vllm_config)

        if not _is_attention_mamba_hybrid(groups):
            return original_resolve(kv_cache_config, vllm_config)

        group_block_sizes = [
            _effective_block_size(group.kv_cache_spec, pcp) for group in groups
        ]
        scheduler_block_size = math.lcm(*group_block_sizes)

        connector_enabled = vllm_config.kv_transfer_config is not None
        if not (cache_config.enable_prefix_caching or connector_enabled):
            hash_block_size = scheduler_block_size
        elif cache_config.prefix_match_unit is None:
            hash_block_size = math.gcd(*group_block_sizes)
        else:
            hash_block_size = cache_config.prefix_match_unit
            if any(bs % hash_block_size != 0 for bs in group_block_sizes):
                raise ValueError(
                    f"Invalid prefix_match_unit={hash_block_size}; all logical "
                    "PCP KV cache group block sizes must be divisible by "
                    "prefix_match_unit. Got "
                    f"block sizes={group_block_sizes}."
                )

        logger.info(
            "Applied TPU PCP hybrid KV cache block-size resolution: "
            "pcp=%d group_effective_block_sizes=%s scheduler_block_size=%d "
            "hash_block_size=%d",
            pcp,
            group_block_sizes,
            scheduler_block_size,
            hash_block_size,
        )
        return scheduler_block_size, hash_block_size

    patched_resolve = (
        kv_cache_utils.resolve_kv_cache_block_sizes
        if already_patched
        else resolve_kv_cache_block_sizes
    )
    if not already_patched:
        kv_cache_utils._tpu_original_resolve_kv_cache_block_sizes = original_resolve
        kv_cache_utils.resolve_kv_cache_block_sizes = patched_resolve
        kv_cache_utils._tpu_hybrid_pcp_block_sizes_patch = True

    coordinator_factory = kv_cache_coordinator.get_kv_cache_coordinator
    if not getattr(coordinator_factory, "_tpu_hybrid_pcp_coordinator_patch", False):
        original_factory = coordinator_factory

        def _get_coordinator_with_logical_pcp_blocks(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            use_eagle,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size,
            pcp_world_size,
            scheduler_block_size,
            hash_block_size,
            metrics_collector=None,
            num_hash_lookahead_tokens=0,
            num_prefill_lookahead=0,
            allow_partial_hash_hits: bool = True,
            **kwargs,
        ):
            groups = kv_cache_config.kv_cache_groups
            logical_pcp_world_size = pcp_world_size
            if pcp_world_size == 1 and _is_attention_mamba_hybrid(groups):
                # vLLM 0.26's Scheduler already folds PCP into
                # scheduler_block_size, but hard-codes pcp_world_size=1 when
                # constructing KVCacheManager. Recover the folded PCP factor
                # from the logical scheduler block and the rank-local specs.
                physical_scheduler_block_size = math.lcm(
                    *(
                        _effective_block_size(group.kv_cache_spec, 1, dcp_world_size)
                        for group in groups
                    )
                )
                if scheduler_block_size % physical_scheduler_block_size != 0:
                    raise ValueError(
                        "Logical scheduler block size must be divisible by "
                        "the physical hybrid KV cache block size. Got "
                        f"scheduler_block_size={scheduler_block_size}, "
                        "physical_scheduler_block_size="
                        f"{physical_scheduler_block_size}."
                    )
                logical_pcp_world_size = (
                    scheduler_block_size // physical_scheduler_block_size
                )
                if logical_pcp_world_size > 1:
                    logger.info(
                        "Inferred PCP world size %d from logical scheduler "
                        "block size %d and physical block size %d.",
                        logical_pcp_world_size,
                        scheduler_block_size,
                        physical_scheduler_block_size,
                    )

            if logical_pcp_world_size > 1 and _is_attention_mamba_hybrid(groups):
                if dcp_world_size != 1:
                    raise ValueError(
                        "TPU hybrid PCP cache coordination does not support DCP."
                    )
                # The generic coordinator only needs logical token
                # granularity. Encoding PCP into each group spec and then
                # passing pcp_world_size=1 avoids multiplying block sizes
                # twice and keeps its prefix-cache lookup, hashing, and
                # allocation invariants internally consistent.
                kv_cache_config = replace(
                    kv_cache_config,
                    kv_cache_groups=[
                        replace(
                            group,
                            kv_cache_spec=_with_effective_block_size(
                                group.kv_cache_spec, logical_pcp_world_size
                            ),
                        )
                        for group in kv_cache_config.kv_cache_groups
                    ],
                )
                pcp_world_size = 1

            return original_factory(
                kv_cache_config,
                max_model_len,
                max_in_flight_tokens,
                use_eagle,
                enable_caching,
                enable_kv_cache_events,
                dcp_world_size,
                pcp_world_size,
                scheduler_block_size,
                hash_block_size,
                metrics_collector,
                num_hash_lookahead_tokens=num_hash_lookahead_tokens,
                num_prefill_lookahead=num_prefill_lookahead,
                allow_partial_hash_hits=allow_partial_hash_hits,
                **kwargs,
            )

        _get_coordinator_with_logical_pcp_blocks._tpu_hybrid_pcp_coordinator_patch = (
            True
        )
        kv_cache_coordinator.get_kv_cache_coordinator = (
            _get_coordinator_with_logical_pcp_blocks
        )

    # Normalize before the factory selects a prefix-cached or no-prefix
    # coordinator. Patching only HybridKVCacheCoordinator misses the latter,
    # so runtime admission would count unsharded pages and stall long prompts.
    from vllm.v1.core import kv_cache_manager

    kv_cache_manager.get_kv_cache_coordinator = (
        kv_cache_coordinator.get_kv_cache_coordinator
    )

    from vllm.v1.engine.core import EngineCoreProc

    # EngineCore imports the function directly, so patch module bindings as
    # well as the source module.
    for module_name in ("vllm.v1.engine.core", "vllm.v1.kv_offload.base"):
        module = sys.modules.get(module_name)
        if module is not None:
            module.resolve_kv_cache_block_sizes = patched_resolve

    # Upstream _promote_local_kv_cache_specs asserts that all workers share a
    # uniform KV cache spec across groups, raising ValueError when encountering
    # heterogeneous layer configurations (e.g. hybrid attention/Mamba models,
    # pure linear state layers, or disaggregated PCP configurations with
    # per-group block sizing). We patch it to catch ValueError and return the
    # unmodified kv_cache_spec dict so initialization falls back cleanly to the
    # TPU hybrid/PCP cache coordinator without crashing or logging a false
    # promotion warning.
    from vllm.v1.kv_cache_interface import KVCacheSpec

    original_promote = kv_cache_planning._promote_local_kv_cache_specs
    if not getattr(original_promote, "_tpu_hybrid_promote_patch", False):

        def patched_promote(
            kv_cache_spec: dict[str, KVCacheSpec],
        ) -> dict[str, KVCacheSpec]:
            try:
                return original_promote(kv_cache_spec)
            except ValueError:
                return kv_cache_spec

        patched_promote._tpu_hybrid_promote_patch = True
        kv_cache_planning._promote_local_kv_cache_specs = patched_promote

    if not getattr(EngineCoreProc, "_tpu_engine_core_patch_wrapper", False):
        EngineCoreProc._tpu_original_run_engine_core = EngineCoreProc.run_engine_core
        EngineCoreProc.run_engine_core = staticmethod(_run_engine_core_with_tpu_patches)
        EngineCoreProc._tpu_engine_core_patch_wrapper = True

    if not already_patched:
        logger.info("Applied TPU patch: hybrid full-attention + Mamba PCP block sizes.")


# CPU KV offloading connectors (vLLM's and the Raiden store-backed one). They
# hash at the scheduler's hash unit and chunk at the logical block.
_OFFLOADING_CONNECTORS = frozenset(
    {"OffloadingConnector", "TPURaidenOffloadingConnector"}
)


def _is_offloading_connector(kv_transfer_config) -> bool:
    return getattr(kv_transfer_config, "kv_connector", None) in _OFFLOADING_CONNECTORS


def _patch_vllm_offload_fine_prefix_alignment() -> None:
    """Load offloaded chunks only from a chunk-aligned GPU prefix hit.

    With DCP fine prefix hits a GPU hit can end inside a logical block. The
    manager then copy-on-writes that shared block into a fresh one, and the
    copy is applied by the runner at the next forward. An offload load of the
    same chunk would DMA into that fresh block concurrently, and whichever
    lands last wins -- the copy carries the other sequence's tail past the hit
    point. A hit that ends mid-block means the prompt diverged inside that
    block (eviction frees whole blocks, tail first), so the offload tier holds
    nothing past it either; skip the lookup there instead of racing.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    if getattr(OffloadingConnectorScheduler, "_tpu_fine_prefix_alignment", False):
        return
    original_lookup = OffloadingConnectorScheduler._lookup

    def _lookup(self, req_status, *args, **kwargs):
        local_tokens = req_status.num_locally_computed_tokens
        for group_config in self.config.kv_group_configs:
            if (
                group_config.hashes_per_chunk > 1
                and local_tokens % group_config.tokens_per_chunk
            ):
                return 0
        return original_lookup(self, req_status, *args, **kwargs)

    OffloadingConnectorScheduler._lookup = _lookup
    OffloadingConnectorScheduler._tpu_fine_prefix_alignment = True
    logger.info(
        "Applied TPU patch: chunk-aligned offload loads under fine prefix hits."
    )


def _dcp_fine_prefix_match_unit(kv_cache_config, vllm_config) -> int | None:
    """Return the fine prefix-hit unit for a single-group DCP model, or None.

    Opt-in: only a single full-attention (incl. MLA) group under DCP with
    prefix caching, no PCP, no KV connector other than a CPU offloading one,
    and an explicit ``--prefix-match-unit`` smaller than the logical block
    (block_size * dcp). Everything else keeps upstream behavior (hash ==
    scheduler block).

    Offloading connectors chunk at the logical block and key each chunk by its
    last fine hash, so they work with a finer hash unit; see
    ``_patch_vllm_offload_fine_prefix_alignment`` for the one load case that
    needs care.
    """
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
    from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

    cache_config = vllm_config.cache_config
    parallel_config = vllm_config.parallel_config
    unit = cache_config.prefix_match_unit
    dcp = parallel_config.decode_context_parallel_size
    groups = kv_cache_config.kv_cache_groups
    if (
        unit is None
        or not cache_config.enable_prefix_caching
        or dcp <= 1
        or parallel_config.prefill_context_parallel_size != 1
        # P/D connectors consume block hashes at block granularity.
        or (
            vllm_config.kv_transfer_config is not None
            and not _is_offloading_connector(vllm_config.kv_transfer_config)
        )
        or len(groups) != 1
    ):
        return None
    spec = groups[0].kv_cache_spec
    leaves = (
        spec.kv_cache_specs.values()
        if isinstance(spec, UniformTypeKVCacheSpecs)
        else (spec,)
    )
    # Only layers managed by FullAttentionManager (full attention and MLA,
    # incl. the DSA indexer cache), which implements fine-grained lookup and
    # partial-hit CoW. SWA / R-SWA / chunked-local / mamba are excluded.
    if not all(
        KVCacheSpecRegistry.get_manager_class(leaf) is FullAttentionManager
        for leaf in leaves
    ):
        return None
    logical_block = cache_config.block_size * dcp
    if unit >= logical_block:
        return None
    if logical_block % unit != 0:
        raise ValueError(
            f"Invalid prefix_match_unit={unit}; the DCP logical block size "
            f"block_size*dcp={logical_block} must be divisible by it."
        )
    return unit


def _patch_vllm_dcp_fine_prefix_hits() -> None:
    """Prefix-cache hits finer than the DCP logical block (single group).

    Under DCP a single-group model's manager block is ``block_size * dcp``
    tokens (e.g. 256 * 16 = 4096), and upstream hashes at that granularity,
    so a shared prefix only hits in 4096-token steps. With
    ``--prefix-match-unit U`` (U < block_size * dcp) this patch:

    1. resolves ``(scheduler_block_size, hash_block_size)`` to
       ``(block_size * dcp, U)`` (request hashing then runs every U tokens);
    2. lets ``UnitaryKVCacheCoordinator`` accept ``hash < block`` and look up
       hits at U alignment. ``FullAttentionManager`` already implements the
       fine-grained probe, the prompt-tail partial entry, the one-hash-unit
       EAGLE/MTP drop, and copy-on-write of the shared tail block; the
       scheduler forwards those CoW pairs as ``kv_cache_block_copies``,
       which the TPU runner applies per layer (see
       ``TPUModelRunner._apply_dense_kv_cache_block_copies``).

    The physical block size and allocation are unchanged.
    """
    import functools
    import inspect
    import sys

    from vllm.v1.core import kv_cache_coordinator, kv_cache_utils

    # (1) Block-size resolution. Wrap whatever is installed (the hybrid PCP
    # wrapper runs first in the registry) and republish the direct-name
    # imports, as EngineCore imports the function by name.
    resolve = kv_cache_utils.resolve_kv_cache_block_sizes
    if not getattr(resolve, "_tpu_dcp_fine_prefix_patch", False):
        previous_resolve = resolve

        @functools.wraps(previous_resolve)
        def resolve_kv_cache_block_sizes(kv_cache_config, vllm_config):
            unit = _dcp_fine_prefix_match_unit(kv_cache_config, vllm_config)
            if unit is None:
                if (
                    vllm_config.cache_config.prefix_match_unit is not None
                    and vllm_config.parallel_config.decode_context_parallel_size > 1
                    and len(kv_cache_config.kv_cache_groups) == 1
                ):
                    logger.warning(
                        "prefix_match_unit=%s is not applied under DCP for this "
                        "config (needs prefix caching, no PCP, no KV connector, "
                        "a single full-attention/MLA group, and a unit smaller "
                        "than block_size*dcp); prefix hits stay block-aligned.",
                        vllm_config.cache_config.prefix_match_unit,
                    )
                    orig_unit = vllm_config.cache_config.prefix_match_unit
                    try:
                        vllm_config.cache_config.prefix_match_unit = None
                        return previous_resolve(kv_cache_config, vllm_config)
                    finally:
                        vllm_config.cache_config.prefix_match_unit = orig_unit
                return previous_resolve(kv_cache_config, vllm_config)
            dcp = vllm_config.parallel_config.decode_context_parallel_size
            scheduler_block_size = vllm_config.cache_config.block_size * dcp
            logger.info(
                "DCP fine-grained prefix hits: scheduler_block_size=%d "
                "hash_block_size=%d (dcp=%d)",
                scheduler_block_size,
                unit,
                dcp,
            )
            return scheduler_block_size, unit

        resolve_kv_cache_block_sizes._tpu_dcp_fine_prefix_patch = True
        kv_cache_utils.resolve_kv_cache_block_sizes = resolve_kv_cache_block_sizes
        resolve = resolve_kv_cache_block_sizes
    # The offloading config builder imports it by name too; its tokens_per_hash
    # must match the scheduler's hash unit or offload keys land on the wrong
    # hash boundaries.
    for module_name in (
        "vllm.v1.engine.core",
        "vllm.v1.kv_offload.base",
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading.config",
    ):
        module = sys.modules.get(module_name)
        if module is not None and hasattr(module, "resolve_kv_cache_block_sizes"):
            module.resolve_kv_cache_block_sizes = resolve

    # (2) Coordinator. Patch the class (not the factory, which the hybrid PCP
    # patch owns) so a hash finer than the manager block is accepted only in
    # the DCP single-group case; otherwise the upstream __init__ runs as-is.
    cls = kv_cache_coordinator.UnitaryKVCacheCoordinator
    if getattr(cls, "_tpu_dcp_fine_prefix_patch", False):
        return
    original_init = cls.__init__
    original_find = cls.find_longest_cache_hit
    base_init = kv_cache_coordinator.KVCacheCoordinator.__init__
    # Bind by name instead of restating upstream's parameter list, so a new
    # upstream parameter is forwarded rather than breaking this wrapper.
    init_signature = inspect.signature(original_init)

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        bound = init_signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        init_args = dict(bound.arguments)
        del init_args["self"]
        kv_cache_config = init_args["kv_cache_config"]
        hash_block_size = init_args["hash_block_size"]
        num_prefill_lookahead = init_args.get("num_prefill_lookahead", 0)
        fine = (
            init_args["enable_caching"]
            and init_args["dcp_world_size"] > 1
            and init_args["pcp_world_size"] == 1
            and len(kv_cache_config.kv_cache_groups) == 1
            and hash_block_size < init_args["scheduler_block_size"]
        )
        if not fine:
            original_init(self, *args, **kwargs)
            return
        # Upstream's __init__ forwards all of its arguments to the base
        # __init__, then sets the attributes below. Mirror that minus its
        # hash_block_size == block_size assert.
        base_init(self, **init_args)
        manager = self.single_type_managers[0]
        self.kv_cache_spec = kv_cache_config.kv_cache_groups[0].kv_cache_spec
        self.dcp_world_size = manager.dcp_world_size
        self.pcp_world_size = init_args["pcp_world_size"]
        self.block_size = manager.block_size
        self.hash_block_size = hash_block_size
        manager.use_eagle = 0 in self.drop_eagle_group_ids
        if not type(manager).supports_fine_grained_hash_lookup:
            raise ValueError(
                f"{type(manager).__name__} does not support prefix hits finer "
                "than its block; unset --prefix-match-unit."
            )
        if self.block_size % hash_block_size != 0:
            raise ValueError(
                f"prefix_match_unit={hash_block_size} must divide the DCP "
                f"manager block size {self.block_size}."
            )
        # EAGLE/MTP drops one hash unit (not a whole block) from each hit; it
        # must still cover the multi-module prefill lookahead.
        if self.drop_eagle_group_ids and hash_block_size < num_prefill_lookahead:
            raise ValueError(
                f"prefix_match_unit={hash_block_size} must be >= "
                f"num_speculative_tokens={num_prefill_lookahead}."
            )
        self.enable_partial_hash_hits = True
        # Lets cache_blocks' reachability mask and the partial-tail entry use
        # hash-unit boundaries.
        manager.cache_hit_alignment_tokens = hash_block_size

    @functools.wraps(original_find)
    def find_longest_cache_hit(self, block_hashes, max_cache_hit_length):
        if not self.enable_partial_hash_hits:
            return original_find(self, block_hashes, max_cache_hit_length)
        # Same as upstream but aligned to the hash unit, which switches
        # FullAttentionManager to its fine-grained probe; a hit ending inside
        # a block is then CoW-copied by the manager on allocation.
        hit_blocks, hit_length = self.single_type_managers[0].find_longest_cache_hit(
            block_hashes=block_hashes,
            max_length=max_cache_hit_length,
            kv_cache_group_ids=[0],
            block_pool=self.block_pool,
            kv_cache_spec=self.kv_cache_spec,
            drop_eagle_block=0 in self.drop_eagle_group_ids,
            alignment_tokens=self.hash_block_size,
            dcp_world_size=self.dcp_world_size,
            pcp_world_size=self.pcp_world_size,
        )
        return hit_blocks, hit_length, 0

    cls.__init__ = __init__
    cls.find_longest_cache_hit = find_longest_cache_hit
    cls._tpu_dcp_fine_prefix_patch = True
    logger.info("Applied TPU patch: DCP single-group fine-grained prefix hits.")


def _patch_vllm_merge_multimodal_embeddings() -> None:
    """Patch vLLM's _merge_multimodal_embeddings to use static indexing on TPU.

    PyTorch boolean indexing (inputs[mask] = values) internally lowers to
    `nonzero()` + `index_put_`, which creates dynamic coordinate shapes
    parameterized by the number of True entries. On TPU, this causes
    `tt_jit_index_put__nonzero` to recompile on every request with a different
    image token count (~15s compilation each). We install
    `merge_multimodal_embeddings`, which uses static indexing and `torch.where`
    instead, avoiding `nonzero` and the recompilation.
    """
    import sys

    import vllm.model_executor.models.utils as vllm_utils

    from vllm_torchtpu.models.vllm.multimodal_utils import merge_multimodal_embeddings

    if not getattr(vllm_utils, "_tpu_static_merge_mm_patch", False):
        orig_merge = vllm_utils._merge_multimodal_embeddings
        vllm_utils._original_merge_multimodal_embeddings = orig_merge
        vllm_utils._merge_multimodal_embeddings = merge_multimodal_embeddings
        vllm_utils._tpu_static_merge_mm_patch = True
        logger.info("Applied TPU patch: static _merge_multimodal_embeddings")

    # Re-run the sweep across imported model modules on every invocation so that
    # models imported after the first call also have their bindings updated.
    patched_fn = vllm_utils._merge_multimodal_embeddings
    for mod_name, mod in list(sys.modules.items()):
        if (
            mod_name.startswith("vllm.model_executor.models")
            and hasattr(mod, "_merge_multimodal_embeddings")
            and mod._merge_multimodal_embeddings is not patched_fn
        ):
            mod._merge_multimodal_embeddings = patched_fn


def _patch_vllm_reset_compile_wrapper() -> None:
    """Reset the compile wrapper on every decoder layer, not just the model.

    `support_torch_compile` makes each decorated module its own compile
    wrapper, so compiling per layer puts a wrapper on all 40+ layers. vLLM's
    `reset_compile_wrapper` only looks at the object it is handed and that
    object's `.model` attribute; finding no wrapper there, it returns and
    resets nothing.
    """
    import torch
    import vllm.compilation.wrapper as wrapper_mod
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper

    original_reset = wrapper_mod.reset_compile_wrapper
    if getattr(original_reset, "_tpu_reset_compile_wrapper_patch", False):
        return

    def reset_compile_wrapper_tpu(model: torch.nn.Module) -> None:
        if model is None:
            return
        if isinstance(model, TorchCompileWithNoGuardsWrapper):
            original_reset(model)
            return

        found_wrapper = False
        for m in model.modules():
            if isinstance(m, TorchCompileWithNoGuardsWrapper):
                found_wrapper = True
                original_reset(m)

        if not found_wrapper:
            original_reset(model)

    reset_compile_wrapper_tpu._tpu_reset_compile_wrapper_patch = True
    wrapper_mod.reset_compile_wrapper = reset_compile_wrapper_tpu
    logger.info(
        "Applied TPU patch: recursive reset_compile_wrapper for per-layer compilation."
    )


def _patch_vllm_piecewise_backend() -> None:
    """Pick the compiled token-count bucket from a tensor's leading dimension.

    A graph is compiled once per bucket of token counts, and vLLM decides
    which one a call needs by reading an argument that is a `SymInt`. A layer
    whose arguments are all tensors has no such argument, so vLLM assumes only
    one bucket was compiled and asserts when several were.
    """
    import torch
    from vllm.compilation import piecewise_backend as piecewise_backend_mod
    from vllm.compilation.piecewise_backend import PiecewiseBackend

    from vllm_torchtpu.compilation import shape_variants

    piecewise_backend_mod.create_concrete_args = shape_variants.create_concrete_args

    original_call = PiecewiseBackend.__call__
    if getattr(original_call, "_tpu_piecewise_backend_patch", False):
        return

    def patched_call(self, *args, **kwargs):
        if self.sym_shape_indices:
            if len(self.sym_shape_indices) == 1:
                runtime_shape = args[self.sym_shape_indices[0]]
            else:
                runtime_shape = max(args[i] for i in self.sym_shape_indices)
            range_entry = self._find_range_for_shape(runtime_shape)
            assert range_entry is not None, (
                f"Shape: {runtime_shape} out of considered ranges: "
                f"{self.compile_ranges}"
            )
        elif len(self.range_entries) > 1 or (
            self.compile_sizes and len(self.compile_sizes) > 1
        ):
            # Dynamic token count from tensor dimension 0
            first_tensor = next((x for x in args if isinstance(x, torch.Tensor)), None)
            if first_tensor is not None:
                runtime_shape = first_tensor.shape[0]
                range_entry = self._find_range_for_shape(runtime_shape)
                assert range_entry is not None, (
                    f"Shape: {runtime_shape} out of considered ranges: "
                    f"{self.compile_ranges}"
                )
            else:
                compiled_entries = [
                    re for re in self.range_entries.values() if re.compiled
                ]
                assert len(compiled_entries) == 1, (
                    f"Expected exactly one compiled range_entry for static shape "
                    f"compilation, but found {len(compiled_entries)}"
                )
                range_entry = compiled_entries[0]
        else:
            compiled_entries = [re for re in self.range_entries.values() if re.compiled]
            assert len(compiled_entries) == 1, (
                f"Expected exactly one compiled range_entry for static shape "
                f"compilation, but found {len(compiled_entries)}"
            )
            range_entry = compiled_entries[0]

        assert range_entry.compiled, (
            "All ranges should be compiled or loaded up front in "
            "PiecewiseBackend.__init__. "
            f"range_entry={range_entry.compile_range}"
        )
        return range_entry.runnable(*args, **kwargs)

    patched_call._tpu_piecewise_backend_patch = True
    PiecewiseBackend.__call__ = patched_call
    logger.info("Applied TPU patch: PiecewiseBackend tensor-dim-0 bucket dispatch.")


def _patch_vllm_compile_prefix_isolation() -> None:
    """Give each support_torch_compile'd instance its own cache identity.

    vLLM's shared `compile_prefix=""` is only safe when all instances of a
    class close over identically-shaped buffers; DSv4's KV cache overlay
    breaks that, and one layer's executable can be reused by another (XLA
    e0102). Keying on self.prefix is a no-op for shape-uniform models.
    """
    import itertools

    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper

    original_init = TorchCompileWithNoGuardsWrapper.__init__
    if getattr(original_init, "_tpu_compile_prefix_isolation_patch", False):
        return

    counter = itertools.count()

    def patched_init(self, compile_prefix: str = "", is_encoder: bool = False) -> None:
        if not compile_prefix and not is_encoder:
            prefix = getattr(self, "prefix", None)
            if prefix:
                compile_prefix = prefix
            else:
                # No self.prefix: fall back to a counter. Stable within a
                # process but not across restarts, so the cache won't persist.
                compile_prefix = f"_tpu_instance_{next(counter)}"
                logger.warning(
                    "compile_prefix isolation: %s has no self.prefix; using "
                    "non-deterministic fallback %s (its on-disk compile "
                    "cache will not persist across restarts).",
                    type(self).__name__,
                    compile_prefix,
                )
        original_init(self, compile_prefix=compile_prefix, is_encoder=is_encoder)

    patched_init._tpu_compile_prefix_isolation_patch = True
    TorchCompileWithNoGuardsWrapper.__init__ = patched_init
    logger.info(
        "Applied TPU patch: per-instance compile-artifact cache isolation "
        "(compile_prefix keyed off self.prefix)."
    )


def _patch_vllm_tpu_runner_validation() -> None:
    """Validate and default TPU runner capabilities on ``VllmConfig``.

    vLLM v0.33.0 disabled unrequested async scheduling and rejected V1-unsupported
    features for its V1 model runner; v0.34.0 removed V1 and both checks. On TPU:
    - ``VllmConfig.__post_init__`` disables unrequested async scheduling
      (``async_scheduling is None``) when ``_tpu_async_scheduling_incompatibility``
      reports an incompatible mode, before vLLM resolves the default to ``True``.
    - ``VllmConfig._validate_model_runner`` rejects what ``TPUModelRunner`` does
      not implement (``_validate_tpu_runner_features``).
    - ``VllmConfig._validate_adaptive_verification`` uses TPU's check
      (``validate_adaptive_verification_config``) instead of requiring full CUDA
      graphs.
    """
    from vllm.config.vllm import VllmConfig

    if getattr(VllmConfig, "_tpu_runner_validation_patch", False):
        return

    original_post_init = VllmConfig.__post_init__
    original_validate_runner = VllmConfig._validate_model_runner
    original_validate_adaptive = VllmConfig._validate_adaptive_verification

    def on_tpu(config) -> bool:
        device_config = getattr(config, "device_config", None)
        return device_config is not None and device_config.device_type == "tpu"

    def patched_post_init(self):
        if on_tpu(self) and self.scheduler_config.async_scheduling is None:
            from vllm_torchtpu.platforms.tpu_platform import (
                _tpu_async_scheduling_incompatibility,
            )

            incompat = _tpu_async_scheduling_incompatibility(self)
            if incompat is not None:
                logger.warning_once(
                    "Async scheduling is disabled because TPUModelRunner does "
                    "not support it with %s.",
                    incompat,
                )
                self.scheduler_config.async_scheduling = False
        original_post_init(self)

    def patched_validate_runner(self):
        original_validate_runner(self)
        if on_tpu(self):
            from vllm_torchtpu.platforms.tpu_platform import (
                _validate_tpu_runner_features,
            )

            _validate_tpu_runner_features(self)

    def patched_validate_adaptive(self):
        if not on_tpu(self):
            return original_validate_adaptive(self)
        from vllm_torchtpu.spec_decode.adaptive_verification import (
            validate_adaptive_verification_config,
        )

        validate_adaptive_verification_config(self)

    VllmConfig.__post_init__ = patched_post_init
    VllmConfig._validate_model_runner = patched_validate_runner
    VllmConfig._validate_adaptive_verification = patched_validate_adaptive
    VllmConfig._tpu_runner_validation_patch = True
    logger.info("Applied TPU patch: validate the model runner on TPU.")


if "proxy" in envs.JAX_PLATFORMS:
    logger.info("Running vLLM on TPU via Pathways proxy.")
    # Must run pathwaysutils.initialize() before any JAX operations
    try:
        import traceback

        import pathwaysutils
        import vllm
        from vllm.platforms import (
            resolve_current_platform_cls_qualname,
            resolve_obj_by_qualname,
        )

        pathwaysutils.initialize()
        logger.info("Module pathwaysutils is imported.")

        # Pathways requires eager resolution of vllm.current_platform instead of
        # lazy resolution in the normal code path. Since this part involves
        # global topology discovery across multiple hosts, the platform
        # resolution must happen before other components are loaded.
        logger.info("Eagerly resolving vLLM current_platform for Pathways.")
        platform_cls_qualname = resolve_current_platform_cls_qualname()
        resolved_platform_instance = resolve_obj_by_qualname(platform_cls_qualname)()
        vllm.platforms._current_platform = resolved_platform_instance
        vllm.platforms._init_trace = "".join(traceback.format_stack())
        logger.info(
            "vLLM platform resolved to: %s",
            resolved_platform_instance.__class__.__name__,
        )

    except Exception as e:
        logger.error(
            "Error occurred while importing pathwaysutils or logging TPU info: %s", e
        )


def _patch_vllm_abort_on_preemption() -> None:
    from vllm_torchtpu.core.abort_on_preemption import patch_scheduler_init

    patch_scheduler_init()


def _patch_vllm_raiden_pd_completion() -> None:
    from vllm_torchtpu.core.raiden_pd import patch_scheduler_init

    patch_scheduler_init()


def _patch_vllm_same_step_prefix_hits() -> None:
    """Keep prefix-cache hits off blocks the current step has not written.

    vLLM publishes a block's hash when the block is allocated, before the
    forward that fills it runs, so a request admitted later in the same
    `schedule()` can hit a block an earlier request fills in that very step.
    GPU attention writes the whole batch's KV before any request reads it,
    which makes that hit safe there. The TPU ragged paged attention kernel
    writes each sequence's new KV as it walks the batch instead: a sequence
    ordered before the one filling the block DMAs the block from HBM
    unwritten and attends over stale KV. Identical prompts admitted together
    (n > 1 sampling, a repeated prompt) then decode garbage.

    Blocks hashed during the current step therefore count as misses, and a
    request that would have hit one recomputes that prefix itself. From the
    next step on they hit normally: the worker runs the steps' forwards in
    order, so the step that fills a block has run before any later step reads
    it, with or without async scheduling. That relies on blocks being hashed
    only in the step whose forward fills them, which is what `allocate_slots`
    does: it caches up to the tokens computed so far plus this step's new
    tokens, never caches lookahead slots, and defers anything filled later
    under `delay_cache_blocks`.

    The set is cleared at `KVCacheManager.new_step_starts`, which
    `Scheduler.schedule` calls once per step before any lookup or allocation,
    and which an engine driving `KVCacheManager` directly calls each step too.

    vLLM's routed-experts connector also calls `get_cached_block`, through
    `AuxOutputSchedulerConnector._gpu_cached`, but it asks a different
    question: whether a block is still in the KV cache. When a request
    finishes, the connector keeps the routing of every block that is, so later
    prefix hits can read it. The blocks the request's last step hashed are in
    the cache and later steps hit them, so that lookup skips the set.
    Otherwise their routing could be evicted while their KV stays cached, and
    a later hit would fail with `BlockObjectStoreError`.
    """
    import functools

    from vllm.distributed.aux_output_connector.connector import (
        AuxOutputSchedulerConnector,
    )
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    if getattr(BlockPool.get_cached_block, "_tpu_same_step_prefix_hit_patch", False):
        return

    original_insert_block_hash = BlockPool._insert_block_hash
    original_get_cached_block = BlockPool.get_cached_block
    original_new_step_starts = KVCacheManager.new_step_starts
    original_gpu_cached = AuxOutputSchedulerConnector._gpu_cached

    def unwritten_block_ids(pool) -> set[int]:
        return pool.__dict__.setdefault("_tpu_unwritten_block_ids", set())

    # Every path that makes a block hittable (full blocks, partial blocks,
    # re-pointed hashes) goes through here.
    @functools.wraps(original_insert_block_hash)
    def _insert_block_hash(self, block_hash_with_group_id, block, num_tokens):
        original_insert_block_hash(self, block_hash_with_group_id, block, num_tokens)
        unwritten_block_ids(self).add(block.block_id)

    @functools.wraps(original_get_cached_block)
    def get_cached_block(self, block_hash, kv_cache_group_ids):
        blocks = original_get_cached_block(self, block_hash, kv_cache_group_ids)
        unwritten = self.__dict__.get("_tpu_unwritten_block_ids")
        if (
            blocks
            and unwritten
            and any(block.block_id in unwritten for block in blocks)
        ):
            return None
        return blocks

    @functools.wraps(original_new_step_starts)
    def new_step_starts(self, *args, **kwargs):
        unwritten_block_ids(self.block_pool).clear()
        return original_new_step_starts(self, *args, **kwargs)

    # The connector asks whether a block is still cached, so the set is taken
    # out of the pool for the call and the filter lets every block through.
    # Upstream's lookup still runs on the pool's own `get_cached_block`.
    @functools.wraps(original_gpu_cached)
    def _gpu_cached(self, block_hash):
        pool_state = self._manager.block_pool.__dict__
        unwritten = pool_state.pop("_tpu_unwritten_block_ids", None)
        try:
            return original_gpu_cached(self, block_hash)
        finally:
            if unwritten is not None:
                pool_state["_tpu_unwritten_block_ids"] = unwritten

    for wrapper in (_insert_block_hash, get_cached_block, new_step_starts, _gpu_cached):
        wrapper._tpu_same_step_prefix_hit_patch = True
    BlockPool._insert_block_hash = _insert_block_hash
    BlockPool.get_cached_block = get_cached_block
    KVCacheManager.new_step_starts = new_step_starts
    AuxOutputSchedulerConnector._gpu_cached = _gpu_cached
    logger.info(
        "Applied TPU patch: no prefix-cache hits on blocks the "
        "current step has not written."
    )


def _patch_vllm_vocab_parallel_embedding() -> None:
    """Register shard index bounds as module buffers in VocabParallelEmbedding.

    Prevents TorchTPU from baking rank-specific integer literals into the MLIR
    graph as scalar constants, ensuring identical CompilationCacheKeys across
    all TP ranks.

    Also where TPU_DP_VOCAB_PARALLEL takes effect: stock embeddings and lm_heads
    built without a parallel group of their own shard over every DP x TP rank
    instead of the TP group (layers/adapter/dp_vocab_parallel.py).
    """
    import inspect

    import torch
    import vllm.model_executor.layers.vocab_parallel_embedding as vpe

    from vllm_torchtpu.layers.adapter import dp_vocab_parallel

    if getattr(
        vpe.VocabParallelEmbedding, "_tpu_vocab_parallel_embedding_patch", False
    ):
        return

    original_init = vpe.VocabParallelEmbedding.__init__
    init_signature = inspect.signature(original_init)

    def patched_init(self, *args, **kwargs):
        dp_vocab_group = None
        # Only the stock classes, whose forward and logits path the DP-vocab
        # module replaces; a subclass may run its own.
        if envs.TPU_DP_VOCAB_PARALLEL and type(self) in (
            vpe.VocabParallelEmbedding,
            vpe.ParallelLMHead,
        ):
            call = init_signature.bind(self, *args, **kwargs)
            call.apply_defaults()
            arg = call.arguments
            if (
                arg["parallel_group"] is None
                and not arg["disable_tp"]
                and arg["reduce_results"]
            ):
                dp_vocab_group = dp_vocab_parallel.group_for_new_layer(
                    arg["num_embeddings"],
                    arg["org_num_embeddings"],
                    arg["padding_size"],
                )
            if dp_vocab_group is not None:
                kwargs["parallel_group"] = dp_vocab_group
        original_init(self, *args, **kwargs)
        if dp_vocab_group is not None:
            setattr(self, dp_vocab_parallel.DP_VOCAB_ATTR, True)
        if not hasattr(self, "org_vocab_start_index"):
            self.register_buffer(
                "org_vocab_start_index",
                torch.tensor(
                    self.shard_indices.org_vocab_start_index, dtype=torch.int64
                ),
                persistent=False,
            )
            self.register_buffer(
                "org_vocab_end_index",
                torch.tensor(self.shard_indices.org_vocab_end_index, dtype=torch.int64),
                persistent=False,
            )
            self.register_buffer(
                "num_org_vocab_padding",
                torch.tensor(
                    self.shard_indices.num_org_vocab_padding, dtype=torch.int64
                ),
                persistent=False,
            )
            self.register_buffer(
                "added_vocab_start_index",
                torch.tensor(
                    self.shard_indices.added_vocab_start_index, dtype=torch.int64
                ),
                persistent=False,
            )
            self.register_buffer(
                "added_vocab_end_index",
                torch.tensor(
                    self.shard_indices.added_vocab_end_index, dtype=torch.int64
                ),
                persistent=False,
            )

    def patched_forward(self, input_):
        if getattr(self, dp_vocab_parallel.DP_VOCAB_ATTR, False):
            return dp_vocab_parallel.embedding_forward(self, input_)
        input_mask = None
        if self.tp_size > 1:
            masked_input, input_mask = vpe.get_masked_input_and_mask(
                input_,
                getattr(
                    self,
                    "org_vocab_start_index",
                    self.shard_indices.org_vocab_start_index,
                ),
                getattr(
                    self, "org_vocab_end_index", self.shard_indices.org_vocab_end_index
                ),
                getattr(
                    self,
                    "num_org_vocab_padding",
                    self.shard_indices.num_org_vocab_padding,
                ),
                getattr(
                    self,
                    "added_vocab_start_index",
                    self.shard_indices.added_vocab_start_index,
                ),
                getattr(
                    self,
                    "added_vocab_end_index",
                    self.shard_indices.added_vocab_end_index,
                ),
            )
        else:
            masked_input = input_
        output_parallel = self.quant_method.embedding(self, masked_input.long())
        if self.tp_size > 1:
            assert input_mask is not None
            output_parallel.masked_fill_(input_mask.unsqueeze(-1), 0)
            from vllm.distributed import tensor_model_parallel_all_reduce

            return tensor_model_parallel_all_reduce(output_parallel)
        return output_parallel

    def patched_get_masked_input_and_mask(
        input_: torch.Tensor,
        org_vocab_start_index: int | torch.Tensor,
        org_vocab_end_index: int | torch.Tensor,
        num_org_vocab_padding: int | torch.Tensor,
        added_vocab_start_index: int | torch.Tensor,
        added_vocab_end_index: int | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = input_.device
        dtype = input_.dtype

        def _to_tensor(val: int | torch.Tensor) -> torch.Tensor:
            if isinstance(val, torch.Tensor):
                return val.to(device=device)
            return torch.tensor(val, dtype=dtype, device=device)

        start = _to_tensor(org_vocab_start_index)
        end = _to_tensor(org_vocab_end_index)
        num_padding = _to_tensor(num_org_vocab_padding)
        added_start = _to_tensor(added_vocab_start_index)
        added_end = _to_tensor(added_vocab_end_index)

        org_vocab_mask = (input_ >= start) & (input_ < end)
        added_vocab_mask = (input_ >= added_start) & (input_ < added_end)
        added_offset = added_start - (end - start) - num_padding
        valid_offset = (start * org_vocab_mask) + (added_offset * added_vocab_mask)
        vocab_mask = org_vocab_mask | added_vocab_mask
        input_ = vocab_mask * (input_ - valid_offset)
        return input_, ~vocab_mask

    vpe.get_masked_input_and_mask = patched_get_masked_input_and_mask
    vpe.VocabParallelEmbedding.__init__ = patched_init
    vpe.VocabParallelEmbedding.forward = patched_forward
    vpe.VocabParallelEmbedding._tpu_vocab_parallel_embedding_patch = True
    logger.info(
        "Applied TPU patch: register shard index bounds as buffers in "
        "VocabParallelEmbedding"
    )


def _patch_vllm_xgrammar_jump_spec() -> None:
    """In-process xgrammar jump-forward drafts and batched spec bitmask fill.

    Proposes draft tokens inside the EngineCore scheduler
    (`Scheduler.update_draft_token_ids`), with no IPC to a drafter: the
    grammar's forced continuation from
    `xgrammar.GrammarMatcher.find_jump_forward_string()`, extended from an
    n-gram suffix cache of completed responses (TPU_XGRAMMAR_SUFFIX_TRIE) when
    the forced part is shorter than K. Used with `--speculative-config
    method=ngram`; the target model verifies every draft, so greedy output is
    unchanged. Also fills the speculative grammar bitmask with
    `xgrammar.BatchGrammarMatcher(max_threads=4)`.
    """
    if not envs.TPU_XGRAMMAR_JUMP_SPEC:
        return
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.structured_output import StructuredOutputManager

    if getattr(Scheduler, "_tpu_xgrammar_jump_spec_patch", False):
        return

    orig_update = Scheduler.update_draft_token_ids

    def _patched_update_draft_token_ids(self, draft_token_ids):
        if not envs.TPU_XGRAMMAR_JUMP_SPEC:
            return orig_update(self, draft_token_ids)
        proposer = getattr(self, "_tpu_xgrammar_jump_proposer", None)
        if proposer is None:
            from vllm.tokenizers import cached_tokenizer_from_config

            from vllm_torchtpu.structured_decoding.xgrammar_jump import (
                XgrammarJumpSpecProposer,
            )

            tok = cached_tokenizer_from_config(self.vllm_config.model_config)
            max_k = self.vllm_config.num_speculative_tokens
            proposer = XgrammarJumpSpecProposer(
                encode_fn=lambda s: tok.encode(s, add_special_tokens=False),
                decode_token_fn=lambda tid: tok.decode([tid]),
                eos_token_id=getattr(tok, "eos_token_id", None),
                max_spec_tokens=max_k,
                enable_suffix_fallback=bool(envs.TPU_XGRAMMAR_SUFFIX_TRIE),
                suffix_expected_dp=bool(envs.TPU_XGRAMMAR_SUFFIX_EXPECTED_DP),
                suffix_per_schema=bool(envs.TPU_XGRAMMAR_SUFFIX_PER_SCHEMA),
                suffix_max_ngram=int(envs.TPU_XGRAMMAR_SUFFIX_MAX_NGRAM),
                suffix_min_prob=float(envs.TPU_XGRAMMAR_SUFFIX_MIN_PROB),
                suffix_min_count=int(envs.TPU_XGRAMMAR_SUFFIX_MIN_COUNT),
                suffix_max_cached_responses=int(envs.TPU_XGRAMMAR_SUFFIX_CACHE_SIZE),
            )
            self._tpu_xgrammar_jump_proposer = proposer

        max_k = self.vllm_config.num_speculative_tokens
        step_k = max_k
        if envs.TPU_XGRAMMAR_ADAPTIVE_K:
            n_running = len(self.running)
            if n_running > 0:
                decode_cap = int(envs.TPU_FP8_LINEAR_W8A16_MAX_ROWS or 256)
                m256_max_dq = int(envs.TPU_RPAD_M256_MAX_DQ or 0)
                has_pending_prefill = any(
                    getattr(r, "is_prefill_chunk", False)
                    or getattr(r, "num_computed_tokens", 0)
                    < getattr(r, "num_prompt_tokens", 0)
                    for r in self.running
                )
                if n_running <= 16 and not has_pending_prefill:
                    # Low-concurrency pure decode: fit inside M<=128, so
                    # 12 reqs -> K=9 (120<=128), 13..14 -> K=8, 15..16 -> K=7.
                    target_cap = min(128, decode_cap)
                    step_k = min(max_k, max(1, (target_cap // n_running) - 1))
                else:
                    step_k = min(max_k, max(1, (decode_cap // n_running) - 1))
                    if m256_max_dq > 1:
                        step_k = min(step_k, m256_max_dq - 1)
        for req_id in draft_token_ids.req_ids:
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                continue
            if request.is_prefill_chunk:
                request.spec_token_ids = []
                continue
            if not request.use_structured_output:
                request.spec_token_ids = []
                continue
            sreq = request.structured_output_request
            grammar = sreq.grammar if sreq is not None else None
            matcher = getattr(grammar, "matcher", None)
            if matcher is None:
                request.spec_token_ids = []
                continue
            rem = (
                request.max_tokens - len(request.output_token_ids) - 1
                if request.max_tokens is not None
                else step_k
            )
            budget = min(step_k, max(0, rem))
            if budget <= 0:
                request.spec_token_ids = []
                continue
            schema_key = None
            if proposer.suffix_per_schema and sreq is not None:
                try:
                    schema_key = sreq.structured_output_key
                except Exception:
                    schema_key = None
            assert grammar is not None
            request.spec_token_ids = proposer.propose_for_request(
                matcher,
                grammar.validate_tokens,
                request.output_token_ids,
                budget=budget,
                schema_key=schema_key,
            )

    Scheduler.update_draft_token_ids = _patched_update_draft_token_ids
    Scheduler._tpu_xgrammar_jump_spec_patch = True

    if envs.TPU_XGRAMMAR_SUFFIX_TRIE:
        orig_update_from_output = Scheduler.update_from_output

        def _patched_update_from_output(self, scheduler_output, model_runner_output):
            active = None
            proposer = getattr(self, "_tpu_xgrammar_jump_proposer", None)
            if proposer is not None:
                sched_toks = getattr(scheduler_output, "num_scheduled_tokens", None)
                if sched_toks:
                    active = [
                        req
                        for rid in sched_toks
                        if (req := self.requests.get(rid)) is not None
                        and not req.is_finished()
                    ]
            outputs = orig_update_from_output(
                self, scheduler_output, model_runner_output
            )
            if active and proposer is not None:
                for req in active:
                    if req.is_finished() and req.output_token_ids:
                        skey = None
                        if proposer.suffix_per_schema:
                            sreq = getattr(req, "structured_output_request", None)
                            if sreq is not None:
                                try:
                                    skey = sreq.structured_output_key
                                except Exception:
                                    skey = None
                        pending = getattr(self, "_tpu_pending_completed", None)
                        if pending is None:
                            pending = []
                            self._tpu_pending_completed = pending
                        pending.append((tuple(req.output_token_ids), skey))
            return outputs

        Scheduler.update_from_output = _patched_update_from_output

    from vllm.v1.engine.core import EngineCore
    from vllm.v1.outputs import DraftTokenIds

    orig_post_step = EngineCore.post_step

    def _patched_post_step(self, model_executed: bool) -> None:
        if (
            envs.TPU_XGRAMMAR_JUMP_SPEC
            and getattr(self, "check_for_draft_tokens", False)
            and not getattr(self, "async_scheduling", False)
            and model_executed
        ):
            self.scheduler.update_draft_token_ids(
                DraftTokenIds([r.request_id for r in self.scheduler.running], [])
            )
            return
        return orig_post_step(self, model_executed)

    EngineCore.post_step = _patched_post_step

    orig_grammar_bitmask = StructuredOutputManager.grammar_bitmask

    def _patched_grammar_bitmask(
        self,
        requests,
        structured_output_request_ids,
        scheduled_spec_decode_tokens,
    ):
        if (
            not envs.TPU_XGRAMMAR_JUMP_SPEC
            or not structured_output_request_ids
            or self.vllm_config.num_speculative_tokens <= 0
            or self.vllm_config.model_config.is_diffusion
        ):
            return orig_grammar_bitmask(
                self,
                requests,
                structured_output_request_ids,
                scheduled_spec_decode_tokens,
            )

        max_num_spec_tokens = self.vllm_config.num_speculative_tokens
        mask_stride = max_num_spec_tokens + 1
        if self._grammar_bitmask is None:
            assert self.backend is not None
            max_batch_size = self.vllm_config.scheduler_config.max_num_seqs
            self._grammar_bitmask = self.backend.allocate_token_bitmask(
                max_batch_size * mask_stride
            )

        matchers = []
        draft_tokens_list = []
        row_offsets = []
        for idx, req_id in enumerate(structured_output_request_ids):
            request = requests[req_id]
            sreq = request.structured_output_request
            grammar = sreq.grammar if sreq is not None else None
            matcher = getattr(grammar, "matcher", None)
            if matcher is None:
                return orig_grammar_bitmask(
                    self,
                    requests,
                    structured_output_request_ids,
                    scheduled_spec_decode_tokens,
                )
            req_tokens = scheduled_spec_decode_tokens.get(req_id, ())
            if any(t == -1 for t in req_tokens):
                return orig_grammar_bitmask(
                    self,
                    requests,
                    structured_output_request_ids,
                    scheduled_spec_decode_tokens,
                )
            grammar_start, constraint_start = self._get_constraint_bounds(
                request, req_tokens
            )
            if grammar_start != 0 or constraint_start != 0:
                return orig_grammar_bitmask(
                    self,
                    requests,
                    structured_output_request_ids,
                    scheduled_spec_decode_tokens,
                )
            matchers.append(matcher)
            draft_tokens_list.append(req_tokens)
            row_offsets.append(idx * mask_stride)

        batch_matcher = getattr(self, "_tpu_batch_matcher", None)
        if batch_matcher is None:
            try:
                # pyrefly: ignore[missing-import]
                import xgrammar as xgr

                batch_matcher = xgr.BatchGrammarMatcher(max_threads=20)
            except Exception:
                batch_matcher = False
            self._tpu_batch_matcher = batch_matcher

        from vllm_torchtpu.structured_decoding.xgrammar_jump import (
            fill_spec_bitmasks_batched,
        )

        fill_spec_bitmasks_batched(
            matchers,
            draft_tokens_list,
            self._grammar_bitmask,
            row_offsets,
            batch_matcher=batch_matcher if batch_matcher is not False else None,
            batch_threshold=8,
        )
        bitmask_tensor = self._grammar_bitmask
        num_masks = len(structured_output_request_ids) * mask_stride
        if num_masks < bitmask_tensor.shape[0]:
            bitmask_tensor = bitmask_tensor[:num_masks]
        return bitmask_tensor.numpy()

    StructuredOutputManager.grammar_bitmask = _patched_grammar_bitmask

    from vllm.v1.engine import EngineCoreRequestType as _ECRType
    import time as _t_ec

    def _drain_add_requests(self, max_items: int = 32) -> bool:
        """Drain ready ADD requests into scheduler.waiting; return False if non-ADD seen."""
        iq = getattr(self, "input_queue", None)
        if iq is None or not hasattr(self, "_handle_client_request"):
            return False
        deferred = getattr(self, "_deferred_inputs", None)
        drained = 0
        while drained < max_items and not iq.empty():
            try:
                req_type, req_payload = iq.get_nowait()
            except Exception:
                break
            if req_type == _ECRType.ADD:
                self._handle_client_request(req_type, req_payload)
            elif deferred is not None:
                deferred.append((req_type, req_payload))
                return False
            else:
                self._handle_client_request(req_type, req_payload)
            drained += 1
        return True

    def _patched_step(self):
        if not self.scheduler.has_requests():
            return {}, False
        scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
        future = self.model_executor.execute_model(scheduler_output, non_block=True)
        grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)

        with (
            self.capture_iteration_details(scheduler_output) as iteration_details,
            self.log_error_detail(scheduler_output),
        ):
            model_output = self._wait_for_output(future)
            if model_output is None:
                sample_future = self.model_executor.sample_tokens(
                    grammar_output, non_block=True
                )
                # TPU is executing (~45-220ms). Overlap ALL EngineCore housekeeping:
                # 1. Drain deferred suffix-trie completions.
                pending = getattr(self.scheduler, "_tpu_pending_completed", None)
                if pending:
                    proposer = getattr(
                        self.scheduler, "_tpu_xgrammar_jump_proposer", None
                    )
                    if proposer is not None:
                        for tok_ids, skey in pending:
                            proposer.record_completed(tok_ids, schema_key=skey)
                    pending.clear()
                # 2. Continuously drain incoming ADD requests until TPU completes,
                #    using FutureWrapper.poll() + wait_briefly(iq.queue) for 0ms wakeup!
                iq = getattr(self, "input_queue", None)
                can_poll = (
                    hasattr(sample_future, "poll")
                    and hasattr(sample_future, "wait_briefly")
                    and iq is not None
                    and hasattr(iq, "queue")
                )
                if can_poll:
                    keep_draining = True
                    while not sample_future.poll():
                        if keep_draining and not iq.empty():
                            keep_draining = _drain_add_requests(self, 16)
                        if not keep_draining:
                            break
                        sample_future.wait_briefly(
                            iq.queue, _t_ec.monotonic() + 0.05
                        )
                else:
                    _drain_add_requests(self, 16)
                model_output = sample_future.result()

        self._process_aborts_queue()
        engine_core_outputs = self.scheduler.update_from_output(
            scheduler_output, model_output
        )
        self._attach_iteration_details(engine_core_outputs, iteration_details)
        self._attach_weight_version(engine_core_outputs)
        return engine_core_outputs, scheduler_output.total_num_scheduled_tokens > 0

    EngineCore.step = _patched_step

    logger.info(
        "Applied TPU patch: zero-IPC xgrammar jump-forward speculative decoding "
        "+ batched speculative bitmask fill + overlapped EngineCore housekeeping (TPU_XGRAMMAR_JUMP_SPEC=1)."
    )


def _patch_vllm_dp_prefill_lb() -> None:
    """Prefill-backlog-aware DP routing wrapper on DPLBAsyncMPClient.

    Wraps `DPLBAsyncMPClient.get_core_engine_for_request` and, during engine
    selection only (restored in `finally`), adds a penalty to each engine's
    running count in `lb_engines`: twice its outstanding long-prefill backlog
    (prompts >= 1024 tokens or multimodal), plus a superlinear term once its
    estimated KV usage exceeds 80%. Keeps back-to-back long video prefills
    from piling onto one DP replica.
    """
    if not envs.TPU_DP_PREFILL_LB:
        return
    from collections import Counter

    from vllm.v1.engine.core_client import DPLBAsyncMPClient

    if getattr(DPLBAsyncMPClient, "_tpu_dp_prefill_lb_patch", False):
        return

    orig_get_engine = DPLBAsyncMPClient.get_core_engine_for_request
    orig_process = DPLBAsyncMPClient.process_engine_outputs

    def _patched_get_core_engine_for_request(self, request):
        prefill_reqs = getattr(self, "_tpu_prefill_reqs", None)
        if prefill_reqs is None:
            prefill_reqs = {}
            self._tpu_prefill_reqs = prefill_reqs
            self._tpu_engine_prefill = Counter()
        engine_prefill = self._tpu_engine_prefill

        lb_engines = getattr(self, "lb_engines", None)
        bonuses: list[int] | None = None
        if lb_engines and len(lb_engines) == len(self.core_engines):
            client_count = getattr(self, "client_count", 1)
            engine_inflight = getattr(self, "engine_inflight", None)
            bonuses = []
            for idx, eng in enumerate(self.core_engines):
                entry = lb_engines[idx]
                waiting = entry[0]
                running = entry[1]
                prefill_backlog = client_count * engine_prefill[eng]
                bonus = int(prefill_backlog * 2)
                if len(entry) >= 3:
                    kv_usage = float(entry[2])
                    if kv_usage > 0.0:
                        inflight_est = (
                            client_count * engine_inflight.get(eng, 0)
                            if engine_inflight is not None
                            else 0
                        )
                        eff_reqs = max(inflight_est, waiting + running)
                        est_kv = (
                            kv_usage * (eff_reqs / running) if running > 0 else kv_usage
                        )
                        if est_kv > 0.80:
                            excess = est_kv - 0.80
                            bonus += int(excess * 100.0 + (excess * excess) * 1600.0)
                bonuses.append(bonus)
                entry[1] = running + bonus
        try:
            chosen_engine = orig_get_engine(self, request)
        finally:
            if bonuses is not None and lb_engines is not None:
                for idx, bonus in enumerate(bonuses):
                    lb_engines[idx][1] -= bonus

        req_id = getattr(request, "request_id", None)
        if req_id is not None and req_id not in prefill_reqs:
            prompt_ids = getattr(request, "prompt_token_ids", None)
            prompt_len = len(prompt_ids) if prompt_ids is not None else 0
            if prompt_len >= 1024 or bool(getattr(request, "mm_features", None)):
                prefill_reqs[req_id] = chosen_engine
                engine_prefill[chosen_engine] += 1
        return chosen_engine

    @staticmethod
    async def _patched_process_engine_outputs(self, outputs):
        prefill_reqs = getattr(self, "_tpu_prefill_reqs", None)
        if prefill_reqs:
            engine_prefill = self._tpu_engine_prefill
            for out in getattr(outputs, "outputs", None) or ():
                if (eng := prefill_reqs.pop(out.request_id, None)) is not None:
                    engine_prefill[eng] -= 1
            for req_id in getattr(outputs, "finished_requests", None) or ():
                if (eng := prefill_reqs.pop(req_id, None)) is not None:
                    engine_prefill[eng] -= 1
        await orig_process(self, outputs)

    DPLBAsyncMPClient.get_core_engine_for_request = _patched_get_core_engine_for_request
    DPLBAsyncMPClient.process_engine_outputs = _patched_process_engine_outputs
    DPLBAsyncMPClient._tpu_dp_prefill_lb_patch = True
    logger.info(
        "Applied TPU patch: prefill-backlog-aware DP load balancer "
        "(TPU_DP_PREFILL_LB=1)."
    )
