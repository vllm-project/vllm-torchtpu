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
from vllm_torchtpu.offload import tier_x2_sidecar as _tier_x2_sidecar

logger = init_logger(__name__)

# TIER-X2 sidecars (the global registry on the prefill pod, the host store nodes on the decode
# pod): inert unless the pod's environment names them (Q38X2_REGISTRY_PORT / Q38X2_NODES).
_tier_x2_sidecar.maybe_start()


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
        block_pool = getattr(self.kv_cache_manager, "block_pool", None)
        null_block = getattr(block_pool, "null_block", None)
        null_block_id = getattr(null_block, "block_id", 0)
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

    original_handle = getattr(Scheduler, "_handle_invalid_blocks", None)
    if original_handle is not None:

        @wraps(original_handle)
        def _hybrid_handle_invalid_blocks(
            self,
            invalid_block_ids: set[int],
            num_scheduled_tokens: dict[str, int],
        ) -> set[str]:
            if len(self.kv_cache_config.kv_cache_groups) <= 1:
                return original_handle(
                    self, invalid_block_ids, num_scheduled_tokens
                )

            recompute = getattr(self, "recompute_kv_load_failures", True)
            should_fail = not recompute
            waiting_pool = getattr(self, "kv_holding_waiting", None)
            if waiting_pool is None:
                waiting_pool = getattr(self, "waiting", ())
            async_load_reqs = [
                req
                for req in waiting_pool
                if getattr(getattr(req, "status", None), "name", None)
                == "WAITING_FOR_REMOTE_KVS"
            ]
            async_failed_req_ids, num_failed_tokens, _ = (
                self._update_requests_with_invalid_blocks(
                    async_load_reqs,
                    invalid_block_ids,
                    num_scheduled_tokens,
                    evict_blocks=False,
                )
            )
            running_reqs = getattr(self, "running", ())
            sync_failed_req_ids, sync_failed_tokens, _ = (
                self._update_requests_with_invalid_blocks(
                    running_reqs,
                    invalid_block_ids,
                    num_scheduled_tokens,
                    evict_blocks=False,
                )
            )
            total_failed_requests = len(async_failed_req_ids) + len(
                sync_failed_req_ids
            )
            total_failed_tokens = num_failed_tokens + sync_failed_tokens
            if not total_failed_requests:
                return set()
            if should_fail:
                all_failed_req_ids = async_failed_req_ids | sync_failed_req_ids
                logger.error(
                    "Failing %d request(s) due to hybrid KV load failure "
                    "(failure_policy=fail, %d tokens affected). Request IDs: %s",
                    total_failed_requests,
                    total_failed_tokens,
                    all_failed_req_ids,
                )
                return all_failed_req_ids
            logger.warning(
                "Recovered from hybrid KV load failure: "
                "%d request(s) rescheduled (%d tokens affected).",
                total_failed_requests,
                total_failed_tokens,
            )
            failed_recving_set = getattr(self, "failed_recving_kv_req_ids", None)
            if failed_recving_set is not None:
                failed_recving_set |= async_failed_req_ids
            return sync_failed_req_ids

        Scheduler._handle_invalid_blocks = _hybrid_handle_invalid_blocks

    Scheduler._tpu_hybrid_kv_load_failure_patch = True
    logger.info(
        "Applied TPU patch: hybrid KV cache load failure recovery (vLLM #50388 + _handle_invalid_blocks)."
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
        from vllm_torchtpu.distributed.pcp import pcp_splits_tokens

        physical_cache_config = self.cache_config
        if physical_cache_config.block_size == self.block_size or (
            # Partial hash hits (QSA DCP fine prefix): Mamba states are
            # reusable at every physical block, the hash unit.
            self.kv_cache_manager.coordinator.enable_partial_hash_hits
            and self.hash_block_size == physical_cache_config.block_size
        ):
            return original_split(self, *args, **kwargs)

        scheduler_cache_config = copy.copy(physical_cache_config)
        scheduler_cache_config.block_size = self.block_size
        # schedule() calls this method synchronously on the EngineCore thread,
        # and the upstream implementation contains no callback or await point.
        self.cache_config = scheduler_cache_config
        try:
            aligned = original_split(self, *args, **kwargs)
        finally:
            self.cache_config = physical_cache_config
        if aligned > 0 or pcp_splits_tokens(self.vllm_config):
            return aligned
        # A model that keeps whole steps under PCP (qwen4_exp) still prefers
        # the logical block: a prefix hit stops at a multiple of its split
        # main KV's block, so a Mamba state cached between two of them is
        # never reusable (PP4 x PCP2: prefill hit rate 38% against PP8's 81%,
        # j-9284a969-2e73-45d2-972f). Where that would clip the chunk to zero
        # tokens, fall back to the physical block rather than stall.
        return original_split(self, *args, **kwargs)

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

    ``VllmConfig.compute_hash()`` unconditionally folds
    ``json.dumps(additional_config)`` into its result, and that hash feeds both
    the AOT compile cache key (``caching.aot_compile_hash_factors``) and the
    piecewise cache dir (``backends.py``). The phased profiler is configured
    through ``additional_config``, so a per-run trace directory would force a
    full recompile on every server start. Upstream takes the same care in
    ``ProfilerConfig.compute_hash()`` ("this config will not affect the
    computation graph"); this is the equivalent carve-out for the plugin-owned
    keys, mirroring ``_TPU_COMPILE_ENV_IGNORED`` for env vars.
    """
    import copy

    from vllm.config import VllmConfig

    from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS

    if getattr(VllmConfig, "_tpu_additional_config_hash_patch", False):
        return

    original = VllmConfig.compute_hash

    def compute_hash(self, *args, **kwargs) -> str:
        additional_config = self.additional_config
        if not isinstance(additional_config, dict):
            return original(self, *args, **kwargs)
        filtered = {
            key: value
            for key, value in additional_config.items()
            if key not in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
        }
        if filtered == additional_config:
            return original(self, *args, **kwargs)
        # Hash a shallow copy with the filtered dict rather than mutating the
        # live config: compute_hash() may run while other code holds the same
        # VllmConfig, and a shallow copy shares every sub-config by reference
        # (cheap, no re-validation -- __post_init__ is not re-run) while giving
        # compute_hash its own additional_config to read.
        proxy = copy.copy(self)
        proxy.additional_config = filtered
        return original(proxy, *args, **kwargs)

    VllmConfig._tpu_upstream_compute_hash = original
    VllmConfig.compute_hash = compute_hash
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
    slowest single range instead of the sum over ranges.

    Off, the default, each rank compiles every range itself, starting on a
    different one, and the ranks share only through the Tier-2 cache.
    """
    import os
    from collections import deque

    from vllm.compilation.piecewise_backend import (
        PiecewiseBackend,
        create_concrete_args,
        get_fake_args_from_graph,
    )

    def ranks_per_host() -> int | None:
        """How many ranks share this host, or None if that is unknown."""
        try:
            from vllm.distributed.parallel_state import (
                get_node_count,
                get_world_group,
            )

            world_size = get_world_group().world_size
            nodes = get_node_count()
        except Exception:
            return None
        if nodes <= 0 or world_size % nodes:
            return None
        return world_size // nodes

    def compile_entry(self, range_entry) -> None:
        self._log_compile_start(range_entry.compile_range)

        if range_entry.compile_range.is_single_size():
            args_list = create_concrete_args(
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

    def compile_rotated(self, local_rank: int) -> None:
        """Compile every range here, each local rank starting on a different
        one: the order without peer replay."""
        range_entry_list = list(self.range_entries.values())
        if envs.TPU_PRECOMPILE_BIGGEST_FIRST:
            # Biggest first: local rank 0 starts on the biggest range, which
            # takes far longer than the others and so bounds startup, instead
            # of reaching it only after the smallest one.
            range_entry_list.sort(key=lambda e: e.compile_range.end, reverse=True)

        range_entry_len = len(range_entry_list)

        expanded_indexes = list(range((range_entry_len + 7) // 8 * 8))
        d = deque(sorted(expanded_indexes, key=lambda x: (x % 8, x)))
        d.rotate(-local_rank * (len(d) // 8))
        indexes = list(d)

        for i in indexes:
            if i >= len(range_entry_list):
                continue

            range_entry = range_entry_list[i]

            if range_entry.compiled:
                continue

            compile_entry(self, range_entry)

    _claim_calls = [0]

    def compile_claimed(self) -> bool:
        """VLLM_TPU_PEER_REPLAY_CLAIMS=1: list scheduling over the host's ranks.

        Each rank repeatedly claims the biggest range nobody has claimed (an
        O_EXCL file named by range under a directory named by this subgraph's
        fingerprint) and compiles it; once every range is claimed, it replays
        the ranges its peers claimed. Only ranks tracing the same graph share
        a claim directory, so nobody waits on another process group's (or
        pipeline stage's) artifact, and no collective is needed, so ranks that
        trace different numbers of subgraphs cannot deadlock. A static deal
        gave local rank 0 the biggest range of every trace plus the smallest:
        230 s of its own compiles and 123 s waiting while peers idled
        (j-a822771a-613e-4e8d-a790). False if the subgraph cannot be claimed
        (no fingerprint or cache dir): the caller then deals statically.

        Claims live under <cache hash>/peer_claims/<engine pid>, the workers'
        common parent, so a later engine never sees an earlier one's claims.
        """
        import time

        from vllm_torchtpu.compilation.tpu_compiler import (
            PEER_WAIT_S,
            _graph_fingerprint,
            replay_only_from,
            wait_for_peer_artifact,
        )

        try:
            cache_dir = self.vllm_backend.compiler_manager.compiler.cache_dir
        except AttributeError:
            cache_dir = None
        fingerprint = _graph_fingerprint(self.graph)
        if not cache_dir or fingerprint is None:
            return False
        rank_dir, prefix = os.path.split(os.path.normpath(cache_dir))
        # One claim dir per compile_all_ranges call: a later trace of a subgraph
        # can have the same code (fingerprint) as an earlier one, and must not
        # see that trace's claims (j-3adcdb72-d241-4af7-a564: a rank waited an
        # hour on its own earlier claim). Ranks tracing one graph make these
        # calls in the same order, so they still meet in the same dir.
        _claim_calls[0] += 1
        claim_dir = os.path.join(
            os.path.dirname(rank_dir),
            "peer_claims",
            str(os.getppid()),
            prefix,
            fingerprint[:24],
            str(_claim_calls[0]),
        )
        os.makedirs(claim_dir, exist_ok=True)
        try:
            import torch.distributed as dist

            me = dist.get_rank() if dist.is_initialized() else int(
                os.environ.get("RANK", "0")
            )
        except Exception:  # noqa: BLE001
            me = int(os.environ.get("RANK", "0"))

        def claim_path(entry) -> str:
            r = entry.compile_range
            return os.path.join(claim_dir, f"{r.start}_{r.end}")

        pending = [e for e in self.range_entries.values() if not e.compiled]
        pending.sort(key=lambda e: e.compile_range.end, reverse=True)
        claimed_by_peer = []
        own = 0
        while pending:
            entry = pending.pop(0)
            if entry.compiled:
                continue
            try:
                fd = os.open(claim_path(entry), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                claimed_by_peer.append(entry)
                continue
            with os.fdopen(fd, "w") as f:
                f.write(str(me))
            own += 1
            with replay_only_from({me}):
                compile_entry(self, entry)
        # Every remaining range is a peer's: replay it once its owner saves it.
        for entry in sorted(claimed_by_peer, key=lambda e: e.compile_range.end):
            if entry.compiled:
                continue
            owner = -1
            # The claimant writes its rank right after creating the file.
            for _ in range(50):
                try:
                    with open(claim_path(entry)) as f:
                        owner = int(f.read().strip() or -1)
                except (OSError, ValueError):
                    owner = -1
                if owner >= 0:
                    break
                time.sleep(0.1)
            if owner == me:
                # Never wait on this rank's own claim: compile it here.
                with replay_only_from({me}):
                    compile_entry(self, entry)
                continue
            allowed = {owner} if owner >= 0 else None
            # Bounded: an owner compiles a few ranges, not an hour of them; past
            # this the range is compiled here rather than waited on.
            claim_wait = float(os.environ.get("VLLM_TPU_PEER_CLAIM_WAIT_S", "600"))
            with replay_only_from(allowed), wait_for_peer_artifact(
                min(PEER_WAIT_S, claim_wait) if owner >= 0 else 0.0
            ):
                compile_entry(self, entry)
        logger.info(
            "Peer replay claims: compiled %d, replayed or rebuilt %d (%s)",
            own,
            len(claimed_by_peer),
            claim_dir,
        )
        return True

    def compile_all_ranges(self) -> None:
        """Compile all range entries for this piecewise subgraph up front."""
        assert self.graph is not None, (
            "Cannot compile without a graph. "
            "When loading from cache/AOT artifacts, "
            "compile_all_ranges should not be called."
        )
        local_rank = int(os.environ["LOCAL_RANK"])
        from vllm_torchtpu.compilation.tpu_compiler import (
            agree_all_ranks,
            graph_is_rank_dependent,
        )

        if graph_is_rank_dependent(self.graph):
            # No peer replays a rank-salted artifact: compile every range here
            # without waiting for an owner (an owner that failed left its peers
            # waiting PEER_WAIT_S), then fail together, before any rank runs
            # the program its peers may not have.
            failure: Exception | None = None
            try:
                compile_rotated(self, local_rank)
            except Exception as e:  # noqa: BLE001 - re-raised below on every rank
                failure = e
            if not agree_all_ranks(failure is None):
                raise failure or RuntimeError(
                    "rank-dependent compile failed on another rank; "
                    "failing on all ranks"
                )
            return
        if not envs.TPU_PRECOMPILE_PEER_REPLAY:
            compile_rotated(self, local_rank)
            return

        from vllm_torchtpu.compilation.tpu_compiler import (
            PEER_WAIT_S,
            wait_for_peer_artifact,
        )

        if os.environ.get("VLLM_TPU_PEER_REPLAY_CLAIMS", "0") in ("1", "true"):
            # Without claims, fall back to the rotated order, which never waits
            # on a peer: the static deal below can hang a pipeline leg.
            if not compile_claimed(self):
                compile_rotated(self, local_rank)
            return

        ranks = ranks_per_host()
        # Unknown: assume a full host, but do not wait on owners that may not
        # exist; a range nobody saved yet is then compiled here.
        wait_s = PEER_WAIT_S if ranks is not None and local_rank < ranks else 0.0
        ranks = ranks or 8
        # The owner slot this rank answers to, among `ranks` owners.
        my_slot = local_rank
        allowed: set[int] | None = None

        # VLLM_TPU_PEER_REPLAY_GROUPS=1: deal the ranges only among the ranks
        # that trace this rank's graph (same fingerprint), so every owner's
        # artifact is one this rank can replay. Without it a DCP4 decode under
        # TP8 deals half its ranges to the other DCP group's ranks, whose
        # artifacts it must refuse, and compiles them again.
        if os.environ.get("VLLM_TPU_PEER_REPLAY_GROUPS", "0") in ("1", "true"):
            from vllm_torchtpu.compilation.tpu_compiler import replay_peer_group

            peers = replay_peer_group(self.graph)
            if peers:
                locals_ = [lr for _, lr in peers]
                if local_rank in locals_:
                    ranks = len(peers)
                    my_slot = locals_.index(local_rank)
                    allowed = {r for r, _ in peers}
                    wait_s = PEER_WAIT_S if ranks > 1 else 0.0
                    logger.info(
                        "Peer replay group: local ranks %s (%d owners)", locals_, ranks
                    )

        # Biggest first, dealt out in a snake: local rank 0 starts on the
        # biggest range, which takes far longer than the others and so bounds
        # startup, and a rank whose first range is small gets the next one.
        # TPU_PRECOMPILE_BIGGEST_FIRST=0 deals them in vLLM's order instead.
        entries = [e for e in self.range_entries.values() if not e.compiled]
        if envs.TPU_PRECOMPILE_BIGGEST_FIRST:
            entries.sort(key=lambda e: e.compile_range.end, reverse=True)
        mine, others = [], []
        for i, range_entry in enumerate(entries):
            turn, slot = divmod(i, ranks)
            owner = slot if turn % 2 == 0 else ranks - 1 - slot
            if owner == my_slot:
                mine.append(range_entry)
            else:
                # In the order the owners finish them: by turn, small first.
                others.append((turn, range_entry.compile_range.end, range_entry))

        from vllm_torchtpu.compilation.tpu_compiler import replay_only_from

        with replay_only_from(allowed):
            for range_entry in mine:
                compile_entry(self, range_entry)
            with wait_for_peer_artifact(wait_s):
                for _, _, range_entry in sorted(others, key=lambda o: o[:2]):
                    compile_entry(self, range_entry)

    if envs.TPU_PARALLEL_PRECOMPILE:
        PiecewiseBackend.compile_all_ranges = compile_all_ranges
        logger.info("Applied TPU patch: compile_all_ranges.")


def _patch_vllm_bucket_filter() -> None:
    """Compile and load only the buckets the module being built serves.

    A model that routes some buckets to a second compiled module (see
    vllm_torchtpu.compilation.bucket_filter) has each module build, and load
    from the cache, only its own buckets. Wraps whichever compile_all_ranges /
    load_all_ranges is installed, so it holds with or without
    TPU_PARALLEL_PRECOMPILE. Outside a routed call every bucket is kept.
    """
    from vllm.compilation.piecewise_backend import PiecewiseBackend

    from vllm_torchtpu.compilation import bucket_filter

    def only_served(method):
        def run(self, *args, **kwargs):
            others = {
                r: e
                for r, e in self.range_entries.items()
                if r.is_single_size() and not bucket_filter.serves(r.start)
            }
            for r in others:
                del self.range_entries[r]
            try:
                return method(self, *args, **kwargs)
            finally:
                self.range_entries.update(others)

        return run

    PiecewiseBackend.compile_all_ranges = only_served(
        PiecewiseBackend.compile_all_ranges
    )
    PiecewiseBackend.load_all_ranges = only_served(PiecewiseBackend.load_all_ranges)
    logger.info("Applied TPU patch: per-module bucket filter.")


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
    import os as _os

    from vllm.v1.executor.multiproc_executor import WorkerProc

    from vllm_torchtpu.models.parallel_requirements import requires_dp_collectives
    from vllm_torchtpu.worker.tpu_rank_binding import get_tpu_worker_binding

    if getattr(WorkerProc, "_tpu_global_rank_env_patch", False):
        return
    _orig = WorkerProc.make_worker_process

    def _wrapped(vllm_config, local_rank, rank, *args, **kwargs):
        pc = vllm_config.parallel_config
        binding = get_tpu_worker_binding(
            pc,
            rank,
            local_rank,
            env=_os.environ,
            dp_collectives=requires_dp_collectives(vllm_config),
        )
        _os.environ.update(binding.as_env())
        # VLLM_TPU_DEVICE_ORDER lists a physical device per local rank, so
        # consecutive ranks (a two-device pipeline stage) can sit on different
        # chips; TorchTPU reads TPU_VISIBLE_DEVICES at import, hence set here.
        order = envs.VLLM_TPU_DEVICE_ORDER
        if order:
            device = [int(x) for x in order.split(",")][binding.local_rank]
            _os.environ["TPU_VISIBLE_CHIPS"] = str(device)
            _os.environ["TPU_VISIBLE_DEVICES"] = str(device)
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
        return _orig(vllm_config, local_rank, rank, *args, **kwargs)

    WorkerProc.make_worker_process = staticmethod(_wrapped)
    WorkerProc._tpu_global_rank_env_patch = True
    logger.info("Applied TPU patch: MultiprocExecutor worker binding env.")


def _run_engine_core_with_tpu_patches(*args, **kwargs):
    from vllm_torchtpu import patch_registry

    patch_registry.apply("engine_core")
    from vllm_torchtpu.core.pp_chunk_scheduler import patch_engine_core_for_pp_chunks
    from vllm_torchtpu.core.pp_lazy_step import patch_engine_core_for_lazy_push
    from vllm_torchtpu.distributed.pp_push import patch_executor_for_pp_handoff

    patch_executor_for_pp_handoff(kwargs.get("vllm_config"))
    patch_engine_core_for_pp_chunks(kwargs.get("vllm_config"))
    patch_engine_core_for_lazy_push(kwargs.get("vllm_config"))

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
    """
    import sys
    from dataclasses import replace

    from vllm.distributed.kv_transfer.kv_connector.v1.offloading import (
        config as offloading_config_module,
    )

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
        config = replace(
            config,
            groups=tuple(
                replace(group, tokens_per_block=group.tokens_per_block * pcp)
                for group in config.groups
            ),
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
    """
    from vllm.v1.engine import core as engine_core_module
    from vllm.v1.worker.worker_base import WorkerWrapperBase

    from vllm_torchtpu.offload.raiden_store import record_all_ranks_kv_bytes_per_block

    marker = "_tpu_all_ranks_kv_bytes_patch"
    original_generate = engine_core_module.generate_scheduler_kv_cache_config
    if not original_generate.__dict__.get(marker, False):

        def generate_scheduler_kv_cache_config_tpu(kv_cache_configs):
            record_all_ranks_kv_bytes_per_block(kv_cache_configs)
            return original_generate(kv_cache_configs)

        generate_scheduler_kv_cache_config_tpu.__dict__[marker] = True
        engine_core_module.generate_scheduler_kv_cache_config = (
            generate_scheduler_kv_cache_config_tpu
        )

    original_initialize = WorkerWrapperBase.initialize_from_config
    if not original_initialize.__dict__.get(marker, False):

        def initialize_from_config_tpu(self, kv_cache_configs):
            record_all_ranks_kv_bytes_per_block(kv_cache_configs)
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
    from vllm.v1.core import kv_cache_coordinator, kv_cache_utils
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
        # Qwen4Exp's specs are already logical (see resolve below).
        from vllm_torchtpu.models.vllm.qwen4_exp.offload import is_qwen4_exp

        parallel = vllm_config.parallel_config
        cp_size = 1 if is_qwen4_exp(vllm_config) else max(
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

        from vllm_torchtpu.models.vllm.qwen4_exp.offload import is_qwen4_exp

        if is_qwen4_exp(vllm_config):
            # Qwen4Exp's specs already state logical blocks under PCP: its
            # main KV entries cover PCP pages (pool_layout, like main-KV
            # DCP), and everything else is replicated per rank, not split.
            group_block_sizes = [group.kv_cache_spec.block_size for group in groups]
        else:
            group_block_sizes = [
                _effective_block_size(group.kv_cache_spec, pcp) for group in groups
            ]
        scheduler_block_size = math.lcm(*group_block_sizes)
        # Hash only over prefix-cacheable groups, as upstream's resolver does
        # (Qwen4Exp's 4-token raw ring is not one); other models keep every
        # group.
        hashing_sizes = group_block_sizes
        if is_qwen4_exp(vllm_config):
            hashing_sizes = [
                size
                for group, size in zip(groups, group_block_sizes)
                if getattr(group.kv_cache_spec, "prefix_cacheable", True)
            ] or group_block_sizes

        connector_enabled = vllm_config.kv_transfer_config is not None
        if not (cache_config.enable_prefix_caching or connector_enabled):
            hash_block_size = scheduler_block_size
        elif cache_config.prefix_match_unit is None:
            hash_block_size = math.gcd(*hashing_sizes)
        else:
            hash_block_size = cache_config.prefix_match_unit
            if any(bs % hash_block_size != 0 for bs in hashing_sizes):
                raise ValueError(
                    f"Invalid prefix_match_unit={hash_block_size}; all logical "
                    "PCP KV cache group block sizes must be divisible by "
                    "prefix_match_unit. Got "
                    f"block sizes={hashing_sizes}."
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
    # per-group block sizing). We patch it to catch ValueError and return an
    # empty dict so initialization falls back cleanly to the TPU hybrid/PCP
    # cache coordinator without crashing.
    original_promote = getattr(kv_cache_utils, "_promote_local_kv_cache_specs", None)
    if original_promote is not None and not getattr(
        original_promote, "_tpu_hybrid_promote_patch", False
    ):

        def patched_promote(specs):
            try:
                return original_promote(specs)
            except ValueError:
                return {}

        patched_promote._tpu_hybrid_promote_patch = True
        kv_cache_utils._promote_local_kv_cache_specs = patched_promote
        for module_name in ("vllm.v1.engine.core", "vllm.v1.core.kv_cache_utils"):
            mod = sys.modules.get(module_name)
            if mod is not None and hasattr(mod, "_promote_local_kv_cache_specs"):
                mod._promote_local_kv_cache_specs = patched_promote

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
        manager.use_eagle = 0 in self.eagle_group_ids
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
        if self.eagle_group_ids and hash_block_size < num_prefill_lookahead:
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
            drop_eagle_block=0 in self.eagle_group_ids,
            alignment_tokens=self.hash_block_size,
            dcp_world_size=self.dcp_world_size,
            pcp_world_size=self.pcp_world_size,
        )
        return hit_blocks, hit_length, 0

    cls.__init__ = __init__
    cls.find_longest_cache_hit = find_longest_cache_hit
    cls._tpu_dcp_fine_prefix_patch = True
    logger.info("Applied TPU patch: DCP single-group fine-grained prefix hits.")


def _patch_vllm_qsa_dcp_fine_prefix_hits() -> None:
    """Hash-unit prefix hits for hybrid models under model-internal DCP.

    ``VLLM_TPU_QSA_MAIN_KV_DCP=D`` gives the main-KV group (and any other
    token-split group) a block of D*B tokens while the other groups, the
    Mamba "align" group included, keep B. vLLM sees ``dcp_world_size == 1``,
    so ``HybridKVCacheCoordinator`` leaves partial hash hits off (it accepts
    a Mamba block equal to the hash block only for its own DCP) and every hit
    rounds down to the D*B scheduler block. That is upstream's DCP hybrid
    layout with the DCP factor inside the spec, so with
    ``VLLM_TPU_QSA_DCP_FINE_PREFIX=1`` this enables partial hash hits under the
    same conditions upstream uses for ``dcp_world_size > 1``. Upstream then
    probes interior hash boundaries of the D*B blocks, registers the prompt-tail
    partial entry, and copy-on-writes a partially hit block; the runner applies
    those copies page-locally on every rank, and each rank's page holds that
    rank's rows of the block.
    """
    import functools
    import inspect

    from vllm.config import get_current_vllm_config_or_none
    from vllm.v1.core import kv_cache_coordinator
    from vllm.v1.kv_cache_interface import MambaSpec

    cls = kv_cache_coordinator.HybridKVCacheCoordinator
    if getattr(cls, "_tpu_qsa_dcp_fine_prefix_patch", False):
        return
    original_init = cls.__init__
    init_signature = inspect.signature(original_init)

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if self.enable_partial_hash_hits or not envs.VLLM_TPU_QSA_DCP_FINE_PREFIX:
            return
        bound = init_signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        init_args = bound.arguments
        vllm_config = get_current_vllm_config_or_none()
        groups = self.kv_cache_config.kv_cache_groups
        hash_block_size = self.hash_block_size
        if (
            envs.VLLM_TPU_QSA_MAIN_KV_DCP <= 1
            or not init_args["enable_caching"]
            or not init_args["allow_partial_hash_hits"]
            or init_args["dcp_world_size"] != 1
            or init_args["pcp_world_size"] != 1
            or self.scheduler_block_size == hash_block_size
            # Connectors consume block hashes at block granularity, unless
            # VLLM_TPU_QSA_DCP_FINE_PREFIX_CONNECTOR opts in for a CPU
            # offloading connector: it keys each chunk by its last hash, and
            # _patch_vllm_offload_fine_prefix_alignment skips the host lookup
            # after a hit that ends inside a chunk (no CoW/load race).
            or (
                vllm_config is not None
                and vllm_config.kv_transfer_config is not None
                and not (
                    envs.VLLM_TPU_QSA_DCP_FINE_PREFIX_CONNECTOR
                    and _is_offloading_connector(vllm_config.kv_transfer_config)
                )
            )
            or not any(
                isinstance(g.kv_cache_spec, MambaSpec)
                and g.kv_cache_spec.mamba_cache_mode == "align"
                and g.kv_cache_spec.block_size == hash_block_size
                for g in groups
            )
        ):
            logger.warning(
                "VLLM_TPU_QSA_DCP_FINE_PREFIX is set but not applied (needs "
                "VLLM_TPU_QSA_MAIN_KV_DCP > 1, prefix caching, no KV connector "
                "unless VLLM_TPU_QSA_DCP_FINE_PREFIX_CONNECTOR=1, "
                "and a Mamba align group at the hash block); hits stay "
                "%d-token aligned.",
                self.scheduler_block_size,
            )
            return
        unsupported = sorted(
            {
                type(manager).__name__
                for manager, group in zip(self.single_type_managers, groups)
                if group.kv_cache_spec.prefix_cacheable
                and not manager.supports_fine_grained_hash_lookup
                and manager.block_size != hash_block_size
            }
        )
        if unsupported:
            logger.warning(
                "VLLM_TPU_QSA_DCP_FINE_PREFIX not applied: these KV cache "
                "managers need block-aligned lookups: %s.",
                ", ".join(unsupported),
            )
            return
        self.enable_partial_hash_hits = True
        for manager in self.single_type_managers:
            manager.cache_hit_alignment_tokens = hash_block_size
        logger.info(
            "QSA DCP fine prefix hits: %d-token hits inside %d-token blocks.",
            hash_block_size,
            self.scheduler_block_size,
        )

    cls.__init__ = __init__
    cls._tpu_qsa_dcp_fine_prefix_patch = True

    # Sequence-tail entries: upstream registers a partial entry only at the
    # prompt's last hash boundary. A next turn that resumes past the previous
    # output needs the boundaries inside the request's last D*B block too; at
    # free, register each of them up to the computed tokens (metadata only:
    # the block is append-only below them, and a reuser copies it on write).
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    original_free = KVCacheManager.free
    if getattr(original_free, "_tpu_qsa_seq_tail_patch", False):
        return

    @functools.wraps(original_free)
    def free(self, request):
        coordinator = self.coordinator
        if (
            envs.VLLM_TPU_QSA_DCP_FINE_PREFIX_SEQ_TAIL
            and getattr(coordinator, "enable_partial_hash_hits", False)
            and getattr(cls, "_tpu_qsa_dcp_fine_prefix_patch", False)
        ):
            _register_sequence_tail_entries(coordinator, request, FullAttentionManager)
        return original_free(self, request)

    free._tpu_qsa_seq_tail_patch = True
    KVCacheManager.free = free
    logger.info("Applied TPU patch: QSA DCP hash-unit prefix hits.")


def _register_sequence_tail_entries(coordinator, request, full_attention_cls) -> None:
    hash_block_size = coordinator.hash_block_size
    boundary = request.num_computed_tokens // hash_block_size * hash_block_size
    boundary = min(boundary, len(request.block_hashes) * hash_block_size)
    for manager in coordinator.single_type_managers:
        block_size = manager.block_size
        if (
            not isinstance(manager, full_attention_cls)
            or not manager.enable_caching
            or manager.use_eagle
            or block_size <= hash_block_size
            or boundary % block_size == 0
        ):
            continue
        blocks = manager.req_to_blocks.get(request.request_id)
        idx = boundary // block_size
        if not blocks or idx >= len(blocks) or blocks[idx].is_null:
            continue
        for tokens in range(idx * block_size + hash_block_size, boundary + 1, hash_block_size):
            manager.block_pool.cache_partial_block(
                request=request,
                block=blocks[idx],
                num_tokens=tokens,
                kv_cache_group_id=manager.kv_cache_group_id,
                block_size=block_size,
            )


def _patch_vllm_merge_multimodal_embeddings() -> None:
    """Patch vLLM's _merge_multimodal_embeddings to use static indexing on TPU.

    PyTorch boolean indexing (inputs[mask] = values) internally lowers to
    `nonzero()` + `index_put_`, which creates dynamic coordinate shapes
    parameterized by the number of True entries. On TPU, this causes
    `tt_jit_index_put__nonzero` to recompile on every request with a different
    image token count (~15s compilation each). We replace it with static prefix-sum
    indexing and `torch.where`, which avoids `nonzero` and eliminates recompilation.
    """
    import sys

    import torch
    import vllm.model_executor.models.utils as vllm_utils
    from vllm.multimodal import NestedTensors

    if not getattr(vllm_utils, "_tpu_static_merge_mm_patch", False):
        orig_merge = vllm_utils._merge_multimodal_embeddings

        def static_merge_multimodal_embeddings(
            inputs_embeds: torch.Tensor,
            multimodal_embeddings: NestedTensors,
            is_multimodal: torch.Tensor,
        ) -> torch.Tensor:
            if len(multimodal_embeddings) == 0:
                return inputs_embeds

            mm_embeds_flat = vllm_utils._flatten_embeddings(multimodal_embeddings)
            if mm_embeds_flat.numel() == 0:
                return inputs_embeds

            mm_embeds_flat = mm_embeds_flat.to(
                dtype=inputs_embeds.dtype, device=inputs_embeds.device
            )

            idx = torch.cumsum(is_multimodal, dim=0, dtype=torch.int32) - 1
            idx = torch.clamp(idx, 0, mm_embeds_flat.shape[0] - 1)
            gathered = mm_embeds_flat[idx]
            condition = is_multimodal.unsqueeze(-1)
            return torch.where(condition, gathered, inputs_embeds)

        vllm_utils._original_merge_multimodal_embeddings = orig_merge
        vllm_utils._merge_multimodal_embeddings = static_merge_multimodal_embeddings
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
    from vllm.compilation.piecewise_backend import PiecewiseBackend

    original_call = PiecewiseBackend.__call__
    if getattr(original_call, "_tpu_piecewise_backend_patch", False):
        return

    def patched_call(self, *args, **kwargs):
        if self.sym_shape_indices:
            runtime_shape = args[self.sym_shape_indices[0]]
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


def _patch_dflash_bypass_v2_runner_check() -> None:
    """Bypass V2 model runner check in DFlash for TPU execution.

    Upstream ``qwen3_dflash._resolve_layer_attention`` enforces
    ``use_v2_model_runner`` for mixed SWA/full attention DFlash drafters.
    TPU uses TPUModelRunner which handles mixed attention without Triton V2 runner.
    """
    try:
        from vllm.model_executor.models import qwen3_dflash
    except ImportError:
        return

    if getattr(qwen3_dflash, "_tpu_bypass_v2_runner_patch", False):
        return

    original_resolve = qwen3_dflash._resolve_layer_attention
    _FLAG = "use_v2_model_runner"

    def patched_resolve(config, layer_idx: int):
        # Force the flag True for the duration of the upstream call only, by
        # swapping the class attribute and restoring it. Deliberately not
        # `unittest.mock.patch`: a test helper has no business in the load
        # path, and — more usefully — looking the attribute up explicitly
        # means that if upstream ever moves or renames it, this raises here
        # instead of silently no-op'ing and letting the original V2 check
        # reject the drafter with an unrelated-looking error.
        from vllm.config import get_current_vllm_config

        cfg_cls = type(get_current_vllm_config())
        if not hasattr(cfg_cls, _FLAG):
            raise RuntimeError(
                f"VllmConfig no longer defines {_FLAG!r}; the TPU DFlash "
                "bypass needs updating for this vLLM version."
            )

        # Restore exactly what was there: if the flag is inherited rather than
        # defined on this class, putting it back with setattr would leave a
        # permanent shadow on the subclass.
        had_own = _FLAG in cfg_cls.__dict__
        original_flag = cfg_cls.__dict__.get(_FLAG)
        setattr(cfg_cls, _FLAG, property(lambda self: True))
        try:
            return original_resolve(config, layer_idx)
        finally:
            if had_own:
                setattr(cfg_cls, _FLAG, original_flag)
            else:
                delattr(cfg_cls, _FLAG)

    qwen3_dflash._resolve_layer_attention = patched_resolve
    qwen3_dflash._tpu_bypass_v2_runner_patch = True
    logger.info("Applied TPU patch: bypass DFlash V2 runner check on TPU.")


def _patch_vllm_config_triton_tpu() -> None:
    """Bypass V2 model runner Triton check on TPU.

    The config forces use_v2_model_runner=True for hybrid DFlash drafters.
    When it validates V2, it crashes on TPU because HAS_TRITON is False.
    TPU uses TPUModelRunner instead, so we can safely bypass this.
    """
    from vllm.config.vllm import VllmConfig

    if getattr(VllmConfig, "_tpu_triton_patch_applied", False):
        return

    original_validate = VllmConfig._validate_v2_model_runner

    def patched_validate(self):
        if (
            getattr(self, "device_config", None)
            and self.device_config.device_type == "tpu"
        ):
            return
        return original_validate(self)

    VllmConfig._validate_v2_model_runner = patched_validate
    VllmConfig._tpu_triton_patch_applied = True
    logger.info("Applied TPU patch: bypass V2 model runner Triton check.")


def _patch_vllm_force_v1_runner_tpu() -> None:
    """Keep TPU's V1 scheduler contract and validate its own capabilities.

    vLLM 0.29 defaults to GPU Model Runner V2 when Triton is available and
    rejects GPU V2-only features when V1 is selected. TPUModelRunner owns
    PCP, DSpark, and mixed-attention DFlash implementations, but consumes
    V1-shaped scheduler output. Keep that default regardless of Triton and
    remove only those implemented features from the native V1 rejection
    list. The other native checks and TPU's combination checks still apply.
    An explicit VLLM_USE_V2_MODEL_RUNNER retains upstream precedence.
    """
    from collections.abc import Callable
    from typing import Any, cast

    from vllm.config.vllm import VllmConfig

    if getattr(VllmConfig, "_tpu_force_v1_runner_patch", False):
        return

    original_prop = VllmConfig.use_v2_model_runner
    if not isinstance(original_prop, property):
        logger.warning(
            "VllmConfig.use_v2_model_runner is no longer a property; skipping "
            "the TPU V1-runner patch. TPU execution may misbehave until this "
            "is updated for the current vLLM version."
        )
        return

    original_fget = cast(Callable[[Any], bool], original_prop.fget)

    def patched_use_v2(self):
        import vllm.envs as envs

        if envs.VLLM_USE_V2_MODEL_RUNNER is not None:
            return original_fget(self)
        device_config = getattr(self, "device_config", None)
        if device_config is not None and device_config.device_type == "tpu":
            return False
        return original_fget(self)

    original_unsupported = VllmConfig._get_v1_model_runner_unsupported_features

    def patched_unsupported(self):
        unsupported = original_unsupported(self)
        device_config = getattr(self, "device_config", None)
        if device_config is None or device_config.device_type != "tpu":
            return unsupported
        # These are limitations of the upstream GPU V1 runner. Do not bypass
        # the validator: adaptive verification, DFlash2, and future features
        # must remain rejected until TPU implements them.
        implemented = {
            "prefill context parallel",
            "dspark speculative decoding",
            "mixed sliding/full dflash drafts",
        }
        return [feature for feature in unsupported if feature not in implemented]

    VllmConfig._get_v1_model_runner_unsupported_features = patched_unsupported
    VllmConfig.use_v2_model_runner = property(patched_use_v2)
    VllmConfig._tpu_force_v1_runner_patch = True
    logger.info("Applied TPU patch: force V1 model runner semantics on TPU.")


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


def _patch_vllm_block_pool_lifo_free() -> None:
    """Restore pre-#48017 LIFO block reuse when prefix caching is off.

    vllm a82f1b38 switched hashless freed blocks from prepend (LIFO reuse
    of a small hot set of block ids) to append (FIFO) when prefix caching
    is disabled. On TPU v7x the FIFO order cycles the entire KV block-id
    space under sustained load and an indexed SparseCore-offloaded op on
    the paged-KV path traps with E0200 RuntimeUnexpectedCoreHalt (UserFatal
    on SC2). Bisect evidence: docs/sc2-sparsecore-halt-2026-08.md on branch
    mhhua/sc2-sparsecore-halt-evidence, vllm-torchtpu-dev builds 136-146.
    Behavior with prefix caching enabled is unchanged. Remove once the
    SparseCore index handling is fixed in the TPU runtime.
    """
    from vllm.v1.core.block_pool import BlockPool

    if BlockPool.__dict__.get("_tpu_lifo_free_patch", False):
        return

    def free_blocks(self, ordered_blocks) -> None:
        blocks_with_hash = []
        blocks_without_hash = []
        for block in ordered_blocks:
            block.ref_cnt -= 1
            if block.ref_cnt == 0 and not block.is_null:
                if block.block_hash is None:
                    blocks_without_hash.append(block)
                else:
                    blocks_with_hash.append(block)
        self.free_block_queue.prepend_n(blocks_without_hash)
        self.free_block_queue.append_n(blocks_with_hash)

    BlockPool.free_blocks = free_blocks
    BlockPool._tpu_lifo_free_patch = True
    logger.info("Applied LIFO free-block patch (pre-vllm#48017 order) to BlockPool")


def _patch_vllm_kv_cache_group_size() -> None:
    """Size uniform-page KV cache groups by TPU_KV_CACHE_GROUP_SIZE_RULE.

    Replaces kv_cache_utils._get_kv_cache_groups_uniform_page_size with the
    same bucketing and strided split, sizing groups by kv_cache_group_size.
    """
    import vllm.v1.core.kv_cache_utils as kcu

    from vllm_torchtpu import envs
    from vllm_torchtpu.kv_group_size import kv_cache_group_size, kv_cache_layer_buckets

    if getattr(kcu, "_tpu_group_size_patch", False):
        return
    rule = getattr(envs, "TPU_KV_CACHE_GROUP_SIZE_RULE", "gcd")

    def _get_kv_cache_groups_uniform_page_size(kv_cache_spec):
        # Same bucketing as upstream, plus the q38_kv_bucket boundary (kv_cache_layer_buckets).
        layer_buckets = kv_cache_layer_buckets(kv_cache_spec)
        group_size = kv_cache_group_size([len(b) for b in layer_buckets], rule)
        grouped_layers = []
        for layers in layer_buckets:
            # Strided split (layers[i::num_groups]) as upstream, so a pipeline
            # stage's layers spread over the groups instead of padding them.
            num_groups = kcu.cdiv(len(layers), group_size)
            for i in range(num_groups):
                grouped_layers.append(layers[i::num_groups])
        return kcu.create_kv_cache_group_specs(kv_cache_spec, grouped_layers)

    kcu._get_kv_cache_groups_uniform_page_size = _get_kv_cache_groups_uniform_page_size
    kcu._tpu_group_size_patch = True
    logger.info("Applied TPU patch: KV cache group size rule %s", rule)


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

    Blocks hashed during the current `schedule()` therefore count as misses,
    and a request that would have hit one recomputes that prefix itself.
    From the next `schedule()` on they hit normally: the worker runs the
    steps' forwards in order, so the step that fills a block has run before
    any later step reads it, with or without async scheduling.
    """
    import functools

    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(BlockPool.get_cached_block, "_tpu_same_step_prefix_hit_patch", False):
        return

    original_insert_block_hash = BlockPool._insert_block_hash
    original_get_cached_block = BlockPool.get_cached_block
    original_schedule = Scheduler.schedule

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

    @functools.wraps(original_schedule)
    def schedule(self, *args, **kwargs):
        unwritten_block_ids(self.kv_cache_manager.block_pool).clear()
        return original_schedule(self, *args, **kwargs)

    for wrapper in (_insert_block_hash, get_cached_block, schedule):
        wrapper._tpu_same_step_prefix_hit_patch = True
    BlockPool._insert_block_hash = _insert_block_hash
    BlockPool.get_cached_block = get_cached_block
    Scheduler.schedule = schedule
    logger.info(
        "Applied TPU patch: no prefix-cache hits on blocks the "
        "current step has not written."
    )


def _patch_vllm_vocab_parallel_embedding() -> None:
    """Register shard index bounds as module buffers in VocabParallelEmbedding.

    Prevents TorchTPU from baking rank-specific integer literals into the MLIR
    graph as scalar constants, ensuring identical CompilationCacheKeys across
    all TP ranks.
    """
    import torch
    import vllm.model_executor.layers.vocab_parallel_embedding as vpe

    if getattr(
        vpe.VocabParallelEmbedding, "_tpu_vocab_parallel_embedding_patch", False
    ):
        return

    original_init = vpe.VocabParallelEmbedding.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if not hasattr(self, "org_vocab_start_index"):
            # VLLM_TPU_VOCAB_BOUNDS_INT32: the bounds are vocab indices (< 2**31), so
            # int32 masks the same ids, and an int64 scalar operand costs each
            # program that embeds a serial split before its first op.
            dtype = torch.int32 if envs.VLLM_TPU_VOCAB_BOUNDS_INT32 else torch.int64
            if dtype == torch.int32:
                logger.info_once("VOCAB_BOUNDS_INT32 active: int32 vocab-shard bounds")
            si = self.shard_indices
            for name in (
                "org_vocab_start_index",
                "org_vocab_end_index",
                "num_org_vocab_padding",
                "added_vocab_start_index",
                "added_vocab_end_index",
            ):
                self.register_buffer(
                    name, torch.tensor(getattr(si, name), dtype=dtype), persistent=False
                )

    def patched_forward(self, input_):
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



def _patch_vllm_backend_retry_clean() -> None:
    """Roll back VllmBackend.inductor_config mutations if compilation fails before completion.

    VllmBackend.__call__ calls configure_post_pass() (which inserts
    'pre_grad_custom_pass' and '_cache_config_ignore_prefix' into
    self.inductor_config) before PiecewiseCompileInterpreter runs, and only sets
    self._called = True at the very end. When a first compile raises (e.g.
    spec-decode warmup retry with VLLM_DISABLE_COMPILE_CACHE=1 where DirectExec
    falls back to prog(*args, **kwargs)), a subsequent retry enters
    VllmBackend.__call__ on the same instance and trips
    'assert pre_grad_pass_key not in self.inductor_config'.
    """
    import functools

    from vllm.compilation.backends import VllmBackend

    original_call = VllmBackend.__call__
    if getattr(original_call, "_tpu_backend_retry_clean_patch", False):
        return

    _SENTINEL = object()

    @functools.wraps(original_call)
    def patched_call(self, *args, **kwargs):
        if getattr(self, "_called", False):
            return original_call(self, *args, **kwargs)
        cfg = self.inductor_config
        prev_pre = cfg.get("pre_grad_custom_pass", _SENTINEL)
        prev_ign = cfg.get("_cache_config_ignore_prefix", _SENTINEL)
        try:
            return original_call(self, *args, **kwargs)
        except BaseException:
            if not getattr(self, "_called", False):
                if prev_pre is _SENTINEL:
                    cfg.pop("pre_grad_custom_pass", None)
                else:
                    cfg["pre_grad_custom_pass"] = prev_pre
                if prev_ign is _SENTINEL:
                    cfg.pop("_cache_config_ignore_prefix", None)
                else:
                    cfg["_cache_config_ignore_prefix"] = prev_ign
            raise

    patched_call._tpu_backend_retry_clean_patch = True
    VllmBackend.__call__ = patched_call
    logger.info("Applied TPU patch: VllmBackend retry-clean inductor_config rollback.")
