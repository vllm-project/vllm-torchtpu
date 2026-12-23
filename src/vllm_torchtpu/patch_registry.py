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
"""Applies ordered, process-local patches at TPU lifecycle boundaries.

Targets are imported lazily so early lifecycle stages can run without loading
TorchTPU or resolving vLLM's platform prematurely.
Callbacks normally return None, including for permanent no-ops. Only callbacks
that need another attempt at a later lifecycle boundary return False. Completed
callbacks are remembered across stages. Spawned processes start with an empty
registry; forked processes inherit patches and their application records.
"""

import importlib
import logging
import os
from dataclasses import dataclass
from threading import RLock
from typing import TYPE_CHECKING, Literal, get_args

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig

Stage = Literal[
    "plugin_load",
    "pre_register",
    "platform_activation",
    "engine_core",
    "worker_init",
    "model_load",
]


@dataclass(frozen=True)
class Patch:
    """Declares a patch's lifecycle and optional binding refresh."""

    target: str
    stages: tuple[Stage, ...]
    model_config: bool = False
    vllm_config: bool = False
    refresh: str | None = None


# Processes can enter through different lifecycle boundaries. _ACTIVE covers
# platform activation and worker initialization, since spawned workers do not
# inherit the parent's patches.
_ACTIVE: tuple[Stage, ...] = ("platform_activation", "worker_init")

# _ENGINE includes both stages in _ACTIVE and adds engine-core startup.
# These patches must also be installed in the engine-core process before
# scheduler and KV connector construction, because patches installed in workers
# do not affect that process.
_ENGINE: tuple[Stage, ...] = (*_ACTIVE, "engine_core")

# Tuple order is application order, including when several stages share a patch.
PATCHES = (
    # TODO(https://github.com/vllm-project/vllm-torchtpu/pull/1182): Remove
    # this patch once the pinned TorchTPU supports tuple-axis PartitionSpecs
    # in both get_global_shape and get_local_shape.
    Patch(
        "vllm_torchtpu.distributed.pallas_shapes:install_pallas_shape_conversion",
        _ACTIVE,
    ),
    # TODO: Remove once JAX includes `needs_layout_passes` in
    # `jax._src.pallas.mosaic.lowering.PallasLoweringCacheKey`.
    Patch(
        "vllm_torchtpu.kernels.sparse_core.core_map_helper:"
        "patch_jax_pallas_lowering_cache_key",
        _ACTIVE,
    ),
    Patch("vllm_torchtpu.env_override:_patch_jax_pallas_fori_lowering", _ACTIVE),
    Patch("vllm_torchtpu.layers.adapter.custom_ops:_register_custom_ops", _ACTIVE),
    # Compilation and cache keys.
    # TODO(google-pytorch/torch_tpu#4892): Remove this patch once the pinned
    # torch_tpu skips AOTAutogradCache.save for synthetic `torchtpu_` keys.
    Patch(
        "vllm_torchtpu.compilation.aot_autograd_save_patch:"
        "patch_torchtpu_skip_unread_aot_autograd_save",
        _ACTIVE,
    ),
    Patch("vllm_torchtpu:_patch_vllm_aot_compile_cache_key", _ACTIVE),
    Patch("vllm_torchtpu:_patch_vllm_compile_all_ranges", _ACTIVE),
    # After compile_all_ranges: wraps the compile_all_ranges it installs under
    # TPU_PARALLEL_PRECOMPILE.
    Patch("vllm_torchtpu.compilation.bucket_filter:patch_bucket_filter", _ACTIVE),
    Patch("vllm_torchtpu:_patch_vllm_compile_prefix_isolation", _ACTIVE),
    Patch("vllm_torchtpu:_patch_vllm_config_hash_ignore_diagnostics", _ACTIVE),
    Patch("vllm_torchtpu:_patch_vllm_disable_compile_ranges", _ACTIVE),
    Patch("vllm_torchtpu:_patch_vllm_piecewise_backend", _ACTIVE),
    Patch("vllm_torchtpu:_patch_vllm_reset_compile_wrapper", _ACTIVE),
    # TODO(vllm-project/vllm#70870): Remove this patch once the pinned vLLM
    # disables the guard check after a fresh aot_compile.
    Patch("vllm_torchtpu.compilation.aot_guard_skip:patch_aot_guard_skip", _ACTIVE),
    # Per-window AOT guard-check toggle (VLLM_TPU_L6_AOT_SKIP, off by default).
    Patch("vllm_torchtpu:_patch_vllm_l6_aotskip", _ACTIVE),
    # Split graphs and their pieces skip nn.Module.__call__ when no hook could
    # run (VLLM_TPU_SPLIT_DIRECT_CALL, off by default).
    Patch(
        "vllm_torchtpu.compilation.split_direct_call:patch_split_direct_call",
        _ACTIVE,
    ),
    Patch("vllm_torchtpu:_patch_vllm_bucket_filter", _ACTIVE),
    Patch("vllm_torchtpu.runner.l6_mk:install_worker_patches", _ACTIVE),
    # MoE routing and collectives.
    Patch("vllm_torchtpu:_patch_sequence_parallel_moe_admission", _ACTIVE),
    Patch("vllm_torchtpu:_patch_expert_map_host_lookup", _ACTIVE),
    Patch("vllm_torchtpu:_patch_moe_explicit_pcp_collectives", _ACTIVE),
    # API server: reasoning token count without the tool re-parse
    # (VLLM_TPU_REASONING_COUNT_SKIP_TOOLS, off by default).
    Patch(
        "vllm_torchtpu.core.reasoning_count_patch:patch_reasoning_count_skip_tools",
        _ACTIVE,
    ),
    # API server: reasoning token count without building the re-parse's
    # deltas (VLLM_TPU_REASONING_COUNT_FAST, off by default).
    Patch(
        "vllm_torchtpu.core.reasoning_count_patch:patch_reasoning_count_fast",
        _ACTIVE,
    ),
    # API server: segment-cached prompt tokenization (VLLM_TPU_SEGMENT_TOKENIZE,
    # off by default); before the renderer is built.
    Patch("vllm_torchtpu.segment_tokenize:patch_renderer_segment_tokenize", _ACTIVE),
    # KV cache, scheduling, and offloading.
    Patch("vllm_torchtpu:_patch_vllm_compact_mamba_streaming_input", _ACTIVE),
    Patch(
        "vllm_torchtpu.distributed.kv_transfer.connector_names:_register_tpu_kv_connectors",
        _ENGINE,
    ),
    Patch(
        "vllm_torchtpu:_patch_vllm_hybrid_pcp_block_sizes",
        _ENGINE,
        refresh="vllm_torchtpu:_patch_vllm_hybrid_pcp_block_sizes",
    ),
    # After hybrid PCP: wraps the resolve it installed and rebinds its refs.
    Patch(
        "vllm_torchtpu:_patch_vllm_dcp_fine_prefix_hits",
        _ENGINE,
        refresh="vllm_torchtpu:_patch_vllm_dcp_fine_prefix_hits",
    ),
    # Hash-unit prefix hits for model-internal DCP (VLLM_TPU_QSA_DCP_FINE_PREFIX,
    # off by default).
    Patch("vllm_torchtpu:_patch_vllm_qsa_dcp_fine_prefix_hits", _ENGINE),
    Patch("vllm_torchtpu:_patch_vllm_mamba_split_scheduler_block_size", _ENGINE),
    # Prompt-tail chunk stop (inert unless VLLM_TPU_OFFLOAD_PROMPT_TAIL_UNIT).
    Patch("vllm_torchtpu.offload.prompt_tail:patch_prompt_tail_split", _ENGINE),
    # Host-tier sidecar launcher (inert unless Q38X2_REGISTRY_PORT / Q38X2_NODES).
    Patch("vllm_torchtpu.offload.tier_x2_sidecar:start_sidecar", ("engine_core",)),
    Patch("vllm_torchtpu:_patch_vllm_offloading_config_build", _ENGINE),
    Patch("vllm_torchtpu:_patch_vllm_offload_all_ranks_kv_bytes", _ENGINE),
    Patch("vllm_torchtpu:_patch_vllm_offload_fine_prefix_alignment", _ENGINE),
    Patch("vllm_torchtpu:_patch_vllm_hybrid_kv_load_failure_recovery", _ENGINE),
    Patch("vllm_torchtpu:_patch_vllm_abort_on_preemption", _ENGINE),
    Patch("vllm_torchtpu:_patch_vllm_raiden_pd_completion", _ENGINE),
    Patch("vllm_torchtpu:_patch_vllm_kv_cache_group_size", _ENGINE),
    Patch("vllm_torchtpu:_patch_vllm_same_step_prefix_hits", _ENGINE),
    # TODO(vllm-project/vllm#69568): Remove this patch once vLLM declares
    # SchedulerOutput.scheduled_spec_decode_flags and adds a draft-planning hook.
    Patch("vllm_torchtpu.structured_decoding.gaad:patch_scheduler", _ENGINE),
    Patch(
        "vllm_torchtpu.core.mamba_checkpoint_retention:"
        "patch_mamba_checkpoint_retention",
        _ENGINE,
    ),
    Patch(
        "vllm_torchtpu.core.divergent_hybrid_hits:patch_divergent_hybrid_hits",
        _ENGINE,
    ),
    Patch("vllm_torchtpu.offload.lookup_log:patch_prefix_lookup_log", _ENGINE),
    Patch("vllm_torchtpu.runner.gc_at_waits:patch_gc_at_waits", _ENGINE),
    Patch("vllm_torchtpu.runner.gc_at_waits:patch_engine_core_gc", _ENGINE),
    Patch("vllm_torchtpu.core.kv_load_pacing:patch_kv_load_pacing", _ENGINE),
    Patch(
        "vllm_torchtpu.core.prefix_cache_policy:patch_demote_stale_checkpoints",
        _ENGINE,
    ),
    Patch(
        "vllm_torchtpu.core.prompt_token_array:patch_prompt_token_array",
        ("engine_core",),
    ),
    Patch(
        "vllm_torchtpu.core.newreq_blkarr:patch_newreq_blkarr",
        ("engine_core",),
    ),
    Patch(
        "vllm_torchtpu.core.preproc_in_wait:patch_preproc_in_wait",
        ("engine_core",),
    ),
    Patch(
        "vllm_torchtpu.core.defer_fin:patch_defer_fin",
        ("engine_core",),
    ),
    # W0 serve mode's engine-core side (inert unless VLLM_TPU_W0 names serve).
    Patch(
        "vllm_torchtpu.core.w0_core:patch_w0_core",
        ("engine_core",),
    ),
    Patch(
        "vllm_torchtpu.core.fanin_late:patch_fanin_late",
        ("engine_core",),
    ),
    Patch(
        "vllm_torchtpu.core.admit_off:patch_admit_off",
        ("engine_core",),
    ),
    # After every patch that wraps SpinCondition.wait: inert unless one did.
    Patch(
        "vllm_torchtpu.core.spin_wait:patch_spin_until_readable",
        ("engine_core",),
    ),
    # After every patch of the KV cache manager, its groups and the block
    # pool: it checks the functions it encodes as they are installed.
    Patch("vllm_torchtpu.core.kv_decode_fast_path:patch_kv_decode_fast_path", _ENGINE),
    Patch("vllm_torchtpu.offload.victim:patch_block_pool_victims", _ENGINE),
    # Refresh cached prefix LRU on arrival (inert unless VLLM_TPU_ARRIVAL_TOUCH).
    Patch("vllm_torchtpu.core.arrival_touch:patch_arrival_touch", _ENGINE),
    # Producer draft-KV prefix caching and host-tier lookup/load window in the
    # connector scheduler (both inert unless QWEN4_EXP_PD_DRAFT_CACHE=1).
    Patch(
        "vllm_torchtpu.core.producer_draft_cache:patch_producer_draft_cache",
        _ENGINE,
    ),
    Patch(
        "vllm_torchtpu.core.producer_draft_cache:patch_draft_tier",
        _ENGINE,
    ),
    # Pin waiting requests' cached prefix (inert unless VLLM_TPU_PIN_WAITING_PREFIX).
    Patch("vllm_torchtpu.core.pin_waiting_prefix:patch_pin_waiting_prefix", _ENGINE),
    Patch(
        "vllm_torchtpu.core.kv_twin_groups:patch_kv_cache_manager_for_twins",
        ("engine_core",),
    ),
    # After the twins patch so it wraps their coordinator hooks (inert unless
    # VLLM_TPU_L6_ENGINE_ALLOC_FAST is set).
    Patch(
        "vllm_torchtpu.core.l6_engine_alloc:patch_kv_cache_manager_for_engine_alloc",
        ("engine_core",),
    ),
    Patch(
        "vllm_torchtpu.core.l6_engine_alloc:patch_engine_core_for_engine_alloc",
        ("engine_core",),
    ),
    Patch("vllm_torchtpu:_patch_vllm_kimi_kda_layer_counts", _ACTIVE),
    # Process setup and runner validation.
    Patch("vllm_torchtpu:_patch_multiproc_worker_global_rank_env", _ACTIVE),
    Patch(
        "vllm_torchtpu.runner.pp_last_async_output:maybe_install_worker_output_thread",
        _ACTIVE,
        vllm_config=True,
    ),
    Patch(
        "vllm_torchtpu:_patch_vllm_tpu_runner_validation",
        ("pre_register", *_ACTIVE),
    ),
    # Weight loading and embeddings.
    Patch(
        "vllm_torchtpu.model_loader_patches:patch_default_loader_ep_weight_filter",
        _ACTIVE,
    ),
    Patch(
        "vllm_torchtpu.model_loader_patches:patch_runai_sharded_expert_streaming",
        _ACTIVE,
    ),
    Patch(
        "vllm_torchtpu.model_loader_patches:patch_runai_file_streamer_memory_limit",
        _ACTIVE,
    ),
    Patch(
        "vllm_torchtpu.model_loader_patches:patch_draft_indexed_shard_loading",
        _ACTIVE,
    ),
    Patch(
        "vllm_torchtpu.model_loader_patches:patch_default_model_loader_page_cache",
        _ACTIVE,
    ),
    Patch("vllm_torchtpu.model_loader_patches:patch_moe_expert_write_staging", _ACTIVE),
    Patch("vllm_torchtpu.model_loader_patches:patch_expert_placement_routers", _ACTIVE),
    Patch("vllm_torchtpu.model_loader_patches:patch_attn_out_relayout_tags", _ACTIVE),
    Patch("vllm_torchtpu.model_loader_patches:patch_expert_mapping_cache", _ACTIVE),
    Patch("vllm_torchtpu:_patch_vllm_vocab_parallel_embedding", _ACTIVE),
    Patch(
        "vllm_torchtpu.layers.adapter.dp_vocab_parallel:register_logits_processor",
        _ACTIVE,
    ),
    Patch(
        "vllm_torchtpu:_patch_vllm_merge_multimodal_embeddings",
        _ENGINE,
        refresh="vllm_torchtpu:_patch_vllm_merge_multimodal_embeddings",
    ),
    # Hybrid coordinator speedups (inert unless their flags are set); after
    # the Mamba manager patches, whose methods they call.
    Patch("vllm_torchtpu.core.kv_coord_replay:patch_kv_coord", _ENGINE),
    Patch("vllm_torchtpu.layers.adapter.vision_attention", _ACTIVE),
    # Out-of-tree FP32 rotary embedding (CUDA numerics). Must be registered
    # before any RotaryEmbedding is constructed at model load.
    Patch("vllm_torchtpu.layers.adapter.rotary_embedding", _ACTIVE),
    # Platform runtime configuration.
    Patch(
        "vllm_torchtpu.platforms.tpu_platform:_configure_torchtpu_eager_mode", _ACTIVE
    ),
    Patch("vllm_torchtpu.platforms.tpu_platform:_unwrap_dynamic_compile_fns", _ACTIVE),
    Patch(
        "vllm_torchtpu.platforms.tpu_platform:_patch_api_server_kernel_reload_endpoint",
        _ACTIVE,
    ),
    # vLLM config validation, before any VllmConfig is built (the API server
    # validates the parallel config before platform activation).
    # TODO(https://github.com/vllm-project/vllm/issues/71730): Remove once the
    # pinned vLLM lets a platform allow GQA DCP wider than a KV head's replicas.
    Patch("vllm_torchtpu.distributed.dcp:_patch_vllm_gqa_dcp_limit", ("plugin_load",)),
    # Register Mamba3Config with transformers AutoConfig and
    # `--config-format mamba3` before any ModelConfig is parsed; kept out of
    # models/mamba.register() so that hook stays framework-free.
    Patch(
        "vllm_torchtpu.models.mamba.config:register_mamba3_config",
        ("plugin_load",),
    ),
    # EngineCore / API-server CPU affinity (inert unless VLLM_TPU_CPU_PIN_ENGINE
    # is set, which requires VLLM_TPU_CPU_PIN=slice).
    Patch(
        "vllm_torchtpu.worker.cpu_pinning:patch_engine_core_cpu_pin",
        ("engine_core",),
    ),
    Patch("vllm_torchtpu.worker.cpu_pinning:patch_api_server_cpu_pin", _ACTIVE),
    # Placement hook (inert unless VLLM_TPU_AFFINITY_MAIN / _API are set):
    # workers created on their own CPUs, the API server pinned before it starts
    # the engine core (root process only, so worker_init does nothing).
    Patch(
        "vllm_torchtpu.worker.cpu_pinning:patch_worker_spawn_affinity",
        ("engine_core",),
    ),
    Patch("vllm_torchtpu.worker.cpu_pinning:patch_api_server_affinity", _ACTIVE),
    # Model-specific patches.
    # Append patches for new models here with
    # stages=("platform_activation", "model_load") and model_config=True.
    # See docs/developers_guide/tpu_patch_mechanism.md for details.
    Patch(
        "vllm_torchtpu.models.vllm.qwen3_vl_patch:maybe_patch_qwen3_vl",
        ("platform_activation", "model_load"),
        model_config=True,
    ),
    Patch(
        "vllm_torchtpu.models.vllm.qwen3_vl_patch:maybe_patch_qwen3_vl_video_prompt",
        ("platform_activation", "model_load"),
        model_config=True,
    ),
    Patch(
        "vllm_torchtpu.models.vllm.qwen3_next_patch:maybe_patch_qwen3_next",
        ("platform_activation", "model_load"),
    ),
    Patch(
        "vllm_torchtpu.models.vllm.qwen2_patch:maybe_patch_qwen2",
        ("platform_activation", "model_load"),
        model_config=True,
    ),
    Patch(
        "vllm_torchtpu.models.vllm.qwen3_5_patch:maybe_patch_qwen3_5_attn_moe_overlap",
        ("platform_activation", "model_load"),
        model_config=True,
    ),
    Patch(
        "vllm_torchtpu.models.vllm.gemma4_patch:maybe_patch_gemma4_dense_sequence_parallel",
        ("platform_activation", "model_load"),
        model_config=True,
        vllm_config=True,
    ),
    Patch(
        "vllm_torchtpu.models.bailing_moe_v3.patch:maybe_patch_bailing_moe_v3",
        ("platform_activation", "model_load"),
        model_config=True,
    ),
)

_applied: set[str] = set()
# Targets whose callback returned False (declined: inert in this process, may
# apply at a later call). Bookkeeping only; nothing reads it to decide.
_declined: set[str] = set()
_applying: set[str] = set()
_active_stages: set[Stage] = set()
_lock = RLock()
_logger = logging.getLogger("vllm." + __name__)


def _reset_after_fork() -> None:
    """Retains installed patches and resets process-local execution state."""
    global _lock
    _lock = RLock()
    # A fork inside a callback also clears the enclosing application state.
    _applying.clear()
    _active_stages.clear()


os.register_at_fork(after_in_child=_reset_after_fork)


def _invoke(target: str, **kwargs):
    module_name, _, name = target.partition(":")
    module = importlib.import_module(module_name)
    if name:
        return getattr(module, name)(**kwargs)
    return None


def apply(
    stage: Stage,
    *,
    model_config: "ModelConfig | None" = None,
    vllm_config: "VllmConfig | None" = None,
) -> None:
    """Applies a stage once per patch and refreshes late module bindings.

    Import-triggered re-entry into the same stage returns immediately: the
    outer invocation already owns that ordered pass. Failures propagate and
    leave the failing patch eligible for retry, retaining completed patches.
    """
    if stage not in get_args(Stage):
        raise ValueError(f"Unknown TPU patch stage: {stage}")
    with _lock:
        if stage in _active_stages:
            return
        _active_stages.add(stage)
        applied = []
        try:
            for patch in PATCHES:
                if stage not in patch.stages or patch.target in _applying:
                    continue
                if patch.target in _applied:
                    if patch.refresh is not None:
                        _invoke(patch.refresh)
                    continue
                _applying.add(patch.target)
                try:
                    kwargs: dict[str, object] = {}
                    if patch.model_config:
                        kwargs["model_config"] = model_config
                    if patch.vllm_config:
                        kwargs["vllm_config"] = vllm_config
                    result = _invoke(patch.target, **kwargs)
                finally:
                    _applying.discard(patch.target)
                if result is False:
                    _declined.add(patch.target)
                    continue
                _declined.discard(patch.target)
                _applied.add(patch.target)
                applied.append(patch.target)
        finally:
            _active_stages.discard(stage)
            if applied:
                _logger.info(
                    "Completed TPU patch callbacks at %s: %s", stage, ", ".join(applied)
                )
