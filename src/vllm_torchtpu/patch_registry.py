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
    # MoE routing and collectives.
    # TODO(vllm-project/vllm#76918): Remove this patch once upstream vLLM
    # exposes a platform hook for ParallelConfig.use_sequence_parallel_moe.
    Patch("vllm_torchtpu:_patch_sequence_parallel_moe_admission", _ACTIVE),
    Patch("vllm_torchtpu:_patch_expert_map_host_lookup", _ACTIVE),
    Patch("vllm_torchtpu:_patch_moe_explicit_pcp_collectives", _ACTIVE),
    # API server: first-token detokenization primed with the prompt tail
    # (model_features detok_prime_suffix, off by default).
    # TODO(https://github.com/vllm-project/vllm/issues/71728): Remove once the pinned
    # vLLM is v0.35.0 or later (the patch already skips itself there).
    Patch("vllm_torchtpu.detok_prime_suffix:patch_detokenizer_prime_suffix", _ACTIVE),
    # KV cache, scheduling, and offloading.
    Patch("vllm_torchtpu:_patch_vllm_compact_mamba_streaming_input", _ACTIVE),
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
    # Hash-unit prefix hits for DCP inside the model (model_features
    # internal_dcp_fine_prefix, off by default).
    # TODO(https://github.com/vllm-project/vllm/issues/71725): Remove once vLLM's DCP
    # hybrid coordinator hits at the hash unit.
    Patch(
        "vllm_torchtpu.core.internal_dcp_fine_prefix:patch_internal_dcp_fine_prefix_hits",
        _ENGINE,
    ),
    Patch("vllm_torchtpu:_patch_vllm_mamba_split_scheduler_block_size", _ENGINE),
    Patch("vllm_torchtpu.core.prefill_only_mtp:patch_prompt_end_cut", _ENGINE),
    Patch("vllm_torchtpu:_patch_vllm_offloading_config_build", _ENGINE),
    Patch("vllm_torchtpu:_patch_vllm_offload_all_ranks_kv_bytes", _ENGINE),
    Patch("vllm_torchtpu:_patch_vllm_offload_fine_prefix_alignment", _ENGINE),
    Patch("vllm_torchtpu:_patch_vllm_hybrid_kv_load_failure_recovery", _ENGINE),
    Patch("vllm_torchtpu:_patch_vllm_abort_on_preemption", _ENGINE),
    Patch("vllm_torchtpu:_patch_vllm_raiden_pd_completion", _ENGINE),
    Patch("vllm_torchtpu:_patch_vllm_same_step_prefix_hits", _ENGINE),
    # TODO(vllm-project/vllm#69568): Remove this patch once vLLM declares
    # SchedulerOutput.scheduled_spec_decode_flags and adds a draft-planning hook.
    Patch("vllm_torchtpu.structured_decoding.gaad:patch_scheduler", _ENGINE),
    # TODO(vllm-project/vllm#75084): Remove this patch once the pinned vLLM
    # includes NewRequestData.packed_block_ids.
    Patch(
        "vllm_torchtpu.core.newreq_blkarr:patch_newreq_blkarr",
        _ENGINE,
        vllm_config=True,
    ),
    # TODO(https://github.com/vllm-project/vllm/pull/77240): Remove once vLLM
    # provides native SpinCondition wait/read hooks, spin_until_readable
    # integration, and EngineCoreProc init/idle hooks (replacing the
    # EngineCoreProc.__init__ and input_queue.get wrappers in spin_wait.py).
    Patch(
        "vllm_torchtpu.core.spin_wait:patch_spin_until_readable",
        ("engine_core",),
    ),
    # TODO(vllm-project/vllm#61281): Remove this patch and
    # RetainedCheckpointMambaManager once the pinned vLLM keeps a request's
    # prompt-boundary Mamba state until it is freed and frees it after the
    # request's attention blocks (vllm-project/vllm#61282).
    Patch(
        "vllm_torchtpu.core.mamba_checkpoint_retention:"
        "patch_mamba_checkpoint_free_order",
        _ENGINE,
    ),
    # TODO(vllm-project/vllm#66131): Remove this patch once the pinned vLLM
    # bounds the connector local hit by every full-attention group
    # (vllm-project/vllm#66132).
    Patch(
        "vllm_torchtpu.core.divergent_hybrid_hits:patch_divergent_hybrid_hits",
        _ENGINE,
    ),
    # TODO(https://github.com/vllm-project/vllm/pull/67171): Remove this patch
    # once the pinned vLLM rounds the packed state-group cap.
    Patch(
        "vllm_torchtpu.kv_cache_group_patches:patch_packed_state_group_anchor", _ENGINE
    ),
    Patch("vllm_torchtpu.kv_cache_group_patches:patch_kv_page_order", _ENGINE),
    Patch("vllm_torchtpu:_patch_vllm_kimi_kda_layer_counts", _ACTIVE),
    # Process setup and runner validation.
    Patch("vllm_torchtpu:_patch_multiproc_worker_global_rank_env", _ACTIVE),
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
        "vllm_torchtpu.model_loader_patches:patch_default_model_loader_page_cache",
        _ACTIVE,
    ),
    Patch("vllm_torchtpu.model_loader_patches:patch_moe_expert_write_staging", _ACTIVE),
    Patch("vllm_torchtpu.model_loader_patches:patch_expert_placement_routers", _ACTIVE),
    Patch("vllm_torchtpu.model_loader_patches:patch_attn_out_relayout_tags", _ACTIVE),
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
    Patch("vllm_torchtpu.layers.adapter.vision_attention", _ACTIVE),
    # The serving gc policy also owns the engine core's heap (gc_policy.py);
    # the worker arms the runner's at the end of warmup. Declared for _ENGINE
    # like every engine-core patch; in a worker it wraps a loop that never runs.
    Patch("vllm_torchtpu.gc_policy:install_engine_core", _ENGINE),
    # Out-of-tree FP32 rotary embedding (CUDA numerics). Must be registered
    # before any RotaryEmbedding is constructed at model load.
    Patch("vllm_torchtpu.layers.adapter.rotary_embedding", _ACTIVE),
    # Multimodal inputs: the API server decodes videos and runs the HF
    # processor; EngineCore and the TP workers copy the pixels.
    Patch(
        "vllm_torchtpu.multimodal.video_decode_patch:patch_opencv_one_pass_decode",
        _ACTIVE,
    ),
    Patch("vllm_torchtpu.multimodal.mm_resize_patch:patch_mm_resize_strips", _ACTIVE),
    Patch("vllm_torchtpu.multimodal.mm_host_copy_patch:patch_mm_host_copies", _ENGINE),
    # Platform runtime configuration.
    Patch(
        "vllm_torchtpu.platforms.tpu_platform:_configure_torchtpu_eager_mode", _ACTIVE
    ),
    Patch("vllm_torchtpu.platforms.tpu_platform:_unwrap_dynamic_compile_fns", _ACTIVE),
    Patch(
        "vllm_torchtpu.platforms.tpu_platform:_patch_api_server_kernel_reload_endpoint",
        _ACTIVE,
    ),
    # Shared-feature libtpu flags, before the process creates its PjRt client.
    Patch("vllm_torchtpu.env_override:apply_feature_libtpu_flags", _ACTIVE),
    # API server: segment-cached prompt tokenization (model_features
    # segment_tokenize, off by default); before the renderer is built.
    Patch("vllm_torchtpu.segment_tokenize:patch_renderer_segment_tokenize", _ACTIVE),
    # Data-parallel engine choice: engine cores publish, the front end routes.
    # Prefix affinity second, so it falls back to the backlog choice.
    Patch("vllm_torchtpu.core.dp_prompt_backlog:install_publisher_if_enabled", _ENGINE),
    Patch("vllm_torchtpu.core.dp_prompt_backlog:install_router_if_enabled", _ACTIVE),
    Patch("vllm_torchtpu.core.dp_prefix_affinity:install_if_enabled", _ACTIVE),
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
    # Before create_engine_config resolves --device-ids.
    Patch(
        "vllm_torchtpu.distributed.tpu_multiport_dp:install_device_ids_patch",
        ("plugin_load",),
    ),
    # With `tpu_emit_placement` set, logs the engine's parallel config from the
    # API server's lifespan startup.
    # TODO(https://github.com/vllm-project/vllm/issues/74698): Replace
    # with vLLM's startup hook once the pinned vLLM gives a platform one that
    # needs no `VLLM_PLUGINS` entry.
    Patch(
        "vllm_torchtpu.telemetry.placement_hook:_patch_api_server_placement_hook",
        _ACTIVE,
        vllm_config=True,
    ),
    # With `tpu_cpu_pinning` in `core` mode or `slice` mode with `engine` set,
    # pins each API-server process at lifespan startup.
    # TODO(https://github.com/vllm-project/vllm/issues/74698): Replace
    # with vLLM's startup hook once the pinned vLLM gives a platform one that
    # needs no `VLLM_PLUGINS` entry.
    Patch(
        "vllm_torchtpu.worker.cpu_pinning:patch_api_server_cpu_pin",
        _ACTIVE,
        vllm_config=True,
    ),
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
        "vllm_torchtpu.models.qwen3_vl.patch:maybe_patch_qwen3_vl_hf_text",
        ("platform_activation", "model_load"),
        model_config=True,
    ),
    Patch(
        "vllm_torchtpu.models.qwen3_vl.patch:maybe_patch_qwen3_vl_budget_inputs",
        ("platform_activation", "model_load"),
        model_config=True,
    ),
    Patch(
        "vllm_torchtpu.models.qwen3_vl.sequence_parallel_prefill:"
        "maybe_patch_qwen3_vl_sequence_parallel_prefill",
        ("platform_activation", "model_load"),
        model_config=True,
        vllm_config=True,
    ),
    Patch(
        "vllm_torchtpu.models.qwen3_vl.sequence_parallel_vision:"
        "maybe_patch_qwen3_vl_sequence_parallel_vision",
        ("platform_activation", "model_load"),
        model_config=True,
        vllm_config=True,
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
        "vllm_torchtpu.models.gemma4.patch:maybe_patch_gemma4_mm_dp_encoder",
        ("platform_activation", "model_load"),
        model_config=True,
    ),
    Patch(
        "vllm_torchtpu.models.bailing_moe_v3.patch:maybe_patch_bailing_moe_v3",
        ("platform_activation", "model_load"),
        model_config=True,
    ),
    Patch(
        "vllm_torchtpu.models.gemma4.patch:maybe_patch_gemma4_rmsnorm_fp8",
        ("platform_activation", "model_load"),
        model_config=True,
        vllm_config=True,
    ),
    Patch(
        "vllm_torchtpu.models.gemma4.patch:maybe_patch_gemma4_gated_mlp_fp8",
        ("platform_activation", "model_load"),
        model_config=True,
        vllm_config=True,
    ),
)

_applied: set[str] = set()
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
                    continue
                _applied.add(patch.target)
                applied.append(patch.target)
        finally:
            _active_stages.discard(stage)
            if applied:
                _logger.info(
                    "Completed TPU patch callbacks at %s: %s", stage, ", ".join(applied)
                )
