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

import importlib.util
import os
import time
import uuid
from typing import TYPE_CHECKING, Protocol, Union, cast

import portpicker
import torch
import vllm.envs as vllm_envs

# Ensure the "tpu" torch.compile backend is registered before vllm
# tries to use it (e.g. in @torch.compile decorators at import time).
from torch_tpu._internal import compile as _register_tpu_backend  # noqa: F401
from torch_tpu._internal.utils import hardware
from vllm.platforms.interface import Platform, PlatformEnum

from vllm_torchtpu import (
    additional_config_flags,
    envs,
    kv_cache_dtypes,
    model_features,
    patch_registry,
    rope_in_graph_flag,
)
from vllm_torchtpu.compilation import compile_options
from vllm_torchtpu.core.eagle_block_drop import apply_eagle_block_drop_override
from vllm_torchtpu.distributed.kv_transfer.connector_names import (
    RAIDEN_PD_CONNECTOR_NAMES,
    kv_connector_names,
)
from vllm_torchtpu.distributed.kv_transfer.raiden_pd_validation import (
    validate_raiden_pd_config,
)
from vllm_torchtpu.gqa_head_padding import pads_query_heads
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.model_loader_patches import (
    apply_default_runai_streamer_memory_limit,
)
from vllm_torchtpu.moe_reference_parity import get_moe_reference_parity
from vllm_torchtpu.platforms.build_app_patch import wrap_build_app
from vllm_torchtpu.platforms.pcp_validation import (
    PcpStaticSupportValidator,
    effective_step_token_budget,
    interleaved_max_local_tokens,
    is_interleaved_pcp_enabled,
    pcp_max_local_tokens,
    pcp_rank0_token_count,
    pcp_streaming_local_token_multiple,
)
from vllm_torchtpu.platforms.pp_validation import validate_pipeline_parallel_config
from vllm_torchtpu.platforms.tpu_block_size_utils import (
    unified_kv_layout_enabled,
    update_tpu_block_size_and_slot_config,
)
from vllm_torchtpu.spec_decode.dflash2_architectures import (
    CANDIDATE_HEAD_DRAFT_ARCHITECTURES,
)
from vllm_torchtpu.worker import cpu_pinning

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig
    from vllm.config.kernel import IrOpPriorityConfig
    from vllm.inputs import EngineInput
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.attention.backend import AttentionBackend
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig

    class _TpuAttentionBackend(Protocol):
        """Typing-only view of the TPU classmethods on our attention backends."""

        @staticmethod
        def get_page_size(vllm_config: VllmConfig) -> int: ...

        @staticmethod
        def get_min_page_size(vllm_config: VllmConfig) -> int: ...

        @classmethod
        def get_preferred_block_size(cls, default_block_size: int) -> int: ...

else:
    ModelConfig = None
    VllmConfig = None
    EngineInput = None
    PoolingParams = None
    AttentionBackendEnum = None
    SamplingParams = None
    SamplingType = None

logger = init_logger(__name__)

# Every map below is keyed on the number of devices in the slice, which is
# what world_size counts and what the slice builder sizes its worker address
# list against. How that key relates to the topology string differs by
# generation, so the maps cannot be merged:
#
#   - 2D Torus (v5e, v6e): one core per chip, T=1, so key == X*Y.
#   - 3D Torus (v4, v5p): two cores per chip, but megacore presents the pair
#     as a single device, so key == X*Y*Z and the trailing T=2 is not counted.
#   - 3D Torus (v7x / Ironwood): two cores per chip exposed as two separate
#     devices, so key == X*Y*Z*T, twice the chip count.
#   - TPU v8i: 3-tuple slice mesh topology with one device per chip, so key ==
#     the product of the three mesh dimensions.
#
# Multi-host TPU slice mesh topologies for 2D Torus architectures.
TPU_2D_TORUS_MULTIHOST_TOPOLOGY_MAP = {
    4: "2,2,1",
    8: "2,4,1",
    16: "4,4,1",
    32: "4,8,1",
    64: "8,8,1",
    128: "8,16,1",
    256: "16,16,1",
}

# Multi-host TPU slice mesh topologies for TPU v4 / v5p (4 devices per host).
TPU_3D_TORUS_MULTIHOST_TOPOLOGY_MAP = {
    8: "2,2,2,2",
    16: "2,2,4,2",
    32: "2,4,4,2",
    64: "4,4,4,2",
    128: "4,4,8,2",
    256: "4,8,8,2",
}

# TPU slice mesh topologies for TPU v7x / Ironwood, which exposes both cores
# of a chip as separate devices (two devices per chip): one 2x2x1 host
# (8 devices) plus the multi-host meshes above at twice their device counts.
TPU_3D_TORUS_DUAL_DEVICE_TOPOLOGY_MAP = {
    8: "2,2,1,2",
    16: "2,2,2,2",
    32: "2,2,4,2",
    64: "2,4,4,2",
    128: "4,4,4,2",
    256: "4,4,8,2",
    512: "4,8,8,2",
}

# Multi-host TPU slice mesh topologies for TPU v8i.
TPU_8I_MULTIHOST_TOPOLOGY_MAP = {
    4: "4,1,1",
    8: "4,2,1",
    12: "4,3,1",
    16: "4,4,1",
    20: "4,5,1",
    24: "4,6,1",
    28: "4,7,1",
    32: "4,8,1",
    64: "4,8,2",
    128: "4,8,4",
    256: "4,8,8",
    512: "4,8,16",
    1024: "4,8,32",
}

# TPU generations with a 2D Torus interconnect (3-tuple mesh geometry: X,Y,T).
# TPU v4, v5p, and v7 (Ironwood) use 3D Torus interconnects
# (4-tuple mesh geometry: X,Y,Z,T).
_TPU_2D_TORUS_GENERATIONS = ("v5e", "v6e")

# 3D Torus generations that expose two devices per chip. The device name
# surfaces as "TPU v7" from torch.tpu.get_device_name() and as "TPU7x" from the
# device-kind path, so both spellings have to match.
_TPU_DUAL_DEVICE_GENERATIONS = ("v7", "tpu7x")

# TPU v8i / TPU8i generations.
_TPU_8I_GENERATIONS = ("v8i", "tpu8i")


def get_tpu_multihost_topology(
    world_size: int,
    device_name: str | None = None,
) -> str:
    """Return the multi-host mesh topology string for a TPU cluster.

    `world_size` is the number of devices in the slice (one per worker), which
    is what the fallback maps are keyed on. The map is selected by generation
    because devices-per-chip varies; see the maps above.

    Resolution order:
    1. `TORCH_TPU_TOPOLOGY` environment variable (set by GKE).
    2. Fallback map for environments without TORCH_TPU_TOPOLOGY set.
    """
    env_val = os.environ.get("TORCH_TPU_TOPOLOGY")
    if env_val:
        # Automatically normalize standard 'AxBxC' syntax to PyTorch/XLA 'A,B,C'
        return env_val.replace("x", ",")

    if device_name is None:
        try:
            device_name = TpuPlatform.get_device_name()
        except Exception:
            device_name = ""

    device_name = device_name.lower()
    if any(gen in device_name for gen in _TPU_2D_TORUS_GENERATIONS):
        topo_map = TPU_2D_TORUS_MULTIHOST_TOPOLOGY_MAP
    elif any(gen in device_name for gen in _TPU_8I_GENERATIONS):
        topo_map = TPU_8I_MULTIHOST_TOPOLOGY_MAP
    elif any(gen in device_name for gen in _TPU_DUAL_DEVICE_GENERATIONS):
        topo_map = TPU_3D_TORUS_DUAL_DEVICE_TOPOLOGY_MAP
    else:
        topo_map = TPU_3D_TORUS_MULTIHOST_TOPOLOGY_MAP

    topo = topo_map.get(world_size)
    if topo is None:
        raise ValueError(
            f"Cannot find topology for {world_size} devices in {topo_map}. "
            "Please export TORCH_TPU_TOPOLOGY in your environment."
        )
    return topo


# ---------------------------------------------------------------------------
# Modules/attrs whose @torch.compile(dynamic=True) wrappers must be removed.
# Each entry is (module_path, function_name).
# ---------------------------------------------------------------------------
_DYNAMIC_COMPILE_TARGETS: list[tuple[str, str]] = [
    (
        "vllm.model_executor.layers.vocab_parallel_embedding",
        "get_masked_input_and_mask",
    ),
    ("vllm.model_executor.layers.fused_moe.router.grouped_topk_router", "grouped_topk"),
    ("vllm.utils.deep_gemm", "per_block_cast_to_fp8"),
]

_dynamic_compile_unwrapped = False

# Draft architectures TPUModelRunner does not implement: their feature name and
# the speculative method under which they are rejected (None: any method).
# XPress refiners exist only in vLLM's GPU speculator; DFlash candidate-head
# drafts remain rejected until a supported TPU drafter is registered (Ricursive
# and LiLiCorr stay rejected).
_UNSUPPORTED_DRAFT_ARCHITECTURES: dict[str, tuple[str, str | None]] = {
    "Qwen3XPressModel": ("xpress speculative decoding", "dflash"),
    "DFlashQwen3XPressModel": ("xpress speculative decoding", "dflash"),
    **dict.fromkeys(
        CANDIDATE_HEAD_DRAFT_ARCHITECTURES,
        ("DFlash candidate-head drafts", "dflash"),
    ),
    "ParseAuxMTPModel": ("Parse 3.5 MTP", None),
}
_UNSUPPORTED_ARCHITECTURES = {
    "Step5ForCausalLM": "Step5",
    "Step5ForConditionalGeneration": "Step5",
}


def _tpu_async_scheduling_incompatibility(vllm_config: VllmConfig) -> str | None:
    """Feature incompatible with TPUModelRunner's async scheduling, or None.

    The single list of what TPU's async scheduling does not support:
    speculative methods other than the EAGLE-style ones (ngram needs the
    sampled tokens on the host, which async scheduling defers), GaaD
    (plans draft rows from committed host grammar state), and pipeline
    parallelism. ``VllmConfig.__post_init__``
    (``_patch_vllm_tpu_runner_validation``) turns unrequested async scheduling
    (``async_scheduling is None``) off for them; under explicit
    ``async_scheduling=True``, ``check_and_update_config`` raises with the
    returned name. ``validate_pipeline_parallel_config`` runs first and rejects
    pipeline parallelism under async scheduling with a PP-specific remedy.
    """
    spec = vllm_config.speculative_config
    if spec is not None and not spec.use_eagle():
        return f"{spec.method}-based speculative decoding"
    # Imported here: the structured_decoding package imports vllm.config,
    # which needs the platform this module defines.
    from vllm_torchtpu.structured_decoding import gaad

    if gaad.is_enabled(vllm_config):
        return "GaaD"
    if vllm_config.parallel_config.pipeline_parallel_size > 1:
        return "pipeline parallelism"
    return None


def _validate_tpu_runner_features(vllm_config: VllmConfig) -> None:
    """Reject features TPUModelRunner does not implement.

    vLLM v0.33.0 rejected these for its V1 model runner
    (``VllmConfig._get_v1_model_runner_unsupported_features``), which TPU relied
    on; v0.34.0 removed V1 and that check with it. On TPU this runs from
    ``VllmConfig._validate_model_runner`` (``_patch_vllm_tpu_runner_validation``),
    where the V1 check ran. Prefill context parallelism, DSpark (with adaptive
    verification) and mixed sliding/full DFlash drafts are implemented by
    TPUModelRunner and stay allowed.
    """
    unsupported: list[str] = []
    spec = vllm_config.speculative_config
    if spec is not None:
        if spec.enable_adaptive_verification and spec.method != "dspark":
            unsupported.append("adaptive draft verification outside DSpark")
        if spec.draft_lm_head_quantization is not None:
            unsupported.append("draft lm_head quantization")
        draft_config = spec.draft_model_config
        for arch in (draft_config.architectures or []) if draft_config else []:
            entry = _UNSUPPORTED_DRAFT_ARCHITECTURES.get(arch)
            if entry is not None and entry[1] in (None, spec.method):
                unsupported.append(entry[0])
    model_config = vllm_config.model_config
    if model_config is not None:
        if model_config.is_diffusion:
            unsupported.append("diffusion models")
        if model_config.architecture in _UNSUPPORTED_ARCHITECTURES:
            unsupported.append(_UNSUPPORTED_ARCHITECTURES[model_config.architecture])
        # TPUModelRunner applies no custom logits processors: the copied
        # runner/vllm_v1 loader (_load_custom_logitsprocs) loads none, neither
        # these nor installed vllm.logits_processors plugins. Reject them
        # rather than ignore them silently, until TPU moves onto Model Runner
        # V2: https://github.com/vllm-project/vllm-torchtpu/issues/3723
        if model_config.logits_processors:
            unsupported.append("custom logits processors")
        # TraceReplayTracker forces plain chunks only, not verify chunks.
        if model_config.enable_trace_replay and spec is not None:
            unsupported.append("trace replay with speculative decoding")
    if vllm_config.parallel_config.enable_batch_sharded_sampling:
        unsupported.append("batch-sharded sampling")
    if unsupported:
        raise ValueError(
            f"TPU does not support: {', '.join(dict.fromkeys(unsupported))}"
        )


_tpu_kv_connectors_registered = False
_tpu_weight_transfer_engines_registered = False


def _configure_torchtpu_eager_mode() -> None:
    from torch import tpu

    previous_mode = tpu.eager_mode
    # Kernel-iteration mode keeps DEFER_NEVER: DEFER_AND_FUSE fuses the eager
    # region around the split-out Pallas ops into per-context device programs,
    # each of which recompiles after a kernel hot-swap. With DEFER_NEVER the
    # kernel program is context-free, so a swap costs one kernel compile.
    if envs.TPU_KERNEL_ITER_MODE:
        logger.info(
            "TorchTPU eager mode left at %s (TPU_KERNEL_ITER_MODE).", previous_mode.name
        )
        return
    tpu.eager_mode = tpu.EagerMode.DEFER_AND_FUSE
    logger.info(
        "TorchTPU eager mode configured: %s (previous=%s)",
        tpu.eager_mode.name,
        previous_mode.name,
    )


def _unwrap_dynamic_compile_fns() -> None:
    """Unwrap all known ``@torch.compile(dynamic=True)`` decorators in vllm.

    Safe to call multiple times; only the first call per process does work.
    Failures to import a module are silently ignored (the module may not be
    used at all in this configuration).
    """
    global _dynamic_compile_unwrapped
    if _dynamic_compile_unwrapped:
        return
    _dynamic_compile_unwrapped = True

    import importlib

    for module_path, fn_name in _DYNAMIC_COMPILE_TARGETS:
        try:
            mod = importlib.import_module(module_path)
        except (ImportError, ModuleNotFoundError):
            continue
        fn = getattr(mod, fn_name, None)
        if fn is not None and hasattr(fn, "__wrapped__"):
            setattr(mod, fn_name, fn.__wrapped__)
            logger.debug(
                "Unwrapped @torch.compile(dynamic=True) from %s.%s",
                module_path,
                fn_name,
            )


def _build_app_with_reload_endpoint(orig_build_app):
    """Adds ``POST /reload_kernel``; its body may override the modules to reload."""

    def build_app_with_reload(*args, **kwargs):
        app = orig_build_app(*args, **kwargs)
        from fastapi import Request
        from fastapi.responses import JSONResponse

        @app.post("/reload_kernel")
        async def reload_kernel(raw_request: Request):
            modules = None
            body = await raw_request.body()
            if body:
                import json

                modules = json.loads(body).get("modules")
            client = raw_request.app.state.engine_client
            # The next request after the swap pays the kernel compile; make
            # sure no batch is in flight while the workers swap.
            if hasattr(client, "wait_for_requests_to_drain"):
                await client.wait_for_requests_to_drain()
            results = await client.collective_rpc(
                "reload_kernels",
                timeout=1800,
                kwargs={"modules": modules},
            )
            return JSONResponse({"results": results})

        return app

    return build_app_with_reload


def _patch_api_server_kernel_reload_endpoint() -> bool | None:
    """Kernel-iteration mode only; ``False`` until a launcher module is loaded."""
    if not envs.TPU_KERNEL_ITER_MODE:
        return None
    if not wrap_build_app("_tpu_kernel_reload_patch", _build_app_with_reload_endpoint):
        return False
    logger.info(
        "Applied TPU patch: /reload_kernel dev endpoint (TPU_KERNEL_ITER_MODE)."
    )
    return None


def _validate_peer_replay_config(vllm_config: "VllmConfig | None" = None) -> None:
    """Fail fast on invalid peer-replay settings.

    Peer replay hands a compiled range to the host's other ranks through the
    compile cache (TpuCompilerAdaptor saves and replays the cache artifact),
    so with VLLM_DISABLE_COMPILE_CACHE=1 there is nothing to replay; with
    VLLM_USE_MEGA_AOT_ARTIFACT=1 a warm rank would skip the rank-dependent
    compile agreement (see below).
    `additional_config.peer_replay_scheduler` selects `'static'` (default) or
    `'claims'` and requires both `TPU_PARALLEL_PRECOMPILE=1` and
    `TPU_PRECOMPILE_PEER_REPLAY=1`.
    """
    from vllm_torchtpu.runner.utils import (
        PEER_REPLAY_RUN_ID_KEY,
        peer_replay_scheduler,
    )

    peer_replay_scheduler(vllm_config)
    if not (envs.TPU_PARALLEL_PRECOMPILE and envs.TPU_PRECOMPILE_PEER_REPLAY):
        return
    if vllm_config is not None and isinstance(vllm_config.additional_config, dict):
        vllm_config.additional_config.setdefault(
            PEER_REPLAY_RUN_ID_KEY, uuid.uuid4().hex[:12]
        )
    # Parse it now, so a bad value fails the launch rather than the precompile
    # that reads it after the model has loaded.
    envs.TPU_PRECOMPILE_PEER_WAIT_S  # noqa: B018
    if vllm_envs.VLLM_DISABLE_COMPILE_CACHE:
        raise ValueError(
            "TPU_PRECOMPILE_PEER_REPLAY=1 needs vLLM's compile cache: peer ranks "
            "share compiled ranges through it, so it does nothing with "
            "VLLM_DISABLE_COMPILE_CACHE=1. Unset VLLM_DISABLE_COMPILE_CACHE "
            "(point VLLM_CACHE_ROOT at a temporary directory for a cold start "
            "with nothing kept across runs) or set TPU_PRECOMPILE_PEER_REPLAY=0."
        )
    # The ranks agree after compiling a rank-dependent graph (agree_all_ranks
    # in compile_all_ranges). A rank whose ranges are in vLLM's compile cache
    # still runs compile_all_ranges (each range loads there) and so joins
    # that collective; only a mega AOT warm start builds the piecewise
    # backends from the artifact without it, which would leave its cold peers
    # waiting in the collective.
    if vllm_envs.VLLM_USE_MEGA_AOT_ARTIFACT:
        raise ValueError(
            "TPU_PRECOMPILE_PEER_REPLAY=1 does not work with "
            "VLLM_USE_MEGA_AOT_ARTIFACT=1: a rank that loads the mega artifact "
            "skips compile_all_ranges, so a peer compiling a rank-dependent "
            "graph would wait for it forever. Set VLLM_USE_MEGA_AOT_ARTIFACT=0 "
            "(the TPU default) or TPU_PRECOMPILE_PEER_REPLAY=0."
        )


def _validate_artifact_store_config(vllm_config: "VllmConfig") -> None:
    """Fail fast on `additional_config["tpu_artifact_store"]` with vLLM's
    compile cache off, as for peer replay.

    The store holds links to the artifacts vLLM's compile cache saves and
    replays them through it, so with VLLM_DISABLE_COMPILE_CACHE=1 it would do
    nothing. Also rejects a non-bool value.
    """
    from vllm_torchtpu.compilation.tpu_compiler import artifact_store_enabled

    if not artifact_store_enabled(vllm_config):
        return
    if vllm_envs.VLLM_DISABLE_COMPILE_CACHE:
        raise ValueError(
            "additional_config.tpu_artifact_store needs vLLM's compile cache: "
            "the store keeps and replays the artifacts it saves, so it does "
            "nothing with VLLM_DISABLE_COMPILE_CACHE=1. Unset "
            "VLLM_DISABLE_COMPILE_CACHE or set tpu_artifact_store to false."
        )


def _validate_executable_reload_config(vllm_config: "VllmConfig") -> None:
    """Warn at startup on settings degraded by VLLM_TPU_RELOAD_COMPILED_EXECUTABLE.

    Clearing torch_tpu's Tier-1 CompilationCache after each newly compiled
    bucket perturbs `per_entry_stats` telemetry and evicts earlier eager
    (`DEFER_AND_FUSE`) programs, which reload from Tier-2/Tier-3 on their next
    use or recompile when both caches are off.
    """
    if not envs.VLLM_TPU_RELOAD_COMPILED_EXECUTABLE:
        return
    if envs.VLLM_XLA_CHECK_RECOMPILATION:
        logger.warning_once(
            "VLLM_TPU_RELOAD_COMPILED_EXECUTABLE=1 clears torch_tpu's "
            "in-memory Tier-1 CompilationCache after each newly compiled "
            "bucket, which resets VLLM_XLA_CHECK_RECOMPILATION's cached-graph "
            "count and causes evicted eager programs reloaded on later steps "
            "to re-enter Tier-1 with read_count=1 and be reported as new "
            "graphs. Unset one of the two variables if you need accurate "
            "runtime recompilation reports."
        )
    tier2 = envs.TORCH_TPU_TIER2_COMPILATION_CACHE
    tier3 = envs.TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT
    pc = vllm_config.parallel_config
    dp_slice_size = int(os.environ.get("TORCH_TPU_DP_SIZE", "1") or 1)
    effective_world_size = int(
        max(
            pc.world_size_across_dp,
            pc.prefill_context_parallel_size,
            dp_slice_size,
        )
        * max(1, pc.nnodes)
    )
    tier2_enabled = tier2 != "disabled" and bool(
        tier2 or tier3 or effective_world_size > 1
    )
    if not tier2_enabled:
        logger.warning_once(
            "VLLM_TPU_RELOAD_COMPILED_EXECUTABLE=1 is enabled while both "
            "torch_tpu's Tier-2 (TORCH_TPU_TIER2_COMPILATION_CACHE=%r) and "
            "Tier-3 (TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=%r) caches are "
            "disabled. Clearing Tier-1 after each newly compiled bucket evicts "
            "earlier eager programs, which will recompile on their next use "
            "(potentially during serving). Set "
            "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT (or "
            "TORCH_TPU_TIER2_COMPILATION_CACHE=<name>, not 'disabled') to "
            "serve those reloads from cache instead.",
            tier2,
            tier3,
        )


def _validate_model_kv_cache_dtype(platform, vllm_config: "VllmConfig") -> None:
    """A --kv-cache-dtype a model directory registered serves only the
    architectures it was registered for (`vllm_torchtpu.kv_cache_dtypes`)."""
    cache_dtype = vllm_config.cache_config.cache_dtype
    if not isinstance(cache_dtype, str) or not kv_cache_dtypes.is_registered(
        cache_dtype
    ):
        return
    model_config = vllm_config.model_config
    if not platform.is_kv_cache_dtype_supported(cache_dtype, model_config):
        architectures = None if model_config is None else model_config.architectures
        raise ValueError(
            f"--kv-cache-dtype {cache_dtype!r} is not supported for "
            f"architectures {architectures}"
        )


def _validate_phased_profiling_config(vllm_config: "VllmConfig") -> None:
    """Fail fast on phased-profiling settings that would silently do nothing.

    Both mistakes below produce a run that looks healthy and writes no
    traces, which is only discovered once the benchmark has finished.
    """
    assert "phased_profiling_dir" not in cast(dict, vllm_config.additional_config), (
        "Legacy additional_config['phased_profiling_dir'] is no longer "
        "supported. Set USE_PHASED_PROFILER=true and "
        "--profiler-config.torch_profiler_dir=<dir> instead."
    )
    if envs.USE_PHASED_PROFILER:
        # torch_profiler_dir truthy already implies profiler == "torch";
        # ProfilerConfig's own validator rejects the dir without it.
        assert vllm_config.profiler_config.torch_profiler_dir, (
            "USE_PHASED_PROFILER is set but there is nowhere to write traces. "
            "Add --profiler-config.profiler=torch with "
            "--profiler-config.torch_profiler_dir=<dir>."
        )


def _validate_lora_config(vllm_config: "VllmConfig") -> None:
    """Rejects LoRA settings that the TPU LoRA path does not support yet.

    LoRA runs on a dense generative model without speculative decoding, on
    one chip or with tensor parallelism. Other settings fail here with the
    reason.

    The model's config hook has run by now, so padded query heads are already
    recorded on the model config.
    """
    lora_config = vllm_config.lora_config
    if lora_config is None:
        return
    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    unsupported = {
        # vLLM slices q_proj's LoRA B and o_proj's LoRA A by the checkpoint's
        # head layout. gqa_head_padding inserts zero heads into the layers, so
        # each rank would take the wrong slice of the adapter.
        "tensor_parallel_size that pads the query heads": pads_query_heads(
            model_config
        ),
        # vLLM does not wrap a sharded subclass of MergedColumnParallelLinear,
        # so the adapter weights of the GDN projections would be dropped.
        "tensor_parallel_size > 1 on a hybrid model": (
            parallel_config.tensor_parallel_size > 1 and model_config.is_hybrid
        ),
        # Untested; each DP engine has its own LoRA manager.
        "data_parallel_size > 1": parallel_config.data_parallel_size > 1,
        # Untested.
        "pipeline_parallel_size > 1": parallel_config.pipeline_parallel_size > 1,
        # The LoRA mapping covers every token of the step, but the forward
        # runs on a local slice of them.
        "prefill_context_parallel_size > 1": (
            parallel_config.prefill_context_parallel_size > 1
        ),
        # Untested.
        "decode_context_parallel_size > 1": (
            parallel_config.decode_context_parallel_size > 1
        ),
        # Verify steps sample several tokens per request, which the sampler
        # mapping does not cover, and the drafter shares the target's
        # embed_tokens, which LoRA wraps.
        "speculative decoding": vllm_config.speculative_config is not None,
        # FusedMoEWithLoRA requires a non-monolithic MoE; every TPU MoE method
        # is monolithic.
        "MoE models": model_config.is_moe,
        # The runner pads the request mapping to its bucket, but a pooler
        # hands vLLM's classification head one row per request, so the head
        # rejects the mapping. Embedding models are untested.
        "pooling models": model_config.runner_type == "pooling",
        # Untested; tensor parallelism runs vLLM's default LoRA sharding.
        "fully_sharded_loras": lora_config.fully_sharded_loras,
        # The TPU runner never sets the tower or connector mappings.
        "enable_tower_connector_lora": lora_config.enable_tower_connector_lora,
        # The LoRA ops multiply activations by LoRA weights without a cast.
        f"lora_dtype {lora_config.lora_dtype} differing from the model dtype "
        f"{model_config.dtype}": lora_config.lora_dtype != model_config.dtype,
    }
    rejected = [setting for setting, hit in unsupported.items() if hit]
    if rejected:
        raise ValueError(
            f"LoRA on TPU does not support {'; '.join(rejected)}. Change these "
            "settings or disable LoRA."
        )


def _validate_routed_experts_config(vllm_config: "VllmConfig") -> None:
    """Rejects `--enable-return-routed-experts` with the settings TPU capture
    does not handle yet; vLLM rejects others itself
    (`VllmConfig._verify_aux_output_compatibility`). `RoutedExpertsCapture`
    rejects MoE layers armed with a fused kernel once they load."""
    if not vllm_config.aux_output_config.enabled:
        return
    parallel_config = vllm_config.parallel_config
    unsupported = {
        **_route_misses_engine_tokens(parallel_config),
        # Placed layers pick expert slots, not checkpoint expert ids.
        "TPU_EXPERT_PLACEMENT": bool(envs.TPU_EXPERT_PLACEMENT),
        # Under async scheduling the next step starts after every scheduled
        # draft, trimmed ones included, but the step returns no row for a
        # trimmed draft, so vLLM's connector fails the step.
        "enable_adaptive_verification": (
            vllm_config.speculative_config is not None
            and vllm_config.speculative_config.enable_adaptive_verification
        ),
        # Untested.
        "kv_transfer_config": vllm_config.kv_transfer_config is not None,
        # vLLM builds a KV transfer config from this flag only after this
        # check runs, so the check above cannot see it.
        "--kv-offloading-size": (
            vllm_config.cache_config.kv_offloading_size is not None
        ),
    }
    rejected = [setting for setting, hit in unsupported.items() if hit]
    if rejected:
        raise NotImplementedError(
            "--enable-return-routed-experts on TPU does not support "
            f"{'; '.join(rejected)} yet. Change these settings or disable it."
        )


def _route_misses_engine_tokens(parallel_config) -> dict[str, bool]:
    """Each setting under which `route()` misses some of this engine's tokens (it
    routes only this rank's share, or a kernel picks the experts), and whether it
    is on: routed-experts capture and routing counts read what `route()` picks."""
    return {
        # Comes with fused EP v2, where SP pays off. With chunk pipelining or
        # FP8 all-gather, `route()` would also see only this rank's tokens.
        "MoE sequence parallelism (TPU_MOE_SEQUENCE_PARALLEL)": (
            parallel_config.use_sequence_parallel_moe
        ),
        # Experts are picked on this rank's share of the tokens.
        "TPU_K3_SP_PREFILL": envs.TPU_K3_SP_PREFILL,
        # The kernel picks experts itself, without `route()`.
        "MOE_FUSED_EP_KERNEL_IMPL=adaptive": (
            envs.MOE_FUSED_EP_KERNEL_IMPL == "adaptive"
        ),
    }


def _validate_routing_counts_config(vllm_config: "VllmConfig") -> None:
    """Rejects a routing counts directory that is not a local path, and the
    settings and models under which the first TP rank's `route()` does not see
    exactly its engine's tokens; `moe_routing_counts.setup` checks the layers."""
    if not additional_config_flags.moe_routing_counts_dir(vllm_config):
        return
    parallel_config = vllm_config.parallel_config
    model_config = vllm_config.model_config
    unsupported = {
        # vLLM gathers the PCP ranks' rows too.
        "PCP": parallel_config.prefill_context_parallel_size > 1,
        **_route_misses_engine_tokens(parallel_config),
        # Its MoE block picks the experts itself, without `route()`.
        "Qwen4Exp": model_config is not None
        and model_config.hf_text_config.model_type in _QWEN4_EXP_TEXT_MODEL_TYPES,
    }
    rejected = [setting for setting, hit in unsupported.items() if hit]
    if rejected:
        raise NotImplementedError(
            f"additional_config[{additional_config_flags.MOE_ROUTING_COUNTS_DIR_KEY!r}]"
            f" does not support {'; '.join(rejected)}."
        )


def _register_tpu_kv_connectors() -> None:
    """Register TPU-specific KV connectors in vLLM's factory name registry.

    Ensures connectors loaded dynamically via module paths (e.g., TPURaidenConnector,
    TPUMultiConnector, TPURaidenOffloadingConnector) are discoverable by name.

    Required for the API server metrics pipeline: TPUMultiConnector aggregates child
    connector statistics by looking up classes via get_connector_class_by_name().
    Without registry registration, the first metrics collection triggers an unhandled
    exception in the AsyncLLM output handler, causing HTTP 500 errors on
    subsequent requests.

    Invoked from check_and_update_config() in every process that builds a VllmConfig
    (including the API server). Defers imports lazily until connector names
    are accessed.
    """
    global _tpu_kv_connectors_registered
    if _tpu_kv_connectors_registered:
        return
    _tpu_kv_connectors_registered = True

    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    # Every Raiden P/D name (TPUConnector is an alias) loads the one class.
    for name in RAIDEN_PD_CONNECTOR_NAMES:
        KVConnectorFactory.register_connector(
            name,
            "vllm_torchtpu.distributed.kv_transfer.tpu_connector",
            "TPURaidenConnector",
        )
    for name, module_path in (
        (
            "TPUMultiConnector",
            "vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector",
        ),
        ("TPURaidenOffloadingConnector", "vllm_torchtpu.offload.raiden_connector"),
    ):
        KVConnectorFactory.register_connector(name, module_path, name)


def _padded_pages_remedy(vllm_config: VllmConfig, backend: type) -> str:
    """What the padded-pages log tells the user: a fix that works for this
    backend and chip, or why SEQ_ALONG_LANE pages were not chosen."""
    from vllm_torchtpu.layers.adapter.attention import (
        PallasBatchedRPAAttentionBackend,
        _is_tpu7x,
        _seq_along_lane_breaks_unified_pool,
        _seq_along_lane_config_blocker,
        _subpage_packing_beats_seq_along_lane,
    )

    if envs.VLLM_TPU_BLOCK_MAJOR_KV:
        return (
            "VLLM_TPU_BLOCK_MAJOR_KV=1 keeps them; its KV bundle allocates "
            "HEAD_ALONG_SUBLANE pages whatever the layout."
        )
    if _seq_along_lane_breaks_unified_pool(vllm_config):
        return (
            "The unified hybrid KV pool keeps them; it needs each token's page "
            "to be a whole number of 512-byte granules, which SEQ_ALONG_LANE "
            "pages would not be."
        )
    if backend is not PallasBatchedRPAAttentionBackend:
        # Suggest CUSTOM only where CUSTOM would switch.
        if PallasBatchedRPAAttentionBackend.seq_along_lane_reason(vllm_config):
            return "Use --attention-backend CUSTOM for unpadded SEQ_ALONG_LANE pages."
        if not _is_tpu7x():
            return (
                "SEQ_ALONG_LANE pages are chosen on their own only with "
                "--attention-backend CUSTOM on TPU7x."
            )
        blocker = _seq_along_lane_config_blocker(vllm_config)
        if blocker is not None:
            return (
                "--attention-backend CUSTOM would not choose SEQ_ALONG_LANE "
                f"pages on its own for this config either. {blocker}"
            )
        return (
            "--attention-backend CUSTOM would not choose SEQ_ALONG_LANE pages "
            "on its own for this config either; with CUSTOM, "
            "VLLM_KV_CACHE_LAYOUT=HND selects them where the kernel supports them."
        )
    # Name the gate that keeps them rather than an HND layout that would not
    # run, or would change nothing, here.
    blocker = _seq_along_lane_config_blocker(vllm_config)
    if blocker is not None:
        return f"SEQ_ALONG_LANE pages were not chosen for this config. {blocker}"
    if _subpage_packing_beats_seq_along_lane(vllm_config):
        return (
            "They are kept so sub-page packing can pool this model's attention "
            "page sizes; VLLM_KV_CACHE_LAYOUT=HND trades that for unpadded pages."
        )
    return (
        "SEQ_ALONG_LANE pages were not chosen for this config; "
        "VLLM_KV_CACHE_LAYOUT=HND selects them where the kernel supports them."
    )


def _move_seq_along_lane_first(layouts: list[str]) -> list[str]:
    """Stably move SEQ_ALONG_LANE names to the front of `layouts`, adding none
    the backend did not offer."""
    from vllm.v1.kv_cache_layout import KVCacheLayout as VllmKVCacheLayout

    from vllm_torchtpu.layers.adapter.attention import is_seq_along_lane_vllm_layout

    return sorted(
        layouts,
        key=lambda name: not is_seq_along_lane_vllm_layout(VllmKVCacheLayout[name]),
    )


def _register_tpu_weight_transfer_engines() -> None:
    """Register TPU weight transfer engines in vLLM's factory registry.

    Invoked from ``check_and_update_config()`` in processes that build a
    ``VllmConfig`` and from ``TPUWorker.load_model()`` in spawned worker
    processes. Defers imports lazily until a configured backend is created.
    """
    global _tpu_weight_transfer_engines_registered
    if _tpu_weight_transfer_engines_registered:
        return
    _tpu_weight_transfer_engines_registered = True

    from vllm.distributed.weight_transfer.factory import WeightTransferEngineFactory

    if "raiden" not in WeightTransferEngineFactory._registry:
        WeightTransferEngineFactory.register_engine(
            "raiden",
            "vllm_torchtpu.weight_sync.raiden_worker_sync",
            "RaidenWeightTransferEngine",
        )


class TpuPlatform(Platform):
    # Registered via the `vllm.platform_plugins` entry point in pyproject.toml.
    _enum = PlatformEnum.OOT
    device_name: str = "tpu"
    device_type: str = "tpu"
    dispatch_key: str = "PrivateUse1"
    ray_device_key: str = "TPU"
    dist_backend: str = "tpu_dist"
    device_control_env_var: str = "TPU_VISIBLE_CHIPS"
    ray_noset_device_env_vars: list[str] = ["RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS"]
    simple_compile_backend: str = "tpu"
    _is_hybrid: bool = False

    supported_quantization: list[str] = [
        "tpu_int8",
        "compressed-tensors",
        "awq",
        "fp8",
        "mxfp4",
        "modelopt_fp4",
        "modelopt_mixed",
        "deepseek_v4_fp8",
    ]

    additional_env_vars: list[str] = [
        "TPU_CHIPS_PER_HOST_BOUNDS",
        "TPU_HOST_BOUNDS",
        "TPU_MULTIHOST_BACKEND",
        "VLLM_MLA_DISABLE",
        "TPU_BACKEND_TYPE",
        "MIXED_Q_SPLIT",
        "MIXED_NUM_QUERIES_PER_BLOCK",
        "MIXED_NUM_KV_PAGES_PER_BLOCK",
        "ENABLE_QUANTIZED_MATMUL_KERNEL",
        "REQUANTIZE_BLOCK_SIZE",
        "REQUANTIZE_WEIGHT_DTYPE",
        "MOE_REQUANTIZE_BLOCK_SIZE",
        "MOE_REQUANTIZE_WEIGHT_DTYPE",
        "TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS",
        "TORCHINDUCTOR_AUTOGRAD_CACHE",
        "TORCH_TPU_SLICEBUILDER_ADDRESSES",
        "TORCH_TPU_TOPOLOGY",
        "TPU_KERNEL_ITER_MODE",
        "TPU_KERNEL_RELOAD_MODULES",
        "TPU_MOE_ROUTER_TOPK",
        "MOE_FUSED_EP_V2_SHARDED_PLAN",
        "MOE_FUSED_EP_V2_AGQ_MIN_LOCAL_TOKENS",
        "TPU_DP_VOCAB_PARALLEL",
        "MOE_FUSED_EP_ENABLE_W4A8",
        "MOE_FUSED_EP_KERNEL_IMPL",
        # Every EP rank must hold the same placement: a rank that served
        # without it would route to experts its peers no longer hold.
        "TPU_EXPERT_PLACEMENT",
        "VLLM_TPU_INDEXER_KV_CACHE_MODE",
        "TPU_DCP_INDEXER_A2A_MERGE",
        "TPU_DCP_INDEXER_A2A_MIN_TOKENS",
        "TPU_SKIP_MAMBA_SCHEDULER_BLOCKS",
        "TPU_USE_RAIDEN_KV_CACHE_MANAGER",
        "TPU_RAIDEN_GLM_ADMISSION",
        "TPU_KV_RESHARD_TRANSPORT",
        "TPU_PCP_KV_WORKSPACE_TOKENS",
        "TPU_PCP_KV_CHUNK_TOKENS",
        "TPU_RAIDEN_DATA_NICS",
    ]

    @classmethod
    def pre_register_and_update(
        cls, parser: "FlexibleArgumentParser | None" = None
    ) -> None:
        # vLLM calls this before EngineArgs builds the first VllmConfig, so the
        # pre_register patches see that config's __post_init__.
        patch_registry.apply("pre_register")
        if parser is not None:
            # Default EP weight filtering on for CLI entry points (`vllm serve`).
            # Both model loaders gate on MoE + EP (+ non-EPLB for Run:AI), so
            # this is a no-op for dense or non-EP runs while letting
            # --disable-ep-weight-filter / --config YAML opt-outs travel cleanly
            # through EngineArgs and pickled VllmConfig into spawned children.
            parser.set_defaults(enable_ep_weight_filter=True)

    # The "Platform" base class has import_kernels() that tries to import
    # vllm._C, which is not available in the TPU Platform setup.
    # Override it to do nothing so we won't cause confusing warning logs.
    @classmethod
    def import_kernels(cls) -> None:
        return

    @classmethod
    def import_ir_kernels(cls) -> None:
        """Register the TPU providers for vLLM IR ops on top of the built-ins.

        ``IrOpPriorityConfig.set_default`` calls this in every worker before
        installing the priorities from ``get_default_ir_op_priority``.
        """
        super().import_ir_kernels()
        import vllm_torchtpu.layers.adapter.ir_ops  # noqa: F401

    @classmethod
    def get_default_ir_op_priority(
        cls, vllm_config: "VllmConfig"
    ) -> "IrOpPriorityConfig":
        """Prefer the CUDA-numerics ``tpu`` RMSNorm providers over ``native``.

        See ``vllm_torchtpu/layers/adapter/ir_ops.py``. Users can still force
        ``native`` through ``--kernel-config`` for A/B comparisons.
        """
        from vllm.config.kernel import IrOpPriorityConfig

        from vllm_torchtpu.layers.adapter.ir_ops import TPU_IR_PROVIDER

        return IrOpPriorityConfig.with_default(
            ["native"],
            rms_norm=[TPU_IR_PROVIDER, "native"],
            fused_add_rms_norm=[TPU_IR_PROVIDER, "native"],
        )

    @classmethod
    def device_id_to_physical_device_id(cls, device_id: int) -> int:
        """Map logical DP/TP device id to a local physical TPU device.

        Under multi-core TPU (e.g. v7x with 2 cores per chip), the logical
        rank/device_id may exceed the physical chip count in TPU_VISIBLE_CHIPS.
        Wrap with modulo so every rank resolves to a valid local physical chip.
        """
        device_control_env = os.environ.get(cls.device_control_env_var, "")
        if device_control_env:
            device_ids = [s.strip() for s in device_control_env.split(",") if s.strip()]
            if device_ids:
                return int(device_ids[device_id % len(device_ids)])
        return int(device_id % max(1, cls.device_count()))

    @classmethod
    def device_count(cls) -> int:
        """Local physical chip count on this host, stable across contexts.

        Without this override, `device_count()` resolves dynamically to
        `torch.accelerator.device_count()`, which returns the *local* chip count
        outside any torch.distributed group but drops to 1 (chips bound to this
        rank) once a real multi-host `tpu_dist` process group is active — vLLM
        workers are one-process-per-chip, so every rank observes exactly 1 there.
        Callers like MessageQueue.create_from_process_group_single_reader use
        this value as "how many ranks share this host" (the CUDA convention,
        where device_count() stays host-wide regardless of the process's own
        device binding), so the dynamic proxy silently breaks cross-host
        same-node detection for every rank but the reader itself. Scanning
        /dev/vfio (or /dev/accel*) directly sidesteps the distributed
        context entirely and always returns the true local chip count.
        """
        from vllm_torchtpu.tpu_info import get_num_chips

        return get_num_chips()

    @classmethod
    def is_available(cls) -> bool:
        return torch.accelerator.is_available()

    @classmethod
    def current_device(cls) -> int:
        return torch.accelerator.current_device_index()

    @classmethod
    def current_device_index(cls) -> int:
        return torch.accelerator.current_device_index()

    @classmethod
    def set_device(cls, device: torch.device | int) -> None:
        torch.accelerator.set_device_index(device)

    @classmethod
    def set_device_index(cls, device: torch.device | int) -> None:
        torch.accelerator.set_device_index(device)

    @classmethod
    def synchronize(cls, device: torch.device | int | None = None) -> None:
        torch.accelerator.synchronize(device)

    @classmethod
    def current_stream(cls, device: torch.device | None = None) -> torch.Stream:
        return torch.accelerator.current_stream(device)

    @classmethod
    def set_stream(cls, stream: torch.Stream) -> None:
        torch.accelerator.set_stream(stream)

    @classmethod
    def get_worker_distributed_backend(cls, world_size: int) -> str:
        """Pick torch.distributed backend used by worker bootstrap.

        TPU collectives are not needed when world_size==1, and single-rank
        `tpu_dist` bootstrap is unstable in CI. Use `gloo` in that case while
        keeping `tpu_dist` for multi-rank runs.
        """
        if world_size == 1 and cls.dist_backend == "tpu_dist":
            return "gloo"
        return cls.dist_backend

    @classmethod
    def _prepare_singlehost_tpu_env(cls, world_size: int) -> None:
        """Set TORCH_TPU_* env vars needed by PjRt initialization.

        For world_size > 1, topology is looked up via PCI scan using
        world_size (not auto-detected chip count) so slicebuilder and topology
        match the actual number of workers. A single TPU does not need the
        distributed PjRt bootstrap.
        """
        os.environ.setdefault("TORCH_TPU_XPROF_SESSION_ID", str(time.time_ns()))

        if world_size == 1:
            os.environ.pop("WORLD_SIZE", None)
            return

        # PjRt's distributed bootstrap requires a native endpoint even when
        # vLLM uses a c10d FileStore. Select it once before spawning workers,
        # alongside the shared slice topology, so every rank inherits it.
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        if "MASTER_PORT" not in os.environ:
            os.environ["MASTER_PORT"] = str(portpicker.pick_unused_port())

        sb_addresses = os.environ.get("TORCH_TPU_SLICEBUILDER_ADDRESSES")
        sb_count = len(sb_addresses.split(",")) if sb_addresses else 0
        if sb_count != world_size:
            sb_ports = [portpicker.pick_unused_port() for _ in range(world_size)]
            os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] = ",".join(
                f"localhost:{p}" for p in sb_ports
            )

        # A per-engine DP config copy (data_parallel_size collapsed to 1,
        # see the caller) re-enters this function in a child process that
        # inherits TORCH_TPU_TOPOLOGY already computed for the *real* multi-
        # host slice by prepare_mp_multihost_dp_env. Only the single-host
        # PCI-scan lookup below needs a fresh call, and re-running it here
        # would fail: this process only has world_size's local share of
        # chips, not the whole cross-host slice.
        if "TORCH_TPU_TOPOLOGY" not in os.environ:
            os.environ["TORCH_TPU_TOPOLOGY"] = cls._get_tpu_topology(world_size)

    @classmethod
    def _get_tpu_topology(cls, world_size: int) -> str:
        """Return the torch_tpu-reported topology for the requested world size."""
        # TODO: Drop the private `hardware` import once a topology query public
        # API is available or when `_prepare_singlehost_tpu_env()` switches to
        # `torch.tpu.distributed.set_tpu_launch_env(nproc_per_node=...)`.
        topology = hardware.get_tpu_topology(world_size)
        if topology is None:
            raise ValueError("No TPU devices found.")
        return topology

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: "AttentionBackendEnum",
        attn_selector_config: "AttentionSelectorConfig",
        # vLLM's selector passes num_heads by keyword; unused here.
        num_heads: int | None = None,
        **kwargs,
    ) -> str:
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        # Ensure TPU attention backends (such as CUSTOM, which has no upstream
        # default) are registered in the scheduler process, which resolves the
        # backend for KV offloading without instantiating model layers.
        import vllm_torchtpu.layers.adapter.attention  # noqa: F401

        # Lazy: importing vllm_torchtpu.layers loads the model layers, which need
        # vllm.platforms while it is still loading (a cycle).
        from vllm_torchtpu.layers.adapter.attention_backend import (
            is_registered_attention_backend,
        )

        registered = is_registered_attention_backend(selected_backend)
        if attn_selector_config.use_mla:
            if registered:
                raise ValueError(
                    f"--attention-backend {selected_backend.name.lower()} does not "
                    "support MLA models; leave --attention-backend unset."
                )
            selected_backend = AttentionBackendEnum.FLASH_ATTN_MLA

        supported_backends = [
            AttentionBackendEnum.FLASH_ATTN,
            AttentionBackendEnum.CUSTOM,
            AttentionBackendEnum.FLASH_ATTN_MLA,
        ]
        if not registered and selected_backend not in supported_backends:
            if selected_backend is not None:
                logger.warning_once(
                    "Cannot use %s backend on TPU. Setting to FLASH_ATTN.",
                    selected_backend,
                )
            selected_backend = AttentionBackendEnum.FLASH_ATTN
        logger.info("Using %s backend.", selected_backend.name)
        return selected_backend.get_path()

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        from torch.tpu import get_device_name

        return get_device_name() or ""

    @classmethod
    def fp8_dtype(cls) -> torch.dtype:
        if cls.get_device_name().lower() == "tpu v6e":
            logger.info("Automatically using fp8_e5m2 for FP8 KV cache on TPU v6e.")
            return torch.float8_e5m2
        return torch.float8_e4m3fn

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        raise NotImplementedError

    @classmethod
    def get_current_memory_usage(
        cls, device: torch.types.Device | None = None
    ) -> float:
        if not torch.tpu.is_initialized():
            return 0.0
        free, total = torch.accelerator.get_memory_info(device)
        return float(total - free)

    @classmethod
    def is_async_output_supported(cls, enforce_eager: bool | None) -> bool:
        return False

    @classmethod
    def get_punica_wrapper(cls) -> str:
        return "vllm_torchtpu.lora.torch_punica_tpu.PunicaWrapperTPU"

    @classmethod
    def get_infinity_values(cls, dtype) -> tuple[float, float]:
        return torch.finfo(dtype).min, torch.finfo(dtype).max

    @classmethod
    def can_update_inplace(cls):
        return False

    @classmethod
    def inference_mode(cls):
        return True

    @classmethod
    def get_compile_backend(cls) -> str:
        return "vllm_torchtpu.compilation.tpu_compiler.TpuCompilerAdaptor"

    @classmethod
    def set_additional_forward_context(cls, *args, **kwargs) -> dict:
        """Move DP metadata onto the TPU for DP+EP.

        vLLM builds ``num_tokens_across_dp_cpu`` on CPU, but TPU compiled
        forwards require tensor arguments to be on device. The runner's counts
        (``_dp_num_tokens_across_dp``) stay alive and unchanged, so they are
        copied without blocking and the host does not wait for the device's
        queued work before each forward.
        """
        dp_metadata = kwargs.get("dp_metadata")
        if dp_metadata is not None:
            t = dp_metadata.num_tokens_across_dp_cpu
            if t.device.type == "cpu":
                # Lazy: importing vllm_torchtpu.layers loads the model layers,
                # which need vllm.platforms while it is still loading (a cycle).
                from vllm_torchtpu.layers.core.attention_metadata import (
                    is_persistent_h2d_source,
                )

                tpu_t = t.to("tpu", non_blocking=is_persistent_h2d_source(t))
                try:
                    dp_metadata.num_tokens_across_dp_cpu = tpu_t
                except Exception:
                    # Frozen dataclass fallback.
                    object.__setattr__(dp_metadata, "num_tokens_across_dp_cpu", tpu_t)
        return {}

    @classmethod
    def external_env_var_prefixes(cls) -> tuple[str, ...]:
        """Prefixes owned by a reader that has no registry to check against."""
        # vLLM-Omni reads its VLLM_OMNI_* knobs directly and has no registry.
        # Its stages call EngineArgs.create_engine_config with this class as
        # vLLM's current_platform (OmniTpuPlatform is only
        # current_omni_platform), so the prefix must be known here.
        if importlib.util.find_spec("vllm_omni") is not None:
            return ("VLLM_OMNI_",)
        return ()

    @classmethod
    def known_env_var_names(cls) -> set[str]:
        """Names this package reads or writes. Subclasses may extend it."""
        from vllm_torchtpu.env_validation import PACKAGE_WRITTEN_ENV_VARS

        return (
            set(envs.environment_variables)
            | set(cls.additional_env_vars)
            | PACKAGE_WRITTEN_ENV_VARS
        )

    @classmethod
    def validate_environ(cls, hard_fail: bool) -> None:
        """Reports set env vars that neither vLLM nor this package reads.

        Replaces vLLM's check, which flags every VLLM_* name missing from
        vLLM's registry, including this package's VLLM_TPU_* knobs.
        EngineArgs calls it once, in the front-end process; hard_fail is
        vLLM's --fail-on-environ-validation.
        """
        from vllm_torchtpu.env_validation import find_unread_env_vars

        unread = find_unread_env_vars(
            os.environ,
            cls.known_env_var_names(),
            vllm_envs.environment_variables,
            cls.external_env_var_prefixes(),
        )
        if not unread:
            return
        message = (
            "Environment variables that nothing reads (unset them, or fix the "
            "name): " + ", ".join(str(u) for u in unread)
        )
        if hard_fail:
            raise ValueError(message)
        logger.warning(message)

    @classmethod
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        assert "sharding" not in cast(dict, vllm_config.additional_config), (
            "Legacy additional_config['sharding'] is no longer supported. "
            "Use --data-parallel-size and --enable-expert-parallel instead."
        )
        from vllm_torchtpu.compilation import helper_cache

        _validate_model_kv_cache_dtype(cls, vllm_config)
        _validate_phased_profiling_config(vllm_config)
        _validate_peer_replay_config(vllm_config)
        helper_cache.helper_compile_cache_enabled(vllm_config)
        _validate_artifact_store_config(vllm_config)
        # A malformed tpu_compile section fails here, where the config is first
        # known, not in each worker that arms the options.
        compile_options.get(vllm_config)
        from vllm_torchtpu.executors import ray_rendezvous

        ray_rendezvous.validate(vllm_config)
        if "USE_MOE_EP_KERNEL" in os.environ:
            raise ValueError(
                "USE_MOE_EP_KERNEL is no longer supported and enables "
                "nothing. Unset it; the fused expert-parallel MoE kernel is "
                "USE_MOE_FUSED_EP_KERNEL=1."
            )
        for name in ("TPU_MOE_TOPK_WEIGHTS_FLOAT32", "TPU_MOE_PACKED_DISPATCH"):
            if name in os.environ:
                raise ValueError(
                    f"{name} is no longer supported. Unset it. To enable it, "
                    f"pass --additional-config '{{\"{name.lower()}\": true}}'."
                )
        if "USE_TPU_PCP_MANAGER" in os.environ:
            raise ValueError(
                "USE_TPU_PCP_MANAGER has been removed; PcpManager is now always "
                "used when --prefill-context-parallel-size > 1. Unset it."
            )
        if envs.TPU_USE_ROUTING_MOE and envs.USE_MOE_FUSED_EP_KERNEL:
            raise ValueError(
                "TPU_USE_ROUTING_MOE is exclusive with USE_MOE_FUSED_EP_KERNEL "
                "and MOE_FUSED_EP_KERNEL_IMPL. Set only one of them."
            )
        _validate_routing_moe_gmm_vmem_fraction(vllm_config)
        # Rejects non-bool MoE reference-parity values before any worker starts.
        get_moe_reference_parity(vllm_config)
        # Likewise for non-bool in-graph RoPE, dense SP, SP prefill or MoE scatter
        # values.
        rope_in_graph_flag.in_graph_enabled(vllm_config)
        for key in (
            additional_config_flags.DENSE_SEQUENCE_PARALLEL_KEY,
            additional_config_flags.FUSED_RMSNORM_FP8_KEY,
            additional_config_flags.FUSED_GATED_MLP_FP8_KEY,
            additional_config_flags.SEQUENCE_PARALLEL_PREFILL_KEY,
            additional_config_flags.SEQUENCE_PARALLEL_VISION_KEY,
            additional_config_flags.MOE_REMOTE_SCATTER_KEY,
            additional_config_flags.MOE_PACKED_DISPATCH_KEY,
            additional_config_flags.ATTN_BATCHED_RPA_KEY,
            additional_config_flags.EMIT_PLACEMENT_KEY,
            additional_config_flags.STAGE3_PARK_SEND_REGISTRATION_KEY,
            additional_config_flags.NEWREQ_BLKARR_KEY,
        ):
            additional_config_flags.additional_config_bool(vllm_config, key)
        # Likewise for a non-bool CPU pinning or deferred KV connector value.
        cpu_pinning.enabled(vllm_config)
        additional_config_flags.defer_kv_connector_init_enabled(vllm_config)
        # And a routing counts directory that is not a local path.
        additional_config_flags.moe_routing_counts_dir(vllm_config)
        # Validate RL Raiden additional_config keys before any worker starts
        # (deferred import keeps weight_sync out of early platform load).
        from vllm_torchtpu.weight_sync.raiden_worker_sync import (
            get_raiden_sync_config,
        )

        get_raiden_sync_config(vllm_config)
        # Before the activation patches: some install only for the features
        # the served model directory turns on.
        from vllm_torchtpu import tpu_info

        model_features.configure(vllm_config)
        tpu_info.configure_num_chips(vllm_config)
        patch_registry.apply(
            "platform_activation",
            model_config=vllm_config.model_config,
            vllm_config=vllm_config,
        )
        _register_tpu_kv_connectors()
        _register_tpu_weight_transfer_engines()
        # Apply before VllmConfig is pickled so EngineCore and all workers see
        # the same setting.
        apply_eagle_block_drop_override(vllm_config)

        if vllm_envs.VLLM_TPU_USING_PATHWAYS:
            raise NotImplementedError(
                "Pathways is not supported by vllm-torchtpu. "
                "Unset VLLM_TPU_USING_PATHWAYS."
            )
        cache_dtype = vllm_config.cache_config.cache_dtype
        if isinstance(cache_dtype, str) and cache_dtype.lower().strip().startswith(
            "turboquant_"
        ):
            from vllm_torchtpu.layers.adapter.turboquant_config import (
                check_turboquant_sparse_mla_config,
            )

            check_turboquant_sparse_mla_config(vllm_config)

        parallel_config = vllm_config.parallel_config
        scheduler_config = vllm_config.scheduler_config
        # TPU's page geometry and block-size selection depend on layout while
        # loading the model, before engine-core's post-load resolution. Resolve
        # explicitly here through vLLM's API and publish the same CacheConfig
        # value to workers, rather than maintaining a process-global getter.
        from vllm.v1.attention.backends.registry import AttentionBackendEnum
        from vllm.v1.attention.backends.utils import (
            get_flashinfer_layout_string,
            resolve_kv_cache_layout,
        )
        from vllm.v1.kv_cache_layout import KVCacheLayout as VllmKVCacheLayout

        from vllm_torchtpu.layers.adapter.attention import (
            PallasAttentionBackend,
            PallasBatchedRPAAttentionBackend,
            SeqAlongLaneReason,
            _has_head_size_64_layer,
            _padded_kv_heads_costing_capacity,
        )

        # Lazy: importing vllm_torchtpu.layers loads the model layers, which need
        # vllm.platforms while it is still loading (a cycle).
        from vllm_torchtpu.layers.adapter.attention_backend import (
            is_registered_attention_backend,
        )

        selected_backend = vllm_config.attention_config.backend
        if is_registered_attention_backend(selected_backend):
            assert selected_backend is not None
            backend = selected_backend.get_class()
            if not issubclass(backend, PallasAttentionBackend):
                raise TypeError(
                    f"--attention-backend {selected_backend.name.lower()} resolves "
                    f"to {backend.__qualname__}, not a PallasAttentionBackend."
                )
        elif selected_backend == AttentionBackendEnum.CUSTOM:
            backend = PallasBatchedRPAAttentionBackend
        else:
            backend = PallasAttentionBackend
        supported = [layout.name for layout in backend.supported_kv_cache_layouts()]
        # An explicit VLLM_KV_CACHE_LAYOUT or a layout already on CacheConfig
        # decides the layout; the preference only reorders an open choice.
        # Captured before resolve_kv_cache_layout, which sets kv_cache_layout
        # as a side effect.
        no_explicit_layout = (
            vllm_config.cache_config.kv_cache_layout is None
            and vllm_envs.VLLM_KV_CACHE_LAYOUT is None
        )
        seq_along_lane_reason = (
            backend.seq_along_lane_reason(vllm_config) if no_explicit_layout else None
        )
        if vllm_config.model_config is not None and any(
            arch in vllm_config.model_config.architectures
            for arch in ("DeepseekV4ForCausalLM", "DeepseekV41ForCausalLM")
        ):
            supported = ["BLHNC"]
        elif seq_along_lane_reason is not None:
            supported = _move_seq_along_lane_first(supported)
        layout = resolve_kv_cache_layout(vllm_config, [supported])
        padded_heads = (
            _padded_kv_heads_costing_capacity(vllm_config)
            if no_explicit_layout
            else None
        )
        if (
            layout is VllmKVCacheLayout.LBHNC
            and seq_along_lane_reason is SeqAlongLaneReason.VERIFY
        ):
            assert vllm_config.speculative_config is not None
            logger.info_once(
                "Speculative decoding (%s) on %s: using SEQ_ALONG_LANE (LBHNC) "
                "KV cache pages for the verify step. Set "
                "VLLM_KV_CACHE_LAYOUT=NHD to keep HEAD_ALONG_SUBLANE pages.",
                vllm_config.speculative_config.method,
                backend.__name__,
            )
        elif (
            layout is VllmKVCacheLayout.LBHNC
            and seq_along_lane_reason is SeqAlongLaneReason.UNPADDED
        ):
            logger.info_once(
                "KV cache pages (kv_cache_dtype=%s, %d KV heads per rank) would "
                "be padded on HEAD_ALONG_SUBLANE pages; using SEQ_ALONG_LANE "
                "(LBHNC) KV cache pages instead. Set VLLM_KV_CACHE_LAYOUT=NHD "
                "to keep HEAD_ALONG_SUBLANE pages.",
                vllm_config.cache_config.cache_dtype,
                padded_heads,
            )
        elif (
            # FLASH_ATTN resolves BLNHC under VLLM_TPU_BLOCK_MAJOR_KV, which
            # pads on heads as LBNHC does.
            layout in (VllmKVCacheLayout.LBNHC, VllmKVCacheLayout.BLNHC)
            and no_explicit_layout
            and padded_heads is not None
        ):
            # No layout was set and the padding costs KV cache. Either the
            # backend offers no SEQ_ALONG_LANE pages, or seq_along_lane_reason
            # returned None (a hard blocker, a speculative method not measured
            # on them such as EAGLE3, or sub-page packing that leaves some
            # layer's page below what a layer region takes on SEQ_ALONG_LANE
            # pages).
            logger.info_once(
                "KV cache pages (kv_cache_dtype=%s, %d KV heads per rank) are "
                "padded on HEAD_ALONG_SUBLANE (NHD) pages. %s",
                vllm_config.cache_config.cache_dtype,
                padded_heads,
                _padded_pages_remedy(vllm_config, backend),
            )
        # The hd64 kernel allocates HEAD_ALONG_SUBLANE pages even under HND.
        if (
            layout is VllmKVCacheLayout.LBHNC
            and vllm_config.model_config is not None
            and _has_head_size_64_layer(vllm_config.model_config)
        ):
            raise NotImplementedError(
                "VLLM_KV_CACHE_LAYOUT=HND selects the SEQ_ALONG_LANE KV cache "
                "layout, which the head_dim==64 RPA kernel does not "
                "implement. Use VLLM_KV_CACHE_LAYOUT=NHD for this model."
            )
        if model_features.current().batched_rpa_kv_page_runs:
            _validate_kv_page_runs_config(
                vllm_config,
                batched_backend=issubclass(backend, PallasBatchedRPAAttentionBackend),
                seq_along_lane=layout is VllmKVCacheLayout.LBHNC,
            )
        kv_cache_layout = get_flashinfer_layout_string(layout)
        pcp_config = PcpStaticSupportValidator.validate_platform_config(
            vllm_config,
            kv_cache_layout=kv_cache_layout,
        )
        pcp_size = pcp_config.pcp_size
        if pcp_config.enabled:
            logger.info(
                "Using vLLM native multiprocess PCP world; PCP is not "
                "represented as a JAX mesh axis."
            )
        validate_pipeline_parallel_config(vllm_config)
        if vllm_config.parallel_config.pipeline_parallel_size > 1:
            # Engines built in this process (VLLM_ENABLE_V1_MULTIPROCESSING=0)
            # get the hand-off's engine side here; engine-core processes
            # install it again on their side.
            from vllm_torchtpu.distributed.pp_engine import (
                patch_executor_for_pp_buffered,
            )

            patch_executor_for_pp_buffered(vllm_config)
            _configure_pipeline_chunks(vllm_config)

        from vllm.config import CompilationMode

        compilation_config = vllm_config.compilation_config
        if compilation_config.mode == CompilationMode.NONE:
            # --enforce-eager is set
            pass
        else:
            compilation_config.mode = CompilationMode.VLLM_COMPILE

        # Compile whole graphs by default (TPU handles the full graph), but
        # keep explicit boundaries a model config hook or the caller declared:
        # model hooks run before this, in VllmConfig.try_verify_and_update_config.
        if compilation_config.splitting_ops is None:
            compilation_config.splitting_ops = []

        # Kernel-iteration mode splits the compiled graph at the Pallas RPA
        # custom ops so they execute eagerly outside the compiled pieces.
        # Together with the cache-key scoping in tpu_compiler.py this lets a
        # kernel-source edit reuse the cached backbone executables, and lets
        # /reload_kernel swap the kernel in a running server. Op instance ids
        # are allocated at model build, so list every id the registry could
        # plausibly allocate (should_split does exact name matching).
        if envs.TPU_KERNEL_ITER_MODE:
            rpa_ops = [
                f"pallas::{prefix}_{i}"
                for prefix in ("rpa_kernel", "rpa_kernel_batched")
                for i in range(64)
            ]
            declared = set(compilation_config.splitting_ops)
            compilation_config.splitting_ops.extend(
                rpa_op for rpa_op in rpa_ops if rpa_op not in declared
            )
        else:
            # The RPA ops donate kv_cache unless TPU_KERNEL_ITER_MODE is set
            # (layers/adapter/attention.py); run eagerly at a graph boundary,
            # the donation would kill the buffer the next piece still reads.
            rpa_boundaries = [
                op
                for op in compilation_config.splitting_ops
                if op.startswith("pallas::rpa_kernel")
            ]
            if rpa_boundaries:
                raise ValueError(
                    f"compilation_config.splitting_ops splits at RPA kernels "
                    f"({rpa_boundaries[:2]}...) without TPU_KERNEL_ITER_MODE; "
                    "set TPU_KERNEL_ITER_MODE=1 or drop those boundaries."
                )

        # Disable inductor-specific fusion passes (CUDA/ROCm only).
        pass_config = compilation_config.pass_config
        pass_config.fuse_norm_quant = False
        pass_config.fuse_act_quant = False
        pass_config.fuse_attn_quant = False
        pass_config.eliminate_noops = False
        pass_config.fuse_allreduce_rms = False
        pass_config.fuse_act_padding = False
        pass_config.fuse_rope_kvcache = False
        pass_config.fuse_rope_kvcache_cat_mla = False
        pass_config.fuse_qk_norm_rope_kvcache = False
        pass_config.enable_qk_norm_rope_fusion = False
        pass_config.fuse_mla_dual_rms_norm = False

        # Set compile_sizes to match the token padding buckets used by
        # TPUModelRunner. These are the exact shapes PiecewiseBackend
        # will compile for.
        if compilation_config.compile_sizes is None:
            scheduler_config = vllm_config.scheduler_config
            budget = scheduler_config.max_num_batched_tokens
            extra_bucket_sizes = list(envs.TPU_TOKEN_BUCKET_EXTRA)
            if envs.TPU_TOKEN_BUCKET_LINEAR:
                extra_bucket_sizes += _get_linear_token_paddings(
                    budget,
                    vllm_config.model_config.max_model_len
                    + scheduler_config.max_num_seqs,
                )
            max_token_size = budget
            if is_interleaved_pcp_enabled(vllm_config):
                max_token_size = max(
                    max_token_size, pcp_streaming_local_token_multiple()
                )
            compilation_config.compile_sizes = cast(
                list[int | str],
                _get_token_paddings(
                    min_token_size=16,
                    max_token_size=max_token_size,
                    extra_bucket_sizes=extra_bucket_sizes,
                ),
            )
        else:
            # TPU never expands vLLM's "cudagraph_capture_sizes" placeholder
            # (no static graph mode), and the runner needs integer buckets.
            if strings := [
                s for s in compilation_config.compile_sizes if isinstance(s, str)
            ]:
                raise ValueError(
                    f"compile_sizes entries must be integers on TPU, got {strings}. "
                    "List the token sizes to compile instead."
                )
            compilation_config.compile_sizes = sorted(compilation_config.compile_sizes)

        if envs.TPU_MOE_SEQUENCE_PARALLEL:
            _configure_sequence_parallel_moe(vllm_config)
        _validate_dense_sequence_parallel(vllm_config)
        _validate_sequence_parallel_prefill(vllm_config)
        _validate_sequence_parallel_vision(vllm_config)
        _validate_moe_remote_scatter(vllm_config)
        _validate_attn_batched_rpa(vllm_config)
        # After the sequence-parallel filter, which can drop the largest size.
        _validate_token_budget_fits_compile_sizes(vllm_config)

        # Clear compile_ranges_split_points — TPU always pads to exact
        # compile_sizes so catch-all ranges are never used.
        compilation_config.compile_ranges_split_points = []

        # Backed dynamic shapes 0/1-specialize a size-1 compile into a static
        # retrace that trips PiecewiseBackend's single-entry assert;
        # size-oblivious backed shapes keep the graph dynamic at size 1.
        from vllm.config.compilation import DynamicShapesType

        dynamic_shapes_config = compilation_config.dynamic_shapes_config
        if (
            1 in compilation_config.compile_sizes
            and dynamic_shapes_config.type == DynamicShapesType.BACKED
        ):
            dynamic_shapes_config.type = DynamicShapesType.BACKED_SIZE_OBLIVIOUS
            logger.info(
                "compile_sizes contains 1, which backed dynamic shapes "
                "cannot compile (0/1 specialization); switching to "
                "backed_size_oblivious dynamic shapes."
            )

        model_config = vllm_config.model_config

        if model_config is not None and model_config.dtype in (
            torch.float16,
            torch.float32,
        ):
            logger.warning(
                "The TPU backend currently does not support %s. "
                "Using bfloat16 instead.",
                model_config.dtype,
            )
            lora_config = vllm_config.lora_config
            if lora_config is not None and lora_config.lora_dtype != torch.bfloat16:
                # vLLM resolves lora_dtype "auto" to the model dtype before this
                # hook, so "auto" and an explicit value look the same here. The
                # LoRA weights must be in the dtype the model runs in.
                logger.warning(
                    "Using bfloat16 for LoRA instead of %s.", lora_config.lora_dtype
                )
                lora_config.lora_dtype = torch.bfloat16
            model_config.dtype = torch.bfloat16
        # After the bfloat16 switch, so lora_dtype is checked against the
        # dtype the model runs in.
        _validate_lora_config(vllm_config)
        _validate_routed_experts_config(vllm_config)
        _validate_routing_counts_config(vllm_config)

        scheduler_config = vllm_config.scheduler_config
        cache_config = vllm_config.cache_config

        is_hybrid = model_config.is_hybrid if model_config is not None else False
        speculative_config = vllm_config.speculative_config
        if speculative_config is not None and (
            speculative_config.rejection_sample_method not in ("standard", "synthetic")
        ):
            raise NotImplementedError(
                "TPU supports rejection_sample_method 'standard' and 'synthetic' "
                f"(got {speculative_config.rejection_sample_method!r})."
            )
        is_attention_free = (
            model_config.is_attention_free if model_config is not None else False
        )
        # Imported here: the structured_decoding package imports vllm.config,
        # which needs the platform this module defines.
        from vllm_torchtpu.structured_decoding import gaad

        gaad.check_config(vllm_config)
        if (
            scheduler_config.async_scheduling
            and (incompat := _tpu_async_scheduling_incompatibility(vllm_config))
            is not None
        ):
            # Pipeline parallelism under async scheduling is rejected earlier,
            # by validate_pipeline_parallel_config with its own remedy.
            raise NotImplementedError(
                f"Async scheduling with {incompat} is not supported on TPU; "
                "Run with async_scheduling=False."
            )
        # Real hybrid prefix hits need pooled Mamba state seed copies.
        # DecodeBench installs synthetic state for each request instead.
        transfer_config = vllm_config.kv_transfer_config
        is_decode_bench = (
            transfer_config is not None
            and transfer_config.kv_connector == "DecodeBenchConnector"
        )
        if is_hybrid and cache_config.enable_prefix_caching and not is_decode_bench:
            if cache_config.mamba_cache_mode != "align":
                raise NotImplementedError(
                    "Prefix caching on hybrid Mamba models requires "
                    "mamba_cache_mode='align' (got "
                    f"{cache_config.mamba_cache_mode!r})."
                )
            if not unified_kv_layout_enabled(vllm_config):
                # Seed copies live on the pooled path only, so the per-layer
                # layout restores no Mamba state on a prefix-cache hit and
                # would silently generate from an unrelated slot.
                raise NotImplementedError(
                    "Prefix caching on hybrid Mamba models requires the "
                    "unified KV pool; remove "
                    "TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=0."
                )
        if (
            is_attention_free
            and cache_config.enable_prefix_caching
            and not is_decode_bench
        ):
            raise NotImplementedError(
                "Prefix caching on attention-free models is not yet "
                "supported on TPU; run with --no-enable-prefix-caching."
            )

        parallel_config = vllm_config.parallel_config
        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = "vllm_torchtpu.worker.tpu_worker.TPUWorker"
        # Each TPU worker sees only its own device, not `tpu:<local_rank>`, so
        # keep DP batch sync on the CPU group even without async scheduling.
        parallel_config.disable_nccl_for_dp_synchronization = True
        _validate_executable_reload_config(vllm_config)

        # Before the branches below: the --nnodes and Ray branches would accept
        # the single-host multi-port DP option without applying it.
        from vllm_torchtpu.distributed import tpu_multiport_dp

        tpu_multiport_dp.validate(vllm_config)

        multihost_backend = envs.TPU_MULTIHOST_BACKEND
        if multihost_backend != "ray" and parallel_config.nnodes > 1:
            # Genuine multi-host run without Ray: each host runs its own
            # `vllm serve --nnodes N --node-rank R [--headless]` process and
            # spawns its local TP-slice workers via TpuMultiprocExecutor.
            # Unlike the Ray path there's no actor system to discover peer
            # hosts, so a TCPStore rendezvous fills in the TORCH_TPU_* env
            # vars (slicebuilder addresses, ICI topology, TPU_NUM_HOSTS/
            # NODE_RANK of every host, or of the host's own slice when the
            # pipeline spans slices) before workers are forked. This must be
            # checked before the "not multihost_backend" single-host branch
            # below: an unset TPU_MULTIHOST_BACKEND still means "mp" whenever
            # --nnodes > 1 was actually passed.
            from vllm_torchtpu.distributed.pp_slices import pipeline_slices
            from vllm_torchtpu.distributed.tpu_mp_multihost import (
                prepare_mp_multihost_env,
            )

            # validate_pipeline_parallel_config resolved the slices above.
            prepare_mp_multihost_env(parallel_config, pipeline_slices(vllm_config))
            logger.info(
                "Force using TpuMultiprocExecutor for TPU multi-host "
                "(nnodes=%d, node_rank=%d).",
                parallel_config.nnodes,
                parallel_config.node_rank,
            )
            from vllm_torchtpu.executors.tpu_multiproc_executor import (
                TpuMultiprocExecutor,
            )

            parallel_config.distributed_executor_backend = TpuMultiprocExecutor
        elif multihost_backend == "mp" or not multihost_backend:
            # Single host, or genuine multi-host DP without --nnodes (this
            # host owns only a slice of data_parallel_size via
            # --data-parallel-size-local / --data-parallel-start-rank).
            dp_size = parallel_config.data_parallel_size
            if dp_size > 1:
                # vLLM may pass per-engine ParallelConfig objects to workers
                # with data_parallel_size collapsed to 1. Preserve the original
                # single-host DP size for TorchTPU rank/env setup.
                # TODO(https://github.com/google-pytorch/torch_tpu/issues/6757):
                # Remove TORCH_TPU_DP_SIZE once TorchTPU physical chip/PjRt
                # binding no longer depends on torchrun-style
                # RANK/LOCAL_RANK/WORLD_SIZE before vLLM distributed init.
                os.environ["TORCH_TPU_DP_SIZE"] = str(dp_size)
                # Single-host --data-parallel-multi-port-external-lb rank
                # (opt-in, additional_config["tpu_multiport_dp"]): fixes the
                # shared DP master port and slicebuilder list before the
                # defaults below.
                multiport_dp = tpu_multiport_dp.prepare_multiport_dp_env(vllm_config)
                os.environ.setdefault(
                    "TORCH_TPU_DP_MASTER_ADDR",
                    parallel_config.data_parallel_master_ip or "localhost",
                )
                os.environ.setdefault(
                    "TORCH_TPU_DP_MASTER_PORT", str(portpicker.pick_unused_port())
                )
                if parallel_config.enable_expert_parallel:
                    # EP's expert-combine collective genuinely spans every
                    # DP*TP worker, so torch_tpu needs one shared slice
                    # across all of them; the worker spawn shim exposes a
                    # DP-adjusted chip ordinal to TorchTPU for physical
                    # binding.
                    cls.device_control_env_var = (
                        "VLLM_DEVICE_CONTROL_ENV_VAR_PLACEHOLDER"
                    )
                # Genuine multi-host DP (this host only owns a slice of the
                # DP ranks) needs a TCPStore rendezvous across hosts instead
                # of the single-host localhost/PCI-scan bootstrap below.
                from vllm_torchtpu.distributed.tpu_mp_multihost import (
                    prepare_mp_multihost_dp_env,
                )

                if multiport_dp or not prepare_mp_multihost_dp_env(
                    parallel_config, parallel_config.world_size_across_dp
                ):
                    cls._prepare_singlehost_tpu_env(
                        parallel_config.world_size_across_dp
                    )
            else:
                # vLLM hands each DP engine a ParallelConfig with
                # data_parallel_size collapsed to 1, so the inherited
                # TORCH_TPU_DP_SIZE is the only record of how wide the slice
                # really is. Keep sizing the bootstrap by the whole slice.
                dp_slice_size = int(os.environ.pop("TORCH_TPU_DP_SIZE", "1") or 1)
                torch_tpu_world_size = parallel_config.world_size * dp_slice_size
                if pcp_size > 1:
                    logger.info(
                        "Preparing TorchTPU bootstrap env for native PCP "
                        "multiprocess world_size=%d.",
                        torch_tpu_world_size,
                    )
                cls._prepare_singlehost_tpu_env(torch_tpu_world_size)
            if (
                pcp_size <= 1
                and parallel_config.data_parallel_size == 1
                and parallel_config.pipeline_parallel_size == 1
                and parallel_config.tensor_parallel_size == 1
            ):
                logger.info(
                    "Force using UniProcExecutor for TPU on "
                    "single host without tensor/pipeline parallelism."
                )
                parallel_config.distributed_executor_backend = "uni"
            else:
                logger.info(
                    "Force using TpuMultiprocExecutor for TPU on single host "
                    "with tensor/pipeline/PCP parallelism."
                )
                from vllm_torchtpu.executors.tpu_multiproc_executor import (
                    TpuMultiprocExecutor,
                )

                parallel_config.distributed_executor_backend = TpuMultiprocExecutor
        elif multihost_backend == "ray":
            if parallel_config.data_parallel_size > 1 and pcp_size > 1:
                raise NotImplementedError(
                    "Prefill context parallelism is not supported "
                    "together with multihost data parallelism."
                )
            from vllm_torchtpu.executors.ray_distributed_executor_v2 import (
                RayDistributedExecutorV2,
            )

            parallel_config.distributed_executor_backend = RayDistributedExecutorV2
            logger.info("Force using RayDistributedExecutorV2 for TPU on multihost.")
        else:
            logger.warning(
                "Unknown TPU multihost backend: %s. Using uniproc_executor.",
                multihost_backend,
            )
            parallel_config.distributed_executor_backend = "uni"

        # After the executor is chosen: whether it starts processes decides
        # whether a registered backend's name reaches them.
        # Lazy: importing vllm_torchtpu.layers loads the model layers, which need
        # vllm.platforms while it is still loading (a cycle).
        from vllm_torchtpu.layers.adapter.attention_backend import (
            check_attention_backend_config,
        )

        check_attention_backend_config(vllm_config)
        cpu_pinning.validate_config(vllm_config)
        apply_default_runai_streamer_memory_limit(vllm_config)

        if envs.DP_SCHED_ENABLED and parallel_config.data_parallel_size > 1:
            dp_sched_cls = "vllm_torchtpu.core.tpu_scheduler.TpuDpScheduler"
            if scheduler_config.scheduler_cls is None:
                scheduler_config.scheduler_cls = dp_sched_cls
                logger.info(
                    "Enabled TpuDpScheduler (DP_SCHED_ENABLED=1) for DP=%d.",
                    parallel_config.data_parallel_size,
                )
            elif scheduler_config.scheduler_cls != dp_sched_cls:
                logger.warning(
                    "DP scheduler is off: scheduler %s is configured.",
                    scheduler_config.scheduler_cls,
                )

        kv_transfer_config = vllm_config.kv_transfer_config
        if kv_transfer_config is not None:
            _TPU_SUPPORTED_KV_CONNECTORS = {
                "DecodeBenchConnector",
                "TPUConnector",
                "TPURaidenConnector",
                "TPUMultiConnector",
                "TPURaidenOffloadingConnector",
            }
            assert kv_transfer_config.kv_connector in _TPU_SUPPORTED_KV_CONNECTORS, (
                f"TPU only supports the following KV connectors: "
                f"{_TPU_SUPPORTED_KV_CONNECTORS}, but got "
                f"'{kv_transfer_config.kv_connector}'."
            )
            if any(
                name in RAIDEN_PD_CONNECTOR_NAMES
                for name in kv_connector_names(
                    kv_transfer_config, ("TPUMultiConnector",)
                )
            ):
                validate_raiden_pd_config(vllm_config)
            is_hybrid_offloading = (
                kv_transfer_config.kv_connector == "TPURaidenOffloadingConnector"
                and is_hybrid
            )
            if is_hybrid_offloading and not unified_kv_layout_enabled(vllm_config):
                # Hybrid model offloading transfers uniform pool rows; the non-unified
                # typed-view layout lacks a common per-block stride for DMA copies.
                raise ValueError(
                    f"CPU offloading ({kv_transfer_config.kv_connector}) "
                    "on hybrid attention+Mamba models requires the unified "
                    "block pool; set TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=1"
                )

    @classmethod
    def _find_non_ssm_backend(
        cls, vllm_config: VllmConfig
    ) -> "type[AttentionBackend] | None":
        """First non-SSM attention backend in layer order, or None.

        vLLM v0.31 replaced this helper with `_find_non_ssm_backends`, which
        lists every distinct backend; the TPU callers need the first one.
        """
        backends = cls._find_non_ssm_backends(vllm_config)
        return backends[0] if backends else None

    @classmethod
    def _find_dense_attention_backend(
        cls, vllm_config: VllmConfig
    ) -> "type[AttentionBackend] | None":
        """Backend that lays out the plain `Attention` caches, or None.

        `_find_non_ssm_backend` returns the first backend in layer order. When
        the target's layers declare an MLA-family backend (e.g. caches that
        the model owns) and a drafter adds plain `Attention` layers, the
        drafter's pages would take the MLA geometry. With an fp8 cache, a
        128-token block becomes a 32-token page, so the RPA kernel indexes the
        block table at 4x the block count and, past a quarter of
        max_model_len, beyond the table. A bf16 cache packs two tokens per
        word, so the page is 64 tokens and the factor is 2x.

        Returns the backend of the first plain `Attention` layer. Without one
        (e.g. pure MLA, or caches that the model owns), returns
        `_find_non_ssm_backend`.
        """
        from vllm.config import get_layers_from_vllm_config
        from vllm.model_executor.layers.attention import Attention

        for layer in get_layers_from_vllm_config(vllm_config, Attention).values():
            return layer.get_attn_backend()
        return cls._find_non_ssm_backend(vllm_config)

    @classmethod
    def update_block_size_for_backend(cls, vllm_config: VllmConfig) -> None:
        cache_config = vllm_config.cache_config
        backend_cls = cast(
            "type[_TpuAttentionBackend] | None", cls._find_non_ssm_backend(vllm_config)
        )

        if backend_cls is None:
            return

        # `get_supported_kernel_block_sizes` and
        # `get_kv_cache_shape` resolve the KV layout, which falls through
        # to the KV connector and so needs a current config. Upstream's
        # `update_block_size_for_backend` wraps the same calls.
        from vllm.config.vllm import set_current_vllm_config

        with set_current_vllm_config(vllm_config):
            architectures = (
                getattr(
                    getattr(vllm_config.model_config, "hf_config", None),
                    "architectures",
                    None,
                )
                or []
            )
            is_ds_v4 = any("DeepseekV4ForCausalLM" in a for a in architectures)

            if is_ds_v4 and not cache_config.user_specified_block_size:
                # DSv4 pages hold compressed rows. Its backend's
                # get_preferred_block_size is a hardcoded 256, which does not fit
                # the packed latent record, so take the MLA page size directly.
                from vllm_torchtpu.layers.adapter.attention import (
                    PallasMLAttentionBackend,
                )

                cache_config.block_size = (  # type: ignore[assignment]
                    PallasMLAttentionBackend.get_page_size(vllm_config)
                )
            else:
                is_hybrid = vllm_config.model_config.is_hybrid
                if not is_hybrid and not cache_config.user_specified_block_size:
                    default = backend_cls.get_page_size(vllm_config)
                    cache_config.block_size = (  # type: ignore[assignment]
                        backend_cls.get_preferred_block_size(default)
                    )
            if unified_kv_layout_enabled(vllm_config):
                update_tpu_block_size_and_slot_config(vllm_config, backend_cls)

            min_page_size = backend_cls.get_min_page_size(vllm_config)
            if min_page_size > cache_config.block_size:
                logger.warning(
                    "Increase the page size from %s to %s to make sure there's"
                    "no SMEM OOM",
                    cache_config.block_size,
                    min_page_size,
                )
                cache_config.block_size = min_page_size  # type: ignore[assignment]
            logger.info("Using KV cache block size: %s", cache_config.block_size)

    @classmethod
    def is_pin_memory_available(cls):
        logger.warning("Pin memory is not supported on TPU.")
        return False

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        from vllm_torchtpu.distributed.tpu_communicator import TpuDeviceCommunicator

        return (
            f"{TpuDeviceCommunicator.__module__}.{TpuDeviceCommunicator.__qualname__}"
        )

    @classmethod
    def use_all_gather(cls) -> bool:
        return True

    @classmethod
    def supports_v1(cls, model_config: ModelConfig) -> bool:
        # V1 support on TPU is experimental
        return True

    @classmethod
    def validate_request(
        cls,
        processed_inputs: EngineInput,
        params: Union["SamplingParams", PoolingParams],
    ) -> None:
        """Raises if this request is unsupported on this platform"""
        from vllm.sampling_params import SamplingParams, SamplingType

        del processed_inputs
        if isinstance(params, SamplingParams):
            if params.sampling_type == SamplingType.RANDOM_SEED:
                raise ValueError("JAX does not support per-request seed.")
            if params.sampling_type not in (SamplingType.GREEDY, SamplingType.RANDOM):
                raise ValueError(
                    f"Sampling type {params.sampling_type} is not supported on TPU."
                )

    @classmethod
    def is_kv_cache_dtype_supported(
        cls, kv_cache_dtype: str, _model_config: ModelConfig
    ) -> bool:
        supported = {"auto", "bfloat16", "fp8", "fp8_e4m3", "fp8_e5m2"}
        if kv_cache_dtype in supported:
            return True
        # A format a model directory registered for its architectures.
        architectures = None if _model_config is None else _model_config.architectures
        return kv_cache_dtypes.supported(kv_cache_dtype, architectures)

    @classmethod
    def use_sync_weight_loader(cls) -> bool:
        """
        Returns if the current platform needs to sync weight loader.
        """
        # TODO: Fix this
        return False

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        return True

    @classmethod
    def register_custom_kv_cache_specs(cls, vllm_config: VllmConfig) -> None:
        # Unconditional: the managers are only used for the specs the runner
        # emits where it owns the GDN/KDA state slots (core/runner_slot_mamba.py)
        # or retains Mamba checkpoints (core/mamba_checkpoint_retention.py).
        from vllm_torchtpu.core.mamba_checkpoint_retention import (
            register_retained_checkpoint_mamba_spec,
        )
        from vllm_torchtpu.core.runner_slot_mamba import (
            register_runner_slot_mamba_spec,
        )

        register_runner_slot_mamba_spec()
        register_retained_checkpoint_mamba_spec()

    @classmethod
    def get_kv_cache_config_builder_cls(cls, vllm_config: VllmConfig) -> str:
        # TODO(https://github.com/vllm-project/vllm/issues/54106): Remove once
        # upstream vLLM supports configurable GCD uniform-page group sizing.
        from vllm_torchtpu import model_features

        if model_features.current().kv_cache_group_size_rule == "gcd":
            return "vllm_torchtpu.runner.kv_group_size.TpuKVCacheConfigBuilder"
        return super().get_kv_cache_config_builder_cls(vllm_config)


def _get_exponential_token_paddings(
    min_token_size: int, max_token_size: int
) -> list[int]:
    """Sizes doubling from min_token_size, capped exactly at max_token_size.

    The last bucket is max_token_size itself rather than the next power of
    two above it: the scheduler never schedules more than max_token_size
    tokens in one step, so a bucket larger than that only wastes compile
    time and HBM (each bucket's compiled program stays resident) without
    ever being used. (e.g. max_token_size=5000 will produce buckets
    [..., 4096, 5000] rather than [..., 4096, 8192]).
    """
    paddings = []
    num = min_token_size
    while num < max_token_size:
        paddings.append(num)
        num *= 2
    paddings.append(max_token_size)
    return paddings


# Linear buckets above a quarter of the token budget, every budget/32 rows:
# 512 at the 16384 budget the TP8 Qwen3.5 recipes serve. A pass there pads by
# at most 1/8 instead of up to 1/2 with doubling.
_LINEAR_BUCKETS_FROM_BUDGET_FRACTION = 4
_LINEAR_BUCKET_STEPS_PER_BUDGET = 32
# Each bucket is one more backbone (and MTP drafter) program per rank, and the
# compiled programs stay resident in host memory: about 13 GB per bucket on
# TP8 Qwen3.5-397B with MTP, so the 13 buckets at budget/32 drove that pod
# past its 512 GiB while precompiling. The step widens by whole budget/32
# multiples until the buckets fit under this cap.
_MAX_LINEAR_BUCKETS = 7


def _get_linear_token_paddings(max_token_size: int, longest_pass: int) -> list[int]:
    """Multiples of the linear step above max_token_size / 4, up to the
    longest pass one prompt can make (the model length plus the decode rows
    riding along) and at most max_token_size. A prompt-sized pass costs per
    row, so padding it to the next power of two wastes up to half of it.
    At most _MAX_LINEAR_BUCKETS of them: the step is the smallest multiple
    of budget/32 that keeps within the cap."""
    base = max(16, -(-max_token_size // _LINEAR_BUCKET_STEPS_PER_BUDGET // 16) * 16)
    floor = max_token_size // _LINEAR_BUCKETS_FROM_BUDGET_FRACTION
    step = base
    while True:
        start = floor // step + 1
        stop = min(-(-longest_pass // step) * step, max_token_size)
        paddings = list(range(start * step, stop + 1, step))
        if len(paddings) <= _MAX_LINEAR_BUCKETS:
            break
        step += base
    if paddings:
        logger.info(
            "Linear token buckets every %d rows from %d to %d (%d buckets)",
            step,
            paddings[0],
            paddings[-1],
            len(paddings),
        )
    return paddings


def _configure_pipeline_chunks(vllm_config: VllmConfig) -> None:
    """Install the pipeline chunk scheduler and the engine-core hook that
    collects its chunk limits from the stages. Off when both
    TPU_PP_LONE_PROMPT_CHUNKS and TPU_PP_EQUAL_COST_CHUNKS are off, when the
    DP scheduler or another scheduler is configured, or when chunked prefill
    is disabled."""
    from vllm_torchtpu.core.pp_chunk_scheduler import (
        SCHEDULER_CLS,
        patch_engine_core_for_pp_chunks,
    )

    scheduler_config = vllm_config.scheduler_config
    if not (envs.TPU_PP_LONE_PROMPT_CHUNKS or envs.TPU_PP_EQUAL_COST_CHUNKS):
        return
    if scheduler_config.scheduler_cls not in (None, SCHEDULER_CLS):
        logger.warning(
            "Pipeline chunk sizing is off: scheduler %s is configured.",
            scheduler_config.scheduler_cls,
        )
        return
    if envs.DP_SCHED_ENABLED and vllm_config.parallel_config.data_parallel_size > 1:
        logger.warning("Pipeline chunk sizing is off: the DP scheduler is enabled.")
        return
    if not scheduler_config.enable_chunked_prefill:
        logger.warning("Pipeline chunk sizing is off: chunked prefill is disabled.")
        return
    if envs.TPU_PP_EQUAL_COST_CHUNKS and envs.TPU_PP_CHUNK_SLACK < 0:
        raise ValueError(
            f"TPU_PP_CHUNK_SLACK must not be negative: {envs.TPU_PP_CHUNK_SLACK}"
        )
    scheduler_config.scheduler_cls = SCHEDULER_CLS
    patch_engine_core_for_pp_chunks(vllm_config)


def _get_token_paddings(
    min_token_size: int,
    max_token_size: int,
    extra_bucket_sizes: list[int] | None = None,
) -> list[int]:
    """Generate a list of padding size, starting from min_token_size,
    ending with a number that can cover max_token_size.

    ``extra_bucket_sizes`` are merged into the list.
    """
    # assert min_token_size is power of 2
    assert (min_token_size & (min_token_size - 1) == 0) and min_token_size > 0

    paddings = _get_exponential_token_paddings(min_token_size, max_token_size)
    if extra_bucket_sizes:
        paddings = sorted(
            set(paddings)
            | {size for size in extra_bucket_sizes if 0 < size <= max_token_size}
        )
    logger.info("Using token paddings: %s", paddings)
    return paddings


def _is_sequence_parallel_bucket(size: int, tp: int) -> bool:
    # Each rank receives size // tp rows; require 8-token alignment or
    # validated power-of-two decode sizes (2, 4) with at least 2 rows per rank
    # to avoid single-token shape specialization in Dynamo.
    rows, rem = divmod(size, tp)
    return rem == 0 and (rows % 8 == 0 or rows in (2, 4))


def _configure_sequence_parallel_moe(vllm_config: VllmConfig) -> None:
    """Validate architecture and filter compile buckets for sequence-parallel MoE.

    Keeps compile sizes where each tensor-parallel rank receives an 8-token aligned
    shard or a validated power-of-two decode shard (2, 4 rows).
    """
    parallel_config = vllm_config.parallel_config
    if not parallel_config.use_sequence_parallel_moe:
        return
    # The Qwen3.5 MoE drafter forward (Qwen3_5MultiTokenPredictor) already
    # chunks to the local token shard and all-gathers after the final norm.
    if (
        vllm_config.speculative_config is not None
        and vllm_config.speculative_config.method != "mtp"
    ):
        raise ValueError(
            "TPU_MOE_SEQUENCE_PARALLEL=1 covers only the MTP drafter; "
            f"got speculative method {vllm_config.speculative_config.method!r}."
        )
    archs = vllm_config.model_config.architectures or []
    if not any(a.startswith("Qwen3_5Moe") for a in archs):
        raise ValueError(
            "TPU_MOE_SEQUENCE_PARALLEL=1 is validated only for Qwen3.5 MoE, "
            f"got {archs}."
        )
    if parallel_config.pipeline_parallel_size > 1:
        raise ValueError(
            "TPU_MOE_SEQUENCE_PARALLEL=1 does not support pipeline parallelism "
            f"(pipeline_parallel_size={parallel_config.pipeline_parallel_size})."
        )
    if parallel_config.prefill_context_parallel_size > 1:
        raise ValueError(
            "TPU_MOE_SEQUENCE_PARALLEL=1 does not support prefill context "
            "parallelism (prefill_context_parallel_size="
            f"{parallel_config.prefill_context_parallel_size})."
        )
    if not envs.USE_MOE_FUSED_EP_KERNEL:
        logger.warning(
            "TPU_MOE_SEQUENCE_PARALLEL=1 without USE_MOE_FUSED_EP_KERNEL=1 "
            "moves the same collective bytes as the default path."
        )
    tp = parallel_config.tensor_parallel_size
    cc = vllm_config.compilation_config
    if cc.compile_sizes is None:
        return
    original = [int(s) for s in cc.compile_sizes]
    kept = [s for s in original if _is_sequence_parallel_bucket(s, tp)]
    if not kept:
        raise ValueError(
            f"TPU_MOE_SEQUENCE_PARALLEL=1 left no valid compile sizes "
            f"for tp={tp}: {original}"
        )
    if max(kept) != max(original):
        raise ValueError(
            f"TPU_MOE_SEQUENCE_PARALLEL=1 dropped largest compile size "
            f"{max(original)} (tp={tp}): {original} -> {kept}. The largest "
            "compile size must split into 2, 4, or a multiple of 8 rows per "
            "TP rank."
        )
    if dropped := sorted(set(original) - set(kept)):
        logger.info(
            "Sequence-parallel MoE dropped compile sizes %s (tp=%d).",
            dropped,
            tp,
        )
    cc.compile_sizes = cast(list[int | str], kept)


def _validate_dense_sequence_parallel(vllm_config: VllmConfig) -> None:
    """Rejects server configs incompatible with `tpu_dense_sequence_parallel`."""
    key = additional_config_flags.DENSE_SEQUENCE_PARALLEL_KEY
    enabled = additional_config_flags.additional_config_bool(vllm_config, key)
    additional_config_flags.dense_sp_hier_rs_mode(vllm_config)
    if not enabled:
        return
    if vllm_config.model_config is None:
        return
    model_type = vllm_config.model_config.hf_text_config.model_type
    if model_type != "gemma4_text":
        logger.warning_once(
            "tpu_dense_sequence_parallel has no effect on model_type=%s "
            "(only gemma4_text is supported).",
            model_type,
        )
        return
    validate_tensor_sequence_parallel(vllm_config, key)


def _validate_sequence_parallel_architecture(
    vllm_config: VllmConfig, key: str, supported: tuple[str, ...]
) -> bool:
    """Whether `key` is on for a model, which must be one of `supported`; the
    model's config hook (`models/qwen3_vl/config.py`) checks the rest."""
    if not additional_config_flags.additional_config_bool(vllm_config, key):
        return False
    if vllm_config.model_config is None:
        return False
    architecture = vllm_config.model_config.architecture
    if architecture not in supported:
        raise NotImplementedError(
            f"{key} supports the architectures {list(supported)}, got {architecture!r}."
        )
    return True


def _validate_sequence_parallel_prefill(vllm_config: VllmConfig) -> None:
    """Rejects `tpu_sequence_parallel_prefill` on other architectures and on
    compile sizes it cannot serve."""
    key = additional_config_flags.SEQUENCE_PARALLEL_PREFILL_KEY
    if not _validate_sequence_parallel_architecture(
        vllm_config,
        key,
        additional_config_flags.SEQUENCE_PARALLEL_PREFILL_ARCHITECTURES,
    ):
        return
    from vllm_torchtpu.layers.adapter import dense_sequence_parallel

    tp = vllm_config.parallel_config.tensor_parallel_size
    sizes = [int(s) for s in vllm_config.compilation_config.compile_sizes or []]
    served = [s for s in sizes if dense_sequence_parallel.use_sequence_parallel(s, tp)]
    # The warmup ladder climbs the sizes and the last trace stays live, handed
    # the other's buckets: that must be the sequence-parallel trace, which
    # takes every input of the TP one.
    if not served or any(s > min(served) for s in sizes if s not in served):
        raise ValueError(
            f"{key} needs every compile size from its smallest sequence-parallel "
            f"one up to be a multiple of tensor_parallel_size={tp} with at least "
            f"{dense_sequence_parallel.MIN_TOKENS_PER_RANK} tokens per rank; "
            f"got {sizes}."
        )


def _validate_sequence_parallel_vision(vllm_config: VllmConfig) -> None:
    """Rejects `tpu_sequence_parallel_vision` on other architectures."""
    _validate_sequence_parallel_architecture(
        vllm_config,
        additional_config_flags.SEQUENCE_PARALLEL_VISION_KEY,
        additional_config_flags.SEQUENCE_PARALLEL_VISION_ARCHITECTURES,
    )


def validate_tensor_sequence_parallel(vllm_config: VllmConfig, key: str) -> None:
    """Rejects the parallel configs that sequence parallelism over the TP
    group (`key`) does not support."""
    parallel_config = vllm_config.parallel_config
    if parallel_config.tensor_parallel_size <= 1:
        raise ValueError(
            f"{key} requires tensor_parallel_size > 1, "
            f"got {parallel_config.tensor_parallel_size}."
        )
    if parallel_config.pipeline_parallel_size > 1:
        raise NotImplementedError(
            f"{key} does not support pipeline "
            f"parallelism (pipeline_parallel_size="
            f"{parallel_config.pipeline_parallel_size})."
        )
    if (
        parallel_config.prefill_context_parallel_size > 1
        or parallel_config.decode_context_parallel_size > 1
    ):
        raise NotImplementedError(
            f"{key} does not support context "
            f"parallelism (prefill_context_parallel_size="
            f"{parallel_config.prefill_context_parallel_size}, "
            f"decode_context_parallel_size="
            f"{parallel_config.decode_context_parallel_size})."
        )
    if vllm_config.lora_config is not None:
        raise NotImplementedError(f"{key} does not support LoRA adapters.")
    if (
        vllm_config.speculative_config is not None
        and vllm_config.speculative_config.method != "ngram"
    ):
        raise NotImplementedError(
            f"{key} does not support speculative "
            f"method {vllm_config.speculative_config.method!r} (only 'ngram', "
            "which uses no draft model or auxiliary hidden states, is "
            "compatible)."
        )


def _validate_kv_page_runs_config(
    vllm_config: VllmConfig, *, batched_backend: bool, seq_along_lane: bool
) -> None:
    """Refuses the `batched_rpa_kv_page_runs` shared feature where the config
    alone rules the page runs out. The KV cache manager probes each block
    table and pool when it builds them, and each layer refuses what only it
    knows (sliding window, KV sharing, head size).

    `batched_backend`: the attention backend runs the batched RPA kernel;
    `seq_along_lane`: the resolved KV cache layout is HND.
    """
    missing = []
    if (
        model_features.current().batched_rpa_kernel_module
        == model_features.SharedFeatures.batched_rpa_kernel_module
    ):
        missing.append(
            "a model directory's batched RPA kernel module whose kernel copies "
            "the runs (shared feature batched_rpa_kernel_module)"
        )
    if not batched_backend:
        missing.append("the batched RPA attention backend (--attention-backend CUSTOM)")
    if not seq_along_lane:
        missing.append("HND KV cache pages (VLLM_KV_CACHE_LAYOUT=HND)")
    parallel_config = vllm_config.parallel_config
    if (
        parallel_config.prefill_context_parallel_size > 1
        or parallel_config.decode_context_parallel_size > 1
    ):
        missing.append("no context parallelism, which gives each rank its own pages")
    if vllm_config.model_config is not None and not unified_kv_layout_enabled(
        vllm_config
    ):
        missing.append(
            "the unified KV layout (TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=1), which "
            "expands each manager block into consecutive kernel pages"
        )
    if missing:
        raise NotImplementedError(
            "The batched_rpa_kv_page_runs shared feature needs " + "; ".join(missing)
        )


# Text model types of Qwen4Exp, whose layers read `tpu_moe_remote_scatter` and
# `tpu_attn_batched_rpa`.
_QWEN4_EXP_TEXT_MODEL_TYPES = frozenset({"qwen4_exp_text", "qwen4_moe_text"})


def _validate_moe_remote_scatter(vllm_config: VllmConfig) -> None:
    """Warns when `tpu_moe_remote_scatter` is set on a model that ignores it.

    Routing MoE layers (TPU_USE_ROUTING_MOE) read it for any model.
    """
    if not additional_config_flags.additional_config_bool(
        vllm_config, additional_config_flags.MOE_REMOTE_SCATTER_KEY
    ):
        return
    if vllm_config.model_config is None or envs.TPU_USE_ROUTING_MOE:
        return
    model_type = vllm_config.model_config.hf_text_config.model_type
    if model_type not in _QWEN4_EXP_TEXT_MODEL_TYPES:
        logger.warning_once(
            "tpu_moe_remote_scatter has no effect on model_type=%s "
            "(only Qwen4Exp and TPU_USE_ROUTING_MOE use it).",
            model_type,
        )


def _validate_routing_moe_gmm_vmem_fraction(vllm_config: VllmConfig) -> None:
    """Rejects a bad `tpu_routing_moe_gmm_vmem_fraction` before the weights
    load, and warns when nothing will read it.

    Only TPU_USE_ROUTING_MOE layers read it; Qwen4Exp builds its own plan.
    """
    if additional_config_flags.routing_moe_gmm_vmem_fraction(vllm_config) is None:
        return
    key = additional_config_flags.ROUTING_MOE_GMM_VMEM_FRACTION_KEY
    model_config = vllm_config.model_config
    model_type = (
        None if model_config is None else model_config.hf_text_config.model_type
    )
    if model_type in _QWEN4_EXP_TEXT_MODEL_TYPES:
        logger.warning_once(
            "%s has no effect on model_type=%s: Qwen4Exp's routing MoE layers "
            "don't read it.",
            key,
            model_type,
        )
    elif not envs.TPU_USE_ROUTING_MOE:
        logger.warning_once("%s has no effect without TPU_USE_ROUTING_MOE=1.", key)


def _validate_attn_batched_rpa(vllm_config: VllmConfig) -> None:
    """Warns when `tpu_attn_batched_rpa` is set on a model that ignores it."""
    if not additional_config_flags.additional_config_bool(
        vllm_config, additional_config_flags.ATTN_BATCHED_RPA_KEY
    ):
        return
    if vllm_config.model_config is None:
        return
    model_type = vllm_config.model_config.hf_text_config.model_type
    if model_type not in _QWEN4_EXP_TEXT_MODEL_TYPES:
        logger.warning_once(
            "tpu_attn_batched_rpa has no effect on model_type=%s "
            "(only Qwen4Exp is supported).",
            model_type,
        )


def _validate_token_budget_fits_compile_sizes(vllm_config: VllmConfig) -> None:
    """Reject a per-step token budget larger than the largest compile size.

    The runner pads every step to a compile size and asserts that one fits.
    A server whose budget exceeds the largest compile size starts fine and
    then crashes on the first large step, for example a decode server with
    compile_sizes [256] and max_num_batched_tokens 16384 that resumes a
    preempted request and recomputes its full prompt locally. Fail at startup
    instead, without changing the user's config.

    vLLM's scheduler bounds a step by max_num_batched_tokens and, when it is
    smaller, by max_num_scheduled_tokens. vLLM fills max_num_scheduled_tokens
    from max_num_batched_tokens under speculative decoding, so a set value
    does not mean the user chose it.

    Under prefill context parallelism a compile size counts rows on one rank.
    The runner deals a step's tokens to ranks in chunks of
    cp_kv_cache_interleave_size, round-robin from rank 0
    (pcp_local_token_counts), so rank 0 holds the most rows and is the one
    that must fit. Sparse MLA (HeadTail) PCP also replicates decodes and is
    bounded by ``pcp_max_local_tokens``.

    Raises:
        ValueError: if a step of the full budget could put more rows on one
            rank than the largest compile size.
    """
    cc = vllm_config.compilation_config
    sc = vllm_config.scheduler_config
    if not cc.compile_sizes:
        return
    compile_sizes = [int(s) for s in cc.compile_sizes]
    pc = vllm_config.parallel_config
    pcp = max(1, int(pc.prefill_context_parallel_size))
    interleave = max(1, int(pc.cp_kv_cache_interleave_size)) if pcp > 1 else 1
    interleaved_pcp = is_interleaved_pcp_enabled(vllm_config)
    budget_flag, budget = effective_step_token_budget(sc)
    if interleaved_pcp:
        multiple = pcp_streaming_local_token_multiple()
        compile_sizes = [s for s in compile_sizes if s % multiple == 0]
        min_compile_size = interleaved_max_local_tokens(budget, pcp, interleave)
        if not compile_sizes:
            raise ValueError(
                f"Interleaved PCP requires a compile_sizes entry divisible by "
                f"{multiple} and >= {min_compile_size} (got {list(cc.compile_sizes)}); "
                f"add a {min_compile_size} bucket to "
                "--compilation-config compile_sizes."
            )
    elif (
        pcp > 1
        and vllm_config.model_config is not None
        and vllm_config.model_config.use_mla
    ):
        max_num_seqs = int(sc.max_num_seqs)
        min_compile_size = pcp_max_local_tokens(budget, max_num_seqs, pcp)
        largest = max(compile_sizes)
        limit = max(largest, (largest - 3 * max_num_seqs) * pcp)
        if budget <= limit:
            return
        raise ValueError(
            f"{budget_flag} ({budget}) exceeds the largest step that fits "
            f"compile_sizes (largest entry {largest}, {pcp} prefill context "
            f"parallel ranks, max_num_seqs {max_num_seqs}: {limit} tokens), so "
            f"a step could have no compiled size to pad to. Set {budget_flag} "
            f"to at most {limit}, or add a compile size of at least "
            f"{min_compile_size}."
        )
    else:
        min_compile_size = pcp_rank0_token_count(budget, pcp, interleave)
    cycle = pcp * interleave
    largest = max(compile_sizes)
    # The largest step whose rank-0 rows fit `largest`.
    limit = (largest // interleave) * cycle + largest % interleave
    if budget <= limit:
        return
    layout = (
        f", {pcp} prefill context parallel ranks, interleave {interleave}"
        if pcp > 1
        else ""
    )
    raise ValueError(
        f"{budget_flag} ({budget}) exceeds the largest step that fits "
        f"compile_sizes (largest entry {largest}{layout}: {limit} tokens), so "
        f"a step could have no compiled size to pad to. Set {budget_flag} to "
        f"at most {limit}, or add a compile size of at least {min_compile_size}."
    )
