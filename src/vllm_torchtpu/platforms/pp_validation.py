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
"""Static checks for pipeline parallelism on TPU."""

from typing import Any

# Architecture -> "module:attr" of a predicate(vllm_config): whether that
# model's pipeline runs a prefill-only DSpark draft on its last stage for a KV
# producer (the model hands the draft's context inputs across its stages).
# Model packages register at plugin load (imported lazily, when consulted);
# nothing registered keeps DSpark off pipelines.
_PP_DSPARK_PRODUCERS: dict[str, str] = {}


def register_pp_dspark_producer(target: str, *architectures: str) -> None:
    """Admit a prefill-only DSpark draft on the last stage of these
    architectures' producer pipelines when the predicate at `target`
    (``"module:attr"``) holds for the vLLM config."""
    for arch in architectures:
        _PP_DSPARK_PRODUCERS[arch] = target


# Architecture -> "module:attr" of a predicate(vllm_config): whether that
# model's pipeline producer stores its draft KV head-major per page (head h's
# tokens of the page's block at chunk h), the order a decode sharding draft KV
# heads and tokens over DCP keeps (`cp_draft_attention`), so Raiden ships one
# span per page and head. Nothing registered: draft KV of a pipeline producer
# is refused by the connector.
_PP_DRAFT_KV_HEAD_MAJOR: dict[str, str] = {}


def register_pp_draft_kv_head_major(target: str, *architectures: str) -> None:
    """Declare that these architectures' pipeline producers store draft KV
    head-major when the predicate at `target` (``"module:attr"``) holds."""
    for arch in architectures:
        _PP_DRAFT_KV_HEAD_MAJOR[arch] = target


# Architecture -> "module:attr" of a predicate(vllm_config): whether that
# model's pipeline producer publishes Raiden Stage-3 sends ahead of the
# finish, in the step that completes the prompt, when its admission path
# otherwise keeps finish-time registration (MiniMax M3). Nothing
# registered: such producers keep finish-time registration.
_PP_STAGE3_REGISTER_AHEAD: dict[str, str] = {}


def register_pp_stage3_register_ahead(target: str, *architectures: str) -> None:
    """Declare that these architectures' pipeline producers register their
    Stage-3 sends ahead of the finish when the predicate at `target`
    (``"module:attr"``) holds."""
    for arch in architectures:
        _PP_STAGE3_REGISTER_AHEAD[arch] = target


# Architecture -> "module:attr" of a predicate(vllm_config): whether that
# model's last pipeline stage only enqueues the DSpark PD handoff's draft
# context writes instead of waiting for them (its Stage-3 sends read packed
# staging rows, filled after those writes in device order and synced before
# the send registers). Nothing registered: the handoff waits.
_PP_DSPARK_HANDOFF_ASYNC: dict[str, str] = {}


def register_pp_dspark_handoff_async(target: str, *architectures: str) -> None:
    """Declare that these architectures' pipeline producers only enqueue the
    DSpark handoff writes when the predicate at `target` holds."""
    for arch in architectures:
        _PP_DSPARK_HANDOFF_ASYNC[arch] = target


def pp_dspark_handoff_async(vllm_config: Any) -> bool:
    """Whether this pipeline producer only enqueues its DSpark handoff
    (`register_pp_dspark_handoff_async`)."""
    return _registered_predicate_holds(_PP_DSPARK_HANDOFF_ASYNC, vllm_config)


# Architecture -> "module:attr" of a predicate(vllm_config) -> bool: that
# model's pipeline producer registers its Stage-3 packed sends on a worker
# thread. Nothing registered: on the step path.
_PP_STAGE3_REGISTER_ASYNC: dict[str, str] = {}


def register_pp_stage3_register_async(target: str, *architectures: str) -> None:
    """Declare the predicate at `target` (``"module:attr"``) telling whether
    these architectures register Stage-3 packed sends off the step path."""
    for arch in architectures:
        _PP_STAGE3_REGISTER_ASYNC[arch] = target


def pp_stage3_register_async(vllm_config: Any) -> bool:
    """Whether Stage-3 packed registrations run on a worker thread
    (`register_pp_stage3_register_async`); False when nothing is registered."""
    import importlib

    for arch in getattr(vllm_config.model_config, "architectures", None) or ():
        target = _PP_STAGE3_REGISTER_ASYNC.get(arch)
        if target is not None:
            module, _, attr = target.partition(":")
            return bool(getattr(importlib.import_module(module), attr)(vllm_config))
    return False


# Architecture -> "module:attr" of a predicate(vllm_config) -> bool: that
# model's pipeline producer (with `register_pp_stage3_register_async`) syncs
# its Stage-3 packs on the register worker instead of the step thread.
# Nothing registered: on the step thread.
_PP_STAGE3_PACK_SYNC_DEFERRED: dict[str, str] = {}


def register_pp_stage3_pack_sync_deferred(target: str, *architectures: str) -> None:
    """Declare the predicate at `target` (``"module:attr"``) telling whether
    these architectures sync Stage-3 packs off the step thread."""
    for arch in architectures:
        _PP_STAGE3_PACK_SYNC_DEFERRED[arch] = target


def pp_stage3_pack_sync_deferred(vllm_config: Any) -> bool:
    """Whether Stage-3 packs sync on the register worker
    (`register_pp_stage3_pack_sync_deferred`); False when nothing is
    registered."""
    return _registered_predicate_holds(_PP_STAGE3_PACK_SYNC_DEFERRED, vllm_config)


# Architecture -> "module:attr" of a predicate(vllm_config) -> bool: that
# model's pipeline producer (with `register_pp_stage3_register_async`) runs
# its Stage-3 cleanup and registry status RPCs on the register worker
# instead of the step thread. Nothing registered: on the step thread.
_PP_STAGE3_ASYNC_CLEANUP: dict[str, str] = {}


def register_pp_stage3_async_cleanup(target: str, *architectures: str) -> None:
    """Declare the predicate at `target` (``"module:attr"``) telling whether
    these architectures run Stage-3 cleanup and status RPCs off the step
    thread."""
    for arch in architectures:
        _PP_STAGE3_ASYNC_CLEANUP[arch] = target


def pp_stage3_async_cleanup(vllm_config: Any) -> bool:
    """Whether Stage-3 cleanup and status RPCs run on the register worker
    (`register_pp_stage3_async_cleanup`); False when nothing is registered."""
    return _registered_predicate_holds(_PP_STAGE3_ASYNC_CLEANUP, vllm_config)


# Architecture -> "module:attr" of a function(vllm_config) -> int: that
# model's pipeline producer (with `register_pp_stage3_register_async` and
# pull chunks) takes Stage-3 staging rows per pull chunk, at most that many
# of a request's chunks packed but not terminal; 0 = per request. Nothing
# registered: per request.
_PP_STAGE3_CHUNK_STAGING: dict[str, str] = {}


def register_pp_stage3_chunk_staging(target: str, *architectures: str) -> None:
    """Declare the function at `target` (``"module:attr"``) giving these
    architectures' Stage-3 chunk staging window (0 = off)."""
    for arch in architectures:
        _PP_STAGE3_CHUNK_STAGING[arch] = target


def pp_stage3_chunk_staging(vllm_config: Any) -> int:
    """Stage-3 chunk staging window (`register_pp_stage3_chunk_staging`);
    0 (off) when nothing is registered."""
    import importlib

    for arch in getattr(vllm_config.model_config, "architectures", None) or ():
        target = _PP_STAGE3_CHUNK_STAGING.get(arch)
        if target is not None:
            module, _, attr = target.partition(":")
            value = getattr(importlib.import_module(module), attr)(vllm_config)
            return max(0, int(value))
    return 0


# Architecture -> "module:attr" of a predicate(vllm_config): whether that
# model's staged KV offload (TPURaidenOffloadingConnector with
# staging_blocks) reports a finished host load from the scheduler instead of
# waiting for the workers' echo (`raiden_staging.SCHED_FINISH_KEY`; the
# connector extra config key of the same name also turns it on). Not
# pipeline-specific. Nothing registered: off.
_STAGING_SCHED_FINISH: dict[str, str] = {}


def register_staging_sched_finish(target: str, *architectures: str) -> None:
    """Declare the predicate at `target` (``"module:attr"``) telling whether
    these architectures' staged offload finishes host loads from the
    scheduler."""
    for arch in architectures:
        _STAGING_SCHED_FINISH[arch] = target


def staging_sched_finish(vllm_config: Any) -> bool:
    """Whether the staged offload finishes host loads from the scheduler
    (`register_staging_sched_finish`); False when nothing is registered."""
    return _registered_predicate_holds(_STAGING_SCHED_FINISH, vllm_config)


# Architecture -> "module:attr" of a function(vllm_config) -> int: the
# finished draft windows that model's pipeline producer keeps on its draft
# stage when it stores only the last-W window of its DSpark draft KV
# (`core.draft_window`); 0 = off (full draft KV per pool block). Nothing
# registered: off.
_PP_DRAFT_KV_WINDOW: dict[str, str] = {}


def register_pp_draft_kv_window(target: str, *architectures: str) -> None:
    """Declare the function at `target` (``"module:attr"``) giving these
    architectures' finished draft windows (0 = off)."""
    for arch in architectures:
        _PP_DRAFT_KV_WINDOW[arch] = target


def pp_draft_kv_window(vllm_config: Any) -> int:
    """Finished draft windows kept (`register_pp_draft_kv_window`); 0 (off)
    when nothing is registered."""
    import importlib

    for arch in getattr(vllm_config.model_config, "architectures", None) or ():
        target = _PP_DRAFT_KV_WINDOW.get(arch)
        if target is not None:
            module, _, attr = target.partition(":")
            value = getattr(importlib.import_module(module), attr)(vllm_config)
            return max(0, int(value))
    return 0


# Architecture -> "module:attr" of a function(vllm_config) -> int: that
# model's pipeline producer's Stage-3 register worker threads (with
# `register_pp_stage3_register_async`), 0 = one. Nothing registered: one.
_PP_STAGE3_REGISTER_WORKERS: dict[str, str] = {}


def register_pp_stage3_register_workers(target: str, *architectures: str) -> None:
    """Declare the function at `target` (``"module:attr"``) giving these
    architectures' Stage-3 register worker threads."""
    for arch in architectures:
        _PP_STAGE3_REGISTER_WORKERS[arch] = target


def pp_stage3_register_workers(vllm_config: Any) -> int:
    """Stage-3 register worker threads (`register_pp_stage3_register_workers`),
    at least one."""
    import importlib

    for arch in getattr(vllm_config.model_config, "architectures", None) or ():
        target = _PP_STAGE3_REGISTER_WORKERS.get(arch)
        if target is not None:
            module, _, attr = target.partition(":")
            value = getattr(importlib.import_module(module), attr)(vllm_config)
            return max(1, int(value))
    return 1


# Architecture -> "module:attr" of a function(vllm_config) -> int: the cap on
# the Raiden host staging blocks per lease of that model's Stage-3 packed
# pool, 0 = none. Nothing registered: no cap.
_PP_STAGE3_LEASE_BLOCKS: dict[str, str] = {}


def register_pp_stage3_staging_lease_blocks(target: str, *architectures: str) -> None:
    """Declare the function at `target` (``"module:attr"``) giving these
    architectures' Stage-3 packed pool staging blocks per lease cap."""
    for arch in architectures:
        _PP_STAGE3_LEASE_BLOCKS[arch] = target


def pp_stage3_staging_lease_blocks(vllm_config: Any) -> int:
    """Cap on the Stage-3 packed pool's host staging blocks per lease
    (`register_pp_stage3_staging_lease_blocks`); 0 when nothing is
    registered."""
    import importlib

    for arch in getattr(vllm_config.model_config, "architectures", None) or ():
        target = _PP_STAGE3_LEASE_BLOCKS.get(arch)
        if target is not None:
            module, _, attr = target.partition(":")
            return max(
                0, int(getattr(importlib.import_module(module), attr)(vllm_config))
            )
    return 0


# Architecture -> "module:attr" of a function(vllm_config) -> int: tokens per
# chunk registration of that model's chunked Stage-3 pull, 0 = one
# registration per request. Nothing registered: 0.
_PP_STAGE3_PULL_CHUNK_TOKENS: dict[str, str] = {}


def register_pp_stage3_pull_chunk_tokens(target: str, *architectures: str) -> None:
    """Declare the function at `target` (``"module:attr"``) giving these
    architectures' chunked Stage-3 pull chunk size in tokens."""
    for arch in architectures:
        _PP_STAGE3_PULL_CHUNK_TOKENS[arch] = target


def pp_stage3_pull_chunk_tokens(vllm_config: Any) -> int:
    """Tokens per chunk registration of a chunked Stage-3 pull
    (`register_pp_stage3_pull_chunk_tokens`); 0 when nothing is
    registered."""
    import importlib

    for arch in getattr(vllm_config.model_config, "architectures", None) or ():
        target = _PP_STAGE3_PULL_CHUNK_TOKENS.get(arch)
        if target is not None:
            module, _, attr = target.partition(":")
            return max(
                0, int(getattr(importlib.import_module(module), attr)(vllm_config))
            )
    return 0


# Architecture -> "module:attr" of a function(vllm_config) -> int: the MiB of
# chunked Stage-3 pull transfers that model's decode engine keeps in flight
# per source controller, 0 = it takes no chunked pulls. Nothing registered: 0.
_STAGE3_PULL_INFLIGHT: dict[str, str] = {}


def register_stage3_pull_inflight_mib(target: str, *architectures: str) -> None:
    """Declare the function at `target` (``"module:attr"``) giving these
    architectures' chunked Stage-3 pull in-flight MiB."""
    for arch in architectures:
        _STAGE3_PULL_INFLIGHT[arch] = target


def stage3_pull_inflight_bytes(vllm_config: Any) -> int:
    """Chunked Stage-3 pull bytes in flight per source controller
    (`register_stage3_pull_inflight_mib`); 0 = no chunked pulls."""
    import importlib

    for arch in getattr(vllm_config.model_config, "architectures", None) or ():
        target = _STAGE3_PULL_INFLIGHT.get(arch)
        if target is not None:
            module, _, attr = target.partition(":")
            mib = int(getattr(importlib.import_module(module), attr)(vllm_config))
            return max(0, mib) << 20
    return 0


# Architecture -> "module:attr" of a function(vllm_config) -> int: how many
# separate packed Stage-3 staging buffers that model's pipeline producer
# packs its sends into. Nothing registered: one.
_PP_STAGE3_PACKED_SLOTS: dict[str, str] = {}


def register_pp_stage3_packed_slots(target: str, *architectures: str) -> None:
    """Declare the function at `target` (``"module:attr"``) giving these
    architectures' pipeline producers' packed staging slot count."""
    for arch in architectures:
        _PP_STAGE3_PACKED_SLOTS[arch] = target


def pp_stage3_packed_slots(vllm_config: Any) -> int:
    """Packed Stage-3 staging slots of this pipeline producer
    (`register_pp_stage3_packed_slots`); 1 when nothing is registered."""
    import importlib

    for arch in getattr(vllm_config.model_config, "architectures", None) or ():
        target = _PP_STAGE3_PACKED_SLOTS.get(arch)
        if target is not None:
            module, _, attr = target.partition(":")
            return max(
                1, int(getattr(importlib.import_module(module), attr)(vllm_config))
            )
    return 1


# Architecture -> "module:attr" of a function(vllm_config) -> (int, bool):
# a pipeline producer's Stage-3 send policy (max sends in flight per stage,
# 0 = no cap; pack only after the step's forward). Nothing registered:
# (0, False).
_PP_STAGE3_SEND_POLICY: dict[str, str] = {}


def register_pp_stage3_send_policy(target: str, *architectures: str) -> None:
    """Declare the function at `target` (``"module:attr"``) giving these
    architectures' pipeline producers' Stage-3 send policy."""
    for arch in architectures:
        _PP_STAGE3_SEND_POLICY[arch] = target


def pp_stage3_send_policy(vllm_config: Any) -> tuple[int, bool]:
    """(max Stage-3 sends in flight per stage, pack after the forward) of
    this pipeline producer (`register_pp_stage3_send_policy`); (0, False)
    when nothing is registered."""
    import importlib

    for arch in getattr(vllm_config.model_config, "architectures", None) or ():
        target = _PP_STAGE3_SEND_POLICY.get(arch)
        if target is not None:
            module, _, attr = target.partition(":")
            cap, after = getattr(importlib.import_module(module), attr)(vllm_config)
            return max(0, int(cap)), bool(after)
    return 0, False


# Architecture -> "module:attr" of a function(vllm_config) -> int: how many
# steps the pipeline engine keeps in flight beyond its stage count under the
# ring hand-off (`pp_push.ring_extra_steps`), 0 = half the stage count.
# Nothing registered: half the stage count.
_PP_RING_EXTRA_STEPS: dict[str, str] = {}


def register_pp_ring_extra_steps(target: str, *architectures: str) -> None:
    """Declare the function at `target` (``"module:attr"``) giving these
    architectures' ring extra steps in flight (0 = the default)."""
    for arch in architectures:
        _PP_RING_EXTRA_STEPS[arch] = target


def pp_ring_extra_steps(vllm_config: Any) -> int:
    """Extra steps in flight under the ring (`register_pp_ring_extra_steps`);
    0 when nothing is registered (the default count applies)."""
    return _registered_int(_PP_RING_EXTRA_STEPS, vllm_config)


# Architecture -> "module:attr" of a function(vllm_config) -> (int, int): the
# prefill long-prompt admission cap of that model's prefill scheduler, as
# (max running long prompts, tokens above which a prompt is long), (0, 0) =
# no cap. Nothing registered: no cap.
_PREFILL_LONG_PROMPT_CAP: dict[str, str] = {}


def register_prefill_long_prompt_cap(target: str, *architectures: str) -> None:
    """Declare the function at `target` (``"module:attr"``) giving these
    architectures' (max running long prompts, long-prompt tokens)."""
    for arch in architectures:
        _PREFILL_LONG_PROMPT_CAP[arch] = target


def prefill_long_prompt_cap(vllm_config: Any) -> tuple[int, int]:
    """(max running long prompts, long-prompt tokens) the prefix-aware
    scheduler admits under (`register_prefill_long_prompt_cap`); (0, 0) =
    no cap."""
    import importlib

    model_config = getattr(vllm_config, "model_config", None)
    for arch in getattr(model_config, "architectures", None) or ():
        target = _PREFILL_LONG_PROMPT_CAP.get(arch)
        if target is not None:
            module, _, attr = target.partition(":")
            cap, tokens = getattr(importlib.import_module(module), attr)(vllm_config)
            return max(0, int(cap)), max(0, int(tokens))
    return 0, 0


def _registered_int(registry: dict[str, str], vllm_config: Any) -> int:
    import importlib

    model_config = getattr(vllm_config, "model_config", None)
    for arch in getattr(model_config, "architectures", None) or ():
        target = registry.get(arch)
        if target is not None:
            module, _, attr = target.partition(":")
            return max(
                0, int(getattr(importlib.import_module(module), attr)(vllm_config))
            )
    return 0


def _registered_predicate_holds(registry: dict[str, str], vllm_config: Any) -> bool:
    import importlib

    for arch in getattr(vllm_config.model_config, "architectures", None) or ():
        target = registry.get(arch)
        if target is not None:
            module, _, attr = target.partition(":")
            if getattr(importlib.import_module(module), attr)(vllm_config):
                return True
    return False


def pp_draft_kv_head_major(vllm_config: Any) -> bool:
    """Whether this pipeline producer stores its draft KV head-major
    (`register_pp_draft_kv_head_major`)."""
    return _registered_predicate_holds(_PP_DRAFT_KV_HEAD_MAJOR, vllm_config)


def pp_stage3_register_ahead(vllm_config: Any) -> bool:
    """Whether this pipeline producer registers its Stage-3 sends in the
    prompt-completing step (`register_pp_stage3_register_ahead`)."""
    return _registered_predicate_holds(_PP_STAGE3_REGISTER_AHEAD, vllm_config)


def admits_pp_dspark_producer(vllm_config: Any) -> bool:
    """Whether a pipeline-parallel KV producer runs its DSpark draft over
    each prefill chunk on the last stage (`register_pp_dspark_producer`)."""
    spec = vllm_config.speculative_config
    transfer = vllm_config.kv_transfer_config
    if (
        spec is None
        or spec.method != "dspark"
        or transfer is None
        or not transfer.is_kv_producer
    ):
        return False
    return _registered_predicate_holds(_PP_DSPARK_PRODUCERS, vllm_config)


def _legacy_ray_executor() -> bool:
    import vllm.envs as vllm_envs

    from vllm_torchtpu import envs

    return (
        envs.TPU_MULTIHOST_BACKEND == "ray"
        and not vllm_envs.VLLM_USE_RAY_V2_EXECUTOR_BACKEND
    )


def _torch_tpu_builds_stage_meshes() -> bool:
    """Whether the installed torch_tpu builds a Pallas mesh over a pipeline
    stage's process group; its releases accept world-size meshes only."""
    from torch_tpu._internal.pallas import pallas

    return not hasattr(pallas, "_validate_pallas_mesh_world_size")


# The `layer_types` spellings vLLM counts as full-attention layers
# (`_ATTENTION_LAYER_TYPES`,
# https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/config/model.py#L111).
# transformers v5.18 renamed deepseek_sparse_attention and
# qwen_sparse_attention to indexed_attention
# (https://github.com/huggingface/transformers/pull/48974); vLLM keeps all
# three spellings, and so does this list.
_FULL_ATTENTION_LAYER_TYPES = [
    "full_attention",
    "indexed_attention",
    "deepseek_sparse_attention",
    "qwen_sparse_attention",
]

# KV transfer connectors that register each stage's own layers: the
# disaggregation connector with the stage's peer, the offloading connector
# with the offload controller.
_RAIDEN_CONNECTORS = ("TPURaidenConnector", "TPURaidenOffloadingConnector")


def _kv_connector_names(kv_transfer_config: Any) -> list[str]:
    """The connector a config names, or the children of a TPUMultiConnector."""
    name = kv_transfer_config.kv_connector
    if name != "TPUMultiConnector":
        return [name]
    extra = getattr(kv_transfer_config, "kv_connector_extra_config", None) or {}
    return [child["kv_connector"] for child in extra.get("connectors", [])]


def _non_raiden_connectors(kv_transfer_config: Any) -> list[str]:
    return [
        name
        for name in _kv_connector_names(kv_transfer_config)
        if name not in _RAIDEN_CONNECTORS
    ]


def _stage_without_full_attention(vllm_config: Any) -> str | None:
    """Describe the first stage holding no full-attention layer, or None.

    Only hybrid models declare ``layer_types``; every layer of the others
    has a KV cache.
    """
    from vllm.distributed.utils import get_pp_indices

    hf_config = vllm_config.model_config.hf_text_config
    layer_types = getattr(hf_config, "layer_types", None)
    if layer_types is None:
        return None
    stages = vllm_config.parallel_config.pipeline_parallel_size
    for stage in range(stages):
        start, end = get_pp_indices(len(layer_types), stage, stages)
        kinds = layer_types[start:end]
        if not any(kind in _FULL_ATTENTION_LAYER_TYPES for kind in kinds):
            return (
                f"stage {stage} holds layers {start}-{end - 1}, "
                f"{'/'.join(sorted(set(kinds)))} only"
            )
    return None


def validate_pipeline_parallel_config(vllm_config: Any) -> None:
    """Reject configurations the TPU pipeline-parallel path does not serve.

    Raises NotImplementedError naming the unsupported feature, and
    ValueError for a ring hand-off depth below one or deeper than a
    device's receive flags allow.
    """
    parallel_config = vllm_config.parallel_config
    if parallel_config.pipeline_parallel_size <= 1:
        return

    unsupported = None
    remedy = ""
    if parallel_config.tensor_parallel_size > 1:
        # On torch_tpu (dev20260813) a stage's TP collectives stall on the
        # first serving step, when the other stages are not launching the
        # same collectives; warmup, where every stage runs them, passes.
        unsupported = "tensor parallelism inside a stage"
        remedy = " Use --tensor-parallel-size 1."
    elif (
        parallel_config.prefill_context_parallel_size > 1
        or (
            parallel_config.data_parallel_size > 1
            and parallel_config.enable_expert_parallel
        )
    ) and not _torch_tpu_builds_stage_meshes():
        # A stage of several devices builds its meshes, and the hand-off its
        # per-column mesh, over a group smaller than the world.
        # TODO(yinlin): google-pytorch/torch_tpu#4387 builds those for a group
        # made standalone; make each stage group standalone and drop this
        # guard once the pinned torch_tpu has it.
        unsupported = (
            "pipeline stages of several devices (context parallelism, or expert "
            "parallelism across data-parallel ranks) with this torch_tpu"
        )
        remedy = (
            " They need a torch_tpu that builds Pallas meshes over a stage's"
            " process group."
        )
    elif (
        parallel_config.prefill_context_parallel_size > 1
        and vllm_config.kv_transfer_config is not None
        and _non_raiden_connectors(vllm_config.kv_transfer_config)
    ):
        # These connectors pair a stage with its peer through one pool per
        # device; a context-parallel stage spreads a request over several.
        # The raiden connectors lower each PCP worker's chunks of the
        # stage's layers.
        unsupported = "KV transfer connectors with context-parallel stages"
    elif vllm_config.scheduler_config.async_scheduling:
        # Stages before the last never see the sampled tokens the async
        # placeholder substitution reads from the device.
        unsupported = "async scheduling"
        remedy = " Pass --no-async-scheduling."
    elif (
        (spec := vllm_config.speculative_config) is not None
        and not admits_pp_dspark_producer(vllm_config)
    ) and (
        spec.method != "mtp"
        or spec.num_speculative_tokens != 1
        or vllm_config.kv_transfer_config is None
        or not vllm_config.kv_transfer_config.is_kv_producer
    ):
        # The last stage hosts the draft and runs it over each prefill chunk
        # so the draft layer's KV reaches a decode peer; it never verifies,
        # and the runner refuses any decode step. That is the PCP producer's
        # support boundary too.
        unsupported = (
            "speculative decoding other than prefill-only MTP with "
            "num_speculative_tokens=1 on a KV producer"
        )
        remedy = (
            " Use method=mtp with num_speculative_tokens=1 on an engine whose "
            "kv_transfer_config has kv_role kv_producer."
        )
    elif vllm_config.kv_transfer_config is not None and (
        others := _non_raiden_connectors(vllm_config.kv_transfer_config)
    ):
        # The raiden connectors transfer each stage's own layers; the
        # other connectors assume every worker holds every layer.
        unsupported = (
            "KV transfer connectors other than TPURaidenConnector and "
            f"TPURaidenOffloadingConnector ({', '.join(others)})"
        )
    elif vllm_config.kv_transfer_config is not None and (
        stage := _stage_without_full_attention(vllm_config)
    ):
        # The raiden connectors register a stage's pools through the
        # measured layout of a full-attention KV pool, so a stage made of
        # linear-attention layers alone has nothing to register.
        unsupported = (
            f"a raiden connector with a stage holding no full-attention layer ({stage})"
        )
        remedy = (
            " Choose a pipeline size or VLLM_PP_LAYER_PARTITION that "
            "gives every stage a full-attention layer."
        )
    elif _legacy_ray_executor():
        # The pipeline's hand-off pushes go through the executor hook that
        # the multiprocess executor and the Ray V2 executor share; the
        # legacy Ray executor has no such hook.
        unsupported = "the legacy Ray executor"
        remedy = " Set VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1."
    if unsupported is not None:
        raise NotImplementedError(
            f"Pipeline parallelism on TPU does not support {unsupported} yet.{remedy}"
        )
    if gaps := pipeline_producer_setting_gaps(vllm_config):
        raise ValueError(
            "A pipeline-parallel KV producer is missing required settings: "
            + "; ".join(gaps)
            + ". These come as one bundle with the pipeline prefill profile;"
            " set every one of them."
        )
    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed.pp_push import ring_handoff

    if ring_handoff():
        if envs.TPU_PP_RING_DEPTH < 1:
            # A stage queues at most this many forwards for the next one; with
            # none it could hand nothing on.
            raise ValueError(
                f"TPU_PP_RING_DEPTH must be at least 1, got {envs.TPU_PP_RING_DEPTH}."
            )
        # Counts the activations and, for a model whose layers share a top-k
        # index table, that table; the ring checks again with the tensors
        # the model hands on.
        from vllm_torchtpu.distributed.pp_ring import check_ring_receives

        hf_config = vllm_config.model_config.hf_text_config
        carried = 2 if getattr(hf_config, "index_topk", None) is not None else 1
        from vllm_torchtpu.distributed.pp_push import ring_extra_steps

        stages = parallel_config.pipeline_parallel_size
        check_ring_receives(
            stages,
            envs.TPU_PP_RING_DEPTH,
            carried,
            ring_extra_steps(stages, vllm_config),
        )


def pipeline_producer_setting_gaps(vllm_config: Any) -> list[str]:
    """Settings a pipeline-parallel raiden KV producer serves with, each
    one missing described with its fix ([] when complete or not such an
    engine).

    Without them the producer starts and then fails or stalls far from the
    cause: each stage must register only its own layers' pools (the decode
    matches pools by per-layer tag) unless it ships packed rows under one
    whole-row tag, the stages hand forwards on over the ring, and every
    packed staging slot must hold a max_model_len request.
    """
    transfer = vllm_config.kv_transfer_config
    if (
        vllm_config.parallel_config.pipeline_parallel_size <= 1
        or transfer is None
        or not transfer.is_kv_producer
        or "TPURaidenConnector" not in _kv_connector_names(transfer)
    ):
        return []
    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        _is_minimax_m3,
        _stage3_max_request_blocks,
        _stage3_packed_staging_slots,
        pd_staging_rows,
    )
    from vllm_torchtpu.distributed.pp_push import ring_handoff

    rows = pd_staging_rows(vllm_config)
    whole_row = rows > 0 and _is_minimax_m3(vllm_config)
    gaps = []
    if not envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER and not whole_row:
        gaps.append(
            "TPU_RAIDEN_POOL_TAGS_PER_LAYER=1 (each stage registers only its "
            "own layers; the decode peer needs it too) or, for MiniMax M3, "
            "packed staging rows (one whole-row pool tag)"
        )
    if not ring_handoff():
        gaps.append("TPU_PP_HANDOFF=ring (point-to-point stage hand-off)")
    slots = _stage3_packed_staging_slots(vllm_config) if rows > 0 else 1
    need = slots * _stage3_max_request_blocks(vllm_config) if slots > 1 else 0
    if rows < need:
        gaps.append(
            f"packed_staging_rows >= {need} ({slots} packed slots of the "
            f"profile x a max_model_len request; got {rows}; recipe "
            "PREFILL_PACKED_STAGING_ROWS)"
        )
    return gaps
