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

import os
from typing import Any

from vllm_torchtpu.distributed.kv_transfer.connector_names import (
    RAIDEN_PD_CONNECTOR_NAMES,
    kv_connector_names,
)


def _torch_tpu_builds_stage_meshes() -> bool:
    """Whether the installed torch_tpu builds a Pallas mesh over a pipeline
    stage's process group; its releases accept world-size meshes only."""
    from torch_tpu._internal.pallas import pallas

    return not hasattr(pallas, "_validate_pallas_mesh_world_size")


# The `layer_types` spellings vLLM counts as full-attention layers
# (`_ATTENTION_LAYER_TYPES`,
# https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/config/model.py#L112).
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
_RAIDEN_CONNECTORS = (*RAIDEN_PD_CONNECTOR_NAMES, "TPURaidenOffloadingConnector")


def _non_raiden_connectors(kv_transfer_config: Any) -> list[str]:
    return [
        name
        for name in kv_connector_names(kv_transfer_config, ("TPUMultiConnector",))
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


# Pipeline env vars that no longer exist, with what to do instead. Set, they
# would otherwise be ignored and the pipeline would run differently from what
# the deployment asked for.
_REMOVED_PIPELINE_ENVS = {
    "TPU_PP_HANDOFF": (
        "the buffered point-to-point hand-off is the only one. Unset it."
    ),
    "TPU_PP_RING_DEPTH": "set TPU_PP_HANDOFF_DEPTH instead.",
    "TPU_PP_LAZY_PUSH": (
        "it timed the pushes of the removed lockstep hand-off. Unset it."
    ),
    "TPU_PP_DYNAMIC_CHUNKS": (
        "set TPU_PP_LONE_PROMPT_CHUNKS and TPU_PP_EQUAL_COST_CHUNKS instead."
    ),
}


def _refuse_what_slices_do_not_run(vllm_config: Any) -> None:
    """Refuses a pipeline over several slices on what it does not run yet;
    checked before the slices are fitted to the stages and hosts, so the
    first error names what to change first."""
    from vllm_torchtpu import envs

    parallel_config = vllm_config.parallel_config
    # Each slice is a torch.distributed world of its own, brought up by the
    # mp backend's --nnodes launch.
    if parallel_config.data_parallel_size > 1:
        raise NotImplementedError(
            "A pipeline over several TPU slices (pp_slices) does not support "
            "data parallelism yet. Use --data-parallel-size 1."
        )
    if envs.TPU_MULTIHOST_BACKEND == "ray":
        raise NotImplementedError(
            "A pipeline over several TPU slices (pp_slices) runs on the mp "
            "backend only. Unset TPU_MULTIHOST_BACKEND and launch every host "
            "with --nnodes and --node-rank."
        )
    if (
        vllm_config.kv_transfer_config is not None
        or vllm_config.cache_config.kv_offloading_size is not None
    ):
        # Every worker of an engine starts a KV connector with a broadcast
        # over its pipeline group, which a sliced pipeline does not have;
        # vLLM adds the connector of --kv-offloading-size after this check.
        raise NotImplementedError(
            "A pipeline over several TPU slices (pp_slices) does not support "
            "KV transfer connectors yet, KV offloading included. Drop "
            "--kv-transfer-config and --kv-offloading-size."
        )
    if vllm_config.speculative_config is not None:
        # A pipeline drafts only as prefill-only MTP on a KV producer, which
        # needs the KV connector refused above.
        raise NotImplementedError(
            "A pipeline over several TPU slices (pp_slices) does not support "
            "speculative decoding yet. Drop --speculative-config."
        )


def _uses_multidevice_pallas_ep_kernel() -> bool:
    """Whether any multi-device Pallas EP kernel requiring a stage mesh is on."""
    from vllm_torchtpu import envs

    return bool(
        envs.USE_MOE_FUSED_EP_KERNEL
        or envs.TPU_USE_ROUTING_MOE
        or envs.FUSED_MOE_DECODE_KERNEL
        or envs.USE_MOE_TP_DECODE_KERNEL
        or envs.TPU_MOE_EP_HIER_RS != "off"
    )


def _is_glm_loop_torch_ep_stage(vllm_config: Any) -> bool:
    """GLM-5.4 Looping PP4 with torch.distributed EP (no multi-device Pallas EP)."""
    from vllm_torchtpu.models.vllm.glm_loop.config import GLM_LOOP_MODEL_TYPES

    hf_config = vllm_config.model_config.hf_text_config
    pc = vllm_config.parallel_config
    return (
        getattr(hf_config, "model_type", None) in GLM_LOOP_MODEL_TYPES
        and pc.pipeline_parallel_size >= 4
        and pc.tensor_parallel_size == 1
        and pc.prefill_context_parallel_size == 1
        and pc.decode_context_parallel_size == 1
        and pc.data_parallel_size > 1
        and pc.enable_expert_parallel
        and not _uses_multidevice_pallas_ep_kernel()
    )


def validate_pipeline_parallel_config(vllm_config: Any) -> None:
    """Reject configurations the TPU pipeline-parallel path does not serve.

    Raises NotImplementedError naming the unsupported feature, and
    ValueError for a removed pipeline env var that is still set, a
    buffered hand-off depth below one or deeper than a device's receive
    flags allow, or slices (``additional_config["pp_slices"]``) that do not
    split the stages and hosts into whole slices, which also refuses slices
    on an engine without a pipeline. Resolves the slices
    (``pp_slices.resolve_pipeline_slices``).
    """
    from vllm_torchtpu.distributed.pp_slices import (
        resolve_pipeline_slices,
        slices_requested,
    )

    parallel_config = vllm_config.parallel_config
    if slices_requested(vllm_config):
        _refuse_what_slices_do_not_run(vllm_config)
    resolve_pipeline_slices(vllm_config)
    if parallel_config.pipeline_parallel_size <= 1:
        return
    for name, remedy in _REMOVED_PIPELINE_ENVS.items():
        if name in os.environ:
            raise ValueError(f"{name} has been removed; {remedy}")

    unsupported = None
    remedy = ""
    # Standalone PP4 x TP4 with EP has served real prefill requests on a
    # runtime with stage-local meshes. Other TP stage layouts and KV
    # connectors have separate collective and hand-off requirements.
    standalone_tp4 = (
        parallel_config.pipeline_parallel_size == 4
        and parallel_config.tensor_parallel_size == 4
        and parallel_config.data_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        and parallel_config.enable_expert_parallel
        and vllm_config.kv_transfer_config is None
    )
    if parallel_config.tensor_parallel_size > 1 and not (
        standalone_tp4 and _torch_tpu_builds_stage_meshes()
    ):
        unsupported = "tensor parallelism inside a stage"
        remedy = " Use --tensor-parallel-size 1."
    elif (
        parallel_config.prefill_context_parallel_size > 1
        or (
            parallel_config.data_parallel_size > 1
            and parallel_config.enable_expert_parallel
            and not _is_glm_loop_torch_ep_stage(vllm_config)
        )
    ) and not _torch_tpu_builds_stage_meshes():
        # A stage of several devices builds its meshes, and the hand-off its
        # per-column mesh, over a group smaller than the world.
        # TODO: google-pytorch/torch_tpu#4387 builds those for a group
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
    elif (spec := vllm_config.speculative_config) is not None and (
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
    if unsupported is not None:
        raise NotImplementedError(
            f"Pipeline parallelism on TPU does not support {unsupported} yet.{remedy}"
        )
    from vllm_torchtpu import envs

    if envs.TPU_PP_HANDOFF_DEPTH < 1:
        # A stage queues at most this many forwards for the next one; with
        # none it could hand nothing on.
        raise ValueError(
            f"TPU_PP_HANDOFF_DEPTH must be at least 1, got {envs.TPU_PP_HANDOFF_DEPTH}."
        )
    # Counts the activations and, for a model whose layers share a top-k
    # index table, that table; the hand-off checks again with the
    # tensors the model hands on. Looping PP models (e.g. GLM-5.4) use
    # LoopPPBuffered, which enforces the per-device 7-flag budget across its
    # directed channels directly.
    from vllm_torchtpu.distributed.pp_buffered import check_buffered_receives
    from vllm_torchtpu.models.vllm.glm_loop.config import GLM_LOOP_MODEL_TYPES

    hf_config = vllm_config.model_config.hf_text_config
    if getattr(hf_config, "model_type", None) not in GLM_LOOP_MODEL_TYPES:
        carried = 2 if getattr(hf_config, "index_topk", None) is not None else 1
        check_buffered_receives(
            parallel_config.pipeline_parallel_size, envs.TPU_PP_HANDOFF_DEPTH, carried
        )
